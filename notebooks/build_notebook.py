"""Builds notebooks/kaggle_poc.ipynb. Run: python notebooks/build_notebook.py"""
import json
import os

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(True)})


md("""
# ASL proof of concept: does surprise tell a memory what to keep and when to merge?

**Data:** Sleep-EDF (sleep-cassette), one EEG channel (Fpz-Cz, 100 Hz), cut into 30 s windows scored by experts.
**Pipeline:** frozen MOMENT encoder -> one latent per window -> small JEPA-style predictor (trained without labels) -> **surprise** = distance between predicted and actual latent.

* **A.** Does surprise peak where the sleep stage changes?
* **B.** With a memory budget of k% of the windows, does keeping the most surprising ones preserve more of the night?
* **C.** When to merge: minimum-description-length merging. Do merge boundaries match stage changes?

**Before running:** Settings -> Internet **on**, Accelerator **GPU T4 x2**, and a Kaggle secret named `GITHUB_TOKEN`
(read-only token for the private repo). To get new code, just re-run the first cell.
""")

code("""
# 1. Get or update the code (re-run this cell after every push)
import os, subprocess, sys, importlib
REPO = "kaj04/ASL-poc"
DIR = "/kaggle/working/ASL-poc"
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
auth_url = f"https://x-access-token:{token}@github.com/{REPO}.git"

def git(*args):
    r = subprocess.run(["git", *args], capture_output=True, text=True)
    msg = (r.stdout + r.stderr).replace(token, "***").strip()
    print(msg)
    if r.returncode:
        hint = ""
        if "not found" in msg or "Authentication" in msg or "403" in msg:
            hint = ("\\nToken problem: fine-grained token with access to kaj04/ASL-poc only, "
                    "Contents = Read-only, secret named GITHUB_TOKEN and enabled for this notebook.")
        elif "resolve host" in msg:
            hint = "\\nNo internet: Settings -> Internet on (the session restarts)."
        raise RuntimeError("git failed: " + msg.splitlines()[-1] + hint)

if os.path.isdir(DIR) and not os.path.isdir(f"{DIR}/.git"):
    import shutil
    shutil.rmtree(DIR)  # leftover of a failed clone
if os.path.isdir(f"{DIR}/.git"):
    git("-C", DIR, "fetch", auth_url, "main")
    git("-C", DIR, "reset", "--hard", "FETCH_HEAD")
else:
    git("clone", auth_url, DIR)
    git("-C", DIR, "remote", "set-url", "origin", f"https://github.com/{REPO}.git")  # token not stored
git("-C", DIR, "log", "-1", "--oneline")

MOMENT = "git+https://github.com/moment-timeseries-foundation-model/moment.git@38f7310ad594100747ca2a8357e9c7ca7d323e0e"
pip = [sys.executable, "-m", "pip", "install", "-q"]
subprocess.run(pip + ["-e", DIR], check=True)
subprocess.run(pip + ["--no-deps", MOMENT], check=True)  # no deps: the PyPI pins would downgrade torch/numpy
if DIR not in sys.path:
    sys.path.insert(0, DIR)
import aslpoc
for m in [m for m in list(sys.modules) if m.startswith("aslpoc")]:
    importlib.reload(sys.modules[m])
from aslpoc import Config, run, data, experiments as ex, plots
print("aslpoc", aslpoc.__version__)
""")

code("""
# 2. Configuration
cfg = Config(
    data_dir="/tmp/sleep-edf",           # raw EDF files (not saved with the notebook)
    cache_dir="/kaggle/working/cache",   # windows + embeddings, reused across runs in this session
    out_dir="/kaggle/working/results",
    run_name="poc_v2",                   # change it for every new run (results are published per run_name)
    n_subjects=20,                       # 20 subjects ~ 39 nights
    moment_size="large",                 # small | base | large
    context=0,                           # predictor sees the whole past of the night (60 = last 30 min only)
    steps=2000,
)
OUT = os.path.join(cfg.out_dir, cfg.run_name)
cfg
""")

md("## Data: download, cut into 30 s windows, split by subject")
code("""
train, test = run.step_data(cfg)
print("test nights:", test)
""")

md("## Frozen encoder (MOMENT) -> latents\nThe slow step (GPU). Embeddings are cached, so re-runs skip it.")
code("""
store, space = run.step_latents(cfg, train, test)
plots.plot_latent_space({n: store[n] for n in test}, OUT);
""")

md("## JEPA-style predictor: trained on training nights, no labels")
code("""
model, hist = run.step_predictor(cfg, store, train, test)
plots.plot_training(hist, OUT);
""")

md("""
## A. Does surprise peak where the sleep stage changes?
*Persistence* is the local control: distance from the previous window ("nothing changes").
If surprise does not beat it, the predictor's context adds nothing.
""")
code("""
te = {n: store[n] for n in test}
res_a = ex.experiment_a(te, cfg.peri_window, cfg.major_stable)
plots.plot_peri_event(res_a, OUT)
plots.plot_auroc(res_a, OUT);
print({k: (round(res_a[k]["auroc_all"], 3), round(res_a[k]["auroc_major"], 3)) for k in res_a["scores"]})  # (all, major)
""")
code("""
# Interactive: pick any test night
NIGHT = test[0]
plots.night_viewer(NIGHT, store[NIGHT]).show()
""")

md("""
## B. Memory budget: what to keep
The memory has k slots (k = 1%...30% of the windows). Each rule splits the night into k stretches and keeps
the mean latent of each stretch:
* **merge**: bottom-up merging of the most similar neighbours (label-free, same rule as C, stopped at k slots)
* **surprise / persistence**: cut at the k highest peaks of the score
* **uniform / random**: reference cuts

A linear probe (trained on training nights) reads the stage of each slot; every window gets its slot's stage,
and we compare the reconstructed night with the expert hypnogram.
""")
code("""
probe = ex.fit_probe({n: store[n] for n in train}, cfg.seed)
res_b = ex.experiment_b(te, probe, cfg.budgets, cfg.seed)
plots.plot_retention(res_b, OUT)
plots.plot_retention_expose(res_b, OUT);  # clean version for the exposé (saved as 5_retention_expose.png)
""")

md("""
## C. When to merge: minimum description length
Adjacent windows are merged while it saves bits: one slot costs `bits x dims`, merging costs the extra bits
needed to reconstruct both windows from one summary. No rate or threshold is set; only the coding precision.
""")
code("""
sigma2 = ex.estimate_sigma2([store[n]["z"] for n in train])
dim = store[train[0]]["z"].shape[1]
res_c = ex.experiment_c(te, sigma2, cfg.mdl_bits_per_dim, cfg.mdl_default_bits, cfg.boundary_tol, dim, cfg.seed)
plots.plot_mdl_precision(res_c, OUT)
plots.plot_segmentation(NIGHT, store[NIGHT], res_c["segments"][NIGHT], OUT)
plots.plot_growth(res_c, OUT);
""")
code("""
# Interactive: hypnogram, surprise and the memory after merging, same night
plots.night_viewer(NIGHT, store[NIGHT], segments=res_c["segments"][NIGHT]).show()
""")

md("## Save results (summary.md + results.json + figures)")
code("""
import matplotlib.pyplot as plt
out, text = run.save_outputs(cfg, res_a, res_b, res_c, hist, len(train), len(test))
# static figures for every test night + the interactive viewer as HTML
for n in test:
    plt.close(plots.plot_night_static(n, store[n], OUT))
    plt.close(plots.plot_segmentation(n, store[n], res_c["segments"][n], OUT))
plots.night_viewer(NIGHT, store[NIGHT], segments=res_c["segments"][NIGHT]).write_html(f"{OUT}/night_viewer_{NIGHT}.html")
print(text)
print("saved in", out)
""")

md("""
## Publish results to GitHub (branch `results`)
Copies this run's folder to `runs/<run_name>/` on the `results` branch, so it can be analysed without copy-paste.
Needs the token with **Contents: Read and write** (still limited to this repository).
""")
code("""
import shutil
RES = "/kaggle/working/ASL-poc-results"
if os.path.isdir(RES) and not os.path.isdir(f"{RES}/.git"):
    shutil.rmtree(RES)
if os.path.isdir(f"{RES}/.git"):
    git("-C", RES, "fetch", auth_url, "results")
    git("-C", RES, "reset", "--hard", "FETCH_HEAD")
else:
    r = subprocess.run(["git", "clone", "--branch", "results", "--single-branch", auth_url, RES],
                       capture_output=True, text=True)
    if r.returncode:  # first time: create the results branch
        shutil.rmtree(RES, ignore_errors=True)
        git("clone", auth_url, RES)
        git("-C", RES, "checkout", "--orphan", "results")
        git("-C", RES, "rm", "-rf", "-q", ".")
    git("-C", RES, "remote", "set-url", "origin", f"https://github.com/{REPO}.git")  # token not stored

dst = f"{RES}/runs/{cfg.run_name}"
shutil.rmtree(dst, ignore_errors=True)
shutil.copytree(OUT, dst)
git("-C", RES, "add", "-A")
code_commit = subprocess.run(["git", "-C", DIR, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
git("-C", RES, "-c", "user.name=kaggle-run", "-c", "user.email=kaggle-run@users.noreply.github.com",
    "commit", "-q", "--allow-empty", "-m", f"results {cfg.run_name} (code {code_commit})")
git("-C", RES, "push", auth_url, "HEAD:results")
print(f"published runs/{cfg.run_name} on branch 'results'")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_poc.ipynb")
with open(path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("wrote", path)

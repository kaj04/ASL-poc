# ASL-poc

Proof of concept for the research exposé *What Should a Time-Series Memory Keep?*
(bounded memories for time-series language models).

A bounded memory has to decide what to keep before it knows the question. The exposé proposes to keep
what surprises **the memory** (what it cannot already describe) rather than what surprises a
**next-step predictor**. This repository tests the ingredients on sleep EEG, where expert labels
make it possible to check what each rule keeps.

## Setup

- **Data:** Sleep-EDF Expanded, sleep-cassette ([PhysioNet](https://physionet.org/content/sleep-edfx/)), downloaded
  from PhysioNet's AWS mirror (fallback: MNE). One EEG channel (Fpz-Cz, 100 Hz), cut into 30 s windows,
  each with an expert label (W, N1, N2, N3, REM, movement). Recordings are cropped to the sleep period plus 30 min of
  wake on each side. 20 subjects, 39 nights.
- **Split:** by subject, so no person is in both sets: 28 training nights (22 to fit the predictor, 6 for early
  stopping) and 11 test nights.
- **Encoder (frozen):** [MOMENT](https://github.com/moment-timeseries-foundation-model/moment) (`AutonLab/MOMENT-1-large`).
  Each 30 s window is cut into six 5 s chunks (500 samples, padded to 512 and masked) and the chunk embeddings are
  averaged. MOMENT normalizes every input, so the log amplitude of the window is appended (`--no-scale` to disable).
- **Latent space:** standardization + PCA to 32 dimensions (not whitened), fitted on training nights only.
- **Predictor (JEPA-style):** a small causal transformer reads the previous latents of the night and predicts the next
  one; trained on training nights **without labels**. Predictive surprise = squared distance between predicted and
  actual latent. By default it sees the whole past of the night (`--context N` limits it to the last N windows).
- **Control:** *persistence*, the distance from the previous window (plain novelty).

Labels are used only for evaluation and for the linear probe in experiment B, never to train the predictor or to
decide what to keep or merge.

## Experiments

| | Question | Measured by |
|---|---|---|
| A | Does predictive surprise peak at stage changes? Is it fooled by movement artifacts? | AUROC vs the persistence control |
| B | A memory of k slots (each = mean latent of a stretch): which rule for placing the slots keeps most of the night? | accuracy and Cohen's kappa of the stages read back from the slots |
| C | When to merge: greedy minimum-description-length merging, with no threshold or target size | boundary F1 and purity vs uniform slots; slots vs coding precision; memory growth |

## Results

One run, seed 0, on the 11 test nights. The first column is the default configuration; the second only changes
the predictor's context (`--context 60`, the last 30 min). Experiments B (merge, uniform, random) and C do not use the
predictor, so they are the same in both runs.

| | whole night (default) | last 30 min |
|---|---|---|
| Predictor error on the 6 held-out training nights (predict previous window: 0.48, predict the mean: 0.81) | **0.19** | 0.27 |
| A. AUROC, any stage change (persistence: 0.61) | 0.58 | 0.60 |
| A. AUROC, major changes, >= 3 min stable on both sides (persistence: 0.63) | 0.63 | 0.69 |
| A. AUROC, movement artifacts (persistence: 0.78) | 0.85 | 0.90 |

- **A.** Predictive surprise is close to plain novelty at stage changes and highest on movement artifacts; a better
  predictor (whole night) is *less* surprised by stage changes.
- **B.** Memory of 1% of the windows: merging the neighbours the memory already describes reaches 0.66 accuracy
  (kappa 0.48) against 0.58 (0.36) for uniform slots. At 5%: merge 0.79, every window kept 0.77, uniform 0.76,
  random 0.71, cuts at persistence peaks 0.70, cuts at predictive-surprise peaks 0.69 (averaging within a slot
  also removes noise).
- **C.** At 8 bits per dimension, merging keeps 43 slots per night (the nights have 122 stage runs on average) with
  boundary F1 0.30 against 0.15 for uniform slots, purity 0.84 against 0.80. At 4 bits: 87 slots, F1 0.40 against
  0.23. With a single level the number of slots still grows about linearly with the length of the night.

**Limits:** one dataset, one channel, one seed; a linear probe stands in for the LLM that would read the memory.

## Run on Kaggle

1. Import `notebooks/kaggle_poc.ipynb` (*File -> Import Notebook*).
2. Notebook settings: **Internet on**, **Accelerator GPU T4 x2**.
3. *Run all*. The first cell clones this repository and installs it; set `context=60` in the configuration cell for
   the second column of the table.

While the repository is private, add a fine-grained GitHub token with read-only *Contents* access as a Kaggle secret
named `GITHUB_TOKEN` (*Add-ons -> Secrets*); the notebook masks it and does not store it.

The first run downloads the data (about 15 s from the AWS mirror) and computes the MOMENT embeddings, the slowest
step; both are cached in `/kaggle/working/cache`, so later runs in the same session skip them. Tested on Kaggle with
Python 3.13 and two T4 GPUs.

## Run locally

```bash
pip install -e .
# MOMENT from GitHub, without its pinned dependencies (the PyPI wheel would downgrade torch/numpy):
pip install --no-deps "git+https://github.com/moment-timeseries-foundation-model/moment.git@38f7310ad594100747ca2a8357e9c7ca7d323e0e"

python -m aslpoc.run --n-subjects 20 --moment-size large                                  # first column
python -m aslpoc.run --n-subjects 20 --moment-size large --context 60 --run-name poc_ctx60  # second column

# quick pipeline check without MOMENT (not for results):
python -m aslpoc.run --n-subjects 3 --encoder debug --pca-dim 8 --context 20 --steps 200
```

Outputs go to `results/<run-name>/`: `summary.md`, `results.json` and the figures. GPU training is not bit-exact,
so numbers can differ slightly in the last digit.

## Layout

```
aslpoc/
  config.py       all options (also exposed as CLI flags)
  data.py         Sleep-EDF download, 30 s windows, labels, split by subject
  encode.py       frozen MOMENT encoder (cached embeddings)
  predictor.py    latent space, JEPA-style predictor, surprise, persistence control
  experiments.py  experiments A, B, C
  plots.py        figures (matplotlib + interactive plotly)
  run.py          end-to-end pipeline and CLI
notebooks/
  kaggle_poc.ipynb       the notebook to import in Kaggle
  build_notebook.py      regenerates the notebook
```

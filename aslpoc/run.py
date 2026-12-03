"""End-to-end pipeline. Usable from the CLI or step by step from the notebook.

    python -m aslpoc.run --n-subjects 20 --moment-size large
"""
import argparse
import json
import os
import time

import numpy as np

from .config import Config
from . import data, encode, experiments as ex, plots


def get_device(cfg):
    import torch
    return cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")


# -------------------------------------------------------------- steps
def step_data(cfg):
    nights = data.prepare(cfg)
    train, test = data.split_by_subject(nights, cfg.test_fraction, cfg.seed)
    print(f"[data] {len(nights)} nights: {len(train)} train, {len(test)} test (split by subject)")
    return train, test


def step_latents(cfg, train, test):
    from .predictor import LatentSpace
    embs = encode.encode_all(cfg, train + test)
    space = LatentSpace(cfg.pca_dim, cfg.seed, cfg.whiten).fit([embs[n] for n in train])
    print(f"[latent] PCA {cfg.pca_dim} dims (whiten={cfg.whiten}) keep {space.explained:.1%} of the variance")
    store = {}
    for n in train + test:
        _, lab = data.load_cached(cfg, n)
        store[n] = {"z": space(embs[n]), "labels": lab}
    return store, space


def step_predictor(cfg, store, train, test):
    from .predictor import train_predictor, surprise, persistence, relative
    dev = get_device(cfg)
    min_len = (cfg.context or 0) + 2
    # validation nights come from training SUBJECTS (held out), never from test nights
    fit_n, val_n = data.split_by_subject(train, 0.2, cfg.seed + 1)
    tr = [store[n]["z"] for n in fit_n if len(store[n]["z"]) >= min_len]
    va = [store[n]["z"] for n in val_n if len(store[n]["z"]) >= min_len]
    print(f"[predictor] fit on {len(tr)} nights, early stopping on {len(va)} held-out training nights")
    model, hist = train_predictor(cfg, tr, va, dev)
    for n in train + test:
        store[n]["surprise"] = surprise(model, store[n]["z"], cfg.context, dev)
        store[n]["persistence"] = persistence(store[n]["z"])
        store[n]["surprise_rel"] = relative(store[n]["surprise"], cfg.rel_window)
        store[n]["persistence_rel"] = relative(store[n]["persistence"], cfg.rel_window)
    return model, hist


def step_experiments(cfg, store, train, test):
    tr_n = {n: store[n] for n in train}
    te_n = {n: store[n] for n in test}
    res_a = ex.experiment_a(te_n, cfg.peri_window, cfg.major_stable)
    probe = ex.fit_probe(tr_n, cfg.seed)
    res_b = ex.experiment_b(te_n, probe, cfg.budgets, cfg.seed)
    sigma2 = ex.estimate_sigma2([store[n]["z"] for n in train])
    res_c = ex.experiment_c(te_n, sigma2, cfg.mdl_bits_per_dim, cfg.mdl_default_bits,
                            cfg.boundary_tol, store[train[0]]["z"].shape[1], cfg.seed)
    return res_a, res_b, res_c


# -------------------------------------------------------------- outputs
def summary_text(cfg, res_a, res_b, res_c, n_train, n_test):
    sa, pa = res_a["surprise"], res_a["persistence"]
    sr, pr = res_a.get("surprise_rel", sa), res_a.get("persistence_rel", pa)
    i5 = res_b["budgets"].index(0.05) if 0.05 in res_b["budgets"] else 0
    rb = {r: v["acc"][i5] for r, v in res_b["rules"].items()}
    c = res_c["by_bits"][cfg.mdl_default_bits]
    lines = [
        f"# ASL-poc: does surprise tell what to keep and when to merge?",
        "",
        f"Encoder: {cfg.encoder} (PCA {cfg.pca_dim}, whiten={cfg.whiten}) {cfg.moment_size if cfg.encoder == 'moment' else ''} | channel {cfg.channel} | "
        f"{n_train} train / {n_test} test nights (split by subject) | context {'whole night' if cfg.context <= 0 else str(cfg.context) + ' windows'}",
        "",
        "## A. Surprise at stage changes",
        f"- AUROC stage change vs stable window: surprise {sa['auroc_all']:.3f}, persistence {pa['auroc_all']:.3f} "
        f"(0.5 = chance; {res_a['n_transitions']} changes)",
        f"- relative scores (minus recent level): surprise {sr['auroc_all']:.3f}, persistence {pr['auroc_all']:.3f}",
        f"- major changes only ({res_a.get('n_major', 0)}, >= {cfg.major_stable} stable windows each side): "
        f"surprise {sa.get('auroc_major', float('nan')):.3f} / rel {sr.get('auroc_major', float('nan')):.3f}, "
        f"persistence {pa.get('auroc_major', float('nan')):.3f} / rel {pr.get('auroc_major', float('nan')):.3f}",
        f"- Movement artifacts vs stable: surprise {sa['auroc_movement_vs_stable']:.3f}, "
        f"persistence {pa['auroc_movement_vs_stable']:.3f} (high = artifacts look surprising)",
        "",
        f"## B. Memory budget {res_b['budgets'][i5]:.0%} of windows: reconstruction accuracy",
        "- " + ", ".join(f"{r} {v:.3f}" for r, v in rb.items()) + f" (all windows: {res_b['full_probe_acc']:.3f})",
        "",
        f"## C. MDL merging ({cfg.mdl_default_bits} bits per dim)",
        f"- {c['n_segments']:.0f} slots per night vs {c['n_true_runs']:.0f} true stage runs",
        f"- boundary F1 {c['f1']:.3f} (uniform with same slots {c['uniform_f1']:.3f}), "
        f"purity {c['purity']:.3f} (uniform {c['uniform_purity']:.3f})",
    ]
    return "\n".join(lines)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def save_outputs(cfg, res_a, res_b, res_c, hist, n_train, n_test):
    out = os.path.join(cfg.out_dir, cfg.run_name)
    os.makedirs(out, exist_ok=True)
    payload = {"config": cfg.to_dict(), "training": hist, "A": res_a, "B": res_b, "C": res_c,
               "n_train_nights": n_train, "n_test_nights": n_test}
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(_jsonable(payload), f, indent=1)
    text = summary_text(cfg, res_a, res_b, res_c, n_train, n_test)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(text + "\n")
    return out, text


def make_figures(cfg, store, test, hist, res_a, res_b, res_c, out):
    plots.plot_training(hist, out)
    plots.plot_latent_space({n: store[n] for n in test}, out, seed=cfg.seed)
    plots.plot_night_static(test[0], store[test[0]], out)
    plots.plot_peri_event(res_a, out)
    plots.plot_auroc(res_a, out)
    plots.plot_retention(res_b, out)
    plots.plot_retention_expose(res_b, out)
    plots.plot_segmentation(test[0], store[test[0]], np.array(res_c["segments"][test[0]]), out)
    plots.plot_mdl_precision(res_c, out)
    plots.plot_growth(res_c, out)


def run(cfg):
    t0 = time.time()
    np.random.seed(cfg.seed)
    train, test = step_data(cfg)
    store, _ = step_latents(cfg, train, test)
    _, hist = step_predictor(cfg, store, train, test)
    res_a, res_b, res_c = step_experiments(cfg, store, train, test)
    out, text = save_outputs(cfg, res_a, res_b, res_c, hist, len(train), len(test))
    make_figures(cfg, store, test, hist, res_a, res_b, res_c, out)
    print(text)
    print(f"[done] {time.time() - t0:.0f} s, outputs in {out}")
    return store, (res_a, res_b, res_c)


def parse_args(argv=None):
    c = Config()
    p = argparse.ArgumentParser(description="ASL proof of concept: surprise-driven memory on Sleep-EDF")
    p.add_argument("--data-dir", default=c.data_dir)
    p.add_argument("--cache-dir", default=c.cache_dir)
    p.add_argument("--out-dir", default=c.out_dir)
    p.add_argument("--run-name", default=c.run_name)
    p.add_argument("--n-subjects", type=int, default=c.n_subjects)
    p.add_argument("--encoder", choices=["moment", "debug"], default=c.encoder)
    p.add_argument("--moment-size", choices=["small", "base", "large"], default=c.moment_size)
    p.add_argument("--batch-size", type=int, default=c.batch_size)
    p.add_argument("--no-scale", action="store_true", help="do not append log amplitude to MOMENT embeddings")
    p.add_argument("--pca-dim", type=int, default=c.pca_dim)
    p.add_argument("--whiten", action="store_true", help="whitened PCA (gives noise dims the same weight as signal dims; not used for the results)")
    p.add_argument("--context", type=int, default=c.context, help="0 = whole past of the night; N = last N windows")
    p.add_argument("--steps", type=int, default=c.steps)
    p.add_argument("--seed", type=int, default=c.seed)
    p.add_argument("--device", default=None)
    a = p.parse_args(argv)
    return Config(data_dir=a.data_dir, cache_dir=a.cache_dir, out_dir=a.out_dir, run_name=a.run_name,
                  n_subjects=a.n_subjects, encoder=a.encoder, moment_size=a.moment_size,
                  batch_size=a.batch_size, add_scale=not a.no_scale, pca_dim=a.pca_dim, whiten=a.whiten,
                  context=a.context, steps=a.steps, seed=a.seed, device=a.device)


if __name__ == "__main__":
    run(parse_args())

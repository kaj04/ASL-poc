"""Figures. Static ones (matplotlib) are also saved as PNG; the night viewer is interactive (plotly)."""
import os
import numpy as np
import matplotlib.pyplot as plt

from .data import STAGE_NAMES, SCORED_STAGES, WIN_SEC

STAGE_COLORS = {0: "#e8a33d", 1: "#9ecae1", 2: "#4292c6", 3: "#08306b", 4: "#d6604d", 5: "#777777", -1: "#ffffff"}
RULE_COLORS = {"surprise": "#d62728", "merge": "#ff7f0e", "persistence": "#9467bd",
               "surprise_rel": "#8c1d18", "persistence_rel": "#5e3c99",
               "uniform": "#1f77b4", "random": "#7f7f7f"}
# hypnogram drawn top-down: W, REM, N1, N2, N3 (clinical convention)
HYP_Y = {0: 4, 4: 3, 1: 2, 2: 1, 3: 0, 5: 4.5, -1: np.nan}
HYP_TICKS = ([0, 1, 2, 3, 4], ["N3", "N2", "N1", "REM", "W"])


def _save(fig, out_dir, name):
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        fig.savefig(os.path.join(out_dir, f"{name}.png"), dpi=140, bbox_inches="tight")


def hours(n):
    return np.arange(n) * WIN_SEC / 3600


# ------------------------------------------------------------------ training
def plot_training(hist, out_dir=None):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(hist["step"], hist["train"], label="train")
    ax.plot(hist["step"], hist["val"], label="validation (held-out training nights)")
    if "ref_mean" in hist:
        ax.axhline(hist["ref_mean"], c="grey", ls="--", lw=1, label="predict the mean (trivial)")
        ax.axhline(hist["ref_previous"], c="purple", ls=":", lw=1.2, label="predict the previous window")
    if "best_step" in hist:
        ax.axvline(hist["best_step"], c="k", lw=.8, alpha=.5)
    ax.set_xlabel("step"); ax.set_ylabel("prediction error (MSE)")
    ax.set_title("JEPA predictor training (no labels used)")
    ax.legend(fontsize=7); ax.grid(alpha=.3)
    _save(fig, out_dir, "0_training")
    return fig


def plot_latent_space(nights, out_dir=None, max_points=6000, seed=0):
    """Sanity check: do the frozen-encoder latents separate sleep stages? (first 2 PCA dims)"""
    z = np.concatenate([d["z"] for d in nights.values()])
    y = np.concatenate([d["labels"] for d in nights.values()])
    m = np.isin(y, SCORED_STAGES)
    z, y = z[m], y[m]
    idx = np.random.default_rng(seed).choice(len(z), min(max_points, len(z)), replace=False)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for s in SCORED_STAGES:
        k = idx[y[idx] == s]
        ax.scatter(z[k, 0], z[k, 1], s=4, alpha=.5, c=STAGE_COLORS[s], label=STAGE_NAMES[s])
    ax.set_xlabel("latent dim 1"); ax.set_ylabel("latent dim 2")
    ax.set_title("Encoder latents coloured by sleep stage")
    ax.legend(markerscale=4, fontsize=8)
    _save(fig, out_dir, "1_latent_space")
    return fig


# ------------------------------------------------------------------ A
def night_viewer(nid, d, segments=None):
    """Interactive plotly figure: hypnogram, surprise, persistence, optional MDL segments."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    lab = d["labels"].astype(int)
    h = hours(len(lab))
    rows = 3 if segments is not None else 2
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        row_heights=[0.35, 0.45, 0.2][:rows],
                        subplot_titles=["Hypnogram (expert labels)", "Surprise vs persistence (z-scored)",
                                        "Memory after MDL merging"][:rows])
    y = np.array([HYP_Y.get(int(v), np.nan) for v in lab])
    fig.add_trace(go.Scatter(x=h, y=y, mode="lines", line_shape="hv", name="stage",
                             line=dict(color="black", width=1.2)), 1, 1)
    mv = np.where(lab == 5)[0]
    if len(mv):
        fig.add_trace(go.Scatter(x=h[mv], y=np.full(len(mv), 4.5), mode="markers", name="movement",
                                 marker=dict(color="grey", size=5, symbol="x")), 1, 1)
    for k in [k for k in ("surprise", "persistence", "surprise_rel") if k in d]:
        col = RULE_COLORS[k]
        s = d[k]
        z = (s - np.nanmean(s)) / (np.nanstd(s) + 1e-8)
        fig.add_trace(go.Scatter(x=h, y=z, mode="lines", name=k, line=dict(color=col, width=1),
                                 opacity=1 if k == "surprise_rel" else .55,
                                 visible=True if k != "persistence" else "legendonly"), 2, 1)
    from .experiments import transitions
    for t in np.where(transitions(lab))[0]:
        fig.add_vline(x=h[t], line=dict(color="rgba(0,0,0,0.12)", width=1), row=2, col=1)
    if segments is not None:
        st = np.r_[segments, len(lab)]
        for a, b in zip(st[:-1], st[1:]):
            l = lab[a:b]; l = l[np.isin(l, SCORED_STAGES)]
            maj = int(np.bincount(l).argmax()) if len(l) else -1
            fig.add_shape(type="rect", x0=h[a], x1=h[b - 1] + WIN_SEC / 3600, y0=0, y1=1,
                          fillcolor=STAGE_COLORS[maj], line=dict(color="white", width=1), row=3, col=1)
        fig.update_yaxes(visible=False, row=3, col=1)
    fig.update_yaxes(tickvals=HYP_TICKS[0], ticktext=HYP_TICKS[1], row=1, col=1)
    fig.update_xaxes(title_text="hours from start", row=rows, col=1)
    fig.update_layout(height=650 if segments is not None else 520, title=f"Night {nid}",
                      legend=dict(orientation="h", y=-0.12))
    return fig


def plot_night_static(nid, d, out_dir=None):
    lab = d["labels"].astype(int)
    h = hours(len(lab))
    fig, ax = plt.subplots(2, 1, figsize=(11, 4.5), sharex=True, gridspec_kw={"height_ratios": [1, 1.3]})
    ax[0].step(h, [HYP_Y.get(int(v), np.nan) for v in lab], where="post", c="k", lw=1)
    ax[0].set_yticks(*HYP_TICKS); ax[0].set_title(f"Night {nid}: hypnogram and surprise")
    for k in [k for k in ("surprise", "surprise_rel") if k in d]:
        s = d[k]
        ax[1].plot(h, (s - np.nanmean(s)) / (np.nanstd(s) + 1e-8), lw=.8, c=RULE_COLORS[k], label=k,
                   alpha=1 if k == "surprise" else .6)
    from .experiments import transitions
    for t in np.where(transitions(lab))[0]:
        ax[1].axvline(h[t], c="k", alpha=.08, lw=1)
    ax[1].set_xlabel("hours"); ax[1].set_ylabel("z-score"); ax[1].legend(fontsize=8)
    _save(fig, out_dir, f"2_night_{nid}")
    return fig


def plot_peri_event(res_a, out_dir=None):
    off = np.array(res_a["peri_offsets"])
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for k in res_a.get("scores", ("surprise", "persistence")):
        m, e = np.array(res_a[k]["peri_mean"]), np.array(res_a[k]["peri_sem"])
        if len(m):
            ax.plot(off, m, c=RULE_COLORS[k], label=k, lw=2 if k.startswith("surprise") else 1.3,
                    ls="-" if k.endswith("_rel") else "--")
            ax.fill_between(off, m - 1.96 * e, m + 1.96 * e, color=RULE_COLORS[k], alpha=.2)
    ax.axvline(0, c="k", ls="--", lw=1)
    ax.set_xlabel("windows from stage change (x 30 s)"); ax.set_ylabel("mean z-score")
    ax.set_title(f"Score around {res_a['n_transitions']} stage changes")
    ax.legend(); ax.grid(alpha=.3)
    _save(fig, out_dir, "3_peri_event")
    return fig


def plot_auroc(res_a, out_dir=None):
    groups = list(res_a["surprise"]["auroc_by_type"].keys())
    scores = res_a.get("scores", ("surprise", "persistence"))
    labels = ["all changes", "major changes"] + groups + ["movement (artifacts)"]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    w = 0.8 / len(scores)
    for j, k in enumerate(scores):
        r = res_a[k]
        vals = ([r["auroc_all"], r.get("auroc_major", np.nan)] + [r["auroc_by_type"][g] for g in groups]
                + [r["auroc_movement_vs_stable"]])
        ax.bar(np.arange(len(labels)) + (j - (len(scores) - 1) / 2) * w, vals, w, color=RULE_COLORS[k], label=k)
    ax.axhline(0.5, c="k", ls="--", lw=1)
    ax.set_xticks(np.arange(len(labels)))
    counts = dict(res_a["surprise"]["n_by_type"])
    counts["major changes"] = res_a.get("n_major", "")
    counts["all changes"] = res_a.get("n_transitions", "")
    ax.set_xticklabels([f"{l}\n(n={counts[l]})" if l in counts else l for l in labels], fontsize=7)
    ax.set_ylim(0.2, 1); ax.set_ylabel("AUROC vs stable windows")
    ax.set_title("Does the score single out stage changes? (0.5 = chance)")
    ax.legend(fontsize=7, ncol=2); ax.grid(axis="y", alpha=.3)
    _save(fig, out_dir, "4_auroc")
    return fig


# ------------------------------------------------------------------ B
def plot_retention(res_b, out_dir=None):
    b = np.array(res_b["budgets"]) * 100
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for r, v in res_b["rules"].items():
        ax[0].plot(b, v["acc"], "o-", c=RULE_COLORS[r], label=r)
        ax[1].plot(b, v["kappa"], "o-", c=RULE_COLORS[r], label=r)
    ax[0].axhline(res_b["full_probe_acc"], c="k", ls="--", lw=1, label="all windows kept")
    for a, t in zip(ax, ("accuracy", "Cohen's kappa")):
        a.set_xscale("log"); a.set_xticks(b); a.set_xticklabels([f"{x:g}%" for x in b])
        a.set_xlabel("memory budget (slots, % of windows)"); a.set_ylabel(t); a.grid(alpha=.3)
    ax[0].set_title("Reconstructing the whole night from k memory slots")
    ax[1].set_title("Same, chance-corrected")
    ax[0].legend(fontsize=8)
    _save(fig, out_dir, "5_retention")
    return fig


EXPOSE_LABELS = {
    "merge": "merge what surprises the memory least",
    "surprise": "cut at peaks of predictive surprise",
    "uniform": "uniform slots",
    "random": "random cuts",
}


def plot_retention_expose(res_b, out_dir=None):
    """Clean version for the exposé: four rules with readable names, accuracy and kappa."""
    b = np.array(res_b["budgets"]) * 100
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for r, name in EXPOSE_LABELS.items():
        if r not in res_b["rules"]:
            continue
        v = res_b["rules"][r]
        kw = dict(c=RULE_COLORS[r], lw=2.2 if r == "merge" else 1.4, ms=5)
        ax[0].plot(b, v["acc"], "o-", label=name, **kw)
        ax[1].plot(b, v["kappa"], "o-", label=name, **kw)
    ax[0].axhline(res_b["full_probe_acc"], c="k", ls="--", lw=1, label="keep every window")
    for a, t in zip(ax, ("accuracy", "Cohen's kappa")):
        a.set_xscale("log"); a.set_xticks(b); a.set_xticklabels([f"{x:g}%" for x in b])
        a.set_xlabel("memory size (slots, % of the 30 s windows)"); a.set_ylabel(t); a.grid(alpha=.3)
    ax[0].set_title("Reading the night from a small memory")
    ax[1].set_title("Same, chance-corrected")
    ax[0].legend(fontsize=8, loc="lower right")
    _save(fig, out_dir, "5_retention_expose")
    return fig


# ------------------------------------------------------------------ C
def plot_segmentation(nid, d, starts, out_dir=None):
    lab = d["labels"].astype(int)
    h = hours(len(lab))
    fig, ax = plt.subplots(2, 1, figsize=(11, 2.6), sharex=True)
    for t in range(len(lab)):
        ax[0].axvspan(h[t], h[t] + WIN_SEC / 3600, color=STAGE_COLORS[int(lab[t])], lw=0)
    st = np.r_[starts, len(lab)]
    for a, b in zip(st[:-1], st[1:]):
        l = lab[a:b]; l = l[np.isin(l, SCORED_STAGES)]
        maj = int(np.bincount(l).argmax()) if len(l) else -1
        ax[1].axvspan(h[a], h[b - 1] + WIN_SEC / 3600, color=STAGE_COLORS[maj], lw=0)
        ax[1].axvline(h[a], c="white", lw=.8)
    ax[0].set_yticks([]); ax[1].set_yticks([])
    ax[0].set_ylabel("expert", rotation=0, ha="right", va="center")
    ax[1].set_ylabel(f"memory\n({len(starts)} slots)", rotation=0, ha="right", va="center")
    ax[1].set_xlabel("hours")
    ax[0].set_title(f"Night {nid}: {len(lab)} windows merged into {len(starts)} slots (colour = majority stage)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=STAGE_COLORS[s]) for s in range(6)]
    fig.legend(handles, STAGE_NAMES, ncol=6, loc="lower center", bbox_to_anchor=(.5, -0.22), fontsize=8)
    _save(fig, out_dir, f"6_segmentation_{nid}")
    return fig


def plot_mdl_precision(res_c, out_dir=None):
    bits = sorted(int(b) for b in res_c["by_bits"])
    g = lambda k: [res_c["by_bits"][b][k] for b in bits]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(bits, g("f1"), "o-", c=RULE_COLORS["surprise"], label="MDL merging")
    ax[0].plot(bits, g("uniform_f1"), "o--", c=RULE_COLORS["uniform"], label="same no. of slots, uniform")
    ax[0].set_ylabel("boundary F1 vs stage changes")
    ax[1].plot(bits, g("n_segments"), "o-", c=RULE_COLORS["surprise"], label="slots kept")
    ax[1].plot(bits, g("n_true_runs"), "k--", label="true stage runs")
    ax[1].set_ylabel("per night")
    for a in ax:
        a.set_xscale("log", base=2); a.set_xticks(bits); a.set_xticklabels(bits)
        a.set_xlabel("coding precision (bits per latent dim)"); a.grid(alpha=.3); a.legend(fontsize=8)
    ax[0].set_title("Do merge boundaries match stage changes?")
    ax[1].set_title("How many slots does the night need?")
    _save(fig, out_dir, "7_mdl_precision")
    return fig


def plot_growth(res_c, out_dir=None):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for nid, g in res_c["growth"].items():
        ax.plot(g["hours"], g["segments"], c=RULE_COLORS["surprise"], alpha=.35, lw=1)
    mx = max(max(g["hours"]) for g in res_c["growth"].values())
    hh = np.linspace(0.5, mx, 50)
    ax.plot(hh, hh * 120, "k--", lw=1, label="keep every window")
    ax.set_yscale("log")
    ax.set_xlabel("hours of signal"); ax.set_ylabel("memory slots (log)")
    ax.set_title("Memory growth: slots vs time (one line per night)")
    ax.legend(); ax.grid(alpha=.3)
    _save(fig, out_dir, "8_growth")
    return fig

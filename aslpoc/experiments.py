"""The three experiments of the proof of concept.

A. Does surprise peak where the sleep stage changes?
B. With a memory budget of k% of the windows, does keeping the most surprising
   ones preserve more of the night than uniform or random choices?
C. When to merge: greedy minimum-description-length merging of adjacent
   windows. Do the merge boundaries match the stage changes?

Labels are used only for evaluation (and for the small probe in B), never to
train the predictor or to decide what to keep or merge.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, cohen_kappa_score

from .data import STAGE_NAMES, SCORED_STAGES

SCORES = ("surprise", "persistence", "surprise_rel", "persistence_rel")


# ====================================================================== A
def transitions(labels):
    """Boolean array: window t starts a new sleep stage (both t-1 and t scored)."""
    lab = labels.astype(int)
    tr = np.zeros(len(lab), dtype=bool)
    ok = np.isin(lab[1:], SCORED_STAGES) & np.isin(lab[:-1], SCORED_STAGES)
    tr[1:] = ok & (lab[1:] != lab[:-1])
    return tr


def _auc(score, pos, neg):
    y = np.r_[np.ones(pos.sum()), np.zeros(neg.sum())]
    s = np.r_[score[pos], score[neg]]
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    return float(roc_auc_score(y, s))


def _zscore(s):
    m = np.isfinite(s)
    out = np.full_like(s, np.nan)
    out[m] = (s[m] - s[m].mean()) / (s[m].std() + 1e-8)
    return out


def major_transitions(labels, m):
    """Changes with at least m windows of the old stage before and m of the new stage after
    (excludes the one-window N1/N2 flicker, which is mostly scoring noise)."""
    lab = labels.astype(int)
    tr = transitions(lab)
    out = np.zeros_like(tr)
    for t in np.where(tr)[0]:
        if t >= m and t + m <= len(lab) and (lab[t - m:t] == lab[t - 1]).all() and (lab[t:t + m] == lab[t]).all():
            out[t] = True
    return out


def experiment_a(nights, peri=10, major_stable=10):
    """nights: dict nid -> {'labels', scores...} (test nights)."""
    scores = [k for k in SCORES if k in next(iter(nights.values()))]
    pooled = {k: [] for k in scores}
    pooled_tr, pooled_stable, pooled_move, pooled_major = [], [], [], []
    types = []
    per_night = {k: [] for k in scores}
    peri_curves = {k: [] for k in scores}

    for nid, d in nights.items():
        lab = d["labels"].astype(int)
        tr = transitions(lab)
        valid = np.all([np.isfinite(d[k]) for k in scores], axis=0)
        stable = valid & ~tr & np.isin(lab, SCORED_STAGES)
        stable[1:] &= lab[:-1] == lab[1:]
        move = valid & (lab == 5)
        major = valid & major_transitions(lab, major_stable)
        pooled_major.append(major)
        tr &= valid
        for k in scores:
            z = _zscore(d[k])
            pooled[k].append(z)
            per_night[k].append(_auc(z, tr, stable))
            for t in np.where(tr)[0]:
                if peri <= t < len(z) - peri:
                    peri_curves[k].append(z[t - peri:t + peri + 1])
        pooled_tr.append(tr)
        pooled_stable.append(stable)
        pooled_move.append(move)
        ty = np.full(len(lab), "", dtype=object)
        for t in np.where(tr)[0]:
            a, b = STAGE_NAMES[lab[t - 1]], STAGE_NAMES[lab[t]]
            ty[t] = f"{a}->{b}"
        types.append(ty)

    tr = np.concatenate(pooled_tr)
    stable = np.concatenate(pooled_stable)
    move = np.concatenate(pooled_move)
    major = np.concatenate(pooled_major)
    ty = np.concatenate(types)
    res = {"n_transitions": int(tr.sum()), "n_stable": int(stable.sum()), "n_movement": int(move.sum()),
           "n_major": int(major.sum()), "scores": scores}

    # group transition types (directions that matter clinically)
    groups = {
        "into W (awakening)": np.array([t.endswith("->W") for t in ty]),
        "W->N1 (falling asleep)": ty == "W->N1",
        "N1<->N2": np.isin(ty, ["N1->N2", "N2->N1"]),
        "N2<->N3": np.isin(ty, ["N2->N3", "N3->N2"]),
        "into REM": np.array([t.endswith("->REM") for t in ty]),
        "out of REM": np.array([t.startswith("REM->") for t in ty]),
    }
    for k in scores:
        s = np.concatenate(pooled[k])
        res[k] = {
            "auroc_all": _auc(s, tr, stable),
            "auroc_major": _auc(s, major, stable),
            "auroc_per_night_mean": float(np.nanmean(per_night[k])),
            "auroc_per_night_std": float(np.nanstd(per_night[k])),
            "auroc_movement_vs_stable": _auc(s, move, stable),
            "auroc_by_type": {g: _auc(s, m & tr, stable) for g, m in groups.items()},
            "n_by_type": {g: int((m & tr).sum()) for g, m in groups.items()},
        }
        c = np.array(peri_curves[k]) if peri_curves[k] else np.zeros((0, 2 * peri + 1))
        res[k]["peri_mean"] = c.mean(0).tolist() if len(c) else []
        res[k]["peri_sem"] = (c.std(0) / np.sqrt(max(len(c), 1))).tolist() if len(c) else []
    res["peri_offsets"] = list(range(-peri, peri + 1))
    return res


# ====================================================================== B
def fit_probe(train_nights, seed=0):
    """Linear probe latent -> stage, used only to read out what a kept window says."""
    X = np.concatenate([d["z"][np.isin(d["labels"], SCORED_STAGES)] for d in train_nights.values()])
    y = np.concatenate([d["labels"][np.isin(d["labels"], SCORED_STAGES)] for d in train_nights.values()])
    clf = LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
    clf.fit(X, y)
    return clf


B_RULES = ("merge", "surprise", "surprise_rel", "persistence_rel", "uniform", "random")


def peak_cuts(score, k):
    """Segment starts at the k-1 highest local maxima of a score (plus window 0)."""
    s = np.nan_to_num(score, nan=-np.inf)
    s[0] = -np.inf
    left, right = np.r_[-np.inf, s[:-1]], np.r_[s[1:], -np.inf]
    peaks = np.where((s >= left) & (s >= right) & np.isfinite(s))[0]
    order = list(peaks[np.argsort(-s[peaks])])
    if len(order) < k - 1:  # not enough peaks: fill with the remaining top scores
        taken = set(order)
        order += [i for i in np.argsort(-s) if i not in taken and np.isfinite(s[i])]
    return np.unique(np.r_[0, order[: k - 1]]).astype(int)


def segment_starts(rule, z, k, score, rng):
    """A memory of k slots: where each rule starts a new slot."""
    T = len(z)
    if k >= T:
        return np.arange(T)
    if rule == "merge":
        return mdl_merge(z, 1.0, 0.0, target_k=k)
    if rule == "uniform":
        return np.unique(np.linspace(0, T, k, endpoint=False).astype(int))
    if rule == "random":
        return np.unique(np.r_[0, rng.choice(np.arange(1, T), k - 1, replace=False)])
    return peak_cuts(score, k)


def read_memory(starts, z, probe):
    """Each slot is the mean latent of its stretch; the probe reads it; every window gets its slot's stage."""
    ends = np.r_[starts[1:], len(z)]
    means = np.stack([z[a:b].mean(0) for a, b in zip(starts, ends)])
    pred = probe.predict(means)
    return np.repeat(pred, ends - starts)


def experiment_b(nights, probe, budgets, seed=0):
    rng = np.random.default_rng(seed)
    res = {"budgets": list(budgets), "rules": {r: {"acc": [], "kappa": [], "acc_std": []} for r in B_RULES}}
    full_acc = []
    for d in nights.values():
        m = np.isin(d["labels"], SCORED_STAGES)
        full_acc.append((probe.predict(d["z"])[m] == d["labels"][m]).mean())
    res["full_probe_acc"] = float(np.mean(full_acc))

    for f in budgets:
        for r in B_RULES:
            accs, kaps = [], []
            for d in nights.values():
                T = len(d["labels"])
                k = max(2, int(round(f * T)))
                starts = segment_starts(r, d["z"], k, d.get(r), rng)
                rec = read_memory(starts, d["z"], probe)
                m = np.isin(d["labels"], SCORED_STAGES)
                accs.append((rec[m] == d["labels"][m]).mean())
                kaps.append(cohen_kappa_score(d["labels"][m], rec[m]))
            res["rules"][r]["acc"].append(float(np.mean(accs)))
            res["rules"][r]["acc_std"].append(float(np.std(accs)))
            res["rules"][r]["kappa"].append(float(np.mean(kaps)))
    return res


# ====================================================================== C
def mdl_merge(z, sigma2, slot_bits, target_k=None):
    """Greedy minimum-description-length merging of adjacent segments.

    Cost = slot_bits per segment + reconstruction bits, where reconstruction bits
    = sum ||z_i - mean(segment)||^2 / (2 sigma2 ln 2) (Gaussian code, fixed noise
    level sigma2 estimated without labels). Two adjacent segments are merged while
    the merge saves bits: slot_bits > extra reconstruction bits.
    With target_k, merging instead continues (cheapest merge first) until exactly
    target_k segments are left: the same rule under a fixed memory budget.
    Returns the array of segment start indices.
    """
    T = len(z)
    starts = list(range(T))
    n = np.ones(T)
    s1 = z.astype(np.float64).copy()
    s2 = (z.astype(np.float64) ** 2).sum(1)
    c = 1.0 / (2 * sigma2 * np.log(2))

    def sse(n_, s1_, s2_):
        return s2_ - (s1_ ** 2).sum(-1) / n_

    while len(n) > (target_k or 1):
        cost_sep = sse(n[:-1], s1[:-1], s2[:-1]) + sse(n[1:], s1[1:], s2[1:])
        cost_mrg = sse(n[:-1] + n[1:], s1[:-1] + s1[1:], s2[:-1] + s2[1:])
        gain = slot_bits - c * (cost_mrg - cost_sep)
        i = int(np.argmax(gain))
        if target_k is None and gain[i] <= 0:
            break
        n[i] += n[i + 1]
        s1[i] += s1[i + 1]
        s2[i] += s2[i + 1]
        n = np.delete(n, i + 1)
        s1 = np.delete(s1, i + 1, axis=0)
        s2 = np.delete(s2, i + 1)
        del starts[i + 1]
    return np.array(starts)


def boundary_f1(pred_starts, true_tr, tol):
    pred = set(int(p) for p in pred_starts if p > 0)
    true = set(np.where(true_tr)[0].tolist())
    if not pred or not true:
        return 0.0, 0.0, 0.0
    hit_p = sum(any(abs(p - t) <= tol for t in true) for p in pred)
    hit_t = sum(any(abs(p - t) <= tol for p in pred) for t in true)
    prec, rec = hit_p / len(pred), hit_t / len(true)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def purity(starts, labels):
    """Fraction of scored windows whose label equals the majority label of their segment."""
    ends = np.r_[starts[1:], len(labels)]
    good = tot = 0
    for a, b in zip(starts, ends):
        lab = labels[a:b]
        lab = lab[np.isin(lab, SCORED_STAGES)]
        if len(lab):
            good += np.bincount(lab).max()
            tot += len(lab)
    return good / max(tot, 1)


def estimate_sigma2(train_z):
    """Label-free noise level: median half squared step between consecutive windows, per dim."""
    d = np.concatenate([((z[1:] - z[:-1]) ** 2).mean(1) for z in train_z])
    return float(np.median(d) / 2)


def experiment_c(nights, sigma2, bits_list, default_bits, tol, dim, seed=0):
    rng = np.random.default_rng(seed)
    res = {"sigma2": sigma2, "by_bits": {}, "segments": {}, "growth": {}}
    for bits in bits_list:
        slot_bits = bits * dim
        f1s, precs, recs, purs, nseg, ntrue, unif_f1, unif_pur = [], [], [], [], [], [], [], []
        for nid, d in nights.items():
            lab = d["labels"].astype(int)
            starts = mdl_merge(d["z"], sigma2, slot_bits)
            tr = transitions(lab)
            p, r, f = boundary_f1(starts, tr, tol)
            precs.append(p); recs.append(r); f1s.append(f)
            purs.append(purity(starts, lab))
            nseg.append(len(starts)); ntrue.append(int(tr.sum()) + 1)
            # same number of segments, placed uniformly / at random
            u = np.unique(np.linspace(0, len(lab), len(starts), endpoint=False).astype(int))
            unif_f1.append(boundary_f1(u, tr, tol)[2]); unif_pur.append(purity(u, lab))
            if bits == default_bits:
                res["segments"][nid] = starts.tolist()
        res["by_bits"][bits] = {
            "f1": float(np.mean(f1s)), "precision": float(np.mean(precs)), "recall": float(np.mean(recs)),
            "purity": float(np.mean(purs)), "n_segments": float(np.mean(nseg)), "n_true_runs": float(np.mean(ntrue)),
            "uniform_f1": float(np.mean(unif_f1)), "uniform_purity": float(np.mean(unif_pur)),
        }

    # growth: number of slots kept as the night goes on (prefixes, default precision)
    slot_bits = default_bits * dim
    for nid, d in nights.items():
        T = len(d["labels"])
        hours, segs = [], []
        for h in np.arange(1, T * 30 / 3600 + 1e-9, 0.5):
            t = min(T, int(h * 120))
            hours.append(float(h)); segs.append(int(len(mdl_merge(d["z"][:t], sigma2, slot_bits))))
        res["growth"][nid] = {"hours": hours, "segments": segs}
    return res

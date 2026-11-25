"""JEPA-style latent predictor and surprise.

The predictor reads the latents of the previous ``context`` windows and predicts
the latent of the next window (the full vector). It is trained on training
nights without any label. Surprise at window t is the squared distance between
the predicted and the actual latent, averaged over dimensions (plain JEPA, no
predicted uncertainty in this first version).

The targets come from the frozen encoder, so they cannot collapse.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class LatentSpace:
    """Standardize, then PCA (optionally whitened), fitted on training nights only.

    Without whitening the leading components keep their larger variance, so
    distances are dominated by the main structure rather than by noise dims.
    The result is scaled to unit average variance per dim, so losses stay comparable.
    """

    def __init__(self, dim, seed=0, whiten=False):
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=dim, whiten=whiten, random_state=seed)
        self.whiten = whiten
        self.scale = 1.0

    def fit(self, embs):
        x = np.concatenate(embs)
        self.pca.n_components = min(self.pca.n_components, x.shape[1])
        y = self.pca.fit_transform(self.scaler.fit_transform(x))
        if not self.whiten:
            self.scale = float(np.sqrt((y ** 2).mean()))
        return self

    def __call__(self, emb):
        return (self.pca.transform(self.scaler.transform(emb)) / self.scale).astype(np.float32)

    @property
    def explained(self):
        return float(self.pca.explained_variance_ratio_.sum())


def sinusoidal(L, d, device):
    pos = torch.arange(L, device=device, dtype=torch.float32)[:, None]
    i = torch.arange(0, d, 2, device=device, dtype=torch.float32)
    ang = pos / (10000 ** (i / d))
    pe = torch.zeros(L, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(ang), torch.cos(ang)
    return pe


class Predictor(nn.Module):
    """Causal transformer: the output at position i predicts the latent at position i+1.

    Positions use a sinusoidal encoding, so any length works: with context = 0 the
    predictor reads the whole past of the night (position = windows since start).
    """

    def __init__(self, dim, d_model=128, n_layers=4, n_heads=4, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(dim, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, n_layers)
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, dim))
        self.d_model = d_model

    def forward(self, x):
        L = x.shape[1]
        h = self.inp(x) + sinusoidal(L, self.d_model, x.device)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), 1)
        return self.out(self.body(h, mask=causal))


def _batch(seqs, n, context, rng, device):
    """Training batch and loss mask.

    context > 0: random crops of context+1 windows.
    context = 0: whole nights from their start, padded at the END (causal attention
    never looks forward, so padding cannot affect real positions; it is masked in the loss).
    """
    if context > 0:
        L = context + 1
        out = []
        for _ in range(n):
            z = seqs[rng.integers(len(seqs))]
            s = rng.integers(0, len(z) - L + 1)
            out.append(z[s:s + L])
        x = torch.from_numpy(np.stack(out)).to(device)
        return x, torch.ones(x.shape[0], x.shape[1] - 1, device=device)
    picks = [seqs[i] for i in rng.integers(0, len(seqs), n)]
    T = max(len(z) for z in picks)
    x = np.zeros((n, T, picks[0].shape[1]), dtype=np.float32)
    m = np.zeros((n, T - 1), dtype=np.float32)
    for i, z in enumerate(picks):
        x[i, :len(z)] = z
        m[i, :len(z) - 1] = 1
    return torch.from_numpy(x).to(device), torch.from_numpy(m).to(device)


def _loss(model, x, m):
    err = ((model(x[:, :-1]) - x[:, 1:]) ** 2).mean(-1)
    return (err * m).sum() / m.sum()


def train_predictor(cfg, train_z, val_z, device, log_every=100):
    """train_z, val_z: lists of (T, dim) arrays. Returns model and loss history."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dim = train_z[0].shape[1]
    model = Predictor(dim, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps)
    n_batch = cfg.train_batch if cfg.context > 0 else cfg.nights_per_batch
    n_val = 256 if cfg.context > 0 else len(val_z)

    # reference errors on the validation nights: predicting the mean latent, or the previous window
    vz = np.concatenate([z[1:] for z in val_z])
    vprev = np.concatenate([z[:-1] for z in val_z])
    mean_z = np.concatenate(train_z).mean(0)
    hist = {"step": [], "train": [], "val": [],
            "ref_mean": float(((vz - mean_z) ** 2).mean()),
            "ref_previous": float(((vz - vprev) ** 2).mean())}
    best, best_state = np.inf, None
    for step in range(1, cfg.steps + 1):
        model.train()
        x, m = _batch(train_z, n_batch, cfg.context, rng, device)
        loss = _loss(model, x, m)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % log_every == 0 or step == cfg.steps:
            model.eval()
            with torch.no_grad():
                vl = _loss(model, *_batch(val_z, n_val, cfg.context, rng, device)).item()
            hist["step"].append(step)
            hist["train"].append(loss.item())
            hist["val"].append(vl)
            if vl < best:  # early stopping: keep the best validation checkpoint
                best = vl
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                hist["best_step"] = step
            if step % (log_every * 5) == 0 or step == cfg.steps:
                print(f"[predictor] step {step}: train {loss.item():.4f}  val {vl:.4f}")
    model.load_state_dict(best_state)
    hist["best_val"] = float(best)
    print(f"[predictor] best validation {best:.4f} at step {hist['best_step']} | "
          f"predict-mean {hist['ref_mean']:.4f} | predict-previous {hist['ref_previous']:.4f}")
    return model, hist


@torch.no_grad()
def surprise(model, z, context, device, batch_size=512):
    """Surprise for every window of one night: s[t] = mean_d (z_hat[t] - z[t])^2. s[0] = nan."""
    model.eval()
    T, dim = z.shape
    s = np.full(T, np.nan, dtype=np.float32)
    zt = torch.from_numpy(z).to(device)
    if context <= 0:  # whole past: one causal pass over the night
        pred = model(zt[None])[0]
        s[1:] = ((pred[:-1] - zt[1:]) ** 2).mean(1).cpu().numpy()
        return s
    # Windows near the start have less than `context` history: the missing part is
    # filled by repeating the first window (edge padding). This avoids attention
    # padding masks, which combined with the causal mask can produce NaNs.
    for start in range(1, T, batch_size):
        ts = list(range(start, min(T, start + batch_size)))
        x = torch.empty(len(ts), context, dim, device=device)
        for i, t in enumerate(ts):
            c = zt[max(0, t - context):t]
            x[i, context - len(c):] = c
            x[i, :context - len(c)] = c[0]
        pred = model(x)[:, -1]
        s[ts] = ((pred - zt[ts]) ** 2).mean(1).cpu().numpy()
    return s


def relative(s, window):
    """Score minus the median of the previous `window` windows (causal): removes the
    stage-dependent level and keeps the local jump."""
    out = np.full_like(s, np.nan)
    for t in range(1, len(s)):
        past = s[max(1, t - window):t]
        past = past[np.isfinite(past)]
        if len(past) and np.isfinite(s[t]):
            out[t] = s[t] - np.median(past)
    return out


def persistence(z):
    """Local novelty control: distance from the previous window (prediction 'nothing changes')."""
    s = np.full(len(z), np.nan, dtype=np.float32)
    s[1:] = ((z[1:] - z[:-1]) ** 2).mean(1)
    return s

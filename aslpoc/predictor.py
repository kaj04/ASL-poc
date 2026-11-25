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
    """Standardize, then whitened PCA, fitted on training nights only."""

    def __init__(self, dim, seed=0):
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=dim, whiten=True, random_state=seed)

    def fit(self, embs):
        x = np.concatenate(embs)
        self.pca.n_components = min(self.pca.n_components, x.shape[1])
        self.pca.fit(self.scaler.fit_transform(x))
        return self

    def __call__(self, emb):
        return self.pca.transform(self.scaler.transform(emb)).astype(np.float32)

    @property
    def explained(self):
        return float(self.pca.explained_variance_ratio_.sum())


class Predictor(nn.Module):
    def __init__(self, dim, d_model=128, n_layers=4, n_heads=4, context=60, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, context, d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, n_layers)
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, dim))
        self.context = context

    def forward(self, x, pad_mask=None):
        """x: (B, L, dim) with L <= context. Output at position i predicts element i+1."""
        L = x.shape[1]
        h = self.inp(x) + self.pos[:, -L:]
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), 1)
        h = self.body(h, mask=causal, src_key_padding_mask=pad_mask)
        return self.out(h)


def train_predictor(cfg, train_z, val_z, device, log_every=100):
    """train_z, val_z: lists of (T, dim) arrays. Returns model and loss history."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dim = train_z[0].shape[1]
    model = Predictor(dim, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.context, cfg.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps)
    L = cfg.context + 1

    def batch(seqs, n):
        out = []
        for _ in range(n):
            z = seqs[rng.integers(len(seqs))]
            s = rng.integers(0, len(z) - L + 1)
            out.append(z[s:s + L])
        return torch.from_numpy(np.stack(out)).to(device)

    hist = {"step": [], "train": [], "val": []}
    for step in range(1, cfg.steps + 1):
        model.train()
        b = batch(train_z, cfg.train_batch)
        loss = ((model(b[:, :-1]) - b[:, 1:]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % log_every == 0 or step == cfg.steps:
            model.eval()
            with torch.no_grad():
                vb = batch(val_z, 256)
                vl = ((model(vb[:, :-1]) - vb[:, 1:]) ** 2).mean().item()
            hist["step"].append(step)
            hist["train"].append(loss.item())
            hist["val"].append(vl)
            if step % (log_every * 5) == 0 or step == cfg.steps:
                print(f"[predictor] step {step}: train {loss.item():.4f}  val {vl:.4f}")
    return model, hist


@torch.no_grad()
def surprise(model, z, context, device, batch_size=512):
    """Surprise for every window of one night: s[t] = mean_d (z_hat[t] - z[t])^2. s[0] = nan."""
    model.eval()
    T, dim = z.shape
    s = np.full(T, np.nan, dtype=np.float32)
    zt = torch.from_numpy(z).to(device)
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


def persistence(z):
    """Local novelty control: distance from the previous window (prediction 'nothing changes')."""
    s = np.full(len(z), np.nan, dtype=np.float32)
    s[1:] = ((z[1:] - z[:-1]) ** 2).mean(1)
    return s

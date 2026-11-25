"""Frozen encoder: one latent vector per 30 s window.

MOMENT (Goswami et al., ICML 2024) takes 512 samples. A 30 s window at 100 Hz
has 3000 samples, so each window is cut into 5 s chunks (500 samples, left
padded to 512 and masked); the chunk embeddings are averaged. This keeps the
full sampling rate (sleep spindles, beta) instead of squeezing 30 s into 512
points.

MOMENT normalizes each input (RevIN), which removes amplitude. Amplitude matters
for sleep (slow waves in N3 are large), so with ``add_scale`` the log standard
deviation of each chunk is appended to the embedding.
"""
import os
import threading
import numpy as np

from .data import load_cached

SEQ_LEN = 512


def _chunks(windows, chunk):
    n, length = windows.shape
    k = length // chunk
    c = windows[:, : k * chunk].reshape(n * k, chunk)
    return c, k


def scale_features(windows, chunk):
    c, k = _chunks(windows, chunk)
    s = np.log(c.std(axis=1) + 1e-3).reshape(-1, k)
    return np.stack([s.mean(1), s.std(1)], axis=1).astype(np.float32)


# ---------------------------------------------------------------- MOMENT
def load_moment(size, device):
    import torch
    from momentfm import MOMENTPipeline
    model = MOMENTPipeline.from_pretrained(
        f"AutonLab/MOMENT-1-{size}",
        model_kwargs={"task_name": "embedding"},
    )
    model.init()
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def moment_embed(model, windows, chunk, batch_size, device):
    import torch
    c, k = _chunks(windows, chunk)
    x = np.zeros((len(c), SEQ_LEN), dtype=np.float32)
    x[:, SEQ_LEN - chunk:] = c                     # left padding
    mask = np.zeros((len(c), SEQ_LEN), dtype=np.float32)
    mask[:, SEQ_LEN - chunk:] = 1.0
    outs = []
    with torch.no_grad():                           # fp32: T5 is unstable in fp16
        for i in range(0, len(x), batch_size):
            xb = torch.from_numpy(x[i:i + batch_size]).unsqueeze(1).to(device)
            mb = torch.from_numpy(mask[i:i + batch_size]).to(device)
            out = model(x_enc=xb, input_mask=mb)
            outs.append(out.embeddings.float().cpu().numpy())
    emb = np.concatenate(outs).reshape(len(windows), k, -1).mean(1)
    return emb.astype(np.float32)


# ---------------------------------------------------------------- debug encoder
def debug_embed(windows, sfreq=100.0):
    """Log band powers. ONLY for fast local smoke tests of the pipeline, not for results."""
    f = np.fft.rfftfreq(windows.shape[1], 1 / sfreq)
    p = np.abs(np.fft.rfft(windows - windows.mean(1, keepdims=True), axis=1)) ** 2
    bands = [(0.5, 2), (2, 4), (4, 8), (8, 12), (12, 15), (15, 30), (30, 45)]
    feats = [np.log(p[:, (f >= a) & (f < b)].mean(1) + 1e-6) for a, b in bands]
    return np.stack(feats, 1).astype(np.float32)


# ---------------------------------------------------------------- driver
def _emb_path(cfg, nid):
    tag = f"moment-{cfg.moment_size}" if cfg.encoder == "moment" else "debug"
    d = os.path.join(cfg.cache_dir, f"emb_{tag}")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{nid}.npz")


def encode_all(cfg, nights):
    """Embed every night once (cached). Uses all visible GPUs in parallel."""
    todo = [n for n in nights if not os.path.exists(_emb_path(cfg, n))]
    chunk = cfg.chunk_sec * 100

    def save(nid, emb, windows):
        if cfg.add_scale:
            emb = np.concatenate([emb, scale_features(windows, chunk)], axis=1)
        np.savez_compressed(_emb_path(cfg, nid), emb=emb)

    if todo and cfg.encoder == "debug":
        for nid in todo:
            w, _ = load_cached(cfg, nid)
            save(nid, debug_embed(w), w)
    elif todo:
        import torch
        n_gpu = torch.cuda.device_count()
        devices = [f"cuda:{i}" for i in range(n_gpu)] or ["cpu"]
        if cfg.device:
            devices = [cfg.device]
        print(f"[encode] MOMENT-{cfg.moment_size} on {devices}, {len(todo)} nights")

        errors = []

        def worker(dev, part):
            try:
                model = load_moment(cfg.moment_size, dev)
                for nid in part:
                    w, _ = load_cached(cfg, nid)
                    save(nid, moment_embed(model, w, chunk, cfg.batch_size, dev), w)
                    print(f"[encode] {nid} done on {dev}")
            except Exception as e:  # surface errors from worker threads
                errors.append(e)

        parts = [todo[i::len(devices)] for i in range(len(devices))]
        threads = [threading.Thread(target=worker, args=(d, p)) for d, p in zip(devices, parts) if p]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]

    return {n: np.load(_emb_path(cfg, n))["emb"] for n in nights}

"""Configuration for the proof of concept.

Every option has a CLI flag in ``aslpoc.run``; the notebook builds the same
object directly.
"""
from dataclasses import dataclass, field, asdict
from typing import List, Optional


@dataclass
class Config:
    # paths
    data_dir: str = "data/raw"           # Sleep-EDF EDF files (downloaded by MNE)
    cache_dir: str = "data/cache"        # windows, labels, embeddings (npz)
    out_dir: str = "results"             # figures, results.json, summary.md
    run_name: str = "poc"

    # data
    n_subjects: int = 20                 # first N Sleep-EDF (sleep-cassette) subjects, 2 nights each
    channel: str = "EEG Fpz-Cz"          # single EEG channel, 100 Hz
    wake_margin_min: int = 30            # wake kept before sleep onset and after final awakening
    test_fraction: float = 0.3           # fraction of subjects held out (split by subject)

    # encoder (frozen)
    encoder: str = "moment"              # "moment" (real run) or "debug" (fast local smoke test only)
    moment_size: str = "large"           # small | base | large
    chunk_sec: int = 5                   # each 30 s window is cut into 5 s chunks (500 samples)
    batch_size: int = 128
    add_scale: bool = True               # MOMENT normalizes every input (RevIN): re-attach log amplitude

    # latent space for prediction
    pca_dim: int = 32                    # PCA, fitted on training nights only
    whiten: bool = False                 # whitening gives noise dims the same weight as signal dims (v1 problem)

    # JEPA-style predictor
    context: int = 0                     # 0 = whole past of the night; N > 0 = last N windows only (60 = 30 min)
    nights_per_batch: int = 8            # training batch when context = 0 (whole nights)
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    dropout: float = 0.1
    steps: int = 2000                    # the best validation checkpoint is kept (early stopping)
    lr: float = 3e-4
    train_batch: int = 64

    # experiments
    budgets: List[float] = field(default_factory=lambda: [0.01, 0.02, 0.05, 0.1, 0.2, 0.3])
    peri_window: int = 10                # windows before/after each transition in the peri-event plot
    rel_window: int = 20                 # relative score = score - median of the previous N windows (20 = 10 min)
    major_stable: int = 6                # a "major" change has >= N stable windows before and after (6 = 3 min)
    boundary_tol: int = 1                # tolerance (windows) when matching boundaries
    mdl_bits_per_dim: List[int] = field(default_factory=lambda: [1, 2, 4, 8, 16])
    mdl_default_bits: int = 8            # coding precision used for the headline numbers

    seed: int = 0
    device: Optional[str] = None         # None = cuda if available

    def to_dict(self):
        return asdict(self)

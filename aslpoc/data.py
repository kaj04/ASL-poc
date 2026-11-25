"""Sleep-EDF (sleep-cassette) loading: one EEG channel cut into 30 s windows.

A "window" is the 30 s unit that sleep experts score (in sleep medicine it is
called an *epoch*; we avoid that word to not confuse it with training epochs).
Each window gets one label from the hypnogram.
"""
import os
import glob
import numpy as np

WIN_SEC = 30

# hypnogram annotation -> label
STAGE_MAP = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,   # R&K stage 4 merged into N3 (AASM convention)
    "Sleep stage R": 4,
    "Movement time": 5,
    "Sleep stage ?": -1,
}
STAGE_NAMES = ["W", "N1", "N2", "N3", "REM", "MOVE"]
SLEEP_STAGES = (1, 2, 3, 4)      # used to find sleep onset / final awakening
SCORED_STAGES = (0, 1, 2, 3, 4)  # the five sleep stages (MOVE and unknown excluded)


def night_id(psg_path):
    """'SC4012E0-PSG.edf' -> 'SC4012' (subject 01, night 2)."""
    return os.path.basename(psg_path)[:6]


def subject_of(nid):
    return int(nid[3:5])


S3 = "https://physionet-open.s3.amazonaws.com"
S3_PREFIX = "sleep-edfx/1.0.0/sleep-cassette/"


def fetch(n_subjects, data_dir, workers=8):
    """Download (or reuse) the first n_subjects of Sleep-EDF sleep-cassette, both nights.

    Uses PhysioNet's official AWS mirror with parallel downloads (much faster than
    physionet.org); falls back to MNE's downloader if the mirror is unreachable.
    """
    try:
        return fetch_s3(n_subjects, data_dir, workers)
    except Exception as e:
        print(f"[data] S3 mirror failed ({e}); falling back to physionet.org via MNE (slow)")
        return fetch_mne(n_subjects, data_dir)


def fetch_s3(n_subjects, data_dir, workers=8):
    import re
    import time
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(data_dir, exist_ok=True)
    listing = urllib.request.urlopen(f"{S3}/?list-type=2&prefix={S3_PREFIX}", timeout=60).read().decode()
    files = dict(re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", listing))
    nights = {}
    for key, size in files.items():
        name = os.path.basename(key)
        if not name.endswith(".edf") or subject_of(name[:6]) >= n_subjects:
            continue
        kind = "psg" if name.endswith("-PSG.edf") else "hyp"
        nights.setdefault(name[:6], {})[kind] = (key, int(size))

    todo = []
    for nid, d in nights.items():
        for key, size in d.values():
            path = os.path.join(data_dir, os.path.basename(key))
            if not (os.path.exists(path) and os.path.getsize(path) == size):
                todo.append((key, path))

    def get(item):
        key, path = item
        for attempt in range(3):
            try:
                urllib.request.urlretrieve(f"{S3}/{key}", path + ".part")
                os.replace(path + ".part", path)
                return
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2)

    t0 = time.time()
    if todo:
        print(f"[data] downloading {len(todo)} files from the PhysioNet AWS mirror ({workers} in parallel)")
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(get, todo))
        print(f"[data] download done in {time.time() - t0:.0f} s")
    pairs = []
    for nid, d in sorted(nights.items()):
        if "psg" in d and "hyp" in d:
            pairs.append((os.path.join(data_dir, os.path.basename(d["psg"][0])),
                          os.path.join(data_dir, os.path.basename(d["hyp"][0]))))
    return pairs


def fetch_mne(n_subjects, data_dir):
    from mne.datasets.sleep_physionet.age import fetch_data
    os.makedirs(data_dir, exist_ok=True)
    subjects = list(range(n_subjects))
    try:
        pairs = fetch_data(subjects=subjects, recording=[1, 2], path=data_dir, on_missing="warn")
    except TypeError:  # older MNE without on_missing
        pairs = []
        for s in subjects:
            for r in (1, 2):
                try:
                    pairs += fetch_data(subjects=[s], recording=[r], path=data_dir)
                except Exception as e:  # some subjects miss one night
                    print(f"[data] skip subject {s} night {r}: {e}")
    return [(p[0], p[1]) for p in pairs]


def load_night(psg_path, hyp_path, channel="EEG Fpz-Cz", wake_margin_min=30):
    """Return windows (n, 3000) in microvolts and labels (n,), cropped to the sleep period +- margin."""
    import mne
    raw = mne.io.read_raw_edf(psg_path, include=[channel], preload=True, verbose="error")
    sfreq = raw.info["sfreq"]
    win = int(round(WIN_SEC * sfreq))
    x = raw.get_data()[0].astype(np.float32) * 1e6
    n_win = len(x) // win

    labels = np.full(n_win, -1, dtype=np.int8)
    ann = mne.read_annotations(hyp_path)
    for onset, dur, desc in zip(ann.onset, ann.duration, ann.description):
        code = STAGE_MAP.get(desc, -1)
        i0 = int(round(onset / WIN_SEC))
        i1 = int(round((onset + dur) / WIN_SEC))
        labels[max(i0, 0):min(i1, n_win)] = code

    sleep_idx = np.where(np.isin(labels, SLEEP_STAGES))[0]
    if len(sleep_idx) == 0:
        raise ValueError(f"no sleep found in {psg_path}")
    margin = wake_margin_min * 60 // WIN_SEC
    start = max(0, sleep_idx[0] - margin)
    end = min(n_win, sleep_idx[-1] + margin + 1)

    windows = x[: n_win * win].reshape(n_win, win)[start:end]
    return windows, labels[start:end], float(sfreq)


def prepare(cfg):
    """Download, cut and cache every night. Returns the list of night ids."""
    out = os.path.join(cfg.cache_dir, "nights")
    os.makedirs(out, exist_ok=True)
    pairs = fetch(cfg.n_subjects, cfg.data_dir)
    nights = []
    for psg, hyp in sorted(pairs):
        nid = night_id(psg)
        path = os.path.join(out, f"{nid}.npz")
        if not os.path.exists(path):
            windows, labels, sfreq = load_night(psg, hyp, cfg.channel, cfg.wake_margin_min)
            np.savez_compressed(path, windows=windows.astype(np.float32), labels=labels, sfreq=sfreq)
            print(f"[data] {nid}: {len(labels)} windows ({len(labels) * WIN_SEC / 3600:.1f} h)")
        nights.append(nid)
    return nights


def cached_nights(cfg):
    return sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(cfg.cache_dir, "nights", "*.npz")))


def load_cached(cfg, nid):
    d = np.load(os.path.join(cfg.cache_dir, "nights", f"{nid}.npz"))
    return d["windows"], d["labels"]


def split_by_subject(nights, test_fraction, seed=0):
    """Train/test split by subject, so no person appears in both."""
    subjects = sorted({subject_of(n) for n in nights})
    rng = np.random.default_rng(seed)
    rng.shuffle(subjects)
    n_test = max(1, int(round(len(subjects) * test_fraction)))
    test_s = set(subjects[:n_test])
    train = [n for n in nights if subject_of(n) not in test_s]
    test = [n for n in nights if subject_of(n) in test_s]
    return train, test

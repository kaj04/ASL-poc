# ASL-poc

Proof of concept for the thesis exposé *Efficient Memory for Long Time Series in TSLMs*:
**does surprise tell a time-series memory what to keep and when to merge?**

## Setup

- **Data:** Sleep-EDF Expanded, sleep-cassette ([PhysioNet](https://physionet.org/content/sleep-edfx/)), downloaded in parallel from PhysioNet's AWS mirror (fallback: MNE).
  One EEG channel (Fpz-Cz, 100 Hz), cut into 30 s windows. Each window has an expert label
  (W, N1, N2, N3, REM, movement). Recordings are cropped to the sleep period plus 30 min of wake on each side.
- **Encoder (frozen):** [MOMENT](https://github.com/moment-timeseries-foundation-model/moment) (`AutonLab/MOMENT-1-large`).
  Each 30 s window is cut into six 5 s chunks (500 samples, padded to 512 and masked); chunk embeddings are averaged.
  MOMENT normalizes every input, so the log amplitude of the window is appended (`--no-scale` to disable).
- **Latent space:** standardization + whitened PCA (64 dims), fitted on training nights only.
- **Predictor (JEPA-style):** a small causal transformer reads all previous latents of the night (`--context N` to limit it to the last N windows) and predicts the next one.
  Trained on training nights **without labels**. Surprise = squared distance between predicted and actual latent.
- **Control:** *persistence*, the distance from the previous window. If surprise does not beat it,
  the predictor's context adds nothing beyond local novelty.
- **Split:** by subject (no person in both train and test).

## Experiments

| | Question | Output |
|---|---|---|
| A | Does surprise peak at stage changes? Are movement artifacts surprising? | AUROC overall and per transition type, peri-event curve, interactive night viewer |
| B | With a memory of k slots (each = mean latent of a stretch), which rule for placing slot boundaries preserves most of the night? | accuracy and Cohen's kappa vs budget for merge, surprise cuts, persistence cuts, uniform, random |
| C | When to merge: greedy minimum-description-length merging. Do boundaries match stage changes? | boundary F1 and purity vs uniform, slots vs coding precision, memory growth over the night |

Labels are used only for evaluation and for the linear probe in B, never to train the predictor or to decide what to keep or merge.

## Run on Kaggle

1. Create a fine-grained GitHub token with **read-only Contents** access to this repository only.
2. In Kaggle: *Add-ons -> Secrets*, add it as `GITHUB_TOKEN`.
3. Import `notebooks/kaggle_poc.ipynb`. In the notebook settings: **Internet on**, **Accelerator GPU T4 x2**.
4. Run all cells. To get new code later, re-run only the first cell (it fetches the latest commit).

The first run downloads the data and computes embeddings (the slow part, cached in `/kaggle/working/cache`).

## Run locally

```bash
pip install -e .
# MOMENT from GitHub, without its pinned dependencies (the PyPI wheel would downgrade torch/numpy):
pip install --no-deps "git+https://github.com/moment-timeseries-foundation-model/moment.git@38f7310ad594100747ca2a8357e9c7ca7d323e0e"
python -m aslpoc.run --n-subjects 20 --moment-size large --steps 3000
# quick pipeline check without MOMENT (not for results):
python -m aslpoc.run --n-subjects 3 --encoder debug --pca-dim 8 --context 20 --steps 200
```

Outputs go to `results/<run-name>/`: `summary.md`, `results.json` and the figures.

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

# PhysioNet 90% Benchmark: HyFAD vs. CSDI vs. LSCD (Table 9 Reproduction)

Reproducible PyTorch benchmark comparing **HyFAD** (`arXiv:2606.05239`), **CSDI** (`arXiv:2107.03502`), and **LSCD** (`arXiv:2506.17039`, ICML 2025) on **PhysioNet 2012 with 90% of observed values held out as targets** over **5 runs**, reproducing **Table 9 (Appendix A.13.3, page 21)** of the HyFAD paper.

## Target Environment

Designed and configured for a GPU machine with:
- **PyTorch**: `2.7.1+cu118` (CUDA 11.8)
- **Python**: `3.10+`

Install the non-PyTorch dependencies without overwriting your existing `torch==2.7.1+cu118` installation:

```bash
pip install -r requirements.txt
```

*(If you ever need to install PyTorch 2.7.1+cu118 from scratch: `pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118`)*

---

## Quickstart: Single Script for the Whole Experiment

[`run_table9_experiment.py`](run_table9_experiment.py) is a **single, self-contained script** that handles everything end-to-end:
1. Automatically downloads & extracts PhysioNet 2012 (`set-a.tar.gz`) into `./data/physio/set-a` (if not already present).
2. Builds and caches the deterministic 90% held-out masks and verifies identical `mask_sha256` fingerprints across **HyFAD**, **CSDI**, and **LSCD** in every run.
3. Trains and evaluates all three models over **5 runs** (`nsample=100`), logging wall-clock training & evaluation times.
4. Writes `results.json`, `per_run_results.csv`, and `table9_summary.md` (mean ± std, 95% CI, paired two-sided t-test p-values, per-run values, and timing).

### Run the Full 5-Run Table 9 Experiment (One Command)

```bash
python run_table9_experiment.py
```

### Common Options

- **Include the $\lambda = 0.25$ vs $\lambda = 0.75$ comparison on identical masks**:
  ```bash
  python run_table9_experiment.py --models hyfad hyfad_l025 csdi lscd --output-dir results/physionet_90_lambda_check
  ```
- **5-seed protocol on fold 0 instead of 5-fold CV**:
  ```bash
  python run_table9_experiment.py --run-mode seeds --seed 1 --fold 0 --output-dir results/physionet_90_5seeds
  ```
- **Select a specific GPU or skip download (if PhysioNet is already in `./data/physio/set-a`)**:
  ```bash
  python run_table9_experiment.py --device cuda:0 --no-download --num-workers 2
  ```

---

## Paper Claim (Table 9, PhysioNet 90%)

| Model | RMSE Mean (Std) | MAE Mean (Std) |
|---|---|---|
| **HyFAD** | `0.782 (0.028)` | `0.448 (0.003)` |
| **LSCD** | `0.845 (0.000)` | `0.492 (0.000)` |
| **CSDI** | `0.851 (0.000)` | `0.492 (0.0005)` |

## Resolution of the HyFAD $\lambda$ Discrepancy

- In **Section 3.1.1 (Eq. 5–9)** of the HyFAD paper, $\sqrt{\lambda}$ scales the **time-domain** noise and $\sqrt{1-\lambda}$ scales the **frequency-domain** noise.
- **Section 4.2 & Table 2** report that **$\lambda = 0.75$** (time-dominant) yields the Table 1 / Table 9 result (`MAE 0.448`, `RMSE 0.782`), whereas $\lambda = 0.25$ degrades performance (`MAE 0.489`, `RMSE 0.840`).
- In the official repository [`hongfangao/HyFAD`](https://github.com/hongfangao/HyFAD), `main_model_update.py` maps `self.lambda_mix` directly to $\lambda$ (`sqrt(lambda_mix)` on time noise, `sqrt(1 - lambda_mix)` on frequency noise), **but `config/base.yaml` ships with `lambda_mix: 0.25`**.
- **Resolution**: `run_table9_experiment.py` (and `configs/hyfad.yaml`) defaults HyFAD to **`lambda_mix = 0.75`** to match the paper. Passing `--models hyfad hyfad_l025 csdi lscd` runs both `0.75` and `0.25` side-by-side on identical masks.

## Corrections to Upstream / Sample Library Usage

1. **HyFAD**: Upstream uses `main_model_update.py` (`CD2_Physio`), `diff_models_adaptive.py` (`diff_CD2` + `FreqThresholdSelectiveDiffusionEmbedding`), and `fourier.py` (`dft_unitary` / `idft_unitary`), not `CSDI_Physio`.
2. **LSCD**: The official `asztr/LombScargle` package only publishes the differentiable Lomb-Scargle periodogram layer. This repository implements the full LSCD imputation model faithful to Fons et al. (ICML 2025): CSDI backbone + differentiable masked Lomb-Scargle conditioning + 2-layer Attention-Based Spectrum Encoder ($\mathcal{E}_{\text{spec}}$) + Stage-2 Spectral Consistency Loss ($\mathcal{L}_{\text{SCons}}$) refinement.

## Outputs

After running `python run_table9_experiment.py`, results are saved to `./results/physionet_90/`:
- `table9_summary.md` — Markdown report formatted to match Table 9 (mean, std, 95% CI, paired p-values, per-run table, timing)
- `per_run_results.csv` — Per-run MAE, RMSE, mask SHA-256, and train/eval/total wall-clock times
- `results.json` — Full structured metadata, summary stats, and per-run records
- `checkpoints/` — Saved `model_best.pth` and `model_final.pth` per run and model

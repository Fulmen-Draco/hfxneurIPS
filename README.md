# PhysioNet 90% Benchmark: HyFAD vs. CSDI vs. LSCD (Table 9 Reproduction)

Reproducible PyTorch benchmark comparing **HyFAD** (`arXiv:2606.05239`), **CSDI** (`arXiv:2107.03502`), and **LSCD** (`arXiv:2506.17039`, ICML 2025) on **PhysioNet 2012 with 90% of observed values held out as targets** over **5 runs**, reproducing **Table 9 (Appendix A.13.3, page 21)** of the HyFAD paper.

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
- **Resolution**: `configs/hyfad.yaml` sets `lambda_mix: 0.75` by default to match the paper. To compare both values on identical masks, pass `--models hyfad hyfad_l025 csdi lscd` (which also runs `configs/hyfad_lambda025.yaml`).

## Corrections to Upstream / Sample Library Usage

1. **HyFAD**: Upstream uses `main_model_update.py` (`CD2_Physio`), `diff_models_adaptive.py` (`diff_CD2` + `FreqThresholdSelectiveDiffusionEmbedding`), and `fourier.py` (`dft_unitary` / `idft_unitary`), not `CSDI_Physio`.
2. **LSCD**: The official `asztr/LombScargle` package only publishes the differentiable Lomb-Scargle periodogram layer. This repository implements the full LSCD imputation model (`models/lscd/`) faithful to Fons et al. (ICML 2025): CSDI backbone + differentiable masked Lomb-Scargle conditioning + 2-layer Attention-Based Spectrum Encoder ($\mathcal{E}_{\text{spec}}$) + Stage-2 Spectral Consistency Loss ($\mathcal{L}_{\text{SCons}}$) refinement.

## Setup

```bash
pip install -r requirements.txt
python data/download_physio.py --data-dir ./data
```

## Running the 5-Run Table 9 Benchmark

### Standard 5-fold CV (CSDI / HyFAD protocol, identical 90% masks)
```bash
python run_table9_physionet.py \
  --models hyfad csdi lscd \
  --missing-ratio 0.9 \
  --runs 5 \
  --run-mode folds \
  --seed 1 \
  --nsample 100 \
  --device cuda:0 \
  --output-dir results/physionet_90
```

### Include HyFAD $\lambda = 0.25$ vs $\lambda = 0.75$ Comparison
```bash
python run_table9_physionet.py \
  --models hyfad hyfad_l025 csdi lscd \
  --missing-ratio 0.9 \
  --runs 5 \
  --run-mode folds \
  --nsample 100 \
  --device cuda:0 \
  --output-dir results/physionet_90_lambda_check
```

### 5-Seed Protocol on Fold 0 (Alternative)
```bash
python run_table9_physionet.py \
  --models hyfad csdi lscd \
  --missing-ratio 0.9 \
  --runs 5 \
  --run-mode seeds \
  --seed 1 \
  --fold 0 \
  --nsample 100 \
  --device cuda:0 \
  --output-dir results/physionet_90_5seeds
```

## Outputs

Each run verifies that all models share the exact same test-set mask fingerprint (`mask_sha256`) and writes:
- `results.json` — full metadata, per-run metrics/timings, mean/std/95% CI, paired t-test p-values
- `per_run_results.csv` — per-run MAE, RMSE, CRPS, train/eval/total wall-clock times
- `table9_summary.md` — Markdown report formatted to match Table 9

## Verification (Smoke Tests)

```bash
pytest -v tests/test_smoke.py
```

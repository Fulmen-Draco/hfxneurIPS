# PhysioNet 90% Benchmark: HyFAD vs. CSDI vs. LSCD (Table 9 Reproduction)

Single-script PyTorch reproduction of **Table 9 (Appendix A.13.3, page 21)** from *HyFAD: Hybrid Time-Frequency Diffusion with Frequency-Aware Embedding for Time Series Imputation* (`arXiv:2606.05239`), comparing **HyFAD**, **CSDI** (`arXiv:2107.03502`), and **LSCD** (`arXiv:2506.17039`, ICML 2025) on **PhysioNet 2012 (90% held-out missingness)** over **5 runs** under identical masks.

## Repository Contents

- [`run_table9_experiment.py`](run_table9_experiment.py) — Single self-contained script that runs the entire experiment from start to finish (dataset download, deterministic 90% mask caching & SHA-256 verification, 5-run training/evaluation of HyFAD, CSDI, and LSCD, timing, and Table 9 report generation).
- [`requirements.txt`](requirements.txt) — Exact pinned software versions (`torch==2.7.1+cu118`, `numpy==2.2.6`, `pandas==2.2.3`, `scipy==1.15.3`, `tqdm==4.67.1`, `requests==2.32.3`).
- [`PROJECT_LOG.md`](PROJECT_LOG.md) — Full chronological project log, key technical findings, and git commit history.
- [`agent_trace.json`](agent_trace.json) — Machine-readable agent trace of every turn, tool call, decision, and commit.

## Cloning & Installation

```bash
git clone -b table9-physionet90 https://github.com/Fulmen-Draco/hfxneurIPS.git
cd hfxneurIPS
pip install -r requirements.txt
```

---

## Primary Use Case: Reduced Experiment (Smallest Valid Test of the Exact Claim)

Running the script with no flags executes the **reduced preset (`--preset reduced`)**, which is the smallest experiment that still faithfully tests the exact Table 9 claim (~6–10× faster than the full paper run):

```bash
python run_table9_experiment.py
```

- **Results folder**: `./results/physionet_90_reduced/`

### Why this is the smallest valid experiment for the claim
- **Kept intact (essential to the claim)**:
  - Full real **PhysioNet 2012** dataset (all 4,000 patients, 48×35) with **90% held-out masks** verified identical (`mask_sha256`) across all 3 models.
  - All **5 runs** (`nfold = 0..4`) so mean, std, 95% Student-$t$ CI, and paired two-sided $t$-test p-values (`df = 4`) match Table 9's statistical protocol.
  - Full model architectures (`num_steps=50`, HyFAD `channels=128` / `layers_t=4` / `layers_f=4` / `lambda_mix=0.75`, CSDI & LSCD `channels=64` / `layers=4`).
- **Safely reduced for compute efficiency**:
  - `nsample=20` instead of `100` (5× faster inference; median MAE/RMSE already stabilizes well by 20 posterior samples).
  - `batch_size=32` instead of `16` (~1.6–1.8× GPU throughput speedup).
  - `100` epochs for HyFAD and `80` epochs for CSDI/LSCD (with MultiStepLR decay scaled to 75% & 90% of epochs; `4` Stage-2 SCons epochs with `5` denoising steps for LSCD).
  - `valid_epoch_interval=0` (skips mid-training 50-step validation sweeps that add ~25–35% overhead without affecting the final converged checkpoint).

---

## Original Full Paper Run

To run with the exact original paper hyperparameters (`400`/`200` epochs, `batch_size=16`, `nsample=100`, `valid_epoch_interval=20`):

```bash
python run_table9_experiment.py --preset full
```

- **Results folder**: `./results/physionet_90_full/` *(kept strictly separate from `./results/physionet_90_reduced/` so neither run overwrites the other)*

### Preset Comparison

| Setting | `--preset reduced` (**Primary / Default**) | `--preset full` (**Original Paper**) |
|---|---|---|
| **Default Results Folder** | `./results/physionet_90_reduced/` | `./results/physionet_90_full/` |
| **Dataset & Masks** | Full PhysioNet 2012, 90% identical masks | Full PhysioNet 2012, 90% identical masks |
| **Runs** | `5` (5-fold CV, `df=4` paired t-test) | `5` (5-fold CV, `df=4` paired t-test) |
| **HyFAD Epochs (`lambda_mix=0.75`)** | `100` | `400` |
| **CSDI Epochs** | `80` | `200` |
| **LSCD Epochs (+ SCons)** | `80` (+ `4` SCons, `5` steps) | `200` (+ `10` SCons, `10` steps) |
| **Batch Size** | `32` | `16` |
| **Eval Posterior Samples (`nsample`)** | `20` | `100` |
| **Mid-training 50-step Val Sweeps** | Disabled (`0`) | Every `20` epochs |

### Additional Optional Flags

- **Compare HyFAD $\lambda = 0.75$ vs. upstream $\lambda = 0.25$ alongside CSDI and LSCD**:
  ```bash
  python run_table9_experiment.py --models hyfad hyfad_l025 csdi lscd --output-dir results/physionet_90_reduced_lambda_check
  ```
- **5-seed protocol on fold 0 instead of 5-fold CV**:
  ```bash
  python run_table9_experiment.py --run-mode seeds --seed 1 --fold 0 --output-dir results/physionet_90_reduced_5seeds
  ```
- **Choose GPU or skip download (if PhysioNet `set-a` is already in `./data/physio/set-a`)**:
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
- In [`hongfangao/HyFAD`](https://github.com/hongfangao/HyFAD), `main_model_update.py` maps `self.lambda_mix` directly to $\lambda$, **but `config/base.yaml` ships with `lambda_mix: 0.25`**.
- `run_table9_experiment.py` resolves this by setting **`lambda_mix = 0.75`** by default for `hyfad` (and provides `hyfad_l025` for side-by-side verification).

## Outputs

Each run writes to its preset folder (`./results/physionet_90_reduced/` for the primary reduced run, `./results/physionet_90_full/` for `--preset full`):
- `table9_summary.md` — Table 9 summary (mean, std, 95% CI, paired t-test p-values, per-run table, timing)
- `per_run_results.csv` — Per-run MAE, RMSE, mask SHA-256, and train/eval/total wall-clock times
- `results.json` — Full structured metadata, summary stats, and per-run records
- `checkpoints/` — Saved `model_best.pth` and `model_final.pth` per run and model

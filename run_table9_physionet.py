"""Main benchmark runner reproducing Table 9 (PhysioNet 90%, 5 runs) of HyFAD.

Compares HyFAD (lambda_mix=0.75 resolved), CSDI, and LSCD (and optionally
HyFAD with upstream lambda_mix=0.25) under IDENTICAL PhysioNet 90% masks over
five runs, reporting per-run MAE/RMSE, 95% CIs, paired t-test p-values, and
training/inference wall-clock timing.
"""

import argparse
import copy
import logging
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
import yaml

from data.dataset_physio import get_dataloader, get_synthetic_dataloader
from engine.evaluator import evaluate_model
from engine.stats import save_benchmark_reports
from engine.trainer import train_model
from models.csdi import CSDI_Physio
from models.hyfad import CD2_Physio
from models.lscd import LSCD_Physio


DEFAULT_CONFIGS: Dict[str, str] = {
    "hyfad": "configs/hyfad.yaml",
    "hyfad_l025": "configs/hyfad_lambda025.yaml",
    "csdi": "configs/csdi.yaml",
    "lscd": "configs/lscd.yaml",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        logging.warning("CUDA requested (%s) but unavailable; falling back to CPU.", requested)
        return torch.device("cpu")
    return torch.device(requested)


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_model(model_name: str, config: dict, device: torch.device, target_dim: int = 35):
    if model_name in ("hyfad", "hyfad_l025"):
        return CD2_Physio(config, device=device, target_dim=target_dim).to(device)
    if model_name == "csdi":
        return CSDI_Physio(config, device=device, target_dim=target_dim).to(device)
    if model_name == "lscd":
        return LSCD_Physio(config, device=device, target_dim=target_dim).to(device)
    raise ValueError(f"Unsupported model: {model_name}")


def build_run_schedule(
    runs: int, run_mode: str, base_seed: int, base_fold: int
) -> List[Tuple[int, int, int]]:
    """Return list of (run_id, fold, seed) tuples."""
    if run_mode == "folds":
        return [(i, (base_fold + i) % 5, base_seed) for i in range(runs)]
    if run_mode == "seeds":
        return [(i, base_fold, base_seed + i) for i in range(runs)]
    raise ValueError(f"Unknown run_mode: {run_mode}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce Table 9 (PhysioNet 90%) comparing HyFAD, CSDI, and LSCD."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["hyfad", "csdi", "lscd"],
        choices=list(DEFAULT_CONFIGS.keys()),
        help="Models to benchmark (use `hyfad_l025` to compare upstream lambda_mix=0.25).",
    )
    parser.add_argument("--missing-ratio", type=float, default=0.9)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument(
        "--run-mode",
        type=str,
        default="folds",
        choices=["folds", "seeds"],
        help="`folds`: 5-fold CV with fixed seed (CSDI/HyFAD protocol); `seeds`: 5 seeds on fold 0.",
    )
    parser.add_argument("--seed", type=int, default=1, help="Base random seed.")
    parser.add_argument("--fold", type=int, default=0, help="Starting fold index [0-4].")
    parser.add_argument("--nsample", type=int, default=100, help="Posterior samples per test point.")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./results/physionet_90")
    parser.add_argument(
        "--hyfad-lambda",
        type=float,
        default=None,
        help="Optional override for HyFAD diffusion.lambda_mix (default 0.75 in configs/hyfad.yaml).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override for all models.")
    parser.add_argument(
        "--scons-epochs",
        type=int,
        default=None,
        help="Optional override for LSCD Stage-2 spectral consistency epochs.",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Optional batch size override.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-crps", action="store_true", help="Skip CRPS computation for faster eval.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run on synthetic PhysioNet-shaped data (48x35) for quick smoke testing.",
    )
    parser.add_argument("--quiet", action="store_true", help="Disable tqdm progress bars.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(args.output_dir, "benchmark.log"), mode="w"),
            logging.StreamHandler(),
        ],
    )

    device = resolve_device(args.device)
    logging.info("Running Table 9 PhysioNet benchmark on device=%s", device)
    logging.info("Models=%s | missing_ratio=%.2f | runs=%d | run_mode=%s",
                 args.models, args.missing_ratio, args.runs, args.run_mode)

    run_schedule = build_run_schedule(args.runs, args.run_mode, args.seed, args.fold)
    per_run_records: List[dict] = []
    hyfad_lambda_used = 0.75

    for run_id, fold, seed in run_schedule:
        logging.info("=== Run %d/%d (fold=%d, seed=%d) ===", run_id + 1, args.runs, fold, seed)

        # Build shared data loaders once per run so ALL models see IDENTICAL masks and splits
        shared_batch_size = args.batch_size if args.batch_size is not None else 16
        if args.synthetic:
            train_loader, valid_loader, test_loader, mask_sha256 = get_synthetic_dataloader(
                seed=seed,
                nfold=fold,
                batch_size=shared_batch_size,
                missing_ratio=args.missing_ratio,
            )
        else:
            train_loader, valid_loader, test_loader, mask_sha256 = get_dataloader(
                seed=seed,
                nfold=fold,
                batch_size=shared_batch_size,
                missing_ratio=args.missing_ratio,
                data_dir=args.data_dir,
                num_workers=args.num_workers,
            )

        logging.info("Shared test mask SHA-256: %s", mask_sha256)
        run_hashes = set()

        for model_name in args.models:
            cfg = copy.deepcopy(load_config(DEFAULT_CONFIGS[model_name]))
            cfg["model"]["test_missing_ratio"] = args.missing_ratio

            if args.epochs is not None:
                cfg["train"]["epochs"] = args.epochs
            if args.batch_size is not None:
                cfg["train"]["batch_size"] = args.batch_size
            if model_name == "hyfad" and args.hyfad_lambda is not None:
                cfg["diffusion"]["lambda_mix"] = args.hyfad_lambda
            if model_name == "lscd" and args.scons_epochs is not None:
                cfg["train"]["scons_epochs"] = args.scons_epochs

            lambda_mix = cfg["diffusion"].get("lambda_mix", None)
            if model_name == "hyfad":
                hyfad_lambda_used = lambda_mix

            # Reset model RNG deterministically per (run_id, seed)
            set_seed(seed * 1000 + run_id)
            model = build_model(model_name, cfg, device=device, target_dim=35)

            ckpt_dir = os.path.join(args.output_dir, "checkpoints", f"run{run_id}_{model_name}")
            logging.info(
                "Training %s (epochs=%d, lambda_mix=%s) ...",
                model_name.upper(),
                cfg["train"]["epochs"],
                lambda_mix,
            )
            train_stats = train_model(
                model=model,
                train_config=cfg["train"],
                train_loader=train_loader,
                valid_loader=valid_loader,
                checkpoint_dir=ckpt_dir,
                show_progress=not args.quiet,
            )

            eval_stats = evaluate_model(
                model=model,
                test_loader=test_loader,
                nsample=args.nsample,
                scaler=1.0,
                mean_scaler=0.0,
                compute_crps=not args.no_crps,
                show_progress=not args.quiet,
            )

            total_time_sec = train_stats["train_time_sec"] + eval_stats["eval_time_sec"]
            run_hashes.add(mask_sha256)

            record = {
                "run_id": run_id,
                "fold": fold,
                "seed": seed,
                "model": model_name,
                "lambda_mix": lambda_mix,
                "mask_sha256": mask_sha256,
                "mae": eval_stats["mae"],
                "rmse": eval_stats["rmse"],
                "crps": eval_stats["crps"],
                "eval_points": eval_stats["eval_points"],
                "train_time_sec": train_stats["train_time_sec"],
                "eval_time_sec": eval_stats["eval_time_sec"],
                "total_time_sec": total_time_sec,
            }
            per_run_records.append(record)
            logging.info(
                "Run %d | %s | RMSE=%.4f | MAE=%.4f | train=%.2fs | eval=%.2fs",
                run_id,
                model_name.upper(),
                record["rmse"],
                record["mae"],
                record["train_time_sec"],
                record["eval_time_sec"],
            )

        assert len(run_hashes) == 1, "Mask hash mismatch across models in the same run!"

    metadata = {
        "missing_ratio": args.missing_ratio,
        "runs": args.runs,
        "run_mode": args.run_mode,
        "base_seed": args.seed,
        "base_fold": args.fold,
        "nsample": args.nsample,
        "device": str(device),
        "synthetic": args.synthetic,
        "hyfad_lambda_mix": hyfad_lambda_used,
        "identical_masks_verified": True,
    }
    report_info = save_benchmark_reports(args.output_dir, per_run_records, metadata)
    logging.info("Saved reports to: %s", args.output_dir)
    logging.info("  JSON: %s", report_info["json_path"])
    logging.info("  CSV : %s", report_info["csv_path"])
    logging.info("  MD  : %s", report_info["md_path"])


if __name__ == "__main__":
    main()

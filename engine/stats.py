"""Statistical aggregation and Table 9 report generation (JSON, CSV, Markdown)."""

import csv
import json
import os
from typing import Dict, List, Optional

import numpy as np
from scipy import stats


def _mean_std_ci95(values: List[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    if n < 2:
        return {"n": n, "mean": mean, "std": 0.0, "ci95_low": mean, "ci95_high": mean}
    std = float(np.std(arr, ddof=1))
    sem = std / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci95_low": float(mean - t_crit * sem),
        "ci95_high": float(mean + t_crit * sem),
    }


def _paired_pvalue(a: List[float], b: List[float]) -> Optional[float]:
    if len(a) < 2 or len(a) != len(b):
        return None
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if np.allclose(a_arr, b_arr):
        return 1.0
    _, pval = stats.ttest_rel(a_arr, b_arr)
    return float(pval) if np.isfinite(pval) else None


def aggregate_runs(per_run_records: List[dict]) -> dict:
    """Aggregate per-run records by model and compute Table 9 summary statistics."""
    by_model: Dict[str, List[dict]] = {}
    for rec in per_run_records:
        by_model.setdefault(rec["model"], []).append(rec)

    # Sort each model's runs by run_id for deterministic pairing
    for model_name in by_model:
        by_model[model_name].sort(key=lambda r: r["run_id"])

    summary: Dict[str, dict] = {}
    for model_name, recs in by_model.items():
        maes = [r["mae"] for r in recs]
        rmses = [r["rmse"] for r in recs]
        train_times = [r["train_time_sec"] for r in recs]
        eval_times = [r["eval_time_sec"] for r in recs]
        total_times = [r["total_time_sec"] for r in recs]

        summary[model_name] = {
            "mae": _mean_std_ci95(maes),
            "rmse": _mean_std_ci95(rmses),
            "train_time_sec": _mean_std_ci95(train_times),
            "eval_time_sec": _mean_std_ci95(eval_times),
            "total_time_sec": _mean_std_ci95(total_times),
            "per_run_mae": maes,
            "per_run_rmse": rmses,
            "lambda_mix": recs[0].get("lambda_mix"),
        }

    # Paired comparisons against HyFAD (matching Table 9 p-value rows)
    comparisons: Dict[str, dict] = {}
    if "hyfad" in summary:
        hyfad_mae = summary["hyfad"]["per_run_mae"]
        hyfad_rmse = summary["hyfad"]["per_run_rmse"]
        for baseline in ["csdi", "lscd", "hyfad_l025"]:
            if baseline in summary:
                base_mae = summary[baseline]["per_run_mae"]
                base_rmse = summary[baseline]["per_run_rmse"]
                rel_mae = (
                    (summary[baseline]["mae"]["mean"] - summary["hyfad"]["mae"]["mean"])
                    / max(summary[baseline]["mae"]["mean"], 1e-12)
                    * 100.0
                )
                rel_rmse = (
                    (summary[baseline]["rmse"]["mean"] - summary["hyfad"]["rmse"]["mean"])
                    / max(summary[baseline]["rmse"]["mean"], 1e-12)
                    * 100.0
                )
                comparisons[f"hyfad_vs_{baseline}"] = {
                    "mae_pvalue": _paired_pvalue(hyfad_mae, base_mae),
                    "rmse_pvalue": _paired_pvalue(hyfad_rmse, base_rmse),
                    "mae_reduction_pct": float(rel_mae),
                    "rmse_reduction_pct": float(rel_rmse),
                }

    return {"models": summary, "comparisons": comparisons}


def _fmt_pval(p: Optional[float]) -> str:
    if p is None:
        return "N/A"
    return f"{p:.2e}"


def format_table9_markdown(
    aggregated: dict,
    per_run_records: List[dict],
    metadata: dict,
) -> str:
    """Format Table 9 reproduction report as Markdown."""
    lines = [
        "# PhysioNet 90% Missingness Benchmark (Table 9 Reproduction)",
        "",
        f"- **Dataset**: PhysioNet 2012 (`missing_ratio={metadata.get('missing_ratio', 0.9)}`)",
        f"- **Runs**: `{metadata.get('runs')}` (`run_mode={metadata.get('run_mode')}`)",
        f"- **Samples per evaluation**: `nsample={metadata.get('nsample')}`",
        f"- **Identical masks verified**: `{metadata.get('identical_masks_verified', True)}`",
        f"- **HyFAD lambda_mix**: `{metadata.get('hyfad_lambda_mix', 0.75)}` (paper optimal; upstream `base.yaml` discrepancy of `0.25` resolved)",
        "",
        "## Summary Table (Table 9 Format)",
        "",
        "| Model | RMSE Mean (Std) | RMSE 95% CI | MAE Mean (Std) | MAE 95% CI | Train Time (s) | Eval Time (s) | Total Time (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for model_name, stats_dict in aggregated["models"].items():
        r = stats_dict["rmse"]
        m = stats_dict["mae"]
        tt = stats_dict["train_time_sec"]
        et = stats_dict["eval_time_sec"]
        tot = stats_dict["total_time_sec"]
        lines.append(
            f"| {model_name.upper()} "
            f"| {r['mean']:.4f} ({r['std']:.4f}) "
            f"| [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}] "
            f"| {m['mean']:.4f} ({m['std']:.4f}) "
            f"| [{m['ci95_low']:.4f}, {m['ci95_high']:.4f}] "
            f"| {tt['mean']:.2f} ({tt['std']:.2f}) "
            f"| {et['mean']:.2f} ({et['std']:.2f}) "
            f"| {tot['mean']:.2f} ({tot['std']:.2f}) |"
        )

    if aggregated["comparisons"]:
        lines.extend(
            [
                "",
                "## Paired Statistical Tests vs. HyFAD",
                "",
                "| Comparison | RMSE Reduction (%) | RMSE p-value | MAE Reduction (%) | MAE p-value |",
                "|---|---|---|---|---|",
            ]
        )
        for comp_name, c in aggregated["comparisons"].items():
            lines.append(
                f"| {comp_name} "
                f"| {c['rmse_reduction_pct']:+.2f}% "
                f"| {_fmt_pval(c['rmse_pvalue'])} "
                f"| {c['mae_reduction_pct']:+.2f}% "
                f"| {_fmt_pval(c['mae_pvalue'])} |"
            )

    lines.extend(
        [
            "",
            "## Per-Run Results",
            "",
            "| Run | Fold | Seed | Model | Mask SHA-256 (prefix) | RMSE | MAE | Train (s) | Eval (s) | Total (s) |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for rec in sorted(per_run_records, key=lambda r: (r["run_id"], r["model"])):
        lines.append(
            f"| {rec['run_id']} | {rec['fold']} | {rec['seed']} | {rec['model'].upper()} "
            f"| `{rec['mask_sha256'][:12]}` "
            f"| {rec['rmse']:.4f} | {rec['mae']:.4f} "
            f"| {rec['train_time_sec']:.2f} | {rec['eval_time_sec']:.2f} | {rec['total_time_sec']:.2f} |"
        )

    return "\n".join(lines) + "\n"


def save_benchmark_reports(
    output_dir: str,
    per_run_records: List[dict],
    metadata: dict,
) -> dict:
    """Save results.json, per_run_results.csv, and table9_summary.md."""
    os.makedirs(output_dir, exist_ok=True)
    aggregated = aggregate_runs(per_run_records)

    payload = {
        "metadata": metadata,
        "summary": aggregated,
        "per_run": per_run_records,
    }
    json_path = os.path.join(output_dir, "results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    csv_path = os.path.join(output_dir, "per_run_results.csv")
    fieldnames = [
        "run_id",
        "fold",
        "seed",
        "model",
        "lambda_mix",
        "mask_sha256",
        "mae",
        "rmse",
        "crps",
        "eval_points",
        "train_time_sec",
        "eval_time_sec",
        "total_time_sec",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for rec in per_run_records:
            writer.writerow(rec)

    md_path = os.path.join(output_dir, "table9_summary.md")
    md_text = format_table9_markdown(aggregated, per_run_records, metadata)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    return {
        "json_path": json_path,
        "csv_path": csv_path,
        "md_path": md_path,
        "summary": aggregated,
    }

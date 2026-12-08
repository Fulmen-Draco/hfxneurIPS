"""Unified evaluation metrics (MAE, RMSE, CRPS) and inference wall-clock timing."""

import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def quantile_loss(
    target: torch.Tensor, forecast: torch.Tensor, q: float, eval_points: torch.Tensor
) -> torch.Tensor:
    return 2.0 * torch.sum(
        torch.abs((forecast - target) * eval_points * ((target <= forecast).float() - q))
    )


def calc_quantile_crps(
    target: torch.Tensor,
    forecast: torch.Tensor,
    eval_points: torch.Tensor,
    mean_scaler: float = 0.0,
    scaler: float = 1.0,
) -> float:
    """Compute quantile CRPS identical to CSDI / HyFAD utils.py."""
    target = target * scaler + mean_scaler
    forecast = forecast * scaler + mean_scaler
    quantiles = np.arange(0.05, 1.0, 0.05)
    denom = torch.sum(torch.abs(target * eval_points)).clamp_min(1e-10)
    crps = 0.0
    for q in quantiles:
        q_pred = torch.quantile(forecast, float(q), dim=1)
        crps += (quantile_loss(target, q_pred, float(q), eval_points) / denom).item()
    return crps / len(quantiles)


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    test_loader: DataLoader,
    nsample: int = 100,
    scaler: float = 1.0,
    mean_scaler: float = 0.0,
    compute_crps: bool = True,
    show_progress: bool = True,
) -> dict:
    """Evaluate a diffusion imputation model on `test_loader` and measure timing."""
    device = next(model.parameters()).device
    model.eval()

    mse_total = 0.0
    mae_total = 0.0
    evalpoints_total = 0.0

    all_target = []
    all_evalpoint = []
    all_generated_samples = []

    _sync_device(device)
    t_start = time.perf_counter()

    iterator = (
        tqdm(test_loader, desc=f"Evaluating (nsample={nsample})", leave=False)
        if show_progress
        else test_loader
    )
    for test_batch in iterator:
        samples, c_target, eval_points, _, _ = model.evaluate(test_batch, nsample)

        # Standard CSDI / HyFAD shapes:
        # samples: (B, nsample, K, L) -> (B, nsample, L, K)
        # c_target, eval_points: (B, K, L) -> (B, L, K)
        samples = samples.permute(0, 1, 3, 2)
        c_target = c_target.permute(0, 2, 1)
        eval_points = eval_points.permute(0, 2, 1)

        samples_median = samples.median(dim=1).values
        mse_current = (((samples_median - c_target) * eval_points) ** 2) * (scaler ** 2)
        mae_current = torch.abs((samples_median - c_target) * eval_points) * scaler

        mse_total += float(mse_current.sum().item())
        mae_total += float(mae_current.sum().item())
        evalpoints_total += float(eval_points.sum().item())

        if compute_crps:
            all_target.append(c_target.cpu())
            all_evalpoint.append(eval_points.cpu())
            all_generated_samples.append(samples.cpu())

    _sync_device(device)
    eval_time_sec = time.perf_counter() - t_start

    denom = max(evalpoints_total, 1.0)
    rmse = float(np.sqrt(mse_total / denom))
    mae = float(mae_total / denom)

    crps = None
    if compute_crps and len(all_target) > 0:
        crps = calc_quantile_crps(
            torch.cat(all_target, dim=0),
            torch.cat(all_generated_samples, dim=0),
            torch.cat(all_evalpoint, dim=0),
            mean_scaler=mean_scaler,
            scaler=scaler,
        )

    return {
        "mae": mae,
        "rmse": rmse,
        "crps": crps,
        "eval_points": int(evalpoints_total),
        "eval_time_sec": eval_time_sec,
    }

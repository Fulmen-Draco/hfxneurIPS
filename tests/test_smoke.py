"""Automated unit and end-to-end smoke tests for HyFAD, CSDI, and LSCD."""

import json
import os
import subprocess
import sys

import pytest
import torch
import yaml

from data.dataset_physio import get_synthetic_dataloader
from models.csdi import CSDI_Physio
from models.hyfad import CD2_Physio
from models.lscd import LSCD_Physio


def _make_batch(batch_size: int = 2, length: int = 48, features: int = 35):
    torch.manual_seed(0)
    obs_mask = (torch.rand(batch_size, length, features) < 0.4).float()
    obs_mask[:, :4, :2] = 1.0
    gt_mask = obs_mask * (torch.rand(batch_size, length, features) < 0.2).float()
    gt_mask[:, :2, :2] = 1.0
    # Ensure at least one evaluation point
    gt_mask[:, 2:4, :2] = 0.0
    obs_data = torch.randn(batch_size, length, features) * obs_mask
    timepoints = torch.arange(length).unsqueeze(0).repeat(batch_size, 1).float()
    return {
        "observed_data": obs_data,
        "observed_mask": obs_mask,
        "gt_mask": gt_mask,
        "timepoints": timepoints,
    }


def _shrink_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["diffusion"]["num_steps"] = 4
    cfg["diffusion"]["channels"] = 16
    if "layers" in cfg["diffusion"]:
        cfg["diffusion"]["layers"] = 1
    if "layers_t" in cfg["diffusion"]:
        cfg["diffusion"]["layers_t"] = 1
        cfg["diffusion"]["layers_f"] = 1
    if "nheads" in cfg["diffusion"]:
        cfg["diffusion"]["nheads"] = 2
    if "nheads_time" in cfg["diffusion"]:
        cfg["diffusion"]["nheads_time"] = 2
        cfg["diffusion"]["nheads_freq"] = 2
    if "spectrum" in cfg:
        cfg["spectrum"]["encoder_dim"] = 16
        cfg["spectrum"]["encoder_heads"] = 2
    return cfg


def test_hyfad_lambda_discrepancy_resolved():
    with open("configs/hyfad.yaml", "r", encoding="utf-8") as f:
        hyfad_cfg = yaml.safe_load(f)
    with open("configs/hyfad_lambda025.yaml", "r", encoding="utf-8") as f:
        ablation_cfg = yaml.safe_load(f)

    assert hyfad_cfg["diffusion"]["lambda_mix"] == pytest.approx(0.75)
    assert ablation_cfg["diffusion"]["lambda_mix"] == pytest.approx(0.25)


@pytest.mark.parametrize(
    "model_cls,cfg_path",
    [
        (CSDI_Physio, "configs/csdi.yaml"),
        (CD2_Physio, "configs/hyfad.yaml"),
        (CD2_Physio, "configs/hyfad_lambda025.yaml"),
        (LSCD_Physio, "configs/lscd.yaml"),
    ],
)
def test_model_train_and_evaluate(model_cls, cfg_path):
    device = torch.device("cpu")
    cfg = _shrink_config(cfg_path)
    model = model_cls(cfg, device=device, target_dim=35).to(device)
    batch = _make_batch(batch_size=2, length=48, features=35)

    # Train forward + backward
    model.train()
    loss = model(batch, is_train=1)
    assert torch.isfinite(loss), f"Non-finite train loss for {model_cls.__name__}"
    loss.backward()

    # LSCD Stage-2 spectral consistency loss check
    if isinstance(model, LSCD_Physio):
        model.zero_grad()
        scons_loss = model.calc_scons_loss(batch, scons_weight=0.1, denoise_steps=2)
        assert torch.isfinite(scons_loss), "Non-finite LSCD Stage-2 loss"
        scons_loss.backward()

    # Eval / impute shape check
    model.eval()
    samples, c_target, eval_points, obs_points, obs_time = model.evaluate(batch, n_samples=2)
    assert samples.shape == (2, 2, 35, 48)
    assert c_target.shape == (2, 35, 48)
    assert eval_points.shape == (2, 35, 48)
    assert torch.isfinite(samples).all()


def test_identical_mask_determinism():
    _, _, _, h1 = get_synthetic_dataloader(seed=1, nfold=0, batch_size=4, missing_ratio=0.9)
    _, _, _, h2 = get_synthetic_dataloader(seed=1, nfold=0, batch_size=4, missing_ratio=0.9)
    _, _, _, h3 = get_synthetic_dataloader(seed=1, nfold=1, batch_size=4, missing_ratio=0.9)
    assert h1 == h2
    assert h1 != h3


def test_end_to_end_runner_smoke(tmp_path):
    out_dir = tmp_path / "smoke_out"
    cmd = [
        sys.executable,
        "run_table9_physionet.py",
        "--models",
        "hyfad",
        "csdi",
        "lscd",
        "--synthetic",
        "--runs",
        "2",
        "--epochs",
        "1",
        "--scons-epochs",
        "1",
        "--nsample",
        "2",
        "--batch-size",
        "4",
        "--device",
        "cpu",
        "--no-crps",
        "--quiet",
        "--output-dir",
        str(out_dir),
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert res.returncode == 0

    json_path = out_dir / "results.json"
    csv_path = out_dir / "per_run_results.csv"
    md_path = out_dir / "table9_summary.md"
    assert json_path.is_file()
    assert csv_path.is_file()
    assert md_path.is_file()

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["metadata"]["identical_masks_verified"] is True
    assert data["metadata"]["hyfad_lambda_mix"] == pytest.approx(0.75)
    assert len(data["per_run"]) == 6  # 2 runs x 3 models

    # Verify identical mask_sha256 across all 3 models within each run
    for run_id in (0, 1):
        hashes = {r["mask_sha256"] for r in data["per_run"] if r["run_id"] == run_id}
        assert len(hashes) == 1

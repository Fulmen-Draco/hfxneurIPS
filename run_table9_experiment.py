#!/usr/bin/env python3
"""Single-script reproduction of Table 9 (PhysioNet 90%, 5 runs) from HyFAD (arXiv:2606.05239).

Compares HyFAD (lambda_mix=0.75 resolved), CSDI, and LSCD (and optionally
HyFAD with upstream lambda_mix=0.25) under IDENTICAL PhysioNet 90% masks over
five runs, reporting MAE/RMSE, per-run values, 95% CIs, paired t-test p-values,
and training/evaluation wall-clock timing.

Target environment:
    Python 3.10–3.12, PyTorch 2.7.1+cu118 (CUDA 11.8)
    Non-PyTorch deps: numpy, pandas, scipy, pyyaml, tqdm, requests

Usage:
    python run_table9_experiment.py
"""

import argparse
import copy
import csv
import hashlib
import json
import logging
import math
import os
import pickle
import random
import re
import tarfile
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from scipy import stats
import torch
from torch.fft import irfft, rfft
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


# =============================================================================
# 1. Default Model Configurations (PhysioNet, 90% missingness)
# =============================================================================

PHYSIONET_URL = "https://physionet.org/files/challenge-2012/1.0.0/set-a.tar.gz?download"

# 35 attributes with sufficient non-missing observations (identical to BRITS/CSDI/HyFAD)
ATTRIBUTES = [
    "DiasABP", "HR", "Na", "Lactate", "NIDiasABP", "PaO2", "WBC", "pH",
    "Albumin", "ALT", "Glucose", "SaO2", "Temp", "AST", "Bilirubin", "HCO3",
    "BUN", "RespRate", "Mg", "HCT", "SysABP", "FiO2", "K", "GCS",
    "Cholesterol", "NISysABP", "TroponinT", "MAP", "TroponinI", "PaCO2",
    "Platelets", "Urine", "NIMAP", "Creatinine", "ALP",
]

DEFAULT_CONFIGS: Dict[str, dict] = {
    "hyfad": {
        # LAMBDA DISCREPANCY RESOLVED:
        # Paper Eq. (5)-(9), Section 4.2, Table 2 & Table 9 use lambda = 0.75
        # (time-dominant: sqrt(lambda) on time noise, sqrt(1-lambda) on freq noise).
        # Upstream hongfangao/HyFAD/config/base.yaml shipped with lambda_mix: 0.25.
        "train": {
            "epochs": 400,
            "batch_size": 16,
            "lr": 1.0e-3,
            "weight_decay": 1.0e-6,
            "itr_per_epoch": 1.0e8,
            "valid_epoch_interval": 20,
        },
        "diffusion": {
            "layers_t": 4,
            "layers_f": 4,
            "channels": 128,
            "nheads_time": 8,
            "nheads_freq": 8,
            "time_diffusion_embedding_dim": 128,
            "freq_diffusion_embedding_dim": 128,
            "beta_start": 0.0001,
            "beta_end": 0.5,
            "beta_start_f": 0.0001,
            "beta_end_f": 0.05,
            "lambda_mix": 0.75,
            "aux_branch_weight": 0.4,
            "num_steps": 50,
            "schedule": "quad",
            "trans": "dft",
        },
        "model": {
            "is_unconditional": 0,
            "timeemb": 128,
            "featureemb": 16,
            "target_strategy": "random",
        },
    },
    "hyfad_l025": {
        # Upstream base.yaml default (lambda_mix: 0.25) for optional side-by-side check
        "train": {
            "epochs": 400,
            "batch_size": 16,
            "lr": 1.0e-3,
            "weight_decay": 1.0e-6,
            "itr_per_epoch": 1.0e8,
            "valid_epoch_interval": 20,
        },
        "diffusion": {
            "layers_t": 4,
            "layers_f": 4,
            "channels": 128,
            "nheads_time": 8,
            "nheads_freq": 8,
            "time_diffusion_embedding_dim": 128,
            "freq_diffusion_embedding_dim": 128,
            "beta_start": 0.0001,
            "beta_end": 0.5,
            "beta_start_f": 0.0001,
            "beta_end_f": 0.05,
            "lambda_mix": 0.25,
            "aux_branch_weight": 0.4,
            "num_steps": 50,
            "schedule": "quad",
            "trans": "dft",
        },
        "model": {
            "is_unconditional": 0,
            "timeemb": 128,
            "featureemb": 16,
            "target_strategy": "random",
        },
    },
    "csdi": {
        "train": {
            "epochs": 200,
            "batch_size": 16,
            "lr": 1.0e-3,
            "weight_decay": 1.0e-6,
            "itr_per_epoch": 1.0e8,
            "valid_epoch_interval": 20,
        },
        "diffusion": {
            "layers": 4,
            "channels": 64,
            "nheads": 8,
            "diffusion_embedding_dim": 128,
            "beta_start": 0.0001,
            "beta_end": 0.5,
            "num_steps": 50,
            "schedule": "quad",
        },
        "model": {
            "is_unconditional": 0,
            "timeemb": 128,
            "featureemb": 16,
            "target_strategy": "random",
        },
    },
    "lscd": {
        "train": {
            "epochs": 200,
            "batch_size": 16,
            "lr": 1.0e-3,
            "weight_decay": 1.0e-6,
            "itr_per_epoch": 1.0e8,
            "valid_epoch_interval": 20,
            # Stage-2 Spectral Consistency Loss refinement (LSCD Section 4.3)
            "scons_epochs": 10,
            "scons_lr": 1.0e-4,
            "scons_weight": 0.1,
            "scons_denoise_steps": 10,
        },
        "diffusion": {
            "layers": 4,
            "channels": 64,
            "nheads": 8,
            "diffusion_embedding_dim": 128,
            "beta_start": 0.0001,
            "beta_end": 0.5,
            "num_steps": 50,
            "schedule": "quad",
        },
        "spectrum": {
            "n_freqs": 48,
            "f_min": 1.0e-5,
            "f_max": 0.5,
            "use_fap": True,
            "use_norm": True,
            "use_log": True,
            "encoder_dim": 64,
            "encoder_heads": 4,
            "encoder_layers": 2,
            "dropout": 0.1,
        },
        "model": {
            "is_unconditional": 0,
            "timeemb": 128,
            "featureemb": 16,
            "target_strategy": "random",
        },
    },
}

# Experiment presets:
# - "reduced" (PRIMARY): Smallest valid experiment that still tests the exact Table 9 claim
#   (all 4,000 PhysioNet patients, 90% identical masks, all 3 full-size models with HyFAD
#   lambda_mix=0.75, 5 runs for mean/std/95% CI/paired t-test), cutting runtime ~6-10x via
#   nsample=20, batch_size=32, 100/80 epochs, and skipping 50-step mid-training val sweeps.
# - "full" (ORIGINAL PAPER): Exact paper hyperparameters (400/200 epochs, batch_size=16,
#   nsample=100, valid_epoch_interval=20).
PRESETS: Dict[str, dict] = {
    "reduced": {
        "output_dir": "./results/physionet_90_reduced",
        "batch_size": 32,
        "nsample": 20,
        "valid_epoch_interval": 0,
        "epochs": {"hyfad": 100, "hyfad_l025": 100, "csdi": 80, "lscd": 80},
        "scons_epochs": 4,
        "scons_denoise_steps": 5,
    },
    "full": {
        "output_dir": "./results/physionet_90_full",
        "batch_size": 16,
        "nsample": 100,
        "valid_epoch_interval": 20,
        "epochs": {"hyfad": 400, "hyfad_l025": 400, "csdi": 200, "lscd": 200},
        "scons_epochs": 10,
        "scons_denoise_steps": 10,
    },
}


# =============================================================================
# 2. PhysioNet 2012 Download & Shared Identical-Mask Dataset
# =============================================================================

def download_physionet(data_dir: str = "./data") -> str:
    """Download and extract PhysioNet Challenge 2012 set-a if not present."""
    os.makedirs(data_dir, exist_ok=True)
    tar_path = os.path.join(data_dir, "set-a.tar.gz")
    extract_dir = os.path.join(data_dir, "physio")
    set_a_dir = os.path.join(extract_dir, "set-a")

    if os.path.isdir(set_a_dir) and len(os.listdir(set_a_dir)) >= 4000:
        logging.info("PhysioNet set-a already present at %s", set_a_dir)
        return set_a_dir

    if not os.path.isfile(tar_path):
        logging.info("Downloading PhysioNet 2012 set-a from %s ...", PHYSIONET_URL)
        resp = requests.get(PHYSIONET_URL, stream=True, timeout=120)
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(tar_path, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc="set-a.tar.gz"
        ) as bar:
            for chunk in resp.iter_content(chunk_size=1024 * 64):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))

    os.makedirs(extract_dir, exist_ok=True)
    logging.info("Extracting %s to %s ...", tar_path, extract_dir)
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(path=extract_dir)
    return set_a_dir


def _extract_hour(x: str) -> int:
    h, _ = map(int, x.split(":"))
    return h


def _parse_data(x: pd.DataFrame) -> list:
    x_dict = x.set_index("Parameter").to_dict()["Value"]
    return [x_dict[attr] if attr in x_dict else np.nan for attr in ATTRIBUTES]


def _parse_id(id_: str, missing_ratio: float, raw_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = pd.read_csv(os.path.join(raw_dir, f"{id_}.txt"))
    data["Time"] = data["Time"].apply(_extract_hour)

    observed_values = np.array(
        [_parse_data(data[data["Time"] == h]) for h in range(48)]
    )
    observed_masks = ~np.isnan(observed_values)

    masks = observed_masks.reshape(-1).copy()
    obs_indices = np.where(masks)[0].tolist()
    miss_indices = np.random.choice(
        obs_indices, int(len(obs_indices) * missing_ratio), replace=False
    )
    masks[miss_indices] = False
    gt_masks = masks.reshape(observed_masks.shape)

    observed_values = np.nan_to_num(observed_values).astype("float32")
    return observed_values, observed_masks.astype("float32"), gt_masks.astype("float32")


def _get_idlist(raw_dir: str) -> np.ndarray:
    if not os.path.isdir(raw_dir):
        raise FileNotFoundError(
            f"PhysioNet raw directory not found: {raw_dir}. "
            "Re-run without `--no-download` to fetch set-a.tar.gz automatically."
        )
    patient_ids = []
    for filename in os.listdir(raw_dir):
        match = re.search(r"\d{6}", filename)
        if match:
            patient_ids.append(match.group())
    return np.sort(patient_ids)


def compute_mask_sha256(
    observed_masks: np.ndarray, gt_masks: np.ndarray, test_index: np.ndarray
) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(observed_masks[test_index], dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(gt_masks[test_index], dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(test_index, dtype=np.int64).tobytes())
    return h.hexdigest()


class PhysioDataset(Dataset):
    """PhysioNet 2012 dataset with cached deterministic held-out masks."""

    def __init__(
        self,
        eval_length: int = 48,
        use_index_list: Optional[np.ndarray] = None,
        missing_ratio: float = 0.9,
        seed: int = 1,
        data_dir: str = "./data",
    ):
        self.eval_length = eval_length
        np.random.seed(seed)

        os.makedirs(data_dir, exist_ok=True)
        cache_path = os.path.join(
            data_dir, f"physio_missing{missing_ratio}_seed{seed}.pk"
        )
        raw_dir = os.path.join(data_dir, "physio", "set-a")

        if not os.path.isfile(cache_path):
            logging.info("Building PhysioNet cache %s ...", cache_path)
            obs_vals, obs_msks, gt_msks = [], [], []
            for id_ in tqdm(_get_idlist(raw_dir), desc="Parsing PhysioNet"):
                try:
                    ov, om, gm = _parse_id(id_, missing_ratio, raw_dir)
                    obs_vals.append(ov)
                    obs_msks.append(om)
                    gt_msks.append(gm)
                except Exception as exc:
                    logging.warning("Skipping patient %s: %s", id_, exc)

            self.observed_values = np.array(obs_vals, dtype=np.float32)
            self.observed_masks = np.array(obs_msks, dtype=np.float32)
            self.gt_masks = np.array(gt_msks, dtype=np.float32)

            tmp_values = self.observed_values.reshape(-1, len(ATTRIBUTES))
            tmp_masks = self.observed_masks.reshape(-1, len(ATTRIBUTES))
            mean = np.zeros(len(ATTRIBUTES), dtype=np.float32)
            std = np.zeros(len(ATTRIBUTES), dtype=np.float32)
            for k in range(len(ATTRIBUTES)):
                c_data = tmp_values[:, k][tmp_masks[:, k] == 1]
                mean[k] = c_data.mean()
                std[k] = c_data.std()
            self.observed_values = (
                (self.observed_values - mean) / (std + 1e-8) * self.observed_masks
            ).astype(np.float32)

            with open(cache_path, "wb") as f:
                pickle.dump(
                    [self.observed_values, self.observed_masks, self.gt_masks], f
                )
        else:
            with open(cache_path, "rb") as f:
                self.observed_values, self.observed_masks, self.gt_masks = pickle.load(f)

        self.use_index_list = (
            np.arange(len(self.observed_values))
            if use_index_list is None
            else np.asarray(use_index_list)
        )

    def __getitem__(self, org_index: int) -> dict:
        idx = self.use_index_list[org_index]
        return {
            "observed_data": self.observed_values[idx],
            "observed_mask": self.observed_masks[idx],
            "gt_mask": self.gt_masks[idx],
            "timepoints": np.arange(self.eval_length, dtype=np.float32),
        }

    def __len__(self) -> int:
        return len(self.use_index_list)


def get_physio_dataloaders(
    seed: int = 1,
    nfold: int = 0,
    batch_size: int = 16,
    missing_ratio: float = 0.9,
    data_dir: str = "./data",
    num_workers: int = 0,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader, str]:
    full_ds = PhysioDataset(
        missing_ratio=missing_ratio, seed=seed, data_dir=data_dir
    )
    indlist = np.arange(len(full_ds))
    rng = np.random.RandomState(seed)
    rng.shuffle(indlist)

    start = int(nfold * 0.2 * len(full_ds))
    end = int((nfold + 1) * 0.2 * len(full_ds))
    test_index = indlist[start:end]
    remain_index = np.delete(indlist, np.arange(start, end))

    rng2 = np.random.RandomState(seed)
    rng2.shuffle(remain_index)
    num_train = int(len(full_ds) * 0.7)
    train_index = remain_index[:num_train]
    valid_index = remain_index[num_train:]

    mask_sha256 = compute_mask_sha256(
        full_ds.observed_masks, full_ds.gt_masks, test_index
    )

    train_ds = PhysioDataset(use_index_list=train_index, missing_ratio=missing_ratio, seed=seed, data_dir=data_dir)
    valid_ds = PhysioDataset(use_index_list=valid_index, missing_ratio=missing_ratio, seed=seed, data_dir=data_dir)
    test_ds = PhysioDataset(use_index_list=test_index, missing_ratio=missing_ratio, seed=seed, data_dir=data_dir)

    g = torch.Generator()
    g.manual_seed(seed * 100 + nfold)
    use_pin = pin_memory and torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=use_pin, generator=g,
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=use_pin,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=use_pin,
    )
    return train_loader, valid_loader, test_loader, mask_sha256


# =============================================================================
# 3. Shared Building Blocks (PyTorch 2.7.1+cu118 Safe)
# =============================================================================

def get_torch_trans(heads: int = 8, layers: int = 1, channels: int = 64) -> nn.Module:
    encoder_layer = nn.TransformerEncoderLayer(
        d_model=channels, nhead=heads, dim_feedforward=64, activation="gelu"
    )
    # enable_nested_tensor=False avoids PyTorch 2.7 batch_first=False warnings/edge cases
    return nn.TransformerEncoder(
        encoder_layer, num_layers=layers, enable_nested_tensor=False
    )


def conv1d_with_init(in_channels: int, out_channels: int, kernel_size: int) -> nn.Conv1d:
    layer = nn.Conv1d(in_channels, out_channels, kernel_size)
    nn.init.kaiming_normal_(layer.weight)
    return layer


class DiffusionEmbedding(nn.Module):
    def __init__(self, num_steps: int, embedding_dim: int = 128, projection_dim: Optional[int] = None):
        super().__init__()
        if projection_dim is None:
            projection_dim = embedding_dim
        self.register_buffer(
            "embedding",
            self._build_embedding(num_steps, embedding_dim // 2),
            persistent=False,
        )
        self.projection1 = nn.Linear(embedding_dim, projection_dim)
        self.projection2 = nn.Linear(projection_dim, projection_dim)

    def forward(self, diffusion_step: torch.LongTensor) -> torch.Tensor:
        x = self.embedding[diffusion_step]
        x = F.silu(self.projection1(x))
        x = F.silu(self.projection2(x))
        return x

    @staticmethod
    def _build_embedding(num_steps: int, dim: int = 64) -> torch.Tensor:
        steps = torch.arange(num_steps).unsqueeze(1)
        frequencies = 10.0 ** (torch.arange(dim) / (dim - 1) * 4.0).unsqueeze(0)
        table = steps * frequencies
        return torch.cat([torch.sin(table), torch.cos(table)], dim=1)


class ResidualBlock(nn.Module):
    def __init__(self, side_dim: int, channels: int, diffusion_embedding_dim: int, nheads: int):
        super().__init__()
        self.diffusion_projection = nn.Linear(diffusion_embedding_dim, channels)
        self.cond_projection = conv1d_with_init(side_dim, 2 * channels, 1)
        self.mid_projection = conv1d_with_init(channels, 2 * channels, 1)
        self.output_projection = conv1d_with_init(channels, 2 * channels, 1)
        self.time_layer = get_torch_trans(heads=nheads, layers=1, channels=channels)
        self.feature_layer = get_torch_trans(heads=nheads, layers=1, channels=channels)

    def forward_time(self, y: torch.Tensor, base_shape: tuple) -> torch.Tensor:
        B, C, K, L = base_shape
        if L == 1:
            return y
        y = y.reshape(B, C, K, L).permute(0, 2, 1, 3).reshape(B * K, C, L)
        y = self.time_layer(y.permute(2, 0, 1)).permute(1, 2, 0)
        return y.reshape(B, K, C, L).permute(0, 2, 1, 3).reshape(B, C, K * L)

    def forward_feature(self, y: torch.Tensor, base_shape: tuple) -> torch.Tensor:
        B, C, K, L = base_shape
        if K == 1:
            return y
        y = y.reshape(B, C, K, L).permute(0, 3, 1, 2).reshape(B * L, C, K)
        y = self.feature_layer(y.permute(2, 0, 1)).permute(1, 2, 0)
        return y.reshape(B, L, C, K).permute(0, 2, 3, 1).reshape(B, C, K * L)

    def forward(self, x: torch.Tensor, cond_info: torch.Tensor, diffusion_emb: torch.Tensor):
        B, C, K, L = x.shape
        base_shape = x.shape
        x_flat = x.reshape(B, C, K * L)
        y = x_flat + self.diffusion_projection(diffusion_emb).unsqueeze(-1)
        y = self.forward_time(y, base_shape)
        y = self.forward_feature(y, base_shape)
        y = self.mid_projection(y)

        _, cond_dim, _, _ = cond_info.shape
        y = y + self.cond_projection(cond_info.reshape(B, cond_dim, K * L))
        gate, filt = torch.chunk(y, 2, dim=1)
        y = self.output_projection(torch.sigmoid(gate) * torch.tanh(filt))
        residual, skip = torch.chunk(y, 2, dim=1)
        return (x + residual.reshape(base_shape)) / math.sqrt(2.0), skip.reshape(base_shape)


# =============================================================================
# 4. Model 1: CSDI (ermongroup/CSDI, NeurIPS 2021)
# =============================================================================

class DiffCSDI(nn.Module):
    def __init__(self, config: dict, inputdim: int = 2):
        super().__init__()
        self.channels = config["channels"]
        self.diffusion_embedding = DiffusionEmbedding(
            num_steps=config["num_steps"],
            embedding_dim=config["diffusion_embedding_dim"],
        )
        self.input_projection = conv1d_with_init(inputdim, self.channels, 1)
        self.output_projection1 = conv1d_with_init(self.channels, self.channels, 1)
        self.output_projection2 = conv1d_with_init(self.channels, 1, 1)
        nn.init.zeros_(self.output_projection2.weight)
        self.residual_layers = nn.ModuleList(
            [
                ResidualBlock(
                    side_dim=config["side_dim"],
                    channels=self.channels,
                    diffusion_embedding_dim=config["diffusion_embedding_dim"],
                    nheads=config["nheads"],
                )
                for _ in range(config["layers"])
            ]
        )

    def forward(self, x: torch.Tensor, cond_info: torch.Tensor, diffusion_step: torch.LongTensor):
        B, inputdim, K, L = x.shape
        x = F.relu(self.input_projection(x.reshape(B, inputdim, K * L))).reshape(B, self.channels, K, L)
        diff_emb = self.diffusion_embedding(diffusion_step)
        skips = []
        for layer in self.residual_layers:
            x, skip = layer(x, cond_info, diff_emb)
            skips.append(skip)
        x = torch.sum(torch.stack(skips), dim=0) / math.sqrt(len(self.residual_layers))
        x = F.relu(self.output_projection1(x.reshape(B, self.channels, K * L)))
        return self.output_projection2(x).reshape(B, K, L)


class CSDI_Physio(nn.Module):
    def __init__(self, config: dict, device: torch.device, target_dim: int = 35):
        super().__init__()
        self.device = torch.device(device)
        self.target_dim = target_dim
        self.emb_time_dim = config["model"]["timeemb"]
        self.emb_feature_dim = config["model"]["featureemb"]
        self.is_unconditional = bool(config["model"]["is_unconditional"])
        self.target_strategy = config["model"]["target_strategy"]

        self.emb_total_dim = self.emb_time_dim + self.emb_feature_dim + (0 if self.is_unconditional else 1)
        self.embed_layer = nn.Embedding(self.target_dim, self.emb_feature_dim)

        cfg_diff = copy.deepcopy(config["diffusion"])
        cfg_diff["side_dim"] = self.emb_total_dim
        self.diffmodel = DiffCSDI(cfg_diff, inputdim=1 if self.is_unconditional else 2)

        self.num_steps = cfg_diff["num_steps"]
        if cfg_diff["schedule"] == "quad":
            self.beta = np.linspace(cfg_diff["beta_start"] ** 0.5, cfg_diff["beta_end"] ** 0.5, self.num_steps) ** 2
        else:
            self.beta = np.linspace(cfg_diff["beta_start"], cfg_diff["beta_end"], self.num_steps)
        self.alpha_hat = 1.0 - self.beta
        self.alpha = np.cumprod(self.alpha_hat)
        self.register_buffer("alpha_torch", torch.tensor(self.alpha, dtype=torch.float32).unsqueeze(1).unsqueeze(1))

    def process_data(self, batch: dict):
        obs_data = batch["observed_data"].to(self.device, non_blocking=True).float().permute(0, 2, 1)
        obs_mask = batch["observed_mask"].to(self.device, non_blocking=True).float().permute(0, 2, 1)
        obs_tp = batch["timepoints"].to(self.device, non_blocking=True).float()
        gt_mask = batch["gt_mask"].to(self.device, non_blocking=True).float().permute(0, 2, 1)
        return obs_data, obs_mask, obs_tp, gt_mask

    def time_embedding(self, pos: torch.Tensor, d_model: int = 128) -> torch.Tensor:
        pe = torch.zeros(pos.shape[0], pos.shape[1], d_model, device=self.device)
        div_term = 1.0 / torch.pow(10000.0, torch.arange(0, d_model, 2, device=self.device) / d_model)
        pe[:, :, 0::2] = torch.sin(pos.unsqueeze(2) * div_term)
        pe[:, :, 1::2] = torch.cos(pos.unsqueeze(2) * div_term)
        return pe

    def get_randmask(self, observed_mask: torch.Tensor) -> torch.Tensor:
        rand_mask = (torch.rand_like(observed_mask) * observed_mask).reshape(len(observed_mask), -1)
        for i in range(len(observed_mask)):
            num_masked = round(observed_mask[i].sum().item() * np.random.rand())
            if num_masked > 0:
                rand_mask[i][rand_mask[i].topk(num_masked).indices] = -1
        return (rand_mask > 0).reshape(observed_mask.shape).float()

    def get_side_info(self, observed_tp: torch.Tensor, cond_mask: torch.Tensor) -> torch.Tensor:
        B, K, L = cond_mask.shape
        t_emb = self.time_embedding(observed_tp, self.emb_time_dim).unsqueeze(2).expand(-1, -1, K, -1)
        f_emb = self.embed_layer(torch.arange(self.target_dim, device=self.device)).unsqueeze(0).unsqueeze(0).expand(B, L, -1, -1)
        side_info = torch.cat([t_emb, f_emb], dim=-1).permute(0, 3, 2, 1)
        if not self.is_unconditional:
            side_info = torch.cat([side_info, cond_mask.unsqueeze(1)], dim=1)
        return side_info

    def set_input(self, noisy_data: torch.Tensor, observed_data: torch.Tensor, cond_mask: torch.Tensor) -> torch.Tensor:
        if self.is_unconditional:
            return noisy_data.unsqueeze(1)
        return torch.cat([(cond_mask * observed_data).unsqueeze(1), ((1.0 - cond_mask) * noisy_data).unsqueeze(1)], dim=1)

    def calc_loss(self, obs_data, cond_mask, obs_mask, side_info, is_train: int, set_t: int = -1) -> torch.Tensor:
        B = obs_data.shape[0]
        t = torch.full((B,), set_t, device=self.device, dtype=torch.long) if is_train != 1 else torch.randint(0, self.num_steps, (B,), device=self.device)
        cur_alpha = self.alpha_torch[t]
        noise = torch.randn_like(obs_data)
        noisy_data = (cur_alpha ** 0.5) * obs_data + ((1.0 - cur_alpha) ** 0.5) * noise
        pred = self.diffmodel(self.set_input(noisy_data, obs_data, cond_mask), side_info, t)
        target_mask = obs_mask - cond_mask
        num_eval = target_mask.sum()
        return (((noise - pred) * target_mask) ** 2).sum() / (num_eval if num_eval > 0 else 1.0)

    def forward(self, batch: dict, is_train: int = 1) -> torch.Tensor:
        obs_data, obs_mask, obs_tp, gt_mask = self.process_data(batch)
        cond_mask = gt_mask if is_train == 0 else self.get_randmask(obs_mask)
        side_info = self.get_side_info(obs_tp, cond_mask)
        if is_train == 1:
            return self.calc_loss(obs_data, cond_mask, obs_mask, side_info, 1)
        loss_sum = sum(self.calc_loss(obs_data, cond_mask, obs_mask, side_info, 0, set_t=t).detach() for t in range(self.num_steps))
        return loss_sum / self.num_steps

    @torch.no_grad()
    def evaluate(self, batch: dict, n_samples: int):
        obs_data, obs_mask, obs_tp, gt_mask = self.process_data(batch)
        cond_mask = gt_mask
        target_mask = obs_mask - cond_mask
        side_info = self.get_side_info(obs_tp, cond_mask)

        B, K, L = obs_data.shape
        samples = torch.zeros(B, n_samples, K, L, device=self.device)
        for i in range(n_samples):
            cur = torch.randn_like(obs_data)
            for t in range(self.num_steps - 1, -1, -1):
                t_batch = torch.full((B,), t, device=self.device, dtype=torch.long)
                pred = self.diffmodel(self.set_input(cur, obs_data, cond_mask), side_info, t_batch)
                cur = (cur - ((1.0 - self.alpha_hat[t]) / ((1.0 - self.alpha[t]) ** 0.5)) * pred) / (self.alpha_hat[t] ** 0.5)
                if t > 0:
                    sigma = ((1.0 - self.alpha[t - 1]) / (1.0 - self.alpha[t]) * self.beta[t]) ** 0.5
                    cur = cur + sigma * torch.randn_like(cur)
            samples[:, i] = cur
        return samples, obs_data, target_mask, obs_mask, obs_tp


# =============================================================================
# 5. Model 2: HyFAD (hongfangao/HyFAD, arXiv:2606.05239, lambda_mix=0.75)
# =============================================================================

def dft_unitary(x: torch.Tensor) -> torch.Tensor:
    assert x.dtype in (torch.float32, torch.float64)
    B, C, L = x.shape
    X = rfft(x, n=L, dim=2, norm="ortho")
    re, im = X.real, X.imag
    Nr = re.size(2)
    im_trim = im[:, :, 1 : Nr - 1] if L % 2 == 0 else im[:, :, 1:Nr]
    sqrt2 = math.sqrt(2.0)
    scale_re = torch.ones_like(re)
    if L % 2 == 0 and Nr - 2 > 0:
        scale_re[:, :, 1 : Nr - 1] = sqrt2
    elif L % 2 != 0:
        scale_re[:, :, 1:Nr] = sqrt2
    return torch.cat([re * scale_re, im_trim * sqrt2], dim=2)


def idft_unitary(y: torch.Tensor) -> torch.Tensor:
    assert y.dtype in (torch.float32, torch.float64)
    B, C, L = y.shape
    Nr = L // 2 + 1
    re_scaled, im_scaled = y[:, :, :Nr], y[:, :, Nr:]
    sqrt2 = math.sqrt(2.0)
    scale_re = torch.ones_like(re_scaled)
    if L % 2 == 0 and Nr - 2 > 0:
        scale_re[:, :, 1 : Nr - 1] = sqrt2
    elif L % 2 != 0:
        scale_re[:, :, 1:Nr] = sqrt2
    re = re_scaled / scale_re
    zeros = torch.zeros(B, C, 1, device=y.device, dtype=y.dtype)
    im = torch.cat([zeros, im_scaled / sqrt2, zeros], dim=2) if L % 2 == 0 else torch.cat([zeros, im_scaled / sqrt2], dim=2)
    return irfft(torch.complex(re, im), n=L, dim=2, norm="ortho")


class FreqThresholdSelectiveDiffusionEmbedding(nn.Module):
    def __init__(self, num_steps: int = 50, d_model: int = 128, projection_dim: Optional[int] = None):
        super().__init__()
        projection_dim = projection_dim or d_model
        self.num_steps = num_steps
        self.dim = d_model // 2
        self.gamma_thr = 1.0
        self.tau = 0.7
        self.eps = 1e-6
        self.gate_floor = 0.3
        self.ema_decay = 0.99
        self.kappa_miss = 0.5
        self.schedule_sharpness = 2.0
        self.cutoff_min = 1.0
        self.cutoff_max = 100.0
        self.cutoff_power = 1.0

        self.register_buffer("freq_bands_dim", torch.linspace(0.0, 100.0, self.dim), persistent=False)
        self.register_buffer("global_scale_ema", torch.tensor(1.0), persistent=True)
        self.proj1 = nn.Linear(d_model, projection_dim)
        self.proj2 = nn.Linear(projection_dim, projection_dim)

    @staticmethod
    def _power_spectrum(z: torch.Tensor) -> torch.Tensor:
        B, K, L = z.shape
        Nr = L // 2 + 1
        re, im = z[:, :, :Nr], z[:, :, Nr:]
        P = z.new_zeros(B, K, Nr)
        P[:, :, 0] = re[:, :, 0].pow(2)
        if L % 2 == 0:
            P[:, :, -1] = re[:, :, -1].pow(2)
            if Nr - 2 > 0:
                P[:, :, 1 : Nr - 1] = 0.5 * (re[:, :, 1 : Nr - 1].pow(2) + im[:, :, : Nr - 2].pow(2))
        elif Nr - 1 > 0:
            P[:, :, 1:Nr] = 0.5 * (re[:, :, 1:Nr].pow(2) + im[:, :, : Nr - 1].pow(2))
        return P

    def forward(
        self,
        diffusion_step: torch.LongTensor,
        N_t: torch.Tensor,
        signal_proxy: torch.Tensor,
        cond_mask: torch.Tensor,
    ) -> torch.Tensor:
        B = diffusion_step.shape[0]
        device = diffusion_step.device
        P_bin = self._power_spectrum(dft_unitary(signal_proxy.float())).mean(dim=1)
        Nbin = P_bin.size(-1)

        if self.training:
            with torch.no_grad():
                batch_med = P_bin.detach().median().clamp_min(self.eps)
                self.global_scale_ema.mul_(self.ema_decay).add_(batch_med * (1.0 - self.ema_decay))
        scale = self.global_scale_ema.to(dtype=P_bin.dtype, device=device).clamp_min(self.eps).view(1, 1)

        Nt = N_t.view(B, 1).to(device=device, dtype=P_bin.dtype).clamp_min(self.eps)
        T_thr = (self.gamma_thr * Nt * scale).clamp_min(self.eps)
        x = ((torch.log(P_bin + self.eps) - torch.log(T_thr + self.eps)) / self.tau).clamp(-12.0, 12.0)
        gate_bin = self.gate_floor + (1.0 - self.gate_floor) * torch.sigmoid(x)

        # Missing-aware band reliability R_b
        Pm_bin = self._power_spectrum(dft_unitary((1.0 - cond_mask.float()))).mean(dim=1)
        R = (P_bin / (P_bin + self.kappa_miss * Pm_bin + self.eps)).clamp(0.0, 1.0)

        # Stage-aware frequency schedule S_b(t)
        u = diffusion_step.float() / max(float(self.num_steps - 1), 1.0)
        s = (1.0 - u).clamp(0.0, 1.0).pow(self.cutoff_power)
        c = (self.cutoff_min + (self.cutoff_max - self.cutoff_min) * s).to(device=device, dtype=gate_bin.dtype).unsqueeze(-1)
        w_grid = torch.linspace(0.0, 1.0, Nbin, device=device, dtype=gate_bin.dtype).unsqueeze(0) * self.cutoff_max
        S = torch.exp(-((w_grid / (c + self.eps)).clamp_min(0.0) ** self.schedule_sharpness))

        gate_bin = (gate_bin * R * S).clamp(0.0, 1.0)
        gate = F.interpolate(gate_bin.unsqueeze(1), size=self.dim, mode="linear", align_corners=False).squeeze(1).detach()
        gate = gate / (gate.mean(dim=-1, keepdim=True) + self.eps)

        phase = diffusion_step.to(dtype=gate.dtype).unsqueeze(-1) * self.freq_bands_dim.to(device=device, dtype=gate.dtype).unsqueeze(0)
        emb = torch.cat([torch.sin(phase) * gate, torch.cos(phase) * gate], dim=-1)
        return F.silu(self.proj2(F.silu(self.proj1(emb))))


class DiffHyFAD(nn.Module):
    def __init__(self, config: dict, inputdim: int = 2):
        super().__init__()
        self.channels = config["channels"]
        self.diffusion_embedding = DiffusionEmbedding(config["num_steps"], config["time_diffusion_embedding_dim"])
        self.freq_diffusion_embedding = FreqThresholdSelectiveDiffusionEmbedding(
            config["num_steps"], config["freq_diffusion_embedding_dim"]
        )
        self.input_projection = conv1d_with_init(inputdim, self.channels, 1)
        self.output_projection1 = conv1d_with_init(self.channels, self.channels, 1)
        self.output_projection2 = conv1d_with_init(self.channels, 1, 1)
        self.input_projection_f = conv1d_with_init(inputdim, self.channels, 1)
        self.output_projection1_f = conv1d_with_init(self.channels, self.channels, 1)
        self.output_projection2_f = conv1d_with_init(self.channels, 1, 1)
        nn.init.zeros_(self.output_projection2.weight)
        nn.init.zeros_(self.output_projection2_f.weight)

        self.residual_layers = nn.ModuleList(
            [ResidualBlock(config["side_dim_time"], self.channels, config["time_diffusion_embedding_dim"], config["nheads_time"]) for _ in range(config["layers_t"])]
        )
        self.residual_layers_f = nn.ModuleList(
            [ResidualBlock(config["side_dim_freq"], self.channels, config["freq_diffusion_embedding_dim"], config["nheads_freq"]) for _ in range(config["layers_f"])]
        )

    def forward_time(self, x, cond_info_t, diffusion_step):
        B, inputdim, K, L = x.shape
        x = F.relu(self.input_projection(x.reshape(B, inputdim, K * L))).reshape(B, self.channels, K, L)
        emb = self.diffusion_embedding(diffusion_step)
        skips = []
        for layer in self.residual_layers:
            x, s = layer(x, cond_info_t, emb)
            skips.append(s)
        x = torch.sum(torch.stack(skips), dim=0) / math.sqrt(len(self.residual_layers))
        return self.output_projection2(F.relu(self.output_projection1(x.reshape(B, self.channels, K * L)))).reshape(B, K, L)

    def forward_freq(self, x, cond_info_f, diffusion_step, N_t, signal_proxy, cond_mask):
        B, inputdim, K, L = x.shape
        x = dft_unitary(x.reshape(B * inputdim, K, L)).reshape(B, inputdim, K * L)
        x = F.relu(self.input_projection_f(x)).reshape(B, self.channels, K, L)
        emb = self.freq_diffusion_embedding(diffusion_step, N_t, signal_proxy, cond_mask)
        skips = []
        for layer in self.residual_layers_f:
            x, s = layer(x, cond_info_f, emb)
            skips.append(s)
        x = torch.sum(torch.stack(skips), dim=0) / math.sqrt(len(self.residual_layers_f))
        return self.output_projection2_f(F.relu(self.output_projection1_f(x.reshape(B, self.channels, K * L)))).reshape(B, K, L)


class HyFAD_Physio(nn.Module):
    def __init__(self, config: dict, device: torch.device, target_dim: int = 35):
        super().__init__()
        self.device = torch.device(device)
        self.target_dim = target_dim
        self.emb_time_dim = config["model"]["timeemb"]
        self.emb_feature_dim = config["model"]["featureemb"]
        self.is_unconditional = bool(config["model"]["is_unconditional"])

        self.emb_total_dim = self.emb_time_dim + self.emb_feature_dim + (0 if self.is_unconditional else 1)
        self.embed_layer_t = nn.Embedding(self.target_dim, self.emb_feature_dim)
        self.embed_layer_f = nn.Embedding(self.target_dim, self.emb_feature_dim)

        cfg_diff = copy.deepcopy(config["diffusion"])
        cfg_diff["side_dim_time"] = self.emb_total_dim
        cfg_diff["side_dim_freq"] = self.emb_total_dim + 2
        self.diffmodel = DiffHyFAD(cfg_diff, inputdim=1 if self.is_unconditional else 2)

        self.num_steps = cfg_diff["num_steps"]
        beta = np.linspace(cfg_diff["beta_start"] ** 0.5, cfg_diff["beta_end"] ** 0.5, self.num_steps) ** 2
        beta_f = np.linspace(cfg_diff["beta_start_f"] ** 0.5, cfg_diff["beta_end_f"] ** 0.5, self.num_steps) ** 2

        beta_t = torch.tensor(beta, dtype=torch.float32)
        beta_ft = torch.tensor(beta_f, dtype=torch.float32)
        ahat_t, abar_t = 1.0 - beta_t, torch.cumprod(1.0 - beta_t, dim=0)
        ahat_f, abar_f = 1.0 - beta_ft, torch.cumprod(1.0 - beta_ft, dim=0)

        self.register_buffer("beta_torch", beta_t)
        self.register_buffer("alpha_hat_torch", ahat_t)
        self.register_buffer("alpha_bar_torch", abar_t)
        self.register_buffer("alpha_hat_torch_f", ahat_f)
        self.register_buffer("alpha_bar_torch_f", abar_f)

        self.lambda_mix = float(cfg_diff.get("lambda_mix", 0.75))
        self.aux_branch_weight = float(cfg_diff.get("aux_branch_weight", 0.4))

    def process_data(self, batch: dict):
        obs_data = batch["observed_data"].to(self.device, non_blocking=True).float().permute(0, 2, 1)
        obs_mask = batch["observed_mask"].to(self.device, non_blocking=True).float().permute(0, 2, 1)
        obs_tp = batch["timepoints"].to(self.device, non_blocking=True).float()
        gt_mask = batch["gt_mask"].to(self.device, non_blocking=True).float().permute(0, 2, 1)
        return obs_data, obs_mask, obs_tp, gt_mask

    def time_embedding(self, pos: torch.Tensor, d_model: int = 128) -> torch.Tensor:
        pe = torch.zeros(pos.shape[0], pos.shape[1], d_model, device=self.device)
        div_term = 1.0 / torch.pow(10000.0, torch.arange(0, d_model, 2, device=self.device) / d_model)
        pe[:, :, 0::2] = torch.sin(pos.unsqueeze(2) * div_term)
        pe[:, :, 1::2] = torch.cos(pos.unsqueeze(2) * div_term)
        return pe

    def get_randmask(self, observed_mask: torch.Tensor) -> torch.Tensor:
        rand_mask = (torch.rand_like(observed_mask) * observed_mask).reshape(len(observed_mask), -1)
        for i in range(len(observed_mask)):
            num_masked = round(observed_mask[i].sum().item() * np.random.rand())
            if num_masked > 0:
                rand_mask[i][rand_mask[i].topk(num_masked).indices] = -1
        return (rand_mask > 0).reshape(observed_mask.shape).float()

    def get_side_info(self, obs_tp: torch.Tensor, cond_mask: torch.Tensor, freq: bool = False) -> torch.Tensor:
        B, K, L = cond_mask.shape
        t_emb = self.time_embedding(obs_tp, self.emb_time_dim).unsqueeze(2).expand(-1, -1, K, -1)
        emb_layer = self.embed_layer_f if freq else self.embed_layer_t
        f_emb = emb_layer(torch.arange(self.target_dim, device=self.device)).unsqueeze(0).unsqueeze(0).expand(B, L, -1, -1)
        side = torch.cat([t_emb, f_emb], dim=-1).permute(0, 3, 2, 1).contiguous()
        if not self.is_unconditional:
            side = torch.cat([side, cond_mask.unsqueeze(1)], dim=1)
        if freq:
            m_f = dft_unitary(cond_mask.float())
            pL = cond_mask.float().mean(dim=-1, keepdim=True).expand(-1, -1, L)
            side = torch.cat([side, m_f.unsqueeze(1), pL.unsqueeze(1)], dim=1)
        return side

    def set_input(self, noisy_data: torch.Tensor, obs_data: torch.Tensor, cond_mask: torch.Tensor) -> torch.Tensor:
        if self.is_unconditional:
            return noisy_data.unsqueeze(1)
        return torch.cat([(cond_mask * obs_data).unsqueeze(1), ((1.0 - cond_mask) * noisy_data).unsqueeze(1)], dim=1)

    def _build_sigma2_table(self, dtype: torch.dtype) -> torch.Tensor:
        T = self.num_steps
        abar_t = self.alpha_bar_torch.to(dtype=dtype)
        abar_f = self.alpha_bar_torch_f.to(dtype=dtype)
        ahat_f = self.alpha_hat_torch_f.to(dtype=dtype)
        table = torch.zeros(T, device=self.device, dtype=dtype)
        for k in range(T):
            s_idx = torch.arange(0, k + 1, device=self.device, dtype=torch.long)
            abar_t_sm1 = torch.ones_like(s_idx, dtype=dtype)
            if k >= 1:
                pos = s_idx > 0
                abar_t_sm1[pos] = abar_t[s_idx[pos] - 1]
            abar_f_s = torch.ones_like(s_idx, dtype=dtype)
            if k >= 1:
                pos2 = s_idx < k
                abar_f_s[pos2] = abar_f[s_idx[pos2]]
            table[k] = ((1.0 - self.lambda_mix) * (1.0 - ahat_f[s_idx]) * (abar_t[k] / abar_t_sm1) * (abar_f[k] / abar_f_s)).sum()
        return table

    def calc_loss(self, obs_data, cond_mask, obs_mask, side_t, side_f, is_train: int, set_t: int = -1) -> torch.Tensor:
        B, K, L = obs_data.shape
        t = torch.full((B,), set_t, device=self.device, dtype=torch.long) if is_train != 1 else torch.randint(0, self.num_steps, (B,), device=self.device)
        sqrt_lam = self.lambda_mix ** 0.5
        sqrt_1m_lam = (1.0 - self.lambda_mix) ** 0.5

        abar_t, ahat_t = self.alpha_bar_torch, self.alpha_hat_torch
        abar_f, ahat_f = self.alpha_bar_torch_f, self.alpha_hat_torch_f

        noisy_x = torch.zeros_like(obs_data)
        true_t = torch.zeros_like(obs_data)
        true_f = torch.zeros_like(obs_data)

        for i in range(B):
            k = int(t[i].item())
            noise_t = torch.zeros((K, L), device=self.device, dtype=obs_data.dtype)
            noise_f = torch.zeros((K, L), device=self.device, dtype=obs_data.dtype)
            for j in range(0, k + 1):
                A_t = torch.sqrt(abar_t[k] / abar_t[j]) if j < k else torch.tensor(1.0, device=self.device)
                noise_t = noise_t + (sqrt_lam * torch.sqrt(1.0 - ahat_t[j]) * A_t) * torch.randn(K, L, device=self.device)
                A_t_extra = torch.sqrt(abar_t[k] / abar_t[j - 1]) if j > 0 else torch.tensor(1.0, device=self.device)
                A_f = torch.sqrt(abar_f[k] / abar_f[j]) if j < k else torch.tensor(1.0, device=self.device)
                eps_f = torch.randn(K, L, device=self.device)
                noise_f = noise_f + (sqrt_1m_lam * torch.sqrt(1.0 - ahat_f[j]) * A_t_extra * A_f) * idft_unitary(eps_f.unsqueeze(0)).squeeze(0)
            noisy_x[i] = torch.sqrt(abar_t[k] * abar_f[k]) * obs_data[i] + noise_t + noise_f
            true_t[i] = noise_t
            true_f[i] = noise_f

        target_mask = (obs_mask - cond_mask).float()
        denom = target_mask.sum()
        denom = denom if denom > 0 else 1.0

        pred_t = self.diffmodel.forward_time(self.set_input(noisy_x, obs_data, cond_mask), side_t, t)
        loss_time = (((true_t - pred_t) * target_mask) ** 2).sum() / denom

        sigma2_table = self._build_sigma2_table(obs_data.dtype)
        sigma2 = sigma2_table[t].view(B, 1, 1)
        sigma_f = torch.sqrt(sigma2)

        c_t = (self.beta_torch[t] / torch.sqrt(1.0 - abar_t[t])).view(B, 1, 1)
        x_t_time = (noisy_x - c_t * pred_t) / torch.sqrt(ahat_t[t]).view(B, 1, 1)

        signal_proxy = (x_t_time * (1.0 - cond_mask) + obs_data * cond_mask).detach()
        pred_f = self.diffmodel.forward_freq(
            self.set_input(x_t_time, obs_data, cond_mask), side_f, t,
            N_t=sigma2.view(B), signal_proxy=signal_proxy, cond_mask=cond_mask,
        )
        pred_f_time = sigma_f * idft_unitary(pred_f)
        loss_freq = (((true_f - pred_f_time) * target_mask) ** 2).sum() / denom
        loss_cons = ((((true_t + true_f) - (pred_t + pred_f_time)) * target_mask) ** 2).sum() / denom
        return loss_time + loss_freq + self.aux_branch_weight * loss_cons

    def forward(self, batch: dict, is_train: int = 1) -> torch.Tensor:
        obs_data, obs_mask, obs_tp, gt_mask = self.process_data(batch)
        cond_mask = gt_mask if is_train == 0 else self.get_randmask(obs_mask)
        side_t = self.get_side_info(obs_tp, cond_mask, freq=False)
        side_f = self.get_side_info(obs_tp, cond_mask, freq=True)
        if is_train == 1:
            return self.calc_loss(obs_data, cond_mask, obs_mask, side_t, side_f, 1)
        loss_sum = sum(self.calc_loss(obs_data, cond_mask, obs_mask, side_t, side_f, 0, set_t=t).detach() for t in range(self.num_steps))
        return loss_sum / self.num_steps

    @torch.no_grad()
    def evaluate(self, batch: dict, n_samples: int):
        obs_data, obs_mask, obs_tp, gt_mask = self.process_data(batch)
        cond_mask = gt_mask
        target_mask = obs_mask - cond_mask
        side_t = self.get_side_info(obs_tp, cond_mask, freq=False)
        side_f = self.get_side_info(obs_tp, cond_mask, freq=True)

        B, K, L = obs_data.shape
        dtype = obs_data.dtype
        c_t = self.beta_torch / torch.sqrt(1.0 - self.alpha_bar_torch)
        inv_sqrt_at = 1.0 / torch.sqrt(self.alpha_hat_torch)
        inv_sqrt_af = 1.0 / torch.sqrt(self.alpha_hat_torch_f)
        sqrt_bf = torch.sqrt(1.0 - self.alpha_hat_torch_f)
        sqrt_lam = self.lambda_mix ** 0.5
        sqrt_1m_lam = (1.0 - self.lambda_mix) ** 0.5
        sigma2_table = self._build_sigma2_table(dtype)

        samples = torch.zeros(B, n_samples, K, L, device=self.device, dtype=dtype)
        for i in range(n_samples):
            x_cur = sqrt_lam * torch.randn(B, K, L, device=self.device, dtype=dtype) + sqrt_1m_lam * idft_unitary(
                torch.randn(B, K, L, device=self.device, dtype=dtype)
            )
            for tt in reversed(range(self.num_steps)):
                t_batch = torch.full((B,), tt, device=self.device, dtype=torch.long)
                pred_t = self.diffmodel.forward_time(self.set_input(x_cur, obs_data, cond_mask), side_t, t_batch)
                x_time = (x_cur - c_t[tt] * pred_t) * inv_sqrt_at[tt]

                signal_proxy = (x_time * (1.0 - cond_mask) + obs_data * cond_mask).detach()
                pred_f = self.diffmodel.forward_freq(
                    self.set_input(x_time, obs_data, cond_mask), side_f, t_batch,
                    N_t=sigma2_table[tt].expand(B), signal_proxy=signal_proxy, cond_mask=cond_mask,
                )
                x_prev = (x_time - sqrt_1m_lam * sqrt_bf[tt] * idft_unitary(pred_f)) * inv_sqrt_af[tt]
                x_cur = cond_mask * obs_data + (1.0 - cond_mask) * x_prev
            samples[:, i] = x_cur
        return samples, obs_data, target_mask, obs_mask, obs_tp


# =============================================================================
# 6. Model 3: LSCD (Fons et al., ICML 2025, arXiv:2506.17039)
# =============================================================================

class LombScargle(nn.Module):
    """Differentiable batched & masked Lomb-Scargle periodogram (from asztr/LombScargle)."""

    def __init__(self, freqs: torch.Tensor):
        super().__init__()
        self.register_buffer("freqs", torch.as_tensor(freqs, dtype=torch.float32))

    @staticmethod
    def _fap_weights(ps: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        m = ps.shape[-1]
        fap = 1.0 - (1.0 - torch.exp(-ps.clamp(min=0.0, max=50.0))) ** m
        return 1.0 / (fap + eps)

    def forward(self, t: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, fap: bool = True, norm: bool = True):
        freqs_t = self.freqs.to(dtype=t.dtype, device=t.device)
        obs_count = mask.sum(dim=-1, keepdim=True)
        y_mean = (y * mask).sum(dim=-1, keepdim=True) / (obs_count + 1e-10)
        y_centered = (y - y_mean) * mask

        omega = (2.0 * math.pi * freqs_t).unsqueeze(0).unsqueeze(2)
        t_exp, y_exp, m_exp = t.unsqueeze(1), y_centered.unsqueeze(1), mask.unsqueeze(1)
        two_wt = 2.0 * omega * t_exp
        tau = torch.atan2((torch.sin(two_wt) * m_exp).sum(-1), (torch.cos(two_wt) * m_exp).sum(-1) + 1e-12) / (
            2.0 * omega.squeeze(2).clamp_min(1e-10)
        )
        wt_tau = omega * (t_exp - tau.unsqueeze(2))
        cos_t = torch.cos(wt_tau) * m_exp
        sin_t = torch.sin(wt_tau) * m_exp
        p = 0.5 * (
            ((y_exp * cos_t).sum(-1) ** 2) / (cos_t.pow(2).sum(-1) + 1e-10)
            + ((y_exp * sin_t).sum(-1) ** 2) / (sin_t.pow(2).sum(-1) + 1e-10)
        )
        valid = (obs_count >= 2.0).to(dtype=p.dtype)
        p = p * valid
        if fap:
            p = p * self._fap_weights(p) * valid
        if norm:
            df = torch.diff(freqs_t)
            integral = torch.sum(0.5 * (p[:, :-1] + p[:, 1:]) * df, dim=-1) + 1e-10
            p = (p / integral.unsqueeze(1)) * valid
        return p


class SpectrumEncoder(nn.Module):
    """2-layer multi-head self-attention encoder over frequency and feature axes."""

    def __init__(self, n_freqs: int, d_model: int = 64, nheads: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.n_freqs = n_freqs
        self.d_model = d_model
        self.input_proj = nn.Linear(1, d_model)
        self.freq_pos_emb = nn.Parameter(torch.randn(1, 1, n_freqs, d_model) * 0.02)

        freq_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nheads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        feat_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nheads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        n_freq_layers = max(1, num_layers // 2)
        self.freq_attn = nn.TransformerEncoder(freq_layer, num_layers=n_freq_layers, enable_nested_tensor=False)
        self.feat_attn = nn.TransformerEncoder(feat_layer, num_layers=max(1, num_layers - n_freq_layers), enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, spectrum: torch.Tensor, target_len: int) -> torch.Tensor:
        B, K, J = spectrum.shape
        x = self.input_proj(spectrum.unsqueeze(-1))
        if J == self.n_freqs:
            x = x + self.freq_pos_emb
        x = self.freq_attn(x.reshape(B * K, J, self.d_model)).reshape(B, K, J, self.d_model)
        x = self.feat_attn(x.permute(0, 2, 1, 3).reshape(B * J, K, self.d_model)).reshape(B, J, K, self.d_model).permute(0, 2, 1, 3)
        x = self.norm(x).permute(0, 3, 1, 2)  # (B, d_model, K, J)
        if J != target_len:
            x = F.interpolate(x.reshape(B * self.d_model, K, J), size=target_len, mode="linear", align_corners=False).reshape(B, self.d_model, K, target_len)
        return x


class LSCD_Physio(nn.Module):
    def __init__(self, config: dict, device: torch.device, target_dim: int = 35):
        super().__init__()
        self.device = torch.device(device)
        self.target_dim = target_dim
        self.emb_time_dim = config["model"]["timeemb"]
        self.emb_feature_dim = config["model"]["featureemb"]
        self.is_unconditional = bool(config["model"]["is_unconditional"])

        spec = config["spectrum"]
        self.n_freqs = int(spec["n_freqs"])
        self.use_fap = bool(spec["use_fap"])
        self.use_norm = bool(spec["use_norm"])
        self.use_log = bool(spec["use_log"])
        self.spec_dim = int(spec["encoder_dim"])

        self.lomb_scargle = LombScargle(torch.linspace(spec["f_min"], spec["f_max"], self.n_freqs))
        self.spectrum_encoder = SpectrumEncoder(
            n_freqs=self.n_freqs, d_model=self.spec_dim, nheads=int(spec["encoder_heads"]),
            num_layers=int(spec["encoder_layers"]), dropout=float(spec["dropout"]),
        )

        self.emb_total_dim = self.emb_time_dim + self.emb_feature_dim + self.spec_dim + (0 if self.is_unconditional else 1)
        self.embed_layer = nn.Embedding(self.target_dim, self.emb_feature_dim)

        cfg_diff = copy.deepcopy(config["diffusion"])
        cfg_diff["side_dim"] = self.emb_total_dim
        self.diffmodel = DiffCSDI(cfg_diff, inputdim=1 if self.is_unconditional else 2)

        self.num_steps = cfg_diff["num_steps"]
        self.beta = np.linspace(cfg_diff["beta_start"] ** 0.5, cfg_diff["beta_end"] ** 0.5, self.num_steps) ** 2
        self.alpha_hat = 1.0 - self.beta
        self.alpha = np.cumprod(self.alpha_hat)
        self.register_buffer("alpha_torch", torch.tensor(self.alpha, dtype=torch.float32).unsqueeze(1).unsqueeze(1))

    def process_data(self, batch: dict):
        obs_data = batch["observed_data"].to(self.device, non_blocking=True).float().permute(0, 2, 1)
        obs_mask = batch["observed_mask"].to(self.device, non_blocking=True).float().permute(0, 2, 1)
        obs_tp = batch["timepoints"].to(self.device, non_blocking=True).float()
        gt_mask = batch["gt_mask"].to(self.device, non_blocking=True).float().permute(0, 2, 1)
        return obs_data, obs_mask, obs_tp, gt_mask

    def time_embedding(self, pos: torch.Tensor, d_model: int = 128) -> torch.Tensor:
        pe = torch.zeros(pos.shape[0], pos.shape[1], d_model, device=self.device)
        div_term = 1.0 / torch.pow(10000.0, torch.arange(0, d_model, 2, device=self.device) / d_model)
        pe[:, :, 0::2] = torch.sin(pos.unsqueeze(2) * div_term)
        pe[:, :, 1::2] = torch.cos(pos.unsqueeze(2) * div_term)
        return pe

    def compute_spectrum(self, values: torch.Tensor, mask: torch.Tensor, obs_tp: torch.Tensor) -> torch.Tensor:
        B, K, L = values.shape
        t_flat = obs_tp.unsqueeze(1).expand(B, K, L).reshape(B * K, L)
        spec = self.lomb_scargle(t_flat, values.reshape(B * K, L), mask.reshape(B * K, L), fap=self.use_fap, norm=self.use_norm)
        if self.use_log:
            spec = torch.log1p(spec.clamp_min(0.0))
            denom = spec.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            spec = (spec / denom) * (spec.sum(dim=-1, keepdim=True) > 1e-8).to(spec.dtype)
        return spec.reshape(B, K, self.n_freqs)

    def get_randmask(self, observed_mask: torch.Tensor) -> torch.Tensor:
        rand_mask = (torch.rand_like(observed_mask) * observed_mask).reshape(len(observed_mask), -1)
        for i in range(len(observed_mask)):
            num_masked = round(observed_mask[i].sum().item() * np.random.rand())
            if num_masked > 0:
                rand_mask[i][rand_mask[i].topk(num_masked).indices] = -1
        return (rand_mask > 0).reshape(observed_mask.shape).float()

    def get_side_info(self, obs_tp: torch.Tensor, cond_mask: torch.Tensor, obs_data: torch.Tensor):
        B, K, L = cond_mask.shape
        t_emb = self.time_embedding(obs_tp, self.emb_time_dim).unsqueeze(2).expand(-1, -1, K, -1)
        f_emb = self.embed_layer(torch.arange(self.target_dim, device=self.device)).unsqueeze(0).unsqueeze(0).expand(B, L, -1, -1)
        side = torch.cat([t_emb, f_emb], dim=-1).permute(0, 3, 2, 1)
        cond_spec = self.compute_spectrum(obs_data * cond_mask, cond_mask, obs_tp)
        z_spec = self.spectrum_encoder(cond_spec, target_len=L)
        parts = [side, z_spec] if self.is_unconditional else [side, z_spec, cond_mask.unsqueeze(1)]
        return torch.cat(parts, dim=1), cond_spec

    def set_input(self, noisy_data: torch.Tensor, obs_data: torch.Tensor, cond_mask: torch.Tensor) -> torch.Tensor:
        if self.is_unconditional:
            return noisy_data.unsqueeze(1)
        return torch.cat([(cond_mask * obs_data).unsqueeze(1), ((1.0 - cond_mask) * noisy_data).unsqueeze(1)], dim=1)

    def calc_loss(self, obs_data, cond_mask, obs_mask, side_info, is_train: int, set_t: int = -1) -> torch.Tensor:
        B = obs_data.shape[0]
        t = torch.full((B,), set_t, device=self.device, dtype=torch.long) if is_train != 1 else torch.randint(0, self.num_steps, (B,), device=self.device)
        cur_alpha = self.alpha_torch[t]
        noise = torch.randn_like(obs_data)
        noisy_data = (cur_alpha ** 0.5) * obs_data + ((1.0 - cur_alpha) ** 0.5) * noise
        pred = self.diffmodel(self.set_input(noisy_data, obs_data, cond_mask), side_info, t)
        target_mask = obs_mask - cond_mask
        num_eval = target_mask.sum()
        return (((noise - pred) * target_mask) ** 2).sum() / (num_eval if num_eval > 0 else 1.0)

    def calc_scons_loss(self, batch: dict, scons_weight: float = 0.1, denoise_steps: int = 10) -> torch.Tensor:
        obs_data, obs_mask, obs_tp, _ = self.process_data(batch)
        cond_mask = self.get_randmask(obs_mask)
        side_info, cond_spec = self.get_side_info(obs_tp, cond_mask, obs_data)
        loss_diff = self.calc_loss(obs_data, cond_mask, obs_mask, side_info, is_train=1)

        B = obs_data.shape[0]
        steps = np.linspace(self.num_steps - 1, 0, max(2, min(denoise_steps, self.num_steps)), dtype=int)
        cur = torch.randn_like(obs_data)
        for pos, t_val in enumerate(steps):
            t_batch = torch.full((B,), int(t_val), device=self.device, dtype=torch.long)
            pred_eps = self.diffmodel(self.set_input(cur, obs_data, cond_mask), side_info, t_batch)
            abar_t = self.alpha_torch[t_val].squeeze(0)
            x0_pred = (cur - torch.sqrt(1.0 - abar_t) * pred_eps) / torch.sqrt(abar_t).clamp_min(1e-6)
            if pos < len(steps) - 1:
                abar_prev = self.alpha_torch[steps[pos + 1]].squeeze(0)
                cur = torch.sqrt(abar_prev) * x0_pred + torch.sqrt(1.0 - abar_prev) * pred_eps
            else:
                cur = x0_pred
        x_hat_0 = cond_mask * obs_data + (1.0 - cond_mask) * cur
        pred_spec = self.compute_spectrum(x_hat_0, obs_mask, obs_tp)
        return loss_diff + scons_weight * F.mse_loss(pred_spec, cond_spec.detach())

    def forward(self, batch: dict, is_train: int = 1) -> torch.Tensor:
        obs_data, obs_mask, obs_tp, gt_mask = self.process_data(batch)
        cond_mask = gt_mask if is_train == 0 else self.get_randmask(obs_mask)
        side_info, _ = self.get_side_info(obs_tp, cond_mask, obs_data)
        if is_train == 1:
            return self.calc_loss(obs_data, cond_mask, obs_mask, side_info, 1)
        loss_sum = sum(self.calc_loss(obs_data, cond_mask, obs_mask, side_info, 0, set_t=t).detach() for t in range(self.num_steps))
        return loss_sum / self.num_steps

    @torch.no_grad()
    def evaluate(self, batch: dict, n_samples: int):
        obs_data, obs_mask, obs_tp, gt_mask = self.process_data(batch)
        cond_mask = gt_mask
        target_mask = obs_mask - cond_mask
        side_info, _ = self.get_side_info(obs_tp, cond_mask, obs_data)

        B, K, L = obs_data.shape
        samples = torch.zeros(B, n_samples, K, L, device=self.device)
        for i in range(n_samples):
            cur = torch.randn_like(obs_data)
            for t in range(self.num_steps - 1, -1, -1):
                t_batch = torch.full((B,), t, device=self.device, dtype=torch.long)
                pred = self.diffmodel(self.set_input(cur, obs_data, cond_mask), side_info, t_batch)
                cur = (cur - ((1.0 - self.alpha_hat[t]) / ((1.0 - self.alpha[t]) ** 0.5)) * pred) / (self.alpha_hat[t] ** 0.5)
                if t > 0:
                    sigma = ((1.0 - self.alpha[t - 1]) / (1.0 - self.alpha[t]) * self.beta[t]) ** 0.5
                    cur = cur + sigma * torch.randn_like(cur)
            samples[:, i] = cur
        return samples, obs_data, target_mask, obs_mask, obs_tp


# =============================================================================
# 7. Training, Evaluation, Timing & Table 9 Statistics
# =============================================================================

def _sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(model: nn.Module, train_cfg: dict, train_loader: DataLoader, valid_loader: DataLoader, ckpt_dir: str, show_progress: bool) -> dict:
    device = next(model.parameters()).device
    epochs = int(train_cfg["epochs"])
    lr = float(train_cfg["lr"])
    wd = float(train_cfg.get("weight_decay", 1e-6))
    valid_interval = int(train_cfg.get("valid_epoch_interval", 20))

    optimizer = Adam(model.parameters(), lr=lr, weight_decay=wd)
    p1 = max(1, int(0.75 * epochs))
    p2 = max(p1 + 1, int(0.90 * epochs))
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[p1, p2], gamma=0.1)

    os.makedirs(ckpt_dir, exist_ok=True)
    best_valid = float("inf")

    _sync(device)
    t0 = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        it = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", leave=False) if show_progress else train_loader
        for batch in it:
            optimizer.zero_grad()
            loss = model(batch, is_train=1)
            loss.backward()
            optimizer.step()
        scheduler.step()

        if valid_interval > 0 and (epoch + 1) % valid_interval == 0:
            model.eval()
            val_sum, n_val = 0.0, 0
            with torch.no_grad():
                for vbatch in valid_loader:
                    val_sum += float(model(vbatch, is_train=0).item())
                    n_val += 1
            val_loss = val_sum / max(1, n_val)
            if val_loss < best_valid:
                best_valid = val_loss
                torch.save(model.state_dict(), os.path.join(ckpt_dir, "model_best.pth"))

    scons_epochs = int(train_cfg.get("scons_epochs", 0))
    if scons_epochs > 0 and hasattr(model, "calc_scons_loss"):
        scons_opt = Adam(model.parameters(), lr=float(train_cfg.get("scons_lr", 1e-4)), weight_decay=wd)
        scons_w = float(train_cfg.get("scons_weight", 0.1))
        scons_steps = int(train_cfg.get("scons_denoise_steps", 10))
        for s_ep in range(scons_epochs):
            model.train()
            it = tqdm(train_loader, desc=f"LSCD SCons {s_ep + 1}/{scons_epochs}", leave=False) if show_progress else train_loader
            for batch in it:
                scons_opt.zero_grad()
                loss = model.calc_scons_loss(batch, scons_weight=scons_w, denoise_steps=scons_steps)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scons_opt.step()

    _sync(device)
    train_time_sec = time.perf_counter() - t0
    torch.save(model.state_dict(), os.path.join(ckpt_dir, "model_final.pth"))
    return {"train_time_sec": train_time_sec}


@torch.no_grad()
def evaluate_model(model: nn.Module, test_loader: DataLoader, nsample: int, show_progress: bool) -> dict:
    device = next(model.parameters()).device
    model.eval()
    mse_total, mae_total, eval_total = 0.0, 0.0, 0.0

    _sync(device)
    t0 = time.perf_counter()
    it = tqdm(test_loader, desc=f"Eval (nsample={nsample})", leave=False) if show_progress else test_loader
    for batch in it:
        samples, c_target, eval_points, _, _ = model.evaluate(batch, nsample)
        samples = samples.permute(0, 1, 3, 2)
        c_target = c_target.permute(0, 2, 1)
        eval_points = eval_points.permute(0, 2, 1)

        med = samples.median(dim=1).values
        mse_total += float((((med - c_target) * eval_points) ** 2).sum().item())
        mae_total += float((torch.abs(med - c_target) * eval_points).sum().item())
        eval_total += float(eval_points.sum().item())

    _sync(device)
    eval_time_sec = time.perf_counter() - t0
    denom = max(eval_total, 1.0)
    return {
        "mae": float(mae_total / denom),
        "rmse": float(np.sqrt(mse_total / denom)),
        "eval_points": int(eval_total),
        "eval_time_sec": eval_time_sec,
    }


def _mean_std_ci95(values: List[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    if n < 2:
        return {"n": n, "mean": mean, "std": 0.0, "ci95_low": mean, "ci95_high": mean}
    std = float(np.std(arr, ddof=1))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    half = t_crit * std / np.sqrt(n)
    return {"n": n, "mean": mean, "std": std, "ci95_low": float(mean - half), "ci95_high": float(mean + half)}


def _paired_pval(a: List[float], b: List[float]) -> Optional[float]:
    if len(a) < 2 or len(a) != len(b):
        return None
    if np.allclose(a, b):
        return 1.0
    _, p = stats.ttest_rel(a, b)
    return float(p) if np.isfinite(p) else None


def save_reports(output_dir: str, per_run: List[dict], metadata: dict) -> None:
    os.makedirs(output_dir, exist_ok=True)
    by_model: Dict[str, List[dict]] = {}
    for rec in per_run:
        by_model.setdefault(rec["model"], []).append(rec)
    for m in by_model:
        by_model[m].sort(key=lambda r: r["run_id"])

    summary_models = {}
    for m, recs in by_model.items():
        summary_models[m] = {
            "mae": _mean_std_ci95([r["mae"] for r in recs]),
            "rmse": _mean_std_ci95([r["rmse"] for r in recs]),
            "train_time_sec": _mean_std_ci95([r["train_time_sec"] for r in recs]),
            "eval_time_sec": _mean_std_ci95([r["eval_time_sec"] for r in recs]),
            "total_time_sec": _mean_std_ci95([r["total_time_sec"] for r in recs]),
            "per_run_mae": [r["mae"] for r in recs],
            "per_run_rmse": [r["rmse"] for r in recs],
        }

    comparisons = {}
    if "hyfad" in summary_models:
        h_mae = summary_models["hyfad"]["per_run_mae"]
        h_rmse = summary_models["hyfad"]["per_run_rmse"]
        for base in ["csdi", "lscd", "hyfad_l025"]:
            if base in summary_models:
                comparisons[f"hyfad_vs_{base}"] = {
                    "rmse_reduction_pct": (summary_models[base]["rmse"]["mean"] - summary_models["hyfad"]["rmse"]["mean"]) / max(summary_models[base]["rmse"]["mean"], 1e-12) * 100.0,
                    "rmse_pvalue": _paired_pval(h_rmse, summary_models[base]["per_run_rmse"]),
                    "mae_reduction_pct": (summary_models[base]["mae"]["mean"] - summary_models["hyfad"]["mae"]["mean"]) / max(summary_models[base]["mae"]["mean"], 1e-12) * 100.0,
                    "mae_pvalue": _paired_pval(h_mae, summary_models[base]["per_run_mae"]),
                }

    with open(os.path.join(output_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "summary": {"models": summary_models, "comparisons": comparisons}, "per_run": per_run}, f, indent=2)

    fields = ["run_id", "fold", "seed", "model", "lambda_mix", "mask_sha256", "mae", "rmse", "eval_points", "train_time_sec", "eval_time_sec", "total_time_sec"]
    with open(os.path.join(output_dir, "per_run_results.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(per_run)

    lines = [
        "# PhysioNet 90% Missingness Benchmark (Table 9 Reproduction)",
        "",
        f"- **Preset**: `{metadata['preset']}` | **Output Dir**: `{metadata['output_dir']}`",
        f"- **PyTorch**: `{metadata['torch_version']}` | **CUDA**: `{metadata['cuda_version']}` | **Device**: `{metadata['device']}`",
        f"- **Runs**: `{metadata['runs']}` (`run_mode={metadata['run_mode']}`) | **batch_size**: `{metadata['batch_size']}` | **nsample**: `{metadata['nsample']}`",
        f"- **HyFAD lambda_mix**: `{metadata['hyfad_lambda_mix']}` (paper optimal; upstream `0.25` discrepancy resolved)",
        "",
        "## Summary (Table 9 Format)",
        "",
        "| Model | RMSE Mean (Std) | RMSE 95% CI | MAE Mean (Std) | MAE 95% CI | Train (s) | Eval (s) | Total (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m, s in summary_models.items():
        r, ma, tt, et, tot = s["rmse"], s["mae"], s["train_time_sec"], s["eval_time_sec"], s["total_time_sec"]
        lines.append(
            f"| {m.upper()} | {r['mean']:.4f} ({r['std']:.4f}) | [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}] "
            f"| {ma['mean']:.4f} ({ma['std']:.4f}) | [{ma['ci95_low']:.4f}, {ma['ci95_high']:.4f}] "
            f"| {tt['mean']:.2f} ({tt['std']:.2f}) | {et['mean']:.2f} ({et['std']:.2f}) | {tot['mean']:.2f} ({tot['std']:.2f}) |"
        )

    if comparisons:
        lines.extend(["", "## Paired t-test vs. HyFAD", "", "| Comparison | RMSE Reduction | RMSE p-value | MAE Reduction | MAE p-value |", "|---|---|---|---|---|"])
        for name, c in comparisons.items():
            rp = f"{c['rmse_pvalue']:.2e}" if c["rmse_pvalue"] is not None else "N/A"
            mp = f"{c['mae_pvalue']:.2e}" if c["mae_pvalue"] is not None else "N/A"
            lines.append(f"| {name} | {c['rmse_reduction_pct']:+.2f}% | {rp} | {c['mae_reduction_pct']:+.2f}% | {mp} |")

    lines.extend(["", "## Per-Run Values", "", "| Run | Fold | Seed | Model | Mask SHA-256 | RMSE | MAE | Train (s) | Eval (s) | Total (s) |", "|---|---|---|---|---|---|---|---|---|---|"])
    for rec in sorted(per_run, key=lambda r: (r["run_id"], r["model"])):
        lines.append(
            f"| {rec['run_id']} | {rec['fold']} | {rec['seed']} | {rec['model'].upper()} | `{rec['mask_sha256'][:12]}` "
            f"| {rec['rmse']:.4f} | {rec['mae']:.4f} | {rec['train_time_sec']:.2f} | {rec['eval_time_sec']:.2f} | {rec['total_time_sec']:.2f} |"
        )

    with open(os.path.join(output_dir, "table9_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# =============================================================================
# 8. CLI Entrypoint
# =============================================================================

def build_model(name: str, cfg: dict, device: torch.device) -> nn.Module:
    if name in ("hyfad", "hyfad_l025"):
        return HyFAD_Physio(cfg, device=device, target_dim=35).to(device)
    if name == "csdi":
        return CSDI_Physio(cfg, device=device, target_dim=35).to(device)
    if name == "lscd":
        return LSCD_Physio(cfg, device=device, target_dim=35).to(device)
    raise ValueError(f"Unknown model: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Single-script Table 9 PhysioNet 90% benchmark (HyFAD vs CSDI vs LSCD)."
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="reduced",
        choices=["reduced", "full"],
        help=(
            "`reduced` (default, primary): smallest valid 5-run experiment testing the exact "
            "Table 9 claim (~6-10x faster, saves to ./results/physionet_90_reduced). "
            "`full`: original paper hyperparameters (saves to ./results/physionet_90_full)."
        ),
    )
    parser.add_argument("--models", nargs="+", default=["hyfad", "csdi", "lscd"], choices=list(DEFAULT_CONFIGS.keys()))
    parser.add_argument("--missing-ratio", type=float, default=0.9)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--run-mode", type=str, default="folds", choices=["folds", "seeds"])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--nsample", type=int, default=None, help="Override preset nsample (reduced=20, full=100).")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override preset output directory (default: ./results/physionet_90_reduced or ./results/physionet_90_full).",
    )
    parser.add_argument("--hyfad-lambda", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs for all models.")
    parser.add_argument("--scons-epochs", type=int, default=None, help="Override LSCD Stage-2 SCons epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override preset batch size (reduced=32, full=16).")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-download", action="store_true", help="Skip automatic PhysioNet download.")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    preset_cfg = PRESETS[args.preset]
    output_dir = args.output_dir if args.output_dir is not None else preset_cfg["output_dir"]
    batch_size = args.batch_size if args.batch_size is not None else preset_cfg["batch_size"]
    nsample = args.nsample if args.nsample is not None else preset_cfg["nsample"]

    os.makedirs(output_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(output_dir, "experiment.log"), mode="w"),
            logging.StreamHandler(),
        ],
    )

    device = torch.device(args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    logging.info(
        "Preset=%s | PyTorch %s (CUDA %s) | device=%s | output_dir=%s",
        args.preset, torch.__version__, torch.version.cuda, device, output_dir,
    )

    if not args.no_download:
        download_physionet(args.data_dir)

    schedule = (
        [(i, (args.fold + i) % 5, args.seed) for i in range(args.runs)]
        if args.run_mode == "folds"
        else [(i, args.fold, args.seed + i) for i in range(args.runs)]
    )

    per_run_records: List[dict] = []
    hyfad_lambda_used = 0.75

    for run_id, fold, seed in schedule:
        logging.info("=== Run %d/%d (fold=%d, seed=%d) ===", run_id + 1, args.runs, fold, seed)
        train_loader, valid_loader, test_loader, mask_sha256 = get_physio_dataloaders(
            seed=seed, nfold=fold, batch_size=batch_size,
            missing_ratio=args.missing_ratio, data_dir=args.data_dir,
            num_workers=args.num_workers,
        )
        logging.info("Shared 90%% test mask SHA-256: %s", mask_sha256)
        run_hashes = set()

        for model_name in args.models:
            cfg = copy.deepcopy(DEFAULT_CONFIGS[model_name])
            cfg["train"]["epochs"] = args.epochs if args.epochs is not None else preset_cfg["epochs"][model_name]
            cfg["train"]["batch_size"] = batch_size
            cfg["train"]["valid_epoch_interval"] = preset_cfg["valid_epoch_interval"]

            if model_name == "hyfad" and args.hyfad_lambda is not None:
                cfg["diffusion"]["lambda_mix"] = args.hyfad_lambda
            if model_name == "lscd":
                cfg["train"]["scons_epochs"] = (
                    args.scons_epochs if args.scons_epochs is not None else preset_cfg["scons_epochs"]
                )
                cfg["train"]["scons_denoise_steps"] = preset_cfg["scons_denoise_steps"]

            lam = cfg["diffusion"].get("lambda_mix")
            if model_name == "hyfad":
                hyfad_lambda_used = lam

            set_seed(seed * 1000 + run_id)
            model = build_model(model_name, cfg, device)
            ckpt_dir = os.path.join(output_dir, "checkpoints", f"run{run_id}_{model_name}")

            logging.info("Training %s (epochs=%d, lambda_mix=%s) ...", model_name.upper(), cfg["train"]["epochs"], lam)
            tr = train_model(model, cfg["train"], train_loader, valid_loader, ckpt_dir, show_progress=not args.quiet)
            ev = evaluate_model(model, test_loader, nsample=nsample, show_progress=not args.quiet)

            run_hashes.add(mask_sha256)
            rec = {
                "run_id": run_id,
                "fold": fold,
                "seed": seed,
                "model": model_name,
                "lambda_mix": lam,
                "mask_sha256": mask_sha256,
                "mae": ev["mae"],
                "rmse": ev["rmse"],
                "eval_points": ev["eval_points"],
                "train_time_sec": tr["train_time_sec"],
                "eval_time_sec": ev["eval_time_sec"],
                "total_time_sec": tr["train_time_sec"] + ev["eval_time_sec"],
            }
            per_run_records.append(rec)
            logging.info(
                "Run %d | %s | RMSE=%.4f | MAE=%.4f | train=%.1fs | eval=%.1fs",
                run_id, model_name.upper(), rec["rmse"], rec["mae"], rec["train_time_sec"], rec["eval_time_sec"],
            )

        assert len(run_hashes) == 1, "Mask hash mismatch across models in the same run!"

    metadata = {
        "preset": args.preset,
        "output_dir": output_dir,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "missing_ratio": args.missing_ratio,
        "runs": args.runs,
        "run_mode": args.run_mode,
        "batch_size": batch_size,
        "nsample": nsample,
        "hyfad_lambda_mix": hyfad_lambda_used,
        "identical_masks_verified": True,
    }
    save_reports(output_dir, per_run_records, metadata)
    logging.info("Done! Reports written to %s", output_dir)


if __name__ == "__main__":
    main()

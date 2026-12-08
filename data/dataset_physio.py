"""Shared PhysioNet 2012 dataset and deterministic 90% mask generator.

Implements the exact preprocessing and 5-fold split used by BRITS, CSDI, LSCD,
and HyFAD (48 hourly steps x 35 attributes, per-attribute z-score normalization
over observed values). Ensures all models (HyFAD, CSDI, LSCD) receive identical
observed_mask, gt_mask, and train/valid/test splits for each run.
"""

import hashlib
import os
import pickle
import re
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


# 35 attributes with sufficient non-missing observations (identical to CSDI / HyFAD)
ATTRIBUTES = [
    "DiasABP", "HR", "Na", "Lactate", "NIDiasABP", "PaO2", "WBC", "pH",
    "Albumin", "ALT", "Glucose", "SaO2", "Temp", "AST", "Bilirubin", "HCO3",
    "BUN", "RespRate", "Mg", "HCT", "SysABP", "FiO2", "K", "GCS",
    "Cholesterol", "NISysABP", "TroponinT", "MAP", "TroponinI", "PaCO2",
    "Platelets", "Urine", "NIMAP", "Creatinine", "ALP",
]


def extract_hour(x: str) -> int:
    h, _ = map(int, x.split(":"))
    return h


def parse_data(x: pd.DataFrame) -> list:
    # Extract the last value for each attribute within the hour
    x_dict = x.set_index("Parameter").to_dict()["Value"]
    return [x_dict[attr] if attr in x_dict else np.nan for attr in ATTRIBUTES]


def parse_id(
    id_: str,
    missing_ratio: float = 0.9,
    raw_dir: str = "./data/physio/set-a",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = pd.read_csv(os.path.join(raw_dir, f"{id_}.txt"))
    data["Time"] = data["Time"].apply(extract_hour)

    observed_values = []
    for h in range(48):
        observed_values.append(parse_data(data[data["Time"] == h]))
    observed_values = np.array(observed_values)
    observed_masks = ~np.isnan(observed_values)

    # Randomly hold out `missing_ratio` of observed values as evaluation targets
    masks = observed_masks.reshape(-1).copy()
    obs_indices = np.where(masks)[0].tolist()
    miss_indices = np.random.choice(
        obs_indices, int(len(obs_indices) * missing_ratio), replace=False
    )
    masks[miss_indices] = False
    gt_masks = masks.reshape(observed_masks.shape)

    observed_values = np.nan_to_num(observed_values).astype("float32")
    observed_masks = observed_masks.astype("float32")
    gt_masks = gt_masks.astype("float32")
    return observed_values, observed_masks, gt_masks


def get_idlist(raw_dir: str = "./data/physio/set-a") -> np.ndarray:
    if not os.path.isdir(raw_dir):
        raise FileNotFoundError(
            f"PhysioNet raw directory not found: {raw_dir}. "
            "Run `python data/download_physio.py` first."
        )
    patient_id = []
    for filename in os.listdir(raw_dir):
        match = re.search(r"\d{6}", filename)
        if match:
            patient_id.append(match.group())
    return np.sort(patient_id)


def compute_mask_sha256(
    observed_masks: np.ndarray,
    gt_masks: np.ndarray,
    test_index: np.ndarray,
) -> str:
    """Compute a deterministic SHA-256 fingerprint of the test-set masks."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(observed_masks[test_index], dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(gt_masks[test_index], dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(test_index, dtype=np.int64).tobytes())
    return h.hexdigest()


class PhysioDataset(Dataset):
    """PhysioNet 2012 dataset with deterministic cached missing masks."""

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

        self.observed_values = []
        self.observed_masks = []
        self.gt_masks = []

        os.makedirs(data_dir, exist_ok=True)
        path = os.path.join(
            data_dir, f"physio_missing{missing_ratio}_seed{seed}.pk"
        )
        raw_dir = os.path.join(data_dir, "physio", "set-a")

        if not os.path.isfile(path):
            idlist = get_idlist(raw_dir)
            for id_ in idlist:
                try:
                    observed_values, observed_masks, gt_masks = parse_id(
                        id_, missing_ratio=missing_ratio, raw_dir=raw_dir
                    )
                    self.observed_values.append(observed_values)
                    self.observed_masks.append(observed_masks)
                    self.gt_masks.append(gt_masks)
                except Exception as e:
                    print(f"Skipping patient {id_}: {e}")
                    continue

            self.observed_values = np.array(self.observed_values, dtype=np.float32)
            self.observed_masks = np.array(self.observed_masks, dtype=np.float32)
            self.gt_masks = np.array(self.gt_masks, dtype=np.float32)

            # Per-feature z-score normalization over observed entries (BRITS/CSDI/HyFAD)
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

            with open(path, "wb") as f:
                pickle.dump(
                    [self.observed_values, self.observed_masks, self.gt_masks], f
                )
        else:
            with open(path, "rb") as f:
                self.observed_values, self.observed_masks, self.gt_masks = pickle.load(f)

        if use_index_list is None:
            self.use_index_list = np.arange(len(self.observed_values))
        else:
            self.use_index_list = np.asarray(use_index_list)

    def __getitem__(self, org_index: int) -> dict:
        index = self.use_index_list[org_index]
        return {
            "observed_data": self.observed_values[index],
            "observed_mask": self.observed_masks[index],
            "gt_mask": self.gt_masks[index],
            "timepoints": np.arange(self.eval_length, dtype=np.float32),
        }

    def __len__(self) -> int:
        return len(self.use_index_list)


def get_dataloader(
    seed: int = 1,
    nfold: int = 0,
    batch_size: int = 16,
    missing_ratio: float = 0.9,
    data_dir: str = "./data",
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader, str]:
    """Return (train_loader, valid_loader, test_loader, test_mask_sha256).

    The 5-fold split and cached 90% mask pickle are deterministic for a given
    (seed, nfold, missing_ratio) so HyFAD, CSDI, and LSCD see identical splits
    and identical held-out evaluation masks.
    """
    full_dataset = PhysioDataset(
        missing_ratio=missing_ratio, seed=seed, data_dir=data_dir
    )
    indlist = np.arange(len(full_dataset))

    rng = np.random.RandomState(seed)
    rng.shuffle(indlist)

    start = int(nfold * 0.2 * len(full_dataset))
    end = int((nfold + 1) * 0.2 * len(full_dataset))
    test_index = indlist[start:end]
    remain_index = np.delete(indlist, np.arange(start, end))

    rng2 = np.random.RandomState(seed)
    rng2.shuffle(remain_index)
    num_train = int(len(full_dataset) * 0.7)
    train_index = remain_index[:num_train]
    valid_index = remain_index[num_train:]

    mask_sha256 = compute_mask_sha256(
        full_dataset.observed_masks, full_dataset.gt_masks, test_index
    )

    train_dataset = PhysioDataset(
        use_index_list=train_index,
        missing_ratio=missing_ratio,
        seed=seed,
        data_dir=data_dir,
    )
    valid_dataset = PhysioDataset(
        use_index_list=valid_index,
        missing_ratio=missing_ratio,
        seed=seed,
        data_dir=data_dir,
    )
    test_dataset = PhysioDataset(
        use_index_list=test_index,
        missing_ratio=missing_ratio,
        seed=seed,
        data_dir=data_dir,
    )

    g = torch.Generator()
    g.manual_seed(seed * 100 + nfold)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=g,
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, valid_loader, test_loader, mask_sha256


class SyntheticPhysioDataset(Dataset):
    """Synthetic PhysioNet-shaped dataset (48 x 35) for fast CPU/CI smoke testing."""

    def __init__(
        self,
        observed_values: np.ndarray,
        observed_masks: np.ndarray,
        gt_masks: np.ndarray,
        use_index_list: Optional[np.ndarray] = None,
    ):
        self.observed_values = observed_values
        self.observed_masks = observed_masks
        self.gt_masks = gt_masks
        self.eval_length = observed_values.shape[1]
        if use_index_list is None:
            self.use_index_list = np.arange(len(observed_values))
        else:
            self.use_index_list = np.asarray(use_index_list)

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


def get_synthetic_dataloader(
    seed: int = 1,
    nfold: int = 0,
    batch_size: int = 4,
    missing_ratio: float = 0.9,
    n_samples: int = 20,
    eval_length: int = 48,
    n_features: int = 35,
) -> Tuple[DataLoader, DataLoader, DataLoader, str]:
    """Generate deterministic PhysioNet-shaped synthetic splits with identical masks."""
    rng = np.random.RandomState(seed)
    t = np.linspace(0, 2 * np.pi, eval_length, dtype=np.float32)

    observed_values = np.zeros((n_samples, eval_length, n_features), dtype=np.float32)
    observed_masks = np.zeros((n_samples, eval_length, n_features), dtype=np.float32)
    gt_masks = np.zeros((n_samples, eval_length, n_features), dtype=np.float32)

    for i in range(n_samples):
        freqs = rng.uniform(0.5, 4.0, size=(1, n_features)).astype(np.float32)
        phases = rng.uniform(0, 2 * np.pi, size=(1, n_features)).astype(np.float32)
        signal = np.sin(t[:, None] * freqs + phases) + 0.1 * rng.randn(eval_length, n_features).astype(np.float32)
        # ~30% initially observed (similar sparsity regime to PhysioNet)
        obs_mask = (rng.rand(eval_length, n_features) < 0.35).astype(np.float32)
        if obs_mask.sum() < 10:
            obs_mask[:5, :2] = 1.0

        flat = obs_mask.reshape(-1).copy()
        obs_idx = np.where(flat > 0.5)[0]
        n_miss = min(len(obs_idx) - 1, max(1, int(len(obs_idx) * missing_ratio)))
        miss_idx = rng.choice(obs_idx, n_miss, replace=False)
        flat[miss_idx] = 0.0
        gt_mask = flat.reshape(eval_length, n_features)

        observed_values[i] = signal * obs_mask
        observed_masks[i] = obs_mask
        gt_masks[i] = gt_mask

    indlist = np.arange(n_samples)
    rng_split = np.random.RandomState(seed)
    rng_split.shuffle(indlist)

    start = int(nfold * 0.2 * n_samples)
    end = max(start + 1, int((nfold + 1) * 0.2 * n_samples))
    test_index = indlist[start:end]
    remain_index = np.delete(indlist, np.arange(start, end))

    rng_split2 = np.random.RandomState(seed)
    rng_split2.shuffle(remain_index)
    num_train = max(1, int(n_samples * 0.7))
    train_index = remain_index[:num_train]
    valid_index = remain_index[num_train:] if len(remain_index) > num_train else remain_index[-1:]

    mask_sha256 = compute_mask_sha256(observed_masks, gt_masks, test_index)

    train_ds = SyntheticPhysioDataset(observed_values, observed_masks, gt_masks, train_index)
    valid_ds = SyntheticPhysioDataset(observed_values, observed_masks, gt_masks, valid_index)
    test_ds = SyntheticPhysioDataset(observed_values, observed_masks, gt_masks, test_index)

    g = torch.Generator()
    g.manual_seed(seed * 100 + nfold)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g),
        DataLoader(valid_ds, batch_size=batch_size, shuffle=False),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False),
        mask_sha256,
    )

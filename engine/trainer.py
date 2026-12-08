"""Unified training loop with wall-clock timing and LSCD Stage-2 refinement."""

import logging
import os
import time
from typing import Optional

import torch
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def train_model(
    model: torch.nn.Module,
    train_config: dict,
    train_loader: DataLoader,
    valid_loader: Optional[DataLoader] = None,
    checkpoint_dir: str = "",
    show_progress: bool = True,
) -> dict:
    """Train CSDI, HyFAD, or LSCD model and return training summary with timing."""
    device = next(model.parameters()).device
    epochs = int(train_config["epochs"])
    lr = float(train_config["lr"])
    weight_decay = float(train_config.get("weight_decay", 1e-6))
    itr_per_epoch = float(train_config.get("itr_per_epoch", 1e8))
    valid_interval = int(train_config.get("valid_epoch_interval", 20))

    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Multi-step LR decay by 10x at 75% and 90% of total epochs (Section 4 of HyFAD / CSDI)
    p1 = max(1, int(0.75 * epochs))
    p2 = max(p1 + 1, int(0.90 * epochs))
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[p1, p2], gamma=0.1
    )

    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
        best_path = os.path.join(checkpoint_dir, "model_best.pth")
        final_path = os.path.join(checkpoint_dir, "model_final.pth")
    else:
        best_path = ""
        final_path = ""

    best_valid_loss = float("inf")
    last_train_loss = float("nan")

    _sync_device(device)
    t_start = time.perf_counter()

    for epoch_no in range(epochs):
        model.train()
        avg_loss = 0.0
        n_batches = 0

        iterator = (
            tqdm(train_loader, desc=f"Epoch {epoch_no + 1}/{epochs}", leave=False)
            if show_progress
            else train_loader
        )
        for batch_no, train_batch in enumerate(iterator, start=1):
            optimizer.zero_grad()
            loss = model(train_batch, is_train=1)
            loss.backward()
            optimizer.step()
            avg_loss += float(loss.item())
            n_batches = batch_no
            if batch_no >= itr_per_epoch:
                break

        lr_scheduler.step()
        last_train_loss = avg_loss / max(1, n_batches)

        if (
            valid_loader is not None
            and valid_interval > 0
            and (epoch_no + 1) % valid_interval == 0
        ):
            model.eval()
            avg_valid = 0.0
            n_val = 0
            with torch.no_grad():
                for batch_no, valid_batch in enumerate(valid_loader, start=1):
                    loss = model(valid_batch, is_train=0)
                    avg_valid += float(loss.item())
                    n_val = batch_no
            val_loss = avg_valid / max(1, n_val)
            logging.info(
                "Epoch %d/%d | train_loss=%.6f | valid_loss=%.6f",
                epoch_no + 1,
                epochs,
                last_train_loss,
                val_loss,
            )
            if val_loss < best_valid_loss:
                best_valid_loss = val_loss
                if best_path:
                    torch.save(model.state_dict(), best_path)

    # Optional Stage-2 Spectral Consistency Loss refinement (LSCD Section 4.3)
    scons_epochs = int(train_config.get("scons_epochs", 0))
    scons_time_sec = 0.0
    if scons_epochs > 0 and hasattr(model, "calc_scons_loss"):
        scons_lr = float(train_config.get("scons_lr", lr * 0.1))
        scons_weight = float(train_config.get("scons_weight", 0.1))
        scons_denoise_steps = int(train_config.get("scons_denoise_steps", 10))
        scons_opt = Adam(model.parameters(), lr=scons_lr, weight_decay=weight_decay)

        _sync_device(device)
        t_scons_start = time.perf_counter()
        for s_ep in range(scons_epochs):
            model.train()
            iterator = (
                tqdm(
                    train_loader,
                    desc=f"LSCD SCons {s_ep + 1}/{scons_epochs}",
                    leave=False,
                )
                if show_progress
                else train_loader
            )
            for batch_no, train_batch in enumerate(iterator, start=1):
                scons_opt.zero_grad()
                loss = model.calc_scons_loss(
                    train_batch,
                    scons_weight=scons_weight,
                    denoise_steps=scons_denoise_steps,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scons_opt.step()
                if batch_no >= itr_per_epoch:
                    break
        _sync_device(device)
        scons_time_sec = time.perf_counter() - t_scons_start

    _sync_device(device)
    train_time_sec = time.perf_counter() - t_start

    if final_path:
        torch.save(model.state_dict(), final_path)

    return {
        "train_time_sec": train_time_sec,
        "scons_time_sec": scons_time_sec,
        "last_train_loss": last_train_loss,
        "best_valid_loss": best_valid_loss if best_valid_loss < float("inf") else None,
        "final_checkpoint": final_path,
        "best_checkpoint": best_path if (best_path and os.path.isfile(best_path)) else "",
    }

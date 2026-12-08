"""LSCD (Lomb-Scargle Conditioned Diffusion for Time Series Imputation).

Implements Fons et al., ICML 2025 (arXiv:2506.17039):
  - CSDI conditional score-based diffusion backbone in the time domain
  - Differentiable Lomb-Scargle periodogram computed directly on irregular/masked
    conditional observations x_0^co without prior interpolation
  - Attention-Based Spectrum Encoder (E_spec) injecting spectral conditioning z_S
    into every denoising step
  - Optional Stage-2 Spectral Consistency Loss (L_SCons) refinement aligning the
    Lomb-Scargle spectrum of the reconstructed series with the observed spectrum
"""

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.csdi.diff_models import diff_CSDI
from .lomb_scargle import LombScargle
from .spectrum_encoder import SpectrumEncoder


class LSCD_base(nn.Module):
    def __init__(self, target_dim: int, config: dict, device):
        super().__init__()
        self.device = torch.device(device)
        self.target_dim = target_dim

        self.emb_time_dim = config["model"]["timeemb"]
        self.emb_feature_dim = config["model"]["featureemb"]
        self.is_unconditional = bool(config["model"]["is_unconditional"])
        self.target_strategy = config["model"]["target_strategy"]

        spec_cfg = config.get("spectrum", {})
        self.n_freqs = int(spec_cfg.get("n_freqs", 48))
        self.f_min = float(spec_cfg.get("f_min", 1e-5))
        self.f_max = float(spec_cfg.get("f_max", 0.5))
        self.use_fap = bool(spec_cfg.get("use_fap", True))
        self.use_norm = bool(spec_cfg.get("use_norm", True))
        self.use_log = bool(spec_cfg.get("use_log", True))
        self.spec_encoder_dim = int(spec_cfg.get("encoder_dim", 64))

        freqs = torch.linspace(self.f_min, self.f_max, self.n_freqs, dtype=torch.float32)
        self.lomb_scargle = LombScargle(freqs=freqs)
        self.spectrum_encoder = SpectrumEncoder(
            n_freqs=self.n_freqs,
            d_model=self.spec_encoder_dim,
            nheads=int(spec_cfg.get("encoder_heads", 4)),
            num_layers=int(spec_cfg.get("encoder_layers", 2)),
            dropout=float(spec_cfg.get("dropout", 0.1)),
        )

        self.emb_total_dim = (
            self.emb_time_dim + self.emb_feature_dim + self.spec_encoder_dim
        )
        if not self.is_unconditional:
            self.emb_total_dim += 1

        self.embed_layer = nn.Embedding(
            num_embeddings=self.target_dim, embedding_dim=self.emb_feature_dim
        )

        config_diff = copy.deepcopy(config["diffusion"])
        config_diff["side_dim"] = self.emb_total_dim

        input_dim = 1 if self.is_unconditional else 2
        self.diffmodel = diff_CSDI(config_diff, input_dim)

        self.num_steps = config_diff["num_steps"]
        if config_diff["schedule"] == "quad":
            self.beta = (
                np.linspace(
                    config_diff["beta_start"] ** 0.5,
                    config_diff["beta_end"] ** 0.5,
                    self.num_steps,
                )
                ** 2
            )
        elif config_diff["schedule"] == "linear":
            self.beta = np.linspace(
                config_diff["beta_start"], config_diff["beta_end"], self.num_steps
            )
        else:
            raise ValueError(f"Unknown schedule: {config_diff['schedule']}")

        self.alpha_hat = 1.0 - self.beta
        self.alpha = np.cumprod(self.alpha_hat)
        self.register_buffer(
            "alpha_torch",
            torch.tensor(self.alpha, dtype=torch.float32).unsqueeze(1).unsqueeze(1),
        )
        self.register_buffer(
            "alpha_hat_torch", torch.tensor(self.alpha_hat, dtype=torch.float32)
        )
        self.register_buffer(
            "beta_torch", torch.tensor(self.beta, dtype=torch.float32)
        )

    def time_embedding(self, pos: torch.Tensor, d_model: int = 128) -> torch.Tensor:
        pe = torch.zeros(pos.shape[0], pos.shape[1], d_model, device=self.device)
        position = pos.unsqueeze(2)
        div_term = 1.0 / torch.pow(
            10000.0, torch.arange(0, d_model, 2, device=self.device) / d_model
        )
        pe[:, :, 0::2] = torch.sin(position * div_term)
        pe[:, :, 1::2] = torch.cos(position * div_term)
        return pe

    def compute_spectrum(
        self,
        values: torch.Tensor,
        mask: torch.Tensor,
        observed_tp: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-channel Lomb-Scargle periodogram for a batch.

        Args:
            values: (B, K, L)
            mask: (B, K, L)
            observed_tp: (B, L)

        Returns:
            Normalized (and optionally log-transformed) spectrum of shape (B, K, J).
        """
        B, K, L = values.shape
        t_flat = observed_tp.unsqueeze(1).expand(B, K, L).reshape(B * K, L)
        y_flat = values.reshape(B * K, L)
        m_flat = mask.reshape(B * K, L)

        spec = self.lomb_scargle(
            t_flat, y_flat, mask=m_flat, fap=self.use_fap, norm=self.use_norm
        )  # (B * K, J)

        if self.use_log:
            spec = torch.log1p(spec.clamp_min(0.0))
            spec_norm = spec.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            has_energy = (spec.sum(dim=-1, keepdim=True) > 1e-8).to(spec.dtype)
            spec = (spec / spec_norm) * has_energy

        return spec.reshape(B, K, self.n_freqs)

    def get_randmask(self, observed_mask: torch.Tensor) -> torch.Tensor:
        rand_for_mask = torch.rand_like(observed_mask) * observed_mask
        rand_for_mask = rand_for_mask.reshape(len(rand_for_mask), -1)
        for i in range(len(observed_mask)):
            sample_ratio = np.random.rand()
            num_observed = observed_mask[i].sum().item()
            num_masked = round(num_observed * sample_ratio)
            if num_masked > 0:
                rand_for_mask[i][rand_for_mask[i].topk(num_masked).indices] = -1
        return (rand_for_mask > 0).reshape(observed_mask.shape).float()

    def get_hist_mask(
        self, observed_mask: torch.Tensor, for_pattern_mask: torch.Tensor = None
    ) -> torch.Tensor:
        if for_pattern_mask is None:
            for_pattern_mask = observed_mask
        if self.target_strategy == "mix":
            rand_mask = self.get_randmask(observed_mask)

        cond_mask = observed_mask.clone()
        for i in range(len(cond_mask)):
            mask_choice = np.random.rand()
            if self.target_strategy == "mix" and mask_choice > 0.5:
                cond_mask[i] = rand_mask[i]
            else:
                cond_mask[i] = cond_mask[i] * for_pattern_mask[i - 1]
        return cond_mask

    def get_side_info(
        self,
        observed_tp: torch.Tensor,
        cond_mask: torch.Tensor,
        observed_data: torch.Tensor,
    ) -> tuple:
        B, K, L = cond_mask.shape

        time_embed = self.time_embedding(observed_tp, self.emb_time_dim)
        time_embed = time_embed.unsqueeze(2).expand(-1, -1, K, -1)
        feature_embed = self.embed_layer(
            torch.arange(self.target_dim, device=self.device)
        )
        feature_embed = feature_embed.unsqueeze(0).unsqueeze(0).expand(B, L, -1, -1)

        side_info = torch.cat([time_embed, feature_embed], dim=-1)
        side_info = side_info.permute(0, 3, 2, 1)  # (B, emb_t + emb_f, K, L)

        # Compute Lomb-Scargle spectrum on conditional observations x_0^co
        cond_spectrum = self.compute_spectrum(
            observed_data * cond_mask, cond_mask, observed_tp
        )
        z_spec = self.spectrum_encoder(cond_spectrum, target_len=L)  # (B, d_spec, K, L)

        parts = [side_info, z_spec]
        if not self.is_unconditional:
            parts.append(cond_mask.unsqueeze(1))
        return torch.cat(parts, dim=1), cond_spectrum

    def set_input_to_diffmodel(
        self,
        noisy_data: torch.Tensor,
        observed_data: torch.Tensor,
        cond_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.is_unconditional:
            return noisy_data.unsqueeze(1)
        cond_obs = (cond_mask * observed_data).unsqueeze(1)
        noisy_target = ((1.0 - cond_mask) * noisy_data).unsqueeze(1)
        return torch.cat([cond_obs, noisy_target], dim=1)

    def calc_loss_valid(
        self, observed_data, cond_mask, observed_mask, side_info, is_train
    ) -> torch.Tensor:
        loss_sum = 0.0
        for t in range(self.num_steps):
            loss = self.calc_loss(
                observed_data, cond_mask, observed_mask, side_info, is_train, set_t=t
            )
            loss_sum += loss.detach()
        return loss_sum / self.num_steps

    def calc_loss(
        self,
        observed_data: torch.Tensor,
        cond_mask: torch.Tensor,
        observed_mask: torch.Tensor,
        side_info: torch.Tensor,
        is_train: int,
        set_t: int = -1,
    ) -> torch.Tensor:
        B, K, L = observed_data.shape
        if is_train != 1:
            t = torch.full((B,), set_t, device=self.device, dtype=torch.long)
        else:
            t = torch.randint(0, self.num_steps, (B,), device=self.device)
        current_alpha = self.alpha_torch[t]
        noise = torch.randn_like(observed_data)
        noisy_data = (current_alpha ** 0.5) * observed_data + (
            1.0 - current_alpha
        ) ** 0.5 * noise

        total_input = self.set_input_to_diffmodel(noisy_data, observed_data, cond_mask)
        predicted = self.diffmodel(total_input, side_info, t)

        target_mask = observed_mask - cond_mask
        residual = (noise - predicted) * target_mask
        num_eval = target_mask.sum()
        return (residual ** 2).sum() / (num_eval if num_eval > 0 else 1.0)

    def calc_scons_loss(
        self,
        batch: dict,
        scons_weight: float = 0.1,
        denoise_steps: int = 10,
    ) -> torch.Tensor:
        """Stage-2 refinement loss: diffusion loss + spectral consistency loss L_SCons.

        Implements Section 4.3 of LSCD:
            L_SCons = || LS(x_0^co) - LS(x_hat_0^co) ||_2^2
        where x_hat_0 is obtained by running a differentiable reverse denoising
        trajectory from t = T to t = 0.
        """
        (
            observed_data,
            observed_mask,
            observed_tp,
            _,
            for_pattern_mask,
            _,
        ) = self.process_data(batch)

        if self.target_strategy != "random":
            cond_mask = self.get_hist_mask(
                observed_mask, for_pattern_mask=for_pattern_mask
            )
        else:
            cond_mask = self.get_randmask(observed_mask)

        side_info, cond_spectrum = self.get_side_info(
            observed_tp, cond_mask, observed_data
        )
        loss_diff = self.calc_loss(
            observed_data, cond_mask, observed_mask, side_info, is_train=1
        )

        # Differentiable reverse denoising (sub-sampled DDIM trajectory for tractable backprop)
        B = observed_data.shape[0]
        step_indices = np.linspace(
            self.num_steps - 1, 0, max(2, min(denoise_steps, self.num_steps)), dtype=int
        )
        current_sample = torch.randn_like(observed_data)

        for idx_pos, t_val in enumerate(step_indices):
            diff_input = self.set_input_to_diffmodel(
                current_sample, observed_data, cond_mask
            )
            t_batch = torch.full((B,), int(t_val), device=self.device, dtype=torch.long)
            pred_eps = self.diffmodel(diff_input, side_info, t_batch)

            alpha_bar_t = self.alpha_torch[t_val].squeeze(0)  # (1, 1)
            x0_pred = (
                current_sample - torch.sqrt(1.0 - alpha_bar_t) * pred_eps
            ) / torch.sqrt(alpha_bar_t).clamp_min(1e-6)

            if idx_pos < len(step_indices) - 1:
                t_prev = step_indices[idx_pos + 1]
                alpha_bar_prev = self.alpha_torch[t_prev].squeeze(0)
                current_sample = (
                    torch.sqrt(alpha_bar_prev) * x0_pred
                    + torch.sqrt(1.0 - alpha_bar_prev) * pred_eps
                )
            else:
                current_sample = x0_pred

        # Reconstructed full series (observed + imputed)
        x_hat_0 = cond_mask * observed_data + (1.0 - cond_mask) * current_sample
        pred_spectrum = self.compute_spectrum(x_hat_0, observed_mask, observed_tp)
        loss_scons = F.mse_loss(pred_spectrum, cond_spectrum.detach())
        return loss_diff + scons_weight * loss_scons

    def impute(
        self,
        observed_data: torch.Tensor,
        cond_mask: torch.Tensor,
        side_info: torch.Tensor,
        n_samples: int,
    ) -> torch.Tensor:
        B, K, L = observed_data.shape
        imputed_samples = torch.zeros(B, n_samples, K, L, device=self.device)

        for i in range(n_samples):
            current_sample = torch.randn_like(observed_data)
            for t in range(self.num_steps - 1, -1, -1):
                diff_input = self.set_input_to_diffmodel(
                    current_sample, observed_data, cond_mask
                )
                t_batch = torch.full((B,), t, device=self.device, dtype=torch.long)
                predicted = self.diffmodel(diff_input, side_info, t_batch)

                coeff1 = 1.0 / (self.alpha_hat[t] ** 0.5)
                coeff2 = (1.0 - self.alpha_hat[t]) / ((1.0 - self.alpha[t]) ** 0.5)
                current_sample = coeff1 * (current_sample - coeff2 * predicted)

                if t > 0:
                    noise = torch.randn_like(current_sample)
                    sigma = (
                        (1.0 - self.alpha[t - 1]) / (1.0 - self.alpha[t]) * self.beta[t]
                    ) ** 0.5
                    current_sample = current_sample + sigma * noise

            imputed_samples[:, i] = current_sample.detach()
        return imputed_samples

    def forward(self, batch: dict, is_train: int = 1) -> torch.Tensor:
        (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            for_pattern_mask,
            _,
        ) = self.process_data(batch)

        if is_train == 0:
            cond_mask = gt_mask
        elif self.target_strategy != "random":
            cond_mask = self.get_hist_mask(
                observed_mask, for_pattern_mask=for_pattern_mask
            )
        else:
            cond_mask = self.get_randmask(observed_mask)

        side_info, _ = self.get_side_info(observed_tp, cond_mask, observed_data)
        loss_func = self.calc_loss if is_train == 1 else self.calc_loss_valid
        return loss_func(observed_data, cond_mask, observed_mask, side_info, is_train)

    def evaluate(self, batch: dict, n_samples: int):
        (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            _,
            cut_length,
        ) = self.process_data(batch)

        with torch.no_grad():
            cond_mask = gt_mask
            target_mask = observed_mask - cond_mask
            side_info, _ = self.get_side_info(observed_tp, cond_mask, observed_data)
            samples = self.impute(observed_data, cond_mask, side_info, n_samples)
            for i in range(len(cut_length)):
                target_mask[i, ..., 0 : cut_length[i].item()] = 0
        return samples, observed_data, target_mask, observed_mask, observed_tp


class LSCD_Physio(LSCD_base):
    def __init__(self, config: dict, device, target_dim: int = 35):
        super().__init__(target_dim, config, device)

    def process_data(self, batch: dict):
        observed_data = batch["observed_data"].to(self.device).float()
        observed_mask = batch["observed_mask"].to(self.device).float()
        observed_tp = batch["timepoints"].to(self.device).float()
        gt_mask = batch["gt_mask"].to(self.device).float()

        observed_data = observed_data.permute(0, 2, 1)
        observed_mask = observed_mask.permute(0, 2, 1)
        gt_mask = gt_mask.permute(0, 2, 1)

        cut_length = torch.zeros(len(observed_data), dtype=torch.long, device=self.device)
        for_pattern_mask = observed_mask
        return (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            for_pattern_mask,
            cut_length,
        )

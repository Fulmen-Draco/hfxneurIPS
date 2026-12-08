"""HyFAD (Hybrid Time-Frequency Diffusion with Frequency-Aware Embedding).

Ported faithfully from hongfangao/HyFAD/main_model_update.py (arXiv:2606.05239).

Lambda Discrepancy Note:
    In Eq. (5)-(9) of the paper, `sqrt(lambda)` scales time-domain noise and
    `sqrt(1 - lambda)` scales frequency-domain noise. Table 2 and Section 4.2
    confirm `lambda = 0.75` (time-dominant) is the optimal setting reported in
    Table 1 and Table 9. In `main_model_update.py`, `self.lambda_mix` maps
    directly to `lambda` (`sqrt_lam` -> time, `sqrt_1m_lam` -> freq), yet
    upstream `config/base.yaml` shipped with `lambda_mix: 0.25`. Our default
    `configs/hyfad.yaml` resolves this by setting `lambda_mix: 0.75`.
"""

import copy
import numpy as np
import torch
import torch.nn as nn

from .diff_models_adaptive import diff_CD2
from .fourier import dct, dft_unitary, dwt_haar, idct, idft_unitary, idwt_haar


def cosine_beta_scheduler(num_steps: int, s: float = 0.008) -> np.ndarray:
    steps = num_steps + 1
    x = np.linspace(0, num_steps, steps) / num_steps
    alphas_cumprod = np.cos(((x + s) / (1 + s)) * np.pi / 2) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = [1.0 - alphas_cumprod[t] / alphas_cumprod[t - 1] for t in range(1, steps)]
    return np.clip(np.array(betas), 1e-8, 0.999)


def set_noise_scaling_identity(max_len: int, device) -> torch.Tensor:
    return torch.ones(1, 1, max_len, device=device, dtype=torch.float32)


def compute_alphas(beta: torch.Tensor):
    ahat = 1.0 - beta
    abar = torch.cumprod(ahat, dim=0)
    sqrt_ab = torch.sqrt(abar)
    sqrt_1mab = torch.sqrt(1.0 - abar)
    return ahat, abar, sqrt_ab, sqrt_1mab


class CD2_base(nn.Module):
    def __init__(self, target_dim: int, config: dict, device):
        super().__init__()
        self.device = torch.device(device)
        self.target_dim = target_dim

        self.emb_time_dim = config["model"]["timeemb"]
        self.emb_feature_dim = config["model"]["featureemb"]
        self.is_unconditional = bool(config["model"]["is_unconditional"])
        self.target_strategy = config["model"]["target_strategy"]

        trans = config["diffusion"]["trans"]
        assert trans in ["dft", "dct", "dwt"]
        if trans == "dft":
            self.t2f = dft_unitary
            self.f2t = idft_unitary
            self.noise_scaling = set_noise_scaling_identity
        elif trans == "dct":
            self.t2f = dct
            self.f2t = idct
            self.noise_scaling = set_noise_scaling_identity
        elif trans == "dwt":
            self.t2f = dwt_haar
            self.f2t = idwt_haar
            self.noise_scaling = set_noise_scaling_identity

        self.emb_total_dim = self.emb_time_dim + self.emb_feature_dim
        if not self.is_unconditional:
            self.emb_total_dim += 1

        self.embed_layer_t = nn.Embedding(
            num_embeddings=self.target_dim, embedding_dim=self.emb_feature_dim
        )
        self.embed_layer_f = nn.Embedding(
            num_embeddings=self.target_dim, embedding_dim=self.emb_feature_dim
        )

        config_diff = copy.deepcopy(config["diffusion"])
        config_diff["side_dim_time"] = self.emb_total_dim
        config_diff["side_dim_freq"] = self.emb_total_dim + 2

        input_dim = 1 if self.is_unconditional else 2
        self.diffmodel = diff_CD2(config_diff, input_dim)

        self.num_steps = config_diff["num_steps"]

        if config_diff["schedule"] == "quad":
            beta = (
                np.linspace(
                    config_diff["beta_start"] ** 0.5,
                    config_diff["beta_end"] ** 0.5,
                    self.num_steps,
                )
                ** 2
            )
            beta_f = (
                np.linspace(
                    config_diff["beta_start_f"] ** 0.5,
                    config_diff["beta_end_f"] ** 0.5,
                    self.num_steps,
                )
                ** 2
            )
        elif config_diff["schedule"] == "linear":
            beta = np.linspace(
                config_diff["beta_start"], config_diff["beta_end"], self.num_steps
            )
            beta_f = np.linspace(
                config_diff["beta_start_f"], config_diff["beta_end_f"], self.num_steps
            )
        elif config_diff["schedule"] == "cosine":
            beta = cosine_beta_scheduler(self.num_steps)
            beta_f = cosine_beta_scheduler(self.num_steps)
        else:
            raise ValueError(f"Unknown schedule: {config_diff['schedule']}")

        beta_t = torch.tensor(beta, dtype=torch.float32)
        beta_ft = torch.tensor(beta_f, dtype=torch.float32)
        ahat_t, abar_t, sqrt_ab_t, sqrt_1mab_t = compute_alphas(beta_t)
        ahat_f, abar_f, sqrt_ab_f, sqrt_1mab_f = compute_alphas(beta_ft)

        self.register_buffer("beta_torch", beta_t)
        self.register_buffer("beta_f_torch", beta_ft)
        self.register_buffer("alpha_hat_torch", ahat_t)
        self.register_buffer("alpha_bar_torch", abar_t)
        self.register_buffer("sqrt_alpha_bar_torch", sqrt_ab_t)
        self.register_buffer("sqrt_one_minus_alpha_bar_torch", sqrt_1mab_t)

        self.register_buffer("alpha_hat_torch_f", ahat_f)
        self.register_buffer("alpha_bar_torch_f", abar_f)
        self.register_buffer("sqrt_alpha_bar_torch_f", sqrt_ab_f)
        self.register_buffer("sqrt_one_minus_alpha_bar_torch_f", sqrt_1mab_f)

        self.lambda_mix = float(config_diff.get("lambda_mix", 0.75))
        if not (0.0 <= self.lambda_mix <= 1.0):
            raise ValueError(f"lambda_mix must be in [0, 1], got {self.lambda_mix}")
        self.aux_branch_weight = float(config_diff.get("aux_branch_weight", 0.4))

    def time_embedding(self, pos: torch.Tensor, d_model: int = 128) -> torch.Tensor:
        pe = torch.zeros(pos.shape[0], pos.shape[1], d_model, device=self.device)
        position = pos.unsqueeze(2)
        div_term = 1.0 / torch.pow(
            10000.0, torch.arange(0, d_model, 2, device=self.device) / d_model
        )
        pe[:, :, 0::2] = torch.sin(position * div_term)
        pe[:, :, 1::2] = torch.cos(position * div_term)
        return pe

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
        self, observed_tp: torch.Tensor, cond_mask: torch.Tensor
    ) -> torch.Tensor:
        B, K, L = cond_mask.shape
        time_embed = self.time_embedding(observed_tp, self.emb_time_dim)
        time_embed = time_embed.unsqueeze(2).expand(-1, -1, K, -1)

        feature_embed = self.embed_layer_t(
            torch.arange(self.target_dim, device=self.device)
        )
        feature_embed = feature_embed.unsqueeze(0).unsqueeze(0).expand(B, L, -1, -1)

        side_info = torch.cat([time_embed, feature_embed], dim=-1)
        side_info = side_info.permute(0, 3, 2, 1)

        if not self.is_unconditional:
            side_info = torch.cat([side_info, cond_mask.unsqueeze(1)], dim=1)
        return side_info

    def get_side_info_freq(
        self, observed_tp: torch.Tensor, cond_mask: torch.Tensor
    ) -> torch.Tensor:
        B, K, L = cond_mask.shape
        time_embed = self.time_embedding(observed_tp, self.emb_time_dim)
        time_embed = time_embed.unsqueeze(2).expand(-1, -1, K, -1)

        feature_embed = self.embed_layer_f(
            torch.arange(self.target_dim, device=self.device)
        )
        feature_embed = feature_embed.unsqueeze(0).unsqueeze(0).expand(B, L, -1, -1)

        side_info = torch.cat([time_embed, feature_embed], dim=-1)
        side_info = side_info.permute(0, 3, 2, 1).contiguous()

        if not self.is_unconditional:
            side_info = torch.cat([side_info, cond_mask.unsqueeze(1)], dim=1)

        m_f = self.t2f(cond_mask.float())
        p = cond_mask.float().mean(dim=-1, keepdim=True)
        pL = p.expand(-1, -1, L)
        return torch.cat([side_info, m_f.unsqueeze(1), pL.unsqueeze(1)], dim=1)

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

    def set_input_to_diffmodel_f(
        self,
        noisy_data: torch.Tensor,
        observed_data: torch.Tensor,
        cond_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.set_input_to_diffmodel(noisy_data, observed_data, cond_mask)

    def calc_loss_valid(
        self, observed_data, cond_mask, observed_mask, side_info_t, side_info_f, is_train
    ) -> torch.Tensor:
        loss_sum = 0.0
        for t in range(self.num_steps):
            loss = self.calc_loss(
                observed_data,
                cond_mask,
                observed_mask,
                side_info_t,
                side_info_f,
                is_train,
                set_t=t,
            )
            loss_sum += loss.detach()
        return loss_sum / self.num_steps

    def calc_loss(
        self,
        observed_data: torch.Tensor,
        cond_mask: torch.Tensor,
        observed_mask: torch.Tensor,
        side_info_t: torch.Tensor,
        side_info_f: torch.Tensor,
        is_train: int,
        set_t: int = -1,
    ) -> torch.Tensor:
        B, K, L = observed_data.shape
        if is_train != 1:
            t = torch.full((B,), set_t, device=self.device, dtype=torch.long)
        else:
            t = torch.randint(0, self.num_steps, (B,), device=self.device, dtype=torch.long)

        lam = self.lambda_mix
        sqrt_lam = lam ** 0.5
        sqrt_1m_lam = (1.0 - lam) ** 0.5

        G = self.noise_scaling(L, device=self.device)

        alpha_bar_t = self.alpha_bar_torch
        alpha_hat_t = self.alpha_hat_torch
        alpha_bar_f = self.alpha_bar_torch_f
        alpha_hat_f = self.alpha_hat_torch_f

        noisy_x = torch.zeros_like(observed_data)
        true_t = torch.zeros_like(observed_data)
        true_f = torch.zeros_like(observed_data)

        for i in range(B):
            k = int(t[i].item())
            x0 = observed_data[i]
            sqrt_abk_t = torch.sqrt(alpha_bar_t[k])
            sqrt_abk_f = torch.sqrt(alpha_bar_f[k])

            noise_t = torch.zeros_like(x0)
            noise_f = torch.zeros_like(x0)

            for j in range(0, k + 1):
                if j < k:
                    A_t = torch.sqrt(alpha_bar_t[k] / alpha_bar_t[j])
                else:
                    A_t = torch.tensor(1.0, device=self.device, dtype=alpha_bar_t.dtype)

                coeff_t = torch.sqrt(1.0 - alpha_hat_t[j]) * A_t
                eps_t = torch.randn(K, L, device=self.device)
                noise_t = noise_t + (sqrt_lam * coeff_t) * eps_t

                if j > 0:
                    A_t_extra = torch.sqrt(alpha_bar_t[k] / alpha_bar_t[j - 1])
                else:
                    A_t_extra = torch.tensor(1.0, device=self.device, dtype=alpha_bar_t.dtype)

                if j < k:
                    A_f = torch.sqrt(alpha_bar_f[k] / alpha_bar_f[j])
                else:
                    A_f = torch.tensor(1.0, device=self.device, dtype=alpha_bar_f.dtype)

                coeff_f = torch.sqrt(1.0 - alpha_hat_f[j]) * A_t_extra * A_f
                eps_f = torch.randn(K, L, device=self.device)
                noise_f = noise_f + (sqrt_1m_lam * coeff_f) * (
                    self.f2t(G * eps_f.unsqueeze(0)).squeeze(0)
                )

            xk = (sqrt_abk_t * sqrt_abk_f) * x0 + noise_t + noise_f
            noisy_x[i] = xk
            true_t[i] = noise_t
            true_f[i] = noise_f

        target_mask = (observed_mask - cond_mask).float()
        num_eval = target_mask.sum()
        denom = num_eval if num_eval > 0 else 1.0

        # (1) Time-domain noise prediction
        inp_t = self.set_input_to_diffmodel(noisy_x, observed_data, cond_mask)
        pred_t = self.diffmodel.forward_time(inp_t, side_info_t, t)
        loss_time = (((true_t - pred_t) * target_mask) ** 2).sum() / denom

        # Cumulative spectral noise variance sigma^2_f(k)
        sigma2 = torch.zeros(B, 1, 1, device=self.device, dtype=observed_data.dtype)
        for i in range(B):
            k = int(t[i].item())
            s_idx = torch.arange(0, k + 1, device=self.device, dtype=torch.long)

            alpha_bar_t_sminus1 = torch.ones_like(
                s_idx, dtype=alpha_bar_t.dtype, device=self.device
            )
            if k >= 1:
                pos = s_idx > 0
                alpha_bar_t_sminus1[pos] = alpha_bar_t[s_idx[pos] - 1]
            chain_t = alpha_bar_t[k] / alpha_bar_t_sminus1

            alpha_bar_f_s = torch.ones_like(
                s_idx, dtype=alpha_bar_f.dtype, device=self.device
            )
            if k >= 1:
                pos2 = s_idx < k
                alpha_bar_f_s[pos2] = alpha_bar_f[s_idx[pos2]]
            chain_f = alpha_bar_f[k] / alpha_bar_f_s

            sb_f = 1.0 - alpha_hat_f[s_idx]
            w2 = (sqrt_1m_lam ** 2) * sb_f * chain_t * chain_f
            sigma2[i, 0, 0] = w2.sum()

        sigma_f = torch.sqrt(sigma2)

        # (2) Time-step update -> x_t_time
        c_t = (
            self.beta_torch[t] / torch.sqrt(1.0 - self.alpha_bar_torch[t])
        ).view(B, 1, 1)
        inv_sqrt_alpha_t = (1.0 / torch.sqrt(self.alpha_hat_torch[t])).view(B, 1, 1)
        x_t_time = (noisy_x - c_t * pred_t) * inv_sqrt_alpha_t

        # (3) Frequency-domain noise prediction
        inp_f = self.set_input_to_diffmodel_f(x_t_time, observed_data, cond_mask)
        N_t = sigma2.view(B).to(observed_data.dtype)
        signal_proxy = (
            x_t_time * (1.0 - cond_mask) + observed_data * cond_mask
        ).detach()

        pred_f = self.diffmodel.forward_freq(
            inp_f,
            side_info_f,
            t,
            N_t=N_t,
            signal_proxy=signal_proxy,
            cond_mask=cond_mask,
        )

        pred_f_time = sigma_f * self.f2t(G * pred_f)
        loss_freq = (((true_f - pred_f_time) * target_mask) ** 2).sum() / denom

        recon_tot = pred_t + pred_f_time
        true_tot = true_t + true_f
        loss_consistency = (((true_tot - recon_tot) * target_mask) ** 2).sum() / denom

        return loss_time + loss_freq + self.aux_branch_weight * loss_consistency

    @torch.no_grad()
    def impute(
        self,
        observed_data: torch.Tensor,
        cond_mask: torch.Tensor,
        side_info_t: torch.Tensor,
        side_info_f: torch.Tensor,
        n_samples: int,
    ) -> torch.Tensor:
        B, K, L = observed_data.shape
        device = self.device
        dtype = observed_data.dtype

        beta_t = self.beta_torch.to(device=device, dtype=dtype)
        alpha_hat_t = self.alpha_hat_torch.to(device=device, dtype=dtype)
        alpha_bar_t = self.alpha_bar_torch.to(device=device, dtype=dtype)

        beta_f = (1.0 - self.alpha_hat_torch_f).to(device=device, dtype=dtype)
        alpha_hat_f = self.alpha_hat_torch_f.to(device=device, dtype=dtype)

        inv_sqrt_alpha_t = 1.0 / torch.sqrt(alpha_hat_t)
        inv_sqrt_alpha_f = 1.0 / torch.sqrt(alpha_hat_f)

        c_t = beta_t / torch.sqrt(1.0 - alpha_bar_t)
        sqrt_beta_f = torch.sqrt(beta_f)

        lam = self.lambda_mix
        sqrt_1m_lam = (1.0 - lam) ** 0.5
        G = self.noise_scaling(L, device=device)

        T = self.num_steps
        alpha_bar_f = self.alpha_bar_torch_f.to(device=device, dtype=dtype)
        sigma2_table = torch.zeros(T, device=device, dtype=dtype)
        for k in range(T):
            s_idx = torch.arange(0, k + 1, device=device, dtype=torch.long)
            alpha_bar_t_sminus1 = torch.ones_like(s_idx, dtype=dtype, device=device)
            if k >= 1:
                pos = s_idx > 0
                alpha_bar_t_sminus1[pos] = alpha_bar_t[s_idx[pos] - 1]
            chain_t = alpha_bar_t[k] / alpha_bar_t_sminus1

            alpha_bar_f_s = torch.ones_like(s_idx, dtype=dtype, device=device)
            if k >= 1:
                pos2 = s_idx < k
                alpha_bar_f_s[pos2] = alpha_bar_f[s_idx[pos2]]
            chain_f = alpha_bar_f[k] / alpha_bar_f_s

            sb_f = 1.0 - alpha_hat_f[s_idx]
            sigma2_table[k] = ((1.0 - lam) * sb_f * chain_t * chain_f).sum()

        def init_prior() -> torch.Tensor:
            z_t = torch.randn(B, K, L, device=device, dtype=dtype)
            z_f = torch.randn(B, K, L, device=device, dtype=dtype)
            return (lam ** 0.5) * z_t + sqrt_1m_lam * self.f2t(G * z_f)

        imputed = torch.zeros(B, n_samples, K, L, device=device, dtype=dtype)
        for i in range(n_samples):
            x_t_cur = init_prior()
            for tt in reversed(range(T)):
                t_batch = torch.full((B,), tt, device=device, dtype=torch.long)

                # (1) Time-domain denoising
                inp_t = self.set_input_to_diffmodel(x_t_cur, observed_data, cond_mask)
                pred_t = self.diffmodel.forward_time(inp_t, side_info_t, t_batch)
                x_time = (x_t_cur - c_t[tt].view(1, 1, 1) * pred_t) * inv_sqrt_alpha_t[
                    tt
                ].view(1, 1, 1)

                # (2) Frequency-domain denoising
                inp_f = self.set_input_to_diffmodel_f(x_time, observed_data, cond_mask)
                N_t = sigma2_table[tt].expand(B)
                signal_proxy = (
                    x_time * (1.0 - cond_mask) + observed_data * cond_mask
                ).detach()

                pred_f = self.diffmodel.forward_freq(
                    inp_f,
                    side_info_f,
                    t_batch,
                    N_t=N_t,
                    signal_proxy=signal_proxy,
                    cond_mask=cond_mask,
                )
                step_freq = (
                    sqrt_1m_lam * sqrt_beta_f[tt].view(1, 1, 1) * self.f2t(G * pred_f)
                )
                x_prev = (x_time - step_freq) * inv_sqrt_alpha_f[tt].view(1, 1, 1)
                x_t_cur = cond_mask * observed_data + (1.0 - cond_mask) * x_prev

            imputed[:, i] = x_t_cur
        return imputed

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

        side_info_t = self.get_side_info(observed_tp, cond_mask)
        side_info_f = self.get_side_info_freq(observed_tp, cond_mask)

        loss_func = self.calc_loss if is_train == 1 else self.calc_loss_valid
        return loss_func(
            observed_data, cond_mask, observed_mask, side_info_t, side_info_f, is_train
        )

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
            side_info_t = self.get_side_info(observed_tp, cond_mask)
            side_info_f = self.get_side_info_freq(observed_tp, cond_mask)
            samples = self.impute(
                observed_data, cond_mask, side_info_t, side_info_f, n_samples
            )
            for i in range(len(cut_length)):
                target_mask[i, ..., 0 : cut_length[i].item()] = 0
        return samples, observed_data, target_mask, observed_mask, observed_tp


class CD2_Physio(CD2_base):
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

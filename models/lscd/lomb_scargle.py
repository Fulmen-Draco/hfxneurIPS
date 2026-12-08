"""Differentiable batched & masked Lomb-Scargle periodogram layer.

Based on asztr/LombScargle (Fons et al., ICML 2025, arXiv:2506.17039) with
numerical guards for high-sparsity ICU channels (e.g., PhysioNet at 90% missing).
"""

import math
import torch
import torch.nn as nn


def compute_freqs(t: torch.Tensor, samples_per_peak: int = 1) -> torch.Tensor:
    """Compute a default linear frequency grid up to Nyquist."""
    if not isinstance(t, torch.Tensor):
        t = torch.as_tensor(t, dtype=torch.float32)
    t = t.reshape(-1).to(dtype=torch.float32)
    t, _ = torch.sort(t)
    dt_min = torch.min(t[1:] - t[:-1]).clamp_min(1e-6)
    f_max = 0.5 / dt_min
    n_freqs = t.numel()
    return torch.linspace(
        1e-5, float(f_max.item()), samples_per_peak * n_freqs, dtype=torch.float32, device=t.device
    )


class LombScargle(nn.Module):
    """Differentiable batched Lomb-Scargle spectrum estimator with masking and FAP."""

    def __init__(self, freqs: torch.Tensor = None):
        super().__init__()
        if freqs is not None:
            self.register_buffer("freqs", torch.as_tensor(freqs, dtype=torch.float32))
        else:
            self.freqs = None

    @staticmethod
    def _compute_fap_weights(ps: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        m = ps.shape[-1]
        ps_safe = ps.clamp(min=0.0, max=50.0)
        fap = 1.0 - (1.0 - torch.exp(-ps_safe)) ** m
        return 1.0 / (fap + eps)

    def forward(
        self,
        t: torch.Tensor,
        y: torch.Tensor,
        mask: torch.Tensor = None,
        freqs: torch.Tensor = None,
        fap: bool = True,
        norm: bool = True,
    ) -> torch.Tensor:
        """Compute Lomb-Scargle periodogram.

        Args:
            t: (B, N) or (N,) timestamps.
            y: (B, N) or (N,) values.
            mask: optional (B, N) or (N,) binary observation mask.
            freqs: optional (M,) frequency grid.
            fap: whether to apply False Alarm Probability weighting.
            norm: whether to normalize spectrum integral to 1.

        Returns:
            Power spectrum tensor of shape (B, M).
        """
        if t.ndim == 1:
            t = t.unsqueeze(0)
            y = y.unsqueeze(0)
            if mask is not None and mask.ndim == 1:
                mask = mask.unsqueeze(0)
        if t.ndim != 2 or y.ndim != 2:
            raise ValueError("`t` and `y` must be 1-D or 2-D with matching shapes.")

        if mask is None:
            mask = torch.ones_like(t, dtype=t.dtype)
        else:
            mask = mask.to(dtype=t.dtype, device=t.device)

        if freqs is not None:
            freqs_t = torch.as_tensor(freqs, dtype=t.dtype, device=t.device)
        elif self.freqs is not None:
            freqs_t = self.freqs.to(dtype=t.dtype, device=t.device)
        else:
            freqs_t = compute_freqs(t[0], samples_per_peak=1).to(
                dtype=t.dtype, device=t.device
            )

        # Mean-center observed entries per series (Section 3.2 of LSCD paper)
        obs_count = mask.sum(dim=-1, keepdim=True)
        y_mean = (y * mask).sum(dim=-1, keepdim=True) / (obs_count + 1e-10)
        y_centered = (y - y_mean) * mask

        omega = (2.0 * math.pi * freqs_t).unsqueeze(0).unsqueeze(2)  # (1, M, 1)
        t_exp = t.unsqueeze(1)  # (B, 1, N)
        y_exp = y_centered.unsqueeze(1)  # (B, 1, N)
        m_exp = mask.unsqueeze(1)  # (B, 1, N)

        two_omega_t = 2.0 * omega * t_exp
        sin_2wt = torch.sin(two_omega_t) * m_exp
        cos_2wt = torch.cos(two_omega_t) * m_exp

        tau = torch.atan2(sin_2wt.sum(-1), cos_2wt.sum(-1) + 1e-12) / (
            2.0 * omega.squeeze(2).clamp_min(1e-10)
        )

        omega_t_tau = omega * (t_exp - tau.unsqueeze(2))
        cos_term = torch.cos(omega_t_tau) * m_exp
        sin_term = torch.sin(omega_t_tau) * m_exp

        p_cos = ((y_exp * cos_term).sum(-1) ** 2) / (cos_term.pow(2).sum(-1) + 1e-10)
        p_sin = ((y_exp * sin_term).sum(-1) ** 2) / (sin_term.pow(2).sum(-1) + 1e-10)
        p = 0.5 * (p_cos + p_sin)

        # Zero out channels with < 2 observed points (undefined spectrum)
        valid_series = (obs_count >= 2.0).to(dtype=p.dtype)
        p = p * valid_series

        if fap:
            p = p * self._compute_fap_weights(p) * valid_series

        if norm:
            df = torch.diff(freqs_t)
            integral = torch.sum(0.5 * (p[:, :-1] + p[:, 1:]) * df, dim=-1) + 1e-10
            p = (p / integral.unsqueeze(1)) * valid_series

        return p

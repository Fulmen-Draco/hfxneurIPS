"""Attention-Based Spectrum Encoder (Section 4.2 of LSCD, arXiv:2506.17039).

Encodes inter-frequency and inter-feature dependencies from the Lomb-Scargle
periodogram using two multi-head self-attention layers, producing a conditioning
representation `z_S` aligned with the CSDI denoising backbone.
"""

import torch
import torch.nn as nn


class SpectrumEncoder(nn.Module):
    """Two-layer multi-head self-attention encoder over (frequency, feature) axes."""

    def __init__(
        self,
        n_freqs: int,
        d_model: int = 64,
        nheads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_freqs = n_freqs
        self.d_model = d_model

        self.input_proj = nn.Linear(1, d_model)
        self.freq_pos_emb = nn.Parameter(torch.randn(1, 1, n_freqs, d_model) * 0.02)

        # Inter-frequency multi-head self-attention
        freq_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nheads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.freq_attention = nn.TransformerEncoder(
            freq_layer, num_layers=max(1, num_layers // 2)
        )

        # Inter-feature multi-head self-attention
        feat_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nheads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.feature_attention = nn.TransformerEncoder(
            feat_layer, num_layers=max(1, num_layers - max(1, num_layers // 2))
        )

        self.norm = nn.LayerNorm(d_model)

    def forward(self, spectrum: torch.Tensor, target_len: int) -> torch.Tensor:
        """Encode Lomb-Scargle spectrum into side-conditioning tensor.

        Args:
            spectrum: (B, K, J) Lomb-Scargle periodogram per feature.
            target_len: L, target temporal length of the time series.

        Returns:
            z_S of shape (B, d_model, K, L) suitable for concatenating into
            CSDI's `side_info` conditioning pathway.
        """
        B, K, J = spectrum.shape
        x = self.input_proj(spectrum.unsqueeze(-1))  # (B, K, J, d_model)
        if J == self.n_freqs:
            x = x + self.freq_pos_emb

        # 1. Inter-frequency attention: (B * K, J, d_model)
        x = x.reshape(B * K, J, self.d_model)
        x = self.freq_attention(x)
        x = x.reshape(B, K, J, self.d_model)

        # 2. Inter-feature attention: (B * J, K, d_model)
        x = x.permute(0, 2, 1, 3).reshape(B * J, K, self.d_model)
        x = self.feature_attention(x)
        x = x.reshape(B, J, K, self.d_model).permute(0, 2, 1, 3)  # (B, K, J, d_model)

        x = self.norm(x)

        # Pool or resample along frequency axis to match temporal length L -> (B, d_model, K, L)
        x = x.permute(0, 3, 1, 2)  # (B, d_model, K, J)
        if J != target_len:
            x = x.reshape(B * self.d_model, K, J)
            x = nn.functional.interpolate(
                x, size=target_len, mode="linear", align_corners=False
            )
            x = x.reshape(B, self.d_model, K, target_len)
        return x

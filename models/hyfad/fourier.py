"""Orthonormal frequency transforms for HyFAD (ported from hongfangao/HyFAD/fourier.py)."""

import math
import torch
import torch.nn.functional as F
from torch.fft import irfft, rfft


def _dct_ortho_matrix(L: int, device=None, dtype=None) -> torch.Tensor:
    """Construct orthonormal DCT-II matrix of shape (L, L)."""
    n = torch.arange(L, device=device, dtype=dtype).reshape(L, 1)
    k = torch.arange(L, device=device, dtype=dtype).reshape(1, L)
    M = torch.cos(math.pi * (n + 0.5) * k / L)
    M *= math.sqrt(2.0 / L)
    M[:, 0] /= math.sqrt(2.0)
    return M


def dct(x: torch.Tensor) -> torch.Tensor:
    """Apply orthonormal DCT along the last dimension."""
    assert x.ndim >= 1
    L = x.size(-1)
    M = _dct_ortho_matrix(L, device=x.device, dtype=x.dtype)
    return torch.matmul(x, M)


def idct(x: torch.Tensor) -> torch.Tensor:
    """Apply inverse orthonormal DCT along the last dimension."""
    assert x.ndim >= 1
    L = x.size(-1)
    M = _dct_ortho_matrix(L, device=x.device, dtype=x.dtype)
    return torch.matmul(x, M.transpose(0, 1))


def dwt_haar(x: torch.Tensor) -> torch.Tensor:
    """Haar DWT: (B, K, L) -> (B, K, L)."""
    assert x.ndim == 3
    B, K, L = x.shape
    if L % 2 == 1:
        raise ValueError(f"Haar DWT requires even length, got L={L}")

    x1 = x.reshape(B * K, 1, L)
    h = torch.tensor(
        [1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 1, 2)
    g = torch.tensor(
        [1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0)],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 1, 2)

    cA = F.conv1d(x1, h, stride=2)
    cD = F.conv1d(x1, g, stride=2)
    return torch.cat([cA, cD], dim=2).reshape(B, K, L)


def idwt_haar(coeff: torch.Tensor) -> torch.Tensor:
    """Inverse Haar DWT: (B, K, L) -> (B, K, L)."""
    assert coeff.ndim == 3
    B, K, L = coeff.shape
    if L % 2 == 1:
        raise ValueError(f"Inverse Haar DWT requires even length, got L={L}")

    Lh = L // 2
    cA = coeff[:, :, :Lh].reshape(B * K, 1, Lh)
    cD = coeff[:, :, Lh:].reshape(B * K, 1, Lh)

    h = torch.tensor(
        [1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)],
        device=coeff.device,
        dtype=coeff.dtype,
    ).view(1, 1, 2)
    g = torch.tensor(
        [1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0)],
        device=coeff.device,
        dtype=coeff.dtype,
    ).view(1, 1, 2)

    xA = F.conv_transpose1d(cA, h, stride=2)
    xD = F.conv_transpose1d(cD, g, stride=2)
    return (xA + xD).reshape(B, K, L)


def dft_unitary(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal real DFT (rDFT, Section 2.1 Eq. 2 of HyFAD).

    Packs non-redundant rFFT coefficients into a real vector of length L
    preserving Parseval's identity (||x||_2 = ||y||_2).
    x: (B, C, L) -> y: (B, C, L).
    """
    assert x.dtype in (torch.float32, torch.float64)
    B, C, L = x.shape
    X = rfft(x, n=L, dim=2, norm="ortho")  # (B, C, Nr), Nr = floor(L/2) + 1
    re = X.real
    im = X.imag

    Nr = re.size(2)
    if L % 2 == 0:
        im_trim = im[:, :, 1 : Nr - 1]
    else:
        im_trim = im[:, :, 1:Nr]

    sqrt2 = math.sqrt(2.0)
    scale_re = torch.ones_like(re)
    if L % 2 == 0:
        if Nr - 2 > 0:
            scale_re[:, :, 1 : Nr - 1] = sqrt2
    else:
        scale_re[:, :, 1:Nr] = sqrt2

    re_scaled = re * scale_re
    im_scaled = im_trim * sqrt2
    return torch.cat([re_scaled, im_scaled], dim=2)


def idft_unitary(y: torch.Tensor) -> torch.Tensor:
    """Inverse orthonormal real DFT (irDFT): (B, C, L) -> (B, C, L)."""
    assert y.dtype in (torch.float32, torch.float64)
    B, C, L = y.shape
    Nr = L // 2 + 1

    re_scaled = y[:, :, :Nr]
    im_scaled = y[:, :, Nr:]

    sqrt2 = math.sqrt(2.0)
    scale_re = torch.ones_like(re_scaled)
    if L % 2 == 0:
        if Nr - 2 > 0:
            scale_re[:, :, 1 : Nr - 1] = sqrt2
    else:
        scale_re[:, :, 1:Nr] = sqrt2
    re = re_scaled / scale_re

    zeros = torch.zeros(B, C, 1, device=y.device, dtype=y.dtype)
    if L % 2 == 0:
        im = torch.cat([zeros, im_scaled / sqrt2, zeros], dim=2)
    else:
        im = torch.cat([zeros, im_scaled / sqrt2], dim=2)

    X = torch.complex(re, im)
    return irfft(X, n=L, dim=2, norm="ortho")

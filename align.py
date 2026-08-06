"""Amplitude (Wiener-shrunk affine) and phase (CC, FFT) alignment of
retrieved neighbours to the query frame.

All functions take the query past `x_q [B, S]` and retrieved sequences
`r [B, K, S+P]` (past concatenated with future) and return aligned
sequences of the same shape. No state, no classes, no config objects.

Step (ii) — affine — uses Wiener shrinkage by construction:

    a_i = (sigma_q * sigma_r) / (sigma_r^2 + (sigma_q / M)^2),  M = 5

so the per-neighbour scale factor smoothly approaches sigma_q / sigma_r
when sigma_r >> sigma_q / M and shrinks to zero when sigma_r -> 0
(neighbour collapses to its own mean rather than amplifying noise).
This is the only step-(ii) regulariser used; earlier hard-clip and
soft-clip variants were ablated and dropped.
"""

from __future__ import annotations

import numpy as np
import torch

EPS = 1e-6
DEFAULT_M = 5.0


def affine_align(x_q: torch.Tensor, r: torch.Tensor,
                 max_scale_ratio: float = DEFAULT_M) -> torch.Tensor:
    """Rescale retrieved past+future to match query stats via Wiener
    shrinkage. The transform is fit on the past segment and applied to
    the full (past, future) pair."""
    S = x_q.shape[1]
    q_mu = x_q.mean(dim=1, keepdim=True).unsqueeze(1)          # [B, 1, 1]
    q_sd = x_q.std(dim=1, keepdim=True).clamp_min(EPS).unsqueeze(1)
    past = r[:, :, :S]
    r_mu = past.mean(dim=2, keepdim=True)                       # [B, K, 1]
    r_sd = past.std(dim=2, keepdim=True).clamp_min(EPS)
    lam = q_sd / max_scale_ratio
    scale = (q_sd * r_sd) / (r_sd * r_sd + lam * lam)
    return (r - r_mu) * scale + q_mu


def phase_align_cc(x_q: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Integer-lag cross-correlation phase alignment for Chronos-Bolt.
    Slides each retrieved pair by tau in [-S/4, S/4] to maximise the
    centered dot product with the query past, then shifts the full S+P
    sequence by that lag (edge-clamped)."""
    B, K, SP = r.shape
    S = x_q.shape[1]
    max_lag = S // 4

    q = (x_q - x_q.mean(dim=1, keepdim=True)).unsqueeze(1)      # [B, 1, S]
    past = r[:, :, :S]
    past_c = past - past.mean(dim=2, keepdim=True)              # [B, K, S]

    best_corr = torch.full((B, K), -float("inf"), device=r.device)
    best_lag = torch.zeros((B, K), dtype=torch.long, device=r.device)
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            qs, rs = q[:, :, : S + lag], past_c[:, :, -lag:]
        elif lag > 0:
            qs, rs = q[:, :, lag:], past_c[:, :, :-lag]
        else:
            qs, rs = q, past_c
        corr = (qs * rs).sum(dim=-1)                            # [B, K]
        upd = corr > best_corr
        best_corr = torch.where(upd, corr, best_corr)
        best_lag = torch.where(upd, torch.full_like(best_lag, lag), best_lag)

    idx = torch.arange(SP, device=r.device).view(1, 1, SP).expand(B, K, SP)
    idx = (idx - best_lag.unsqueeze(-1)).clamp(0, SP - 1)
    return torch.gather(r, 2, idx)


def phase_align_fft(x_q: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Spectral phase-transfer alignment for Chronos-2 (where group
    attention can ingest aligned series jointly). Computes per-bin
    phase offsets on the past, linearly interpolates to the (S+P) rFFT
    grid, and applies exp(j*delta) to the full retrieved series."""
    B, K, SP = r.shape
    S = x_q.shape[1]
    device = r.device

    q_phase = torch.angle(torch.fft.rfft(x_q.unsqueeze(1)))     # [B, 1, S//2+1]
    r_phase = torch.angle(torch.fft.rfft(r[:, :, :S]))          # [B, K, S//2+1]
    delta = q_phase - r_phase
    delta = torch.from_numpy(np.unwrap(delta.cpu().numpy(), axis=-1)).to(device)

    f_S = torch.fft.rfftfreq(S, device=device)
    f_SP = torch.fft.rfftfreq(SP, device=device)
    bin_r = torch.searchsorted(f_S, f_SP).clamp(1, f_S.numel() - 1)
    bin_l = bin_r - 1
    w = (f_SP - f_S[bin_l]) / (f_S[bin_r] - f_S[bin_l])
    delta_interp = delta[:, :, bin_l] * (1 - w) + delta[:, :, bin_r] * w

    spec = torch.fft.rfft(r)
    return torch.fft.irfft(spec * torch.exp(1j * delta_interp), n=SP).float()


def aligner(variant: str = "cc"):
    """Return the closure that runs step (ii)+(iii) for the chosen variant.
    ``cc`` = Wiener affine + time-domain CC (Chronos-Bolt default).
    ``fft`` = Wiener affine + spectral phase transfer (Chronos-2 default).
    ``none`` = Wiener affine only (no phase shift; amp-only).
    ``cc_only`` = CC phase shift on raw retrievals (no Wiener; for ablation).
    ``raw`` = identity, no alignment at all (for ablation)."""
    if variant == "none":
        return affine_align
    if variant == "cc":
        return lambda q, r: phase_align_cc(q, affine_align(q, r))
    if variant == "fft":
        return lambda q, r: phase_align_fft(q, affine_align(q, r))
    if variant == "cc_only":
        return phase_align_cc
    if variant == "raw":
        return lambda q, r: r
    raise ValueError(f"unknown variant: {variant!r}")


# Backwards-compatible alias for code that still calls ALIGNERS[variant].
ALIGNERS = {
    "none": affine_align,
    "cc": lambda q, r: phase_align_cc(q, affine_align(q, r)),
    "fft": lambda q, r: phase_align_fft(q, affine_align(q, r)),
    "cc_only": phase_align_cc,
    "raw": lambda q, r: r,
}

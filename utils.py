"""Shared utilities. Currently just MMR diversification (step i)."""
from __future__ import annotations

import torch


def mmr_select(q_past: torch.Tensor, r: torch.Tensor,
               distances: torch.Tensor, k: int, lam: float = 0.3) -> torch.Tensor:
    """Greedy Maximal-Marginal-Relevance over a retrieval pool.

    Picks K candidates from N (N >= K) by alternating between sim-to-query and
    diversity-from-already-picked, both measured by Pearson similarity.
    Returns selected indices, shape [B, K].
    """
    B, N, SP = r.shape
    S = q_past.shape[1]
    qc = q_past - q_past.mean(dim=1, keepdim=True)
    qsd = q_past.std(dim=1, keepdim=True).clamp_min(1e-6)
    rp = r[:, :, :S]
    rc = rp - rp.mean(dim=2, keepdim=True)
    rsd = rp.std(dim=2, keepdim=True).clamp_min(1e-6)

    sim_qr = (qc.unsqueeze(1) * rc).sum(dim=2) / (S * qsd * rsd.squeeze(-1))
    rc_norm = rc / rsd
    sim_rr = torch.bmm(rc_norm, rc_norm.transpose(1, 2)) / S

    selected = torch.zeros(B, k, dtype=torch.long, device=r.device)
    picked = torch.zeros(B, N, dtype=torch.bool, device=r.device)
    first = sim_qr.argmax(dim=1)
    selected[:, 0] = first
    picked.scatter_(1, first.unsqueeze(1), True)

    for i in range(1, k):
        prev = selected[:, :i].unsqueeze(1).expand(B, N, i)
        max_sim_prev = torch.gather(sim_rr, 2, prev).max(dim=2).values
        scores = lam * sim_qr - (1 - lam) * max_sim_prev
        scores = scores.masked_fill(picked, float("-inf"))
        nxt = scores.argmax(dim=1)
        selected[:, i] = nxt
        picked.scatter_(1, nxt.unsqueeze(1), True)
    return selected

"""Forecaster factory."""
from __future__ import annotations
import torch


def get_forecaster(name: str, device: str | torch.device = "cuda:0",
                   dtype: torch.dtype = torch.bfloat16, **kwargs):
    name = name.lower()
    if name in ("chronos_bolt", "chronos-bolt", "bolt"):
        from .chronos_bolt import ChronosBoltForecaster
        return ChronosBoltForecaster(device=device, dtype=dtype, **kwargs)
    raise ValueError(f"unknown backend: {name!r}")

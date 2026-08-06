"""Chronos-Bolt forecaster wrapper.

Wraps `amazon/chronos-bolt-base` (T5-style encoder-decoder) with a
single-tensor `.predict()` signature returning the median quantile
point forecast. Matches the call-site that `run.py` was using before
the backends/ refactor, so numerical outputs are unchanged.
"""
from __future__ import annotations

import torch


class ChronosBoltForecaster:
    max_ctx = 2048

    def __init__(self, device: str | torch.device = "cuda:0",
                 dtype: torch.dtype = torch.bfloat16,
                 checkpoint: str = "amazon/chronos-bolt-base"):
        from chronos import BaseChronosPipeline
        self.device = torch.device(device)
        self.pipeline = BaseChronosPipeline.from_pretrained(
            checkpoint, device_map=str(self.device), torch_dtype=dtype)
        qs = self.pipeline.model.config.chronos_config["quantiles"]
        self.median_idx = int(torch.abs(torch.tensor(qs) - 0.5).argmin())

    def predict(self, context, pred_len: int) -> torch.Tensor:
        """context: Tensor[B, T] on any device (the pipeline handles the move).
        Returns median forecast Tensor[B, pred_len] on self.device."""
        y_quant = self.pipeline.predict(context, prediction_length=pred_len)
        return y_quant[:, self.median_idx].to(self.device)

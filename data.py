"""Datasets + precomputed retrieval index loader.

One dataset object per (name, split). It holds:
  * `series[C, T]`  — StandardScaler-normalized series (fit on train rows only)
  * `starts` — list of test window start indices (per channel × per window)
  * `neighbors[W, K]` — start indices into `series[c]` for the top-K retrieved
    neighbors of that query window (channel-specific, retrieved by the
    original TS-RAG CSV; we just read it)

`get_batch(i0, i1)` returns tensors for the slice of (channel, start) pairs
indexed [i0, i1): query past, query future, retrieved (past+future),
retrieval distances.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler


# Split borders match Informer/TS-RAG: all methods use the same test slice.
#   ETTh*: train 12mo, val 4mo, test 4mo (hourly)
#   ETTm*: same in months at 15-minute resolution
#   weather: 70/10/20 by row count
SPLITS = {
    "ETTh1": ("hour",    12 * 30 * 24,     4 * 30 * 24),
    "ETTh2": ("hour",    12 * 30 * 24,     4 * 30 * 24),
    "ETTm1": ("minute",  12 * 30 * 24 * 4, 4 * 30 * 24 * 4),
    "ETTm2": ("minute",  12 * 30 * 24 * 4, 4 * 30 * 24 * 4),
    "weather": ("10min", None,             None),  # filled in below
}


@dataclass
class Windows:
    """Normalized series and retrieved-neighbor indices for one dataset/split."""
    name: str
    series: np.ndarray                      # [C, T], StandardScaler-normed
    channels: int
    test_start: int                         # first row in test split
    test_end: int                           # last row + 1
    seq_len: int
    pred_len: int
    neighbors: np.ndarray                   # [test_len-seq_len-pred_len+1, C, K]
    distances: np.ndarray                   # same shape, float32

    def __len__(self) -> int:
        return (self.test_end - self.test_start - self.seq_len - self.pred_len + 1) * self.channels

    def _decode(self, idx: int) -> tuple[int, int]:
        per_ch = (self.test_end - self.test_start - self.seq_len - self.pred_len + 1)
        return idx // per_ch, idx % per_ch                             # (channel, window_start_rel)

    def get_batch(self, lo: int, hi: int, top_k: int):
        ch_ids, s_rels = np.array([self._decode(i) for i in range(lo, hi)]).T
        s_abs = self.test_start + s_rels
        S, P = self.seq_len, self.pred_len

        q_past = np.stack([self.series[c, s:s + S] for c, s in zip(ch_ids, s_abs)])
        q_fut  = np.stack([self.series[c, s + S:s + S + P] for c, s in zip(ch_ids, s_abs)])

        ts = self.neighbors[s_rels, ch_ids, :top_k]                    # [B, K] abs start idx
        dists = self.distances[s_rels, ch_ids, :top_k]                 # [B, K]
        r = np.empty((hi - lo, top_k, S + P), dtype=np.float32)
        for b, c in enumerate(ch_ids):
            for k in range(top_k):
                t = int(ts[b, k])
                r[b, k] = self.series[c, t:t + S + P]

        return (torch.from_numpy(q_past.astype(np.float32)),
                torch.from_numpy(q_fut.astype(np.float32)),
                torch.from_numpy(r),
                torch.from_numpy(dists.astype(np.float32)),
                torch.from_numpy(ts.astype(np.int64)))


def _borders(name: str, n_rows: int, seq_len: int) -> tuple[int, int, int]:
    """Return (train_end, test_start, test_end).  test_start includes the
    seq_len lookback so the first test window has S rows of context."""
    if name in ("ETTh1", "ETTh2"):
        tr, va = 12 * 30 * 24, 4 * 30 * 24
        return tr, tr + va - seq_len, tr + va + va
    if name in ("ETTm1", "ETTm2"):
        tr, va = 12 * 30 * 24 * 4, 4 * 30 * 24 * 4
        return tr, tr + va - seq_len, tr + va + va
    # weather / electricity / exchange_rate: 70/10/20 split.
    if name in ("weather", "electricity", "exchange_rate"):
        tr = int(0.7 * n_rows); te = int(0.2 * n_rows)
        return tr, n_rows - te - seq_len, n_rows
    raise ValueError(name)


def load(name: str, data_dir: str, seq_len: int = 512, pred_len: int = 64,
         top_k: int = 10) -> Windows:
    """Load raw + retrieval CSVs, fit train-scaler, parse top-K neighbor indices."""
    raw = pd.read_csv(os.path.join(data_dir, f"{name}.csv"))
    channels = [c for c in raw.columns if c != "date"]
    vals = raw[channels].values.astype(np.float32)                     # [T, C]

    train_end, test_start, test_end = _borders(name, len(vals), seq_len)
    scaler = StandardScaler().fit(vals[:train_end])
    series = scaler.transform(vals).T.astype(np.float32)                # [C, T]

    C = len(channels)
    # First time: parse the (possibly multi-GB) retrieve CSV and cache to .npz.
    npz_path = os.path.join(data_dir, f"{name}_retrieve.npz")
    if not os.path.exists(npz_path):
        retr = pd.read_csv(os.path.join(data_dir, f"{name}_retrieve.csv"))
        ts_cols = sorted([c for c in retr.columns if c.startswith("timestamp_idx_")],
                         key=lambda c: int(c.split("_")[-1]))
        dist_cols = sorted([c for c in retr.columns if c.startswith("distance_")],
                           key=lambda c: int(c.split("_")[-1]))
        kb_k = len(ts_cols) // C
        ts_all = retr[ts_cols].values[test_start:test_end].astype(np.int32).reshape(-1, kb_k, C)
        d_all = retr[dist_cols].values[test_start:test_end].astype(np.float32).reshape(-1, kb_k, C)
        np.savez(npz_path,
                 neighbors=np.transpose(ts_all, (0, 2, 1)),
                 distances=np.transpose(d_all, (0, 2, 1)))
        del retr

    z = np.load(npz_path)
    kb_top_k = z["neighbors"].shape[-1]
    use_k = min(top_k, kb_top_k)
    ts_vals = z["neighbors"][:, :, :use_k].astype(np.int64)             # [L, C, K]
    d_vals = z["distances"][:, :, :use_k]                               # [L, C, K]

    return Windows(
        name=name, series=series, channels=C,
        test_start=test_start, test_end=test_end,
        seq_len=seq_len, pred_len=pred_len,
        neighbors=ts_vals, distances=d_vals,
    )

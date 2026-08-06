"""Phase-RAG evaluation driver (Chronos-Bolt backbone).

Usage
-----
    python run.py --dataset ETTh1 --variant cc --gpu 0

Variants:
    baseline    plain Chronos-Bolt on the query past (no retrieval).
    none        affine-align retrieved pairs, no phase alignment.
    cc          affine + cross-correlation integer-lag phase shift.
    fft         affine + spectral phase transfer.

For any non-baseline variant the pipeline is:
  (i)   MMR diversification of `--mmr_pool` candidates down to `--top_k`.
  (ii)  Affine amplitude rescaling of each selected neighbour (past+future).
  (iii) Phase alignment per `--variant`.
  (iv)  Tiered in-context layout: n_det "detailed" demos with det_hist past
        tokens + n_dense "dense" demos with dense_hist past tokens, all
        keeping the full pred_len future. Query past comes last.
  (v)   Softmax-tail (or inv-dist) future blend of the K aligned futures,
        mixed into the TSFM's output with `--beta`.
  (vi)  Optional `--ensemble_alpha` consensus ensemble: run a second forward
        pass on the query alone, blend the two predictions at α.

The final v3 recipe is
    --variant cc --layout tiered --n_det 2 --det_hist 256 --n_dense 8
    --dense_hist 32 --mmr_pool 20 --mmr_lambda 0.3 --blend_pool_full
    --blend_mode softmax_tail --beta 0.15 --ensemble_alpha 0.60
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

import align
import data
from metrics import mae, mse
from utils import mmr_select


def build_context(q_past: torch.Tensor, aligned: torch.Tensor, max_ctx: int,
                  layout: str = "uniform",
                  n_det: int = 1, det_hist: int = 448,
                  n_dense: int = 9, dense_hist: int = 48) -> torch.Tensor:
    """ICL-concat closest-last: [demo_K, ..., demo_1, query_past].

    layouts
      * uniform  -- each demo is the full S+P past+future. We keep as many
                    closest demos as fit in (max_ctx − S). With S=512, P=64,
                    max_ctx=2048 only ~2 demos fit out of 10.
      * tiered   -- give K=n_det+n_dense demos fixed budgets: n_det "detailed"
                    demos keep det_hist past tokens, n_dense "dense" demos
                    keep dense_hist past tokens. Both always keep the full
                    pred_len future. With S=512, P=64, (2,256) + (8,32) fits
                    all 10 demos in ~2*(256+64)+8*(32+64)+512 = 1920 tokens.
    Order = closest_last in both layouts (closest demo lands adjacent to query).
    Query is never truncated; context is left-trimmed if it overflows max_ctx.
    """
    B, S = q_past.shape
    SP = aligned.shape[-1]

    if layout == "tiered":
        assert n_det + n_dense <= aligned.shape[1], "need enough retrieved neighbors"
        det = aligned[:, :n_det]                                            # [B, n_det, S+P]
        den = aligned[:, n_det : n_det + n_dense]                           # [B, n_dense, S+P]
        det_blk = torch.cat([det[:, :, S - det_hist : S],   det[:, :, S:]], dim=2)
        den_blk = torch.cat([den[:, :, S - dense_hist : S], den[:, :, S:]], dim=2)
        det_blk = det_blk.flip(dims=[1])
        den_blk = den_blk.flip(dims=[1])
        ctx = torch.cat([den_blk.reshape(B, -1), det_blk.reshape(B, -1), q_past], dim=1)
        if ctx.shape[1] > max_ctx:
            ctx = ctx[:, -max_ctx:]
        return ctx

    max_demos = max(0, (max_ctx - S) // SP)
    if aligned.shape[1] > max_demos:
        aligned = aligned[:, :max_demos]
    demos = aligned.flip(dims=[1])
    return torch.cat([demos.reshape(B, -1), q_past], dim=1)


def blend_futures(aligned: torch.Tensor, distances: torch.Tensor, S: int,
                  mode: str = "inv_dist", tau: float | None = None) -> torch.Tensor:
    """Weighted mean of aligned retrieved futures. Three modes:

      * inv_dist     -- w_k ∝ 1 / (d_k + ε)
      * softmax_tail -- w_k ∝ exp(-d_k / τ); τ = median(d)/5 when tau is None.
      * uniform      -- w_k = 1/K.
    """
    fut = aligned[:, :, S:]                                                 # [B,K,P]
    if mode == "uniform":
        w = torch.full_like(distances, 1.0 / distances.shape[1])
    elif mode == "softmax_tail":
        if tau is None:
            tau = (distances.median(dim=1, keepdim=True).values / 5.0).clamp_min(1e-6)
        w = torch.softmax(-distances / tau, dim=1)
    else:  # inv_dist
        w = 1.0 / (distances + 1e-6)
        w = w / w.sum(dim=1, keepdim=True)
    return (w.unsqueeze(-1) * fut).sum(dim=1)                               # [B,P]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True,
                   choices=["ETTh1", "ETTh2", "ETTm1", "ETTm2",
                            "weather", "electricity", "exchange_rate"])
    p.add_argument("--variant", required=True,
                   choices=["baseline", "none", "cc", "fft", "cc_only", "raw"])
    # Context layout
    p.add_argument("--layout", default="uniform", choices=["uniform", "tiered"])
    p.add_argument("--n_det", type=int, default=1)
    p.add_argument("--det_hist", type=int, default=448)
    p.add_argument("--n_dense", type=int, default=9)
    p.add_argument("--dense_hist", type=int, default=48)
    # MMR
    p.add_argument("--mmr_pool", type=int, default=0,
                   help="if > top_k, retrieve this many candidates then pick top_k via MMR")
    p.add_argument("--mmr_lambda", type=float, default=0.3,
                   help="MMR tradeoff λ: 1.0 = sim-to-query only, 0.0 = diversity only")
    # Blend (step v)
    p.add_argument("--blend_mode", default="inv_dist",
                   choices=["inv_dist", "softmax_tail", "uniform"])
    p.add_argument("--blend_tau", type=float, default=0.0,
                   help="temperature for softmax_tail; 0 = auto (median(d)/5)")
    p.add_argument("--blend_pool_full", action="store_true",
                   help="blend over the full retrieval pool; context uses MMR subset")
    # Consensus / ensemble (step vi)
    p.add_argument("--consensus_only", action="store_true",
                   help="no ICL demos; context = query past alone. Blend still applies.")
    p.add_argument("--ensemble_alpha", type=float, default=0.0,
                   help="v3 ensemble: α·ŷ_unified + (1-α)·ŷ_consensus. 0 disables. "
                        "0.60 is the shipping universal setting.")
    # I/O
    p.add_argument("--tag_suffix", default="")
    p.add_argument("--save_preds", action="store_true")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--data_dir", default="data")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--model", default="amazon/chronos-bolt-base")
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--pred_len", type=int, default=64)
    p.add_argument("--top_k", type=int, default=10)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--max_ctx", type=int, default=2048)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--channel_shard", default=None,
                   help="'start:end' channel slice for sharded runs")
    args = p.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    torch.manual_seed(2021); np.random.seed(2021)

    print(f"[{args.dataset}:{args.variant}] loading data")
    load_top_k = max(args.top_k, args.mmr_pool)
    W = data.load(args.dataset, args.data_dir,
                  seq_len=args.seq_len, pred_len=args.pred_len, top_k=load_top_k)
    n = len(W)
    per_ch = n // W.channels
    base_tag = f"{args.dataset}_{args.variant}{args.tag_suffix}"
    if args.channel_shard:
        c0, c1 = [int(x) for x in args.channel_shard.split(":")]
        lo0, hi0 = c0 * per_ch, c1 * per_ch
        tag = f"{base_tag}_ch{c0:03d}-{c1:03d}"
    else:
        lo0, hi0 = 0, n
        tag = base_tag
    print(f"[{tag}] windows={hi0 - lo0} (of {n} total)  channels={W.channels}")

    from backends import get_forecaster
    forecaster = get_forecaster("chronos_bolt", device=device,
                                dtype=torch.bfloat16, checkpoint=args.model)

    preds, trues = [], []
    t0 = time.time()
    with torch.no_grad():
        for lo in tqdm(range(lo0, hi0, args.batch_size), desc=tag):
            hi = min(lo + args.batch_size, hi0)
            q_past, q_fut, r, dists, _ = W.get_batch(lo, hi, load_top_k)
            q_past, q_fut = q_past.to(device), q_fut.to(device)

            if args.variant == "baseline":
                context = q_past
                y_ret = None
                aligned = None
            else:
                r, dists = r.to(device), dists.to(device)
                r_blend, dists_blend = r, dists
                if args.mmr_pool > args.top_k:
                    idx = mmr_select(q_past, r, dists, args.top_k, args.mmr_lambda)
                    r = torch.gather(r, 1, idx.unsqueeze(-1).expand(-1, -1, r.shape[-1]))
                    dists = torch.gather(dists, 1, idx)
                aligned = align.ALIGNERS[args.variant](q_past, r)
                tau = args.blend_tau if args.blend_tau > 0 else None
                if args.blend_pool_full and args.mmr_pool > args.top_k:
                    aligned_full = align.ALIGNERS[args.variant](q_past, r_blend)
                    y_ret = blend_futures(aligned_full, dists_blend, args.seq_len,
                                          mode=args.blend_mode, tau=tau)
                else:
                    y_ret = blend_futures(aligned, dists, args.seq_len,
                                          mode=args.blend_mode, tau=tau)
                if args.consensus_only:
                    context = q_past
                else:
                    context = build_context(q_past, aligned, args.max_ctx,
                                            layout=args.layout,
                                            n_det=args.n_det, det_hist=args.det_hist,
                                            n_dense=args.n_dense, dense_hist=args.dense_hist)

            y_model = forecaster.predict(context, args.pred_len)            # [B,P]

            if y_ret is not None and args.beta > 0:
                y_hat = (1 - args.beta) * y_model + args.beta * y_ret
            else:
                y_hat = y_model

            if args.ensemble_alpha > 0 and args.variant != "baseline":
                y_model_ctx_free = forecaster.predict(q_past, args.pred_len)
                y_cons = ((1 - args.beta) * y_model_ctx_free + args.beta * y_ret
                          if args.beta > 0 else y_model_ctx_free)
                y_hat = args.ensemble_alpha * y_hat + (1 - args.ensemble_alpha) * y_cons
            preds.append(y_hat.cpu().numpy())
            trues.append(q_fut.cpu().numpy())

    preds = np.concatenate(preds, 0)
    trues = np.concatenate(trues, 0)
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)

    if args.channel_shard:
        out = Path(args.results_dir) / f"{tag}.npz"
        np.savez(out, preds=preds, trues=trues)
        print(f"[{tag}] saved preds shape={preds.shape}  t={round(time.time()-t0,1)}s  →  {out}")
        return

    result = {
        "dataset": args.dataset, "variant": args.variant,
        "mse": mse(preds, trues), "mae": mae(preds, trues),
        "n_windows": int(preds.shape[0]), "seconds": round(time.time() - t0, 1),
        "args": {k: v for k, v in vars(args).items() if k != "gpu"},
    }
    out = Path(args.results_dir) / f"{tag}.json"
    out.write_text(json.dumps(result, indent=2))
    if args.save_preds:
        npz = Path(args.results_dir) / f"{tag}.npz"
        np.savez(npz, preds=preds, trues=trues)
        print(f"[{tag}] saved preds → {npz}")
    print(f"[{tag}] mse={result['mse']:.4f}  mae={result['mae']:.4f}  "
          f"n={result['n_windows']}  t={result['seconds']}s  →  {out}")


if __name__ == "__main__":
    main()

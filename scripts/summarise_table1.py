"""Summarise the seven `{dataset}_cc.json` outputs produced by `run.py`
into a Markdown table that matches Table 1 of the paper."""
from __future__ import annotations
import argparse, json
from pathlib import Path

DATASETS  = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "weather", "exchange_rate", "electricity"]
PRIOR_BEST = {  # Strongest published prior result on the same protocol.
    "ETTh1":         (0.3556, 0.3623),
    "ETTh2":         (0.2451, 0.2981),
    "ETTm1":         (0.2904, 0.3113),
    "ETTm2":         (0.1465, 0.2230),
    "weather":       (0.1453, 0.1770),
    "exchange_rate": (0.0624, 0.1716),
    "electricity":   (0.1120, 0.2003),
}
PAPER_PR  = {  # Phase-RAG paper-published numbers (Table 1).
    "ETTh1":         (0.3434, 0.3612),
    "ETTh2":         (0.2379, 0.2964),
    "ETTm1":         (0.2671, 0.3047),
    "ETTm2":         (0.1384, 0.2188),
    "weather":       (0.1372, 0.1729),
    "exchange_rate": (0.0620, 0.1715),
    "electricity":   (0.1119, 0.2018),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="results")
    args = p.parse_args()
    R = Path(args.results_dir)

    print("Phase-RAG (this run) vs prior best vs paper-published Phase-RAG")
    print("-" * 96)
    print(f"{'Dataset':<14}{'PR MSE':>9}{'PR MAE':>9}  |"
          f"{'prior MSE':>11}{'prior MAE':>11}  |"
          f"{'paper MSE':>11}{'paper MAE':>11}  |{'ΔMSE vs paper':>15}")
    print("-" * 96)
    n_match = 0
    for ds in DATASETS:
        f = R / f"{ds}_cc.json"
        if not f.exists():
            print(f"{ds:<14}  (missing {f})")
            continue
        d = json.load(open(f))
        m, a = d["mse"], d["mae"]
        pr_m, pr_a = PRIOR_BEST[ds]
        pp_m, pp_a = PAPER_PR[ds]
        match = "✓" if abs(m - pp_m) < 5e-3 else "✗"
        if match == "✓":
            n_match += 1
        print(f"{ds:<14}{m:>9.4f}{a:>9.4f}  |"
              f"{pr_m:>11.4f}{pr_a:>11.4f}  |"
              f"{pp_m:>11.4f}{pp_a:>11.4f}  |{m - pp_m:>+13.4f}  {match}")
    print("-" * 96)
    print(f"  reproduced (within ±0.005 abs MSE): {n_match}/{len(DATASETS)}")


if __name__ == "__main__":
    main()

# Phase-RAG

Official implementation of **Phase-RAG**: a training-free retrieval-augmentation
pipeline for frozen Time Series Foundation Models. Retrieved past+future
windows are amplitude- and phase-aligned to the query before they enter
the model's context. With **no learned parameters**, Phase-RAG matches
or beats trained retrieval-augmentation adapters on every dataset of the
standard 7-dataset benchmark, average **−3.75 % MSE** vs the strongest
prior method.

Backbone: **Chronos-Bolt** (`amazon/chronos-bolt-base`).

---

## Recipe (one fixed configuration, all datasets)

```
variant       cc                # Wiener affine + integer-lag CC phase shift
layout        tiered            # 2 detailed (256-past) + 8 dense (32-past) demos
mmr_pool=20, top_k=10, mmr_lambda=0.3
blend_pool_full, blend_mode=softmax_tail, beta=0.15
ensemble_alpha=0.60             # consensus second-pass average
seq_len=512, pred_len=64, max_ctx=2048
```

No per-dataset tuning, no learned parameters anywhere in the pipeline.

## Layout

```
.
├── run.py                         # Phase-RAG driver
├── align.py                       # Wiener affine + CC / FFT phase alignment
├── utils.py                       # MMR diversification
├── data.py                        # data + retrieval index loader
├── metrics.py                     # MSE / MAE
├── backends/
│   ├── __init__.py
│   └── chronos_bolt.py            # thin wrapper around amazon/chronos-bolt-base
├── scripts/
│   ├── reproduce_table1.sh        # one-shot: runs all 7 datasets
│   └── summarise_table1.py        # prints a Markdown comparison table
├── data/                          # placed here by you, see "Data setup" below
├── requirements.txt
└── README.md
```

## 1. Install

```bash
git clone https://github.com/masadi-99/align-rag.git
cd align-rag

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`chronos-forecasting>=1.4.1` will pull in the Chronos-Bolt weights from
HuggingFace on first use (`amazon/chronos-bolt-base`, ~205 MB).

## 2. Data setup

We use the standard 7-dataset benchmark and a leakage-safe top-20
nearest-neighbour retrieval index. The exact files used here come from
the public **TS-RAG** release ([UConn-DSIS/TS-RAG](https://github.com/UConn-DSIS/TS-RAG)),
mirrored on
[Google Drive](https://drive.google.com/drive/folders/12wesXfVwFhdrUY5Kv8yuAWWqN9M77irw?usp=sharing)
and
[HuggingFace](https://huggingface.co/datasets/nkh/TS-RAG-Data).

Download both the **dataset CSVs** and the **retrieval database** and copy
them flat into `data/` so the layout is:

```
data/
├── ETTh1.csv
├── ETTh1_retrieve.csv
├── ETTh2.csv
├── ETTh2_retrieve.csv
├── ETTm1.csv
├── ETTm1_retrieve.csv
├── ETTm2.csv
├── ETTm2_retrieve.csv
├── weather.csv
├── weather_retrieve.csv
├── electricity.csv
├── electricity_retrieve.csv
├── exchange_rate.csv
└── exchange_rate_retrieve.csv
```

The dataset CSVs (`ETTh*.csv`, `ETTm*.csv`, `weather.csv`,
`electricity.csv`, `exchange_rate.csv`) live under `datasets/ETT-small/`,
`datasets/weather/`, etc. in the TS-RAG release. The retrieval indices
(`*_retrieve.csv`) live under `retrieval_database/` in the same release.
Move/rename them flat into `data/` as shown above.

Each `*_retrieve.csv` has columns
`timestamp_idx_0..k-1`, `distance_0..k-1` (one block per channel) for every
test window. On first run the loader caches them to compact `*_retrieve.npz`
files in the same folder, so the heavy CSV is read once.

The exact splits match the Informer benchmark protocol (see
`data.py:_borders`):

* ETTh1 / ETTh2: train 12 months, val 4 months, test 4 months
* ETTm1 / ETTm2: same proportions at 15-minute resolution
* weather / electricity / exchange_rate: 70 / 10 / 20 by row count

A standard scaler is fit on the train rows only and applied to every
split.

## 3. Run

### Quick smoke test (one dataset, ~10 s on H100)

```bash
python run.py \
    --dataset exchange_rate --variant cc --layout tiered \
    --n_det 2 --det_hist 256 --n_dense 8 --dense_hist 32 \
    --mmr_pool 20 --mmr_lambda 0.3 --top_k 10 \
    --blend_pool_full --blend_mode softmax_tail \
    --beta 0.15 --ensemble_alpha 0.60 \
    --gpu 0
```

### Full benchmark reproduction (all 7 datasets)

```bash
GPU=0 bash scripts/reproduce_table1.sh
```

The script writes one JSON per dataset to `results/{dataset}_cc.json` and
ends by printing the comparison table.

## 4. Expected output

```
Phase-RAG vs prior best (Adaptive Retrieval Mixer) vs paper-published Phase-RAG
------------------------------------------------------------------------------------------------
Dataset           PR MSE   PR MAE  | prior MSE prior MAE  |  paper MSE  paper MAE  | ΔMSE vs paper
------------------------------------------------------------------------------------------------
ETTh1             0.3434   0.3612  |   0.3556    0.3623   |    0.3434     0.3612   |     +0.0000  ✓
ETTh2             0.2379   0.2964  |   0.2451    0.2981   |    0.2379     0.2964   |     +0.0000  ✓
ETTm1             0.2671   0.3047  |   0.2904    0.3113   |    0.2671     0.3047   |     +0.0000  ✓
ETTm2             0.1384   0.2188  |   0.1465    0.2230   |    0.1384     0.2188   |     +0.0000  ✓
weather           0.1372   0.1729  |   0.1453    0.1770   |    0.1372     0.1729   |     +0.0000  ✓
exchange_rate     0.0620   0.1715  |   0.0624    0.1716   |    0.0620     0.1715   |     +0.0000  ✓
electricity       0.1119   0.2018  |   0.1120    0.2003   |    0.1119     0.2018   |     +0.0000  ✓
```

### Numerical drift

bf16 matrix-multiply reduction order on different GPUs (and across PyTorch
/CUDA versions) introduces roughly **±0.001 absolute MSE** drift per cell.
Two H100 runs of the same recipe in the same week produced, e.g.,
`ETTh1` MSE 0.3434 vs 0.3426 (relative drift 0.2 %), and
`exchange_rate` 0.0620 vs 0.0617. The `summarise_table1.py` tolerance is
±0.005 MSE absolute; a tighter ±0.001 may need fp32 inference.

## 5. Pipeline overview

For every test window the driver loops `(query past q ∈ ℝ^S, query future
truth y ∈ ℝ^P)` and applies:

| Step | Function                       | What it does                                                      |
|------|--------------------------------|-------------------------------------------------------------------|
| (i)  | `utils.mmr_select`             | MMR diversification: pick K=10 from a pool of 20 candidates       |
| (ii) | `align.affine_align`           | Wiener-shrunk per-pair affine: `a_i = σ_q σ_r / (σ_r² + (σ_q/M)²)` |
| (iii)| `align.phase_align_cc`         | Integer-lag cross-correlation phase shift, |τ| ≤ S/4 = 128       |
| (iv) | `run.build_context` (tiered)   | 2 detailed (256-past) + 8 dense (32-past) demos, query last       |
| (v)  | `run.blend_futures`            | Softmax-tail blend of demo futures into the model output (β=0.15) |
| (vi) | `run.main` (consensus branch)  | Second forward pass on the query alone; α=0.60 average            |

Steps (i)–(iii) are closed-form. Step (iv) is just tensor concatenation.
Step (v) is a single weighted mean. Step (vi) is one extra forward pass.
There are no learned parameters in the pipeline.

## 6. License

MIT.

# TiRex-2 Flash-Linear-Attention (FLA) Drop-In Ablation

Controlled from-scratch pretraining ablation replacing **only** the recurrent cell inside TiRex-2's `BiXLSTM` time mixer (`bi-mlstm` / `bi-slstm`) with drop-in [`flash-linear-attention`](https://github.com/fla-org/flash-linear-attention) layers via `BiFLA` (`src/tirex2/model/component/bi_fla.py`).

Everything else in TiRex-2 is held 100% identical:
- Arcsinh binary-aware scaler & left-padded patch tokenizer (`P=32`, `context_len=1024`, `future_len=64`)
- Bidirectional known-future covariate path (weight-shared reverse cell + `2D -> D` combiner)
- SwiGLU FFN inside the time mixer
- Leakage-safe grouped variate `AttentionBlock` + 4x MLP
- ResidualBlock quantile output head & native next-patch alignment (`token i -> patch i+1`)
- Native `config.json` + `model.safetensors` checkpoints directly loadable via `tirex2.load_model`

All models below use the same 1/10th-scale TiRex-2 architecture (`D=256`, `num_blocks=4`, `num_heads=4`, `head_dim=64`, ~7.2-7.7M total / ~4.0-4.6M univariate active params) trained purely on synthetic data from scratch and evaluated zero-shot on real-world benchmarks (**GIFT-Eval**, **fev-bench-mini**, and **TIME**).

## Synthetic Pretraining Mixture

Pure synthetic multi-profile stream across all 4 TiRex-2 task profiles (`univariate 35%`, `univariate_covariates 20%`, `multivariate 25%`, `multivariate_covariates 20%`) from 6 generators (`synthetic_data.py`):
- `kernelsynth` (20%)
- `cauker` (15%) & `cauker_v2` (25%)
- `sarsim0` (20%)
- `enrich` (10%, failure modes: intermittent, bursty, regime breaks, waves)
- `reverso_tsi_spikes` (10%, spike trains & time-series interpolation)

---

## Results

### 0. 55M Capacity Scale-Up (`D=512, 8 blocks, 8 heads`, 30k x `batch_size=32` = 960k Pure-Synthetic Tasks)

| Backbone | Params (Total / Uni) | Train Speed | Syn Val (asinh ↓) | Cov Gain ↑ | GIFT-Short-5 CRPS ↓ / MASE ↓ | GIFT-Broad-30 WQL ↓ | vs Chronos-2 (Geomean ↓ / Wins) | fev-mini-6 SQL ↓ / MASE ↓ | TIME-6 CRPS ↓ / MASE ↓ | Speed (val/s ↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`kda`** (`KimiDeltaAttention`) | 57.8M / 32.6M | 2.0 step/s | **0.2515** | +2.64% | **0.1151** / **1.967** | **0.2326** | **1.201x (5/30)** | **0.6433** / **0.7827** | 0.2587 / 0.9316 | **455k (4.2x)** |
| **`xlstm`** (native TiRex-2) | 53.6M / 28.4M | 2.1 step/s | 0.2641 | **+2.79%** | 0.1183 / 2.018 | 0.2391 | 1.236x (4/30) | 0.6696 / 0.8073 | **0.2563** / **0.9247** | 108k (1.0x) |

*At 55M scale, `kda` widens its head-to-head lead over native `xlstm` across GIFT-Short-5, GIFT-Broad-30, and `fev-bench-mini` (-3.9% SQL) while matching training throughput and running 4.2x faster at inference. Despite seeing half as many tasks (960k vs 1.92M), 57.8M `kda` already sets a new best GIFT-Broad-30 mean WQL (`0.2326`).*

### 1. 60k Steps x `batch_size=32` (1.92M Fresh Synthetic Tasks, 7.5M Scale)

| Backbone | Params (Total / Uni) | Syn Val (asinh ↓) | Cov Gain ↑ | GIFT-Short-5 CRPS ↓ / MASE ↓ | GIFT-Broad-30 WQL ↓ | vs Chronos-2 (Geomean ↓ / Wins) | fev-mini-6 SQL ↓ / MASE ↓ | TIME-6 CRPS ↓ / MASE ↓ | Speed (val/s ↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`kda`** (`KimiDeltaAttention`) | 7.70M / 4.55M | **0.2424** | +3.24% | **0.1111** / **1.910** | **0.2328** | **1.188x (7/30)** | **0.6286** / **0.7529** | 0.2548 / 0.9263 | **2.12M (8.6x)** |
| **`gdn`** (`GatedDeltaNet`) | 7.70M / 4.56M | 0.2450 | +2.57% | 0.1180 / 1.999 | 0.2350 | 1.208x (3/30) | 0.6421 / 0.7677 | 0.2546 / 0.9275 | 2.06M (8.4x) |
| **`xlstm`** (native TiRex-2) | 7.17M / 4.02M | 0.2576 | **+3.61%** | 0.1176 / 2.047 | 0.2359 | 1.229x (4/30) | 0.6390 / 0.7674 | **0.2543** / **0.9195** | 246k (1.0x) |

*At 60k x B=32, 7.7M pure-synthetic `kda` beats 120M real-data-pretrained Chronos-2 on 7 of 30 GIFT-Eval datasets (`bitbrains_rnd/H`, `bitbrains_fast_storage/H`, `bitbrains_rnd/5T`, `hierarchical_sales/D`, `ett1/D`, `ett1/W`, `electricity/W`), achieves MASE `< 1.0` on `solar/H` (`0.974`), and reaches `xlstm`'s 60k synthetic validation loss by step 30k (~2x sample efficiency).*

### 2. Data Scaling Trajectory (`80k -> 320k -> 1.92M` Synthetic Tasks)

| Benchmark (Metric ↓) | `xlstm` (`80k -> 320k -> 1.92M`) | `gdn` (`80k -> 320k -> 1.92M`) | `kda` (`80k -> 320k -> 1.92M`) |
| :--- | :---: | :---: | :---: |
| **GIFT-Short-5** (CRPS) | `0.1743 -> 0.1310 -> 0.1176` | `0.1416 -> 0.1300 -> 0.1180` | `0.1485 -> 0.1269 ->` **`0.1111`** |
| **GIFT-Broad-30** (WQL) | `0.2700 -> 0.2455 -> 0.2359` | `0.2552 -> 0.2436 -> 0.2350` | `0.2586 -> 0.2444 ->` **`0.2328`** |
| **GIFT-30 vs Chronos-2** (Geomean) | `— -> 1.293x -> 1.229x` | `— -> 1.286x -> 1.208x` | `— -> 1.274x ->` **`1.188x`** |
| **fev-bench-mini** (SQL, 6 MV+cov) | `0.7897 -> 0.6834 -> 0.6390` | `0.7242 -> 0.6826 -> 0.6421` | `0.7229 -> 0.6957 ->` **`0.6286`** |
| **TIME-6** (CRPS, 6 MV) | `0.2646 -> 0.2622 ->` **`0.2543`** | `0.2629 -> 0.2612 -> 0.2546` | `0.2644 -> 0.2595 -> 0.2548` |

### 3. 20k Steps x `batch_size=16` (320k Fresh Synthetic Tasks)

| Backbone | Syn Val (asinh ↓) | Cov Gain ↑ | GIFT-Short-5 CRPS ↓ | GIFT-Broad-30 WQL ↓ | vs Chronos-2 (Geomean ↓ / Wins) | fev-mini-6 SQL ↓ / WQL ↓ | TIME-6 CRPS ↓ / MASE ↓ | Speed (val/s ↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`kda`** | **0.2787** | +1.19% | **0.1269** | 0.2444 | **1.274x (3/30)** | 0.6957 / 0.4157 | **0.2595** / **0.9325** | **2.13M (8.1x)** |
| **`gdn`** | 0.2804 | **+1.47%** | 0.1300 | **0.2436** | 1.286x (4/30) | **0.6826** / **0.4026** | 0.2612 / 0.9384 | 2.07M (7.9x) |
| **`gdn_slstm`** | 0.2805 | +1.23% | 0.1304 | 0.2532 | 1.329x (4/30) | 0.6832 / 0.4153 | 0.2600 / 0.9374 | 1.83M (7.0x) |
| **`xlstm`** | 0.2998 | +1.44% | 0.1310 | 0.2455 | 1.293x (4/30) | 0.6834 / 0.4107 | 0.2622 / 0.9411 | 261k (1.0x) |

### 4. 5k Steps x `batch_size=16` — 9-Model Mechanism Isolation (80k Synthetic Tasks)

| Backbone | `short_conv` | Syn Val (asinh ↓) | GIFT-Short-5 CRPS ↓ | GIFT-Broad-30 WQL ↓ | fev-mini-6 SQL ↓ | TIME-6 CRPS ↓ / MASE ↓ | Speed (val/s ↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gdn` | yes | 0.3077 | **0.1416** | 0.2552 | 0.7242 | **0.2629** / 0.9497 | 2.06M |
| `kda` | yes | **0.3076** | 0.1485 | 0.2586 | **0.7229** | 0.2644 / 0.9536 | 2.13M |
| `gdn_slstm` | yes (2/4) | 0.3133 | 0.1446 | **0.2538** | 0.7319 | 0.2630 / **0.9446** | 260k* |
| `gla_conv` | yes | 0.3209 | 0.1423 | 0.2563 | 0.7327 | 0.2645 / 0.9516 | 2.15M |
| `kda_noconv` | no | 0.3399 | 0.1701 | 0.2647 | 0.7786 | 0.2642 / 0.9517 | — |
| `gdn_noconv` | no | 0.3428 | 0.1711 | 0.2641 | 0.7722 | 0.2640 / 0.9519 | — |
| `gla` | no | 0.3509 | 0.1711 | 0.2646 | 0.7604 | 0.2638 / 0.9517 | **2.54M** |
| `xlstm` | no | 0.3466 | 0.1743 | 0.2700 | 0.7897 | 0.2646 / 0.9495 | 203k |
| `hgrn2` | no | 0.3634 | 0.1788 | 0.2763 | 0.8238 | 0.2671 / 0.9562 | 68k |

*\*Cold Triton compile during 5k eval; steady warm throughput for `gdn_slstm` is `1.83M val/s`.*

**Mechanism Takeaway:** Causal patch-level `short_conv` (`k=4` patches) yields the largest single accuracy boost across all linear-attention families (`gla`, `gdn`, `kda`), while delta-rule state updates (`gdn`, `kda`) provide an additional additive gain both with and without `short_conv`, and `kda` scales best with data at 1.92M tasks.

---

## Reproducing

```bash
# 60k steps x batch_size=32 (1.92M fresh synthetic tasks per model)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
TRITON_CACHE_DIR=$HOME/.triton/cache \
python experiments/fla_ablation/train_ablation.py \
  --backbones xlstm gdn kda \
  --output-dir output/fla_ablation_60k_b32 \
  --steps 60000 --batch-size 32 \
  --embedding-dim 256 --num-blocks 4 --num-heads 4 \
  --lr 4e-4 --min-lr 1e-5 --warmup-steps 1000 \
  --log-every 2000 --eval-every 6000 --save-milestones 30000 \
  --skip-existing --num-workers 8 --prefetch 24 --seed 20261213

# Real-world zero-shot evaluation (GIFT-Eval Short-5, GIFT-Eval Broad-30, fev-bench-mini, TIME)
python experiments/fla_ablation/evaluate_ablation.py \
  --ablation-dir output/fla_ablation_60k_b32 \
  --backbones xlstm gdn kda --checkpoint-tag best --fev-tasks 6

# Forecast plots
python experiments/fla_ablation/plot_forecasts.py \
  --ablation-dir output/fla_ablation_60k_b32 \
  --backbones xlstm gdn kda \
  --title-suffix "60k Steps x B=32 (1.92M Synthetic Tasks)"
```

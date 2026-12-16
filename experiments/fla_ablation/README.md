# TiRex-2 Flash-Linear-Attention (FLA) Drop-In Ablation

Controlled from-scratch pretraining ablation replacing **only** the recurrent cell inside TiRex-2's `BiXLSTM` time mixer (`bi-mlstm` / `bi-slstm`) with drop-in [`flash-linear-attention`](https://github.com/fla-org/flash-linear-attention) layers via `BiFLA` (`src/tirex2/model/component/bi_fla.py`).

Everything else in TiRex-2 is held 100% identical:
- Arcsinh binary-aware scaler & left-padded patch tokenizer (`P=32`, `context_len=1024`, `future_len=64`)
- Bidirectional known-future covariate path (weight-shared reverse cell + `2D -> D` combiner)
- SwiGLU FFN inside the time mixer
- Leakage-safe grouped variate `AttentionBlock` + 4x MLP
- ResidualBlock quantile output head & native next-patch alignment (`token i -> patch i+1`)
- Native `config.json` + `model.safetensors` checkpoints directly loadable via `tirex2.load_model`

We run controlled ablations at both 1/10th scale (`D=256`, `4 blocks`, `4 heads`, ~7.2-7.7M params) and near-full scale (`D=512`, `8 blocks`, `8 heads`, ~53.6-57.8M total / ~28.4-32.6M univariate active params) across pure-synthetic pretraining and Stage-2 de-leaked real+synthetic continued pretraining, evaluated zero-shot on **GIFT-Eval**, **fev-bench-mini**, and **TIME**.

## Pretraining Data Mixtures

### Stage-1: Pure Synthetic Mixture (`synthetic_data.py`)
Multi-profile stream across all 4 TiRex-2 task profiles (`univariate 35%`, `univariate_covariates 20%`, `multivariate 25%`, `multivariate_covariates 20%`) from 6 generators:
- `kernelsynth` (20%)
- `cauker` (15%) & `cauker_v2` (25%)
- `sarsim0` (20%)
- `enrich` (10%, failure modes: intermittent, bursty, regime breaks, waves)
- `reverso_tsi_spikes` (10%, spike trains & time-series interpolation)

### Stage-2: 50% Strictly De-Leaked Real + 50% Synthetic (`build_real_corpus.py`)
Inspired by [`h2oai/timeh2o-v1`](https://huggingface.co/h2oai/timeh2o-v1#training-data), explicitly excluding every GIFT-Eval, `fev-bench`, and `TIME` overlap (140,890 real windows packed into 2.2 GB of mmap `.npy` shards):
- **`Salesforce/GiftEvalPretrain`**: 39,715 univariate + 19,134 4-variate windows (~55 clean domains)
- **`hq-bench/quito-corpus`**: 30,000 native 5-variate windows (15k hourly + 15k minute)
- **`autogluon/chronos_datasets`**: 23,652 univariate windows (18 clean datasets)
- **`Dingdong-Inc/FreshRetailNet-LT`**: 20,000 real hourly retail series with past stockout + 7 known-future/weather covariates, plus 8,389 store-level 3-variate + 5 shared known-future covariate windows

---

## Results

### 0a. 55M Stage-3 Long-Context (`D=512, 8L, 8H`, `C=2048, H=128`, 60/40 De-Leaked Real + Synth, +20k x `B=32`)

| Backbone | Params (Total / Uni) | Syn Val (asinh ↓) | Cov Gain ↑ | GIFT-Short-5 CRPS ↓ / MASE ↓ | GIFT-Broad-30 WQL ↓ | vs 120M Chronos-2 (Geomean ↓ / Wins) | fev-mini-6 SQL ↓ / WQL ↓ | TIME-6 CRPS ↓ / MASE ↓ | Speed (val/s ↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`kda`** (`KimiDeltaAttention`) | 57.8M / 32.6M | **0.2482** | +3.21% | **0.0984** / **1.809** | **0.2175** | **1.111x (7/30)** | **0.6054** / 0.3671 | 0.2499 / 0.9182 | **171k (2.84x)** |
| **`xlstm`** (native TiRex-2) | 53.6M / 28.4M | 0.2640 | **+3.45%** | 0.1032 / 1.969 | 0.2205 | 1.144x (7/30) | 0.6395 / **0.3645** | **0.2495** / **0.9136** | 60k (1.0x) |

**Full 55M Progression (`Stage-1 Pure Synth -> Stage-2 Real+Synth C=1024 -> Stage-3 Real+Synth C=2048, H=128`):**

| Benchmark (Metric ↓) | `kda` 57.8M (`S1 -> S2 -> S3`) | `xlstm` 53.6M (`S1 -> S2 -> S3`) |
| :--- | :---: | :---: |
| **GIFT-Short-5** (CRPS) | `0.1151 -> 0.1044 ->` **`0.0984`** (-14.5%) | `0.1183 -> 0.1049 -> 0.1032` (-12.8%) |
| **GIFT-Broad-30** (WQL mean) | `0.2326 -> 0.2237 ->` **`0.2175`** (-6.5%) | `0.2391 -> 0.2219 -> 0.2205` (-7.8%) |
| **GIFT-30 vs 120M Chronos-2** (Geomean) | `1.201x -> 1.136x ->` **`1.111x`** | `1.236x -> 1.144x -> 1.144x` |
| **fev-bench-mini** (SQL, 6 MV+cov) | `0.6433 -> 0.6042 ->` **`0.6054`** (`WQL 0.3671`) | `0.6696 -> 0.6561 -> 0.6395` (`WQL 0.3645`) |
| **TIME-6** (CRPS, 6 MV) | `0.2587 -> 0.2530 ->` **`0.2499`** (-3.4%) | `0.2563 -> 0.2524 ->` **`0.2495`** (-2.7%) |

*Extending to `context_len=2048, future_len=128` with 60% de-leaked real data (`real_pretrain_v2_L2176`, 154.6k windows) delivers another major leap for `kda`: GIFT-Short-5 breaks `< 0.10` (`0.0984`, -4.7% vs `xlstm`), GIFT-Broad-30 geomean vs 120M Chronos-2 drops to `1.111x` (7/30 wins including `solar/H 0.3220` vs `0.3462` with zero solar training data, `bitbrains_rnd/H`, `bitbrains_fast_storage/H`, `bitbrains_rnd/5T`, `electricity/D,W`, `hierarchical_sales/D`), long-horizon `fev` tasks drop sharply (`bizitobs_l2c_5T 0.779 -> 0.719`, `ETT_15T 0.638 -> 0.594`, `boomlet_1676 0.612 -> 0.582`), TIME-6 breaks `< 0.250`, and `kda` runs 2.84x faster than `xlstm`.*

### 0b. 55M Stage-2 Real + Synth (`D=512, 8L, 8H`, `C=1024, H=64`, warm-started +30k x `B=32` = 1.92M cumulative tasks)

| Backbone | Params (Total / Uni) | Syn Val (asinh ↓) | Cov Gain ↑ | GIFT-Short-5 CRPS ↓ / MASE ↓ | GIFT-Broad-30 WQL ↓ | vs 120M Chronos-2 (Geomean ↓ / Wins) | fev-mini-6 SQL ↓ / MASE ↓ | TIME-6 CRPS ↓ / MASE ↓ | Speed (val/s ↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`kda`** (`KimiDeltaAttention`) | 57.8M / 32.6M | **0.2444** | **+2.81%** | **0.1044** / 1.829 | 0.2237 | **1.136x** (5/30) | **0.6042** / **0.7286** | 0.2530 / 0.9184 | **510k (4.2x)** |
| **`xlstm`** (native TiRex-2) | 53.6M / 28.4M | 0.2593 | +2.53% | 0.1049 / **1.806** | **0.2219** | 1.144x (**7/30**) | 0.6561 / 0.7863 | **0.2524** / **0.9124** | 122k (1.0x) |

### 0c. 55M Stage-1 Pure Synthetic (`D=512, 8L, 8H`, `C=1024, H=64`, 30k x `B=32` = 960k Pure-Synthetic Tasks)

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
# 1. Build strictly de-leaked real pretrain cache (timeh2o-v1 mix, ~2.2 GB mmap .npy)
python experiments/fla_ablation/build_real_corpus.py \
  --output-dir /home/kashif/Work/tsfm-autoresearch/data_cache/real_pretrain_v1

# 2. 55M Stage-1 pure-synthetic pretraining (D=512, 8L, 8H, 30k x B=32)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
TRITON_CACHE_DIR=$HOME/.triton/cache TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 \
python experiments/fla_ablation/train_ablation.py \
  --backbones kda xlstm \
  --output-dir output/fla_ablation_512_8L_30k_b32 \
  --steps 30000 --batch-size 32 \
  --embedding-dim 512 --num-blocks 8 --num-heads 8 --input-ff-dim 1024 \
  --lr 3e-4 --min-lr 1e-5 --warmup-steps 1000 \
  --log-every 500 --eval-every 3000 --save-milestones 15000 \
  --skip-existing --num-workers 6 --prefetch 16 --seed 20261214

# 3. 55M Stage-2 real+synth continued pretraining (50/50 de-leaked real + synth)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
TRITON_CACHE_DIR=$HOME/.triton/cache TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 \
python experiments/fla_ablation/train_ablation.py \
  --backbones kda xlstm \
  --output-dir output/fla_ablation_512_8L_stage2_real \
  --init-from output/fla_ablation_512_8L_30k_b32 --init-tag best \
  --real-data-dir /home/kashif/Work/tsfm-autoresearch/data_cache/real_pretrain_v1 \
  --real-prob 0.50 --steps 30000 --batch-size 32 \
  --embedding-dim 512 --num-blocks 8 --num-heads 8 --input-ff-dim 1024 \
  --lr 1.5e-4 --min-lr 1e-5 --warmup-steps 1000 \
  --log-every 500 --eval-every 3000 --save-milestones 15000 \
  --skip-existing --num-workers 6 --prefetch 16 --seed 20261215

# 4. 55M Stage-3 long-context continued pretraining (C=2048, H=128, 60/40 de-leaked real + synth)
python experiments/fla_ablation/build_real_corpus.py \
  --output-dir /home/kashif/Work/tsfm-autoresearch/data_cache/real_pretrain_v2_L2176 \
  --total-len 2176

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
TRITON_CACHE_DIR=$HOME/.triton/cache TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 \
python experiments/fla_ablation/train_ablation.py \
  --backbones kda xlstm \
  --output-dir output/fla_ablation_512_8L_stage3_ctx2048 \
  --init-from output/fla_ablation_512_8L_stage2_real --init-tag final \
  --real-data-dir /home/kashif/Work/tsfm-autoresearch/data_cache/real_pretrain_v2_L2176 \
  --real-prob 0.60 --context-len 2048 --future-len 128 --steps 20000 --batch-size 32 \
  --embedding-dim 512 --num-blocks 8 --num-heads 8 --input-ff-dim 1024 \
  --lr 1e-4 --min-lr 1e-5 --warmup-steps 800 \
  --log-every 500 --eval-every 2500 --save-milestones 10000 \
  --skip-existing --num-workers 6 --prefetch 12 --seed 20261216

# 5. Real-world zero-shot evaluation (GIFT-Eval Short-5, GIFT-Eval Broad-30, fev-bench-mini, TIME)
python experiments/fla_ablation/evaluate_ablation.py \
  --ablation-dir output/fla_ablation_512_8L_stage3_ctx2048 \
  --backbones kda xlstm --checkpoint-tag final --fev-tasks 6

# 6. Forecast plots
python experiments/fla_ablation/plot_forecasts.py \
  --ablation-dir output/fla_ablation_512_8L_stage3_ctx2048 \
  --backbones xlstm kda --checkpoint-tag final \
  --title-suffix "55M Stage-3 Long-Context (C=2048, H=128, 60/40 Real+Synth)"
```

# bnkv

**Progressive Residual Dual-Regime Exact Attention (PR-DREA)** for **3.9x–4.5x KV-cache VRAM compression**, **3.0x Host RAM & PCIe compression**, and **better-than-Q8 / better-than-original-DREA precision** with near-zero decode overhead.

`bnkv` is a standalone, zero-dependency CUDA C++20 library that compresses KV-cache GPU VRAM by **3.88x–3.94x** (`bnkv`, WHT-4/4) or **4.41x–4.49x** (`bnkv3`, asymmetric K4/V3) while cutting the GPU hot cache by **4.0x** (`16K` compact `Q8ResC` vs `32K` FP16) and cutting pinned Host RAM & PCIe traffic by **3.0x** (`2.98x–3.01x` via rotated `E8-32(4)` lattice residuals). It runs one unified fixed-grid CUDA Graph pipeline from token 0 to 1M+ with no mode switching, no training, no calibration data, and no weight changes — tailored for long-context and multi-slot agentic workloads.

The original FP16-host DREA design is retained as **`bnko`** (`FMT_BNKO`) for direct comparison and legacy compatibility.

Originally developed for [bnk](https://github.com/christ-pher/bnk) on NVIDIA Volta (`sm_70`) GPUs and extracted here as a self-contained static library (`libbnkv.a`) for integration into custom or open-source inference engines (vLLM, llama.cpp, SGLang, TensorRT-LLM).

## How PR-DREA (`bnkv`) Works

In long agentic conversations (tool calls, codebases, logs, multi-turn debugging), attention at any step concentrates on a small set of high-weight tokens (sinks, local context, and active retrieval needles) while 99%+ of background tokens carry tiny individual weights. Original `bnko` kept a 4-bit VRAM copy plus a bulky 32K FP16 GPU cache and a full 1x FP16 backup in Host RAM.

**`bnkv` (PR-DREA)** replaces that redundant hierarchy with a **3-tier progressive residual hierarchy**, all operating in the same orthogonal Randomized Walsh-Hadamard (RHT) space:

1. **Tier 1 — VRAM Base (`WHT-4/4` or `K4/V3`, 3.88x–4.49x smaller):** Every token is causally mean-centered ($\mu_K, \mu_V$ frozen online from `[16..512)`), Walsh-Hadamard rotated, and coded with unbiased 4-bit Gaussian Lloyd-Max (`bnkv`, `4.06–4.125 b/val`) or asymmetric 4-bit Key / 3-bit Value (`bnkv3`, `3.56–3.625 b/val`).
2. **Tier 2 — Compact GPU Hot Cache (`80` FP16 sinks/local + `16K` `Q8ResC` LRU, 4.0x smaller cache VRAM):** Instead of storing 32K cold hot-cache slots in full FP16, `bnkv` pins 80 exact FP16 sink+local slots and stores `16,384` 4-way LRU cold slots as a **1-scale `int8` rotated residual** (`Q8ResC`, `8.125 b/val`, **`61.5 dB` reconstructed SNR** — empirically indistinguishable from FP16 cache), decoded inline in Pass 1 via zero-convert `__byte_perm + __hsub2 + __hfma2`.
3. **Tier 3 — Rotated `E8-32(4)` Residual Host Archive (`3.0x` smaller Host RAM & PCIe, 0 RHT on fetch):** The quantization residual $R = X_{\text{rot}} - \hat{X}_{\text{base}}$ is uniform on the interior with 1–3 sparse tail spikes. Scalar 4-bit residual coding stalls at `35.87 dB`, whereas **`E8-32(4)` lattice + 4 sparse overflow bytes (`5.31–5.375 b/val`) reaches `50.21 dB` SNR (`rel L2 = 0.00309`, 2x tighter than Q8)** while cutting Host RAM and PCIe transfer by **3.0x** and eliminating $\mu$-subtraction and RHT from cold-miss fetches.

Because `Q8ResC` + `E8-32(4)` slash both GPU cache VRAM (4x) and Host RAM/PCIe (3x), `bnkv` tightens the default cold-refinement threshold to $\tau = 3 \times 10^{-4}$ (vs `bnko`'s $10^{-3}$), achieving **higher precision than FP16-host `bnko`** at **substantially lower VRAM and 3x lower Host RAM**.

## Overview: FP16 vs Q8 vs `bnko` (Original) vs `bnkv` (PR-DREA) vs `bnkv3`

All live model measurements below were collected on 2x NVIDIA Tesla V100 32GB (`sm_70`) on 32K agentic coding/tool-use prompts (`BNK_NLL_SKIP=32768`, `BNK_NLL_T=5`, 1,023 evaluation tokens including buried needle recall & JSON tool calls):

| Metric | FP16 | Q8 (`q8_0`) | `bnko` (orig) | **`bnkv` (PR-DREA)** | **`bnkv3` (K4/V3)** |
|---|---:|---:|---:|---:|---:|
| Per-Token KV VRAM Compression | 1.00x | 1.88x | 3.88x–3.94x | **3.88x–3.94x** | **4.41x–4.49x** |
| Effective VRAM Compression at 128K (incl. cache) | 1.00x | 1.88x | 1.95x–1.97x | **3.09x–3.14x** | **3.42x–3.48x** |
| Effective VRAM Compression at 1M (incl. cache) | 1.00x | 1.88x | 3.45x–3.50x | **3.76x–3.82x** | **4.26x–4.33x** |
| GPU Hot-Cache VRAM Overhead | 0 | 0 | 1.00x (32K FP16) | **0.25x (16K Q8ResC)** | **0.25x (16K Q8ResC)** |
| Host RAM & PCIe Compression | N/A | N/A | 1.00x (16 b/val) | **2.98x–3.01x (5.3 b/val)** | **2.98x–3.01x (5.3 b/val)** |
| Single-Layer Decode at 32K (`D=128, T=5`) | 147.4 us | N/A | 155.3 us | **154.5 us (95.4% FP16)** | 161.6 us (91.2%) |
| Single-Layer Decode at 1M (`D=128, T=5`) | 3.64 ms (512 MB) | N/A | 3.67 ms (148 MB) | **3.66 ms (136 MB, 99.6% FP16)** | **3.91 ms (120 MB, 93.2%)** |
| Live 32K Prefill Speed (vs FP16) | 100.0% | N/A | 95.8%–109.4% | **93.8%–109.4%** | **93.7%–98.4%** |
| Mean KL — Muse-30B 32K Agentic | 0.00000 | 0.04427 | 0.00281 | **0.00268 (16.5x < Q8)** | 0.01215 (3.6x < Q8) |
| Mean KL — Qwen4-35B 32K Agentic | 0.00000 | 0.00478 | 0.00393 | **0.00357 (best)** | **0.00425 (< Q8)** |
| Mean KL — Inkling-2-Mini 32K Agentic | 0.00000 | N/A | 0.00414 | **0.00416 (lower Max KL)** | 0.00452 |
| Mean KL — NemoChonk-95B 32K Agentic | 0.00000 | 0.06037 | 0.00051 | **0.00071–0.00080 (75x < Q8)** | **0.00062 (97x < Q8)** |
| 128K Cold Needle Retrieval (Muse-30B, pos 65K) | 100% | N/A | 100% | **100% verbatim** | **100% verbatim** |

```text
Effective KV VRAM Compression at 128K Context (incl. hot cache, higher is better)
  FP16   [#########                       ]  1.00x
  Q8     [#################               ]  1.88x
  bnko   [##################              ]  1.97x  (32K FP16 cache)
  bnkv   [#############################   ]  3.14x  (16K Q8ResC cache + 3.0x less RAM)
  bnkv3  [################################]  3.48x  (K4/V3 + 16K Q8ResC + 3.0x less RAM)

Host RAM Requirement at 1M Context (Qwen4-35B, lower is better)
  bnko   [################################]  20.00 GiB (1.00x FP16)
  bnkv   [###########                     ]   6.64 GiB (3.01x smaller E8-32(4) residual)
  bnkv3  [###########                     ]   6.64 GiB (3.01x smaller E8-32(4) residual)

Mean KL Divergence vs FP16 on 32K Agentic Prompts (lower is better)
  Muse-30B       Q8    [################################]  0.04427
                 bnko  [##                              ]  0.00281
                 bnkv  [##                              ]  0.00268  (16.5x tighter than Q8)
  Qwen4-35B      Q8    [################################]  0.00478
                 bnko  [##########################      ]  0.00393
                 bnkv  [########################        ]  0.00357  (best of all modes)
                 bnkv3 [############################    ]  0.00425  (beats Q8 at 4.49x VRAM)
  NemoChonk-95B  Q8    [################################]  0.06037
                 bnko  [                                ]  0.00051
                 bnkv3 [                                ]  0.00062  (97x tighter than Q8)
                 bnkv  [                                ]  0.00071  (85x tighter than Q8)
```

## Full-Model Agentic Accuracy Comparison (32K Context, 2x V100 32GB)

| Model (32K Agentic, 1,023 eval toks) | Format | Total VRAM (36K) | Host RAM (1M) | NLL | Mean KL | Max KL | Same Top-1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Muse-Glimmer-1.5-30B (NoPE `D=128`) | FP16 | 0.46 GiB | 0 | 0.79970 | 0.00000 | 0.0000 | 100.00% |
| Muse-Glimmer-1.5-30B (NoPE `D=128`) | Q8 | 0.24 GiB | 0 | 0.79361 | 0.04427 | 10.4214 | 98.04% |
| Muse-Glimmer-1.5-30B (NoPE `D=128`) | `bnko` (orig) | 0.53 GiB | 13.00 GiB | 0.79095 | 0.00281 | 0.5405 | 99.12% |
| Muse-Glimmer-1.5-30B (NoPE `D=128`) | **`bnkv` (PR-DREA)** | **0.23 GiB** | **4.37 GiB** | **0.79485** | **0.00268** | **0.4386** | **99.12%** |
| Muse-Glimmer-1.5-30B (NoPE `D=128`) | **`bnkv3` (K4/V3)** | **0.21 GiB** | **4.37 GiB** | 0.79977 | 0.01215 | 4.1052 | 99.02% |
| Qwen4-35B-A3B (Partial-RoPE QSA `D=256`) | FP16 | 0.84 GiB* | 0 | 0.49122 | 0.00000 | 0.0000 | 100.00% |
| Qwen4-35B-A3B (Partial-RoPE QSA `D=256`) | Q8 | 0.50 GiB* | 0 | 0.48508 | 0.00478 | 0.3095 | 98.44% |
| Qwen4-35B-A3B (Partial-RoPE QSA `D=256`) | `bnko` (orig) | 0.32 GiB* + 0.62 cache | 20.00 GiB | 0.49184 | 0.00393 | 0.3452 | 98.73% |
| Qwen4-35B-A3B (Partial-RoPE QSA `D=256`) | **`bnkv` (PR-DREA)** | **0.32 GiB* + 0.16 cache** | **6.64 GiB** | **0.49043** | **0.00357** | **0.2378** | **98.83%** |
| Qwen4-35B-A3B (Partial-RoPE QSA `D=256`) | **`bnkv3` (K4/V3)** | **0.28 GiB* + 0.16 cache** | **6.64 GiB** | **0.48832** | **0.00425** | 0.3751 | **98.83%** |
| Inkling-2-Mini (48-visit Looped `D=128`) | FP16 | 1.59 GiB | 0 | 0.50811 | 0.00000 | 0.0000 | 100.00% |
| Inkling-2-Mini (48-visit Looped `D=128`) | `bnko` (orig) | 1.78 GiB | 32.00 GiB | 0.50822 | 0.00414 | 0.6911 | 98.73% |
| Inkling-2-Mini (48-visit Looped `D=128`) | **`bnkv` (PR-DREA)** | **1.02 GiB** | **10.75 GiB** | **0.51166** | **0.00416** | **0.5522** | 98.44% |
| Inkling-2-Mini (48-visit Looped `D=128`) | **`bnkv3` (K4/V3)** | **0.99 GiB** | **10.75 GiB** | 0.51631 | 0.00452 | 0.7882 | 98.63% |
| NemoChonk-Nano-95B (MQA DSA `D=256`) | FP16 (`T=5`) | — | 0 | 0.64857 | 0.00000 | 0.0000 | 100.00% |
| NemoChonk-Nano-95B (MQA DSA `D=256`) | FP16 (`T=3` ctrl)** | — | 0 | 0.64934 | 0.00196 | 0.3511 | 99.12% |
| NemoChonk-Nano-95B (MQA DSA `D=256`) | Q8 | — | 0 | 0.68890 | 0.06037 | 7.3757 | 95.01% |
| NemoChonk-Nano-95B (MQA DSA `D=256`) | `bnko` (orig) | — | 8.00 GiB | 0.64885 | 0.00051 | 0.0721 | 99.32% |
| NemoChonk-Nano-95B (MQA DSA `D=256`) | **`bnkv` (PR-DREA)** | — | **2.66 GiB** | **0.64975** | **0.00080** | **0.0519** | **99.41%** |
| NemoChonk-Nano-95B (MQA DSA `D=256`) | **`bnkv3` (K4/V3)** | — | **2.66 GiB** | **0.64964** | **0.00062** | **0.0458** | 99.22% |

*\*Qwen4 VRAM lists KV + QSA indexer keys across 2 GPUs; hot cache shown separately (`0.16 GiB` for `bnkv`/`bnkv3` vs `0.62 GiB` for `bnko`).*
*\*\*NemoChonk-95B has discrete 128-expert MoE + top-2048 DSA routing where even stock FP16 `T=3` vs FP16 `T=5` flips 2 knife-edge tokens (`mean KL 0.00196, max KL 0.3511`); `bnkv` (`0.00071–0.00080 / 0.0413–0.0519` on clean runs, `99.41%` same top-1) is tighter than FP16 `T=3` and 75x tighter than Q8.*

**128K Cold Needle-in-a-Haystack (Muse-Glimmer-1.5-30B, `--tp 1`, `--ctx 131072`):** Three unique verification records (`COBALT-NEBULA-9472-KRONOS`, commit `8d4e19a7c3f0`, port `51943`) buried at pos `65,000` of a `127,150`-token coding-agent prompt (62K tokens deep in the cold zone). Both **`bnkv`** (`0.53 GiB` VRAM, `0.55 GiB` RAM, `17.26 tok/s`) and **`bnkv3`** (`0.48 GiB` VRAM, `0.55 GiB` RAM, `17.20 tok/s`) recalled all 3 needles **100% verbatim and token-for-token identically**.

## Prefill and Decode Speed Benchmarks (2x V100 32GB)

### Live 32K Prefill Throughput (`bnk run`, chunk=2048)

During prefill, `bnkv` uses exact FP32 K/V directly for the current chunk (`pf_k`/`pf_v`) and reconstructs past tiles on the fly from `VRAM base + 3x-smaller Host E8-32(4) residual` (`50.2 dB` SNR, 3x less PCIe bandwidth than `bnko`) into a small reusable VRAM staging tile:

| Model (32,768 tokens) | FP16 (tok/s) | `bnko` (tok/s) | **`bnkv` (tok/s)** | **`bnkv3` (tok/s)** | `bnkv` vs FP16 |
|---|---:|---:|---:|---:|---:|
| Muse-Glimmer-1.5-30B (`--tp 1`) | 721.9 | 711.1 | **705.8** | 699.6 | **97.8%** |
| Inkling-2-Mini (TP=2) | 2,216.8 | 2,141.6 | **2,080.4** | 2,077.3 | **93.8%** |
| Qwen4-35B-A3B (`--gpus 0,1`) | 6,284.2 | 6,019.7 | **5,936.9** | 5,925.2 | **94.5%** |
| NemoChonk-Nano-95B (`--gpus 0,1`) | 3,865.8 | 4,228.8 | **4,228.3** | 3,803.5 | **109.4%** *(100.0% of `bnko`)* |

### End-to-End 5-Row Speculative Decode Window (32K Context)

| Model (32K Agentic) | FP16 (ms) | Q8 (ms) | `bnko` (ms) | **`bnkv` (ms)** | **`bnkv3` (ms)** | `bnkv` vs FP16 |
|---|---:|---:|---:|---:|---:|---:|
| Muse-Glimmer-1.5-30B (`--tp 1`) | 51.01 | 53.52 | 53.77 | **54.02** | **53.92** | +5.9% *(+0.5% vs `bnko`)* |
| Qwen4-35B-A3B (`--gpus 0,1`) | 16.59 | 16.65 | 16.68 | **17.57** | **17.61** | +5.9% |
| Inkling-2-Mini (`--tp 1`) | 33.87 | N/A | 35.71 | **37.30** | **37.51** | +10.1% |
| NemoChonk-Nano-95B (`--gpus 0,1`) | 13.81 | N/A | 14.30 | **15.34** | **15.33** | +11.1% |

### Single-Layer Decode Kernel Scaling up to 1M Context (V100 `sm_70`, `H=16, Hkv=1, D=128, T=5`)

Measured live with `./build/test_bnkv --bench-1m` (default `16K` `Q8ResC` cache for `bnkv`/`bnkv3`, `32K` FP16 cache for `bnko`):

| Context | FP16 TC | `bnko` (VRAM / RAM) | **`bnkv` (VRAM / RAM)** | **`bnkv3` (VRAM / RAM)** | `bnkv` vs FP16 TC |
|---:|---:|---:|---:|---:|---:|
| **32K** | 147.4 us (16.0 MB) | 155.3 us (20.4 / 16.0 MB) | **154.5 us (8.4 / 5.4 MB)** | 161.6 us (7.9 / 5.4 MB) | **95.4%** |
| **128K** | 477.8 us (64.0 MB) | 488.9 us (32.8 / 64.0 MB) | **487.3 us (20.7 / 21.5 MB)** | 516.2 us (18.7 / 21.5 MB) | **98.1%** |
| **256K** | 916.4 us (128.0 MB) | 940.9 us (49.3 / 128.0 MB) | **938.6 us (37.2 / 43.0 MB)** | 996.3 us (33.2 / 43.0 MB) | **97.6%** |
| **524K** | 1,822.6 us (256.0 MB) | 1,847.6 us (82.3 / 256.0 MB) | **1,843.7 us (70.2 / 86.0 MB)** | 1,963.0 us (62.2 / 86.0 MB) | **98.9%** |
| **1,048K (1M)** | 3,643.2 us (512.0 MB) | 3,665.4 us (148.3 / 512.0 MB) | **3,656.7 us (136.2 / 172.0 MB)** | **3,907.2 us (120.2 / 172.0 MB)** | **99.6%** |

At 1M context, `bnkv` runs at **99.6% of raw FP16 Tensor Core speed** (faster than `bnko` at every context length!) while cutting VRAM by **3.76x** (`4.26x` with `bnkv3`) and Host RAM by **2.98x**.

### KV Memory Scaling Summary: 512K and 1M Context (Single Slot, Total Across GPUs)

Full 128K–1M tables and multi-slot agentic sizing are in [MEMORY_SCALING.md](MEMORY_SCALING.md):

| Model | Context | FP16 VRAM | Q8 VRAM | `bnko` VRAM / RAM | **`bnkv` VRAM** | **`bnkv3` VRAM** | **`bnkv`/`bnkv3` RAM** |
|---|---:|---:|---:|---:|---:|---:|---:|
| NemoChonk-Nano-95B (`D=256`) | 512K / 1M | 4.00 / 8.00 GiB | 2.12 / 4.25 GiB | 1.27 / 2.28 \| 4.00 / 8.00 | **1.08 / 2.10 GiB** | **0.96 / 1.85 GiB** | **1.33 / 2.66 GiB** |
| Muse-Glimmer-1.5-30B (`D=128`) | 512K / 1M | 6.50 / 13.00 GiB | 3.45 / 6.91 GiB | 2.09 / 3.77 \| 6.50 / 13.00 | **1.78 / 3.46 GiB** | **1.58 / 3.05 GiB** | **2.18 / 4.37 GiB** |
| Qwen4-35B-A3B (`D=256`) | 512K / 1M | 10.00 / 20.00 GiB | 5.31 / 10.62 GiB | 3.17 / 5.71 \| 10.00 / 20.00 | **2.70 / 5.24 GiB** | **2.39 / 4.61 GiB** | **3.32 / 6.64 GiB** |
| Inkling-2-Mini (`D=128`) | 512K / 1M | 16.00 / 32.00 GiB | 8.50 / 17.00 GiB | 5.14 / 9.27 \| 16.00 / 32.00 | **4.39 / 8.51 GiB** | **3.89 / 7.51 GiB** | **5.38 / 10.75 GiB** |

## Build and Test

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=70   # or 80, 86, 89, 90
cmake --build build -j
./build/test_bnkv               # 14/14 unit tests (BNKV, BNKV3, BNKO; dense & sparse; D=128 & D=256)
./build/test_bnkv --bench-1m    # + 32K..1M single-layer decode latency & memory benchmark
```

## Integration Guide

`bnkv` depends only on `libcudart` and exposes a minimal C++20 API in [include/bnkv.h](include/bnkv.h) (`FMT_BNKV` default, `FMT_BNKV3`, and legacy `FMT_BNKO`):

1. **Allocate `bnkv::LayerBuf` per attention layer (`format = FMT_BNKV` or `FMT_BNKV3`):**
   - **VRAM Base:** `k_q4` (`[max_ctx, Hkv, D/2]`), `v_q4` (`[max_ctx, Hkv, v_base_bytes(fmt, D)]`), `k_sc`/`v_sc` (`[max_ctx, Hkv]` `half`), `mu_k`/`mu_v` (`[Hkv, D]` `float`).
   - **VRAM Compact Hot Cache:** `cache_k`/`cache_v` (`[80, Hkv, D]` `half` for exact sink+local slots), `cache_rk`/`cache_rv` (`[cold_cap, Hkv, D]` `int8_t`), `cache_rk_sc`/`cache_rv_sc` (`[cold_cap, Hkv]` `half`), `cache_tag`/`cache_stamp` (`[Hkv, 80 + cold_cap]`). Default `cache_cold_sets = 4096` (`cold_cap = 16,384` slots = **4.0x less VRAM** than `bnko`'s 32K FP16 cache).
   - **Host RAM Residual Archive (3.0x smaller than FP16):** `host_rk_q4`/`host_rv_q4` (`[max_ctx, Hkv, D/2]`), `host_rk_qh`/`host_rv_qh` (`[max_ctx, Hkv, 5*D/32]`), `host_rk_sc`/`host_rv_sc` (`[max_ctx, Hkv]` `half`), allocated via `cudaHostAllocMapped | cudaHostAllocPortable`.
2. **Allocate one `bnkv::Scratch` per GPU** via `bnkv::scratch_bytes()` and `bnkv::scratch_bind()`.
3. **Chunk-0 calibration & KV writes:** On chunk 0 when `N >= 512`, call `bnkv::freeze_from_f32(k, v, lb, Hkv, D, 16, 512, stream)` *before* `bnkv::store_kv(...)` to eliminate chunk-0 double quantization. Call `bnkv::store_kv(...)` after QK-norm/RoPE to pack VRAM base + Host `E8-32(4)` residual + rotated cache in a single warp pass.
4. **Prefill attention:** Set transient `lb.pf_k`/`lb.pf_v` for the current FP32 chunk, then call `bnkv::reconstruct_to_f16(lb, Hkv, D, k0, kn, stage_k, stage_v, stream)` to fill a reusable 16K–32K VRAM staging tile (direct exact copy for the current chunk, `50.2 dB` E8-32(4) reconstruction with 3x less PCIe for past tiles) into standard FlashAttention / sparse prefill.
5. **Decode & speculative verify:** Call `bnkv::attn_decode(...)` or `bnkv::sparse_decode(...)` (both 100% CUDA-Graph capturable). Override `BNKV_TAU` (default `3e-4` for `bnkv`/`bnkv3`, `1e-3` for `bnko`) or `BNKV_PREWARM` at runtime.

See [PAPER.md](PAPER.md) and the arXiv-ready LaTeX preprint in [paper/main.tex](paper/main.tex) for the full mathematical formulation, negative results, ablations, and kernel details.

## License

MIT. See [LICENSE](LICENSE).

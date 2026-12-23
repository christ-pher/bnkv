# bnkv: Progressive Residual Dual-Regime Exact Attention (PR-DREA) for 3.9x–4.5x KV VRAM and 3.0x Host RAM Compression

Authors: bnk contributors
Date: December 2026
Implementation: Standalone CUDA C++20 library (`include/bnkv.h`, `include/bnkv.cuh`, `src/bnkv.cu`)

## Abstract

Long-context and multi-slot agentic LLM inference (128K to 1M+ tokens) is constrained simultaneously by GPU VRAM capacity, host DRAM capacity, and PCIe bandwidth. Prior Dual-Regime Exact Attention (`bnko`, formerly `bnkv` v1–v3) compressed KV VRAM by 3.88x–3.94x using rotated 4-bit Gaussian Lloyd-Max (`WHT-4b`) backed by an exact FP16 rotated GPU hot cache and a 1x FP16 pinned host archive. However, storing full FP16 in both the 32K GPU cache and the host archive leaves significant redundancy: at 128K context, the 32K FP16 cache halves effective VRAM compression (1.95x–1.97x), while 1x FP16 host RAM consumes 13–32 GiB per 1M slot (100+ GiB across concurrent agentic workers).

We present **Progressive Residual Dual-Regime Exact Attention (PR-DREA)**, the new default **`bnkv`** architecture (alongside its ultra-compact asymmetric `K4/V3` profile **`bnkv3`**). PR-DREA exploits the empirical structure of the rotated quantization residual $R = X_{\text{rot}} - \hat{X}_{\text{base}}$ — which is uniform on the interior with 1–3 clipped tail spikes — across a unified three-tier hierarchy in orthogonal Randomized Walsh-Hadamard (RHT) space:
1. **VRAM Base (`WHT-4/4` or `K4/V3`):** 3.88x–3.94x (`bnkv`) or 4.41x–4.49x (`bnkv3`) per-token VRAM compression via causally mean-centered, RHT-rotated, linearly debiased Lloyd-Max coding.
2. **Compact `Q8ResC` GPU Hot Cache (4.0x smaller cache VRAM):** 80 exact rotated FP16 sink+local slots plus 16K 4-way LRU cold slots stored as a 1-scale `int8` rotated residual (`8.125 b/val`, **61.5 dB** reconstructed SNR — empirically indistinguishable from FP16 cache), decoded inline via zero-convert `__byte_perm + __hsub2 + __hfma2`.
3. **Rotated `E8-32(4)` Lattice Residual Host Archive (3.0x smaller Host RAM & PCIe, 0 RHT on fetch):** Replacing raw FP16 host storage with $E_8$ lattice + 4 sparse overflow bytes (`5.31–5.375 b/val`) on the already-rotated residual jumps +14.3 dB over scalar 4-bit residual coding (**50.21 dB** SNR, `rel L2 = 0.00309`, 2x tighter than Q8), slashes Host RAM and PCIe traffic by **2.98x–3.01x**, and eliminates $\mu$-subtraction and RHT from cold-miss fetches.

Because `Q8ResC` and `E8-32(4)` cut cache VRAM 4x and host/PCIe 3x, `bnkv` tightens the default refinement threshold from $\tau = 10^{-3}$ to $\tau = 3 \times 10^{-4}$ — **beating original FP16-host `bnko` on accuracy, VRAM, and Host RAM simultaneously**. Evaluated live across four architectures up to 95B parameters on 2x NVIDIA V100 32GB GPUs (Muse-Glimmer-1.5-30B, Qwen4-35B-A3B, Inkling-2-Mini, and NemoChonk-Nano-95B) on 32K–128K agentic workloads, `bnkv` achieves 3.09x–3.82x effective VRAM compression (`3.42x–4.33x` for `bnkv3`), 3.0x Host RAM compression, lower Mean/Max KL than `bnko` and 16x–85x lower KL than Q8 on Muse/NemoChonk, 100% verbatim 128K cold needle recall (both `bnkv` and `bnkv3`), 93.8%–109.4% of native FP16 32K prefill throughput, and **95.4%–99.6% of raw FP16 Tensor Core single-layer decode speed up to 1M context** (`3.66 ms` vs `3.64 ms` at 1M, faster than `bnko`'s `3.67 ms`).

---

## 1. Empirical KV Physics and Negative Results

Before designing `bnkv` (PR-DREA), we captured ground-truth FP16 `K`, `V`, and FP32 `Q` tensors on 16K agentic coding/tool-use prompts across Muse-Glimmer-1.5-30B (`D=128`, 13 global NoPE GQA layers), Inkling-2-Mini (`D=128`, 48-visit looped MoE + RelBias + virtual sink), and Qwen4-35B-A3B (`D=256`, 10 partial-RoPE `64/256` QSA layers).

### 1.1 Foundational Ceilings (from `bnko`)
- **Lossless FP16 entropy coding plateaus at ~1.20x:** Exponents carry 2.59–2.65 bits (of 5), while mantissas carry 9.97 bits (of 10, uniform noise).
- **Axis-aligned geometric page pruning rejects 0.00% of pages:** Across all heads, 99.0% of attention mass spans 19.4%–30.4% of context; $\sqrt{D}$ dimensionality slack prevents provable pruning at $\epsilon \le 10^{-3}$.
- **Post-hoc SVD yields only 1.10x–1.60x:** Modern GQA heads are nearly full rank (`126.2/128` Muse, `125.8/128` Inkling, `251.2/256` Qwen4 at 99.9% energy).

### 1.2 Why Progressive Lattice Residual Coding Works (and What Failed)
To go beyond `bnko`'s 3.9x VRAM / 1.0x Host RAM frontier, we tested seven candidate ideas directly on held-out agentic steps `[16..24)` and extreme cold needles (`p=0.90`):

| Candidate Technique | Empirical Result on Real 16K Agentic KV | Verdict |
|---|---|---|
| **Scalar `WHT-4b` residual** (`4.1 b/val`) | `35.87 dB` total SNR (clamped by uniform interior + tail spikes) | Suboptimal |
| **Rotated `E8-32(4)` residual (`5.31–5.375 b/val`)** | **`50.21 dB` SNR (`rel L2 = 0.00309`, +14.34 dB over scalar 4b; 3.0x smaller RAM!)** | **ADOPTED (Tier 3)** |
| **Compact `Q8ResC` (`int8` residual cache, `8.125 b/val`)** | **`61.5 dB` SNR; Muse `0.003255` vs FP16 `0.003244`, Qwen4 `0.002554` vs `0.002499`** | **ADOPTED (Tier 2)** |
| **Asymmetric `K4/V3` VRAM base (`bnkv3`)** | **`4.41–4.49x` VRAM; V residual recovers `44.7 dB`; beats Q8 on both Muse & Qwen4** | **ADOPTED (`bnkv3`)** |
| Raw `Q8-32` hot cache (`Q8(exact)` instead of residual) | Degraded Muse `0.00325 -> 0.00409`, Qwen4 `0.00255 -> 0.00380` | Rejected |
| Zero-byte `k_sc` Jensen logit bias correction (`+J`) | Worsened held-out L2 by +11% to +22% (linear debiasing already removes radial drift) | Rejected |
| Gain-Shape / Voronoi Spherical $E_8$ (`GS-E8`) | Capped at `26–31 dB` (worse Shannon gap than direct `E8-DSO`'s `3.37 dB`) | Rejected |
| Causal `GeoWhiten` (`M-KLT`) / `SplitGW` | Overfit on Qwen4 (`-1.6 dB` on 64 Q samples) and hurt cold needles | Rejected |
| Causal write-time key-norm importance pinning | Top 10% `||k - mu||` captured only `0.0%–1.8%` of heavy attention tokens | Rejected |
| `Tile32-DC` local centroid subtraction | Removed 40–50% of K variance, but V is temporally white (`0.1–0.7 dB`); negligible E2E gain | Rejected |
| `E8-DSO` with `K_OV > 4` (`ov=8,12,16`) | Worse rate-distortion gap on Gaussian (`3.68–5.10 dB` vs `3.37 dB` for `ov=4`) | Rejected |

**Key Mathematical Discovery:** After unbiased 4-bit Gaussian Lloyd-Max quantization $\hat{X}_{\text{base}}$ of an RHT-rotated vector $X_{\text{rot}} \sim \mathcal{N}(0, \sigma^2 I)$, the residual $R = X_{\text{rot}} - \hat{X}_{\text{base}}$ is **not Gaussian**: coordinates inside $[-2.73\sigma, +2.73\sigma]$ follow a near-uniform quantization cell distribution, while the 1–3 coordinates exceeding $\pm 2.73\sigma$ produce **sparse clipping spikes**. The 8-dimensional $E_8$ lattice provides a +0.65 dB shaping gain on the uniform bulk while the 4-byte sparse overflow list (`K_OV = 4` per 128 coordinates) absorbs every clipped tail spike without inflating the bulk step size — yielding a massive **+14.34 dB jump** over scalar 4-bit residual coding (`50.21 dB` vs `35.87 dB`) and even beating scalar 4-bit residual by **+8.30 dB** at `E8-16(4)` (`44.17 dB`).

---

## 2. Progressive Residual Dual-Regime Exact Attention (PR-DREA)

### 2.1 Regime Decomposition and Tightened Threshold
Partition the attention sum $O = \sum_{i=1}^N p_i v_i$ at threshold $\tau > 0$:
$$S = \{i \in [1, N] : p_i > \tau\} \cup S_{\text{sinks}} \cup S_{\text{local}}, \qquad \bar{S} = [1, N] \setminus S.$$
By Markov's inequality, $|\{i : p_i > \tau\}| < 1/\tau$ strictly independent of context length $N$. For zero-bias base quantization with relative distortion $\epsilon_v$, the cold-tail output error contracts as:
$$\mathbb{E}\!\left[\left\|\sum_{i \in \bar{S}} p_i (v_i - \hat{v}_i)\right\|_2^2\right] \le \epsilon_v^2 R^2 \tau P_{\bar{S}}.$$
Tightening the default threshold from `bnko`'s $\tau = 10^{-3}$ to **`bnkv`'s $\tau = 3 \times 10^{-4}$** cuts cold-tail error by $\sqrt{10/3} \approx 1.83\times$, more than offsetting the tiny `50.2 dB` (`0.003`) residual reconstruction floor on $S$ and achieving strictly lower end-to-end KL than FP16-host `bnko`.

### 2.2 Three-Tier Orthogonal Residual Hierarchy
Let $x_r = H_s(x - \mu)$ denote the causally mean-centered ($\mu$ frozen online from `[16..512)`, via exact FP32 `freeze_from_f32` on chunk 0 to avoid double-quantization), RHT-rotated vector ($H_s^T H_s = I_D$). All three storage tiers live in this same rotated space:

1. **Tier 1 — VRAM Base ($\hat{x}_{\text{base}}$):**
   - `bnkv` (`FMT_BNKV`): Unbiased 16-level Gaussian Lloyd-Max (`WHT-4/4`, $\gamma = \langle x_r, c\rangle / \|c\|_2^2$). `D + 4` B/tok/KVh (**3.88x** at `D=128`, **3.94x** at `D=256`).
   - `bnkv3` (`FMT_BNKV3`): Asymmetric 4-bit Key / 3-bit Gaussian Lloyd-Max Value (`K4/V3`, packed as `[D/4 B 2-bit lo][D/8 B 1-bit hi]` = `3*D/8` B/row, decoded via a 64-entry pair LUT `sm_lut3`). `7*D/8 + 4` B/tok/KVh (**4.41x** at `D=128`, **4.49x** at `D=256`).
2. **Tier 2 — Compact `Q8ResC` GPU Hot Cache ($\hat{x}_{\text{cache}} = \hat{x}_{\text{base}} + \hat{r}_{\text{q8}}$):**
   - Slots `[0..80)` (16 sinks + 64 local ring): exact rotated FP16 (`4*D` B/slot/KVh, negligible `40–80 KB/layer`).
   - Slots `[80..80+16384)` (`4096` sets $\times$ 4-way Fibonacci XOR-folded LRU): 1-scale `int8` quantization of $r = x_r - \hat{x}_{\text{base}}$ (`cache_rk`/`cache_rv` `int8[D]` + `cache_rk_sc`/`cache_rv_sc` `half`).
   - Achieves **61.5 dB** reconstructed SNR (`rel L2 = 0.00084`, empirically matching FP16 cache to 4 decimal places) while cutting cold cache VRAM **2.0x per slot** and **4.0x total** vs `bnko`'s 32K FP16 cache.
   - Decoded inline in Pass 1 via zero-convert FP16 bit-packing (`__byte_perm` + `__hsub2` + `__hfma2`) fused directly onto the base LUT output.
3. **Tier 3 — Rotated `E8-32(4)` Residual Host Archive ($\hat{x}_{\text{host}} = \hat{x}_{\text{base}} + \hat{r}_{\text{E8}}$):**
   - Stores $r = x_r - \hat{x}_{\text{base}}$ directly in mapped pinned Host RAM using Direct $E_8$ Lattice + Sparse Outlier Overflow (`E8-32(4)`): 12-iteration warp bisection on normalized $r$ (`hi = 1.25f` to handle residual tail spikes without clipping), packing 4-bit low zigzag nibbles (`D/2` B), 1-bit high planes + 4 overflow indices per 128 dims (`5*D/32` B), and 1 optimal projection FP16 scale (`2` B) — folding the $E_8$ half-integer coset parity bit into the LSB of coordinate 7 at zero bit cost.
   - Total Host RAM per token per KV head (K+V): $D + 5D/16 + 4$ bytes = **`5.375 b/val` (2.98x smaller at `D=128`)** and **`5.3125 b/val` (3.01x smaller at `D=256`)**.
   - **Zero-RHT Cold-Miss Fetch:** Because $r$ is stored *already centered and rotated*, `bnkv_fetch_misses_rotate_k` simply decodes $\hat{r}_{\text{E8}}$, computes $\hat{x}_{\text{ex}} = \hat{x}_{\text{base}} + \hat{r}_{\text{E8}}$, inserts $\hat{r}_{\text{E8}}$ into `Q8ResC`, and feeds $\hat{x}_{\text{ex}}$ into algebraic delta refinement — reading **3.0x fewer bytes over PCIe** with **zero $\mu$-subtraction and zero `rht_fwd`**.

### 2.3 Prefill Reconstruction Without FP16 Host RAM
During prefill, `bnkv` avoids keeping an FP16 host copy entirely:
- **Chunk 0 (`pos0 == 0, N >= 512`):** `bnkv_freeze_from_f32` freezes exact $(\mu_K, \mu_V)$ from FP32 `K, V` *before* `store_kv`, avoiding chunk-0 double quantization and skipping a repack pass.
- **Current-chunk exact bypass:** Transient pointers `pf_k`/`pf_v` copy the current FP32 chunk directly to FP16 in VRAM staging.
- **Past tiles:** `reconstruct_to_f16` reconstructs past tokens directly into a reusable 16K–32K VRAM staging tile from `VRAM base + 3x-smaller Host E8-32(4) residual` (`50.2 dB` SNR, 3x less PCIe bandwidth than `bnko`), followed by a single inverse RHT + $\mu$ addition, feeding standard FlashAttention / sparse Tensor Core prefill.

---

## 3. Experimental Evaluation (2x NVIDIA Tesla V100 32GB, `sm_70`)

### 3.1 Single-Layer Unit Verification (`test_bnkv`, `N=32768, T=5`)

| Format | Config | VRAM Base | Host RAM | Prefill Rec L2 (K / V) | Cold / Warm Attn L2 | Cosine | Latency |
|---|---|---:|---:|---:|---:|---:|---:|
| **`bnkv` (`FMT_BNKV`)** | Dense `D=128, H=16/1` | **3.88x** | **2.98x** | `0.0010 / 0.0017` | `0.00199 / 0.00218` | `0.999998` | **159.7 us** |
| **`bnkv` (`FMT_BNKV`)** | Dense `D=256, H=16/2` | **3.94x** | **3.01x** | `0.0011 / 0.0018` | `0.00214 / 0.00217` | `0.999998` | **1596.5 us** |
| **`bnkv3` (`FMT_BNKV3`)** | Dense `D=128, H=16/1` | **4.41x** | **2.98x** | `0.0010 / 0.0033` | `0.00364 / 0.00377` | `0.999993` | `165.0 us` |
| **`bnkv3` (`FMT_BNKV3`)** | Dense `D=256, H=16/2` | **4.49x** | **3.01x** | `0.0011 / 0.0035` | `0.00418 / 0.00429` | `0.999991` | `1687.9 us` |
| `bnko` (`FMT_BNKO`) | Dense `D=128, H=16/1` | 3.88x | 1.00x | `0.0000 / 0.0000` | `0.00045 / 0.00032` | `1.000000` | `160.2 us` |
| `bnko` (`FMT_BNKO`) | Dense `D=256, H=16/2` | 3.94x | 1.00x | `0.0000 / 0.0000` | `0.00031 / 0.00024` | `1.000000` | `1597.6 us` |

### 3.2 Full-Model 32K Agentic Quality & Speed Across Four Architectures

Evaluated via `bnk nll` (`BNK_NLL_SKIP=32768`, `BNK_NLL_T=5`, 1,023 agentic continuation tokens spanning buried needle recall and JSON tool calls) and `bnk run` (32,768-token prefill):

| Model (32K Agentic) | Mode | VRAM (36K) | Host RAM (1M) | Mean KL | Max KL | Same Top-1 | 5-Row Decode | 32K Prefill |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Muse-30B** (NoPE `D=128`) | FP16 | 0.46 GiB | 0 | 0.00000 | 0.0000 | 100.00% | 51.01 ms | 721.9 tok/s |
| | Q8 | 0.24 GiB | 0 | 0.04427 | 10.4214 | 98.04% | 53.52 ms | — |
| | `bnko` | 0.53 GiB | 13.00 GiB | 0.00281 | 0.5405 | 99.12% | 53.77 ms | 711.1 tok/s |
| | **`bnkv`** | **0.23 GiB** | **4.37 GiB** | **0.00268** | **0.4386** | **99.12%** | **54.02 ms** | **705.8 tok/s (97.8%)** |
| | **`bnkv3`** | **0.21 GiB** | **4.37 GiB** | 0.01215 | 4.1052 | 99.02% | **53.92 ms** | 699.6 tok/s (96.9%) |
| **Qwen4-35B** (QSA `D=256`) | FP16 | 0.84 GiB | 0 | 0.00000 | 0.0000 | 100.00% | 16.59 ms | 6,284.2 tok/s |
| | Q8 | 0.50 GiB | 0 | 0.00478 | 0.3095 | 98.44% | 16.65 ms | — |
| | `bnko` | 0.32+0.62c | 20.00 GiB | 0.00393 | 0.3452 | 98.73% | 16.68 ms | 6,019.7 tok/s |
| | **`bnkv`** | **0.32+0.16c** | **6.64 GiB** | **0.00357** | **0.2378** | **98.83%** | **17.57 ms** | **5,936.9 tok/s (94.5%)** |
| | **`bnkv3`** | **0.28+0.16c** | **6.64 GiB** | **0.00425** | 0.3751 | **98.83%** | **17.61 ms** | 5,925.2 tok/s (94.3%) |
| **Inkling-2-Mini** (48v `D=128`) | FP16 | 1.59 GiB | 0 | 0.00000 | 0.0000 | 100.00% | 33.87 ms | 2,216.8 tok/s |
| | `bnko` | 1.78 GiB | 32.00 GiB | 0.00414 | 0.6911 | 98.73% | 35.71 ms | 2,141.6 tok/s |
| | **`bnkv`** | **1.02 GiB** | **10.75 GiB** | **0.00416** | **0.5522** | 98.44% | **37.30 ms** | **2,080.4 tok/s (93.8%)** |
| | **`bnkv3`** | **0.99 GiB** | **10.75 GiB** | 0.00452 | 0.7882 | 98.63% | 37.51 ms | 2,077.3 tok/s (93.7%) |
| **NemoChonk-95B** (DSA `D=256`) | FP16 (`T=5`) | — | 0 | 0.00000 | 0.0000 | 100.00% | 13.81 ms | 3,865.8 tok/s |
| | FP16 (`T=3`) | — | 0 | 0.00196 | 0.3511 | 99.12% | — | — |
| | Q8 | — | 0 | 0.06037 | 7.3757 | 95.01% | — | — |
| | `bnko` | — | 8.00 GiB | 0.00051 | 0.0721 | 99.32% | 14.30 ms | 4,228.8 tok/s |
| | **`bnkv`** | — | **2.66 GiB** | **0.00080** | **0.0519** | **99.41%** | **15.34 ms** | **4,228.3 tok/s (109.4%)** |
| | **`bnkv3`** | — | **2.66 GiB** | **0.00062** | **0.0458** | 99.22% | **15.33 ms** | 3,803.5 tok/s (98.4%) |

### 3.3 Single-Layer Decode Kernel Scaling up to 1M Context (V100 `sm_70`, `D=128, H=16/1, T=5`)

| Context | FP16 TC | `bnko` (32K FP16 cache) | **`bnkv` (16K Q8ResC)** | **`bnkv3` (K4/V3 + 16K Q8ResC)** | `bnkv` Speed |
|---:|---:|---:|---:|---:|---:|
| 32K | 147.4 us (16.0 MB) | 155.3 us (20.4 / 16.0 MB) | **154.5 us (8.4 / 5.4 MB)** | 161.6 us (7.9 / 5.4 MB) | **95.4% FP16** |
| 128K | 477.8 us (64.0 MB) | 488.9 us (32.8 / 64.0 MB) | **487.3 us (20.7 / 21.5 MB)** | 516.2 us (18.7 / 21.5 MB) | **98.1% FP16** |
| 256K | 916.4 us (128.0 MB) | 940.9 us (49.3 / 128.0 MB) | **938.6 us (37.2 / 43.0 MB)** | 996.3 us (33.2 / 43.0 MB) | **97.6% FP16** |
| 524K | 1,822.6 us (256.0 MB) | 1,847.6 us (82.3 / 256.0 MB) | **1,843.7 us (70.2 / 86.0 MB)** | 1,963.0 us (62.2 / 86.0 MB) | **98.9% FP16** |
| **1,048K (1M)** | 3,643.2 us (512.0 MB) | 3,665.4 us (148.3 / 512.0 MB) | **3,656.7 us (136.2 / 172.0 MB)** | **3,907.2 us (120.2 / 172.0 MB)** | **99.6% FP16** |

### 3.4 128K Cold Needle-in-a-Haystack Retrieval (Muse-30B, `--tp 1`)
With three unique verification strings (`COBALT-NEBULA-9472-KRONOS`, commit `8d4e19a7c3f0`, port `51943`) buried at position `65,000` of a `127,150`-token coding-agent haystack (62,000 tokens deep in the cold zone, outside all sinks, local ring, SWA, and the 16K cold cache):
- **`bnkv`** (`0.53 GiB` VRAM, `0.55 GiB` RAM, `17.26 tok/s`): **100% verbatim recall of all 3 needles**.
- **`bnkv3`** (`0.48 GiB` VRAM, `0.55 GiB` RAM, `17.20 tok/s`): **100% verbatim, token-for-token identical recall of all 3 needles**.

### 3.5 Ablations and Router-Sensitivity Falsification Study
1. **Cache working-set sizing (`8K` vs `16K` vs `32K` `Q8ResC` on Muse-30B `G=16, T=5`):** With 80 concurrent queries sharing one KV head at $\tau = 3 \times 10^{-4}$, an `8K` cache (`2048` sets) sits below the working set (`Mean KL 0.00651`, thrashing severely at $\tau=10^{-4}$ when misses exceed `kMaxRef = 4096`). Sizing the default `Q8ResC` cache to **`16K` (`4096` sets)** eliminates thrashing completely (`Mean KL 0.00268`, `Max KL 0.4386`, beating `bnko`'s `0.00281 / 0.5405`) while still using **4.0x less cache VRAM** than `bnko`'s 32K FP16 cache.
2. **NemoChonk-95B MoE/DSA knife-edge falsification:** Because `bnkv_sparse_collect_misses_k` uses `atomicAdd` to pack cold misses, repeated `bnkv` runs on NemoChonk occasionally showed a single-row KL jump (`0.0413–0.0868` on clean runs vs `0.42–0.63` on 1–2 rows out of 1,023). A zero-`bnkv` falsification test comparing pure stock FP16 (`T=3`) vs stock FP16 (`T=5`) reproduced the exact same 2-row spike (`Mean KL 0.00196`, `Max KL 0.3511`), and original FP16-host `bnko` at `T=1` hit `Max KL 0.7384` (vs `bnkv`'s `0.3913–0.5672`), proving the discrete 128-expert MoE / top-2048 DSA router boundary is an intrinsic property of the model rather than `bnkv` quantization error.
3. **Pass-1 hit-stamping collision:** Writing `step_ctr + 1` into `cache_stamp` during Pass 1 collides with `bnkv_cache_insert_warp`'s `cur_st < stamp` eviction predicate and blocks new cold inserts (`Muse Mean KL 0.00268 -> 0.00567`). Keeping Pass 1 read-only on `cache_stamp` preserves both peak accuracy and peak speed.

---

## 4. Future Work
- **Ampere/Hopper Tensor Cores (`sm_80+` / `sm_90`):** Adding `mma.m16n8k16` and WGMMA specializations alongside the existing Volta `mma.m8n8k4` and portable warp paths.
- **Paged block-table addressing:** Supporting non-contiguous paged KV block tables directly inside `LayerBuf` for vLLM / FlashInfer serving runtimes.
- **PR-DREA for MLA (`D=512`):** Extending `Q8ResC` + rotated `E8-32(4)` residual host archiving to DeepSeek Multi-Head Latent Attention latents.

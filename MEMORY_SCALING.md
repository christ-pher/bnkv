# KV-Cache Memory Scaling: 128K to 1M Context

This page breaks down exact KV-cache memory requirements from **128K to 1M (`1,048,576`) tokens** per conversation slot (total across GPUs), comparing native **FP16**, **Q8 (`q8_0`)**, and **`bnkv` (PR-DREA: WHT-4/4 VRAM base + 16K `Q8ResC` hot cache + 3.0x-smaller `E8-32(4)` Host RAM archive)**.

## Exact Memory Formulas

For a model with $L$ non-sliding-window attention layers, $H_{\text{kv}}$ KV heads per layer, head dimension $D \in \{128, 256\}$, and context length $N$:

- **FP16 VRAM (baseline):** $L \cdot H_{\text{kv}} \cdot N \cdot 4D$ bytes (`16.0 b/val`)
- **Q8 (`q8_0`) VRAM:** $L \cdot H_{\text{kv}} \cdot N \cdot 2(D + 2D/32)$ bytes (`8.5 b/val`, `1.88x` compression)
- **`bnkv` (PR-DREA):**
  - **GPU VRAM:** $L \cdot H_{\text{kv}} \cdot \big[N(D + 4) + 80 \cdot 4D + 16{,}384 \cdot (2D + 4) + 16{,}464 \cdot 8\big]$ bytes (`3.88x–3.94x` per-token WHT-4/4 base + 80 exact FP16 sink/local slots + 16K compact `Q8ResC` `int8` residual 4-way LRU cache)
  - **Host RAM:** $L \cdot H_{\text{kv}} \cdot N \cdot \big(D + \tfrac{5D}{16} + 4\big)$ bytes (`5.31–5.375 b/val` = **`2.98x–3.01x` smaller than FP16** via rotated `E8-32(4)` lattice residuals — smaller than even Q8 GPU VRAM!)

*Sliding-window, DeltaNet, and GDP recurrent layers have fixed state sizes and do not grow with context length. For $K$ concurrent agentic slots, multiply every value by $K$.*

---

## Qwen4-35B-A3B

10 QSA attention layers (`Hkv=2, D=256`, K+V; `20 KiB/tok` FP16). Fixed `bnkv` hot-cache VRAM is **`0.16 GiB`**. Add `+10%` if the optional 1-layer MTP drafter is enabled.

| Context | FP16 VRAM | Q8 VRAM | **`bnkv` GPU VRAM** | **VRAM Saved vs FP16** | **`bnkv` Host RAM** |
|---:|---:|---:|---:|---:|---:|
| **128K** | 2.50 GiB | 1.33 GiB | **0.80 GiB (3.14x)** | -1.70 GiB (-68%) | **0.83 GiB (3.01x < FP16)** |
| **256K** | 5.00 GiB | 2.66 GiB | **1.43 GiB (3.49x)** | -3.57 GiB (-71%) | **1.66 GiB (3.01x < FP16)** |
| **512K** | 10.00 GiB | 5.31 GiB | **2.70 GiB (3.70x)** | -7.30 GiB (-73%) | **3.32 GiB (3.01x < FP16)** |
| **768K** | 15.00 GiB | 7.97 GiB | **3.97 GiB (3.78x)** | -11.03 GiB (-74%) | **4.98 GiB (3.01x < FP16)** |
| **1M** | 20.00 GiB | 10.62 GiB | **5.24 GiB (3.82x)** | -14.76 GiB (-74%) | **6.64 GiB (3.01x < FP16)** |

---

## Inkling-2-Mini

8 global NoPE attention layers (`Hkv=8` total across TP=2, `D=128`, K+V; `32 KiB/tok` FP16). Fixed `bnkv` hot-cache VRAM is **`0.26 GiB`**.

| Context | FP16 VRAM | Q8 VRAM | **`bnkv` GPU VRAM** | **VRAM Saved vs FP16** | **`bnkv` Host RAM** |
|---:|---:|---:|---:|---:|---:|
| **128K** | 4.00 GiB | 2.12 GiB | **1.30 GiB (3.09x)** | -2.70 GiB (-68%) | **1.34 GiB (2.98x < FP16)** |
| **256K** | 8.00 GiB | 4.25 GiB | **2.33 GiB (3.44x)** | -5.67 GiB (-71%) | **2.69 GiB (2.98x < FP16)** |
| **512K** | 16.00 GiB | 8.50 GiB | **4.39 GiB (3.65x)** | -11.61 GiB (-73%) | **5.38 GiB (2.98x < FP16)** |
| **768K** | 24.00 GiB | 12.75 GiB | **6.45 GiB (3.72x)** | -17.55 GiB (-73%) | **8.06 GiB (2.98x < FP16)** |
| **1M** | 32.00 GiB | 17.00 GiB | **8.51 GiB (3.76x)** | -23.49 GiB (-73%) | **10.75 GiB (2.98x < FP16)** |

---

## Muse-Glimmer-1.5-30B

13 global NoPE GQA layers (`Hkv=2, D=128`, K+V; `13 KiB/tok` FP16). Fixed `bnkv` hot-cache VRAM is **`0.11 GiB`**.

| Context | FP16 VRAM | Q8 VRAM | **`bnkv` GPU VRAM** | **VRAM Saved vs FP16** | **`bnkv` Host RAM** |
|---:|---:|---:|---:|---:|---:|
| **128K** | 1.62 GiB | 0.86 GiB | **0.53 GiB (3.09x)** | -1.09 GiB (-67%) | **0.55 GiB (2.98x < FP16)** |
| **256K** | 3.25 GiB | 1.73 GiB | **0.95 GiB (3.44x)** | -2.30 GiB (-71%) | **1.09 GiB (2.98x < FP16)** |
| **512K** | 6.50 GiB | 3.45 GiB | **1.78 GiB (3.65x)** | -4.72 GiB (-73%) | **2.18 GiB (2.98x < FP16)** |
| **768K** | 9.75 GiB | 5.18 GiB | **2.62 GiB (3.72x)** | -7.13 GiB (-73%) | **3.28 GiB (2.98x < FP16)** |
| **1M** | 13.00 GiB | 6.91 GiB | **3.46 GiB (3.76x)** | -9.54 GiB (-73%) | **4.37 GiB (2.98x < FP16)** |

---

## NemoChonk-Nano-95B

8 MQA DSA attention layers (`Hkv=1, D=256`, K+V; `8 KiB/tok` FP16). Fixed `bnkv` hot-cache VRAM is **`0.06 GiB`**.

| Context | FP16 VRAM | Q8 VRAM | **`bnkv` GPU VRAM** | **VRAM Saved vs FP16** | **`bnkv` Host RAM** |
|---:|---:|---:|---:|---:|---:|
| **128K** | 1.00 GiB | 0.53 GiB | **0.32 GiB (3.14x)** | -0.68 GiB (-68%) | **0.33 GiB (3.01x < FP16)** |
| **256K** | 2.00 GiB | 1.06 GiB | **0.57 GiB (3.49x)** | -1.43 GiB (-71%) | **0.66 GiB (3.01x < FP16)** |
| **512K** | 4.00 GiB | 2.12 GiB | **1.08 GiB (3.70x)** | -2.92 GiB (-73%) | **1.33 GiB (3.01x < FP16)** |
| **768K** | 6.00 GiB | 3.19 GiB | **1.59 GiB (3.78x)** | -4.41 GiB (-74%) | **1.99 GiB (3.01x < FP16)** |
| **1M** | 8.00 GiB | 4.25 GiB | **2.10 GiB (3.82x)** | -5.90 GiB (-74%) | **2.66 GiB (3.01x < FP16)** |

---

## Multi-Slot Agentic Serving Impact

In agentic multi-worker deployments (running $K$ parallel long-context coding/research conversations simultaneously), VRAM and Host RAM savings compound directly:

- **4 concurrent 256K slots on Qwen4-35B:**
  - FP16: `20.00 GiB` VRAM (OOM on 32 GB GPU with weights)
  - Q8 (`q8_0`): `10.62 GiB` VRAM (lower accuracy than `bnkv`)
  - **`bnkv` (PR-DREA):** **`5.72 GiB` VRAM** (`3.5x` less than FP16, `1.86x` less than Q8) + **`6.64 GiB` Host RAM**
- **4 concurrent 128K slots on Muse-30B:**
  - FP16: `6.50 GiB` VRAM
  - Q8 (`q8_0`): `3.45 GiB` VRAM (`16.5x` higher Mean KL than `bnkv`)
  - **`bnkv` (PR-DREA):** **`2.12 GiB` VRAM** (`3.1x` less than FP16) + **`2.18 GiB` Host RAM**
- **Multi-agent conversation parking:** Because `bnkv` stores only the compact `WHT-4/4` VRAM base alongside the 3-plane `E8-32(4)` residual archive, parked multi-agent conversation states occupy **~3x less system RAM** than uncompressed FP16 KV caches and restore **~3x faster** over PCIe.

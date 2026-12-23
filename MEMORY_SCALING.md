# KV-Cache Memory Scaling: 128K to 1M Context

This page breaks down exact KV-cache memory requirements from **128K to 1M (`1,048,576`) tokens** per conversation slot (total across GPUs), comparing native **FP16**, **Q8 (`q8_0`)**, **`bnko` (original FP16-host DREA)**, **`bnkv` (PR-DREA default: WHT-4/4 + 16K Q8ResC cache + 3x-smaller E8-32(4) Host Residual)**, and **`bnkv3` (PR-DREA Compact K4/V3 + 16K Q8ResC cache + 3x-smaller E8-32(4) Host Residual)**.

## Exact Memory Formulas

For a model with $L$ non-sliding-window attention layers, $H_{\text{kv}}$ KV heads per layer, head dimension $D \in \{128, 256\}$, and context length $N$:

- **FP16 VRAM (baseline):** $L \cdot H_{\text{kv}} \cdot N \cdot 4D$ bytes (`16.0 b/val`)
- **Q8 (`q8_0`) VRAM:** $L \cdot H_{\text{kv}} \cdot N \cdot 2(D + 2D/32)$ bytes (`8.5 b/val`)
- **`bnko` (original DREA):**
  - GPU VRAM: $L \cdot H_{\text{kv}} \cdot \big[N(D + 4) + 32{,}848 \cdot (4D + 8)\big]$ bytes (WHT-4/4 + 32K FP16 rotated cache)
  - Host RAM: $L \cdot H_{\text{kv}} \cdot N \cdot 4D$ bytes (`1.00x` FP16)
- **`bnkv` (PR-DREA default):**
  - GPU VRAM: $L \cdot H_{\text{kv}} \cdot \big[N(D + 4) + 80 \cdot 4D + 16{,}384 \cdot (2D + 4) + 16{,}464 \cdot 8\big]$ bytes (WHT-4/4 `3.88–3.94x` + 80 exact FP16 sink/local + **16K `Q8ResC` compact cache — 4.0x smaller than `bnko`'s 32K FP16 cache**)
  - Host RAM: $L \cdot H_{\text{kv}} \cdot N \cdot \big(D + \tfrac{5D}{16} + 4\big)$ bytes (`5.31–5.375 b/val` = **`2.98x–3.01x` LESS Host RAM & PCIe traffic than `bnko`**)
- **`bnkv3` (PR-DREA K4/V3):**
  - GPU VRAM: $L \cdot H_{\text{kv}} \cdot \big[N(\tfrac{7D}{8} + 4) + 80 \cdot 4D + 16{,}384 \cdot (2D + 4) + 16{,}464 \cdot 8\big]$ bytes (**`4.41–4.49x` per-token base** + 4.0x smaller `Q8ResC` cache)
  - Host RAM: identical **`2.98x–3.01x` smaller** rotated `E8-32(4)` residual archive

*Sliding-window, DeltaNet, and GDP recurrent layers have fixed state sizes and do not grow with context length. For $K$ concurrent agentic slots, multiply every value by $K$.*

---

## Qwen4-35B-A3B

10 QSA attention layers (`Hkv=2, D=256`, K+V; `20 KiB/tok` FP16). Fixed cache VRAM drops from **`0.62 GiB` (`bnko`) to `0.16 GiB` (`bnkv`/`bnkv3`)** — 4.0x smaller. Add `+10%` if the optional 1-layer MTP drafter is enabled.

| Context | FP16 VRAM | Q8 VRAM | `bnko` VRAM / RAM | **`bnkv` VRAM** | **`bnkv3` VRAM** | **`bnkv`/`bnkv3` Host RAM** |
|---:|---:|---:|---:|---:|---:|---:|
| **128K** | 2.50 GiB | 1.33 GiB | 1.27 (1.97x) / 2.50 GiB | **0.80 GiB (3.14x)** | **0.72 GiB (3.48x)** | **0.83 GiB (3.01x)** |
| **256K** | 5.00 GiB | 2.66 GiB | 1.90 (2.63x) / 5.00 GiB | **1.43 GiB (3.49x)** | **1.27 GiB (3.92x)** | **1.66 GiB (3.01x)** |
| **512K** | 10.00 GiB | 5.31 GiB | 3.17 (3.15x) / 10.00 GiB | **2.70 GiB (3.70x)** | **2.39 GiB (4.19x)** | **3.32 GiB (3.01x)** |
| **768K** | 15.00 GiB | 7.97 GiB | 4.44 (3.38x) / 15.00 GiB | **3.97 GiB (3.78x)** | **3.50 GiB (4.28x)** | **4.98 GiB (3.01x)** |
| **1M** | 20.00 GiB | 10.62 GiB | 5.71 (3.50x) / 20.00 GiB | **5.24 GiB (3.82x)** | **4.61 GiB (4.33x)** | **6.64 GiB (3.01x)** |

---

## Inkling-2-Mini

8 global NoPE attention layers (`Hkv=8` total across TP=2, `D=128`, K+V; `32 KiB/tok` FP16). Fixed cache VRAM drops from **`1.01 GiB` (`bnko`) to `0.26 GiB` (`bnkv`/`bnkv3`)** — 3.9x smaller.

| Context | FP16 VRAM | Q8 VRAM | `bnko` VRAM / RAM | **`bnkv` VRAM** | **`bnkv3` VRAM** | **`bnkv`/`bnkv3` Host RAM** |
|---:|---:|---:|---:|---:|---:|---:|
| **128K** | 4.00 GiB | 2.12 GiB | 2.05 (1.95x) / 4.00 GiB | **1.30 GiB (3.09x)** | **1.17 GiB (3.42x)** | **1.34 GiB (2.98x)** |
| **256K** | 8.00 GiB | 4.25 GiB | 3.08 (2.60x) / 8.00 GiB | **2.33 GiB (3.44x)** | **2.08 GiB (3.85x)** | **2.69 GiB (2.98x)** |
| **512K** | 16.00 GiB | 8.50 GiB | 5.14 (3.11x) / 16.00 GiB | **4.39 GiB (3.65x)** | **3.89 GiB (4.11x)** | **5.38 GiB (2.98x)** |
| **768K** | 24.00 GiB | 12.75 GiB | 7.21 (3.33x) / 24.00 GiB | **6.45 GiB (3.72x)** | **5.70 GiB (4.21x)** | **8.06 GiB (2.98x)** |
| **1M** | 32.00 GiB | 17.00 GiB | 9.27 (3.45x) / 32.00 GiB | **8.51 GiB (3.76x)** | **7.51 GiB (4.26x)** | **10.75 GiB (2.98x)** |

---

## Muse-Glimmer-1.5-30B

13 global NoPE GQA layers (`Hkv=2, D=128`, K+V; `13 KiB/tok` FP16). Fixed cache VRAM drops from **`0.41 GiB` (`bnko`) to `0.11 GiB` (`bnkv`/`bnkv3`)** — 3.9x smaller.

| Context | FP16 VRAM | Q8 VRAM | `bnko` VRAM / RAM | **`bnkv` VRAM** | **`bnkv3` VRAM** | **`bnkv`/`bnkv3` Host RAM** |
|---:|---:|---:|---:|---:|---:|---:|
| **128K** | 1.62 GiB | 0.86 GiB | 0.83 (1.95x) / 1.62 GiB | **0.53 GiB (3.09x)** | **0.48 GiB (3.42x)** | **0.55 GiB (2.98x)** |
| **256K** | 3.25 GiB | 1.73 GiB | 1.25 (2.60x) / 3.25 GiB | **0.95 GiB (3.44x)** | **0.84 GiB (3.85x)** | **1.09 GiB (2.98x)** |
| **512K** | 6.50 GiB | 3.45 GiB | 2.09 (3.11x) / 6.50 GiB | **1.78 GiB (3.65x)** | **1.58 GiB (4.11x)** | **2.18 GiB (2.98x)** |
| **768K** | 9.75 GiB | 5.18 GiB | 2.93 (3.33x) / 9.75 GiB | **2.62 GiB (3.72x)** | **2.32 GiB (4.21x)** | **3.28 GiB (2.98x)** |
| **1M** | 13.00 GiB | 6.91 GiB | 3.77 (3.45x) / 13.00 GiB | **3.46 GiB (3.76x)** | **3.05 GiB (4.26x)** | **4.37 GiB (2.98x)** |

---

## NemoChonk-Nano-95B

8 MQA DSA attention layers (`Hkv=1, D=256`, K+V; `8 KiB/tok` FP16). Fixed cache VRAM drops from **`0.25 GiB` (`bnko`) to `0.06 GiB` (`bnkv`/`bnkv3`)** — 4.0x smaller.

| Context | FP16 VRAM | Q8 VRAM | `bnko` VRAM / RAM | **`bnkv` VRAM** | **`bnkv3` VRAM** | **`bnkv`/`bnkv3` Host RAM** |
|---:|---:|---:|---:|---:|---:|---:|
| **128K** | 1.00 GiB | 0.53 GiB | 0.51 (1.97x) / 1.00 GiB | **0.32 GiB (3.14x)** | **0.29 GiB (3.48x)** | **0.33 GiB (3.01x)** |
| **256K** | 2.00 GiB | 1.06 GiB | 0.76 (2.63x) / 2.00 GiB | **0.57 GiB (3.49x)** | **0.51 GiB (3.92x)** | **0.66 GiB (3.01x)** |
| **512K** | 4.00 GiB | 2.12 GiB | 1.27 (3.15x) / 4.00 GiB | **1.08 GiB (3.70x)** | **0.96 GiB (4.19x)** | **1.33 GiB (3.01x)** |
| **768K** | 6.00 GiB | 3.19 GiB | 1.78 (3.38x) / 6.00 GiB | **1.59 GiB (3.78x)** | **1.40 GiB (4.28x)** | **1.99 GiB (3.01x)** |
| **1M** | 8.00 GiB | 4.25 GiB | 2.28 (3.50x) / 8.00 GiB | **2.10 GiB (3.82x)** | **1.85 GiB (4.33x)** | **2.66 GiB (3.01x)** |

---

## Multi-Slot Agentic Serving Impact

In agentic multi-worker deployments (running $K$ parallel long-context coding/research conversations simultaneously), total VRAM + Host RAM savings compound directly:

- **4 concurrent 256K slots on Qwen4-35B:**
  - FP16: `20.0 GiB` VRAM (OOM on 32 GB GPU with weights)
  - `bnko` (original): `7.60 GiB` VRAM + `20.0 GiB` Host RAM
  - **`bnkv` (PR-DREA):** **`5.72 GiB` VRAM** (`-1.88 GiB` saved) + **`6.64 GiB` Host RAM** (`-13.36 GiB` saved)
  - **`bnkv3` (K4/V3):** **`5.08 GiB` VRAM** (`-2.52 GiB` saved) + **`6.64 GiB` Host RAM** (`-13.36 GiB` saved)
- **4 concurrent 128K slots on Muse-30B:**
  - `bnko` (original): `3.32 GiB` VRAM + `6.50 GiB` Host RAM
  - **`bnkv` (PR-DREA):** **`2.12 GiB` VRAM** (`-1.20 GiB` saved) + **`2.18 GiB` Host RAM** (`-4.32 GiB` saved)
  - **`bnkv3` (K4/V3):** **`1.92 GiB` VRAM** (`-1.40 GiB` saved) + **`2.18 GiB` Host RAM** (`-4.32 GiB` saved)
- **Conversation parking (`park.cpp` / `chonk_engine.cpp`):** Because `bnkv` / `bnkv3` pack only the 3-plane `E8-32(4)` residual archive alongside compact VRAM base bytes, parked multi-agent conversation states are **~3x smaller in system RAM** and restore **~3x faster**.

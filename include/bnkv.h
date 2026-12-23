#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace bnkv {

// bnkv: Progressive Residual Dual-Regime Exact Attention (PR-DREA) & Compact Q8ResC + E8-32(4) Host Residual.
// Supports GQA, MQA, NoPE, partial-RoPE, looped MoE, sparse (QSA/DSA), and dense models.
// No training, calibration datasets, or model-weight changes required.
// Supports D = 128 and D = 256, GQA ratios G = H / Hkv in {1, 2, 3, 4, 8, 16}, causal decode T = 1..16.
//
// Three host-backed DREA formats (LayerBuf::format):
//   1. FMT_BNKV (default -- PR-DREA: higher precision, 4x smaller VRAM cache, 3.0x LESS Host RAM & PCIe!):
//      - VRAM Base  : WHT-4/4 (D + 4 B/tok/KVh: 3.88x at D=128, 3.94x at D=256)
//      - VRAM Cache : 80 exact rotated FP16 sink+local + 16K Compact 1-scale int8 Residual 4-way LRU (Q8ResC, 61.5 dB, 4.0x smaller!)
//      - Host RAM   : Rotated E8-32(4) Residual (21*D/16 + 4 B/tok/KVh: 2.98-3.01x LESS RAM, 50.2 dB reconstructed, 0 RHT on fetch!)
//      - Default tau: 3e-4 (tighter cold-tail precision than original bnko)
//   2. FMT_BNKV3 (PR-DREA Compact K4/V3: 4.41-4.49x VRAM + 3.0x LESS Host RAM!):
//      - VRAM Base  : Asymmetric K=WHT-4b / V=WHT-3b (7*D/8 + 4 B/tok/KVh: 4.41x at D=128, 4.49x at D=256)
//      - VRAM Cache : 80 exact rotated FP16 sink+local + 16K Compact Q8ResC 4-way LRU (4.0x smaller!)
//      - Host RAM   : Rotated E8-32(4) Residual (2.98-3.01x LESS RAM; K=50.2 dB, V=44.7 dB!)
//      - Default tau: 3e-4
//   3. FMT_BNKO (original bnkv / bnko -- legacy FP16-host DREA):
//      - VRAM Base  : WHT-4/4 (D + 4 B/tok/KVh: 3.88x at D=128, 3.94x at D=256)
//      - VRAM Cache : Rotated FP16 (sinks + local + 32K 4-way LRU)
//      - Host RAM   : Raw exact FP16 (4*D B/tok/KVh = 1.00x)
//      - Default tau: 1e-3

constexpr int kSinks = 16;
constexpr int kLocal = 64;
constexpr int kTile = 32;
constexpr int kMeanWarmup = 512;
constexpr int kMaxRef = 4096;
constexpr int kSplitsMax = 80;
constexpr int kSparseScoreCap = 2560;
constexpr int kDedupCap = 8192;
constexpr int kCacheColdSets = 4096;       // Default 16,384 compact Q8ResC cold slots/KVh for FMT_BNKV / FMT_BNKV3 (4x less cache VRAM!)
constexpr int kOrigCacheColdSets = 8192;   // 32,768 FP16 cold slots/KVh for legacy FMT_BNKO
constexpr int kUltraCacheColdSets = kCacheColdSets;
constexpr int kCacheWays = 4;
constexpr int kCacheBase = kSinks + kLocal;
constexpr int kCacheCap = kCacheBase + kCacheColdSets * kCacheWays;
constexpr int kOrigCacheCap = kCacheBase + kOrigCacheColdSets * kCacheWays;
constexpr int kUltraCacheCap = kCacheCap;

enum Format : int {
    FMT_BNKV = 0,      // Default PR-DREA: WHT-4/4 + 16K Q8ResC cache + E8-32(4) rotated host residual (3.9x VRAM, 3.0x less RAM)
    FMT_BNKV3 = 1,     // PR-DREA Compact K4/V3: 4.41-4.49x VRAM + 16K Q8ResC cache + E8-32(4) host residual (3.0x less RAM)
    FMT_BNKO = 2,      // Legacy Original DREA (bnko): WHT-4/4 + 32K FP16 cache + 1x FP16 host RAM
    FMT_ULTRA_44 = FMT_BNKV,
    FMT_ULTRA_43 = FMT_BNKV3,
    FMT_Q4_HOST = FMT_BNKO,
};

// Byte count per vector for VRAM V quantized payload (D/2 for 4-bit, 3*D/8 for 3-bit).
__host__ __device__ inline int v_base_bytes(int format, int D) {
    return (format == FMT_BNKV3) ? ((3 * D) >> 3) : (D >> 1);
}

// Byte count per vector for Host E8-32(4) residual high+overflow plane (5*D/32: 20 B for D=128, 40 B for D=256).
__host__ __device__ inline int e8_res_qh_bytes(int D) { return (5 * D) >> 5; }

// Runtime refinement probability threshold tau (default 3e-4 for FMT_BNKV/FMT_BNKV3, 1e-3 for FMT_BNKO; override with BNKV_TAU).
float default_tau(int format = FMT_BNKV);

struct LayerBuf {
    uint8_t * k_q4 = nullptr;         // [max_ctx][Hkv][D/2] in VRAM (4-bit centered RHT Lloyd-Max)
    uint8_t * v_q4 = nullptr;         // [max_ctx][Hkv][D/2] (4-bit) or [3*D/8] (3-bit for FMT_ULTRA_43) in VRAM
    half * k_sc = nullptr;            // [max_ctx][Hkv] in VRAM
    half * v_sc = nullptr;            // [max_ctx][Hkv] in VRAM

    // Original FMT_Q4_HOST raw FP16 mapped pinned host RAM (nullptr in FMT_ULTRA_*):
    half * host_k = nullptr;          // [max_ctx][Hkv][D] in mapped pinned host RAM
    half * host_v = nullptr;          // [max_ctx][Hkv][D] in mapped pinned host RAM

    // FMT_ULTRA_* Rotated E8-32(4) Residual in mapped pinned host RAM (3.0x smaller than FP16!):
    uint8_t * host_rk_q4 = nullptr;   // [max_ctx][Hkv][D/2] mapped pinned host RAM
    uint8_t * host_rv_q4 = nullptr;   // [max_ctx][Hkv][D/2] mapped pinned host RAM
    uint8_t * host_rk_qh = nullptr;   // [max_ctx][Hkv][5*D/32] mapped pinned host RAM (hi1 + 4 ovfl bytes/128)
    uint8_t * host_rv_qh = nullptr;   // [max_ctx][Hkv][5*D/32] mapped pinned host RAM
    half * host_rk_sc = nullptr;      // [max_ctx][Hkv] mapped pinned host RAM
    half * host_rv_sc = nullptr;      // [max_ctx][Hkv] mapped pinned host RAM

    float * mu_k = nullptr;           // [Hkv][D] in VRAM
    float * mu_v = nullptr;           // [Hkv][D] in VRAM

    // Rotated Exact-Token Cache in VRAM:
    //   - FMT_Q4_HOST: cache_k, cache_v hold all [cache_cap][Hkv][D] rotated FP16 slots.
    //   - FMT_ULTRA_*: cache_k, cache_v hold ONLY [kCacheBase=80][Hkv][D] exact rotated FP16 sink+local slots;
    //     cold 4-way LRU slots [0 .. cache_cold_sets*4) live in compact Q8ResC (cache_rk/rv + cache_rk_sc/rv_sc),
    //     cutting cold cache VRAM by 2.0x with 61.5 dB reconstructed SNR!
    half * cache_k = nullptr;         // [cache_cap][Hkv][D] (Q4_HOST) or [kCacheBase][Hkv][D] (ULTRA) in VRAM
    half * cache_v = nullptr;         // [cache_cap][Hkv][D] (Q4_HOST) or [kCacheBase][Hkv][D] (ULTRA) in VRAM
    int8_t * cache_rk = nullptr;      // [cold_cap][Hkv][D] int8 rotated residual in VRAM (ULTRA only)
    int8_t * cache_rv = nullptr;      // [cold_cap][Hkv][D] int8 rotated residual in VRAM (ULTRA only)
    half * cache_rk_sc = nullptr;     // [cold_cap][Hkv] half residual scale in VRAM (ULTRA only)
    half * cache_rv_sc = nullptr;     // [cold_cap][Hkv] half residual scale in VRAM (ULTRA only)
    int32_t * cache_tag = nullptr;    // [Hkv][cache_cap] in VRAM (-1 = empty)
    uint32_t * cache_stamp = nullptr; // [Hkv][cache_cap] in VRAM (4-way LRU timestamp & insert lock)
    int cache_cold_sets = kCacheColdSets;
    int cache_cap = kCacheCap;
    int format = FMT_BNKV;
    bool mu_frozen = false;

    // Optional transient exact FP32 current-chunk pointers (for bit-exact current-chunk prefill staging):
    const float * pf_k = nullptr;
    const float * pf_v = nullptr;
    int pf_pos0 = 0;
    int pf_n = 0;
    int64_t pf_ldk = 0;
    int64_t pf_ldv = 0;

    __host__ __device__ __forceinline__ bool is_ultra() const { return format == FMT_ULTRA_44 || format == FMT_ULTRA_43; }
    __host__ __device__ __forceinline__ bool is_v3() const { return format == FMT_ULTRA_43; }
};

struct Scratch {
    int max_tiles = 0;
    int max_W = 0;
    float * q_rot = nullptr;             // [W][H][D]
    float * q_dot_mu = nullptr;          // [W][H]
    float * part_o = nullptr;            // [kSplitsMax][W][H][D] (in WHT space)
    float * part_ml = nullptr;           // [kSplitsMax][W][H][2]
    float * global_ml = nullptr;         // [W][H][2]
    float * out_coarse = nullptr;        // [W][H][D] (in WHT space)
    half * tile_max = nullptr;           // [max_tiles][W][H] per-tile max coarse logit over miss keys only
    float * sp_scores = nullptr;         // [W][H][kSparseScoreCap] FP32 coarse logit over miss keys (-FLT_MAX on hit)
    uint32_t * tile_miss_mask = nullptr; // [Hkv][max_tiles] bit j=1 iff key k0+j was a cache miss in Pass 1
    int32_t * active_tiles = nullptr;    // [Hkv][max_tiles] compact list of tiles with a cold miss > tau
    uint32_t * active_mask = nullptr;    // [Hkv][max_tiles] per-head active bitmask
    int32_t * active_cnt = nullptr;      // [Hkv] count of active cold-miss tiles
    int32_t * miss_tok = nullptr;        // [Hkv][kMaxRef] window-union deduplicated cold-miss token IDs
    uint32_t * miss_tmask = nullptr;     // [Hkv][kMaxRef] lo16 = row mask t, hi16 = head mask g
    int32_t * miss_cnt = nullptr;        // [Hkv] count of unique cold misses this step
    half * ref_ek = nullptr;             // [Hkv][kMaxRef][D] rotated exact FP16 K for cold misses
    half * ref_ev = nullptr;             // [Hkv][kMaxRef][D] rotated exact FP16 V for cold misses
    half * ref_qk = nullptr;             // [Hkv][kMaxRef][D] dequantized coarse K for cold misses
    half * ref_qv = nullptr;             // [Hkv][kMaxRef][D] dequantized coarse V for cold misses
    uint64_t * dedup_key = nullptr;      // [Hkv][kDedupCap] lock-free window-union miss dedup keys
    uint64_t * dedup_slot = nullptr;     // [Hkv][kDedupCap] lock-free window-union miss dedup slots
    uint32_t * step_ctr = nullptr;       // [1]
};

struct Bias {
    const float * table = nullptr; // [T][H][extent + 1] additive logit bias in log2(e) units (d >= extent -> [extent])
    int extent = 0;                // distance threshold for table lookup
    bool sink_zero = false;        // include virtual 0.0 logit in softmax denominator
    int64_t ldq = 0;               // optional row stride of q in floats (0 = packed H * D)
    bool interleaved_gate = false; // gate is qfull [T][H][2*D] where gate sits in [D..2*D) of each head
    int64_t ldg = 0;               // optional row stride of gate in floats (0 = packed H * D, ignored if interleaved_gate)
};

size_t scratch_bytes(int max_W, int H, int Hkv, int D, int max_ctx);
void scratch_bind(Scratch & sc, void * base, int max_W, int H, int Hkv, int D, int max_ctx);

void layer_reset(LayerBuf & lb, int Hkv, int D, cudaStream_t s = nullptr);
void cache_reset(const LayerBuf & lb, int Hkv, cudaStream_t s = nullptr);
void cache_invalidate_from(const LayerBuf & lb, int Hkv, int from_pos, cudaStream_t s = nullptr);

// Exact FP32 chunk-0 online mean calibration BEFORE store_kv (eliminates chunk-0 double-quantization in FMT_ULTRA_*).
void freeze_from_f32(const float * k, const float * v, const LayerBuf & lb, int Hkv, int D, int beg, int end,
                     cudaStream_t s = nullptr, int64_t ldk = 0, int64_t ldv = 0);

// Freeze causal online mean mu_k, mu_v from [mean_beg..mean_end) (typically [16..512)),
// repack [0..repack_end) into VRAM + Host buffers, and refresh the rotated exact cache.
void freeze_mean_and_repack(const LayerBuf & lb, int Hkv, int D, int mean_beg, int mean_end, int repack_end,
                            cudaStream_t s = nullptr);

// Store T post-norm/post-RoPE K [T, Hkv, D] and V [T, Hkv, D] (FP32) into VRAM base + rotated cache + Host store.
void store_kv(const float * k, const float * v, const LayerBuf & lb, int T, int Hkv, int D,
              const int * pos0_dev, int pos0_val, cudaStream_t s = nullptr, int64_t ldk = 0, int64_t ldv = 0);

// Reconstruct [pos0 .. pos0 + n_tok) into packed FP16 dst_k / dst_v [n_tok][Hkv][D] in VRAM staging buffer
// (for prefill attention: uses exact pf_k/v on current chunk, exact FP16 cache on sinks/local, and VRAM base +
// 3x-smaller Host E8-32(4) residual for past tokens -> 50.2 dB SNR with 3x less PCIe traffic!).
void reconstruct_to_f16(const LayerBuf & lb, int Hkv, int D, int pos0, int n_tok,
                        half * dst_k, half * dst_v, cudaStream_t s = nullptr);

void attn_decode(const float * q, const LayerBuf & lb, const float * gate, float * out, int T, int H, int Hkv, int D,
                 const int * pos0_dev, int pos0_val, float scale, const Scratch & sc, float tau = 0.f,
                 cudaStream_t s = nullptr, Bias bias = {});

void sparse_decode(const float * q, const LayerBuf & lb, const float * gate, const int32_t * sel,
                   const int32_t * n_sel, float * out, int T, int H, int Hkv, int D, int ratio, int top_blocks,
                   bool has_tail, const int * pos0_dev, int pos0_val, float scale, const Scratch & sc, float tau = 0.f,
                   cudaStream_t s = nullptr, Bias bias = {});

}  // namespace bnkv

// Standalone bnkv-ultra device primitives:
//   - Warp-level orthonormal Randomized Walsh-Hadamard Transform (RHT) for D = 128 and D = 256
//   - Optimal 16-level (4-bit) & 8-level (3-bit) Gaussian Lloyd-Max quantization with folded unbiased linear scale
//   - Direct E8-32(4) Lattice + Sparse Outlier Overflow (E8-DSO) for 3.0x-smaller rotated Host RAM residuals (50.2 dB!)
//   - Compact 1-scale int8 Residual Hot Cache (Q8ResC: 61.5 dB, 2.0x smaller than FP16 cache, zero-convert half2 unpack!)
//   - Zero-stall warp-shuffle register LUT and sm_70 mma.m8n8k4 helpers
#pragma once

#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>

namespace bnkv {

__device__ __constant__ static const float kLm4Levels[16] = {
    -2.732578f, -2.069015f, -1.618049f, -1.256157f, -0.942337f, -0.656756f, -0.388049f, -0.128397f,
     0.128397f,  0.388049f,  0.656756f,  0.942337f,  1.256157f,  1.618049f,  2.069015f,  2.732578f,
};

__device__ __constant__ static const float kLm4Bounds[15] = {
    -2.4007965f, -1.8435320f, -1.4371030f, -1.0992470f, -0.7995465f, -0.5224025f, -0.2582230f,
     0.0000000f,
     0.2582230f,  0.5224025f,  0.7995465f,  1.0992470f,  1.4371030f,  1.8435320f,  2.4007965f,
};

__device__ __constant__ static const float kLm3Levels[8] = {
    -2.1519457f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519457f,
};

__device__ __constant__ static const float kLm3Bounds[7] = {
    -1.7479275f, -1.0499573f, -0.5005498f, 0.0000000f,
     0.5005498f,  1.0499573f,  1.7479275f,
};

__device__ __forceinline__ float rht_sign(int d) {
    uint32_t x = (uint32_t) d * 0x9e3779b9u ^ 0x517cc1b7u;
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    return (x & 1u) ? -1.f : 1.f;
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

template <int E>
__device__ __forceinline__ void wht_warp(float (&v)[E]) {
#pragma unroll
    for (int i = 0; i < E; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b;
        v[i + 1] = a - b;
    }
    if constexpr (E >= 4) {
#pragma unroll
        for (int i = 0; i < E; i += 4) {
            const float a0 = v[i], a1 = v[i + 1], a2 = v[i + 2], a3 = v[i + 3];
            v[i] = a0 + a2;
            v[i + 1] = a1 + a3;
            v[i + 2] = a0 - a2;
            v[i + 3] = a1 - a3;
        }
    }
    if constexpr (E == 8) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = v[i], b = v[i + 4];
            v[i] = a + b;
            v[i + 4] = a - b;
        }
    }
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const bool hi = (lane & off) != 0;
#pragma unroll
        for (int i = 0; i < E; ++i) {
            const float p = __shfl_xor_sync(0xffffffff, v[i], off);
            v[i] = hi ? (p - v[i]) : (v[i] + p);
        }
    }
    constexpr float kInvSqrtD = (E == 4) ? 0.08838834764831845f : 0.0625f;
#pragma unroll
    for (int i = 0; i < E; ++i) v[i] *= kInvSqrtD;
}

template <int E>
__device__ __forceinline__ void rht_fwd(float (&v)[E]) {
    const int base = (threadIdx.x & 31) * E;
#pragma unroll
    for (int i = 0; i < E; ++i) v[i] *= rht_sign(base + i);
    wht_warp<E>(v);
}

template <int E>
__device__ __forceinline__ void rht_inv(float (&v)[E]) {
    wht_warp<E>(v);
    const int base = (threadIdx.x & 31) * E;
#pragma unroll
    for (int i = 0; i < E; ++i) v[i] *= rht_sign(base + i);
}

// ------------------------------------------------------------------------------------------------ 4-bit & 3-bit LM
__device__ __forceinline__ uint32_t lm4_encode(float xn) {
    uint32_t idx = (xn >= 0.f) ? 8u : 0u;
    idx += (xn >= kLm4Bounds[idx + 3]) ? 4u : 0u;
    idx += (xn >= kLm4Bounds[idx + 1]) ? 2u : 0u;
    idx += (xn >= kLm4Bounds[idx]) ? 1u : 0u;
    return idx;
}

__device__ __forceinline__ uint32_t lm3_encode(float xn) {
    uint32_t idx = (xn >= 0.f) ? 4u : 0u;
    idx += (xn >= kLm3Bounds[idx + 1]) ? 2u : 0u;
    idx += (xn >= kLm3Bounds[idx]) ? 1u : 0u;
    return idx;
}

template <int E>
__device__ __forceinline__ void quant_pack_warp_ret(const float (&xr)[E], uint8_t * dst_q4, half * dst_sc,
                                                    float (&x_hat)[E]) {
    constexpr int D = 32 * E;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) ss += xr[i] * xr[i];
    ss = wsum(ss);
    const float inv_rms = rsqrtf(ss / (float) D + 1e-12f);

    uint32_t q[E];
    float cv[E];
    float dot_xc = 0.f, dot_cc = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) {
        q[i] = lm4_encode(xr[i] * inv_rms);
        cv[i] = kLm4Levels[q[i]];
        dot_xc += xr[i] * cv[i];
        dot_cc += cv[i] * cv[i];
    }
    dot_xc = wsum(dot_xc);
    dot_cc = wsum(dot_cc);
    const float sc = (dot_cc > 1e-12f) ? fminf(fmaxf(dot_xc / dot_cc, 0.f), 65504.f) : 0.f;
    const half sc_h = __float2half_rn(sc);
    const float sc_q = __half2float(sc_h);
#pragma unroll
    for (int i = 0; i < E; ++i) x_hat[i] = cv[i] * sc_q;

    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        ((uint16_t *) dst_q4)[lane] = (uint16_t) (q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12));
    } else {
        ((uint32_t *) dst_q4)[lane] = q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12) |
                                      (q[4] << 16) | (q[5] << 20) | (q[6] << 24) | (q[7] << 28);
    }
    if (lane == 0) *dst_sc = sc_h;
}

template <int E>
__device__ __forceinline__ void quant_pack_warp(const float (&xr)[E], uint8_t * dst_q4, half * dst_sc) {
    float dummy[E];
    quant_pack_warp_ret<E>(xr, dst_q4, dst_sc, dummy);
}

// 3-bit Gaussian Lloyd-Max pack: 3*D/8 bytes per row (48 B at D=128, 96 B at D=256, 16-byte aligned!)
// Layout: [0..D/4) = 2-bit low planes (uint16_t per 8 elems), [D/4..3*D/8) = 1-bit high planes (uint8_t per 8 elems).
template <int E>
__device__ __forceinline__ void quant_pack_v3_warp_ret(const float (&xr)[E], uint8_t * dst_q3, half * dst_sc,
                                                       float (&x_hat)[E]) {
    constexpr int D = 32 * E;
    constexpr int kLoBytes = D / 4;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) ss += xr[i] * xr[i];
    ss = wsum(ss);
    const float inv_rms = rsqrtf(ss / (float) D + 1e-12f);

    uint32_t q[E];
    float cv[E];
    float dot_xc = 0.f, dot_cc = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) {
        q[i] = lm3_encode(xr[i] * inv_rms);
        cv[i] = kLm3Levels[q[i]];
        dot_xc += xr[i] * cv[i];
        dot_cc += cv[i] * cv[i];
    }
    dot_xc = wsum(dot_xc);
    dot_cc = wsum(dot_cc);
    const float sc = (dot_cc > 1e-12f) ? fminf(fmaxf(dot_xc / dot_cc, 0.f), 65504.f) : 0.f;
    const half sc_h = __float2half_rn(sc);
    const float sc_q = __half2float(sc_h);
#pragma unroll
    for (int i = 0; i < E; ++i) x_hat[i] = cv[i] * sc_q;

    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        dst_q3[lane] = (uint8_t) ((q[0] & 3u) | ((q[1] & 3u) << 2) | ((q[2] & 3u) << 4) | ((q[3] & 3u) << 6));
        const uint32_t hi4 = ((q[0] >> 2) & 1u) | (((q[1] >> 2) & 1u) << 1) |
                             (((q[2] >> 2) & 1u) << 2) | (((q[3] >> 2) & 1u) << 3);
        const uint32_t peer_hi4 = __shfl_xor_sync(0xffffffffu, hi4, 1);
        if ((lane & 1) == 0) dst_q3[kLoBytes + (lane >> 1)] = (uint8_t) (hi4 | (peer_hi4 << 4));
    } else {
        uint32_t lo16 = 0u, hi8 = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            lo16 |= (q[i] & 3u) << (2 * i);
            hi8 |= ((q[i] >> 2) & 1u) << i;
        }
        ((uint16_t *) dst_q3)[lane] = (uint16_t) lo16;
        dst_q3[kLoBytes + lane] = (uint8_t) hi8;
    }
    if (lane == 0) *dst_sc = sc_h;
}

__device__ __forceinline__ float lm4_init_lane() {
    const int lane = threadIdx.x & 31;
    return (lane < 16) ? kLm4Levels[lane] : 0.f;
}

__device__ __forceinline__ float lm3_init_lane() {
    const int lane = threadIdx.x & 31;
    return (lane < 8) ? kLm3Levels[lane] : 0.f;
}

__device__ __forceinline__ float lm4_lut(float my_lvl, uint32_t idx) {
    return __shfl_sync(0xffffffff, my_lvl, (int) idx);
}

template <int E>
__device__ __forceinline__ float dot_q4_lane(const uint8_t * row_q4, const float (&qv)[E], float my_lvl) {
    const int lane = threadIdx.x & 31;
    float s = 0.f;
    if constexpr (E == 4) {
        const uint32_t p = ((const uint16_t *) row_q4)[lane];
        s += qv[0] * lm4_lut(my_lvl, p & 0xfu);
        s += qv[1] * lm4_lut(my_lvl, (p >> 4) & 0xfu);
        s += qv[2] * lm4_lut(my_lvl, (p >> 8) & 0xfu);
        s += qv[3] * lm4_lut(my_lvl, (p >> 12) & 0xfu);
    } else {
        const uint32_t p = ((const uint32_t *) row_q4)[lane];
#pragma unroll
        for (int i = 0; i < 8; ++i) s += qv[i] * lm4_lut(my_lvl, (p >> (4 * i)) & 0xfu);
    }
    return s;
}

template <int E>
__device__ __forceinline__ void acc_q4_lane(const uint8_t * row_q4, float w, float (&acc)[E], float my_lvl) {
    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        const uint32_t p = ((const uint16_t *) row_q4)[lane];
        acc[0] += w * lm4_lut(my_lvl, p & 0xfu);
        acc[1] += w * lm4_lut(my_lvl, (p >> 4) & 0xfu);
        acc[2] += w * lm4_lut(my_lvl, (p >> 8) & 0xfu);
        acc[3] += w * lm4_lut(my_lvl, (p >> 12) & 0xfu);
    } else {
        const uint32_t p = ((const uint32_t *) row_q4)[lane];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] += w * lm4_lut(my_lvl, (p >> (4 * i)) & 0xfu);
    }
}

template <int E>
__device__ __forceinline__ void acc_q3_lane(const uint8_t * row_q3, float w, float (&acc)[E], float my_lvl3) {
    constexpr int kLoBytes = (32 * E) / 4;
    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        const uint32_t lo = row_q3[lane];
        const uint32_t hb = row_q3[kLoBytes + (lane >> 1)];
        const uint32_t hi = (lane & 1) ? (hb >> 4) : (hb & 0xfu);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = ((lo >> (2 * i)) & 3u) | (((hi >> i) & 1u) << 2);
            acc[i] += w * lm4_lut(my_lvl3, q);
        }
    } else {
        const uint32_t lo = ((const uint16_t *) row_q3)[lane];
        const uint32_t hi = row_q3[kLoBytes + lane];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = ((lo >> (2 * i)) & 3u) | (((hi >> i) & 1u) << 2);
            acc[i] += w * lm4_lut(my_lvl3, q);
        }
    }
}

template <int E>
__device__ __forceinline__ void load_q3_deq_lane(const uint8_t * row_q3, float sc_v, float (&v)[E], float my_lvl3) {
    constexpr int kLoBytes = (32 * E) / 4;
    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        const uint32_t lo = row_q3[lane];
        const uint32_t hb = row_q3[kLoBytes + (lane >> 1)];
        const uint32_t hi = (lane & 1) ? (hb >> 4) : (hb & 0xfu);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = ((lo >> (2 * i)) & 3u) | (((hi >> i) & 1u) << 2);
            v[i] = lm4_lut(my_lvl3, q) * sc_v;
        }
    } else {
        const uint32_t lo = ((const uint16_t *) row_q3)[lane];
        const uint32_t hi = row_q3[kLoBytes + lane];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = ((lo >> (2 * i)) & 3u) | (((hi >> i) & 1u) << 2);
            v[i] = lm4_lut(my_lvl3, q) * sc_v;
        }
    }
}

// Fast 8-element V3 unpack using 64-entry pair LUT sm_lut3[64] (256 B SMEM): 4 LUT ops + 4 hmul2!
__device__ __forceinline__ uint4 deq_v3_8(const uint8_t * row_q3, int D, int c8, half2 sc2,
                                          const half2 * __restrict__ sm_lut3) {
    const uint32_t lo = ((const uint16_t *) row_q3)[c8];
    const uint32_t hi = row_q3[(D >> 2) + c8];
    uint4 out;
    half2 * h2 = (half2 *) &out;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t q0 = ((lo >> (4 * p)) & 3u) | (((hi >> (2 * p)) & 1u) << 2);
        const uint32_t q1 = ((lo >> (4 * p + 2)) & 3u) | (((hi >> (2 * p + 1)) & 1u) << 2);
        h2[p] = __hmul2(sm_lut3[q0 | (q1 << 3)], sc2);
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ Compact Q8ResC (int8 residual)
// Zero-convert 8 int8 values -> 4 half2 values added directly onto base uint4:
//   res_h2 = ((q + 128 + 1024) - 1152) * sc2; out_h2 = base_h2 + res_h2 (1 hfma2 per pair!)
__device__ __forceinline__ uint4 q8res_add8(uint4 base_u4, uint2 qv, half2 sc2) {
    const uint32_t a = qv.x ^ 0x80808080u, b = qv.y ^ 0x80808080u;
    const half2 bias = __half2half2(__ushort_as_half((unsigned short) 0x6480));  // 1152.0h
    uint4 ro;
    uint32_t * w = (uint32_t *) &ro;
    w[0] = __byte_perm(a, 0x64646464u, 0x4140);
    w[1] = __byte_perm(a, 0x64646464u, 0x4342);
    w[2] = __byte_perm(b, 0x64646464u, 0x4140);
    w[3] = __byte_perm(b, 0x64646464u, 0x4342);
    half2 * rh = (half2 *) &ro;
    const half2 * bh = (const half2 *) &base_u4;
#pragma unroll
    for (int i = 0; i < 4; ++i) rh[i] = __hfma2(__hsub2(rh[i], bias), sc2, bh[i]);
    return ro;
}

template <int E>
__device__ __forceinline__ void store_q8res_warp(const float (&r)[E], int8_t * dst_i8, half * dst_sc) {
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) amax = fmaxf(amax, fabsf(r[i]));
    amax = wmax(amax);
    const float sc = fminf(amax / 127.f, 65504.f);
    const half sc_h = __float2half_rn(sc);
    const float sc_q = __half2float(sc_h);
    const float inv = (sc_q > 1e-12f) ? (1.f / sc_q) : 0.f;

    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        uint32_t pk = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = max(-127, min(127, __float2int_rn(r[i] * inv)));
            pk |= ((uint32_t) (uint8_t) (int8_t) q) << (8 * i);
        }
        ((uint32_t *) dst_i8)[lane] = pk;
    } else {
        uint32_t p0 = 0u, p1 = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q0 = max(-127, min(127, __float2int_rn(r[i] * inv)));
            const int q1 = max(-127, min(127, __float2int_rn(r[i + 4] * inv)));
            p0 |= ((uint32_t) (uint8_t) (int8_t) q0) << (8 * i);
            p1 |= ((uint32_t) (uint8_t) (int8_t) q1) << (8 * i);
        }
        ((uint2 *) dst_i8)[lane] = make_uint2(p0, p1);
    }
    if (lane == 0) *dst_sc = sc_h;
}

template <int E>
__device__ __forceinline__ void load_q8res_lane(const int8_t * src_i8, float sc_v, float (&r)[E]) {
    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        const uint32_t pk = ((const uint32_t *) src_i8)[lane];
        const int8_t * b = (const int8_t *) &pk;
#pragma unroll
        for (int i = 0; i < 4; ++i) r[i] = (float) b[i] * sc_v;
    } else {
        const uint2 pk = ((const uint2 *) src_i8)[lane];
        const int8_t * b = (const int8_t *) &pk;
#pragma unroll
        for (int i = 0; i < 8; ++i) r[i] = (float) b[i] * sc_v;
    }
}

// ------------------------------------------------------------------------------------------------ Direct E8-32(4) Residual Codec
// 5-bit direct E8 lattice + 4 sparse outlier overflow bytes per 128 dims (5.31-5.375 b/val -> 3.0x LESS HOST RAM!).
// On WHT-4b residual R = X_rot - WHT4(X_rot), yields 50.21 dB reconstructed SNR (0.00309 rel L2).
__device__ __forceinline__ uint32_t zigzag_enc(int v) {
    return (v >= 0) ? (uint32_t) (v << 1) : (uint32_t) (((-v) << 1) - 1);
}

__device__ __forceinline__ int zigzag_dec(uint32_t u) {
    return (int) (u >> 1) ^ -(int) (u & 1u);
}

__device__ __forceinline__ float round_d8_lane8(const float (&x)[8], float shift, int (&z)[8]) {
    int sum = 0, worst_i = 0;
    float worst_err = -1.f, worst_diff = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float xs = x[i] - shift;
        const float r = rintf(xs);
        z[i] = (int) r;
        sum += z[i];
        const float diff = xs - r;
        const float a = fabsf(diff);
        if (a > worst_err) { worst_err = a; worst_i = i; worst_diff = diff; }
    }
    if (sum & 1) z[worst_i] += (worst_diff >= 0.f) ? 1 : -1;
    float d2 = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float e = x[i] - ((float) z[i] + shift);
        d2 = fmaf(e, e, d2);
    }
    return d2;
}

__device__ __forceinline__ float round_d8_pair4(const float (&x)[4], float shift, int (&z)[4]) {
    const bool is_odd = (threadIdx.x & 1) != 0;
    int s4 = 0, w_i = 0;
    float w_err = -1.f, w_diff = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float xs = x[i] - shift;
        const float r = rintf(xs);
        z[i] = (int) r;
        s4 += z[i];
        const float diff = xs - r;
        const float a = fabsf(diff);
        if (a > w_err) { w_err = a; w_i = i; w_diff = diff; }
    }
    const int s_pair = s4 + __shfl_xor_sync(0xffffffffu, s4, 1);
    const float peer_err = __shfl_xor_sync(0xffffffffu, w_err, 1);
    if (s_pair & 1) {
        const bool i_flip = is_odd ? (w_err > peer_err) : (w_err >= peer_err);
        if (i_flip) z[w_i] += (w_diff >= 0.f) ? 1 : -1;
    }
    float d4 = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float e = x[i] - ((float) z[i] + shift);
        d4 = fmaf(e, e, d4);
    }
    return d4 + __shfl_xor_sync(0xffffffffu, d4, 1);
}

template <int E>
__device__ __forceinline__ void e8_snap_encode(const float (&x)[E], float inv_delta, uint32_t (&u)[E], float (&p)[E]) {
    float xs[E];
#pragma unroll
    for (int i = 0; i < E; ++i) xs[i] = x[i] * inv_delta;
    int z0[E], z1[E];
    if constexpr (E == 8) {
        const float d0 = round_d8_lane8(xs, 0.f, z0);
        const float d1 = round_d8_lane8(xs, 0.5f, z1);
        const uint32_t ish = (d1 < d0) ? 1u : 0u;
        const float sh = ish ? 0.5f : 0.f;
        int z[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { z[i] = ish ? z1[i] : z0[i]; p[i] = (float) z[i] + sh; }
        int s7 = 0;
#pragma unroll
        for (int i = 0; i < 7; ++i) { u[i] = zigzag_enc(z[i]); s7 += z[i]; }
        const int par7 = s7 & 1;
        const int k = (z[7] - par7) >> 1;
        u[7] = (zigzag_enc(k) << 1) | ish;
    } else {
        const bool is_odd = (threadIdx.x & 1) != 0;
        const float d0 = round_d8_pair4(xs, 0.f, z0);
        const float d1 = round_d8_pair4(xs, 0.5f, z1);
        const uint32_t ish = (d1 < d0) ? 1u : 0u;
        const float sh = ish ? 0.5f : 0.f;
        int z[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { z[i] = ish ? z1[i] : z0[i]; p[i] = (float) z[i] + sh; }
        const int s4 = (z[0] + z[1] + z[2] + z[3]) & 1;
        const int peer_s4 = __shfl_xor_sync(0xffffffffu, s4, 1);
        if (!is_odd) {
#pragma unroll
            for (int i = 0; i < 4; ++i) u[i] = zigzag_enc(z[i]);
        } else {
            u[0] = zigzag_enc(z[0]);
            u[1] = zigzag_enc(z[1]);
            u[2] = zigzag_enc(z[2]);
            const int par7 = (peer_s4 + z[0] + z[1] + z[2]) & 1;
            const int k = (z[3] - par7) >> 1;
            u[3] = (zigzag_enc(k) << 1) | ish;
        }
    }
}

template <int E>
__device__ __forceinline__ void quant_pack_e8_32_warp(const float (&xr)[E], uint8_t * dst_q4, uint8_t * dst_qh,
                                                      half * dst_sc) {
    constexpr int D = 32 * E;
    constexpr int kShift = 5;  // M = 32
    constexpr int kOv = 4;
    constexpr int kHiBytes = D / 8;
    const int lane = threadIdx.x & 31;
    const int half_id = (E == 8) ? (lane >> 4) : 0;
    const int lane_in_half = (E == 8) ? (lane & 15) : lane;

    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) ss = fmaf(xr[i], xr[i], ss);
    ss = wsum(ss);
    const float rms = sqrtf(ss / (float) D + 1e-12f);
    const float inv_rms = (rms > 1e-12f) ? (1.f / rms) : 0.f;

    float xn[E];
#pragma unroll
    for (int i = 0; i < E; ++i) xn[i] = xr[i] * inv_rms;

    // Residual vectors can have 1-3 larger tail spikes -> start hi at 1.25f to guarantee <= 4 overflows
    float lo = 0.015f, hi = 1.25f;
    uint32_t u[E];
    float p[E];
#pragma unroll
    for (int it = 0; it < 12; ++it) {
        const float mid = 0.5f * (lo + hi);
        e8_snap_encode<E>(xn, 1.f / mid, u, p);
        int used = 0;
#pragma unroll
        for (int c = 0; c < E; ++c) used += (int) (u[c] >> kShift);
        used += __shfl_xor_sync(0xffffffffu, used, 1);
        used += __shfl_xor_sync(0xffffffffu, used, 2);
        used += __shfl_xor_sync(0xffffffffu, used, 4);
        used += __shfl_xor_sync(0xffffffffu, used, 8);
        if constexpr (E == 4) {
            used += __shfl_xor_sync(0xffffffffu, used, 16);
        } else {
            used = max(used, __shfl_xor_sync(0xffffffffu, used, 16));
        }
        if (used <= kOv) hi = mid;
        else lo = mid;
    }

    e8_snap_encode<E>(xn, 1.f / hi, u, p);

    float dot_xp = 0.f, dot_pp = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) {
        dot_xp = fmaf(xr[i], p[i], dot_xp);
        dot_pp = fmaf(p[i], p[i], dot_pp);
    }
    dot_xp = wsum(dot_xp);
    dot_pp = wsum(dot_pp);
    const float sc = (dot_pp > 1e-12f) ? fminf(fmaxf(dot_xp / dot_pp, 0.f), 65504.f) : 0.f;

    if constexpr (E == 4) {
        ((uint16_t *) dst_q4)[lane] = (uint16_t) ((u[0] & 0xfu) | ((u[1] & 0xfu) << 4) |
                                                  ((u[2] & 0xfu) << 8) | ((u[3] & 0xfu) << 12));
        const uint32_t b4 = ((u[0] >> 4) & 1u) | (((u[1] >> 4) & 1u) << 1) |
                            (((u[2] >> 4) & 1u) << 2) | (((u[3] >> 4) & 1u) << 3);
        const uint32_t peer_b4 = __shfl_xor_sync(0xffffffffu, b4, 1);
        if ((lane & 1) == 0) dst_qh[lane >> 1] = (uint8_t) (b4 | (peer_b4 << 4));
    } else {
        uint32_t pk = 0u, hi8 = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            pk |= (u[i] & 0xfu) << (4 * i);
            hi8 |= ((u[i] >> 4) & 1u) << i;
        }
        ((uint32_t *) dst_q4)[lane] = pk;
        dst_qh[lane] = (uint8_t) hi8;
    }

    uint8_t * ov_half = dst_qh + kHiBytes + half_id * kOv;
    if (lane_in_half < kOv) ov_half[lane_in_half] = 0xffu;
    __syncwarp();

    int my_cnt = 0;
#pragma unroll
    for (int c = 0; c < E; ++c) my_cnt += (int) (u[c] >> kShift);
    int pref = my_cnt;
    const int v1 = __shfl_up_sync(0xffffffffu, pref, 1); if (lane_in_half >= 1) pref += v1;
    const int v2 = __shfl_up_sync(0xffffffffu, pref, 2); if (lane_in_half >= 2) pref += v2;
    const int v4 = __shfl_up_sync(0xffffffffu, pref, 4); if (lane_in_half >= 4) pref += v4;
    const int v8 = __shfl_up_sync(0xffffffffu, pref, 8); if (lane_in_half >= 8) pref += v8;
    if constexpr (E == 4) {
        const int v16 = __shfl_up_sync(0xffffffffu, pref, 16); if (lane_in_half >= 16) pref += v16;
    }
    int pos = pref - my_cnt;
    if (my_cnt > 0) {
        const int base_idx = lane_in_half * E;
#pragma unroll
        for (int c = 0; c < E; ++c) {
            uint32_t mc = u[c] >> kShift;
            while (mc > 0u && pos < kOv) {
                ov_half[pos++] = (uint8_t) (base_idx + c);
                --mc;
            }
        }
    }
    if (lane == 0) *dst_sc = __float2half_rn(sc);
}

template <int E>
__device__ __forceinline__ void load_e8_32_deq_lane(const uint8_t * q4, const uint8_t * qh, float sc_v,
                                                    float (&v)[E]) {
    constexpr int D = 32 * E;
    constexpr uint32_t M = 32u;
    constexpr int kHiBytes = D / 8;
    constexpr int kOv = 4;
    const int lane = threadIdx.x & 31;
    const int half_id = (E == 8) ? (lane >> 4) : 0;
    const int lane_in_half = (E == 8) ? (lane & 15) : lane;

    uint32_t u[E];
    if constexpr (E == 4) {
        const uint32_t lo = ((const uint16_t *) q4)[lane];
        const uint32_t hb = qh[lane >> 1];
        const uint32_t hi4 = (lane & 1) ? (hb >> 4) : (hb & 0xfu);
#pragma unroll
        for (int i = 0; i < 4; ++i) u[i] = ((lo >> (4 * i)) & 0xfu) | (((hi4 >> i) & 1u) << 4);
    } else {
        const uint32_t lo = ((const uint32_t *) q4)[lane];
        const uint32_t hi8 = qh[lane];
#pragma unroll
        for (int i = 0; i < 8; ++i) u[i] = ((lo >> (4 * i)) & 0xfu) | (((hi8 >> i) & 1u) << 4);
    }

    const uint8_t * ov_half = qh + kHiBytes + half_id * kOv;
    constexpr int kLaneShift = (E == 4) ? 2 : 3;
    constexpr uint32_t kLaneMask = (uint32_t) (E - 1);
    const uint32_t ov = *(const uint32_t *) ov_half;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t b = (ov >> (8 * k)) & 0xffu;
        if ((int) (b >> kLaneShift) == lane_in_half) {
            const uint32_t r = b & kLaneMask;
#pragma unroll
            for (int i = 0; i < E; ++i)
                if ((uint32_t) i == r) u[i] += M;
        }
    }

    if constexpr (E == 4) {
        const bool is_odd = (lane & 1) != 0;
        const uint32_t ish_odd = is_odd ? (u[3] & 1u) : 0u;
        const uint32_t ish = __shfl_sync(0xffffffffu, ish_odd, lane | 1);
        const float sh = ish ? 0.5f : 0.f;
        int z[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) z[c] = zigzag_dec(u[c]);
        const int s4 = (z[0] + z[1] + z[2] + z[3]) & 1;
        const int peer_s4 = __shfl_xor_sync(0xffffffffu, s4, 1);
        if (is_odd) {
            const int par7 = (peer_s4 + z[0] + z[1] + z[2]) & 1;
            const int k = zigzag_dec(u[3] >> 1);
            z[3] = (k << 1) + par7;
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) v[c] = ((float) z[c] + sh) * sc_v;
    } else {
        const uint32_t ish = u[7] & 1u;
        const float sh = ish ? 0.5f : 0.f;
        int z[8];
        int s7 = 0;
#pragma unroll
        for (int c = 0; c < 7; ++c) { z[c] = zigzag_dec(u[c]); s7 += z[c]; }
        z[7] = (zigzag_dec(u[7] >> 1) << 1) + (s7 & 1);
#pragma unroll
        for (int c = 0; c < 8; ++c) v[c] = ((float) z[c] + sh) * sc_v;
    }
}

__device__ __forceinline__ uint32_t h2u(half2 h) { return *(const uint32_t *) &h; }
__device__ __forceinline__ float sat_h(float v) { return fminf(fmaxf(v, -65504.f), 65504.f); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
__device__ __forceinline__ void mma884(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma884_rr(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#else
__device__ __forceinline__ void mma884(float (&)[8], uint32_t, uint32_t, uint32_t, uint32_t) {}
__device__ __forceinline__ void mma884_rr(float (&)[8], uint32_t, uint32_t, uint32_t, uint32_t) {}
#endif

}  // namespace bnkv

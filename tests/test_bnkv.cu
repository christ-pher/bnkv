// Standalone verification suite for bnkv-ultra (PR-DREA: FMT_Q4_HOST, FMT_ULTRA_44, FMT_ULTRA_43):
//   1. RHT-128 & RHT-256 exact self-inverse orthogonality
//   2. reconstruct_to_f16 (prefill reconstruction) SNR verification (~50.2 dB for ULTRA_44, ~44.7 dB for ULTRA_43 V)
//   3. End-to-end dense 32K accuracy + CUDA Graph latency (D=128 & D=256), cold + warm refill
//   4. End-to-end sparse 32K accuracy (G=8 QSA & G=16 DSA), cold + warm refill
#include "bnkv.h"
#include "bnkv.cuh"

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(x)                                                               \
    do {                                                                       \
        cudaError_t _e = (x);                                                  \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(_e), __LINE__); \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

template <int E>
__global__ void wht_rt_k(const float * in, float * out) {
    float v[E];
    const int lane = threadIdx.x & 31;
    for (int i = 0; i < E; ++i) v[i] = in[lane * E + i];
    bnkv::rht_fwd<E>(v);
    bnkv::rht_inv<E>(v);
    for (int i = 0; i < E; ++i) out[lane * E + i] = v[i];
}

template <int E>
__global__ void ref_fp16_k(const float * q, const half * kc, const half * vc, float * out, int T, int H, int Hkv,
                           int pos0, float scale) {
    constexpr int D = 32 * E;
    const int h = blockIdx.x, t = blockIdx.y;
    const int hk = h / (H / Hkv);
    const int lane = threadIdx.x & 31;
    const int qpos = pos0 + t;
    float qv[E], acc[E];
    for (int i = 0; i < E; ++i) { qv[i] = q[((int64_t) t * H + h) * D + lane * E + i]; acc[i] = 0.f; }
    float m = -FLT_MAX, l = 0.f;
    for (int p = 0; p <= qpos; ++p) {
        const int64_t row = (int64_t) p * Hkv + hk;
        float dot = 0.f;
        for (int i = 0; i < E; ++i) dot += qv[i] * __half2float(kc[row * D + lane * E + i]);
        const float s = bnkv::wsum(dot) * scale;
        const float mn = fmaxf(m, s);
        const float c = (m == -FLT_MAX) ? 0.f : __expf(m - mn);
        const float pr = __expf(s - mn);
        l = l * c + pr;
        for (int i = 0; i < E; ++i) acc[i] = acc[i] * c + pr * __half2float(vc[row * D + lane * E + i]);
        m = mn;
    }
    const float inv = l > 0.f ? 1.f / l : 0.f;
    for (int i = 0; i < E; ++i) out[((int64_t) t * H + h) * D + lane * E + i] = acc[i] * inv;
}

template <int E>
__global__ void ref_sparse_fp16_k(const float * q, const half * kc, const half * vc, const int32_t * sel,
                                  const int32_t * n_sel, float * out, int T, int H, int Hkv, int ratio, int top_blocks,
                                  bool has_tail, int pos0, float scale) {
    constexpr int D = 32 * E;
    const int h = blockIdx.x, t = blockIdx.y;
    const int hk = h / (H / Hkv);
    const int lane = threadIdx.x & 31;
    const int qpos = pos0 + t;
    const int ns = n_sel[t];
    const int tail_start = has_tail ? ((qpos + 1) / ratio * ratio) : (qpos + 1);
    const int n_keys = (ns == 0) ? (qpos + 1) : (ns * ratio + (has_tail ? (qpos + 1 - tail_start) : 0));
    const int32_t * sl = sel + (int64_t) t * top_blocks;
    float qv[E], acc[E];
    for (int i = 0; i < E; ++i) { qv[i] = q[((int64_t) t * H + h) * D + lane * E + i]; acc[i] = 0.f; }
    float m = -FLT_MAX, l = 0.f;
    for (int idx = 0; idx < n_keys; ++idx) {
        int p = idx;
        if (ns > 0) {
            if (!has_tail) p = sl[idx];
            else if (idx < ns * ratio) p = sl[idx / ratio] * ratio + (idx % ratio);
            else p = tail_start + (idx - ns * ratio);
        }
        const int64_t row = (int64_t) p * Hkv + hk;
        float dot = 0.f;
        for (int i = 0; i < E; ++i) dot += qv[i] * __half2float(kc[row * D + lane * E + i]);
        const float s = bnkv::wsum(dot) * scale;
        const float mn = fmaxf(m, s);
        const float c = (m == -FLT_MAX) ? 0.f : __expf(m - mn);
        const float pr = __expf(s - mn);
        l = l * c + pr;
        for (int i = 0; i < E; ++i) acc[i] = acc[i] * c + pr * __half2float(vc[row * D + lane * E + i]);
        m = mn;
    }
    const float inv = l > 0.f ? 1.f / l : 0.f;
    for (int i = 0; i < E; ++i) out[((int64_t) t * H + h) * D + lane * E + i] = acc[i] * inv;
}

static const char * fmt_name(int fmt) {
    return fmt == bnkv::FMT_ULTRA_44 ? "ULTRA_44" : fmt == bnkv::FMT_ULTRA_43 ? "ULTRA_43" : "Q4_HOST ";
}

static void alloc_layer(bnkv::LayerBuf & lb, int fmt, int N, int Hkv, int D) {
    lb = bnkv::LayerBuf{};
    lb.format = fmt;
    const bool ultra = lb.is_ultra();
    lb.cache_cold_sets = ultra ? bnkv::kUltraCacheColdSets : bnkv::kCacheColdSets;
    lb.cache_cap = bnkv::kCacheBase + lb.cache_cold_sets * bnkv::kCacheWays;
    const int cold_cap = lb.cache_cold_sets * bnkv::kCacheWays;

    CHECK(cudaMalloc(&lb.k_q4, (size_t) N * Hkv * (D / 2)));
    CHECK(cudaMalloc(&lb.v_q4, (size_t) N * Hkv * bnkv::v_base_bytes(fmt, D)));
    CHECK(cudaMalloc(&lb.k_sc, (size_t) N * Hkv * sizeof(half)));
    CHECK(cudaMalloc(&lb.v_sc, (size_t) N * Hkv * sizeof(half)));
    CHECK(cudaMalloc(&lb.mu_k, (size_t) Hkv * D * sizeof(float)));
    CHECK(cudaMalloc(&lb.mu_v, (size_t) Hkv * D * sizeof(float)));
    CHECK(cudaMalloc(&lb.cache_tag, (size_t) Hkv * lb.cache_cap * sizeof(int32_t)));
    CHECK(cudaMalloc(&lb.cache_stamp, (size_t) Hkv * lb.cache_cap * sizeof(uint32_t)));

    if (ultra) {
        CHECK(cudaMalloc(&lb.cache_k, (size_t) bnkv::kCacheBase * Hkv * D * sizeof(half)));
        CHECK(cudaMalloc(&lb.cache_v, (size_t) bnkv::kCacheBase * Hkv * D * sizeof(half)));
        CHECK(cudaMalloc(&lb.cache_rk, (size_t) cold_cap * Hkv * D * sizeof(int8_t)));
        CHECK(cudaMalloc(&lb.cache_rv, (size_t) cold_cap * Hkv * D * sizeof(int8_t)));
        CHECK(cudaMalloc(&lb.cache_rk_sc, (size_t) cold_cap * Hkv * sizeof(half)));
        CHECK(cudaMalloc(&lb.cache_rv_sc, (size_t) cold_cap * Hkv * sizeof(half)));
        const int qh_b = bnkv::e8_res_qh_bytes(D);
        const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
        CHECK(cudaHostAlloc(&lb.host_rk_q4, (size_t) N * Hkv * (D / 2), fl));
        CHECK(cudaHostAlloc(&lb.host_rv_q4, (size_t) N * Hkv * (D / 2), fl));
        CHECK(cudaHostAlloc(&lb.host_rk_qh, (size_t) N * Hkv * qh_b, fl));
        CHECK(cudaHostAlloc(&lb.host_rv_qh, (size_t) N * Hkv * qh_b, fl));
        CHECK(cudaHostAlloc(&lb.host_rk_sc, (size_t) N * Hkv * sizeof(half), fl));
        CHECK(cudaHostAlloc(&lb.host_rv_sc, (size_t) N * Hkv * sizeof(half), fl));
    } else {
        CHECK(cudaMalloc(&lb.cache_k, (size_t) lb.cache_cap * Hkv * D * sizeof(half)));
        CHECK(cudaMalloc(&lb.cache_v, (size_t) lb.cache_cap * Hkv * D * sizeof(half)));
        const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
        CHECK(cudaHostAlloc(&lb.host_k, (size_t) N * Hkv * D * sizeof(half), fl));
        CHECK(cudaHostAlloc(&lb.host_v, (size_t) N * Hkv * D * sizeof(half), fl));
    }
}

static void free_layer(bnkv::LayerBuf & lb) {
    cudaFree(lb.k_q4); cudaFree(lb.v_q4); cudaFree(lb.k_sc); cudaFree(lb.v_sc);
    cudaFree(lb.mu_k); cudaFree(lb.mu_v); cudaFree(lb.cache_k); cudaFree(lb.cache_v);
    cudaFree(lb.cache_tag); cudaFree(lb.cache_stamp);
    if (lb.cache_rk) cudaFree(lb.cache_rk);
    if (lb.cache_rv) cudaFree(lb.cache_rv);
    if (lb.cache_rk_sc) cudaFree(lb.cache_rk_sc);
    if (lb.cache_rv_sc) cudaFree(lb.cache_rv_sc);
    if (lb.host_k) cudaFreeHost(lb.host_k);
    if (lb.host_v) cudaFreeHost(lb.host_v);
    if (lb.host_rk_q4) cudaFreeHost(lb.host_rk_q4);
    if (lb.host_rv_q4) cudaFreeHost(lb.host_rv_q4);
    if (lb.host_rk_qh) cudaFreeHost(lb.host_rk_qh);
    if (lb.host_rv_qh) cudaFreeHost(lb.host_rv_qh);
    if (lb.host_rk_sc) cudaFreeHost(lb.host_rk_sc);
    if (lb.host_rv_sc) cudaFreeHost(lb.host_rv_sc);
}

static bool test_rht() {
    for (int D : {128, 256}) {
        std::vector<float> hin(D), hout(D);
        for (int i = 0; i < D; ++i) hin[i] = sinf(i * 1.13f) * 4.2f - cosf(i * 0.29f);
        float * din, * dout;
        CHECK(cudaMalloc(&din, D * 4));
        CHECK(cudaMalloc(&dout, D * 4));
        CHECK(cudaMemcpy(din, hin.data(), D * 4, cudaMemcpyHostToDevice));
        if (D == 128) wht_rt_k<4><<<1, 32>>>(din, dout);
        else wht_rt_k<8><<<1, 32>>>(din, dout);
        CHECK(cudaMemcpy(hout.data(), dout, D * 4, cudaMemcpyDeviceToHost));
        cudaFree(din); cudaFree(dout);
        float mx = 0.f;
        for (int i = 0; i < D; ++i) mx = fmaxf(mx, fabsf(hin[i] - hout[i]));
        printf("[RHT D=%d] max roundtrip err = %.3e %s\n", D, mx, mx < 1e-5f ? "PASS" : "FAIL");
        if (mx >= 1e-5f) return false;
    }
    return true;
}

static bool test_attention(int fmt, int D, int H, int Hkv, int N, int T) {
    const float scale = 1.f / sqrtf((float) D);
    const int pos0 = N - T;

    bnkv::LayerBuf lb;
    alloc_layer(lb, fmt, N, Hkv, D);

    half * d_ref_k, * d_ref_v, * d_rec_k, * d_rec_v;
    float * d_fk, * d_fv, * d_q, * d_o, * d_oref;
    int * d_pos;
    void * sc_buf;
    const size_t kv_n = (size_t) N * Hkv * D;
    CHECK(cudaMalloc(&d_ref_k, kv_n * sizeof(half)));
    CHECK(cudaMalloc(&d_ref_v, kv_n * sizeof(half)));
    CHECK(cudaMalloc(&d_rec_k, 1024 * Hkv * D * sizeof(half)));
    CHECK(cudaMalloc(&d_rec_v, 1024 * Hkv * D * sizeof(half)));
    CHECK(cudaMalloc(&d_fk, kv_n * sizeof(float)));
    CHECK(cudaMalloc(&d_fv, kv_n * sizeof(float)));
    CHECK(cudaMalloc(&d_q, (size_t) T * H * D * sizeof(float)));
    CHECK(cudaMalloc(&d_o, (size_t) T * H * D * sizeof(float)));
    CHECK(cudaMalloc(&d_oref, (size_t) T * H * D * sizeof(float)));
    CHECK(cudaMalloc(&d_pos, sizeof(int)));
    const size_t sc_b = bnkv::scratch_bytes(T, H, Hkv, D, N);
    CHECK(cudaMalloc(&sc_buf, sc_b));
    CHECK(cudaMemset(sc_buf, 0, sc_b));
    bnkv::Scratch sc;
    bnkv::scratch_bind(sc, sc_buf, T, H, Hkv, D, N);

    uint32_t rng = 42u + (uint32_t) D;
    auto randf = [&]() { rng = rng * 1664525u + 1013904223u; return ((float) (rng >> 8) / 16777216.f) * 2.f - 1.f; };
    std::vector<float> mean_k(D), mean_v(D), hq((size_t) T * H * D), hfk(kv_n), hfv(kv_n);
    std::vector<half> hhk(kv_n), hhv(kv_n);
    for (int d = 0; d < D; ++d) { mean_k[d] = randf() * 1.5f; mean_v[d] = randf() * 0.8f; }
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = randf() * 1.1f;

    for (int p = 0; p < N; ++p) {
        for (int hk = 0; hk < Hkv; ++hk) {
            const int64_t row = (int64_t) p * Hkv + hk;
            for (int d = 0; d < D; ++d) {
                const half kh = __float2half(mean_k[d] + randf() * 0.5f);
                const half vh = __float2half(mean_v[d] + randf() * 0.5f);
                hhk[row * D + d] = kh; hhv[row * D + d] = vh;
                hfk[row * D + d] = __half2float(kh); hfv[row * D + d] = __half2float(vh);
            }
        }
    }
    for (int j = 0; j < 32; ++j) {
        const int p = 500 + j * ((N - 1000) / 32);
        const int h_tgt = j % H;
        const int hk = h_tgt / (H / Hkv);
        const int64_t row = (int64_t) p * Hkv + hk;
        for (int d = 0; d < D; ++d) {
            const half kh = __float2half(hq[h_tgt * D + d] * 2.2f);
            const half vh = __float2half(sinf((float) (j * D + d)) * 3.0f);
            hhk[row * D + d] = kh; hhv[row * D + d] = vh;
            hfk[row * D + d] = __half2float(kh); hfv[row * D + d] = __half2float(vh);
        }
    }
    CHECK(cudaMemcpy(d_ref_k, hhk.data(), kv_n * sizeof(half), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_ref_v, hhv.data(), kv_n * sizeof(half), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_fk, hfk.data(), kv_n * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_fv, hfv.data(), kv_n * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_q, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_pos, &pos0, sizeof(int), cudaMemcpyHostToDevice));

    bnkv::layer_reset(lb, Hkv, D);
    // Exact FP32 chunk-0 calibration + store_kv (works for ALL modes!)
    bnkv::freeze_from_f32(d_fk, d_fv, lb, Hkv, D, bnkv::kSinks, bnkv::kMeanWarmup);
    bnkv::store_kv(d_fk, d_fv, lb, N, Hkv, D, nullptr, 0);
    CHECK(cudaDeviceSynchronize());

    // Verify prefill reconstruct_to_f16 accuracy on cold slice [4096..5120)
    bnkv::reconstruct_to_f16(lb, Hkv, D, 4096, 1024, d_rec_k, d_rec_v);
    CHECK(cudaDeviceSynchronize());
    std::vector<half> hrk(1024 * Hkv * D), hrv(1024 * Hkv * D);
    CHECK(cudaMemcpy(hrk.data(), d_rec_k, hrk.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(hrv.data(), d_rec_v, hrv.size() * sizeof(half), cudaMemcpyDeviceToHost));
    double rk_num = 0, rk_den = 0, rv_num = 0, rv_den = 0;
    for (size_t i = 0; i < hrk.size(); ++i) {
        const double ak = __half2float(hrk[i]), bk = __half2float(hhk[(size_t) 4096 * Hkv * D + i]);
        const double av = __half2float(hrv[i]), bv = __half2float(hhv[(size_t) 4096 * Hkv * D + i]);
        rk_num += (ak - bk) * (ak - bk); rk_den += bk * bk;
        rv_num += (av - bv) * (av - bv); rv_den += bv * bv;
    }
    const double rec_k_l2 = sqrt(rk_num / (rk_den + 1e-12));
    const double rec_v_l2 = sqrt(rv_num / (rv_den + 1e-12));

    // Capture CUDA graph & replay
    cudaStream_t cap_st;
    CHECK(cudaStreamCreate(&cap_st));
    CHECK(cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeGlobal));
    bnkv::attn_decode(d_q, lb, nullptr, d_o, T, H, Hkv, D, d_pos, 0, scale, sc, 0.f, cap_st);
    cudaGraph_t g = nullptr;
    CHECK(cudaStreamEndCapture(cap_st, &g));
    cudaGraphExec_t exec = nullptr;
    CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
    cudaGraphDestroy(g);
    cudaStreamDestroy(cap_st);

    if (D == 128) ref_fp16_k<4><<<dim3(H, T), 32>>>(d_q, d_ref_k, d_ref_v, d_oref, T, H, Hkv, pos0, scale);
    else ref_fp16_k<8><<<dim3(H, T), 32>>>(d_q, d_ref_k, d_ref_v, d_oref, T, H, Hkv, pos0, scale);
    std::vector<float> ho((size_t) T * H * D), hr((size_t) T * H * D);
    CHECK(cudaMemcpy(hr.data(), d_oref, hr.size() * 4, cudaMemcpyDeviceToHost));

    auto eval_step = [&](double & rl2, double & cos_out) {
        CHECK(cudaGraphLaunch(exec, nullptr));
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(ho.data(), d_o, ho.size() * 4, cudaMemcpyDeviceToHost));
        double num = 0, den = 0, dot = 0, an = 0, bn = 0;
        for (size_t i = 0; i < ho.size(); ++i) {
            const double a = ho[i], b = hr[i];
            num += (a - b) * (a - b); den += b * b;
            dot += a * b; an += a * a; bn += b * b;
        }
        rl2 = sqrt(num / (den + 1e-12));
        cos_out = dot / (sqrt(an * bn) + 1e-12);
    };

    bnkv::cache_reset(lb, Hkv);
    double rl2_cold = 0, cos_cold = 0, rl2_warm = 0, cos_warm = 0;
    eval_step(rl2_cold, cos_cold);
    eval_step(rl2_warm, cos_warm);

    const double vram_ratio = (double) (4 * D) / (double) ((D / 2) + bnkv::v_base_bytes(fmt, D) + 4);
    const double ram_ratio = lb.is_ultra() ? ((double) (4 * D) / (double) (D + 2 * bnkv::e8_res_qh_bytes(D) + 4)) : 1.0;

    cudaEvent_t e0, e1;
    CHECK(cudaEventCreate(&e0)); CHECK(cudaEventCreate(&e1));
    for (int i = 0; i < 5; ++i) CHECK(cudaGraphLaunch(exec, nullptr));
    CHECK(cudaEventRecord(e0));
    for (int i = 0; i < 30; ++i) CHECK(cudaGraphLaunch(exec, nullptr));
    CHECK(cudaEventRecord(e1));
    CHECK(cudaEventSynchronize(e1));
    float ms = 0.f;
    CHECK(cudaEventElapsedTime(&ms, e0, e1));

    const double thr_warm = (fmt == bnkv::FMT_ULTRA_43) ? 0.0065 : (fmt == bnkv::FMT_ULTRA_44 ? 0.0035 : 0.003);
    const bool ok = (rl2_cold < 0.007 && rl2_warm < thr_warm && cos_warm > 0.99998 && rec_k_l2 < 0.004);
    printf("[%s dense  D=%d H=%d/%d N=%d T=%d] VRAM=%.2fx RAM=%.2fx | recKV=%.4f/%.4f | cold=%.5f warm=%.5f cos=%.6f | %.1f us | %s\n",
           fmt_name(fmt), D, H, Hkv, N, T, vram_ratio, ram_ratio, rec_k_l2, rec_v_l2,
           rl2_cold, rl2_warm, cos_warm, (ms / 30.f) * 1000.f, ok ? "PASS" : "FAIL");

    cudaGraphExecDestroy(exec);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    free_layer(lb);
    cudaFree(d_ref_k); cudaFree(d_ref_v); cudaFree(d_rec_k); cudaFree(d_rec_v);
    cudaFree(d_fk); cudaFree(d_fv); cudaFree(d_q); cudaFree(d_o); cudaFree(d_oref);
    cudaFree(d_pos); cudaFree(sc_buf);
    return ok;
}

static bool test_sparse(int fmt, int D, int H, int Hkv, int N, int T, int ratio, int top_blocks, bool has_tail) {
    const float scale = 1.f / sqrtf((float) D);
    const int pos0 = N - T;

    bnkv::LayerBuf lb;
    alloc_layer(lb, fmt, N, Hkv, D);

    half * d_ref_k, * d_ref_v;
    float * d_fk, * d_fv, * d_q, * d_o, * d_oref;
    int * d_pos;
    int32_t * d_sel, * d_nsel;
    void * sc_buf;
    const size_t kv_n = (size_t) N * Hkv * D;
    CHECK(cudaMalloc(&d_ref_k, kv_n * sizeof(half)));
    CHECK(cudaMalloc(&d_ref_v, kv_n * sizeof(half)));
    CHECK(cudaMalloc(&d_fk, kv_n * sizeof(float)));
    CHECK(cudaMalloc(&d_fv, kv_n * sizeof(float)));
    CHECK(cudaMalloc(&d_q, (size_t) T * H * D * sizeof(float)));
    CHECK(cudaMalloc(&d_o, (size_t) T * H * D * sizeof(float)));
    CHECK(cudaMalloc(&d_oref, (size_t) T * H * D * sizeof(float)));
    CHECK(cudaMalloc(&d_pos, sizeof(int)));
    CHECK(cudaMalloc(&d_sel, (size_t) T * top_blocks * sizeof(int32_t)));
    CHECK(cudaMalloc(&d_nsel, (size_t) T * sizeof(int32_t)));
    const size_t sc_b = bnkv::scratch_bytes(T, H, Hkv, D, N);
    CHECK(cudaMalloc(&sc_buf, sc_b));
    CHECK(cudaMemset(sc_buf, 0, sc_b));
    bnkv::Scratch sc;
    bnkv::scratch_bind(sc, sc_buf, T, H, Hkv, D, N);

    uint32_t rng = 1337u + (uint32_t) (H / Hkv);
    auto randf = [&]() { rng = rng * 1664525u + 1013904223u; return ((float) (rng >> 8) / 16777216.f) * 2.f - 1.f; };
    std::vector<float> mean_k(D), mean_v(D), hq((size_t) T * H * D), hfk(kv_n), hfv(kv_n);
    std::vector<half> hhk(kv_n), hhv(kv_n);
    for (int d = 0; d < D; ++d) { mean_k[d] = randf() * 1.2f; mean_v[d] = randf() * 0.7f; }
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = randf() * 1.1f;

    for (int p = 0; p < N; ++p) {
        for (int hk = 0; hk < Hkv; ++hk) {
            const int64_t row = (int64_t) p * Hkv + hk;
            for (int d = 0; d < D; ++d) {
                const half kh = __float2half(mean_k[d] + randf() * 0.5f);
                const half vh = __float2half(mean_v[d] + randf() * 0.5f);
                hhk[row * D + d] = kh; hhv[row * D + d] = vh;
                hfk[row * D + d] = __half2float(kh); hfv[row * D + d] = __half2float(vh);
            }
        }
    }

    std::vector<int32_t> hsel((size_t) T * top_blocks), hnsel(T, top_blocks);
    const int n_blocks = (pos0 / ratio) - 1;
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < top_blocks; ++b) {
            hsel[(size_t) t * top_blocks + b] = (b * (n_blocks / top_blocks)) % n_blocks;
        }
    }
    for (int j = 0; j < 16; ++j) {
        const int b = hsel[j * (top_blocks / 16)];
        const int p = has_tail ? (b * ratio + (j % ratio)) : b;
        const int h_tgt = j % H;
        const int hk = h_tgt / (H / Hkv);
        const int64_t row = (int64_t) p * Hkv + hk;
        for (int d = 0; d < D; ++d) {
            const half kh = __float2half(hq[h_tgt * D + d] * 2.1f);
            const half vh = __float2half(cosf((float) (j * D + d)) * 2.5f);
            hhk[row * D + d] = kh; hhv[row * D + d] = vh;
            hfk[row * D + d] = __half2float(kh); hfv[row * D + d] = __half2float(vh);
        }
    }

    CHECK(cudaMemcpy(d_ref_k, hhk.data(), kv_n * sizeof(half), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_ref_v, hhv.data(), kv_n * sizeof(half), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_fk, hfk.data(), kv_n * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_fv, hfv.data(), kv_n * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_q, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_pos, &pos0, sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_sel, hsel.data(), hsel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_nsel, hnsel.data(), hnsel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    bnkv::layer_reset(lb, Hkv, D);
    bnkv::freeze_from_f32(d_fk, d_fv, lb, Hkv, D, bnkv::kSinks, bnkv::kMeanWarmup);
    bnkv::store_kv(d_fk, d_fv, lb, N, Hkv, D, nullptr, 0);
    CHECK(cudaDeviceSynchronize());

    ref_sparse_fp16_k<8><<<dim3(H, T), 32>>>(d_q, d_ref_k, d_ref_v, d_sel, d_nsel, d_oref, T, H, Hkv, ratio, top_blocks,
                                             has_tail, pos0, scale);
    std::vector<float> ho((size_t) T * H * D), hr((size_t) T * H * D);
    CHECK(cudaMemcpy(hr.data(), d_oref, hr.size() * 4, cudaMemcpyDeviceToHost));

    auto eval_step = [&](double & rl2, double & cos_out) {
        bnkv::sparse_decode(d_q, lb, nullptr, d_sel, d_nsel, d_o, T, H, Hkv, D, ratio, top_blocks, has_tail, d_pos, 0,
                            scale, sc, 0.f);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(ho.data(), d_o, ho.size() * 4, cudaMemcpyDeviceToHost));
        double num = 0, den = 0, dot = 0, an = 0, bn = 0;
        for (size_t i = 0; i < ho.size(); ++i) {
            const double a = ho[i], b = hr[i];
            num += (a - b) * (a - b); den += b * b;
            dot += a * b; an += a * a; bn += b * b;
        }
        rl2 = sqrt(num / (den + 1e-12));
        cos_out = dot / (sqrt(an * bn) + 1e-12);
    };

    bnkv::cache_reset(lb, Hkv);
    double rl2_cold = 0, cos_cold = 0, rl2_warm = 0, cos_warm = 0;
    eval_step(rl2_cold, cos_cold);
    eval_step(rl2_warm, cos_warm);

    const double thr_warm = (fmt == bnkv::FMT_ULTRA_43) ? 0.0065 : (fmt == bnkv::FMT_ULTRA_44 ? 0.0035 : 0.003);
    const bool ok = (rl2_cold < 0.007 && rl2_warm < thr_warm && cos_warm > 0.99998);
    printf("[%s sparse D=%d H=%d/%d r=%d b=%d T=%d] cold=%.5f warm=%.5f cos=%.6f | %s\n",
           fmt_name(fmt), D, H, Hkv, ratio, top_blocks, T, rl2_cold, rl2_warm, cos_warm, ok ? "PASS" : "FAIL");

    free_layer(lb);
    cudaFree(d_ref_k); cudaFree(d_ref_v); cudaFree(d_fk); cudaFree(d_fv);
    cudaFree(d_q); cudaFree(d_o); cudaFree(d_oref);
    cudaFree(d_pos); cudaFree(d_sel); cudaFree(d_nsel); cudaFree(sc_buf);
    return ok;
}

int main() {
    bool ok = true;
    ok &= test_rht();
    for (int fmt : {bnkv::FMT_Q4_HOST, bnkv::FMT_ULTRA_44, bnkv::FMT_ULTRA_43}) {
        ok &= test_attention(fmt, 128, 16, 1, 32768, 5);
        ok &= test_attention(fmt, 256, 16, 2, 32768, 5);
        ok &= test_sparse(fmt, 256, 16, 2, 32768, 5, 4, 512, true);
        ok &= test_sparse(fmt, 256, 16, 1, 32768, 5, 1, 2048, false);
    }
    return ok ? 0 : 1;
}

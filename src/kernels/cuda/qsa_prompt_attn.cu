// src/kernels/cuda/qsa_prompt_attn.cu - see include/strata/kernels/qsa_prompt_attn.hpp.
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if !defined(__HIPCC__)
#include <cublas_v2.h>
#endif
#include "strata/kernels/dp4a.hpp"   // Maxwell: half2 intrinsic fallbacks
#include <cmath>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace strata::kernels {
namespace {

constexpr int HD = 256;           // head_dim
constexpr int G = 12;             // query heads per KV head
#ifndef D1_CH
#define D1_CH 32
#endif
constexpr int CH = D1_CH;         // cells per chunk
constexpr int THREADS = 128;      // 4 warps: scores by cell (8 each), p.v by dimension (64 each = one int8 scale group)
constexpr int QS = HD + 8;        // q row stride in halves (bank-conflict-free fragment loads)

// The MMA and cp.async below need sm_80. Builds for older cards (the experimental sm_75 one) compile them to a trap;
// qsa_prompt_attn_batch refuses such a device at run time, so the old kernel runs there.
#if defined(__HIPCC__)          // AMD: no mma.sync / cp.async; the host keeps the old kernel (below)
#define STRATA_PA_SM80 0
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_PA_SM80 1
#else
#define STRATA_PA_SM80 0
#endif

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_PA_SM80
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

// Two int8 codes (low byte first) as an exact half2: 1024 + (c + 128) built in the mantissa, minus 1152.
__device__ __forceinline__ uint32_t i8x2_to_h2(uint32_t x) {
    uint32_t y = ((x & 0xffu) | ((x & 0xff00u) << 8)) ^ 0x00800080u;
    y |= 0x64006400u;
    __half2 h = *reinterpret_cast<__half2*>(&y);
    h = strata_hsub2(h, __halves2half2(__float2half(1152.f), __float2half(1152.f)));
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t pack_h2(float lo_k, float hi_k) {   // element k in the low half
    __half2 h = __floats2half2_rn(lo_k, hi_k);
    return *reinterpret_cast<uint32_t*>(&h);
}

// KV_MODE 1: int8 codes + fp16 scale per 64 values. KV_MODE 0: fp16 values (scales 1).
// KV_MODE 3 (hybrid K8V4): K as mode 1, V as mode 0 - the row's q4_0 blocks are dequantized to fp16 at
// gather, so everything downstream of the load is the mode-0 V path; the caller un-rotates the output.
template <int KV_MODE>
struct Smem {
    using KElem = typename std::conditional<KV_MODE == 0, __half, int8_t>::type;
    using VElem = typename std::conditional<KV_MODE == 1, int8_t, __half>::type;
    static constexpr int KROW = KV_MODE == 0 ? HD + 8 : HD + 16;   // elements; 16-byte aligned rows, banks spread
    static constexpr int VROW = KV_MODE == 1 ? HD + 16 : HD + 8;
    __half qh[16][QS];
    __half ql[16][QS];
    KElem k[CH][KROW];
    VElem v[CH][VROW];
    float ks[CH][4];
    float vs[CH][4];
    float s[16][CH + 1];
    float qmax[THREADS / 32];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    long long row[CH];
};

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) prompt_attn_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                              const int32_t* __restrict__ ids,
                                                              const int32_t* __restrict__ steps, int n_kv_heads,
                                                              int page_size, float scale_log2, float* __restrict__ attn,
                                                              int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem<KV_MODE>& S = *reinterpret_cast<Smem<KV_MODE>*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;

    // q: 12 heads + 4 zero rows, scaled by a power of two that puts its largest value near 2^14 (exact, and the
    // lo halves stay out of FP16's subnormal range), then split into hi + lo halves
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);                 // qm < 2^qe
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    for (int i = t; i < 16 * HD; i += THREADS) {
        const int h = i / HD, d = i % HD;
        const float x = h < G ? q[(size_t) h * HD + d] * qup : 0.0f;
        const __half hi = __float2half_rn(x);
        S.qh[h][d] = hi;
        S.ql[h][d] = __float2half_rn(x - __half2float(hi));
    }
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    for (int c0 = 0; c0 < n; c0 += CH) {
        const int nh = min(CH, n - c0);
        if (t < CH) {
            long long r = -1;
            if (t < nh) {
                const int cell = ids[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            S.row[t] = r;
        }
        __syncthreads();   // rows ready; the previous chunk's p.v is done with k, v, s
        // gather the chunk's K and V rows (16-byte pieces; K8V4's V as q4_0 blocks dequantized to fp16)
        // and their scales
        {
            constexpr int KPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::KElem) / 16;   // per K row
            for (int i = t; i < CH * KPIECES; i += THREADS) {
                const int c = i / KPIECES, pc = i % KPIECES;
                const long long r = S.row[c];
                uint4 kx = make_uint4(0, 0, 0, 0);
                if (r >= 0) {
                    if constexpr (KV_MODE == 0)
                        kx = __ldg(reinterpret_cast<const uint4*>(p.k_pool + r * HD) + pc);
                    else   // modes 1 and 3: the K side is INT8
                        kx = __ldg(reinterpret_cast<const uint4*>(p.k_q + r * HD) + pc);
                }
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.k[c][0]) + pc * 16) = kx;
            }
            if constexpr (KV_MODE == 3) {   // V: dequantize the row's q4_0 blocks straight into the fp16 V row
                constexpr int BLKS = HD / QK4_0;
                constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
                for (int i = t; i < CH * BLKS; i += THREADS) {
                    const int c = i / BLKS, b = i % BLKS;
                    const long long r = S.row[c];
#pragma unroll
                    for (int j = 0; j < QK4_0; ++j) S.v[c][b * QK4_0 + j] = __half(0);
                    if (r >= 0) {
                        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + r * BYTES) + b;
                        const float d = __half2float(__ushort_as_half(blk->d));
#pragma unroll
                        for (int j = 0; j < QK4_0 / 2; ++j) {
                            S.v[c][b * QK4_0 + j] = __float2half_rn((float) ((int)(blk->qs[j] & 0x0F) - 8) * d);
                            S.v[c][b * QK4_0 + j + QK4_0 / 2] =
                                __float2half_rn((float) ((int)(blk->qs[j] >> 4) - 8) * d);
                        }
                    }
                }
            } else {
                constexpr int VPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::VElem) / 16;   // per V row
                for (int i = t; i < CH * VPIECES; i += THREADS) {
                    const int c = i / VPIECES, pc = i % VPIECES;
                    const long long r = S.row[c];
                    uint4 vx = make_uint4(0, 0, 0, 0);
                    if (r >= 0) {
                        if constexpr (KV_MODE == 1)
                            vx = __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + pc);
                        else
                            vx = __ldg(reinterpret_cast<const uint4*>(p.v_pool + r * HD) + pc);
                    }
                    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.v[c][0]) + pc * 16) = vx;
                }
            }
            for (int i = t; i < CH * 4; i += THREADS) {
                const int c = i / 4, g = i % 4;
                const long long r = S.row[c];
                float a = 0.0f, b = 0.0f;
                if (r >= 0) {
                    if constexpr (KV_MODE == 1) {
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = __half2float(__ushort_as_half(p.v_scale[r * (HD / KV_Q8_GROUP) + g]));
                    } else if constexpr (KV_MODE == 3) {   // K as int8, V dequantized to fp16 (scale 1)
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = 1.0f;
                    } else {
                        a = b = 1.0f;
                    }
                }
                S.ks[c][g] = a;
                S.vs[c][g] = b;
            }
        }
        __syncthreads();
        // scores: warp w takes cells 8w..8w+7 (one n-tile) over all 256 dims, per 64-dim scale group
#pragma unroll
        for (int nt = 0; nt < CH / 32; ++nt) {
            const int cb = (warp + 4 * nt) * 8;
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                float tg[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int k0 = (g * 4 + kk) * 16;
                    uint32_t ah[4], al[4], b[2];
                    ah[0] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig]);
                    ah[1] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig]);
                    ah[2] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig + 8]);
                    ah[3] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig + 8]);
                    al[0] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig]);
                    al[1] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig]);
                    al[2] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig + 8]);
                    al[3] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig + 8]);
                    if constexpr (KV_MODE != 0) {   // modes 1 and 3: the K side is INT8 codes
                        b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.k[cb + gid][k0 + 2 * tig]));
                        b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.k[cb + gid][k0 + 2 * tig + 8]));
                    } else {
                        b[0] = *reinterpret_cast<const uint32_t*>(&S.k[cb + gid][k0 + 2 * tig]);
                        b[1] = *reinterpret_cast<const uint32_t*>(&S.k[cb + gid][k0 + 2 * tig + 8]);
                    }
                    mma16816(tg, ah, b);
#ifndef D1_NO_QLO
                    mma16816(tg, al, b);
#endif
                }
                const float s0 = S.ks[cb + 2 * tig][g], s1 = S.ks[cb + 2 * tig + 1][g];
                sc[0] = fmaf(tg[0], s0, sc[0]);
                sc[1] = fmaf(tg[1], s1, sc[1]);
                sc[2] = fmaf(tg[2], s0, sc[2]);
                sc[3] = fmaf(tg[3], s1, sc[3]);
            }
            const int c = cb + 2 * tig;
            S.s[gid][c] = c < nh ? sc[0] * qdown : -INFINITY;
            S.s[gid][c + 1] = c + 1 < nh ? sc[1] * qdown : -INFINITY;
            S.s[gid + 8][c] = c < nh ? sc[2] * qdown : -INFINITY;
            S.s[gid + 8][c + 1] = c + 1 < nh ? sc[3] * qdown : -INFINITY;
        }
        __syncthreads();
        // online softmax: row t/8, 4 cells per thread, 8 threads per row (lanes 8r..8r+7 of a warp)
        {
            constexpr int PER = CH / 8;
            const int r = t >> 3, sub = t & 7;
            float x[PER], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) { x[j] = S.s[r][sub * PER + j]; mx = fmaxf(mx, x[j]); }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.s[r][sub * PER + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        // p.v: warp w owns dims [64w, 64w+64), which is int8 scale group w. The scale is folded into p relative to
        // the chunk's largest, times 2^14 (p' <= 2^14: its lo half stays out of FP16's subnormal range); the chunk's
        // sum is then added to the running one in FP32 with the factor taken back out
        {
            float vmax = 0.0f;
#pragma unroll
            for (int c = lane; c < CH; c += 32) vmax = fmaxf(vmax, S.vs[c][warp]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f, vdown = vmax * (1.0f / 16384.0f);
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < CH / 16; ++ks) {
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const float w0 = S.vs[cA][warp] * vup, w1 = S.vs[cA + 1][warp] * vup, w2 = S.vs[cB][warp] * vup,
                            w3 = S.vs[cB + 1][warp] * vup;
                const float p00 = S.s[gid][cA] * w0, p01 = S.s[gid][cA + 1] * w1;
                const float p10 = S.s[gid + 8][cA] * w0, p11 = S.s[gid + 8][cA + 1] * w1;
                const float p02 = S.s[gid][cB] * w2, p03 = S.s[gid][cB + 1] * w3;
                const float p12 = S.s[gid + 8][cB] * w2, p13 = S.s[gid + 8][cB + 1] * w3;
                uint32_t ah[4], al[4];
                ah[0] = pack_h2(p00, p01);
                ah[1] = pack_h2(p10, p11);
                ah[2] = pack_h2(p02, p03);
                ah[3] = pack_h2(p12, p13);
                {
                    const __half2* h = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h[0]); al[0] = pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h[1]); al[1] = pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h[2]); al[2] = pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h[3]); al[3] = pack_h2(p12 - f.x, p13 - f.y);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = warp * 64 + j * 8 + gid;
                    uint32_t b[2];
                    if constexpr (KV_MODE == 1) {
                        const uint32_t x0 = (uint8_t) S.v[cA][d] | ((uint32_t) (uint8_t) S.v[cA + 1][d] << 8);
                        const uint32_t x1 = (uint8_t) S.v[cB][d] | ((uint32_t) (uint8_t) S.v[cB + 1][d] << 8);
                        b[0] = i8x2_to_h2(x0);
                        b[1] = i8x2_to_h2(x1);
                    } else {
                        const __half2 h0 = __halves2half2(S.v[cA][d], S.v[cA + 1][d]);
                        const __half2 h1 = __halves2half2(S.v[cB][d], S.v[cB + 1][d]);
                        b[0] = *reinterpret_cast<const uint32_t*>(&h0);
                        b[1] = *reinterpret_cast<const uint32_t*>(&h1);
                    }
                    mma16816(tmp[j], ah, b);
#ifndef D1_NO_PLO
                    mma16816(tmp[j], al, b);
#endif
                }
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * vdown);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * vdown);
                acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * vdown);
                acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * vdown);
            }
        }
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = S.lsum[gid + 8];
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = warp * 64 + j * 8 + 2 * tig;
        *reinterpret_cast<float2*>(attn + (size_t) gid * HD + d) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
        if (gid + 8 < G)
            *reinterpret_cast<float2*>(attn + (size_t) (gid + 8) * HD + d) = make_float2(acc[j][2] * i1, acc[j][3] * i1);
    }
}

// ---- v2 (int8 KV): warp w owns dims [64w, 64w+64) for both q.k and p.v, which is also int8 scale group w. So a
// warp needs only its own 64-byte slice of each K and V row: it gathers it itself with cp.async into its own
// double-buffered stage while it computes the previous chunk, and q stays in registers. Only the q.k partial sums
// (one per dim group) cross warps, and they are added in a fixed order: the result is deterministic.
constexpr int CH2 = 32;

struct Smem2 {
    int8_t kv[2][4][2][CH2][64];   // stage, warp, K/V, cell, 64 dims in 16-byte pieces XOR-swizzled by the cell
    float sc[2][4][2][CH2];        // stage, warp, K/V scale of the cell for the warp's group
    float part[4][16][CH2 + 1];    // q.k per dim group
    float p[16][CH2 + 1];
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

__device__ __forceinline__ int swz(int cell, int byte) {   // byte offset of (cell, byte) in a stage slice
    return cell * 64 + ((((byte >> 4) ^ (cell >> 1)) & 3) << 4) + (byte & 15);
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
#if !STRATA_PA_SM80
    __trap();
#else
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if STRATA_PA_SM80
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void cp_async_wait1() {
#if STRATA_PA_SM80
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}

__global__ void __launch_bounds__(THREADS) prompt_attn_i8_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                 const int32_t* __restrict__ ids,
                                                                 const int32_t* __restrict__ steps, int n_kv_heads,
                                                                 int page_size, float scale_log2,
                                                                 float* __restrict__ attn, int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem2& S = *reinterpret_cast<Smem2*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int dim0 = warp * 64;

    // q: the power-of-two prescale over all 12 heads (as v1), then this warp's 64 dims as hi/lo A fragments
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    uint32_t qh[4][4], ql[4][4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = gid + (r & 1) * 8, col = dim0 + kk * 16 + 2 * tig + (r >> 1) * 8;
            float2 x = make_float2(0.f, 0.f);
            if (row < G) x = *reinterpret_cast<const float2*>(q + (size_t) row * HD + col);
            x.x *= qup;
            x.y *= qup;
            const __half2 hi = __floats2half2_rn(x.x, x.y);
            const float2 hf = __half22float2(hi);
            const __half2 lo = __floats2half2_rn(x.x - hf.x, x.y - hf.y);
            qh[kk][r] = *reinterpret_cast<const uint32_t*>(&hi);
            ql[kk][r] = *reinterpret_cast<const uint32_t*>(&lo);
        }
    }

    // the chunk pipeline: cells two chunks ahead, their pool rows one chunk ahead, the data (cp.async) one ahead
    const int n_chunks = (n + CH2 - 1) / CH2;
    auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return (page * n_kv_heads + kvh) * page_size + (cell % page_size);
    };
    auto issue = [&](long long r, int st, float& ksr, float& vsr) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
            const long long rr = __shfl_sync(0xffffffffu, r, cell);
            const bool ok = rr >= 0;
            const size_t off = ok ? (size_t) rr * HD + dim0 + pc * 16 : 0;
            cp_async16(&S.kv[st][warp][0][0][0] + swz(cell, pc * 16), p.k_q + off, ok);
            cp_async16(&S.kv[st][warp][1][0][0] + swz(cell, pc * 16), p.v_q + off, ok);
        }
        ksr = r >= 0 ? __half2float(__ushort_as_half(__ldg(p.k_scale + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
        vsr = r >= 0 ? __half2float(__ushort_as_half(__ldg(p.v_scale + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
    };
    float ksn, vsn;
    issue(row_of(cell_of(lane)), 0, ksn, vsn);
    cp_async_commit();
    S.sc[0][warp][0][lane] = ksn;
    S.sc[0][warp][1][lane] = vsn;
    long long r_next = row_of(cell_of(CH2 + lane));
    int cell_next2 = cell_of(2 * CH2 + lane);

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int st = ci & 1, c0 = ci * CH2;
        const bool more = ci + 1 < n_chunks;
        if (more) issue(r_next, st ^ 1, ksn, vsn);
        cp_async_commit();
        r_next = row_of(cell_next2);
        cell_next2 = cell_of((ci + 3) * CH2 + lane);
        cp_async_wait1();
        __syncwarp();
        const int8_t* K = &S.kv[st][warp][0][0][0];
        const int8_t* V = &S.kv[st][warp][1][0][0];
        // q.k over this warp's 64 dims, times the cell's K scale for this group
#pragma unroll
        for (int nt = 0; nt < CH2 / 8; ++nt) {
            float tg[4] = {0.f, 0.f, 0.f, 0.f};
            const int cell = nt * 8 + gid;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t b[2];
                b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell, kk * 16 + 2 * tig)));
                b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell, kk * 16 + 2 * tig + 8)));
                mma16816(tg, qh[kk], b);
                mma16816(tg, ql[kk], b);
            }
            const int c = nt * 8 + 2 * tig;
            const float s0 = S.sc[st][warp][0][c], s1 = S.sc[st][warp][0][c + 1];
            S.part[warp][gid][c] = tg[0] * s0;
            S.part[warp][gid][c + 1] = tg[1] * s1;
            S.part[warp][gid + 8][c] = tg[2] * s0;
            S.part[warp][gid + 8][c + 1] = tg[3] * s1;
        }
        __syncthreads();
        // online softmax over the four groups' sum (fixed order): row t/8, 4 cells per thread
        {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = c0 + c < n ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qdown
                                  : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        // p.v over this warp's 64 dims (as v1)
        {
            float vmax = S.sc[st][warp][1][lane];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f, vdown = vmax * (1.0f / 16384.0f);
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < CH2 / 16; ++ks) {
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const float w0 = S.sc[st][warp][1][cA] * vup, w1 = S.sc[st][warp][1][cA + 1] * vup,
                            w2 = S.sc[st][warp][1][cB] * vup, w3 = S.sc[st][warp][1][cB + 1] * vup;
                const float p00 = S.p[gid][cA] * w0, p01 = S.p[gid][cA + 1] * w1;
                const float p10 = S.p[gid + 8][cA] * w0, p11 = S.p[gid + 8][cA + 1] * w1;
                const float p02 = S.p[gid][cB] * w2, p03 = S.p[gid][cB + 1] * w3;
                const float p12 = S.p[gid + 8][cB] * w2, p13 = S.p[gid + 8][cB + 1] * w3;
                uint32_t ah[4], al[4];
                ah[0] = pack_h2(p00, p01);
                ah[1] = pack_h2(p10, p11);
                ah[2] = pack_h2(p02, p03);
                ah[3] = pack_h2(p12, p13);
                {
                    const __half2* h = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h[0]); al[0] = pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h[1]); al[1] = pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h[2]); al[2] = pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h[3]); al[3] = pack_h2(p12 - f.x, p13 - f.y);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = j * 8 + gid;
                    const uint32_t x0 = (uint8_t) V[swz(cA, d)] | ((uint32_t) (uint8_t) V[swz(cA + 1, d)] << 8);
                    const uint32_t x1 = (uint8_t) V[swz(cB, d)] | ((uint32_t) (uint8_t) V[swz(cB + 1, d)] << 8);
                    uint32_t b[2];
                    b[0] = i8x2_to_h2(x0);
                    b[1] = i8x2_to_h2(x1);
                    mma16816(tmp[j], ah, b);
                    mma16816(tmp[j], al, b);
                }
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * vdown);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * vdown);
                acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * vdown);
                acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * vdown);
            }
        }
        if (more) {
            S.sc[st ^ 1][warp][0][lane] = ksn;
            S.sc[st ^ 1][warp][1][lane] = vsn;
        }
        __syncwarp();
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = S.lsum[gid + 8];
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = dim0 + j * 8 + 2 * tig;
        *reinterpret_cast<float2*>(attn + (size_t) gid * HD + d) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
        if (gid + 8 < G)
            *reinterpret_cast<float2*>(attn + (size_t) (gid + 8) * HD + d) = make_float2(acc[j][2] * i1, acc[j][3] * i1);
    }
}

bool launch_i8(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
               const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static bool attr[64] = {};   // the shared-memory opt-in is per device (a layer split runs this on several)
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem2);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_i8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_i8_kernel<<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

template <int KV_MODE>
bool launch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
            const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static bool attr[64] = {};   // per device, as above
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem<KV_MODE>);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_kernel<KV_MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_kernel<KV_MODE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

// ---- prompt-batch identity attention (cuBLAS scores + block-online-softmax), FP16 pools only. ------------
#if !defined(__HIPCC__)
constexpr int PB_B = 1024;    // KV rows per block (the padded GEMM m)
constexpr int PB_TQ = 256;    // query tokens per GEMM tile

__device__ __forceinline__ uint32_t pb_pack2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__global__ void pb_repack_kernel(const float* __restrict__ q, uint16_t* __restrict__ qh, int64_t n4, int NH,
                                 int NKV, int G, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const int64_t row = i / (HD / 4), d4 = (int) (i % (HD / 4));
    const int64_t t = row / NH, h = row % NH;
    const float4 v = *reinterpret_cast<const float4*>(q + row * HD + d4 * 4);
    uint2 packed;
    packed.x = pb_pack2(v.x, v.y);
    packed.y = pb_pack2(v.z, v.w);
    uint16_t* dst = qh + (((size_t) (h / G) * (size_t) T + (size_t) t) * (size_t) G + (size_t) (h % G)) * HD + d4 * 4;
    *reinterpret_cast<uint2*>(dst) = packed;
}

__global__ void pb_gather_kernel(const uint16_t* __restrict__ pool, const int32_t* __restrict__ page_table,
                                 uint16_t* __restrict__ blk, int page_size, int n_kv, int b0, int bact) {
    const int i = blockIdx.x, kvh = blockIdx.y, tid = threadIdx.x;   // 32 threads, one uint4 (8 halves) each
    uint16_t* dst = blk + ((size_t) kvh * PB_B + (size_t) i) * HD + tid * 8;
    if (i >= bact) {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        return;
    }
    const int cell = b0 + i;
    const long long pg = (long long) page_table[cell / page_size];
    const long long row = (pg * n_kv + kvh) * page_size + (cell % page_size);
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(pool + row * HD + tid * 8);
}

__global__ void pb_fill_kernel(float* __restrict__ x, float v, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = v;
}

// One block per (query token, KV head) of the tile, all G heads of the KV head together: per head the block
// max/sum over this KV block from the GEMM scores (probabilities kept in shared memory), the running
// (m, l, acc) rescaled, then acc += p . V with each V element loaded once for all G heads. Thread = dimension.
template <int G>
__global__ void __launch_bounds__(HD) pb_attn_kernel(const float* __restrict__ scores, const uint16_t* __restrict__ vblk,
                                                     float* __restrict__ attn, float* __restrict__ mrows,
                                                     float* __restrict__ lrows, int NH, int NKV,
                                                     int64_t t0_global, int64_t tile_t0, int rows_max, int b0,
                                                     int bact, int bp) {
    __shared__ float sp[G][PB_B];
    __shared__ float red[8];
    __shared__ float s_bmax, s_bsum;
    const int t_local = blockIdx.x / NKV, kvh = blockIdx.x % NKV;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t pos = t0_global + tile_t0 + t_local;
    const float NEG = -FLT_MAX;
    float acc[G];
    #pragma unroll
    for (int g = 0; g < G; ++g)
        acc[g] = attn[((size_t) (tile_t0 + t_local) * NH + kvh * G + g) * HD + tid];
    for (int g = 0; g < G; ++g) {
        const float* srow = scores + ((size_t) kvh * rows_max + t_local * G + g) * PB_B;
        const int64_t ridx = (tile_t0 + t_local) * NH + kvh * G + g;
        float lm = NEG;
        for (int b = tid; b < bp; b += HD) {
            const float s = (b < bact && (int64_t) (b0 + b) <= pos) ? srow[b] : NEG;
            lm = fmaxf(lm, s);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, o));
        if (lane == 0) red[warp] = lm;
        __syncthreads();
        if (warp == 0) {
            float v = lane < 8 ? red[lane] : NEG;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
            if (lane == 0) s_bmax = v;
        }
        __syncthreads();
        if (s_bmax == NEG) {   // the whole block is masked out for this head: probabilities stay zero
            for (int b = tid; b < bp; b += HD) sp[g][b] = 0.0f;
            __syncthreads();
            continue;
        }
        const float m_old = mrows[ridx];
        const float m_new = fmaxf(m_old, s_bmax);
        const float rescale = (m_old == NEG) ? 0.0f : __expf(m_old - m_new);
        float ls = 0.0f;
        for (int b = tid; b < bp; b += HD) {
            const float p = (b < bact && (int64_t) (b0 + b) <= pos) ? __expf(srow[b] - m_new) : 0.0f;
            sp[g][b] = p;
            ls += p;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, o);
        if (lane == 0) red[warp] = ls;
        __syncthreads();
        if (warp == 0) {
            float v = lane < 8 ? red[lane] : 0.0f;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) s_bsum = v;
        }
        __syncthreads();
        if (tid == 0) {
            mrows[ridx] = m_new;
            lrows[ridx] = lrows[ridx] * rescale + s_bsum;
        }
        acc[g] *= rescale;
    }
    const uint16_t* vrows = vblk + (size_t) kvh * PB_B * HD;
    for (int b = 0; b < bact; ++b) {
        if ((int64_t) (b0 + b) > pos) break;
        const float v = __half2float(__ushort_as_half(vrows[(size_t) b * HD + tid]));
        #pragma unroll
        for (int g = 0; g < G; ++g) acc[g] = fmaf(sp[g][b], v, acc[g]);
    }
    #pragma unroll
    for (int g = 0; g < G; ++g)
        attn[((size_t) (tile_t0 + t_local) * NH + kvh * G + g) * HD + tid] = acc[g];
}

// PV-as-GEMM variant: one block per (token, head) turns this block's scores into FP16 probabilities and
// records the rescale factor for the running accumulator; the P.V product itself is a cuBLAS GEMM.
__global__ void __launch_bounds__(HD) pb_probs_kernel(const float* __restrict__ scores, uint16_t* __restrict__ pbuf,
                                                      float* __restrict__ mrows, float* __restrict__ lrows,
                                                      float* __restrict__ rbuf, int NH, int NKV, int G,
                                                      int64_t t0_global, int64_t tile_t0, int rows_max, int b0,
                                                      int bact, int bp) {
    __shared__ float red[8];
    __shared__ float s_bmax, s_bsum;
    const int t_local = blockIdx.x / NH, h = blockIdx.x % NH;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t pos = t0_global + tile_t0 + t_local;
    const int kvh = h / G, grow = t_local * G + (h % G);
    const float* srow = scores + ((size_t) kvh * rows_max + grow) * PB_B;
    uint16_t* prow = pbuf + ((size_t) kvh * rows_max + grow) * PB_B;
    const float NEG = -FLT_MAX;
    const int64_t ridx = (tile_t0 + t_local) * NH + h;
    float lm = NEG;
    for (int b = tid; b < bp; b += HD) {
        const float s = (b < bact && (int64_t) (b0 + b) <= pos) ? srow[b] : NEG;
        lm = fmaxf(lm, s);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, o));
    if (lane == 0) red[warp] = lm;
    __syncthreads();
    if (warp == 0) {
        float v = lane < 8 ? red[lane] : NEG;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) s_bmax = v;
    }
    __syncthreads();
    const float m_old = mrows[ridx];
    float m_new = m_old, rescale = 1.0f;
    if (s_bmax != NEG) {
        m_new = fmaxf(m_old, s_bmax);
        rescale = (m_old == NEG) ? 0.0f : __expf(m_old - m_new);
    }
    float ls = 0.0f;
    for (int b = tid; b < bp; b += HD) {
        const float p = (s_bmax != NEG && b < bact && (int64_t) (b0 + b) <= pos) ? __expf(srow[b] - m_new) : 0.0f;
        const __half hv = __float2half(p);
        prow[b] = *reinterpret_cast<const uint16_t*>(&hv);
        ls += p;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, o);
    if (lane == 0) red[warp] = ls;
    __syncthreads();
    if (warp == 0) {
        float v = lane < 8 ? red[lane] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) s_bsum = v;
    }
    __syncthreads();
    if (tid == 0) {
        mrows[ridx] = m_new;
        lrows[ridx] = lrows[ridx] * rescale + s_bsum;
        rbuf[ridx] = rescale;
    }
}

// attn[tile rows] = attn * rescale[row] + accblk[kvh][grow][d]  (the PV GEMM's partial product)
__global__ void pb_add_kernel(float* __restrict__ attn, const float* __restrict__ accblk,
                              const float* __restrict__ rbuf, int64_t n, int NH, int G, int64_t tile_t0,
                              int rows_max) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t row = i / HD, d = (int) (i % HD);   // row = t_local * NH + h
    const int64_t t_local = row / NH, h = row % NH;
    const int kvh = (int) (h / G), grow = (int) (t_local * G + (h % G));
    const int64_t ridx = (tile_t0 + t_local) * NH + h;
    float* ap = attn + ridx * HD + d;
    *ap = *ap * rbuf[ridx] + accblk[((size_t) kvh * rows_max + grow) * HD + d];
}

__global__ void pb_finalize_kernel(float* __restrict__ attn, const float* __restrict__ lrows, int64_t n, int NH) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float l = lrows[i / HD];
        attn[i] = l > 0.0f ? attn[i] / l : 0.0f;
    }
}
#endif  // !__HIPCC__

}  // namespace

bool qsa_prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    {   // sm_80 or newer (the MMA and cp.async above); an older card keeps the old kernel
        static int cc_major[64] = {};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
        if (cc_major[dev] == 0) {
            int major = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            cc_major[dev] = major;
        }
        if (cc_major[dev] < 8) return false;
    }
#if defined(__HIPCC__)
    return false;   // the tensor-core kernel is compiled out on AMD (its major version is not a CUDA sm)
#endif
    if (pools.k_q4 != nullptr || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids ||
        !steps || !pools.page_table)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (pools.k_q != nullptr && pools.v_q4 != nullptr) {   // hybrid K8V4: int8 K + dequantized-q4 V
        if (!pools.k_scale) return false;
        return launch<3>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (pools.k_q != nullptr) {
        if (!pools.v_q || !pools.k_scale || !pools.v_scale) return false;
        // STRATA_PROMPT_ATTN_V1=1 (debug): the first version, same accuracy, another summation order - the control
        // for how far the model amplifies an FP32-level change
        static const bool v1 = std::getenv("STRATA_PROMPT_ATTN_V1") != nullptr;
        if (v1) return launch<1>(q, pools, ids, steps, cap, s, attn, n_q, st);
        return launch_i8(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (!pools.k_pool || !pools.v_pool) return false;
    return launch<0>(q, pools, ids, steps, cap, s, attn, n_q, st);
}

bool qsa_prefill_attn_identity(const float* q, const QsaAttnPools& pools, const QsaShapes& s, int64_t pos0,
                               float* attn, int64_t T, void* stream) {
#if defined(__HIPCC__)
    (void) q; (void) pools; (void) s; (void) pos0; (void) attn; (void) T; (void) stream;
    return false;   // cuBLAS path is CUDA-only; the decode-attention batch serves other backends
#else
    if (T <= 0 || pos0 < 0 || !q || !attn || s.head_dim != HD || s.n_head_kv <= 0 ||
        s.n_head != s.n_head_kv * (s.n_head / s.n_head_kv) || !pools.k_pool || !pools.v_pool ||
        !pools.page_table || pools.k_q != nullptr || pools.v_q != nullptr || pools.k_q4 != nullptr ||
        pools.v_q4 != nullptr)
        return false;
    const int NH = (int) s.n_head, NKV = (int) s.n_head_kv, G = NH / NKV, page_size = (int) s.page_size;
    if ((G != 4 && G != 8) || NH != G * NKV) return false;   // the fused kernel's shared-memory probabilities
    {   // FP16 tensor-core GEMM needs Volta or newer
        static int cc_major[64] = {};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
        if (cc_major[dev] == 0) {
            int major = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            cc_major[dev] = major;
        }
        if (cc_major[dev] < 7) return false;
    }
    cudaStream_t st = (cudaStream_t) stream;
    const int64_t rows_max = (int64_t) PB_TQ * G;
    const size_t qh_bytes = (size_t) T * NH * HD * sizeof(uint16_t);
    const size_t blk_bytes = (size_t) NKV * PB_B * HD * sizeof(uint16_t);
    const size_t score_bytes = (size_t) NKV * rows_max * PB_B * sizeof(float);
    const size_t ml_bytes = (size_t) T * NH * sizeof(float);
    const size_t pv_bytes = (size_t) NKV * rows_max * PB_B * sizeof(uint16_t);
    const size_t accblk_bytes = (size_t) NKV * rows_max * HD * sizeof(float);
    uint16_t *qh = nullptr, *kblk = nullptr, *vblk = nullptr, *pbuf = nullptr;
    float *scores = nullptr, *mrows = nullptr, *lrows = nullptr, *accblk = nullptr, *rbuf = nullptr;
    const auto alloc = [&](void** p, size_t bytes) {
        return cudaMallocAsync(p, bytes, st) == cudaSuccess;
    };
    if (!alloc((void**) &qh, qh_bytes) || !alloc((void**) &kblk, blk_bytes) ||
        !alloc((void**) &vblk, blk_bytes) || !alloc((void**) &scores, score_bytes) ||
        !alloc((void**) &mrows, ml_bytes) || !alloc((void**) &lrows, ml_bytes) ||
        !alloc((void**) &pbuf, pv_bytes) || !alloc((void**) &accblk, accblk_bytes) ||
        !alloc((void**) &rbuf, ml_bytes)) {
        cudaFreeAsync(qh, st); cudaFreeAsync(kblk, st); cudaFreeAsync(vblk, st);
        cudaFreeAsync(scores, st); cudaFreeAsync(mrows, st); cudaFreeAsync(lrows, st);
        cudaFreeAsync(pbuf, st); cudaFreeAsync(accblk, st); cudaFreeAsync(rbuf, st);
        cudaGetLastError();
        return false;
    }
    struct FreeAll {
        uint16_t *qh, *kblk, *vblk, *pbuf; float *scores, *mrows, *lrows, *accblk, *rbuf; cudaStream_t st;
        ~FreeAll() { cudaFreeAsync(qh, st); cudaFreeAsync(kblk, st); cudaFreeAsync(vblk, st);
                     cudaFreeAsync(pbuf, st); cudaFreeAsync(scores, st); cudaFreeAsync(mrows, st);
                     cudaFreeAsync(lrows, st); cudaFreeAsync(accblk, st); cudaFreeAsync(rbuf, st); }
    } free_all{qh, kblk, vblk, pbuf, scores, mrows, lrows, accblk, rbuf, st};

    // One cuBLAS handle for the process; the first FP16 product of a process costs ~75 ms (kernel/algo load),
    // so it is paid here, once, on buffers this call already owns.
    static cublasHandle_t handle = nullptr;
    if (handle == nullptr) {
        if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "qsa_prefill_attn: cublasCreate failed\n"); std::exit(1); }
        void* ws = nullptr;
        if (cudaMalloc(&ws, 32u << 20) != cudaSuccess || cublasSetWorkspace(handle, ws, 32u << 20) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "qsa_prefill_attn: cuBLAS workspace failed\n"); std::exit(1);
        }
        cublasSetStream(handle, st);
        const float one = 1.0f, zero = 0.0f;
        if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, HD, &one, kblk, CUDA_R_16F, HD, qh, CUDA_R_16F,
                         HD, &zero, scores, CUDA_R_32F, PB_B, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "qsa_prefill_attn: cuBLAS warmup failed\n"); std::exit(1);
        }
    } else {
        cublasSetStream(handle, st);
    }

    cudaMemsetAsync(attn, 0, (size_t) T * NH * HD * sizeof(float), st);
    cudaMemsetAsync(lrows, 0, ml_bytes, st);
    const int64_t nrows = T * NH;
    pb_fill_kernel<<<(unsigned) ((nrows + 255) / 256), 256, 0, st>>>(mrows, -FLT_MAX, nrows);
    const int64_t n4 = (int64_t) T * NH * (HD / 4);
    pb_repack_kernel<<<(unsigned) ((n4 + 255) / 256), 256, 0, st>>>(q, qh, n4, NH, NKV, G, T);

    const float alpha = 1.0f / sqrtf((float) HD);
    const float beta = 0.0f;
    const int64_t total = pos0 + T;
    for (int64_t b0 = 0; b0 < total; b0 += PB_B) {
        const int bact = (int) std::min<int64_t>(PB_B, total - b0);
        const int bp = std::min(PB_B, ((bact + 15) / 16) * 16);
        pb_gather_kernel<<<dim3((unsigned) bp, (unsigned) NKV), 32, 0, st>>>(
            pools.k_pool, pools.page_table, kblk, page_size, NKV, (int) b0, bact);
        pb_gather_kernel<<<dim3((unsigned) bp, (unsigned) NKV), 32, 0, st>>>(
            pools.v_pool, pools.page_table, vblk, page_size, NKV, (int) b0, bact);
        for (int64_t tq0 = 0; tq0 < T; tq0 += PB_TQ) {
            const int tq = (int) std::min<int64_t>(PB_TQ, T - tq0);
            const int rows = tq * G;
            for (int kvh = 0; kvh < NKV; ++kvh) {
                const cublasStatus_t gs = cublasGemmEx(
                    handle, CUBLAS_OP_T, CUBLAS_OP_N, bp, rows, HD, &alpha,
                    kblk + (size_t) kvh * PB_B * HD, CUDA_R_16F, HD,
                    qh + ((size_t) kvh * (size_t) T + (size_t) tq0) * G * HD, CUDA_R_16F, HD,
                    &beta, scores + (size_t) kvh * rows_max * PB_B, CUDA_R_32F, PB_B,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (gs != CUBLAS_STATUS_SUCCESS) {
                    std::fprintf(stderr,
                                 "qsa_prefill_attn: cuBLAS GEMM failed (%d) m=%d n=%d k=%d kvh=%d T=%lld tq0=%lld\n",
                                 (int) gs, bp, rows, HD, kvh, (long long) T, (long long) tq0);
                    std::exit(1);
                }
            }
            // PV as a second GEMM (probs kernel + tensor-core P.V + rescale-add) unless
            // `MNTQ_QSA_PREFILL_PV=0` keeps the fused scalar-PV kernel.
            static const bool pv_gemm = [] {
                const char* v = std::getenv("MNTQ_QSA_PREFILL_PV");
                return v == nullptr || std::atoi(v) != 0;
            }();
            if (pv_gemm) {
                pb_probs_kernel<<<(unsigned) (tq * NH), HD, 0, st>>>(
                    scores, pbuf, mrows, lrows, rbuf, NH, NKV, G, pos0, tq0, (int) rows_max, (int) b0, bact, bp);
                const float one = 1.0f, zero = 0.0f;
                for (int kvh = 0; kvh < NKV; ++kvh) {
                    const cublasStatus_t gs = cublasGemmEx(
                        handle, CUBLAS_OP_N, CUBLAS_OP_N, HD, rows, bp, &one,
                        vblk + (size_t) kvh * PB_B * HD, CUDA_R_16F, HD,
                        pbuf + (size_t) kvh * rows_max * PB_B, CUDA_R_16F, PB_B,
                        &zero, accblk + (size_t) kvh * rows_max * HD, CUDA_R_32F, HD,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    if (gs != CUBLAS_STATUS_SUCCESS) {
                        std::fprintf(stderr, "qsa_prefill_attn: cuBLAS PV GEMM failed (%d)\n", (int) gs);
                        std::exit(1);
                    }
                }
                const int64_t nadd = (int64_t) tq * NH * HD;
                pb_add_kernel<<<(unsigned) ((nadd + 255) / 256), 256, 0, st>>>(
                    attn, accblk, rbuf, nadd, NH, G, tq0, (int) rows_max);
            } else if (G == 8) {
                pb_attn_kernel<8><<<(unsigned) (tq * NKV), HD, 0, st>>>(
                    scores, vblk, attn, mrows, lrows, NH, NKV, pos0, tq0, (int) rows_max, (int) b0, bact, bp);
            } else {
                pb_attn_kernel<4><<<(unsigned) (tq * NKV), HD, 0, st>>>(
                    scores, vblk, attn, mrows, lrows, NH, NKV, pos0, tq0, (int) rows_max, (int) b0, bact, bp);
            }
        }
    }
    pb_finalize_kernel<<<(unsigned) (((int64_t) T * NH * HD + 255) / 256), 256, 0, st>>>(attn, lrows,
                                                                                         (int64_t) T * NH * HD, NH);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prefill_attn: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#endif  // !__HIPCC__
}

}  // namespace strata::kernels

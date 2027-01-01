// src/kernels/cuda/qsa_decode_attn.cu - see include/strata/kernels/qsa_decode_attn.hpp.
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int HD = 256;          // head_dim
// query heads per KV head: 12 for the real qwen4exp geometry (24 / 2), 8 for qwen35moe's plain GQA (16 / 2).
// `G` is a TEMPLATE argument of the kernels below because the per-chunk query tile lives in shared memory.
constexpr int CHUNK = 64;        // cells per block
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// 8 consecutive values of one cell's key or value row for KV head `kvh`, dimensions [d0, d0+8).
// Per-format bodies; `load8` below is the KV_MODE dispatcher. value=false is the K side, true the V side.
__device__ __forceinline__ void load8_f16(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const uint16_t* base = (value ? p.v_pool : p.k_pool) + row * HD + d0;
    const uint4 raw = *reinterpret_cast<const uint4*>(base);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}
__device__ __forceinline__ void load8_q8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const int8_t* codes = (value ? p.v_q : p.k_q) + row * HD + d0;
    const uint16_t sbits = (value ? p.v_scale : p.k_scale)[row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP];
    const float sc = __half2float(__ushort_as_half(sbits));
    const uint2 raw = *reinterpret_cast<const uint2*>(codes);
    const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = (float) c[j] * sc;
}
__device__ __forceinline__ void load8_q4(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
    const int b = d0 / QK4_0;
    const int rem = d0 % QK4_0;
    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>((value ? p.v_q4 : p.k_q4) + row * bytes_per_head) + b;
    const float d = __half2float(__ushort_as_half(blk->d));
    const int j = (rem == 0 || rem == 16) ? 0 : 8;
    const uint8_t* bytes = blk->qs + j;
    if (rem < 16) {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] & 0x0F) - 8) * d;
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] >> 4) - 8) * d;
    }
}
template <int KV_MODE>
__device__ __forceinline__ void load8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    if constexpr (KV_MODE == 0) load8_f16(p, value, row, d0, out);
    else if constexpr (KV_MODE == 1) load8_q8(p, value, row, d0, out);
    else if constexpr (KV_MODE == 3) {
        // hybrid K8V4: both sides are defined - K unrotated INT8, V rotated Q4_0 - so a value=true call
        // reads the Q4_0 pool instead of dereferencing the null v_q (no call site does today; PR review)
        if (value) load8_q4(p, value, row, d0, out);
        else load8_q8(p, value, row, d0, out);
    } else load8_q4(p, value, row, d0, out);
}

template <int KV_MODE, int G>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                             const int32_t* __restrict__ ids,
                                                             const int32_t* __restrict__ step, int n_kv_heads,
                                                             int page_size, float scale, float* __restrict__ part_acc,
                                                             float* __restrict__ part_m, float* __restrict__ part_l,
                                                             int n_chunks, int cap = 0, long long scratch_stride = 0) {
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads
    __shared__ float sp[G][CHUNK];                // scores, then probabilities
    __shared__ long long srow[CHUNK];             // pool row of each cell (page, kv head, slot)
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here) {
            if (lane < G) sp[lane][c] = -FLT_MAX;
            continue;
        }
        float k8[8];
        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            s = warp_sum(s);
            if (lane == 0) sp[h][c] = s * scale;
        }
    }
    __syncthreads();
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here) ? __expf(b - m) : 0.0f;
        sp[h][lane] = ea;
        sp[h][lane + 32] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    // values: thread t owns dimension t for all 12 heads.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    for (int c = 0; c < n_here; ++c) {
        float v;
        if constexpr (KV_MODE == 0) {
            v = __half2float(__ushort_as_half(p.v_pool[srow[c] * HD + t]));
        } else if constexpr (KV_MODE == 1) {
            const float sc = __half2float(__ushort_as_half(p.v_scale[srow[c] * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
            v = (float) p.v_q[srow[c] * HD + t] * sc;
        } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
            constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
            const int b = t / QK4_0;
            const int rem = t % QK4_0;
            const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + srow[c] * bytes_per_head) + b;
            const float d = __half2float(__ushort_as_half(blk->d));
            const int j = rem < 16 ? rem : (rem - 16);
            const uint8_t byte = blk->qs[j];
            const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
            v = (float) nibble * d;
        }
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

template <int G>
__global__ void __launch_bounds__(HD) attn_merge_kernel(const float* __restrict__ part_acc,
                                                        const float* __restrict__ part_m,
                                                        const float* __restrict__ part_l, int n_chunks,
                                                        float* __restrict__ attn, long long scratch_stride = 0,
                                                        float* __restrict__ out_m = nullptr,
                                                        float* __restrict__ out_l = nullptr) {
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    const int h = blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    float M = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, part_m[(kvh * n_chunks + c) * G + hl]);
    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const int slot = kvh * n_chunks + c;
        const float m = part_m[slot * G + hl];
        if (m == -FLT_MAX) continue;
        const float w = __expf(m - M);
        L = fmaf(part_l[slot * G + hl], w, L);
        acc = fmaf(part_acc[((size_t) slot * G + hl) * HD + d], w, acc);
    }
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
    if (out_m != nullptr && d == 0) {
        const size_t o = ((size_t) blockIdx.y * gridDim.x + h) * 2;
        out_m[o] = M;
        out_l[o] = L;
    }
}

// ---- Tier-1 port: STRATA_ATTN_DAILY (upstream Strata, MIT; PR #540 / the Daily's decode attention) ----
// The pre75 chunk kernel + merge_v2, bit for bit the kernels above (same operands, same order by construction:
// reduce-scatter scores with warp_sum's pairing, cell-major probabilities, four-cell value fold in ascending
// cell order, merge bounded by the live width). Adapted to this file's pools (no PDL, no fp8/storage modes):
// load_v1 uses this file's own V expressions, and the upstream page>=0 mask is kept (a masked cell got weight 0
// and score -FLT_MAX upstream; the kernel above reads its row unmasked).
template <int GG> __device__ __forceinline__ void fold_cell(float (&acc)[GG], const float* w, float v) {
    const float4* w4 = reinterpret_cast<const float4*>(w);
    if constexpr (GG == 12) {
        const float4 w0 = w4[0], w1 = w4[1], w2 = w4[2];
        acc[0] = fmaf(w0.x, v, acc[0]);  acc[1] = fmaf(w0.y, v, acc[1]);
        acc[2] = fmaf(w0.z, v, acc[2]);  acc[3] = fmaf(w0.w, v, acc[3]);
        acc[4] = fmaf(w1.x, v, acc[4]);  acc[5] = fmaf(w1.y, v, acc[5]);
        acc[6] = fmaf(w1.z, v, acc[6]);  acc[7] = fmaf(w1.w, v, acc[7]);
        acc[8] = fmaf(w2.x, v, acc[8]);  acc[9] = fmaf(w2.y, v, acc[9]);
        acc[10] = fmaf(w2.z, v, acc[10]); acc[11] = fmaf(w2.w, v, acc[11]);
        return;
    }
#pragma unroll
    for (int i = 0; i < GG / 4; ++i) {
        const float4 x = w4[i];
        acc[4 * i + 0] = fmaf(x.x, v, acc[4 * i + 0]);
        acc[4 * i + 1] = fmaf(x.y, v, acc[4 * i + 1]);
        acc[4 * i + 2] = fmaf(x.z, v, acc[4 * i + 2]);
        acc[4 * i + 3] = fmaf(x.w, v, acc[4 * i + 3]);
    }
}
// The G heads' lane sums (part[G..15] zero), reduce-scattered with warp_sum's pairing order (xor 16, 8, 4, 2, 1):
// lane l ends holding head head_of_lane(l); every output adds the same two operands at every level as warp_sum.
template <int P_SZ> __device__ __forceinline__ float reduce_heads(const float (&part)[P_SZ], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        const float p_lo = part[i];
        const float p_hi = (i + 8 < P_SZ) ? part[i + 8] : 0.0f;
        r8[i] = (hi ? p_hi : p_lo) + __shfl_xor_sync(0xffffffffu, hi ? p_lo : p_hi, 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}
__device__ __forceinline__ int head_of_lane_daily(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}
// One V element of pool row `row`, dimension `d`, per KV format (this file's value-loop expressions).
template <int KV_MODE>
__device__ __forceinline__ float load_v1_daily(const QsaAttnPools& p, long long row, int d) {
    if constexpr (KV_MODE == 0) {
        return __half2float(__ushort_as_half(p.v_pool[row * HD + d]));
    } else if constexpr (KV_MODE == 1) {
        const float sc = __half2float(__ushort_as_half(p.v_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]));
        return (float) p.v_q[row * HD + d] * sc;
    } else {   // modes 2 and 3: V is rotated Q4_0
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const float dd = __half2float(__ushort_as_half(blk->d));
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = blk->qs[j];
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * dd;
    }
}

template <int KV_MODE, int G>
__global__ void __launch_bounds__(THREADS, 4) attn_chunk_kernel_pre75_daily(const float* q, QsaAttnPools p,
                                                                           const int32_t* __restrict__ ids,
                                                                           const int32_t* __restrict__ step,
                                                                           int n_kv_heads, int page_size, float scale,
                                                                           float* __restrict__ part_acc,
                                                                           float* __restrict__ part_m,
                                                                           float* __restrict__ part_l, int n_chunks,
                                                                           int cap = 0, long long scratch_stride = 0) {
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];
    __shared__ float sp[G][CHUNK];
    __shared__ long long srow[CHUNK];
    float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq[0][0]);   // cell-major probabilities, sharing sq
    static_assert(CHUNK * G <= G * HD, "spt must fit in sq");
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    // scores: NC=2 cells per step, the lane's q slice read once for both (the Daily's form).
    constexpr int NC = 2;
    const int hd = head_of_lane_daily(lane);
    auto score_pass = [&](int i_base) {
        int cc[NC];
        bool all_ok = true;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + WARPS * (i_base + j);
            all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
        }
        if (all_ok) {
            float kk[NC][8];
#pragma unroll
            for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
            float pp[NC][G];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                               kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const float sj = reduce_heads<G>(pp[j], lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
            }
        } else {
            for (int k = 0; k < NC; ++k) {
                const int c = cc[k];
                if (c >= n_here || srow[c] < 0) {
                    if (lane < G) sp[lane][c] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
                float part[G];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                    part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
                const float s = reduce_heads<G>(part, lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
            }
        }
    };
    for (int i = 0; i < CHUNK / WARPS; i += NC) score_pass(i);
    __syncthreads();
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    const auto fold = [&](int c, float v) { fold_cell<G>(acc, spt[c], v); };
    int c = 0;
    if (c + 4 <= n_here) {
        long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) >= 0) {
            float v0 = load_v1_daily<KV_MODE>(p, r0, t), v1 = load_v1_daily<KV_MODE>(p, r1, t);
            float v2 = load_v1_daily<KV_MODE>(p, r2, t), v3 = load_v1_daily<KV_MODE>(p, r3, t);
            for (; c + 8 <= n_here; c += 4) {
                const long long nr0 = srow[c + 4], nr1 = srow[c + 5], nr2 = srow[c + 6], nr3 = srow[c + 7];
                if ((nr0 | nr1 | nr2 | nr3) < 0) break;
                const float nv0 = load_v1_daily<KV_MODE>(p, nr0, t), nv1 = load_v1_daily<KV_MODE>(p, nr1, t);
                const float nv2 = load_v1_daily<KV_MODE>(p, nr2, t), nv3 = load_v1_daily<KV_MODE>(p, nr3, t);
                fold(c, v0); fold(c + 1, v1); fold(c + 2, v2); fold(c + 3, v3);
                v0 = nv0; v1 = nv1; v2 = nv2; v3 = nv3;
            }
            fold(c, v0); fold(c + 1, v1); fold(c + 2, v2); fold(c + 3, v3);
            c += 4;
        }
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;
        fold(c, load_v1_daily<KV_MODE>(p, srow[c], t));
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

// attn_merge_kernel's arithmetic in the same chunk order, bounded by the live width and with U chunks'
// loads issued together (upstream merge_v2; bitwise the same output).
template <int G, int U, bool TAIL>
__device__ __forceinline__ void merge_max_block_daily(const float* pm, int c0, int n_act, float& M) {
    float mm[U];
#pragma unroll
    for (int u = 0; u < U; ++u) mm[u] = (!TAIL || c0 + u < n_act) ? pm[(size_t) (c0 + u) * G] : -FLT_MAX;
#pragma unroll
    for (int u = 0; u < U; ++u)
        if (!TAIL || c0 + u < n_act) M = fmaxf(M, mm[u]);
}
template <int G, int U, bool TAIL>
__device__ __forceinline__ void merge_sum_block_daily(const float* pm, const float* pl, const float* pa, int c0,
                                                      int n_act, float M, float& L, float& acc) {
    float mm[U], ll[U], aa[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const bool in = !TAIL || c0 + u < n_act;
        mm[u] = in ? pm[(size_t) (c0 + u) * G] : -FLT_MAX;
        ll[u] = in ? pl[(size_t) (c0 + u) * G] : 0.0f;
        aa[u] = in ? pa[(size_t) (c0 + u) * G * HD] : 0.0f;
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const float w = __expf(mm[u] - M);
        const float L_next = fmaf(ll[u], w, L);
        const float acc_next = fmaf(aa[u], w, acc);
        const bool live = !(mm[u] == -FLT_MAX);
        L = live ? L_next : L;
        acc = live ? acc_next : acc;
    }
}
template <int G, int U = 16>
__global__ void __launch_bounds__(HD) attn_merge_v2_daily_kernel(const float* part_acc_, const float* part_m_,
                                                                 const float* part_l_, int n_chunks,
                                                                 const int32_t* steps_, float* attn_,
                                                                 long long scratch_stride = 0,
                                                                 float* __restrict__ out_m = nullptr,
                                                                 float* __restrict__ out_l = nullptr) {
    const float* part_acc = part_acc_;
    const float* part_m = part_m_;
    const float* part_l = part_l_;
    const int32_t* steps = steps_;
    float* attn = attn_;
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    const int width = steps[(size_t) blockIdx.y * kStepCount + kStepWidth];
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK + 1) : 0;
    const int h = blockIdx.x;
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    const size_t base = (size_t) kvh * (size_t) n_chunks * G + (size_t) hl;
    const float* pm = part_m + base;
    const float* pl = part_l + base;
    const float* pa = part_acc + base * HD + (size_t) d;
    const int n_full = n_act - n_act % U;
    float M = -FLT_MAX;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_max_block_daily<G, U, false>(pm, c0, n_act, M);
    if (n_full < n_act) merge_max_block_daily<G, U, true>(pm, n_full, n_act, M);
    float L = 0.0f, acc = 0.0f;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_sum_block_daily<G, U, false>(pm, pl, pa, c0, n_act, M, L, acc);
    if (n_full < n_act) merge_sum_block_daily<G, U, true>(pm, pl, pa, n_full, n_act, M, L, acc);
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
    if (out_m != nullptr && d == 0) {
        const size_t o = ((size_t) blockIdx.y * gridDim.x + h) * 2;
        out_m[o] = M;
        out_l[o] = L;
    }
}

// STRATA_ATTN_DAILY=1 runs the Daily pair on every CUDA card; =0 (anything but "1") keeps the kernels above.
// Unset: on for sm_86 (upstream's nv_defaults sm_86 table; STRATA_SM86_PERF=0 turns the table off) - measured
// on this RTX 3070: bit-identical output (256/256), decode neutral, prefill +5% (tier1_bench.py daily arms).
inline bool daily_attn_on() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_ATTN_DAILY");
        if (v == nullptr) return -1;
        return v[0] == '1' && v[1] == '\0' ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    const char* perf = std::getenv("STRATA_SM86_PERF");
    if (perf != nullptr && perf[0] == '0') return false;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes (sm_86)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && maj == 8 && mnr == 6 ? 2 : 1;
    }
    return per_dev[dev] == 2;
}

// THE LAUNCH PAIR, INSTANTIATED PER GEOMETRY.  `gqa` is the only part of the launch that is not a constant:
// the chunk grid and the merge grid both follow `cap`/`n_head`, and the query tile follows the template `G`.
template <int KV_MODE>
void launch_attn_gqa(int gqa, const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                     const QsaShapes& s, int64_t cap, int n_q, long long stride, float* part_acc, float* part_m,
                     float* part_l, int n_chunks, float* attn, cudaStream_t st, float* out_m = nullptr,
                     float* out_l = nullptr) {
    const int n_kv_heads = (int) s.n_head_kv, page_size = (int) s.page_size, n_head = (int) s.n_head;
    const dim3 grid((unsigned) n_chunks, (unsigned) n_kv_heads, (unsigned) n_q);
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 merge((unsigned) n_head, (unsigned) n_q);
    // 8 = qwen35moe's plain GQA (16 q-heads / 2 kv-heads), 12 = the real qwen4exp geometry (24 / 2).
#define STRATA_ATTN_G(GQA)                                                                                     \
    do {                                                                                                       \
        if (daily_attn_on()) {                                                                                 \
            attn_chunk_kernel_pre75_daily<KV_MODE, GQA><<<grid, THREADS, 0, st>>>(                             \
                q, pools, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks,         \
                (int) cap, stride);                                                                            \
            attn_merge_v2_daily_kernel<GQA><<<merge, HD, 0, st>>>(part_acc, part_m, part_l, n_chunks, step,    \
                                                                    attn, stride, out_m, out_l);               \
        } else {                                                                                               \
            attn_chunk_kernel<KV_MODE, GQA><<<grid, THREADS, 0, st>>>(q, pools, ids, step, n_kv_heads,         \
                                                                      page_size, scale, part_acc, part_m,      \
                                                                      part_l, n_chunks, (int) cap, stride);    \
            attn_merge_kernel<GQA><<<merge, HD, 0, st>>>(part_acc, part_m, part_l, n_chunks, attn, stride, out_m, out_l); \
        }                                                                                                      \
    } while (0)
    if (gqa == 8) STRATA_ATTN_G(8);
    else STRATA_ATTN_G(12);
#undef STRATA_ATTN_G
}

}  // namespace

void qsa_decode_attn_batch_ml(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                              int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                              float* ml) {
    if (n_q <= 0) return;
    const int gqa = (int) (s.n_head / s.n_head_kv);
    if (s.head_dim != HD || s.n_head != (int64_t) gqa * s.n_head_kv || (gqa != 8 && gqa != 12) || cap <= 0 ||
        !scratch || !ids || !steps || !pools.page_table || n_q > 65535) {
        std::fprintf(stderr, "qsa_decode_attn_batch: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr && pools.v_q4 != nullptr ? 3
                        : (pools.k_q != nullptr ? 1 : 0));
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    // per query: [acc: n_chunks*n_head*HD][m: n_chunks*n_head][l: n_chunks*n_head], all offsets from one stride
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    cudaStream_t st = (cudaStream_t) stream;
    float* out_m = ml != nullptr ? ml : nullptr;
    float* out_l = ml != nullptr ? ml + 1 : nullptr;   // interleaved [m, l] pairs: out_l points at l of pair 0,
                                                       // the merge kernels stride by 2 from there
    if (kv_mode == 3) launch_attn_gqa<3>(gqa, q, pools, ids, steps, s, cap, (int) n_q, stride, part_acc, part_m, part_l, n_chunks, attn, st, out_m, out_l);
    else if (kv_mode == 2) launch_attn_gqa<2>(gqa, q, pools, ids, steps, s, cap, (int) n_q, stride, part_acc, part_m, part_l, n_chunks, attn, st, out_m, out_l);
    else if (kv_mode == 1) launch_attn_gqa<1>(gqa, q, pools, ids, steps, s, cap, (int) n_q, stride, part_acc, part_m, part_l, n_chunks, attn, st, out_m, out_l);
    else launch_attn_gqa<0>(gqa, q, pools, ids, steps, s, cap, (int) n_q, stride, part_acc, part_m, part_l, n_chunks, attn, st, out_m, out_l);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    qsa_decode_attn_batch_ml(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream, nullptr);
}

uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) {
    const int64_t chunks = (cap + CHUNK - 1) / CHUNK;
    return (uint64_t) chunks * (uint64_t) s.n_head * (HD + 2) + 64;
}

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream) {
    const int gqa = (int) (s.n_head / s.n_head_kv);
    if (s.head_dim != HD || s.n_head != (int64_t) gqa * s.n_head_kv || (gqa != 8 && gqa != 12) || cap <= 0 ||
        !scratch || !ids || !step || !pools.page_table) {
        std::fprintf(stderr, "qsa_decode_attn: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr && pools.v_q4 != nullptr ? 3
                        : (pools.k_q != nullptr ? 1 : 0));
    if (kv_mode == 3 ? (!pools.k_scale || !pools.v_q4)
                     : (kv_mode == 2 ? (!pools.v_q4) : (kv_mode == 1 ? (!pools.v_q || !pools.k_scale || !pools.v_scale)
                                                                     : (!pools.k_pool || !pools.v_pool)))) {
        std::fprintf(stderr, "qsa_decode_attn: incomplete KV pools\n");
        std::exit(1);
    }
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    cudaStream_t st = (cudaStream_t) stream;
    if (kv_mode == 3) launch_attn_gqa<3>(gqa, q, pools, ids, step, s, cap, 1, 0, part_acc, part_m, part_l, n_chunks, attn, st);
    else if (kv_mode == 2) launch_attn_gqa<2>(gqa, q, pools, ids, step, s, cap, 1, 0, part_acc, part_m, part_l, n_chunks, attn, st);
    else if (kv_mode == 1) launch_attn_gqa<1>(gqa, q, pools, ids, step, s, cap, 1, 0, part_acc, part_m, part_l, n_chunks, attn, st);
    else launch_attn_gqa<0>(gqa, q, pools, ids, step, s, cap, 1, 0, part_acc, part_m, part_l, n_chunks, attn, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace strata::kernels

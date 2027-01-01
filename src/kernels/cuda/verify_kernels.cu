// src/kernels/cuda/verify_kernels.cu - see include/strata/kernels/verify_kernels.hpp.
//
// The per-token arithmetic of every kernel here is transcribed from its single-token original (fused_gdn.cu,
// elementwise.cu) with the same operation order, so a verify window reproduces plain decode bit for bit.
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include "strata/kernels/f16_bits.hpp"

#include <cfloat>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int S = 128;          // GDN state size
constexpr int RG = 4;
constexpr int RPG = S / RG;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

__global__ void __launch_bounds__(S) gdn_conv_l2_multi_kernel(const float* __restrict__ hist,
                                                              const float* __restrict__ qkv,
                                                              const float* __restrict__ w, float* __restrict__ h,
                                                              int C, int qk_heads, float eps, int t_begin) {
    __shared__ float part[S / 32];
    const int t = t_begin + blockIdx.y;
    const int c = blockIdx.x * S + threadIdx.x;
    // the window of token t: [hist0, hist1, hist2, x_0, ..., x_t], its last four entries
    float win[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = t + j;          // index into [hist(3) | x...]
        win[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    const float v0 = win[0], v1 = win[1], v2 = win[2], x = qkv[(size_t) t * C + c];
    float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    float y = sum / (1.0f + __expf(-sum));
    if ((int) blockIdx.x < qk_heads) {
        float sq = y * y;
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h[(size_t) t * C + c] = y;
}

__global__ void gdn_conv_commit_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int C,
                                       const int32_t* __restrict__ n_keep) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int n = *n_keep;
    if (n <= 0) return;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;          // the last three of [hist(3) | x_0..x_{n-1}]
        seq[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    hist[c * 3] = seq[0];
    hist[c * 3 + 1] = seq[1];
    hist[c * 3 + 2] = seq[2];
}

// One block covers AB_TILE tokens (blockIdx.y), so the accumulator stays a fixed 8 registers however wide the
// window (kVerifyMaxT) is.  Each token's arithmetic - the block-wide lane split, the shuffle reduce, the gate/beta
// formula - is unchanged, so a window still reproduces plain decode bit for bit.
constexpr int AB_TILE = 8;

__global__ void __launch_bounds__(256) gdn_ab_multi_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                           const uint16_t* __restrict__ wb,
                                                           const float* __restrict__ dt,
                                                           const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                           float* __restrict__ beta, int n, int h_v, int T) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    const int t0 = blockIdx.y * AB_TILE;
    const int tn = min(AB_TILE, T - t0);
    if (tn <= 0) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
    float acc[AB_TILE];
#pragma unroll
    for (int t = 0; t < AB_TILE; ++t) acc[t] = 0.0f;
    for (int j = lane; j < n / 8; j += 32) {
        const uint4 wv = __ldg(w4 + j);
#pragma unroll
        for (int t = 0; t < AB_TILE; ++t) {
            if (t >= tn) break;
            const float* xt = x + (size_t) (t0 + t) * n;
            const float4 xa = *reinterpret_cast<const float4*>(xt + j * 8);
            const float4 xb = *reinterpret_cast<const float4*>(xt + j * 8 + 4);
            float a = acc[t];
            a = fmaf(__uint_as_float(wv.x << 16), xa.x, a); a = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, a);
            a = fmaf(__uint_as_float(wv.y << 16), xa.z, a); a = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, a);
            a = fmaf(__uint_as_float(wv.z << 16), xb.x, a); a = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, a);
            a = fmaf(__uint_as_float(wv.w << 16), xb.z, a); a = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, a);
            acc[t] = a;
        }
    }
#pragma unroll
    for (int t = 0; t < AB_TILE; ++t) {
        if (t >= tn) break;
        float a = acc[t];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane != 0) continue;
        const int tt = t0 + t;
        if (is_beta) {
            beta[(size_t) tt * h_v + r] = 1.0f / (1.0f + __expf(-a));
        } else {
            const float v = a + dt[r];
            const float sp = v > 20.0f ? v : log1pf(__expf(v));
            gate[(size_t) tt * h_v + r] = sp * ssm_a[r];
        }
    }
}

// Wide K-burst GDN alpha/beta kernel (strata-relic v0.3.0, upstream Strata #11831, MIT): stages
// 8*256=2048 floats of X per sync across 4 tokens (bank-conflict-free xor-4 float4 SMEM, 100%
// coalesced global loads) and prefetches 8 BF16 uint4 weight chunks per warp in parallel before
// __syncthreads(). Preserves the exact lane-order fmaf chain and warp butterfly of
// gdn_ab_multi_kernel above (0-ULP bit-exact).
__global__ void __launch_bounds__(256) gdn_ab_wide_kburst_kernel(
    const float* __restrict__ x, const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
    const float* __restrict__ dt, const float* __restrict__ ssm_a, float* __restrict__ gate,
    float* __restrict__ beta, int n, int h_v, int T) {
    constexpr int BM = 8;
    constexpr int BN = 4;
    constexpr int K_CHUNKS = 8;
    __shared__ float4 sX[K_CHUNKS][BN][2][32];   // 32 KiB static SMEM

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0 .. 7 (1 output row per warp)
    const int lane = tid & 31;
    const int r0 = (int) blockIdx.x * BM;
    const int t0 = (int) blockIdx.y * BN;
    const int total_rows = 2 * h_v;
    const int row = r0 + warp;
    const bool valid_row = row < total_rows;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? (row - h_v) : row;
    const uint4* const w_ptr = valid_row
        ? reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * (size_t) n)
        : nullptr;

    const int n_chunks = n >> 8;
    const int lane_b = lane ^ 4;
    float acc[BN];
#pragma unroll
    for (int it = 0; it < BN; ++it) acc[it] = 0.0f;

    for (int j0 = 0; j0 < n_chunks; j0 += K_CHUNKS) {
        const int kc = min(K_CHUNKS, n_chunks - j0);
        const int tot_f4 = kc * BN * 64;
        for (int idx = tid; idx < tot_f4; idx += 256) {
            const int f4 = idx & 63;
            const int rem = idx >> 6;
            const int bt = rem & (BN - 1);
            const int c = rem >> 2;
            const int tg = t0 + bt;
            const size_t k0 = (size_t) (j0 + c) << 8;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (tg < T) {
                v = __ldg(reinterpret_cast<const float4*>(x + (size_t) tg * (size_t) n + k0) + f4);
            }
            sX[c][bt][f4 & 1][(f4 >> 1) ^ ((f4 & 1) << 2)] = v;
        }
        uint4 wbuf[K_CHUNKS];
#pragma unroll
        for (int c = 0; c < K_CHUNKS; ++c) {
            if (c < kc && w_ptr != nullptr) {
                wbuf[c] = __ldg(w_ptr + (((size_t) (j0 + c) << 5) + (size_t) lane));
            } else {
                wbuf[c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

#pragma unroll
        for (int c = 0; c < K_CHUNKS; ++c) {
            if (c >= kc) break;
            const uint4 wv = wbuf[c];
            const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
            const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
            const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
            const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
            for (int it = 0; it < BN; ++it) {
                const float4 xa = sX[c][it][0][lane];
                const float4 xb = sX[c][it][1][lane_b];
                float a = acc[it];
                a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
                a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
                a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
                a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
                acc[it] = a;
            }
        }
        if (j0 + K_CHUNKS < n_chunks) __syncthreads();
    }

    if (!valid_row) return;
    const float dt_r = is_beta ? 0.0f : dt[r];
    const float sa_r = is_beta ? 0.0f : ssm_a[r];
#pragma unroll
    for (int it = 0; it < BN; ++it) {
        const int tg = t0 + it;
        if (tg >= T) break;
        float a = acc[it];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) {
            if (is_beta) {
                beta[(size_t) tg * (size_t) h_v + r] = 1.0f / (1.0f + __expf(-a));
            } else {
                const float v = a + dt_r;
                const float sp = v > 20.0f ? v : log1pf(__expf(v));
                gate[(size_t) tg * (size_t) h_v + r] = sp * sa_r;
            }
        }
    }
}

__global__ void __launch_bounds__(S * RG) gdn_step_norm_multi_kernel(float* __restrict__ state,
                                                                     const float* __restrict__ hbuf, int C,
                                                                     const float* __restrict__ gate,
                                                                     const float* __restrict__ beta,
                                                                     const float* __restrict__ z,
                                                                     const float* __restrict__ gamma, float eps,
                                                                     float* __restrict__ y, int h_k, int h_v, int T,
                                                                     const int32_t* __restrict__ n_keep, int t_out_begin,
                                                                     bool silu_gate) {
    __shared__ float sk[S], sq[S];
    __shared__ float red[RG][S];
    __shared__ float wsum[S * RG / 32];
    const int head = blockIdx.x;
    const int col = threadIdx.x;
    const int rg = threadIdx.y;
    const int tid = rg * S + col;
    const int qh = head % h_k;
    const int qk = S * h_k;             // q at [0, qk), k at [qk, 2qk), v at [2qk, ...)
    const int value_dim = S * h_v;
    const int n = n_keep ? *n_keep : T;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        __syncthreads();                // the previous token is done with sk/sq/red/wsum
        if (tid < S) { sk[tid] = ht[qk + qh * S + tid]; sq[tid] = ht[qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][col] = kv;
        __syncthreads();
        const float kv_col = red[0][col] + red[1][col] + red[2][col] + red[3][col];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red[0][col] + red[1][col] + red[2][col] + red[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        if (t < t_out_begin) continue;   // a replayed token: its state update is needed, its output is not
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * value_dim + head * S + col];
            const float g = 1.0f / (1.0f + __expf(-zz));
            y[(size_t) t * value_dim + head * S + col] = oc * scale * gamma[col] * (silu_gate ? zz * g : g);
        }
    }
    if (n_keep != nullptr && n > 0) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
    }
}

// Split-norm variant (the prefill path's D-2 shape, parametric geometry): the recurrence with value columns
// split over CB-wide blocks writes the pre-norm output, and `gdn_out_norm_multi_kernel` applies the RMS norm
// and gate in its own launch - the fused kernel's per-token norm syncs and warp sums leave the step. Per
// column the arithmetic and its order are the fused kernel's (red[0]+...+red[3], the same warp sums), so the
// result is bit-identical; what changes is only which launch computes the norm.
constexpr int CB = 32, NCB = S / CB;
__global__ void __launch_bounds__(CB * RG) gdn_step_cols_multi_kernel(float* __restrict__ state,
                                                                      const float* __restrict__ hbuf, int C,
                                                                      const float* __restrict__ gate,
                                                                      const float* __restrict__ beta,
                                                                      float* __restrict__ oc_out, int h_k, int h_v,
                                                                      int T, const int32_t* __restrict__ n_keep,
                                                                      int t_out_begin) {
    __shared__ float sk[S], sq[S], red[RG][CB];
    const int head = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    const int qh = head % h_k;
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const int n = n_keep ? *n_keep : T;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
    #pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        __syncthreads();
        if (tid < S) { sq[tid] = ht[qh * S + tid]; sk[tid] = ht[qk + qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
        #pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][c] = kv;
        __syncthreads();
        const float kv_col = red[0][c] + red[1][c] + red[2][c] + red[3][c];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
        #pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][c] = o;
        __syncthreads();
        if (rg == 0 && t >= t_out_begin)
            oc_out[(size_t) t * value_dim + head * S + col] =
                (red[0][c] + red[1][c] + red[2][c] + red[3][c]) * rsqrtf((float) S);
    }
    if (n_keep != nullptr && n > 0) {
        #pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
    }
}

__global__ void __launch_bounds__(S) gdn_out_norm_multi_kernel(const float* __restrict__ z,
                                                              const float* __restrict__ gamma, float eps,
                                                              float* __restrict__ y, int h_v, bool silu_gate,
                                                              int t_begin) {
    __shared__ float wsum[S / 32];
    const int64_t t = t_begin + blockIdx.x;
    const int head = blockIdx.y, col = threadIdx.x;
    const size_t at = (size_t) t * h_v * S + (size_t) head * S + col;
    const float oc = y[at];
    float sp = oc * oc;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor_sync(0xffffffffu, sp, o);
    if ((col & 31) == 0) wsum[col >> 5] = sp;
    __syncthreads();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float zz = z[(size_t) t * h_v * S + head * S + col];
    const float g = 1.0f / (1.0f + __expf(-zz));
    y[at] = oc * rsqrtf(ss / (float) S + eps) * gamma[col] * (silu_gate ? zz * g : g);
}

// ---- tree verification: one node's conv / recurrence step along its own ancestor chain (see the header).
__device__ __forceinline__ int tree_path(const int32_t* __restrict__ parent, int node, int* path) {
    int len = 0;
    for (int n = node; n >= 0 && len < 32; n = parent[n]) path[len++] = n;
    for (int i = 0, j = len - 1; i < j; ++i, --j) { const int t = path[i]; path[i] = path[j]; path[j] = t; }
    return len;
}

__global__ void __launch_bounds__(S) gdn_conv_tree_all_kernel(const float* __restrict__ hist,
                                                               const float* __restrict__ qkv,
                                                               const float* __restrict__ w, float* __restrict__ h,
                                                               int C, int qk_heads, float eps,
                                                               const int32_t* __restrict__ parent, int node_begin) {
    const int node = node_begin + (int) blockIdx.y;
    __shared__ float part[S / 32];
    const int c = blockIdx.x * S + threadIdx.x;
    const int p1 = parent[node];
    const int p2 = p1 >= 0 ? parent[p1] : -1;
    const int p3 = p2 >= 0 ? parent[p2] : -1;
    // the window [x_{t-3}, x_{t-2}, x_{t-1}]: ancestors where the path has them, the committed history before it
    float v0, v1, v2;
    if (p3 >= 0) v0 = qkv[(size_t) p3 * C + c];
    else if (p2 >= 0) v0 = hist[c * 3 + 2];
    else if (p1 >= 0) v0 = hist[c * 3 + 1];
    else v0 = hist[c * 3 + 0];
    if (p2 >= 0) v1 = qkv[(size_t) p2 * C + c];
    else if (p1 >= 0) v1 = hist[c * 3 + 2];
    else v1 = hist[c * 3 + 1];
    if (p1 >= 0) v2 = qkv[(size_t) p1 * C + c];
    else v2 = hist[c * 3 + 2];
    const float x = qkv[(size_t) node * C + c];
    float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    float y = sum / (1.0f + __expf(-sum));
    if ((int) blockIdx.x < qk_heads) {
        float sq = y * y;
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h[(size_t) node * C + c] = y;
}

__global__ void __launch_bounds__(S * RG) gdn_step_tree_all_kernel(const float* __restrict__ state,
                                                                   const float* __restrict__ hbuf, int C,
                                                                   const float* __restrict__ gate,
                                                                   const float* __restrict__ beta,
                                                                   const float* __restrict__ z,
                                                                   const float* __restrict__ gamma, float eps,
                                                                   float* __restrict__ y, int h_k, int h_v,
                                                                   const int32_t* __restrict__ parent,
                                                                   int node_begin, int node_end,
                                                                   bool silu_gate) {
    __shared__ float sk[S], sq[S];
    __shared__ float red[RG][S];
    __shared__ float wsum[S * RG / 32];
    const int head = blockIdx.x;
    const int col = threadIdx.x;
    const int rg = threadIdx.y;
    const int tid = rg * S + col;
    const int qh = head % h_k;
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    float s[RPG];
    const float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
    auto load_state = [&]() {
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    };
    // one recurrence step for token t (multi kernel's arithmetic verbatim); write_out adds the norm + y write
    auto step = [&](int t, bool write_out) {
        const float* ht = hbuf + (size_t) t * C;
        __syncthreads();
        if (tid < S) { sk[tid] = ht[qk + qh * S + tid]; sq[tid] = ht[qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][col] = kv;
        __syncthreads();
        const float kv_col = red[0][col] + red[1][col] + red[2][col] + red[3][col];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][col] = o;
        __syncthreads();
        if (!write_out) return;   // a replayed ancestor: its state update is needed, its output is not
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red[0][col] + red[1][col] + red[2][col] + red[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * value_dim + head * S + col];
            const float g2 = 1.0f / (1.0f + __expf(-zz));
            y[((size_t) t * h_v + head) * S + col] = oc * scale * gamma[col] * (silu_gate ? zz * g2 : g2);
        }
    };
    int prev = -2;
    for (int node = node_begin; node < node_end; ++node) {
        const int p = parent[node];
        if (p != prev) {   // not a continuation of the previous row: reload and replay root..parent
            load_state();
            if (p >= 0) {
                int path[32];
                const int len = tree_path(parent, p, path);
                for (int i = 0; i < len; ++i) step(path[i], false);
            }
        }
        step(node, true);
        prev = node;
    }
}

__global__ void tree_hist_set_kernel(float* __restrict__ hist_all, const float* __restrict__ hist_root,
                                     const int32_t* __restrict__ parent, int node, int64_t hs) {
    const int p = parent[node];
    const float* src = p >= 0 ? hist_all + (size_t) p * hs : hist_root;
    float* dst = hist_all + (size_t) node * hs;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < hs; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}

// One block per (node, query head): thread d owns dimension d (hd <= blockDim.x here: 256).  Online softmax
// over the ancestor chain (root first, matching a linear window's accumulation order along the path).
__global__ void __launch_bounds__(256) tree_attn_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                                       const float* __restrict__ v, const int32_t* __restrict__ parent,
                                                       int node_base, int n_head, int n_kv, int hd,
                                                       float* __restrict__ attn, float* __restrict__ ml) {
    __shared__ int anc[32];
    __shared__ float sred[256];
    const int node = node_base + (int) blockIdx.x / n_head;   // global row id (parent[] is global)
    const int local = (int) blockIdx.x / n_head;              // row within the group (q/attn/ml buffers)
    const int head = blockIdx.x % n_head;
    const int kvh = head / (n_head / n_kv);
    const int d = threadIdx.x;
    int len = 0;
    if (d == 0) len = tree_path(parent, node, anc);
    __syncthreads();
    // tree_path ran on thread 0 only; every thread needs len
    __shared__ int slen;
    if (d == 0) slen = len;
    __syncthreads();
    len = slen;
    const float scale = rsqrtf((float) hd);
    const float qv = d < hd ? q[((size_t) local * n_head + head) * hd + d] : 0.0f;
    float m = -FLT_MAX, l = 0.0f, acc = 0.0f;
    for (int i = 0; i < len; ++i) {
        const int a = anc[i];
        // through the pool's FP16 rounding: linear attention reads these rows back from the fp16 pool,
        // so the intra-tree scores must see the same values (bare fp32 here cost ~1e-3 at the first QSA)
        const float kv = d < hd ? f32_from_f16(f16_from_f32(k[((size_t) a * n_kv + kvh) * hd + d])) : 0.0f;
        sred[d] = qv * kv;
        __syncthreads();
#pragma unroll
        for (int off = 128; off > 0; off >>= 1) {
            if (d < (unsigned) off) sred[d] += sred[d + off];
            __syncthreads();
        }
        const float sc = sred[0] * scale;
        const float nm = fmaxf(m, sc);
        const float w_old = m == -FLT_MAX ? 0.0f : __expf(m - nm);
        const float w_new = __expf(sc - nm);
        const float vv = d < hd ? f32_from_f16(f16_from_f32(v[((size_t) a * n_kv + kvh) * hd + d])) : 0.0f;
        l = l * w_old + w_new;
        acc = acc * w_old + w_new * vv;
        m = nm;
        __syncthreads();
    }
    if (d < hd) attn[((size_t) local * n_head + head) * hd + d] = l > 0.0f ? acc / l : 0.0f;
    if (d == 0) {
        ml[((size_t) local * n_head + head) * 2 + 0] = m;
        ml[((size_t) local * n_head + head) * 2 + 1] = l;
    }
}

__global__ void __launch_bounds__(256) tree_attn_merge_kernel(const float* __restrict__ attn_prior,
                                                             const float* __restrict__ ml_prior,
                                                             const float* __restrict__ attn_tree,
                                                             const float* __restrict__ ml_tree, int hd,
                                                             float* __restrict__ out) {
    const int i = blockIdx.x;   // (query, head)
    const int d = threadIdx.x;
    if (d >= hd) return;
    const float mp = ml_prior[(size_t) i * 2 + 0], lp = ml_prior[(size_t) i * 2 + 1];
    const float mt = ml_tree[(size_t) i * 2 + 0], lt = ml_tree[(size_t) i * 2 + 1];
    const float M = fmaxf(mp, mt);
    if (M == -FLT_MAX) { out[(size_t) i * hd + d] = 0.0f; return; }
    const float wp = lp > 0.0f ? __expf(mp - M) : 0.0f;
    const float wt = lt > 0.0f ? __expf(mt - M) : 0.0f;
    const float L = lp * wp + lt * wt;
    const float num = lp * wp * attn_prior[(size_t) i * hd + d] + lt * wt * attn_tree[(size_t) i * hd + d];
    out[(size_t) i * hd + d] = L > 0.0f ? num / L : 0.0f;
}

__global__ void embedding_gather_dev_kernel(const uint8_t* __restrict__ codes, const float* __restrict__ scales,
                                            const float* __restrict__ offsets, const int32_t* __restrict__ tokens,
                                            int64_t n, int code_bits, int code_bias, int group_elems,
                                            unsigned long long row_codes, unsigned long long row_groups,
                                            float* __restrict__ out) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned long long token = (unsigned long long) tokens[t];
    const uint8_t* c = codes + token * row_codes;
    const float* sc = scales + token * row_groups;
    const float* of = offsets ? offsets + token * row_groups : nullptr;
    const int per_byte = 8 / code_bits;
    const unsigned mask = (1u << code_bits) - 1u;
    const int code = (c[i / per_byte] >> ((i % per_byte) * code_bits)) & mask;
    const int64_t group = i / group_elems;
    const float product = __fmul_rn((float) (code + code_bias), sc[group]);
    out[(size_t) t * n + i] = __fadd_rn(product, of ? of[group] : 0.0f);
}

__global__ void broadcast_streams_kernel(const float* __restrict__ x, float* __restrict__ R, int64_t n, int hc) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    R[(size_t) t * n * hc + i] = x[(size_t) t * n + i % n];
}

__global__ void copy_indexed_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t stride,
                                    const int32_t* __restrict__ index, int64_t n) {
    const int idx = *index;
    if (idx < 0) return;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[(size_t) idx * stride + i];
}

__global__ void fetch_blobs_kernel(const unsigned long long* __restrict__ src, const int32_t* __restrict__ n,
                                   uint4* __restrict__ dst, long long per) {
    const long long total = (long long) *n * per;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long k = i / per, off = i - k * per;
        dst[i] = ((const uint4*) src[k])[off];
    }
}

__global__ void rebase_ptrs_kernel(unsigned long long* ptr, const int32_t* n, unsigned long long base, long long bytes) {
    const int k = threadIdx.x;
    if (k < *n) ptr[k] = base + (unsigned long long) k * (unsigned long long) bytes;
}

__global__ void add_streams_broadcast_kernel(const float* __restrict__ h, const float* __restrict__ e,
                                             float* __restrict__ R, int64_t n, int hc) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    R[(size_t) t * n * hc + i] = h[(size_t) t * n * hc + i] + e[(size_t) t * n + i % n];
}

__global__ void ident_hits_kernel(const int32_t* __restrict__ ids, int n, int32_t* __restrict__ slot,
                                  int32_t* __restrict__ dst, int32_t* __restrict__ count) {
    const int i = threadIdx.x;
    if (i < n) { slot[i] = ids[i]; dst[i] = i; }
    if (i == 0) *count = n;
}

// E = the widest element the row size divides into (16, 4 or 1 bytes): a Q6_K head row of 2560 values is 2100 bytes
template<typename E>
__global__ void gather_rows_kernel(const E* __restrict__ src, long long row_e, const int32_t* __restrict__ ids,
                                   long long n, E* __restrict__ dst) {
    const long long total = n * row_e;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long) gridDim.x * blockDim.x) {
        const long long r = i / row_e, o = i - r * row_e;
        dst[i] = src[(long long) ids[r] * row_e + o];
    }
}

__global__ void map_ids_kernel(int32_t* ids, const int32_t* __restrict__ table, int n) {
    const int i = threadIdx.x;
    if (i < n) ids[i] = table[ids[i]];
}

__global__ void row_top_prob_kernel(const float* __restrict__ logits, int n_vocab, const int32_t* __restrict__ ids,
                                    float* __restrict__ probs) {
    __shared__ float part[32];
    const int t = blockIdx.x;
    const float* l = logits + (size_t) t * n_vocab;
    const float m = l[ids[t]];
    float s = 0.0f;
    for (int i = threadIdx.x; i < n_vocab; i += blockDim.x) s += __expf(l[i] - m);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (int) (blockDim.x >> 5); ++w) tot += part[w];
        probs[t] = 1.0f / tot;
    }
}

__global__ void mtp_select_kernel(const float* __restrict__ R_src, int64_t stride, const int32_t* __restrict__ ids,
                                  const int32_t* __restrict__ row_dev, float* __restrict__ R_dst,
                                  int32_t* __restrict__ tok_dst, int32_t* out, int j, const float* probs, float* out_p) {
    const int row = *row_dev;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < stride; i += (int64_t) gridDim.x * blockDim.x)
        R_dst[i] = R_src[(size_t) row * stride + i];
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int32_t tok = ids[row];
        *tok_dst = tok;
        if (out != nullptr) ((volatile int32_t*) out)[j] = tok;
        if (probs != nullptr && out_p != nullptr) ((volatile float*) out_p)[j] = probs[row];
    }
}

__global__ void dense_steps_kernel(const int32_t* __restrict__ cells, int n, int32_t* __restrict__ steps) {
    const int i = threadIdx.x;
    if (i >= n) return;
    const int c = cells[i];
    steps[i * 4 + 0] = c;
    steps[i * 4 + 1] = c + 1;
    steps[i * 4 + 2] = (c + 1) / 4;
    steps[i * 4 + 3] = c + 1;
}

}  // namespace

void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream) {
    if (cap <= 0) return;
    if (blob_bytes % 16 != 0) { std::fprintf(stderr, "fetch_blobs: blob size must be a multiple of 16\n"); std::exit(1); }
    fetch_blobs_kernel<<<48 * 8, 256, 0, (cudaStream_t) stream>>>(src, n, (uint4*) dst, (long long) (blob_bytes / 16));
    check("fetch_blobs");
}

void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream) {
    rebase_ptrs_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(ptr, n, (unsigned long long) base, (long long) blob_bytes);
    check("rebase_ptrs");
}

void add_streams_broadcast(const float* h, const float* e, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    add_streams_broadcast_kernel<<<dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok), 256, 0,
                                   (cudaStream_t) stream>>>(h, e, R, n_embd, hc);
    check("add_streams_broadcast");
}

void ident_hits(const int32_t* ids, int n, int32_t* slot, int32_t* dst, int32_t* count, void* stream) {
    if (n < 1 || n > 1024) { std::fprintf(stderr, "ident_hits: n out of range\n"); std::exit(1); }
    ident_hits_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(ids, n, slot, dst, count);
    check("ident_hits");
}

void mtp_select(const float* R_src, int64_t R_stride, const int32_t* ids, const int32_t* row_dev, float* R_dst,
                int32_t* tok_dst, int32_t* out, int j, void* stream, const float* probs, float* out_p) {
    mtp_select_kernel<<<16, 256, 0, (cudaStream_t) stream>>>(R_src, R_stride, ids, row_dev, R_dst, tok_dst, out, j,
                                                             probs, out_p);
    check("mtp_select");
}

void gather_rows(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int64_t n, uint8_t* dst, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    if (row_bytes % 16 == 0)
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>((const uint4*) src, row_bytes / 16, ids, n, (uint4*) dst);
    else if (row_bytes % 4 == 0)
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>((const uint32_t*) src, row_bytes / 4, ids, n, (uint32_t*) dst);
    else
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>(src, row_bytes, ids, n, dst);
    check("gather_rows");
}

void map_ids(int32_t* ids, const int32_t* table, int n, void* stream) {
    map_ids_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(ids, table, n);
    check("map_ids");
}

void row_top_prob(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* stream) {
    row_top_prob_kernel<<<n_rows, 1024, 0, (cudaStream_t) stream>>>(logits, n_vocab, ids, probs);
    check("row_top_prob");
}

namespace {
__global__ void window_ids_kernel(int32_t* steps, int window, int32_t* ids, long long stride) {
    const int q = blockIdx.y;
    int32_t* st = steps + q * 4;
    const int n_kv = st[1];
    const int start = n_kv > window ? n_kv - window : 0;
    const int width = n_kv - start;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x)
        ids[q * stride + j] = start + j;
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) st[3] = width;
}
}  // namespace

void window_ids(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, void* stream) {
    window_ids_kernel<<<dim3(8, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(steps, window, ids, (long long) ids_stride);
    check("window_ids");
}

void dense_steps(const int32_t* cells, int n, int32_t* steps, void* stream) {
    dense_steps_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(cells, n, steps);
    check("dense_steps");
}

void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, float eps, int n_tok, void* stream, int t_begin) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || n_tok < 1 || n_tok > kVerifyMaxT) {
        std::fprintf(stderr, "gdn_conv_l2_multi: invalid arguments\n");
        std::exit(1);
    }
    gdn_conv_l2_multi_kernel<<<dim3((unsigned) (channels / S), (unsigned) n_tok), S, 0, (cudaStream_t) stream>>>(
        history, qkv, conv_w, h, channels, qk_heads, eps, t_begin);
    check("gdn_conv_l2_multi");
}

void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream) {
    gdn_conv_commit_kernel<<<(unsigned) ((channels + 255) / 256), 256, 0, (cudaStream_t) stream>>>(history, qkv,
                                                                                                 channels, n_keep);
    check("gdn_conv_commit");
}

void gdn_ab_multi(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream) {
    if (n_embd % 8 != 0 || n_tok < 1 || n_tok > kVerifyMaxT) {
        std::fprintf(stderr, "gdn_ab_multi: invalid arguments\n");
        std::exit(1);
    }
    // strata-relic v0.3.0 (upstream #11831, MIT): STRATA_GDN_AB_KBURST=1 on sm_86 widens the K-burst
    // kernel to T=4..8 at the q4_lite shape (n_embd 2048, h_v 32, 16-byte aligned inputs); T>8 takes
    // it whenever n_embd % 256 == 0. Bit-exact vs gdn_ab_multi_kernel (same chains) - measured in
    // docs/UPSTREAM_PORTS.md before any default is considered.
    {
        static const bool requested = [] {
            const char* v = std::getenv("STRATA_GDN_AB_KBURST");
            return v && v[0] == '1';
        }();
        if (requested && (n_embd & 255) == 0) {
            bool sm86 = false;
            {
                static thread_local int seen_dev = -1;
                static thread_local bool seen_sm86 = false;
                int dev = 0, maj = 0, minor = 0;
                if (cudaGetDevice(&dev) == cudaSuccess) {
                    if (dev != seen_dev) {
                        seen_sm86 = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                                    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                                    maj == 8 && minor == 6;
                        seen_dev = dev;
                    }
                    sm86 = seen_sm86;
                }
            }
            const bool aligned16 = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) &&
                                   ((reinterpret_cast<uintptr_t>(w_alpha) & 15u) == 0) &&
                                   ((reinterpret_cast<uintptr_t>(w_beta) & 15u) == 0);
            const bool narrow = n_tok >= 4 && n_tok <= 8 && n_embd == 2048 && h_v == 32 && aligned16;
            if (sm86 && (n_tok > 8 || narrow)) {
                const dim3 grid((unsigned) ((2 * h_v + 7) / 8), (unsigned) ((n_tok + 3) / 4));
                gdn_ab_wide_kburst_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
                    x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
                check("gdn_ab_wide_kburst");
                return;
            }
        }
    }
    gdn_ab_multi_kernel<<<dim3((unsigned) ((2 * h_v + 7) / 8), (unsigned) ((n_tok + AB_TILE - 1) / AB_TILE)), 256, 0,
                          (cudaStream_t) stream>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
    check("gdn_ab_multi");
}

void gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                         const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                         const int32_t* n_keep, bool silu_gate, void* stream, int t_out_begin) {
    if (!state || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k || n_tok < 1 ||
        n_tok > kVerifyMaxT) {
        std::fprintf(stderr, "gdn_step_norm_multi: invalid arguments\n");
        std::exit(1);
    }
    gdn_step_norm_multi_kernel<<<(unsigned) h_v, dim3(S, RG), 0, (cudaStream_t) stream>>>(
        state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, silu_gate);
    check("gdn_step_norm_multi");
}

void gdn_step_norm_split_multi(float* state, const float* h, int conv_channels, const float* gate,
                               const float* beta, const float* z, const float* gamma, float eps, float* y,
                               int h_k, int h_v, int n_tok, const int32_t* n_keep, bool silu_gate, void* stream,
                               int t_out_begin) {
    if (!state || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k || n_tok < 1 ||
        n_tok > kVerifyMaxT) {
        std::fprintf(stderr, "gdn_step_norm_split_multi: invalid arguments\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    gdn_step_cols_multi_kernel<<<(unsigned) (h_v * NCB), dim3(CB, RG), 0, st>>>(
        state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
    check("gdn_step_cols_multi");
    const int n_out = n_tok - t_out_begin;
    if (n_out > 0)
        gdn_out_norm_multi_kernel<<<dim3((unsigned) n_out, (unsigned) h_v), S, 0, st>>>(
            z, gamma, eps, y, h_v, silu_gate, t_out_begin);
    check("gdn_out_norm_multi");
}

void gdn_conv_tree_all(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, float eps, const int32_t* parent, int node_begin, int n_nodes, void* stream) {
    if (!history || !qkv || !conv_w || !h || !parent || channels % S != 0 || node_begin < 0 || n_nodes < 1) {
        std::fprintf(stderr, "gdn_conv_tree_all: invalid arguments\n");
        std::exit(1);
    }
    gdn_conv_tree_all_kernel<<<dim3((unsigned) (channels / S), (unsigned) n_nodes), S, 0, (cudaStream_t) stream>>>(
        history, qkv, conv_w, h, channels, qk_heads, eps, parent, node_begin);
    check("gdn_conv_tree_all");
}

void gdn_step_tree_all(const float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                       const float* z, const float* gamma, float eps, float* y, int h_k, int h_v,
                       const int32_t* parent, int node_begin, int node_end, bool silu_gate, void* stream) {
    if (!state || !h || !gate || !beta || !z || !gamma || !y || !parent || h_k <= 0 || h_v % h_k ||
        node_begin < 0 || node_end <= node_begin) {
        std::fprintf(stderr, "gdn_step_tree_all: invalid arguments\n");
        std::exit(1);
    }
    gdn_step_tree_all_kernel<<<(unsigned) h_v, dim3(S, RG), 0, (cudaStream_t) stream>>>(
        state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, parent, node_begin, node_end, silu_gate);
    check("gdn_step_tree_all");
}

void tree_hist_set(float* hist_all, const float* hist_root, const int32_t* parent, int node, int64_t hs, void* stream) {
    if (!hist_all || !hist_root || !parent || node < 0 || hs <= 0) {
        std::fprintf(stderr, "tree_hist_set: invalid arguments\n");
        std::exit(1);
    }
    tree_hist_set_kernel<<<(unsigned) std::min<int64_t>((hs + 255) / 256, 1024), 256, 0, (cudaStream_t) stream>>>(
        hist_all, hist_root, parent, node, hs);
    check("tree_hist_set");
}

void tree_attn(const float* q, const float* k, const float* v, const int32_t* parent, int node_base, int n_nodes,
               int n_head, int n_kv, int hd, float* attn, float* ml, void* stream) {
    if (!q || !k || !v || !parent || !attn || !ml || n_nodes < 1 || node_base < 0 || n_head <= 0 || n_kv <= 0 ||
        n_head % n_kv || hd < 1 || hd > 256) {
        std::fprintf(stderr, "tree_attn: invalid arguments\n");
        std::exit(1);
    }
    tree_attn_kernel<<<(unsigned) (n_nodes * n_head), 256, 0, (cudaStream_t) stream>>>(
        q, k, v, parent, node_base, n_head, n_kv, hd, attn, ml);
    check("tree_attn");
}

void tree_attn_merge(const float* attn_prior, const float* ml_prior, const float* attn_tree, const float* ml_tree,
                     int n_qheads, int hd, float* out, void* stream) {
    if (!attn_prior || !ml_prior || !attn_tree || !ml_tree || !out || n_qheads < 1 || hd < 1 || hd > 256) {
        std::fprintf(stderr, "tree_attn_merge: invalid arguments\n");
        std::exit(1);
    }
    tree_attn_merge_kernel<<<(unsigned) n_qheads, 256, 0, (cudaStream_t) stream>>>(
        attn_prior, ml_prior, attn_tree, ml_tree, hd, out);
    check("tree_attn_merge");
}

namespace {
__global__ void wait_flag_ge_kernel(const volatile uint32_t* flag, uint32_t value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    while (*flag < value) {}   // Pascal (sm_6x) has no __nanosleep: a plain spin
#else
    while (*flag < value) __nanosleep(100);
#endif
    __threadfence_system();
}
}  // namespace

namespace {
__global__ void resident_plan_kernel(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                     int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
                                     long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
                                     uint32_t ring) {
    // one thread: at most kVerifyMaxT * 10 entries, the host's exact loop
    for (int i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= n_expert || res[e] < 0) { *skip = 0; return; }
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    int groups = 0, entries = 0;
    for (int i0 = 0; i0 < n; ++i0) {
        bool first = true;
        for (int j = 0; j < i0; ++j) if (ids[j] == ids[i0]) { first = false; break; }
        if (!first) continue;
        const int32_t slot = res[ids[i0]];
        ptr[groups] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[groups] = entries;
        for (int i = i0; i < n; ++i)
            if (ids[i] == ids[i0]) {
                // an entry belongs to i0's group when its first occurrence is i0: the same expert id
                dst[entries] = i;
                tok[entries] = i / k;
                ++entries;
            }
        ++groups;
    }
    start[groups] = entries;
    start2[0] = entries;
    counts[0] = groups;
    counts[1] = entries;
    counts[2] = 0;
    __threadfence();
    *skip = ring;
}
__global__ void wait_flag_ge_or_kernel(const volatile uint32_t* flag, uint32_t value, const volatile uint32_t* skip) {
    if (*skip == value) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    while (*flag < value) {}   // Pascal (sm_6x) has no __nanosleep: a plain spin
#else
    while (*flag < value) __nanosleep(100);
#endif
    __threadfence_system();
}
__global__ void copy_i32_unless_kernel(int32_t* __restrict__ dst, const volatile int32_t* src, int n,
                                       const uint32_t* skip, uint32_t value) {
    if (*skip == value) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
__global__ void copy_or_zero_kernel(float4* __restrict__ dst, const volatile float4* src, long long n4,
                                    const uint32_t* skip, uint32_t value) {
    const bool zero = *skip == value;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (long long) gridDim.x * blockDim.x)
        dst[i] = zero ? make_float4(0.f, 0.f, 0.f, 0.f) : const_cast<const float4*>(src)[i];
}
// ---- fused 256/8 route + all-resident plan (upstream Strata route_and_plan_256x8, skip/ring contract) ----
// topk_256x8_warp is route_topk<256,8>'s arithmetic verbatim (native_router.cu): same warp argmax order and
// tie-break, same expf(sel-top0) warp-sum renormalisation, so ids/weights are bitwise the unfused calls'.
__device__ __forceinline__ int32_t topk_256x8_warp(const float* __restrict__ logits,
                                                    int32_t* __restrict__ ids,
                                                    float* __restrict__ weights) {
    const int lane = threadIdx.x;
    float values[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = logits[lane + i * 32];
        values[i] = __isnanf(v) ? -3.402823466e+38f : v;
    }
    float sel_logit = -3.402823466e+38f;
    float top0_logit = -3.402823466e+38f;
    int32_t sel_eid = -1;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if (rank == 0) top0_logit = best;
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (lane + i * 32 == expert) values[i] = -INFINITY;
            }
        }
        if (rank == lane) { sel_logit = best; sel_eid = expert; }
    }
    const float w_raw = (lane < 8) ? expf(sel_logit - top0_logit) : 0.0f;
    float selected_sum = w_raw;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, mask, 32);
    selected_sum = fmaxf(selected_sum, 6.103515625e-5f);
    if (lane < 8) {
        ids[lane] = sel_eid;
        weights[lane] = w_raw / selected_sum;
    }
    return sel_eid;
}

__global__ void __launch_bounds__(32) route_and_plan_256x8_t1_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
    const int32_t* __restrict__ res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* __restrict__ pl, long long capx, uint32_t* skip, uint32_t ring) {
    const int lane = threadIdx.x;
    const int32_t eid = topk_256x8_warp(logits, ids, weights);
    const int32_t slot = (lane < 8 && eid >= 0 && eid < 256) ? res[eid] : -1;
    if (__any_sync(0xffffffffu, lane < 8 && slot < 0)) {
        if (lane == 0) { pl[0] = 0; pl[1] = 0; pl[2] = 0; *skip = 0; }
        return;
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    if (lane < 8) {
        ptr[lane] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[lane] = lane;
        dst[lane] = lane;
        tok[lane] = 0;
    }
    if (lane == 0) {
        start[8] = 8;
        start2[0] = 8;
        counts[0] = 8;
        counts[1] = 8;
        counts[2] = 0;
        __threadfence();
        *skip = ring;
    }
}

__global__ void __launch_bounds__(128) route_and_plan_256x8_m4_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights, int n_tok,
    const int32_t* __restrict__ res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* __restrict__ pl, long long capx, uint32_t* skip, uint32_t ring) {
    __shared__ int32_t s_ids[32];
    const int lane = threadIdx.x;
    const int tk = threadIdx.y;
    const int32_t sel_eid = topk_256x8_warp(logits + (size_t) tk * 256, ids + (size_t) tk * 8, weights + (size_t) tk * 8);
    if (lane < 8) s_ids[tk * 8 + lane] = sel_eid;
    __syncthreads();
    if (tk != 0) return;

    const int n = n_tok * 8;
    const int32_t eid = (lane < n) ? s_ids[lane] : (-2 - lane);
    const int32_t slot = (lane < n && eid >= 0 && eid < 256) ? res[eid] : -1;
    if (__any_sync(0xffffffffu, lane < n && slot < 0)) {
        if (lane == 0) { pl[0] = 0; pl[1] = 0; pl[2] = 0; *skip = 0; }
        return;
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    const unsigned active = (n == 32) ? 0xffffffffu : ((1u << n) - 1u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    unsigned match = 0;  // pre-Volta has no __match_any_sync: gather the same-eid lanes by shuffle
    for (int j = 0; j < 32; ++j)
        if ((n == 32 || j < n) && __shfl_sync(0xffffffffu, eid, j) == eid) match |= (1u << j);
    match &= active;
#else
    const unsigned match = __match_any_sync(0xffffffffu, eid) & active;
#endif
    const int first_j = (lane < n) ? (__ffs(match) - 1) : lane;
    const bool is_first = (lane < n) && (first_j == lane);
    const int rank_in_group = (lane < n) ? __popc(match & ((1u << lane) - 1u)) : 0;
    const int my_cnt = is_first ? __popc(match) : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    const int excl = pref - my_pack;
    const int fj_tot = __shfl_sync(0xffffffffu, excl, first_j);
    if (is_first) {
        const int grp_idx = excl & 0xffff;
        const int ent_start = excl >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (lane < n) {
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = lane;
        tok[out_idx] = lane >> 3;
    }
    if (lane == 31) {
        const int n_grp = pref & 0xffff;
        start[n_grp] = n;
        start2[0] = n;
        counts[0] = n_grp;
        counts[1] = n;
        counts[2] = 0;
        __threadfence();
        *skip = ring;
    }
}

__global__ void __launch_bounds__(256) route_and_plan_256x8_m8_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights, int n_tok,
    const int32_t* __restrict__ res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* __restrict__ pl, long long capx, uint32_t* skip, uint32_t ring) {
    __shared__ int32_t s_ids[64];
    __shared__ int32_t s_first[256];
    __shared__ int32_t s_cnt[64];
    __shared__ int32_t s_grp_start[64];
    __shared__ int32_t s_w0_tot;
    __shared__ int32_t s_err;

    const int lane = threadIdx.x;
    const int tk = threadIdx.y;
    const int tid = tk * 32 + lane;
    const int nthreads = n_tok * 32;
    for (int i = tid; i < 256; i += nthreads) s_first[i] = 64;
    if (tid < 64) s_cnt[tid] = 0;
    if (tid == 0) s_err = 0;

    const int32_t sel_eid = topk_256x8_warp(logits + (size_t) tk * 256, ids + (size_t) tk * 8, weights + (size_t) tk * 8);
    if (lane < 8) s_ids[tk * 8 + lane] = sel_eid;
    __syncthreads();

    const int n = n_tok * 8;
    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = s_ids[tid];
        slot = (eid >= 0 && eid < 256) ? res[eid] : -1;
        if (slot < 0) s_err = 1;
        else atomicMin(&s_first[eid], tid);
    }
    __syncthreads();
    if (s_err != 0) {
        if (tid == 0) { pl[0] = 0; pl[1] = 0; pl[2] = 0; *skip = 0; }
        return;
    }

    int32_t f = -1;
    int32_t rank_in_grp = 0;
    if (tid < n) {
        f = s_first[eid];
        rank_in_grp = atomicAdd(&s_cnt[f], 1);
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    int my_pack = 0;
    int pref = 0;
    if (tid < 64) {
        const bool is_first = (tid < n) && (f == tid);
        my_pack = is_first ? ((s_cnt[tid] << 16) | 1) : 0;
        pref = my_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, pref, d);
            if (lane >= d) pref += up;
        }
        if (tid == 31) s_w0_tot = pref;
    }
    __syncthreads();

    if (tid < 64) {
        if (tk == 1) pref += s_w0_tot;
        const int excl = pref - my_pack;
        if (tid < n && f == tid) {
            const int grp_idx = excl & 0xffff;
            const int ent_start = excl >> 16;
            s_grp_start[tid] = ent_start;
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        }
        if (tid == 63) {
            const int n_grp = pref & 0xffff;
            start[n_grp] = n;
            start2[0] = n;
            counts[0] = n_grp;
            counts[1] = n;
            counts[2] = 0;
        }
    }
    __syncthreads();

    if (tid < n) {
        const int out_idx = s_grp_start[f] + rank_in_grp;
        dst[out_idx] = tid;
        tok[out_idx] = tid >> 3;
    }
    __syncthreads();
    if (tid == 0) { __threadfence(); *skip = ring; }
}
}  // namespace

void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                   const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                   long long capx, uint32_t* skip, uint32_t ring, void* stream) {
    resident_plan_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                             blob, plan, capx, skip, ring);
    check("resident_plan");
}
void route_and_plan_256x8(const float* logits, int32_t* ids, float* weights, int n_tok,
                          const int32_t* res_layer, const uint8_t* cache_base,
                          const unsigned long long* slot_off, long long blob, int32_t* plan,
                          long long capx, uint32_t* skip, uint32_t ring, void* stream) {
    if (n_tok == 1) {
        route_and_plan_256x8_t1_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(
            logits, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, skip, ring);
    } else if (n_tok <= 4) {
        route_and_plan_256x8_m4_kernel<<<1, dim3(32, n_tok), 0, (cudaStream_t) stream>>>(
            logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, skip, ring);
    } else {
        route_and_plan_256x8_m8_kernel<<<1, dim3(32, n_tok), 0, (cudaStream_t) stream>>>(
            logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, skip, ring);
    }
    check("route_and_plan_256x8");
}
void wait_flag_ge_or(const uint32_t* flag, uint32_t value, const uint32_t* skip, void* stream) {
    wait_flag_ge_or_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, skip);
    check("wait_flag_ge_or");
}
void copy_i32_from_mapped_unless(int32_t* dst, const int32_t* src, long long n, const uint32_t* skip, uint32_t value,
                                 void* stream) {
    if (n <= 0) return;
    copy_i32_unless_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(dst, (const volatile int32_t*) src, (int) n, skip, value);
    check("copy_i32_from_mapped_unless");
}
void copy_or_zero_from_mapped(float* dst, const float* src, long long n, const uint32_t* skip, uint32_t value,
                              void* stream) {
    if (n <= 0) return;
    const long long n4 = n / 4;
    const int blocks = (int) ((n4 + 255) / 256 < 64 ? (n4 + 255) / 256 : 64);
    copy_or_zero_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const volatile float4*) src, n4, skip,
                                                                    value);
    check("copy_or_zero_from_mapped");
}

void wait_flag_ge(const uint32_t* flag, uint32_t value, void* stream) {
    wait_flag_ge_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value);
    check("wait_flag_ge");
}

void embedding_gather_dev(const uint8_t* codes, const float* scales, const float* offsets, const int32_t* tokens,
                          int n_tok, int64_t n, int code_bits, int code_bias, int group_elems, uint64_t row_codes,
                          uint64_t row_groups, float* out, void* stream) {
    embedding_gather_dev_kernel<<<dim3((unsigned) ((n + 255) / 256), (unsigned) n_tok), 256, 0,
                                  (cudaStream_t) stream>>>(codes, scales, offsets, tokens, n, code_bits, code_bias,
                                                           group_elems, row_codes, row_groups, out);
    check("embedding_gather_dev");
}

void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    broadcast_streams_kernel<<<dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok), 256, 0,
                               (cudaStream_t) stream>>>(x, R, n_embd, hc);
    check("broadcast_streams");
}

void copy_indexed(float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n, void* stream) {
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 64 ? (n + 255) / 256 : 64);
    copy_indexed_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(dst, src, stride, index, n);
    check("copy_indexed");
}

// a GPU timestamp (ns, %globaltimer) into buf[i] - the verify window's stage profiler
namespace { __global__ void gpu_stamp_kernel(unsigned long long* buf, int i) {
    unsigned long long t;
#if defined(__HIPCC__)
    t = wall_clock64() * 10ull;   // gfx11: a constant 100 MHz counter, in ns
#else
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
#endif
    buf[i] = t;
} }
void gpu_stamp(unsigned long long* buf, int i, void* stream) {
    gpu_stamp_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(buf, i);
}

}  // namespace strata::kernels

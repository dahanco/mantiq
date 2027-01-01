// src/kernels/cuda/q8_1_il.cuh - the interleaved copy of 2..8 q8_1 activation columns for native_mmvq.cu.
//
// The plain layout is column-major: column c's q8_1 block b starts at c * (n_in/32) blocks. A lane that decodes
// position p of a weight block therefore issues one load per column. The interleaved copy transposes the codes:
// u(b, p, o) = int p (four codes) of q8_1 block b for EVERY column, packed CP columns to an aligned group. One
// int4 load then feeds four columns. Scales are grouped the same way. Two orders are kept: block-major (bm,
// K-quants: a lane reads two consecutive q8_1 blocks of one 256-chunk) and position-major (pm, IQ4_XS: a lane
// reads the same position of consecutive blocks).
//
// Pattern ported from Xolotl's interleaved MMVQ design; the bytes, the dot expressions and the reduction order are
// Mantiq's own native_mmvq contract, so results stay bit-exact against the exact multi-column path.
#pragma once

#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strata::kernels {
namespace {

template <int NC, bool PM> struct Q81Il {
    static constexpr int CP = native_q8_1_il_cp(NC);
    const int* __restrict__ q;
    const float* __restrict__ d;
    int nb;   // q8_1 blocks per column

    // strata-relic v0.3.0 (#12484, MIT): pointer-strength-reduced reads - qat(qbase(b, p) + k * QB)
    // is u(b + k, p), dat(dbase(b) + k * DB) is scales(b + k). Same bytes as u()/scales() below.
    __device__ __forceinline__ const int* qbase(int b, int p) const { return q + std::size_t(PM ? p * nb + b : b * 8 + p) * CP; }
    __device__ __forceinline__ const float* dbase(int b) const { return d + std::size_t(b) * CP; }
    __device__ __forceinline__ void qat(const int* s, int (&o)[NC]) const {
        if constexpr (CP == 2) {
            const int2 a = __ldg(reinterpret_cast<const int2*>(s));
            o[0] = a.x;
            if constexpr (NC > 1) o[1] = a.y;
        } else {
            const int4 a = __ldg(reinterpret_cast<const int4*>(s));
            o[0] = a.x;
            if constexpr (NC > 1) o[1] = a.y;
            if constexpr (NC > 2) o[2] = a.z;
            if constexpr (NC > 3) o[3] = a.w;
            if constexpr (NC > 4) {
                const int4 e = __ldg(reinterpret_cast<const int4*>(s + 4));
                o[4] = e.x;
                if constexpr (NC > 5) o[5] = e.y;
                if constexpr (NC > 6) o[6] = e.z;
                if constexpr (NC > 7) o[7] = e.w;
            }
        }
    }
    __device__ __forceinline__ void dat(const float* s, float (&o)[NC]) const {
        if constexpr (CP == 2) {
            const float2 a = __ldg(reinterpret_cast<const float2*>(s));
            o[0] = a.x;
            if constexpr (NC > 1) o[1] = a.y;
        } else {
            const float4 a = __ldg(reinterpret_cast<const float4*>(s));
            o[0] = a.x;
            if constexpr (NC > 1) o[1] = a.y;
            if constexpr (NC > 2) o[2] = a.z;
            if constexpr (NC > 3) o[3] = a.w;
            if constexpr (NC > 4) {
                const float4 e = __ldg(reinterpret_cast<const float4*>(s + 4));
                o[4] = e.x;
                if constexpr (NC > 5) o[5] = e.y;
                if constexpr (NC > 6) o[6] = e.z;
                if constexpr (NC > 7) o[7] = e.w;
            }
        }
    }
    __device__ __forceinline__ void u(int b, int p, int (&o)[NC]) const {
        const int* s = q + std::size_t(PM ? p * nb + b : b * 8 + p) * CP;
        if constexpr (CP == 2) {
            const int2 a = *reinterpret_cast<const int2*>(s);
            o[0] = a.x;
            if constexpr (NC > 1) o[1] = a.y;
        } else {
            const int4 a = *reinterpret_cast<const int4*>(s);
            o[0] = a.x;
            if constexpr (NC > 1) o[1] = a.y;
            if constexpr (NC > 2) o[2] = a.z;
            if constexpr (NC > 3) o[3] = a.w;
            if constexpr (NC > 4) {
                const int4 e = *reinterpret_cast<const int4*>(s + 4);
                o[4] = e.x;
                if constexpr (NC > 5) o[5] = e.y;
                if constexpr (NC > 6) o[6] = e.z;
                if constexpr (NC > 7) o[7] = e.w;
            }
        }
    }

    __device__ __forceinline__ void scales(int b, float (&o)[NC]) const {
        const float* s = d + std::size_t(b) * CP;
        if constexpr (CP == 2) {
            const float2 a = *reinterpret_cast<const float2*>(s);
            o[0] = a.x;
            if constexpr (NC > 1) o[1] = a.y;
        } else {
            const float4 a = *reinterpret_cast<const float4*>(s);
            o[0] = a.x;
            if constexpr (NC > 1) o[1] = a.y;
            if constexpr (NC > 2) o[2] = a.z;
            if constexpr (NC > 3) o[3] = a.w;
            if constexpr (NC > 4) {
                const float4 e = *reinterpret_cast<const float4*>(s + 4);
                o[4] = e.x;
                if constexpr (NC > 5) o[5] = e.y;
                if constexpr (NC > 6) o[6] = e.z;
                if constexpr (NC > 7) o[7] = e.w;
            }
        }
    }
};

// The three parts of the buffer sized by native_q8_1_il_bytes: bm, pm (int32) and d (float).
struct Q81IlParts {
    const int* bm;
    const int* pm;
    const float* d;
};
inline Q81IlParts q8_1_il_parts(const void* x_il, int n_in, int ncols) {
    const std::size_t words = std::size_t(n_in / 32) * 8 * std::size_t(native_q8_1_il_cp(ncols));
    const int* bm = static_cast<const int*>(x_il);
    return {bm, bm + words, reinterpret_cast<const float*>(bm + 2 * words)};
}

// The caller has already split the buffer (host side, q8_1_il_parts) and passes the order it needs.
template <int NC, bool PM>
__device__ __forceinline__ Q81Il<NC, PM> q8_1_cols(const int* xq, const float* xd, int nb) {
    return Q81Il<NC, PM>{xq, xd, nb};
}

}  // namespace
}  // namespace strata::kernels

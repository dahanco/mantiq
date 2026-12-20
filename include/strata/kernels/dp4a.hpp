// include/strata/kernels/dp4a.hpp - __dp4a for Pascal's sm_60 (Tesla P100, GP100), which has no such instruction.
//
// The decode's GEMVs (glm_fast.cu, native_mmvq.cu, s2_expert_grouped.cu, iq_kernels.cu's ggml_cuda_dp4a) and the EXL3
// kernels (exl3.cu, exl3_legacy.cu) call __dp4a, the byte-wise dot product of compute capability 6.1 and newer.  CUDA
// declares no __dp4a for sm_60, so a build for a P100 stopped in those six files ("identifier __dp4a is undefined").
// Below __CUDA_ARCH__ 610 this header defines __dp4a by name as an overload set that mirrors CUDA's two integer forms -
// signed bytes into int (four PTX vmad.s32.s32.s32 with byte selectors), unsigned bytes into unsigned (four
// vmad.u32.u32.u32) - so every call site resolves as it does against the real intrinsic and compiles unchanged.  The
// sum is the same int32 (four exact byte products, the same wrap-around), bit for bit: tools/sm60_dp4a_check.cu checks
// both forms against the byte-wise definition.  On a P100 four vmad are also the fastest int8 dot product we found
// (~2.1x the byte loop in isolation).
//
// Include it after cuda_runtime.h.  sm_61 and newer (a P40 keeps its hardware dp4a) and HIP take nothing from it:
// there __CUDA_ARCH__ is 610 or more, or undefined, and __dp4a is the toolkit's (hip_compat's on HIP).
#pragma once

// Maxwell (sm_50/52/53) has neither hardware __dp4a nor half2 arithmetic intrinsics.  The
// float-based helpers below keep those call sites compiling; the int32 byte sum wraps exactly
// as __dp4a does, and the half2 ops are bit-exact enough for the paths that use them here.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600
__device__ __forceinline__ int strata_dp4a_sm50(const int a, const int b, const int c) {
    int r = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        r += (int) (signed char) ((a >> (8 * i)) & 0xFF) * (int) (signed char) ((b >> (8 * i)) & 0xFF);
    return r;
}
__device__ __forceinline__ unsigned strata_dp4a_sm50(const unsigned a, const unsigned b, const unsigned c) {
    unsigned r = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        r += ((a >> (8 * i)) & 0xFFu) * ((b >> (8 * i)) & 0xFFu);
    return r;
}
#define __dp4a(a, b, c) strata_dp4a_sm50((a), (b), (c))

__device__ __forceinline__ __half2 strata_half2_op(const __half2 a, const __half2 b, const int op) {
    const float al = __half2float(__low2half(a)), ah = __half2float(__high2half(a));
    const float bl = __half2float(__low2half(b)), bh = __half2float(__high2half(b));
    float l, h;
    switch (op) {
        case 1: l = al + bl; h = ah + bh; break;
        case 2: l = al * bl; h = ah * bh; break;
        default: l = al - bl; h = ah - bh; break;
    }
    return __halves2half2(__float2half(l), __float2half(h));
}
__device__ __forceinline__ __half2 strata_hfma2(const __half2 a, const __half2 b, const __half2 c) {
    return __halves2half2(
        __float2half(__half2float(__low2half(a)) * __half2float(__low2half(b)) + __half2float(__low2half(c))),
        __float2half(__half2float(__high2half(a)) * __half2float(__high2half(b)) + __half2float(__high2half(c))));
}
__device__ __forceinline__ __half2 strata_hadd2(const __half2 a, const __half2 b) { return strata_half2_op(a, b, 1); }
__device__ __forceinline__ __half2 strata_hmul2(const __half2 a, const __half2 b) { return strata_half2_op(a, b, 2); }
__device__ __forceinline__ __half2 strata_hsub2(const __half2 a, const __half2 b) { return strata_half2_op(a, b, 3); }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
__device__ __forceinline__ int strata_dp4a_sm60(const int a, const int b, const int c) {
    int r = c;
    asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b1, %2.b1, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b2, %2.b2, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b3, %2.b3, %0;"
        : "+r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ unsigned strata_dp4a_sm60(const unsigned a, const unsigned b, const unsigned c) {
    unsigned r = c;
    asm("vmad.u32.u32.u32 %0, %1.b0, %2.b0, %0;\n\t"
        "vmad.u32.u32.u32 %0, %1.b1, %2.b1, %0;\n\t"
        "vmad.u32.u32.u32 %0, %1.b2, %2.b2, %0;\n\t"
        "vmad.u32.u32.u32 %0, %1.b3, %2.b3, %0;"
        : "+r"(r) : "r"(a), "r"(b));
    return r;
}
#define __dp4a(a, b, c) strata_dp4a_sm60((a), (b), (c))
#endif

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
#define strata_hfma2(a, b, c) __hfma2((a), (b), (c))
#define strata_hadd2(a, b) __hadd2((a), (b))
#define strata_hmul2(a, b) __hmul2((a), (b))
#define strata_hsub2(a, b) __hsub2((a), (b))
#endif

// STRATA_DP4A(a, b, c) (the DFlash2 pack kernels, from Flash2's dp4a.hpp): the signed four-lane byte
// dot product with an int32 accumulator. Hardware __dp4a at cc 6.1+, the vmad form below it; the
// operands are plain values, so a and b may be the same register and c may share one with either.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 610)
__device__ __forceinline__ int strata_dp4a(const int a, const int b, const int c) {
    int r;
    asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    asm("vmad.s32.s32.s32 %0, %1.b1, %2.b1, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(r));
    asm("vmad.s32.s32.s32 %0, %1.b2, %2.b2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(r));
    asm("vmad.s32.s32.s32 %0, %1.b3, %2.b3, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(r));
    return r;
}
#define STRATA_DP4A(a, b, c) strata_dp4a((a), (b), (c))
#else
#define STRATA_DP4A(a, b, c) __dp4a((a), (b), (c))
#endif

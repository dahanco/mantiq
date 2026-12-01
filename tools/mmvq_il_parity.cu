// tools/mmvq_il_parity.cu - standalone parity + bandwidth check for the interleaved MMVQ path.
//
// Build (CUDA 13, from this directory):
//   nvcc -std=c++20 -O3 --use_fast_math -arch=sm_86 -I..\include mmvq_il_parity.cu ..\build-cuda\Release\strata_kernels.lib -lcudart -o mmvq_il_parity.exe
// Run:  mmvq_il_parity.exe
//
// Every K-quant / IQ4_XS weight block is filled with a finite, deterministic byte pattern. The plain q8_1 image
// and the interleaved copy are produced from the same activations, and each width 2..8 is compared bit-for-bit
// against native_mmvq's exact multi-column path. No model file is needed.
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::kernels;

namespace {
bool check(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    return false;
}
}  // namespace

int main() {
    constexpr int n_in = 1024, n_out = 256;
    const int types[] = {10, 11, 12, 13, 14, 23};   // Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS
    const char* names[] = {"Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS"};
    cudaStream_t s = nullptr;
    if (!check(cudaStreamCreate(&s), "stream")) return 1;

    void *dw = nullptr, *xq = nullptr, *xq2 = nullptr, *xil = nullptr;
    float *x = nullptr, *y0 = nullptr, *y1 = nullptr;
    std::size_t wbytes = 0;
    for (int t : types) wbytes = std::max(wbytes, native_mmvq_weight_bytes(t, n_in, n_out));
    std::vector<uint8_t> host_w(wbytes, 0x20);   // finite halves, valid codes/scales
    const std::size_t qbytes = native_q8_1_bytes(n_in, 8);
    const std::size_t ilbytes = native_q8_1_il_bytes(n_in, 8);
    if (!check(cudaMalloc(&dw, wbytes), "weights") || !check(cudaMalloc(&x, n_in * 8 * sizeof(float)), "x") ||
        !check(cudaMalloc(&xq, qbytes), "xq") || !check(cudaMalloc(&xq2, qbytes), "xq2") ||
        !check(cudaMalloc(&xil, ilbytes), "xil") ||
        !check(cudaMalloc(&y0, n_out * 8 * sizeof(float)), "y0") ||
        !check(cudaMalloc(&y1, n_out * 8 * sizeof(float)), "y1"))
        return 1;
    std::vector<float> hx(n_in * 8);
    uint32_t rng = 0x12345678u;
    for (auto& v : hx) {
        rng = rng * 1664525u + 1013904223u;
        v = (float(int(rng >> 8) % 20001) - 10000.0f) / 10000.0f;
    }
    check(cudaMemcpy(dw, host_w.data(), wbytes, cudaMemcpyHostToDevice), "copy w");
    check(cudaMemcpy(x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "copy x");

    int bad = 0;
    for (int t = 0; t < 6; ++t) {
        const int type = types[t];
        // native_mmvq_weight_bytes is the same for these formats only in this synthetic test's block counts; use the
        // per-type size and re-upload when it differs.
        const std::size_t tb = native_mmvq_weight_bytes(type, n_in, n_out);
        if (tb != wbytes) {
            std::vector<uint8_t> wt(tb, 0x20);
            check(cudaMemcpy(dw, wt.data(), tb, cudaMemcpyHostToDevice), "copy type weights");
        }
        std::printf("%s:\n", names[t]);
        for (int nc = 2; nc <= 8; ++nc) {
            native_quantize_q8_1(x, xq, n_in, nc, s);
            native_quantize_q8_1_il(x, xq2, xil, n_in, nc, s);
            check(cudaStreamSynchronize(s), "sync quant");
            std::vector<uint8_t> a(qbytes), b(qbytes);
            check(cudaMemcpy(a.data(), xq, qbytes, cudaMemcpyDeviceToHost), "copy q");
            check(cudaMemcpy(b.data(), xq2, qbytes, cudaMemcpyDeviceToHost), "copy q2");
            int qdiff = 0;
            for (std::size_t i = 0; i < qbytes; ++i) qdiff += a[i] != b[i];

            native_mmvq(type, dw, xq, y0, n_in, n_out, nc, s);
            native_mmvq_il(type, dw, xq2, xil, y1, n_in, n_out, nc, s);
            check(cudaStreamSynchronize(s), "sync mmvq");
            std::vector<float> ya(n_out * nc), yb(n_out * nc);
            check(cudaMemcpy(ya.data(), y0, ya.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy y0");
            check(cudaMemcpy(yb.data(), y1, yb.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy y1");
            int ydiff = 0;
            float max_abs = 0.0f;
            for (std::size_t i = 0; i < ya.size(); ++i) {
                if (std::memcmp(&ya[i], &yb[i], sizeof(float)) != 0) ++ydiff;
                max_abs = std::fmax(max_abs, std::fabsf(ya[i] - yb[i]));
            }
            std::printf("  ncols=%d: q8_1 %s, mmvq %s (%d/%zu bits off, max |d|=%.3g)\n", nc,
                        qdiff ? "DIFF" : "exact", ydiff ? "DIFF" : "exact", ydiff, ya.size(), max_abs);
            bad += qdiff + ydiff;
        }
    }
    // B6 rows: every mode must be bit-identical to the plain multi-column path.
    {
        std::printf("\nB6 rows parity:\n");
        for (int ti = 0; ti < 6; ++ti) {
            const int type = types[ti];
            const std::size_t tb = native_mmvq_weight_bytes(type, n_in, n_out);
            std::vector<uint8_t> wt(tb, 0x20);
            check(cudaMemcpy(dw, wt.data(), tb, cudaMemcpyHostToDevice), "copy b6 weights");
            std::printf("%s:", names[ti]);
            for (int nc = 2; nc <= 8; ++nc) {
                native_quantize_q8_1(x, xq, n_in, nc, s);
                native_mmvq_set_b6_rows(0);
                native_mmvq(type, dw, xq, y0, n_in, n_out, nc, s);
                check(cudaStreamSynchronize(s), "sync b6 base");
                std::vector<float> base(n_out * nc);
                check(cudaMemcpy(base.data(), y0, base.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy b6 base");
                int worst = 0;
                for (int mode : {1, 2, 4, 8}) {
                    native_mmvq_set_b6_rows(mode);
                    native_mmvq(type, dw, xq, y1, n_in, n_out, nc, s);
                    check(cudaStreamSynchronize(s), "sync b6 mode");
                    std::vector<float> got(n_out * nc);
                    check(cudaMemcpy(got.data(), y1, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy b6 got");
                    int d = 0;
                    for (std::size_t i = 0; i < base.size(); ++i) d += std::memcmp(&base[i], &got[i], sizeof(float)) != 0;
                    worst = std::max(worst, d);
                    bad += d;
                }
                std::printf("  n%d %s(%d)", nc, worst ? "DIFF" : "exact", worst);
            }
            native_mmvq_set_b6_rows(0);
            std::printf("\n");
        }
    }

    // Kernel-level timing: same buffers, 100 calls, plain multi-column vs interleaved.
    {
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        constexpr int reps = 100;
        std::printf("\nmedian-of-1, %d calls per arm (ms):\n", reps);
        for (int t = 0; t < 6; ++t) {
            const int type = types[t];
            const std::size_t tb = native_mmvq_weight_bytes(type, n_in, n_out);
            std::vector<uint8_t> wt(tb, 0x20);
            check(cudaMemcpy(dw, wt.data(), tb, cudaMemcpyHostToDevice), "copy timing weights");
            std::printf("%s:", names[t]);
            for (int nc : {2, 4, 8}) {
                for (int w = 0; w < 5; ++w) {
                    native_mmvq(type, dw, xq, y0, n_in, n_out, nc, s);
                    native_mmvq_il(type, dw, xq2, xil, y1, n_in, n_out, nc, s);
                }
                check(cudaStreamSynchronize(s), "sync warmup");
                float plain = 0.0f, il = 0.0f;
                cudaEventRecord(e0, s);
                for (int r = 0; r < reps; ++r) native_mmvq(type, dw, xq, y0, n_in, n_out, nc, s);
                cudaEventRecord(e1, s); cudaEventSynchronize(e1);
                cudaEventElapsedTime(&plain, e0, e1);
                cudaEventRecord(e0, s);
                for (int r = 0; r < reps; ++r) native_mmvq_il(type, dw, xq2, xil, y1, n_in, n_out, nc, s);
                cudaEventRecord(e1, s); cudaEventSynchronize(e1);
                cudaEventElapsedTime(&il, e0, e1);
                std::printf("  n%d %.3f->%.3f (%+.0f%%)", nc, plain, il, 100.0f * (plain - il) / plain);
            }
            std::printf("\n");
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }
    std::printf("%s\n", bad ? "FAIL: interleaved MMVQ changed values" : "PASS: interleaved MMVQ is bit-exact");
    cudaStreamDestroy(s);
    return bad ? 1 : 0;
}

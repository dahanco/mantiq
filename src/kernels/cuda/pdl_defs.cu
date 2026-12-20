// src/kernels/cuda/pdl_defs.cu - the host side of strata/kernels/pdl.hpp for the DFlash2 kernels.
//
// Flash2 defines these in verify_kernels.cu; Mantiq's verify kernels predate PDL and never launch
// with the programmatic edge, so the definitions live here. pdl_supported() keeps Flash2's rule
// (STRATA_DF_PDL=1, or unset on a compute-capability 12.0 card; sm_90+ hardware either way) minus
// the per-kernel PTX check: nothing in Mantiq sets pdl_scope() during a capture yet, so the flag
// only reaches Dflash2Drafter's Df2PdlScope, which is a no-op while the scope stays false.
#include "strata/kernels/pdl.hpp"
#include "strata/core/sm120_series.hpp"

#include <atomic>
#include <cstdlib>

namespace strata::kernels {

bool& pdl_scope() {
    static thread_local bool on = false;
    return on;
}

bool pdl_supported() {
#if defined(__HIPCC__) || !defined(CUDART_VERSION) || CUDART_VERSION < 12030
    return false;
#else
    static std::atomic<int> state[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int s = state[dev].load(std::memory_order_relaxed);
    if (s == 0) {
        static const int env_mode = [] {
            const char* v = std::getenv("STRATA_DF_PDL");
            return v == nullptr ? -1 : (std::atoi(v) != 0 ? 1 : 0);
        }();
        int major = 0, minor = 0;
        const bool on_attr = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                             cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        const bool env_on = env_mode == 1 || (env_mode < 0 && on_attr && strata::is_sm120(major, minor) && strata::sm120_series());
        const bool on = env_on && on_attr && strata::cc_major_of(major) >= 9;
        cudaGetLastError();
        s = on ? 1 : 2;
        state[dev].store(s, std::memory_order_relaxed);
    }
    return s == 1;
#endif
}

#if !defined(__HIPCC__)
bool pdl_launch_ok(const void*, cudaStream_t) { return false; }  // no PDL launches in Mantiq yet (see above)
#endif

}  // namespace strata::kernels

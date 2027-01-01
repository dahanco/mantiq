// include/strata/core/local_video_budget.hpp - the Windows WDDM per-adapter local video memory budget,
// as DXGI reports it for the adapter the active CUDA device runs on (port of strata-relic v0.3.0's guard,
// itself from Strata v0.2.47, MIT; see docs/UPSTREAM_PORTS.md).
//
// cudaMemGetInfo reports what the driver has not handed out yet; under WDDM that can exceed the memory the
// adapter may actually keep resident (Budget - CurrentUsage): allocations past the budget are silently
// paged over PCIe ("demotions") instead of failing, and decode crawls. The guard clamps free VRAM to
// min(CUDA free, Budget - CurrentUsage) for the LUID-matched adapter, and adds a late-allocation floor
// (graph capture and first-request allocations grow VRAM after the expert cache is sized) that is larger
// when the adapter drives the desktop (DWM comes and goes). Off Windows, on TCC/integrated devices, and
// whenever DXGI cannot be asked (VMs, RDP), every call fails cleanly and callers keep the CUDA reading.
#pragma once
#include <cstdint>
#include <cstdlib>

namespace strata::core {
struct LocalVideoBudget {
    uint64_t budget = 0, usage = 0;
    bool drives_desktop = false;
    constexpr uint64_t headroom() const { return budget > usage ? budget - usage : 0; }
    constexpr uint64_t available(uint64_t cuda_free) const {
        return cuda_free < headroom() ? cuda_free : headroom();
    }
    constexpr uint64_t room(uint64_t cuda_free, uint64_t held) const {
        const auto n = available(cuda_free);
        return n > held ? n - held : 0;
    }
};
// Maximum measured post-cache growth through graph capture and live requests
// (685 MiB) less the separately billed draft head (167 MiB), plus the observed
// budget drop (119 MiB) on a desktop-driving adapter. Rounded up to the 64 MiB
// paging quantum (strata-relic v0.3.0's floor, MIT).
constexpr int64_t local_late_floor_mib(bool drives_desktop) {
    return ((685 - 167 + (drives_desktop ? 119 : 0) + 63) / 64) * 64;
}
// MNTQ_WDDM_GUARD=0 turns the clamp (and the late floor) off; MNTQ_WDDM_FLOOR_MIB overrides the floor.
inline bool local_budget_guard_enabled() {
    const char* v = std::getenv("MNTQ_WDDM_GUARD");
    return !(v && v[0] == '0');
}
inline int64_t local_late_floor_mib_env(bool drives_desktop) {
    const char* v = std::getenv("MNTQ_WDDM_FLOOR_MIB");
    if (v && v[0]) {
        const long long parsed = std::atoll(v);
        if (parsed >= 0) return (int64_t) parsed;
    }
    return local_late_floor_mib(drives_desktop);
}
}  // namespace strata::core

#if defined(_WIN32) && defined(STRATA_ENABLE_CUDA) && !defined(__HIPCC__)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#pragma push_macro("min")
#pragma push_macro("max")
#undef min
#undef max
#include <windows.h>
#pragma push_macro("small")
#include <dxgi1_4.h>
#pragma pop_macro("small")
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>

namespace strata::core {
// Match the active CUDA device by LUID, never adapter zero. The runtime's cudaDeviceProp carries the
// same LUID bytes and node mask the driver API reports (upstream cross-checks the two; Mantiq reads the
// prop of the device cudaGetDevice names - the current context's - and validates the mask is one node).
inline bool read_local_budget(LocalVideoBudget& out, const char* stage, uint64_t cuda_free) {
    if (!local_budget_guard_enabled()) return false;
    int ordinal = -1;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&ordinal) != cudaSuccess || cudaGetDeviceProperties(&prop, ordinal) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (prop.tccDriver || prop.integrated) return false;
    LUID luid{};
    static_assert(sizeof(luid) == sizeof(prop.luid));
    std::memcpy(&luid, prop.luid, sizeof(luid));
    const unsigned mask = prop.luidDeviceNodeMask;
    if (!mask || (mask & (mask - 1))) return false;
    UINT node = 0;
    while ((mask >> node) != 1u) ++node;
    const HMODULE lib = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!lib) return false;
    const auto create = reinterpret_cast<decltype(&CreateDXGIFactory1)>(GetProcAddress(lib, "CreateDXGIFactory1"));
    IDXGIFactory4* factory = nullptr;
    IDXGIAdapter3* adapter = nullptr;
    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    const bool ok = create && SUCCEEDED(create(IID_PPV_ARGS(&factory))) &&
        SUCCEEDED(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter))) &&
        SUCCEEDED(adapter->QueryVideoMemoryInfo(node, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info));
    bool display = false;
    if (ok) {
        // An adapter may expose disconnected ports before the attached one.
        for (UINT index = 0; ; ++index) {
            IDXGIOutput* output = nullptr;
            if (FAILED(adapter->EnumOutputs(index, &output)) || !output) break;
            DXGI_OUTPUT_DESC desc{};
            display = SUCCEEDED(output->GetDesc(&desc)) && desc.AttachedToDesktop;
            output->Release();
            if (display) break;
        }
    }
    if (adapter) adapter->Release();
    if (factory) factory->Release();
    FreeLibrary(lib);
    if (ok) {
        out = {info.Budget, info.CurrentUsage, display};
        std::fprintf(stderr, "mntq DXGI: desktop=%d\n", int(display));
        std::fprintf(stderr, "mntq DXGI: stage=%s device=%d node=%u luid=%08lx%08lx budget=%llu usage=%llu headroom=%llu cuda_free=%llu available=%llu\n",
                     stage, ordinal, node, (unsigned long) luid.HighPart, luid.LowPart,
                     (unsigned long long) out.budget, (unsigned long long) out.usage, (unsigned long long) out.headroom(),
                     (unsigned long long) cuda_free, (unsigned long long) out.available(cuda_free));
    }
    return ok;
}
inline void trace_local_budget(const char* stage) {
    LocalVideoBudget reading{};
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) (void) read_local_budget(reading, stage, free_b);
}
}  // namespace strata::core
#pragma pop_macro("min")
#pragma pop_macro("max")
#else
namespace strata::core {
inline bool read_local_budget(LocalVideoBudget&, const char*, uint64_t) { return false; }
inline void trace_local_budget(const char*) {}
}  // namespace strata::core
#endif

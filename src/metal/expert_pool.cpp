// src/metal/expert_pool.cpp - see expert_pool.hpp.
#include "expert_pool.hpp"
#include "platform.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>

#if defined(_M_X64) || defined(__x86_64__)
namespace strata::kernels::cpu {
void nvfp4_to_q4k_slice_avx2(const uint8_t* src, int64_t n_values, float scale, uint8_t* dst);
}  // namespace strata::kernels::cpu
#endif

namespace mntq::metal {

void* host_alloc(size_t bytes) {
    return plat::map_anon(bytes);
}

void host_free(void* p, size_t bytes) {
    plat::unmap(p, bytes);
}

bool host_pin(void* p, size_t bytes) {
    static const bool off = std::getenv("MNTQ_METAL_NO_PIN") != nullptr;
    if (off || p == nullptr || bytes == 0) return true;
    if (plat::lock(p, bytes)) return true;
    static std::atomic<bool> said{false};
    if (!said.exchange(true))
        std::fprintf(stderr, MNTQ_EXE_NAME ": cannot pin %.1f GB in memory (%s): it stays pageable, so other programs' "
                     "demand can swap it out\n", bytes / 1e9, std::strerror(errno));
    return false;
}

static size_t page_round(size_t n) {
    const size_t pg = plat::page_size();
    return (n + pg - 1) / pg * pg;
}

// ---------------------------------------------------------------- NVFP4 -> Q4_K conversion
// A ModelOpt-converted GGUF stores routed gate/up experts (and some dense tensors) as ggml NVFP4
// (type 40) plus a per-tensor/per-expert .scale sidecar ggml knows nothing about: served raw, every
// such tensor is off by its sidecar multiplier (0.125x-4x on the Qwen4 NVFP4 file) and the output is
// garbage. Both formats are 0.5625 bytes per value, so a slice converts in place to the Q4_K bytes
// the pool tensor already holds. The dequantizer mirrors ggml's dequantize_row_nvfp4 (E2M1 doubled,
// UE4M3 sub-scales with the 0.5 factor) and the plain Q4_K block layout - the same conversion
// expert_source.cpp stages for the CUDA engine, scalar here with the AVX2 kernel where available.

namespace {

float nv_half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    const int exp = (h >> 10) & 0x1F;
    uint32_t man = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            int e = -14;
            while ((man & 0x400) == 0) { man <<= 1; --e; }
            man &= 0x3FF;
            bits = sign | ((uint32_t) (e + 127) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | (0xFFu << 23) | (man << 13);
    } else {
        bits = sign | ((uint32_t) (exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

uint16_t nv_float_to_half(float v) {
    uint32_t x;
    std::memcpy(&x, &v, sizeof x);
    const uint32_t sign = (x >> 16) & 0x8000;
    int exp = (int) ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t man = x & 0x7FFFFF;
    if (exp >= 31) return (uint16_t) (sign | 0x7C00);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        man |= 0x800000;
        const int shift = 14 - exp;
        uint32_t h = man >> shift;
        const uint32_t rem = man & ((1u << shift) - 1);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (h & 1))) ++h;
        return (uint16_t) (sign | h);
    }
    uint32_t h = ((uint32_t) exp << 10) | (man >> 13);
    const uint32_t rem = man & 0x1FFF;
    if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) ++h;
    return (uint16_t) (sign | h);
}

float nv_ue4m3(uint8_t x) {
    static const std::vector<float> tab = [] {
        std::vector<float> t(256, 0.0f);
        for (int i = 1; i < 0x7F; ++i) {
            const int e = (i >> 3) & 0xF, m = i & 7;
            t[(size_t) i] = (e == 0 ? m * std::ldexp(1.0f, -9)
                                    : (1.0f + m / 8.0f) * std::ldexp(1.0f, e - 7)) * 0.5f;
        }
        return t;
    }();
    return tab[x];
}

void nvfp4_to_q4k_scalar(const uint8_t* src, int64_t n_values, float scale, uint8_t* dst) {
    static const int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    float tmp[256];
    for (int64_t base = 0; base < n_values; base += 256) {
        for (int b = 0; b < 4; ++b) {
            const uint8_t* blk = src + (size_t) ((base / 64 + b) * 36);
            for (int s = 0; s < 4; ++s) {
                const float d = nv_ue4m3(blk[s]) * scale;
                const uint8_t* q = blk + 4 + s * 8;
                float* o = tmp + b * 64 + s * 16;
                for (int j = 0; j < 8; ++j) {
                    o[j] = kv[q[j] & 0x0F] * d;
                    o[8 + j] = kv[q[j] >> 4] * d;
                }
            }
        }
        float sub_scale[8], sub_shift[8];
        float max_scale = 0.0f, max_min = 0.0f;
        for (int j = 0; j < 8; ++j) {
            float mn = tmp[32 * j], mx = tmp[32 * j];
            for (int i = 1; i < 32; ++i) {
                const float v = tmp[32 * j + i];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            const float shift = mn < 0.0f ? -mn : 0.0f;
            sub_scale[j] = (mx + shift) / 15.0f;
            sub_shift[j] = shift;
            if (sub_scale[j] > max_scale) max_scale = sub_scale[j];
            if (sub_shift[j] > max_min) max_min = sub_shift[j];
        }
        const uint16_t d_bits = nv_float_to_half(max_scale / 63.0f);
        const uint16_t dm_bits = nv_float_to_half(max_min / 63.0f);
        const float d = nv_half_to_float(d_bits), dmin = nv_half_to_float(dm_bits);
        auto rne = [](float v) {
            const float r = v + 12582912.0f;
            int i;
            std::memcpy(&i, &r, sizeof i);
            return i - 0x4B400000;
        };
        int sc[8], mm[8];
        float inv_denom[8], add_min[8];
        for (int j = 0; j < 8; ++j) {
            sc[j] = d > 0.0f ? std::max(0, std::min(63, rne(sub_scale[j] / d))) : 0;
            mm[j] = dmin > 0.0f ? std::max(0, std::min(63, rne(sub_shift[j] / dmin))) : 0;
            const float denom = d * (float) sc[j];
            inv_denom[j] = denom > 0.0f ? 1.0f / denom : 0.0f;
            add_min[j] = dmin * (float) mm[j];
        }
        uint8_t* out = dst + (size_t) (base / 256) * 144;
        out[0] = (uint8_t) (d_bits & 0xFF);
        out[1] = (uint8_t) (d_bits >> 8);
        out[2] = (uint8_t) (dm_bits & 0xFF);
        out[3] = (uint8_t) (dm_bits >> 8);
        uint8_t S[12] = {0};
        for (int j = 0; j < 8; ++j) {
            if (j < 4) {
                S[j] = (uint8_t) sc[j];
                S[j + 4] = (uint8_t) mm[j];
            } else {
                S[j + 4] = (uint8_t) ((sc[j] & 0x0F) | ((mm[j] & 0x0F) << 4));
                S[j - 4] = (uint8_t) (S[j - 4] | ((sc[j] >> 4) << 6));
                S[j] = (uint8_t) (S[j] | ((mm[j] >> 4) << 6));
            }
        }
        std::memcpy(out + 4, S, 12);
        for (int c = 0; c < 4; ++c) {
            for (int j = 0; j < 32; ++j) {
                auto qv = [&](int sub) {
                    if (inv_denom[sub] <= 0.0f) return 0;
                    const int q = rne((tmp[sub * 32 + j] + add_min[sub]) * inv_denom[sub]);
                    return std::max(0, std::min(15, q));
                };
                out[16 + c * 32 + j] = (uint8_t) (qv(2 * c) | (qv(2 * c + 1) << 4));
            }
        }
    }
}

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
bool cpu_has_avx2() {
    static const bool ok = [] {
#if defined(_MSC_VER)
        int regs[4] = {0, 0, 0, 0};
        __cpuidex(regs, 7, 0);
        if (!(regs[1] & (1 << 5))) return false;   // AVX2
        return (_xgetbv(0) & 0x6) == 0x6;
#else
        int regs[4] = {0, 0, 0, 0};
        __cpuid_count(7, 0, regs[0], regs[1], regs[2], regs[3]);
        if (!(regs[1] & (1 << 5))) return false;   // AVX2
        unsigned lo, hi;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        return (lo & 0x6) == 0x6;
#endif
    }();
    return ok;
}
#endif

}  // namespace

void nvfp4_to_q4k(const uint8_t* src, int64_t n_values, float scale, uint8_t* dst) {
#if defined(_M_X64) || defined(__x86_64__)
    if (cpu_has_avx2()) {
        ::strata::kernels::cpu::nvfp4_to_q4k_slice_avx2(src, n_values, scale, dst);
        return;
    }
#endif
    nvfp4_to_q4k_scalar(src, n_values, scale, dst);
}

// ---------------------------------------------------------------- ParallelReader

// One read() is one Batch; a worker holds a reference to the batch it drains, so a straggler from the last read() never
// touches the next one's pieces.
struct Batch {
    std::vector<ReadJob> pieces;
    std::atomic<size_t> next{0};
    std::atomic<size_t> done{0};
    std::atomic<int> failed_errno{0};
};

struct ParallelReader::State {
    std::vector<std::thread> threads;
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::shared_ptr<Batch> batch;
    uint64_t generation = 0;
    bool quit = false;

    void drain(Batch& b) {
        for (;;) {
            const size_t i = b.next.fetch_add(1);
            if (i >= b.pieces.size()) return;
            const ReadJob& j = b.pieces[i];
            size_t got = 0;
            while (got < j.bytes) {
                const int64_t r = plat::file_pread(j.fd, (char*) j.dst + got, j.bytes - got, j.offset + got);
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) {
                    b.failed_errno.store(r < 0 ? errno : EIO);
                    break;
                }
                got += (size_t) r;
            }
            if (b.done.fetch_add(1) + 1 == b.pieces.size()) {
                std::lock_guard<std::mutex> lk(mu);
                cv_done.notify_all();
            }
        }
    }
};

ParallelReader::ParallelReader(int threads) : s_(new State) {
    for (int i = 0; i < std::max(threads - 1, 0); ++i) {
        s_->threads.emplace_back([this] {
            uint64_t seen = 0;
            for (;;) {
                std::shared_ptr<Batch> b;
                {
                    std::unique_lock<std::mutex> lk(s_->mu);
                    s_->cv_work.wait(lk, [&] { return s_->quit || s_->generation != seen; });
                    if (s_->quit) return;
                    seen = s_->generation;
                    b = s_->batch;
                }
                s_->drain(*b);
            }
        });
    }
}

ParallelReader::~ParallelReader() {
    {
        std::lock_guard<std::mutex> lk(s_->mu);
        s_->quit = true;
    }
    s_->cv_work.notify_all();
    for (auto& t : s_->threads) t.join();
    delete s_;
}

bool ParallelReader::read(const std::vector<ReadJob>& jobs, std::string& err) {
    constexpr size_t kPiece = 1u << 20;
    auto b = std::make_shared<Batch>();
    for (const ReadJob& j : jobs)
        for (size_t at = 0; at < j.bytes; at += kPiece)
            b->pieces.push_back({j.fd, j.offset + at, (char*) j.dst + at, std::min(kPiece, j.bytes - at)});
    if (b->pieces.empty()) return true;
    {
        std::lock_guard<std::mutex> lk(s_->mu);
        s_->batch = b;
        ++s_->generation;
    }
    s_->cv_work.notify_all();
    s_->drain(*b);
    {
        std::unique_lock<std::mutex> lk(s_->mu);
        s_->cv_done.wait(lk, [&] { return b->done.load() == b->pieces.size(); });
    }
    if (const int e = b->failed_errno.load()) {
        err = std::string("expert read failed: ") + std::strerror(e);
        return false;
    }
    return true;
}

// ---------------------------------------------------------------- ExpertPool

ExpertPool::~ExpertPool() {
    delete reader_;
    if (dev_backend_) ggml_backend_free(dev_backend_);
    if (stage_buf_) ggml_backend_buffer_free(stage_buf_);
    for (auto& g : groups_)
        if (g.ram_buf) ggml_backend_buffer_free(g.ram_buf);
    for (auto* b : bufs_) ggml_backend_buffer_free(b);
    for (auto& m : mem_) host_free(m.first, m.second);
    if (ctx_) ggml_free(ctx_);
}

size_t ExpertPool::slots_total() const {
    size_t n = 0;
    for (const auto& g : groups_) n += (size_t) g.active;
    return n;
}

void ExpertPool::pin_slots(Group& g, int from, int to) {
    if (!host_ptr_) return;   // a device pool lives in its own memory: nothing here to pin
    for (int w = 0; w < 3 && to > from; ++w) {   // whole pages over the slots' bytes
        const size_t pg = plat::page_size();
        const uintptr_t a = (uintptr_t) g.t[w]->data + (size_t) from * g.ebytes[w];
        const uintptr_t b = (uintptr_t) g.t[w]->data + (size_t) to * g.ebytes[w];
        const uintptr_t a0 = a / pg * pg, b1 = (b + pg - 1) / pg * pg;
        host_pin((void*) a0, b1 - a0);
    }
}

// one expert slice: a host pool reads it straight into the tensor, a device pool reads it into staging and copies
ReadJob ExpertPool::job(Group& g, const ExpertMatrix& m, int e, int w, int s) const {
    ReadJob j;
    j.fd = m.fd;
    j.offset = m.offset + (uint64_t) e * m.expert_bytes;
    j.bytes = g.ebytes[w];
    if (m.src_type == 40) {   // NVFP4 in the file, Q4_K in the pool: convert on the way in
        j.conv = true;
        j.conv_scale = m.scales ? m.scales[e] : 1.0f;
        j.conv_values = m.ne0 * m.ne1;
    }
#if 0   // IQ*_T streaming types left ggml (current llama.cpp) and the load no longer retags experts, so
        // m.type == m.src_type always: the conversion (and its converter symbols) stay compiled out.
    if (m.type != m.src_type) {   // a grid IQ type in the file, its streaming type in the pool: convert on the way in
        void (*fn)(const void*, void*, int64_t) = nullptr;
        switch (m.src_type) {
            case GGML_TYPE_IQ1_S:   fn = iq1_s_to_iq1_s_t; break;
            case GGML_TYPE_IQ2_XXS: fn = iq2_xxs_to_iq2_xxs_t; break;
            case GGML_TYPE_IQ2_XS:  fn = iq2_xs_to_iq2_xs_t; break;
            case GGML_TYPE_IQ1_M:   fn = iq1_m_to_iq1_m_t; break;
        }
        if (fn) {
            j.conv_t = true;
            j.src_bytes = m.expert_bytes;
            j.conv_values = m.ne0 * m.ne1;
            j.conv_fn = fn;
        }
    }
#endif
    if (host_ptr_) {
        j.dst = (char*) g.t[w]->data + (size_t) s * g.ebytes[w];
    } else {
        j.t = g.t[w];
        j.t_off = (size_t) s * g.ebytes[w];
    }
    return j;
}

bool ExpertPool::stream(std::vector<ReadJob>& jobs, std::string& err) {
    if (host_ptr_) {   // a host pool: the bytes land in the tensors themselves (NVFP4 slices via scratch)
        std::vector<ReadJob> plain, conv, convt;
        for (const ReadJob& j : jobs)
            (j.conv && !j.src ? conv : j.conv_t && !j.src ? convt : plain).push_back(j);
        if (!plain.empty() && !reader_->read(plain, err)) return false;
        const int workers = std::max(1, std::min(io_threads_, 8));
        size_t i = 0;
        while (i < conv.size()) {   // bounded scratch: a chunk of slices at a time, converted in parallel
            size_t j = i, scratch_bytes = 0;
            while (j < conv.size() && (j == i || scratch_bytes + conv[j].bytes <= (64ull << 20))) {
                scratch_bytes += conv[j].bytes;
                ++j;
            }
            std::vector<std::vector<uint8_t>> scratch(j - i);
            std::vector<ReadJob> reads;
            for (size_t k = i; k < j; ++k) {
                scratch[k - i].resize(conv[k].bytes);
                ReadJob r = conv[k];
                r.dst = scratch[k - i].data();
                reads.push_back(r);
            }
            if (!reader_->read(reads, err)) return false;
            std::atomic<size_t> next{i};
            auto work = [&] {
                for (;;) {
                    const size_t k = next.fetch_add(1);
                    if (k >= j) return;
                    uint8_t* buf = scratch[k - i].data();
                    nvfp4_to_q4k(buf, conv[k].conv_values, conv[k].conv_scale, buf);
                    std::memcpy(conv[k].dst, buf, conv[k].bytes);
                }
            };
            if (workers <= 1 || j - i < 2) {
                work();
            } else {
                std::vector<std::thread> pool;
                for (int t = 1; t < workers; ++t) pool.emplace_back(work);
                work();
                for (auto& t : pool) t.join();
            }
            i = j;
        }
        // grid IQ -> streaming _T slices: read the file slice (src_bytes) into scratch, convert into the pool slice
        i = 0;
        while (i < convt.size()) {
            size_t j = i, scratch_bytes = 0;
            while (j < convt.size() && (j == i || scratch_bytes + convt[j].src_bytes <= (64ull << 20))) {
                scratch_bytes += convt[j].src_bytes;
                ++j;
            }
            std::vector<std::vector<uint8_t>> scratch(j - i);
            std::vector<ReadJob> reads;
            for (size_t k = i; k < j; ++k) {
                scratch[k - i].resize(convt[k].src_bytes);
                ReadJob r = convt[k];
                r.dst = scratch[k - i].data();
                r.bytes = convt[k].src_bytes;
                reads.push_back(r);
            }
            if (!reader_->read(reads, err)) return false;
            std::atomic<size_t> next{i};
            auto work = [&] {
                for (;;) {
                    const size_t k = next.fetch_add(1);
                    if (k >= j) return;
                    convt[k].conv_fn(scratch[k - i].data(), convt[k].dst, convt[k].conv_values);
                }
            };
            if (workers <= 1 || j - i < 2) {
                work();
            } else {
                std::vector<std::thread> pool;
                for (int t = 1; t < workers; ++t) pool.emplace_back(work);
                work();
                for (auto& t : pool) t.join();
            }
            i = j;
        }
        return true;
    }
    auto copy_in = [&](const std::vector<ReadJob>& v) {
        if (dev_backend_) {
            for (const ReadJob& j : v)
                ggml_backend_tensor_set_async(dev_backend_, j.t, j.src ? j.src : j.dst, j.t_off, j.bytes);
            ggml_backend_synchronize(dev_backend_);
        } else {
            for (const ReadJob& j : v) ggml_backend_tensor_set(j.t, j.src ? j.src : j.dst, j.t_off, j.bytes);
        }
    };
    // The slices that read into a host section of their own: a cache entry (already holding a hit, filled by the read
    // that follows) - the section is registered with the device, so the copy out of it is one queued command.  The
    // rest have no such section (no host cache) and go through stage_, which one batch at a time has to reuse.
    std::vector<ReadJob> mem, staged;
    for (const ReadJob& j : jobs)
        if (j.src != nullptr || j.dst != nullptr) mem.push_back(j);
        else staged.push_back(j);
    if (!mem.empty()) {
        std::vector<ReadJob> reads;
        for (const ReadJob& j : mem)
            if (j.src == nullptr && !j.conv_t) reads.push_back(j);
        if (!reads.empty() && !reader_->read(reads, err)) return false;
        for (const ReadJob& j : reads)   // NVFP4 slices land converted in the cache entry (in place: same size)
            if (j.conv) nvfp4_to_q4k((const uint8_t*) j.dst, j.conv_values, j.conv_scale, (uint8_t*) j.dst);
        // _T slices land converted in the cache entry (read at the file's size, converted up)
        for (const ReadJob& j : mem) {
            if (!j.conv_t || j.src != nullptr) continue;
            std::vector<uint8_t> buf(j.src_bytes);
            ReadJob r = j;
            r.dst = buf.data();
            r.bytes = j.src_bytes;
            if (!reader_->read({r}, err)) return false;
            j.conv_fn(buf.data(), j.dst, j.conv_values);
        }
        copy_in(mem);
    }
    for (const ReadJob& j : staged)   // _T conversion needs a host section (the loader keeps it off device pools)
        if (j.conv_t) {
            err = "ExpertPool::stream: a _T slice reached a device pool's staging";
            return false;
        }
    for (size_t i = 0; i < staged.size();) {
        std::vector<ReadJob> batch;   // the slices read in one pass, laid out in stage_
        size_t used = 0;
        while (i < staged.size() && (batch.empty() || used + staged[i].bytes <= stage_size_)) {
            ReadJob j = staged[i++];
            j.dst = (char*) stage_ + used;
            used += j.bytes;
            batch.push_back(j);
        }
        if (!reader_->read(batch, err)) return false;
        for (const ReadJob& j : batch)   // NVFP4 slices convert in the staging section, before the copy
            if (j.conv) nvfp4_to_q4k((const uint8_t*) j.dst, j.conv_values, j.conv_scale, (uint8_t*) j.dst);
        copy_in(batch);
    }
    return true;
}

int ExpertPool::ram_lookup(int layer, int expert) {
    Layer& L = layers_[(size_t) layer];
    Group& G = groups_[(size_t) L.group];
    if (G.ram_n == 0) return -1;
    const auto it = G.ram_at.find((int64_t) layer * n_expert_ + expert);
    if (it == G.ram_at.end()) return -1;
    G.ram_use[(size_t) it->second] = ++tick_;
    return it->second;
}

int ExpertPool::ram_reserve(int layer, int expert) {
    Layer& L = layers_[(size_t) layer];
    Group& G = groups_[(size_t) L.group];
    if (G.ram_n == 0) return -1;
    int s = -1;
    if (G.ram_used < G.ram_n) {
        s = G.ram_used++;
    } else {
        uint64_t best = UINT64_MAX;
        for (int i = 0; i < G.ram_n; ++i)
            if (G.ram_use[(size_t) i] < best) {
                best = G.ram_use[(size_t) i];
                s = i;
            }
        if (const int64_t old = G.ram_key[(size_t) s]; old >= 0) G.ram_at.erase(old);
    }
    const int64_t key = (int64_t) layer * n_expert_ + expert;
    G.ram_key[(size_t) s] = key;
    G.ram_use[(size_t) s] = ++tick_;
    G.ram_at[key] = s;
    return s;
}

size_t ExpertPool::bytes_in_use() const {
    size_t n = 0;
    for (const auto& g : groups_) n += (size_t) g.active * (g.ebytes[0] + g.ebytes[1] + g.ebytes[2]);
    return n;
}

size_t ExpertPool::bytes_cap() const {
    size_t n = 0;
    for (const auto& g : groups_) n += (size_t) g.n_slots * (g.ebytes[0] + g.ebytes[1] + g.ebytes[2]);
    return n;
}

size_t ExpertPool::grow(size_t bytes) {
    const size_t room = bytes_cap() - bytes_in_use();
    if (room == 0 || bytes == 0) return 0;
    const double f = std::min(1.0, (double) bytes / (double) room);   // every group the same share of its room
    size_t taken = 0;
    for (auto& g : groups_) {
        const int add = (int) (f * (g.n_slots - g.active));
        pin_slots(g, g.active, g.active + add);
        g.active += add;
        taken += (size_t) add * (g.ebytes[0] + g.ebytes[1] + g.ebytes[2]);
    }
    bytes_ = bytes_in_use();
    return taken;
}

ggml_tensor* ExpertPool::tensor(int layer, int which) const {
    const int g = layers_[(size_t) layer].group;
    return g < 0 ? nullptr : groups_[(size_t) g].t[which];
}

bool ExpertPool::init(const std::vector<std::vector<ExpertMatrix>>& layers, int n_expert, int min_slots,
                      size_t budget, size_t cap, int forced_slots, size_t ram_bytes, ggml_backend_device* dev,
                      int io_threads, std::string& err) {
    cap = std::max(cap, budget);
    n_expert_ = n_expert;
    io_threads_ = std::max(1, io_threads);
    dev_ = dev;
    host_ptr_ = true;
    if (dev) {
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        host_ptr_ = props.caps.buffer_from_host_ptr;
    }
    usage_.assign(layers.size() * (size_t) n_expert, 0);
    layers_.assign(layers.size(), Layer{});
    std::vector<int> group_layers;   // layers per group
    for (size_t l = 0; l < layers.size(); ++l) {
        if (layers[l].empty()) continue;
        Layer& L = layers_[l];
        for (int w = 0; w < 3; ++w) L.m[w] = layers[l][(size_t) w];
        L.slot_of.assign((size_t) n_expert, -1);
        int found = -1;
        for (size_t g = 0; g < groups_.size() && found < 0; ++g) {
            bool same = true;
            for (int w = 0; w < 3; ++w)
                same = same && groups_[g].type[w] == L.m[w].type && groups_[g].ne0[w] == L.m[w].ne0 &&
                       groups_[g].ne1[w] == L.m[w].ne1;
            if (same) found = (int) g;
        }
        if (found < 0) {
            Group G;
            for (int w = 0; w < 3; ++w) {
                G.type[w] = L.m[w].type;
                G.ne0[w] = L.m[w].ne0;
                G.ne1[w] = L.m[w].ne1;
                G.ebytes[w] = (size_t) ggml_row_size((ggml_type) G.type[w], G.ne0[w]) * (size_t) G.ne1[w];   // the pool slice's bytes (a converted type may differ from the file's)
            }
            groups_.push_back(G);
            group_layers.push_back(0);
            found = (int) groups_.size() - 1;
        }
        L.group = found;
        ++group_layers[(size_t) found];
    }

    // slots: the budget's share of every format's experts, never fewer than one ubatch can touch in a layer
    double full = 0.0;
    for (size_t g = 0; g < groups_.size(); ++g)
        full += (double) group_layers[g] * n_expert *
                (double) (groups_[g].ebytes[0] + groups_[g].ebytes[1] + groups_[g].ebytes[2]);
    const double frac = cap == 0 ? 1.0 : std::min(1.0, (double) cap / full);         // the slots mapped
    const double use = budget == 0 ? 1.0 : std::min(1.0, (double) budget / full);    // the slots in use now
    // a pool tensor holds at most kMaxSlots slots: ggml-metal's matrix-matrix expert kernel (a prompt's slices) maps
    // a tensor's experts with one thread each, at most 1024 - so a format's layers are split into groups of
    // consecutive layers that each stay under it (slots are shared, least recently used first, inside a group)
    constexpr int kMaxSlots = 1024;
    std::vector<Group> formats = std::move(groups_);
    groups_.clear();
    all_resident_ = forced_slots <= 0;
    n_pairs_ = 0;
    for (const Layer& L : layers_) n_pairs_ += L.group >= 0 ? n_expert : 0;
    std::vector<std::vector<int>> by_format(formats.size());   // each format's layers, in order (before re-tagging)
    for (size_t l = 0; l < layers_.size(); ++l)
        if (layers_[l].group >= 0) by_format[(size_t) layers_[l].group].push_back((int) l);
    for (size_t f = 0; f < formats.size(); ++f) {
        const std::vector<int>& ls = by_format[f];
        const double per_layer = forced_slots > 0 ? 0.0 : frac * n_expert;   // slots a layer brings
        // as few groups as keep each under kMaxSlots, the layers spread evenly (so no group is below min_slots and
        // pushed over its share of the budget)
        const int n = (int) ls.size();
        const int hi = forced_slots > 0 ? n : std::max(1, (int) (kMaxSlots / std::max(1.0, per_layer)));
        const int k = (n + hi - 1) / hi;
        for (int c = 0, at = 0; c < k; ++c) {
            const int nl = n / k + (c < n % k ? 1 : 0);
            Group G = formats[f];
            const int all = nl * n_expert;
            int n = forced_slots > 0 ? forced_slots : (int) (per_layer * nl);
            n = std::min({all, std::max(n, min_slots), std::max(kMaxSlots, min_slots)});
            G.n_slots = n;
            G.active = forced_slots > 0 ? n : std::min(n, std::max((int) (use * n_expert * nl), min_slots));
            all_resident_ = all_resident_ && G.active == all;
            if (std::getenv("MNTQ_METAL_POOL_DEBUG"))
                std::fprintf(stderr, "pool group: format %zu, %d layers, %d of %d slots, %.2f MB a slot\n", f, nl,
                             G.active, n, (G.ebytes[0] + G.ebytes[1] + G.ebytes[2]) / 1e6);
            for (int i = 0; i < nl; ++i) layers_[(size_t) ls[(size_t) (at + i)]].group = (int) groups_.size();
            groups_.push_back(G);
            at += nl;
        }
    }

    ggml_init_params ip{ggml_tensor_overhead() * 3 * groups_.size() + 1024, nullptr, true};
    ctx_ = ggml_init(ip);
    for (auto& G : groups_) {
        for (int w = 0; w < 3; ++w) {
            G.t[w] = ggml_new_tensor_3d(ctx_, (ggml_type) G.type[w], G.ne0[w], G.ne1[w], G.n_slots);
            const size_t sz = page_round(ggml_nbytes(G.t[w]));
            void* mem = nullptr;
            ggml_backend_buffer_t buf = nullptr;
            if (dev && !host_ptr_) {   // the device gets its own buffer; the bytes are copied in later
                buf = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev), sz);
                mem = buf ? ggml_backend_buffer_get_base(buf) : nullptr;
            } else {
                mem = host_alloc(sz);
                if (!mem) {
                    err = "cannot allocate " + std::to_string(sz >> 20) + " MiB for the expert pool";
                    return false;
                }
                mem_.push_back({mem, sz});
                buf = dev ? ggml_backend_dev_buffer_from_host_ptr(dev, mem, sz, sz)
                          : ggml_backend_cpu_buffer_from_ptr(mem, sz);
                if (buf && dev) host_pin(mem, sz);
            }
            if (!buf) {
                err = "the GPU could not map the expert pool";
                return false;
            }
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            bufs_.push_back(buf);
            if (ggml_backend_tensor_alloc(buf, G.t[w], mem) != GGML_STATUS_SUCCESS) {
                err = "cannot place an expert pool tensor";
                return false;
            }
        }
        G.owner.assign((size_t) G.n_slots, -1);
        G.last_use.assign((size_t) G.n_slots, 0);
        G.stamp.assign((size_t) G.n_slots, 0);
    }
    if (!host_ptr_) {   // a device pool streams the experts through a host section
        size_t max_slice = 0;
        for (const auto& G : groups_)
            for (int w = 0; w < 3; ++w) max_slice = std::max(max_slice, G.ebytes[w]);
        stage_size_ = std::max<size_t>(64u << 20, max_slice);
        // A section the device can see directly (pinned, registered): writing a slice into a device tensor is then a
        // queued buffer copy, and synchronize() flushes the batch's copies in one submission.  Without it every slice
        // would be its own submission and fence wait, which dominates a streaming pool.
        if (ggml_backend_buffer_type* hb = ggml_backend_dev_host_buffer_type(dev)) {
            stage_buf_ = ggml_backend_buft_alloc_buffer(hb, stage_size_);
            if (stage_buf_) {
                stage_ = ggml_backend_buffer_get_base(stage_buf_);
                dev_backend_ = ggml_backend_dev_init(dev, nullptr);
                if (!dev_backend_) {   // no backend to queue on: fall back to plain memory
                    ggml_backend_buffer_free(stage_buf_);
                    stage_buf_ = nullptr;
                    stage_ = nullptr;
                }
            }
        }
        if (!stage_) {   // plain memory: a synchronous staging copy a slice
            stage_ = host_alloc(stage_size_);
            if (!stage_) {
                err = "cannot allocate the expert staging section";
                return false;
            }
            mem_.push_back({stage_, stage_size_});
        }
    }
    // A host cache of the experts the slots evict, so the next request for one is a memory copy, not an SSD read: on a
    // card whose VRAM cannot hold the expert set, the reads are what leaves it idle (measured on an 8.6 GB card: 1.5 s
    // of compute against 2.6 s of reads).  Only a device pool needs one (a host pool IS host memory), and it is taken
    // from the device's host buffer type: the driver then registers it, and a copy out of it is one queued command.
    if (!host_ptr_ && !all_resident_ && ram_bytes > 0) {
        std::vector<size_t> layers_of(groups_.size(), 0);
        std::vector<size_t> block(groups_.size(), 0);
        std::vector<int> want(groups_.size(), 0);
        double full = 0.0;
        for (const Layer& L : layers_)
            if (L.group >= 0) ++layers_of[(size_t) L.group];
        for (size_t g = 0; g < groups_.size(); ++g) {
            block[g] = groups_[g].ebytes[0] + groups_[g].ebytes[1] + groups_[g].ebytes[2];
            full += (double) layers_of[g] * (double) n_expert * (double) block[g];
        }
        bool ok = full > 0.0;
        for (size_t g = 0; g < groups_.size(); ++g) {
            const double share = (double) layers_of[g] * (double) n_expert * (double) block[g];
            const size_t bytes = (size_t) ((double) ram_bytes * share / full);
            const size_t most = (size_t) layers_of[g] * (size_t) n_expert;
            want[g] = (int) std::min(bytes / std::max<size_t>(block[g], 1), most);
            ok = ok && want[g] >= 1;   // every group needs an entry, or a miss would have nowhere to land
        }
        ggml_backend_buffer_type* hb = ok ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        for (size_t g = 0; hb && g < groups_.size(); ++g) {
            Group& G = groups_[g];
            const size_t bytes = (size_t) want[g] * block[g];
            ggml_backend_buffer* buf = ggml_backend_buft_alloc_buffer(hb, bytes);
            // the host buffer type falls back to plain memory when it cannot pin: without a registration the device
            // would copy through its own staging buffer and fence a slice, which is worse than the SSD
            if (!buf || ggml_backend_buffer_get_type(buf) != hb) {
                if (buf) ggml_backend_buffer_free(buf);
                ok = false;
                break;
            }
            G.ram = (char*) ggml_backend_buffer_get_base(buf);
            if (!G.ram) {
                ggml_backend_buffer_free(buf);
                ok = false;
                break;
            }
            G.ram_buf = buf;
            G.ram_block = block[g];
            G.ram_off[0] = 0;
            G.ram_off[1] = G.ebytes[0];
            G.ram_off[2] = G.ebytes[0] + G.ebytes[1];
            G.ram_n = want[g];
            G.ram_key.assign((size_t) G.ram_n, -1);
            G.ram_use.assign((size_t) G.ram_n, 0);
            ram_bytes_ += bytes;
        }
        if (!ok) {
            for (Group& G : groups_) {
                if (G.ram_buf) ggml_backend_buffer_free(G.ram_buf);
                G.ram_buf = nullptr;
                G.ram = nullptr;
                G.ram_n = G.ram_used = 0;
            }
            ram_bytes_ = 0;
            std::fprintf(stderr, MNTQ_EXE_NAME ": no host cache for the experts (the device cannot hold one): every "
                         "miss reads the SSD\n");
        } else {
            ram_on_ = true;
            std::fprintf(stderr, MNTQ_EXE_NAME ": expert host cache %.2f GB: a pool miss is served from memory\n",
                         ram_bytes_ / 1e9);
        }
    }
    reader_ = new ParallelReader(io_threads);
    bytes_ = bytes_in_use();
    for (auto& G : groups_) pin_slots(G, 0, G.active);

    if (all_resident_) {   // every expert has a fixed slot: read them all now
        std::vector<int> next(groups_.size(), 0);
        std::vector<ReadJob> jobs;
        for (size_t l = 0; l < layers_.size(); ++l) {
            Layer& L = layers_[l];
            if (L.group < 0) continue;
            Group& G = groups_[(size_t) L.group];
            L.base = next[(size_t) L.group];
            for (int e = 0; e < n_expert; ++e) {
                const int s = next[(size_t) L.group]++;
                L.slot_of[(size_t) e] = s;
                G.owner[(size_t) s] = (int) l * n_expert + e;
                for (int w = 0; w < 3; ++w) jobs.push_back(job(G, L.m[w], e, w, s));
            }
        }
        if (!stream(jobs, err)) return false;
    }
    return true;
}

void ExpertPool::count(int layer, const int32_t* experts, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (experts[i] >= 0 && experts[i] < n_expert_) ++usage_[(size_t) layer * n_expert_ + (size_t) experts[i]];
}

bool ExpertPool::warm(const std::vector<std::pair<int, int>>& ranked, std::string& err) {
    if (all_resident_) return true;
    std::vector<int> next(groups_.size(), 0);
    std::vector<std::pair<Layer*, int>> picked;   // (layer, expert) per group slot, in rank order
    std::vector<ReadJob> jobs;
    for (const auto& [l, e] : ranked) {
        if (l < 0 || l >= (int) layers_.size() || e < 0 || e >= n_expert_) continue;
        Layer& L = layers_[(size_t) l];
        if (L.group < 0 || L.slot_of[(size_t) e] >= 0) continue;
        Group& G = groups_[(size_t) L.group];
        int& s = next[(size_t) L.group];
        while (s < G.active && G.owner[(size_t) s] >= 0) ++s;
        if (s >= G.active) continue;
        G.owner[(size_t) s] = l * n_expert_ + e;
        L.slot_of[(size_t) e] = s;
        for (int w = 0; w < 3; ++w) jobs.push_back(job(G, L.m[w], e, w, s));
        picked.push_back({&L, s});
        ++s;
    }
    // rank -> recency: the first-ranked gets the newest tick
    tick_ += picked.size();
    for (size_t i = 0; i < picked.size(); ++i)
        groups_[(size_t) picked[i].first->group].last_use[(size_t) picked[i].second] = tick_ - i;
    return stream(jobs, err);
}

bool ExpertPool::ensure(int layer, const int32_t* experts, size_t n, int32_t* slots, std::string& err) {
    Layer& L = layers_[(size_t) layer];
    Group& G = groups_[(size_t) L.group];
    for (size_t i = 0; i < n; ++i)   // checked before any slot changes hands
        if (experts[i] < 0 || experts[i] >= n_expert_) {
            err = "router selected expert " + std::to_string(experts[i]) + " of " + std::to_string(n_expert_);
            return false;
        }
    ++call_;
    std::vector<ReadJob> jobs;
    std::vector<int> filled;   // slots this call reads into: emptied again if the read fails
    std::vector<std::pair<Group*, int>> reserved;   // host cache entries this call filled (dropped if the read fails)
    for (size_t i = 0; i < n; ++i) {
        const int e = experts[i];
        int s = L.slot_of[(size_t) e];
        if (s >= 0) {
            ++hits;
        } else {
            ++misses;
            uint64_t best = UINT64_MAX;
            for (int c = 0; c < G.active; ++c)
                if (G.stamp[(size_t) c] != call_ && G.last_use[(size_t) c] < best) {
                    best = G.last_use[(size_t) c];
                    s = c;
                }
            if (s < 0) {
                err = "the expert pool has fewer slots than one layer needs";
                return false;
            }
            if (const int o = G.owner[(size_t) s]; o >= 0)
                layers_[(size_t) (o / n_expert_)].slot_of[(size_t) (o % n_expert_)] = -1;
            G.owner[(size_t) s] = layer * n_expert_ + e;
            L.slot_of[(size_t) e] = s;
            filled.push_back(s);
            // the host cache: what it holds is copied straight into the slot, what it does not is read into an entry
            // (and copied from there), so only a cache miss touches the SSD
            const int cached = ram_lookup(layer, e);
            if (cached >= 0) {
                ++ram_hits;
                for (int w = 0; w < 3; ++w) {
                    ReadJob j = job(G, L.m[w], e, w, s);
                    j.src = G.ram + (size_t) cached * G.ram_block + G.ram_off[w];
                    j.conv = false;   // the cache entry already holds the converted bytes
                    j.conv_t = false;
                    jobs.push_back(j);
                }
            } else {
                const int fresh = ram_reserve(layer, e);
                if (fresh >= 0) ++ram_misses;
                for (int w = 0; w < 3; ++w) {
                    ReadJob j = job(G, L.m[w], e, w, s);
                    if (fresh >= 0) j.dst = G.ram + (size_t) fresh * G.ram_block + G.ram_off[w];
                    jobs.push_back(j);
                    bytes_read += G.ebytes[w];
                }
                if (fresh >= 0) reserved.push_back({&G, fresh});
            }
        }
        ++usage_[(size_t) layer * n_expert_ + (size_t) e];
        G.last_use[(size_t) s] = ++tick_;
        G.stamp[(size_t) s] = call_;
        slots[i] = s;
    }
    if (jobs.empty()) return true;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = stream(jobs, err);
    io_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!ok) {
        for (const int s : filled) {
            const int o = G.owner[(size_t) s];
            layers_[(size_t) (o / n_expert_)].slot_of[(size_t) (o % n_expert_)] = -1;
            G.owner[(size_t) s] = -1;
        }
        for (const auto& [g, entry] : reserved)   // what they hold was never read: let the LRU take them again
            if (g->ram_key[(size_t) entry] >= 0) {
                g->ram_at.erase(g->ram_key[(size_t) entry]);
                g->ram_key[(size_t) entry] = -1;
                g->ram_use[(size_t) entry] = 0;
            }
    }
    return ok;
}

}  // namespace mntq::metal

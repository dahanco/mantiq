// src/kernels/ngram.cpp - P2.S4: the PLE n-gram hash and the IQ4_NL table read.
//
// See include/strata/kernels/ngram.hpp for the semantics, the rival readings, and the note on MADV_RANDOM.
#include "strata/kernels/ngram.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/ngram/ple_reader.hpp"

#include <cuda_runtime.h>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <fstream>

#if defined(_WIN32)
// `PrefetchVirtualMemory` (memoryapi.h, Windows 8+) is the whole point of the change in `gather` below.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif

namespace strata::kernels {

namespace {
/// The A/B arm.  Host-token-path only, so it needs no atomics; see the note on `ple_prefetch_enable`.
bool g_ple_prefetch = true;
}  // namespace

void ple_prefetch_enable(bool on) { g_ple_prefetch = on; }
bool ple_prefetch_enabled() { return g_ple_prefetch; }

PleConsts ple_artifact_consts() {
    // Verbatim.  Written once here rather than derived, because `head_offsets` is
    // ALSO in the metadata as its own array - and deriving one from the other would hide a mismatch between
    // them instead of surfacing it.  The parity test checks the two agree.
    PleConsts c{};
    c.mult[0] = 23703573157769ull;
    c.mult[1] = 20109073645365ull;
    c.mult[2] = 8052911324071ull;
    const uint64_t vocab[PLE_N_HEADS] = {
        20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
        20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171};
    const uint64_t offset[PLE_N_HEADS] = {
        0,        20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
        160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275};
    for (int i = 0; i < PLE_N_HEADS; ++i) {
        c.vocab[i] = vocab[i];
        c.offset[i] = offset[i];
    }
    return c;
}

uint64_t ngram_mixed(const int64_t* ctx, const uint64_t* mult, int n) {
    // The first term is an ASSIGNMENT and the rest are XORed into it, which is how the source writes it
    // (`uint64_t mixed = ctx[0]*m[0]; for j=1.. mixed ^= ctx[j]*m[j];`).  Every product wraps mod 2^64,
    // which is what the `(uint64_t)` casts in the source make explicit.
    uint64_t mixed = (uint64_t) ctx[0] * mult[0];
    for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * mult[j];
    return mixed;
}

void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out) {
    const int n_prev = NGRAM_SIZE - 1;
    for (int i = 0; i < n_tokens; ++i) {
        int64_t ctx[NGRAM_SIZE];
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < NGRAM_SIZE; ++s) {
            // `prev` is OLDEST FIRST, so predecessor `s` positions back is entry (n_prev - s): s=1 reads the
            // NEWEST.  Reading index (s-1) instead walks the window backwards, which still produces indices
            // in range and so cannot be caught by a range check - only by an oracle.
            const int32_t t = cut ? TOKEN_NULL : prev[i * n_prev + (n_prev - s)];
            // The cut is evaluated BEFORE the value is stored, so the position whose predecessor was EOS is
            // itself EOS.  Storing first and then cutting would leave position s holding the real token while
            // position s+1 became EOS - one token of history too much.
            cut = cut || t < 0 || t == PLE_EOS_TOKEN_ID;
            ctx[s] = cut ? PLE_EOS_TOKEN_ID : t;
        }
        for (int n = 2; n <= NGRAM_SIZE; ++n) {
            const uint64_t mixed = ngram_mixed(ctx, c.mult, n);
            const int base = (n - 2) * HEADS_PER_NGRAM;
            for (int g = 0; g < HEADS_PER_NGRAM; ++g) {
                const int h = base + g;
                out[i * PLE_N_HEADS + h] = (uint32_t) (mixed % c.vocab[h] + c.offset[h]);
            }
        }
    }
}

namespace {
const int8_t kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
}

int iq4nl_code(int code) { return kIq4Nl[code & 15]; }

void iq4nl_dequant_row(const uint8_t* row, float* out160) {
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 18;
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        const float d = f32_from_f16(dbits);
        const uint8_t* qs = blk + 2;
        // SPLIT HALVES: qs[j] holds elements j and j+16, not 2j and 2j+1.
        for (int j = 0; j < 16; ++j) {
            out160[b * 32 + j] = d * (float) kIq4Nl[qs[j] & 0x0F];
            out160[b * 32 + j + 16] = d * (float) kIq4Nl[qs[j] >> 4];
        }
    }
}

void q8_0_dequant_row(const uint8_t* row, float* out160) {
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 34;
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        const float d = f32_from_f16(dbits);
        const int8_t* qs = (const int8_t*) (blk + 2);
        // IN ORDER: Q8_0 keeps element j in qs[j] (no split halves, no codebook, no offset).
        for (int j = 0; j < 32; ++j) out160[b * 32 + j] = d * (float) qs[j];
    }
}

void bf16_dequant_row(const uint8_t* row, float* out160) {
    // Swift GSQ stores the PLE table as BF16: one uint16 per element, no blocks. Shifting the bits into
    // a float's high half is an exact widening (the low 16 bits are zero).
    const uint16_t* x = (const uint16_t*) row;
    for (int j = 0; j < PLE_HEAD_DIM; ++j) {
        const uint32_t bits = (uint32_t) x[j] << 16;
        float f;
        std::memcpy(&f, &bits, sizeof f);
        out160[j] = f;
    }
}

namespace {
enum class PleRowType { Iq4Nl, Q8_0, Bf16 };

void dequant_row(PleRowType type, const uint8_t* row, float* out) {
    if (type == PleRowType::Q8_0) q8_0_dequant_row(row, out);
    else if (type == PleRowType::Bf16) bf16_dequant_row(row, out);
    else iq4nl_dequant_row(row, out);
}
}  // namespace

// ---------------------------------------------------------------------------------------------------
struct PleTable::Impl {
    GgufFile* file = nullptr;
    const uint8_t* data = nullptr;   // (the mapped table; rows at/after pinned_rows are read from here)
    // The pinned copy (warm's budget path): a private anonymous buffer holding the table's first
    // pinned_rows rows, VirtualLock/mlock-ed so the OS cannot trim them. Null until pinning succeeds.
    uint8_t* pinned_buf = nullptr;
    uint64_t pinned_bytes = 0;
    uint64_t pinned_rows = 0;
    bool pinned_locked = false;
    bool pinned_registered = false;   // (locked via cudaHostRegister instead of VirtualLock/mlock)
    uint64_t n_rows = 0;
    int row_bytes = PLE_IQ4NL_ROW_BYTES;
    PleRowType type = PleRowType::Iq4Nl;
    mutable uint64_t bytes_read = 0;
    // Direct mode (plan v0.3 P2): the mapping above is released after the header parse and every row comes
    // from an unbuffered SSD read into `raw`.
    PleIo mode = PleIo::Mmap;
    strata::ngram::PleReader reader;
    strata::ngram::PleReader::Ticket ticket;
    bool pending = false;
    uint32_t rows[PLE_N_HEADS] = {};
    uint8_t raw[PLE_N_HEADS * PLE_MAX_ROW_BYTES] = {};
};

PleTable::PleTable() : impl_(new Impl) {}
PleTable::~PleTable() { close(); delete impl_; }

bool PleTable::open(const std::string& gguf_path, std::string& err) {
    return open(gguf_path, err, PleIoOptions{});
}

bool PleTable::open(const std::string& gguf_path, std::string& err, const PleIoOptions& io) {
    close();
    try {
        impl_->file = new GgufFile(gguf_path);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    const TensorInfo* t = impl_->file->find("per_layer_token_embd.weight");
    if (t == nullptr) {
        err = "per_layer_token_embd.weight is not in " + gguf_path;
        close();
        return false;
    }
    // [160, 320001536]: ne0 = 160 is the FAST axis, so the ROW index is shape[1] and a row is contiguous.
    if (t->shape.size() != 2 || t->shape[0] != (uint64_t) PLE_HEAD_DIM) {
        err = "per_layer_token_embd.weight has an unexpected shape";
        close();
        return false;
    }
    // IQ4_NL is the original's table; Q8_0 is what Qwen4's published Q8_K_XL stores.  A row is PLE_HEAD_DIM
    // values either way - only the block encoding (18 vs 34 bytes) differs.
    if (std::strcmp(t->type_name(), "IQ4_NL") == 0) {
        impl_->type = PleRowType::Iq4Nl;
        impl_->row_bytes = PLE_IQ4NL_ROW_BYTES;
    } else if (std::strcmp(t->type_name(), "Q8_0") == 0) {
        impl_->type = PleRowType::Q8_0;
        impl_->row_bytes = PLE_Q8_0_ROW_BYTES;
    } else if (std::strcmp(t->type_name(), "BF16") == 0) {
        impl_->type = PleRowType::Bf16;
        impl_->row_bytes = PLE_HEAD_DIM * (int) sizeof(uint16_t);
    } else {
        err = std::string("per_layer_token_embd.weight is ") + t->type_name() + ", not IQ4_NL, Q8_0 or BF16";
        close();
        return false;
    }
    impl_->n_rows = t->shape[1];
    impl_->data = impl_->file->tensor_data(*t);

    // THE CHECK THAT MAKES THE OFFSET FALSIFIABLE.  The manifest's `shard2_tensor.offset` is 0, but that is
    // the offset within the GGUF's DATA SECTION: the file's first 192 bytes are a header, and reading at 0
    // would decode the header plus 192 bytes of shifted rows - still plausible IQ4_NL, and wrong for every
    // row.  `GgufFile` parses the header, so `tensor_data` is already correct; this asserts the tensor
    // exactly fills the file from there, which is what makes the whole arrangement checkable rather than
    // assumed.  A wrong data offset would leave a different remainder.
    // A shard may hold other tensors too (Swift 1.5's shard 1 holds layers 0-12 and the table): the table must
    // then fit inside the file at its own offset; alone in its shard (the original's shard 2) it fills it exactly.
    const uint64_t need = impl_->n_rows * (uint64_t) impl_->row_bytes;
    const uint64_t have = impl_->file->file_size() - impl_->file->data_start();
    const bool alone = impl_->file->tensors().size() == 1;
    if (alone ? need != have : t->offset + need > have) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "PLE table size mismatch: %llu rows x %d B = %llu at offset %llu, but the file holds %llu from "
                      "data_start %llu",
                      (unsigned long long) impl_->n_rows, impl_->row_bytes, (unsigned long long) need,
                      (unsigned long long) t->offset, (unsigned long long) have,
                      (unsigned long long) impl_->file->data_start());
        err = buf;
        close();
        return false;
    }
    if (io.mode == PleIo::Ram) {
        // The pages are warmed AFTER the expert arena is loaded (generate.cpp calls `warm` once the session is
        // up): warming here would be evicted by the 10 GiB arena that loads next, which is exactly what the
        // first attempt measured.  Mode Ram also skips the per-token prefetch in `issue`.
    }
    if (io.mode == PleIo::Direct) {
        // The parse above is the validated source of the offset; the mapping itself is not kept, so no page of
        // the table can enter this process's working set or the file cache through it.
        const uint64_t table_offset = impl_->file->data_start() + t->offset;
        const uint64_t n_rows = impl_->n_rows;
        delete impl_->file;
        impl_->file = nullptr;
        impl_->data = nullptr;
        if (!impl_->reader.open(gguf_path, table_offset, n_rows, io.max_inflight, io.cache_rows, err, io.io_thread,
                                 (uint32_t) impl_->row_bytes)) {
            close();
            return false;
        }
        impl_->n_rows = n_rows;
    }
    impl_->mode = io.mode;
    return true;
}

namespace {
// A private anonymous buffer locked into physical RAM, or null (with `why`): the caller falls back to
// the file-cache warm. On Windows the lock is VirtualLock - tried once as-is, then once more after
// raising the process working-set maximum (a multi-GiB lock needs the room in the working set).
// Allocates `bytes` of private anonymous memory (null with `why` on failure). The caller copies into
// it first - the arena locks a loaded arena, for the same reason: untouched pages are not yet in the
// working set for VirtualLock to keep.
uint8_t* ple_pin_alloc(uint64_t bytes, std::string& why) {
#if defined(_WIN32)
    void* p = VirtualAlloc(nullptr, (SIZE_T) bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!p) why = "VirtualAlloc failed (" + std::to_string((unsigned long) GetLastError()) + ")";
    return (uint8_t*) p;
#elif defined(__unix__) || defined(__APPLE__)
    void* p = mmap(nullptr, (size_t) bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { why = "mmap(ANONYMOUS) failed"; return nullptr; }
    return (uint8_t*) p;
#else
    (void) bytes;
    why = "pinning is not implemented on this platform";
    return nullptr;
#endif
}

// Locks as much of a copied buffer as the working set allows and returns that prefix length (0 with
// `why` when nothing could be locked). Windows follows strata::platform::lock_resident's proven route:
// locked pages count against the minimum working set, so raise the minimum by the region plus margin
// (soft limits - the maximum is not enforced), then VirtualLock in 1 GiB chunks. If raising the minimum
// by the whole buffer is refused (the arena's own minimum already consumed the quota), retry with what
// is genuinely available less a 2 GiB OS headroom.
uint64_t ple_pin_lock(uint8_t* p, uint64_t bytes, std::string& why, bool& registered) {
    registered = false;
#if defined(_WIN32)
    HANDLE self = GetCurrentProcess();
    SIZE_T min_ws = 0, max_ws = 0;
    DWORD ws_flags = 0;
    const SIZE_T margin = (SIZE_T) 512 << 20;
    // (the current working-set size, not the Ex hard limits: the minimum must cover what is resident
    // now plus the new lock - basing it on the hard minimum under-raises it once the arena has grown)
    SIZE_T cur_ws = 0;
    {
        PROCESS_MEMORY_COUNTERS cnt{};
        cnt.cb = sizeof cnt;
        if (GetProcessMemoryInfo(self, &cnt, sizeof cnt)) cur_ws = cnt.WorkingSetSize;
    }
    const SIZE_T base_ws = cur_ws ? cur_ws : min_ws;
    bool have_limits = GetProcessWorkingSetSizeEx(self, &min_ws, &max_ws, &ws_flags) != 0;
    unsigned long set_err = 0;
    if (have_limits) {
        // (the hard maximum is what VirtualLock is quota'd by, and only HARDWS_MAX_ENABLE raises it -
        // measured: the DISABLE flags leave it put, which is why the arena's own lock stops at ~4.5 GiB
        // under this process's ~5.4 GiB hard max. Raise the hard max above the new minimum, never below
        // the current working set.)
        const SIZE_T new_min = base_ws + (SIZE_T) bytes + margin;
        const SIZE_T new_max = max_ws > new_min + margin ? max_ws : new_min + margin;
        if (new_max > max_ws &&
            !SetProcessWorkingSetSizeEx(self, new_min, new_max, QUOTA_LIMITS_HARDWS_MAX_ENABLE))
            set_err = (unsigned long long) GetLastError();
    }
    const uint64_t chunk = 1ull << 30;
    uint64_t off = 0;
    for (; off < bytes; off += chunk) {
        const uint64_t n = bytes - off < chunk ? bytes - off : chunk;
        if (!VirtualLock(p + off, (SIZE_T) n)) break;
    }
    if (off == 0) {
        char buf[320];
        std::snprintf(buf, sizeof buf,
                      "VirtualLock failed (%llu); ws min %.2f GiB max %.2f GiB current %.2f GiB set err %lu",
                      (unsigned long long) GetLastError(), (double) min_ws / 1073741824.0,
                      (double) max_ws / 1073741824.0, (double) base_ws / 1073741824.0, set_err);
        why = buf;
        // (the driver's own pinning needs no working-set quota: cudaHostRegister locks the pages the
        // same way the expert arena's slices are pinned - try it before giving up)
        if (cudaHostRegister(p, (size_t) bytes, cudaHostRegisterPortable) == cudaSuccess) {
            registered = true;
            return bytes;
        }
        const cudaError_t e = cudaGetLastError();
        why += "; cudaHostRegister failed (" + std::string(cudaGetErrorString(e)) + ")";
    }
    return off;
#elif defined(__unix__) || defined(__APPLE__)
    if (mlock(p, (size_t) bytes) != 0) { why = "mlock failed"; return 0; }
    (void) bytes;
    return bytes;
#else
    (void) p; (void) bytes;
    why = "pinning is not implemented on this platform";
    return 0;
#endif
}

void ple_pin_free(uint8_t* p, uint64_t bytes, bool locked, bool registered = false) {
    if (!p) return;
#if defined(_WIN32)
    if (registered) (void) cudaHostUnregister(p);
    else if (locked) (void) VirtualUnlock(p, (SIZE_T) bytes);
    VirtualFree(p, 0, MEM_RELEASE);
#elif defined(__unix__) || defined(__APPLE__)
    if (locked) (void) munlock(p, (size_t) bytes);
    (void) munmap(p, (size_t) bytes);
#else
    (void) bytes; (void) locked; (void) registered; (void) p;
#endif
}
}  // namespace

void PleTable::close() {
    impl_->reader.close();
    impl_->pending = false;
    impl_->mode = PleIo::Mmap;
    ple_pin_free(impl_->pinned_buf, impl_->pinned_bytes, impl_->pinned_locked, impl_->pinned_registered);
    impl_->pinned_buf = nullptr;
    impl_->pinned_bytes = 0;
    impl_->pinned_rows = 0;
    impl_->pinned_locked = false;
    impl_->pinned_registered = false;
    delete impl_->file;
    impl_->file = nullptr;
    impl_->data = nullptr;
    impl_->n_rows = 0;
}

bool PleTable::is_open() const { return impl_->data != nullptr || impl_->reader.is_open(); }
PleIo PleTable::mode() const { return impl_->mode; }
bool PleTable::warm(std::string& err, uint64_t already_allocated) {
    if (impl_->data == nullptr) {
        err = "the PLE table has no mapping to warm";
        return false;
    }
    // One read a page: the fault brings the whole 4 KiB page in, and the mapping's pages are the file cache, so
    // the resident cost is the table once (a copy doubled it and made cublasCreate fail on this 32 GB box).
    const uint64_t need = impl_->n_rows * (uint64_t) impl_->row_bytes;
    uint64_t warm_bytes = need;   // (the prefix actually faulted in; the full table unless the budget below cuts it)
    uint64_t ple_budget = 0, pin_target = 0, ple_avail = 0;
    if (const char* v = std::getenv("MNTQ_EXPERT_RAM_GB")) {
        const double gb = std::atof(v);
        if (gb >= 0.0) ple_budget = (uint64_t) (gb * 1073741824.0);
    }
#if defined(_WIN32)
    // Do not warm a table that will not fit beside the expert arena: the process would page the arena's own hot
    // rows and lose more than the gather costs. The 1 GiB is the OS/process working room (2 GiB refused the warm
    // on a 32 GB box whose serve mode had 12.2 GiB free against a 10.7 GiB table).
    //
    // Manual tiering overrides the refusal, not the headroom: when MNTQ_EXPERT_RAM_GB names a budget that
    // covers the table plus a 2 GiB OS headroom, the user has asked for the table resident, so the warm
    // proceeds even though ulAvailPhys (free + standby) is short of the table - the faulted file pages evict
    // other standby pages first, and only the 2 GiB headroom is kept inviolate.
    //
    // When the budget cannot cover the whole table (a 35 GiB+ PLE on a 32 GB box), warming nothing was the
    // wrong answer: warm the prefix the remaining budget allows - budget less what the caller already holds
    // in RAM (`already_allocated`: the expert arena and the pinned embedding) - gated on at least the 2 GiB
    // headroom being free to start. Rows are hashed across the whole table, so a prefix is a partial cache,
    // not a partial semantics: the rest still faults on demand through the mapping.
    {
        MEMORYSTATUSEX st{};
        st.dwLength = sizeof st;
        const uint64_t avail = GlobalMemoryStatusEx(&st) ? (uint64_t) st.ullAvailPhys : 0;
        ple_avail = avail;
        const uint64_t budget = ple_budget;
        const uint64_t headroom = budget ? (2ull << 30) : (1ull << 30);
        const bool forced = budget >= need + headroom && avail >= headroom;
        if (avail != 0 && avail < need + headroom && !forced) {
            const uint64_t remaining = budget > already_allocated ? budget - already_allocated : 0;
            uint64_t partial = budget && avail >= headroom ? std::min(need, remaining) : 0;
            partial &= ~uint64_t(4095);   // (whole pages only: the touch loop's granularity)
            if (partial >= (64ull << 20)) {
                warm_bytes = partial;
                std::fprintf(stderr, "mntq generate: PLE table: warming %.2f GiB of %.2f GiB (prefix) on the "
                                     "explicit RAM budget (%.1f GiB free)\n",
                             (double) warm_bytes / (1024.0 * 1024.0 * 1024.0),
                             (double) need / (1024.0 * 1024.0 * 1024.0),
                             (double) avail / (1024.0 * 1024.0 * 1024.0));
            } else {
                impl_->mode = PleIo::Mmap;   // keep the mapping's per-token prefetch
                char buf[224];
                std::snprintf(buf, sizeof buf,
                              "only %.1f GiB free, the table needs %.1f GiB + %.1f GiB; keeping the mapping",
                              (double) avail / (1024.0 * 1024.0 * 1024.0), (double) need / (1024.0 * 1024.0 * 1024.0),
                              (double) headroom / (1024.0 * 1024.0 * 1024.0));
                err = buf;
                return false;
            }
        }
        if (forced && avail < need + headroom)
            std::fprintf(stderr, "mntq generate: PLE table: warming %.1f GiB into the file cache on the "
                                 "explicit RAM budget (%.1f GiB free)\n",
                         (double) need / (1024.0 * 1024.0 * 1024.0), (double) avail / (1024.0 * 1024.0 * 1024.0));
        // (the pin target: what of the table the explicit budget still allows, beside what is allocated)
        if (budget && avail >= headroom) {
            const uint64_t remaining = budget > already_allocated ? budget - already_allocated : 0;
            pin_target = std::min(need, remaining) & ~uint64_t(4095);
        }
    }
#else
    if (ple_budget) {   // (no avail reading here: the allocation/lock failure path below is the bound)
        const uint64_t remaining = ple_budget > already_allocated ? ple_budget - already_allocated : 0;
        pin_target = std::min(need, remaining) & ~uint64_t(4095);
    }
#endif
    // Pinned residency (manual tiering): copy the budgeted prefix into a private anonymous buffer and
    // lock it, so the Memory Manager cannot trim it back to the SSD. The source pages faulted in by the
    // copy are file-cache pages the lock's pressure evicts behind the copy cursor - transient, not doubled
    // residency. Any failure (allocation, lock, privilege) warns and falls through to the touch warm.
    if (pin_target >= (64ull << 20) && !impl_->pinned_buf) {
        // (locked pages must be physical now: bound the pin by what is free less the 2 GiB headroom,
        // measured before the copy faults its own pages in)
        if (ple_avail) {
            const uint64_t affordable = ple_avail > (2ull << 30) ? ple_avail - (2ull << 30) : 0;
            pin_target = std::min(pin_target, affordable);
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::string why;
        uint8_t* buf = pin_target >= (64ull << 20) ? ple_pin_alloc(pin_target, why) : nullptr;
        if (buf) std::memcpy(buf, impl_->data, (size_t) pin_target);   // (fault the copy in before locking it)
        bool registered = false;
        uint64_t locked_bytes = buf ? ple_pin_lock(buf, pin_target, why, registered) : 0;
        if (buf && locked_bytes >= (64ull << 20)) {
            pin_target = (locked_bytes / (uint64_t) impl_->row_bytes) * (uint64_t) impl_->row_bytes;
            impl_->pinned_buf = buf;
            impl_->pinned_bytes = pin_target;
            impl_->pinned_rows = pin_target / (uint64_t) impl_->row_bytes;
            impl_->pinned_locked = true;
            impl_->pinned_registered = registered;
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (pin_target >= need)
                std::fprintf(stderr, "mntq generate: PLE table: %.1f GiB pinned into a locked anonymous arena "
                                     "(%.1f s)\n",
                             (double) need / (1024.0 * 1024.0 * 1024.0), secs);
            else
                std::fprintf(stderr, "mntq generate: PLE table: %.2f GiB of %.2f GiB pinned (prefix) into a "
                                     "locked anonymous arena (%.1f s)\n",
                             (double) pin_target / (1024.0 * 1024.0 * 1024.0),
                             (double) need / (1024.0 * 1024.0 * 1024.0), secs);
            err.clear();
            return true;
        }
        if (buf) ple_pin_free(buf, pin_target, locked_bytes > 0);
        std::fprintf(stderr, "mntq generate: PLE table: pinning %.2f GiB failed (%s); falling back to the "
                             "file-cache warm\n",
                     (double) pin_target / (1024.0 * 1024.0 * 1024.0),
                     why.empty() ? "insufficient lockable memory" : why.c_str());
    }
    const auto t0 = std::chrono::steady_clock::now();
#if defined(_WIN32)
    // One prefetch a 64 MiB chunk before the touch loop: the 4 KiB faults of a serial scan measured ~1.1 GB/s,
    // and this lets the reads overlap (hint only; a range it does not fetch is faulted by the touch below).
    {
        constexpr uint64_t kChunk = 64ull << 20;
        std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
        ranges.reserve((size_t) (warm_bytes / kChunk) + 1);
        for (uint64_t off = 0; off < warm_bytes; off += kChunk)
            ranges.push_back({(PVOID) (impl_->data + off), (SIZE_T) std::min<uint64_t>(kChunk, warm_bytes - off)});
        if (!ranges.empty()) (void) PrefetchVirtualMemory(GetCurrentProcess(), ranges.size(), ranges.data(), 0);
    }
#endif
    volatile uint8_t sink = 0;
    for (uint64_t off = 0; off < warm_bytes; off += 4096) sink = (uint8_t) (sink ^ impl_->data[off]);
    (void) sink;
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (warm_bytes < need)
        std::fprintf(stderr, "mntq generate: PLE table: %.2f GiB of %.2f GiB partially warmed into the file "
                             "cache (%.1f s)\n",
                     (double) warm_bytes / (1024.0 * 1024.0 * 1024.0), (double) need / (1024.0 * 1024.0 * 1024.0),
                     secs);
    else
        std::fprintf(stderr, "mntq generate: PLE table: %.1f GiB warmed into the file cache (%.1f s)\n",
                     (double) need / (1024.0 * 1024.0 * 1024.0), secs);
    err.clear();
    return true;
}
uint64_t PleTable::rows() const { return impl_->n_rows; }
uint64_t PleTable::bytes_read() const { return impl_->bytes_read; }

void PleTable::read_row(uint32_t row, float* out160) const {
    if (impl_->mode == PleIo::Direct && impl_->reader.is_open()) {
        uint8_t raw[PLE_MAX_ROW_BYTES];
        std::string err;
        const auto t = impl_->reader.issue(&row, 1, raw);
        if (!impl_->reader.collect(t, err)) {
            std::memset(out160, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
            return;
        }
        dequant_row(impl_->type, raw, out160);
        impl_->bytes_read += (uint64_t) impl_->row_bytes;
        return;
    }
    if (impl_->data == nullptr || row >= impl_->n_rows) {
        std::memset(out160, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
        return;
    }
    const uint8_t* src_row = impl_->pinned_buf && row < impl_->pinned_rows
        ? impl_->pinned_buf + (size_t) row * impl_->row_bytes
        : impl_->data + (size_t) row * impl_->row_bytes;
    dequant_row(impl_->type, src_row, out160);
    impl_->bytes_read += (uint64_t) impl_->row_bytes;
}

bool PleTable::issue(const uint32_t* rows16) {
    std::memcpy(impl_->rows, rows16, sizeof impl_->rows);
    if (impl_->mode == PleIo::Direct) {
        if (impl_->pending) return false;              // one token in flight per table
        impl_->ticket = impl_->reader.issue(impl_->rows, PLE_N_HEADS, impl_->raw);
        impl_->pending = true;
        return true;
    }
#if defined(_WIN32)
    if (impl_->mode == PleIo::Mmap && impl_->data != nullptr && g_ple_prefetch) {
        WIN32_MEMORY_RANGE_ENTRY ranges[PLE_N_HEADS];
        ULONG_PTR n = 0;
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            if (rows16[h] >= impl_->n_rows) continue;
            ranges[n].VirtualAddress = (PVOID) (impl_->data + (size_t) rows16[h] * impl_->row_bytes);
            ranges[n].NumberOfBytes = (SIZE_T) impl_->row_bytes;
            ++n;
        }
        if (n > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), n, ranges, 0);
    }
#endif
    impl_->pending = true;
    return true;
}

bool PleTable::collect(float* out2560, std::string& err) {
    if (!impl_->pending) { err = "PleTable::collect without issue"; return false; }
    impl_->pending = false;
    if (impl_->mode == PleIo::Direct) {
        if (!impl_->reader.collect(impl_->ticket, err)) return false;
        for (int h = 0; h < PLE_N_HEADS; ++h)
            dequant_row(impl_->type, impl_->raw + (size_t) h * impl_->row_bytes,
                        out2560 + (size_t) h * PLE_HEAD_DIM);
        impl_->bytes_read += (uint64_t) PLE_N_HEADS * impl_->row_bytes;
        return true;
    }
    for (int h = 0; h < PLE_N_HEADS; ++h) read_row(impl_->rows[h], out2560 + (size_t) h * PLE_HEAD_DIM);
    return true;
}

bool PleTable::gather_batch(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) {
    if (impl_->pending) { err = "PleTable::gather_batch while a token is in flight"; return false; }
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    if (impl_->mode == PleIo::Direct) {
        std::vector<uint8_t> raw(n * (size_t) impl_->row_bytes);
        const auto ticket = impl_->reader.issue(rows, n, raw.data());
        if (!impl_->reader.collect(ticket, err)) return false;
        for (size_t i = 0; i < n; ++i)
            dequant_row(impl_->type, raw.data() + i * impl_->row_bytes, out + i * PLE_HEAD_DIM);
        impl_->bytes_read += (uint64_t) n * impl_->row_bytes;
        return true;
    }
    for (size_t i = 0; i < n; ++i) read_row(rows[i], out + i * PLE_HEAD_DIM);
    return true;
}

bool PleTable::gather_raw_iq4nl(const uint32_t* rows, size_t n_tokens, uint8_t* out) const {
    // MNTQ_PLE_COMPACT: the mapped table's raw IQ4_NL rows.  Direct mode has no mapping (impl_->data is null),
    // so it cannot take this path - the caller falls back to gather_batch's SSD read.  A Q8_0 table has no raw
    // IQ4_NL rows either (the device dequant reads 18-byte blocks), so it falls back the same way.
    if (impl_->mode == PleIo::Direct || impl_->data == nullptr || impl_->type != PleRowType::Iq4Nl) return false;
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    for (size_t i = 0; i < n; ++i) {
        uint8_t* o = out + i * PLE_ROW_BYTES;
        if (rows[i] >= impl_->n_rows) {
            // A row past the table decodes to +0.0f (read_row / iq4nl_dequant_row write the same): scale 0 and
            // code 8 (value +1) in every nibble.  All-zero bytes would decode to -0.0f (scale 0 times code 0's
            // -127) on the device, which is not bitwise equal.
            for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
                uint8_t* blk = o + (size_t) b * 18;
                std::memset(blk, 0, 2);
                std::memset(blk + 2, 0x88, 16);
            }
        } else {
            const uint8_t* src_row = impl_->pinned_buf && rows[i] < impl_->pinned_rows
                ? impl_->pinned_buf + (size_t) rows[i] * PLE_ROW_BYTES
                : impl_->data + (size_t) rows[i] * PLE_ROW_BYTES;
            std::memcpy(o, src_row, PLE_ROW_BYTES);
        }
    }
    impl_->bytes_read += (uint64_t) n * PLE_ROW_BYTES;
    return true;
}

void PleTable::set_injected_delay_us(double us) { impl_->reader.set_injected_delay_us(us); }

std::string PleTable::io_report() const {
    if (impl_->mode != PleIo::Direct || !impl_->reader.is_open()) return {};
    const strata::ngram::ReaderStats& s = impl_->reader.stats();
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "ple io: %llu rows, %.1f%% row-cache hits, %llu SSD reads (%.1f MB), read p50 %.0f us p99 %.0f us, "
                  "blocked %.3f ms total (submit %.3f ms), cache %llu/%llu rows",
                  (unsigned long long) s.requests, s.requests ? 100.0 * (double) s.cache_hits / (double) s.requests : 0.0,
                  (unsigned long long) s.reads, (double) s.bytes / 1e6, s.percentile(0.5), s.percentile(0.99),
                  s.wait_us / 1000.0, s.submit_us / 1000.0, (unsigned long long) impl_->reader.cache_size(),
                  (unsigned long long) impl_->reader.cache_capacity());
    return buf;
}

void PleTable::gather(const uint32_t* rows16, float* out2560) const {
    if (impl_->mode == PleIo::Direct) {
        // `gather` stays const for its existing callers; the reader's state is the table's I/O state.
        PleTable* self = const_cast<PleTable*>(this);
        std::string err;
        if (!self->issue(rows16) || !self->collect(out2560, err)) {
            std::fprintf(stderr, "PleTable::gather: %s\n", err.empty() ? "a token is already in flight" : err.c_str());
            std::memset(out2560, 0, (size_t) NG_N_EMBD * sizeof(float));
        }
        return;
    }
    // ================================ SIXTEEN SERIAL PAGE FAULTS, MEASURED ================================
    //
    // **THIS COST 2.10-2.61 ms PER TOKEN AND HAD NEVER BEEN IN THE PLAN'S BUDGET AT ALL.**  The round-309
    // `token host phases` line put it second behind the layer loop among avoidable terms, and the arithmetic
    // says why: the table is 320,001,536 rows of `PLE_ROW_BYTES` = 90 B in a 26.8 GB mapping, so the sixteen
    // rows a token needs are 1,440 B - **0.5 MB/s**.  That is not bandwidth, it is latency: sixteen reads into
    // sixteen different 4 KB pages scattered across 26.8 GB, taken ONE AT A TIME, and on this machine the PLE
    // shard is 26.8 GB against 63 GB of RAM that the 31.6 GB expert arena is also competing for, so they are
    // not in the OS cache.  Sixteen serial NVMe reads at ~150 us is 2.4 ms, which is the measurement.
    //
    // `PrefetchVirtualMemory` issues all sixteen in ONE call and lets them complete in parallel.  It is a hint
    // and cannot change the answer - a range it does not fetch is simply faulted in by the read that follows -
    // so the only risk is that it does nothing.
#if defined(_WIN32)
    if (impl_->mode == PleIo::Mmap && impl_->data != nullptr && g_ple_prefetch) {
        WIN32_MEMORY_RANGE_ENTRY ranges[PLE_N_HEADS];
        ULONG_PTR n = 0;
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            // Out-of-range rows are handled by `read_row` as zeros and have no address to prefetch.
            if (rows16[h] >= impl_->n_rows) continue;
            ranges[n].VirtualAddress = (PVOID) (impl_->data + (size_t) rows16[h] * impl_->row_bytes);
            ranges[n].NumberOfBytes = (SIZE_T) impl_->row_bytes;
            ++n;
        }
        if (n > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), n, ranges, 0);
    }
#endif
    // HEAD-SLOWEST, which is what `ggml_get_rows` does and what the source's own comment says: head h's 160
    // values occupy [h*160, (h+1)*160).  A head-fastest layout would put element (d, h) at d*16 + h and needs
    // a real transpose - a reshape of the same flat buffer compares equal and would make the check vacuous.
    for (int h = 0; h < PLE_N_HEADS; ++h) read_row(rows16[h], out2560 + (size_t) h * PLE_HEAD_DIM);
}

}  // namespace strata::kernels

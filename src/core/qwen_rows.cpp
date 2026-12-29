// src/core/qwen_rows.cpp - see include/strata/core/qwen_rows.hpp.
#include "strata/core/qwen_rows.hpp"
#include "strata/core/dflash2.hpp"
#include "strata/core/progress.hpp"

#include <cstdio>

#include <cuda_runtime.h>

namespace strata::core {

QwenRows::~QwenRows() { free(); }

bool QwenRows::init_sessions(const ModelGeometry& g, int64_t max_cells, int64_t k, int n_rows, int dev,
                             void* stream, std::string& err) {
    free();
    if (n_rows < 1) {
        err = "qwen rows: needs at least one row";
        return false;
    }
    if (dev >= 0) cudaSetDevice(dev);
    const uint64_t bytes = session_bytes(g, max_cells, k);
    if (bytes == 0) {
        err = "qwen rows: the session layout is empty";
        return false;
    }
    dev_ = dev;
    g_ = &g;
    rows_.reserve((size_t) n_rows);
    for (int i = 0; i < n_rows; ++i) {
        auto r = std::make_unique<Row>();
        if (cudaMalloc(&r->arena, bytes) != cudaSuccess) {
            cudaGetLastError();
            if (i == 0) {
                err = "qwen rows: session state 0 (" + std::to_string(bytes >> 20) +
                      " MB) did not fit on CUDA" + std::to_string(dev);
                return false;
            }
            std::fprintf(stderr, "mntq serve rows: row %d's session (%llu MiB) did not fit - stepping down "
                                 "to %d row(s)\n", i, (unsigned long long) (bytes >> 20), i);
            break;
        }
        if (session_init(g, max_cells, k, r->arena, r->ss) == 0) {
            cudaFree(r->arena);
            if (i == 0) {
                err = "qwen rows: session_init failed for row 0";
                return false;
            }
            std::fprintf(stderr, "mntq serve rows: row %d's session_init failed - stepping down to %d row(s)\n",
                         i, i);
            break;
        }
        session_zero(r->ss, g, nullptr, stream);
        rows_.push_back(std::move(r));
    }
    return !rows_.empty();
}

bool QwenRows::init_verifiers(const WeightTable& wt, const ModelGeometry& g, const VerifyHits& hits,
                              const NativeHead* head, int max_t, const std::vector<int>& tap_layers,
                              bool tap_block_input, std::string& err) {
    if (rows_.empty()) {
        err = "qwen rows: no sessions allocated";
        return false;
    }
    if (dev_ >= 0) cudaSetDevice(dev_);
    max_t_ = std::max(1, max_t);
    for (auto& r : rows_) {
        if (!tap_layers.empty()) r->ver.set_taps(tap_layers, tap_block_input);
        if (!r->ver.init(wt, g, r->ss, hits, head, max_t, err)) return false;
    }
    return true;
}

bool QwenRows::add_row(const WeightTable& wt, const ModelGeometry& g, const VerifyHits& hits,
                       const NativeHead* head, int64_t max_cells, int64_t k, int max_t, int dev, void* stream,
                       std::string& err, const std::vector<int>& tap_layers, bool tap_block_input) {
    if (dev >= 0) cudaSetDevice(dev);
    if (rows_.empty()) {
        dev_ = dev;
        g_ = &g;
    }
    max_t_ = std::max(1, max_t);
    const uint64_t bytes = session_bytes(g, max_cells, k);
    if (bytes == 0) {
        err = "qwen rows: the session layout is empty";
        return false;
    }
    auto r = std::make_unique<Row>();
    if (cudaMalloc(&r->arena, bytes) != cudaSuccess) {
        cudaGetLastError();
        err = "qwen rows: promoted session (" + std::to_string(bytes >> 20) +
              " MiB) did not fit on CUDA" + std::to_string(dev);
        return false;
    }
    if (session_init(g, max_cells, k, r->arena, r->ss) == 0) {
        cudaFree(r->arena);
        err = "qwen rows: promoted session_init failed";
        return false;
    }
    session_zero(r->ss, g, nullptr, stream);
    if (!tap_layers.empty()) r->ver.set_taps(tap_layers, tap_block_input);
    if (!r->ver.init(wt, g, r->ss, hits, head, max_t, err)) {
        cudaFree(r->arena);
        for (int64_t li = 0; li < g.n_qsa_layers(); ++li) {
            QsaState& q = r->ss.qsa_states[li];
            if (q.host_step) { cudaFreeHost(q.host_step); q.host_step = nullptr; }
            if (q.host_pos) { cudaFreeHost(q.host_pos); q.host_pos = nullptr; }
            if (q.host_base) { cudaFreeHost(q.host_base); q.host_base = nullptr; }
        }
        (void) cudaGetLastError();   // (init's failure must not surface as a stale error at the next launch check)
        return false;   // (r dies here: its Verifier frees whatever init allocated)
    }
    rows_.push_back(std::move(r));
    return true;
}

bool QwenRows::init(const WeightTable& wt, const ModelGeometry& g, const VerifyHits& hits, const NativeHead* head,
                    int64_t max_cells, int64_t k, int n_rows, int max_t, int dev, void* stream, std::string& err,
                    const std::vector<int>& tap_layers, bool tap_block_input) {
    if (!init_sessions(g, max_cells, k, n_rows, dev, stream, err)) return false;
    return init_verifiers(wt, g, hits, head, max_t, tap_layers, tap_block_input, err);
}

void QwenRows::free_row(int i) {
    if (i < 0 || i >= size()) return;
    Row& r = *rows_[(size_t) i];
    if (r.arena != nullptr) cudaFree(r.arena);
    // (the session's pinned host allocations: freeing only the VRAM arena leaked them - at 131k
    // KV-streaming each row pins ~2.5 GiB of host KV, so a few promote/idle-release cycles exhausted
    // the pinned pool for good and no row could ever re-promote)
    if (r.ss.qsa_states != nullptr && g_ != nullptr) {
        for (int64_t li = 0; li < g_->n_qsa_layers(); ++li) {
            QsaState& q = r.ss.qsa_states[li];
            if (q.host_step) { cudaFreeHost(q.host_step); q.host_step = nullptr; }
            if (q.host_pos) { cudaFreeHost(q.host_pos); q.host_pos = nullptr; }
            if (q.host_base) { cudaFreeHost(q.host_base); q.host_base = nullptr; }
        }
    }
    rows_.erase(rows_.begin() + i);   // (the Verifier dies with its Row: graphs and buffers freed)
}

void QwenRows::shrink_to(int n) {
    while (size() > std::max(n, 0)) free_row(size() - 1);
}

bool QwenRows::run_rows(int n, const int32_t* tokens, const int64_t* pos, const int* seqs,
                        PoolMultiFn pool, void* user, const strata::kernels::SamplerParams* sps,
                        int32_t* out, std::string& err) {
    if (n < 0 || n > size()) {
        err = "qwen rows: bad row count " + std::to_string(n);
        return false;
    }
    if (dev_ >= 0) cudaSetDevice(dev_);
    for (int j = 0; j < n; ++j) {
        const int i = seqs ? seqs[j] : j;
        if (i < 0 || i >= size()) {
            err = "qwen rows: row " + std::to_string(i) + " is out of range";
            return false;
        }
        Verifier& v = rows_[(size_t) i]->ver;
        if (sps) v.set_sampling(sps[j]);
        // One window token per row at its own position, then commit it (the accepted state: GDN conv/recurrence
        // and the PLE history).  This is the single-sequence arithmetic for that conversation, exactly.
        if (!v.run(1, &tokens[j], pos[j], pool, user, &out[j], err)) return false;
        if (!v.commit(1, err)) return false;
        strata::core::progress_beat();   // the serve watchdog: one row's token is work
    }
    return true;
}

bool QwenRows::read_prompt(int i, const int32_t* tokens, int64_t n, int64_t pos0, PoolMultiFn pool, void* user,
                           std::string& err) {
    if (i < 0 || i >= size()) {
        err = "qwen rows: row " + std::to_string(i) + " is out of range";
        return false;
    }
    if (n <= 0) return true;
    if (dev_ >= 0) cudaSetDevice(dev_);
    Verifier& v = rows_[(size_t) i]->ver;
    v.set_head_sampling(false);   // a prompt read: the picks are discarded, so no sampler launch per token
    // Read the prompt in the widest verify window (T tokens at consecutive positions): the dense weights are
    // read once for T and the window's experts are grouped, instead of one full forward per prompt token.  The
    // window appends the T rows' K/V and `commit(T)` advances the GDN/conv state for them, exactly the token
    // path's state - no chunk module and no expert-cache churn.
    const int T = std::max(1, max_t_);
    std::vector<int32_t> discarded((size_t) T);
    for (int64_t t = 0; t < n;) {
        const int k = (int) std::min<int64_t>((int64_t) T, n - t);
        if (!v.run(k, tokens + t, pos0 + t, pool, user, discarded.data(), err)) {
            v.set_head_sampling(true);
            return false;
        }
        if (!v.commit(k, err)) {
            v.set_head_sampling(true);
            return false;
        }
        t += k;
        strata::core::progress_beat();   // a long prompt is many windows: keep the watchdog fed
    }
    v.set_head_sampling(true);
    return true;
}

bool QwenRows::read_prompt_taps(int i, const int32_t* tokens, int64_t n, int64_t pos0, PoolMultiFn pool,
                                void* user, void* df2v, std::string& err) {
    if (i < 0 || i >= size()) {
        err = "qwen rows: row " + std::to_string(i) + " is out of range";
        return false;
    }
    if (n <= 0) return true;
    auto* df2 = static_cast<Dflash2Drafter*>(df2v);
    if (dev_ >= 0) cudaSetDevice(dev_);
    Verifier& v = rows_[(size_t) i]->ver;
    v.set_head_sampling(false);
    const int T = std::max(1, max_t_);
    std::vector<int32_t> discarded((size_t) T);
    for (int64_t t = 0; t < n;) {
        const int k = (int) std::min<int64_t>((int64_t) T, n - t);
        if (!v.run(k, tokens + t, pos0 + t, pool, user, discarded.data(), err)) {
            v.set_head_sampling(true);
            return false;
        }
        // (the window's tap rows are in tap_dev() until the next run: enter them into the ring now,
        // before commit advances the state - the single loop's prefill callback does the same dance)
        if (df2 && v.tapping()) {
            df2->note_rows(tokens + t, k, pos0 + t);
            if (!df2->context(v.tap_dev(), k, pos0 + t, err)) {
                v.set_head_sampling(true);
                return false;
            }
        }
        if (!v.commit(k, err)) {
            v.set_head_sampling(true);
            return false;
        }
        t += k;
        strata::core::progress_beat();
    }
    v.set_head_sampling(true);
    return true;
}

bool QwenRows::reset_row(int i, void* stream, std::string& err) {
    if (i < 0 || i >= size() || g_ == nullptr) {
        err = "qwen rows: row " + std::to_string(i) + " is out of range";
        return false;
    }
    if (dev_ >= 0) cudaSetDevice(dev_);
    return session_zero(rows_[(size_t) i]->ss, *g_, nullptr, stream);
}

void QwenRows::free() {
    if (dev_ >= 0) cudaSetDevice(dev_);
    while (size() > 0) free_row(size() - 1);   // (pinned host pools freed per row, as in free_row)
    dev_ = -1;
    g_ = nullptr;
}

}  // namespace strata::core

// include/strata/core/qwen_rows.hpp - several qwen35moe conversations decoded as rows.
//
// The GLM engine keeps N sequence states and decodes their next tokens together (glm_multi.cu / glm_rows.cu).
// The qwen35moe path has only one SessionState and one Verifier per GPU stage.  This class is the state half of
// the qwen35moe multi-rows path: N SessionStates, each with its own window Verifier over the SAME weights, head
// and expert residency table.
//
// This first landing runs the rows one after another through each row's own verifier (the single-sequence
// arithmetic, so every row's tokens are exactly what the one-conversation path gives it).  The batched forward -
// dense projections once for all rows, per-row GDN/attention against its own state, grouped routed experts via
// core::group_rows (rows_group.hpp) - is the next step and replaces `run_rows`' body, not this interface.
#pragma once

#include "strata/core/expert_source.hpp"
#include "strata/core/session.hpp"
#include "strata/core/verify.hpp"

#include <memory>
#include <string>
#include <vector>

namespace strata::core {

class NativeHead;

class QwenRows {
public:
    QwenRows() = default;
    ~QwenRows();
    QwenRows(const QwenRows&) = delete;
    QwenRows& operator=(const QwenRows&) = delete;

    /// Allocate `n_rows` session states (each for `max_cells` positions, `k` experts) and one verifier each,
    /// over the shared `wt` / `hits` / `head`.  `dev` is the device to allocate on and `stream` the stream
    /// `session_zero` runs on.  Frees any previous rows first.  `tap_layers`, when non-empty, configures each
    /// row verifier's DFlash2-pack taps (set_taps must precede Verifier::init, which allocates tap_dev_).
    /// Partial success is step-down: if a later row's session does not fit, the rows that did are kept and
    /// true is returned with size() < n_rows (false only when not even row 0 fits).
    bool init(const WeightTable& wt, const ModelGeometry& g, const VerifyHits& hits, const NativeHead* head,
              int64_t max_cells, int64_t k, int n_rows, int max_t, int dev, void* stream, std::string& err,
              const std::vector<int>& tap_layers = {}, bool tap_block_input = false);

    /// Phase 1 of init, for post-init cache sizing: allocate only the session arenas (the big per-row
    /// VRAM), so the expert-cache autosizer measures them in its free-VRAM reading instead of estimating
    /// them. Verifiers follow in init_verifiers once the cache (and its hits) exists. Same partial
    /// step-down semantics as init.
    bool init_sessions(const ModelGeometry& g, int64_t max_cells, int64_t k, int n_rows, int dev, void* stream,
                       std::string& err);
    /// Phase 2: one verifier per allocated session. False frees nothing - the caller drops all rows.
    bool init_verifiers(const WeightTable& wt, const ModelGeometry& g, const VerifyHits& hits,
                        const NativeHead* head, int max_t, const std::vector<int>& tap_layers,
                        bool tap_block_input, std::string& err);
    /// Append ONE more row (session + verifier), for lazy promotion at admission: the caller has already
    /// freed the VRAM (lent cache tail). False leaves the rows exactly as they were.
    bool add_row(const WeightTable& wt, const ModelGeometry& g, const VerifyHits& hits, const NativeHead* head,
                 int64_t max_cells, int64_t k, int max_t, int dev, void* stream, std::string& err,
                 const std::vector<int>& tap_layers = {}, bool tap_block_input = false);
    /// Free row `i` (its verifier's graphs/buffers die with it) and shift later rows down.
    void free_row(int i);
    /// Step down to at most `n` rows, freeing the tail rows.
    void shrink_to(int n);

    bool ready() const { return !rows_.empty(); }
    int size() const { return (int) rows_.size(); }
    SessionState& state(int i) { return rows_[(size_t) i]->ss; }
    Verifier& verifier(int i) { return rows_[(size_t) i]->ver; }

    /// One decode step: `n` rows feed `tokens[j]` at `pos[j]`; `out[j]` gets the row's sampled next token.
    /// `seqs[j]` selects the row's context (null: row j).  Sequential today; the batched version keeps this API.
    bool run_rows(int n, const int32_t* tokens, const int64_t* pos, const int* seqs,
                  PoolMultiFn pool, void* user, const strata::kernels::SamplerParams* sps,
                  int32_t* out, std::string& err);

    /// Read `n` prompt tokens of row `i` at positions [pos0, pos0+n), no sampling (the head's picks are discarded),
    /// leaving the row's state exactly where the one-conversation token path leaves it.  The scheduler uses this
    /// when a request's prompt is admitted, one row at a time (the batched prompt read is the later optimisation).
    bool read_prompt(int i, const int32_t* tokens, int64_t n, int64_t pos0, PoolMultiFn pool, void* user,
                     std::string& err);

    /// Zero row `i`'s state (a new conversation in that row).
    bool reset_row(int i, void* stream, std::string& err);

    /// read_prompt with DFlash2 taps: after each window's run (its tap rows still in tap_dev()), note its
    /// tokens and enter the rows into `df2`'s ring via context() - the rows loop's equivalent of the single
    /// loop's prefill tap callback, so the first draft of a row has a primed ring. `df2` is a
    /// strata::core::Dflash2Drafter (declared in dflash2.hpp; passed by pointer to keep this header light).
    bool read_prompt_taps(int i, const int32_t* tokens, int64_t n, int64_t pos0, PoolMultiFn pool, void* user,
                          void* df2, std::string& err);

    void free();

private:
    struct Row {
        SessionState ss{};
        Verifier ver;
        void* arena = nullptr;
    };
    std::vector<std::unique_ptr<Row>> rows_;
    int dev_ = -1;
    int max_t_ = 1;                       ///< the widest verifier window (a prompt read uses it)
    const ModelGeometry* g_ = nullptr;   ///< the geometry `session_zero` needs (outlives the rows)
};

}  // namespace strata::core

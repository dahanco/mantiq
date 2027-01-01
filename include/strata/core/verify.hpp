// include/strata/core/verify.hpp - plan v0.3 P6: the speculative VERIFY window.
//
// T tokens at consecutive positions p0 .. p0+T-1 - the last accepted token and T-1 drafts - go through all 48
// layers in ONE captured graph, and the head's argmax is produced for every one of them.  Token t's argmax is
// what plain greedy decode would produce after token t, BIT FOR BIT: every kernel here is either the single-token
// kernel applied per token, or a multi-token kernel whose per-token arithmetic is the single-token kernel's
// (multi-column MMVQ in exact mode, the T-token GDN kernels, the per-token hit activation, the multi-token CPU
// expert rows).  So a draft is accepted exactly when greedy decode would have produced it.
//
// What the window costs is the dense weights read ONCE for T tokens and the union of the T tokens' missed
// experts on the CPU (measured on decode traces: 1.75x one token's misses for T=2, 2.4x for 3, 3.05x for 4).
//
// STATE.  The window appends K/V and indexer keys for all T positions and leaves the GDN state untouched.
// `commit(n_keep)` then makes the first `n_keep` tokens permanent: the GDN conv history and recurrent state are
// advanced by replaying those tokens from inputs the window stored, the indexer's key tail is restored from a
// snapshot and the accepted keys re-appended (a rejected key can land in a slot the current block still needs),
// and the PLE history is set to its snapshot after token n_keep-1.  K/V cells past the accepted prefix are simply
// overwritten when those positions are processed again, before any query can read them.
//
// Requires the default native decode configuration (native projections, fused GR, fused GDN, fast attention and
// selection, native indexer) and a profile-filled VRAM expert tier with its residency table on the device.
#pragma once

#include <cstdio>

#include "strata/core/expert_source.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

class NativeHead;
class GlmDflash;

/// The CPU pool for a window: x_f (n_tok, n_embd), ids (n_tok, k) -> out (n_tok * k, n_embd), hit rows zeroed.
/// `weights` (n_tok, k) is the router weights the doorbell already published to mapped host memory alongside
/// the ids (h_w_); the multi dispatch uses it only to judge `--mass-skip`, never to rescale anything.
using PoolMultiFn = void (*)(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k,
                             const float* weights, float* out, int64_t layer);

struct VerifyHits {
    const int32_t* d_res = nullptr;      ///< device [n_layers * n_expert] slot or -1
    const uint8_t* cache_base = nullptr; ///< slot 0 of the VRAM expert arena
    const uint64_t* slot_off = nullptr;   ///< E-6: host per-slot offsets when slots differ in size (null: slot * blob)
    int64_t n_slots = 0;                  ///< E-6: how many (for the device copy)
    int64_t blob = 0;
};

class Verifier {
public:
    Verifier() = default;
    ~Verifier();
    Verifier(const Verifier&) = delete;
    Verifier& operator=(const Verifier&) = delete;

    /// The watchdog's view of the window in flight (issue #31): the layer, the GPU's sequence, the flags.
    void diag(std::FILE* f) const;

    /// `max_t` <= kVerifyMaxT.  `head` may be null (the canonical head is then run per token).
    bool init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
              const NativeHead* head, int max_t, std::string& err);

    /// The device arena `init` allocates for these parameters, counted without allocating (the same
    /// carve arithmetic). Lets a caller size other allocations (the expert cache) around N verifiers
    /// that do not exist yet. `n_taps` is the DFlash2 tap count (0 = none).
    static uint64_t arena_bytes_needed(const ModelGeometry& g, int64_t max_cells, int64_t k, int64_t max_t,
                                       int64_t n_vocab, int64_t n_taps);
    /// The arena bytes this verifier actually allocated (0 before init).
    uint64_t arena_bytes() const { return arena_bytes_; }
    /// Free everything init allocated (arena, graphs, streams, host staging) and return to the
    /// pre-init state, so init can run again. For giving a verifier's VRAM back mid-process
    /// (the --parallel rows path's main verifier once the rows are up).
    void release();

    /// One window: `tokens[0..T)` at positions pos0.., the pool served per layer; `out[t]` = argmax after token t.
    /// The PLE rows are gathered here from `ss.ple_prev` and the tokens.  Captures the T-token graph on first use.
    bool run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out, std::string& err);
    /// The sampling the verify window's head applies (temperature / top_p / top_k / seed).  Set per
    /// request; greedy by default.  The sampling itself runs OUTSIDE the captured graph - its
    /// parameters would otherwise be baked forever - so this can change between requests freely.
    void set_sampling(const strata::kernels::SamplerParams& sp) {
        sampling_ = sp;   // row t of a window at pos0 draws Philox(seed, pos0 + t): see run()
        if (next_) next_->set_sampling(sp);
    }

    /// The penalty histories for `sampling_.penalty_last_n`: ONE ROW PER WINDOW ROW, T rows of `history_len`
    /// int32 slots at that stride (`strata::kernels::penalty_rows` builds them), most recent token LAST, unused
    /// front slots -1 (the kernel reads only the tail window).  Row t follows the window's drafts 1..t - staging
    /// row 0 alone (before 0.1.19) left the drafted rows with unwritten histories.  Null disables the penalties
    /// entirely - the neutral run's sampling call is byte-for-byte what it was.  The engine re-uploads the rows
    /// before every window; the buffer must hold kVerifyMaxT rows and stay alive across the request.
    void set_history(const int32_t* history, int history_len) {
        hist_d_ = history;
        hist_len_ = history_len;
        if (next_) next_->set_history(history, history_len);
    }
    /// Off: `run` skips the request's head sampling and `out` is the recorded greedy pick.  For windows whose
    /// picks are discarded - a prompt read through windows commits every token - so they cost no sampler launch
    /// or sync and never read a history staged for another position.
    void set_head_sampling(bool on) { head_sampling_ = on; if (next_) next_->set_head_sampling(on); }

    /// Forget the last window.  Only the bookkeeping `commit` writes and the pre-window sync reads is dropped;
    /// the K/V, the recurrence and the PLE state are the CALLER's to zero (`session_zero`), because they live in
    /// the session, not here.  Between two conversations (`RESET`) this makes the next `run` the first of a
    /// sequence, exactly as at startup.
    void reset() { next_pos_ = -1; last_t_ = 0; last_pos0_ = 0; last_tree_ = false; }

    /// LAYER SPLIT (multi-GPU): this verifier runs layers [layer_begin, layer_end) of every window.  A stage that
    /// does not start at layer 0 takes its residual from `handoff_in` instead of embedding the tokens; a stage that
    /// does not end at the last layer writes its residual to `handoff_out` and has no head.  The hand-off holds,
    /// per token, the residual R (hc x n_embd), the last layer's pending write bo (n_embd) and inject (hc): the next
    /// stage folds that write into its first read exactly as the unsplit window does, so the split is bit-exact.
    /// Both pointers must be device-visible (mapped pinned memory, portable when the stages are on two devices).
    /// Set before `init`.  Default: the whole model, no hand-off.
    void set_stage(int64_t layer_begin, int64_t layer_end, const float* handoff_in, float* handoff_out) {
        lb_ = layer_begin; le_ = layer_end; hand_in_ = handoff_in; hand_out_ = handoff_out;
    }
    /// DFlash2: capture, per window row, the residual after each of the drafter's trunk layers (its `target_layers`),
    /// and hand them to the drafter's pinned staging (`GlmDflash::stage_row`/`staged`) after every `run`.  Set before
    /// `init`; the drafter must outlive the verifier, and the window must cover the whole model (no layer split).
    void set_dflash(GlmDflash* d) { dflash_ = d; }
    /// Forget the drafter wiring (the serve loop's draft hot-swap, between release() and the next init):
    /// no GGUF drafter feed, no pack taps. The tap buffers themselves are release()'s arena/host frees.
    void clear_drafting() {
        dflash_ = nullptr;
        tap_pack_ = false;
        tap_block_ = false;
        tap_req_.clear();
        tap_layers_.clear();
        tap_slot_.clear();
        n_taps_ = 0;
    }
    /// DFlash2 pack (core/dflash2.hpp, Flash2's --draft dflash2): capture, per window row, the tensors the
    /// pack reads (`layers` = its requested target ids, in pack order) into tap_dev() =
    /// [max_t][n_taps][n_embd]. `block_input`: each id names the block input of the layer after it (after
    /// that layer's hyper-connection mix and per-stream norm, before attention - the RadixArk/Qwen4 tap,
    /// core/tap_plan.hpp) instead of the layer's own completed output (the mean of the hc streams).
    /// Single-stage only (the whole model in one window); set before `init`. The two tap modes are
    /// exclusive: the pack taps feed Dflash2Drafter directly on the device, set_dflash's feed staging.
    void set_taps(const std::vector<int>& layers, bool block_input = false) {
        tap_req_ = layers; tap_block_ = block_input; tap_pack_ = true;
    }
    const float* tap_dev() const { return tap_dev_; }
    bool tapping() const { return tap_pack_ && n_taps_ > 0; }
    bool tap_block_input() const { return tap_block_; }
    /// The next stage: `run` and `commit` continue into it (its pool calls get `next_user`); sampling settings
    /// and `final_R` are the last stage's.
    void set_next(Verifier* next, void* next_user) { next_ = next; next_user_ = next_user; }
    /// floats per token in a hand-off buffer
    static int64_t handoff_floats(const ModelGeometry& g) { return (int64_t) g.hc * g.n_embd + g.n_embd + g.hc; }

    /// Keep the first `n_keep` (1..T) tokens of the last window; advances `ss.ple_prev` by them.
    bool commit(int n_keep, std::string& err);

    // ---- tree verification (--tree-verify): one window whose rows are TREE NODES (DFS order, root = row 0 =
    // the pending token at pos0, parent[i] < i, depth = distance from the root).  Each node's logits are the
    // target's conditional along ITS path: GDN replays the ancestor chain, QSA attends prior context plus
    // ancestors only (scratch intra-tree attention merged by partials), and nothing is appended to the KV
    // pools / indexer / recurrent state - commit_tree(path) makes exactly the accepted path permanent.
    // Greedy only (the per-node argmax is the recorded pick); a sampled or penalized request, a layer split,
    // or a non-FP16 KV state refuses with an error the caller falls back from.
    static constexpr int kTreeMaxNodes = 16;
    bool run_tree(int n_nodes, const int32_t* tokens, const int32_t* parent, const int32_t* depth, int64_t pos0,
                  PoolMultiFn pool, void* user, int32_t* out, std::string& err);
    /// Whether the tree graph for (n_nodes, split mode) is already captured (a timing policy ignores the
    /// capture window's sample, as has_graph does for linear windows).
    bool has_tree_graph(int n, bool split) const {
        return n >= 0 && n <= kTreeMaxNodes && exec_tree_[split ? 1 : 0][n] != nullptr;
    }
    /// Make the accepted path (node ids, root first, len of them) permanent: KV/indexer appends for the path
    /// nodes, the recurrent state and PLE history advanced along it, the gathered tap rows left in
    /// tree_tap_gather_dev() for the drafter's next round.  Advances `ss.ple_prev` by the path tokens.
    bool commit_tree(const int32_t* path_nodes, int len, std::string& err);
    const float* tree_tap_gather_dev() const { return tree_tap_gather_; }

    /// Token t's residual after the last layer, (hc, n_embd) on the device, valid until the next `run`.
    const float* final_R(int t) const;
    /// Diagnostic (MNTQ_DUMP_QKV_FILE): the last run's window-local Q/K/V/attn buffers (last stage's).
    const float* dbg_kcur() const { return next_ ? next_->dbg_kcur() : kcur_; }
    const float* dbg_vcur() const { return next_ ? next_->dbg_vcur() : vcur_; }
    const float* dbg_qcur() const { return next_ ? next_->dbg_qcur() : qcur_; }
    const float* dbg_attn() const { return next_ ? next_->dbg_attn() : attn_; }
    const float* dbg_qfull() const { return next_ ? next_->dbg_qfull() : qfull_; }
    const int32_t* dbg_pos() const { return next_ ? next_->dbg_pos() : pos_; }
    const float* final_R_all() const { return next_ ? next_->final_R_all() : R_; }
    /// The last window's head logits, rows [0, rows) (n_vocab floats each, raw: before any sampling), copied to
    /// `host`; valid until the next `run` (--dump-logits, issue #658).
    bool read_head_logits(int rows, float* host, std::string& err);

    /// The GPU plan the pool writes each layer (VRAM hits + the PCIe share of the misses); give it to the
    /// dispatch (`ExpertDispatch::plan`) before the first `run`.
    GpuPlanSink* plan_sink() { return &sink_; }
    /// Plan v0.3 P6: split the window into two token groups and pipeline the CPU experts of one with the GPU work
    /// of the other.  Selects the mode of the NEXT `run` (both modes keep their own captured graph per T, so a
    /// caller may switch freely between windows - see `spec::WindowSplitPolicy`).  `--spec-split` forces it.
    void set_split(bool on) { split_ = on; if (next_) next_->set_split(on); }
    /// Whether the graph for width T in this mode is already captured.  A window that captures one pays the
    /// capture time, so a timing policy should not take its sample from that window.
    bool has_graph(int T, bool split) const {
        return T >= 0 && T <= strata::kernels::cpu::MAXT && exec_[split ? 1 : 0][T] != nullptr;
    }
    /// Plan v0.3 P6: how the PCIe share of the misses reaches the GPU: 0 = DMA into staging (the copy engine works
    /// beside the CPU; best when the CPU is compute-bound, the i-quants), 1 = the grouped kernel reads the mapped
    /// arena directly, 2 = a copy kernel stages it inside the graph (no API calls on the pool's thread; best when
    /// the CPU is RAM-bound, Q2_0).  Set before the first `run`.
    void set_pcie_mode(int mode) { sink_.pcie_mode = mode; }
    /// the pool never plans a PCIe share (--pcie-frac 0): the window skips that path.  Before the first run.
    /// Captured into the graph: with no share there is nothing to wait for and no group to run, and the empty
    /// wait/grouped launches cost ~0.35 ms per token at 40 layers.  A request that later asks for a share
    /// against an inactive capture must clamp its pcie_num to 0 (the CPU takes those experts instead).
    void set_pcie_active(bool on) { pcie_active_ = on; }
    bool pcie_active() const { return pcie_active_; }

    double ms_wait = 0, ms_pool = 0, ms_host = 0, ms_commit = 0;
    int64_t windows = 0;
    /// STRATA_VERIFY_PROFILE=1 - GPU stage times of the windows since the last call (ms per
    /// window), as one line; empty when off.
    std::string profile_report();

private:
    bool capture(int T, int mode, std::string& err);
    strata::kernels::SamplerParams sampling_ = [] {
        strata::kernels::SamplerParams s;
        s.greedy = true;
        s.temperature = 0.0f;
        return s;
    }();   ///< greedy by default; per-request via set_sampling
    const int32_t* hist_d_ = nullptr;   ///< penalty-history row (set_history); null = no penalties apply
    int hist_len_ = 0;
    bool head_sampling_ = true;          ///< set_head_sampling
    int device_ = -1;                    ///< the device `init` ran on: run/commit switch to it (layer split)
    bool device_plan_ = false;            ///< E-6: resident-only layers planned on the device (STRATA_VERIFY_DEVICE_PLAN)
    bool pcie_active_ = true;             ///< a PCIe share exists: capture the flag-B wait and the PCIe group
    uint32_t* skip_ = nullptr;            ///< E-6: per group, the ring whose plan the device built (0: the host's)
    unsigned long long* slot_off_d_ = nullptr;   ///< E-6: the slot offsets on the device
    int64_t lb_ = 0, le_ = -1;           ///< set_stage: the layers this verifier runs (-1: to the last)
    const float* hand_in_ = nullptr;
    float* hand_out_ = nullptr;
    Verifier* next_ = nullptr;
    void* next_user_ = nullptr;
    bool ple_stage() const { return lb_ <= 1 && 1 < le_; }   ///< holds layer 1, where the PLE block runs
    bool capture_commit(std::string& err);
    bool capture_tree(int n, int mode, std::string& err);
    bool record_window(int T, cudaStream_t cs, std::string& err);
    // The interleaved q8_1 copy is produced beside xq_ and consumed by the same projections. These wrappers keep
    // the many call sites in record_window unchanged and pick the exact or interleaved kernel in one place.
    void quantize_q8_1_cols(const float* x, uint8_t* xq, int n_in, int ncols, void* cs);
    void proj_cols(const WeightRef* w, const float* x, const uint8_t* xq, float* y, int n_in, int n_out,
                   int ncols, void* cs);
    static constexpr int kProfPer = 32;              // stamps per layer
    bool prof_on_ = false;
    unsigned long long* prof_ = nullptr;              // device: n_layers * kProfPer + 4 stamps
    std::vector<unsigned long long> prof_h_;
    double prof_sum_[2][kProfPer] = {};   // [GDN / QSA layers][stage]
    int64_t prof_windows_ = 0;

    const WeightTable* wt_ = nullptr;
    const ModelGeometry* g_ = nullptr;
    SessionState* ss_ = nullptr;
    VerifyHits hits_;
    const NativeHead* head_ = nullptr;
    int max_t_ = 0;
    int last_t_ = 0;
    int64_t last_pos0_ = 0;
    int64_t next_pos_ = -1;   ///< where a window that continues the last committed one starts (-1: none yet)
    // These are indexed by the window width T (2..max_t), so they must span the WIDEST window the verifier is
    // inited with (kVerifyMaxT, raised for the batched prompt read) - not the old 8-token decode cap.
    int32_t last_tokens_[strata::kernels::cpu::MAXT + 1] = {};
    int64_t n_vocab_ = 0;
    cudaStream_t cs_ = nullptr;
    /// [mode: 0 = whole, 1 = split halves][T]; both captured on first use of each mode for that T.
    cudaGraphExec_t exec_[2][strata::kernels::cpu::MAXT + 1] = {};
    cudaGraphExec_t commit_exec_ = nullptr;

    // mapped staging (host pointer, device alias)
    int32_t* h_tok_ = nullptr;   int32_t* m_tok_ = nullptr;     // T
    int32_t* h_step_ = nullptr;  int32_t* m_step_ = nullptr;    // T * kStepCount
    int32_t* h_pos_ = nullptr;   int32_t* m_pos_ = nullptr;     // T * n_head
    int32_t* h_commit_ = nullptr; int32_t* m_commit_ = nullptr; // [n_keep, n_keep-1, pos_0 .. pos_{T-1}]
    float* h_ple_ = nullptr;     float* m_ple_ = nullptr;       // T * n_embd
    int32_t* h_out_ = nullptr;   int32_t* m_out_ = nullptr;     // T argmax ids
    float* h_x_ = nullptr;       float* m_x_ = nullptr;         // doorbell payload: T * n_embd
    int32_t* h_ids_ = nullptr;   int32_t* m_ids_ = nullptr;     // T * k
    float* h_w_ = nullptr;       float* m_w_ = nullptr;         // T * k
    uint32_t* h_seq_ = nullptr;  uint32_t* m_seq_ = nullptr;
    uint32_t* h_flag_ = nullptr; uint32_t* m_flag_ = nullptr;
    uint32_t* h_flagA_ = nullptr; uint32_t* m_flagA_ = nullptr;  // the GPU plan is in place
    uint32_t* h_flagB_ = nullptr; uint32_t* m_flagB_ = nullptr;  // the PCIe share's DMA copies have landed
    cudaStream_t copy_ = nullptr;                                 // the copy engine's stream (DMA of missed experts)
    struct FlagSet { uint32_t* flag; uint32_t value; };
    FlagSet flag_sets_[2 * 64 * 2] = {};                          // host-function arguments, one per (layer, group)
    static void fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes);
    static void raise_flag(uint32_t* flag, uint32_t value);
    int32_t* h_plan_ = nullptr;  int32_t* m_plan_ = nullptr;     // counts | start | dst | tok | ptr (as int32 pairs)
    int64_t plan_i32_ = 0;                                        // int32 words in the plan block
    GpuPlanSink sink_;
    uint32_t cur_layer_ = 0;
    static void publish_plan(void* ctx);
    void set_plan_slot(int grp);
    bool split_ = false;   ///< the mode the NEXT run uses (set_split); each mode has its own graph per T
    int last_split_ = 0;   ///< the mode of the last run (commit and the plan slots follow it)
    int groups_[2][strata::kernels::cpu::MAXT + 1] = {};   ///< T -> 1 or 2 token groups, per mode
    float* h_ymiss_ = nullptr;   float* m_ymiss_ = nullptr;     // T * k * n_embd

    // device
    void* arena_ = nullptr;
    uint64_t arena_bytes_ = 0;
    int32_t *tok_ = nullptr, *step_ = nullptr, *pos_ = nullptr, *commit_ = nullptr;
    float *ple_ = nullptr, *emb_ = nullptr, *R_ = nullptr, *mixed_ = nullptr, *bo_ = nullptr;
    float *inj_ = nullptr, *inj2_ = nullptr, *lo_ = nullptr, *rs_ = nullptr, *xn_ = nullptr;
    uint8_t* xq_ = nullptr;                                   // T columns of q8_1
    uint8_t* xil_ = nullptr;                                  // interleaved copy, one 8-column slot per chunk
    float *qkv_L_ = nullptr, *h_L_ = nullptr, *gate_L_ = nullptr, *beta_L_ = nullptr;   // per GDN layer
    float *z_ = nullptr, *y_ = nullptr, *y_dummy_ = nullptr;
    float *qfull_ = nullptr, *qcur_ = nullptr, *kcur_ = nullptr, *vcur_ = nullptr, *idx_raw_L_ = nullptr;
    float *qidx_ = nullptr, *scores_ = nullptr, *attn_ = nullptr, *attn32_ = nullptr, *attn_scratch_ = nullptr;
    float* tail_snap_ = nullptr;                              // per QSA layer
    int32_t* sel_ = nullptr;
    float *logits_ = nullptr, *w_ = nullptr, *shared_ = nullptr, *parts_ = nullptr, *hit_out_ = nullptr;
    int32_t *ids_ = nullptr, *hit_slot_ = nullptr, *hit_dst_ = nullptr, *hit_count_ = nullptr;
    int32_t* plan_ = nullptr;                                     // device copy of the plan block
    uint8_t* staging_ = nullptr;                                  // VRAM slots for the PCIe share of the misses
    static constexpr int64_t kStagingBlobs = 16;
    uint8_t* hit_xq_ = nullptr;
    uint8_t* nat_xq_ = nullptr;   // plan v0.3 P6: q8_1 activations for a native pack's grouped experts
    float* hit_xs_ = nullptr;
    void* hit_scratch_ = nullptr;
    float *head_mixed_ = nullptr, *head_inj_ = nullptr, *head_logits_ = nullptr;
    uint16_t* sh_bf16_ = nullptr;
    float *sh_gate_ = nullptr, *sh_up_ = nullptr, *sh_g_ = nullptr;
    float* hist_snap_ = nullptr;                              // T * NG_HIST * NG_HC_DIM
    // DFlash2 (set_dflash): the trunk layers the drafter reads and the window rows' captured residuals
    GlmDflash* dflash_ = nullptr;
    int n_taps_ = 0;                                          // the drafter's target_layers count
    std::vector<int> tap_slot_;                               // trunk layer -> its slot in the tap buffer, or -1
    float* tap_dev_ = nullptr;                                // device [max_t][n_taps][n_embd]
    float* tap_scratch_ = nullptr;                            // device [max_t][hc][n_embd]: a row's completed output
    float* h_tap_ = nullptr;                                  // pinned host copy of one window's tap rows
    // DFlash2 pack (set_taps): the pack's requested ids and the layers actually tapped (tap_plan maps
    // block-input ids to the next layer); tap_slot_/tap_dev_ above are shared with the set_dflash path
    bool tap_pack_ = false;
    bool tap_block_ = false;                                  // set_taps(..., block_input)
    std::vector<int> tap_req_;                                // the pack's requested target ids, in pack order
    std::vector<int> tap_layers_;                             // the layers actually tapped (slot order = pack order)
    int64_t cap_ = 0, max_blocks_ = 0, attn_scratch_floats_ = 0;

    // ---- tree verification (run_tree/commit_tree): one captured graph per node count (whole windows only),
    // topology read from mapped staging each run, scratch K/V attention merged with the prior context.
    cudaGraphExec_t exec_tree_[2][kTreeMaxNodes + 1] = {};   ///< [whole|split][n_nodes]
    bool tree_on_ = false;   ///< set only while capture_tree records (record_window's tree branches)
    bool last_tree_ = false; ///< the last run was run_tree: commit() must refuse (commit_tree owns the path)
    int32_t* h_tree_parent_ = nullptr; int32_t* m_tree_parent_ = nullptr;   // [kTreeMaxNodes] mapped staging
    int32_t* tree_parent_d_ = nullptr;                                      // device copy (in-graph)
    int32_t* tree_path_d_ = nullptr;                                        // device: commit path node ids
    int32_t h_tree_path_[kTreeMaxNodes] = {};
    int32_t tree_toks_[kTreeMaxNodes] = {};                                 // last run_tree's node tokens
    float *attn_prior_ = nullptr, *tree_ml_prior_ = nullptr, *tree_ml_tree_ = nullptr;
    float* hist_tree_ = nullptr;                                            // per-node PLE history [T][HS]
    float *tree_kcur_ = nullptr, *tree_vcur_ = nullptr;   // [n_qsa][T][NKV*HD]: per-layer K/V snapshots for commit_tree's appends (kcur_ itself is reused every layer)
    float* tree_gather_ = nullptr;                                          // commit prefix gather scratch
    float* tree_tap_gather_ = nullptr;                                      // [kTreeMaxNodes][n_taps][n_embd]
};

}  // namespace strata::core

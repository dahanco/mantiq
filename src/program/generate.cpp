// src/program/generate.cpp - P2.S6: `strata generate`.
//
// THE DRIVER, and the first program in this project that answers a question.  Everything below it is a
// component; this is the thing that composes them into a token:
//
//     embed_row(token)  ->  48 captured layer graphs (the CPU expert pool behind the doorbell)  ->
//     lm_head(R)        ->  sample        ->  embed_row(next)  ->  ...
//
// WHAT IT IS NOT.  There is no tokenizer here.  `pack/full/tokenizer/` and `tools/strata_tokenizer.py` exist,
// and a C++ BPE is Phase 1's deliverable rather than this program's, so the prompt arrives as IDS via
// `--tokens`.  That is not a placeholder: it is exactly what Gate C1 needs, because C1 compares logits against
// llama.cpp on the SAME ids, and a tokenizer on only one side of that comparison is a second variable.
//
// AND IT IS PHASE 2, so hit rate is `h = 0` and the number it prints is slow on purpose
// (`phase-2-correct-engine.md:5-9`).  What it is FOR is the honest tok/s figure and the logit dump.

#include "strata/core/expert_cache.hpp"
#include "strata/core/version.hpp"
#include "strata/platform/env_alias.hpp"
#include "strata/platform/idle_gate.hpp"
#include "strata/platform/env_report.hpp"
#include "strata/kernels/glm_fast.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/session.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/verify.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/qwen_rows.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/prefill/qwen35moe_prefill.hpp"
#include "strata/core/rtx30_q4.hpp"       // Tier-1 sm_86 gate (upstream Strata, MIT): STRATA_RTX30_Q4=1 fast mode
#include "strata/core/rtx30_q4_draft.hpp" // Tier-2 port: upstream PR10 EV spec-width selector (linear part)
#include "strata/core/defaults_026.hpp"   // qwen_defaults_026(): the v0.2.6-defaults master switch
#include "strata/prefill/failure.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/glm_model.hpp"
#include "strata/core/glm_dflash.hpp"
#if defined(STRATA_HAVE_DFLASH2)
#include "strata/core/dflash2.hpp"  // the DF2P pack drafter (--draft dflash2), from Flash2's Niko-Strata engine
#include "strata/core/tap_plan.hpp"
#endif
#include "strata/core/mtp_rows.hpp"
#include "strata/core/split_groups.hpp"
#include "strata/core/prefix_cut.hpp"
#include "strata/core/prefill_pieces.hpp"
#include "strata/core/prefill_gaps.hpp"
#include "strata/core/vram_mark.hpp"
#include "strata/program/logits_selection.hpp"
#include "strata/program/conv_cache.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include "strata/spec/window_split.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/core/progress.hpp"
#ifndef NOMINMAX
#define NOMINMAX   // gguf_reader.hpp includes windows.h
#endif
#include "strata/artifact/gguf_reader.hpp"
#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#include <io.h>
#else
#include <unistd.h>
#include <cerrno>
#endif

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <algorithm>
#include <iostream>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <unordered_map>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <charconv>
#include <climits>
#include <cmath>
#include <limits>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <set>
#include <vector>

namespace {
// perf-review D-4: the lent slots are refilled with queued copies and one wait; STRATA_REFILL_BLOCKING=1 waits on each
bool refill_blocking() {
    static const bool v = std::getenv("STRATA_REFILL_BLOCKING") != nullptr;
    return v;
}

// The bytes the on-demand vision encoder needs on the first GPU (what the server measured, STRATA_GLM_VISION_LEND_MB
// - the variable is named for the engine that had it first); 0 = no on-demand encoder.
uint64_t vision_lend_need() {
    const char* v = std::getenv("STRATA_GLM_VISION_LEND_MB");
    return v != nullptr && std::atoll(v) > 0 ? (uint64_t) std::atoll(v) << 20 : 0;
}

using Clock = std::chrono::steady_clock;

struct Options {
    std::string pack = "pack/full";
    std::string glm_pack;             // --glm-pack: a GLM-5.3-Flash pack dir (the M3.1 path; see glm_pack_generate)
    std::vector<int64_t> tokens;      // the prompt, PRE-TOKENIZED
    int64_t max_new = 16;
    int64_t max_context = 32000;
    bool greedy = true;
    uint64_t seed = 0;
    int top_k = 20;
    float top_p = 0.95f;
    float temperature = 1.0f;
    std::string dump_logits;          // one line of logits per generated position
    int64_t logits_stride = 1;        // storage selection; all prompt tokens remain conditioned
    /// **THE RESIDUAL, SO THE HEAD CAN BE CHECKED WITHOUT THE LAYERS.**
    ///
    /// C1 fails (LEDGER L116) and the pipeline is `embed -> 48 layers -> head`.  Dumping `R` splits it in half:
    /// the head is one norm, two bf16 projections and one 794 MB GEMV, all of which can be recomputed in Python
    /// from the manifest.  If Python agrees with the engine on the same `R`, the head is right and the layers
    /// are wrong; if it disagrees, the head is wrong.  Nothing else in the engine can be split that cheaply.
    std::string ple_gguf;              // the ORIGINAL second GGUF shard: the PLE table is not in the pack
    bool no_ple = false;              // explicit diagnostic ablation; never a normal inference default
    bool stream_token = false;        // R2.6 experiment: ordered work on the session stream
    bool check_logits = false;        // optional full-vocabulary finite scan
    bool gr_fp32_activations = false;  // pinned CUDA single-token BF16 activation contract
    bool gr_native_mmvf = false;       // pinned projection reduction tree as well as FP32 inputs
    bool native_bf16 = false;          // SSM gates, router and indexer projections only
    bool native_bf16_extra = false;    // PLE value and shared expert scalar gate
    bool native_ple_key = false;       // unchanged Q2_0 key and CUDA Q8_1 activations
    bool native_moe_combine = false;   // pinned fused CUDA weighted reduction
    bool native_gdn = false;          // pinned CUDA recurrence and preprocessing
    bool native_flash_attn_short = false; // diagnostic pinned attention, context <=256
    bool native_qsa_indexer = false;  // pinned F16 key cache and F32 pooling
    bool native_qsa = false;          // pinned F32 QSA norms and gate
    bool native_rope = false;         // pinned text-only CUDA rotary arithmetic
    bool native_ple_postops = false;  // pinned PLE postprojection arithmetic
    bool native_router = false;       // pinned fused 512-expert top-10 router
    bool cpu_oracle_q8_0 = false;      // pinned x86 activation scales/codes at both expert stages
    std::string native_head_gguf;      // native output.weight experiment; same model shard as the pack
    std::vector<std::string> native_dense_gguf; // repeat for native GDN/QSA projection shards
    /// Plan v0.3 P1: the whole native arithmetic set as ONE switch (model shard 1). It enables exactly the
    /// combination plus the native indexer, and never the
    /// <=256-token attention adapter. It becomes the default once P0 shows it is not slower.
    std::string native_preset;
    /// Plan v0.3 P2: how the n-gram table is read. Direct (default) = unbuffered SSD reads, table never in RAM.
    std::string ple_io = "direct";
    int64_t ple_row_cache = 1 << 20;   ///< bounded row cache (rows of 90 B); 0 disables
    int ple_inflight = 64;
    double ple_delay_us = 0;           ///< fault injection: every row read completes no earlier than this
    bool ple_sync_submit = false;      ///< A/B arm: submit reads on the token thread, no I/O worker
    std::string kv = "fp16";           ///< plan v0.3 P7: KV storage, fp16 (default) or int8 (half the VRAM)
    int64_t kv_resident = 0;           ///< KV streaming: resident cells per QSA layer (0: all in VRAM)
    std::string kv_streaming;          ///< --kv-streaming on|off: streaming with kv_resident's window (32768 if none)
    std::string dump_residual;
    /// The head input, `bb.mixed`.  It exists so the head can be SPLIT: steps 1-4 (the per-stream norm, the two
    /// bf16 projections and the stream mean) recompute cheaply in Python, and only the 794 MB GEMV does not.
    std::string dump_mixed;
    /// One residual snapshot per layer per position: `n_layers * hc * n_embd` floats per position, appended in
    /// position order.  This is the C1 BISECTION LADDER - it is what `llama-debug --tensor-filter l_last` prints
    /// for the reference, so the first layer whose `sum` diverges is the layer that holds the bug.  It needs the
    /// captured path (the expert pool only exists there), so it is refused with `--no-capture`.
    std::string dump_layers;
    /// `2 * n_embd + 2 * hc` floats per layer per position: the attention half's block output, the MoE half's,
    /// and the two injection vectors.  It separates `linear_attn_out-<l>` from `ffn_out-<l>`, which the residual
    /// ladder cannot.  **CAPTURED INTO THE LAYER GRAPHS**, so it must be armed before `session_capture`.
    std::string dump_halves;
    /// P0.S8's routing trace, and a prerequisite the Phase 3 plan names explicitly.  One record per layer per
    /// position: `int32 layer, int32 k, k int32 ids, k float weights`.  It is what a hit-rate curve for a
    /// candidate VRAM expert cache is computed from, and it needs no new kernels - the doorbell already
    /// publishes exactly this much to pinned memory.
    std::string dump_routing;
    bool no_capture = false;          // run the layers directly instead of replaying graphs
    bool no_pool = false;             // skip the CPU expert pool: the GPU-only floor
    bool sync_every_layer = false;
    /// Per-stage CUDA-event timings inside the layer halves.  `--no-capture` only: an event recorded inside a
    /// stream capture is silently dropped, so the captured path cannot carry this.
    bool stage_timing = false;
    /// Launch the 48 captured `pre` graphs back to back with no host work between them and report the pure GPU
    /// time per token.  This is the only measurement that separates host-bound from GPU-bound, because the
    /// stage events include every gap where the GPU waited for the host.
    bool graph_only = false;
    bool gpu_only_full = false;   ///< R0.3: pre + post + head, the true per-token GPU floor
    int pool_workers = 0;         ///< R2.2: 0 = "all physical cores minus the host's"; >0 overrides
    /// R2.2's first half, as an A/B arm.  **ON by default**, because the measurement that justifies it is the
    /// pool's own drain: 33.7 GB/s against 5/6 x 44.14 = 36.8 for five workers, on a machine whose sixth core
    /// is reserved for a host thread that has nothing to do while the drain runs.
    bool no_host_worker = false;
    bool mmap_experts = false;    ///< R2.1: opt OUT of the resident arena, back to MapViewOfFile
    /// v1.1.32: the experts straight from the model's GGUF - the hottest the GPUs leave in RAM as far as it goes, the
    /// rest read when routed.  "auto" (default): when this PC's RAM cannot hold them all; "on" / "off".
    std::string experts_from_gguf = "auto";
    bool resident_cpu_experts = false; ///< mmap-backed static-cache misses copied into ordinary RAM
    /// R4: slots of VRAM-resident experts.  **0 = off, and off is the default.**
    /// **THE COMMENT THAT USED TO BE HERE WAS FALSE AND ROUND 328 MEASURED IT.**  It said "the cache has no
    /// consumer yet - `moe_hit_grouped_s2` does not exist - so switching it on costs the fill traffic and
    /// saves nothing".  The kernel exists (`src/kernels/cuda/s2_expert_grouped.cu`), it is wired at line ~660
    /// via `expert_hit_run`, and switching the cache on **does** move work off the CPU pool: the drain fell
    /// **19.076 -> 10.312 ms/token** at 4096 per-layer slots, for **-2.7 ms/token** end to end.  What was
    /// true is that the ADMISSION POLICY gave every slot to the first position, which is why the earlier
    /// measurement found nothing - see `expert_cache_per_layer`.
    int expert_cache = 0;
    int parallel = 1;   ///< --parallel N: conversations at once in --serve (1-8; native rows cap at 4)
    std::array<int, 3> expert_cache_remote{}; ///< CUDA1..3 slots; CUDA0 keeps dense/state/MTP
    std::string expert_cache_remote_placement = "stripe"; ///< stripe experts or assign complete layers to CUDA1..3
    bool expert_cache_cpu_order = false;
    /// **R4.2g.  ROUND 328 MEASURED THAT THE GLOBAL ADMISSION POLICY CANNOT WORK, AND THIS IS THE FIX.**
    /// The default policy hands out slots in arrival order from one counter shared by all 48 layers, so the
    /// first `n_slots` distinct pairs - about 26 LAYERS OF POSITION 0 - take every slot and hits are confined
    /// to them.  Measured at 256 slots: **1781 of 60000 = 2.97%**, against **21.4%** for 8 slots per layer and
    /// **70.4%** for 64, from `Memory/cache_allocation.py` on the same run's routing.  Off by default.
    bool expert_cache_per_layer = false;
    /// **R4.3.  `admit` NEVER EVICTED, AND THIS IS THE FLAG THAT LETS IT.**  The header called eviction "a
    /// measured question (`R4.1`'s LFU-decay vs LRU sweep)"; the answer is `buun-llama-cpp`'s - LRU victim,
    /// LFU gate.  Off by default so every run that predates it is bit-for-bit unchanged.
    bool expert_cache_evict = false;
    /// The PLE gather's prefetch, as an A/B arm.  The gather measured 2.10-2.61 ms/token because its sixteen
    /// row reads are sixteen SEPARATE page faults into a 26.8 GB mapping; see `ple_prefetch_enable`.
    bool no_ple_prefetch = false;
    /// R4.2e: a `profile.bin` from `tools/make_profile.py`.  **When given, it decides residency instead of the
    /// compulsory-miss policy**, which is the whole point: a profile ranked by routing frequency over a whole
    /// trace is what the plan's `h = 0.6447` refers to, and compulsory-miss measured 0.4864 because it fills
    /// with whatever the prompt touched FIRST.  Empty means no profile.  A GLM pack (--glm-pack) reads it too: its
    /// ranking decides each layer's VRAM slots and the warm-up's order (data/expert-profile-glm.bin).
    std::string expert_profile;
    /// #477 (--serve, opt-in): where to save what the expert tiers learned, as a profile `--expert-profile` reads
    /// (the resident experts first, then the routing counted); on QUIT and every `expert_profile_save_min` minutes
    /// between requests.  Empty (the default): nothing is written.  GLM packs (--glm-pack) only.
    std::string expert_profile_save;
    double expert_profile_save_min = 10.0;
    /// R4.2d: **ON by default**, because the measurement is unambiguous and the alternative is known-broken.
    /// Without it, 17 of 10,562 layers had the hit work done when the pool returned; with it, 9,190.  The
    /// A/B arm is `--no-hit-poke`.
    bool no_hit_poke = false;
    /// R0.9: capture each layer as THREE graphs and time them from outside the capture, which is the only
    /// valid way to get a per-stage table on the real graph.  Prints and exits; it is a measurement, not a run.
    bool gpu_stages = false;
    bool stats = false;
    bool shared_late = false;          ///< plan v0.3 P3 A/B: shared expert inside post[l] (old order)
    bool keep_canonical = false;       ///< plan v0.3 P1 A/B: load canonical copies of natively served tensors
    bool no_token_graph = false;       ///< plan v0.3 P3 A/B: two graphs per layer instead of one per token
    bool no_fused_gr = false;          ///< plan v0.3 P3 A/B: the six-kernel native gr_read + separate gr_write
    bool no_fast_attn = false;         ///< plan v0.3 P3 A/B: gather + one-block-per-head QSA attention
    bool no_publish_kernel = false;    ///< plan v0.3 P3 A/B: memcpy nodes for the doorbell and QSA step
    bool no_fused_gdn = false;         ///< plan v0.3 P3 A/B: llama.cpp-layout GDN step + separate out norm
    bool no_fast_select = false;       ///< plan v0.3 P7 A/B: FP64 row scores + bit-serial cell top-k
    /// Plan v0.3 P4: `--expert-cache auto` sizes the VRAM tier from what is free after the weights, the session
    /// and the KV state, minus this reserve for the graphs, the hit scratch and the head.
    int vram_reserve_mib = 500;
    bool vram_reserve_given = false;   ///< --vram-reserve-mib on the command line (--glm-pack: a small card's default gives way)
    /// `--vram-reserve-later-mib N` (--glm-pack): the reserve on a layer split's later GPUs (-1: --vram-reserve-mib's)
    int vram_reserve_later_mib = -1;
    /// Plan v0.3 P5: batched prompt processing in chunks of this many tokens (0 = the token path).
    int64_t prefill_chunk = 0;
    /// `--prefill auto`: the largest chunk (up to 8192) whose buffers the expert cache can lend.  Every expert a chunk
    /// routes to is streamed once per chunk, so a bigger chunk streams fewer bytes per token (the "ubatch" effect).
    bool prefill_auto = false;
    std::string prefill_arg;           ///< `--prefill` as given (the GLM engine reads it as STRATA_GLM_PREFILL)
    std::string dflash;                ///< `--dflash`: a DFlash2 draft GGUF for the GLM engine (STRATA_GLM_DFLASH)
    bool no_split_rows = false;        ///< plan v0.3 P4 A/B: one whole expert per pool thread
    /// Plan v0.3 P5: the prompt path borrows the top expert-cache slots for its buffers and refills them after
    /// the prompt (default); `--no-prefill-borrow` reserves the buffers' VRAM for the whole session instead.
    bool no_prefill_borrow = false;
    /// Plan v0.3 P5 validation: batch only positions [0, P) and run the rest of the prompt through the token path
    /// (teacher-forced), so the logits of positions >= P - which depend on the batched state - can be scored
    /// against the oracle at many positions.  0 = the whole prompt but the last position.
    int64_t prefill_until = 0;
    /// Plan v0.3 P6: after every processed position, append the residual after the last layer (hc x n_embd
    /// floats, the MTP draft head's input) to this file.  Token path only.
    std::string dump_final_r;
    /// Plan v0.3 P6: speculative decoding with a verify window of this many tokens (the last accepted token and
    /// spec-1 drafts); 0 = plain decode.  `spec_oracle` drafts from a token file (the expected continuation, for
    /// the exactness test); `spec_corrupt` N > 0 replaces every Nth draft with a wrong token.
    int spec = 0;
    std::string spec_oracle;
    std::string spec_follow, spec_follow_save;   // --glm-pack: STRATA_GLM_SPEC_FOLLOW / _SAVE (glm_pack_generate)
    int spec_corrupt = 0;
    /// Plan v0.3 P6: the MTP draft layer's runtime directory (tools/mtp_rt.py); drafts come from it.
    std::string mtp;
    int64_t mtp_window = 32768;   ///< the draft layer attends to the last N cells (0 = every cell)
    /// Plan v0.3 P6: the share (0..1) of each layer's distinct missed experts the GPU reads over PCIe from the
    /// pinned arena while the CPU computes the rest (verify windows).
    double pcie_frac = -1.0;   ///< < 0: the model's default (0.2 direct for the Q2_0 pack, 0.55 DMA for native packs)
    std::string pcie_mode = "auto";   ///< auto | dma | kernel | direct
    /// Plan v0.3 P6: every `adapt_every` rounds, swap up to `adapt_swaps` of the most-routed missing experts into
    /// the VRAM tier in place of the least-routed resident ones (decayed counts).  0 = static residency.
    int adapt_every = 4;
    /// Plan v0.3 P6: a draft enters the verify window only while every draft before it (and itself) has at least
    /// this probability under the draft layer; 0 = always --spec-1 drafts.
    double spec_min_p = 0.0;
    bool spec_min_p_set = false;   ///< --spec-min-p given (the DFlash decode's default cut is 0.9 otherwise)
    /// The most drafts a DFlash2 round may offer (its block size 8 allows up to 7); 0 = the whole block the
    /// window has room for.  A cap only narrows the block -- verification stays lossless.
    int spec_draft_n_max = 0;
    /// Stop when the model emits an end-of-turn token (<|endoftext|> 248044, <|im_end|> 248046, or --eos-ids).
    bool stop_eos = false;
    bool eos_given = false;    ///< --stop-eos or --eos-ids appeared: the glm path stops only when asked (defaults are qwen's)
    std::vector<int64_t> eos_ids = {248044, 248046};
    int spec_split = -1;       ///< verify window mode: -1 auto (time whole vs halves, strata::spec::WindowSplitPolicy),
                           ///< 0 whole, 1 split halves (`--spec-split` / `--no-spec-split` force one)
    /// --serve, multi-GPU layer split: "K" or "K1,K2,.." (the first layer of each later stage) or "auto" (placed
    /// from each GPU's free VRAM); empty = one GPU
    std::string layer_split;
    /// the later stages' devices "D1,D2,.." (default: the next visible GPUs; "0" with one K: both stages on this
    /// GPU, sharing everything - the bit-exact A/B of the hand-off)
    std::string split_device;
    /// Plan v0.3 P8: stay resident and take requests on stdin (see the --serve block in main).
    bool serve = false;
    /// --repl (native pack): answer the prompt on the command line, then stay resident and take
    /// `GEN <max_new> <id,id,...>` lines on stdin, one chat turn each - the wire contract of the --serve engine
    /// without its MTP/batched-prompt requirements.  A turn's answer is printed as `T <id>` per token then
    /// `DONE <generated> <stop|length>`; `QUIT` (or end of input) ends the process.
    bool repl = false;
    /// The vision path: keep a per-cell (t, h, w) rotary position table so --serve can take GENI requests.
    bool vision = false;
    int adapt_swaps = 96;
    /// A promoted miss must beat its victim's decayed route count by this much.  Lowering it makes the tier
    /// more aggressive; 1.5f is the shipped value.
    float adapt_gain = 1.5f;
    /// `--tail-skip R` (0 = off): decode only.  A CPU expert whose best routed rank in a verify window is R or
    /// lower is not read or computed, and its router weight is dropped (the others are not rescaled).  Resident
    /// experts always run.  PolyStrata's route tail skip, as in RustingStrata (`--tail-skip`).
    int tail_skip = 0;
    /// Keep a pinned RAM mirror of the VRAM-resident experts too.  Without it an adaptive swap has no victim:
    /// the RAM tier only holds the experts VRAM does not, so evicting a resident expert would send its next
    /// route back to the model file.  Off by default: it costs about the VRAM tier's size in extra RAM.
    bool expert_mirror = false;
    /// --serve: how many conversation checkpoints to keep between requests (0 = every request reads its whole
    /// prompt again, the v0.1.2 behaviour).  One is the GDN recurrence of the 36 layers, the QSA indexer tails and
    /// the PLE history (~118 MB of host RAM); the KV cache itself is positional and stays where it is.
    int prompt_cache = 32;
    /// --serve: the conversation cache's host-RAM budget in MiB (default 8 GiB).  The slot count is derived from it
    /// and from the free RAM left once the model is loaded, unless --prompt-cache was given explicitly.
    int64_t prompt_cache_ram_mib = 8192;
    bool prompt_cache_given = false;
    /// --serve: also keep a checkpoint every N freshly read prompt tokens (0 = only at the last turn boundary)
    int64_t prompt_cache_every = 1024;   ///< --checkpoint-stride: min new tokens between rolling checkpoints
    /// --serve: a prompt read from token 0 is also checkpointed at its first turn boundary - the end of the system
    /// prompt, which every chat of the same client shares - when that is at least N tokens (0 = never)
    int64_t prompt_cache_root = 2048;
    /// --serve: KV-shift salvage (llama.cpp cache-reuse style) for a prompt whose rendered prefix mutates
    /// between turns (a timestamp, a file tree): auto (default) enables it only for a verified pure-RoPE
    /// architecture with fp16 resident KV; on requests it (the gate still refuses with a logged reason);
    /// off disables.  Hybrid/recurrent (GDN/SSM) layers, PLE, quantized or streamed KV never shift - their
    /// state is not position-separable - so those models keep the exact checkpoint restore.
    std::string kv_shift = "auto";
    int64_t kv_shift_min_block = 64;   ///< smallest matching block worth shifting, in tokens
    /// --serve: the token that opens a chat turn (<|im_start|>).  The last one in a prompt is where the chat's
    /// history ends and the new assistant turn begins, which is the checkpoint the next request can reuse.
    int64_t turn_token = 248045;
    /// --serve: a text part of the prompt of at most N tokens (a chat message, the assistant header, a short tool
    /// result) goes through the verify windows, S tokens at a time, instead of the batched prompt path (0 = always
    /// the batched path).  32 is RustingStrata's `--short`: below it a prompt goes through the decode step there
    /// too (`GpuModel::prefill_with`), and at or above it through the chunked prefill.
    int64_t short_read = 32;
    /// The suffix drafter (prompt lookup): when the text being written repeats an earlier stretch of the context (code
    /// edits, quoted input, tool-call JSON) by at least this many tokens, the window may be filled with what followed
    /// it there instead of the MTP's drafts, where the MTP's own first guess agrees and the draft policy expects it to
    /// pay (strata/spec/draft_policy.hpp).  OFF by default: the MTP is the only draft source; N > 0 turns the lookup on.
    int suffix_draft = 0;
    /// --prompt-window: how many positions the teacher-forced prompt read covers per verify window for a native pack
    /// the batched prompt path does not cover (qwen35moe).  A wider window groups each layer's routed experts over
    /// more tokens, so their weights are read once for every token that uses them - the only prompt-speed lever this
    /// path has.  Costs VRAM in the verify arena (linear in the window) and 0 = --spec (the old behaviour), capped
    /// at strata::kernels::kVerifyMaxT.  Decode windows are unaffected (they follow --spec / --mtp-max-t).
    int prompt_window = 0;
    /// The MTP's own window cap (0 = --spec): with --spec 6 --mtp-max-t 4 the long windows come from suffix matches.
    /// Default 2 - ONE draft per round: the window is then the pending token plus the single draft `max_drafts_`
    /// allows, so the verifier never walks draft rows nobody filled.  `--mtp-max-t 0` restores `--spec`-sized MTP
    /// windows (and the `--suffix-draft` widening of --spec below).
    int mtp_max_t = 2;
    /// --draft mtp|dflash2: the draft source. `dflash2` drafts with a DF2P pack (`--draft-model`, the
    /// block-diffusion drafter of core/dflash2.hpp, ported from Flash2's engine) instead of the MTP layer;
    /// mutually exclusive with --dflash (the GLM GGUF drafter). CLI loop only in this port.
    std::string draft = "mtp";
    std::string draft_model;       ///< --draft-model PACK (tools/dflash2_pack.py output, DF2P v1)
    std::string draft_tap;         ///< --draft-tap output|block-input (empty: the pack's own default)
    std::string draft_fallback;    ///< --draft-fallback mtp|none (empty: none with --draft dflash2, as Flash2)
    std::string mtp_draft_vocab;   ///< --mtp-draft-vocab FILE (default <mtp>/draft_vocab.bin)
    double draft_conf = 0.0;       ///< --draft-conf P: the window ends where the product of the selector's probabilities falls below P
    bool draft_conf_set = false;   ///< --draft-conf was given (0 then means "no cumulative gate"; unset: the GGUF --dflash path defaults it to 0.7, like the pack configs the dashboard writes)
    std::vector<int> dflash_taps;  ///< --dflash-tap-override "l,l,...": the GGUF drafter's target (tap) layers, replacing dflash.target_layers from its metadata
    /// --lookup-max-t N (up to DraftPolicy::kMaxT): how wide a suffix-lookup verify window may be.  The MTP keeps
    /// --mtp-max-t rows; only a lookup that the policy expects to pay uses the wider window.  0 keeps the old rule,
    /// -1 (default) reads MNTQ_LOOKUP_MAX_T and, when that is unset, enables 12 on one-GPU CUDA with --suffix-draft
    /// and a narrow MTP.  Upstream Strata measured rewrites/agent edit turns +11..14% at 12 (locally +16..19%).
    int lookup_max_t = -1;
    /// --lookup-sizes A,B,.. : the lookup-only window sizes above the MTP's (default: MTP+1, MTP+2 and --lookup-max-t).
    std::string lookup_sizes;
    /// --spec before --lookup-max-t widened it.  The MTP drafter keeps these rows; its MMVQ graphs only support a
    /// small set of widths, so a 12-row lookup must not make the drafter load 12 rows.
    int mtp_load_t = 0;
    /// A control vector on the residual stream (strata/kernels/cvec.hpp), with llama.cpp's flags: the
    /// `experimental-speed-projection` profile passes `--control-vector-scaled FILE:1.0 --control-vector-layer-range
    /// 4 44 --cvec-mode project --cvec-dir per-layer`.  None by default; --serve switches a loaded one per request.
    std::vector<std::pair<std::string, float>> cvec_files;
    int cvec_first = -1, cvec_last = -1;   ///< llama.cpp's defaults: 1 .. the last layer
    int cvec_mode = 1;                     ///< 0 = project, 1 = add (llama.cpp's default)
    int cvec_single = -1;                  ///< --cvec-dir single:L (project mode): layer L's direction everywhere
};

// The window sizes a lookup may use.  Without --lookup-max-t every size up to --spec stays legal (the old rule).
// With it, the MTP keeps its own sizes and a lookup gets only MTP+1, MTP+2 and N by default; bit t means size t.
unsigned lookup_size_mask(const Options& o) {
    if (o.lookup_max_t <= 0) return ~0u;
    const int s_mtp = o.mtp_max_t > 0 ? std::min(o.mtp_max_t, o.spec) : o.spec;
    unsigned m = 0;
    auto add = [&](int t) { if (t >= 0 && t < 32) m |= 1u << t; };
    for (int t = 1; t <= s_mtp; ++t) add(t);
    if (o.lookup_sizes.empty()) {
        for (int t : {s_mtp + 1, s_mtp + 2, o.lookup_max_t})
            if (t >= 2 && t <= o.spec) add(t);
    } else {
        size_t at = 0;
        while (at < o.lookup_sizes.size()) {
            const int t = std::atoi(o.lookup_sizes.c_str() + at);
            if (t >= 2 && t <= o.spec) add(t);
            const size_t comma = o.lookup_sizes.find(',', at);
            if (comma == std::string::npos) break;
            at = comma + 1;
        }
    }
    return m;
}

void usage() {
    std::fprintf(stderr,
                 "mntq generate --pack DIR --tokens \"1,2,3\" [options]\n"
                 "\n"
                 "  --pack DIR           the pack directory (default pack/full)\n"
                 "  --glm-pack DIR       a GLM-5.3-Flash pack (M3.1): the verified Glm5Model runner behind the\n"
                 "                       same wire contract (T <id> / DONE; --serve reads GEN lines)\n"
                 "  --dflash GGUF        (--glm-pack) draft with a DFlash2 block drafter made for the model: each\n"
                 "                       round it drafts up to --spec T - 1 tokens (default its block size - 1), one\n"
                 "                       verify window checks them; --spec-min-p P stops a draft at a selector\n"
                 "                       confidence below P (default 0.5 on 3+ GPUs, 0.95 on one; two GPUs: at\n"
                 "                       least one draft, up to 4 while the confidences' product stays at 0.9 -\n"
                 "                       MNTQ_GLM_DFLASH_MIN / _CUM).  The model's\n"
                 "                       MTP block is not loaded with it.  Env: MNTQ_GLM_DFLASH\n"
                 "  --spec-draft-n-max N  (--dflash) the most drafts a round may offer, 1..7 (the block size 8\n"
                 "                       minus the accepted token); 0 = the whole block the window has room for.\n"
                 "                       A cap only narrows the block, so verification stays lossless.\n"
                 "  --spec-draft-p-min P  (--dflash) the same confidence gate as --spec-min-p, llama.cpp's name for\n"
                 "                       it: the walk stops at the first selector confidence below P (0 = none).\n"
                 "  --dflash-tap-override L,...  (--dflash) read these target layers instead of the GGUF's\n"
                 "                       dflash.target_layers (same count; e.g. late semantic taps\n"
                 "                       \"20,24,28,32,36\" for a file built with early ones like 0,3,...,\n"
                 "                       which predict poorly - the load warns when a tap is below layer 10)\n"
                 "  --draft mtp|dflash2  the draft source (default mtp); dflash2 needs --draft-model PACK (a DF2P\n"
                 "                       pack, tools/dflash2_pack.py) and drafts instead of the MTP (CLI + serve)\n"
                 "  --draft-model PACK   (--draft dflash2) the pack file\n"
                 "  --draft-tap STYLE    (--draft dflash2) output|block-input: which tensor of each target layer\n"
                 "                       the pack reads (default: the pack's own, via core/tap_plan.hpp)\n"
                 "  --draft-conf P       (--draft dflash2) end the window where the product of the selector's\n"
                 "                       probabilities falls below P (0 = --spec-min-p's per-draft floor)\n"
                 "  --draft-fallback S   (--draft dflash2) mtp|none: none (the default) loads no MTP layer and a\n"
                 "                       drafter that cannot start is an error; mtp keeps the MTP as the fallback\n"
                 "  --mtp-draft-vocab F  (--draft dflash2) the draft head's token subset (default <mtp>/draft_vocab.bin)\n"
                 "  --spec-follow PATH   (--glm-pack) speed A/B: every request decodes this continuation (token ids,\n"
                 "                       as --tokens-file takes them) instead of its own picks and ends with it; the\n"
                 "                       drafting decodes keep exactly the drafts that match it, so two builds or\n"
                 "                       settings process the same text.  Env: MNTQ_GLM_SPEC_FOLLOW\n"
                 "  --spec-follow-save PATH  (--glm-pack) write each request's decoded token ids there (for the above).\n"
                 "                       Env: MNTQ_GLM_SPEC_FOLLOW_SAVE\n"
                 "  --expert-cache auto|N  (--glm-pack) the expert pool in VRAM: auto (the default) takes the free\n"
                 "                       VRAM less the reserve and checks it again once written; N caps the first\n"
                 "                       GPU's at N of its largest experts.  Env: MNTQ_GLM_EXPERT_CACHE\n"
                 "  --vram-reserve-mib N (--glm-pack) VRAM kept free beside the expert pool (default 500; a small\n"
                 "                       card's gives way to the pool's floor).  Env: MNTQ_GLM_RESERVE_MB\n"
                 "  --vram-reserve-later-mib N  (--glm-pack) the same on a split's later GPUs (default: the above).\n"
                 "                       Env: MNTQ_GLM_RESERVE_LATER_MB\n"
                 "  --glm-ram-resident   the pinned RAM tier holds every expert VRAM does not, and nothing is evicted\n"
                 "                       to disk. The start fails if the tier cannot hold them (raise MNTQ_GLM_RAM_GB\n"
                 "                       or lower --max-context). Env: MNTQ_GLM_RAM_RESIDENT=1\n"
                 "  --glm-ram-slack N    extra RAM-tier slots per MoE layer (MNTQ_GLM_RAM_SLACK; default 16 when\n"
                 "                       resident, 0 otherwise)\n"
                 "  --parallel N         --serve: up to N requests decode at once (1-8, default 1). One GPU decodes\n"
                 "                       them together (each weight read once for all); a split pipelines them\n"
                 "                       across its cards. Each extra conversation keeps its own context state\n"
                 "  --group-experts      --serve: the rows of a batched step route first, then each distinct routed\n"
                 "                       expert runs once for all of them (on with --parallel > 1; --no-group-experts\n"
                 "                       turns it off)\n"
                 "  --tokens LIST        the prompt as comma-separated token IDS (required)\n"
                 "  --repl               a native pack stays resident: answer the --tokens prompt, then take\n"
                 "                       `GEN <max_new> <id,id,...>` lines on stdin, one chat turn each, printing\n"
                 "                       `T <id>` per generated token and `DONE <generated> <stop|length>` (the\n"
                 "                       --serve wire contract; QUIT or end of input ends the process)\n"
                 "  --tokens-file PATH   pretokenized prompt, commas or whitespace (alternative to --tokens)\n"
                 "  --ple-gguf PATH      required PLE table (original second GGUF shard)\n"
                 "  --no-ple             explicit diagnostic ablation of the PLE layer\n"
                 "  --ple-io direct|mmap|ram  n-gram table reads (plan v0.3 P2). direct (default): unbuffered\n"
                 "                       SSD reads; mmap: the A/B mapping; ram: warm the table into the OS\n"
                 "                       file cache at load (16 random pages a token otherwise fault)\n"
                 "  --ple-row-cache N    bounded cache of fetched rows, 90 B each (default 1048576; 0 = off)\n"
                 "  --ple-inflight N     outstanding SSD reads (default 64)\n"
                 "  --ple-delay-us U     fault injection: each row read completes no earlier than U us\n"
                 "  --ple-sync-submit    A/B arm: submit table reads on the token thread (default: an I/O thread)\n"
                 "  --kv fp16|int8       KV storage (plan v0.3 P7): int8 codes + fp16 scale per 64 values, half the\n"
                 "                       VRAM; default fp16 until gate G-C accepts int8\n"
                 "  --kv q4_0            4-bit K/V after a Hadamard rotation (PR #21): half of int8's memory,\n"
                 "                       slightly lower precision\n"
                 "  --kv k8v4            hybrid: INT8 K (exact attention scores) + rotated Q4_0 V, 816 B/cell\n"
                 "                       (vs int8's 1,056); not with --kv-resident\n"
                 "  --kv-resident N      KV streaming: keep N cells of each QSA layer in VRAM (min 20480) and the\n"
                 "                       whole K/V in pinned RAM; the freed VRAM goes to expert slots. 0 (default):\n"
                 "                       all of it in VRAM. A context of N cells or fewer is not streamed. With\n"
                 "                       --glm-pack: N positions of each DSA layer's latent cache\n"
                 "                       (MNTQ_GLM_KV_RESIDENT)\n"
                 "  --kv-streaming on|off  KV streaming as a switch (the setup writes `on` into the config): on keeps\n"
                 "                       --kv-resident's N cells in VRAM, 32768 when it gives none; off keeps all\n"
                 "                       of the KV in VRAM whatever --kv-resident says\n"
                 "  --stream-token       enqueue token work on the session stream (experimental)\n"
                 "  --check-logits       copy and check all logits in the stream-token path\n"
                 "  --gr-fp32-activations  experimental CUDA-oracle GR activation precision\n"
                 "  --gr-native-mmvf      experimental pinned GR norm/projections; implies FP32 activations\n"
                 "  --native-bf16         experimental CUDA-oracle SSM/router/indexer BF16 projections\n"
                 "  --native-bf16-extra   experimental CUDA-oracle PLE/shared gate BF16 projections\n"
                 "  --native-ple-key      experimental native PLE key; requires --native-dense-gguf\n"
                 "  --native-moe-combine  experimental pinned CUDA routed/shared combination\n"
                 "  --native-gdn          experimental pinned CUDA GDN norms/gates/recurrence\n"
                 "  --native-flash-attn-short  diagnostic pinned vector attention; --max-context <=256\n"
                 "  --native-qsa-indexer  experimental pinned indexer key cache and pooling\n"
                 "  --native-qsa          experimental pinned QSA normalization and output gate\n"
                 "  --native-rope         experimental pinned text-only CUDA rotary arithmetic\n"
                 "  --native-ple-postops  experimental pinned PLE postprojection arithmetic\n"
                 "  --native-router       experimental pinned CUDA 512-expert top-10 routing\n"
                 "  --cpu-oracle-q8-0     experimental pinned CPU expert quantization and dot reduction\n"
                 "  --native SHARD1      every full-context native path at once (plan v0.3 P1): stream-token,\n"
                 "                       GR MMVF, BF16, head, dense + PLE key, MoE combine, GDN, router, QSA,\n"
                 "                       indexer, RoPE, PLE postops, and the CPU q8_0 contract unless the\n"
                 "                       expert cache is on. Individual --native-* flags stay for A/B.\n"
                 "  --native-head-gguf PATH  native Q5_K head from model shard 1; requires --stream-token\n"
                 "  --native-dense-gguf PATH native GDN/QSA/shared projections; repeat for each source model shard\n"
                 "  --expert-cache-cpu-order  experimental GPU expert reduction matching CPU order\n"
                 "  --max-new N          tokens to generate (default 16)\n"
                 "  --max-context N      KV/state capacity (default 32000)\n"
                 "  --greedy             argmax (the default)\n"
                 "  --seed S             enable sampling with this Philox seed\n"
                 "  --top-k N --top-p F --temperature F\n"
                 "  --dump-logits PATH   write one line of raw logits per position\n"
                 "  --logits-stride N    store every Nth row plus final input (default 1); N>1 requires --max-new 1\n"
                 "  --dump-residual PATH write the final R (hc x n_embd, f32) for head bisection\n"
                 "  --dump-layers PATH   write R after EVERY layer, per position: the C1 bisection ladder\n"
                 "  --dump-halves PATH   write both halves' block_out and inject per layer: the half bisection\n"
                 "  --dump-routing PATH  write the routed expert ids and weights per layer per position (P0.S8)\n"
                 "  --no-capture         run the layers directly instead of replaying graphs\n"
                 "  --shared-late        A/B: shared expert after the CPU pool (default: overlapped with it)\n"
                 "  --keep-canonical     A/B: also load canonical copies of natively served tensors (more VRAM)\n"
                 "  --vision             --serve takes images too (GENI requests; embeddings from mntq-vision)\n"
                 "  --prompt-cache N     --serve: keep N conversation checkpoints between requests (default 32, ~118 MB\n"
                 "                       of RAM each; 0 = read every prompt from the start)\n"
                 "  --prompt-cache-ram N --serve: the cache's RAM budget in MiB (default 8192 = 8 GiB); the checkpoint\n"
                 "                       count follows it and the RAM free once the model is loaded\n"
                 "  --prompt-cache-every N  --serve: also checkpoint every N fresh prompt tokens (default 1024, 0 = off)\n"
                 "  --max-checkpoints N  --serve: rolling checkpoint pool size (default: RAM-derived, 0 = off,\n"
                 "                       1 = legacy root-only); alias of --prompt-cache\n"
                 "  --checkpoint-stride N  --serve: min new tokens before a new rolling checkpoint (default 1024);\n"
                 "                       alias of --prompt-cache-every\n"
                 "  --checkpoint-ram-mib N  --serve: host-RAM cap for checkpoint snapshots in MiB (default 8192);\n"
                 "                       alias of --prompt-cache-ram\n"
                 "  --kv-shift MODE    --serve: auto|on|off (default auto) salvage a matching block after an early\n"
                 "                       prefix mutation by RoPE-shifting its KV; auto = pure-RoPE fp16-KV models only,\n"
                 "                       never hybrid/GDN (exact checkpoint restore there)\n"
                 "  --kv-shift-min N   --serve: smallest salvaged block worth shifting, in tokens (default 64)\n"
                 "  --turn-token ID      --serve: the token that opens a chat turn (default 248045, <|im_start|>)\n"
                 "  --short-read N       --serve: read at most N fresh text tokens through the decode windows instead\n"
                 "                       of the batched prompt path (default 64, 0 = off)\n"
                 "  --suffix-draft N     prompt lookup: draft from an earlier repeat of the last N+ tokens of context\n"
                 "                       when it pays (default 0 = MTP only)\n"
                 "  --mtp-max-t M        cap the MTP's windows at M tokens (default 2 = one draft per round;\n"
                 "                       0 = --spec, where longer ones come from suffixes)\n"
                 "  --lookup-max-t N     prompt-lookup windows up to N tokens while the MTP keeps --mtp-max-t\n"
                  "                       (0 = off, default: MNTQ_LOOKUP_MAX_T, else 12 on one-GPU CUDA with\n"
                  "                       --suffix-draft and --mtp-max-t > 0; up to 16).  Upstream Strata's\n"
                  "                       rewrite/edit-trick.\n"
                  "  --lookup-sizes A,B   lookup-only window sizes past the MTP's (default: MTP+1, MTP+2, N)\n"
                  "  --spec-split         verify window in split halves (the card works on one half's layer while the\n"
                  "                       CPU computes the other's experts); --no-spec-split forces whole windows.\n"
                  "                       Default: time both modes per window width (3 windows each), keep the faster\n"
                  "                       and re-time the other every 32nd window; STRATA_WINDOW_SPLIT_DEBUG prints\n"
                  "                       the choices.  `--spec-split` also enables the split on prompt windows.\n"
                  "  --control-vector-scaled FILE:SCALE[,...]  a control vector GGUF on the residual stream (llama.cpp's\n"
                 "                       format; --control-vector FILE = scale 1).  --serve: requests switch it (cvec=0|1)\n"
                 "  --control-vector-layer-range A B  the layers it follows (inclusive; default 1 .. the last)\n"
                 "  --cvec-mode add|project  h += s v (default) or h -= s (h.v) v with v unit\n"
                 "  --cvec-dir per-layer|single:L  each layer's own direction (default) or layer L's everywhere (project)\n"
                 "  --no-token-graph     A/B: two graphs per layer (the host launches each) instead of one per token\n"
                 "  --no-fused-gr        A/B: the six-kernel hyper-connection read and a separate write (native)\n"
                 "  --prefill CHUNK      batched prompt processing in chunks of CHUNK tokens (needs --native); auto =\n"
                 "                       the largest chunk up to 8192 whose buffers fit the card (lent cache slots,\n"
                  "                       or qwen35moe's own arena)\n"
                 "  --no-pool            skip the CPU expert pool (the GPU-only floor)\n"
                 "  --sync-every-layer   debug: synchronise after every layer\n"
                 "  --ple-gguf PATH      the n-gram/PLE shard.  WITHOUT IT LAYER 1's PLE IS SILENTLY SKIPPED,\n"
                 "                       which changes every number downstream - pass it for any real run\n"
                 "  --dump-mixed PATH    write the post-attention residual (n_embd, f32)\n"
                 "  --stage-timing       per-stage KERNEL-COUNT shares.  NOT a time profile: an uncaptured\n"
                 "                       event interval includes host gaps, so run with --gpu-only-full first\n"
                 "  --graph-only         MEASURE: replay the 48 `pre` graphs only.  OMITS the 48 `post` graphs\n"
                 "                       and the LM head, so it is NOT the GPU floor (R0.3, Memory/ERRORS.md A4)\n"
                 "  --gpu-only-full      MEASURE: replay pre+post for all 48 layers plus the LM head, no pool.\n"
                 "                       THE TRUE PER-TOKEN GPU FLOOR.  Quote this one, not --graph-only.\n"
                 "  --stats              print the per-stage breakdown\n"
                 "  --gpu-stages         R0.9: capture the layer as three graphs (mixer / ffn+router / post)\n"
                 "                       and time them from OUTSIDE the capture.  The per-stage table on the\n"
                 "                       real graph that --stage-timing cannot give.  Prints and exits.\n"
                 "  --expert-profile P   R4.2e: pre-load the VRAM tier from a `profile.bin` (see\n"
                 "                       tools/make_profile.py) instead of admitting on first use.\n"
                 "  --expert-profile-save P  --serve, #477 (--glm-pack): save what the expert tiers learned (the\n"
                 "                       experts in VRAM, then the routing counted) as a profile at P, on QUIT\n"
                 "                       and every --expert-profile-save-every MIN minutes (default 10; 0 = on\n"
                 "                       QUIT only) between requests; start from it with --expert-profile P\n"
                 "  --no-hit-poke        R4.2d's A/B arm.  The hit path pokes the driver once right after its\n"
                 "                       launch so the GPU starts while the CPU pool runs; without it the work\n"
                 "                       waits for the next driver entry and does not overlap at all.\n"
                 "  --no-ple-prefetch     A/B arm: read the PLE table's sixteen rows one at a time, instead of\n"
                 "                       issuing them in one PrefetchVirtualMemory call.\n"
                 "  --expert-cache N     R4: keep N expert blobs resident in VRAM and compute their rows on the\n"
                 "                       GPU via `moe_hit_grouped_s2`.  DEFAULT 0.  Measured at 4096 slots\n"
                 "                       with --expert-cache-per-layer: 54.4%% hits, CPU pool drain 19.1 -> 10.3\n"
                 "                       ms/token, -2.7 ms/token end to end.\n"
                 "  --expert-cache-device1 N  pre-fill N experts on CUDA1 (experimental)\n"
                 "  --expert-cache-device2 N  pre-fill N more experts on CUDA2\n"
                 "  --expert-cache-device3 N  pre-fill N more experts on CUDA3\n"
                 "  --expert-cache-remote-placement stripe|layer  distribute expert ranks or whole\n"
                 "                       layers across CUDA1..3 (default: stripe)\n"
                 "  --expert-cache-per-layer  R4.2g: give each layer its OWN slots instead of letting the first\n"
                 "                       position take all of them.  The default policy fills in arrival order\n"
                 "                       from one shared counter, so 256 slots went to ~26 layers of position 0\n"
                 "                       and measured **2.97%%**.  Per-layer, the same routing gives 21.4%% at 8\n"
                 "                       slots/layer and 70.4%% at 64.\n"
                 "  --expert-cache-evict  R4.3: let a FULL pool take the least-recently-used slot when the newcomer\n"
                 "                       clears the LFU gate (aged miss count >= 8 and above the victim's).  Default\n"
                 "                       off: a full pool refuses new experts forever, which is what confines a long\n"
                 "                       run to whatever the first tokens routed.\n"
                 "  --expert-mirror      keep a pinned RAM mirror of the VRAM-resident experts so the adaptive tier\n"
                  "                       can evict them without an SSD read.  Costs about the VRAM tier's size in\n"
                  "                       extra RAM; off by default.\n"
                  "  --adapt-gain F       a routed miss must beat its victim's decayed count by F (default 1.5).\n"
                 "  --tail-skip R        decode only: a CPU expert whose best routed rank in a window is R or\n"
                 "                       lower is neither read nor computed, and its weight is dropped (the rest\n"
                 "                       are not rescaled).  Resident experts always run.  0 = off (default);\n"
                 "                       R=7 drops at most the last of 8 picks, R=6 the last two.\n"
                  "  --no-host-worker     R2.2: the A/B arm.  By default the HOST THREAD joins the drain, so the\n"
                 "                       pool is six threads on six cores instead of five plus an idle core;\n"
                 "                       this flag restores the five-worker form for comparison on `pool phases`.\n"
                 "  --pool-workers N     R2.2: CPU expert pool worker count.  Default 0 = every physical core\n"
                 "                       except the one the host loop spins on.  A sweep is how the pool's\n"
                 "                       deviation from `cpu_s2` is attributed.  On a hybrid CPU the workers take\n"
                 "                       the PERFORMANCE cores first (worker i -> core i), so a small N means P-cores\n"
                 "                       only: 7 is the 8 P-cores of an i7-12700K minus the host's, 11 adds the 4 E-.\n"
                 "  --experts-from-gguf auto|on|off  a native pack without experts.bin: the experts straight from the\n"
                 "                       model GGUF - those the GPUs do not hold kept in RAM, hottest first, as far as\n"
                 "                       the free RAM goes (MNTQ_EXPERT_RAM_GB caps it), the rest read when routed\n"
                 "                       (auto, the default: when the RAM cannot hold every expert)\n"
                 "  --mmap-experts       R2.1: opt OUT of the resident expert arena, back to MapViewOfFile.\n"
                 "                       The A/B arm: the mmap's rate depends on the OS page cache holding\n"
                 "                       34 GB, and measured 71.97 vs 34.78 ms/token cold vs warm.\n"
                 "  --resident-cpu-experts  with mmap and a static profile, keep CPU misses resident in ordinary RAM.\n"
                 "                       Borrowed GPU-cache entries may read from mmap during prompt prefill.\n");
}

/// All shards of a split GGUF, from shard 1's path ("...-00001-of-00002.gguf"); just the path when it is not split.
std::vector<std::string> model_shards(const std::string& first) {
    const std::string tag = "-00001-of-";
    const size_t at = first.rfind(tag);
    if (at == std::string::npos || first.size() < at + tag.size() + 10) return {first};
    const int total = std::atoi(first.substr(at + tag.size(), 5).c_str());
    std::vector<std::string> out;
    for (int i = 1; i <= total && i <= 99; ++i) {
        char num[8];
        std::snprintf(num, sizeof num, "%05d", i);
        std::string p = first;
        p.replace(at + 1, 5, num);
        if (std::ifstream(p, std::ios::binary)) out.push_back(p);
    }
    return out.empty() ? std::vector<std::string>{first} : out;
}

/// A sibling GGUF carrying a PLE table whose layout arrays match the model's metadata, or "".
/// REAP-pruned quants ship without per_layer_token_embd.weight (llama.cpp refuses them too); the
/// table is architecture furniture, identical across qwen4exp files, so borrowing a validated
/// sibling's keeps PLE on instead of failing the load (mirrors the ggml lane's borrow_ple_table).
/// The table must also be stored in a type PleTable reads (IQ4_NL/Q8_0/BF16): a sibling model of
/// another quant may carry the same table as Q5_0/Q4_0, which this engine refuses - preferring a
/// dedicated *PLE* sidecar, then any sibling whose table type is readable.
std::string find_ple_donor(const std::string& ple_gguf, const std::string& model_meta_file) {
    try {
        strata::GgufFile model(model_meta_file);
        strata::MetaValue off, siz;
        if (!model.get_full("qwen4exp.ple.head_offsets", off) ||
            !model.get_full("qwen4exp.ple.head_vocab_sizes", siz) ||
            off.type != strata::MetaType::ARRAY || siz.type != strata::MetaType::ARRAY ||
            off.items.empty() || off.items.size() != siz.items.size()) return "";
        std::vector<std::string> skip;
        for (const auto& s : model_shards(model_meta_file))
            skip.push_back(std::filesystem::path(s).filename().string());
        skip.push_back(std::filesystem::path(ple_gguf).filename().string());
        std::vector<std::filesystem::path> cands;
        std::error_code ec;
        for (const auto& e : std::filesystem::directory_iterator(
                 std::filesystem::path(ple_gguf).parent_path(), ec)) {
            const auto p = e.path();
            if (p.extension() != ".gguf") continue;
            if (std::find(skip.begin(), skip.end(), p.filename().string()) != skip.end()) continue;
            cands.push_back(p);
        }
        std::sort(cands.begin(), cands.end());
        std::stable_partition(cands.begin(), cands.end(), [](const std::filesystem::path& p) {
            std::string n = p.filename().string();
            for (char& c : n) c = (char) std::tolower((unsigned char) c);
            return n.find("ple") != std::string::npos;
        });
        for (const auto& cand : cands) {
            try {
                strata::GgufFile donor(cand.string());
                const strata::TensorInfo* tab = donor.find("per_layer_token_embd.weight");
                if (!tab) continue;
                const char* tn = tab->type_name();
                if (std::strcmp(tn, "IQ4_NL") != 0 && std::strcmp(tn, "Q8_0") != 0 &&
                    std::strcmp(tn, "BF16") != 0) continue;   // PleTable cannot read this encoding
                strata::MetaValue doff, dsiz;
                if (!donor.get_full("qwen4exp.ple.head_offsets", doff) ||
                    !donor.get_full("qwen4exp.ple.head_vocab_sizes", dsiz) ||
                    doff.type != strata::MetaType::ARRAY || dsiz.type != strata::MetaType::ARRAY ||
                    doff.items.size() != off.items.size() || dsiz.items.size() != siz.items.size()) continue;
                bool same = true;
                for (size_t i = 0; i < off.items.size(); ++i)
                    same = same && doff.items[i].u == off.items[i].u && dsiz.items[i].u == siz.items[i].u;
                if (same) return cand.string();
            } catch (...) {
            }
        }
    } catch (...) {
    }
    return "";
}

bool parse_i64_list(const char* s, std::vector<int64_t>& out, std::string& err) {
    out.clear();
    std::string text(s);
    for (char& c : text) if (c == ',') c = ' ';
    std::istringstream input(text);
    std::string token;
    while (input >> token) {
        int32_t id = 0;
        const auto parsed = std::from_chars(token.data(), token.data() + token.size(), id);
        if (parsed.ec != std::errc{} || parsed.ptr != token.data() + token.size() || id < 0) {
            err = "invalid token id: expected an integer in [0, 2147483647]";
            out.clear();
            return false;
        }
        out.push_back(id);
    }
    if (out.empty()) { err = "token list was empty"; return false; }
    return true;
}

/// The pool's adapter plus the wall-clock it spent, so the report can say how much of the token was the CPU.
struct Drive {
    strata::core::ExpertDispatch d;
    double cpu_ms = 0;
    int64_t calls = 0;
    /// THE ROUTING TRACE, which is P0.S8 and a stated prerequisite of Phase 3.  `drive_pool` is called once
    /// per layer from the main loop - the workers live inside `expert_pool_dispatch` - so a single FILE* here
    /// needs no locking.  `d.layers` is the CURRENT layer on entry (the adapter increments it as it walks the
    /// blob), which is why the layer index comes from there rather than from a counter of our own.
    std::FILE* routing = nullptr;
};

void drive_pool(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd, int64_t k,
                float* out) {
    Drive* t = (Drive*) user;
    const Clock::time_point a = Clock::now();
    strata::core::expert_pool_dispatch(&t->d, x_f, ids, weights, n_embd, k, out);
    t->cpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - a).count();
    ++t->calls;
    // THE ROUTING TRACE.  Written AFTER the dispatch so the layer index is still this layer's: `d.layers` is
    // advanced by the adapter as it consumes the blob, and reading it after the call is the same value the
    // dispatch used.  Record = int32 layer, int32 k, k int32 ids, k float weights.
    if (t->routing != nullptr) {
        // **`d.layers` HAS ALREADY BEEN ADVANCED BY THE TIME THIS RUNS, AND THE FIRST TRACE WAS OFF BY ONE
        // BECAUSE OF IT.**  The adapter walks the blob by incrementing `d.layers` as it consumes each layer's
        // experts, so after the dispatch it holds the NEXT layer's index.  `tools/make_profile.py` caught it
        // with a bounds check when the trace turned out to span 1..48 instead of 0..47.  The hit-rate CURVE was
        // unaffected - it is a per-layer split, and shifting every layer by one preserves both metrics - but
        // anything keyed on the layer index, which is exactly what a cache profile is, would have been wrong.
        const int32_t layer_idx = (int32_t) (t->d.layers - 1);
        if (layer_idx < 0 || layer_idx >= 48) {
            std::fprintf(stderr, "mntq generate: the routing trace saw layer %d, outside 0..47\n", layer_idx);
            return;
        }
        const int32_t rec[2] = {layer_idx, (int32_t) k};
        std::fwrite(rec, sizeof rec, 1, t->routing);
        std::fwrite(ids, sizeof(int32_t), (size_t) k, t->routing);
        std::fwrite(weights, sizeof(float), (size_t) k, t->routing);
    }
}

/// Plan v0.3 P6: the pool for a verify window.
void drive_pool_multi(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                      int64_t layer) {
    Drive* t = (Drive*) user;
    t->d.layers = layer;
    const Clock::time_point a = Clock::now();
    {
        // Several row verifiers may run at once (STRATA_QWEN_ROWS_CONCURRENT): the pool has one set of workers
        // and one dispatch scratch, so its dispatch is serialized.  The rows' GPU work still overlaps.
        static std::mutex pool_mu;
        std::lock_guard<std::mutex> lk(pool_mu);
        strata::core::expert_pool_dispatch_multi(t->d, x_f, ids, n_tok, k, out);
    }
    t->cpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - a).count();
    ++t->calls;
    // the routing trace for the serve path: the same record format drive_pool writes (layer, k, ids, weights),
    // one record per token.  The multi dispatch fuses the router weights into the kernel and does not surface
    // them, so records carry unit weights: tools/make_profile.py ranks pairs by routed frequency, which is the
    // signal that matters; a one-shot --dump-routing run records true weights if a weighted ranking is wanted.
    if (t->routing != nullptr && layer >= 0 && layer < 48) {
        for (int64_t tok = 0; tok < n_tok; ++tok) {
            const int32_t rec[2] = {(int32_t) layer, (int32_t) k};
            std::fwrite(rec, sizeof rec, 1, t->routing);
            std::fwrite(ids + tok * k, sizeof(int32_t), (size_t) k, t->routing);
            static const float one[64] = {};   // k <= 64 in a verify window; zeros read as unit weights
            std::fwrite(one, sizeof(float), (size_t) k, t->routing);
        }
    }
}

/// Layer split: every verify stage shares one Drive (its counters, usage and failure flags); the GPU plan, the expert
/// cache and the PCIe share the pool uses for a layer are those of the stage that runs it.
struct SplitDrive {
    static constexpr int kMax = 8;
    Drive* base = nullptr;
    int n = 0;                                    ///< stages
    int64_t end[kMax] = {};                       ///< stage i runs the layers from end[i - 1] (0) below end[i]
    strata::core::GpuPlanSink* plan[kMax] = {};
    const uint8_t* cache_base[kMax] = {};
    const uint64_t* cache_slot_off[kMax] = {};
    int pcie_num[kMax] = {};
};
void drive_pool_split(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                      int64_t layer) {
    SplitDrive* s = (SplitDrive*) user;
    int st = 0;
    while (st + 1 < s->n && layer >= s->end[st]) ++st;
    Drive& d = *s->base;
    d.d.plan = s->plan[st];
    d.d.cache_base = s->cache_base[st];
    d.d.cache_slot_off = s->cache_slot_off[st];
    d.d.pcie_num = s->pcie_num[st];
    drive_pool_multi(s->base, x_f, ids, n_tok, k, out, layer);
}

/// Layer split across GPUs: a later stage on its own device, with its own copy of the dense weights, a session, an
/// expert cache for its layers, a verify window and a prompt path; the last one also holds the head (the drafter
/// lives on its device too).
struct GpuStage {
    int dev = 0;
    int64_t lb = 0, le = 0;
    double pcie_frac = 0.0;
    strata::core::WeightTable wt;
    strata::core::NativeDense dense;
    strata::core::NativeHead head;
    strata::core::SessionState ss;
    cudaStream_t stream = nullptr;
    strata::core::ExpertCache cache;
    std::vector<std::pair<int32_t, int32_t>> profile;   ///< its layers' share of the profile, hottest first
    int32_t* d_res = nullptr;                            ///< the residency table on its device
    strata::core::Verifier ver;
    strata::prefill::Prefill sp;
    cudaStream_t adapt_stream = nullptr;
    cudaEvent_t adapt_ev = nullptr;
    bool adapt_live = false;                             ///< swaps of this request are in flight on it
    int32_t* mrope = nullptr;                            ///< --vision: the image-position table on its device
};

// ---- issue #31: what the watchdog prints before it stops a stalled engine
struct MemSample {
    unsigned long long faults = 0, rss_mib = 0, avail_mib = 0, commit_mib = 0;   // faults: hard (Linux) / all (Windows)
};
MemSample mem_sample() {
    MemSample m;
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) {
        m.faults = pmc.PageFaultCount;
        m.rss_mib = pmc.WorkingSetSize >> 20;
        m.commit_mib = pmc.PagefileUsage >> 20;
    }
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) m.avail_mib = ms.ullAvailPhys >> 20;
#else
    if (std::FILE* f = std::fopen("/proc/self/stat", "r")) {
        char buf[4096];
        const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
        buf[n] = 0;
        std::fclose(f);
        const char* s = std::strrchr(buf, ')');   // fields after the command name: 3 state ... 12 majflt
        for (int field = 2; s && field < 12; ++field) s = std::strchr(s + 1, ' ');
        if (s) m.faults = std::strtoull(s + 1, nullptr, 10);
    }
    auto kb = [](const char* path, const char* key) -> unsigned long long {
        unsigned long long v = 0;
        if (std::FILE* f = std::fopen(path, "r")) {
            char line[256];
            const size_t kl = std::strlen(key);
            while (std::fgets(line, sizeof line, f))
                if (std::strncmp(line, key, kl) == 0) { v = std::strtoull(line + kl, nullptr, 10); break; }
            std::fclose(f);
        }
        return v;
    };
    m.rss_mib = kb("/proc/self/status", "VmRSS:") >> 10;
    m.commit_mib = kb("/proc/self/status", "VmSwap:") >> 10;
    m.avail_mib = kb("/proc/meminfo", "MemAvailable:") >> 10;
#endif
    return m;
}

void stall_report(std::FILE* f, uint64_t layers_during) {
    strata::core::Progress& p = strata::core::progress();
    std::fprintf(f, "mntq serve: stall report (engine %s): stage \"%s %lld\" for %lld s; %llu layers served since the "
                    "last finished step (0 = stopped, more = slow)\n", STRATA_VERSION, p.where.load(),
                 (long long) p.detail.load(), (long long) ((strata::core::progress_now_ms() - p.since_ms.load()) / 1000),
                 (unsigned long long) layers_during);
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            std::fprintf(f, "  2 s later:\n");
        }
        if (auto fn = strata::core::diag_pool_fn().load()) fn(f);
        if (auto fn = strata::core::diag_verify_fn().load()) fn(f);
        const MemSample m = mem_sample();
        std::fprintf(f, "  memory: %llu MiB resident, %llu MiB %s, %llu MiB RAM available; %llu %s\n", m.rss_mib,
                     m.commit_mib,
#if defined(_WIN32)
                     "committed", m.avail_mib, m.faults, "page faults so far"
#else
                     "in swap", m.avail_mib, m.faults, "major page faults so far"
#endif
        );
        std::fflush(f);
    }
#if defined(_WIN32)
    // every thread's stack, to read against this build's PDB: a few MB beside the engine's working directory
    if (HMODULE dbg = LoadLibraryA("dbghelp.dll")) {
        using Fn = BOOL(WINAPI*)(HANDLE, DWORD, HANDLE, int, void*, void*, void*);
        if (auto write = (Fn) GetProcAddress(dbg, "MiniDumpWriteDump")) {
            char path[64];
            std::snprintf(path, sizeof path, "mntq-stall-%lu.dmp", (unsigned long) GetCurrentProcessId());
            HANDLE h = CreateFileA(path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h != INVALID_HANDLE_VALUE) {
                const int kThreadInfo = 0x1000;   // MiniDumpWithThreadInfo; MiniDumpNormal = 0
                const BOOL ok = write(GetCurrentProcess(), GetCurrentProcessId(), h, kThreadInfo, nullptr, nullptr, nullptr);
                CloseHandle(h);
                char full[MAX_PATH];
                if (!GetFullPathNameA(path, MAX_PATH, full, nullptr)) std::snprintf(full, sizeof full, "%s", path);
                std::fprintf(f, "  %s the thread stacks to %s (attach it to the issue)\n", ok ? "wrote" : "could not write",
                             full);
            }
        }
    }
#endif
}

// issue #29: a request whose heartbeat (tokens, prompt chunks or layers, verify windows) stops for STRATA_WATCHDOG_S
// seconds (default_s when unset; 0 = off) is stuck on a flag nobody will raise - end the engine with where it was, so
// the server starts it again instead of the GPU spinning forever.  Issue #31: before it does, it reports what every
// part was doing (stall_report), so one occurrence says where the wait is.  Issue #40: the GLM serve has it too.
void start_serve_watchdog(int default_s) {
    const char* ws = std::getenv("STRATA_WATCHDOG_S");
    const int limit = ws ? std::atoi(ws) : default_s;
    if (limit <= 0) return;
    std::thread([limit] {
        strata::core::Progress& p = strata::core::progress();
        uint64_t last = p.beats.load(), ticks_at = p.ticks.load();
        auto since = std::chrono::steady_clock::now();
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            const auto now = std::chrono::steady_clock::now();
            const uint64_t b = p.beats.load();
            if (!p.busy.load() || b != last) { last = b; ticks_at = p.ticks.load(); since = now; continue; }
            if (now - since < std::chrono::seconds(limit)) continue;
            std::fprintf(stderr, "mntq serve: no progress for %d s during a request (%s %lld) - stopping "
                                 "the engine so the server starts it again (issue #29)\n",
                         limit, p.where.load(), (long long) p.detail.load());
            stall_report(stderr, p.ticks.load() - ticks_at);
            std::fflush(stderr);
            // not abort(): Windows Error Reporting can hold the process open, and a core dump of tens of GB of
            // pinned expert tiers takes minutes - the stall report above already says where it stopped
            std::_Exit(3);
        }
    }).detach();
}

/// STRATA_TRACE=1: the VRAM left at a step of the startup (finds what fills the card after the cache is sized)
void mem_mark(const char* where) {
    static const bool on = std::getenv("STRATA_TRACE") != nullptr;
    if (!on) return;
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    std::fprintf(stderr, "mntq trace: %lld MiB free after %s\n", (long long) (free_b >> 20), where);
}

int argmax(const std::vector<float>& v) {
    int best = 0;
    for (size_t i = 1; i < v.size(); ++i)
        if (v[i] > v[best]) best = (int) i;
    return best;
}

// ---- --serve's conversation cache.  A chat or an agent sends the whole conversation again with every request, and
// reading it again is what made a long session wait minutes for every turn.  What a sequence leaves behind splits in
// two, and only one half needs copying:
//   * POSITIONAL state - the KV cache of the 12 QSA layers and their pooled indexer keys, the draft layer's KV.  A
//     cell is written once for its position and read only by later positions (the block scores take `dead` for the
//     block being filled, never its pooled row), so rewinding to a position just means writing from there again.
//   * RUNNING state - the 36 GDN recurrences and conv histories, each QSA layer's indexer tail (the unfinished
//     block's raw keys) and the PLE's normalized history.  Each describes "everything so far" and cannot be
//     rewound, so a checkpoint is a copy of exactly these: ~118 MB, the same set the verifier snapshots to roll
//     back rejected drafts.
// A checkpoint is only valid while the positional cells below it still hold ITS tokens, so the serve loop keeps
// just the checkpoints that are prefixes of the tokens the session holds now.
struct ImgKey {
    int64_t start = 0;      ///< the image's first <|image_pad|> position
    uint64_t hash = 0;      ///< its embeddings and grid: the pad tokens alone are the same for every picture
    bool operator==(const ImgKey& o) const { return start == o.start && hash == o.hash; }
};

struct ConvCheckpoint {
    std::vector<int32_t> ids;     ///< the tokens this state has consumed
    std::vector<ImgKey> imgs;     ///< the images among them
    std::vector<uint8_t> gdn, ple, tails;
    uint64_t used = 0;            ///< last-use stamp for the retention policy (conv_cache.hpp)
    uint64_t hits = 0;            ///< restores served: eviction prefers never-restored checkpoints (LFU tiebreak)
    uint64_t hash = 0;            ///< token_hash(ids): the identity the serve layer's keep= protects
    std::vector<ConvCheckpoint> stage_parts;   ///< a layer split's later stages: their sessions' running state
};

uint64_t fnv1a(const void* data, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* p = (const uint8_t*) data;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

struct ConvStateSizes {
    size_t gdn = 0, ple = 0, tail = 0;
};

ConvStateSizes conv_state_sizes(const strata::core::ModelGeometry& g) {
    ConvStateSizes z;
    z.gdn = (size_t) g.n_gdn_layers() *
            ((size_t) g.ssm_state_size * (size_t) g.ssm_v_heads * (size_t) g.ssm_state_size +
             (size_t) g.ssm_conv_channels * (size_t) (g.ssm_d_conv - 1)) * sizeof(float);
    z.ple = (size_t) strata::kernels::NG_HIST * (size_t) strata::kernels::NG_HC_DIM * sizeof(float);
    z.tail = (size_t) (strata::kernels::qsa_real_shapes().idx_block - 1) * (size_t) g.idx_key_dim * sizeof(float);
    return z;
}

/// The host RAM the process can still get, for sizing the conversation cache (0 when it cannot be read).
static uint64_t host_available_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (uint64_t) st.ullAvailPhys : 0;
#else
    const long pages = sysconf(_SC_AVPHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    return (pages > 0 && page > 0) ? (uint64_t) pages * (uint64_t) page : 0;
#endif
}

/// Copies the running state out.  The caller has synchronized the device.
bool checkpoint_save(ConvCheckpoint& c, const strata::core::SessionState& ss, const strata::core::ModelGeometry& g) {
    const ConvStateSizes z = conv_state_sizes(g);
    c.gdn.resize(z.gdn);
    c.ple.resize(ss.ple_hist != nullptr ? z.ple : 0);
    c.tails.resize(z.tail * (size_t) g.n_qsa_layers());
    if (cudaMemcpy(c.gdn.data(), ss.gdn_state, z.gdn, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    if (!c.ple.empty() && cudaMemcpy(c.ple.data(), ss.ple_hist, z.ple, cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    for (int64_t i = 0; i < g.n_qsa_layers(); ++i)
        if (cudaMemcpy(c.tails.data() + (size_t) i * z.tail, ss.qsa_states[i].idx_tail, z.tail, cudaMemcpyDeviceToHost) !=
            cudaSuccess)
            return false;
    return true;
}

/// Puts a checkpoint's running state back; the positional cells below it are the caller's to guarantee.
bool checkpoint_restore(const ConvCheckpoint& c, strata::core::SessionState& ss, const strata::core::ModelGeometry& g) {
    const ConvStateSizes z = conv_state_sizes(g);
    if (c.gdn.size() != z.gdn || c.tails.size() != z.tail * (size_t) g.n_qsa_layers()) return false;
    if (cudaMemcpy(ss.gdn_state, c.gdn.data(), z.gdn, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    if (!c.ple.empty() && cudaMemcpy(ss.ple_hist, c.ple.data(), z.ple, cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    for (int64_t i = 0; i < g.n_qsa_layers(); ++i)
        if (cudaMemcpy(ss.qsa_states[i].idx_tail, c.tails.data() + (size_t) i * z.tail, z.tail, cudaMemcpyHostToDevice) !=
            cudaSuccess)
            return false;
    // the PLE's token window is the last two tokens, OLDEST FIRST, -1 where there is none (as session_zero leaves it)
    const size_t L = c.ids.size();
    ss.ple_prev[0] = L >= 2 ? c.ids[L - 2] : -1;
    ss.ple_prev[1] = L >= 1 ? c.ids[L - 1] : -1;
    ss.ple_token = L >= 1 ? c.ids[L - 1] : -1;
    return cudaDeviceSynchronize() == cudaSuccess;
}

// --control-vector-scaled: llama.cpp's `common_control_vector_load` (every file's `direction.<l>` times its scale,
// summed; layer 0 has none) and `llama_adapter_cvec::apply` with the projection-mode patch (project: the unit
// direction and its norm as the scale), into the tables `cvec_upload` takes.  `summary` is what INFO reports.
bool load_control_vectors(const Options& o, const strata::core::ModelGeometry& g, std::string& summary, std::string& err) {
    const int64_t L = g.n_layers, N = g.n_embd;
    std::vector<float> data((size_t) (L * N), 0.0f);
    std::vector<bool> have((size_t) L, false);
    for (const auto& [path, scale] : o.cvec_files) {
        try {
            strata::GgufFile f(path);
            const strata::MetaValue* arch = f.get("general.architecture");
            if (arch == nullptr || arch->s != "controlvector") {
                err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
                return false;
            }
            const strata::MetaValue* hint = f.get("controlvector.model_hint");
            if (hint != nullptr && hint->s != "qwen4exp")
                std::fprintf(stderr, "mntq generate: %s was made for '%s', not qwen4exp\n", path.c_str(), hint->s.c_str());
            int found = 0;
            for (const strata::TensorInfo& t : f.tensors()) {
                if (t.name.rfind("direction.", 0) != 0) continue;
                const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);
                if (l < 1 || l >= L) continue;   // layer 0 has no vector; past the model is ignored, as in llama.cpp
                if (t.type != 0 || t.elements() != (uint64_t) N) {
                    err = path + ": " + t.name + " must be " + std::to_string((long long) N) + " f32";
                    return false;
                }
                const float* src = reinterpret_cast<const float*>(f.tensor_data(t));
                for (int64_t j = 0; j < N; ++j) data[(size_t) (l * N + j)] += scale * src[j];
                have[(size_t) l] = true;
                ++found;
            }
            if (found == 0) { err = path + ": no direction.<layer> tensors"; return false; }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    const int first = o.cvec_first <= 0 ? 1 : o.cvec_first;
    const int last = (o.cvec_last <= 0 || o.cvec_last >= L) ? (int) L - 1 : o.cvec_last;
    const int single = o.cvec_mode == 0 ? o.cvec_single : -1;
    if (single >= 0 && (single >= L || !have[(size_t) single])) {
        err = "--cvec-dir single:" + std::to_string(single) + ": the vector has no direction for that layer";
        return false;
    }
    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    int steered = 0;
    for (int64_t l = first; l <= last; ++l) {
        const int64_t src = single >= 0 ? single : l;
        if (!have[(size_t) src]) continue;
        const float* d = data.data() + (size_t) (src * N);
        if (o.cvec_mode == 0) {
            double nrm = 0.0;
            for (int64_t j = 0; j < N; ++j) nrm += (double) d[j] * d[j];
            nrm = std::sqrt(nrm);
            if (nrm <= 0.0) continue;
            s[(size_t) l] = (float) nrm;
            for (int64_t j = 0; j < N; ++j) dir[(size_t) (l * N + j)] = (float) (d[j] / nrm);
        } else {
            s[(size_t) l] = 1.0f;
            std::copy(d, d + N, dir.begin() + (size_t) (l * N));
        }
        ++steered;
    }
    if (steered == 0) { err = "the control vector has no direction in layers " + std::to_string(first) + ".." + std::to_string(last); return false; }
    if (!strata::kernels::cvec_upload(dir, s, o.cvec_mode, first, last, N, g.hc, err)) return false;
    summary = std::string(o.cvec_mode == 0 ? "project" : "add") + ":" + std::to_string(first) + "-" + std::to_string(last) +
              (single >= 0 ? ":single" + std::to_string(single) : "");
    // the line llama.cpp's patched build prints, so a log shows the same thing
    std::fprintf(stderr, "mntq generate: control vector mode = %s, dir = %s, layers %d..%d (%d steered)\n",
                 o.cvec_mode == 0 ? "project" : "add", single >= 0 ? "single" : "per-layer", first, last, steered);
    return true;
}

// The effective host->device bandwidth of the PCIe link: copies from pinned host memory, as the expert arena's
// reads are.  The native default share (0.55) was measured on x16 links (~26-28 GB/s); a x8 card in a x8 slot
// carries about half of that.  Returns < 0 when the probe cannot run (then the caller keeps the default).
double probe_pcie_h2d_gbps() {
    constexpr size_t kBytes = 256ull << 20;
    constexpr int kIters = 4;
    void* h = nullptr;
    void* d = nullptr;
    cudaEvent_t ev0, ev1;
    if (cudaMallocHost(&h, kBytes) != cudaSuccess) return -1.0;
    if (cudaMalloc(&d, kBytes) != cudaSuccess || cudaEventCreate(&ev0) != cudaSuccess ||
        cudaEventCreate(&ev1) != cudaSuccess) {
        if (d != nullptr) cudaFree(d);
        cudaFreeHost(h);
        return -1.0;
    }
    std::memset(h, 0, kBytes);   // fault the pages in before timing
    cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice);   // warmup: context up, copy engine primed
    cudaEventRecord(ev0);
    for (int i = 0; i < kIters; ++i) cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice);
    cudaEventRecord(ev1);
    const bool ok = cudaEventSynchronize(ev1) == cudaSuccess;
    float ms = 0.f;
    const bool timed = ok && cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms > 0.01f;
    const double bw = timed ? ((double) kIters * (double) kBytes / (ms * 1e-3)) / 1e9 : -1.0;
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d);
    cudaFreeHost(h);
    return bw;
}

// ================================ the glm5-next pack path (M3.1) ================================
//
// A GLM-5.3-Flash pack (tools/iq_pack.py output) runs the VERIFIED runner - Glm5Model, that same
// path - behind this driver's wire contract:
// `T <id>` per generated token on stdout, `ERR <message>` when a request cannot run, the DONE
// summary at the end, and --serve reading `GEN <max_new> <id,id,...>` lines (QUIT ends).
//
// NOT wired here yet, and refused rather than approximated: prompt-prefix reuse and per-request
// state continuity across GEN lines (each GEN starts a fresh sequence), drafts,
// the batched prompt path (the prompt runs one token at a time), images, control vectors and
// layer splits.  Sampling is the engine's own sampler (strata::kernels::sample_tokens, greedy by
// default), so the top-k/top-p/temperature chain behaves exactly as in the qwen4exp path - the
// penalties too (#273): the request's history (its prompt, then what it wrote) rides in
// SamplerParams::host_history, and every pick counts its last penalty_last_n tokens
// (Glm5Model::pick_tokens; a verify window's row t: those, then the drafts before it).
// The stop set is GLM's own, from the GGUF metadata (the ids llama.cpp marks EOG): 154820
// <|endoftext|> (eos), 154827 <|user|> (eot, the assistant yields the floor) and 154829 <|observation|> (a tool
// call waits for its result); --eos-ids
// overrides it.  Serve stops on them by default; non-serve stops only when asked (--stop-eos or
// --eos-ids), like the qwen path.
// a variable of this process's environment (the GLM model reads its switches from there)
static void set_env(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

// STRATA_ADAPT_LAG (upstream Strata, MIT): a verify window takes the adaptive tier's previous swaps only once
// they are this many windows old, then waits for their copies (which have landed by then) - so the window that
// first computes a swapped-in expert on the GPU depends on the window count, not on copy-completion timing.
// Default 1 = Mantiq's usual nowait poll (apply_pending(false) at every window). Tier-1 measured on the 3070
// is documented in docs/UPSTREAM_PORTS.md (sm_86 default-on upstream; here opt-in until that A/B says more).
static int adapt_lag() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_ADAPT_LAG");
        return e ? std::max(1, std::atoi(e)) : 1;
    }();
    return v;
}

// STRATA_RTX30_EV=1 (Tier-2 port, upstream PR10): the EV selector sizes MTP/DF2 verify windows by
// calibrated expected tokens per ms instead of the static confidence cuts. Opt-in (upstream gates its
// serve use on STRATA_RTX30_Q4 too); DraftPolicy's MTP-vs-lookup choice is unchanged and still applies.
static bool rtx30_ev_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_RTX30_EV");
        return e != nullptr && e[0] == '1' && e[1] == '\0' && strata::core::rtx30_q4_active();
    }();
    return v;
}

// A failure in the request's own work - an allocation, a launch - is thrown (strata/prefill/failure.hpp) and
// caught here: it ends this request with an error, not the process.  The engine lives and the next request runs.
template <typename F>
static bool guarded(F&& f, std::string& err) {
    try {
        return f();
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

// Whether the CUDA context itself is broken (a sticky error): nothing else can run, so the engine has to end -
// the server starts a new one.  Every other failure is the request's.
static bool cuda_context_broken(const std::string& why) {
    static const char* kSticky[] = {"illegal memory access", "device-side assert", "unspecified launch failure",
                                    "device uninitialized", "cuda context is broken"};
    std::string low;
    low.reserve(why.size());
    for (char c : why) low.push_back((char) std::tolower((unsigned char) c));
    for (const char* p : kSticky)
        if (low.find(p) != std::string::npos) return true;
    return false;
}

static int glm_pack_generate(const Options& o) {
#if !defined(_WIN32)
    // serving: the server ends the engine with QUIT (or by closing its input), and the engine then sets the conversation
    // aside (STRATA_GLM_SLOT_KEEP).  A SIGTERM to the whole process group (systemd stopping a service, a supervisor
    // killing the server's group) must not end it mid-write; a server that is already gone must not end it with
    // SIGPIPE when it writes its last lines.
    if (o.serve) {
        std::signal(SIGTERM, SIG_IGN);
        std::signal(SIGINT, SIG_IGN);
        std::signal(SIGPIPE, SIG_IGN);
    }
#else
    // Windows sends a console's Ctrl+C and Ctrl+Break to every process on it, the engine too: it would end at once and
    // lose the conversation it holds.  The server stops on them and ends the engine with QUIT, as above.
    if (o.serve) {
        std::signal(SIGINT, SIG_IGN);
        std::signal(SIGBREAK, SIG_IGN);
    }
#endif
    strata::core::Glm5Model model;
    std::string err;
    // the prompt chunk, set in the config's args like Strata's: --prefill auto | N (a chunk of N tokens) | 0
    // (the engine reads it as STRATA_GLM_PREFILL; without either, auto)
    if (!o.prefill_arg.empty()) set_env("STRATA_GLM_PREFILL", o.prefill_arg.c_str());
    // the DFlash2 drafter (--dflash, else STRATA_GLM_DFLASH): loaded with the model, on the device of its head
    if (!o.dflash.empty()) set_env("STRATA_GLM_DFLASH", o.dflash.c_str());
    // --spec-follow / --spec-follow-save (else STRATA_GLM_SPEC_FOLLOW / _SAVE): read below, once the vocabulary is known
    if (!o.spec_follow.empty()) set_env("STRATA_GLM_SPEC_FOLLOW", o.spec_follow.c_str());
    if (!o.spec_follow_save.empty()) set_env("STRATA_GLM_SPEC_FOLLOW_SAVE", o.spec_follow_save.c_str());
    // the expert profile (Strata's profile.bin: setup passes data/expert-profile-glm.bin) and the routing trace
    // (--dump-routing: tools/make_profile.py's input), before the load reads the one and the first prompt the other.
    // The learned profile is the seed on the next start, so --expert-profile-save alone is enough (the CPU engine
    // reads {expert_profile_save, expert_profile}): the first run starts from the pack's order and writes this
    // machine's own after a request, and each start after that reads it back.
    const std::string& seed = o.expert_profile.empty() ? o.expert_profile_save : o.expert_profile;
    if (!seed.empty()) model.set_expert_profile(seed);
    if (!o.dump_routing.empty() && !strata::core::Glm5Model::set_routing_dump(o.dump_routing, err)) {
        std::fprintf(stderr, "mntq generate: --dump-routing: %s\n", err.c_str());
        return 1;
    }
    // the layer split across the visible GPUs: STRATA_GLM_SPLIT, else --layer-split (auto | K1,K2,..)
    if (!model.load_pack_env(o.glm_pack, o.max_context, err, o.layer_split)) {
        std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
        return 1;
    }
    const int64_t n_vocab = model.geometry().n_vocab;
    // the driver samples on the device (sample_token), so the fast path never downloads the logits
    model.set_host_logits(false);
    if (model.fast()) {
        // INFO facts for the server's Monitor tab (strata app): the expert tiers this engine runs with
        const auto st = model.fast_stats();
        // (+ the CPU lane setup's calibration reads: its threads and its PCIe share, as the engine started, and the most
        // threads a request's cpu_threads gets - its pool's size)
        std::printf("INFO context=%lld kv=%s kv_resident=%lld expert_slots=%lld expert_cache_mib=%lld engine_kind=glm-fast "
                    "experts=%d vram_slots=%lld vram_gb=%.1f ram_slots=%lld ram_gb=%.1f mtp=%d dflash=%d vision_lend=%zu "
                    "cpu_threads=%d cpu_threads_max=%d pcie_share=%.2f logit_bias=1\n",
                    (long long) o.max_context, model.kv_int8() ? "int8" : "fp16", (long long) model.kv_resident(),
                    (long long) st.pool_slots,
                    (long long) (st.pool_gb * 1024.0), model.geometry().n_expert * (model.geometry().n_layers - model.geometry().dense_lead),
                    (long long) st.pool_slots, st.pool_gb, (long long) st.ram_slots, st.ram_gb, model.has_mtp() ? 1 : 0,
                    model.dflash_ready() ? 1 : 0, model.vision_lend_bytes(), model.cpu_lane_threads(),
                    model.cpu_lane_threads_max(), model.pcie_share());
        // the Monitor's map of each GPU: what each part holds on its card, in bytes (Glm5Model::VramReport) - the
        // server finds the card NVML numbers by its PCI address and adds what NVML sees besides
        for (const auto& r : model.vram_report())
            std::printf("VRAM dev=%d pci=%s total=%llu free=%llu weights=%llu kv=%llu kv_ram=%llu act=%llu drafter=%llu "
                        "window=%llu pool=%llu tail=%llu borrow=%llu vision=%llu slots=%lld ctx=%lld layers=%d-%d\n",
                        r.dev, r.pci.empty() ? "-" : r.pci.c_str(), (unsigned long long) r.total,
                        (unsigned long long) r.free, (unsigned long long) r.weights, (unsigned long long) r.kv,
                        (unsigned long long) r.kv_ram, (unsigned long long) r.act, (unsigned long long) r.drafter,
                        (unsigned long long) r.window, (unsigned long long) r.pool, (unsigned long long) r.tail,
                        (unsigned long long) r.borrow, (unsigned long long) r.vision, (long long) r.slots,
                        (long long) r.ctx, r.l0, r.l1);
        // (Windows on an APU: the commit - the page file - kept experts off the GPU; the server's log, Monitor and
        // /v1/status say so, as for DeepSeek's engine)
        if (const auto cc = model.commit_capped(); cc.first > 0) {
            std::printf("NOTE experts: %.0f GB stay off the GPU - Windows' page file is too small to hold them there; "
                        "a page file of %zu GB keeps them on the GPU (System > About > Advanced system settings > "
                        "Performance > Advanced > Virtual memory), then restart Mantiq\n", (double) cc.first / 1e9, cc.second);
            std::printf("INFO gpu_commit_capped_gb=%.0f pagefile_hint_gb=%zu\n", std::ceil((double) cc.first / 1e9),
                        cc.second);
        }
    }

    strata::kernels::SamplerParams sp;
    sp.greedy = o.greedy;
    sp.top_k = o.top_k;
    sp.top_p = o.top_p;
    sp.temperature = o.temperature;
    sp.seed = o.seed;

    const std::vector<int64_t> glm_eos = {154820, 154827, 154829};
    const std::vector<int64_t>& eos = o.eos_given ? o.eos_ids : glm_eos;
    // STRATA_GLM_KL_DUMP=<file>,<n> (a test of the K/V cache formats): --tokens-file's tokens teacher-forced - all but
    // the last n through the prompt path, those n one at a time through the decode - and the logits after each of the
    // n into file (n x n_vocab F32: row i predicts token size - n + i + 1)
    if (const char* kd = std::getenv("STRATA_GLM_KL_DUMP")) {
        const std::string spec(kd);
        const size_t c = spec.rfind(',');
        const std::string path = spec.substr(0, c);
        const int64_t n = c == std::string::npos ? 64 : std::atoll(spec.c_str() + c + 1);
        const auto& t = o.tokens;
        if (n <= 0 || (int64_t) t.size() <= n) {
            std::fprintf(stderr, "mntq generate: STRATA_GLM_KL_DUMP needs more than %lld tokens\n", (long long) n);
            return 2;
        }
        model.set_host_logits(true);
        std::string err;
        std::vector<float> lg;
        const std::vector<int32_t> head(t.begin(), t.end() - n);
        const bool pok = model.fast() && model.prefill(head, err, (int32_t) t[t.size() - (size_t) n]);
        if (!pok && (!err.empty() || !model.forward(head, lg, err))) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (f == nullptr) {
            std::fprintf(stderr, "mntq generate: cannot write %s\n", path.c_str());
            return 1;
        }
        for (size_t i = t.size() - (size_t) n; i < t.size(); ++i) {
            if (!model.forward({(int32_t) t[i]}, lg, err) || (int64_t) lg.size() < n_vocab) {
                std::fprintf(stderr, "mntq generate: %s\n", err.empty() ? "no logits" : err.c_str());
                std::fclose(f);
                return 1;
            }
            std::fwrite(lg.data(), sizeof(float), (size_t) n_vocab, f);
        }
        std::fclose(f);
        std::fprintf(stderr, "mntq generate: %lld positions' logits in %s\n", (long long) n, path.c_str());
        return 0;
    }

    const bool stop_on_eos = o.eos_given || o.stop_eos || o.serve;

    // ---- stdin on its own thread (the qwen serve's pattern): a STOP line must reach a request that is
    // still running.  read(2), not std::cin - glibc's exit() flushes stdio and waits on stdin's lock,
    // which getline holds while it waits for input.
    std::atomic<bool> stop_req{false}, quit_req{false};
    // WRAP (the server is stopping): a request still thinking closes its reasoning at the next token and answers
    std::atomic<bool> wrap_req{false};
    // PAUSE (the server's fair slices): STOP, and the conversation's state is kept with what the request wrote (the
    // snapshot moves to the last token fed), so the request that continues it reads only its last token
    std::atomic<bool> pause_req{false}, pause_keep{false};
    // several conversations at once (STRATA_GLM_SEQS): STOP <rid> / PAUSE <rid> [keep] for one request; the request
    // whose prompt is being read stops at the next chunk
    std::mutex ctl_mu;
    std::map<int, int> ctl;   // rid -> 1 STOP, 2 PAUSE, 3 PAUSE keep
    std::atomic<int> admitting_rid{-1};
    // STRATA_GLM_PREFILL_INTERLEAVE (strata/core/prefill_pieces.hpp): the other requests decode between the pieces of
    // a prompt being read, so a STOP / PAUSE for the request being admitted stops its read alone (admit_stop) - not
    // stop_req, which every decoding request reads as its own.  Off: stop_req as before (nothing decodes meanwhile)
    static const strata::core::PrefillInterleave interleave =
        strata::core::prefill_interleave_parse(std::getenv("STRATA_GLM_PREFILL_INTERLEAVE"));
    // STRATA_GLM_PREFILL_GAPS (strata/core/prefill_gaps.hpp): the other requests decode at the chunk boundaries of a
    // prompt being read (one call, its chunks pipelined as without) - like interleave, a STOP for the request being
    // read stops its read alone.  Over interleave when both are set.
    static const strata::core::PrefillGaps read_gaps =
        strata::core::prefill_gaps_parse(std::getenv("STRATA_GLM_PREFILL_GAPS"));
    std::atomic<bool> admit_stop{false};
    const auto read_stopped = [&] { return stop_req.load() || admit_stop.load(); };
    std::mutex in_mu;
    std::condition_variable in_cv;
    std::deque<std::string> in_lines;
    bool in_eof = false;
    if (o.serve) {
        std::thread([&] {
            std::string l, buf;
            char chunk[4096];
            auto getline_fd = [&](std::string& out) -> bool {
                for (;;) {
                    const size_t nlpos = buf.find('\n');
                    if (nlpos != std::string::npos) {
                        out.assign(buf, 0, nlpos);
                        buf.erase(0, nlpos + 1);
                        return true;
                    }
#if defined(_WIN32)
                    const int n = _read(0, chunk, (unsigned) sizeof chunk);
#else
                    const ssize_t n = ::read(0, chunk, sizeof chunk);
                    if (n < 0 && errno == EINTR) continue;
#endif
                    if (n <= 0) {
                        if (buf.empty()) return false;
                        out.swap(buf);
                        buf.clear();
                        return true;
                    }
                    buf.append(chunk, (size_t) n);
                }
            };
            while (getline_fd(l)) {
                strata::platform::idle_poke();   // (the service threads asleep after a long quiet wake for this line)
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (l == "STOP") { stop_req.store(true); continue; }
                if (l.rfind("STOP ", 0) == 0 || (l.rfind("PAUSE ", 0) == 0 && l != "PAUSE keep")) {
                    std::istringstream ls(l);
                    std::string c0, kw;
                    int rid = -1;
                    ls >> c0 >> rid;
                    // (no request id there: nothing to stop - a negative one would match admitting_rid's idle -1 and
                    // set the global stop, which every running request reads as its own)
                    if (ls.fail() || rid < 0) continue;
                    ls >> kw;
                    {
                        std::lock_guard<std::mutex> lk(ctl_mu);
                        ctl[rid] = c0 == "STOP" ? 1 : kw == "keep" ? 3 : 2;
                    }
                    if (rid == admitting_rid.load()) {
                        admit_stop.store(true);
                    }
                    continue;
                }
                if (l == "PAUSE" || l == "PAUSE keep") {   // keep: the prompt's state is set aside first
                    pause_keep.store(l == "PAUSE keep");
                    pause_req.store(true);
                    stop_req.store(true);
                    continue;
                }
                if (l == "WRAP") { wrap_req.store(true); continue; }
                if (l == "QUIT") {                       // cancel an in-flight request AND queue the line:
                    quit_req.store(true);
                    stop_req.store(true);                // (the decode checks stop_req; reset by the next GEN)
                }
                std::lock_guard<std::mutex> lk(in_mu);   // a GEN written before QUIT must still run (pipes)
                in_lines.push_back(l);
                in_cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(in_mu);
            in_eof = true;
            in_cv.notify_one();
        }).detach();
    }
    const auto next_line = [&](std::string& out) -> bool {
        model.lane_drift_check();
        model.lane_retime();
        std::unique_lock<std::mutex> lk(in_mu);
        in_cv.wait(lk, [&] { return !in_lines.empty() || in_eof || quit_req.load(); });
        if (in_lines.empty()) return false;   // EOF or QUIT with nothing queued behind it
        out = std::move(in_lines.front());
        in_lines.pop_front();
        return true;
    };

    std::vector<int32_t> snap_tokens;   // the prompt prefix the model's saved state belongs to (conversation reuse)
    // images (GENI): this request's <|image|> positions and rows, and a hash of the rows the saved state read - the
    // same tokens with another picture must not reuse it
    std::vector<int64_t> cur_img_pos;
    std::vector<float> cur_img_rows;
    // the thinking budget (GEN keys think_budget=<n> think_end=<id>, the server's run config): a reasoning block still
    // open after n tokens is closed - the next token is </think> instead of the sampled one - and the answer follows
    // in the same decode
    int64_t req_think_budget = 0;
    int32_t req_think_end = -1;
    // the request's logit_bias (GEN key logit_bias=<id>:<bias>,...): added to its logits before every sample
    std::vector<std::pair<int32_t, float>> req_bias;
    uint64_t snap_img_hash = 1469598103934665603ull;
    const auto img_hash = [&](size_t len) {
        uint64_t h = 1469598103934665603ull;   // FNV-1a over the positions and rows inside [0, len)
        const size_t E = (size_t) model.geometry().n_embd;
        for (size_t k = 0; k < cur_img_pos.size() && (size_t) cur_img_pos[k] < len; ++k) {
            const unsigned char* b = (const unsigned char*) (cur_img_rows.data() + k * E);
            for (size_t j = 0; j < E * sizeof(float); ++j) h = (h ^ b[j]) * 1099511628211ull;
            h = (h ^ (uint64_t) cur_img_pos[k]) * 1099511628211ull;
        }
        return h;
    };
    // CONVERSATION SLOTS (the fast path): a request that does not continue the conversation in the model first sets
    // that conversation aside in a file (Glm5Model::slot_save: its snapshot and DSA caches), then takes back the slot
    // it does continue (slot_load) - chats, and an agent's side requests, that interleave no longer re-read each
    // other's prompts.  STRATA_GLM_SLOTS=<n> files (default 4, 0 off), for conversations of STRATA_GLM_SLOT_MIN tokens
    // or more (1024), in STRATA_GLM_SLOT_DIR (default <pack>/slots, emptied at start), at most STRATA_GLM_SLOT_GB on
    // disk (16) and never below 8 GB free.  A conversation with pictures is set aside too: its slot keeps img_hash() of
    // them and is taken back only by a prompt with the same pictures at the same places.  Or the slots
    // live in RAM and nothing reaches the disk: STRATA_GLM_SLOT_RAM_GB (0, off) caps their bytes there - the states
    // are host buffers that die with the run, so SLOT_DIR, SLOT_GB (1) and the disk-space guard do not apply.
    // (static: the multi path's Ctx, a local struct, uses it as a default member value - MSVC accepts that of a static
    // only, and a local constant left Ctx without a default constructor: "std::construct_at: no matching function")
    static constexpr uint64_t kNoImages = 1469598103934665603ull;   // img_hash() of a prefix without pictures
    struct Slot {
        std::vector<int32_t> tokens;
        std::string path;                       // empty when the slot is a RAM buffer (slot_ram)
        uint64_t bytes = 0, used = 0;
        std::shared_ptr<std::vector<uint8_t>> data;   // the RAM slot's bytes (null: a file slot)
        // a paused request's prompt (PAUSE keep): the next turn of that chat continues it, not the written answer
        // (its history drops the reasoning), so its own continuations do not supersede it until it is taken back
        bool anchor = false;
        // the end of a system prompt (slot_prefix): other chats start with it, so its conversation's later states
        // never supersede it - it goes only as the least recently used (#179)
        bool prefix = false;
        uint64_t img = kNoImages;               // img_hash() of the pictures in `tokens`
        uint64_t hash = 0;                      // token_hash(tokens): the identity the serve layer's keep= spares
    };
    std::vector<Slot> slots;
    std::vector<uint64_t> req_keep;   // keep=<hash>,... of the current request: paused sessions' seams, skipped by eviction
    int64_t req_minreuse = 0;         // minreuse=N: checkpoint mounts shorter than N tokens are not restored (the snapshot is exempt)
    uint64_t slot_clock = 0, slot_seq = 0;
    bool snap_in_slot = false;   // the model's snapshot is one of the slots, unchanged since
    const auto env_num = [](const char* k, double d) { const char* v = getenv(k); return v ? std::atof(v) : d; };
    int slot_max = model.fast() && getenv("STRATA_GLM_NO_REUSE") == nullptr ? (int) env_num("STRATA_GLM_SLOTS", 4) : 0;
    const size_t slot_min = (size_t) std::max(1.0, env_num("STRATA_GLM_SLOT_MIN", 1024));
    const uint64_t slot_budget = (uint64_t) (env_num("STRATA_GLM_SLOT_GB", 16) * 1073741824.0);
    // slots in RAM: the conversation's state is parked in a host buffer instead of a file.  The cap moves to RAM too
    // (slot_cap below); the states die with the run, so SLOT_KEEP, SLOT_DAYS, SLOT_DIR and the 8 GB-free disk guard
    // are theirs no longer.  Nothing on the disk is touched: in RAM mode the slots folder is neither used nor wiped.
    const bool slot_ram = env_num("STRATA_GLM_SLOT_RAM_GB", 0) > 0;
    const uint64_t slot_cap =
        slot_ram ? (uint64_t) (env_num("STRATA_GLM_SLOT_RAM_GB", 16) * 1073741824.0) : slot_budget;
    // STRATA_GLM_SLOT_KEEP=1: the slots outlive the engine - the folder is not emptied at start (its files are indexed
    // and kept when they belong to this model), the conversation in the model is set aside when the engine ends
    // (QUIT or end of input), and a file not used for STRATA_GLM_SLOT_DAYS days (7) is removed.  Every slot then has a
    // .meta beside it: this model's identity, the conversation's tokens and the slot's size; a slot whose .meta is
    // missing, foreign or does not match its file is deleted.  Both files are written under a temporary name first.
    const bool slot_keep = getenv("STRATA_GLM_SLOT_KEEP") != nullptr && std::atoi(getenv("STRATA_GLM_SLOT_KEEP")) != 0;
    const double slot_days = env_num("STRATA_GLM_SLOT_DAYS", 7);
    namespace fs = std::filesystem;
    std::filesystem::path slot_dir;
    // what a kept slot must match: the session format, the engine version, the pack and the model's shards (names and
    // sizes) and whether the draft block is loaded.  The split itself is checked by slot_load (each part's layers).
    const std::string slot_identity = [&] {
        std::ostringstream id;
        id << "mntq-session-2 engine=" << STRATA_VERSION << " mtp=" << (model.has_mtp() ? 1 : 0);
        std::error_code ec;
        for (const char* f : {"index.txt", "dense.bin", "native_experts.txt"})
            id << " " << f << ":" << (unsigned long long) fs::file_size(fs::path(o.glm_pack) / f, ec);
        std::vector<std::string> shards;
        for (const auto& de : fs::directory_iterator(fs::path(o.glm_pack).parent_path(), ec))
            if (de.path().extension() == ".gguf")
                shards.push_back(de.path().filename().string() + ":" + std::to_string(de.file_size(ec)));
        std::sort(shards.begin(), shards.end());
        for (const auto& s : shards) id << " " << s;
        return id.str();
    }();
    constexpr uint64_t kMetaMagic = 0x3153534559414d47ull;   // "GMAYESS1"
    const auto meta_of = [](const std::string& bin) { return bin.substr(0, bin.size() - 4) + ".meta"; };
    const auto meta_write = [&](const std::string& path, const std::vector<int32_t>& toks, uint64_t bytes,
                                 uint64_t img) -> bool {
        const std::string tmp = path + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            const uint64_t il = slot_identity.size(), nt = toks.size();
            f.write((const char*) &kMetaMagic, 8);
            f.write((const char*) &il, 8);
            f.write(slot_identity.data(), (std::streamsize) il);
            f.write((const char*) &bytes, 8);
            f.write((const char*) &nt, 8);
            f.write((const char*) toks.data(), (std::streamsize) (nt * sizeof(int32_t)));
            f.write((const char*) &img, 8);
            f.write((const char*) &kMetaMagic, 8);
            f.flush();
            if (!f) return false;
        }
        std::error_code ec;
        fs::rename(tmp, path, ec);
        return !ec;
    };
    // a .meta of this model -> its tokens, the slot's size and its pictures' hash (false: foreign, damaged or not
    // this model's)
    const auto meta_read = [&](const std::string& path, std::vector<int32_t>& toks, uint64_t& bytes,
                               uint64_t& img) -> bool {
        std::ifstream f(path, std::ios::binary);
        uint64_t m0 = 0, il = 0, nt = 0, m1 = 0;
        if (!f.read((char*) &m0, 8) || m0 != kMetaMagic || !f.read((char*) &il, 8) || il != slot_identity.size())
            return false;
        std::string id(il, '\0');
        if (!f.read(id.data(), (std::streamsize) il) || id != slot_identity) return false;
        if (!f.read((char*) &bytes, 8) || !f.read((char*) &nt, 8) || nt == 0 || nt > (uint64_t) o.max_context) return false;
        toks.resize(nt);
        return (bool) f.read((char*) toks.data(), (std::streamsize) (nt * sizeof(int32_t))) && f.read((char*) &img, 8) &&
               f.read((char*) &m1, 8) && m1 == kMetaMagic;
    };
    const auto slot_age_days = [](const std::string& p) {
        std::error_code ec;
        const auto t = fs::last_write_time(p, ec);
        if (ec) return 1e9;
        return std::chrono::duration<double>(fs::file_time_type::clock::now() - t).count() / 86400.0;
    };
    // NOTE lines on stdout: the server shows them in its own log (what happens to the conversations)
    const auto note = [&](const std::string& m) {
        std::fprintf(stderr, "glm slots: %s\n", m.c_str());
        if (o.serve) std::printf("NOTE sessions: %s\n", m.c_str());
    };
    const auto gb = [](uint64_t b) {
        char s[32];
        std::snprintf(s, sizeof s, "%.2f GB", (double) b / 1e9);
        return std::string(s);
    };
    if (slot_max > 0 && slot_ram)
        note("slots parked in RAM (" + gb(slot_cap) + " max) - nothing is written to disk, the states die with the run");
    if (slot_max > 0 && !slot_ram) {
        slot_dir = getenv("STRATA_GLM_SLOT_DIR") ? std::filesystem::path(getenv("STRATA_GLM_SLOT_DIR"))
                                                 : std::filesystem::path(o.glm_pack) / "slots";
        std::error_code ec;
        std::filesystem::create_directories(slot_dir, ec);
        struct Found { std::string bin; std::vector<int32_t> toks; uint64_t bytes; fs::file_time_type t; uint64_t img; };
        std::vector<Found> found;
        size_t refused = 0;
        for (const auto& de : std::filesystem::directory_iterator(slot_dir, ec)) {   // a previous run's slots
            const std::string fn = de.path().filename().string(), p = de.path().string();
            if (fn.rfind("slot-", 0) != 0) continue;
            const bool is_bin = fn.size() > 9 && fn.compare(fn.size() - 4, 4, ".bin") == 0;
            const bool is_meta = fn.size() > 10 && fn.compare(fn.size() - 5, 5, ".meta") == 0;
            if (!slot_keep || (!is_bin && !is_meta)) {   // not kept, or a .tmp an interrupted write left
                std::filesystem::remove(de.path(), ec);
                continue;
            }
            if (!is_meta) continue;                      // a .bin is judged by its .meta
            const std::string bin = p.substr(0, p.size() - 5) + ".bin";
            Found fd{bin, {}, 0, fs::last_write_time(de.path(), ec), kNoImages};
            const uint64_t have = fs::exists(bin, ec) ? (uint64_t) fs::file_size(bin, ec) : 0;
            if (meta_read(p, fd.toks, fd.bytes, fd.img) && have == fd.bytes && fd.bytes > 0 && slot_age_days(p) <= slot_days) {
                found.push_back(std::move(fd));
            } else {
                ++refused;
                std::filesystem::remove(p, ec);
                std::filesystem::remove(bin, ec);
            }
        }
        if (slot_keep)                                   // a .bin without its .meta was never completed
            for (const auto& de : std::filesystem::directory_iterator(slot_dir, ec)) {
                const std::string p = de.path().string(), fn = de.path().filename().string();
                if (fn.rfind("slot-", 0) == 0 && fn.size() > 9 && fn.compare(fn.size() - 4, 4, ".bin") == 0 &&
                    !fs::exists(meta_of(p), ec))
                    std::filesystem::remove(de.path(), ec);
            }
        std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.t < b.t; });
        uint64_t total = 0;
        for (auto& fd : found) {
            total += fd.bytes;
            slots.push_back({std::move(fd.toks), fd.bin, fd.bytes, ++slot_clock});
            // a system prompt's state (slot_prefix) goes only as the least recently used, after a restart too: the
            // .meta has no flag for it, its tokens tell (no user turn)
            slots.back().prefix = strata::core::is_system_prefix(slots.back().tokens, 154827);
            slots.back().img = fd.img;
            slots.back().hash = strata::program::conv_cache::token_hash(slots.back().tokens);
        }
        if (slot_keep) {
            std::ostringstream m;
            m << "folder " << slot_dir.string() << ": " << slots.size() << " conversation(s) kept from earlier runs ("
              << gb(total) << ")";
            if (refused) m << ", " << refused << " not this model's or incomplete - removed";
            note(m.str());
        }
        if (!std::filesystem::is_directory(slot_dir, ec)) {
            std::fprintf(stderr, "glm slots: %s is not writable - conversations are not set aside\n",
                         slot_dir.string().c_str());
            slot_max = 0;
        }
    }
    const auto slot_drop = [&](size_t i) {
        if (slots[i].data)                       // a RAM slot: its buffer simply dies
            slots[i].data.reset();
        else {
            std::error_code ec;
            std::filesystem::remove(slots[i].path, ec);
            std::filesystem::remove(meta_of(slots[i].path), ec);
        }
        slots.erase(slots.begin() + (long) i);
    };
    const auto slot_lru = [&](size_t keep) {   // the least recently used slot other than `keep`
        const auto spared = [&](const Slot& s) {   // a paused session's seam (the serve layer's keep=)
            if (!s.hash) return false;
            for (const uint64_t h : req_keep)
                if (s.hash == h) return true;
            return false;
        };
        size_t lru = SIZE_MAX;
        for (size_t i = 0; i < slots.size(); ++i)
            if (i != keep && !spared(slots[i]) && (lru == SIZE_MAX || slots[i].used < slots[lru].used)) lru = i;
        if (lru != SIZE_MAX) return lru;   // every candidate spared: the plain LRU still leaves
        for (size_t i = 0; i < slots.size(); ++i)
            if (i != keep && (lru == SIZE_MAX || slots[i].used < slots[lru].used)) lru = i;
        return lru;
    };
    // the conversation in the model (its snapshot, snap_tokens) into a slot
    const auto slot_put = [&](const char* why) {
        if (slot_max <= 0 || snap_in_slot || snap_tokens.size() < slot_min) return;
        // an earlier state of this conversation is superseded (the same pictures: the same tokens with other
        // pictures are another conversation)
        for (size_t i = slots.size(); i-- > 0;)
            if (!slots[i].anchor && !slots[i].prefix && slots[i].img == snap_img_hash &&
                slots[i].tokens.size() <= snap_tokens.size() &&
                std::equal(slots[i].tokens.begin(), slots[i].tokens.end(), snap_tokens.begin()))
                slot_drop(i);
        while (!slots.empty() && slots.size() >= (size_t) slot_max) slot_drop(slot_lru(SIZE_MAX));
        if (slot_ram) {   // the conversation is parked in a host buffer; nothing touches the disk
            const auto t0 = std::chrono::steady_clock::now();
            std::string e;
            auto buf = std::make_shared<std::vector<uint8_t>>();
            buf->reserve(1 << 20);
            const uint64_t bytes = model.slot_save(*buf, e);
            if (bytes == 0) {
                note("setting the conversation aside in RAM failed (" + (e.empty() ? std::string("it did not copy") : e) +
                     ") - it is not parked and will be read from token 0 when it comes back");
                return;
            }
            slots.push_back({snap_tokens, "", bytes, ++slot_clock});
            slots.back().data = buf;
            slots.back().img = snap_img_hash;
            slots.back().hash = strata::program::conv_cache::token_hash(slots.back().tokens);
            snap_in_slot = true;
            uint64_t total = 0;
            for (const auto& s : slots) total += s.bytes;
            size_t evicted = 0;
            while (slots.size() > 1 && total > slot_cap) {
                const size_t i = slot_lru(slots.size() - 1);
                total -= slots[i].bytes;
                slot_drop(i);
                ++evicted;
            }
            char m[288];
            std::snprintf(m, sizeof m, "saved a %zu-token conversation%s (%s in RAM in %.1f s); %zu kept, %s%s",
                          snap_tokens.size(), why, gb(bytes).c_str(),
                          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), slots.size(),
                          gb(total).c_str(), evicted ? ", least recently used dropped to stay under the RAM cap" : "");
            note(m);
            return;
        }
        std::error_code ec;
        const auto space = std::filesystem::space(slot_dir, ec);
        if (!ec && space.available < (uint64_t) 8 << 30) {
            std::fprintf(stderr, "glm slots: under 8 GB free in %s - the conversation is not set aside\n",
                         slot_dir.string().c_str());
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const auto stamp = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::system_clock::now().time_since_epoch()).count();
        const std::string path = (slot_dir / ("slot-" + std::to_string(stamp) + "-" + std::to_string(++slot_seq) +
                                              ".bin")).string();
        std::string e;
        const uint64_t bytes = model.slot_save(path + ".tmp", e);
        if (bytes == 0 || (std::filesystem::rename(path + ".tmp", path, ec), ec) ||
            !meta_write(meta_of(path), snap_tokens, bytes, snap_img_hash)) {
            std::filesystem::remove(path + ".tmp", ec);
            std::filesystem::remove(path, ec);
            std::fprintf(stderr, "glm slots: setting the conversation aside failed (%s)\n",
                         e.empty() ? "writing its files" : e.c_str());
            return;
        }
        slots.push_back({snap_tokens, path, bytes, ++slot_clock});
        slots.back().img = snap_img_hash;
        slots.back().hash = strata::program::conv_cache::token_hash(slots.back().tokens);
        snap_in_slot = true;
        uint64_t total = 0;
        for (const auto& s : slots) total += s.bytes;
        size_t evicted = 0;
        while (slots.size() > 1 && total > slot_cap) {
            const size_t i = slot_lru(slots.size() - 1);
            total -= slots[i].bytes;
            slot_drop(i);
            ++evicted;
        }
        char m[256];
        std::snprintf(m, sizeof m, "saved a %zu-token conversation%s (%s in %.1f s); %zu kept, %s%s",
                      snap_tokens.size(), why, gb(bytes).c_str(),
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), slots.size(),
                      gb(total).c_str(), evicted ? ", least recently used removed to stay under the size cap" : "");
        note(m);
    };
    // the longest slot this prompt continues, back in the model: the tokens it covers (0: none)
    const auto slot_take = [&](const std::vector<int32_t>& prompt) -> size_t {
        if (slot_max <= 0) return 0;
        size_t best = SIZE_MAX, len = 0;
        for (size_t i = 0; i < slots.size(); ++i) {
            const auto& t = slots[i].tokens;
            if (t.size() > len && t.size() < prompt.size() && std::equal(t.begin(), t.end(), prompt.begin()) &&
                img_hash(t.size()) == slots[i].img) {
                best = i;
                len = t.size();
            }
        }
        if (best == SIZE_MAX) return 0;
        const auto t0 = std::chrono::steady_clock::now();
        std::string e;
        const bool back = slots[best].data
                              ? model.slot_load(*slots[best].data, (int64_t) len, e)
                              : model.slot_load(slots[best].path, (int64_t) len, e);
        if (!back) {
            note("taking a conversation back failed (" + e + ") - reading its prompt again");
            slot_drop(best);
            snap_tokens.clear();
            return 0;
        }
        snap_tokens = slots[best].tokens;
        snap_img_hash = slots[best].img;
        snap_in_slot = true;
        slots[best].used = ++slot_clock;
        slots[best].anchor = false;
        if (slot_keep && !slots[best].data) {   // its age counts from its last use (a file slot's only)
            std::error_code ec;
            fs::last_write_time(meta_of(slots[best].path), fs::file_time_type::clock::now(), ec);
        }
        char m[160];
        std::snprintf(m, sizeof m, "took back a %zu-token conversation from %s (%.1f s); %zu new tokens to read", len,
                      slots[best].data ? "RAM" : "disk",
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                      prompt.size() - len);
        note(m);
        return len;
    };
    // a request's DFlash window and draft cut (its GEN line's spec= / spec_min_p=; 0 / -1: as the engine started)
    int req_spec = 0;
    double req_spec_min_p = -1.0;
    int req_spec_n_min = -1;       // ... its drafts kept whatever their confidence (spec_n_min=; -1: the engine's)
    double req_spec_cum = -1.0;    // ... and the cut on the product of the confidences (spec_cum=; -1: the engine's)
    // THE PROMPT of a request (run_request, and the several-conversation scheduler's admission): the conversation
    // reuse (the snapshot, else a slot), the prompt path for all but the last token, the token path for the rest - the
    // state saved before the last token and the first sample's logits on the tail.  0, or 1 after an ERR line.
    // `tag` prefixes the PP / ERR lines ("<rid> " with several conversations at once).
    std::string tag;
    // CONVERSATION CHECKPOINTS (Glm5Model::ckpt_save): besides the snapshot (the last prompt but its last token), up to
    // STRATA_GLM_CKPTS (4; 0 = none) states of the conversation in the model at earlier positions, in host RAM (~150 MB
    // each with GLM-5.3-Flash): at the end of the system prompt (the first user turn's marker), at the start of the
    // prompt's last turn (its last user or tool-result marker) and every STRATA_GLM_CKPT_EVERY (16384) fresh prompt
    // tokens - only where at least 512 fresh tokens lie before.  A prompt that leaves the conversation before the
    // snapshot's position - an edited or replaced last message, another chat with the same system prompt and tools, a
    // client that rewrote an older turn - restores the longest checkpoint it starts with and reads only the rest,
    // where it read everything from token 0.  Text prompts only; STRATA_GLM_NO_REUSE turns it off with the rest of the
    // reuse.  SEVERAL CONVERSATIONS AT ONCE (STRATA_GLM_SEQS > 1) keep them only with STRATA_GLM_MULTI_CKPTS=1 (#711):
    // each context then has checkpoints of its own conversation.  The model's checkpoint slots are host buffers that
    // take whichever sequence is bound when one is written, and a checkpoint is good only for the sequence whose DSA
    // rows it stood on, so context c owns the slots [c * ckpt_max, (c + 1) * ckpt_max): its list goes in and out with
    // its snapshot (bind_ctx) and ckpt_base is its first slot.  Every context's checkpoints together are at most
    // kMultiCkptSlots (~150 MB of host RAM each), and the periodic ones stay off there unless STRATA_GLM_CKPT_EVERY is
    // set: each one ends a prompt-path call, a pipeline fill on a split, while other conversations wait to decode.
    struct Ckpt {
        std::vector<int32_t> tokens;   // the conversation's first tokens the checkpoint holds the state after (empty: free)
        uint64_t used = 0;
        uint64_t hash = 0;             // token_hash(tokens), for the serve layer's keep=
    };
    std::vector<Ckpt> ckpts;   // the bound context's (several conversations: each context's in turn, see bind_ctx)
    uint64_t ckpt_clock = 0;
    int ckpt_base = 0;         // the bound context's first checkpoint slot in the model (0 with one conversation)
    const bool multi_ckpts = model.seq_count() > 1 && env_num("STRATA_GLM_MULTI_CKPTS", 0) != 0;
    const int ckpt_max = [&] {
        if (!model.fast() || getenv("STRATA_GLM_NO_REUSE") != nullptr) return 0;
        const int want = std::max(0, std::min(16, (int) env_num("STRATA_GLM_CKPTS", 4)));
        if (model.seq_count() <= 1) return want;
        if (!multi_ckpts) return 0;
        constexpr int kMultiCkptSlots = 32;   // every context's together (~4.8 GB with GLM-5.3-Flash at most)
        return std::min(want, kMultiCkptSlots / model.seq_count());
    }();
    const int64_t ckpt_every =
        model.seq_count() > 1 && getenv("STRATA_GLM_CKPT_EVERY") == nullptr
            ? 0
            : std::max<int64_t>(0, (int64_t) env_num("STRATA_GLM_CKPT_EVERY", 16384));
    if (multi_ckpts && ckpt_max > 0) {
        const std::string every = ckpt_every > 0 ? " and every " + std::to_string(ckpt_every) + " fresh tokens" : "";
        std::fprintf(stderr, "glm checkpoints: up to %d for each of the %d conversations at once "
                             "(MNTQ_GLM_MULTI_CKPTS), at the system prompt's end and the last turn's start%s\n",
                     ckpt_max, model.seq_count(), every.c_str());
    } else if (multi_ckpts)
        std::fprintf(stderr, "glm checkpoints: MNTQ_GLM_MULTI_CKPTS is set but none is kept "
                             "(MNTQ_GLM_CKPTS=0 or MNTQ_GLM_NO_REUSE)\n");
    // a prompt writes the state from position `from` on: the checkpoints past it no longer hold this conversation
    const auto ckpt_drop_past = [&](size_t from) {
        for (auto& c : ckpts)
            if (c.tokens.size() > from) c.tokens.clear();
    };
    // the positions in [from + 512, end) a prompt read from `from` keeps checkpoints at (see above), ascending
    const auto ckpt_marks = [&](const std::vector<int32_t>& prompt, size_t from, size_t end) {
        constexpr int32_t kUserTok = 154827, kObsTok = 154829;   // <|user|>, <|observation|>
        std::vector<size_t> at;
        if (ckpt_max <= 0 || !cur_img_pos.empty() || end <= from + 512) return at;
        size_t first = 0, last = 0;
        for (size_t i = 1; i < end; ++i)
            if (prompt[i] == kUserTok || prompt[i] == kObsTok) {
                if (first == 0 && prompt[i] == kUserTok) first = i;
                last = i;
            }
        std::vector<size_t> turns;
        for (const size_t p : {first, last})
            if (p >= from + 512 && p < end) turns.push_back(p);
        at = turns;
        // the periodic ones, but none within 512 tokens of a turn boundary (that one holds the same state, more useful)
        if (ckpt_every > 0)
            for (size_t p = from + (size_t) ckpt_every; p < end; p += (size_t) ckpt_every) {
                bool by_turn = false;   // (not `near`: Windows' headers define it away)
                for (const size_t t : turns) by_turn = by_turn || (p + 512 > t && t + 512 > p);
                if (!by_turn) at.push_back(p);
            }
        std::sort(at.begin(), at.end());
        at.erase(std::unique(at.begin(), at.end()), at.end());
        // at most ckpt_max a prompt, the latest kept (the turn's start, then the ones before it)
        if ((int) at.size() > ckpt_max) at.erase(at.begin(), at.end() - ckpt_max);
        // every prompt-path call between them must reach its minimum (STRATA_GLM_PREFILL_MIN, 32: fewer go through the
        // token path, one token at a time): only the piece after the last one may be shorter
        std::vector<size_t> kept;
        for (const size_t p : at)
            if (p >= (kept.empty() ? from : kept.back()) + 64) kept.push_back(p);
        return kept;
    };
    // ... and with the disk slots on, the state at the end of the system prompt (p) also into a slot of its own: the
    // checkpoints live with the model's state, so an unrelated conversation in between drops them, and another chat
    // with this system prompt read it all again (#179); the slot outlives that.  Once per system prompt.
    const auto slot_prefix = [&](const std::vector<int32_t>& prompt, size_t p) {
        if (slot_max <= 0 || p < slot_min) return;
        for (auto& sl : slots)
            if (sl.prefix && sl.tokens.size() == p && std::equal(sl.tokens.begin(), sl.tokens.end(), prompt.begin())) {
                sl.used = ++slot_clock;
                return;
            }
        if (!model.snapshot_save()) return;
        snap_tokens.assign(prompt.begin(), prompt.begin() + (long) p);
        snap_img_hash = img_hash(p);
        snap_in_slot = false;
        slot_put(" (its system prompt, for other chats that start with it)");
        if (snap_in_slot && !slots.empty() && slots.back().tokens.size() == p) slots.back().prefix = true;
    };
    // the state now (after prompt[0, p)) into a free or the least recently used checkpoint
    const auto ckpt_keep = [&](const std::vector<int32_t>& prompt, size_t p, bool from_snapshot = false) {
        if ((int) ckpts.size() < ckpt_max) ckpts.emplace_back();
        size_t c = SIZE_MAX;
        for (size_t i = 0; i < ckpts.size(); ++i)
            if (ckpts[i].tokens.empty()) { c = i; break; }
        if (c == SIZE_MAX) {   // full: the least recently used checkpoint the serve layer did not spare (keep=)
            const auto spared = [&](const Ckpt& k) {
                if (k.tokens.empty() || !k.hash) return false;
                for (const uint64_t h : req_keep)
                    if (k.hash == h) return true;
                return false;
            };
            for (size_t i = 0; i < ckpts.size(); ++i)
                if (!spared(ckpts[i]) && (c == SIZE_MAX || ckpts[i].used < ckpts[c].used)) c = i;
            if (c == SIZE_MAX)   // every checkpoint spared: the plain LRU
                for (size_t i = 0; i < ckpts.size(); ++i)
                    if (c == SIZE_MAX || ckpts[i].used < ckpts[c].used) c = i;
        }
        std::string e;
        ckpts[c].tokens.clear();
        const int slot = ckpt_base + (int) c;   // (several conversations: this context's own slots)
        if (!(from_snapshot ? model.ckpt_save_snapshot(slot, e) : model.ckpt_save(slot, e))) {
            std::fprintf(stderr, "glm checkpoints: not kept at %zu (%s)\n", p, e.c_str());
            return;
        }
        ckpts[c].tokens.assign(prompt.begin(), prompt.begin() + (long) p);
        ckpts[c].hash = strata::program::conv_cache::token_hash(ckpts[c].tokens);
        ckpts[c].used = ++ckpt_clock;
    };
    // A route that found a non-finite score (or an expert id out of range) means a NaN or an infinity in the state the
    // request ran on: its conversation must not be served again.  The kept snapshot and every slot this prompt
    // extends (one may have been the poisoned state's source) are dropped and the model is reset, so the server's
    // retry reads the prompt from token 0.  The ERR line names it "non-finite" (Glm5Model::route_ok's words).
    const auto drop_if_poisoned = [&](const std::vector<int32_t>& prompt, const std::string& why) {
        if (why.find("non-finite") == std::string::npos) return;
        snap_tokens.clear();
        snap_in_slot = false;
        ckpt_drop_past(0);
        for (size_t i = slots.size(); i-- > 0;) {
            const auto& t = slots[i].tokens;
            if (t.size() <= prompt.size() && std::equal(t.begin(), t.end(), prompt.begin())) slot_drop(i);
        }
        model.reset();
        std::fprintf(stderr, "glm nan guard: %s - this conversation's state is dropped; it is read again from token 0\n",
                     why.c_str());
    };
    // set by the several-conversation scheduler while it admits a request (STRATA_GLM_PREFILL_INTERLEAVE): the piece the
    // prompt path reads next (0: the rest of the segment, as before) and what runs between two pieces - 0 go on,
    // 1 stopped (the request's STOP), 2 failed (prompt_between_err says why; every request ended, the state reset)
    std::function<size_t()> prompt_piece;
    std::function<int()> prompt_between;
    std::string prompt_between_err;
    // STRATA_GLM_PREFILL_GAPS: true inside a gap (the decode steps at a chunk boundary of a prompt's read, or between
    // two of its calls) - no tier boundary runs there, nothing binds another context (a PAUSE's snapshot waits for the
    // read's end: deferred_pauses), and an engine error leaves the contexts' reset to gap_reset, after the read has
    // ended (the pool's tail is lent in it); gap_failed: a gap inside a prompt-path call failed (prompt_between_err
    // says why); gaps_over: a gap of this read overran <max gap ms>, so the rest of the read has none
    bool in_read_gap = false, gap_failed = false, read_gap_first = false, gaps_over = false;
    // a request PAUSEd inside a gap: its context stays busy (nothing else binds or reads into it) until its snapshot is
    // taken as it would have been at once - after the read's call, once its first token is taken (flush_pauses)
    struct DeferredPause {
        int ctx = 0;
        std::vector<int32_t> prompt, emitted;
        bool keep = false;
    };
    std::vector<DeferredPause> deferred_pauses;
    std::function<void()> gap_reset;
    std::chrono::steady_clock::time_point gap_mark;   // the read's start (after any restore), then each gap's end
    // the GPUs the prompt-read line asks the free VRAM of: the ones the expert pool lives on (empty: every visible one)
    const auto vram_devs = [&]() {
        std::vector<int> d;
        if (model.fast())
            for (const auto& pv : model.pool_vram()) d.push_back(pv.dev);
        return d;
    };
    const auto prep_prompt = [&](const std::vector<int32_t>& prompt, size_t& reuse, const char*& finish,
                                 std::chrono::steady_clock::time_point& t0) -> int {
        // CONVERSATION REUSE (the fast path): the previous prompt's state, saved just before its last token, is
        // restored when this prompt extends it - a chat's next turn reads only what is new
        strata::core::progress_at("the request: restoring a conversation");
        const bool snap_ok = model.fast() && !snap_tokens.empty() && snap_tokens.size() < prompt.size() &&
                             std::equal(snap_tokens.begin(), snap_tokens.end(), prompt.begin()) &&
                             img_hash(snap_tokens.size()) == snap_img_hash && getenv("STRATA_GLM_NO_REUSE") == nullptr;
        // the longest checkpoint this prompt starts with (it holds less than the snapshot when both match)
        int ck = -1;
        if (ckpt_max > 0 && cur_img_pos.empty())
            for (int c = 0; c < (int) ckpts.size(); ++c) {
                const auto& t = ckpts[(size_t) c].tokens;
                if (!t.empty() && t.size() < prompt.size() && (ck < 0 || t.size() > ckpts[(size_t) ck].tokens.size()) &&
                    std::equal(t.begin(), t.end(), prompt.begin()))
                    ck = c;
            }
        size_t ck_len = ck >= 0 ? ckpts[(size_t) ck].tokens.size() : 0;
        if (ck >= 0 && (int64_t) ck_len < req_minreuse) { ck = -1; ck_len = 0; }   // minreuse
        bool from_ckpt = false;
        if (snap_ok && snap_tokens.size() >= ck_len && model.snapshot_restore()) reuse = snap_tokens.size();
        if (reuse == 0 && ck >= 0) {
            slot_put("");              // the conversation in the model goes on differently past the checkpoint: kept
            size_t slot_len = 0;       // a slot that holds more of this prompt is taken instead (below)
            if (slot_max > 0)
                for (const auto& sl : slots)
                    if (sl.tokens.size() > slot_len && sl.tokens.size() < prompt.size() &&
                        std::equal(sl.tokens.begin(), sl.tokens.end(), prompt.begin()))
                        slot_len = sl.tokens.size();
            std::string ce;
            if (slot_len > ck_len) {
            } else if (model.ckpt_restore(ckpt_base + ck, ce)) {
                reuse = ck_len;
                from_ckpt = true;
                ckpts[(size_t) ck].used = ++ckpt_clock;
                snap_tokens.clear();   // the snapshot's position lies past the checkpoint: overwritten from here on
                std::fprintf(stderr, "glm checkpoints: %zu of the prompt's %zu tokens from a checkpoint\n", reuse,
                             prompt.size());
            } else {
                std::fprintf(stderr, "glm checkpoints: %s\n", ce.c_str());
                ckpts[(size_t) ck].tokens.clear();
            }
        }
        if (reuse == 0 && slot_max > 0) {
            slot_put("");              // the conversation in the model, before this prompt overwrites it
            reuse = slot_take(prompt);
            if (reuse > 0) ckpt_drop_past(0);   // another conversation's state now
        } else if (reuse > 0 && !from_ckpt && slot_max > 0 && getenv("STRATA_GLM_SLOT_ROUNDTRIP") != nullptr) {
            // a test: the restored state goes through a slot file and back - the same tokens must follow
            snap_in_slot = false;
            slot_put("");
            const size_t back = slot_take(prompt);
            if (back != reuse) {
                std::fprintf(stderr, "glm slots: ROUNDTRIP took back %zu of %zu tokens\n", back, reuse);
                reuse = back;
            }
        }
        if (reuse == 0) model.reset();
        ckpt_drop_past(reuse);   // this prompt writes the state from `reuse` on (all of it after a reset)
        // THE TURN'S START: a prompt that goes on from the snapshot and opens its last turn (<|user|> / <|observation|>)
        // within 512 tokens of it gets no checkpoint there from ckpt_marks - so an edit of that turn's message read the
        // whole conversation again (13.5K tokens: 20.8 s).  The snapshot itself (the previous prompt but its last
        // token, a few tokens before the turn) is kept as a checkpoint instead: copied to host RAM on a side thread
        // while this prompt runs, so it costs the prompt nothing.  STRATA_GLM_CKPT_TURN=0: off.  After the slot
        // restore and ckpt_drop_past: a conversation just taken back from a slot gets it too (before, the restore
        // dropped the checkpoint kept here, and an edited turn after A -> B -> A read all of A again: #400)
        if (reuse > 0 && !from_ckpt && reuse == snap_tokens.size() && reuse >= 512 && ckpt_max > 0 &&
            cur_img_pos.empty()) {
            static const bool turn_on = [] { const char* v = getenv("STRATA_GLM_CKPT_TURN"); return !v || atoi(v) != 0; }();
            constexpr int32_t kUserTok = 154827, kObsTok = 154829;   // <|user|>, <|observation|>
            size_t last = 0;
            for (size_t i = prompt.size() - 1; i-- > reuse;)
                if (prompt[i] == kUserTok || prompt[i] == kObsTok) { last = i; break; }
            bool have = false;
            for (const auto& c : ckpts)
                have = have || (c.tokens.size() == reuse && std::equal(c.tokens.begin(), c.tokens.end(), prompt.begin()));
            if (turn_on && last >= reuse && last < reuse + 512 && !have) ckpt_keep(prompt, reuse, true);
        }
        std::vector<float> lg;
        const strata::core::VramMark vram0 = strata::core::vram_mark(vram_devs());   // (the line at the read's end)
        t0 = std::chrono::steady_clock::now();
        gap_mark = t0;   // (STRATA_GLM_PREFILL_GAPS: the first gap's stage starts with the read, not the restore)
        // the prompt one CHUNK at a time (PP reports per chunk: the server shows it and counts it as a heartbeat);
        // the state is saved before the generation prompt (snap_at), so an identical or extending prompt can reuse it
        bool snapped = false;
        // THE SNAPSHOT'S POSITION: before the prompt's generation prompt (its trailing <|assistant|>, then <think> or
        // <think></think>), where it used to stand before the last token.  The next prompt of this conversation goes on
        // from the same place whatever came of this answer - the answer itself, nothing (a cancelled answer that the
        // client sends again with a new message after it), or the same prompt again - so it continues the snapshot
        // instead of leaving it at the <|assistant|> it no longer has.  Opt-in (STRATA_GLM_SNAP_GEN=1): the prompt's
        // last 2-4 tokens then go through the token path instead of the batched one, so a greedy answer can differ
        // from a read with the snapshot before the last token (the default).
        size_t snap_at = prompt.size() - 1;
        {
            static const bool snap_gen = env_num("STRATA_GLM_SNAP_GEN", 0) != 0;
            constexpr int32_t kAsstTok = 154828;   // <|assistant|>
            // (at `reuse` itself too: the same prompt again restores the snapshot there and keeps it there)
            for (size_t k = 2; snap_gen && k <= 4 && k <= prompt.size(); ++k) {
                const size_t a = prompt.size() - k;
                if (a < reuse || a == 0) break;
                if (prompt[a] == kAsstTok) { snap_at = a; break; }
            }
        }
        // the batched prompt path (glm_prefill.cu) reads all but the last prompt token in chunks, layer by layer;
        // the last one goes through the token path, which leaves the logits the first sample reads
        const int pchunk = model.fast() ? model.prefill_chunk() : 0;
        size_t i_first = reuse;
        if (pchunk > 0 && snap_at > reuse) {
            // one call for everything but the last token: the two halves of a split pipeline the chunks; PP lines
            // (the server's progress and heartbeat) come from the progress callback, possibly on the tail's thread.
            // A checkpoint position (ckpt_marks) ends a call: the state there is kept, and the next call goes on.
            std::mutex pp_mu;
            const auto pp_line = [&](size_t done) {
                if (!o.serve) return;
                std::lock_guard<std::mutex> lk(pp_mu);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::printf("PP %s%zu %zu %.1f %.1f %zu\n", tag.c_str(), reuse + done, prompt.size(), ms,
                            (double) done / (ms / 1000.0 + 1e-9), reuse);
                std::fflush(stdout);
            };
            std::vector<size_t> marks = ckpt_marks(prompt, reuse, snap_at);
            // the first user turn's marker: the end of the system prompt (ckpt_marks' `first`)
            const size_t sys_end = strata::core::system_prompt_end(prompt.data(), prompt.size(), 154827);   // <|user|>
            // without checkpoints (STRATA_GLM_CKPTS=0, several conversations without STRATA_GLM_MULTI_CKPTS) the read
            // still ends a call there with the slots on, for slot_prefix: another conversation with this system prompt
            // (a new conversation of the same client, another request of the same kind) restores it instead of reading
            // it again.  (With checkpoints the mark is ckpt_marks' `first` where that one is kept, and slot_prefix
            // runs there the same way: with several conversations the slot serves the other contexts too, which a
            // context's own checkpoints cannot.)
            // STRATA_GLM_PREFIX_CUT=0: off
            static const bool prefix_cut_on = env_num("STRATA_GLM_PREFIX_CUT", 1) != 0;
            if (ckpt_max <= 0 && slot_max > 0 && prefix_cut_on && cur_img_pos.empty())
                strata::core::add_mark(marks, strata::core::prefix_cut(prompt.data(), prompt.size(), reuse, slot_min,
                                                                        154827), reuse);
            size_t at = reuse;   // the next token the prompt path reads
            bool pok = true, between_failed = false;
            // one call to the next checkpoint mark (or the prompt's last token) - with STRATA_GLM_PREFILL_INTERLEAVE and
            // requests decoding, a piece of it, and their decode steps between two pieces (prompt_between)
            size_t mi = 0, seg_start = at;
            // STRATA_GLM_PREFILL_GAPS: a gap before the read too (a round for the running requests) - back-to-back reads
            // would otherwise stall them for the last stage of one and the first of the next
            if (read_gap_first && prompt_between && at < snap_at) {
                const int r = prompt_between();
                if (r == 1) {
                    pok = false;
                    err = "cancelled";
                } else if (r == 2) {
                    pok = false;
                    between_failed = true;
                }
            }
            int seg_chunk = 0;   // (exact pieces: the chunk the segment's uncut read takes, from its first piece on)
            while (pok && at < snap_at) {
                const size_t seg_end = mi < marks.size() ? marks[mi] : snap_at;
                size_t piece = prompt_piece ? prompt_piece() : 0;
                if (piece > 0 && interleave.exact) {
                    // whole chunks of the uncut read, each call cut in them: the same arithmetic, the same answer
                    if (at == seg_start || seg_chunk == 0) seg_chunk = model.prefill_chunk_for((int64_t) (seg_end - seg_start));
                    piece = strata::core::prefill_aligned_piece(piece, (size_t) seg_chunk);
                }
                const size_t end = strata::core::prefill_piece_end(at, seg_end, piece);
                // (an interleaved piece cut freely (,cut): both GPUs of a split at work - two chunks, or ~4096-token ones
                // for a larger piece: a call fills and drains the split's pipeline, a GPU idle for a chunk each way)
                model.prefill_min_chunks = piece > 0 && !interleave.exact ? std::max<int>(2, (int) (piece / 4096)) : 1;
                model.prefill_force_chunk = seg_chunk > 0 && interleave.exact ? seg_chunk : 0;
                const std::vector<int32_t> part(prompt.begin() + (long) at, prompt.begin() + (long) end);
                const size_t base = at - reuse;
                model.prefill_progress = [&](int64_t done, int64_t total) {
                    (void) total;
                    pp_line(base + (size_t) done);
                    return !read_stopped();
                };
                pok = guarded([&] { return model.prefill(part, err, prompt[end]); }, err);   // (the NextN block's caches read the next token)
                model.prefill_progress = nullptr;
                model.prefill_min_chunks = 1;
                model.prefill_force_chunk = 0;
                if (!pok && gap_failed) between_failed = true;   // (a decode gap inside the call failed)
                if (pok) {
                    at = end;
                    if (end == seg_end && mi < marks.size()) {
                        if (ckpt_max > 0) ckpt_keep(prompt, end);   // (no checkpoints: the mark is a prefix cut's only)
                        if (end == sys_end) slot_prefix(prompt, end);
                        ++mi;
                        seg_start = end;
                        seg_chunk = 0;
                    }
                    // a cancel between two calls: a call that is one chunk (a checkpoint every chunk, or a piece) never
                    // asks the progress callback, so with one conversation the read ran to its end after the client had
                    // gone - it stops here, at the checkpoint just kept (a cancelled read keeps it, below)
                    if (at < snap_at && !prompt_between && read_stopped()) {
                        pok = false;
                        err = "cancelled";
                        break;
                    }
                    // more to read: the decoding requests' turn (none after the last piece - its last token's logits
                    // must still be on the tail when the first sample reads them)
                    if (at < snap_at && prompt_between) {
                        pp_line(at - reuse);
                        const int r = prompt_between();
                        if (r == 1) {
                            pok = false;
                            err = "cancelled";
                        } else if (r == 2) {
                            pok = false;
                            between_failed = true;
                        }
                    }
                }
            }
            if (between_failed) {   // every context was reset (multi_fail): nothing of this prompt is left to keep
                drop_if_poisoned(prompt, prompt_between_err);   // (a non-finite error: its slots too, as below)
                std::printf("ERR %s%s\n", tag.c_str(), prompt_between_err.c_str());
                if (gap_reset) gap_reset();   // (a gap's failure: the reset multi_fail left for after the read)
                return 1;
            }
            // a call the prompt path did not take (fewer tokens than STRATA_GLM_PREFILL_MIN: false, no error) leaves the
            // rest to the token path below - from where the prompt path stopped, not from `reuse`
            i_first = at;
            if (pok) {
                i_first = snap_at;
                pp_line(snap_at - reuse);
            } else if (err == "cancelled") {
                // A CANCELLED READ keeps what it read: the longest checkpoint of this prompt the read has reached (one
                // it kept itself, or an earlier one it started from) becomes the snapshot, so the client's retry - an
                // agent that gave up waiting and sends the same prompt again - goes on from there instead of reading
                // it all again, and a conversation that runs in between sets it aside in a slot.  The DSA rows before
                // the checkpoint were written by calls that ended; the cancelled call wrote only past it.
                // STRATA_GLM_KEEP_CANCELLED=0: the state is dropped, as before.
                static const bool keep_cancelled = env_num("STRATA_GLM_KEEP_CANCELLED", 1) != 0;
                size_t kept = 0;
                if (keep_cancelled && ckpt_max > 0 && cur_img_pos.empty()) {
                    int best = -1;
                    for (int c = 0; c < (int) ckpts.size(); ++c) {
                        const auto& t = ckpts[(size_t) c].tokens;
                        if (!t.empty() && t.size() <= at && (best < 0 || t.size() > ckpts[(size_t) best].tokens.size()) &&
                            std::equal(t.begin(), t.end(), prompt.begin()))
                            best = c;
                    }
                    std::string ce;
                    if (best >= 0 && model.ckpt_restore(ckpt_base + best, ce) && model.snapshot_save()) {
                        kept = ckpts[(size_t) best].tokens.size();
                        snap_tokens.assign(prompt.begin(), prompt.begin() + (long) kept);
                        snap_img_hash = img_hash(kept);
                        snap_in_slot = false;
                        ckpts[(size_t) best].used = ++ckpt_clock;
                        ckpt_drop_past(kept);
                        std::fprintf(stderr, "glm checkpoints: the cancelled read keeps %zu of the prompt's %zu tokens\n",
                                     kept, prompt.size());
                    } else if (best >= 0) {
                        std::fprintf(stderr, "glm checkpoints: the cancelled read keeps nothing (%s)\n",
                                     ce.empty() ? "no snapshot" : ce.c_str());
                    }
                }
                if (kept == 0) {
                    snap_tokens.clear();
                    model.reset();
                    ckpt_drop_past(0);
                }
                finish = "cancel";
                i_first = prompt.size();
            } else if (!err.empty()) {
                snap_tokens.clear();
                drop_if_poisoned(prompt, err);
                std::printf("ERR %s%s\n", tag.c_str(), err.c_str());
                return 1;
            }
        }
        for (size_t i = i_first; i < prompt.size();) {
            strata::core::progress_at("the prompt: the token path, at token", (int64_t) i);
            strata::core::progress_beat();
            if (model.fast() && !snapped && i == snap_at) {
                if (model.snapshot_save()) {
                    snap_tokens.assign(prompt.begin(), prompt.begin() + (long) snap_at);
                    snap_img_hash = img_hash(snap_tokens.size());
                    snap_in_slot = false;
                } else {
                    snap_tokens.clear();
                }
                snapped = true;
            }
            size_t chunk = std::min<size_t>(8, prompt.size() - i);
            if (model.fast() && !snapped && i < snap_at && i + chunk > snap_at) chunk = snap_at - i;
            std::vector<int32_t> part(prompt.begin() + (long) i, prompt.begin() + (long) (i + chunk));
            const bool ok = model.forward(part, lg, err);
            if (!ok) {
                snap_tokens.clear();
                drop_if_poisoned(prompt, err);
                std::printf("ERR %s%s\n", tag.c_str(), err.c_str());
                return 1;
            }
            i += chunk;
            if (o.serve) {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::printf("PP %s%zu %zu %.1f %.1f %zu\n", tag.c_str(), i, prompt.size(), ms,
                            (double) (i - reuse) / (ms / 1000.0 + 1e-9), reuse);
            }
            if (read_stopped()) { finish = "cancel"; break; }
        }
        {   // one line a prompt: the tokens read, the time, and the free VRAM before and after (issues #648, #438)
            const std::string vt = strata::core::vram_mark_text(vram0, strata::core::vram_mark(vram_devs()));
            if (!vt.empty())
                std::fprintf(stderr, "glm vram: prompt %zu tokens read in %.1f s; %s\n",
                             prompt.size() > reuse ? prompt.size() - reuse : (size_t) 0,
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), vt.c_str());
        }
        return 0;
    };
    // PAUSE: the snapshot moves from the prompt to the last token fed (the decode feeds every written token but
    // the last), so prompt + what was written continues it with one token to read instead of all it wrote.
    // Text only, and only when the state stands exactly there (the decode paths leave pos = fed tokens).
    const auto pause_snapshot = [&](const std::vector<int32_t>& prompt, const std::vector<int32_t>& emitted,
                                    bool keep) {
        if (model.fast() && cur_img_pos.empty() && !emitted.empty() && getenv("STRATA_GLM_NO_REUSE") == nullptr) {
            const int64_t p = model.position();
            const int64_t full = (int64_t) (prompt.size() + emitted.size());
            if (keep && slot_max > 0 && p > (int64_t) prompt.size() && p < full) {
                // the request's first slice: its prompt's state goes to a slot (unless one holds it already) and is
                // anchored there, for this chat's next turn
                bool held = false;
                for (auto& sl : slots)
                    if (sl.tokens == snap_tokens) sl.anchor = held = true;
                if (!held && !snap_tokens.empty()) {
                    slot_put(" (a paused request's prompt, kept for its next turn)");
                    for (auto& sl : slots)
                        if (sl.tokens == snap_tokens) sl.anchor = true;
                }
            }
            if (p > (int64_t) prompt.size() && p < full && model.snapshot_save()) {
                snap_tokens.assign(prompt.begin(), prompt.end());
                snap_tokens.insert(snap_tokens.end(), emitted.begin(), emitted.begin() + (p - (int64_t) prompt.size()));
                snap_img_hash = img_hash(snap_tokens.size());
                snap_in_slot = false;
                std::fprintf(stderr, "glm slots: paused at %lld tokens (%lld written): the state is kept there\n",
                             (long long) p, (long long) emitted.size());
            } else if (p > (int64_t) prompt.size()) {
                std::fprintf(stderr, "glm slots: paused, but the state stands at %lld of %lld tokens: not kept\n",
                             (long long) p, (long long) full);
            }
        }
    };
    // STRATA_GLM_SPEC_FOLLOW=<file> (--spec-follow): every request decodes this continuation instead of its own picks
    // and ends with it (Glm5Model::set_follow) - a speed A/B on one text.  STRATA_GLM_SPEC_FOLLOW_SAVE=<file>
    // (--spec-follow-save): each request's decoded ids are written there, the next run's continuation.  A text made by
    // another model, or by the same model with other settings, favours the drafts that made it: compare a change on
    // the same model and its own text.
    std::vector<int32_t> follow_ids;
    const char* follow_save = getenv("STRATA_GLM_SPEC_FOLLOW_SAVE");
    if (follow_save != nullptr && follow_save[0] == '\0') follow_save = nullptr;
    if (const char* fp = getenv("STRATA_GLM_SPEC_FOLLOW"); fp != nullptr && fp[0] != '\0') {
        std::ifstream input(fp);
        std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
        std::vector<int64_t> v;
        std::string e;
        if (!input && !input.eof()) e = "cannot read it";
        else if (!parse_i64_list(text.c_str(), v, e)) e = "not a list of token ids: " + e;
        for (const int64_t t : v)
            if (e.empty() && t >= n_vocab) e = "token " + std::to_string(t) + " is past the vocabulary";
        if (!e.empty()) {
            std::fprintf(stderr, "mntq generate: MNTQ_GLM_SPEC_FOLLOW %s: %s\n", fp, e.c_str());
            return 2;
        }
        follow_ids.assign(v.begin(), v.end());
        std::fprintf(stderr, "glm follow: every request decodes the %zu tokens of %s (MNTQ_GLM_SPEC_FOLLOW)\n",
                     follow_ids.size(), fp);
    }
    // #477 --expert-profile-save: what the expert tiers learned, saved after EVERY request ends (its DONE line is
    // already out, so the client is not kept waiting) - the profile orders the next start's warm-up, exactly as the
    // CPU engine's serve loop saves after each request.  The periodic check in the loop below is the safety net for a
    // request that never returns, and QUIT saves once more.
    Clock::time_point profile_saved_at = Clock::now();
    const auto save_profile = [&](const char* why) {
        if (o.expert_profile_save.empty() || !model.fast()) return;
        std::string e;
        if (model.save_expert_profile(o.expert_profile_save, e))
            std::fprintf(stderr, "mntq serve: expert profile saved to %s (%s)\n", o.expert_profile_save.c_str(), why);
        else
            std::fprintf(stderr, "mntq serve: the expert profile was not saved: %s\n", e.c_str());
        profile_saved_at = Clock::now();
    };
    const auto run_request = [&](const std::vector<int64_t>& ids, int64_t max_new,
                                 const strata::kernels::SamplerParams& rq_in) -> int {
        strata::kernels::SamplerParams sp = rq_in;   // per request (the server sends sampling keys per GEN)
        stop_req.store(false);
        pause_req.store(false);
        pause_keep.store(false);
        model.force_next(-1);
        model.set_follow(follow_ids);   // STRATA_GLM_SPEC_FOLLOW: this request's tokens (empty: its own picks)
        if (!follow_ids.empty()) max_new = std::min<int64_t>(max_new, (int64_t) follow_ids.size());
        bool in_think = req_think_budget > 0 && req_think_end >= 0;
        std::vector<int32_t> prompt;
        prompt.reserve(ids.size());
        for (const int64_t t : ids) {
            if (t < 0 || t >= n_vocab) {
                std::printf("ERR token %lld out of range [0, %lld)\n", (long long) t, (long long) n_vocab);
                return 1;
            }
            prompt.push_back((int32_t) t);
        }
        if (prompt.empty() || max_new <= 0) {
            std::printf("ERR empty prompt or max_new\n");
            return 1;
        }
        // the penalties' history (#273): what the state is fed - the prompt, then every token written (on_token)
        std::vector<int32_t> pen_hist;
        if (sp.penalty_last_n > 0) {
            pen_hist = prompt;
            sp.host_history = &pen_hist;
        }
        size_t reuse = 0;
        const char* finish = "length";
        auto t0 = std::chrono::steady_clock::now();
        if (prep_prompt(prompt, reuse, finish, t0) != 0) return 1;
        std::vector<float> lg;
        if (stop_req.load()) finish = "cancel";
        const auto t1 = std::chrono::steady_clock::now();
        const auto st1 = model.fast_stats();
        const uint64_t spec0 = model.spec_steps_, hits0 = model.spec_hits_;   // (the drafts this request so far: STAT, DONE)
        int64_t produced = 0;
        // one emitted token: the T line, the live tier counters every 8 tokens, the stop conditions (false: stop)
        // LOOP GUARD: a heavily quantized model can fall into repeating a short pattern ("0 0 0 ...") until the
        // thinking budget or max_tokens ends it - minutes of nothing.  When the last W tokens are one pattern of at most
        // 32 tokens repeated exactly, thinking is closed at once (as the budget does); in the answer, what the model is in the
        // middle of is closed (a tool call's argument, else the turn), and a second loop ends it.
        // W: STRATA_GLM_LOOP_THINK (256) while thinking, STRATA_GLM_LOOP_ANSWER (1024) in the answer - long enough
        // for legitimately repetitive output (a zero-filled array); 0 turns that check off.
        static const int loop_w_think = (int) env_num("STRATA_GLM_LOOP_THINK", 256);
        static const int loop_w_answer = (int) env_num("STRATA_GLM_LOOP_ANSWER", 1024);
        std::vector<int> gen_hist;
        std::vector<int32_t> emitted;   // every token this request wrote (a PAUSE keeps the state they lead to)
        bool in_arg = false;     // inside a tool call's <arg_value> (the answer's position, for the loop guard)
        int guard_fired = 0;     // soft landings in this answer: a second loop ends it
        const auto looping = [&](int w) -> int {   // the pattern's period, 0 when the tail is not one
            const int n = (int) gen_hist.size();
            if (w <= 0 || n < w) return 0;
            for (int per = 1; per <= 32 && per < w / 4; ++per) {
                bool rep = true;
                for (int i = n - w + per; i < n && rep; ++i) rep = gen_hist[(size_t) i] == gen_hist[(size_t) (i - per)];
                if (rep) return per;
            }
            return 0;
        };
        const auto on_token = [&](int tok) -> bool {
            std::printf("T %d\n", tok);
            ++produced;
            emitted.push_back((int32_t) tok);
            if (sp.host_history != nullptr) pen_hist.push_back((int32_t) tok);   // (fed next: the picks after count it)
            strata::core::progress_at("decode: after token", produced);   // the watchdog's heartbeat (issue #40)
            strata::core::progress_beat();
            gen_hist.push_back(tok);
            if (in_think && tok != req_think_end) {
                if (const int per = looping(loop_w_think)) {
                    model.force_next(req_think_end);   // as the budget does: the next token closes the reasoning
                    in_think = false;
                    char m[200];
                    std::snprintf(m, sizeof m, "thinking was repeating a %d-token pattern (%d tokens in): closed, "
                                  "answering", per, (int) produced);
                    std::fprintf(stderr, "glm loop guard: %s\n", m);
                    if (o.serve) std::printf("NOTE %s\n", m);
                    gen_hist.clear();
                }
            } else if (!in_think) {
                // where the answer stands: inside a tool call's argument value, the place a loop must be closed for
                // an agent to go on (GLM's single-token tags)
                constexpr int kArgValue = 154849, kArgValueEnd = 154850, kUser = 154827;
                if (tok == kArgValue) in_arg = true;
                if (tok == kArgValueEnd) in_arg = false;
                if (const int per = looping(loop_w_answer)) {
                    char m[240];
                    if (guard_fired == 0) {
                        // a soft landing: close what the model is in the middle of instead of cutting the response -
                        // a tool call's argument ends (the call completes with what was written, the agent runs it
                        // and sees the result), plain text ends the turn (finish "stop")
                        model.force_next(in_arg ? kArgValueEnd : kUser);
                        std::snprintf(m, sizeof m, "the answer was repeating a %d-token pattern (%d tokens in): %s",
                                      per, (int) produced, in_arg ? "the tool call's argument was closed there"
                                                                  : "the turn was ended there");
                    } else {
                        std::snprintf(m, sizeof m, "the answer kept repeating a %d-token pattern (%d tokens in): "
                                      "ended", per, (int) produced);
                    }
                    std::fprintf(stderr, "glm loop guard: %s\n", m);
                    if (o.serve) std::printf("NOTE %s\n", m);
                    gen_hist.clear();
                    if (guard_fired++ > 0) {   // it did not stop: the hard way
                        finish = "length";
                        return false;
                    }
                }
            }
            if (in_think && (tok == req_think_end || produced >= req_think_budget || wrap_req.load())) {
                if (tok != req_think_end) model.force_next(req_think_end);   // the budget: the next token closes it
                in_think = false;
                gen_hist.clear();
            }
            // live expert-tier counters for the server's Monitor (serve/server.py parses STAT lines), every 8 tokens
            if (o.serve && model.fast() && produced % 8 == 0) {
                const auto sn = model.fast_stats();
                const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
                const double n = (double) produced;
                const uint64_t h = sn.hits - st1.hits, m = sn.misses - st1.misses;
                std::printf("STAT tok_s=%.2f ms_tok=%.2f vram_hit=%.4f ram_fetch=%.3f disk=%.3f promo=%.3f "
                            "vram_used=%lld vram_slots=%lld ram_used=%lld ram_slots=%lld ram_gb=%.1f vram_gb=%.1f "
                            "disk_gb=%.1f draft_acc=%llu draft_off=%llu\n",
                            n / std::max(1e-9, el), 1000.0 * el / n, (double) h / (double) std::max<uint64_t>(1, h + m),
                            (double) (sn.ram_hits - st1.ram_hits) / n, (double) (sn.disk_reads - st1.disk_reads) / n,
                            (double) (sn.promotions - st1.promotions) / n, (long long) sn.pool_used,
                            (long long) sn.pool_slots, (long long) sn.ram_used, (long long) sn.ram_slots, sn.ram_gb,
                            sn.pool_gb, std::max(0.0, sn.all_gb - sn.pool_gb - sn.ram_gb),
                            (unsigned long long) (model.spec_hits_ - hits0),
                            (unsigned long long) (model.spec_steps_ - spec0));
            }
            bool eos_hit = false;
            for (const int64_t e : eos)
                if (e == tok) eos_hit = true;
            if (eos_hit && stop_on_eos) {
                finish = "stop";
                return false;
            }
            if (stop_req.load()) {
                finish = "cancel";
                return false;
            }
            return produced < max_new;
        };
        if (std::strcmp(finish, "cancel") != 0 && model.fast() && model.dflash_ready() && req_spec != 1) {
            // the DFlash decode: a block of drafts a round, one verify window checks them (same tokens as the loop
            // below for the same samples); --spec T caps a round's window at T tokens
            int64_t n_spec = 0;
            const int spec = req_spec >= 2 ? req_spec : o.spec;   // this request's window, else --spec
            const int n_max = spec >= 2 ? spec - 1 : -1;            // -1: the engine's (decode_dflash)
            // the drafts stop at a selector confidence below the cut: the request's, else --spec-min-p, else the
            // engine's (-1: decode_dflash picks it for the window it verifies with)
            const float p_min = req_spec_min_p >= 0.0 && req_spec_min_p <= 1.0 ? (float) req_spec_min_p
                                : o.spec_min_p_set                         ? (float) o.spec_min_p
                                                                           : -1.0f;
            if (!model.decode_dflash(sp, max_new, n_max, p_min, on_token, n_spec, err, req_spec_n_min,
                                     req_spec_cum >= 0.0 && req_spec_cum <= 1.0 ? (float) req_spec_cum : -1.0f)) {
                drop_if_poisoned(prompt, err);
                std::printf("ERR %s\n", err.c_str());
                return 1;
            }
        } else if (std::strcmp(finish, "cancel") != 0 && model.fast() && model.mtp_ready() && req_spec != 1) {
            // the one-GPU MTP decode (glm_mtp.cu; by default on the Strix / Gorgon Halo APUs): the NextN block drafts,
            // one verify window checks the drafts (same tokens as the loop below for the same samples)
            int64_t n_spec = 0;
            const uint64_t rounds0 = model.mtp_rounds_;
            uint64_t len0[9];
            std::copy(model.mtp_round_n_, model.mtp_round_n_ + 9, len0);
            if (!model.decode_mtp(sp, max_new, on_token, n_spec, err)) {
                drop_if_poisoned(prompt, err);
                std::printf("ERR %s\n", err.c_str());
                return 1;
            }
            if (model.mtp_rounds_ > rounds0) {
                std::string lens;
                for (int i = 0; i < 9; ++i)
                    if (model.mtp_round_n_[i] > len0[i])
                        lens += " " + std::to_string(i) + ":" + std::to_string(model.mtp_round_n_[i] - len0[i]);
                std::fprintf(stderr, "glm mtp: %llu rounds, %.2f tokens a round | rounds by draft length%s\n",
                             (unsigned long long) (model.mtp_rounds_ - rounds0),
                             (double) n_spec / (double) (model.mtp_rounds_ - rounds0), lens.c_str());
            }
        } else if (std::strcmp(finish, "cancel") != 0 && model.fast() && model.spec_ready()) {
            // the pipelined speculative decode: the two halves of the split work on consecutive tokens, the head
            // running the NextN block's draft (same tokens as the loop below)
            int64_t n_spec = 0;
            if (!model.decode_spec(sp, max_new, on_token, n_spec, err)) {
                drop_if_poisoned(prompt, err);
                std::printf("ERR %s\n", err.c_str());
                return 1;
            }
        } else {
            for (;;) {
                if (stop_req.load()) {
                    finish = "cancel";
                    break;
                }
                int tok = model.sample_token(sp, err);
                if (tok < 0) {
                    drop_if_poisoned(prompt, err);
                    std::printf("ERR %s\n", err.c_str());
                    return 1;
                }
                tok = model.forced(tok);
                sp.counter += 1;
                if (!on_token(tok)) break;
                if (!model.forward({(int32_t) tok}, lg, err)) {
                    drop_if_poisoned(prompt, err);
                    std::printf("ERR %s\n", err.c_str());
                    return 1;
                }
            }
        }
        const auto t2 = std::chrono::steady_clock::now();
        const double prompt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double decode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        // the decode phase's expert-tier counters (the fast path; zeros on the reference path)
        const auto st2 = model.fast_stats();
        const uint64_t d_hits = st2.hits - st1.hits, d_miss = st2.misses - st1.misses;
        std::printf("DONE %lld %lld %.1f %.1f %s %llu %llu %zu %llu %llu\n", (long long) produced,
                    (long long) prompt.size(), prompt_ms, decode_ms, finish,
                    (unsigned long long) (model.spec_hits_ - hits0), (unsigned long long) (model.spec_steps_ - spec0),
                    reuse, (unsigned long long) d_hits, (unsigned long long) (d_hits + d_miss));
        std::fflush(stdout);
        if (pause_req.load() && std::strcmp(finish, "cancel") == 0) pause_snapshot(prompt, emitted, pause_keep.load());
        // this machine's expert usage, for the next start's warm-up (after DONE: the client is not kept waiting)
        if (model.fast()) model.save_usage();
        save_profile("request");   // and its expert profile, at the same moment (the CPU engine's serve loop)
        if (model.fast() && produced > 0) {
            const double n = (double) produced;
            std::fprintf(stderr,
                         "glm stat: decode %.2f ms/tok (%.2f tok/s) | vram hit %.2f%% | ram fetches %.2f/tok | "
                         "disk %.2f reads/tok in %.2f waits/tok, %.2f ms/tok | l2 %.2f hits/tok, %.2f kept/tok "
                         "(%.2f GB, %lld slots) | "
                         "promotions %.2f/tok | cpu lane %.2f/tok "
                         "in %.2f ms/tok | prompt %.1f ms/tok | vram %lld/%lld ram %lld/%lld\n",
                         decode_ms / n, 1000.0 * n / decode_ms,
                         100.0 * (double) d_hits / (double) std::max<uint64_t>(1, d_hits + d_miss),
                         (double) (st2.ram_hits - st1.ram_hits) / n, (double) (st2.disk_reads - st1.disk_reads) / n,
                         (double) (st2.miss_layers - st1.miss_layers) / n, (st2.disk_ms - st1.disk_ms) / n,
                         (double) (st2.l2_hits - st1.l2_hits) / n, (double) (st2.l2_spills - st1.l2_spills) / n,
                         st2.l2_gb, (long long) st2.l2_slots,
                         (double) (st2.promotions - st1.promotions) / n,
                         (double) (st2.cpu_experts - st1.cpu_experts) / n, (st2.cpu_ms - st1.cpu_ms) / n,
                         prompt_ms / (double) std::max<size_t>(1, prompt.size()), (long long) st2.pool_used,
                         (long long) st2.pool_slots, (long long) st2.ram_used, (long long) st2.ram_slots);
            if (st2.disk_skips > st1.disk_skips)
                std::fprintf(stderr, "glm skip: %.2f disk-only experts/tok left out (MNTQ_GLM_DISK_SKIP_W / _FROM)\n",
                             (double) (st2.disk_skips - st1.disk_skips) / n);
            if (model.spec_steps_ > spec0)
                std::fprintf(stderr, "glm spec: %llu of %llu drafts accepted (%.1f%%)\n",
                             (unsigned long long) (model.spec_hits_ - hits0),
                             (unsigned long long) (model.spec_steps_ - spec0),
                             100.0 * (double) (model.spec_hits_ - hits0) / (double) (model.spec_steps_ - spec0));
            if (!follow_ids.empty())
                std::fprintf(stderr, "glm follow: %zu tokens of the continuation decoded, %zu of them differ from the "
                                     "model's own pick\n", model.follow_used(), model.follow_differ());
            if (model.kv_resident() > 0) {
                // KV streaming, cumulative over the process: the blocks the decode's selections named, and those
                // read from RAM (every part summed)
                const auto kv = model.kv_stream_stats();
                std::fprintf(stderr, "glm kv: KV streaming: %.2f%% of %llu block reads hit VRAM, %.1f MiB read from RAM%s\n",
                             kv.lookups ? 100.0 * (double) (kv.lookups - kv.misses) / (double) kv.lookups : 100.0,
                             (unsigned long long) kv.lookups,
                             (double) kv.misses * kv.block_bytes / 1048576.0,
                             kv.overflow ? " - OVERFLOW (too few resident positions)" : "");
            }
        }
        model.set_follow({});
        // STRATA_GLM_SPEC_FOLLOW_SAVE: this request's decoded ids, the continuation another run can follow
        if (follow_save != nullptr && !emitted.empty()) {
            const std::string tmp = std::string(follow_save) + ".tmp";
            {
                std::ofstream f(tmp, std::ios::trunc);
                for (size_t i = 0; i < emitted.size(); ++i) f << (i ? "," : "") << emitted[i];
                f << "\n";
            }
            std::error_code ec;
            std::filesystem::rename(tmp, follow_save, ec);
            if (ec)
                std::fprintf(stderr, "glm follow: could not write %s: %s\n", follow_save, ec.message().c_str());
            else
                std::fprintf(stderr, "glm follow: %zu decoded ids written to %s (MNTQ_GLM_SPEC_FOLLOW_SAVE)\n",
                             emitted.size(), follow_save);
        }
        return 0;
    };

    // ---- SEVERAL CONVERSATIONS AT ONCE (serve, STRATA_GLM_SEQS=<n> > 1).  GEN lines carry rid=<id>, and every line
    // a request causes carries it after its keyword (T <rid> <id>, PP <rid> ..., DONE <rid> ..., ERR <rid> ...);
    // STOP <rid> and PAUSE <rid> [keep] end one request, STOP alone all of them.  Each request runs in one of the n
    // sequence states, a CONTEXT: an idle context whose snapshot the prompt extends is taken as it stands (nothing
    // read, nothing loaded), else the least recently used idle one, whose conversation goes to a slot first.  A
    // request alone decodes through the speculative path (the fastest for one); as soon as a second one comes, both go
    // through the pipelined decode (Glm5Model::multi_issue), each card of the split on a different conversation.
    const bool multi = o.serve && model.fast() && model.seq_count() > 1;
    if (multi && !follow_ids.empty()) {
        std::fprintf(stderr, "glm follow: not used with MNTQ_GLM_SEQS=%d - one conversation at a time only\n",
                     model.seq_count());
        follow_ids.clear();
    }
    // STRATA_GLM_MULTI_MTP=<drafts>: the running requests' batched steps carry verify windows - each one's last token
    // and the NextN block's drafts after it (Glm5Model::mtpw_*, strata/core/mtp_rows.hpp)
    const bool mtp_rows = multi && model.mtpw_ok();
    if (multi && strata::core::Glm5Model::multi_mtp_setting() > 0 && !mtp_rows)
        std::fprintf(stderr, "glm multi mtp: MNTQ_GLM_MULTI_MTP is set but not used here - it needs MNTQ_GLM_SPLIT_ROWS "
                             "on a split (or one GPU), the NextN block loaded (no MNTQ_GLM_NO_MTP) and no --dflash\n");
    if (mtp_rows)
        std::fprintf(stderr, "glm multi mtp: the running requests verify up to %d drafts each in their batched steps "
                             "(%d rows a group)\n", strata::core::Glm5Model::multi_mtp_setting(),
                     strata::core::Glm5Model::rows_max());
    if (multi && model.dflash_ready())
        std::fprintf(stderr, "glm dflash: not used with MNTQ_GLM_SEQS=%d - the several-conversation scheduler decodes "
                             "without it (and without the MTP block, which --dflash leaves unloaded)\n",
                     model.seq_count());
    struct Ctx {   // a context's driver-side state while another one is bound (the bound one's is in the globals)
        std::vector<int32_t> snap_tokens;
        uint64_t snap_img_hash = kNoImages;
        bool snap_in_slot = false;
        std::vector<Ckpt> ckpts;   // its checkpoints (STRATA_GLM_MULTI_CKPTS): the model's slots from c * ckpt_max on
        uint64_t used = 0;
        bool busy = false;
    };
    std::vector<Ctx> ctxs((size_t) model.seq_count());
    int cur_ctx = 0;
    uint64_t ctx_clock = 0;
    const auto bind_ctx = [&](int c) {
        if (c != cur_ctx) {
            Ctx& was = ctxs[(size_t) cur_ctx];
            was.snap_tokens = std::move(snap_tokens);
            was.snap_img_hash = snap_img_hash;
            was.snap_in_slot = snap_in_slot;
            was.ckpts = std::move(ckpts);
            Ctx& now = ctxs[(size_t) c];
            snap_tokens = std::move(now.snap_tokens);
            now.snap_tokens.clear();
            snap_img_hash = now.snap_img_hash;
            snap_in_slot = now.snap_in_slot;
            ckpts = std::move(now.ckpts);
            now.ckpts.clear();
            cur_ctx = c;
        }
        ckpt_base = c * ckpt_max;   // (one conversation, or none kept: 0)
        model.seq_bind_all(c);   // (the pipelined decode binds the model's sequences itself)
    };
    struct Gen {
        int rid = -1, ctx = 0;
        strata::kernels::SamplerParams sp;
        int64_t max_new = 0, produced = 0;
        std::vector<int32_t> prompt, emitted;
        std::vector<int32_t> pen;   // the penalties' history (sp.host_history): the prompt, then every token written
        bool in_think = false;
        int64_t think_budget = 0;
        int32_t think_end = -1;
        std::vector<int> hist;   // the loop guard's window
        bool in_arg = false;
        int guard = 0;
        int32_t force = -1;      // the next token instead of the sampled one (the thinking budget, the loop guard)
        int32_t pending = -1;    // written, not fed yet
        bool ready = false;      // just admitted: the first sample's logits are on the tail
        bool inflight = false, done = false, pause = false, keep = false;
        const char* finish = "length";
        size_t reuse = 0;
        std::chrono::steady_clock::time_point t0, t1;
        uint64_t spec_steps0 = 0, spec_hits0 = 0;
        strata::core::Glm5Model::FastStats st1;
        // STRATA_GLM_MULTI_MTP: the NextN block's drafts for the positions after `pending` (made at position
        // draft_at after draft_tok: stale once either moved), and this request's verify statistics
        std::vector<int32_t> drafts;
        int64_t draft_at = -1;
        int32_t draft_tok = -1;
        uint64_t mtp_steps = 0, mtp_drafts = 0, mtp_acc = 0;
    };
    std::vector<std::unique_ptr<Gen>> gens;
    std::deque<Gen*> flight;     // issued, oldest first
    std::deque<int> flight_groups;   // split rows: the sizes of the issued groups, oldest first
    // a request no idle context can hold yet (its prompt needs the large first context, which is busy): it waits
    // here with what its GEN line said, and is admitted when one frees
    struct Pending {
        int rid;
        std::vector<int64_t> ids;
        int64_t max_new;
        strata::kernels::SamplerParams rq;
        int64_t think_budget;
        int32_t think_end;
        std::vector<int64_t> img_pos;
        std::vector<float> img_rows;
        std::vector<std::pair<int32_t, float>> bias;
    };
    std::deque<Pending> pending;
    // the room a context must leave for the answer (at most what the request asked for): a long prompt goes to a
    // context with this much left after it, and its max tokens are cut to that context
    static const int64_t multi_room = (int64_t) env_num("STRATA_GLM_MULTI_ROOM", 16384);
    static const int multi_boundary_every = (int) env_num("STRATA_GLM_MULTI_BOUNDARY", 32);
    static const bool multi_spec = env_num("STRATA_GLM_MULTI_SPEC", 1) != 0;
    static const int split_rows = strata::core::Glm5Model::split_rows_setting();
    // STRATA_GLM_EVEN_GROUPS=1: the split's groups cut evenly from all the running requests, two at least, instead of
    // k at a time (strata/core/split_groups.hpp): k 4 no longer makes one group - and idle GPUs - at 4 requests or fewer
    static const bool even_groups = env_num("STRATA_GLM_EVEN_GROUPS", 0) != 0;
    // Reuse split-row scheduler buffers; allocating vectors for each decode group defeats part of the batching gain.
    std::vector<Gen*> split_group;
    std::vector<int> split_seqs;
    std::vector<int32_t> split_toks;
    std::vector<strata::kernels::SamplerParams> split_sps;
    if (split_rows > 0) {
        const size_t cap = (size_t) split_rows;
        split_group.reserve(cap);
        split_seqs.reserve(cap);
        split_toks.reserve(cap);
        split_sps.reserve(cap);
    }
    int since_boundary = 0;
    uint64_t multi_n = 0;        // tokens since the engine last had nothing to do (the STAT lines' rate)
    std::chrono::steady_clock::time_point multi_t1;
    strata::core::Glm5Model::FastStats multi_st1;
    uint64_t multi_spec0 = 0, multi_hits0 = 0, multi_mtp_acc = 0, multi_mtp_off = 0;   // (the drafts since then, for the STAT lines)
    const auto input_pending = [&]() -> bool {
        std::lock_guard<std::mutex> lk(in_mu);
        return !in_lines.empty() || quit_req.load();
    };
    const auto try_line = [&](std::string& out) -> bool {
        std::lock_guard<std::mutex> lk(in_mu);
        if (in_lines.empty()) return false;
        out = std::move(in_lines.front());
        in_lines.pop_front();
        return true;
    };
    // one written token of a request: its T line, the loop guard and the thinking budget (as run_request's
    // on_token), the stop conditions.  false: the request ends here (g.finish says why)
    const auto gen_token = [&](Gen& g, int tok) -> bool {
        std::printf("T %d %d\n", g.rid, tok);
        ++g.produced;
        ++multi_n;
        g.emitted.push_back((int32_t) tok);
        if (g.sp.host_history != nullptr) g.pen.push_back((int32_t) tok);
        strata::core::progress_at("decode: after token", g.produced);
        strata::core::progress_beat();
        g.hist.push_back(tok);
        const auto looping = [&](int w) -> int {
            const int n = (int) g.hist.size();
            if (w <= 0 || n < w) return 0;
            for (int per = 1; per <= 32 && per < w / 4; ++per) {
                bool rep = true;
                for (int i = n - w + per; i < n && rep; ++i) rep = g.hist[(size_t) i] == g.hist[(size_t) (i - per)];
                if (rep) return per;
            }
            return 0;
        };
        static const int loop_w_think = (int) env_num("STRATA_GLM_LOOP_THINK", 256);
        static const int loop_w_answer = (int) env_num("STRATA_GLM_LOOP_ANSWER", 1024);
        if (g.in_think && tok != g.think_end) {
            if (const int per = looping(loop_w_think)) {
                g.force = g.think_end;
                g.in_think = false;
                char m[200];
                std::snprintf(m, sizeof m, "thinking was repeating a %d-token pattern (%d tokens in): closed, "
                              "answering", per, (int) g.produced);
                std::fprintf(stderr, "glm loop guard: %s\n", m);
                std::printf("NOTE %s\n", m);
                g.hist.clear();
            }
        } else if (!g.in_think) {
            constexpr int kArgValue = 154849, kArgValueEnd = 154850, kUser = 154827;
            if (tok == kArgValue) g.in_arg = true;
            if (tok == kArgValueEnd) g.in_arg = false;
            if (const int per = looping(loop_w_answer)) {
                char m[240];
                if (g.guard == 0) {
                    g.force = g.in_arg ? kArgValueEnd : kUser;
                    std::snprintf(m, sizeof m, "the answer was repeating a %d-token pattern (%d tokens in): %s", per,
                                  (int) g.produced, g.in_arg ? "the tool call's argument was closed there"
                                                             : "the turn was ended there");
                } else {
                    std::snprintf(m, sizeof m, "the answer kept repeating a %d-token pattern (%d tokens in): ended",
                                  per, (int) g.produced);
                }
                std::fprintf(stderr, "glm loop guard: %s\n", m);
                std::printf("NOTE %s\n", m);
                g.hist.clear();
                if (g.guard++ > 0) {
                    g.finish = "length";
                    return false;
                }
            }
        }
        if (g.in_think && (tok == g.think_end || g.produced >= g.think_budget || wrap_req.load())) {
            if (tok != g.think_end) g.force = g.think_end;
            g.in_think = false;
            g.hist.clear();
        }
        if (multi_n % 8 == 0) {   // the Monitor's live counters, over everything decoded since the engine was idle
            const auto sn = model.fast_stats();
            const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - multi_t1).count();
            const double n = (double) std::max<uint64_t>(1, multi_n);
            const uint64_t h = sn.hits - multi_st1.hits, m = sn.misses - multi_st1.misses;
            std::printf("STAT tok_s=%.2f ms_tok=%.2f vram_hit=%.4f ram_fetch=%.3f disk=%.3f promo=%.3f "
                        "vram_used=%lld vram_slots=%lld ram_used=%lld ram_slots=%lld ram_gb=%.1f vram_gb=%.1f "
                        "disk_gb=%.1f draft_acc=%llu draft_off=%llu active=%zu\n",
                        n / std::max(1e-9, el), 1000.0 * el / n, (double) h / (double) std::max<uint64_t>(1, h + m),
                        (double) (sn.ram_hits - multi_st1.ram_hits) / n,
                        (double) (sn.disk_reads - multi_st1.disk_reads) / n,
                        (double) (sn.promotions - multi_st1.promotions) / n, (long long) sn.pool_used,
                        (long long) sn.pool_slots, (long long) sn.ram_used, (long long) sn.ram_slots, sn.ram_gb,
                        sn.pool_gb, std::max(0.0, sn.all_gb - sn.pool_gb - sn.ram_gb),
                        (unsigned long long) (model.spec_hits_ - multi_hits0 + multi_mtp_acc),
                        (unsigned long long) (model.spec_steps_ - multi_spec0 + multi_mtp_off), gens.size());
        }
        for (const int64_t e : eos)
            if (e == tok && stop_on_eos) {
                g.finish = "stop";
                return false;
            }
        {
            std::lock_guard<std::mutex> lk(ctl_mu);
            const auto it = ctl.find(g.rid);
            if (it != ctl.end()) {
                g.pause = it->second >= 2;
                g.keep = it->second == 3;
                ctl.erase(it);
                g.finish = "cancel";
                return false;
            }
        }
        if (quit_req.load() || (stop_req.load() && gens.size() <= 1)) {
            g.finish = "cancel";
            return false;
        }
        return g.produced < g.max_new;
    };
    // the PAUSE snapshots a read's gaps kept back (STRATA_GLM_PREFILL_GAPS): taken once no prompt is being read and no
    // request waits for its first token (the tail's logits are its own until then), their contexts idle again
    const auto flush_pauses = [&] {
        for (const auto& d : deferred_pauses) {
            bind_ctx(d.ctx);
            pause_snapshot(d.prompt, d.emitted, d.keep);
            ctxs[(size_t) d.ctx].busy = false;
        }
        deferred_pauses.clear();
    };
    // a request's end: its DONE line (the engine's counters over its lifetime are shared with the others running
    // meanwhile), the paused state kept, its context idle again
    const auto gen_finish = [&](Gen& g) {
        const auto t2 = std::chrono::steady_clock::now();
        const double prompt_ms = std::chrono::duration<double, std::milli>(g.t1 - g.t0).count();
        const double decode_ms = std::chrono::duration<double, std::milli>(t2 - g.t1).count();
        const auto st2 = model.fast_stats();
        const uint64_t d_hits = st2.hits - g.st1.hits, d_miss = st2.misses - g.st1.misses;
        std::printf("DONE %d %lld %lld %.1f %.1f %s %llu %llu %zu %llu %llu\n", g.rid, (long long) g.produced,
                    (long long) g.prompt.size(), prompt_ms, decode_ms, g.finish,
                    (unsigned long long) (model.spec_hits_ - g.spec_hits0 + g.mtp_acc),
                    (unsigned long long) (model.spec_steps_ - g.spec_steps0 + g.mtp_drafts), g.reuse,
                    (unsigned long long) d_hits, (unsigned long long) (d_hits + d_miss));
        if (mtp_rows && g.mtp_steps > 0)
            std::fprintf(stderr, "glm multi mtp: request %d: %llu of %llu drafts accepted (%.1f%%) in %llu verify steps, "
                                 "%.2f tokens a step\n", g.rid, (unsigned long long) g.mtp_acc,
                         (unsigned long long) g.mtp_drafts,
                         100.0 * (double) g.mtp_acc / (double) std::max<uint64_t>(1, g.mtp_drafts),
                         (unsigned long long) g.mtp_steps,
                         (double) (g.mtp_steps + g.mtp_acc) / (double) g.mtp_steps);
        bool deferred = false;
        if (g.pause && std::strcmp(g.finish, "cancel") == 0) {
            if (in_read_gap) {   // (another context's prompt is being read and stays bound: the snapshot after it)
                deferred_pauses.push_back({g.ctx, g.prompt, g.emitted, g.keep});
                deferred = true;
            } else {
                bind_ctx(g.ctx);
                pause_snapshot(g.prompt, g.emitted, g.keep);
            }
        }
        if (g.produced > 0)
            std::fprintf(stderr, "glm multi: request %d done (%s): %lld tokens in %.1f s (%.1f tok/s), %zu running\n",
                         g.rid, g.finish, (long long) g.produced, decode_ms / 1000.0,
                         1000.0 * (double) g.produced / std::max(1.0, decode_ms), gens.size() - 1);
        {
            std::lock_guard<std::mutex> lk(ctl_mu);
            ctl.erase(g.rid);
        }
        ctxs[(size_t) g.ctx].busy = deferred;   // (a deferred snapshot: busy until flush_pauses)
        ctxs[(size_t) g.ctx].used = ++ctx_clock;
        save_profile("request");   // this request's end (DONE already out), as the serial path saves after each one
        g.done = true;
    };
    const auto gen_sweep = [&] {
        gens.erase(std::remove_if(gens.begin(), gens.end(), [](const std::unique_ptr<Gen>& p) { return p->done; }),
                   gens.end());
        if (gens.empty()) {
            // (a prompt being read between decode steps keeps a STOP for all: its read ends too)
            if (admitting_rid.load() >= 0 && stop_req.load()) admit_stop.store(true);
            stop_req.store(false);
            // this machine's expert usage, for the next start's warm-up (not inside a prompt's read)
            if (model.fast() && !in_read_gap) model.save_usage();
            if (!deferred_pauses.empty() && !in_read_gap && admitting_rid.load() < 0) flush_pauses();
        }
    };
    // the token a request takes after one came back: forced, else as sampled
    const auto gen_took = [&](Gen& g, int tok) {
        if (g.force >= 0) {
            tok = g.force;
            g.force = -1;
        }
        if (!gen_token(g, tok)) gen_finish(g);
        else g.pending = tok;
    };
    // STRATA_GLM_MULTI_MTP: the groups of verify windows in flight, oldest first - each past its front (every part but
    // the last), `back` once its last part and head are queued too
    struct WinGroup {
        std::vector<Gen*> g;
        std::vector<int> seqs, counts;
        std::vector<int32_t> toks;
        std::vector<strata::kernels::SamplerParams> sps;
        bool back = false;
    };
    std::deque<WinGroup> wflight;
    const auto win_back = [&](WinGroup& w) -> bool {
        if (w.back) return true;
        w.back = true;
        return model.mtpw_back(w.seqs.data(), w.counts.data(), (int) w.seqs.size(), w.toks.data(), w.sps.data(), err);
    };
    // the oldest group back: its picks; each window's rows written up to the first draft that differs from what was
    // written before it (T lines, the stop conditions, a forced token - gen_took's rules); the commit; then the next
    // windows' drafts - the next group's last part is queued between the drafts and their wait, so the last GPU goes
    // on with it; the requests that ended, ended
    const auto win_take = [&]() -> bool {
        WinGroup w = std::move(wflight.front());
        wflight.pop_front();
        const int n = (int) w.seqs.size();
        int rows = 0;
        for (const int c : w.counts) rows += c;
        std::vector<int32_t> picks((size_t) rows);
        if (!win_back(w) || !model.mtpw_picks(w.seqs.data(), w.counts.data(), n, picks.data(), err)) return false;
        std::vector<int> keep((size_t) n, 1), nd((size_t) n, 0);
        std::vector<int32_t> written, last((size_t) n, -1);
        std::vector<char> ended((size_t) n, 0);
        const int D = strata::core::Glm5Model::multi_mtp_setting();
        for (int i = 0, row = 0; i < n; row += w.counts[(size_t) i], ++i) {
            Gen& g = *w.g[(size_t) i];
            g.inflight = false;
            std::vector<int32_t> wr;
            keep[(size_t) i] = strata::core::mtp_accept(
                w.toks.data() + row, picks.data() + row, w.counts[(size_t) i],
                [&](int, int32_t pick, int32_t& out) {
                    int32_t tok = pick;
                    if (g.force >= 0) {   // (gen_took's: the forced token instead of the pick)
                        tok = g.force;
                        g.force = -1;
                    }
                    out = tok;
                    wr.push_back(tok);
                    g.sp.counter += 1;
                    if (!gen_token(g, tok)) {
                        ended[(size_t) i] = 1;
                        return strata::core::MtpTake::stop;
                    }
                    return g.force >= 0 ? strata::core::MtpTake::forced : strata::core::MtpTake::more;
                });
            const int k = keep[(size_t) i];
            g.mtp_steps += 1;
            g.mtp_drafts += (uint64_t) (w.counts[(size_t) i] - 1);
            g.mtp_acc += (uint64_t) (k - 1);
            multi_mtp_off += (uint64_t) (w.counts[(size_t) i] - 1);
            multi_mtp_acc += (uint64_t) (k - 1);
            for (int t = 0; t + 1 < k; ++t) written.push_back(wr[(size_t) t]);   // (the tokens at p0 + 1 .. p0 + k - 1)
            last[(size_t) i] = wr[(size_t) k - 1];
            g.drafts.clear();
            g.draft_at = -1;
            if (!ended[(size_t) i]) {
                g.pending = last[(size_t) i];
                // the next window's drafts: no more than its tokens left after the pending one and its context's
                // room (draft j's NextN cache entry is at the window's start + j - 1; the position is still this
                // window's start + its rows until the commit below)
                nd[(size_t) i] = (int) std::max<int64_t>(
                    0, std::min<int64_t>({(int64_t) D, g.max_new - g.produced - 1,
                                          model.seq_max_ctx(g.ctx) - 2 -
                                              (model.seq_pos(g.ctx) - w.counts[(size_t) i] + k)}));
            }
        }
        if (!model.mtpw_commit(w.seqs.data(), w.counts.data(), keep.data(), n, err)) return false;
        if (!model.mtpw_draft_queue(w.seqs.data(), keep.data(), n, written.data(), last.data(), nd.data(), err))
            return false;
        if (!wflight.empty() && !win_back(wflight.front())) return false;
        {
            std::vector<int32_t> out((size_t) n * (size_t) std::max(1, D), -1);
            if (!model.mtpw_draft_take(out.data(), err)) return false;
            for (int i = 0; i < n; ++i) {
                Gen& g = *w.g[(size_t) i];
                if (ended[(size_t) i]) continue;
                for (int j = 0; j < D && out[(size_t) i * D + (size_t) j] >= 0; ++j)
                    g.drafts.push_back(out[(size_t) i * D + (size_t) j]);
                g.draft_at = model.seq_pos(g.ctx);
                g.draft_tok = g.pending;
            }
        }
        for (int i = 0; i < n; ++i)
            if (ended[(size_t) i]) gen_finish(*w.g[(size_t) i]);
        since_boundary += n;
        return true;
    };
    // every issued token back (before a prompt, a boundary or the speculative path)
    const auto multi_drain = [&]() -> bool {
        while (!wflight.empty())
            if (!win_take()) return false;
        while (!flight.empty()) {
            Gen& g = *flight.front();
            flight.pop_front();
            const int tok = model.multi_take(g.ctx, err);
            g.inflight = false;
            if (tok < 0) return false;
            gen_took(g, tok);
        }
        flight_groups.clear();
        return true;
    };
    // a just-admitted request's first token, while the tail's logits are still its own
    const auto resolve_ready = [&]() -> bool {
        for (auto& gp : gens) {
            Gen& g = *gp;
            if (!g.ready || g.done) continue;
            bind_ctx(g.ctx);
            const int tok = model.sample_token(g.sp, err);
            g.ready = false;
            if (tok < 0) return false;
            g.sp.counter += 1;
            gen_took(g, model.forced(tok));
        }
        return true;
    };
    // an engine error in the middle: every running request gets it, the sequences are reset
    uint64_t multi_fails = 0;      // (a prompt read between decode steps sees one happen: STRATA_GLM_PREFILL_INTERLEAVE)
    std::string multi_fail_why;
    const auto multi_fail = [&](const std::string& why) {
        ++multi_fails;
        multi_fail_why = why;
        for (auto& gp : gens) {
            if (gp->done) continue;
            if (why.find("non-finite") != std::string::npos)   // the slots it may have come from (drop_if_poisoned)
                for (size_t i = slots.size(); i-- > 0;) {
                    const auto& t = slots[i].tokens;
                    if (t.size() <= gp->prompt.size() && std::equal(t.begin(), t.end(), gp->prompt.begin()))
                        slot_drop(i);
                }
            std::printf("ERR %d %s\n", gp->rid, why.c_str());
            ctxs[(size_t) gp->ctx].busy = false;
            gp->done = true;
        }
        flight.clear();
        flight_groups.clear();
        wflight.clear();
        if (in_read_gap) {   // (a prompt is being read: its call ends first, then gap_reset resets them all)
            gap_failed = true;
            prompt_between_err = "the engine failed while other requests decoded during this prompt's read: " + why;
            gen_sweep();
            return;
        }
        for (const auto& d : deferred_pauses) ctxs[(size_t) d.ctx].busy = false;   // (their states go with the rest)
        deferred_pauses.clear();
        for (int c = 0; c < (int) ctxs.size(); ++c) {
            bind_ctx(c);
            snap_tokens.clear();
            ckpts.clear();   // (the caches they stood on are reset too)
            model.reset();
        }
        gen_sweep();
    };
    // the contexts' reset a failed gap left (STRATA_GLM_PREFILL_GAPS; multi_fail), once the read has ended
    gap_reset = [&] {
        if (!gap_failed) return;
        gap_failed = false;
        for (const auto& d : deferred_pauses) ctxs[(size_t) d.ctx].busy = false;   // (their states go with the rest)
        deferred_pauses.clear();
        for (int c = 0; c < (int) ctxs.size(); ++c) {
            bind_ctx(c);
            snap_tokens.clear();
            ckpts.clear();   // (the caches they stood on are reset too)
            model.reset();
        }
    };
    // the decode steps between two pieces of a prompt being read in context read_ctx (STRATA_GLM_PREFILL_INTERLEAVE;
    // set below, after multi_step): prompt_between's 0 / 1 / 2
    std::function<int(int)> interleave_round;
    // one decode gap of a prompt being read (STRATA_GLM_PREFILL_GAPS; set below, after multi_step): 0 / 1 / 2 as
    // prompt_between's; gap_mark: the read's start, then each gap's end
    std::function<int()> read_gap;
    uint64_t gap_count = 0, gap_tok = 0;
    double gap_ms = 0.0;
    // the last gap's decode round (ms; 0: none yet) - a boundary's gap is due once its budget is half of one
    // (prefill_gap_due; STRATA_GLM_PREFILL_GAP_CREDIT=0: every boundary, as before)
    double gap_round_ms = 0.0;
    static const bool gap_credit = env_num("STRATA_GLM_PREFILL_GAP_CREDIT", 1) != 0;
    const auto gen_admit = [&](int rid, const std::vector<int64_t>& ids, int64_t max_new,
                               const strata::kernels::SamplerParams& rq) {
        if (!multi_drain() || !resolve_ready()) {
            const std::string why = err;
            multi_fail(why);
            std::printf("ERR %d %s\n", rid, why.c_str());   // (this request too: its client would wait forever)
            return;
        }
        if (!deferred_pauses.empty()) flush_pauses();   // (a PAUSE in the last read's gaps: its state, kept first)
        auto g = std::make_unique<Gen>();
        g->rid = rid;
        g->sp = rq;
        g->max_new = max_new;
        g->in_think = req_think_budget > 0 && req_think_end >= 0;
        g->think_budget = req_think_budget;
        g->think_end = req_think_end;
        for (const int64_t t : ids) {
            if (t < 0 || t >= n_vocab) {
                std::printf("ERR %d token %lld out of range [0, %lld)\n", rid, (long long) t, (long long) n_vocab);
                return;
            }
            g->prompt.push_back((int32_t) t);
        }
        if (g->prompt.empty() || max_new <= 0) {
            std::printf("ERR %d empty prompt or max_new\n", rid);
            return;
        }
        if (g->sp.penalty_last_n > 0) {   // its penalties' history (#273; the Gen lives behind a unique_ptr: it stays put)
            g->pen = g->prompt;
            g->sp.host_history = &g->pen;
        }
        // the context: an idle one that holds the prompt and the room after it, and whose snapshot - or one of its
        // conversation checkpoints (STRATA_GLM_MULTI_CKPTS: an edited last message, a cancelled answer sent again
        // without it, an older turn rewritten) - this prompt extends (the longest), else the least recently used of
        // those.  prep_prompt then restores the one it found, as with one conversation.
        const int64_t want = (int64_t) g->prompt.size() + std::min<int64_t>(max_new, multi_room) + 8;
        const auto fits = [&](int c) { return model.seq_max_ctx(c) >= want; };
        int best = -1;
        size_t blen = 0;
        for (int c = 0; c < (int) ctxs.size(); ++c) {
            if (ctxs[(size_t) c].busy || !fits(c)) continue;
            const auto& st = c == cur_ctx ? snap_tokens : ctxs[(size_t) c].snap_tokens;
            const uint64_t hh = c == cur_ctx ? snap_img_hash : ctxs[(size_t) c].snap_img_hash;
            size_t len = 0;
            if (!st.empty() && st.size() < g->prompt.size() && std::equal(st.begin(), st.end(), g->prompt.begin()) &&
                img_hash(st.size()) == hh)
                len = st.size();
            if (ckpt_max > 0 && cur_img_pos.empty()) {   // (checkpoints are kept of text prompts only)
                const std::vector<Ckpt>& cl = c == cur_ctx ? ckpts : ctxs[(size_t) c].ckpts;
                for (const Ckpt& k : cl)
                    if (k.tokens.size() > len && k.tokens.size() < g->prompt.size() &&
                        std::equal(k.tokens.begin(), k.tokens.end(), g->prompt.begin()))
                        len = k.tokens.size();
            }
            if (len > blen) {
                best = c;
                blen = len;
            }
        }
        if (best < 0)
            for (int c = 0; c < (int) ctxs.size(); ++c)
                if (!ctxs[(size_t) c].busy && fits(c) &&
                    (best < 0 || ctxs[(size_t) c].used < ctxs[(size_t) best].used))
                    best = c;
        if (best < 0) {
            bool ever = false;
            for (int c = 0; c < (int) ctxs.size(); ++c) ever = ever || fits(c);
            if (!ever) {
                std::printf("ERR %d prompt (%zu tokens) + room for the answer exceeds every context\n", rid,
                            g->prompt.size());
                return;
            }
            pending.push_back({rid, ids, max_new, rq, req_think_budget, req_think_end, cur_img_pos, cur_img_rows,
                               req_bias});
            std::fprintf(stderr, "glm multi: request %d waits for a context that holds %lld tokens\n", rid,
                         (long long) want);
            return;
        }
        g->max_new = std::min<int64_t>(max_new, model.seq_max_ctx(best) - (int64_t) g->prompt.size() - 8);
        {   // its logit_bias: the table of the context it runs in (no earlier request's sample reads it any more)
            std::string be;
            g->sp.logit_bias = model.logit_bias_table(best, req_bias, be);
            if (!be.empty()) {
                std::printf("ERR %d %s\n", rid, be.c_str());
                return;
            }
        }
        if (gens.empty()) stop_req.store(false);
        {
            std::lock_guard<std::mutex> lk(ctl_mu);
            ctl.erase(rid);
        }
        gap_failed = false;
        bind_ctx(best);
        model.set_image_rows(cur_img_pos, cur_img_rows);
        model.force_next(-1);
        ctxs[(size_t) best].busy = true;
        g->ctx = best;
        tag = std::to_string(rid) + " ";
        // STRATA_GLM_PREFILL_GAPS: the running requests decode at the read's chunk boundaries and between its calls
        // (the split's batched rows: they never bind a context; text prompts only, as interleave)
        const bool use_gaps = read_gaps.percent > 0 && cur_img_pos.empty() && split_rows > 0 && model.split_rows_ok();
        if (read_gaps.percent > 0 && !use_gaps && !gens.empty()) {
            static bool told = false;
            if (!cur_img_pos.empty()) {
                std::fprintf(stderr, "glm multi: request %d's prompt has images: read whole, no decode gaps "
                                     "(MNTQ_GLM_PREFILL_GAPS is for text prompts)\n", rid);
            } else if (!told) {
                told = true;
                std::fprintf(stderr, "glm multi: MNTQ_GLM_PREFILL_GAPS needs a split with MNTQ_GLM_SPLIT_ROWS: off "
                                     "here%s\n", interleave.tokens > 0 ? " (MNTQ_GLM_PREFILL_INTERLEAVE instead)" : "");
            }
        }
        gaps_over = false;
        if (use_gaps) {
            model.prefill_gap_wanted = [&] {
                if (gaps_over ||
                    !std::any_of(gens.begin(), gens.end(), [](const std::unique_ptr<Gen>& p) { return !p->done; }))
                    return false;
                if (!gap_credit) return true;
                const double stage_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gap_mark).count();
                return strata::core::prefill_gap_due(read_gaps, stage_ms, gap_round_ms);
            };
            model.prefill_gap = [&] { return read_gap(); };
            prompt_between = [&] { return read_gap(); };
            read_gap_first = true;
            gap_count = gap_tok = 0;
            gap_ms = 0.0;
        }
        // STRATA_GLM_PREFILL_INTERLEAVE: while other requests decode, the prompt in pieces with their steps between
        // (text prompts only: a prompt's image rows are the driver's globals while it is read)
        if (interleave.tokens > 0 && read_gaps.percent == 0 && !cur_img_pos.empty() && !gens.empty())
            std::fprintf(stderr, "glm multi: request %d's prompt has images: read whole, not in pieces "
                                 "(MNTQ_GLM_PREFILL_INTERLEAVE is for text prompts)\n", rid);
        if (!use_gaps && interleave.tokens > 0 && cur_img_pos.empty()) {
            // (STRATA_GLM_PREFILL_INTERLEAVE_ALWAYS=1, a test: the pieces with nothing decoding too - to compare with
            // the prompt read whole, the decode alone)
            static const bool always = env_num("STRATA_GLM_PREFILL_INTERLEAVE_ALWAYS", 0) != 0;
            prompt_piece = [&]() -> size_t {
                for (const auto& gp : gens)
                    if (!gp->done) return interleave.tokens;
                return always ? interleave.tokens : 0;   // nothing decodes (any more): the rest in one call, as before
            };
            prompt_between = [&, best]() { return interleave_round(best); };
        }
        admit_stop.store(false);
        admitting_rid.store(rid);
        const int rc = prep_prompt(g->prompt, g->reuse, g->finish, g->t0);
        admitting_rid.store(-1);
        prompt_piece = nullptr;
        prompt_between = nullptr;
        model.prefill_gap = nullptr;
        model.prefill_gap_wanted = nullptr;
        read_gap_first = false;
        if (use_gaps && gap_count > 0)
            std::fprintf(stderr, "glm multi: request %d's prompt (%zu tokens) read with %llu decode gaps: %.1f s of "
                                 "decode, %llu tokens for the others (%.1f tok/s there)\n",
                         rid, g->prompt.size(), (unsigned long long) gap_count, gap_ms / 1000.0,
                         (unsigned long long) gap_tok, 1000.0 * (double) gap_tok / std::max(1.0, gap_ms));
        tag.clear();
        if (rc != 0) {
            ctxs[(size_t) best].busy = false;
            admit_stop.store(false);
            std::lock_guard<std::mutex> lk(ctl_mu);   // (a STOP for it that came during its prompt: nothing to stop now)
            ctl.erase(rid);
            return;
        }
        // a STOP <rid> during its prompt (with interleave: admit_stop alone)
        const bool stopped_all = stop_req.exchange(false), stopped_this = admit_stop.exchange(false);
        if (stopped_all || stopped_this) g->finish = "cancel";
        g->t1 = std::chrono::steady_clock::now();
        g->st1 = model.fast_stats();
        g->spec_steps0 = model.spec_steps_;
        g->spec_hits0 = model.spec_hits_;
        if (gens.empty()) {
            multi_n = 0;
            multi_t1 = g->t1;
            multi_st1 = g->st1;
            multi_spec0 = g->spec_steps0;
            multi_hits0 = g->spec_hits0;
            multi_mtp_acc = multi_mtp_off = 0;
        }
        if (std::strcmp(g->finish, "cancel") == 0) {
            gens.push_back(std::move(g));
            gen_finish(*gens.back());
            gen_sweep();
            return;
        }
        g->ready = true;
        gens.push_back(std::move(g));
        if (gens.size() > 1 && !resolve_ready()) multi_fail(err);   // the others decode: its first token now
        if (!deferred_pauses.empty() && gens.size() > 1) flush_pauses();   // (its first token taken: the tail is free)
        gen_sweep();
    };
    // the waiting requests, in order, that an idle context can now hold (a STOP for one ends it unread)
    const auto admit_pending = [&] {
        for (size_t i = 0; i < pending.size();) {
            const Pending& w = pending[i];
            bool stopped = false;
            {
                std::lock_guard<std::mutex> lk(ctl_mu);
                const auto it = ctl.find(w.rid);
                if (it != ctl.end()) {
                    stopped = true;
                    ctl.erase(it);
                }
            }
            if (stopped) {
                std::printf("DONE %d 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", w.rid, w.ids.size());
                pending.erase(pending.begin() + (long) i);
                continue;
            }
            const int64_t want = (int64_t) w.ids.size() + std::min<int64_t>(w.max_new, multi_room) + 8;
            bool free_fit = false;
            for (int c = 0; c < (int) ctxs.size(); ++c)
                free_fit = free_fit || (!ctxs[(size_t) c].busy && model.seq_max_ctx(c) >= want);
            if (!free_fit) {
                ++i;
                continue;
            }
            Pending w2 = std::move(pending[i]);
            pending.erase(pending.begin() + (long) i);
            req_think_budget = w2.think_budget;
            req_think_end = w2.think_end;
            req_bias = std::move(w2.bias);
            cur_img_pos = std::move(w2.img_pos);
            cur_img_rows = std::move(w2.img_rows);
            gen_admit(w2.rid, w2.ids, w2.max_new, w2.rq);
        }
    };
    // one step of the scheduler: a stint of the speculative path for a request alone, else one token back from the
    // pipelined decode (and every request with a token to feed issued first).  Errors end the running requests.
    bool step_no_spec = false;   // (between a prompt's pieces: the speculative stint runs until input comes - not there)
    const auto multi_step = [&] {
        std::vector<float> lg;
        // (a PAUSE in the last read's gaps: its snapshot, once no request waits for its first token)
        if (!deferred_pauses.empty() && !in_read_gap && admitting_rid.load() < 0 &&
            std::none_of(gens.begin(), gens.end(), [](const std::unique_ptr<Gen>& p) { return p->ready && !p->done; }))
            flush_pauses();
        Gen* only = gens.size() == 1 ? gens[0].get() : nullptr;
        if (only != nullptr && !only->inflight && multi_spec && !step_no_spec && model.spec_ready()) {
            Gen& g = *only;
            bind_ctx(g.ctx);
            if (g.pending >= 0) {   // its last token through the token path: the next one's logits on the tail
                if (!model.forward({g.pending}, lg, err)) {
                    multi_fail(err);
                    return;
                }
                g.pending = -1;
            }
            g.ready = false;
            model.force_next(g.force);
            g.force = -1;
            int32_t last = -1, forced_unused = -1;
            bool interrupted = false;
            int64_t n_spec = 0;
            const bool ok = model.decode_spec(g.sp, g.max_new - g.produced, [&](int tok) {
                forced_unused = -1;   // a force handed over is consumed by the token that comes next
                last = tok;
                if (!gen_token(g, tok)) return false;
                if (g.force >= 0) {
                    model.force_next(g.force);
                    forced_unused = g.force;
                    g.force = -1;
                }
                if (input_pending()) {
                    interrupted = true;
                    return false;
                }
                return true;
            }, n_spec, err);
            if (forced_unused >= 0) {   // handed over, never taken: it stays the request's
                g.force = forced_unused;
                model.force_next(-1);
            }
            if (!ok) {
                multi_fail(err);
                return;
            }
            // not interrupted by input: decode_spec ended the request (a stop, its budget, the context)
            if (interrupted) g.pending = last;
            else gen_finish(g);
            gen_sweep();
            return;
        }
        // a request admitted alone that the speculative path does not take: its first token, from its prompt's logits
        if (!resolve_ready()) {
            multi_fail(err);
            return;
        }
        // STRATA_GLM_MULTI_MTP: the ready requests' windows (their last token and the drafts made for the positions
        // after it) in groups as the split's batched rows take them, each group through every part but the last;
        // then the oldest group back (win_take) - its last part queued now if it was not
        // (STRATA_GLM_MULTI_MTP_MAX, 4: the windows only while that many requests or fewer run - with more, every
        // GPU is already busy and a window's rows cost about what the tokens they save cost; 0: always. Switching
        // drains what the other way has in flight)
        static const int mtp_max = (int) env_num("STRATA_GLM_MULTI_MTP_MAX", 4);
        int n_run = 0;
        for (auto& gp : gens) n_run += !gp->done;
        const bool use_win = mtp_rows && (mtp_max <= 0 || n_run <= mtp_max);
        if ((use_win && !flight.empty()) || (!use_win && !wflight.empty())) {
            if (!multi_drain()) {
                multi_fail(err);
                return;
            }
            gen_sweep();
            return;
        }
        if (use_win) {
            int ready = 0, active = 0;
            for (auto& gp : gens) {
                if (gp->done) continue;
                ready += !gp->inflight && gp->pending >= 0;
                active += gp->inflight || gp->pending >= 0;
            }
            const int k = std::max(1, split_rows > 0 ? split_rows : model.seq_count());
            const std::vector<int> sizes = strata::core::split_groups(ready, active, k, even_groups);
            std::vector<Gen*> rdy;
            for (auto& gp : gens)
                if (!gp->done && !gp->inflight && gp->pending >= 0) rdy.push_back(gp.get());
            size_t at = 0;
            for (const int gs : sizes) {
                WinGroup w;
                for (int j = 0; j < gs && at < rdy.size(); ++j) w.g.push_back(rdy[at++]);
                for (Gen* gp : w.g) {
                    const int64_t pos = model.seq_pos(gp->ctx);
                    const int d = gp->draft_at == pos && gp->draft_tok == gp->pending ? (int) gp->drafts.size() : 0;
                    w.seqs.push_back(gp->ctx);
                    w.counts.push_back(strata::core::mtp_rows_count(d, gp->max_new - gp->produced,
                                                                    model.seq_max_ctx(gp->ctx) - 1 - pos));
                    w.sps.push_back(gp->sp);
                }
                strata::core::mtp_rows_fit(w.counts, strata::core::Glm5Model::rows_max());
                for (size_t j = 0; j < w.g.size(); ++j) {
                    w.toks.push_back(w.g[j]->pending);
                    for (int t = 1; t < w.counts[j]; ++t) w.toks.push_back(w.g[j]->drafts[(size_t) t - 1]);
                }
                if (w.g.empty()) continue;
                if (!model.mtpw_front(w.seqs.data(), w.counts.data(), (int) w.seqs.size(), w.toks.data(), err)) {
                    multi_fail(err);
                    return;
                }
                for (Gen* gp : w.g) gp->inflight = true;
                wflight.push_back(std::move(w));
            }
            if (wflight.empty()) {
                gen_sweep();
                return;
            }
            if (!win_take()) {
                multi_fail(err);
                return;
            }
            if (multi_boundary_every > 0 &&
                since_boundary >= multi_boundary_every * (int) std::max<size_t>(1, gens.size())) {
                since_boundary = 0;
                if (!multi_drain() || !model.multi_boundary(err)) {
                    multi_fail(err);
                    return;
                }
            }
            gen_sweep();
            return;
        }
        // ONE GPU: every request with a token to feed goes through one step together, each weight read once for all
        if (model.rows_ok()) {
            std::vector<Gen*> rg;
            std::vector<int> seqs, out;
            std::vector<int32_t> toks;
            std::vector<strata::kernels::SamplerParams> sps;
            for (auto& gp : gens)
                if (!gp->done && gp->pending >= 0 && (int) rg.size() < strata::core::Glm5Model::rows_max()) {
                    rg.push_back(gp.get());
                    seqs.push_back(gp->ctx);
                    toks.push_back(gp->pending);
                    sps.push_back(gp->sp);
                }
            if (!rg.empty()) {
                out.resize(rg.size());
                if (!model.multi_rows(seqs.data(), toks.data(), sps.data(), (int) rg.size(), out.data(), err)) {
                    multi_fail(err);
                    return;
                }
                for (size_t i = 0; i < rg.size(); ++i) {   // (the step keeps the tiers' boundary itself)
                    Gen& g = *rg[i];
                    g.sp.counter += 1;
                    g.pending = -1;
                    gen_took(g, out[i]);
                }
            }
            gen_sweep();
            return;
        }
        if (split_rows > 0 && model.split_rows_ok()) {
            split_group.clear();
            const auto issue = [&]() -> bool {          // one batched step of the gathered group
                if (split_group.empty()) return true;
                split_seqs.clear();
                split_toks.clear();
                split_sps.clear();
                for (Gen* gp : split_group) {
                    split_seqs.push_back(gp->ctx);
                    split_toks.push_back(gp->pending);
                    split_sps.push_back(gp->sp);
                }
                if (!model.multi_issue_rows(split_seqs.data(), split_toks.data(), split_sps.data(),
                                           (int) split_group.size(), err))
                    return false;
                for (Gen* gp : split_group) {
                    gp->sp.counter += 1;
                    gp->pending = -1;
                    gp->inflight = true;
                    flight.push_back(gp);
                }
                flight_groups.push_back((int) split_group.size());
                split_group.clear();
                return true;
            };
            int ready = 0, active = 0;
            for (auto& gp : gens) {
                if (gp->done) continue;
                ready += !gp->inflight && gp->pending >= 0;
                active += gp->inflight || gp->pending >= 0;
            }
            const std::vector<int> sizes = strata::core::split_groups(ready, active, split_rows, even_groups);
            size_t gi = 0;
            for (auto& gp : gens) {
                if (gp->done || gp->inflight || gp->pending < 0) continue;
                split_group.push_back(gp.get());
                if (gi < sizes.size() && (int) split_group.size() == sizes[gi]) {
                    ++gi;
                    if (!issue()) { multi_fail(err); return; }
                }
            }
            if (!issue()) { multi_fail(err); return; }
            if (flight.empty()) { gen_sweep(); return; }
            const int k = flight_groups.front();   // the oldest group, all of it
            flight_groups.pop_front();
            for (int j = 0; j < k; ++j) {
                Gen& g = *flight.front();
                flight.pop_front();
                const int tok = model.multi_take(g.ctx, err);
                g.inflight = false;
                if (tok < 0) { multi_fail(err); return; }
                gen_took(g, tok);
            }
            since_boundary += k;
            if (multi_boundary_every > 0 && !in_read_gap &&
                since_boundary >= multi_boundary_every * (int) std::max<size_t>(1, gens.size())) {
                since_boundary = 0;
                if (!multi_drain() || !model.multi_boundary(err)) { multi_fail(err); return; }
            }
            gen_sweep();
            return;
        }
        for (auto& gp : gens) {
            Gen& g = *gp;
            if (g.done || g.inflight || g.pending < 0) continue;
            if (!model.multi_issue(g.ctx, g.pending, g.sp, err)) {
                multi_fail(err);
                return;
            }
            g.sp.counter += 1;
            g.pending = -1;
            g.inflight = true;
            flight.push_back(&g);
        }
        if (flight.empty()) {
            gen_sweep();
            return;
        }
        Gen& g = *flight.front();
        flight.pop_front();
        const int tok = model.multi_take(g.ctx, err);
        g.inflight = false;
        if (tok < 0) {
            multi_fail(err);
            return;
        }
        gen_took(g, tok);
        if (multi_boundary_every > 0 && ++since_boundary >= multi_boundary_every * (int) std::max<size_t>(1, gens.size())) {
            since_boundary = 0;
            if (!multi_drain() || !model.multi_boundary(err)) {
                multi_fail(err);
                return;
            }
        }
        gen_sweep();
    };

    // Between two pieces of a prompt being read (STRATA_GLM_PREFILL_INTERLEAVE): `rounds` rounds of the scheduler's own
    // steps - each until every request running at its start has a token more (or ended) - then every issued token back
    // (the prompt path needs the GPUs to itself) and the reading context bound again.  The steps are multi_step's, so
    // a request that ends meanwhile ends as it would (DONE, its pause snapshot), and a STOP for one ends it; an engine
    // error fails them all (multi_fail resets every context, the one being read too).  The new prompt's own STOP is
    // admit_stop.  0: go on, 1: the read was stopped, 2: failed (prompt_between_err).
    interleave_round = [&](int read_ctx) -> int {
        if (read_stopped()) return 1;
        if (gens.empty()) return 0;   // (nothing decodes: no sweep either - an empty one clears stop_req)
        const uint64_t fails0 = multi_fails;
        const auto failed = [&] {
            prompt_between_err = "the engine failed while other requests decoded between this prompt's pieces: " +
                                 multi_fail_why;
            return 2;
        };
        step_no_spec = true;
        for (int r = 0; r < interleave.rounds && !gens.empty(); ++r) {
            std::map<int, int64_t> want;   // rid -> the produced count that ends this round for it
            for (const auto& gp : gens)
                if (!gp->done) want[gp->rid] = gp->produced + 1;
            // (bounded: a step takes one token back at least while any request runs)
            for (int it = 0; it < 4 * (int) want.size() + 8 && !want.empty(); ++it) {
                multi_step();
                if (multi_fails != fails0) {
                    step_no_spec = false;
                    return failed();
                }
                for (auto w = want.begin(); w != want.end();) {
                    const Gen* g = nullptr;
                    for (const auto& gp : gens)
                        if (gp->rid == w->first) g = gp.get();
                    w = g == nullptr || g->done || g->produced >= w->second ? want.erase(w) : std::next(w);
                }
            }
        }
        step_no_spec = false;
        if (!multi_drain()) {
            multi_fail(err);
            return failed();
        }
        if (std::any_of(gens.begin(), gens.end(), [](const std::unique_ptr<Gen>& p) { return p->done; })) gen_sweep();
        bind_ctx(read_ctx);
        return read_stopped() ? 1 : 0;
    };

    // One decode gap of a prompt's read (STRATA_GLM_PREFILL_GAPS): at a chunk boundary inside a prompt-path call (every
    // part idle, the pool's tail lent; Glm5Model::prefill_gap) or between two of its calls.  The running requests' own
    // steps (multi_step's: the split's batched rows, which never bind a context) in rounds - each until every request
    // running at its start has a token more or ended - for percent / (100 - percent) of the time the read ran since
    // the last gap (one round at least), then every issued token back: the read goes on with the GPUs to itself.  No
    // tier boundary runs in it (in_read_gap), a request that ends meanwhile ends as it would (a PAUSE's snapshot after
    // the read: deferred_pauses), a STOP for one ends it; an engine error fails them all, the contexts' reset waits
    // for the read's end (gap_reset).  A gap that overruns <max gap ms> (its one round can, where experts stream) ends
    // the gaps of this read (gaps_over).  0: go on, 1: the read was stopped, 2: failed (prompt_between_err).
    read_gap = [&]() -> int {
        if (read_stopped()) return 1;
        const auto t_in = std::chrono::steady_clock::now();
        const double stage_ms = std::chrono::duration<double, std::milli>(t_in - gap_mark).count();
        if (gens.empty() || gaps_over) {
            gap_mark = t_in;
            return 0;
        }
        const double budget = strata::core::prefill_gap_budget_ms(read_gaps, stage_ms);
        const uint64_t fails0 = multi_fails, n0 = multi_n;
        in_read_gap = true;
        step_no_spec = true;
        int rounds = 0;
        for (bool first = true; !gens.empty() && multi_fails == fails0; first = false) {
            if (!first && std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_in).count() >=
                              budget)
                break;
            ++rounds;
            std::map<int, int64_t> want;   // rid -> the produced count that ends this round for it
            for (const auto& gp : gens)
                if (!gp->done) want[gp->rid] = gp->produced + 1;
            if (want.empty()) break;   // (every request ended: nothing to decode)
            for (int it = 0; it < 4 * (int) want.size() + 8 && !want.empty() && multi_fails == fails0; ++it) {
                multi_step();
                for (auto w = want.begin(); w != want.end();) {
                    const Gen* g = nullptr;
                    for (const auto& gp : gens)
                        if (gp->rid == w->first) g = gp.get();
                    w = g == nullptr || g->done || g->produced >= w->second ? want.erase(w) : std::next(w);
                }
            }
        }
        if (multi_fails == fails0 && !multi_drain()) multi_fail(err);
        step_no_spec = false;
        in_read_gap = false;
        gap_mark = std::chrono::steady_clock::now();
        ++gap_count;
        gap_tok += multi_n - n0;
        const double this_ms = std::chrono::duration<double, std::milli>(gap_mark - t_in).count();
        gap_ms += this_ms;
        if (rounds > 0) gap_round_ms = this_ms / rounds;   // (the drain's share too: a gap costs it once)
        if (this_ms > read_gaps.max_ms && !gaps_over) {
            // (a round is one token for every running request, whatever the budget: where their experts stream from
            // RAM or disk inside the loan it can take far longer than the stage - the rest of this read has no gaps)
            gaps_over = true;
            std::fprintf(stderr, "glm multi: a decode gap took %.0f ms (more than %.0f): no more gaps in this read\n",
                         this_ms, read_gaps.max_ms);
        }
        if (multi_fails != fails0) return 2;
        if (std::any_of(gens.begin(), gens.end(), [](const std::unique_ptr<Gen>& p) { return p->done; })) gen_sweep();
        return read_stopped() ? 1 : 0;
    };

    // STRATA_GLM_MULTI_BENCH=<n>,<prompt>,<gen>[,<boundary rounds>] (needs STRATA_GLM_SEQS >= n): n synthetic
    // prompts of <prompt> tokens, then <gen> greedy tokens each - sequence 0 alone through the token path first (the
    // reference), then all n through the selected together, split-rows or pipelined path; prints both rates and whether
    // same tokens both ways.
    if (const char* mb = getenv("STRATA_GLM_MULTI_BENCH")) {
        int n = 2, L = 512, G = 256, K = 32, same_prompt = 0;
        std::sscanf(mb, "%d,%d,%d,%d,%d", &n, &L, &G, &K, &same_prompt);
        if (n > model.seq_count() || n < 1 || L < 2 || G < 2) {
            std::fprintf(stderr, "multi bench: %d sequences asked, %d states (MNTQ_GLM_SEQS)\n", n, model.seq_count());
            return 2;
        }
        model.set_host_logits(false);
        strata::kernels::SamplerParams g0 = sp;
        g0.greedy = true;
        std::vector<std::vector<int32_t>> prompts((size_t) n);
        uint64_t rs = 0x9e3779b97f4a7c15ull;
        for (int s = 0; s < n; ++s) {
            if (same_prompt) rs = 0x9e3779b97f4a7c15ull;
            for (int i = 0; i < L; ++i) {
                if (!o.tokens.empty()) {   // --tokens: a real prompt (repeated / cut to L), the same for every sequence
                    prompts[(size_t) s].push_back((int32_t) o.tokens[(size_t) i % o.tokens.size()]);
                    continue;
                }
                rs = rs * 6364136223846793005ull + 1442695040888963407ull;
                prompts[(size_t) s].push_back((int32_t) (1000 + (rs >> 33) % 120000));
            }
        }
        std::vector<float> lg;
        const auto now = [] { return std::chrono::steady_clock::now(); };
        const auto secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
        for (int s = 0; s < n; ++s) {   // every prompt read once, its state saved before its last token
            model.seq_bind_all(s);
            model.reset();
            const std::vector<int32_t> head(prompts[(size_t) s].begin(), prompts[(size_t) s].end() - 1);
            if (!model.prefill(head, err, prompts[(size_t) s].back()) && !err.empty()) {
                std::fprintf(stderr, "multi bench: prefill: %s\n", err.c_str());
                return 1;
            }
            if (!model.snapshot_save()) {
                std::fprintf(stderr, "multi bench: snapshot\n");
                return 1;
            }
        }
        // the reference: sequence 0 alone, the classic token path - once untimed first (the tiers warm up on it, as
        // they would before any timed run; and is the token path itself repeatable here?), then timed
        std::vector<int> solo, solo2;
        model.seq_bind_all(0);
        double solo_s = 0;
        strata::core::Glm5Model::FastStats st_a, st_b;   // the expert tiers over each timed phase
        const auto tiers = [](const char* what, const strata::core::Glm5Model::FastStats& a,
                              const strata::core::Glm5Model::FastStats& b, int tokens) {
            const double h = (double) (b.hits - a.hits), m = (double) (b.misses - a.misses), t = std::max(1, tokens);
            std::printf("  %s: VRAM hit %.1f%%, a token: %.1f RAM fetches, %.2f disk reads, %.1f promotions, %.1f CPU "
                        "experts\n", what, 100.0 * h / std::max(1.0, h + m), (double) (b.ram_hits - a.ram_hits) / t,
                        (double) (b.disk_reads - a.disk_reads) / t, (double) (b.promotions - a.promotions) / t,
                        (double) (b.cpu_experts - a.cpu_experts) / t);
        };
        for (std::vector<int>* run : {&solo2, &solo}) {
            model.snapshot_restore();
            st_a = model.fast_stats();
            if (!model.forward({prompts[0].back()}, lg, err)) { std::fprintf(stderr, "multi bench: %s\n", err.c_str()); return 1; }
            const auto t0 = now();
            run->push_back(model.last_tok_);
            while ((int) run->size() < G) {
                if (!model.forward({(int32_t) run->back()}, lg, err)) { std::fprintf(stderr, "multi bench: %s\n", err.c_str()); return 1; }
                run->push_back(model.last_tok_);
            }
            solo_s = secs(t0, now());
            st_b = model.fast_stats();
        }
        const strata::core::Glm5Model::FastStats solo_a = st_a, solo_b = st_b;
        // all n through the pipelined decode
        std::vector<std::vector<int>> out((size_t) n);
        for (int s = 0; s < n; ++s) {
            model.seq_bind_all(s);
            model.snapshot_restore();
            if (!model.forward({prompts[(size_t) s].back()}, lg, err)) { std::fprintf(stderr, "multi bench: %s\n", err.c_str()); return 1; }
            out[(size_t) s].push_back(model.last_tok_);
        }
        std::deque<int> q;
        st_a = model.fast_stats();
        const auto t0 = now();
        int since = 0, boundaries = 0;
        // STRATA_GLM_MULTI_MTP: every sequence's verify windows through the batched rows (the server's order of calls)
        const bool wrows = model.mtpw_ok() && (model.rows_ok() || (split_rows > 0 && model.split_rows_ok()));
        const bool rows = model.rows_ok() && !wrows;   // one GPU: all n together, one step per token of each
        const bool srows = !rows && !wrows && split_rows > 0 && model.split_rows_ok();
        const char* path = wrows ? "mtp-windows" : rows ? "together" : srows ? "split-rows" : "pipelined";
        uint64_t w_steps = 0, w_drafts = 0, w_acc = 0;
        if (wrows) {
            const int D = strata::core::Glm5Model::multi_mtp_setting();
            std::vector<std::vector<int32_t>> drafts((size_t) n);
            struct BG {
                std::vector<int> seqs, counts;
                std::vector<int32_t> toks;
                bool back = false;
            };
            const auto back = [&](BG& b) -> bool {
                if (b.back) return true;
                b.back = true;
                const std::vector<strata::kernels::SamplerParams> sps(b.seqs.size(), g0);
                return model.mtpw_back(b.seqs.data(), b.counts.data(), (int) b.seqs.size(), b.toks.data(), sps.data(),
                                       err);
            };
            for (;;) {
                std::vector<int> act;
                for (int s = 0; s < n; ++s)
                    if ((int) out[(size_t) s].size() < G) act.push_back(s);
                if (act.empty()) break;
                std::vector<BG> gs;
                size_t first = 0;
                for (const int k : strata::core::split_groups((int) act.size(), (int) act.size(),
                                                              std::max(1, split_rows > 0 ? split_rows : n), even_groups)) {
                    BG b;
                    for (int j = 0; j < k; ++j) {
                        const int s = act[first + (size_t) j];
                        b.seqs.push_back(s);
                        b.counts.push_back(strata::core::mtp_rows_count(
                            (int) drafts[(size_t) s].size(), G - (int64_t) out[(size_t) s].size(),
                            model.seq_max_ctx(s) - 1 - model.seq_pos(s)));
                    }
                    first += (size_t) k;
                    strata::core::mtp_rows_fit(b.counts, strata::core::Glm5Model::rows_max());
                    for (size_t j = 0; j < b.seqs.size(); ++j) {
                        const int s = b.seqs[j];
                        b.toks.push_back((int32_t) out[(size_t) s].back());
                        for (int t = 1; t < b.counts[j]; ++t) b.toks.push_back(drafts[(size_t) s][(size_t) t - 1]);
                    }
                    if (!model.mtpw_front(b.seqs.data(), b.counts.data(), (int) b.seqs.size(), b.toks.data(), err)) {
                        std::fprintf(stderr, "multi bench: %s\n", err.c_str());
                        return 1;
                    }
                    gs.push_back(std::move(b));
                }
                for (size_t gi = 0; gi < gs.size(); ++gi) {
                    BG& b = gs[gi];
                    const int m = (int) b.seqs.size();
                    int rows_n = 0;
                    for (const int c : b.counts) rows_n += c;
                    std::vector<int32_t> picks((size_t) rows_n), written, last((size_t) m);
                    std::vector<int> keep((size_t) m), nd((size_t) m, D);
                    if (!back(b) || !model.mtpw_picks(b.seqs.data(), b.counts.data(), m, picks.data(), err)) {
                        std::fprintf(stderr, "multi bench: %s\n", err.c_str());
                        return 1;
                    }
                    for (int i = 0, row = 0; i < m; row += b.counts[(size_t) i], ++i) {
                        const int s = b.seqs[(size_t) i];
                        std::vector<int32_t> wr;
                        keep[(size_t) i] = strata::core::mtp_accept(
                            b.toks.data() + row, picks.data() + row, b.counts[(size_t) i],
                            [&](int, int32_t pick, int32_t&) {
                                wr.push_back(pick);
                                out[(size_t) s].push_back(pick);
                                return (int) out[(size_t) s].size() < G ? strata::core::MtpTake::more
                                                                        : strata::core::MtpTake::stop;
                            });
                        const int k = keep[(size_t) i];
                        ++w_steps;
                        w_drafts += (uint64_t) (b.counts[(size_t) i] - 1);
                        w_acc += (uint64_t) (k - 1);
                        for (int t = 0; t + 1 < k; ++t) written.push_back(wr[(size_t) t]);
                        last[(size_t) i] = wr[(size_t) k - 1];
                        // (no more drafts than the tokens left after the pending one, nor past the context)
                        nd[(size_t) i] = (int) std::max<int64_t>(
                            0, std::min<int64_t>({(int64_t) D, (int64_t) G - (int64_t) out[(size_t) s].size() - 1,
                                                  model.seq_max_ctx(s) - 2 -
                                                      (model.seq_pos(s) - b.counts[(size_t) i] + k)}));
                    }
                    std::vector<int32_t> dr((size_t) m * (size_t) std::max(1, D), -1);
                    if (!model.mtpw_commit(b.seqs.data(), b.counts.data(), keep.data(), m, err) ||
                        !model.mtpw_draft_queue(b.seqs.data(), keep.data(), m, written.data(), last.data(), nd.data(),
                                                err) ||
                        (gi + 1 < gs.size() && !back(gs[gi + 1])) || !model.mtpw_draft_take(dr.data(), err)) {
                        std::fprintf(stderr, "multi bench: %s\n", err.c_str());
                        return 1;
                    }
                    for (int i = 0; i < m; ++i) {
                        auto& d = drafts[(size_t) b.seqs[(size_t) i]];
                        d.clear();
                        for (int j = 0; j < D && dr[(size_t) i * D + (size_t) j] >= 0; ++j)
                            d.push_back(dr[(size_t) i * D + (size_t) j]);
                    }
                    since += m;
                }
                if (K > 0 && since >= K * n) {
                    if (!model.multi_boundary(err)) {
                        std::fprintf(stderr, "multi bench: %s\n", err.c_str());
                        return 1;
                    }
                    ++boundaries;
                    since = 0;
                }
            }
            std::printf("  mtp windows: %llu of %llu drafts accepted (%.1f%%), %.2f tokens a window\n",
                        (unsigned long long) w_acc, (unsigned long long) w_drafts,
                        100.0 * (double) w_acc / (double) std::max<uint64_t>(1, w_drafts),
                        (double) (w_steps + w_acc) / (double) std::max<uint64_t>(1, w_steps));
        }
        if (rows) {
            std::vector<int> seqs((size_t) n), next((size_t) n);
            std::vector<int32_t> toks((size_t) n);
            const std::vector<strata::kernels::SamplerParams> sps((size_t) n, g0);
            for (int s = 0; s < n; ++s) seqs[(size_t) s] = s;
            while ((int) out[0].size() < G) {
                for (int s = 0; s < n; ++s) toks[(size_t) s] = out[(size_t) s].back();
                if (!model.multi_rows(seqs.data(), toks.data(), sps.data(), n, next.data(), err)) { std::fprintf(stderr, "multi bench: %s\n", err.c_str()); return 1; }
                for (int s = 0; s < n; ++s) out[(size_t) s].push_back(next[(size_t) s]);
                ++boundaries;   // (one before every step, in the step itself)
            }
        }
        for (int s = 0; s < n && !rows && !srows && !wrows; ++s) {
            if (!model.multi_issue(s, out[(size_t) s].back(), g0, err)) { std::fprintf(stderr, "multi bench: %s\n", err.c_str()); return 1; }
            q.push_back(s);
        }
        if (srows) {
            std::deque<int> qg;
            const auto issue_rows = [&](const std::vector<int>& seqs) -> bool {
                // (STRATA_GLM_EVEN_GROUPS: the groups the server makes, from the sequences still decoding)
                int active = 0;
                for (int s = 0; s < n; ++s) active += (int) out[(size_t) s].size() < G;
                size_t first = 0;
                for (const int k : strata::core::split_groups((int) seqs.size(), active, split_rows, even_groups)) {
                    std::vector<int> group_seqs;
                    std::vector<int32_t> toks;
                    std::vector<strata::kernels::SamplerParams> sps((size_t) k, g0);
                    for (int j = 0; j < k; ++j) {
                        const int s = seqs[first + (size_t) j];
                        group_seqs.push_back(s);
                        toks.push_back((int32_t) out[(size_t) s].back());
                    }
                    if (!model.multi_issue_rows(group_seqs.data(), toks.data(), sps.data(), k, err)) {
                        std::fprintf(stderr, "multi bench: %s\n", err.c_str());
                        return false;
                    }
                    for (const int s : group_seqs) q.push_back(s);
                    qg.push_back(k);
                    first += (size_t) k;
                }
                return true;
            };
            std::vector<int> initial((size_t) n);
            for (int s = 0; s < n; ++s) initial[(size_t) s] = s;
            if (!issue_rows(initial)) return 1;
            while (!qg.empty()) {
                std::vector<int> again;
                const auto take_group = [&](int k) -> bool {
                    for (int j = 0; j < k; ++j) {
                        const int s = q.front();
                        q.pop_front();
                        const int tok = model.multi_take(s, err);
                        if (tok < 0) {
                            std::fprintf(stderr, "multi bench: %s\n", err.c_str());
                            return false;
                        }
                        out[(size_t) s].push_back(tok);
                        if ((int) out[(size_t) s].size() < G) again.push_back(s);
                    }
                    return true;
                };
                const int k = qg.front();
                qg.pop_front();
                if (!take_group(k)) return 1;
                since += k;
                if (K > 0 && since >= K * n) {
                    while (!qg.empty()) {
                        const int k2 = qg.front();
                        qg.pop_front();
                        if (!take_group(k2)) return 1;
                    }
                    if (!model.multi_boundary(err)) {
                        std::fprintf(stderr, "multi bench: %s\n", err.c_str());
                        return 1;
                    }
                    ++boundaries;
                    since = 0;
                }
                if (!issue_rows(again)) return 1;
            }
        }
        while (!q.empty()) {
            const int s = q.front();
            q.pop_front();
            const int tok = model.multi_take(s, err);
            if (tok < 0) { std::fprintf(stderr, "multi bench: %s\n", err.c_str()); return 1; }
            out[(size_t) s].push_back(tok);
            std::vector<int> again;
            if ((int) out[(size_t) s].size() < G) again.push_back(s);
            if (K > 0 && ++since >= K * n) {   // drain: every token in flight taken, the tiers' boundary, then on
                since = 0;
                ++boundaries;
                while (!q.empty()) {
                    const int s2 = q.front();
                    q.pop_front();
                    const int t2 = model.multi_take(s2, err);
                    if (t2 < 0) { std::fprintf(stderr, "multi bench: %s\n", err.c_str()); return 1; }
                    out[(size_t) s2].push_back(t2);
                    if ((int) out[(size_t) s2].size() < G) again.push_back(s2);
                }
                if (!model.multi_boundary(err)) { std::fprintf(stderr, "multi bench: %s\n", err.c_str()); return 1; }
            }
            for (const int s2 : again) {
                if (!model.multi_issue(s2, out[(size_t) s2].back(), g0, err)) { std::fprintf(stderr, "multi bench: %s\n", err.c_str()); return 1; }
                q.push_back(s2);
            }
        }
        const double multi_s = secs(t0, now());
        st_b = model.fast_stats();
        tiers("solo", solo_a, solo_b, G);
        tiers(path, st_a, st_b, n * G);
        const auto agree = [](const std::vector<int>& a, const std::vector<int>& b) {
            size_t k = 0;
            while (k < a.size() && k < b.size() && a[k] == b[k]) ++k;
            return k;
        };
        const size_t same = agree(solo, out[0]);
        std::printf("  solo vs its untimed warm-up run: %zu of %zu agree\n", agree(solo, solo2), solo.size());
        for (int s = 1; s < n; ++s)
            std::printf("  seq %d vs seq 0: %zu agree, vs solo: %zu\n", s, agree(out[(size_t) s], out[0]),
                        agree(out[(size_t) s], solo));
        std::printf("MULTI BENCH %d seqs, prompt %d, %d tokens each: solo %.1f tok/s | %s %.1f tok/s total, "
                    "%.1f per sequence (%d boundaries) | sequence 0 same tokens: %zu of %zu\n", n, L, G,
                    (G - 1) / solo_s, path, (double) n * (G - 1) / multi_s,
                    (G - 1) / multi_s, boundaries, same, solo.size());
        for (int s = 0; s < n; ++s) {
            std::printf("  seq %d:", s);
            for (int i = 0; i < 12 && i < (int) out[(size_t) s].size(); ++i) std::printf(" %d", out[(size_t) s][(size_t) i]);
            std::printf("\n");
        }
        std::printf("  solo :");
        for (int i = 0; i < 12 && i < (int) solo.size(); ++i) std::printf(" %d", solo[(size_t) i]);
        std::printf("\n");
        // STRATA_GLM_MULTI_DUMP=<file>: every sequence's tokens, a line each (then the solo run's) - two builds' or
        // settings' runs compared whole, not by their first 12
        if (const char* dump = getenv("STRATA_GLM_MULTI_DUMP")) {
            if (std::FILE* f = std::fopen(dump, "w")) {
                for (int s = 0; s <= n; ++s) {
                    const std::vector<int>& v = s < n ? out[(size_t) s] : solo;
                    if (s < n) std::fprintf(f, "seq %d:", s);
                    else std::fputs("solo:", f);
                    for (const int t : v) std::fprintf(f, " %d", t);
                    std::fputc('\n', f);
                }
                std::fclose(f);
            }
        }
        std::fflush(stdout);
        return 0;
    }

    if (!o.serve) {
        if (o.tokens.empty()) {
            std::fprintf(stderr, "mntq generate: --tokens is required (this build has no tokenizer; see the "
                                 "header of src/program/generate.cpp)\n");
            return 2;
        }
        // STRATA_GLM_SCORE=<c>: score --tokens instead of generating.  Every token goes through the one-token decode
        // path (the tiers and the CPU lane as in a decode); the tokens after the first c are scored given the ones
        // before: mean NLL, perplexity, top-1 hits.  STRATA_GLM_SCORE_DUMP=<file> writes each scored position's
        // log-softmax (n_vocab floats); STRATA_GLM_SCORE_REF=<file> reads such a dump and reports KL(ref || this) and
        // how often both pick the same top token - the quality yardstick for engine changes and for quants.
        // STRATA_GLM_SCORE_TOPK=<file> is the compact reference (the FP8 model's, tools/mntq_quant): an int32 k, then
        // per scored position k int32 token ids (best first) and their k float log-probs.  KL over those k tokens plus
        // one bucket for the rest of the vocabulary.
        if (const char* sc = getenv("STRATA_GLM_SCORE")) {
            const size_t c = (size_t) std::max(0L, std::atol(sc));
            const char* dump = getenv("STRATA_GLM_SCORE_DUMP");
            const char* ref = getenv("STRATA_GLM_SCORE_REF");
            const char* tkf = getenv("STRATA_GLM_SCORE_TOPK");
            std::FILE* df = dump && dump[0] ? std::fopen(dump, "wb") : nullptr;
            std::FILE* rf = ref && ref[0] ? std::fopen(ref, "rb") : nullptr;
            std::FILE* tf = tkf && tkf[0] ? std::fopen(tkf, "rb") : nullptr;
            int32_t tk = 0;
            if ((dump && dump[0] && !df) || (ref && ref[0] && !rf) || (tkf && tkf[0] && !tf) ||
                (tf && (std::fread(&tk, sizeof tk, 1, tf) != 1 || tk <= 0 || tk > n_vocab))) {
                std::fprintf(stderr, "mntq generate: cannot open the score dump/reference\n");
                return 1;
            }
            std::vector<int32_t> tid((size_t) std::max(tk, 1));
            std::vector<float> tlp((size_t) std::max(tk, 1));
            model.set_host_logits(true);
            model.reset();
            std::vector<float> lg, ls((size_t) n_vocab), rl((size_t) n_vocab);
            double nll = 0.0, kl = 0.0, kl_max = 0.0;
            size_t n = 0, top1 = 0, same = 0, nref = 0;
            const auto ts = std::chrono::steady_clock::now();
            // STRATA_GLM_SCORE_PREFILL=1: the unscored context (all but its last token) through the prompt path, so a
            // long context is scored in minutes (the KV-cache formats at 128K); the scored tokens stay token by token
            size_t i0 = 0;
            if (getenv("STRATA_GLM_SCORE_PREFILL") != nullptr && model.fast() && model.prefill_chunk() > 0 && c > 2 &&
                c < o.tokens.size()) {
                const std::vector<int32_t> part(o.tokens.begin(), o.tokens.begin() + (long) (c - 1));
                if (!model.prefill(part, err, (int32_t) o.tokens[c - 1])) {
                    std::printf("ERR %s\n", err.empty() ? "prefill" : err.c_str());
                    return 1;
                }
                i0 = c - 1;
            }
            for (size_t i = i0; i + 1 < o.tokens.size(); ++i) {
                if (!model.forward({(int32_t) o.tokens[i]}, lg, err)) {
                    std::printf("ERR %s\n", err.c_str());
                    return 1;
                }
                if (i + 1 <= c) continue;
                float mx = lg[0];
                size_t am = 0;
                for (size_t v = 1; v < (size_t) n_vocab; ++v)
                    if (lg[v] > mx) {
                        mx = lg[v];
                        am = v;
                    }
                double se = 0.0;
                for (size_t v = 0; v < (size_t) n_vocab; ++v) se += std::exp((double) lg[v] - mx);
                const double lse = mx + std::log(se);
                for (size_t v = 0; v < (size_t) n_vocab; ++v) ls[v] = (float) (lg[v] - lse);
                const size_t nx = (size_t) o.tokens[i + 1];
                nll -= ls[nx];
                top1 += am == nx;
                ++n;
                if (df) std::fwrite(ls.data(), sizeof(float), ls.size(), df);
                if (rf && std::fread(rl.data(), sizeof(float), rl.size(), rf) == rl.size()) {
                    double k = 0.0;
                    size_t ra = 0;
                    for (size_t v = 0; v < (size_t) n_vocab; ++v) {
                        const double p = std::exp((double) rl[v]);
                        if (p > 0.0) k += p * ((double) rl[v] - (double) ls[v]);
                        if (rl[v] > rl[ra]) ra = v;
                    }
                    kl += k;
                    kl_max = std::max(kl_max, k);
                    same += ra == am;
                    ++nref;
                }
                if (tf && std::fread(tid.data(), sizeof(int32_t), (size_t) tk, tf) == (size_t) tk &&
                    std::fread(tlp.data(), sizeof(float), (size_t) tk, tf) == (size_t) tk) {
                    double k = 0.0, pr = 0.0, pt = 0.0;
                    for (int32_t j = 0; j < tk; ++j) {
                        const double p = std::exp((double) tlp[j]);
                        k += p * ((double) tlp[j] - (double) ls[(size_t) tid[j]]);
                        pr += p;
                        pt += std::exp((double) ls[(size_t) tid[j]]);
                    }
                    const double rr = std::max(1.0 - pr, 1e-12), rt = std::max(1.0 - pt, 1e-12);
                    if (pr < 1.0) k += rr * (std::log(rr) - std::log(rt));
                    kl += k;
                    kl_max = std::max(kl_max, k);
                    same += (size_t) tid[0] == am;
                    ++nref;
                }
            }
            if (df) std::fclose(df);
            if (rf) std::fclose(rf);
            if (tf) std::fclose(tf);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
            std::printf("SCORE %zu tokens: nll %.5f ppl %.4f top1 %.2f%%", n, nll / (double) std::max<size_t>(1, n),
                        std::exp(nll / (double) std::max<size_t>(1, n)), 100.0 * (double) top1 / (double) std::max<size_t>(1, n));
            if (nref > 0)
                std::printf(" | vs ref: KL %.6f (max %.4f), same top token %.2f%%", kl / (double) nref, kl_max,
                            100.0 * (double) same / (double) nref);
            const auto stc = model.fast_stats();
            std::printf(" | %.1f ms/token | cpu lane %llu experts, vram hit %.2f%%\n",
                        1000.0 * sec / (double) std::max<size_t>(1, o.tokens.size() - 1),
                        (unsigned long long) stc.cpu_experts,
                        100.0 * (double) stc.hits / (double) std::max<uint64_t>(1, stc.hits + stc.misses));
            return 0;
        }
        const int rc = run_request(o.tokens, o.max_new, sp);
        return rc;
    }

    // STRATA_GLM_WARM_PROMPT=<n> (default 0 = off; 32 or more): one synthetic prompt through the whole part chain
    // before the server is told READY, so the session's first request does not pay what only a session's first
    // prompt pays (issue #8: it read 95-133 ms/token against 23-44 warm - the first chunk carries the one-time work:
    // every kernel's first launch, the prompt path's own allocations, the tiers' first reads).  It costs about one
    // chunk of the smallest part's size (~15 s on a four-way split, beside the tiers' own 90-151 s warm-up), its ids
    // are spread over the vocabulary so the routes are not one expert's, and the state is zeroed right after it: no
    // conversation can see it (a request with no slot in use resets anyway, before its own prompt).
    if (const char* wv = getenv("STRATA_GLM_WARM_PROMPT")) {
        const int wn = std::atoi(wv);
        if (wn > 0 && model.prefill_chunk() > 0) {
            const int wtn = std::max(32, wn);
            std::vector<int32_t> wids((size_t) wtn);
            for (int i = 0; i < wtn; ++i) wids[(size_t) i] = (int32_t) (100 + (i * 131) % 20000);
            std::fprintf(stderr, "glm fast: warming the prompt path with a %d-token prompt before READY "
                                 "(STRATA_GLM_WARM_PROMPT)\n", wtn);
            const auto wt0 = std::chrono::steady_clock::now();
            std::string werr;
            const bool wok = model.prefill(wids, werr);
            const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
            model.reset();
            if (wok) {
                std::fprintf(stderr, "glm fast: the prompt path is warm (%d tokens in %.0f ms, %.1f ms/token)\n", wtn,
                             wms, wms / (double) wtn);
            } else {
                std::fprintf(stderr, "glm fast: the prompt warm-up did not run%s%s - the first prompt pays it\n",
                             werr.empty() ? "" : ": ", werr.c_str());
            }
        }
    }
    // issue #40: a prompt that stopped moving (the GPU idle, a host thread spinning on a flag) waited forever - the
    // server's own stall check counts a spinning thread as work.  A prompt layer or a token is the heartbeat; a big
    // chunk's layer on a slow PC takes seconds, so three minutes of none is a hang.
    start_serve_watchdog(180);
    // the VRAM left on every GPU once everything is loaded.  Below ~256 MiB (a split's later GPUs: 512 - their verify
    // windows' graphs are captured on first use) a later allocation fails, and under Windows' WDDM the driver pages GPU
    // memory to system RAM instead: decode falls to a few tok/s and a request can stall for good.  Said, never changed:
    // the line names the setting that leaves room (--vram-reserve-mib is deducted before the expert pool is sized).
    const auto pools = model.fast() ? model.pool_vram() : std::vector<strata::core::Glm5Model::PoolVram>();
    const auto free_mib_on = [](int dev) -> int64_t {
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(dev);
        size_t fb = 0, tb = 0;
        const bool ok = cudaMemGetInfo(&fb, &tb) == cudaSuccess;
        if (!ok) cudaGetLastError();
        cudaSetDevice(cur);
        return ok ? (int64_t) (fb >> 20) : -1;
    };
    for (size_t i = 0; i < pools.size(); ++i) {
        const auto& pv = pools[i];
        const int64_t fm = free_mib_on(pv.dev);
        if (fm < 0) continue;
        const int64_t ok_mib = i == 0 ? 256 : 512;
        if (fm >= ok_mib) {
            std::fprintf(stderr, "mntq serve: CUDA%d: %lld MiB of VRAM free with everything loaded\n", pv.dev, (long long) fm);
        } else if (pv.adapted) {
            std::fprintf(stderr, "mntq serve: WARNING: CUDA%d: %lld MiB of VRAM free with everything loaded - this card "
                                 "only just fits the model (the VRAM reserve was lowered to %d MiB so the expert pool "
                                 "fits): requests may stall. Close other programs that use the GPU, or lower "
                                 "--max-context\n", pv.dev, (long long) fm, pv.reserve_mib);
        } else {
            std::fprintf(stderr, "mntq serve: CUDA%d: %lld MiB of VRAM free with everything loaded - LOW: requests may "
                                 "stall; add %s %lld to the config's args (or lower --max-context)\n", pv.dev,
                         (long long) fm, i == 0 ? "--vram-reserve-mib" : "--vram-reserve-later-mib",
                         (long long) (pv.reserve_mib + (i == 0 ? 512 : 768) - fm));
            // a number of the user's own (--expert-cache N) is not checked against the VRAM once written (auto is)
            if (pv.fixed > 0)
                std::fprintf(stderr, "mntq serve: the expert pool was set with --expert-cache %lld: a smaller one - or "
                                     "--expert-cache auto, which checks the free VRAM once the pool is written - leaves "
                                     "room\n", (long long) pv.fixed);
        }
    }
    // the serve wire contract (serve/server.py): READY <max_context> [stop] once, then GEN <max_new>
    // [<key>=<value> ...] <id,id,...> lines - the sampling keys are per request and the ids are the LAST
    // token.  "stop" is NOT advertised: a request runs to its end (no mid-request cancel in M3.1).
    // "pause": PAUSE keeps the written state; "multi=<n>": n conversations at once (GEN rid=<id>, see gen_admit)
    if (multi) std::printf("READY %lld stop pause multi=%d\n", (long long) o.max_context, model.seq_count());
    else std::printf("READY %lld stop pause\n", (long long) o.max_context);
    std::fprintf(stderr, "mntq generate: glm5-next serve (M3.1): GEN <max_new> [keys] <ids>, GENI <max_new> [keys] "
                         "<embeddings> <ids>; QUIT to end\n");
    // GENI: the embeddings file is one or more mntq-vision records (int32 'SVE1', n, nx, ny, n_embd, then n x n_embd
    // floats) in prompt order; their rows stand in for the prompt's <|image|> tokens, in order (GLM-5.3's image
    // tokens take no positions of their own: the rows only replace the embeddings)
    constexpr int64_t kGlmImageToken = 154854;   // <|image|>
    std::vector<int32_t> lp_ctx;   // LOGP: the context the saved state belongs to (the state before its last token)
    std::string line;
    for (;;) {
        if (multi && !pending.empty()) admit_pending();
        if (multi && !gens.empty()) {   // requests running: a line when one is there, else one scheduler step
            if (!try_line(line)) {
                struct StepScope {
                    StepScope() { strata::core::progress().busy.store(true); }
                    ~StepScope() { strata::core::progress().busy.store(false); }
                } step_scope;
                multi_step();
                continue;
            }
        } else if (!next_line(line)) {
            break;
        }
        std::istringstream ss(line);
        std::string cmd;
        ss >> cmd;
        if (cmd == "QUIT") break;
        if (multi && !gens.empty() && (cmd == "VLEND" || cmd == "VRECLAIM" || cmd == "LOGP")) {
            std::printf("ERR %s needs the engine idle (%zu requests running)\n", cmd.c_str(), gens.size());
            continue;
        }
        if (cmd == "STOP") continue;   // a stray one between requests: ignore
        if (o.expert_profile_save_min > 0 &&
            Clock::now() - profile_saved_at >= std::chrono::duration<double>(o.expert_profile_save_min * 60.0))
            save_profile("periodic");
        // the watchdog watches a command from here until this iteration ends, whichever way it ends.  A command that
        // ended is progress: back-to-back short commands (the zero-shot suite's LOGP lines, ~0.4 s each on the token
        // path, which has no beat of its own) leave the watchdog's 1 s look almost never on an idle moment, so
        // without this beat it stopped a healthy engine after STRATA_WATCHDOG_S of answers
        struct BusyScope {
            BusyScope() { strata::core::progress().busy.store(true); strata::core::progress_at("the request"); }
            ~BusyScope() {
                strata::core::progress_beat();
                strata::core::progress().busy.store(false);
                strata::core::progress_at("idle");
            }
        } busy_scope;
        // LOGP <n_ctx> <id,id,...>: the summed log-probability of the tokens from n_ctx on given those before
        // ("LP <sum> <n> <1 if every one was the most likely>") - the multiple-choice scoring of the zero-shot suite
        // (tools/mntq_quant/zs_tasks.py).  A context identical to the previous request's is restored, not read again
        // (the choices of one question share it).
        // VLEND / VRECLAIM (between requests): the on-demand vision encoder is about to start on the first GPU - the
        // expert pool's tail is emptied and freed for it ("VLENT <bytes>") - and has ended ("VRECLAIMED"; an ERR while
        // its memory is not free yet: try again)
        if (cmd == "VLEND") {
            size_t lent = 0;
            if (model.vision_lend(lent, err)) std::printf("VLENT %zu\n", lent);
            else std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            continue;
        }
        if (cmd == "VRECLAIM") {
            if (model.vision_reclaim(err)) std::printf("VRECLAIMED\n");
            else std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            continue;
        }
        if (cmd == "LOGP") {
            int64_t n_ctx = 0;
            std::string ids_s;
            ss >> n_ctx >> ids_s;
            std::vector<int64_t> t64;
            std::string e;
            if (n_ctx < 2 || ids_s.empty() || !parse_i64_list(ids_s.c_str(), t64, e) || (int64_t) t64.size() <= n_ctx) {
                std::printf("ERR malformed LOGP line\n");
                std::fflush(stdout);
                continue;
            }
            std::vector<int32_t> t(t64.begin(), t64.end());
            snap_tokens.clear();                  // the saved state is LOGP's now, not a conversation's
            ckpt_drop_past(0);                    // ... and so are the caches the checkpoints stood on
            model.set_host_logits(true);
            const std::vector<int32_t> ctx(t.begin(), t.begin() + n_ctx);
            bool ok = true;
            if (!(model.fast() && ctx == lp_ctx && model.snapshot_restore())) {
                model.reset();
                std::vector<int32_t> head(t.begin(), t.begin() + n_ctx - 1);
                ok = model.prefill(head, err, t[(size_t) n_ctx - 1]);
                if (!ok && err.empty()) {   // no prompt path: the token path, 8 at a time
                    ok = true;
                    std::vector<float> lg0;
                    for (size_t i = 0; ok && i < head.size(); i += 8) {
                        const std::vector<int32_t> part(head.begin() + (long) i,
                                                        head.begin() + (long) std::min(head.size(), i + 8));
                        strata::core::progress_at("LOGP: the context on the token path, at token", (int64_t) i);
                        ok = model.forward(part, lg0, err);
                        strata::core::progress_beat();
                    }
                }
                lp_ctx.clear();
                if (ok && model.fast() && model.snapshot_save()) lp_ctx = ctx;
            }
            std::vector<float> lgv;
            double lp = 0.0;
            bool greedy = true;
            for (int64_t j = n_ctx; ok && j < (int64_t) t.size(); ++j) {
                strata::core::progress_at("LOGP: the continuation, at token", j);
                ok = model.forward({t[(size_t) j - 1]}, lgv, err);
                if (!ok) break;
                strata::core::progress_beat();
                float mx = lgv[0];
                size_t am = 0;
                for (size_t v = 1; v < lgv.size(); ++v)
                    if (lgv[v] > mx) { mx = lgv[v]; am = v; }
                double se = 0.0;
                for (const float x : lgv) se += std::exp((double) x - mx);
                lp += (double) lgv[(size_t) t[(size_t) j]] - mx - std::log(se);
                greedy = greedy && am == (size_t) t[(size_t) j];
            }
            model.set_host_logits(false);
            if (!ok) {
                lp_ctx.clear();
                std::printf("ERR %s\n", err.c_str());
            } else {
                std::printf("LP %.6f %lld %d\n", lp, (long long) (t.size() - (size_t) n_ctx), greedy ? 1 : 0);
            }
            std::fflush(stdout);
            continue;
        }
        if (cmd == "GEN" || cmd == "GENI") {
            int64_t max_new = 0;
            ss >> max_new;
            strata::kernels::SamplerParams rq = sp;
            bool any_key = false, greedy_req = false;
            req_think_budget = 0;
            req_think_end = -1;
            double req_pcie = -1.0;   // setup's calibration: this request's CPU lane (as the engine started: -1 / 0)
            int req_threads = 0;
            int req_chunks = 0;   // ... and its disk reads' pieces (0: as the engine started)
            double req_msw = -1.0;   // ... and its light-miss bar / first layer (STRATA_GLM_MISS_SKIP_W / _FROM; < 0: the engine's)
            int req_msf = -1;
            int req_rid = -1;
            req_spec = 0;
            req_spec_min_p = -1.0;
            req_spec_n_min = -1;
            req_spec_cum = -1.0;
            req_bias.clear();
            req_keep.clear();
            req_minreuse = 0;
            std::string bias_err;
            int pen_n = 0;
            float pen_repeat = 1.0f, pen_freq = 0.0f, pen_present = 0.0f;
            std::string tok2, ids, emb_path;
            while (ss >> tok2) {
                const size_t eq = tok2.find('=');
                if (eq == std::string::npos) {
                    if (cmd == "GENI" && emb_path.empty()) emb_path = tok2;   // GENI: the file, then the ids
                    else ids = tok2;   // the ids list is the last token on the line
                    continue;
                }
                const std::string k = tok2.substr(0, eq), v = tok2.substr(eq + 1);
                if (k == "temperature") {   // temperature=0 (or below): greedy, whatever else the line says
                    rq.temperature = (float) std::atof(v.c_str());
                    if (rq.temperature <= 0.0f) greedy_req = true;
                    else any_key = true;
                }
                else if (k == "top_p") { rq.top_p = (float) std::atof(v.c_str()); any_key = true; }
                else if (k == "top_k") { rq.top_k = std::atoi(v.c_str()); any_key = true; }
                else if (k == "min_p") { rq.min_p = (float) std::atof(v.c_str()); any_key = true; }
                else if (k == "seed") { rq.seed = (uint64_t) std::atoll(v.c_str()); }
                else if (k == "think_budget") { req_think_budget = std::atoll(v.c_str()); }
                else if (k == "think_end") { req_think_end = std::atoi(v.c_str()); }
                else if (k == "pcie_frac") { req_pcie = std::atof(v.c_str()); }
                else if (k == "cpu_threads") { req_threads = std::atoi(v.c_str()); }
                else if (k == "read_chunks") { req_chunks = std::atoi(v.c_str()); }
                else if (k == "miss_skip_w") { req_msw = std::atof(v.c_str()); }
                else if (k == "miss_skip_from") { req_msf = std::atoi(v.c_str()); }
                else if (k == "rid") { req_rid = std::atoi(v.c_str()); }
                else if (k == "keep") {   // keep=<hash>,...: paused sessions' seam checkpoints eviction spares
                    for (size_t at = 0; at < v.size();) {
                        const size_t comma = v.find(',', at);
                        req_keep.push_back(std::strtoull(v.c_str() + at, nullptr, 10));
                        if (comma == std::string::npos) break;
                        at = comma + 1;
                    }
                }
                else if (k == "spec") { req_spec = std::atoi(v.c_str()); }
                else if (k == "spec_min_p") { req_spec_min_p = std::atof(v.c_str()); }
                else if (k == "spec_n_min") { req_spec_n_min = std::atoi(v.c_str()); }
                else if (k == "spec_cum") { req_spec_cum = std::atof(v.c_str()); }
                else if (k == "logit_bias") {   // <id>:<bias>,... - -100 or below bans the token
                    for (size_t at = 0; at < v.size() && bias_err.empty();) {
                        size_t end = v.find(',', at);
                        if (end == std::string::npos) end = v.size();
                        const std::string e1 = v.substr(at, end - at);
                        const size_t colon = e1.find(':');
                        char* p1 = nullptr;
                        char* p2 = nullptr;
                        const long id = colon == std::string::npos ? -1 : std::strtol(e1.c_str(), &p1, 10);
                        const float b = colon == std::string::npos ? 0.0f : std::strtof(e1.c_str() + colon + 1, &p2);
                        if (id < 0 || id >= n_vocab || p1 != e1.c_str() + colon || p2 == nullptr || *p2 != '\0' ||
                            !std::isfinite(b))
                            bias_err = "malformed logit_bias entry '" + e1 + "'";
                        else
                            req_bias.emplace_back((int32_t) id, b <= -100.0f ? -INFINITY : b);
                        at = end + 1;
                    }
                }
                // the penalties (#273), llama.cpp's: over the last penalty_last_n tokens the request's state was fed
                // (its prompt, then what it wrote).  They do not choose between greedy and sampled
                else if (k == "minreuse") { req_minreuse = std::atoll(v.c_str()); }
                else if (k == "penalty_last_n") { pen_n = std::atoi(v.c_str()); }
                else if (k == "penalty_repeat") { pen_repeat = std::strtof(v.c_str(), nullptr); }
                else if (k == "penalty_freq") { pen_freq = std::strtof(v.c_str(), nullptr); }
                else if (k == "penalty_present") { pen_present = std::strtof(v.c_str(), nullptr); }
            }
            if (any_key) rq.greedy = false;   // any sampler key switches the request to the sampled path
            if (greedy_req) rq.greedy = true;
            // a repeat penalty of 0 or below (some clients' "off"; the logits would be divided by it) or a value that is
            // not a number counts as neutral
            if (!std::isfinite(pen_repeat) || pen_repeat <= 0.0f) pen_repeat = 1.0f;
            if (!std::isfinite(pen_freq)) pen_freq = 0.0f;
            if (!std::isfinite(pen_present)) pen_present = 0.0f;
            if (pen_n < 0) pen_n = INT_MAX;   // -1, llama.cpp's "the whole context": every token the window keeps (4096)
            // as llama.cpp: no window, or every penalty neutral, is no penalty - the request's picks are exactly as
            // without the keys (no history kept, nothing uploaded)
            const bool pen_on = pen_n > 0 && (pen_repeat != 1.0f || pen_freq != 0.0f || pen_present != 0.0f);
            if (pen_on) {
                rq.penalty_last_n = pen_n;
                rq.penalty_repeat = pen_repeat;
                rq.penalty_freq = pen_freq;
                rq.penalty_present = pen_present;
            }
            if (!bias_err.empty()) {
                if (multi && req_rid >= 0) std::printf("ERR %d %s\n", req_rid, bias_err.c_str());
                else std::printf("ERR %s\n", bias_err.c_str());
                std::fflush(stdout);
                continue;
            }
            if (!req_bias.empty() && (rq.greedy || rq.temperature <= 0.0f)) {
                // greedy with a bias: the sampled path's top_k = 1 is the same argmax (ties to the lower id) over the
                // biased logits - the greedy shortcuts (the argmax at the end of a forward, the windows' argmax) read
                // the unbiased ones.  (Greedy with penalties stays greedy: every shortcut leaves a request with
                // penalties to the sampler, whose greedy kernel counts them - the same pick, ~75 us less a token)
                rq.greedy = false;
                rq.temperature = 1.0f;
                rq.top_k = 1;
                rq.top_p = 1.0f;
                rq.min_p = 0.0f;
            }
            // the CPU lane for this request: what it names, else what the engine started with
            model.set_pcie_share(req_pcie >= 0.0 && req_pcie <= 1.0 ? req_pcie : -1.0);
            model.set_cpu_lane_threads(req_threads > 0 ? req_threads : 0);
            model.set_read_chunks(req_chunks > 0 ? req_chunks : 0);
            model.set_miss_skip(req_msw, req_msf);
            std::vector<int64_t> toks;
            std::string e;
            if (max_new <= 0 || ids.empty() || !parse_i64_list(ids.c_str(), toks, e)) {
                if (multi && req_rid >= 0) std::printf("ERR %d malformed GEN line\n", req_rid);
                else std::printf("ERR malformed GEN line\n");
                continue;
            }
            lp_ctx.clear();   // a generation saves its own state over LOGP's
            cur_img_pos.clear();
            cur_img_rows.clear();
            if (cmd == "GENI") {
                const int64_t E = model.geometry().n_embd;
                std::FILE* f = std::fopen(emb_path.c_str(), "rb");
                std::string ge = f ? "" : "cannot open " + emb_path;
                while (f && ge.empty()) {
                    int32_t hdr[5];
                    // the end of the records only between two of them: a header cut short is a broken file, and a
                    // record cannot hold more rows than the prompt has tokens (not a multi-GB allocation off one)
                    const size_t got = std::fread(hdr, 1, sizeof hdr, f);
                    if (got == 0 && std::feof(f)) break;
                    if (got != sizeof hdr || hdr[0] != 0x31455653 || hdr[1] <= 0 || hdr[4] != E ||
                        (size_t) hdr[1] > toks.size() - cur_img_rows.size() / (size_t) E) {
                        ge = "not a mntq-vision record for this model";
                        break;
                    }
                    const size_t at = cur_img_rows.size();
                    cur_img_rows.resize(at + (size_t) hdr[1] * (size_t) E);
                    if (std::fread(cur_img_rows.data() + at, sizeof(float) * (size_t) E, (size_t) hdr[1], f) !=
                        (size_t) hdr[1])
                        ge = "short embeddings file";
                }
                if (f) std::fclose(f);
                for (size_t i = 0; ge.empty() && i < toks.size(); ++i)
                    if (toks[i] == kGlmImageToken) cur_img_pos.push_back((int64_t) i);
                if (ge.empty() && (int64_t) cur_img_pos.size() * E != (int64_t) cur_img_rows.size())
                    ge = std::to_string(cur_img_pos.size()) + " image tokens, " +
                         std::to_string(cur_img_rows.size() / (size_t) E) + " image rows";
                if (!ge.empty()) {
                    cur_img_pos.clear();
                    cur_img_rows.clear();
                    if (multi && req_rid >= 0) std::printf("ERR %d %s\n", req_rid, ge.c_str());
                    else std::printf("ERR %s\n", ge.c_str());
                    std::fflush(stdout);
                    continue;
                }
            }
            if (multi) {
                if (req_rid < 0) std::printf("ERR this engine runs several conversations: GEN needs rid=<id>\n");
                else gen_admit(req_rid, toks, max_new, rq);
                continue;
            }
            {
                std::string be;
                rq.logit_bias = model.logit_bias_table(0, req_bias, be);
                if (!be.empty()) {
                    std::printf("ERR %s\n", be.c_str());
                    std::fflush(stdout);
                    continue;
                }
            }
            model.set_image_rows(cur_img_pos, cur_img_rows);
            run_request(toks, max_new, rq);
            model.set_image_rows({}, {});
            continue;
        }
        if (cmd.empty()) continue;
        std::printf("ERR unsupported command '%s' (GEN, GENI, LOGP, VLEND, VRECLAIM, STOP and QUIT)\n", cmd.c_str());
    }
    // the engine ends (QUIT, or the server gone): the conversation in the model is kept for the next start
    if (multi) {   // the requests still running end here (their DONE lines), then every context's conversation
        for (const Pending& w : pending) std::printf("DONE %d 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", w.rid, w.ids.size());
        pending.clear();
        multi_drain();
        for (auto& gp : gens)
            if (!gp->done) {
                gp->finish = "cancel";
                gen_finish(*gp);
            }
        gen_sweep();
        if (slot_keep && !slot_ram)
            for (int c = 0; c < (int) ctxs.size(); ++c) {
                bind_ctx(c);
                slot_put(" on shutdown");
            }
        save_profile("quit");   // #477: the requests still running saved above; one final save has the last word
        return 0;
    }
    if (slot_keep && !slot_ram) slot_put(" on shutdown");
    save_profile("quit");   // #477
    strata::core::Glm5Model::set_routing_dump("", err);   // --dump-routing: the trace closed whole
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    strata::platform::env_aliases();   // (MNTQ_* settings under their older names too)
    {
        // the GLM tuning settings taken from the environment, said once at start (#6), with the value used where the
        // engine clamps one (the same ranges as where each is read)
        namespace gf = strata::kernels::glmf;
        static const strata::platform::EnvRange kRanges[] = {
            {"GLM_PREFETCH_N", 0, gf::kSpares - 1, "at most kSpares-1"},          // glm_fast_path.cu
            {"GLM_AHEAD", 0, gf::kAhead, "at most kAhead"},                       // glm_fast_path.cu
            {"GLM_DISK_SKIP_FROM", 0, 8, "0-8"},                                  // glm_fast_path.cu
            {"GLM_PREFILL_SUB", 16, 8192, "16-8192"}};                            // glm_prefill.cu
#if defined(_WIN32)
        char** env = _environ;
#else
        char** env = environ;
#endif
        const std::string line = strata::platform::env_report(env, "GLM_", "glm settings from the environment",
                                                              kRanges, sizeof(kRanges) / sizeof(kRanges[0]));
        if (!line.empty()) std::fprintf(stderr, "%s\n", line.c_str());
    }
    // **UNBUFFERED, BECAUSE THE INTERESTING OUTPUT IS THE OUTPUT BEFORE A CRASH.**  `stdout` redirected to a
    // pipe or a file is block-buffered, so a program that dies loses every line it had already printed - which
    // turns "it crashed at step 7" into "it crashed somewhere", and the difference is a debugging session.
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    // Load every CUDA kernel when the context is created, before the expert cache takes the free VRAM.  With the
    // default lazy loading, a kernel first used mid-prompt (MMQ for IQ3_XXS at 64K+ on a 12 GB card) found no VRAM
    // left for its code and the engine ended ("out of memory: cudaFuncSetAttribute").  Costs ~30 MB of VRAM.
    if (std::getenv("CUDA_MODULE_LOADING") == nullptr) {
#if defined(_WIN32)
        _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#else
        setenv("CUDA_MODULE_LOADING", "EAGER", 0);
#endif
    }
#if defined(_WIN32)
    // Windows' power throttling (EcoQoS) runs a process whose windows are all in the background on a hybrid CPU's
    // efficiency cores at low clocks, and the CPU lane crawled there - an i7-13700: decode 9-12 tok/s with Mantiq's
    // window focused, ~2 tok/s behind other windows, the same either way once `powercfg /powerthrottling disable`
    // named the engine (#114).  The engine opts out itself.  Resolved at runtime as PrefetchVirtualMemory is
    // (expert_source.cpp): the struct is PROCESS_POWER_THROTTLING_STATE (version 1; EXECUTION_SPEED managed, and off)
    // and 4 is ProcessPowerThrottling - a Windows without them refuses the call and nothing changes
    {
        struct Throttle { ULONG version, control, state; } off{1u, 0x1u, 0u};
        using SetInfoFn = BOOL (WINAPI*)(HANDLE, int, LPVOID, DWORD);
        const HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
        const SetInfoFn set_info = k32 ? reinterpret_cast<SetInfoFn>(GetProcAddress(k32, "SetProcessInformation")) : nullptr;
        if (set_info != nullptr) set_info(GetCurrentProcess(), 4, &off, (DWORD) sizeof off);
    }
#endif
    Options o;
    bool have_tokens = false;
    bool have_logits_stride = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", what); std::exit(2); }
            return argv[++i];
        };
        bool handled = true;
        if (a == "--help" || a == "-h") { usage(); return 0; }
        else if (a == "--pack") o.pack = next("--pack");
        else if (a == "--glm-pack") o.glm_pack = next("--glm-pack");
        else if (a == "--glm-ram-resident") {
#if defined(_WIN32)
            _putenv_s("STRATA_GLM_RAM_RESIDENT", "1");
#else
            setenv("STRATA_GLM_RAM_RESIDENT", "1", 1);
#endif
        }
        else if (a == "--parallel") {   // the sequence states (STRATA_GLM_SEQS): n conversations at once
            const int n = std::atoi(next("--parallel"));
            if (n < 1 || n > 8) { std::fprintf(stderr, "--parallel takes 1..8\n"); return 2; }
            o.parallel = n;
            set_env("STRATA_GLM_SEQS", std::to_string(n).c_str());
        }
        else if (a == "--group-experts" || a == "--no-group-experts") {   // grouped routed experts (glm_rows.cu)
            set_env("STRATA_GLM_GROUP_EXPERTS", a == "--group-experts" ? "1" : "0");
        }
        else if (a == "--glm-ram-slack") {
            const char* v = next("--glm-ram-slack");
#if defined(_WIN32)
            _putenv_s("STRATA_GLM_RAM_SLACK", v);
#else
            setenv("STRATA_GLM_RAM_SLACK", v, 1);
#endif
        }
        else if (a == "--tokens") {
            if (have_tokens) { std::fprintf(stderr, "supply one token input only\n"); return 2; }
            std::string e;
            if (!parse_i64_list(next("--tokens"), o.tokens, e)) { std::fprintf(stderr, "%s\n", e.c_str()); return 2; }
            have_tokens = true;
        }
        else if (a == "--tokens-file") {
            if (have_tokens) { std::fprintf(stderr, "supply one token input only\n"); return 2; }
            std::ifstream input(next("--tokens-file"));
            if (!input) { std::fprintf(stderr, "cannot open token file\n"); return 2; }
            std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
            if (input.bad()) { std::fprintf(stderr, "cannot read token file\n"); return 2; }
            std::string error;
            if (text.find('\0') != std::string::npos || !parse_i64_list(text.c_str(), o.tokens, error)) {
                std::fprintf(stderr, "malformed token file: %s\n", error.c_str()); return 2;
            }
            have_tokens = true;
        }
        else if (a == "--max-new") o.max_new = std::atoll(next("--max-new"));
        else if (a == "--max-context") o.max_context = std::atoll(next("--max-context"));
        else if (a == "--greedy") o.greedy = true;
        else if (a == "--seed") { o.seed = (uint64_t) std::atoll(next("--seed")); o.greedy = false; }
        else if (a == "--top-k") o.top_k = std::atoi(next("--top-k"));
        else if (a == "--top-p") o.top_p = (float) std::atof(next("--top-p"));
        else if (a == "--temperature") o.temperature = (float) std::atof(next("--temperature"));
        else if (a == "--dump-logits") o.dump_logits = next("--dump-logits");
        else if (a == "--logits-stride") {
            if (have_logits_stride) { std::fprintf(stderr, "--logits-stride must be supplied only once\n"); return 2; }
            if (!strata::program::logits_selection::parse_stride(next("--logits-stride"), o.logits_stride)) {
                std::fprintf(stderr, "--logits-stride requires a positive decimal int64\n"); return 2;
            }
            have_logits_stride = true;
        }
        else if (a == "--dump-residual") o.dump_residual = next("--dump-residual");
        else if (a == "--dump-mixed") o.dump_mixed = next("--dump-mixed");
        else if (a == "--dump-layers") o.dump_layers = next("--dump-layers");
        else if (a == "--dump-halves") o.dump_halves = next("--dump-halves");
        else if (a == "--dump-routing") o.dump_routing = next("--dump-routing");
        else if (a == "--ple-gguf") o.ple_gguf = next("--ple-gguf");
        else if (a == "--no-ple") o.no_ple = true;
        else if (a == "--ple-io") o.ple_io = next("--ple-io");
        else if (a == "--ple-row-cache") o.ple_row_cache = std::atoll(next("--ple-row-cache"));
        else if (a == "--ple-inflight") o.ple_inflight = std::atoi(next("--ple-inflight"));
        else if (a == "--ple-delay-us") o.ple_delay_us = std::atof(next("--ple-delay-us"));
        else if (a == "--ple-sync-submit") o.ple_sync_submit = true;
        else if (a == "--kv") o.kv = next("--kv");
        else if (a == "--kv-resident") o.kv_resident = std::atoll(next("--kv-resident"));
        else if (a == "--kv-streaming") o.kv_streaming = next("--kv-streaming");
        else if (a == "--stream-token") o.stream_token = true;
        else if (a == "--check-logits") o.check_logits = true;
        else if (a == "--gr-fp32-activations") o.gr_fp32_activations = true;
        else if (a == "--gr-native-mmvf") o.gr_native_mmvf = true;
        else if (a == "--native-bf16") o.native_bf16 = true;
        else if (a == "--native-bf16-extra") o.native_bf16_extra = true;
        else if (a == "--native-ple-key") o.native_ple_key = true;
        else if (a == "--native-moe-combine") o.native_moe_combine = true;
        else if (a == "--native-gdn") o.native_gdn = true;
        else if (a == "--native-flash-attn-short") o.native_flash_attn_short = true;
        else if (a == "--native-qsa-indexer") o.native_qsa_indexer = true;
        else if (a == "--native-qsa") o.native_qsa = true;
        else if (a == "--native-rope") o.native_rope = true;
        else if (a == "--native-ple-postops") o.native_ple_postops = true;
        else if (a == "--native-router") o.native_router = true;
        else if (a == "--cpu-oracle-q8-0") o.cpu_oracle_q8_0 = true;
        else if (a == "--native") o.native_preset = next("--native");
        else if (a == "--native-head-gguf") o.native_head_gguf = next("--native-head-gguf");
        else if (a == "--native-dense-gguf") o.native_dense_gguf.push_back(next("--native-dense-gguf"));
        else if (a == "--no-capture") o.no_capture = true;
        else if (a == "--no-pool") o.no_pool = true;
        else if (a == "--sync-every-layer") o.sync_every_layer = true;
        else if (a == "--stage-timing") o.stage_timing = true;
        else if (a == "--graph-only") o.graph_only = true;
        else if (a == "--gpu-only-full") o.gpu_only_full = true;
        else if (a == "--pool-workers") o.pool_workers = std::atoi(next("--pool-workers"));
        else if (a == "--no-host-worker") o.no_host_worker = true;
        else if (a == "--no-ple-prefetch") o.no_ple_prefetch = true;
        else if (a == "--expert-cache") {
            const std::string v = next("--expert-cache");
            o.expert_cache = (v == "auto") ? -1 : std::atoi(v.c_str());
        }
        else handled = false;
        if (!handled) {   // (a second chain: MSVC stops an if-else chain this long, C1061 "blocks nested too deeply")
        if (a == "--expert-cache-device1") o.expert_cache_remote[0] = std::atoi(next("--expert-cache-device1"));
        else if (a == "--expert-cache-device2") o.expert_cache_remote[1] = std::atoi(next("--expert-cache-device2"));
        else if (a == "--expert-cache-device3") o.expert_cache_remote[2] = std::atoi(next("--expert-cache-device3"));
        else if (a == "--expert-cache-remote-placement")
            o.expert_cache_remote_placement = next("--expert-cache-remote-placement");
        else if (a == "--vram-reserve-mib") {
            o.vram_reserve_mib = std::atoi(next("--vram-reserve-mib"));
            o.vram_reserve_given = true;
        }
        else if (a == "--vram-reserve-later-mib") o.vram_reserve_later_mib = std::atoi(next("--vram-reserve-later-mib"));
        else if (a == "--prefill") {
            const std::string v = next("--prefill");
            o.prefill_arg = v;
            o.prefill_auto = v == "auto";
            o.prefill_chunk = o.prefill_auto ? 8192 : std::atoll(v.c_str());
        }
        else if (a == "--no-split-rows") o.no_split_rows = true;
        else if (a == "--no-prefill-borrow") o.no_prefill_borrow = true;
        else if (a == "--prefill-until") o.prefill_until = std::atoll(next("--prefill-until"));
        else if (a == "--dump-final-r") o.dump_final_r = next("--dump-final-r");
        else if (a == "--spec") o.spec = std::atoi(next("--spec"));
        else if (a == "--spec-oracle") o.spec_oracle = next("--spec-oracle");
        else if (a == "--spec-follow") o.spec_follow = next("--spec-follow");
        else if (a == "--spec-follow-save") o.spec_follow_save = next("--spec-follow-save");
        else if (a == "--spec-corrupt") o.spec_corrupt = std::atoi(next("--spec-corrupt"));
        else if (a == "--mtp") o.mtp = next("--mtp");
        else if (a == "--mtp-window") o.mtp_window = std::atoll(next("--mtp-window"));
        else if (a == "--pcie-frac") o.pcie_frac = std::atof(next("--pcie-frac"));
        else if (a == "--adapt-every") o.adapt_every = std::atoi(next("--adapt-every"));
        else if (a == "--adapt-gain") o.adapt_gain = (float) std::atof(next("--adapt-gain"));
        else if (a == "--tail-skip") o.tail_skip = std::max(0, std::atoi(next("--tail-skip")));
        else if (a == "--spec-min-p" || a == "--spec-draft-p-min") {
            // (--spec-draft-p-min is llama.cpp's --draft-p-min name for the same gate: the minimum selector
            //  confidence a DFlash2 draft needs to be kept, and the MTP's per-draft probability floor)
            o.spec_min_p = std::atof(next("--spec-min-p"));
            o.spec_min_p_set = true;
        }
        else if (a == "--spec-draft-n-max") o.spec_draft_n_max = std::max(0, std::atoi(next("--spec-draft-n-max")));
        else if (a == "--stop-eos") { o.stop_eos = true; o.eos_given = true; }
        else if (a == "--spec-split") o.spec_split = 1;
        else if (a == "--layer-split") o.layer_split = next("--layer-split");
        else if (a == "--dflash") o.dflash = next("--dflash");
        else if (a == "--dflash-tap-override") {
            const std::string v = next("--dflash-tap-override");
            o.dflash_taps.clear();
            size_t pos = 0;
            while (pos <= v.size()) {
                const size_t comma = v.find(',', pos);
                const std::string tok = v.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                if (!tok.empty()) {
                    const bool numeric = tok.find_first_not_of("-0123456789") == std::string::npos;
                    o.dflash_taps.push_back(numeric ? std::atoi(tok.c_str()) : -1);   // (-1: GlmDflash::load refuses it by name)
                }
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }
        else if (a == "--draft") o.draft = next("--draft");
        else if (a == "--draft-model") o.draft_model = next("--draft-model");
        else if (a == "--draft-tap") o.draft_tap = next("--draft-tap");
        else if (a == "--draft-conf") { o.draft_conf = std::atof(next("--draft-conf")); o.draft_conf_set = true; }
        else if (a == "--draft-fallback") o.draft_fallback = next("--draft-fallback");
        else if (a == "--mtp-draft-vocab") o.mtp_draft_vocab = next("--mtp-draft-vocab");
        else if (a == "--split-device") o.split_device = next("--split-device");
        else if (a == "--pcie-mode") o.pcie_mode = next("--pcie-mode");
        else if (a == "--serve") o.serve = true;
        else if (a == "--repl") o.repl = true;
        else if (a == "--vision") o.vision = true;
        else if (a == "--prompt-cache") {
            o.prompt_cache = std::max(0, std::atoi(next("--prompt-cache")));
            o.prompt_cache_given = true;
        }
        else if (a == "--prompt-cache-ram") o.prompt_cache_ram_mib = std::max(0LL, std::atoll(next("--prompt-cache-ram")));
        else if (a == "--prompt-cache-every") o.prompt_cache_every = std::max(0LL, std::atoll(next("--prompt-cache-every")));
        else if (a == "--max-checkpoints") {
            o.prompt_cache = std::max(0, std::atoi(next("--max-checkpoints")));
            o.prompt_cache_given = true;
            if (o.prompt_cache == 0) o.prompt_cache_ram_mib = 0;   // 0 disables the pool, snapshots included
        }
        else if (a == "--checkpoint-stride") o.prompt_cache_every = std::atoll(next("--checkpoint-stride"));
        else if (a == "--checkpoint-ram-mib") o.prompt_cache_ram_mib = std::atoll(next("--checkpoint-ram-mib"));
        else if (a == "--prompt-cache-root") o.prompt_cache_root = std::max(0LL, std::atoll(next("--prompt-cache-root")));
        else if (a == "--kv-shift") o.kv_shift = next("--kv-shift");
        else if (a == "--kv-shift-min") o.kv_shift_min_block = std::max(0LL, std::atoll(next("--kv-shift-min")));
        else if (a == "--turn-token") o.turn_token = std::atoll(next("--turn-token"));
        else if (a == "--short-read") o.short_read = std::max(0LL, std::atoll(next("--short-read")));
        else if (a == "--suffix-draft") o.suffix_draft = std::max(0, std::atoi(next("--suffix-draft")));
        else if (a == "--mtp-max-t") o.mtp_max_t = std::max(0, std::atoi(next("--mtp-max-t")));
        else if (a == "--lookup-max-t") o.lookup_max_t = std::max(0, std::atoi(next("--lookup-max-t")));
        else if (a == "--lookup-sizes") o.lookup_sizes = next("--lookup-sizes");
        else if (a == "--prompt-window") o.prompt_window = std::max(0, std::atoi(next("--prompt-window")));
        else if (a == "--control-vector") o.cvec_files.push_back({next("--control-vector"), 1.0f});
        else if (a == "--control-vector-scaled") {
            // FILE:SCALE, comma-separated; the LAST colon splits, so a Windows path (C:\...) keeps its drive
            std::stringstream list(next("--control-vector-scaled"));
            std::string item;
            while (std::getline(list, item, ',')) {
                const size_t colon = item.rfind(':');
                char* end = nullptr;
                const float sc = colon == std::string::npos ? 0.0f : std::strtof(item.c_str() + colon + 1, &end);
                if (colon == std::string::npos || colon == 0 || end == item.c_str() + colon + 1 || *end != '\0') {
                    std::fprintf(stderr, "--control-vector-scaled: expected FILE:SCALE, got '%s'\n", item.c_str());
                    return 2;
                }
                o.cvec_files.push_back({item.substr(0, colon), sc});
            }
        }
        else if (a == "--control-vector-layer-range") {
            o.cvec_first = std::atoi(next("--control-vector-layer-range"));
            o.cvec_last = std::atoi(next("--control-vector-layer-range"));
        }
        else if (a == "--cvec-mode") {
            const std::string m = next("--cvec-mode");
            if (m == "project") o.cvec_mode = 0;
            else if (m == "add") o.cvec_mode = 1;
            else { std::fprintf(stderr, "--cvec-mode: add or project, got '%s'\n", m.c_str()); return 2; }
        }
        else if (a == "--cvec-dir") {
            const std::string d = next("--cvec-dir");
            if (d == "per-layer") o.cvec_single = -1;
            else if (d.rfind("single:", 0) == 0) o.cvec_single = std::atoi(d.c_str() + 7);
            else { std::fprintf(stderr, "--cvec-dir: per-layer or single:L, got '%s'\n", d.c_str()); return 2; }
        }
        else if (a == "--no-spec-split") o.spec_split = 0;
        else if (a == "--eos-ids") {
            std::string e;
            if (!parse_i64_list(next("--eos-ids"), o.eos_ids, e)) { std::fprintf(stderr, "--eos-ids: %s\n", e.c_str()); return 2; }
            o.stop_eos = true;
            o.eos_given = true;
        }
        else if (a == "--adapt-swaps") o.adapt_swaps = std::atoi(next("--adapt-swaps"));
        else if (a == "--expert-cache-cpu-order") o.expert_cache_cpu_order = true;
        else if (a == "--expert-cache-per-layer") o.expert_cache_per_layer = true;
        else if (a == "--expert-cache-evict") o.expert_cache_evict = true;
        else if (a == "--expert-mirror") o.expert_mirror = true;
        else if (a == "--no-hit-poke") o.no_hit_poke = true;
        else if (a == "--expert-profile") o.expert_profile = next("--expert-profile");
        else if (a == "--expert-profile-save") o.expert_profile_save = next("--expert-profile-save");
        else if (a == "--expert-profile-save-every")
            o.expert_profile_save_min = std::atof(next("--expert-profile-save-every"));
        else if (a == "--gpu-stages") o.gpu_stages = true;
        else if (a == "--mmap-experts") o.mmap_experts = true;
        else if (a == "--experts-from-gguf") {
            o.experts_from_gguf = next("--experts-from-gguf");
            if (o.experts_from_gguf != "auto" && o.experts_from_gguf != "on" && o.experts_from_gguf != "off") {
                std::fprintf(stderr, "mntq generate: --experts-from-gguf takes auto, on or off\n");
                return 2;
            }
        }
        else if (a == "--resident-cpu-experts") o.resident_cpu_experts = true;
        else if (a == "--stats") o.stats = true;
        else if (a == "--shared-late") o.shared_late = true;
        else if (a == "--keep-canonical") o.keep_canonical = true;
        else if (a == "--no-token-graph") o.no_token_graph = true;
        else if (a == "--no-fused-gr") o.no_fused_gr = true;
        else if (a == "--no-fast-attn") o.no_fast_attn = true;
        else if (a == "--no-publish-kernel") o.no_publish_kernel = true;
        else if (a == "--no-fused-gdn") o.no_fused_gdn = true;
        else if (a == "--no-fast-select") o.no_fast_select = true;
        else {
            // An unknown flag is an ERROR and not a warning: a typo'd `--max-neww` that silently generated 16
            // tokens would look like a working run.
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            usage();
            return 2;
        }
        }
    }
    // --tail-skip: the flag, or STRATA_TAIL_SKIP so an A/B can switch it without editing the config.
    if (o.tail_skip <= 0) {
        if (const char* ts = std::getenv("STRATA_TAIL_SKIP")) o.tail_skip = std::max(0, std::atoi(ts));
    }
    // ---- the ARCHITECTURE, read before anything qwen4exp-shaped.    //
    // Two checks below this point assume the model is qwen4exp BEFORE either looks at it: `--native` is
    // required to pair with `--ple-gguf` (PLE is a qwen4exp key), and `cpu_require_expert_support` demands
    // AVX-512 for the canonical Q2_0 CPU expert kernel.  A qwen35moe file has neither a PLE key nor an
    // AVX-512 story.  Reading `general.architecture` here, where nothing has been assumed yet, is what lets
    // the checks below branch on the FACT of the architecture rather than on a zeroed dimension.
    // (the arch used to be refused here; `g0`/`g` below are now built from
    // `qwen35moe_geometry()` when this flag is set, and the layers carry plain GQA / GDN with no PLE.)
    bool model_is_qwen35moe = false;
    int64_t qwen35moe_layers = 0, qwen35moe_experts = 0, qwen35moe_top_k = 0;
    if (!o.native_preset.empty()) {
        try {
            strata::GgufFile probe(o.native_preset);
            // BOTH spellings in the wild: llama.cpp's canonical "glm5-next" and unsloth's "glm5next", and
            // for this one the qwen35moe family name with the bare "qwen35" some converters emit.
            if (const strata::MetaValue* v = probe.get("general.architecture");
                v != nullptr && v->type == strata::MetaType::STRING &&
                (v->s == "qwen35moe" || v->s == "qwen35")) {
                model_is_qwen35moe = true;
                const strata::MetaValue* ne = probe.get("qwen35moe.expert_count");
                const strata::MetaValue* nl = probe.get("qwen35moe.block_count");
                const strata::MetaValue* nk = probe.get("qwen35moe.expert_used_count");
                const strata::MetaValue* nx = probe.get("qwen35moe.nextn_predict_layers");
                qwen35moe_experts = ne != nullptr ? (int64_t) ne->u : 0;
                // `block_count` counts the MTP block too; the trunk is everything before it (`nextn.*` is a
                // separate module, not a served layer)
                qwen35moe_layers = (nl != nullptr ? (int64_t) nl->u : 0) - (nx != nullptr ? (int64_t) nx->u : 0);
                qwen35moe_top_k = nk != nullptr ? (int64_t) nk->u : 0;
                std::fprintf(stderr,
                             "mntq generate: %s declares architecture %s (Qwen3.5-MoE, %lld trunk layers,\n"
                             "mntq generate: %lld routed experts, top-%lld) - served by the qwen35moe path\n"
                             "mntq generate: (plain GQA + qk-norms + partial RoPE, plain residual, no indexer,\n"
                             "mntq generate: no PLE).\n",
                             o.native_preset.c_str(), v->s.c_str(), (long long) qwen35moe_layers,
                             (long long) qwen35moe_experts, (long long) qwen35moe_top_k);
            }
        } catch (const std::exception&) {
            // an unreadable --native is reported below, by the qwen4exp path, with its own context
        }
    }
    // ---- the glm5-next pack path (M3.1): BEFORE every qwen4exp-shaped check below (this driver's
    // session/graph machinery is qwen4exp's; a GLM pack runs the verified Glm5Model runner instead,
    // see glm_pack_generate).  --glm-pack with an explicit non-default --pack is almost certainly a
    // mistake worth saying out loud.
    // --kv-streaming on|off: on streams with --kv-resident's window (32768 when it gives none), off keeps every cell in
    // VRAM whatever --kv-resident says. Unset at a long context: auto-on - the whole KV in VRAM leaves no room
    // for the expert cache (0 slots, and a solo DFlash2 load then dies on its scratch allocation), which ended
    // the start outright at 262144 tokens on an 8 GB card. An explicit off still stands (and may do exactly that).
    if (o.kv_streaming.empty() && o.kv_resident == 0 && o.max_context > 65536 && o.glm_pack.empty()) {
        o.kv_resident = 32768;
        std::fprintf(stderr, "mntq generate: KV streaming auto-on (%lld-token context: the whole KV in VRAM would "
                             "leave no room for the expert cache)\n", (long long) o.max_context);
    }
    if (!o.kv_streaming.empty()) {
        if (o.kv_streaming == "on") {
            if (o.kv_resident <= 0) o.kv_resident = 32768;
        } else if (o.kv_streaming == "off") {
            o.kv_resident = 0;
        } else {
            std::fprintf(stderr, "mntq generate: --kv-streaming takes on or off (not %s)\n", o.kv_streaming.c_str());
            return 2;
        }
    }
    if (!o.glm_pack.empty()) {
        // --kv int8 on the GLM path: the INT8 latent cache (Glm5Model::lat_q8_, read at load)
        if (o.kv == "int8" && std::getenv("STRATA_GLM_KV_INT8") == nullptr) set_env("STRATA_GLM_KV_INT8", "1");
        // --kv-resident N: KV streaming of the DSA latent cache (Glm5Model::kv_resident_cells, read at load)
        if (o.kv_resident < 0) {
            std::fprintf(stderr, "mntq generate: --kv-resident must be 0 or more\n");
            return 2;
        }
        if (o.kv_resident > 0 && std::getenv("STRATA_GLM_KV_RESIDENT") == nullptr)
            set_env("STRATA_GLM_KV_RESIDENT", std::to_string(o.kv_resident).c_str());
        if (o.kv_streaming == "off") set_env("STRATA_GLM_KV_RESIDENT", "0");   // (off whatever the environment says)
        // the expert pool's size, set in the config's args (the engine reads them as STRATA_GLM_EXPERT_CACHE,
        // STRATA_GLM_RESERVE_MB and STRATA_GLM_RESERVE_LATER_MB; given here, they win over the environment):
        // --expert-cache auto | N (0 = auto), --vram-reserve-mib N, --vram-reserve-later-mib N
        if (o.expert_cache < -1) {
            std::fprintf(stderr, "mntq generate: --expert-cache takes auto or a number of experts\n");
            return 2;
        }
        if ((o.vram_reserve_given && o.vram_reserve_mib < 0) || o.vram_reserve_later_mib < -1) {
            std::fprintf(stderr, "mntq generate: --vram-reserve-mib and --vram-reserve-later-mib take 0 or more MiB\n");
            return 2;
        }
        if (o.expert_cache != 0)
            set_env("STRATA_GLM_EXPERT_CACHE", o.expert_cache < 0 ? "auto" : std::to_string(o.expert_cache).c_str());
        if (o.vram_reserve_given) set_env("STRATA_GLM_RESERVE_MB", std::to_string(o.vram_reserve_mib).c_str());
        if (o.vram_reserve_later_mib >= 0)
            set_env("STRATA_GLM_RESERVE_LATER_MB", std::to_string(o.vram_reserve_later_mib).c_str());
        if (o.pack != "pack/full") {
            std::fprintf(stderr, "mntq generate: note: --glm-pack supersedes --pack (%s ignored)\n", o.pack.c_str());
        }
        return glm_pack_generate(o);
    }
    // Layer split (multi-GPU): the later stages run layers [K_i, K_i+1) on their own GPUs (--split-device, default
    // the next visible ones); "auto" places the K from each GPU's free VRAM once the weights are in (below).  Across
    // GPUs, not yet: KV streaming, images, control vectors, the helper caches (--expert-cache-remote), and lending
    // cache slots to the prompt path (each stage's prompt path has its own buffers).
    const bool pcie_given = o.pcie_frac >= 0.0;
    std::vector<int64_t> split_at;
    std::vector<int> split_devs;
    bool split_auto = false, split_same = false;
    if (!o.layer_split.empty()) {
        int n_dev = 1;
        if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) n_dev = 1;
        cudaGetLastError();
        auto ints = [](const std::string& str, auto& out) -> bool {
            using V = typename std::decay_t<decltype(out)>::value_type;
            size_t a = 0;
            while (a < str.size()) {
                size_t b = str.find(',', a);
                if (b == std::string::npos) b = str.size();
                const std::string t = str.substr(a, b - a);
                if (t.empty() || t.find_first_not_of("0123456789") != std::string::npos) return false;
                out.push_back((V) std::atoll(t.c_str()));
                a = b + 1;
            }
            return !out.empty();
        };
        split_auto = o.layer_split == "auto";
        bool ok = o.serve && (split_auto || ints(o.layer_split, split_at));
        if (ok && !o.split_device.empty()) ok = ints(o.split_device, split_devs);
        else if (ok)
            for (int d = 1; d < n_dev && (split_auto || split_devs.size() < split_at.size()); ++d) split_devs.push_back(d);
        if (ok && !split_auto && split_devs.empty() && split_at.size() == 1) split_devs.push_back(0);   // one GPU
        split_same = ok && split_devs.size() == 1 && split_devs[0] == 0 && !split_auto;
        if (ok && split_auto && split_devs.empty()) {
            std::fprintf(stderr, "mntq generate: --layer-split auto: one GPU visible, so no split\n");
            o.layer_split.clear();
            split_auto = false;
        } else if (ok) {
            ok = (split_auto || split_at.size() == split_devs.size()) && split_devs.size() < (size_t) SplitDrive::kMax;
            for (size_t i = 0; ok && i < split_at.size(); ++i) ok = split_at[i] >= 2 && (i == 0 || split_at[i] > split_at[i - 1]);
            for (size_t i = 0; ok && !split_same && i < split_devs.size(); ++i) {
                ok = split_devs[i] > 0 && split_devs[i] < n_dev;
                for (size_t j = 0; ok && j < i; ++j) ok = split_devs[i] != split_devs[j];
            }
        }
        if (!ok) {
            std::fprintf(stderr, "mntq generate: --layer-split K[,K2..]|auto needs --serve, rising K from 2, and one "
                                 "distinct GPU per K in --split-device (1..%d; or 0 with one K: the same GPU)\n", n_dev - 1);
            return 2;
        }
    }
    const bool multi_gpu = !split_devs.empty() && !split_same;
    if (o.resident_cpu_experts && (!o.mmap_experts || o.expert_profile.empty() || o.adapt_every != 0)) {
        std::fprintf(stderr, "mntq generate: --resident-cpu-experts requires --mmap-experts, a static --expert-profile and --adapt-every 0\n");
        return 2;
    }
    if (o.resident_cpu_experts &&
        (!o.layer_split.empty() || o.expert_cache_remote[0] > 0 || o.expert_cache_remote[1] > 0 ||
         o.expert_cache_remote[2] > 0)) {
        std::fprintf(stderr, "mntq generate: --resident-cpu-experts does not support layer splits or remote expert caches\n");
        return 2;
    }
    // the helper-GPU expert caches (--expert-cache-remote): CUDA1..3 on one GPU; with a layer
    // split, the visible GPUs no stage runs on, in order
    int remote_dev[3] = {1, 2, 3};
    if (multi_gpu) {
        if (o.expert_profile.empty()) {
            std::fprintf(stderr, "mntq generate: a layer split across GPUs needs --expert-profile\n");
            return 2;
        }
        o.no_prefill_borrow = true;   // each stage's prompt path has its own buffers
        int n_vis = 1;
        if (cudaGetDeviceCount(&n_vis) != cudaSuccess || n_vis < 1) n_vis = 1;
        cudaGetLastError();
        int next_free = 1;
        for (int r = 0; r < 3; ++r) {
            if (o.expert_cache_remote[(size_t) r] <= 0) continue;
            while (next_free < n_vis &&
                   std::find(split_devs.begin(), split_devs.end(), next_free) != split_devs.end()) ++next_free;
            if (next_free >= n_vis) {
                std::fprintf(stderr, "mntq generate: --expert-cache-remote with a layer split needs a GPU that runs no "
                                     "stage (%d visible, %zu used by the split)\n", n_vis, split_devs.size() + 1);
                return 2;
            }
            remote_dev[r] = next_free++;
        }
        std::string devs;
        for (const int d : split_devs) devs += (devs.empty() ? "" : ",") + std::to_string(d);
        std::fprintf(stderr, "mntq generate: layer split across %zu GPUs: CUDA0, then CUDA%s (split %s)\n",
                     split_devs.size() + 1, devs.c_str(), o.layer_split.c_str());
    }
    if (!have_tokens && o.serve) {   // plan v0.3 P8: requests bring their own tokens
        o.tokens = {248045};
        o.max_new = 1;
        have_tokens = true;
        o.stop_eos = true;
    }
    if (!have_tokens) {
        std::fprintf(stderr, "mntq generate: --tokens is required (this build has no tokenizer; see the "
                             "header of src/program/generate.cpp)\n");
        usage();
        return 2;
    }

    if ((o.ple_io != "direct" && o.ple_io != "mmap" && o.ple_io != "ram") || o.ple_row_cache < 0 || o.ple_inflight < 1 ||
        o.ple_inflight > 1024 || !(o.ple_delay_us >= 0)) {
        std::fprintf(stderr, "mntq generate: invalid --ple-io/--ple-row-cache/--ple-inflight/--ple-delay-us\n");
        return 2;
    }
    if (o.kv == "q4") o.kv = "q4_0";
    if (o.kv != "fp16" && o.kv != "int8" && o.kv != "q4_0" && o.kv != "k8v4") {
        std::fprintf(stderr, "mntq generate: --kv must be fp16, int8, q4_0 or k8v4\n");
        return 2;
    }
    strata::core::qsa_set_kv_int8(o.kv == "int8");
    strata::core::qsa_set_kv_q4(o.kv == "q4_0");   // PR #21: 4-bit codes after a Hadamard rotation (kv_q4.hpp)
    strata::core::qsa_set_kv_hybrid(o.kv == "k8v4");   // K8V4: INT8 K + rotated Q4_0 V, 816 B/cell
    if (o.kv_resident < 0) {
        std::fprintf(stderr, "mntq generate: --kv-resident must be >= 0\n");
        return 2;
    }
    if (o.kv == "k8v4" && o.kv_resident > 0) {
        std::fprintf(stderr, "mntq generate: --kv k8v4 does not support --kv-resident streaming (yet)\n");
        return 2;
    }
    strata::core::qsa_set_kv_resident(o.kv_resident);
    if (o.lookup_max_t < 0) {
        const char* lme = std::getenv("MNTQ_LOOKUP_MAX_T");
        if (lme != nullptr) {
            o.lookup_max_t = std::max(0, std::atoi(lme));
        } else {
            // The measured win is specific: one visible CUDA GPU, no layer split, suffix lookup enabled, and the
            // narrow MTP whose MMVQ graphs we tested.  Everything else keeps the old off-by-default behaviour.
            int n_dev = 0;
            const cudaError_t ce = cudaGetDeviceCount(&n_dev);
            cudaGetLastError();
            const bool one_cuda_gpu = ce == cudaSuccess && n_dev == 1;
            o.lookup_max_t = (one_cuda_gpu && !multi_gpu && o.suffix_draft > 0 && o.spec >= 2 && o.mtp_max_t > 0)
                                 ? 12
                                 : 0;
        }
    }
    o.lookup_max_t = std::min(o.lookup_max_t, (int) strata::spec::DraftPolicy::kMaxT);
    // Prompt lookup (the suffix drafter, on by default): the MTP keeps its --spec windows and a lookup window may be
    // up to 2 tokens longer; the draft policy (strata/spec/draft_policy.hpp) takes one only where it pays. Code
    // edits +6-11%, ordinary text unchanged. --suffix-draft 0 turns it off.
    if (o.suffix_draft > 0 && o.spec >= 2 && o.mtp_max_t == 0) {
        o.mtp_max_t = o.spec;
        o.spec = std::min(o.spec + 2, 8);   // the decode window cap: 2 drafts over --spec; NOT kVerifyMaxT
    }
    o.mtp_load_t = o.spec;   // the old decode width: lookup may widen o.spec below, but the MTP drafter keeps this
    // --lookup-max-t: only the lookup's windows grow.  The MTP stays at --mtp-max-t; the policy's size mask below
    // keeps it from ever drafting a wide window.  Upstream's one-GPU CUDA measurements found 12 best on rewrites.
    if (o.lookup_max_t > 0 && o.suffix_draft > 0 && o.spec >= 2)
        o.spec = std::max(o.spec, std::min(o.lookup_max_t, (int) strata::spec::DraftPolicy::kMaxT));
#if defined(STRATA_HAVE_DFLASH2)
    // --draft dflash2 (the DF2P pack): the block is 8 rows (anchor + 7 drafts), so the window never
    // widens past 8 on this source; the suffix widening above is the MTP path's and is skipped there.
    if (o.draft == "dflash2") {
        if (!o.dflash.empty()) {
            std::fprintf(stderr, "mntq generate: --draft dflash2 and --dflash (the GGUF drafter) are exclusive\n");
            return 2;
        }
        if (o.draft_model.empty()) {
            std::fprintf(stderr, "mntq generate: --draft dflash2 needs --draft-model PACK (tools/dflash2_pack.py)\n");
            return 2;
        }
        if (o.spec < 2) {
            std::fprintf(stderr, "mntq generate: --draft dflash2 needs --spec 2 or more\n");
            return 2;
        }
        if (!o.draft_tap.empty()) {
            strata::core::tap_plan::Style style;
            if (!strata::core::tap_plan::parse_style(o.draft_tap.c_str(), &style)) {
                std::fprintf(stderr, "mntq generate: --draft-tap takes output or block-input\n");
                return 2;
            }
        }
        if (o.spec > 8) o.spec = 8;
    } else if (o.draft != "mtp") {
        std::fprintf(stderr, "mntq generate: --draft takes mtp or dflash2\n");
        return 2;
    }
#else
    if (o.draft == "dflash2") {
        std::fprintf(stderr, "mntq generate: --draft dflash2 needs a CUDA build with the DFlash2 kernels\n");
        return 2;
    }
#endif
    if (o.kv_shift != "auto" && o.kv_shift != "on" && o.kv_shift != "off") {
        std::fprintf(stderr, "mntq generate: --kv-shift takes auto, on or off\n");
        return 2;
    }
    if (o.prompt_cache_every < 0 || o.prompt_cache_ram_mib < 0) {
        std::fprintf(stderr, "mntq generate: --checkpoint-stride and --checkpoint-ram-mib must be 0 or more\n");
        return 2;
    }
    // --prompt-window: the teacher-forced prompt read's window for a native pack the batched path does not cover.
    // 0 keeps the old --spec-sized window.  The verifier's arena and every per-window buffer are sized by the
    // window it is `init`ed with, so this must be settled before the first `init` below.
    if (o.prompt_window > 0) o.prompt_window = std::min(o.prompt_window, (int) strata::kernels::kVerifyMaxT);
    // Serve: use a wider prompt window by default to reduce prompt-read rounds (faster first token on long prompts).
    if (o.serve && o.prompt_window <= 0) o.prompt_window = std::min(64, (int) strata::kernels::kVerifyMaxT);
    const int ver_max_t = std::max((int) o.spec, o.prompt_window);
    strata::core::layer_set_shared_early(!o.shared_late);
    if (!o.native_preset.empty()) {
        if (!model_is_qwen35moe && (o.no_ple || o.ple_gguf.empty())) {
            std::fprintf(stderr, "mntq generate: --native requires --ple-gguf (the PLE key is native too)\n");
            return 2;
        }
        o.stream_token = true;
        o.gr_native_mmvf = true;
        o.native_bf16 = o.native_bf16_extra = true;
        o.native_moe_combine = o.native_gdn = o.native_router = true;
        o.native_qsa = o.native_rope = true;
        // qwen35moe has NO PLE and NO DSA indexer: the native kernels that read either stay OFF, and the
        // full-attention layers take the indexer-free GQA path (layer.cpp sets that from `arch`).
        o.native_ple_key = !model_is_qwen35moe;
        o.native_qsa_indexer = !model_is_qwen35moe;
        o.native_ple_postops = !model_is_qwen35moe;
        if (o.native_head_gguf.empty()) o.native_head_gguf = o.native_preset;
        if (o.native_dense_gguf.empty()) {
            // every shard of the model (<name>-0000N-of-0000M.gguf beside --native), then the PLE shard: a split
            // may put any layer in any shard (Swift's GGUFs: layers 13-47 in shard 2, the PLE table in shard 1)
            o.native_dense_gguf = model_shards(o.native_preset);
            if (!o.ple_gguf.empty() &&
                std::find(o.native_dense_gguf.begin(), o.native_dense_gguf.end(), o.ple_gguf) == o.native_dense_gguf.end())
                o.native_dense_gguf.push_back(o.ple_gguf);
        }
        // Plan v0.3 (24 Sep): the CPU experts stay on the VNNI kernel.  The llama.cpp-CPU-exact q8_0 contract
        // cost 27.0 vs 17.2 ms/token of pool time and G-C does not need it; `--cpu-oracle-q8-0` still selects it.
    }
    if (o.logits_stride > 1 && (o.max_new != 1 || o.dump_logits.empty())) {
        std::fprintf(stderr, "mntq generate: --logits-stride > 1 requires --max-new 1 and --dump-logits\n");
        return 2;
    }
    if (o.no_ple && !o.ple_gguf.empty()) {
        std::fprintf(stderr, "mntq generate: --no-ple and --ple-gguf are mutually exclusive\n");
        return 2;
    }
    if (o.native_ple_postops && o.no_ple) {
        std::fprintf(stderr, "mntq generate: --native-ple-postops requires PLE enabled\n");
        return 2;
    }
    if (!o.no_ple && o.ple_gguf.empty() && !model_is_qwen35moe) {
        std::fprintf(stderr, "mntq generate: --ple-gguf is required; --no-ple explicitly enables a diagnostic ablation\n");
        return 2;
    }
    // P7 audit: positions, cells and pooled-block indices are cast to int32 on the device path.
    if (o.max_context > 2147483647LL - 8) {
        std::fprintf(stderr, "mntq generate: --max-context must be below 2^31\n");
        return 2;
    }
    if (o.max_new <= 0 || o.max_context <= 0 || o.max_new > o.max_context ||
        o.tokens.size() > (size_t) (o.max_context - o.max_new)) {
        std::fprintf(stderr, "mntq generate: positive --max-new and --max-context must fit the prompt and generation\n");
        return 2;
    }
    if (!std::isfinite(o.temperature) || o.temperature < 0 || !std::isfinite(o.top_p) ||
        o.top_p <= 0 || o.top_p > 1 || o.top_k < 0 || o.expert_cache < -1 ||
        o.pool_workers < 0 || std::any_of(o.expert_cache_remote.begin(), o.expert_cache_remote.end(),
                                           [](int slots) { return slots < 0; }) ||
        (o.expert_cache_remote[1] > 0 && o.expert_cache_remote[0] == 0) ||
        (o.expert_cache_remote[2] > 0 && o.expert_cache_remote[1] == 0)) {
        std::fprintf(stderr, "mntq generate: invalid sampling or resource parameter\n");
        return 2;
    }
    if (o.expert_cache_remote_placement != "stripe" && o.expert_cache_remote_placement != "layer") {
        std::fprintf(stderr, "mntq generate: --expert-cache-remote-placement must be stripe or layer\n");
        return 2;
    }

    if (o.native_flash_attn_short && o.max_context > 256) {
        std::fprintf(stderr, "mntq generate: --native-flash-attn-short requires --max-context <=256\n");
        return 2;
    }
    if (o.native_flash_attn_short && (o.gpu_only_full || o.graph_only || o.gpu_stages)) {
        std::fprintf(stderr, "mntq generate: --native-flash-attn-short requires the normal decode loop for status validation\n");
        return 2;
    }
    if (o.native_ple_key && (o.native_dense_gguf.empty() || o.no_ple)) {
        std::fprintf(stderr, "mntq generate: --native-ple-key requires PLE and --native-dense-gguf\n");
        return 2;
    }
    if (o.cpu_oracle_q8_0 && (o.expert_cache != 0 || !o.expert_profile.empty())) {
        std::fprintf(stderr, "mntq generate: --cpu-oracle-q8-0 cannot be combined with --expert-cache or --expert-profile until the GPU expert contract matches\n");
        return 2;
    }

    // **BEFORE ANYTHING ELSE.**  The CPU expert kernel is AVX-512 (VNNI + VBMI) and its translation unit is
    // compiled `/arch:AVX512`, so on a CPU without those features it does not fail - it executes an illegal
    // instruction at some unpredictable token.  Refusing at second zero is the whole point of P2.S3's check.
    strata::kernels::cpu::expert_set_oracle_q8_0(o.cpu_oracle_q8_0);

    std::string err;
    if (!o.native_head_gguf.empty() && !o.stream_token) {
        std::fprintf(stderr, "--native-head-gguf requires --stream-token\n");
        return 2;
    }
    // Plan v0.3 P6: where the experts live.  A native pack (tools/iq_pack.py: the IQ2_XS / IQ3_XXS files) keeps
    // every quantized tensor in its GGUF form, so it needs --native (the dense projections, head and embedding
    // come from the model file) and runs its experts in verify windows only (--spec).
    //
    // `g0` is the model's OWN geometry, resolved once here and reused for every buffer below: for qwen4exp it is
    // the canonical default, unchanged; for qwen35moe it is 40 trunk layers x 256 experts x 2048 wide with no
    // hyper-connections and no indexer (`layout.hpp:qwen35moe_geometry`).  Reading it from the flag and not from
    // a zeroed dimension is the whole point of the arch read above.
    const strata::core::ModelGeometry g0 = model_is_qwen35moe
        ? strata::core::qwen35moe_geometry()
#if defined(MNTQ_GEOM_Q4_LITE)
        : strata::core::q4_lite_geometry();
#else
        : strata::core::ModelGeometry{};
#endif
    {
        if (!strata::kernels::cpu::expert_layout_load(o.pack, g0.n_layers, g0.n_expert, err,
                                                      g0.n_embd, g0.n_ff)) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
    }
    // Fast Mode (opt-in and LOSSY): a Q2_K shadow sidecar built by tools/shadow_pack.py supplies the routed
    // expert bytes; every dense weight still comes from the original GGUF. The layout must be swapped HERE,
    // before any source, cache slot or staging buffer is sized, so all consumers pick up the smaller Q2_K blob
    // geometry and dispatch on ggml type 10 (Q2_K), which the native expert paths already support.
    std::string shadow_dir;
    if (const char* sv = std::getenv("MNTQ_SHADOW"); sv && *sv) {
        shadow_dir = sv;
        if (!strata::kernels::cpu::expert_layout_load(shadow_dir, g0.n_layers, g0.n_expert, err,
                                                      g0.n_embd, g0.n_ff)) {
            std::fprintf(stderr, "mntq generate: MNTQ_SHADOW: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "mntq generate: Fast Mode (opt-in, lossy): Q2_K expert shadow %s (%llu MiB)\n",
                     shadow_dir.c_str(),
                     (unsigned long long) (strata::kernels::cpu::expert_layout().total >> 20));
    }
    const bool native_pack = strata::kernels::cpu::expert_layout().native;
    // **A NATIVE PACK IS SERVED FROM THE VERIFY-WINDOW BLOCK, NOT FROM THE ARTIFACT-SHAPED `--serve` ONE.**  That
    // block's request loop goes through `glm_prefill.cu` (a N=2560 / HC=4 / K=10 batched prompt path) and the MTP
    // drafter, both shaped for the `qwen4exp` artifact, and a native pack that is not that artifact - `qwen35moe`
    // has neither - cannot take it.  The resident engine is still what a chat needs (the load alone is ~30 s per
    // turn), so the flag routes `--serve` to the REPL block below, which reads a prompt through teacher-forced
    // verify windows and decodes from the same state: identical residency, same `GEN`/`T`/`DONE` protocol.
    const bool native_serve = o.serve && native_pack;
    if (o.expert_cache_remote[0] > 0) {
        // Keep CUDA1's proven startup order: initialise its context before
        // allocating GPU0 weights or mapping the large host expert arena.
        double free_gib = 0;
        if (!strata::core::RemoteExperts::preflight(remote_dev[0], free_gib, err)) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "mntq generate: CUDA%d context ready, %.2f GiB free before expert arena registration\n",
                     remote_dev[0], free_gib);
    }
    // plan v0.3 P6: the PCIe share of the missed experts, measured per kind of pack (the paper, finding on PCIe).
    // PR #44: a x8 link carries half of what the native default assumes - the GPU's SMs read that share over the
    // link (the copy kernel, since 0.1.14), so on a slower link it must shrink or the window waits for it.  The
    // real H2D bandwidth is probed once; from 20 GB/s up (x16 PCIe 4/5) the measured default stays.  The canonical
    // pack's 0.2 was never measured against the link, so it is left alone.  `--calibrate` measures it outright.
    if (o.pcie_frac < 0.0) {
        const double base = native_pack ? 0.55 : 0.2;
        const double bw = native_pack ? probe_pcie_h2d_gbps() : -1.0;
        if (!native_pack) {
            o.pcie_frac = base;
        } else if (bw > 0.0) {
            // THE LANE'S COPY ENGINE READS THE SAME HOST DRAM THE CPU POOL IS ALREADY SATURATING, so a missed
            // expert crosses the link slower than the pool reads it unless the link is faster than RAM itself.
            // Measured on this box (13.0 GB/s link, 55.9 GB/s pool, 2405 VRAM + 7835 RAM = every expert
            // resident): frac 0.28 -> 43.19 tok/s against 48.47 with the lane off, i.e. the old 4 GB/s
            // "slower than compute" floor was 13x too low.  The floor is the host read bandwidth.
            o.pcie_frac = bw >= 55.0 ? base : 0.0;
            std::fprintf(stderr, "mntq generate: PCIe probe: %.1f GB/s host->device -> pcie_frac %.2f (default %.2f)\n",
                         bw, o.pcie_frac, base);
        } else {
            o.pcie_frac = base;
            std::fprintf(stderr, "mntq generate: PCIe probe failed -> pcie_frac default %.2f\n", base);
        }
    }
    // the canonical Q2_0 pack's CPU kernels are AVX-512 only; a native pack runs on AVX2 CPUs as well
    if (!native_pack) strata::kernels::cpu::cpu_require_expert_support();
    else if (!strata::kernels::cpu::cpu_avx512_ok())
        std::fprintf(stderr, "mntq generate: this CPU has no AVX-512: the expert kernels run on %s "
                             "(multi-token for the i-quant gate/up rows)\n",
                     std::getenv("STRATA_NO_IQ256") == nullptr ? "AVX-2" : "ggml-cpu vec_dot (STRATA_NO_IQ256 set)");
    strata::core::NativeEmbed native_embed;
    if (native_pack) {
        // qwen35moe's own chunked path now exists (include/strata/prefill/qwen35moe_prefill.hpp), so every
        // native pack needs `--prefill CHUNK` again: no architecture is fed a multi-token prompt one token at
        // a time by default.
        if (o.native_preset.empty() || o.spec < 2 || o.keep_canonical ||
            (o.prefill_chunk <= 0 && o.tokens.size() > 1)) {
            std::fprintf(stderr, "mntq generate: %s is a native (IQ) pack: it needs --native SHARD1, --spec T (T >= 2) "
                                 "and --prefill CHUNK\n", o.pack.c_str());
            return 2;
        }
        // qwen35moe's `token_embd.weight` is a plain K-quant, not an IQ type; the native embedding's dequantizer
        // grew Q4_K for that, Q2_K for the Escha-W2 build and Q4_0 for the Uncensored-AD IQ2_XS build
        // (iq_dequant_supported), so it is served natively like every other IQ-model table.
        // The vocabulary is the table's OWN row count (0: taken from the file), so a same-family file whose tokenizer
        // differs - a vision build's added tokens, a re-tokenized build - is served as it is, no build per size.  The
        // head above already reads its own row count the same way (n_vocab = wo->ne1), so the two stay in step.
        if (!native_embed.load(o.native_preset, g0.n_embd, 0, err)) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
        strata::core::set_native_embed(&native_embed);
        std::fprintf(stderr, "mntq generate: native pack: %s experts (largest blob %.2f MB), token embedding "
                             "type %d in mapped host memory (%.0f MiB)\n",
                     o.pack.c_str(), (double) strata::kernels::cpu::expert_layout().max_blob / 1e6,
                     native_embed.type(), (double) native_embed.bytes() / 1048576.0);
    }
    // Plan v0.3 P1: tensors served in native form are not also loaded in canonical form (~2.7 GB of VRAM back
    // to the expert cache with --native).  `--keep-canonical` loads both, as before.
    std::set<std::string> skip;
    if (!o.keep_canonical) {
        if (!o.native_dense_gguf.empty() &&
            !strata::core::NativeDense::served_names(o.native_dense_gguf, o.native_ple_key, skip, err)) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
        if (!o.native_head_gguf.empty()) skip.insert("output.weight");
        // the PLE module validates its canonical key at construction (8 MB); a native pack has none to load
        if (!native_pack) skip.erase("blk.1.ple_key.weight");
        if (native_pack) skip.insert("token_embd.weight");
    }
    uint64_t pool_bytes = 0;
    if (!strata::core::WeightTable::pool_bytes(o.pack, pool_bytes, err, skip.empty() ? nullptr : &skip)) {
        std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
        return 1;
    }
    void* arena = nullptr;
    if (cudaMalloc(&arena, pool_bytes) != cudaSuccess) {
        std::fprintf(stderr, "mntq generate: cudaMalloc(%llu) for the weight arena failed\n",
                     (unsigned long long) pool_bytes);
        return 1;
    }
    strata::core::WeightTable wt;
    if (!wt.load(o.pack, arena, pool_bytes, err, skip.empty() ? nullptr : &skip)) {
        std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "mntq generate: %llu MiB of weights loaded from %s (%zu canonical tensors skipped: "
                         "served natively)\n",
                 (unsigned long long) (pool_bytes >> 20), o.pack.c_str(), skip.size());

    strata::core::NativeDense native_dense;
    if (!o.native_dense_gguf.empty()) {
        if (!native_dense.load(o.native_dense_gguf, wt, err, o.native_ple_key)) {
            std::fprintf(stderr, "mntq generate: native dense projections: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "mntq generate: %zu native projection matrices, %.2f MiB of weights\n",
                     native_dense.tensor_count(), (double) native_dense.weight_bytes() / (1024.0 * 1024.0));
    }

    strata::kernels::gr_set_fp32_activations(o.gr_fp32_activations);
    strata::kernels::gr_set_native_mmvf(o.gr_native_mmvf);
    // Plan v0.3 P3: the fused hyper-connection read rides the native (FP32-activation) contract; the per-stage
    // and dump measurements need the unfused layout of R, so they keep the old kernels.
    strata::core::layer_set_fast_attn(!o.no_fast_attn);
    strata::core::layer_set_publish_kernel(!o.no_publish_kernel);
    strata::core::layer_set_fused_gdn(!o.no_fused_gdn);
    strata::core::layer_set_fast_select(!o.no_fast_select);
    strata::core::layer_set_fused_gr(o.gr_native_mmvf && !o.no_fused_gr && !o.gpu_stages && o.dump_layers.empty() &&
                                     o.dump_halves.empty() && !o.stage_timing);
    strata::core::layer_set_native_bf16(o.native_bf16);
    strata::core::layer_set_native_flash_attn_short(o.native_flash_attn_short);
    strata::kernels::ple_set_native_bf16(o.native_bf16_extra);
    strata::kernels::shared_expert_set_native_bf16(o.native_bf16_extra);
    strata::kernels::native_moe_combine_set_enabled(o.native_moe_combine);
    strata::kernels::native_gdn_set_enabled(o.native_gdn);
    strata::kernels::native_router_set_enabled(o.native_router);
    strata::kernels::native_qsa_set_enabled(o.native_qsa);
    strata::kernels::native_qsa_indexer_set_enabled(o.native_qsa_indexer);
    strata::kernels::native_rope_set_enabled(o.native_rope);
    // The vision path: every rope kernel reads a cell's (t, h, w) from this table (strata/kernels/mrope.hpp).  It is
    // the identity until an image request, and it is set here, before any CUDA graph captures a rope kernel.
    int32_t* d_mrope = nullptr;
    std::vector<int32_t> mrope_host;
    if (o.vision) {
        const int64_t cells = o.max_context + 64;
        mrope_host.resize((size_t) cells * 3);
        for (int64_t c = 0; c < cells; ++c)
            mrope_host[(size_t) c * 3] = mrope_host[(size_t) c * 3 + 1] = mrope_host[(size_t) c * 3 + 2] = (int32_t) c;
        if (cudaMalloc(&d_mrope, mrope_host.size() * sizeof(int32_t)) != cudaSuccess ||
            cudaMemcpy(d_mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice) !=
                cudaSuccess) {
            std::fprintf(stderr, "mntq generate: cannot allocate the image position table\n");
            return 1;
        }
        strata::kernels::mrope_table_set(d_mrope);
    }
    strata::kernels::ple_set_native_postops(o.native_ple_postops);
    // The model's OWN geometry (`g0`, resolved after the arch read).  For qwen4exp this is the canonical
    // 48x512x2560 shape with the MoE numbers overridden from the file below; for qwen35moe it is
    // 40x256x2048, and the `qwen4exp.*` keys are absent so that block is a no-op.
    strata::core::ModelGeometry g = g0;
    int64_t K = model_is_qwen35moe ? (qwen35moe_top_k > 0 ? qwen35moe_top_k : 8) : 10;
    if (model_is_qwen35moe) {
        if (qwen35moe_experts > 0) g.n_expert = qwen35moe_experts;
        if (qwen35moe_layers > 0) g.n_layers = qwen35moe_layers;
    } else if (!o.native_preset.empty()) {
        // a pruned variant (the Qwen Coder) ships fewer experts than the canonical 512x10; the model file
        // is the authority on its own MoE shape - everything else in the geometry is unchanged
        try {
            strata::GgufFile model_gguf(o.native_preset);
            // BOTH spellings in the wild: llama.cpp's canonical "glm5-next" and unsloth's "glm5next"
            // (Glm5Geometry::from_gguf detects them the same way).
            if (const strata::MetaValue* v = model_gguf.get("general.architecture");
                v != nullptr && v->type == strata::MetaType::STRING &&
                (v->s == "glm5-next" || v->s == "glm5next")) {
                // this GGUF belongs to the GLM runner, not the qwen4exp session/graph machinery:
                // point at the pack path instead of dying inside check_all with shape mismatches.
                std::fprintf(stderr,
                             "mntq generate: %s declares architecture %s (GLM-5.3-Flash)\n"
                             "mntq generate: the qwen4exp driver path cannot serve it - run the pack instead:\n"
                             "mntq generate:   mntq generate --glm-pack <pack_dir> --tokens ... (the verified\n"
                             "mntq generate:   Glm5Model runner)\n",
                             o.native_preset.c_str(), v->s.c_str());
                return 2;
            }
            if (const strata::MetaValue* v = model_gguf.get("qwen4exp.expert_count")) g.n_expert = (int64_t) v->u;
            if (const strata::MetaValue* v = model_gguf.get("qwen4exp.expert_used_count")) K = (int64_t) v->u;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "mntq generate: reading the model's expert shape from %s: %s\n",
                         o.native_preset.c_str(), e.what());
            return 1;
        }
    }
    // before session_init: every graph captured from here on has the vector's kernels where it applies
    std::string cvec_summary = "0";
    if (!o.cvec_files.empty()) {
        std::string ce;
        if (!load_control_vectors(o, g, cvec_summary, ce)) {
            std::fprintf(stderr, "mntq generate: control vector: %s\n", ce.c_str());
            return 2;
        }
    }
    if (o.max_context < (int64_t) o.tokens.size() + o.max_new) {
        std::fprintf(stderr, "mntq generate: --max-context %lld cannot hold %zu prompt + %lld new tokens\n",
                     (long long) o.max_context, o.tokens.size(), (long long) o.max_new);
        return 2;
    }

    void* ss_arena = nullptr;   // (named so the suffix draft's local `sbuf` cannot shadow it downstream)
    if (cudaMalloc(&ss_arena, strata::core::session_bytes(g, o.max_context, K)) != cudaSuccess) {
        std::fprintf(stderr, "mntq generate: session state allocation failed\n");
        return 1;
    }
    strata::core::SessionState ss;
    // **THE ENGINE RAN ON THE LEGACY DEFAULT STREAM, WHICH ON WDDM IS THE SLOW PATH.**  All four session
    // calls - `session_capture`, `session_replay`, `session_token` and `session_loop` - were handed `nullptr`,
    // i.e. stream 0.  Measurement shows what that costs: EVERY kernel it launches through
    // a wrapper comes back at 28-31 us REGARDLESS OF SIZE, `scale_inplace` on 2,048 floats and `silu_inplace`
    // on 10,240 floats being indistinguishable, which is a fixed per-launch cost and not execution.
    // The same kernels on a real stream measure 3.63 us ungrapped and
    // 0.805 us inside a graph.  **That is an ~8x penalty on every launch in the engine.**
    cudaStream_t main_stream = nullptr;
    if (cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "mntq generate: cannot create the main stream\n");
        return 1;
    }
    void* const main_cs = (void*) main_stream;
    if (strata::core::session_init(g, o.max_context, K, ss_arena, ss) == 0) {
        std::fprintf(stderr, "mntq generate: session_init failed\n");
        return 1;
    }
    if (g.n_qsa_layers() > 0 && ss.qsa_states[0].kv_mode == 1)
        std::fprintf(stderr, "mntq generate: KV streaming: %lld of %lld cells per QSA layer in VRAM, the K/V in "
                             "%.2f GiB of pinned RAM\n", (long long) (ss.qsa_states[0].n_slots * 4),
                     (long long) o.max_context, (double) strata::core::qsa_kv_host_bytes() / 1073741824.0);
    // ---- The conversation cache's RAM budget is sized at the serve loop, once the expert arena and the VRAM
    // cache are allocated (see `native_pack` below): only then is the free RAM the one the model leaves.


    // ---- The prompt path's own device buffers, in MiB: what every planning step below has to keep out of the
    // expert cache's share.  `Prefill` (the G2/qwen4exp path) either lends cache slots or allocates its own
    // buffers, measured at 160 MiB plus ~680 KB per chunk token (plan v0.3 P5).  qwen35moe has its own chunk
    // path (`Qwen35MoePrefill`) and lends NO slots: it allocates one arena, whose size is its own
    // `bytes_needed` - a fixed part (the GEMM scratch and workspace, the expert ring) plus ~230 KB per token.
    const bool qm_prompt = native_pack && model_is_qwen35moe;
    auto prompt_path_mib = [&](int64_t chunk) -> int64_t {
        if (chunk <= 0) return 0;
        if (qm_prompt)
            return (int64_t) (strata::prefill::Qwen35MoePrefill::bytes_needed(g, ss, chunk) >> 20) + 64;
        return 160 + (chunk * 680) / 1024;
    };
    if (o.prefill_auto && (o.no_prefill_borrow || o.expert_profile.empty()) && !qm_prompt) {
        o.prefill_auto = false;       // nothing to lend from: the buffers are reserved for the session, so keep them small
        o.prefill_chunk = 2048;
    }

    // ---- **THE HALF-LEVEL DUMP HAS TO BE ARMED BEFORE `session_capture`, AND THE LADDER MUST NOT BE.**  The
    // half copies are issued from inside `block_layer_pre`/`block_layer_post`, so they are only ever enqueued
    // while a graph is being CAPTURED - arming `ss.block.dump` afterwards would produce a file of zeros that
    // reads exactly like a wrong answer.  The ladder is the opposite: `session_loop` enqueues it per token on
    // the replay stream, so it must be armed after capture to stay out of the graph.
    const uint64_t half_stride = (uint64_t) 2 * g.n_embd + (uint64_t) 2 * g.hc +
                                 (uint64_t) g.n_head * g.head_dim +
                                 (uint64_t) 5 * g.n_head_kv * g.head_dim + 8;
    std::FILE* half_dump = nullptr;
    float* half_stage = nullptr;
    if (!o.dump_halves.empty()) {
        half_dump = std::fopen(o.dump_halves.c_str(), "wb");
        if (half_dump == nullptr) {
            std::fprintf(stderr, "mntq generate: cannot write %s\n", o.dump_halves.c_str());
            return 1;
        }
        const size_t n = (size_t) g.n_layers * (size_t) half_stride;
        if (cudaHostAlloc((void**) &half_stage, n * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            std::fprintf(stderr, "mntq generate: cannot pin the half-dump staging buffer\n");
            return 1;
        }
        ss.block.dump = half_stage;
    }

    strata::core::Doorbell db;
    if (strata::core::doorbell_init(g, K, db) == 0) {
        std::fprintf(stderr, "mntq generate: doorbell_init failed\n");
        return 1;
    }
    ss.db = &db;

    // ================================ THE PLE ================================
    //
    // **ITS ABSENCE IS WHY GATE C1 FAILED** (LEDGER L123): layer 1 carries six `blk.1.ple_*` tensors, the whole
    // module was built and parity-tested, and nothing called it.  Everything below is construction - the table
    // is a mapping of the ORIGINAL second GGUF shard, the six weights are already loaded in the arena, and the
    // three buffers are the only allocation.
    strata::kernels::PleTable ple_table;
    std::vector<float> ple_emb_host((size_t) strata::kernels::NG_N_EMBD);
    float* ple_emb_dev = nullptr;
    float* ple_scratch = nullptr;
    if (!o.ple_gguf.empty()) {
        strata::kernels::PleIoOptions pio;
        pio.mode = o.ple_io == "ram" ? strata::kernels::PleIo::Ram
             : o.ple_io == "mmap" ? strata::kernels::PleIo::Mmap : strata::kernels::PleIo::Direct;
        pio.max_inflight = (uint32_t) o.ple_inflight;
        pio.cache_rows = (uint64_t) o.ple_row_cache;
        pio.io_thread = !o.ple_sync_submit;
        std::string ple_opened_as = o.ple_gguf;
        if (!ple_table.open(o.ple_gguf, err, pio)) {
            const std::string orig_err = err;
            std::string donor;
            // no table in the given file, or a table in an encoding PleTable cannot read (a sibling
            // model's Q5_0/Q4_0 table): borrow a validated sibling's instead of failing the load
            if (err.rfind("per_layer_token_embd.weight is not in", 0) == 0 ||
                err.rfind("per_layer_token_embd.weight is ", 0) == 0)
                donor = find_ple_donor(o.ple_gguf, o.native_preset.empty() ? o.ple_gguf : o.native_preset);
            if (!donor.empty() && ple_table.open(donor, err, pio)) {
                ple_opened_as = donor;
                std::fprintf(stderr, "mntq generate: PLE table borrowed from %s (the model file has none)\n",
                             donor.c_str());
            } else {
                std::fprintf(stderr, "mntq generate: %s\n", donor.empty() ? orig_err.c_str() : err.c_str());
                std::fprintf(stderr, "mntq generate: put Qwen4-35B-A3B-PLE-Q4.gguf (an IQ4_NL table) beside the "
                                     "model file, or point --ple-gguf at a GGUF whose per_layer_token_embd.weight "
                                     "is IQ4_NL, Q8_0 or BF16\n");
                return 1;
            }
        }
        const strata::core::WeightRef* wk = wt.find("blk.1.ple_key.weight");
        const strata::core::WeightRef* wv = wt.find("blk.1.ple_value.weight");
        const strata::core::WeightRef* wnk = wt.find("blk.1.ple_norm_key.weight");
        const strata::core::WeightRef* wnq = wt.find("blk.1.ple_norm_query.weight");
        const strata::core::WeightRef* wnc = wt.find("blk.1.ple_norm_conv.weight");
        const strata::core::WeightRef* wc = wt.find("blk.1.ple_conv1d.weight");
        if (!wk || !wv || !wnk || !wnq || !wnc || !wc) {
            std::fprintf(stderr, "mntq generate: the pack has no blk.1.ple_* tensors, so the PLE cannot be "
                                 "wired - and running without it is a DIFFERENT MODEL (LEDGER L123)\n");
            return 1;
        }
        // `ple_key` is S2 and the loader has already widened its scales to f32, so the two planes are located
        // by the sizes the `WeightRef` records rather than re-derived - the same rule `plane_ptrs` follows.
        if (!wk->quantized()) {
            // plan v0.3 P6: the IQ model files' BF16 key (the pack's extra.bin, raw BF16)
            ss.ple.w.key_bf16 = (const uint16_t*) wk->data;
        } else if (wk->data != nullptr) {
            ss.ple.w.key_codes = (const uint8_t*) wk->data;
            ss.ple.w.key_scales = (const float*) ((const uint8_t*) wk->data + wk->codes_bytes);
        }
        if (o.native_ple_key && wk->quantized()) {
            if (!wk->native_data || (wk->native_type != 42 && wk->native_type != 18 && wk->native_type != 23) || !wk->native_q8_1) {
                std::fprintf(stderr, "mntq generate: native PLE key is absent or incompatible\n");
                return 1;
            }
            ss.ple.w.key_native_data = wk->native_data;
            ss.ple.w.key_native_type = wk->native_type;
            ss.ple.w.key_native_q8_1 = wk->native_q8_1;
        }
        ss.ple.w.value_bf16 = (const uint16_t*) wv->data;
        ss.ple.w.norm_key = (const float*) wnk->data;
        ss.ple.w.norm_query = (const float*) wnq->data;
        ss.ple.w.norm_conv = (const float*) wnc->data;
        ss.ple.w.conv1d_f16 = (const uint16_t*) wc->data;
        ss.ple.consts = strata::kernels::ple_artifact_consts();
        // The artifact constants above are CYBER-FROST's (20M-row heads).  Another qwen4exp file (Qwen4-35B-A3B:
        // 10M-row heads, a 160M-row table) carries its own arrays in `qwen4exp.ple.head_offsets` /
        // `head_vocab_sizes`; take them from the model, or every PLE row is read from the wrong head's range.
        if (!o.native_preset.empty()) {
            try {
                strata::GgufFile mg(o.native_preset);
                strata::MetaValue off, siz;
                if (mg.get_full("qwen4exp.ple.head_offsets", off) &&
                    mg.get_full("qwen4exp.ple.head_vocab_sizes", siz) &&
                    off.type == strata::MetaType::ARRAY && siz.type == strata::MetaType::ARRAY &&
                    off.items.size() >= (size_t) strata::kernels::PLE_N_HEADS &&
                    siz.items.size() >= (size_t) strata::kernels::PLE_N_HEADS) {
                    for (int h = 0; h < strata::kernels::PLE_N_HEADS; ++h) {
                        ss.ple.consts.offset[h] = off.items[(size_t) h].u;
                        ss.ple.consts.vocab[h] = siz.items[(size_t) h].u;
                    }
                    std::fprintf(stderr, "mntq generate: PLE constants from the model (head 0: %llu rows, offset %llu)\n",
                                 (unsigned long long) ss.ple.consts.vocab[0],
                                 (unsigned long long) ss.ple.consts.offset[0]);
                }
            } catch (const std::exception&) {
            }
        }
        if (o.ple_delay_us > 0) ple_table.set_injected_delay_us(o.ple_delay_us);
        ss.ple.table = &ple_table;
        ss.ple.token = &ss.ple_token;
        ss.ple.prev = ss.ple_prev;
        ss.ple.hist = ss.ple_hist;
        ss.ple.emb_host = ple_emb_host.data();
        if (cudaMalloc((void**) &ple_emb_dev, (size_t) strata::kernels::NG_N_EMBD * 4) != cudaSuccess ||
            cudaMalloc((void**) &ple_scratch, strata::core::ple_run_scratch_bytes()) != cudaSuccess) {
            std::fprintf(stderr, "mntq generate: the PLE buffers failed\n");
            return 1;
        }
        ss.ple.emb_dev = ple_emb_dev;
        ss.ple.scratch = ple_scratch;
        if (!ss.ple.ready()) {
            std::fprintf(stderr, "mntq generate: the PLE run is not ready after construction\n");
            return 1;
        }
        std::fprintf(stderr, "mntq generate: PLE on, table %llu rows of %s\n",
                     (unsigned long long) ple_table.rows(), ple_opened_as.c_str());
    } else if (model_is_qwen35moe) {
        std::fprintf(stderr, "mntq generate: PLE off - qwen35moe has no PLE module (no `blk.1.ple_*` tensors)\n");
    } else {
        std::fprintf(stderr,
                     "mntq generate: PLE OFF by explicit --no-ple diagnostic request.\n"
                     "  The tokens below are NOT this model's; this is only useful for A/B measurement.\n");
    }

    float* d_parts = nullptr;
    if (cudaMalloc(&d_parts, (size_t) K * g.n_embd * 4) != cudaSuccess ||
        cudaMemset(d_parts, 0, (size_t) K * g.n_embd * 4) != cudaSuccess) {
        std::fprintf(stderr, "mntq generate: the parts buffer failed\n");
        return 1;
    }

    // ---- layer split across GPUs: each later stage's own copy of the dense weights, its session and (the last) the
    // head, made on its device before the host arena is mapped (as the drafter below, for the same WDDM reason)
    std::vector<std::unique_ptr<GpuStage>> stages;
    for (size_t i = 0; multi_gpu && i < split_devs.size(); ++i) {
        stages.push_back(std::make_unique<GpuStage>());
        GpuStage& st = *stages.back();
        st.dev = split_devs[i];
        const bool last = i + 1 == split_devs.size();
        double free_gib = 0;
        if (!strata::core::RemoteExperts::preflight(st.dev, free_gib, err)) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
        const strata::core::OnDevice on(st.dev);
        void* arena_s = nullptr;
        if (cudaMalloc(&arena_s, pool_bytes) != cudaSuccess ||
            !st.wt.load(o.pack, arena_s, pool_bytes, err, skip.empty() ? nullptr : &skip)) {
            std::fprintf(stderr, "mntq generate: layer split, CUDA%d weights: %s\n", st.dev,
                         err.empty() ? "the weight arena does not fit" : err.c_str());
            return 1;
        }
        if (!o.native_dense_gguf.empty() && !st.dense.load(o.native_dense_gguf, st.wt, err, o.native_ple_key)) {
            std::fprintf(stderr, "mntq generate: layer split, CUDA%d native dense projections: %s\n", st.dev,
                         err.c_str());
            return 1;
        }
        void* sbuf_s = nullptr;
        if (cudaMalloc(&sbuf_s, strata::core::session_bytes(g, o.max_context, K)) != cudaSuccess ||
            strata::core::session_init(g, o.max_context, K, sbuf_s, st.ss) == 0 ||
            cudaStreamCreateWithFlags(&st.stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&st.adapt_stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&st.adapt_ev, cudaEventDisableTiming) != cudaSuccess) {
            std::fprintf(stderr, "mntq generate: layer split, CUDA%d: the session state failed\n", st.dev);
            return 1;
        }
        const strata::core::WeightRef* wo_s = st.wt.find("output.weight");
        if (wo_s == nullptr ||
            (last && !o.native_head_gguf.empty() && !st.head.load(o.native_head_gguf, g.n_embd, wo_s->ne1, err))) {
            std::fprintf(stderr, "mntq generate: layer split, CUDA%d head: %s\n", st.dev,
                         wo_s == nullptr ? "output.weight is missing" : err.c_str());
            return 1;
        }
        // a control vector (the speed projection): its tables on this device too - the stage's layers apply it here
        if (!strata::kernels::cvec_replicate(err)) {
            std::fprintf(stderr, "mntq generate: layer split, CUDA%d: %s\n", st.dev, err.c_str());
            return 1;
        }
        // --vision: this device's image-position table (the identity until a picture request), read by every rope
        // kernel its stage runs - set before any of its graphs is captured
        if (o.vision) {
            if (cudaMalloc(&st.mrope, mrope_host.size() * sizeof(int32_t)) != cudaSuccess ||
                cudaMemcpy(st.mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice) !=
                    cudaSuccess) {
                std::fprintf(stderr, "mntq generate: layer split, CUDA%d: the image position table failed\n", st.dev);
                return 1;
            }
            strata::kernels::mrope_table_set(st.mrope);
        }
        // its own PCIe share of the missed experts (the same rule as CUDA0's above: its link is probed)
        st.pcie_frac = o.pcie_frac;
        if (!pcie_given && native_pack) {
            const double bw = probe_pcie_h2d_gbps();
            if (bw > 0.0) st.pcie_frac = bw >= 55.0 ? 0.55 : 0.0;   // (the same measured floor as CUDA0's above)
            std::fprintf(stderr, "mntq generate: layer split: CUDA%d PCIe probe %.1f GB/s -> pcie_frac %.2f\n", st.dev,
                         bw, st.pcie_frac);
        }
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        std::fprintf(stderr, "mntq generate: layer split: CUDA%d holds its weights, session%s; %.2f GiB free\n",
                     st.dev, last ? " and head" : "", (double) fb / 1073741824.0);
    }
    GpuStage* const last_st = stages.empty() ? nullptr : stages.back().get();

    // Secure MTP's CUDA0 allocations before the large host arena is registered with both CUDA contexts.
    // In particular WDDM can refuse the draft weights after mapping tens of GiB of host pages.
    strata::core::MtpDrafter mtp;
    // VRAM hygiene: the MTP layer's weights (hundreds of MiB) are only worth their allocation when the
    // MTP actually drafts.  A solo DF2P pack (--draft-fallback none) and a bound GGUF --dflash never
    // draft with it, so its load is deferred to the bind sites below (ensure_mtp_loaded) and skipped
    // entirely on those paths - the freed VRAM goes to the auto expert cache sized just below.
    bool mtp_loaded = false;
    const bool mtp_deferred = (o.draft == "dflash2" && o.draft_fallback != "mtp") || !o.dflash.empty();
    const strata::core::ModelGeometry& mtp_geometry = g0;
    auto ensure_mtp_loaded = [&]() -> bool {
        if (mtp_loaded || o.mtp.empty()) return true;
        const strata::core::OnDevice on_mtp(last_st ? last_st->dev : -1);
        const int mtp_rows = o.mtp_load_t > 0 ? o.mtp_load_t : o.spec;
        if (!mtp.load(o.mtp, mtp_geometry, last_st ? last_st->ss : ss, mtp_rows, err, o.mtp_window))
            return false;
        mtp_loaded = true;
        return true;
    };
    if (!o.mtp.empty()) {
        if (o.spec < 2) {
            std::fprintf(stderr, "mntq generate: --mtp is ignored without --spec T (T >= 2)\n");
            o.mtp.clear();
        }
        if (!o.mtp.empty()) mtp.set_prompt_len((int64_t) o.tokens.size());
        // the draft layer is the canonical model's MTP head even when the target is pruned, so it always sees
        // the canonical geometry: `g0` is exactly that per build (`qwen35moe_geometry()` for that arch,
        // `q4_lite_geometry()` for a Q4_LITE build, the qwen4exp default otherwise), resolved from the arch
        // read above.  `g0` outlives the drafter, which keeps a reference to it.
        const strata::core::ModelGeometry& draft_geometry = g0;
#if !defined(STRATA_USE_HIP)
        // an on-demand vision encoder (it runs on the first GPU): a drafter there can lend its experts' VRAM too,
        // when the expert cache alone cannot hold the encoder (nothing drafts while a picture is read)
        {
            int dev0 = 0;
            cudaGetDevice(&dev0);
            if (o.serve && o.vision && vision_lend_need() > 0 && (last_st == nullptr || last_st->dev == dev0))
                mtp.set_lendable(true);
        }
#endif
        // with a layer split across GPUs the drafter reads the last stage's residual: it lives on that device
        const strata::core::OnDevice on_mtp(last_st ? last_st->dev : -1);
        const int mtp_rows = o.mtp_load_t > 0 ? o.mtp_load_t : o.spec;   // pre-lookup --spec: narrow MMVQ graphs
        (void) mtp_rows;
        if (!o.mtp.empty() && !mtp_deferred && !ensure_mtp_loaded()) { std::fprintf(stderr, "mntq generate: %s\n", err.c_str()); return 1; }
    }
    // Create the additional contexts after MTP has secured CUDA0 memory, but
    // before the host arena maps its expert pages into their address spaces.
    for (int r = 1; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0) {
        double free_gib = 0;
        if (!strata::core::RemoteExperts::preflight(remote_dev[r], free_gib, err)) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "mntq generate: CUDA%d context ready, %.2f GiB free before expert arena registration\n",
                     remote_dev[r], free_gib);
    }

    // ---- the CPU expert pool
    //
    // R2.1: the experts are loaded into a RESIDENT ARENA by default.  The mmap path is kept behind
    // `--mmap-experts` because it is the A/B arm, not because it is competitive.
    //
    // The reasoning is the review's C1 and it is now measured on both sides.  `FileExpertSource` maps the 34 GB
    // file, and mapped file pages are the first thing the OS reclaims; the engine's rate then depends on whether
    // the standby list happens to hold `experts.bin`, which is why two consecutive runs of the SAME BINARY with
    // the SAME FLAGS measured 71.97 and 34.78 ms/token in the pool (7.54 vs 12.18 tok/s).  The arena is
    // anonymous memory the engine owns, and the pool runs at 19.41 ms/token - 1.79x better than the warm mmap
    // and 3.7x better than the cold one.
    //
    // IT IS NOT PINNED, and that is reported rather than hidden: `cudaHostRegister` on 31.64 GiB fails with
    // "out of memory" (you cannot pin 34 of 63 GB) and the arena falls back to 4 KB anonymous pages.  That is
    // fine for the CPU pool - which is all that exists today - and NOT fine for Phase 3, whose cache fills and
    // CPU/PCIe miss split need the GPU to DMA out of this arena.  Read `note()` when that lands.
    //
    // The earlier "the arena does not fit" conclusion was WRONG and is worth recording: the failure was a stale
    // CUDA error left set by the failed `cudaHostRegister` and read later by `gr_read`'s launch check.  See the
    // note in `pinned.cu`.
    strata::core::FileExpertSource src;
    strata::core::ArenaExpertSource arena_src;
    strata::core::GgufExpertSource gguf_src;
    strata::core::ExpertSource* srcp = nullptr;
    // v1.1.32: a native pack without experts.bin whose experts this PC's RAM cannot hold (CYBER-FROST-3.8's 78 GB
    // on a 64 GB PC) reads them straight from the model's GGUF - VRAM, then RAM, then the SSD
    const bool gguf_capable = native_pack && !o.mmap_experts && !o.native_preset.empty() &&
                              !std::filesystem::exists(std::filesystem::path(o.pack) / "experts.bin") &&
                              !strata::kernels::cpu::expert_layout().gguf_off.empty();
    const bool from_gguf = shadow_dir.empty() && gguf_capable &&
        (o.experts_from_gguf == "on" ||
         (o.experts_from_gguf == "auto" &&
          strata::core::expert_ram_room() < strata::kernels::cpu::expert_layout().total + (2ull << 30)));
    if (!shadow_dir.empty()) {
        // Keep the normal tiering: the smaller Q2_K blobs go into the pinned RAM arena and then the VRAM LRU.
        // A plain mmap source loses the RAM tier and measured 25% SLOWER than the original 4-bit experts
        // (`shadow_ab.ps1`); the bytes saved only pay off when they stay on the fast side of PCIe.
        if (!arena_src.open(shadow_dir, g.n_layers, g.n_expert, /*threads=*/6, err)) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "mntq generate: Q2_K shadow in the expert arena: %s\n",
                     arena_src.note().c_str());
        srcp = &arena_src;
    } else if (from_gguf) {
        if (!gguf_src.open(o.native_preset, g.n_layers, g.n_expert, (int64_t) strata::kernels::cpu::MAXT * K, err)) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "mntq generate: %s (the RAM tier is chosen once the GPUs hold theirs)\n",
                     gguf_src.note().c_str());
        srcp = &gguf_src;
    } else if (o.mmap_experts) {
        // FileExpertSource maps the pack's experts.bin: a canonical pack has it; a native (IQ) pack has it when
        // built with `tools/iq_pack.py --experts-bin` (the per-layer blob sizes of its layout, PR #121).  The low-RAM
        // mode: the experts come from the file through the OS cache instead of a pinned copy in RAM, for a PC whose
        // GPU holds most of them but whose RAM cannot hold them all.
        if (native_pack && !std::filesystem::exists(std::filesystem::path(o.pack) / "experts.bin")) {
            std::fprintf(stderr, "mntq generate: --mmap-experts needs the pack's experts.bin; %s is a native (IQ) pack "
                                 "built without it: python tools/iq_pack.py --gguf <shard 1> --out %s --experts-bin\n",
                         o.pack.c_str(), o.pack.c_str());
            return 2;
        }
        if (!src.open(o.pack, g.n_layers, g.n_expert, err)) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "mntq generate: experts via mmap (--mmap-experts; the A/B arm of R2.1)\n");
        srcp = &src;
    } else {
        arena_src.set_gguf(o.native_preset);   // plan v0.3 P6: a native pack may take its experts from shard 1
        // On the multi-GPU Windows experiment, start with at most 8 GiB of mapped host pages.
        // Unregistered layers remain in the resident arena and use the CPU expert path.
        // (a layer split across GPUs too: pinning all of it into two contexts leaves WDDM refusing every later
        // allocation - measured on the 5080 + 3090 rig: cudaMemGetInfo and the next cudaMalloc fail)
        const uint64_t pin_limit = (o.expert_cache_remote[0] > 0 || multi_gpu) ? (8ull << 30) : 0;
        if (!arena_src.open(o.pack, g.n_layers, g.n_expert, /*threads=*/6, err, pin_limit)) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "mntq generate: expert arena: %s\n", arena_src.note().c_str());
        std::fprintf(stderr, "mntq generate: loaded %.2f GiB at %.2f GiB/s\n",
                     (double) strata::kernels::cpu::expert_layout().total / (1024.0 * 1024 * 1024),
                     arena_src.load_gib_per_second());
        // A rate under ~0.2 GiB/s is not the hardware.  Task Scheduler / service contexts throttle this
        // read+fill about 24x (measured 0.05 vs 1.42 GiB/s for the same binary, args and cache state; the
        // scheduler's defaults - Below normal priority and a least-privilege token - were the only
        // difference between the runs).  Say so instead of letting the user blame the disk.
#ifdef _WIN32   // a Windows launch context; elsewhere a load this slow is the disk
        if (arena_src.load_gib_per_second() > 0.0 && arena_src.load_gib_per_second() < 0.2) {
            std::fprintf(stderr,
                         "mntq generate: hint: ~24x below what this hardware streams from a normal "
                         "launch. If Mantiq is started by Task Scheduler or a service, register the task "
                         "with Priority 4 (Normal) and 'Run with highest privileges' - the scheduler's "
                         "defaults (Below normal + a least-privilege token) throttle the load.\n");
        }
#endif
        srcp = &arena_src;
    }
    strata::kernels::cpu::ExpertPool pool(o.pool_workers, /*pin=*/true, /*host_works=*/!o.no_host_worker);
    if (o.no_ple_prefetch) strata::kernels::ple_prefetch_enable(false);
    // ---- R4's slot storage.  Allocated AFTER the weights and the session, so `cudaMemGetInfo` inside `open`
    // sees the memory this process actually has left rather than the card's idle figure - and refuses with both
    // numbers if the slots do not fit, instead of handing back a cache smaller than it was asked for.
    mem_mark("the weights, the session and the drafter");
    strata::core::ExpertCache xcache;
    std::vector<std::pair<int32_t, int32_t>> profile;
    if (!o.expert_profile.empty()) {
        int64_t pslots = 0;
        if (!strata::core::read_expert_profile(o.expert_profile, g.n_layers, g.n_expert, profile, pslots, err)) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
        // An explicit number truncates the ranked list ("what would 2,000 slots give" without rebuilding the
        // file).  `--expert-cache 0` used to take the count the profile was built for; the profile now ranks
        // every pair (issue #46: a card that holds more than the old 8,000 used to stop there), so it means auto.
        if (o.expert_cache == 0) o.expert_cache = -1;
        std::fprintf(stderr, "mntq generate: profile %s: %zu ranked pairs, built for %lld slots\n",
                     o.expert_profile.c_str(), profile.size(), (long long) pslots);
    }
    // ---- layer split across GPUs: "auto" places the split points by a cost model of one decode window, measured on
    // the 5080 + 3090 rig:
    //   - every layer costs its GPU a time inversely proportional to SMs x clock (0.33 ms on an RTX 5080, 0.50 on a
    //     3090: the per-layer round trip and kernels, not the bytes - both cards have ~950 GB/s);
    //   - an expert no cache holds costs ~190 ms per unit of routed mass: the CPU pool in decode and the PCIe stream
    //     in prompts (fitted: the sweep's best K, 26-28, is where one more layer on the faster card stops paying
    //     for the ~0.1% of the mass it pushes out of its cache);
    //   - which experts a cache holds: its layers' profiled pairs, hottest first, until its free VRAM (less the
    //     reserve, the prompt path's buffers and, on a later GPU, 1 GiB for its windows and the drafter) is used;
    //     the routed mass of rank r is taken as (r+1)^-1.2 (fits the sweep's hit rates: K=24/26/28 predicted
    //     99.53/99.34/99.15%, measured 99.5/99.4/99.0%).
    // Up to 3 GPUs every placement is tried; beyond, the layers are shared in proportion to speed.
    // STRATA_SPLIT_MISS_MS tunes the miss cost (a slower CPU: higher).
    const int64_t split_pf_mib = prompt_path_mib(o.prefill_chunk);
    auto stage_room = [&](int dev, bool later) -> int64_t {
        const strata::core::OnDevice on(dev);
        size_t fb = 0, tb = 0;
        if (const cudaError_t e = cudaMemGetInfo(&fb, &tb); e != cudaSuccess)
            std::fprintf(stderr, "mntq generate: layer split: CUDA%d free memory: %s\n", dev < 0 ? 0 : dev,
                         cudaGetErrorString(e));
        const int64_t reserve = ((int64_t) o.vram_reserve_mib + split_pf_mib + (later ? 1024 : 0)) << 20;
        return std::max<int64_t>((int64_t) fb - reserve, 0);
    };
    if (multi_gpu && split_auto) {
        const auto& lay = strata::kernels::cpu::expert_layout();
        const int ns = (int) stages.size() + 1;
        std::vector<int64_t> cap((size_t) ns), used((size_t) ns);
        std::vector<double> layer_ms((size_t) ns);
        for (int i = 0; i < ns; ++i) {
            const int dev = i == 0 ? 0 : stages[(size_t) i - 1]->dev;
            cap[(size_t) i] = stage_room(i == 0 ? -1 : dev, i > 0);
            int sms = 0, khz = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            if (cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, dev) != cudaSuccess || khz <= 0) khz = 1800000;
            cudaGetLastError();
            const double speed = std::max(1.0, (double) sms * (double) khz / 1e6);   // SMs x GHz
            layer_ms[(size_t) i] = 0.33 * (84.0 * 2.617) / speed;
            std::fprintf(stderr, "mntq generate: layer split auto: CUDA%d %d SMs at %.2f GHz -> %.2f ms per layer, "
                                 "%.2f GiB for experts\n", dev, sms, khz / 1e6, layer_ms[(size_t) i],
                         (double) cap[(size_t) i] / 1073741824.0);
        }
        const double miss_ms = std::getenv("STRATA_SPLIT_MISS_MS") ? std::atof(std::getenv("STRATA_SPLIT_MISS_MS")) : 190.0;
        std::vector<double> mass(profile.size());
        double total_mass = 0;
        for (size_t r = 0; r < profile.size(); ++r) total_mass += (mass[r] = std::pow((double) r + 1.0, -1.2));
        auto cost = [&](int64_t l) -> int64_t {
            return native_pack ? ((int64_t) lay.blob_bytes(l) + 255) / 256 * 256 : (int64_t) lay.max_blob;
        };
        // the predicted window time (ms) of a placement, and the routed mass its caches hold
        auto predict = [&](const std::vector<int64_t>& at, double& held_mass, int64_t& held) -> double {
            std::fill(used.begin(), used.end(), 0);
            held_mass = 0;
            held = 0;
            std::vector<bool> full((size_t) ns, false);
            for (size_t r = 0; r < profile.size(); ++r) {
                const int64_t l = profile[r].first;
                int st = 0;
                while (st + 1 < ns && l >= at[(size_t) st]) ++st;
                if (full[(size_t) st]) continue;
                if (used[(size_t) st] + cost(l) > cap[(size_t) st]) { full[(size_t) st] = true; continue; }   // as the fill
                used[(size_t) st] += cost(l);
                held_mass += mass[r];
                ++held;
            }
            held_mass /= std::max(total_mass, 1e-9);
            double ms = miss_ms * (1.0 - held_mass);
            for (int i = 0; i < ns; ++i) {
                const int64_t lb = i == 0 ? 0 : at[(size_t) i - 1], le = i + 1 < ns ? at[(size_t) i] : g.n_layers;
                ms += (double) (le - lb) * layer_ms[(size_t) i];
            }
            return ms;
        };
        std::vector<int64_t> best, at((size_t) ns - 1);
        double best_ms = 1e30, best_mass = 0;
        int64_t best_held = 0;
        auto consider = [&]() {
            double hm = 0;
            int64_t held = 0;
            const double ms = predict(at, hm, held);
            if (ms < best_ms) { best = at; best_ms = ms; best_mass = hm; best_held = held; }
        };
        const int64_t L = g.n_layers;
        if (ns == 2) {
            for (int64_t k = 2; k < L; ++k) { at[0] = k; consider(); }
        } else if (ns == 3) {
            for (int64_t k1 = 2; k1 + 1 < L; ++k1)
                for (int64_t k2 = k1 + 1; k2 < L; ++k2) { at[0] = k1; at[1] = k2; consider(); }
        } else {
            double total = 0;
            for (const double c : layer_ms) total += 1.0 / c;
            double acc = 0;
            for (int i = 0; i + 1 < ns; ++i) {
                acc += 1.0 / layer_ms[(size_t) i];
                at[(size_t) i] = std::clamp<int64_t>((int64_t) std::llround(acc / total * (double) L),
                                                    i == 0 ? 2 : at[(size_t) i - 1] + 1, L - (ns - 1 - i));
            }
            consider();
        }
        split_at = best;
        std::string ks;
        for (const int64_t k : split_at) ks += (ks.empty() ? "" : ",") + std::to_string(k);
        std::fprintf(stderr, "mntq generate: layer split auto: K=%s - predicted %.1f ms per decode window; the caches "
                             "hold %lld of %zu profiled pairs (~%.1f%% of the routed mass)\n", ks.c_str(), best_ms,
                     (long long) best_held, profile.size(), 100.0 * best_mass);
    }
    for (size_t i = 0; i < split_at.size(); ++i)
        if (split_at[i] >= g.n_layers) {
            std::fprintf(stderr, "mntq generate: --layer-split: layer %lld is past the last (%lld)\n",
                         (long long) split_at[i], (long long) (g.n_layers - 1));
            return 2;
        }
    // the stage that runs a layer (0: CUDA0's)
    auto stage_of = [&](int64_t l) -> int {
        int st = 0;
        while (st < (int) split_at.size() && l >= split_at[(size_t) st]) ++st;
        return st;
    };
    if (multi_gpu) {
        std::vector<std::pair<int32_t, int32_t>> mine;
        for (const auto& pr : profile) {
            const int st = stage_of(pr.first);
            (st == 0 ? mine : stages[(size_t) st - 1]->profile).push_back(pr);
        }
        profile.swap(mine);
        for (size_t i = 0; i < stages.size(); ++i) {
            stages[i]->lb = split_at[i];
            stages[i]->le = i + 1 < stages.size() ? split_at[i + 1] : g.n_layers;
        }
    }
    // THE HEAD BEFORE THE CACHE.  The expert cache takes what is free minus the reserve, so everything allocated
    // after it comes out of the reserve.  The native head (~0.5 GB with IQ3_S) was loaded after it and ate most of
    // the 700 MiB: 128K IQ3_S ended with 30 MiB free, the driver paged, and a request stalled for good at its first
    // verify window.  Loaded first, the cache is sized around it.
    const strata::core::WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { std::fprintf(stderr, "mntq generate: output.weight is missing\n"); return 1; }
    const int64_t n_vocab = wo->ne1;
    strata::core::NativeHead native_head;
    if (!o.native_head_gguf.empty() && !multi_gpu) {   // a layer split's head is on its last stage
        if (!native_head.load(o.native_head_gguf, g.n_embd, n_vocab, err)) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "mntq generate: experimental native Q5_K head, %llu bytes\n",
                     (unsigned long long) native_head.weight_bytes());
    }
    std::vector<float> logits((size_t) n_vocab);
    float* d_logits = nullptr;
    if (cudaMalloc(&d_logits, (size_t) n_vocab * 4) != cudaSuccess) {
        std::fprintf(stderr, "mntq generate: the logits buffer failed\n");
        return 1;
    }
    // qwen35moe's arena can BORROW the expert cache's tail (see read_turn): size the cache as if the arena were
    // not there, and pick the chunk whose borrowed slots still leave a real decode cache.  When the lend is not
    // possible (no profile-filled cache, a layer split, dumps, --no-capture) the arena and the cache carve the
    // same free VRAM, as before.
    const bool qm_borrow = qm_prompt && o.serve && !o.no_prefill_borrow && !o.expert_profile.empty() &&
                           o.expert_cache != 0 && !o.no_pool && !o.no_capture && !o.no_token_graph &&
                           !multi_gpu && o.dump_layers.empty() && o.dump_halves.empty();
    const bool auto_cache = o.expert_cache < 0;
    // A serve that runs the verify window and its captured graphs needs real free VRAM once the expert cache is
    // written, not only the OS reserve: with --vram-reserve-mib 700 the window capture failed "out of memory" and
    // left the thread's capture state broken ("the context reset failed").  Keep 350 MiB free for that on a
    // native-pack serve (lowered from the historical 1.5 GiB, then 500 MiB: heavy quants - e.g. Q8_K_XL's 3.4 GiB dense pack
    // on an 8 GB card - sized the auto expert cache to 0 slots under 1.5 GiB and refused --spec; the borrow
    // clamp below still reserves the prompt arena and its post-cache allocations against this floor); the
    // user's reserve still bounds the sizing above it (STRATA_SERVE_FREE_FLOOR_MIB overrides).
    const int64_t serve_floor_mib = std::getenv("STRATA_SERVE_FREE_FLOOR_MIB")
                                        ? std::atoll(std::getenv("STRATA_SERVE_FREE_FLOOR_MIB")) : 350;
    // (the effective reserve the autosizer honors: the user's --vram-reserve-mib clamped to
    // [300, max(floor, 350)] - the old setup default of 500 therefore sizes at 350 now, a lower
    // user value is respected down to the 300 MiB hard safety floor, and STRATA_SERVE_FREE_FLOOR_MIB
    // above 350 raises the cap for rigs that want the old margin)
    const int64_t reserve_cap_mib = std::max<int64_t>(serve_floor_mib, 350);
    const int64_t reserve_eff_mib = (o.serve && native_pack)
        ? std::max<int64_t>(300, std::min<int64_t>(o.vram_reserve_mib, reserve_cap_mib))
        : o.vram_reserve_mib;
    bool small_card_8g = false;   // (<= 8.5 GiB total: auto prefill chunk caps at 2048 - see the fits below)
    {
        size_t fb0 = 0, tb0 = 0;
        if (cudaMemGetInfo(&fb0, &tb0) == cudaSuccess)
            small_card_8g = tb0 <= (size_t) (8.5 * 1024.0 * 1024.0 * 1024.0);
    }
    // (parallel rows: the objects are declared here so the rows attempt at serve setup can step down
    // row by row; their sessions are sized by the autosizer charge below, not allocated yet - allocating
    // them first was measured to starve the cache (the autosizer's modeled post-loads then double-count
    // against the reduced free reading: 244 slots vs 2148 charged), so the charge stays, clones-only.)
    strata::core::QwenRows rows;
    std::vector<std::unique_ptr<strata::core::Dflash2Drafter>> row_df2;
    std::vector<std::vector<float>> row_ple_host;
    std::vector<void*> row_ple_dev;
    bool rows_sessions_done = false;
    // Lazy rows (Option B2): with --parallel > 1 the cache is sized for ONE resident row at boot and the
    // other rows are promoted on burst by lending the cache's tail (the VMM LendableArena, as VLEND does).
    // `rows_lazy` is provisional until the cache open proves lending works; `rows_base_slots` is the
    // steady N-row cache (today's sizing) and the lend floor. Falls back to the static rows when the
    // cache cannot lend, when vision lending owns the tail, or on an explicit --expert-cache.
    const bool rows_lazy_want = o.parallel > 1 && o.serve && native_pack && stages.empty() && !multi_gpu &&
                                !(o.vision && vision_lend_need() > 0);
    bool rows_lazy = false;
    int64_t rows_base_slots = 0;
    int64_t rows_lazy_delta_mib = 0;
    uint64_t rows_voucher_bytes = 0;   // (one row's session + verifier + clone estimate: the lend quantum)
    uint64_t rows_keep_bytes = 0;      // (the lend floor in arena bytes, fixed at rows boot)
    int64_t rows_prefill_reserved_mib = 0;   // (chunked-prefill module pre-funded in the autosizer, MiB)
    if (o.expert_cache < 0) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        if (qm_prompt && o.prefill_chunk > 0) {
            const int64_t blob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
            // expert-cache floor left after reserving the prompt arena. `MNTQ_QM_PREFILL_MIN_SLOTS` can lower
            // it (default 256) so a larger prefill chunk is tried on a tight card; allocation still fails loudly.
            const int64_t min_slots =
                (std::getenv("MNTQ_QM_PREFILL_MIN_SLOTS") ? std::atoll(std::getenv("MNTQ_QM_PREFILL_MIN_SLOTS")) : 256);
            const int64_t ceiling = o.prefill_auto ? (small_card_8g ? 2048 : 8192)
                                                   : std::min<int64_t>(o.prefill_chunk, 8192);
            // borrowing: the cache the VRAM holds with the reserve alone, and the slots a chunk's arena takes
            const int64_t full_slots = ((int64_t) free_b - (reserve_eff_mib << 20)) / blob;
            auto lend_for = [&](int64_t c) -> int64_t {
                const uint64_t need = strata::prefill::Qwen35MoePrefill::bytes_needed(g, ss, c);
                return (int64_t) ((need + (uint64_t) blob - 1) / (uint64_t) blob);   // (uniform slots: conservative)
            };
            auto lend_bytes_for = [&](int64_t c) -> uint64_t {
                return strata::prefill::Qwen35MoePrefill::bytes_needed(g, ss, c);
            };
            int64_t fit = 256;
            // 6144 was measured (301-304 tok/s) but 4096 is faster (309) here, so auto stops at 4096; 3072 is
            // kept as a finer fallback for cards where the 4096 arena leaves too few expert-cache slots.
            for (const int64_t c : {8192, 4096, 3072, 2048, 1024, 512, 256}) {
                if (c > ceiling) continue;
                if (qm_borrow) {
                    const int64_t k = lend_for(c);
                    const uint64_t cache_bytes = (uint64_t) full_slots * (uint64_t) blob;
                    if (k + min_slots <= full_slots && lend_bytes_for(c) * 100 <= 85 * cache_bytes) { fit = c; break; }
                } else {
                    const int64_t reserve_mib = reserve_eff_mib + prompt_path_mib(c);
                    const int64_t slots = ((int64_t) free_b - (reserve_mib << 20)) / blob;
                    if (slots >= min_slots) { fit = c; break; }
                }
            }
            if (fit != o.prefill_chunk)
                std::fprintf(stderr, "mntq generate: qwen35moe prompt chunk %lld -> %lld tokens so %s (%.2f GiB free)\n",
                             (long long) o.prefill_chunk, (long long) fit,
                             qm_borrow ? "the borrowed arena still leaves a real expert cache"
                                       : "the arena and the expert cache both fit",
                             (double) free_b / 1073741824.0);
            o.prefill_chunk = fit;
            o.prefill_auto = false;   // the largest fitting batch is now concrete for every prompt path
        }
        // Plan v0.3 P5: the batched prompt path's chunk buffers are allocated later, so they are reserved here -
        // under WDDM an over-subscribed allocation does not fail, it pages to system memory and crawls.
        // (with borrowing - the default with a profile - the prompt path lends cache slots instead; the
        // qwen35moe chunk path always allocates its own, so it never lends)
        const bool borrow = !o.no_prefill_borrow && !o.expert_profile.empty() && !qm_prompt;
        // The native serve loop's qwen4 prompt path never borrows (own buffers only - see q4_prefill_on in
        // the repl: over borrowed slots later reads degenerate), so sizing as if it borrowed reserves
        // nothing for its arena: the first prompt's init fails, the verify-window fallback follows, and
        // that path dies on an unchecked allocation (`copy_i32_from_mapped launch: out of memory`).
        // Reserve the arena's exact size (bytes_needed at the chunk the repl will ask for) up front.
        const bool q4_own = o.serve && native_pack && !qm_prompt;
        int64_t pf_chunk = o.prefill_auto ? 1024 : o.prefill_chunk;
        int64_t prefill_mib = (pf_chunk > 0 && !qm_borrow && (q4_own || !borrow))
            ? (int64_t) (strata::prefill::Prefill::bytes_needed(g, ss, pf_chunk) >> 20) + 64
            : 0;
        int64_t reserve = ((int64_t) reserve_eff_mib + prefill_mib) << 20;
        int64_t slots = ((int64_t) free_b - reserve) / (int64_t) strata::kernels::cpu::expert_layout().max_blob;
        if (!profile.empty()) slots = std::min<int64_t>(slots, (int64_t) profile.size());
        // Heavy quants (Q8_K_XL's dense pack on an 8 GB card) can leave this at 0 slots once the qwen4 arena
        // is reserved - and a 0-slot cache refuses --spec below ("needs the device residency table") even
        // though a handful of resident experts (the CPU pool computes the rest) is enough to build that
        // table. Shrink the reserved arena first, and keep o.prefill_chunk at the shrunk size so the repl
        // actually allocates that arena instead of the original chunk on top of the cache.
        const int64_t blob_b = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
        const int64_t pf_chunk0 = pf_chunk;
        while (q4_own && slots < 8 && pf_chunk > 128) {
            pf_chunk = std::max<int64_t>(128, pf_chunk / 2);
            prefill_mib = (int64_t) (strata::prefill::Prefill::bytes_needed(g, ss, pf_chunk) >> 20) + 64;
            reserve = ((int64_t) reserve_eff_mib + prefill_mib) << 20;
            slots = ((int64_t) free_b - reserve) / blob_b;
            if (!profile.empty()) slots = std::min<int64_t>(slots, (int64_t) profile.size());
            std::fprintf(stderr, "mntq generate: expert cache auto: prompt chunk -> %lld tokens so the cache "
                                 "keeps %lld slots (%.2f GiB free)\n",
                         (long long) pf_chunk, (long long) slots, (double) free_b / 1073741824.0);
        }
        if (q4_own && pf_chunk != pf_chunk0) {
            o.prefill_chunk = pf_chunk;
            o.prefill_auto = false;   // the arena the reserve assumed is now the concrete chunk
        }
        // An explicit --prefill on the qwen4 (non-qm native) path: clamp it to what fits, as the qwen35moe
        // fit above does for its own path.  Unclamped, an 8192 chunk's arena reserve sized the cache to 0
        // slots and --spec then refused to start ("needs the device residency table", 2026-12-13).  Clamping
        // by reserving the arena against the cache is NOT the fix either: it shrinks the cache below the
        // borrow threshold, the prompt path then allocates its own buffers on top and dies allocating them
        // (measured: "prefill gemm: cublasCreate failed").  The fit below therefore requires BOTH: the
        // borrow fit (arena in lent slots with 128 to spare, at most 85% of the cache - the same criteria
        // as the qwen35moe borrow fit above, for the one-shot path that borrows) and the own-buffers fit
        // (arena reserved against the cache with 1 GiB for what loads after it, for the serve repl, which
        // never borrows for qwen4 - see can_borrow there).
        if (native_pack && !qm_prompt && !o.prefill_auto && o.prefill_chunk > 256) {
            const int64_t blob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
            const int64_t before = o.prefill_chunk;
            // both prompt-path allocations must fit: borrowing (one-shot generate) needs the arena in lent
            // slots with 128 to spare and at most 85% of the cache; own buffers (the serve repl - it never
            // borrows for qwen4, see can_borrow there) need the arena + 1 GiB of post-cache allocations
            // (cuBLAS state, the verify window, token graph) beside a real cache.  Either alone is not
            // enough: borrow-fit alone picks chunks whose own allocation then OOMs in serve, and
            // own-fit alone (reserving the arena against the cache) shrinks the cache below the borrow
            // threshold and flips one-shot into the same failing own allocation.  Both measured 2026-12-13.
            int64_t full_slots = ((int64_t) free_b - (reserve_eff_mib << 20)) / blob;
            if (!profile.empty()) full_slots = std::min<int64_t>(full_slots, (int64_t) profile.size());
            const uint64_t cache_bytes = (uint64_t) std::max<int64_t>(full_slots, 0) * (uint64_t) blob;
            auto slots_own = [&](int64_t c) -> int64_t {
                const int64_t mib = (int64_t) (strata::prefill::Prefill::bytes_needed(g, ss, c) >> 20) + 64 + 1024;
                int64_t sl = ((int64_t) free_b - (((int64_t) reserve_eff_mib + mib) << 20)) / blob;
                if (!profile.empty()) sl = std::min<int64_t>(sl, (int64_t) profile.size());
                return sl;
            };
            auto fits = [&](int64_t c) -> bool {
                const uint64_t need = strata::prefill::Prefill::bytes_needed(g, ss, c);
                const int64_t k = (int64_t) ((need + (uint64_t) blob - 1) / (uint64_t) blob);
                return k + 128 <= full_slots && need * 100 <= 85 * cache_bytes && slots_own(c) >= 256;
            };
            // never above 2048: measured on this 8 GB card, a 4096 arena (own buffers, serve) dies in
            // cublasCreate and the borrow fit at 4096 leaves the one-shot path allocating its own buffers
            // instead of borrowing - 2048 is the largest chunk that runs in both paths here
            //
            // Tier-1 port (upstream Strata 39920c2, PR8): with STRATA_RTX30_Q4=1 on sm_86, a 4096 request
            // splits a ~4.1k prompt into 2 chunks (every expert streamed twice). Dropping the streamed
            // ring 384->256 frees the difference, so ONE 4608-token chunk fits - but only when the same
            // `fits` margins hold at ring=256, measured here before anything is committed. The ring env
            // stays set for the process on success (prefill.cpp's ring_slots() reads it per call, which
            // is what sizes the real arena); on failure it is removed and the 2048 cap stands.
            bool rtx30_4608 = false;
            if (o.prefill_chunk > 2048) {
                const char* ring_env = std::getenv("STRATA_PREFILL_RING");
                const bool ring_user_named = ring_env != nullptr && ring_env[0] != '\0';
                const bool rtx30_fast_pf = strata::core::rtx30_q4_fast() &&
                                           strata::core::rtx30_q4_env_sub("STRATA_RTX30_Q4_LM", true);
                if (o.prefill_chunk == 4096 && rtx30_fast_pf && !ring_user_named &&
                    !strata::qwen_defaults_026()) {
                    set_env("STRATA_PREFILL_RING", "256");
                    if (fits(4608)) {
                        o.prefill_chunk = 4608;
                        rtx30_4608 = true;
                        std::fprintf(stderr, "mntq generate: rtx30_q4 prefill: chunk 4096 -> 4608 tokens in one "
                                             "chunk with the streamed ring at 256 (sm_86, fits at ring=256)\n");
                    } else {
#if defined(_WIN32)
                        _putenv_s("STRATA_PREFILL_RING", "");
#else
                        unsetenv("STRATA_PREFILL_RING");
#endif
                    }
                }
                if (!rtx30_4608) o.prefill_chunk = 2048;
            }
            while (o.prefill_chunk > 256 && !fits(o.prefill_chunk)) o.prefill_chunk /= 2;
            const int64_t kept_slots = std::min<int64_t>(full_slots, slots_own(o.prefill_chunk));
            if (o.prefill_chunk != before) {
                std::fprintf(stderr, "mntq generate: qwen4 prompt chunk %lld -> %lld tokens so the expert cache "
                                     "keeps %lld slots (%.2f GiB free)\n",
                             (long long) before, (long long) o.prefill_chunk,
                             (long long) kept_slots, (double) free_b / 1073741824.0);
                pf_chunk = o.prefill_chunk;
                prefill_mib = (pf_chunk > 0 && !qm_borrow && (q4_own || !borrow))
                    ? (int64_t) (strata::prefill::Prefill::bytes_needed(g, ss, pf_chunk) >> 20) + 64
                    : 0;
                reserve = ((int64_t) reserve_eff_mib + prefill_mib) << 20;
                slots = ((int64_t) free_b - reserve) / blob;
                if (!profile.empty()) slots = std::min<int64_t>(slots, (int64_t) profile.size());
            }
        }
        // Last resort for --expert-cache auto: if the arena reserve still leaves < 8 slots but the card holds
        // a few experts beside the reserve alone, grant those. The borrow clamp below may shrink this again
        // (it keeps >= 8 whenever slots > 0), and the prompt path's allocation halving-retries at init, so a
        // small cache here still builds the residency table --spec needs instead of aborting the start.
        if (slots < 8) {
            int64_t phys = ((int64_t) free_b - ((int64_t) reserve_eff_mib << 20)) / blob_b;
            if (!profile.empty()) phys = std::min<int64_t>(phys, (int64_t) profile.size());
            if (phys > slots) slots = std::min<int64_t>(8, phys);
        }
        // A serve on a small card (8 GB): with borrowing the cache is meant to lend the prompt path its buffers, but
        // a cache of few slots cannot (lend_slots + 128 slots), and the prompt path then allocates them on top - after
        // the cache took everything above the reserve.  Together with the verify window, that left ~100 MiB free, and
        // what a first request creates later (cuBLAS state, window graphs: ~100 MiB measured) ran the card out of
        // memory - "verify arena does not fit", cuBLAS status 14, "round capture".  So when the buffers will be the
        // prompt path's own, they come out of the cache's share, down to the floor the load line asks (STRATA_
        // SERVE_FREE_FLOOR_MIB, default 350 MiB free once everything is loaded).  A card that can lend (or has the
        // room) is untouched: the floor only binds when the cache would eat into it.
        //
        // The qwen4 serve path never borrows (the repl's can_borrow is false - over borrowed slots later reads
        // degenerate), so for q4_own the cache-lends arithmetic below must not skip this floor even when a
        // profile makes borrowing look possible at sizing time: the arena is an OWN allocation on top of the
        // cache, and what loads after the cache (the verify window, the DFlash2 pack and its head) comes out of
        // the same free VRAM.  Measured on a --draft dflash2 GSQ IQ3_XXS serve (8 GB): the cache kept the arena
        // reserve on paper, the drafter's ~1.2 GiB ate it, the prompt arena halved itself at init and the MMQ
        // scratch pool then ran the card dry mid-prompt ("prefill mmq: iota: out of memory"), leaving the
        // 16-token verify-window read (~80 tok/s) for a 6,613-token harness prompt.
        if ((borrow || q4_own) && o.serve && !multi_gpu && o.prefill_chunk > 0 && slots > 0) {
            const int64_t blob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
            auto k_for = [&](int64_t c) { return ((int64_t) strata::prefill::Prefill::bytes_needed(g, ss, c) + blob - 1) / blob; };
            auto can_lend = [&](int64_t sl) {
                if (o.prefill_auto) {
                    for (const int64_t c : {8192, 4096, 3072, 2048, 1024, 512, 256})
                        if (k_for(c) + 128 <= sl && k_for(c) * 100 <= 92 * sl) return true;
                    return false;
                }
                for (int64_t c = o.prefill_chunk; c >= 256; c /= 2)
                    if (k_for(c) + 128 <= sl) return true;
                return false;
            };
            if (q4_own || !can_lend(slots)) {
                int64_t own_mib = (int64_t) (strata::prefill::Prefill::bytes_needed(g, ss, o.prefill_auto ? 1024 : o.prefill_chunk) >> 20);   // (the 1024 basis the clamp always used: plan_lend picks the real chunk at request time within the cap above, and reserving its full arena here costs more slots than the capped chunk earns)
                // (measured on an 8 GB card at --prefill 512 --spec 4: the prompt path took its bytes_needed + ~180 MiB of
                // cuBLAS and staging state, the verify window ~90 MiB, the host-registered expert tiers' tables ~110 MiB)
                int64_t verify_mib = 16 * ((int64_t) o.spec + 2);
                // --draft dflash2 loads AFTER the cache (serve setup: pack, buffers, K/V ring, draft head -
                // "~1.2 GiB of VRAM in all", see the dflash2 bind failure note below); it comes out of the same
                // free VRAM, so at sizing time it is charged here automatically.  The GGUF drafter's arena
                // and buffers (~320 MiB) and a lazily-loaded MTP fallback (~360 MiB, only when the MTP was
                // deferred and can still load after sizing) are charged the same way - the pack's 1229 MiB
                // is measured (232 weights + 515 head + ~174 codebooks + ring/buffers/graphs).
                int64_t drafter_mib = 0;
                if (o.draft == "dflash2") drafter_mib += 1229;
                if (!o.dflash.empty()) drafter_mib += 320;
                // (parallel rows: charge the rows' REAL marginal footprint - session_bytes exact
                // (kv-resident aware, so --kv-resident/--kv-streaming shrinks it), the verifier arena
                // carve, and the measured ~100 MiB per drafter clone - instead of letting the rows
                // init into VRAM the cache already spent and step down afterwards. The main session
                // arena is already out of this free reading but is freed before the rows init in rows
                // mode, so one session is credited back. xcache then scales to whatever genuinely
                // remains; row-init partial step-down and the post-init 256 MiB gate stay as the
                // safety net when N rows + a minimum cache still do not fit.)
                {
                    const int n_rows_pre = std::min(std::max(o.parallel, 1), 4);
                    if (n_rows_pre > 1 && o.serve && native_pack) {
                        const int64_t sess_mib = (int64_t) ((strata::core::session_bytes(g, o.max_context, K) + (1ull << 20) - 1) >> 20);
                        int64_t nv = 0;
                        if (const strata::core::WeightRef* wo = wt.find("output.weight")) nv = wo->ne1;
                        const int64_t ver_mib = nv > 0
                            ? (int64_t) ((strata::core::Verifier::arena_bytes_needed(g, o.max_context, K, ver_max_t, nv, 0) + (1ull << 20) - 1) >> 20)
                            : 256;
                        const int64_t clone_mib = o.draft == "dflash2" ? 100 : 0;
                        const int64_t rows_mib_full = (n_rows_pre - 1) * sess_mib + n_rows_pre * (ver_mib + clone_mib);
                        // (lazy rows: the BOOT cache is sized for the one resident row - its session is
                        // the credited main-session arena, so only its verifier+clone are charged - and
                        // the full charge is remembered as the lend floor's delta below)
                        const int64_t rows_mib = rows_lazy_want ? (ver_mib + clone_mib) : rows_mib_full;
                        drafter_mib += rows_mib;
                        if (rows_lazy_want) {
                            rows_lazy = true;
                            rows_lazy_delta_mib = rows_mib_full - rows_mib;
                            rows_voucher_bytes = (uint64_t) (sess_mib + ver_mib + clone_mib) << 20;
                        }
                        own_mib = 0;      // (rows read prompts through their own verifiers: the single-loop
                                          // prompt arena never allocates in rows mode; on the fallback its
                                          // init failure degrades to smaller chunks / verify windows)
                        verify_mib = 0;   // (the main verifier is released before the rows init)
                        if (o.draft == "dflash2") drafter_mib -= 229;   // (parent prepare deferred: bind-only ~1.0 GiB, no captured parent graphs)
                        std::fprintf(stderr, "mntq generate: %d parallel rows reserve ~%lld MiB (%lld MiB session + "
                                             "%lld MiB verifier%s per row, main session credited)%s\n",
                                     n_rows_pre, (long long) rows_mib, (long long) sess_mib, (long long) ver_mib,
                                     clone_mib ? " + ~100 MiB clone" : "",
                                     rows_lazy_want ? " - LAZY rows: boot cache sized for 1 row, bursts lend its tail" : "");
                    }
                }
                if (mtp_deferred && !o.mtp.empty() &&
                    !(o.draft == "dflash2" && o.draft_fallback != "mtp"))
                    drafter_mib += 360;
                const int64_t other_mib = 192 + 112 + drafter_mib;
                const int64_t floor_mib = serve_floor_mib;
                const int64_t post_mib = own_mib + verify_mib + other_mib;
                const int64_t by_floor = ((int64_t) (free_b >> 20) - post_mib - floor_mib) * (1ll << 20) / blob;
                if (by_floor < slots) {
                    const int64_t keep = std::max<int64_t>(std::min<int64_t>(by_floor, slots), 8);
                    std::fprintf(stderr, "mntq generate: the prompt path's own buffers (%lld MiB) and what is loaded after the cache "
                                         "(~%lld MiB) come out of the expert cache's share: %lld -> %lld slots, to keep ~%lld "
                                         "MiB free once everything is loaded\n", (long long) own_mib, (long long) (post_mib - own_mib),
                                 (long long) slots, (long long) keep, (long long) floor_mib);
                    slots = keep;
                }
                if (rows_lazy) {
                    // (the lend floor: the steady N-row cache the full charge would have sized - bursts
                    // may lend down to here, never below; promotions beyond it park until a row frees)
                    const int64_t delta_slots = rows_lazy_delta_mib * (1ll << 20) / blob;
                    rows_base_slots = std::max<int64_t>(8, std::min<int64_t>(slots, by_floor - delta_slots));
                    std::fprintf(stderr, "mntq generate: lazy rows: boot cache %lld slots, steady lend floor %lld slots, "
                                         "one row's voucher ~%lld MiB\n", (long long) slots, (long long) rows_base_slots,
                                 (long long) (rows_voucher_bytes >> 20));
                    // (pre-fund ONE chunked-prefill module: without this, creation at first slice
                    // measures live free VRAM and - with the cache lent to its floor under multi-row
                    // pressure - no layout fits, so the request defers and falls back to verify-window
                    // reads at ~50 tok/s. Reserving the module up front (shrinking boot cache and
                    // floor alike, so promotion accounting stays consistent) makes the creation gate
                    // a pure safety check. Floor-protected: the steady cache never drops below 512
                    // slots for this charge (smaller cards reserve partially or not at all).
                    // MNTQ_ROWS_PREFILL_MODULE_MB: unset = the 1024 layout's bytes_needed, 0 = off
                    // (legacy deferral), N = cap the reservation at N MiB)
                    const char* mod_env = std::getenv("MNTQ_ROWS_PREFILL_MODULE_MB");
                    const int64_t mod_cap_mib = mod_env ? std::atoll(mod_env) : -1;
                    if (mod_cap_mib != 0) {
                        int64_t charge_mib = (int64_t) (strata::prefill::Prefill::bytes_needed(g, ss, 1024) >> 20);
                        if (mod_cap_mib > 0) charge_mib = std::min(charge_mib, mod_cap_mib);
                        int64_t delta = charge_mib * (1ll << 20) / blob;
                        const int64_t floor_slots = 512;
                        if (rows_base_slots > floor_slots)
                            delta = std::min(delta, rows_base_slots - floor_slots);
                        else
                            delta = 0;
                        if (delta > 0) {
                            rows_prefill_reserved_mib = delta * blob >> 20;
                            slots = std::max<int64_t>(8, slots - delta);
                            rows_base_slots -= delta;
                            std::fprintf(stderr, "mntq generate: chunked-prefill module pre-funded: reserved %lld MiB "
                                                 "(boot cache -> %lld slots, lend floor -> %lld slots)\n",
                                         (long long) rows_prefill_reserved_mib, (long long) slots,
                                         (long long) rows_base_slots);
                        } else {
                            std::fprintf(stderr, "mntq generate: chunked-prefill module NOT pre-funded (steady cache "
                                                 "%lld slots at/below the 512-slot floor protection)\n",
                                         (long long) rows_base_slots);
                        }
                    }
                }
            }
        }
        o.expert_cache = (int) std::max<int64_t>(slots, 0);
        std::fprintf(stderr, "mntq generate: expert cache auto: %.2f GiB free, %d MiB reserved -> %d slots\n",
                     (double) free_b / 1073741824.0, (int) reserve_eff_mib, o.expert_cache);
    } else if (multi_gpu && o.expert_cache > 0) {
        // a layer split's prompt path has its own buffers (it borrows no slots): an explicit cache size leaves room
        // for them and the reserve, or the first prompt fails with "device buffers ... do not fit"
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const int64_t prefill_mib = prompt_path_mib(o.prefill_chunk);
        const int64_t reserve = ((int64_t) reserve_eff_mib + prefill_mib) << 20;
        const int64_t fit = std::max<int64_t>(((int64_t) free_b - reserve) / (int64_t) strata::kernels::cpu::expert_layout().max_blob, 0);
        if (o.expert_cache > fit) {
            std::fprintf(stderr, "mntq generate: layer split: --expert-cache %d leaves no room for the prompt path's "
                                 "buffers (%lld MiB) on CUDA0: %lld slots\n", o.expert_cache, (long long) prefill_mib,
                         (long long) fit);
            o.expert_cache = (int) fit;
        }
    }
    // plan v0.3 P6: a native pack's blobs differ per layer, so with a profile its slots are sized per pair: the
    // same VRAM holds ~30% more IQ3_XXS experts than slots of the largest blob would.
    //
    // AND ONLY WHILE A SLOT'S OCCUPANT IS FIXED.  Those sizes are the sizes of the pairs in PROFILE ORDER, which
    // is the order `admit` fills the free slots in and nothing else.  A cache that may change an occupant breaks
    // the correspondence: `--expert-cache-evict` hands a victim's slot to a newcomer of ANOTHER layer, whose blob
    // can be the larger one, and `--expert-cache-per-layer` fills by LAYER RANGE rather than in profile order -
    // measured there, slot 704 (layer 16's first) was sized 1,769,472 B while layer 16's blob is 2,039,808 B, so
    // the fill's tail ran into the slot after it and `verify_slot` failed at byte 1769472.  Both get slots of the
    // largest blob instead: correct by construction, at ~0.3% of the slots on this Q4_K_M pack (13% blob spread)
    // and up to ~23% on an IQ3_XXS one.
    std::vector<int64_t> sized_slots;
    if (native_pack && o.expert_cache > 0 && !profile.empty() && !o.expert_cache_evict &&
        !o.expert_cache_per_layer) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const auto& lay = strata::kernels::cpu::expert_layout();
        const uint64_t budget = (uint64_t) o.expert_cache * lay.max_blob;   // what the uniform sizing granted
        uint64_t used = 0;
        size_t free_room = free_b > ((size_t) reserve_eff_mib << 20) ? free_b - ((size_t) reserve_eff_mib << 20) : 0;
        const uint64_t cap = std::min<uint64_t>(budget, (uint64_t) free_room);
        for (const auto& pr : profile) {
            const uint64_t b = (lay.blob_bytes(pr.first) + 255) / 256 * 256;
            if (used + b > cap) break;
            used += b;
            sized_slots.push_back((int64_t) lay.blob_bytes(pr.first));
        }
        o.expert_cache = (int) sized_slots.size();
    }
    if (o.expert_cache > 0) {
        // keep the first `keep_bytes` of the cache (the profile's hottest experts first); false when nothing is left
        auto shrink_to = [&](int64_t keep_bytes) -> bool {
            // An auto cache keeps at least one slot: shrinking all the way to 0 here (the reserve recheck
            // below can ask for more back than a small cache holds) would abort --spec at the residency
            // check, while one slot (a few MiB past the reserve) builds the table and the CPU pool does
            // the rest. An explicit --expert-cache N keeps the old shrink-to-nothing behaviour.
            if (auto_cache && o.expert_cache > 0)
                keep_bytes = std::max<int64_t>(keep_bytes,
                                               (int64_t) strata::kernels::cpu::expert_layout().max_blob + 256);
            if (keep_bytes <= 0) { o.expert_cache = 0; sized_slots.clear(); return false; }
            if (!sized_slots.empty()) {
                int64_t used = 0;
                size_t keep = 0;
                while (keep < sized_slots.size() && used + (sized_slots[keep] + 255) / 256 * 256 <= keep_bytes)
                    used += (sized_slots[keep++] + 255) / 256 * 256;
                sized_slots.resize(keep);
                o.expert_cache = (int) keep;
            } else {
                o.expert_cache = (int) (keep_bytes / (int64_t) strata::kernels::cpu::expert_layout().max_blob);
            }
            if (o.expert_cache <= 0) { o.expert_cache = 0; sized_slots.clear(); return false; }
            return true;
        };
        auto cache_bytes = [&]() -> int64_t {
            if (sized_slots.empty()) return (int64_t) o.expert_cache * (int64_t) strata::kernels::cpu::expert_layout().max_blob;
            int64_t b = 0;
            for (const int64_t s : sized_slots) b += (s + 255) / 256 * 256;
            return b;
        };
        // With `--expert-cache auto` the reserve must still be free once the slots are WRITTEN: under WDDM an
        // allocation is not resident until it is touched, and the free figure read before it can be ~1 GB too
        // high.  A cache sized from it filled the card to 0 MiB, the driver then paged, and a request that needed a
        // page back while the verify graph spun on a host flag never finished.  So the slots are zeroed and the
        // free figure read again; while it is short of the reserve the cache is reopened smaller.
        // STRATA_TEST_CACHE_FAIL=N: the first N opens fail as an out-of-commit cudaMalloc does (tests the retry)
        int fake_fails = std::getenv("STRATA_TEST_CACHE_FAIL") ? std::atoi(std::getenv("STRATA_TEST_CACHE_FAIL")) : 0;
        int failed = 0;
#if !defined(STRATA_USE_HIP)
        // an on-demand vision encoder (serve --vision; the server sets STRATA_GLM_VISION_LEND_MB): the cache is mapped
        // in pieces, so its tail can be given back while a picture is read (HIP: only VRAM that is free is lent).
        // Lazy --parallel rows lend the same tail for burst promotions (rows_lazy excludes vision configs).
        if (o.serve && ((o.vision && vision_lend_need() > 0) || rows_lazy)) xcache.set_lendable(true);
#endif
        for (int attempt = 0;; ++attempt) {
            bool ok = false;
            if (fake_fails > 0) {
                --fake_fails;
                err = "ExpertCache: cudaMalloc failed: out of memory (MNTQ_TEST_CACHE_FAIL)";
            } else {
                ok = sized_slots.empty()
                    ? xcache.open(o.expert_cache, g.n_layers, g.n_expert, (int64_t) strata::kernels::cpu::expert_layout().max_blob, err)
                    : xcache.open_sized(sized_slots, g.n_layers, g.n_expert, err);
            }
            if (!ok) {
                // Issue #60: on Windows a device allocation is also charged to the system commit (RAM + page file),
                // so with a small page file the cache's one big cudaMalloc fails while the VRAM is free.  An auto
                // cache then tries three quarters of the size, a few times, instead of stopping the engine.
                char commit[96] = "";
#if defined(_WIN32)
                MEMORYSTATUSEX ms{};
                ms.dwLength = sizeof ms;
                if (GlobalMemoryStatusEx(&ms))
                    std::snprintf(commit, sizeof commit, " (Windows has %.1f GiB of commit left: RAM + page file)",
                                  (double) ms.ullAvailPageFile / 1073741824.0);
#endif
                if (auto_cache && failed < 8 && shrink_to(cache_bytes() / 4 * 3)) {
                    ++failed;
                    std::fprintf(stderr, "mntq generate: %s%s; trying a smaller expert cache: %d slots\n", err.c_str(),
                                 commit, o.expert_cache);
                    continue;
                }
                std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
#if defined(_WIN32)
                std::fprintf(stderr, "mntq generate: on Windows the graphics card's memory also needs room in the page "
                                     "file: set it to \"System managed\" (System > About > Advanced system settings > "
                                     "Performance > Advanced > Virtual memory), or lower --expert-cache\n");
#endif
                return 1;
            }
            if (!auto_cache || attempt - failed >= 6) break;
            cudaMemset(xcache.device_slot(0), 0, (size_t) xcache.bytes());
            cudaDeviceSynchronize();
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            const int64_t want = (int64_t) reserve_eff_mib << 20;
            if ((int64_t) free_b >= want - (64ll << 20)) break;
            // short by (want - free); a figure of 0 only says "at least", so then give back a quarter as well
            int64_t give = want - (int64_t) free_b + (64ll << 20);
            if (free_b < ((size_t) 16 << 20)) give = std::max<int64_t>(give, xcache.bytes() / 4);
            const int64_t keep_bytes = xcache.bytes() - give;
            std::fprintf(stderr, "mntq generate: only %lld MiB free once the slots are written (reserve %d MiB); "
                                 "shrinking the expert cache\n", (long long) (free_b >> 20), (int) reserve_eff_mib);
            xcache.close();
            if (!shrink_to(keep_bytes)) break;
        }
        if (failed > 0 && o.expert_cache > 0)
            std::fprintf(stderr, "mntq generate: expert cache: %d slots (%.2f GiB) after %d smaller tries - a bigger "
                                 "page file lets it use more of the free VRAM\n",
                         o.expert_cache, (double) xcache.bytes() / 1073741824.0, failed);
        if (rows_lazy && !xcache.lendable()) {
            // (no VMM pieces on this device/build: the boot-sized cache cannot give its tail back, so the
            // rows go back to the static allocation - the gate/step-down still protect the start)
            std::fprintf(stderr, "mntq generate: lazy rows unavailable (the expert cache cannot lend its tail "
                                 "here) - allocating all rows statically\n");
            rows_lazy = false;
        }
    }
    if (o.expert_cache > 0) {
        std::fprintf(stderr, "mntq generate: expert cache %lld slots, %.2f GiB of VRAM; policy is\n",
                     (long long) xcache.slots(), xcache.gib());
        mem_mark("opening the expert cache");
        xcache.set_per_layer_admission(o.expert_cache_per_layer);
        xcache.set_eviction(o.expert_cache_evict);
        // Round 328 warned here that the GPU hit path was wrong (tokens diverged from a cache-off run from
        // token 0). That fault was fixed long since, and the warning outlived it (issue #23). What remains is
        // rounding: a GPU expert and the CPU's
        // compute the same quantized expert with different float order, so a near-tie can flip. Measured teacher-
        // forced on 2,557 tokens: 95-98% same top-1, and perplexity equal
        // (on - off = -0.005 +- 0.005 nats). Neither output is more correct than the other.
        std::fprintf(stderr,
                     "mntq generate: the GPU computes the experts in the cache; it rounds differently from the CPU,\n"
                     "                 so a reply can differ slightly from a run without the cache (the same quality).\n");
        if (o.expert_cache_per_layer) {
            int64_t lo = 0, hi = 0;
            xcache.layer_slot_range(0, lo, hi);
            std::fprintf(stderr, "                 R4.2g PER-LAYER: each layer owns %lld slots (%lld..%lld).\n",
                         (long long) (hi - lo), (long long) lo, (long long) (hi - 1));
        } else if (profile.empty()) {
            std::fprintf(stderr, "                 compulsory-miss (fills with whatever the run routes first).\n");
        } else {
            std::fprintf(stderr, "                 PROFILE, ranked by routing frequency.\n");
        }
        // R4.3: the one line that says whether a full pool keeps taking experts or starts refusing them.
        std::fprintf(stderr, "                 R4.3 EVICTION: %s\n",
                     o.expert_cache_evict ? "on - LRU victim past the LFU gate (>= 8 aged misses)"
                                          : "off - a full pool refuses every expert it has not got");
    }
    // ---- R4.2e: fill the tier from the profile.  This is the only place the plan is applied, and it runs
    // ONCE: with `slots` pairs and `slots` slots the cache is full when this returns, so the decode-time
    // admission finds no room and every non-profiled expert stays a CPU miss.  That is what makes the profile
    // the policy rather than a hint.
    int64_t prefilled = 0;
    if (!profile.empty() && srcp != nullptr) {
        const int64_t want = std::min<int64_t>((int64_t) profile.size(), xcache.slots());
        for (int64_t i = 0; i < want; ++i) {
            const int32_t slot = xcache.admit(profile[(size_t) i].first, profile[(size_t) i].second);
            if (slot == strata::core::kNotResident) break;
            const uint8_t* b = srcp->blob(profile[(size_t) i].first, profile[(size_t) i].second);
            if (b == nullptr || !xcache.fill_slot_blocking(slot, b, err,
                    (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(profile[(size_t) i].first))) {
                std::fprintf(stderr, "mntq generate: the profile fill failed at pair %lld: %s\n",
                             (long long) i, err.c_str());
                return 1;
            }
            ++prefilled;
        }
        // **AND ONE SLOT IS READ BACK AND COMPARED.**  A residency table that is right about indices and wrong
        // about bytes produces a plausible token, which is this project's most expensive failure mode; the
        // cache's own `verify_slot` is the check and it costs one 1.38 MB D2H at startup.
        if (prefilled > 0 && !xcache.verify_slot(xcache.slot_of(profile[0].first, profile[0].second),
                                srcp->blob(profile[0].first, profile[0].second), err,
                                (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(profile[0].first))) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
        mem_mark("the profile fill");
        std::fprintf(stderr, "mntq generate: pre-filled %lld of %lld slots from the profile; slot 0 verified\n",
                     (long long) prefilled, (long long) want);
    }

    if (o.resident_cpu_experts) {
        if (!src.pin_cache_complement(xcache, err, /*pin=*/false)) {
            std::fprintf(stderr, "mntq generate: CPU expert residency: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "mntq generate: steady-state CPU cache misses are resident in ordinary RAM; borrowed cache entries may use mmap during prompt prefill\n");
    }

    for (auto& stp : stages) {
        GpuStage& st = *stp;
        const auto& lay = strata::kernels::cpu::expert_layout();
        const int64_t room = stage_room(st.dev, true);
        const strata::core::OnDevice on(st.dev);
        std::vector<int64_t> sized;
        int64_t used = 0;
        for (const auto& pr : st.profile) {
            const int64_t b = native_pack ? ((int64_t) lay.blob_bytes(pr.first) + 255) / 256 * 256 : (int64_t) lay.max_blob;
            if (used + b > room) break;
            used += b;
            sized.push_back((int64_t) lay.blob_bytes(pr.first));
        }
        if (sized.empty() ||
            !(native_pack ? st.cache.open_sized(sized, g.n_layers, g.n_expert, err)
                          : st.cache.open((int64_t) sized.size(), g.n_layers, g.n_expert, (int64_t) lay.max_blob, err))) {
            std::fprintf(stderr, "mntq generate: layer split, CUDA%d expert cache: %s\n", st.dev,
                         sized.empty() ? "no room" : err.c_str());
            return 1;
        }
        int64_t filled = 0;
        for (const auto& pr : st.profile) {
            if (filled >= st.cache.slots()) break;
            const int32_t slot = st.cache.admit(pr.first, pr.second);
            if (slot == strata::core::kNotResident) break;
            const uint8_t* b = srcp->blob(pr.first, pr.second);
            if (b == nullptr || !st.cache.fill_slot_blocking(slot, b, err, (int64_t) lay.blob_bytes(pr.first))) {
                std::fprintf(stderr, "mntq generate: layer split, CUDA%d profile fill failed at pair %lld: %s\n",
                             st.dev, (long long) filled, err.c_str());
                return 1;
            }
            ++filled;
        }
        if (filled == 0 || !st.cache.verify_slot(st.cache.slot_of(st.profile[0].first, st.profile[0].second),
                                                 srcp->blob(st.profile[0].first, st.profile[0].second), err,
                                                 (int64_t) lay.blob_bytes(st.profile[0].first))) {
            std::fprintf(stderr, "mntq generate: layer split, CUDA%d expert cache: %s\n", st.dev,
                         filled == 0 ? "nothing filled" : err.c_str());
            return 1;
        }
        std::fprintf(stderr, "mntq generate: layer split: CUDA%d runs layers %lld-%lld, expert cache %lld slots "
                             "(%.2f GiB), %lld of its %zu profiled pairs; slot 0 verified\n",
                     st.dev, (long long) st.lb, (long long) (st.le - 1), (long long) st.cache.slots(), st.cache.gib(),
                     (long long) filled, st.profile.size());
    }
    if (multi_gpu)
        std::fprintf(stderr, "mntq generate: layer split: CUDA0 runs layers 0-%lld\n", (long long) (split_at[0] - 1));

    std::array<strata::core::RemoteExperts, 3> remote_experts;
    const bool multi_remote = o.expert_cache_remote[1] > 0 || o.expert_cache_remote[2] > 0;
    if (o.expert_cache_remote[0] > 0) {
        if (o.expert_cache <= 0 || profile.empty() || o.no_pool) {
            std::fprintf(stderr, "mntq generate: remote experts need --expert-profile, "
                                 "a CUDA0 expert cache and the expert pool\n");
            return 2;
        }
        std::vector<std::pair<int32_t, int32_t>> ranked = profile;
        if (!stages.empty()) {   // a layer split: CUDA0's share of the profile, then the later stages' pairs no cache holds
            for (auto& st : stages)
                for (const auto& pr : st->profile)
                    if (st->cache.slot_of(pr.first, pr.second) < 0) ranked.push_back(pr);
        }
        if (multi_remote) {
            // The shipped frequency profile names only 8000 of 24576 experts. Once exhausted,
            // fill remaining VRAM from unranked pairs in expert-then-layer order: this spreads
            // the tail across all layers instead of concentrating it on layer zero.
            std::vector<uint8_t> seen((size_t) g.n_layers * (size_t) g.n_expert, 0);
            for (const auto& pair : ranked)
                if (pair.first >= 0 && pair.first < g.n_layers && pair.second >= 0 && pair.second < g.n_expert)
                    seen[(size_t) pair.first * (size_t) g.n_expert + (size_t) pair.second] = 1;
            for (int64_t e = 0; e < g.n_expert; ++e)
                for (int64_t l = 0; l < g.n_layers; ++l)
                    if (!seen[(size_t) l * (size_t) g.n_expert + (size_t) e])
                        ranked.emplace_back((int32_t) l, (int32_t) e);
            std::fprintf(stderr, "mntq generate: remote ranking: %zu profiled pairs, "
                                 "%zu other pairs to fill CUDA1..3\n", profile.size(), ranked.size() - profile.size());
        }
        std::array<std::vector<std::pair<int32_t, int32_t>>, 3> by_device;
        if (multi_remote) {
            // Either stripe experts for parallel GPU work, or give each layer one
            // secondary GPU to reduce switches and transfers over shared USB4.
            std::vector<uint8_t> assigned((size_t) g.n_layers * (size_t) g.n_expert, 0);
            const int devices = 1 + (o.expert_cache_remote[1] > 0) + (o.expert_cache_remote[2] > 0);
            int next = 0;
            for (const auto& pair : ranked) {
                if (pair.first < 0 || pair.first >= g.n_layers || pair.second < 0 || pair.second >= g.n_expert ||
                    xcache.slot_of(pair.first, pair.second) >= 0) continue;
                const size_t index = (size_t) pair.first * (size_t) g.n_expert + (size_t) pair.second;
                if (assigned[index]) continue;
                int target = -1;
                if (o.expert_cache_remote_placement == "layer") {
                    target = pair.first % devices;
                    // Other layers' owners may still have room: keep scanning ranks.
                    if (by_device[(size_t) target].size() >=
                        (size_t) o.expert_cache_remote[(size_t) target]) continue;
                } else {
                    for (int i = 0; i < devices; ++i) {
                        const int r = (next + i) % devices;
                        if (by_device[(size_t) r].size() < (size_t) o.expert_cache_remote[(size_t) r]) {
                            target = r;
                            break;
                        }
                    }
                    if (target < 0) break;
                }
                assigned[index] = 1;
                by_device[(size_t) target].push_back(pair);
                next = (target + 1) % devices;
            }
            std::fprintf(stderr, "mntq generate: remote ranks %s across %d CUDA devices\n",
                         o.expert_cache_remote_placement == "layer" ? "grouped by layer" : "striped", devices);
        } else {
            by_device[0] = std::move(ranked);
        }
        std::vector<uint8_t> claimed((size_t) g.n_layers * (size_t) g.n_expert, 0);
        for (auto& st : stages)   // a layer split: what a stage's cache holds is no helper's
            for (const auto& pr : st->profile)
                if (st->cache.slot_of(pr.first, pr.second) >= 0)
                    claimed[(size_t) pr.first * (size_t) g.n_expert + (size_t) pr.second] = 1;
        for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0) {
            if (!remote_experts[(size_t) r].open(remote_dev[r], o.expert_cache_remote[(size_t) r],
                     g.n_layers, g.n_expert, by_device[(size_t) r], xcache, *srcp, claimed, err)) {
                std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr, "mntq generate: CUDA%d: %lld additional experts, %.2f GiB; "
                                 "results return through pinned host rows\n", remote_dev[r],
                         (long long) remote_experts[(size_t) r].resident(), remote_experts[(size_t) r].gib());
        }
    }

    if (from_gguf) {
        // v1.1.32: the RAM tier - the experts no GPU holds, the profile's hottest first, then the rest
        std::vector<uint8_t> seen((size_t) g.n_layers * (size_t) g.n_expert, 0);
        std::vector<std::pair<int32_t, int32_t>> order, drop;
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e) {
                bool held = xcache.valid() && xcache.slot_of(l, e) != strata::core::kNotResident;
                for (auto& st : stages) held = held || st->cache.slot_of(l, e) != strata::core::kNotResident;
                const int64_t i = l * g.n_expert + e;
                for (int r = 0; r < 3; ++r)
                    held = held || (o.expert_cache_remote[(size_t) r] > 0 && remote_experts[(size_t) r].owns(i));
                if (held) { seen[(size_t) i] = 1; drop.emplace_back((int32_t) l, (int32_t) e); }
            }
        for (const auto& pr : profile) {
            if (pr.first < 0 || pr.first >= g.n_layers || pr.second < 0 || pr.second >= g.n_expert) continue;
            const size_t i = (size_t) pr.first * (size_t) g.n_expert + (size_t) pr.second;
            if (seen[i]) continue;
            seen[i] = 1;
            order.push_back(pr);
        }
        for (int64_t e = 0; e < g.n_expert; ++e)   // the unprofiled tail spread over the layers
            for (int64_t l = 0; l < g.n_layers; ++l)
                if (!seen[(size_t) (l * g.n_expert + e)]) order.emplace_back((int32_t) l, (int32_t) e);
        // --expert-mirror: also pin the VRAM tenants.  The adaptive tier can only evict a resident expert
        // that has a stable host copy; without this the RAM tier is exactly the complement of VRAM and
        // every swap is dropped.  The pairs are already in `drop` (released from the page cache), so they
        // can be taken into the arena in the same pass.
        if (o.expert_mirror) order.insert(order.end(), drop.begin(), drop.end());
        const uint64_t pin_limit = (o.expert_cache_remote[0] > 0 || multi_gpu) ? (8ull << 30) : 0;
        // The ladder the tiers follow: the GPUs took theirs above, so the RAM tier now takes every expert they
        // left - `want` is exactly those bytes - and only what will not fit in RAM is read from the SSD (or its
        // page cache) when routed.
        const auto& elay = strata::kernels::cpu::expert_layout();
        uint64_t want = 0;
        for (const auto& pr : order) want += elay.bytes[(size_t) pr.first];
        if (!gguf_src.make_resident(order, want, pin_limit, /*threads=*/6, drop, err)) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
        mem_mark("the experts' RAM tier");
        std::fprintf(stderr, "mntq generate: experts: %s; read in %.1f s\n", gguf_src.note().c_str(),
                     gguf_src.load_seconds());
        if (o.expert_mirror)
            std::fprintf(stderr, "mntq generate: expert mirror: %lld VRAM tenants pinned in RAM for adaptive swaps\n",
                         (long long) drop.size());
    }

    Drive drive;
    for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0)
        drive.d.remote[drive.d.remote_count++] = &remote_experts[(size_t) r];
    drive.d.hit_cpu_order = o.expert_cache_cpu_order;
    drive.d.split_rows = !o.no_split_rows;
    drive.d.pool = &pool;
    drive.d.src = srcp;
    drive.d.n_expert = g.n_expert;
    drive.d.jobs.resize((size_t) K);
    // ---- R4.2c: THE HIT PATH.  Every one of these is required for `hits_ready()`, which is all-or-nothing on
    // purpose: a half-configured hit path would compute some experts twice and others not at all, and a token
    // built on that is wrong rather than refused.
    void* hit_scratch = nullptr;
    int32_t* d_hit_slot = nullptr;
    int32_t* d_hit_dst = nullptr;
    uint8_t* d_hit_q8 = nullptr;
    float* d_hit_q8_scale = nullptr;   ///< R4.2h: the fp32 activation scales the CPU path also uses
    float* d_hit_out = nullptr;
    if (o.expert_cache > 0 && !o.no_pool) {
        const uint64_t sb = strata::kernels::moe_hit_grouped_scratch_bytes(K, g.n_embd, strata::kernels::cpu::FF);
        if (cudaMalloc(&hit_scratch, (size_t) sb) != cudaSuccess ||
            cudaMalloc((void**) &d_hit_slot, (size_t) K * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc((void**) &d_hit_dst, (size_t) K * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc((void**) &d_hit_q8, (size_t) (g.n_embd / 32) * 34) != cudaSuccess ||
            // R4.2h: the fp32 activation scales.  Without this the GPU's hits use the block's fp16 `d`
            // while the CPU's misses use `ActQ::scale`, which is fp32 - a 4.761e-04 relative disagreement on
            // every chunk, and the reason enabling the cache changed the tokens.
            cudaMalloc((void**) &d_hit_q8_scale, (size_t) (g.n_embd / 32) * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &d_hit_out, (size_t) K * g.n_embd * 4) != cudaSuccess) {
            std::fprintf(stderr, "mntq generate: the R4 hit path could not allocate its device buffers\n");
            return 1;
        }
        drive.d.cache = &xcache;
        drive.d.cache_stream = main_cs;
        drive.d.cache_base = (const uint8_t*) xcache.device_slot(0);
        drive.d.cache_blob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
        drive.d.cache_slot_off = xcache.slot_offsets();
        drive.d.hit_scratch = hit_scratch;
        drive.d.parts_out = d_parts;
        drive.d.hit_out = d_hit_out;
        drive.d.parts_elems = K * g.n_embd;
        drive.d.mixed = ss.block.mixed;
        drive.d.x_q8_0_hit = d_hit_q8;
        drive.d.x_q8_0_hit_scale = d_hit_q8_scale;
        drive.d.d_slot = d_hit_slot;
        drive.d.d_dst = d_hit_dst;
        drive.d.h_slot.resize((size_t) K);
        cudaEvent_t hit_done = nullptr;
        if (cudaEventCreate(&hit_done) != cudaSuccess) {
            std::fprintf(stderr, "mntq generate: the hit path could not create its probe event\n");
            return 1;
        }
        drive.d.hit_done = (void*) hit_done;
        drive.d.hit_poke = !o.no_hit_poke;
        drive.d.h_dst.resize((size_t) K);
        mem_mark("the R4 hit path");
        std::fprintf(stderr, "mntq generate: R4 hit path ON - resident experts are computed on the GPU\n");
    }
    // ---- P0.S8: the routing trace.  Only meaningful with the pool running, because the ids arrive through
    // the doorbell that the pool consumes - so `--no-pool` is refused rather than silently producing an empty
    // file that would read as "the router selected nothing".
    // ---- PER-STAGE TIMING.  `--no-capture` only: an event recorded inside a stream capture is silently
    // dropped, so a captured graph cannot carry these events and the numbers would be zeros that read as
    // "every stage is free".  Refusing is the fix.
    if (o.stage_timing) {
        if (!o.no_capture) {
            std::fprintf(stderr, "mntq generate: --stage-timing records CUDA events inside the layer path, "
                                 "and an event record inside a stream capture is silently dropped. Pass "
                                 "--no-capture as well.\n");
            return 2;
        }
        if (!strata::core::stage_timing_enable()) {
            std::fprintf(stderr, "mntq generate: stage_timing_enable failed\n");
            return 1;
        }
        strata::core::stage_timing_name(0, "gr_read (attn)");
        strata::core::stage_timing_name(1, "attention block");
        strata::core::stage_timing_name(2, "gr_write (attn)");
        strata::core::stage_timing_name(3, "gr_read (ffn)");
        strata::core::stage_timing_name(4, "moe_route");
        strata::core::stage_timing_name(5, "moe_finish");
        strata::core::stage_timing_name(6, "gr_write (ffn)");
        // The GDN block's internals.  It is 36 of the 48 layers, 0.96 ms each, and its entire weight traffic
        // is ~26 MB - so ~0.11 ms at the measured read rate.  ~13 tiny latency-bound launches live in it and
        // a single "attention block" number cannot say which one costs anything.
        strata::core::stage_timing_name(8, "  gdn: quantize x");
        strata::core::stage_timing_name(9, "  gdn: qkv gemv");
        strata::core::stage_timing_name(10, "  gdn: conv+silu");
        strata::core::stage_timing_name(11, "  gdn: l2 norms");
        strata::core::stage_timing_name(12, "  gdn: alpha/beta/gate");
        strata::core::stage_timing_name(13, "  gdn: gdn_step");
        strata::core::stage_timing_name(14, "  gdn: z + out_norm");
        strata::core::stage_timing_name(15, "  gdn: out gemv");
    }
    std::FILE* routing = nullptr;
    if (!o.dump_routing.empty()) {
        if (o.no_pool) {
            std::fprintf(stderr, "mntq generate: --dump-routing needs the expert pool; the routed ids reach "
                                 "the host through the doorbell the pool reads. Drop --no-pool.\n");
            return 2;
        }
        routing = std::fopen(o.dump_routing.c_str(), "wb");
        if (routing == nullptr) {
            std::fprintf(stderr, "mntq generate: cannot write %s\n", o.dump_routing.c_str());
            return 1;
        }
        drive.routing = routing;
    }
    strata::core::PoolFn pool_fn = o.no_pool ? nullptr : &drive_pool;
    // The hit hook rides the same switch as the pool: with no pool there is no `parts` staging to
    // write into, and a hit path with nowhere to write is a wrong token rather than an error.
    strata::core::HitFn hit_fn =
        (o.no_pool || o.expert_cache <= 0) ? nullptr : &strata::core::expert_hit_run;
    void* pool_user = o.no_pool ? nullptr : (void*) &drive;
    // The hybrid split gets a line of its own: "the workers are on the fast cores" is the kind of claim that
    // is only true if the engine says which cores it took, and a worker stranded on an E-core is a straggler
    // the phase counters cannot name.
    if (pool.performance_workers() == pool.workers()) {
        std::fprintf(stderr, "mntq generate: %d expert-pool workers%s%s\n", pool.workers(),
                     pool.host_works() ? " + the host thread" : "",
                     o.no_pool ? " (UNUSED: --no-pool)" : "");
    } else {
        std::fprintf(stderr,
                     "mntq generate: %d expert-pool workers%s%s: %d on performance cores, %d on efficiency cores "
                     "(--pool-workers N takes the performance cores first)\n",
                     pool.workers(), pool.host_works() ? " + the host thread" : "",
                     o.no_pool ? " (UNUSED: --no-pool)" : "", pool.performance_workers(),
                     pool.workers() - pool.performance_workers());
    }

    // **THE MISALIGNMENT WARNING THAT STOOD HERE IS GONE, BECAUSE THE MISALIGNMENT IS FIXED.**
    //
    // It said the tokens were not the model's, and it was true: `session_loop` handed layer `l`'s expert
    // outputs to layer `l+1`, which multiplied them by layer `l+1`'s router weights (LEDGER L100).  The loop
    // now runs a captured PAIR per layer - `pre[l]` ending with the router and the doorbell, then the CPU
    // pool, then `post[l]` which combines those experts with THAT layer's weights - so layer `l`'s experts meet
    // layer `l`'s routing.  The generated ids changed the moment it landed, which is what a correctness fix
    // looks like from the outside.
    //
    // The cost is real and is recorded rather than hidden: the window for the CPU pool is now whatever GPU
    // work follows the ring inside `pre[l]`, which is the shared expert and nothing else - 0.038 ms against
    // 0.514 ms of CPU work per layer.  A per-layer CPU expert pool cannot be hidden behind a strictly serial
    // residual chain; the CPU term is answered by Phase 3's VRAM expert cache, not by this pipeline.

    // ---- the graphs
    strata::core::SessionGraphs gr;
    if (!o.no_capture && !native_pack) {   // plan v0.3 P6: a native pack runs verify windows only
        if (!strata::core::session_capture(wt, g, ss, d_parts, gr, err, /*split=*/o.gpu_stages)) {
            std::fprintf(stderr, "mntq generate: session_capture: %s\n", err.c_str());
            return 1;
        }
    }

    // **`--no-capture` AND THE EXPERTS ARE MUTUALLY EXCLUSIVE, AND SILENTLY SO.**
    //
    // The CPU expert pool is wired into `session_loop` - the host loop around the captured graphs - and
    // `session_token` has no pool hook at all.  So `--no-capture` did not merely change HOW the layers were
    // launched: it ran the whole model with `parts` left at whatever the buffer held, which is ZERO, and the
    // only symptom was `expert blobs 0` in a stats line nobody had to read.  A run that silently omits the
    // routed experts is not a slow measurement of this model, it is a measurement of a different model.
    //
    // Refusing is the fix.  `--no-pool` is the explicit way to say "I want the GPU-only floor".
    if (o.no_capture && !o.no_pool) {
        std::fprintf(stderr,
                     "mntq generate: --no-capture runs `session_token`, which has NO CPU expert pool hook, so "
                     "the routed experts would silently contribute nothing. Pass --no-pool as well if the "
                     "GPU-only floor is what you want.\n");
        return 2;
    }
    // The ladder is written by `session_loop`, and `session_token` does not touch the staging buffer at all - so
    // accepting the flag there would produce a file of uninitialised memory, which reads as a wrong answer rather
    // than as a mistake.  `--no-capture` without `--no-pool` is already refused above, so this catches the pair.
    if (o.no_capture && !o.dump_layers.empty()) {
        std::fprintf(stderr,
                     "mntq generate: --dump-layers is written by `session_loop`; `--no-capture` runs "
                     "`session_token` instead, which never fills the staging buffer. Drop one of the two.\n");
        return 2;
    }
    if (o.no_capture && !o.dump_halves.empty()) {
        std::fprintf(stderr,
                     "mntq generate: --dump-halves is CAPTURED into the layer graphs, so it needs the "
                     "captured path; `--no-capture` never records it. Drop one of the two.\n");
        return 2;
    }

    // KV-shift eligibility (--kv-shift): shifting KV cells to new positions is only sound when every layer is
    // plain RoPE attention over fp16 resident KV - a GDN/SSM layer's recurrent state is a running summary of
    // the exact token stream (a checkpoint restores it, a shift cannot recompute it), PLE bakes per-token
    // n-gram embeddings into the stream, and quantized/streamed K cannot be de-rotated in place.  Everything
    // else keeps the exact checkpoint restore; `on` requests the shift but the gate still refuses, logged.
    std::string kv_shift_why;
    bool kv_shift_ok = false;
    if (o.kv_shift == "off") {
        kv_shift_why = "off by --kv-shift";
    } else if (g.n_gdn_layers() > 0) {
        kv_shift_why = "hybrid architecture: " + std::to_string(g.n_gdn_layers()) + " GDN (recurrent) layers cannot shift";
    } else if (ss.ple.ready()) {
        kv_shift_why = "PLE per-token embeddings present";
    } else if (ss.qsa_states != nullptr && ss.qsa_states[0].kv_q4) {
        kv_shift_why = "K stored Q4 (de-rotation would be lossy)";
    } else if (ss.qsa_states != nullptr && (ss.qsa_states[0].kv_int8 || ss.qsa_states[0].kv_hybrid)) {
        kv_shift_why = "K stored INT8/hybrid (de-rotation would be lossy)";
    } else if (ss.qsa_states != nullptr && ss.qsa_states[0].kv_mode != 0) {
        kv_shift_why = "KV streaming (pages off-device)";
    } else if (g.idx_q_heads > 0) {
        kv_shift_why = "DSA indexer state is block-positioned";
    } else {
        kv_shift_ok = true;
        kv_shift_why = "pure RoPE attention, fp16 resident KV";
    }
    std::fprintf(stderr, "mntq generate: kv-shift: %s (%s)\n", kv_shift_ok ? "eligible" : "disabled", kv_shift_why.c_str());

    mem_mark("the expert cache and the graphs");
    std::fprintf(stderr, "mntq generate: session is up (engine %s)\n", STRATA_VERSION);
    // --ple-io ram: warm the table's pages NOW, after the expert arena took its 10 GiB. Warming at open was
    // measured useless: the arena's own load evicted the pages before the first token.
    if (o.ple_io == "ram" && ss.ple.table && ss.ple.table->is_open()) {
        std::string werr;
        // (what the explicit RAM budget already holds before the table's turn: the experts' arena - or the
        // from-GGUF resident tier - plus the pinned token embedding)
        uint64_t ple_allocated = strata::core::native_embed() ? strata::core::native_embed()->bytes() : 0;
        if (from_gguf) ple_allocated += gguf_src.resident_bytes();
        else if (!o.mmap_experts) ple_allocated += strata::kernels::cpu::expert_layout().total;
        else ple_allocated += src.resident_bytes();
        if (!ss.ple.table->warm(werr, ple_allocated))
            std::fprintf(stderr, "mntq generate: PLE table warm: %s\n", werr.c_str());
    }
    auto run_head = [&](void* stream) -> bool {
        if (!native_head.loaded())
            return strata::core::lm_head(wt, g, ss.block, d_logits, stream, err);
        return strata::core::lm_head_mix(wt, g, ss.block, stream, err) &&
               native_head.run(ss.block.mixed, d_logits, stream, err);
    };
    float* d_emb = nullptr;
    if (cudaMalloc(&d_emb, (size_t) g.n_embd * 4) != cudaSuccess) {
        std::fprintf(stderr, "mntq generate: the embedding buffer failed\n");
        return 1;
    }
    // **`sample_tokens` TAKES DEVICE POINTERS.**  It is a kernel launch; `logits` and `out` are both read and
    // written on the device.  Passing `logits.data()` - the host vector - faults inside the kernel and the
    // error surfaces at the NEXT synchronising call, which here was the next token's `embed_row`, reporting an
    // illegal access on a weight plane.  Nothing in the parameter names said device.
    int* d_next = nullptr;
    if (cudaMalloc(&d_next, sizeof(int)) != cudaSuccess) {
        std::fprintf(stderr, "mntq generate: the sampler output buffer failed\n");
        return 1;
    }

    // **`R` IS BOTH THE INPUT AND THE OUTPUT, SO THE NEW TOKEN'S EMBEDDING HAS TO REPLACE THE OLD RESIDUAL.**
    // At `pos == 0` that is `session_zero`, which is the reference's own initial condition - the embedding
    // broadcast to all `hc` streams.  After that `session_zero` would also wipe the recurrence, so the
    // broadcast is done directly.  Getting this wrong is invisible for exactly one token.
    void* token_stream = o.stream_token ? main_cs : nullptr;
    auto put_input = [&](int64_t tok, int64_t pos) -> bool {
        if (!strata::core::embed_row(wt, g, tok, d_emb, token_stream, err)) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return false;
        }
        if (pos == 0) {
            strata::core::session_zero(ss, g, d_emb, token_stream);
        } else {
            for (int64_t c = 0; c < g.residual_streams(); ++c)
                if (cudaMemcpyAsync(ss.R + (size_t) c * g.n_embd, d_emb, (size_t) g.n_embd * 4,
                                    cudaMemcpyDeviceToDevice, (cudaStream_t) token_stream) != cudaSuccess) {
                    std::fprintf(stderr, "mntq generate: the residual broadcast failed\n");
                    return false;
                }
        }
        return o.stream_token || cudaDeviceSynchronize() == cudaSuccess;
    };

    strata::kernels::SamplerParams sp;
    sp.greedy = o.greedy;
    sp.seed = o.seed;
    sp.top_k = o.top_k;
    sp.top_p = o.top_p;
    sp.temperature = o.temperature;
    // what this run actually samples with (the speculative loop below gets the same parameters); serve samples
    // per request instead
    if (!o.serve) {
        if (sp.greedy || sp.temperature <= 0.0f)
            std::fprintf(stderr, "mntq generate: sampling greedy\n");
        else
            std::fprintf(stderr, "mntq generate: sampling temperature=%g top_k=%d top_p=%g seed=%llu\n",
                         (double) sp.temperature, sp.top_k > 0 && sp.top_k < 64 ? sp.top_k : 64, (double) sp.top_p,
                         (unsigned long long) sp.seed);
    }

    std::FILE* dump = nullptr;
    const int64_t dump_positions = (int64_t) o.tokens.size() - 1 + o.max_new;
    if (!o.dump_logits.empty()) {
        if (dump_positions > INT32_MAX || n_vocab > INT32_MAX) {
            std::fprintf(stderr, "mntq generate: logits dump dimensions exceed int32\n");
            return 2;
        }
        dump = std::fopen(o.dump_logits.c_str(), "wb");
        if (dump == nullptr) {
            std::fprintf(stderr, "mntq generate: cannot write %s\n", o.dump_logits.c_str());
            return 1;
        }
        // **THE COUNT IS `n_prompt - 1 + max_new`, NOT `n_prompt + max_new`.**  The loop writes one row per
        // position from 0, and it stops once `produced` holds `max_new` tokens - and `produced` only starts
        // receiving at position `n_prompt - 1`.  So a 5-token prompt with `--max-new 6` writes 10 rows, and the
        // header used to claim 11.  A header that describes a different file from the one written is the same
        // class of defect as a self-check that verifies the wrong invariant: anything reading the count instead
        // of the size gets a wrong answer that looks authoritative.  `tools/logits_identical.py` caught it by
        // parsing the header and refusing the file.
        const int32_t n_rows = (int32_t) strata::program::logits_selection::row_count(dump_positions, o.logits_stride);
        const int32_t hdr[2] = {(int32_t) n_vocab, n_rows};
        if (std::fwrite(hdr, sizeof hdr, 1, dump) != 1) {
            std::fprintf(stderr, "mntq generate: cannot write logits header\n");
            std::fclose(dump);
            return 1;
        }
    }

    // --dump-logits (issue #658) on a chunked prompt path: the header announces a row for every position from 0,
    // and a chunk computes no head - so each chunk's rows go through the token path's own head from the residual
    // rows the chunk leaves (what the draft layer reads too).  The prompt is read exactly as without the dump, so
    // the file is the same; `dump_positions`/`--logits-stride` pick the rows here as everywhere else.
    auto dump_prompt_rows = [&](const float* R_rows, int64_t T, int64_t p0, std::string& e) -> bool {
        if (dump == nullptr) return true;
        strata::core::BlockBuffers bb = ss.block;
        for (int64_t t = 0; t < T; ++t) {
            if (!strata::program::logits_selection::selected(p0 + t, dump_positions, o.logits_stride)) continue;
            bb.R = const_cast<float*>(R_rows) + (size_t) t * (size_t) (g.residual_streams() * g.n_embd);
            const bool ok = native_head.loaded()
                                ? strata::core::lm_head_mix(wt, g, bb, main_cs, e) &&
                                      native_head.run(bb.mixed, d_logits, main_cs, e)
                                : strata::core::lm_head(wt, g, bb, d_logits, main_cs, e);
            if (!ok) return false;
            if (cudaMemcpyAsync(logits.data(), d_logits, (size_t) n_vocab * 4, cudaMemcpyDeviceToHost,
                                (cudaStream_t) main_cs) != cudaSuccess ||
                cudaStreamSynchronize((cudaStream_t) main_cs) != cudaSuccess) {
                e = "reading a prompt row's logits back failed";
                return false;
            }
            if (std::fwrite(logits.data(), sizeof(float), (size_t) n_vocab, dump) != (size_t) n_vocab) {
                e = "cannot write logits at position " + std::to_string(p0 + t);
                return false;
            }
        }
        return true;
    };

    // ---- THE C1 ORACLE: ONE RESIDUAL SNAPSHOT PER LAYER PER POSITION, so the engine can be bisected against
    // `llama-debug`'s `l_last-<il>` node instead of against a single end-to-end perplexity.  The buffer is
    // PINNED because `session_loop` enqueues a device-to-host copy into it after every layer and the transfer
    // would otherwise be staged through a pageable bounce buffer on the critical path.
    std::FILE* layer_dump = nullptr;
    float* layer_stage = nullptr;
    const size_t layer_floats = (size_t) (g.n_layers + 1) * (size_t) g.hc * (size_t) g.n_embd;
    if (!o.dump_layers.empty()) {
        layer_dump = std::fopen(o.dump_layers.c_str(), "wb");
        if (layer_dump == nullptr) {
            std::fprintf(stderr, "mntq generate: cannot write %s\n", o.dump_layers.c_str());
            return 1;
        }
        if (cudaHostAlloc((void**) &layer_stage, layer_floats * sizeof(float), cudaHostAllocDefault) !=
            cudaSuccess) {
            std::fprintf(stderr, "mntq generate: cannot pin the layer-dump staging buffer\n");
            return 1;
        }
    }

    // ---- prefill is the DECODE PATH ONE TOKEN AT A TIME, which `phase-2-correct-engine.md:12-13` says is
    // fine here: "process the prompt through the decode-style graphs in small batches; a 19K-token prompt will
    // take minutes".  A real batched prefill is P2.S6's other half and is not this.
    //
    // **THE LOOP IS `feed -> 48 layers -> head -> sample -> feed`, AND THE FIRST GENERATED TOKEN COMES FROM THE
    // LAST *PROMPT* POSITION.**  The first version sampled only on the decode positions, so `produced` was
    // still empty when the first generated position asked for `produced.back()` - an out-of-bounds read on an
    // empty vector.  Teacher forcing below is what makes the distinction unnecessary to special-case: for every
    // position before the last prompt one, the next input is the PROMPT's next token, and after that it is the
    // sampled one.
    std::vector<int64_t> produced;
    double total_ms = 0;
    double prefill_ms = 0;   // positions 0 .. n_prompt-2: prompt tokens that only condition
    const Clock::time_point t_start = Clock::now();
    double ttft_ms = 0;
    const int64_t n_prompt = (int64_t) o.tokens.size();
    int64_t tok = o.tokens.empty() ? 0 : o.tokens[0];   // (a serving engine's first request brings the prompt)

    // ---- THE PURE-GPU MEASUREMENT.  `session_replay` launches all 48 `pre` graphs back to back on one stream
    // with NO host work between them - no doorbell poll, no pool, no parts copy - so what it times is the GPU
    // executing the layer sequence and nothing else.  It had been declared, defined and never called since the
    // day it was written.
    //
    // **THIS IS THE MEASUREMENT THAT SAYS WHETHER THE ENGINE IS HOST-BOUND OR GPU-BOUND**, and the stage table
    // cannot answer it: those events measure the interval between two marks on a stream, which includes every
    // gap where the GPU sat idle waiting for the host to enqueue the next kernel.  In `--no-capture` those gaps
    // are the host's launch latency and they are proportional to the KERNEL COUNT rather than to any work, so
    // the no-capture stage shares are shares of kernel count - which is why the attention block, with the most
    // kernels, looks like 55% of the token there.
    // ---- R0.9: THE PER-STAGE TABLE ON THE CAPTURED GRAPH.
    if (o.gpu_stages) {
        strata::core::doorbell_reset(db);
        double mix = 0, ffn = 0, post = 0;
        if (!strata::core::session_replay_stages(g, 0, 0, ss, gr, main_cs, mix, ffn, post, err)) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
        const int reps = 20;
        double t_mix = 0, t_ffn = 0, t_post = 0;
        for (int r = 0; r < reps; ++r) {
            if (!strata::core::session_replay_stages(g, 0, 0, ss, gr, main_cs, mix, ffn, post, err)) {
                std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
                return 1;
            }
            t_mix += mix;
            t_ffn += ffn;
            t_post += post;
        }
        const double tot = t_mix + t_ffn + t_post;
        std::printf("\nper-stage GPU time on the CAPTURED graph, one token over %lld layers\n",
                    (long long) g.n_layers);
        std::printf("  %-22s %9.3f ms/token  %8.3f ms/layer  %6.1f%%\n", "mixer (gr_read+attn+gr_write)",
                    t_mix / reps, t_mix / reps / (double) g.n_layers, 100.0 * t_mix / tot);
        std::printf("  %-22s %9.3f ms/token  %8.3f ms/layer  %6.1f%%\n", "ffn front + router",
                    t_ffn / reps, t_ffn / reps / (double) g.n_layers, 100.0 * t_ffn / tot);
        std::printf("  %-22s %9.3f ms/token  %8.3f ms/layer  %6.1f%%\n", "post (moe_finish+gr_write)",
                    t_post / reps, t_post / reps / (double) g.n_layers, 100.0 * t_post / tot);
        std::printf("  %-22s %9.3f ms/token\n", "sum of the three", tot / reps);

        // ---- AND THE MIXER BY LAYER KIND, because 36 of the 48 are GDN and 12 are QSA and a total cannot
        // separate them.  Round 309's uncaptured table put GDN at 10.88 ms for 36 layers against QSA's 4.56 for
        // 12, which would make the recurrence the largest single R3 target - and that table had `moe_finish`
        // wrong by 4x, so the ratio is re-derived here from the captured graph rather than inherited.
        {
            // **ACCUMULATED OVER `reps`, NOT MEASURED ONCE AND THEN DIVIDED.**  The first version called the
            // per-layer replay a single time and printed `gdn / reps`, which reported GDN at 0.480 ms/token
            // against a mixer total of 14.039 - a factor of exactly `reps`, and the tell was that
            // 0.480 + 0.220 = 0.700 = 14.039 / 20.
            std::vector<double> acc((size_t) g.n_layers, 0.0), per;
            double f2 = 0, p2 = 0;
            for (int r = 0; r < reps; ++r) {
                if (!strata::core::session_replay_stages_per_layer(g, 0, 0, ss, gr, main_cs, per, f2, p2, err)) {
                    std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
                    return 1;
                }
                for (int64_t l = 0; l < g.n_layers; ++l) acc[(size_t) l] += per[(size_t) l];
            }
            double gdn = 0, qsa = 0, worst = 0;
            int64_t ng = 0, nq = 0, worst_l = 0;
            for (int64_t l = 0; l < g.n_layers; ++l) {
                const double v = acc[(size_t) l] / reps;
                if (strata::core::is_qsa_layer(g, l)) { qsa += v; ++nq; }
                else { gdn += v; ++ng; }
                if (v > worst) { worst = v; worst_l = l; }
            }
            std::printf("\n  the mixer by layer kind, averaged over %d runs\n", reps);
            std::printf("  %-22s %9.3f ms/token  %8.3f ms/layer  (%lld layers)\n", "GDN layers",
                        gdn, ng ? gdn / (double) ng : 0.0, (long long) ng);
            std::printf("  %-22s %9.3f ms/token  %8.3f ms/layer  (%lld layers)\n", "QSA layers",
                        qsa, nq ? qsa / (double) nq : 0.0, (long long) nq);
            std::printf("  %-22s layer %lld at %.3f ms\n", "worst mixer layer", (long long) worst_l, worst);
            std::printf("  %-22s %9.3f ms/token (must equal the mixer above)\n", "GDN + QSA", gdn + qsa);
        }

        // ================================ R0.11: THE FIVE STAGES SEPARATELY ================================
        //
        // Prefixes 1..5 are replayed per layer with the residual restored between them, and consecutive
        // differences are the per-stage times.  **THE CHECK IS THAT THE FIVE SUM TO THE THREE-GRAPH TOTAL** -
        // the same independent-restatement test that caught round 320's divide-by-reps bug, and it is the only
        // reason to believe a table built out of differences.
        {
            std::vector<double> acc5(5, 0.0), per, s5;
            for (int r = 0; r < reps; ++r) {
                if (!strata::core::session_replay_stage_prefixes(g, 0, 0, ss, gr, main_cs, s5, per, err)) {
                    std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
                    return 1;
                }
                for (int k = 0; k < 5; ++k) acc5[(size_t) k] += s5[(size_t) k];
            }
            static const char* sn[5] = {"0 gr_read (attn)", "1 attention", "2 gr_write (attn)",
                                        "3 gr_read (ffn)", "4 moe_route (router)"};
            const char* kind[5] = {"GR", "ATTN", "GR", "GR", "ROUTER"};
            double tot5 = 0, gr_ms = 0;
            std::printf("\n  the five stages separately, by differencing prefixes\n");
            std::printf("  %-24s %-8s %10s %10s %8s\n", "stage", "kind", "ms/token", "ms/layer", "share");
            for (int k = 0; k < 5; ++k) {
                const double v = acc5[(size_t) k] / reps;
                tot5 += v;
                if (k != 1 && k != 4) gr_ms += v;
                std::printf("  %-24s %-8s %10.3f %10.4f %7.1f%%\n", sn[k], kind[k], v,
                            v / (double) g.n_layers, 0.0);
            }
            for (int k = 0; k < 5; ++k) {
                const double v = acc5[(size_t) k] / reps;
                (void) v;
            }
            std::printf("  %-24s %-8s %10.3f\n", "sum of the five", "", tot5);
            std::printf("  %-24s %-8s %10.3f   <- R3.3's target is <= 3 ms for all four passes\n",
                        "GR passes (0,2,3)", "GR", gr_ms);
            std::printf("\n  the three-graph total above was %.3f ms/token; the five must account for it.\n",
                        tot / reps);

            // ================================ R3.5c: THE SAME TABLE, A DIFFERENT WAY ================================
            //
            // The differencing table above mixes five graphs per layer, so stage 4's interval carries the launch
            // of the FULL five-stage graph while stage 3's carries a four-stage one.  This sweep launches ONE
            // graph type per layer and nothing else, so that bias cannot exist.  **If the two disagree, the
            // difference IS the bias and this one is right** - and stage 4 is the router, so it is exactly the
            // number that must not be wrong.
            {
                double sweep[6] = {0, 0, 0, 0, 0, 0};
                for (int k = 1; k <= 5; ++k) {
                    double acc = 0, one = 0;
                    for (int r = 0; r < reps; ++r) {
                        if (!strata::core::session_replay_stage_sweep(g, 0, 0, ss, gr, main_cs, k, one, err)) {
                            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
                            return 1;
                        }
                        acc += one;
                    }
                    sweep[k] = acc / reps;
                }
                std::printf("\n  the same five stages, by SWEEPING each prefix back to back (no graph switching)\n");
                std::printf("  %-24s %10s %10s %12s\n", "stage", "prefix sweep", "difference", "bias");
                static const char* sn2[5] = {"0 gr_read (attn)", "1 attention", "2 gr_write (attn)",
                                             "3 gr_read (ffn)", "4 moe_route (router)"};
                for (int k = 0; k < 5; ++k) {
                    const double sw = sweep[k + 1] - sweep[k];
                    const double df = acc5[(size_t) k] / reps;
                    std::printf("  %-24s %10.3f %10.3f %11.1f%%\n", sn2[k], sw, df,
                                sw != 0.0 ? 100.0 * (df / sw - 1.0) : 0.0);
                }
                std::printf("  %-24s %10.3f   (full pre, 48 layers)\n", "prefix 5 total", sweep[5]);
            }
        }
        std::printf("\n  compare `--gpu-only-full`, which replays the same work as TWO graphs per layer.  The\n");
        std::printf("  three sum slightly above it because each launch carries the driver's gap.\n");
        strata::core::session_graphs_free(gr);
        strata::core::doorbell_free(db);
        cudaFree(d_next);
        return 0;
    }

    if (o.graph_only) {
        strata::core::doorbell_reset(db);
        // one warm pass so the first launch does not pay for page mapping
        if (!strata::core::session_replay(g, 0, 0, ss, gr, main_cs, err)) {
            std::fprintf(stderr, "mntq generate: session_replay warm: %s\n", err.c_str());
            return 1;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "mntq generate: session_replay warm faulted\n");
            return 1;
        }
        const int reps = 20;
        const Clock::time_point t0 = Clock::now();
        for (int r = 0; r < reps; ++r) {
            if (!strata::core::session_replay(g, 0, 0, ss, gr, main_cs, err)) {
                std::fprintf(stderr, "mntq generate: session_replay: %s\n", err.c_str());
                return 1;
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "mntq generate: session_replay faulted: %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / (double) reps;
        std::printf("pre graphs only   %8.2f ms per token over %lld layers  ->  %.2f tok/s of GPU work\n", ms,
                    (long long) g.n_layers, ms > 0 ? 1000.0 / ms : 0.0);
        std::printf("                  %8.3f ms per layer\n", ms / (double) g.n_layers);
        return 0;
    }

    // ---- R0.3: THE TRUE PER-TOKEN GPU FLOOR.
    //
    // `--graph-only` above launches ONLY `gr.execs[l]`, the `pre` graphs.  It omits the 48 `post` graphs - the
    // shared expert, the combine and the second `gr_write` - and the LM head.  Everything this project published
    // as "39.8 ms pure GPU" came from that loop while being described as the whole GPU, which also made the
    // "host's share = 49.4 - 39.8 = 9.6 ms" figure wrong by however much the missing work costs.  See
    // Memory/ERRORS.md A4/A5.
    //
    // This flag is what "pure GPU" has to mean, and it replaces that number everywhere.  No pool runs, so
    // `parts` keeps whatever the buffer holds and the timing is GPU work alone.
    if (o.gpu_only_full) {
        strata::core::doorbell_reset(db);
        const int reps = 20;
        double ms_layers = 0, ms_head = 0;
        for (int r = -1; r < reps; ++r) {          // r == -1 is the warm pass, not counted
            const Clock::time_point t0 = Clock::now();
            if (!strata::core::session_replay_full(g, 0, 0, ss, gr, main_cs, err)) {
                std::fprintf(stderr, "mntq generate: session_replay_full: %s\n", err.c_str());
                return 1;
            }
            // The sync is INSIDE the interval on purpose: it is the wait for the GPU, so t1 - t0 is GPU time.
            if (cudaStreamSynchronize((cudaStream_t) main_cs) != cudaSuccess) {
                std::fprintf(stderr, "mntq generate: gpu-only-full layers faulted: %s\n",
                             cudaGetErrorString(cudaGetLastError()));
                return 1;
            }
            const Clock::time_point t1 = Clock::now();
            if (!run_head(main_cs)) {
                std::fprintf(stderr, "mntq generate: gpu-only-full lm_head: %s\n", err.c_str());
                return 1;
            }
            if (cudaStreamSynchronize((cudaStream_t) main_cs) != cudaSuccess) {
                std::fprintf(stderr, "mntq generate: gpu-only-full head faulted: %s\n",
                             cudaGetErrorString(cudaGetLastError()));
                return 1;
            }
            const Clock::time_point t2 = Clock::now();
            if (r < 0) continue;
            ms_layers += std::chrono::duration<double, std::milli>(t1 - t0).count();
            ms_head += std::chrono::duration<double, std::milli>(t2 - t1).count();
        }
        ms_layers /= (double) reps;
        ms_head /= (double) reps;
        const double ms = ms_layers + ms_head;
        std::printf("GPU floor pre+post+head %7.2f ms per token  ->  %.2f tok/s of GPU work\n", ms,
                    ms > 0 ? 1000.0 / ms : 0.0);
        std::printf("                  %8.3f ms layers (%lld x pre+post)\n", ms_layers, (long long) g.n_layers);
        std::printf("                  %8.3f ms per layer\n", ms_layers / (double) g.n_layers);
        std::printf("                  %8.3f ms LM head\n", ms_head);
        return 0;
    }

    // ---- **THE TOKEN PATH ALLOCATES NOTHING (P2.T10, review finding H3).**
    //
    // `session_loop` used to allocate its pinned staging buffer, its probe event and its host pin ON EVERY
    // TOKEN, and `cudaFreeHost` at the end of each call implicitly synchronises the device - so every token
    // finished with a device-wide sync nobody asked for.  The scratch is created once here and reused; it also
    // owns the host pin for the whole session rather than taking and releasing it per token.
    strata::core::SessionLoopScratch loop_scratch;
    struct ScratchFree {
        strata::core::SessionLoopScratch* p;
        ~ScratchFree() { if (p != nullptr) p->free(); }
    } scratch_free{&loop_scratch};
    // Initialised unconditionally, including under --no-pool: the loop validates the scratch it is handed, so
    // passing a default-constructed one is an error rather than a fallback.  (It was, and the guard caught it -
    // which is the point of the guard.)  One allocation at setup either way.
    if (!loop_scratch.init((size_t) K * g.n_embd * 4, err)) {
        std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
        return 1;
    }
    // Plan v0.3 P3: the whole token as ONE graph whenever nothing needs a host step between the ring and post[l]
    // (the VRAM expert tier and the per-layer dumps do).  `--no-token-graph` keeps two graphs per layer.
    strata::core::TokenGraph tgraph;
    struct TokenGraphFree {
        strata::core::TokenGraph* p;
        ~TokenGraphFree() { strata::core::token_graph_free(*p); }
    } tgraph_free{&tgraph};
    // Plan v0.3 P4: with a PROFILE-filled cache the residency is static, so the hit decision moves onto the
    // device and the token graph keeps it.  (A cache filled on demand still needs the per-layer host path.)
    std::vector<int32_t> host_res;
    int32_t* d_res = nullptr;
    int32_t* d_hit_count = nullptr;
    strata::core::TokenHits thits;
    const bool graph_hits = hit_fn != nullptr && !profile.empty() && !o.no_pool;
    if (graph_hits && !o.no_capture && !o.no_token_graph && layer_dump == nullptr && half_dump == nullptr) {
        host_res.assign((size_t) (g.n_layers * g.n_expert), strata::core::kNotResident);
        int64_t resident = 0;
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e) {
                const int st = multi_gpu ? stage_of(l) : 0;
                const int32_t slot = st > 0 ? stages[(size_t) st - 1]->cache.slot_of(l, e) : xcache.slot_of(l, e);
                host_res[(size_t) (l * g.n_expert + e)] = slot;
                if (slot != strata::core::kNotResident) ++resident;
            }
        if (cudaMalloc((void**) &d_res, host_res.size() * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc((void**) &d_hit_count, sizeof(int32_t)) != cudaSuccess ||
            cudaMemcpy(d_res, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            std::fprintf(stderr, "mntq generate: the device residency table could not be staged\n");
            return 1;
        }
        thits.d_res = d_res;
        thits.n_expert = g.n_expert;
        for (auto& st : stages) {   // layer split across GPUs: the same table on every device
            const strata::core::OnDevice on(st->dev);
            if (cudaMalloc((void**) &st->d_res, host_res.size() * sizeof(int32_t)) != cudaSuccess ||
                cudaMemcpy(st->d_res, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice) !=
                    cudaSuccess) {
                std::fprintf(stderr, "mntq generate: layer split: CUDA%d residency table failed\n", st->dev);
                return 1;
            }
        }
        thits.cache_base = drive.d.cache_base;
        thits.blob = drive.d.cache_blob;
        thits.d_slot = drive.d.d_slot;
        thits.d_dst = drive.d.d_dst;
        thits.d_count = d_hit_count;
        thits.x_q8 = drive.d.x_q8_0_hit;
        thits.x_scale = drive.d.x_q8_0_hit_scale;
        thits.scratch = drive.d.hit_scratch;
        thits.hit_out = drive.d.hit_out;
        drive.d.host_res = host_res.data();
        if (from_gguf) gguf_src.set_gpu_residency(host_res.data());   // (its stagers skip what the GPU computes)
        std::fprintf(stderr, "mntq generate: token graph hit path: %lld resident experts, decided on the device\n",
                     (long long) resident);
    }
    if (!o.no_capture && !o.no_token_graph && layer_dump == nullptr && half_dump == nullptr &&
        (hit_fn == nullptr || thits.on()) && !native_pack) {
        if (!strata::core::session_capture_token(wt, g, ss, d_parts, loop_scratch.y_miss, loop_scratch.parts_bytes,
                                                 tgraph, err, thits.on() ? &thits : nullptr)) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "mntq generate: token graph captured (48 layers, one launch per token)\n");
    }

    // ================================ WHERE THE HOST TERM GOES, PER TOKEN ================================
    //
    // **`--gpu-only-full` MEASURES THE 48 LAYER GRAPHS AND THE LM HEAD AND NOTHING ELSE.**  It never enters
    // this loop, so it does not run `ple_stage_token`, `embed_row`, the whole-vocabulary logits readback, the
    // NaN scan or the sampler - and `--no-pool --stats` against that floor was being read as "the per-layer
    // round trip costs 12.4 ms" when an unknown part of it is per TOKEN, not per layer.  That is the same error
    // the review catalogued as A4/A5, one level down: a difference between two measurements attributed to a
    // mechanism that neither of them isolates.
    //
    // Six accumulators, because the six have different fixes.  Reported in `--stats` as ms/token.  **The
    // boundary after the layer loop is the one that matters**: without it the head's interval swallows all 48
    // layers and the report reads as "head = 50 ms", which is not a thing that can happen to 1.4 ms of GPU
    // work.  That is not hypothetical - it is what the first version of this printed.
    double ms_ple = 0, ms_embed = 0, ms_layers = 0, ms_head = 0, ms_readback = 0, ms_sample = 0;
    int64_t phase_tokens = 0;

    // ================================ plan v0.3 P8: THE PERSISTENT ENGINE (--serve) ================================
    //
    // The weights, the expert arena and the VRAM tier load once; then requests arrive on stdin, one per line,
    //
    //     GEN <max_new> <id,id,...>
    //
    // and each generated token is written to stdout as `T <id>` as soon as its verify window is done, followed by
    //
    //     DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel> <drafts accepted>
    //          <drafts offered> <prompt tokens reused>
    //
    // Before that, `RESUME <n>` (n prompt tokens are not read again), `PP <position> <prompt_tokens> <ms> <tok/s>`
    // after every prompt chunk, and `REUSED <n>` once the prompt is read.  (`ERR <message>` instead when a request
    // cannot run; `STOP` ends the running request at its next step; `QUIT` ends the process.)  A request continues
    // from the live session or the longest conversation checkpoint its prompt starts with (see ConvCheckpoint),
    // otherwise from an empty sequence (`session_zero`); the rest of the prompt goes through the batched prompt path
    // and its last token through the first verify window - the path all three model files share.  Decoding is greedy.
    // The expert-cache slots (from the end of the cache) that hold the prompt path's buffers for a chunk, and the
    // bytes from the first of them to the end.
    // the share of expert bytes the arena could pin (sizes the prompt path's streamed ring and its lend cap)
    if (srcp != nullptr && o.prefill_chunk > 0) {
        uint64_t pinned = 0, total = 0;
        const auto& lay = strata::kernels::cpu::expert_layout();
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e) {
                const uint64_t b = lay.blob_bytes(l);
                total += b;
                if (srcp->pinned(l, e)) pinned += b;
            }
        strata::prefill::Prefill::set_pinned_share(total ? (double) pinned / (double) total : 1.0);
    }
    auto lend_slots = [&](int64_t c) -> int64_t {
        const uint64_t need = strata::prefill::Prefill::bytes_needed(g, ss, c);
        const int64_t blob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
        int64_t k = (int64_t) ((need + (uint64_t) blob - 1) / (uint64_t) blob);
        if (xcache.slot_offsets() != nullptr) {   // sized slots: take slots from the end until they hold `need`
            k = 0;
            while (k < xcache.slots() &&
                   (uint64_t) (xcache.bytes() - (int64_t) xcache.slot_offsets()[xcache.slots() - k]) < need) ++k;
        }
        return k;
    };
    auto lend_bytes = [&](int32_t first) -> uint64_t {
        return xcache.slot_offsets() ? (uint64_t) (xcache.bytes() - (int64_t) xcache.slot_offsets()[first])
                                     : (uint64_t) (xcache.slots() - first) *
                                           (uint64_t) strata::kernels::cpu::expert_layout().max_blob;
    };
    auto request_chunk = [](int64_t tokens, int64_t max_chunk) -> int64_t {
        if (tokens <= 0 || max_chunk <= 0) return 0;
        const int64_t rounded = tokens > std::numeric_limits<int64_t>::max() - 255
                                    ? tokens
                                    : ((tokens + 255) / 256) * 256;
        return std::min(max_chunk, rounded);
    };
    // The prompt path's chunk and the slots it borrows for its buffers: the requested chunk halved until it fits,
    // or with --prefill auto the largest of kAutoChunks whose buffers take at most kAutoLendPct % of the slots (a
    // lent slot's expert is streamed during the prompt and refilled after it; measured on a 12 GB card, 32K Q2_0
    // prompt: 4096 791 tok/s, 6144 878, 8192 973 with 69% of the slots lent).  A request lends only what its own
    // prompt needs (Prefill::relayout), so a big chunk costs short prompts nothing.  0 = none fits.
    auto plan_lend = [&](int64_t& chunk) -> int64_t {
        static constexpr int64_t kAutoChunks[] = {8192, 4096, 3072, 2048, 1024, 512, 256};   // no 6144: slower than both neighbours here
        // at 8192-token chunks nearly every expert streams anyway, so a lent slot costs little: 92% default
        // (Q2_0 8192 + a 384-slot ring: 1283 tok/s at 90% lent). The old 85% tier rejected the 8192 chunk on
        // this 8 GB card (needs 90.8% of a 5077-slot cache) and auto fell back to a slower 6144; at 92% auto
        // picks 8192 and measured +11% prefill there, refill included, decode unchanged.
        // STRATA_PREFILL_LEND_PCT overrides (tuning).
        const int64_t kAutoLendPct = [] {
            const char* v = std::getenv("STRATA_PREFILL_LEND_PCT");
            return v ? (int64_t) std::atoi(v) : (int64_t) 92;
        }();
        auto slots_for = lend_slots;
        if (o.prefill_auto) {
            for (const int64_t c : kAutoChunks) {
                if (small_card_8g && c > 2048) continue;   // (<= 8.5 GiB: the arena at 4096+ costs more slots than the chunk earns)
                const int64_t k = slots_for(c);
                if (k + 128 <= xcache.slots() && k * 100 <= kAutoLendPct * xcache.slots()) {
                    chunk = c;
                    // Tier-1 port (upstream Strata 39920c2, PR8): auto picked 4096, which splits a
                    // ~4.1k prompt into two chunks (experts streamed twice). With STRATA_RTX30_Q4=1
                    // on sm_86 and no user-named ring, retry ONE 4608 chunk at ring=256 under the
                    // same slot criteria; keep it (and the ring env) only if it fits.
                    const char* ring_env = std::getenv("STRATA_PREFILL_RING");
                    if (c == 4096 && strata::core::rtx30_q4_fast() &&
                        strata::core::rtx30_q4_env_sub("STRATA_RTX30_Q4_LM", true) &&
                        !strata::qwen_defaults_026() && !(ring_env != nullptr && ring_env[0] != '\0')) {
                        set_env("STRATA_PREFILL_RING", "256");
                        const int64_t k4608 = slots_for(4608);
                        if (k4608 > 0 && k4608 + 128 <= xcache.slots() &&
                            k4608 * 100 <= kAutoLendPct * xcache.slots()) {
                            chunk = 4608;
                            std::fprintf(stderr, "mntq serve: rtx30_q4 prefill: auto chunk 4096 -> 4608 tokens "
                                                 "in one chunk with the streamed ring at 256\n");
                            return k4608;
                        }
#if defined(_WIN32)
                        _putenv_s("STRATA_PREFILL_RING", "");
#else
                        unsetenv("STRATA_PREFILL_RING");
#endif
                    }
                    return k;
                }
            }
            return 0;
        }
        for (int64_t c = chunk; c >= 256; c /= 2) {
            const int64_t k = slots_for(c);
            if (k + 128 <= xcache.slots()) { chunk = c; return k; }
        }
        return 0;
    };
    if (o.serve && !native_serve) {
        if (o.spec < 2 || o.mtp.empty() || o.prefill_chunk <= 0 ||
            (graph_hits && (thits.d_res == nullptr || host_res.empty()))) {
            std::fprintf(stderr, "mntq serve: needs --spec T, --mtp DIR and --prefill CHUNK (and a fillable "
                                 "--expert-cache; the graphed hit path additionally needs --expert-profile P)\n");
            return 2;
        }
        strata::prefill::Prefill sp;
        void* borrow = nullptr;
        uint64_t borrow_bytes = 0;
        int32_t lend_first = -1;          // the first slot the prompt path may borrow (its largest chunk)
        int32_t lend_first_now = -1;      // where its buffers are laid out now
        // a cache too small to lend the prompt path its buffers would make it allocate them on top - on a card the
        // cache already filled to its reserve, that is the over-subscription the auto sizing avoids - so the
        // prompt chunk is halved until its buffers fit in the lendable slots (a smaller chunk only reads slower)
        if (!o.no_prefill_borrow && d_res != nullptr) {
            int64_t chunk = o.prefill_chunk;
            if (const int64_t k = plan_lend(chunk); k > 0) {
                if (o.prefill_auto)
                    std::fprintf(stderr, "mntq serve: prompt chunk auto: %lld tokens\n", (long long) chunk);
                else if (chunk != o.prefill_chunk)
                    std::fprintf(stderr, "mntq serve: prompt chunk %lld -> %lld tokens so its buffers fit in the "
                                         "expert cache\n", (long long) o.prefill_chunk, (long long) chunk);
                o.prefill_chunk = chunk;
                lend_first = (int32_t) (xcache.slots() - k);
                lend_first_now = lend_first;
                borrow = xcache.device_slot(lend_first);
                borrow_bytes = xcache.slot_offsets()
                                   ? (uint64_t) (xcache.bytes() - (int64_t) xcache.slot_offsets()[lend_first])
                                   : (uint64_t) k * (uint64_t) strata::kernels::cpu::expert_layout().max_blob;
            } else if (o.prefill_auto) {
                o.prefill_chunk = 1024;   // nothing lendable: small buffers of its own
            }
        } else if (o.prefill_auto && d_res == nullptr) {
            o.prefill_chunk = 1024;       // #85: no expert cache at all (a full 8 GB card): small buffers of its own
        }
        if (borrow != nullptr)
            std::fprintf(stderr, "mntq serve: the prompt path borrows %lld cache slots (%.2f GiB)\n",
                         (long long) (xcache.slots() - lend_first), (double) borrow_bytes / 1073741824.0);
        else
            std::fprintf(stderr, "mntq serve: the prompt path allocates its own buffers (too few cache slots to borrow)\n");
        // layer split across GPUs: a prompt path per stage, each handing its chunk's rows to the next
        for (size_t i = 0; i < stages.size(); ++i) {
            GpuStage& st = *stages[i];
            st.sp.set_stage(st.lb, i + 1 < stages.size() ? st.le : -1, i + 1 < stages.size() ? &stages[i + 1]->sp : nullptr);
            const strata::core::OnDevice on(st.dev);
            if (!st.sp.init(st.wt, g, st.ss, srcp, &st.cache, host_res.data(), o.prefill_chunk, (void*) st.stream, err)) {
                std::fprintf(stderr, "mntq serve: layer split, CUDA%d prompt path: %s\n", st.dev, err.c_str());
                return 1;
            }
        }
        if (multi_gpu) sp.set_stage(0, split_at[0], &stages[0]->sp);
        if (!sp.init(wt, g, ss, srcp, &xcache, host_res.data(), o.prefill_chunk, main_cs, err, borrow, borrow_bytes)) {
            std::fprintf(stderr, "mntq serve: %s\n", err.c_str());
            if (err.find("fit") != std::string::npos)   // #85: say what frees VRAM
                std::fprintf(stderr, "mntq serve: the GPU has too little free VRAM for the prompt path: turn images "
                                     "off (setup: --vision no), close other programs using the GPU, use a shorter "
                                     "context, or read prompts in smaller chunks (--prefill 512)\n");
            return 1;
        }
        mem_mark("the head and the prompt path");
        // the penalty-history buffer: one row per verify-window row (`penalty_rows`), each the last
        // `penalty_last_n` tokens that row's pick follows, -1 padded in front.  Allocated once at the cap for
        // the widest window; a request without penalties gets a null buffer and takes the byte-for-byte
        // neutral path (no upload, no buffer handed to the sampler).
        constexpr int kPenaltyWindowCap = 4096;
        constexpr size_t kHistSlots = (size_t) kPenaltyWindowCap * (size_t) strata::kernels::kVerifyMaxT;
        int32_t* d_hist = nullptr;
        std::vector<int32_t> hist_stage(kHistSlots, -1);
        const int hist_dev = last_st ? last_st->dev : -1;   // with the head: the last stage's device
        // (allocated lazily at the first penalty-bearing request below: most serves never allocate it)
        strata::core::Verifier ver;
        strata::core::VerifyHits vh;
        vh.d_res = thits.d_res;
        vh.cache_base = thits.cache_base;
        vh.blob = thits.blob;
        vh.slot_off = xcache.slot_offsets();   // E-6: the device plan's pointers
        vh.n_slots = xcache.slots();
        // Layer split: `ver` runs layers [0, K1) and hands its residual to the next stage's verifier, and so on; the
        // last runs the head.  The hand-offs are mapped pinned memory, portable: a stage on another GPU reads it.
        // (--split-device 0: the second stage on this GPU, sharing its weights, session and cache - the A/B.)
        strata::core::Verifier ver_same;
        SplitDrive split_drive;
        auto stage_ver = [&](int st) -> strata::core::Verifier& {
            return st == 0 ? ver : split_same ? ver_same : stages[(size_t) st - 1]->ver;
        };
        auto pcie_num_of = [](double f) { return std::max(0, std::min(256, (int) (f * 256.0 + 0.5))); };
        const int n_stages = split_devs.empty() ? 1 : (int) split_at.size() + 1;
        if (n_stages > 1) {
            const size_t hb = (size_t) strata::kernels::kVerifyMaxT *
                              (size_t) strata::core::Verifier::handoff_floats(g) * sizeof(float);
            std::vector<float*> hand((size_t) n_stages - 1, nullptr);
            for (float*& h : hand) {
                float* hh = nullptr;
                if (cudaHostAlloc((void**) &hh, hb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                    cudaHostGetDevicePointer((void**) &h, hh, 0) != cudaSuccess) {
                    std::fprintf(stderr, "mntq serve: the layer-split hand-off allocation failed\n");
                    return 1;
                }
                std::memset(hh, 0, hb);
            }
            split_drive.base = &drive;
            split_drive.n = n_stages;
            for (int st = 0; st < n_stages; ++st) {
                stage_ver(st).set_stage(st == 0 ? 0 : split_at[(size_t) st - 1], st + 1 < n_stages ? split_at[(size_t) st] : -1,
                                        st == 0 ? nullptr : hand[(size_t) st - 1], st + 1 < n_stages ? hand[(size_t) st] : nullptr);
                split_drive.end[st] = st + 1 < n_stages ? split_at[(size_t) st] : g.n_layers;
                split_drive.cache_base[st] = drive.d.cache_base;
                split_drive.cache_slot_off[st] = drive.d.cache_slot_off;
                split_drive.pcie_num[st] = pcie_num_of(o.pcie_frac);
            }
            for (int st = 1; st < n_stages; ++st) {
                bool ok_s = false;
                if (split_same) {
                    ok_s = ver_same.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, ver_max_t, err);
                } else {
                    GpuStage& gs = *stages[(size_t) st - 1];
                    const strata::core::OnDevice on(gs.dev);
                    strata::core::VerifyHits vs;
                    vs.d_res = gs.d_res;
                    vs.cache_base = gs.cache.device_slot(0);
                    vs.blob = thits.blob;
                    vs.slot_off = gs.cache.slot_offsets();
                    vs.n_slots = gs.cache.slots();
                    ok_s = gs.ver.init(gs.wt, g, gs.ss, vs, gs.head.loaded() ? &gs.head : nullptr, ver_max_t, err);
                    split_drive.cache_base[st] = gs.cache.device_slot(0);
                    split_drive.cache_slot_off[st] = gs.cache.slot_offsets();
                    split_drive.pcie_num[st] = pcie_num_of(gs.pcie_frac);
                }
                if (!ok_s) {
                    std::fprintf(stderr, "mntq serve: layer split, stage %d: %s\n", st + 1, err.c_str());
                    return 1;
                }
            }
            for (int st = 0; st + 1 < n_stages; ++st) stage_ver(st).set_next(&stage_ver(st + 1), &split_drive);
            std::string plan_s = "0-" + std::to_string(split_at[0] - 1) + " (CUDA0)";
            for (int st = 1; st < n_stages; ++st)
                plan_s += ", " + std::to_string(split_at[(size_t) st - 1]) + "-" + std::to_string(split_drive.end[st] - 1) +
                          " (CUDA" + std::to_string(split_same ? 0 : stages[(size_t) st - 1]->dev) + ")";
            std::fprintf(stderr, "mntq serve: layer split: layers %s, one hand-off per window\n", plan_s.c_str());
        }
        // DFlash2 (Qwen): the block-diffusion drafter, driven from the decode loop below and tapped by the verify
        // window (src/core/verify.cpp: set_dflash -> the window's capture stages each kept row into the ring).
        // It reads the target's own head and token embedding, so it needs --native-head-gguf and a --native pack,
        // and the whole trunk in one window (no layer split).  A load/bind failure falls back to MTP.
        strata::core::GlmDflash dflash;
        bool use_dflash = false;
        strata::core::WSlot dflash_head;
        const uint8_t* dflash_emb = nullptr;
        int dflash_emb_type = -1;
        std::vector<int32_t> dfl_out;
        if (!o.dflash_taps.empty()) dflash.set_tap_override(o.dflash_taps);
        if (!o.dflash.empty() && n_stages == 1) {
            const strata::core::NativeEmbed* ne = strata::core::native_embed();
            if (!native_head.loaded() || ne == nullptr) {
                std::fprintf(stderr, "mntq serve: --dflash needs --native-head-gguf and a --native pack; using MTP\n");
            } else if (!dflash.load(o.dflash, 0, err) ||
                       !dflash.bind((int) g.n_embd, (int) n_vocab, (int) g.n_layers, err)) {
                std::fprintf(stderr, "mntq serve: --dflash: %s; using MTP\n", err.c_str());
            } else {
                dflash_head = strata::core::WSlot{nullptr, native_head.type(), native_head.weights(), g.n_embd, n_vocab};
                dflash_emb = ne->host();
                dflash_emb_type = ne->type();
                ver.set_dflash(&dflash);
                use_dflash = true;
                std::fprintf(stderr, "mntq serve: DFlash2 drafter: %s\n", dflash.describe().c_str());
            }
        }
        bool use_df2pak = false;   // the DF2P pack drafter below (declared here for builds without the kernels)
        bool df2pak_dead = false;
#if defined(STRATA_HAVE_DFLASH2)
        // DFlash2 pack (--draft dflash2): Flash2's DF2P block drafter, the serve loop's mirror of the CLI
        // path (below). Loaded before ver.init so set_taps can size the tap buffer; bound + prepared
        // after it. Exclusive with --dflash above. --draft-fallback none (the default) is an error if
        // the drafter cannot start; mtp keeps the MTP fallback.
        strata::core::Dflash2Drafter df2pak;
        bool df2pak_block_input = false;
        int df2pak_maxd = 0;
        // (df2pak_dead, declared above: a mid-request draft failure means the MTP drafts from here on)
        const bool df2_solo_srv = o.draft == "dflash2" && o.draft_fallback != "mtp";
        if (o.draft == "dflash2" && o.dflash.empty() && n_stages == 1) {
            std::string why;
            if (!df2pak.load(o.draft_model, 0, err)) {
                why = err;
            } else if (df2pak.n_embd() != (int) g.n_embd) {
                why = "pack hidden=" + std::to_string(df2pak.n_embd()) + " does not match target n_embd=" +
                      std::to_string(g.n_embd);
            } else {
                const strata::core::tap_plan::Style st =
                    o.draft_tap.empty() ? strata::core::tap_plan::resolve_default(df2pak.pack_tap(), df2pak.pack_source(),
                                                                                    (int) g.n_embd, (int) g.n_layers)
                                        : (o.draft_tap == "output" ? strata::core::tap_plan::Style::Output
                                                                   : strata::core::tap_plan::Style::BlockInput);
                df2pak_block_input = st == strata::core::tap_plan::Style::BlockInput;
                for (int tl : df2pak.tap_layers())
                    if (!strata::core::tap_plan::requested_ok(tl, (int) g.n_layers)) {
                        why = "pack tap layer " + std::to_string(tl) + " out of range for this trunk";
                        break;
                    }
                if (why.empty()) {
                    use_df2pak = true;
                    std::fprintf(stderr, "mntq serve: DFlash2 pack drafter: %s (tap %s, layers",
                                 o.draft_model.c_str(), strata::core::tap_plan::style_name(st));
                    for (int tl : df2pak.tap_layers()) std::fprintf(stderr, " %d", tl);
                    std::fprintf(stderr, ", %.0f MiB)\n", (double) df2pak.vram_bytes() / 1048576.0);
                }
            }
            if (!why.empty()) {
                if (df2_solo_srv) {
                    std::fprintf(stderr, "mntq serve: --draft dflash2: %s. DFlash2 is the only drafter here "
                                         "(--draft-fallback none), so the start ends here\n",
                                 why.c_str());
                    return 1;
                }
                std::fprintf(stderr, "mntq serve: --draft dflash2: %s; using MTP\n", why.c_str());
            }
        } else if (o.draft == "dflash2" && n_stages != 1) {
            std::fprintf(stderr, "mntq serve: --draft dflash2 needs a single-stage window (no layer split); using MTP\n");
        }
#endif
        // A draft for the anchor token at position N into `d`: draft_start/draft_finish (see Glm5Model::decode_dflash,
        // the non-pipelined single-GPU flow).  Returns the draft count, or -1 on a CUDA error.
        // MNTQ_DFLASH_NO_DRAFT takes the third DFlash2 step out (with verify.cpp's NO_TAP / NO_INJ): the bisect that
        // separates a fault in the drafter itself from one in the tap / injection plumbing.  A diagnostic, not a setting.
        const bool dflash_no_draft = std::getenv("MNTQ_DFLASH_NO_DRAFT") != nullptr;
        auto dflash_round = [&](int32_t anchor, int64_t N, int room, float p_min, int32_t* d, std::string& e) -> int {
            if (room <= 0) return 0;
            if (dflash_no_draft) return 0;
            if (!dflash.draft_start(anchor, N, room, p_min, dflash_head, dflash_emb, dflash_emb_type, dflash.stream(), e))
                return -1;
            dfl_out.clear();
            // (the cumulative-confidence gate, as the pack path sizes its window: draft_finish stops
            // the walk once the product of selector confidences falls below --draft-conf - unset:
            // STRATA_GLM_DFLASH_CUM, else 0.7; an explicit --draft-conf 0 disables it)
            static const float dflash_env_cum = std::getenv("STRATA_GLM_DFLASH_CUM")
                ? (float) std::atof(std::getenv("STRATA_GLM_DFLASH_CUM")) : -1.0f;
            const float p_cum = o.draft_conf_set ? (float) o.draft_conf
                                                 : (dflash_env_cum >= 0.0f ? dflash_env_cum : 0.7f);
            if (!dflash.draft_finish(dfl_out, e, nullptr, 0, p_cum)) return -1;
            const int n = (int) std::min<size_t>(dfl_out.size(), (size_t) room);
            for (int i = 0; i < n; ++i) d[i] = dfl_out[i];
            return n;
        };
#if defined(STRATA_HAVE_DFLASH2)
        if (use_df2pak) ver.set_taps(df2pak.tap_layers(), df2pak_block_input);  // before init, as set_dflash above
#endif
        if (!ver.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, ver_max_t, err)) {
            std::fprintf(stderr, "mntq serve: %s\n", err.c_str());
            return 1;
        }
        // (the MTP layer binds - and its deferred load happens - only when it can actually draft: not
        // behind a solo pack, not behind a bound GGUF drafter; a failed GGUF load falls back to it here)
        if (!(use_df2pak && df2_solo_srv) && !use_dflash &&
            (!ensure_mtp_loaded() ||
             !mtp.bind(last_st ? last_st->wt : wt, last_st ? &last_st->head : &native_head, ver.final_R_all(), err))) {
            std::fprintf(stderr, "mntq serve: %s\n", err.c_str());
            return 1;
        }
#if defined(STRATA_HAVE_DFLASH2)
        if (use_df2pak) {   // bind + capture the round graphs on the verifier's tap buffer
            const std::string df2_vocab_path = !o.mtp_draft_vocab.empty() ? o.mtp_draft_vocab
                : (!o.mtp.empty() ? o.mtp + "/draft_vocab.bin" : std::string());
            auto df2pak_fail = [&](const char* what) -> bool {   // true: the server continues without the drafter
                std::fprintf(stderr, "mntq serve: --draft dflash2: %s (%s). It needs about 1.2 GiB of VRAM in all "
                                     "(the pack, its buffers and K/V ring, a draft head); more --vram-reserve-mib "
                                     "keeps it (the expert cache gives up some experts to the CPU).\n",
                             what, err.c_str());
                if (df2_solo_srv) return false;
                std::fprintf(stderr, "mntq serve: the MTP drafts instead\n");
                use_df2pak = false;
                return true;
            };
            const strata::core::NativeHead& df2_head = last_st ? last_st->head : native_head;
            if (!ver.tapping()) {
                if (!df2pak_fail("the verifier keeps no taps here")) return 1;
            } else if (!df2pak.bind(wt, &df2_head, df2_vocab_path, err)) {
                if (!df2pak_fail("bind failed")) return 1;
            } else {
                df2pak_maxd = std::min(o.spec, 8) - 1;
                df2pak.set_max_drafts(df2pak_maxd);
                if (!df2pak.prepare(ver.tap_dev(), err)) {
                    if (!df2pak_fail("graph capture failed")) return 1;
                } else {
                    std::fprintf(stderr, "mntq serve: DFlash2 pack drafter on (%s, graphs captured in %.0f ms)\n",
                                 o.draft_model.c_str(), df2pak.ms_capture);
                }
            }
        }
        if (df2_solo_srv && o.draft == "dflash2" && o.dflash.empty() && n_stages == 1 && !use_df2pak) return 1;
#endif
        for (int st = 0; st < n_stages && n_stages > 1; ++st) {
            split_drive.plan[st] = stage_ver(st).plan_sink();
            if (st > 0) {
                stage_ver(st).set_split(o.spec_split > 0);
                stage_ver(st).set_pcie_mode(o.pcie_mode == "dma" ? 0 : o.pcie_mode == "direct" ? 1 : 2);
                stage_ver(st).set_pcie_active(stages[(size_t) st - 1]->pcie_frac > 0.0);
            }
        }
        // the pool the verify windows call: with a layer split, the wrapper that routes each layer to its stage
        const strata::core::PoolMultiFn win_pool_fn = n_stages > 1 ? &drive_pool_split : &drive_pool_multi;
        void* const win_pool_user = n_stages > 1 ? (void*) &split_drive : (void*) &drive;
        mem_mark("the verifier and the drafter's binding");
        ver.set_split(o.spec_split > 0);
        // auto: the copy kernel for every pack.  DMA (the native packs' default until 0.1.13) has the host call
        // cudaMemcpyAsync + cudaLaunchHostFunc inside a verify window while the GPU spins on the flag they raise;
        // issue #31's thread dumps show the host stuck in that cudaMemcpyAsync on a driver lock for good.  The copy
        // kernel needs no host CUDA call there, and costs ~1-3% decode on IQ3_S (45.3 -> 44.8 tok/s, 8 requests).
        ver.set_pcie_mode(o.pcie_mode == "dma" ? 0 : o.pcie_mode == "direct" ? 1 : 2);
        ver.set_pcie_active(o.pcie_frac > 0.0);
        std::vector<int64_t> cur;
        // ---- the conversation cache (see ConvCheckpoint).  `live` is what the session holds right now: the tokens
        // it has consumed, so a request that starts with exactly them continues without any copy.  `checks` are the
        // saved points; every one of them is a prefix of `live` (the loop drops the rest), so they form a chain -
        // the radix cache's tree collapsed onto the one branch of history whose cells the session holds.  The
        // chain's root is the deepest point every request so far shared (the end of the system prompt, in
        // practice); the retention policy pins it and rotates the rest LRU (conv_cache.hpp), so a NEW chat that
        // shares that prefix mounts through it instead of reading it again.
        std::vector<int32_t> live;
        std::vector<ImgKey> live_imgs, req_imgs;
        bool live_ok = false;
        std::vector<ConvCheckpoint> checks;
        uint64_t check_clock = 0;   // the checkpoints' LRU clock; creation and every use advance it
        std::vector<uint64_t> req_keep;   // keep=<hash>,... of the current request: seam checkpoints of paused sessions, skipped by eviction
        int64_t req_minreuse = 0;         // minreuse=N: checkpoint mounts shorter than N tokens are not restored (live continuation exempt)
        bool cvec_cached = true;   // the control vector's state the live session and the checkpoints were read with
        int64_t pp_total = 0, pp_from = 0, pp_next_check = 0;
        Clock::time_point pp_t0 = Clock::now();
        auto imgs_below = [&](const std::vector<ImgKey>& all, int64_t L) {
            std::vector<ImgKey> v;
            for (const ImgKey& k : all) if (k.start < L) v.push_back(k);
            return v;
        };
        // a checkpoint of the state after `cur[0, L)`; false only when the copy itself failed
        // A layer split's mid-prompt checkpoints: when the last stage reports a chunk, the earlier ones already read
        // the next, so each stage saves its own part when IT reaches a checkpoint position (the same rule as below:
        // every `prompt_cache_every` tokens from where the request resumed), and the last stage puts them together.
        std::mutex part_mu;
        std::map<int64_t, std::vector<ConvCheckpoint>> part_at;   // position -> one part per stage
        std::vector<int64_t> part_next(stages.size() + 1, INT64_MAX);
        // a checkpoint of the state after `cur[0, L)`; false only when the copy itself failed.  `parts`: the stages'
        // states saved at L (a split's mid-prompt checkpoint); without, they are read now (everything is at L)
        auto checkpoint_at = [&](int64_t L, std::vector<ConvCheckpoint>* parts = nullptr) -> bool {
            if (o.prompt_cache <= 0 || L < 1) return true;
            for (ConvCheckpoint& c : checks)
                if ((int64_t) c.ids.size() == L) { c.used = ++check_clock; return true; }
            ConvCheckpoint c;
            c.ids.assign(cur.begin(), cur.begin() + L);
            c.hash = strata::program::conv_cache::token_hash(c.ids);
            c.imgs = imgs_below(req_imgs, L);
            if (parts != nullptr) {
                if (parts->size() != stages.size() + 1) return false;
                c.gdn = std::move((*parts)[0].gdn);
                c.ple = std::move((*parts)[0].ple);
                c.tails = std::move((*parts)[0].tails);
                for (size_t i = 1; i < parts->size(); ++i) c.stage_parts.push_back(std::move((*parts)[i]));
            } else {
                if (cudaDeviceSynchronize() != cudaSuccess || !checkpoint_save(c, ss, g)) return false;
                for (auto& st : stages) {   // a layer split's later stages: their sessions' part
                    const strata::core::OnDevice on(st->dev);
                    ConvCheckpoint part;
                    if (cudaDeviceSynchronize() != cudaSuccess || !checkpoint_save(part, st->ss, g)) return false;
                    c.stage_parts.push_back(std::move(part));
                }
            }
            c.used = ++check_clock;
            checks.push_back(std::move(c));
            while ((int) checks.size() > o.prompt_cache) {
                std::vector<uint64_t> stamps, hashes;
                stamps.reserve(checks.size());
                hashes.reserve(checks.size());
                for (const ConvCheckpoint& k : checks) {
                    stamps.push_back(k.used);
                    hashes.push_back(k.hash);
                }
                const size_t victim = strata::program::conv_cache::eviction_victim(
                    stamps.data(), hashes.data(), req_keep.data(), req_keep.size(), stamps.size(), o.prompt_cache);
                checks.erase(checks.begin() + (std::ptrdiff_t) victim);
            }
            return true;
        };
        sp.on_chunk = [&](const float* R_rows, int64_t T, int64_t p0, std::string& e) -> bool {
            if (!use_df2pak) {   // (the DF2P pack primes from the prompt taps instead - below; MTP priming is its old job)
                std::vector<int32_t> nxt((size_t) T);
                for (int64_t t = 0; t < T; ++t) nxt[(size_t) t] = (int32_t) cur[(size_t) (p0 + t + 1)];
                // E-9: batched through the prompt path when it can (one GPU: a layer split's drafter is on the last stage)
                const bool batched = !multi_gpu && sp.draft_kv(mtp, R_rows, nxt.data(), T, p0, e);
                if (!e.empty() || (!batched && !mtp.prefill(R_rows, nxt.data(), T, p0, e))) return false;
            }
            // progress for the server window: PP <position reached> <prompt tokens> <ms> <fresh tokens/s>
            const int64_t done = p0 + T;
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
            std::printf("PP %lld %lld %.0f %.1f %lld\n", (long long) done, (long long) pp_total, ms,
                        ms > 0.0 ? 1000.0 * (double) (done - pp_from) / ms : 0.0, (long long) pp_from);
            strata::core::progress_at("reading the prompt (batched), done up to token", done);
            strata::core::progress_beat();
            std::fflush(stdout);
            if (o.prompt_cache_every > 0 && done >= pp_next_check) {
                bool saved = false;
                if (multi_gpu) {   // the stages' parts, saved when each of them read this chunk
                    std::vector<ConvCheckpoint> parts;
                    {
                        std::lock_guard<std::mutex> lk(part_mu);
                        auto it = part_at.find(done);
                        if (it != part_at.end()) parts = std::move(it->second);
                        part_at.erase(part_at.begin(), part_at.upper_bound(done));
                    }
                    bool complete = parts.size() == stages.size() + 1;
                    for (const ConvCheckpoint& k : parts) complete = complete && !k.gdn.empty();
                    saved = !complete || checkpoint_at(done, &parts);   // an incomplete set: no checkpoint here
                } else {
                    saved = checkpoint_at(done);
                }
                if (!saved) { e = "saving a conversation checkpoint failed"; return false; }
                pp_next_check = done + o.prompt_cache_every;
            }
            return true;
        };
        if (multi_gpu) {   // the batched prompt is reported by its last stage (the drafter's rows are there)
            stages.back()->sp.on_chunk = std::move(sp.on_chunk);
            sp.on_chunk = nullptr;
            for (size_t i = 0; i <= stages.size(); ++i) {
                strata::prefill::Prefill& stage_sp = i == 0 ? sp : stages[i - 1]->sp;
                strata::core::SessionState& stage_ss = i == 0 ? ss : stages[i - 1]->ss;
                stage_sp.on_stage_chunk = [&, i](int64_t done, std::string& e) -> bool {
                    if (o.prompt_cache <= 0 || o.prompt_cache_every <= 0 || done < part_next[i]) return true;
                    part_next[i] = done + o.prompt_cache_every;
                    ConvCheckpoint part;   // this stage's state at `done` (its stream is synchronized)
                    if (!checkpoint_save(part, stage_ss, g)) { e = "saving a checkpoint part failed"; return false; }
                    std::lock_guard<std::mutex> lk(part_mu);
                    auto& v = part_at[done];
                    v.resize(stages.size() + 1);
                    v[i] = std::move(part);
                    return true;
                };
            }
        }
        drive.d.plan = ver.plan_sink();
        drive.d.pcie_num = std::max(0, std::min(256, (int) (o.pcie_frac * 256.0 + 0.5)));
        drive.d.tail_skip = o.tail_skip;
        if (o.adapt_every > 0 && o.adapt_swaps > 0) drive.d.usage.assign((size_t) (g.n_layers * g.n_expert), 0.0f);
        cudaStream_t adapt_stream = nullptr;
        if (cudaStreamCreateWithFlags(&adapt_stream, cudaStreamNonBlocking) != cudaSuccess) {
            std::fprintf(stderr, "mntq serve: cannot create the refill stream\n");
            return 1;
        }
        // plan v0.3 P6: swaps in flight - (residency index, slot) admitted when adapt_ev has completed
        std::vector<std::pair<int32_t, int32_t>> pending;
        int pending_age = 0;   // the windows the pending swaps have waited (STRATA_ADAPT_LAG)
        cudaEvent_t adapt_ev = nullptr;
        cudaEventCreateWithFlags(&adapt_ev, cudaEventDisableTiming);
        // a layer split's later stages keep a copy of the residency table on their devices, and swap on their own
        auto res_upload = [&]() {
            if (d_res != nullptr)
                cudaMemcpy(d_res, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            for (auto& st : stages) {
                const strata::core::OnDevice on(st->dev);
                cudaMemcpy(st->d_res, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            }
        };
        auto apply_pending = [&](bool wait) {
            if (pending.empty()) return;
            if (wait) cudaEventSynchronize(adapt_ev);
            else if (cudaEventQuery(adapt_ev) != cudaSuccess) return;
            for (auto& st : stages)
                if (st->adapt_live) {
                    if (wait) cudaEventSynchronize(st->adapt_ev);
                    else if (cudaEventQuery(st->adapt_ev) != cudaSuccess) return;
                }
            for (auto& st : stages) st->adapt_live = false;
            for (const auto& [i, slot] : pending) host_res[(size_t) i] = slot;
            pending.clear();
            pending_age = 0;
            res_upload();
        };
        // STRATA_ADAPT_LAG: hold the commit until the swaps are lag windows old, then wait (they have landed);
        // lag 1 (default) is the plain nowait poll.
        auto apply_pending_lagged = [&]() {
            if (adapt_lag() <= 1 || pending.empty()) { apply_pending(false); return; }
            if (++pending_age >= adapt_lag()) apply_pending(true);
        };
        // the VRAM tier follows the conversation (the same rule as the speculative loop below)
        auto adapt = [&]() -> bool {
            if (!pending.empty()) return true;   // the previous swaps are still in flight
            struct Swap { float gain; int32_t layer, in, out; };
            std::vector<Swap> swaps;
            std::vector<std::pair<float, int32_t>> cand, vict;
            for (int64_t l = 0; l < g.n_layers; ++l) {
                cand.clear();
                vict.clear();
                const float* u = drive.d.usage.data() + l * g.n_expert;
                const int32_t* r = host_res.data() + l * g.n_expert;
                for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                    // A swap changes which expert a VRAM slot holds, so whatever it evicts has to have a home
                    // behind it.  The RAM tier holds the experts the GPUs left, and with --expert-mirror also
                    // the VRAM tenants themselves; only a victim the source calls `stable` can be evicted,
                    // because then the next route falls back to the CPU pool instead of the model file.
                    // The candidate must be stable too: `blob` on a non-stable expert returns the staging ring,
                    // which another thread may refill while this copy reads it.
                    if (r[e] < 0) {
                        if (u[e] >= 2.0f && srcp->stable(l, e)) cand.emplace_back(u[e], e);
                    } else if (srcp->stable(l, e)) {
                        vict.emplace_back(u[e], e);
                    }
                }
                static const bool adapt_dbg = std::getenv("MNTQ_ADAPT_DEBUG") != nullptr;
                if (adapt_dbg && l == 0)
                    std::fprintf(stderr, "adapt dbg: candidates=%zu victims=%zu cand_top=%.1f vict_low=%.1f\n",
                                 cand.size(), vict.size(), cand.empty() ? -1.0f : cand[0].first,
                                 vict.empty() ? -1.0f : vict.back().first);
                if (cand.empty() || vict.empty()) continue;
                std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
                const size_t nc = std::min(cand.size(), vict.size());
                std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                                  [](auto& a, auto& b) { return a.first < b.first; });
                for (size_t i = 0; i < nc; ++i) {
                    if (cand[i].first < vict[i].first + o.adapt_gain) break;
                    swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second});
                }
            }
            std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
            if ((int) swaps.size() > o.adapt_swaps) swaps.resize((size_t) o.adapt_swaps);
            bool main_live = false;
            for (const Swap& s : swaps) {
                const size_t in = (size_t) s.layer * g.n_expert + s.in, out = (size_t) s.layer * g.n_expert + s.out;
                const int32_t slot = host_res[out];
                const uint8_t* b = srcp->blob(s.layer, s.in);
                const int stn = multi_gpu ? stage_of(s.layer) : 0;   // the swap stays in the layer's own cache
                GpuStage* gs = stn > 0 ? stages[(size_t) stn - 1].get() : nullptr;
                const strata::core::OnDevice on(gs ? gs->dev : -1);
                if (slot < 0 || b == nullptr) return false;
                const int64_t nbytes = (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(s.layer);
                if (!srcp->stable(s.layer, s.in)) {
                    // an expert staged from the model file: its ring slot is reused, and a queued copy may read it
                    // later than it was written (Windows HIP submits queued copies at the next host wait) - copied
                    // and waited for here
                    std::string ferr;
                    if (!(gs ? gs->cache.fill_slot_blocking(slot, b, ferr, nbytes)
                             : xcache.fill_slot_blocking(slot, b, ferr, nbytes))) return false;
                } else if (cudaMemcpyAsync(gs ? gs->cache.device_slot(slot) : xcache.device_slot(slot), b,
                                           (size_t) nbytes, cudaMemcpyHostToDevice,
                                           gs ? gs->adapt_stream : adapt_stream) != cudaSuccess) {
                    return false;
                }
                // keep the cache's own residency table in step with host_res/d_res: the non-graph hit path,
                // the staged-read planner and the learned profile all read slot_of()
                if (!(gs ? gs->cache.swap_resident(s.layer, s.out, s.in, slot)
                         : xcache.swap_resident(s.layer, s.out, s.in, slot)))
                    return false;
                if (gs) gs->adapt_live = true;
                else main_live = true;
                host_res[out] = strata::core::kNotResident;   // evicted now: the CPU computes it meanwhile
                pending.emplace_back((int32_t) in, slot);      // resident once the copy has landed
            }
            if (!swaps.empty()) cudaEventRecord(adapt_ev, adapt_stream);
            (void) main_live;
            for (auto& st : stages)
                if (st->adapt_live) {
                    const strata::core::OnDevice on(st->dev);
                    cudaEventRecord(st->adapt_ev, st->adapt_stream);
                }
            for (float& v : drive.d.usage) v *= 0.7f;
            return true;
        };
        // stdin is read on its own thread, so a STOP line reaches a request that is still running (the client went
        // away, or pressed Esc): the flag is checked between prompt chunks and between verify windows.
        std::atomic<bool> stop_req{false};
        std::mutex in_mu;
        std::condition_variable in_cv;
        std::deque<std::string> in_lines;
        bool in_eof = false;
        std::thread([&] {
            // read(2) on the descriptor, not std::cin: glibc's exit() flushes every stdio stream and waits for
            // stdin's lock, which getline holds while it waits for input - an engine ending on an error (every
            // std::exit) would hang in exit() on Linux, and the server would wait for it forever
            std::string l, buf;
            char chunk[4096];
            auto getline_fd = [&](std::string& out) -> bool {
                for (;;) {
                    const size_t nlpos = buf.find('\n');
                    if (nlpos != std::string::npos) {
                        out.assign(buf, 0, nlpos);
                        buf.erase(0, nlpos + 1);
                        return true;
                    }
#if defined(_WIN32)
                    const int n = _read(0, chunk, (unsigned) sizeof chunk);
#else
                    const ssize_t n = ::read(0, chunk, sizeof chunk);
                    if (n < 0 && errno == EINTR) continue;
#endif
                    if (n <= 0) {
                        if (buf.empty()) return false;
                        out.swap(buf);
                        buf.clear();
                        return true;
                    }
                    buf.append(chunk, (size_t) n);
                }
            };
            while (getline_fd(l)) {
                strata::platform::idle_poke();   // (the service threads asleep after a long quiet wake for this line)
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (l == "STOP") { stop_req.store(true); continue; }
                std::lock_guard<std::mutex> lk(in_mu);
                in_lines.push_back(l);
                in_cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(in_mu);
            in_eof = true;
            in_cv.notify_one();
        }).detach();
        auto next_line = [&](std::string& out) -> bool {
            std::unique_lock<std::mutex> lk(in_mu);
            in_cv.wait(lk, [&] { return !in_lines.empty() || in_eof; });
            if (in_lines.empty()) return false;
            out = std::move(in_lines.front());
            in_lines.pop_front();
            return true;
        };
        sp.should_stop = [&] { return stop_req.load(); };
        // STRATA_TRACE=1: one stderr line per step of a request (the log shows where a request stops)
        const bool trace = std::getenv("STRATA_TRACE") != nullptr;
        auto tr = [&](const char* what, long long a = -1, long long b = -1) {
            if (!trace) return;
            std::fprintf(stderr, "mntq trace: %s %lld %lld\n", what, a, b);
            std::fflush(stderr);
        };
        {
            // what is left once everything is allocated: under WDDM a GPU filled to the brim does not fail, it pages -
            // and a page-in while the verify graph spins on a host flag stalls the request for good
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            // below ~256 MiB a later allocation (a first-used window's buffers, the desktop, another program) can make
            // the driver page GPU memory, and a verify graph spinning on a host flag then never finishes
            const int64_t free_mib = (int64_t) (free_b >> 20);
            if (free_mib >= 256) {
                std::fprintf(stderr, "mntq serve: %lld MiB of VRAM free with everything loaded\n", (long long) free_mib);
            } else {
                std::fprintf(stderr, "mntq serve: %lld MiB of VRAM free with everything loaded - LOW: requests may stall;"
                                     " add --vram-reserve-mib %lld to the config's args (or lower --max-context)\n",
                             (long long) free_mib, (long long) (o.vram_reserve_mib + 512 - free_mib));
            }
        }
        // The on-demand vision encoder (the server's VLEND / VRECLAIM between requests): it runs on this GPU in the
        // VRAM that is free, plus - when that is short - the tail of the expert cache, given back to the driver
        // while the picture is read (its experts are marked not resident) and mapped again and refilled after, so
        // the next request finds the same experts in the same slots.  Nothing decodes while the encoder runs and a
        // refill needs no slot (the experts are copied straight from RAM), so the whole cache can be lent; when even
        // that is short, the draft layer's experts on this GPU follow (read again from their file after).
        // `vis_cap` (the INFO's vision_lend): the encoder's need when free VRAM plus what can be lent holds it, else
        // 0 (the server then runs the encoder on the CPU).
        const uint64_t vis_need = o.vision ? vision_lend_need() : 0;
        constexpr uint64_t kVisMargin = (uint64_t) 128 << 20;   // VRAM left free beside the encoder
        const bool vis_tail_ok = xcache.lendable() && !host_res.empty() && d_res != nullptr && srcp != nullptr;
        constexpr uint64_t vis_keep = 0;   // (no slot is needed while the encoder runs or for the refill)
        const uint64_t vis_mtp_tail = !o.mtp.empty() ? mtp.lendable_bytes() : 0;
        uint64_t vis_cap = 0;
        if (vis_need > 0) {
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            const uint64_t have = free_b > kVisMargin ? (uint64_t) free_b - kVisMargin : 0;
            const uint64_t tail = vis_tail_ok ? xcache.lendable_bytes(vis_keep) : 0;
            if (have >= vis_need) {
                vis_cap = vis_need;
                std::fprintf(stderr, "mntq serve: pictures: the vision encoder (%.2f GB) runs on this GPU in VRAM "
                                     "that is free\n", (double) vis_need / 1073741824.0);
            } else if (have + tail >= vis_need) {
                vis_cap = vis_need;
                std::fprintf(stderr, "mntq serve: pictures: the vision encoder (%.2f GB) runs on this GPU - %.2f GB "
                                     "free, the rest lent by the expert cache while a picture is read\n",
                             (double) vis_need / 1073741824.0, (double) have / 1073741824.0);
            } else if (have + tail + vis_mtp_tail >= vis_need) {
                vis_cap = vis_need;
                std::fprintf(stderr, "mntq serve: pictures: the vision encoder (%.2f GB) runs on this GPU - %.2f GB "
                                     "free, %.2f GB lent by the expert cache and the rest by the draft layer's "
                                     "experts while a picture is read\n",
                             (double) vis_need / 1073741824.0, (double) have / 1073741824.0,
                             (double) tail / 1073741824.0);
            } else {
                std::fprintf(stderr, "mntq serve: pictures: this GPU cannot spare the %.2f GB the vision encoder "
                                     "needs (%.2f GB free, %.2f GB the expert cache and %.2f GB the draft layer can "
                                     "lend%s) - it runs on the CPU\n",
                             (double) vis_need / 1073741824.0, (double) have / 1073741824.0,
                             (double) tail / 1073741824.0, (double) vis_mtp_tail / 1073741824.0,
                             xcache.lendable() ? "" : ": this cache cannot give memory back");
            }
        }
        // what the server's Monitor tab shows (servers before 0.1.8 skip unknown lines until READY)
        {
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            std::printf("INFO context=%lld kv=%s kv_resident=%lld expert_slots=%lld expert_cache_mib=%lld spec=%d "
                        "mtp_max=%d lookup=%d vram_free_mib=%lld cvec=%s arena_mib=%lld pool_workers=%d pcie_frac=%.2f "
                        "spec_min_p=%.2f dflash=%d engine=" STRATA_VERSION "\n",
                        (long long) o.max_context, o.kv.c_str(),
                        (long long) (g.n_qsa_layers() > 0 && ss.qsa_states[0].kv_mode == 1
                                         ? ss.qsa_states[0].n_slots * 4 : 0),
                        (long long) xcache.slots(), (long long) (xcache.bytes() >> 20), o.spec, o.mtp_max_t,
                        o.suffix_draft, (long long) (free_b >> 20), cvec_summary.c_str(),
                        // (the RAM the experts take: with them read from the GGUF, the RAM tier's - sized to fit)
                        (long long) ((from_gguf ? gguf_src.resident_bytes() : strata::kernels::cpu::expert_layout().total)
                                     >> 20), pool.workers(), o.pcie_frac,
                        o.spec_min_p, (use_dflash || use_df2pak) ? 1 : 0);
            // (v1.1.32) the expert tiers, as the GLM engine's INFO names them: the Monitor's "where the experts live"
            const int64_t all_experts = (int64_t) g.n_layers * g.n_expert;
            const int64_t ram_experts = from_gguf ? gguf_src.resident_blobs() : all_experts;
            std::printf("INFO engine_kind=qwen experts=%lld vram_slots=%lld vram_gb=%.1f ram_slots=%lld ram_gb=%.1f mtp=%d"
                        " dflash=%d vision_lend=%llu\n",
                        (long long) all_experts, (long long) xcache.slots(), (double) xcache.bytes() / 1073741824.0,
                        (long long) ram_experts,
                        (double) (from_gguf ? gguf_src.resident_bytes() : strata::kernels::cpu::expert_layout().total) /
                            1073741824.0,
                        o.mtp.empty() ? 0 : 1, (use_dflash || use_df2pak) ? 1 : 0,
                        (unsigned long long) vis_cap);
        }
        start_serve_watchdog(60);   // one step (a prompt layer, a verify window) takes seconds
        std::printf("READY %lld stop\n", (long long) o.max_context);   // "stop": this engine honours STOP
        std::fflush(stdout);
        std::string line;
        int64_t rounds = 0;
        const int S = o.spec;
        const int mtp_cap = o.mtp_load_t > 0 ? o.mtp_load_t : S;
        // The MTP is loaded with mtp_load_t (the pre-lookup --spec); never draft wider than its loaded graphs.
        const int S_mtp = std::min(o.mtp_max_t > 0 ? o.mtp_max_t : S, std::min(S, mtp_cap));
        if (S_mtp < S) mtp.set_max_drafts(S_mtp - 1);
        strata::spec::SuffixDrafter sfx(std::max(1, o.suffix_draft), 64, (size_t) o.max_context + 4096);
        strata::spec::DraftPolicy policy(S);   // MTP or lookup window, learned over the whole process
        policy.set_sizes(lookup_size_mask(o));  // --lookup-max-t: MTP sizes plus the lookup-only widths
        strata::core::Rtx30SpecSelector evsel(!strata::core::rtx30_q4_resident_card());   // STRATA_RTX30_EV (Tier-2)
        evsel.reset_calibration(use_df2pak);   // the mode's calibration prior until the first begin_request
        // PolyStrata's timing choice of whole vs split-halves verify windows (strata/spec/window_split.hpp);
        // `--spec-split` / `--no-spec-split` force one mode instead.
        strata::spec::WindowSplitPolicy wsplit;
        // A wide lookup window is verified by the whole window, but the MTP draft that follows stays S_mtp rows.
        // Past its reach, replay the accepted cells first (upstream Strata's MtpDrafter::draft_long split).
        const auto draft_after_commit = [&](int win, const int32_t* toks, int64_t pos0, int a, int32_t* d, float* pr,
                                            float min_p, std::string& e) -> bool {
            if (a < S_mtp) return mtp.draft(std::min(win, S_mtp), toks, pos0, a, d, e, pr, min_p);
            if (!mtp.prefill(ver.final_R_all(), toks, a + 1, pos0, e)) return false;
            return mtp.draft_first(1, ver.final_R(a), toks[a], pos0 + a, d, e, pr, min_p);
        };
        // The vision path (--vision): GENI <max_new> <embeddings file> <id,id,...> carries images.  The file is one
        // or more mntq-vision records (int32 'SVE1', n, nx, ny, n_embd, then n x n_embd floats) in prompt order;
        // each image's rows go to its run of <|image_pad|> tokens, whose M-RoPE positions are mtmd's: t = p,
        // h = p + y, w = p + x, and the text after the image continues at p + max(nx, ny).
        constexpr int64_t kImagePad = 248056;   // qwen4exp.ple.image_token_id: the PLE hash reads it for image cells
        bool mrope_identity = true;
        // the experts the vision encoder's memory took out (residency index, slot), refilled once it is back
        std::vector<std::pair<int32_t, int32_t>> vis_lent;
        uint64_t vis_mtp_given = 0;   // the draft layer's expert bytes lent with them
        auto vis_reclaim_cache = [&](std::string& e) -> bool {
            if (!xcache.lent()) return true;
            const auto t0 = Clock::now();
            if (!xcache.reclaim_tail(e)) return false;
            uint64_t bytes = 0;
            bool filled = true;
            for (const auto& [i, slot] : vis_lent) {   // as after a prompt: queued copies, one wait
                const int64_t l = i / g.n_expert, ex = i % g.n_expert;
                const uint8_t* b = srcp->blob(l, ex);
                const int64_t nb = (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(l);
                const bool blocking = refill_blocking() || !srcp->stable(l, ex);
                if (b == nullptr || !(blocking ? xcache.fill_slot_blocking(slot, b, e, nb)
                                               : xcache.fill_slot_queued(slot, b, e, nb))) {
                    filled = false;
                    break;
                }
                bytes += (uint64_t) nb;
            }
            if (!xcache.sync_queued(e)) filled = false;
            if (!filled) {
                // (those experts stay marked not resident: the answers stay right, the decode is slower)
                std::fprintf(stderr, "mntq serve: refilling the expert cache after the vision encoder failed (%s): "
                                     "%zu experts are read from RAM until the engine restarts\n", e.c_str(),
                             vis_lent.size());
                vis_lent.clear();
                return true;
            }
            for (const auto& [i, slot] : vis_lent) host_res[(size_t) i] = slot;
            res_upload();
            std::fprintf(stderr, "mntq serve: the vision encoder's VRAM is back: %zu experts (%.2f GB) refilled in "
                                 "%.0f ms\n", vis_lent.size(), (double) bytes / 1073741824.0,
                         std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            vis_lent.clear();
            return true;
        };
        // the cache first (its refill is the faster), then the draft layer's experts
        auto vis_reclaim = [&](std::string& e) -> bool {
            if (!vis_reclaim_cache(e)) return false;
            if (!mtp.experts_lent()) return true;
            const auto t0 = Clock::now();
            if (!mtp.reclaim_experts(e)) {
                if (mtp.experts_lent()) return false;   // (the memory is not free yet: a later call maps the rest)
                // mapped again but not read back: only the drafts suffer (the verify decides every token)
                std::fprintf(stderr, "mntq serve: %s - drafts are rejected until the engine restarts\n", e.c_str());
                vis_mtp_given = 0;
                return true;
            }
            std::fprintf(stderr, "mntq serve: the draft layer's experts are back: %.2f GB read again in %.0f ms\n",
                         (double) vis_mtp_given / 1073741824.0,
                         std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            vis_mtp_given = 0;
            return true;
        };
        std::vector<float> img_rows;
        std::vector<const float*> row_ptr;
        // The prompt path's chunk, for the requests that follow: an allocation failure lowers it (the memory is
        // not there any more), so the engine finds a chunk that fits instead of failing every prompt.
        int64_t chunk_cap = o.prefill_chunk;
        constexpr int64_t kMinPromptChunk = 256;   // the layout's floor: a chunk smaller than this is not read
        while (next_line(line)) {
            if (line == "QUIT") break;
            // the watchdog watches a request from here until this iteration ends, whichever way it ends; a request
            // that ended is progress (back-to-back short requests leave the watchdog's 1 s look no idle moment)
            struct BusyScope {
                BusyScope() { strata::core::progress().busy.store(true); strata::core::progress_at("request"); }
                ~BusyScope() {
                    strata::core::progress_beat();
                    strata::core::progress().busy.store(false);
                    strata::core::progress_at("idle");
                }
            } busy_scope;
            stop_req.store(false);   // a STOP that arrived between requests is stale
            err.clear();             // ... and so is the "cancelled" an abandoned read left behind (#703: every request after it failed)
            // VLEND / VRECLAIM (between requests): the on-demand vision encoder is about to start on this GPU
            // ("VLENT <bytes taken from the expert cache>"; 0: the free VRAM holds it) - and has ended ("VRECLAIMED";
            // an ERR while its memory is not free yet: try again)
            if (line == "VLEND") {
                std::string ve;
                uint64_t given = 0, from = 0;
                if (vis_cap == 0) {
                    std::printf("ERR this GPU cannot spare the memory the vision encoder needs\n");
                } else {
                    apply_pending(true);   // (no swap may still be copying into the slots about to go)
                    cudaDeviceSynchronize();
                    size_t free_b = 0, total_b = 0;
                    cudaMemGetInfo(&free_b, &total_b);
                    const uint64_t have = free_b > kVisMargin ? (uint64_t) free_b - kVisMargin : 0;
                    // what is short of the free VRAM: the expert cache's tail first (all of it if need be), then
                    // the draft layer's experts on this GPU
                    uint64_t mtp_given = 0;
                    const uint64_t short_b = have < vis_need ? vis_need - have : 0;
                    if (short_b > 0 && vis_tail_ok) (void) xcache.lend_tail(short_b, vis_keep, from, given, ve);
                    if (short_b > given && vis_mtp_tail > 0) {
                        std::string me;
                        (void) mtp.lend_experts(short_b - given, mtp_given, me);
                        vis_mtp_given = mtp_given;
                        if (!me.empty()) ve = ve.empty() ? me : ve + "; " + me;
                    }
                    const bool ok = given + mtp_given >= short_b;
                    if (!ok) {
                        char buf[200];
                        std::snprintf(buf, sizeof buf, "the GPU could give the vision encoder only %.2f of the %.2f GB "
                                      "it needs", (double) (have + given + mtp_given) / 1073741824.0,
                                      (double) vis_need / 1073741824.0);
                        ve = ve.empty() ? std::string(buf) : std::string(buf) + " (" + ve + ")";
                    }
                    if (xcache.lent()) {   // (also after a lend that stopped half-way: what is out is marked)
                        // every slot reaching past `from` has lost its expert until the reclaim refills it
                        int32_t first = 0;
                        const uint8_t* base = xcache.device_slot(0);
                        while (first < (int32_t) xcache.slots() &&
                               (first + 1 < (int32_t) xcache.slots()
                                    ? (uint64_t) (xcache.device_slot(first + 1) - base)
                                    : (uint64_t) xcache.bytes()) <= from)
                            ++first;
                        for (size_t i = 0; i < host_res.size(); ++i)
                            if (host_res[i] >= first && (!multi_gpu || stage_of((int64_t) i / g.n_expert) == 0)) {
                                vis_lent.emplace_back((int32_t) i, host_res[i]);
                                host_res[i] = strata::core::kNotResident;
                            }
                        res_upload();
                    }
                    if (ok) {
                        cudaMemGetInfo(&free_b, &total_b);   // (measured: what the encoder finds free now)
                        std::fprintf(stderr, "mntq serve: the vision encoder gets %.2f GB of VRAM: %.2f GB free, "
                                             "%.2f GB from the expert cache (%zu experts out until it ends), %.2f GB "
                                             "from the draft layer's experts - %.2f GB free now\n",
                                     (double) vis_need / 1073741824.0, (double) std::min(have, vis_need) / 1073741824.0,
                                     (double) given / 1073741824.0, vis_lent.size(),
                                     (double) mtp_given / 1073741824.0, (double) free_b / 1073741824.0);
                        std::printf("VLENT %llu\n", (unsigned long long) (given + mtp_given));
                    } else {
                        std::printf("ERR %s\n", ve.c_str());
                    }
                }
                std::fflush(stdout);
                continue;
            }
            if (line == "VRECLAIM") {
                std::string ve;
                if (vis_reclaim(ve)) std::printf("VRECLAIMED\n");
                else std::printf("ERR %s\n", ve.c_str());
                std::fflush(stdout);
                continue;
            }
            if (xcache.lent() || mtp.experts_lent()) {
                // a request while the encoder's memory is still out (the server reclaims it first, so only when
                // that kept failing): it is taken back first - the prompt path's buffers live in that tail
                std::string ve;
                bool back = false;
                for (int i = 0; i < 120 && !(back = vis_reclaim(ve)); ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(250));
                    strata::core::progress_beat();
                }
                if (!back) {
                    std::printf("ERR the GPU memory lent to the vision encoder is not free yet (%s)\n", ve.c_str());
                    std::fflush(stdout);
                    continue;
                }
            }
            const bool geni = line.rfind("GENI ", 0) == 0;
            if (!geni && line.rfind("GEN ", 0) != 0) {
                std::printf("ERR expected: GEN <max_new> <id,id,...> or GENI <max_new> <file> <id,id,...>\n");
                continue;
            }
            char* endp = nullptr;
            const long long max_new = std::strtoll(line.c_str() + (geni ? 5 : 4), &endp, 10);
            // optional sampling keys between max_new and the ids: temperature=F, top_p=F, top_k=N, min_p=F,
            // penalty_last_n=N, penalty_repeat=F, penalty_freq=F, penalty_present=F, seed=N (text requests
            // only).  Absent keys keep today's behavior: greedy, no penalties.
            float req_temperature = 0.0f, req_top_p = 1.0f;
            int req_top_k = 20;   // the sampler's own default; the sampled path REQUIRES top_k in 1..64
            unsigned long long req_seed = 0;
            float req_min_p = 0.0f, req_penalty_repeat = 1.0f, req_penalty_freq = 0.0f, req_penalty_present = 0.0f;
            int req_penalty_last_n = 0;
            // (v1.1.32) the thinking budget, as the GLM engine takes it: think_budget=N think_end=ID - after N thinking
            // tokens the answer starts (the next token is ID, the template's </think>)
            int64_t req_think_budget = 0, req_think_end = -1;
            int req_cvec = 1;   // cvec=0|1: a loaded control vector for this request (on when absent)
            req_keep.clear();   // keep=<hash>,...: paused sessions' seams this request's evictions spare
            req_minreuse = 0;
            // tuning keys (setup's calibration measures settings without restarting the engine): the PCIe share of
            // the missed experts and the draft-probability floor, for this request only
            double req_pcie_frac = o.pcie_frac, req_spec_min_p = o.spec_min_p;
            if (endp != nullptr) {   // GENI takes the same keys (#75: image requests were always greedy); its
                                     // embedding file path is the first token without an =
                for (;;) {
                    while (*endp == ' ') ++endp;
                    const char* start = endp;
                    while (*endp != '\0' && *endp != ' ') ++endp;
                    if (endp == start) break;
                    const std::string tok(start, (size_t) (endp - start));
                    const size_t eq = tok.find('=');
                    if (eq == std::string::npos) { endp = const_cast<char*>(start); break; }
                    const std::string key = tok.substr(0, eq);
                    const float fv = std::strtof(tok.c_str() + eq + 1, nullptr);
                    if (key == "cvec") req_cvec = std::atoi(tok.c_str() + eq + 1);
                    else if (key == "temperature") req_temperature = fv;
                    else if (key == "top_p") req_top_p = fv;
                    else if (key == "top_k") req_top_k = std::atoi(tok.c_str() + eq + 1);
                    else if (key == "min_p") req_min_p = fv;
                    else if (key == "penalty_last_n") req_penalty_last_n = std::atoi(tok.c_str() + eq + 1);
                    else if (key == "penalty_repeat") req_penalty_repeat = fv;
                    else if (key == "penalty_freq") req_penalty_freq = fv;
                    else if (key == "penalty_present") req_penalty_present = fv;
                    else if (key == "seed") req_seed = std::strtoull(tok.c_str() + eq + 1, nullptr, 10);
                    else if (key == "pcie_frac") req_pcie_frac = std::clamp((double) fv, 0.0, 1.0);
                    else if (key == "spec_min_p") req_spec_min_p = std::clamp((double) fv, 0.0, 1.0);
                    else if (key == "think_budget") req_think_budget = std::max(0LL, std::atoll(tok.c_str() + eq + 1));
                    else if (key == "think_end") req_think_end = std::atoll(tok.c_str() + eq + 1);
                    else if (key == "keep") {
                        const std::string kv(tok.c_str() + eq + 1);
                        for (size_t at = 0; at < kv.size();) {
                            const size_t comma = kv.find(',', at);
                            req_keep.push_back(std::strtoull(kv.c_str() + at, nullptr, 10));
                            if (comma == std::string::npos) break;
                            at = comma + 1;
                        }
                    }
                    else if (key == "minreuse") req_minreuse = std::atoll(tok.c_str() + eq + 1);
                    // unknown keys are skipped: the ids start at the first token without '='
                }
            }
            std::string emb_path;
            if (geni && endp != nullptr) {
                while (*endp == ' ') ++endp;
                char* gap = std::strchr(endp, ' ');
                if (gap != nullptr) { emb_path.assign(endp, (size_t) (gap - endp)); endp = gap; }
            }
            std::vector<int64_t> ids;
            std::string pe;
            if (max_new < 1 || endp == nullptr || (geni && emb_path.empty()) || !parse_i64_list(endp, ids, pe)) {
                std::printf("ERR bad request: %s\n", pe.empty() ? "max_new" : pe.c_str());
                continue;
            }
            const int64_t n = (int64_t) ids.size();
            req_imgs.clear();
            if (geni && !o.vision) { std::printf("ERR this engine was started without --vision\n"); continue; }
            if (geni || !mrope_identity) {
                // positions for every cell this request can reach; the identity again for a text request
                std::string ve;
                row_ptr.assign((size_t) n, nullptr);
                const int64_t cells = (int64_t) mrope_host.size() / 3;
                auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
                    mrope_host[(size_t) c * 3] = (int32_t) t;
                    mrope_host[(size_t) c * 3 + 1] = (int32_t) h;
                    mrope_host[(size_t) c * 3 + 2] = (int32_t) w;
                };
                if (!geni) {
                    for (int64_t c = 0; c < cells; ++c) put(c, c, c, c);
                } else {
                    struct Img { int64_t n, nx, ny; size_t off; };
                    std::vector<Img> imgs;
                    img_rows.clear();
                    std::FILE* f = std::fopen(emb_path.c_str(), "rb");
                    if (!f) ve = "cannot open " + emb_path;
                    while (f && ve.empty()) {
                        int32_t hdr[5];
                        const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
                        if (got == 0) break;
                        if (got != 5 || hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[2] < 1 || hdr[3] < 1 ||
                            (int64_t) hdr[2] * hdr[3] != hdr[1] || hdr[4] != (int32_t) g.n_embd) {
                            ve = "bad embeddings file (expected mntq-vision records of width " +
                                 std::to_string((long long) g.n_embd) + ")";
                            break;
                        }
                        const size_t off = img_rows.size(), cnt = (size_t) hdr[1] * (size_t) hdr[4];
                        img_rows.resize(off + cnt);
                        if (std::fread(img_rows.data() + off, sizeof(float), cnt, f) != cnt) { ve = "short embeddings file"; break; }
                        imgs.push_back({hdr[1], hdr[2], hdr[3], off});
                    }
                    if (f) std::fclose(f);
                    int64_t p = 0, i = 0;
                    size_t k = 0;
                    while (ve.empty() && i < n) {
                        if (ids[(size_t) i] != kImagePad) { put(i, p, p, p); ++p; ++i; continue; }
                        if (k >= imgs.size()) { ve = "the prompt has more images than the embeddings file"; break; }
                        const Img& im = imgs[k++];
                        {   // what the conversation cache compares: a picture is its grid and its embeddings
                            const int64_t grid[3] = {im.n, im.nx, im.ny};
                            uint64_t h = fnv1a(grid, sizeof grid);
                            h = fnv1a(img_rows.data() + im.off, (size_t) im.n * (size_t) g.n_embd * sizeof(float), h);
                            req_imgs.push_back({i, h});
                        }
                        for (int64_t j = 0; j < im.n && ve.empty(); ++j)
                            if (i + j >= n || ids[(size_t) (i + j)] != kImagePad)
                                ve = "image " + std::to_string(k) + " has " + std::to_string((long long) im.n) +
                                     " rows but fewer <|image_pad|> tokens";
                        for (int64_t j = 0; j < im.n && ve.empty(); ++j) {
                            const int64_t y = j / im.nx, x = j % im.nx;
                            put(i + j, p, p + y, p + x);
                            row_ptr[(size_t) (i + j)] = img_rows.data() + im.off + (size_t) j * (size_t) g.n_embd;
                        }
                        i += im.n;
                        p += std::max(im.nx, im.ny);
                    }
                    if (ve.empty() && k != imgs.size()) ve = "the embeddings file has more images than the prompt";
                    if (ve.empty() && n > 0 && ids[(size_t) (n - 1)] == kImagePad) ve = "the prompt cannot end in an image";
                    for (int64_t c = n; ve.empty() && c < cells; ++c) put(c, p + (c - n), p + (c - n), p + (c - n));
                }
                tr("positions built", (long long) img_rows.size());
                cudaDeviceSynchronize();
                tr("device idle");
                // CUDA0's table and, with a layer split, every later stage's (each device reads its own)
                auto upload_mrope = [&]() -> bool {
                    bool ok = cudaMemcpy(d_mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t),
                                         cudaMemcpyHostToDevice) == cudaSuccess;
                    for (auto& st : stages) {
                        const strata::core::OnDevice on(st->dev);
                        cudaDeviceSynchronize();
                        ok = ok && cudaMemcpy(st->mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t),
                                              cudaMemcpyHostToDevice) == cudaSuccess;
                    }
                    return ok;
                };
                if (ve.empty() && !upload_mrope()) ve = "the image position upload failed";
                if (!ve.empty()) {
                    // leave the table as the identity so the next text request is untouched
                    for (int64_t c = 0; c < cells; ++c) put(c, c, c, c);
                    upload_mrope();
                    mrope_identity = true;
                    std::printf("ERR %s\n", ve.c_str());
                    std::fflush(stdout);
                    continue;
                }
                mrope_identity = !geni;
            }
            sp.embd_rows = geni ? row_ptr.data() : nullptr;
            if (n + max_new + 8 > o.max_context) {
                std::printf("ERR prompt (%lld tokens) + max_new (%lld) exceeds the context (%lld)\n", (long long) n,
                            (long long) max_new, (long long) o.max_context);
                continue;
            }
            bool bad = false;
            for (int64_t t : ids) bad = bad || t < 0 || t >= n_vocab;
            if (bad) { std::printf("ERR a token id is outside the vocabulary\n"); continue; }
            std::array<int64_t, 3> remote_before{};
            std::array<int64_t, 3> launches_before{};
            std::array<uint64_t, 3> compact_before{}, full_before{};
            for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0)
            {
                remote_before[(size_t) r] = remote_experts[(size_t) r].computed();
                launches_before[(size_t) r] = remote_experts[(size_t) r].launched_layers();
                compact_before[(size_t) r] = remote_experts[(size_t) r].returned_bytes();
                full_before[(size_t) r] = remote_experts[(size_t) r].full_row_bytes();
            }
            cur = ids;
            const Clock::time_point r0 = Clock::now();
            // ---- where this request starts reading: the live session, or a checkpoint, whose tokens AND pictures are
            // exactly the start of this prompt - at most n - 1 of them, the last token is always the first window
            auto starts_with = [&](const std::vector<int32_t>& pre, const std::vector<ImgKey>& pre_imgs) -> bool {
                const int64_t L = (int64_t) pre.size();
                if (L < 1 || L > n - 1) return false;
                for (int64_t i = 0; i < L; ++i)
                    if ((int32_t) ids[(size_t) i] != pre[(size_t) i]) return false;
                return imgs_below(req_imgs, L) == pre_imgs;
            };
            // the control vector for this request.  The live session and the checkpoints were read one way, so a
            // switch reads the prompt again from the start
            if (strata::kernels::cvec().loaded()) {
                const bool want = req_cvec != 0;
                if (want != cvec_cached) {
                    live_ok = false;
                    checks.clear();
                    cvec_cached = want;
                }
                strata::kernels::cvec_set_enabled(want);
            }
            int64_t resume = 0;
            bool from_live = false;
            if (o.prompt_cache > 0) {
                if (live_ok && starts_with(live, live_imgs)) { resume = (int64_t) live.size(); from_live = true; }
                for (const ConvCheckpoint& c : checks)
                    if ((int64_t) c.ids.size() > resume && starts_with(c.ids, c.imgs)) {
                        resume = (int64_t) c.ids.size();
                        from_live = false;
                    }
            }
            if (!from_live && resume > 0 && resume < req_minreuse) resume = 0;   // minreuse: not worth its restore
            // this request rewrites every cell from `resume` on, so a checkpoint past it (or not on this prompt's
            // path) no longer has its cells; the ones kept are prefixes of both the old tokens and the new
            checks.erase(std::remove_if(checks.begin(), checks.end(), [&](const ConvCheckpoint& c) {
                             return (int64_t) c.ids.size() > resume || !starts_with(c.ids, c.imgs);
                         }), checks.end());
            live_ok = false;   // until this request has finished, the session is in between
            int64_t reread_to = -1;   // STRATA_CKPT_REREAD only: read [0, reread_to) again instead of restoring
            if (resume == 0) {
                strata::core::session_zero(ss, g, nullptr, main_cs);
                cudaStreamSynchronize(main_stream);
                for (auto& st : stages) {
                    const strata::core::OnDevice on(st->dev);
                    strata::core::session_zero(st->ss, g, nullptr, (void*) st->stream);
                    cudaStreamSynchronize(st->stream);
                }
                checks.clear();
            } else if (!from_live) {
                ConvCheckpoint* c = nullptr;
                for (ConvCheckpoint& k : checks) if ((int64_t) k.ids.size() == resume) c = &k;
                if (c != nullptr) c->used = ++check_clock;   // mounting through it is the use LRU counts
                static const bool reread = std::getenv("STRATA_CKPT_REREAD") != nullptr;
                if (reread && c != nullptr) {
                    // THE CHECK OF THE CHECKPOINT: instead of restoring it, read its tokens again from position 0 in
                    // one run (below, with the prompt path's slots lent like any read) - the same chunks the request
                    // that saved it read them in, when that request started at 0.  With the VRAM expert set fixed
                    // (--adapt-swaps 0) the answer must match the restored one token for token; anything the
                    // checkpoint missed shows up as a difference.
                    strata::core::session_zero(ss, g, nullptr, main_cs);
                    cudaStreamSynchronize(main_stream);
                    for (auto& st : stages) {
                        const strata::core::OnDevice on(st->dev);
                        strata::core::session_zero(st->ss, g, nullptr, (void*) st->stream);
                        cudaStreamSynchronize(st->stream);
                    }
                    reread_to = resume;
                    std::fprintf(stderr, "mntq serve: MNTQ_CKPT_REREAD: reading %lld tokens again instead of "
                                         "restoring\n", (long long) resume);
                } else if (c == nullptr || !checkpoint_restore(*c, ss, g) || c->stage_parts.size() != stages.size() ||
                           [&] {
                               for (size_t i = 0; i < stages.size(); ++i) {
                                   const strata::core::OnDevice on(stages[i]->dev);
                                   if (!checkpoint_restore(c->stage_parts[i], stages[i]->ss, g)) return true;
                               }
                               return false;
                           }()) {
                    std::printf("ERR restoring a conversation checkpoint failed\n");
                    return 1;
                }
            }
            // KV streaming: the drafter's ring may hold cells past `resume` from a longer turn; the main layers'
            // host copies and slots are always current (every writer writes both), so they need nothing
            if (resume > 0 && reread_to <= 0) mtp.kv_restore(resume);
            // (the GGUF drafter's ring on a fresh read: positions from a previous lineage must not be
            // skipped by inject() as "already there" - stale taps draft from the wrong conversation,
            // worst on heavily quantized models; a checkpoint resume (resume > 0, same lineage) keeps it)
            if (use_dflash && (reread_to > 0 || resume == 0)) dflash.reset(0);
#if defined(STRATA_HAVE_DFLASH2)
            if (use_df2pak && !df2pak_dead) {
                // The drafter's ring for this request: rebuild the window the checkpoint resume leaves
                // un-read from the ring log when the lineage agrees (begin_request), else a cold ring
                // (the drafts are poor for the first rounds, never wrong: the verify decides). The
                // prompt read below then replays [resume, n) through df2pak.context.
                std::vector<int32_t> ids32;
                ids32.reserve(cur.size());
                for (int64_t t : cur) ids32.push_back((int32_t) t);
                bool cold = false;
                if (rtx30_ev_on())
                    evsel.begin_request((int64_t) ids32.size(), use_df2pak,
                                        !strata::core::rtx30_q4_resident_card());
                if (!df2pak.begin_request(ids32.data(), (int64_t) ids32.size(), reread_to > 0 ? 0 : resume, &cold)) {
                    std::fprintf(stderr, "mntq serve: --draft dflash2: begin_request failed (%s); ring reset\n",
                                 err.c_str());
                    df2pak.reset();
                } else if (cold) {
                    std::fprintf(stderr, "mntq serve: --draft dflash2: cold ring (a new lineage)\n");
                }
            }
#endif
            tr("request", n, geni ? 1 : 0);
            mtp.set_prompt_len(n);
            const int64_t read_from = reread_to > 0 ? 0 : resume;
            pp_total = n;
            pp_from = read_from;
            pp_t0 = r0;
            pp_next_check = reread_to > 0 ? INT64_MAX : resume + o.prompt_cache_every;
            {
                std::lock_guard<std::mutex> lk(part_mu);
                part_at.clear();
                std::fill(part_next.begin(), part_next.end(), pp_next_check);
            }
            std::printf("RESUME %lld\n", (long long) resume);   // before reading: this many prompt tokens are reused
            strata::core::progress_at("reading the prompt, from token", read_from);
            std::fflush(stdout);
            // A SHORT PART OF THE PROMPT - the new message of a chat that continues from a checkpoint, the assistant
            // header - goes through the verify windows, S tokens at a time, as decode reads them.  The batched path
            // costs ~300 ms per run however few tokens it has (it streams every expert the chunk routes to that is
            // not in VRAM over PCIe), and it borrows slots it must refill after (~180 ms); a window costs ~16 ms a
            // token, with the misses on the CPU.  Each part below is decided on its own, so a long first message is
            // read batched and its header still goes through the windows.  Picture rows need the batched path.
            // STRATA_CKPT_REREAD compares a restored checkpoint with a batched re-read, so it keeps every read batched.
            static const bool no_short = std::getenv("STRATA_CKPT_REREAD") != nullptr;
            auto windows_ok = [&](int64_t a, int64_t b) -> bool {
                // The GGUF --dflash prompt is read through windows on every read (the batched path captures
                // nothing for it); the DF2P pack's prompt taps ride the batched read instead (set_taps below).
                // A vision request's embedding rows still force the batched path.
                if (!use_dflash && (no_short || b - a > o.short_read)) return false;
                if (sp.embd_rows != nullptr)
                    for (int64_t i = a; i < b; ++i)
                        if (sp.embd_rows[i] != nullptr) return false;
                return true;
            };
            // tokens [a, b) through the windows: commit all of them, then give the draft layer their residuals
            auto read_windows = [&](int64_t a, int64_t b, std::string& e) -> bool {
                // every token is committed and the picks are discarded: no head sampling (see set_head_sampling)
                struct NoHeadSampling {
                    strata::core::Verifier& v;
                    explicit NoHeadSampling(strata::core::Verifier& x) : v(x) { v.set_head_sampling(false); }
                    ~NoHeadSampling() { v.set_head_sampling(true); }
                } no_head_sampling(ver);
                ver.set_split(o.spec_split > 0);   // prompt windows: whole unless --spec-split (the decode chooser sets its own)
                std::vector<int32_t> win((size_t) S), outw((size_t) S), nxt((size_t) S);
                for (int64_t q = a; q < b;) {
                    if (stop_req.load()) { e = "cancelled"; return false; }
                    const int T = (int) std::min<int64_t>(S, b - q);
                    for (int t = 0; t < T; ++t) {
                        win[(size_t) t] = (int32_t) cur[(size_t) (q + t)];
                        nxt[(size_t) t] = (int32_t) cur[(size_t) (q + t + 1)];
                    }
                    drive.d.layers = 0;
                    drive.d.experts = 0;
                    drive.d.failed = false;
                    if (!ver.run(T, win.data(), q, win_pool_fn, win_pool_user, outw.data(), e) || drive.d.failed) {
                        if (drive.d.failed && drive.d.fail) e = drive.d.fail;
                        return false;
                    }
                    // DFlash2: the window's own tap + commit warm the drafter's ring, so the MTP prefill is skipped.
                    if (!ver.commit(T, e) || ((!o.mtp.empty() && !use_dflash && !use_df2pak) && !mtp.prefill(ver.final_R_all(), nxt.data(), T, q, e)))
                        return false;
#if defined(STRATA_HAVE_DFLASH2)
                    if (use_df2pak && !df2pak_dead) {   // the pack taps enter the drafter's ring (the prompt read above)
                        df2pak.note_rows(win.data(), T, q);
                        if (!df2pak.context(ver.tap_dev(), T, q, e)) {
                            std::fprintf(stderr, "mntq serve: --draft dflash2: %s\n", e.c_str());
                            return false;
                        }
                    }
#endif
                    q += T;
                }
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
                std::printf("PP %lld %lld %.0f %.1f %lld\n", (long long) b, (long long) pp_total, ms,
                            ms > 0.0 ? 1000.0 * (double) (b - pp_from) / ms : 0.0, (long long) pp_from);
                strata::core::progress_beat();
                std::fflush(stdout);
                return true;
            };
            // the batched path's slots are lent just before its first run and given back (refilled) before a window
            // reads - so the windows always see the whole expert cache - or once the prompt is read
            std::vector<std::pair<int32_t, int32_t>> lent_now;
            int64_t lent_chunk = 0;   // the chunk the lent slots hold the prompt path's buffers for
            auto refill = [&](std::string& e) -> bool {
                if (lent_now.empty()) return true;
                tr("refill start", (long long) lent_now.size());
                for (const auto& [i, slot] : lent_now) {   // D-4: queued, one wait (STRATA_REFILL_BLOCKING=1: each)
                    const uint8_t* b = srcp->blob(i / g.n_expert, i % g.n_expert);
                    const int64_t nb = (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(i / g.n_expert);
                    // (an expert staged from the model file: its ring slot is reused - copied and waited for)
                    const bool blocking = refill_blocking() || !srcp->stable(i / g.n_expert, i % g.n_expert);
                    if (b == nullptr || !(blocking ? xcache.fill_slot_blocking(slot, b, e, nb)
                                                   : xcache.fill_slot_queued(slot, b, e, nb)))
                        return false;
                    host_res[(size_t) i] = slot;
                }
                if (!xcache.sync_queued(e)) return false;
                cudaMemcpy(d_res, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
                lent_now.clear();
                lent_chunk = 0;
                return true;
            };
            // lend the slots `tokens` batched prompt tokens need: the prompt path's buffers for min(chunk, tokens
            // rounded up to 256), laid out in the last of the slots it may borrow
            auto lend = [&](int64_t tokens, std::string& e) -> bool {
                if (lend_first < 0) return true;                       // its own buffers: nothing to lend
                int64_t want = request_chunk(tokens, chunk_cap);
                if (want <= 0) {
                    e = "prefill: cannot lend buffers for an empty request segment";
                    return false;
                }
                if (!lent_now.empty()) {
                    if (want <= lent_chunk) return true;
                    if (!refill(e)) return false;
                }
                int64_t slots = lend_slots(want);
                if (slots <= 0 || slots > xcache.slots() - lend_first) {
                    e = "prefill: request-sized buffers exceed the configured lend region";
                    return false;
                }
                int32_t first = std::max<int32_t>(lend_first, (int32_t) (xcache.slots() - slots));
                // The layout of the chunk: a chunk whose buffers do not fit the lent slots is read again with a
                // smaller one (nothing has been computed yet, so this is safe).
                for (;;) {
                    if (want == sp.chunk() && first == lend_first_now) break;
                    std::string rerr;
                    if (sp.relayout(want, xcache.device_slot(first), lend_bytes(first), rerr)) {
                        lend_first_now = first;
                        break;
                    }
                    if (!strata::prefill::is_allocation_failure(rerr) || want <= kMinPromptChunk) {
                        e = rerr;
                        return false;
                    }
                    want = std::max<int64_t>(kMinPromptChunk, want / 2);
                    chunk_cap = std::min(chunk_cap, want);
                    slots = lend_slots(want);
                    if (slots <= 0 || slots > xcache.slots() - lend_first) {
                        e = "prefill: request-sized buffers exceed the configured lend region";
                        return false;
                    }
                    first = std::max<int32_t>(lend_first, (int32_t) (xcache.slots() - slots));
                    std::fprintf(stderr, "mntq serve: the prompt path's buffers do not fit (%s): the chunk is %lld "
                                         "tokens now\n", rerr.c_str(), (long long) want);
                }
                for (size_t i = 0; i < host_res.size(); ++i)
                    if (host_res[i] >= first) {
                        lent_now.emplace_back((int32_t) i, host_res[i]);
                        host_res[i] = strata::core::kNotResident;
                    }
                cudaMemcpy(d_res, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
                lent_chunk = want;
                return true;
            };
            apply_pending(true);
            // per-request sampling for the verify window's head (greedy when temperature is absent)
            strata::kernels::SamplerParams req_sp;
            req_sp.greedy = req_temperature <= 0.0f;
            req_sp.temperature = req_temperature;
            req_sp.top_p = req_top_p;
            req_sp.top_k = req_top_k;
            req_sp.seed = req_seed ? req_seed
                                   : (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count();
            req_sp.min_p = std::clamp(req_min_p, 0.0f, 1.0f);
            // (-1, llama.cpp's "the whole context": the history buffer's whole window, kPenaltyWindowCap)
            req_sp.penalty_last_n = req_penalty_last_n < 0 ? INT_MAX : req_penalty_last_n;
            req_sp.penalty_repeat = req_penalty_repeat;
            req_sp.penalty_freq = req_penalty_freq;
            req_sp.penalty_present = req_penalty_present;
            req_sp.counter = 0;
            if (req_sp.greedy && std::getenv("MNTQ_DEBUG_GREEDY") != nullptr)
                std::fprintf(stderr, "mntq serve: greedy request (temperature=%g): single-token windows\n",
                             (double) req_temperature);
            ver.set_sampling(req_sp);
            drive.d.pcie_num = std::max(0, std::min(256, (int) (req_pcie_frac * 256.0 + 0.5)));
            // a layer split: CUDA0's share as asked; a later GPU keeps its own (its link) unless the request sets one
            for (int st = 0; st < split_drive.n; ++st)
                split_drive.pcie_num[st] = (st == 0 || split_same || req_pcie_frac != o.pcie_frac)
                                               ? drive.d.pcie_num : pcie_num_of(stages[(size_t) st - 1]->pcie_frac);
            // a capture taken with no PCIe share (--pcie-frac 0) has no flag-B wait or PCIe group in its graph:
            // a request asking for a share against it keeps the CPU's share instead (see Verifier::set_pcie_active)
            if (drive.d.pcie_num > 0 && !ver.pcie_active()) drive.d.pcie_num = 0;
            for (int st = 0; st < split_drive.n; ++st)
                if (split_drive.pcie_num[st] > 0 && !stage_ver(st).pcie_active()) split_drive.pcie_num[st] = 0;
            const int hist_n = std::min(req_sp.penalty_last_n, kPenaltyWindowCap);
            ver.set_history(hist_n > 0 ? d_hist : nullptr, hist_n);
            bool cancelled = false;
            tr("prompt start", n - 1);
            // The prompt is read in two parts when it has a turn boundary past `resume`: up to the last <|im_start|>
            // (the conversation so far), a checkpoint there, then the new turn's header.  The next request of the same
            // chat renders the same history - but not always the same header or the thinking of this reply - so that
            // checkpoint is the one it reuses.
            int64_t turn_at = -1;
            if (o.prompt_cache > 0 && o.turn_token >= 0)
                for (int64_t i = n - 1; i > resume; --i)
                    if (ids[(size_t) i] == o.turn_token) { turn_at = i; break; }
            // A prompt read from token 0 also stops at its FIRST turn boundary: the end of the system prompt (with
            // the tools), which every new chat of the same client shares.  That checkpoint becomes the chain's root,
            // which the retention policy pins (conv_cache.hpp), so the next new chat reads only what comes after it.
            // (PR #65, code-martin.)  Only for a system prompt of --prompt-cache-root tokens or more: a small one
            // is cheaper to read again than the extra part costs (~0.3 s).
            int64_t root_at = -1;
            if (o.prompt_cache > 0 && o.turn_token >= 0 && o.prompt_cache_root > 0 && read_from == 0)
                for (int64_t i = 1; i < turn_at; ++i)
                    if (ids[(size_t) i] == o.turn_token) {
                        if (i >= o.prompt_cache_root) root_at = i;
                        break;
                    }
#if defined(STRATA_HAVE_DFLASH2)
            if (use_df2pak && !df2pak_dead && !multi_gpu) {
                std::vector<int32_t> cur32(cur.size());
                for (size_t i = 0; i < cur.size(); ++i) cur32[i] = (int32_t) cur[i];
                sp.set_taps(df2pak.tap_layers(), read_from, 2048, df2pak_block_input);
                sp.on_taps = [&, cur32](const float* taps, int64_t rows, int64_t p0, std::string& ee) -> bool {
                    if (p0 >= 0 && p0 + rows <= (int64_t) cur32.size()) df2pak.note_rows(cur32.data() + p0, rows, p0);
                    return df2pak.context(taps, rows, p0, ee);
                };
            }
            // (the GGUF drafter, chunked-prefill priming parity with the pack: capture the taps during
            // the batched read into its pinned staging (the callback runs stream-synchronized per chunk),
            // then inject below - without it a batched prompt read leaves the ring empty and the first
            // rounds draft from nothing: early rejections and drift, worst on heavily quantized models)
            if (use_dflash && !multi_gpu) {
                sp.set_taps(dflash.target_layers(), read_from, 2048, false);
                sp.on_taps = [&](const float* taps, int64_t rows, int64_t p0, std::string& ee) -> bool {
                    const int64_t K = (int64_t) dflash.target_layers().size();
                    const int64_t N = g.n_embd;
                    for (int64_t r = 0; r < rows; ++r)
                        for (int64_t k = 0; k < K; ++k) {
                            float* dst = dflash.stage_row(p0 + r, (int) k);
                            if (cudaMemcpy(dst, taps + ((size_t) r * (size_t) K + (size_t) k) * (size_t) N,
                                           (size_t) N * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                                ee = "dflash prime: tap staging copy failed";
                                return false;
                            }
                            dflash.staged(p0 + r, (int) k);
                        }
                    return true;
                };
            }
#endif
            int64_t at = read_from;
            bool read_failed = false;
            for (const int64_t to : {reread_to, root_at, turn_at, n - 1}) {
                if (to <= at) continue;
                const bool win = windows_ok(at, to);
                // A failure here ends this request, not the engine (unless the CUDA context itself is broken):
                // the next request finds the expert cache as it was and reads its prompt with a smaller chunk.
                if (win && !refill(err)) {
                    std::printf("ERR refilling a lent slot failed: %s\n", err.c_str());
                    std::fflush(stdout);
                    if (cuda_context_broken(err)) return 1;
                    read_failed = true;
                    break;
                }
                if (!win && !lend(to - at, err)) {
                    std::printf("ERR lending the prompt path its slots failed: %s\n", err.c_str());
                    std::fflush(stdout);
                    if (cuda_context_broken(err)) return 1;
                    if (strata::prefill::is_allocation_failure(err)) {
                        chunk_cap = std::max<int64_t>(kMinPromptChunk, chunk_cap / 2);
                        std::fprintf(stderr, "mntq serve: the prompt path's buffers did not fit: the chunk is %lld "
                                             "tokens for the requests that follow\n", (long long) chunk_cap);
                    }
                    read_failed = true;
                    break;
                }
                const auto tsp = Clock::now();
                // A failure in the prompt path (an allocation, a launch) is thrown, not fatal: it ends this
                // request, and the engine lives for the next one.
                const bool sp_ok = win ? read_windows(at, to, err)
                                      : guarded([&] { return sp.run(ids.data() + at, to - at, at, err); }, err);
                if (trace) {
                    std::fprintf(stderr, "mntq trace: read %lld tokens (%s) in %.1f ms\n", (long long) (to - at),
                                 win ? "windows" : "batched",
                                 std::chrono::duration<double, std::milli>(Clock::now() - tsp).count());
                    std::fflush(stderr);
                }
                if (!sp_ok) {
                    if (!stop_req.load()) {
                        std::fprintf(stderr, "mntq serve: %s\n", err.c_str());
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        if (cuda_context_broken(err)) return 1;
                        read_failed = true;
                        break;
                    }
                    cancelled = true;   // stopped while reading the prompt: refill the lent slots below, then DONE cancel
                    break;
                }
                if (!win && use_dflash) {   // (the batched read primed the staging above: ring it now)
                    if (!dflash.inject(at, to, dflash.stream(), err)) {
                        std::fprintf(stderr, "mntq serve: %s\n", err.c_str());
                        std::printf("ERR priming the DFlash2 drafter failed\n");
                        std::fflush(stdout);
                        if (cuda_context_broken(err)) return 1;
                        read_failed = true;
                        break;
                    }
                }
                at = to;
                if ((to == turn_at || to == root_at) && !checkpoint_at(to)) {
                    std::printf("ERR saving a conversation checkpoint failed\n");
                    std::fflush(stdout);
                    continue;   // the conversation is fine, only its checkpoint is lost: the next request runs
                }
            }
#if defined(STRATA_HAVE_DFLASH2)
            if (use_df2pak || use_dflash) sp.clear_taps();
#endif
            if (read_failed) {
                // The expert cache is whole again (the lent slots hold their experts), and the next request reads
                // its prompt with a smaller chunk: the memory this request wanted is not there.
                std::string rerr;
                if (!refill(rerr)) std::fprintf(stderr, "mntq serve: the lent slots could not be refilled: %s\n", rerr.c_str());
                if (strata::prefill::is_allocation_failure(err)) {
                    chunk_cap = std::max<int64_t>(kMinPromptChunk, chunk_cap / 2);
                    std::fprintf(stderr, "mntq serve: the prompt path ran out of memory: the chunk is %lld tokens for "
                                         "the requests that follow\n", (long long) chunk_cap);
                }
                continue;   // the engine lives: the next request runs
            }
            if (!refill(err)) {
                std::printf("ERR refilling a lent slot failed: %s\n", err.c_str());
                std::fflush(stdout);
                if (cuda_context_broken(err)) return 1;
                continue;   // the experts are read again on demand: the next request runs
            }
            tr("prompt done (slots refilled)");
            const double prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
            std::printf("REUSED %lld\n", (long long) resume);   // the prompt is read; the first window comes next
            std::fflush(stdout);
            // the verify windows: the first holds the last prompt token alone
            int64_t p = n - 1;
            int32_t x = (int32_t) ids[(size_t) (n - 1)];
            std::vector<int32_t> drafts((size_t) S, 0), window((size_t) S), outv((size_t) S);
            std::vector<float> dprob((size_t) S, 0.0f);
            std::vector<int32_t> sbuf((size_t) S, 0);
            if (o.suffix_draft > 0) {
                sfx.reset();
                for (int64_t t : ids) sfx.append((int32_t) t);
            }
#if defined(STRATA_HAVE_DFLASH2)
            // DFlash2 pack: the committed window's tap rows (still in ver.tap_dev()) enter the drafter's
            // ring and the block drafts the next window from the anchor (acc accepted rows of the window
            // at pos0 committed, acc + 1 rows incl. the anchor's; anchor toks[acc] sits at pos0+acc+1).
            // A failure kills the drafter for this server (MTP drafts from here on) but never the request:
            // the rounds verify every token either way. Fills drafts[]/dprob[] (up to df2pak_maxd).
            int df2pak_ndraft = 0;
            auto df2pak_round = [&](int acc, int64_t pos0, const int32_t* toks, int32_t anchor, std::string& e) -> bool {
                if (df2pak_dead) return true;
                df2pak.note_rows(toks, acc + 1, pos0);
                int32_t dd[strata::core::Dflash2Drafter::kDrafts];
                float pp[strata::core::Dflash2Drafter::kDrafts];
                if (!df2pak.draft(ver.tap_dev(), acc + 1, pos0, anchor, dd, pp, e)) {
                    std::fprintf(stderr, "mntq serve: --draft dflash2 draft failed (%s); the MTP drafts from here\n",
                                 e.c_str());
                    df2pak_dead = true;
                    df2pak.reset();
                    if (!mtp_loaded && !o.mtp.empty()) {   // (solo pack: its MTP was never loaded - bring it up now, the fallback it always was)
                        std::string le;
                        if (ensure_mtp_loaded())
                            mtp.bind(last_st ? last_st->wt : wt, last_st ? &last_st->head : &native_head,
                                     ver.final_R_all(), le);
                    }
                    return true;
                }
                df2pak_ndraft = 0;
                for (int i = 0; i < df2pak_maxd && i < strata::core::Dflash2Drafter::kDrafts && i + 1 < (int) drafts.size(); ++i) {
                    drafts[(size_t) i] = dd[i];
                    dprob[(size_t) i] = pp[i];
                    ++df2pak_ndraft;
                }
                return true;
            };
#endif
            bool first_window = true;
            int64_t produced_n = 0, sfx_windows = 0, sfx_drafts = 0, sfx_ok = 0;
            int64_t draft_offered = 0, draft_accepted = 0;
            // (the Monitor's "where the experts live": every routed expert in GB, and the RAM tier's share)
            const double qwen_ram_gb = (double) (from_gguf ? gguf_src.resident_bytes() : strata::kernels::cpu::expert_layout().total) / 1073741824.0;
            const double qwen_all_gb = from_gguf ? (double) gguf_src.all_bytes() / 1073741824.0 : qwen_ram_gb;
            // what the session holds once this request is done: the prompt read so far, then every committed token
            std::vector<int32_t> consumed;
            consumed.reserve((size_t) (n + max_new + S));
            for (int64_t i = 0; i < n - 1; ++i) consumed.push_back((int32_t) ids[(size_t) i]);
            const char* finish = "length";
            const Clock::time_point d0 = Clock::now();
            // STRATA_DECODE_TIMING=1: where a request's decode time goes (one line per request)
            static const bool dec_timing = std::getenv("STRATA_DECODE_TIMING") != nullptr;
            struct DecSnap {
                double wait, pool, host, plan, actq, jobs, run;
                int64_t misses, entries, hits, pcie;
            };
            auto dec_snap = [&]() {
                return DecSnap{ver.ms_wait, ver.ms_pool, ver.ms_host, drive.d.ms_plan, drive.d.ms_actq, drive.d.ms_jobs,
                               drive.d.ms_run, drive.d.multi_misses, drive.d.multi_entries, drive.d.cache_hits,
                               drive.d.pcie_experts};
            };
            const DecSnap ds0 = dec_snap();
            double dt_run = 0, dt_commit = 0, dt_draft = 0;
            int64_t dec_windows = 0, dec_T = 0;
            const int64_t decode_hits0 = drive.d.cache_hits;
            const int64_t decode_look0 = drive.d.cache_hits + drive.d.cache_admitted + drive.d.cache_refused;
            const int64_t staged0 = from_gguf ? gguf_src.staged() : 0;
            const Clock::time_point stat_t0 = Clock::now();
            int64_t stat_next = 8;
            // the thinking budget: tokens of thinking left (0: not thinking, or no budget); force_end: the budget ran out
            // at the last emitted token, so the next window reads it alone and its output is replaced by think_end
            int64_t think_left = req_think_budget > 0 && req_think_end >= 0 ? req_think_budget : 0;
            bool force_end = false;
            bool window_failed = false;   // a window failed: the request ends here, the engine lives
            if (cancelled) finish = "cancel";
            while (!cancelled && produced_n < max_new) {
                int T = S_mtp;
                if (req_spec_min_p > 0.0 && !use_dflash && !use_df2pak) {
                    T = 1;
                    while (T < S_mtp && dprob[(size_t) T - 1] >= (float) req_spec_min_p) ++T;
                }
                if (first_window || force_end) T = 1;
                if (req_sp.greedy && !use_dflash && !use_df2pak) T = 1;   // greedy: single-token windows through the token path - a batched
                // verify forward flips near-ties vs the prefill/dump head (measured token 1: 's vs me)
                // DFlash2 (--dflash): the drafter proposes the whole block from the last accepted token and the
                // window verifies it.  Each row's argmax IS greedy, so the accept rule below is unchanged and a
                // greedy request still speculates (the MTP's T=1 path is bypassed).  The first window (and a forced
                // reasoning end) read their token alone - there is no committed predecessor row for the drafter's
                // ring.  A draft failure falls back to the single-token window; the request is not lost.
                if (use_dflash && !first_window && !force_end) {
                    int room = (int) std::min<int64_t>((int64_t) (S - 1), (int64_t) (o.max_context - p - 1));
                    if (o.spec_draft_n_max > 0 && room > o.spec_draft_n_max) room = o.spec_draft_n_max;  // --spec-draft-n-max
                    if (room > 0) {
                        // The per-token gate is OFF unless --spec-min-p asks for it: `draft_finish` cuts the block at
                        // the FIRST position whose selector confidence is below p_min, and that confidence is a softmax
                        // over the row's 16 candidates (typically 0.3-0.9), so the old 0.95 fallback threw the whole
                        // block away (measured: 0.48 drafts offered a round while the drafter still paid its full 8-row
                        // cost) and DFlash ran at ~non-speculative speed.  The cumulative gate (product of confidences
                        // >= --draft-conf, default 0.7 - the pack path's window rule) is applied inside draft_finish
                        // instead, so unaffordable drafts are never offered to the verifier at all.
                        const float pmin = req_spec_min_p > 0.0 ? (float) req_spec_min_p : 0.0f;
                        const int n = dflash_round(x, p, room, pmin, drafts.data(), err);
                        if (n < 0) std::fprintf(stderr, "mntq serve: dflash draft: %s\n", err.c_str());
                        T = n > 0 ? 1 + n : 1;
                    } else {
                        T = 1;
                    }
                }
#if defined(STRATA_HAVE_DFLASH2)
                // DFlash2 pack: size the window to the ready drafts by confidence (--draft-conf's
                // cumulative product, Flash2's window rule; else this request's --spec-min-p floor).
                if (use_df2pak && !df2pak_dead && !first_window && !force_end) {
                    int keep = 0;
                    double cum = 1.0;
                    while (keep < df2pak_ndraft) {
                        const double pr = dprob[(size_t) keep];
                        if (o.draft_conf > 0.0) {
                            cum *= pr;
                            if (cum < o.draft_conf) break;
                        } else if (req_spec_min_p > 0.0 && pr < (float) req_spec_min_p) {
                            break;
                        }
                        ++keep;
                    }
                    T = 1 + keep;
                }
#endif
                // Tier-2 (STRATA_RTX30_EV=1): the EV selector sizes this window from the drafts' confidences
                // by calibrated expected tokens per ms, in place of the static cuts above. Lookup may still
                // replace it below; greedy MTP stays T=1 (only the pack still speculates when greedy).
                if (rtx30_ev_on() && !first_window && !force_end && !use_dflash &&
                    (use_df2pak || !req_sp.greedy)) {
                    evsel.set_context(p);
                    const int cap = use_df2pak ? 1 + df2pak_ndraft : S_mtp;
                    T = evsel.choose_linear_T(dprob.data(), cap);
                }
                // a repeat of earlier context (prompt lookup) where the MTP's own first guess agrees: the policy takes it
                // when its expected tokens per ms, from the measured acceptance and window costs, beat the MTP window's
                bool from_sfx = false;
                int sfx_match = 0;
                if (o.suffix_draft > 0 && !first_window && !force_end && !req_sp.greedy && !use_dflash && !use_df2pak) {
                    const int k = sfx.propose(S - 1, sbuf.data());
                    sfx_match = sfx.last_match();
                    if (k > 0 && sbuf[0] == drafts[0]) {
                        const strata::spec::DraftPolicy::Pick pk = policy.choose(T, k, sfx_match);
                        if (pk.lookup) { T = pk.t; from_sfx = true; }
                    }
                }
                const bool timed_round = !first_window;
                const Clock::time_point round0 = Clock::now();
                if (p + T > o.max_context) break;
                const bool win_force = force_end;   // this window's output is replaced by the think-end token: no pack draft from it
                window[0] = x;
                for (int i = 1; i < T; ++i) window[(size_t) i] = from_sfx ? sbuf[(size_t) i - 1] : drafts[(size_t) i - 1];
                drive.d.layers = 0;
                drive.d.experts = 0;
                drive.d.failed = false;
                apply_pending_lagged();
                if (hist_n > 0 && d_hist == nullptr) {   // (the penalty-history buffer: first use only)
                    const strata::core::OnDevice on_h(hist_dev);
                    if (cudaMalloc(&d_hist, kHistSlots * sizeof(int32_t)) != cudaSuccess) {
                        std::fprintf(stderr, "mntq serve: the penalty-history allocation failed\n");
                        std::printf("ERR the penalty-history allocation failed\n");
                        std::fflush(stdout);
                        return 1;
                    }
                }
                if (hist_n > 0) {
                    // the tails the penalties count over, ONE PER ROW: the tokens the state has consumed, the
                    // fed-back head `x` (it joins `consumed` only after this window commits), then the drafts
                    // before that row - what plain decode would have counted there.  (Until 0.1.19 only row 0
                    // was staged, and the drafted rows read unwritten slots.)
                    strata::kernels::penalty_rows(consumed.data(), (int64_t) consumed.size(), window.data(), T,
                                                  hist_n, hist_stage.data());
                    const strata::core::OnDevice on_h(hist_dev);
                    cudaMemcpy(d_hist, hist_stage.data(), (size_t) T * (size_t) hist_n * sizeof(int32_t),
                               cudaMemcpyHostToDevice);
                }
                tr("window", p, T);
                // whole vs split-halves: timed per window width by `wsplit` unless --spec-split / --no-spec-split fixes it
                const bool split_win = o.spec_split < 0 ? wsplit.split(T) : o.spec_split > 0;
                ver.set_split(split_win);
                const bool measured_win = ver.has_graph(T, split_win);   // a capture window's time is not a sample
                const Clock::time_point tw0 = Clock::now();
                // A failure in the window (the graph's first use allocates, and the memory may be gone) ends this
                // request, not the engine: the next request reads its prompt again and runs.
                const bool win_ok = guarded([&] { return ver.run(T, window.data(), p, win_pool_fn, win_pool_user, outv.data(), err); }, err);
                if (win_ok && !drive.d.failed && measured_win)
                    wsplit.observe(T, split_win, std::chrono::duration<double, std::milli>(Clock::now() - tw0).count());
                if (!win_ok || drive.d.failed) {
                    const std::string why = drive.d.failed && drive.d.fail ? drive.d.fail : err;
                    std::printf("ERR %s\n", why.c_str());
                    std::fflush(stdout);
                    if (cuda_context_broken(why)) return 1;
                    window_failed = true;
                    cancelled = true;   // the session is between two windows: the next request reads it again
                    break;
                }
                int a = 0;
                while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
                if (force_end) {                       // (the budget: the answer starts here, whatever came out)
                    outv[0] = (int32_t) req_think_end;
                    force_end = false;
                    think_left = 0;
                } else if (think_left > 0) {           // (the window's tokens count against the budget, in order)
                    for (int i = 0; i <= a; ++i) {
                        if (outv[(size_t) i] == (int32_t) req_think_end) { think_left = 0; break; }
                        if (--think_left == 0) { a = i; force_end = true; break; }   // (kept up to here)
                    }
                }
                if (from_sfx) { ++sfx_windows; sfx_drafts += T - 1; sfx_ok += a; }
                const Clock::time_point tw1 = Clock::now();
                std::thread adapt_thr;   // the adaptive tier beside the commit and the draft (as in generate)
                bool adapt_ok = true;
                if (std::getenv("MNTQ_ADAPT_DEBUG") != nullptr)
                std::fprintf(stderr, "adapt check: usage=%zu rounds=%lld every=%d\n", drive.d.usage.size(),
                             (long long) rounds, o.adapt_every);
            if (!drive.d.usage.empty() && ((rounds + 1) % o.adapt_every) == 0)
                    adapt_thr = std::thread([&] { adapt_ok = adapt(); });
                if (!ver.commit(a + 1, err)) {
                    if (adapt_thr.joinable()) adapt_thr.join();
                    std::printf("ERR %s\n", err.c_str());
                    std::fflush(stdout);
                    if (cuda_context_broken(err)) return 1;
                    window_failed = true;
                    cancelled = true;   // the session is between two windows: the next request reads it again
                    break;
                }
                // the window's first a + 1 tokens are in the session now (the last output is not: it is next x)
                for (int i = 0; i <= a; ++i) consumed.push_back(window[(size_t) i]);
                draft_offered += T - 1;
                draft_accepted += a;
                first_window = false;
                bool eos = false;
                for (int i = 0; i <= a && produced_n < max_new && !eos; ++i) {
                    std::printf("T %d\n", (int) outv[(size_t) i]);
                    strata::core::progress_beat();
                    ++produced_n;
                    if (o.suffix_draft > 0) sfx.append(outv[(size_t) i]);
                    eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) outv[(size_t) i]) != o.eos_ids.end();
                }
                // (v1.1.32) live expert-tier counters for the server's Monitor, as the GLM engine's STAT lines, every 8
                // tokens: the VRAM share of the experts looked up, those the CPU computed from RAM and those read from
                // the model file (the page cache or the SSD) a token
                if (produced_n >= stat_next) {
                    stat_next = produced_n + 8;
                    const double el = std::chrono::duration<double>(Clock::now() - stat_t0).count();
                    const double nt = (double) produced_n;
                    const int64_t h = drive.d.cache_hits - decode_hits0;
                    const int64_t look = drive.d.cache_hits + drive.d.cache_admitted + drive.d.cache_refused - decode_look0;
                    const int64_t staged = from_gguf ? gguf_src.staged() - staged0 : 0;
                    std::printf("STAT tok_s=%.2f ms_tok=%.2f vram_hit=%.4f ram_fetch=%.3f disk=%.3f promo=0 "
                                "vram_used=%lld vram_slots=%lld ram_used=%lld ram_gb=%.1f vram_gb=%.1f "
                                "disk_gb=%.1f draft_acc=%lld draft_off=%lld\n",
                                nt / std::max(1e-9, el), 1000.0 * el / nt, (double) h / (double) std::max<int64_t>(1, look),
                                (double) std::max<int64_t>(0, look - h - staged) / nt, (double) staged / nt,
                                (long long) xcache.resident(), (long long) xcache.slots(),
                                (long long) (from_gguf ? gguf_src.resident_blobs()
                                                       : (int64_t) g.n_layers * g.n_expert - xcache.resident()),
                                (double) (from_gguf ? gguf_src.resident_bytes() : strata::kernels::cpu::expert_layout().total) /
                                    1073741824.0,
                                (double) xcache.bytes() / 1073741824.0,
                                std::max(0.0, qwen_all_gb - (double) xcache.bytes() / 1073741824.0 - qwen_ram_gb),
                                (long long) draft_accepted, (long long) draft_offered);
                }
                std::fflush(stdout);
                ++rounds;
                const Clock::time_point tw2 = Clock::now();
                // Greedy: every window is T=1 (above), so the drafts would be computed and thrown away every
                // round (measured 1.66 ms/token at --mtp-max-t 2 on Qwopus) - skip the draft, as the repl loop does.
                // DFlash2: the next round's draft already ran at the top of the loop (the window's own commit
                // injects the kept rows into the drafter's ring), so there is nothing left to draft here.
#if defined(STRATA_HAVE_DFLASH2)
                const bool drafted = (use_df2pak && !df2pak_dead) ? (win_force || eos || produced_n >= max_new
                                        ? true : df2pak_round(a, p, outv.data(), outv[(size_t) a], err))
                                    : use_dflash ? true
                                    : eos || produced_n >= max_new || req_sp.greedy ||
                                      draft_after_commit(T, outv.data(), p, a, drafts.data(), dprob.data(),
                                                         (float) req_spec_min_p, err);
#else
                const bool drafted = use_dflash ? true
                                    : eos || produced_n >= max_new || req_sp.greedy ||
                                      draft_after_commit(T, outv.data(), p, a, drafts.data(), dprob.data(),
                                                         (float) req_spec_min_p, err);
#endif
                {
                    const Clock::time_point tw3 = Clock::now();
                    auto msd = [](Clock::time_point a0, Clock::time_point b0) { return std::chrono::duration<double, std::milli>(b0 - a0).count(); };
                    dt_run += msd(tw0, tw1); dt_commit += msd(tw1, tw2); dt_draft += msd(tw2, tw3);
                    ++dec_windows; dec_T += T;
                }
                if (adapt_thr.joinable()) adapt_thr.join();
                if (!adapt_ok) {
                    std::printf("ERR an adaptive refill failed\n");
                    return 1;
                }
                if (!drafted) {
                    std::printf("ERR %s\n", err.c_str());
                    return 1;
                }
                if (timed_round && !eos)
                    policy.observe(from_sfx, T, a, sfx_match,
                                   std::chrono::duration<double, std::milli>(Clock::now() - round0).count());
                if (rtx30_ev_on() && timed_round && !eos && !from_sfx)
                    evsel.observe(T, std::chrono::duration<double, std::milli>(Clock::now() - round0).count(), a);
                if (eos) { finish = "stop"; break; }
                if (stop_req.load()) { finish = "cancel"; break; }
                x = outv[(size_t) a];
                p += a + 1;
            }
            const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
            if (dec_timing && dec_windows > 0) {
                const DecSnap d1 = dec_snap();
                const double w = (double) dec_windows, L = (double) g.n_layers;
                std::fprintf(stderr, "mntq decode timing: %lld windows, avg T %.2f, %.2f tokens/window, %.2f ms/window = "
                                     "verify %.2f (GPU-reach wait %.2f + per-layer host %.2f [plan %.2f actq %.2f jobs %.2f "
                                     "CPU %.2f] + stage %.2f) + commit/emit %.2f + draft %.2f; per layer-window: CPU experts "
                                     "%.2f (%.2f entries), VRAM hits %.2f, PCIe %.2f\n",
                             (long long) dec_windows, dec_T / w, produced_n / w, decode_ms / w, dt_run / w,
                             (d1.wait - ds0.wait) / w, (d1.pool - ds0.pool) / w, (d1.plan - ds0.plan) / w,
                             (d1.actq - ds0.actq) / w, (d1.jobs - ds0.jobs) / w, (d1.run - ds0.run) / w,
                             (d1.host - ds0.host) / w, dt_commit / w, dt_draft / w, (d1.misses - ds0.misses) / (w * L),
                             (d1.entries - ds0.entries) / (w * L), (d1.hits - ds0.hits) / (w * L), (d1.pcie - ds0.pcie) / (w * L));
                const std::string pr = ver.profile_report();
                if (!pr.empty()) std::fprintf(stderr, "mntq decode GPU stages (ms/window):%s\n", pr.c_str());
                if (const std::string wtxt = wsplit.text(); !wtxt.empty())
                    std::fprintf(stderr, "mntq window split: %s\n", wtxt.c_str());
            }
            if (!cancelled) {
                // a prompt stopped halfway leaves the session somewhere between two chunks: nothing to continue from
                // (the checkpoints taken while reading it are still good)
                live.swap(consumed);
                live_imgs = imgs_below(req_imgs, (int64_t) live.size());
                live_ok = o.prompt_cache > 0;
            }
            if (window_failed) continue;   // the ERR was reported: the engine lives, the next request runs
            static const bool state_hash = std::getenv("STRATA_STATE_HASH") != nullptr;
            if (state_hash && live_ok) {
                // DEBUG: a fingerprint of every part of the session over the positions it holds ([0, L)), and
                // separately of what lies past them in the last KV page (stale cells, fine unless something reads them)
                cudaDeviceSynchronize();
                const int64_t L = (int64_t) live.size();
                const strata::kernels::QsaShapes qs = [&] {
                    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
                    s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_dim = g.idx_key_dim;
                    return s;
                }();
                auto hash_dev = [&](const void* p, size_t bytes, uint64_t h) {
                    std::vector<uint8_t> b(bytes);
                    if (bytes) cudaMemcpy(b.data(), p, bytes, cudaMemcpyDefault);   // VRAM or a streamed host copy
                    return fnv1a(b.data(), b.size(), h);
                };
                // the cells [c0, c1) of one int8 K or V pool ([page][kv_head][page_size][head_dim]), bytes per value `w`
                auto hash_cells = [&](const void* pool, int64_t per_cell, int64_t c0, int64_t c1, uint64_t h) {
                    const int64_t ps = qs.page_size;
                    for (int64_t pg = c0 / ps; pg * ps < c1; ++pg)
                        for (int64_t hd = 0; hd < qs.n_head_kv; ++hd) {
                            const int64_t a = std::max(c0, pg * ps) - pg * ps, e = std::min(c1, (pg + 1) * ps) - pg * ps;
                            const size_t off = (size_t) (((pg * qs.n_head_kv + hd) * ps + a) * per_cell);
                            h = hash_dev((const uint8_t*) pool + off, (size_t) ((e - a) * per_cell), h);
                        }
                    return h;
                };
                const ConvStateSizes z = conv_state_sizes(g);
                uint64_t h_gdn = hash_dev(ss.gdn_state, z.gdn, 1469598103934665603ull);
                if (std::getenv("STRATA_STATE_HASH_GDN") != nullptr) {   // per GDN layer: which one differs first
                    const size_t per = z.gdn / (size_t) g.n_gdn_layers();
                    std::string s;
                    char b[8];
                    for (int64_t i = 0; i < g.n_gdn_layers(); ++i) {
                        std::snprintf(b, sizeof(b), "%04llx ", (unsigned long long) (hash_dev((const uint8_t*) ss.gdn_state + i * per, per, 1469598103934665603ull) & 0xffff));
                        s += b;
                    }
                    std::fprintf(stderr, "mntq serve: STATE_HASH_GDN %s\n", s.c_str());
                }
                uint64_t h_ple = hash_dev(ss.ple_hist, z.ple, 1469598103934665603ull);
                uint64_t h_tail = 1469598103934665603ull, h_pool = h_tail, h_kv = h_tail, h_stale = h_tail;
                const int64_t kvb = qs.head_dim, scb = (qs.head_dim / 64) * 2;
                // a state's K/V arrays and their bytes per (cell, head) row: the host copy when it has one
                auto kv_arrays = [&](const strata::core::QsaState& st) {
                    const bool h = st.kv_mode != 0;
                    std::vector<std::pair<const void*, int64_t>> a;
                    if (st.kv_q4) {
                        const int64_t q4b = (int64_t) strata::kernels::kv_q4_bytes_per_head((int) qs.head_dim);
                        a = {{h ? st.host.k_q4 : st.k_q4, q4b}, {h ? st.host.v_q4 : st.v_q4, q4b}};
                    } else if (st.kv_hybrid) {
                        const int64_t q4b = (int64_t) strata::kernels::kv_q4_bytes_per_head((int) qs.head_dim);
                        a = {{h ? st.host.k_q : st.k_q, kvb}, {h ? st.host.v_q4 : st.v_q4, q4b},
                             {h ? st.host.k_scale : st.k_scale, scb}};
                    } else {
                        a = {{h ? st.host.k_q : st.k_q, kvb}, {h ? st.host.v_q : st.v_q, kvb},
                             {h ? st.host.k_scale : st.k_scale, scb}, {h ? st.host.v_scale : st.v_scale, scb}};
                    }
                    return a;
                };
                const int64_t end_cell = std::min<int64_t>(((L + qs.page_size - 1) / qs.page_size) * qs.page_size,
                                                           ss.qsa_states[0].max_cells);
                for (int64_t i = 0; i < g.n_qsa_layers(); ++i) {
                    const strata::core::QsaState& st = ss.qsa_states[i];
                    h_tail = hash_dev(st.idx_tail, z.tail, h_tail);
                    h_pool = hash_dev(st.idx_pooled, (size_t) (L / qs.idx_block) * qs.idx_dim * 4, h_pool);
                    // KV streaming: the host copy is the identity layout and holds every cell
                    for (const auto& [pool, w] : kv_arrays(st)) {
                        h_kv = hash_cells(pool, w, 0, L, h_kv);
                        h_stale = hash_cells(pool, w, L, end_cell, h_stale);
                    }
                }
                const strata::core::QsaState& ms = mtp.kv_state();
                uint64_t h_mtp = 1469598103934665603ull;
                const int64_t mL = std::min<int64_t>(L, ms.max_cells);
                for (const auto& [pool, w] : kv_arrays(ms))
                    if (pool != nullptr) h_mtp = hash_cells(pool, w, 0, mL, h_mtp);
                std::fprintf(stderr, "mntq serve: STATE_HASH L=%lld gdn=%016llx ple=%016llx tail=%016llx pooled=%016llx "
                                     "kv=%016llx mtp=%016llx stale=%016llx ple_prev=%d,%d\n", (long long) L,
                             (unsigned long long) h_gdn, (unsigned long long) h_ple, (unsigned long long) h_tail,
                             (unsigned long long) h_pool, (unsigned long long) h_kv, (unsigned long long) h_mtp,
                             (unsigned long long) h_stale, ss.ple_prev[0], ss.ple_prev[1]);
            }
            const int64_t req_hits = drive.d.cache_hits - decode_hits0;
            const int64_t req_look = (drive.d.cache_hits + drive.d.cache_admitted + drive.d.cache_refused) - decode_look0;
            // DONE <generated> <prompt> <prompt ms> <decode ms> <finish> <drafts accepted> <drafts offered> <reused> [hits] [lookups]
            std::printf("DONE %lld %lld %.1f %.1f %s %lld %lld %lld %lld %lld\n", (long long) produced_n, (long long) n, prompt_ms,
                        decode_ms, finish, (long long) draft_accepted, (long long) draft_offered, (long long) resume,
                        (long long) req_hits, (long long) req_look);
            std::fflush(stdout);
            if (drive.routing != nullptr) std::fflush(drive.routing);   // the routing trace survives a crash and is watchable mid-session
            const int64_t fresh = n - resume;
            std::fprintf(stderr, "mntq serve: prompt %lld tokens = %lld reused + %lld read in %.0f ms (%.1f tok/s), "
                                 "%lld generated in %.0f ms (%.1f tok/s), drafts accepted %lld of %lld, %zu checkpoints%s\n",
                         (long long) n, (long long) resume, (long long) fresh, prompt_ms,
                         prompt_ms > 0 ? 1000.0 * fresh / prompt_ms : 0.0, (long long) produced_n, decode_ms,
                         decode_ms > 0 ? 1000.0 * produced_n / decode_ms : 0.0, (long long) draft_accepted,
                         (long long) draft_offered, checks.size(), cancelled ? " (cancelled)" : "");
            // the VRAM share of the experts the pool looked up while decoding; experts it sent over PCIe for the GPU
            // to read (--pcie-frac) are in neither count
            if (req_look > 0) {
                std::fprintf(stderr, "mntq serve: decode expert cache hit rate: %.1f%% (%lld hits / %lld lookups)\n",
                             100.0 * (double) req_hits / (double) req_look,
                             (long long) req_hits, (long long) req_look);
            }
            // STRATA_SPLIT_TIMING: where each verify stage's host time went, cumulative per window since the start
            // (waiting for its GPU to ring a layer, the CPU pool and plan per layer, staging the window)
            if (static const bool st_timing = std::getenv("STRATA_SPLIT_TIMING") != nullptr; st_timing)
                for (int st = 0; st < n_stages; ++st) {
                    const strata::core::Verifier& v = stage_ver(st);
                    const double w = v.windows > 0 ? (double) v.windows : 1.0;
                    std::fprintf(stderr, "mntq serve: stage %d: %lld windows; per window: wait for the GPU %.3f ms, "
                                         "pool + plan %.3f ms, host staging %.3f ms, commit %.3f ms\n", st,
                                 (long long) v.windows, v.ms_wait / w, v.ms_pool / w, v.ms_host / w, v.ms_commit / w);
                }
            if (g.n_qsa_layers() > 0 && ss.qsa_states[0].kv_mode == 1) {
                // KV streaming, cumulative over the process: blocks the selections named vs blocks read from RAM
                uint64_t miss = 0, look = 0;
                bool over = false;
                for (int64_t i = 0; i < g.n_qsa_layers(); ++i) {
                    const strata::kernels::KvStreamCounters c = strata::kernels::kv_stream_counters(ss.qsa_states[i].map);
                    miss += c.misses; look += c.lookups; over = over || c.overflow;
                }
                std::fprintf(stderr, "mntq serve: KV streaming: %.2f%% of %llu block reads hit VRAM, %.1f MiB read "
                                     "from RAM%s\n", look ? 100.0 * (double) (look - miss) / (double) look : 100.0,
                             (unsigned long long) look, (double) miss * 4224.0 / 1048576.0,
                             over ? " - OVERFLOW (too few resident cells)" : "");
            }
            if (sfx_windows > 0)
                std::fprintf(stderr, "mntq serve: suffix drafts: %lld windows, %lld of %lld drafts accepted\n",
                             (long long) sfx_windows, (long long) sfx_ok, (long long) sfx_drafts);
            for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0)
                std::fprintf(stderr, "mntq serve: CUDA%d: %lld expert entries, %lld active layer launches, %.1f MiB returned "
                                     "(%.1f MiB with full rows) in this request; host %.0f ms staging+launching, %.0f ms "
                                     "waiting for it (since start)\n", r + 1,
                             (long long) (remote_experts[(size_t) r].computed() - remote_before[(size_t) r]),
                             (long long) (remote_experts[(size_t) r].launched_layers() - launches_before[(size_t) r]),
                             (double) (remote_experts[(size_t) r].returned_bytes() - compact_before[(size_t) r]) / 1048576.0,
                             (double) (remote_experts[(size_t) r].full_row_bytes() - full_before[(size_t) r]) / 1048576.0,
                             remote_experts[(size_t) r].ms_begin(), remote_experts[(size_t) r].ms_wait());
        }
        return 0;
    }

    // ---- plan v0.3 P5: the prompt's conditioning positions [0, n_prompt - 1) in batched chunks.  The token loop
    // then starts at the last prompt position, whose prediction is the first generated token.
    int64_t pos_start = 0;
    int64_t spec_pos = 0;   // plan v0.3 P6: where the speculative loop starts (0 = not used)
    strata::prefill::Prefill prefill;
    strata::prefill::Qwen35MoePrefill qprefill;   // qwen35moe's own chunk path (see `qm_prompt`)
    double prefill_batched_ms = 0;
    std::FILE* final_r = o.dump_final_r.empty() ? nullptr : std::fopen(o.dump_final_r.c_str(), "wb");
    std::vector<float> final_r_host(final_r ? (size_t) (g.residual_streams() * g.n_embd) : 0);
    std::vector<std::pair<int32_t, int32_t>> lent;     // (residency index, slot) lent to the prompt path
    // DFlash2 (Qwen): the block-diffusion drafter for the CLI/--repl decode.  It reads the target's own head and
    // token embedding (--native-head-gguf + a --native pack), and the verify window taps each committed row into
    // its ring (src/core/verify.cpp; `ver.set_dflash` is called just before `ver.init` below).  A load/bind failure
    // falls back to MTP.  The prompt is read through the verify windows (a batched read captures no hidden states),
    // so `n_batched` is 0 for the GGUF drafter. (The DF2P pack below primes from the batched read's taps.)
    strata::core::GlmDflash dflash;
    bool use_dflash = false;
    strata::core::WSlot dflash_head;
    const uint8_t* dflash_emb = nullptr;
    int dflash_emb_type = -1;
    std::vector<int32_t> dfl_out;
    if (!o.dflash_taps.empty()) dflash.set_tap_override(o.dflash_taps);
    if (!o.dflash.empty()) {
        const strata::core::NativeEmbed* ne = strata::core::native_embed();
        const char* vle0 = std::getenv("MNTQ_VER_LE");
        if (!native_head.loaded() || ne == nullptr) {
            std::fprintf(stderr, "mntq generate: --dflash needs --native-head-gguf and a --native pack; using MTP\n");
        } else if (vle0 != nullptr) {
            std::fprintf(stderr, "mntq generate: --dflash is off under MNTQ_VER_LE; using MTP\n");
        } else if (!dflash.load(o.dflash, 0, err) ||
                   !dflash.bind((int) g.n_embd, (int) n_vocab, (int) g.n_layers, err)) {
            std::fprintf(stderr, "mntq generate: --dflash: %s; using MTP\n", err.c_str());
        } else {
            dflash_head = strata::core::WSlot{nullptr, native_head.type(), native_head.weights(), g.n_embd, n_vocab};
            dflash_emb = ne->host();
            dflash_emb_type = ne->type();
            use_dflash = true;
            std::fprintf(stderr, "mntq generate: DFlash2 drafter: %s\n", dflash.describe().c_str());
        }
    }
    bool use_df2pak = false;  // defined in the DF2P block below (declared here for builds without the kernels)
    bool df2pak_dead = false;   // likewise (a mid-request draft failure: the MTP drafts from here on)
    const bool df2_solo = o.draft == "dflash2" && o.draft_fallback != "mtp";  // likewise
    int df2pak_maxd = 0;   // likewise (drafts a round offers, set at bind time below)
#if defined(STRATA_HAVE_DFLASH2)
    // DFlash2 pack (--draft dflash2): Flash2's DF2P block drafter (core/dflash2.hpp). Loaded before the
    // prompt read so the tap layers are known when the verifier is set up below; bound after ver.init
    // (it needs the native head). The prompt reads batched like any other (Prefill's taps prime the ring
    // per chunk); qwen35moe's own chunk path has no taps and still reads through the windows.
    // --draft-fallback none (the default, Flash2's rule) loads no MTP layer and a drafter that cannot
    // start is an error; mtp keeps the MTP fallback.
    strata::core::Dflash2Drafter df2pak;
    bool df2pak_block_input = false;
    if (o.draft == "dflash2") {
        std::string why;
        const strata::core::tap_plan::Style style =
            !o.draft_tap.empty() ? (o.draft_tap == "output" ? strata::core::tap_plan::Style::Output
                                                            : strata::core::tap_plan::Style::BlockInput)
                                 : strata::core::tap_plan::Style::Output;  // resolved below, once loaded
        if (std::getenv("MNTQ_VER_LE") != nullptr) {
            why = "off under MNTQ_VER_LE";
        } else if (!df2pak.load(o.draft_model, 0, err)) {
            why = err;
        } else if (df2pak.n_embd() != (int) g.n_embd) {
            why = "pack hidden=" + std::to_string(df2pak.n_embd()) + " does not match target n_embd=" +
                  std::to_string(g.n_embd);
        } else {
            const strata::core::tap_plan::Style st =
                o.draft_tap.empty() ? strata::core::tap_plan::resolve_default(df2pak.pack_tap(), df2pak.pack_source(),
                                                                                (int) g.n_embd, (int) g.n_layers)
                                    : style;
            df2pak_block_input = st == strata::core::tap_plan::Style::BlockInput;
            for (int tl : df2pak.tap_layers())
                if (!strata::core::tap_plan::requested_ok(tl, (int) g.n_layers)) {
                    why = "pack tap layer " + std::to_string(tl) + " out of range for this trunk";
                    break;
                }
            if (why.empty()) {
                use_df2pak = true;
                std::fprintf(stderr, "mntq generate: DFlash2 pack drafter: %s (tap %s, layers", o.draft_model.c_str(),
                             strata::core::tap_plan::style_name(st));
                for (int tl : df2pak.tap_layers()) std::fprintf(stderr, " %d", tl);
                std::fprintf(stderr, ", %.0f MiB)\n", (double) df2pak.vram_bytes() / 1048576.0);
            }
        }
        if (!why.empty()) {
            if (df2_solo) {
                std::fprintf(stderr, "mntq generate: --draft dflash2: %s. DFlash2 is the only drafter here "
                                     "(--draft-fallback none), so the run ends here\n",
                             why.c_str());
                return 1;
            }
            std::fprintf(stderr, "mntq generate: --draft dflash2: %s; using MTP\n", why.c_str());
        }
    }
#endif
    // The DF2P pack reads its prompt batched too: Prefill captures the taps during the chunked read
    // (set_taps below), so only the GGUF --dflash path (and qwen35moe's own chunk path, which has no taps)
    // still reads through the verify windows.
    const int64_t n_batched = (use_dflash || (use_df2pak && qm_prompt)) ? 0
        : (o.prefill_until > 0 && o.prefill_until < n_prompt - 1) ? o.prefill_until : n_prompt - 1;
    bool df2_batched_primed = false;   // the batched read primed the pack drafter's ring (the tail read must not reset it)
    bool spec_go = false;   // the speculative loop runs (spec_pos can be 0: a native pack's prompt read by windows)
    if (o.prefill_chunk > 0 && n_prompt > 1 && n_batched > 0) {
        void* borrow = nullptr;
        uint64_t borrow_bytes = 0;
        if (qm_prompt) {
            // qwen35moe's own chunk path allocates its arena (it borrows no cache slots: it is not `Prefill`'s
            // layout, so a lent region could not be handed to it).
            std::fprintf(stderr, "mntq generate: qwen35moe prompt path: its own buffers, %lld MiB for %lld-token "
                                 "chunks\n", (long long) prompt_path_mib(o.prefill_chunk), (long long) o.prefill_chunk);
        } else if (!o.no_prefill_borrow && !host_res.empty() && d_res != nullptr) {
            int64_t chunk = o.prefill_chunk;
            int64_t k = plan_lend(chunk);             // auto: the largest chunk that fits; fixed: halved to fit
            const int64_t request_sized = request_chunk(n_batched, chunk);
            if (k > 0 && request_sized < chunk) {                     // no bigger than this prompt segment needs
                chunk = request_sized;
                k = lend_slots(chunk);
                if (k + 128 > xcache.slots()) k = 0;
                if (!o.prefill_auto) o.prefill_chunk = chunk;
            }
            if (o.prefill_auto) {
                o.prefill_chunk = k > 0 ? chunk : request_chunk(n_batched, 1024);
                std::fprintf(stderr, "mntq generate: prompt chunk auto: %lld tokens\n", (long long) o.prefill_chunk);
            } else if (chunk != o.prefill_chunk) {
                k = 0;                                 // a fixed chunk that does not fit: its own buffers, as before
            }
            const int64_t blob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
            if (k > 0) {   // the lent slots are refilled after the prompt
                const int32_t first = (int32_t) (xcache.slots() - k);
                for (size_t i = 0; i < host_res.size(); ++i)
                    if (host_res[i] >= first) {
                        lent.emplace_back((int32_t) i, host_res[i]);
                        host_res[i] = strata::core::kNotResident;
                    }
                cudaMemcpy(d_res, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
                borrow = xcache.device_slot(first);
                borrow_bytes = xcache.slot_offsets() ? (uint64_t) (xcache.bytes() - (int64_t) xcache.slot_offsets()[first])
                                                     : (uint64_t) k * (uint64_t) blob;
                std::fprintf(stderr, "mntq generate: prompt path borrows %lld cache slots (%.2f GiB)\n", (long long) k,
                             (double) borrow_bytes / 1073741824.0);
            }
        }
        if (!qm_prompt && borrow == nullptr)
            std::fprintf(stderr, "mntq generate: prompt path allocates its own buffers (no cache slots to borrow)\n");
        const bool inited =
            qm_prompt
                ? qprefill.init(wt, g, ss, srcp, o.expert_cache > 0 ? &xcache : nullptr,
                                host_res.empty() ? nullptr : host_res.data(), o.prefill_chunk, main_cs, err, &pool)
                : prefill.init(wt, g, ss, srcp, o.expert_cache > 0 ? &xcache : nullptr,
                               host_res.empty() ? nullptr : host_res.data(), o.prefill_chunk, main_cs, err, borrow,
                               borrow_bytes);
        if (!inited) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
        // The MTP draft layer's hook: cell i pairs R_i with the token at i + 1 (every such token is in the
        // prompt).  qwen35moe's drafter is fed the chunk's rows directly (`mtp.prefill`, the way its verify
        // windows feed it): `draft_kv` relayouts the G2 artifact's shared K/V and is not this model's.
        std::function<bool(const float*, int64_t, int64_t, std::string&)> mtp_chunk;
        if (!o.mtp.empty() && !use_dflash && !(use_df2pak && df2_solo)) {
            if (!ensure_mtp_loaded() || !mtp.bind(wt, &native_head, nullptr, err)) {
                std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
                return 1;
            }
            mtp_chunk = [&](const float* R_rows, int64_t T, int64_t p0, std::string& e) -> bool {
                std::vector<int32_t> nxt((size_t) T);
                for (int64_t t = 0; t < T; ++t) nxt[(size_t) t] = (int32_t) o.tokens[(size_t) (p0 + t + 1)];
                if (qm_prompt) return mtp.prefill(R_rows, nxt.data(), T, p0, e);
                if (prefill.draft_kv(mtp, R_rows, nxt.data(), T, p0, e)) return true;   // E-9
                return e.empty() && mtp.prefill(R_rows, nxt.data(), T, p0, e);
            };
        }
        auto& chunk_hook = qm_prompt ? qprefill.on_chunk : prefill.on_chunk;
        chunk_hook = mtp_chunk;   // (empty without --mtp, as before)
        if (dump != nullptr) {
            chunk_hook = [&, mtp_chunk](const float* R_rows, int64_t T, int64_t p0, std::string& e) -> bool {
                return dump_prompt_rows(R_rows, T, p0, e) && (!mtp_chunk || mtp_chunk(R_rows, T, p0, e));
            };
        }
#if defined(STRATA_HAVE_DFLASH2)
        if (use_df2pak && !qm_prompt) {
            df2pak.reset();
            std::vector<int32_t> tok32(o.tokens.size());
            for (size_t i = 0; i < o.tokens.size(); ++i) tok32[i] = (int32_t) o.tokens[i];
            prefill.set_taps(df2pak.tap_layers(), 0, 2048, df2pak_block_input);
            prefill.on_taps = [&, tok32](const float* taps, int64_t rows, int64_t p0, std::string& e) -> bool {
                if (p0 >= 0 && p0 + rows <= (int64_t) tok32.size()) df2pak.note_rows(tok32.data() + p0, rows, p0);
                return df2pak.context(taps, rows, p0, e);
            };
        }
#endif
        const Clock::time_point tp0 = Clock::now();
        const bool ran = qm_prompt ? qprefill.run(o.tokens.data(), n_batched, 0, err)
                                   : prefill.run(o.tokens.data(), n_batched, 0, err);
#if defined(STRATA_HAVE_DFLASH2)
        if (use_df2pak && !qm_prompt) {
            prefill.clear_taps();
            if (ran) df2_batched_primed = true;
        }
#endif
        if (!ran) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
        // refill the lent slots from the arena and give them back to the decode tier
        if (!lent.empty()) {
            const Clock::time_point tr = Clock::now();
            for (const auto& [i, slot] : lent) {   // D-4: queued, one wait (STRATA_REFILL_BLOCKING=1: each)
                const uint8_t* b = srcp->blob(i / g.n_expert, i % g.n_expert);
                const int64_t nb = (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(i / g.n_expert);
                const bool blocking = refill_blocking() || !srcp->stable(i / g.n_expert, i % g.n_expert);
                if (b == nullptr || !(blocking ? xcache.fill_slot_blocking(slot, b, err, nb)
                                               : xcache.fill_slot_queued(slot, b, err, nb))) {
                    std::fprintf(stderr, "mntq generate: refilling a lent slot failed: %s\n", err.c_str());
                    return 1;
                }
                host_res[(size_t) i] = slot;
            }
            if (!xcache.sync_queued(err)) {
                std::fprintf(stderr, "mntq generate: refilling the lent slots failed: %s\n", err.c_str());
                return 1;
            }
            cudaMemcpy(d_res, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            std::fprintf(stderr, "mntq generate: %zu lent slots refilled in %.1f ms\n", lent.size(),
                         std::chrono::duration<double, std::milli>(Clock::now() - tr).count());
        }
        prefill_batched_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
        prefill_ms += prefill_batched_ms;
        pos_start = n_batched;
        tok = o.tokens[(size_t) pos_start];
        // the PLE window of the token path: the two tokens before `pos_start`
        ss.ple_prev[0] = pos_start >= 2 ? (int32_t) o.tokens[(size_t) (pos_start - 2)] : -1;
        ss.ple_prev[1] = pos_start >= 1 ? (int32_t) o.tokens[(size_t) (pos_start - 1)] : -1;
        if (qm_prompt) {
            const strata::prefill::Qwen35MoePrefillStats& qs = qprefill.stats();
            std::fprintf(stderr, "mntq generate: prefill %lld tokens in %lld chunks, %.1f ms (%.1f tok/s)\n",
                         (long long) qs.tokens, (long long) qs.chunks, qs.ms_total,
                         qs.ms_total > 0 ? 1000.0 * (double) qs.tokens / qs.ms_total : 0.0);
        } else {
            const strata::prefill::PrefillStats& ps = prefill.stats();
            std::fprintf(stderr, "mntq generate: prefill %lld tokens in %lld chunks, %.1f ms (%.1f tok/s); experts "
                                 "streamed %lld (%lld by DMA, host %.1f ms), resident %lld; PLE %.1f ms\n",
                         (long long) ps.tokens, (long long) ps.chunks, ps.ms_total,
                         ps.ms_total > 0 ? 1000.0 * (double) ps.tokens / ps.ms_total : 0.0,
                         (long long) ps.experts_streamed, (long long) ps.experts_dma, ps.ms_experts_host,
                         (long long) ps.experts_resident, ps.ms_ple);
        }
    }

    for (int64_t pos = pos_start;; ++pos) {
        // plan v0.3 P6: a native pack's last prompt token is the first verify window (T = 1)
        if (native_pack) { spec_pos = pos; spec_go = true; break; }
        if (pos >= o.max_context) {
            std::fprintf(stderr, "mntq generate: ran out of context at position %lld\n", (long long) pos);
            return 2;
        }
        // **THE TOKEN TIMER STARTS HERE, BEFORE ANY OF THE TOKEN'S WORK (A7).**  It used to start after
        // `put_input`/`embed_row`, which excluded the embedding and the PLE window advance from the reported
        // rate, and it stopped before the NaN scan, the logits dump and the sampler.  The published tok/s
        // figure is a WALL-CLOCK rate: everything one token costs, PLE advance to sampled id.  A rate that
        // excludes real per-token work is not a rate anyone can plan against.
        const Clock::time_point t0 = Clock::now();
        // **THE PLE'S TOKEN WINDOW ADVANCES HERE, ONCE PER TOKEN, AND `ple_stage_token` RUNS OUTSIDE THE
        // CAPTURE.**  Both are the driver's job: `ngram_rows` is a host hash over the last three tokens and the
        // table gather is a host read, so either one inside a captured graph would run once at capture time and
        // replay forever.  `ple_prev` is OLDEST FIRST and `-1` means "no predecessor", which `ngram_rows`
        // treats as the EOS cut - a sequence boundary.
        ss.ple_token = (int32_t) tok;
        Clock::time_point tp = Clock::now();
        // Plan v0.3 P2: the 16 SSD reads start here and complete while the embedding is staged; `ms_ple` is
        // the issue plus the time still spent WAITING afterwards, i.e. the part the embedding did not hide.
        if (ss.ple.ready() && !strata::core::ple_issue_token(ss.ple, err)) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
        {
            const Clock::time_point n = Clock::now();
            ms_ple += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }
        if (!put_input(tok, pos)) return 1;
        {
            const Clock::time_point n = Clock::now();
            ms_embed += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }
        if (ss.ple.ready() && !strata::core::ple_finish_token(ss.ple, token_stream, err)) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
        {
            const Clock::time_point n = Clock::now();
            ms_ple += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }

        if (pos % 256 == 0 || pos + 1 >= n_prompt - 1)
            std::fprintf(stderr, "mntq generate: position %lld, token %lld%s\n", (long long) pos, (long long) tok,
                         pos < n_prompt ? " (prompt)" : "");
        // **`d.layers` IS THE BLOB'S LAYER AXIS, NOT A COUNTER.**  The adapter uses it to index
        // `experts.bin` as `layer * n_expert + expert`, so it MUST restart at 0 for every token.  Leaving it
        // running across tokens asks for layer 48 of a 48-layer file on the second token - which
        // `FileExpertSource` REFUSES rather than wrapping into layer 0's experts, and that refusal is the only
        // reason this was a clean error instead of a silently wrong second token.
        drive.d.layers = 0;
        drive.d.experts = 0;
        drive.d.failed = false;
        err.clear();
        if (o.no_capture) {
            if (!strata::core::session_token(wt, g, pos, /*pos_base=*/0, ss, d_parts, main_cs,
                                             o.sync_every_layer, err)) {
                std::fprintf(stderr, "mntq generate: session_token: %s\n", err.c_str());
                return 1;
            }
        } else {
            strata::core::doorbell_reset(db);
            if (tgraph.captured) {
                if (!strata::core::session_run_token(g, pos, /*pos_base=*/0, ss, tgraph, pool_fn, pool_user,
                                                     loop_scratch.y_miss, main_cs, err)) {
                    std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
                    return 1;
                }
            } else if (!strata::core::session_loop(g, pos, /*pos_base=*/0, ss, gr, pool_fn, hit_fn, pool_user, /*overlap=*/true, main_cs,
                                        err, layer_stage, &loop_scratch)) {
                std::fprintf(stderr, "mntq generate: session_loop: %s\n", err.c_str());
                return 1;
            }
        }
        if (final_r != nullptr) {
            cudaMemcpy(final_r_host.data(), ss.R, final_r_host.size() * sizeof(float), cudaMemcpyDeviceToHost);
            const int64_t posrec[2] = {pos, tok};
            std::fwrite(posrec, sizeof posrec, 1, final_r);
            std::fwrite(final_r_host.data(), sizeof(float), final_r_host.size(), final_r);
        }
        if (drive.d.failed) {
            std::fprintf(stderr, "mntq generate: the expert pool failed at layer %lld expert %lld: %s\n",
                         (long long) drive.d.fail_layer, (long long) drive.d.fail_expert,
                         drive.d.fail ? drive.d.fail : "(no message)");
            return 1;
        }
        {
            // **THE LAYER LOOP ITSELF, WHICH IS WHAT `--gpu-only-full` HAS TO BE COMPARED AGAINST.**
            const Clock::time_point n = Clock::now();
            ms_layers += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }
        // ---- the ladder for THIS position, in the order `session_loop` filled it: layer 0 first.
        if (layer_dump != nullptr) std::fwrite(layer_stage, sizeof(float), layer_floats, layer_dump);
        if (half_dump != nullptr) {
            std::fwrite(half_stage, sizeof(float), (size_t) g.n_layers * (size_t) half_stride, half_dump);
        }
        if (!run_head(token_stream)) {
            std::fprintf(stderr, "mntq generate: lm_head: %s\n", err.c_str());
            return 1;
        }
        // **A CHECKPOINT AFTER THE HEAD, BECAUSE AN ASYNC FAULT IS STICKY AND LIES ABOUT WHERE IT HAPPENED.**
        // Measured, and it cost an hour: without this, `embed_row`'s D2H on the NEXT token reported "an illegal
        // memory access" at a plane offset that has nothing to do with the fault, and the layer that actually
        // faulted had completed its own error checks successfully - because its kernels had not run yet.  A
        // sticky error surfaces at the next SYNCHRONISING call, which is whatever happens to come next.
        if (!o.stream_token && cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "mntq generate: the device faulted in lm_head at position %lld: %s\n",
                         (long long) pos, cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        {
            const Clock::time_point n = Clock::now();
            ms_head += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }
        const bool emit_logits = dump != nullptr &&
            strata::program::logits_selection::selected(pos, dump_positions, o.logits_stride);
        const bool read_logits = !o.stream_token || o.check_logits || emit_logits;
        if (read_logits && (cudaMemcpyAsync(logits.data(), d_logits, (size_t) n_vocab * 4,
                                           cudaMemcpyDeviceToHost, (cudaStream_t) token_stream) != cudaSuccess ||
                            cudaStreamSynchronize((cudaStream_t) token_stream) != cudaSuccess)) {
            std::fprintf(stderr, "mntq generate: reading the logits back failed\n");
            return 1;
        }
        int bad = 0;
        if (read_logits) for (float v : logits) if (!std::isfinite(v)) ++bad;
        if (bad != 0) {
            std::fprintf(stderr, "mntq generate: %d of %lld logits are not finite at position %lld\n", bad,
                         (long long) n_vocab, (long long) pos);
            return 1;
        }
        if (emit_logits && std::fwrite(logits.data(), sizeof(float), (size_t) n_vocab, dump) != (size_t) n_vocab) {
            std::fprintf(stderr, "mntq generate: cannot write logits at position %lld\n", (long long) pos);
            std::fclose(dump);
            return 1;
        }
        {
            // **993 KB OF SYNCHRONOUS D2H AND A 248,320-FLOAT HOST SCAN, EVERY TOKEN.**  (The review's notes
            // say 151,936 floats; the artifact's `output.weight` is 248,320 rows, so the real figure is 1.6x
            // that - a number nobody had checked because nothing measured this term.)  R2.6 asks for the dump
            // and the scan to be behind flags; round 36 did exactly that and measured it SLOWER, because on
            // this driver a large blocking readback is also what flushes the pipeline for the sampler that
            // follows.  Timed so the claim can be re-checked rather than remembered.
            const Clock::time_point n = Clock::now();
            ms_readback += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }

        int next = 0;
        // The draw is Philox(seed, position), as in a verify window (row t at pos0 draws pos0 + t): a seed gives
        // the same text whether a token comes from this path or from the speculative loop below.
        sp.counter = (uint64_t) pos;
        strata::kernels::sample_tokens(d_logits, 1, (int) n_vocab, nullptr, 0, sp, d_next, token_stream);
        if (cudaMemcpyAsync(&next, d_next, sizeof(int), cudaMemcpyDeviceToHost,
                            (cudaStream_t) token_stream) != cudaSuccess ||
            cudaStreamSynchronize((cudaStream_t) token_stream) != cudaSuccess) {
            std::fprintf(stderr, "mntq generate: reading the sampled token back failed: %s\n",
                         cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        // The sampled-token synchronization also completes every captured QSA
        // status readback. Retain one status per layer so a later layer cannot
        // hide an earlier failure; no extra synchronization or token allocation.
        if (o.native_flash_attn_short) for (int64_t i = 0; i < g.n_qsa_layers(); ++i) {
            const int32_t status = ss.qsa_states[i].host_step[strata::kernels::kStepCount];
            if (status != 0) {
                std::fprintf(stderr, "mntq generate: native attention status %d at QSA layer %lld, position %lld\n",
                             status, (long long) i, (long long) pos);
                return 1;
            }
        }
        if (next < 0 || next >= n_vocab) {
            std::fprintf(stderr, "mntq generate: the sampler returned %d, outside 0..%lld\n", next,
                         (long long) (n_vocab - 1));
            return 1;
        }
        {
            // **TWO DEVICE-WIDE SYNCS FOR FOUR BYTES.**  `sample_tokens(nullptr)` ends in
            // `cudaDeviceSynchronize()` (`sampler.cu:245`) and the blocking 4-byte read below is the second.
            const Clock::time_point n = Clock::now();
            ms_sample += std::chrono::duration<double, std::milli>(n - tp).count();
            ++phase_tokens;
        }
        // CHARGED HERE, AFTER THE SAMPLER, so the wall-clock rate covers the whole token including the embedding,
        // the NaN scan, the logits readback and the sample (A7).  Only DECODE positions count; prefill is
        // measured separately.
        if (pos >= n_prompt - 1) total_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        else prefill_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (pos == n_prompt - 1) ttft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        // **THE PREDICTION AT THE LAST PROMPT POSITION *IS* THE FIRST GENERATED TOKEN.**  Sampling on every
        // position and recording only from `n_prompt - 1` onward is what keeps the two cases from needing
        // separate handling - and the version that "obviously" only samples after the prompt loses exactly one
        // token's worth of conditioning.
        if (pos >= n_prompt - 1) produced.push_back(next);
        if ((int64_t) produced.size() >= o.max_new) break;
        if (o.stop_eos && pos >= n_prompt - 1 &&
            std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) next) != o.eos_ids.end()) break;
        // TEACHER FORCING while the prompt lasts: the next input is the prompt's own next token, not the
        // model's guess.  Feeding the guess would make the run depend on the model's own errors from position
        // 1, which is a different (and worse) measurement of the same prompt.
        // and the window advances: the token just decoded becomes the newest predecessor.
        ss.ple_prev[0] = ss.ple_prev[1];
        ss.ple_prev[1] = (int32_t) tok;
        tok = (pos + 1 < n_prompt) ? o.tokens[(size_t) (pos + 1)] : next;
        // Plan v0.3 P6: from the first generated token on, the speculative loop below takes over.
        if (o.spec > 0 && pos >= n_prompt - 1) { spec_pos = pos + 1; spec_go = true; break; }
    }

    // ================================ plan v0.3 P6: SPECULATIVE DECODING ================================
    //
    // Each round verifies [the last emitted token, drafts...] in one window; the window's argmax after token t
    // is exactly what greedy decode would emit there, so the first draft that differs ends the round and the
    // round emits (accepted drafts + 1) tokens.  `commit` keeps the state of the tokens that were emitted.
    const bool ended = o.stop_eos && !produced.empty() &&
                       std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) produced.back()) != o.eos_ids.end();
    if (spec_go && (int64_t) produced.size() < o.max_new && !ended) {
        std::vector<int64_t> oracle;
        if (!o.spec_oracle.empty()) {
            std::ifstream in(o.spec_oracle);
            std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            std::string e;
            if (!in || !parse_i64_list(text.c_str(), oracle, e)) {
                std::fprintf(stderr, "mntq generate: cannot read --spec-oracle %s\n", o.spec_oracle.c_str());
                return 2;
            }
        }
        if (thits.d_res == nullptr) {
            // No VRAM expert tier: --expert-cache auto now guarantees >= 1 slot whenever the card holds any
            // expert beside the reserve (see the sizing above), so this is reached only when it truly does
            // not, or a flag disabled the token graph. The verify windows plan residency on the device, so
            // there is no CPU-pool fallback to take here; say what would fix it instead of just refusing.
            std::fprintf(stderr, "mntq generate: --spec needs the device residency table (--expert-profile, "
                                 "--expert-cache and the token graph)\n");
            std::fprintf(stderr, "mntq generate: the expert cache sized to 0 slots - lower --vram-reserve-mib / "
                                 "STRATA_SERVE_FREE_FLOOR_MIB or --max-context so a few experts fit beside the "
                                 "weights\n");
            return 2;
        }
        mem_mark("the head and the prompt path");
        strata::core::Verifier ver;
        // qwen35moe's chunked prompt path, built on the first turn that reads a prompt (`read_turn`): one arena
        // for the whole session, its chunks leaving the state exactly as the verify windows would.  Null until
        // then, and null again if it cannot be set up - the windows stay the fallback.
        std::unique_ptr<strata::prefill::Qwen35MoePrefill> qpf;
        bool qpf_borrowed = false;   // its arena is a borrowed region of the expert cache (never cudaFree'd)
        /// qwen4exp (and any other native pack that is not qwen35moe): the generic chunked Prefill the generate
        /// path uses.  The verify windows read a 4K prompt at ~100 tok/s; the chunked path measured 1362 tok/s on
        /// the same file.  Built on the first prompt, null when it cannot be set up (the windows stay the fallback).
        std::unique_ptr<strata::prefill::Prefill> q4pf;
        bool q4pf_borrowed = false;
        strata::core::VerifyHits vh;
        vh.d_res = thits.d_res;
        vh.cache_base = thits.cache_base;
        vh.blob = thits.blob;
        vh.slot_off = xcache.slot_offsets();   // E-6: the device plan's pointers
        vh.n_slots = xcache.slots();
        // MNTQ_VER_LE=k (diagnostic): run the verifier only up to layer k, so its final_R_all() dump
        // shows the residual after layer k-1 (layer-wise bisect vs the chunked prefill).  Set before
        // init (buffers are sized by stage); the drafter bind assumes a full stage and is skipped.
        const char* vle = std::getenv("MNTQ_VER_LE");
        static float* ver_hand_out = nullptr;   // diagnostic hand-off sink (leaked on purpose)
        if (vle != nullptr) {
            const int64_t hf = strata::core::Verifier::handoff_floats(g) * ver_max_t;
            if (cudaMalloc((void**) &ver_hand_out, (size_t) hf * sizeof(float)) != cudaSuccess) return 1;
            ver.set_stage(0, std::atoll(vle), nullptr, ver_hand_out);
        }
        // (rows planned (`--parallel > 1` serve): the main verifier still inits here - the seeded dummy
        // prompt's windows run on it before the serve setup - and is RELEASED below once the rows are
        // committed, its arena/graphs handed to the rows; the fallback re-inits it if they are not)
        if (use_dflash) ver.set_dflash(&dflash);   // before init: the window sizes its tap buffers from the drafter
#if defined(STRATA_HAVE_DFLASH2)
        if (use_df2pak && vle != nullptr) {
            std::fprintf(stderr, "mntq generate: --draft dflash2 is off under MNTQ_VER_LE; using MTP\n");
            use_df2pak = false;
        }
        if (use_df2pak) ver.set_taps(df2pak.tap_layers(), df2pak_block_input);  // before init, as set_dflash
#endif
        if (!ver.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, ver_max_t, err)) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
        const bool use_mtp = !o.mtp.empty() && vle == nullptr && !(use_df2pak && df2_solo);
        if (use_mtp && (!ensure_mtp_loaded() || !mtp.bind(wt, &native_head, ver.final_R_all(), err))) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
#if defined(STRATA_HAVE_DFLASH2)
        if (use_df2pak) {   // bind + capture the round graphs on the verifier's tap buffer
            const std::string df2_vocab_path = !o.mtp_draft_vocab.empty() ? o.mtp_draft_vocab
                : (!o.mtp.empty() ? o.mtp + "/draft_vocab.bin" : std::string());
            auto df2pak_fail = [&](const char* what) -> bool {   // true: the run continues without the drafter
                std::fprintf(stderr, "mntq generate: --draft dflash2: %s (%s). It needs about 1.2 GiB of VRAM in "
                                     "all (the pack, its buffers and K/V ring, a draft head); more --vram-reserve-mib "
                                     "keeps it (the expert cache gives up some experts to the CPU).\n",
                             what, err.c_str());
                if (df2_solo) return false;
                std::fprintf(stderr, "mntq generate: the MTP drafts instead\n");
                use_df2pak = false;
                return true;
            };
            if (!ver.tapping()) {
                if (!df2pak_fail("the verifier keeps no taps here")) return 1;
            } else if (!df2pak.bind(wt, &native_head, df2_vocab_path, err)) {
                if (!df2pak_fail("bind failed")) return 1;
            } else {
                df2pak_maxd = std::min(o.spec, 8) - 1;   // the widest window minus the anchor row
                df2pak.set_max_drafts(df2pak_maxd);
                if (o.parallel > 1 && native_serve && stages.empty()) {
                    // (rows planned: each row's clone prepares its own graphs after rows init; the parent
                    // stays unprepared - prepared on the fallback below if rows do not come up)
                    std::fprintf(stderr, "mntq generate: DFlash2 pack drafter bound (%s) - parent prepare "
                                         "deferred to the per-row clones\n", o.draft_model.c_str());
                } else if (!df2pak.prepare(ver.tap_dev(), err)) {
                    if (!df2pak_fail("graph capture failed")) return 1;
                } else {
                    std::fprintf(stderr, "mntq generate: DFlash2 pack drafter on (%s, graphs captured in %.0f ms)%s\n",
                                 o.draft_model.c_str(), df2pak.ms_capture,
                                 df2_solo ? ", no MTP layer is loaded (--draft-fallback none)" : ", the MTP layer stays as the fallback");
                }
            }
        }
        if (df2_solo && !use_df2pak) return 1;   // a start failure already named above (bind/prepare)
#endif
        // A draft for the anchor token at position N into `d` (see Glm5Model::decode_dflash, the non-pipelined
        // single-GPU flow).  Returns the draft count, or -1 on a CUDA error.
        // MNTQ_DFLASH_NO_DRAFT: the CLI loop's mirror of the serve loop's bisect (see there).  A diagnostic.
        const bool dflash_no_draft = std::getenv("MNTQ_DFLASH_NO_DRAFT") != nullptr;
        auto dflash_round = [&](int32_t anchor, int64_t N, int room, float p_min, int32_t* d, std::string& e) -> int {
            if (room <= 0) return 0;
            if (dflash_no_draft) return 0;
            if (!dflash.draft_start(anchor, N, room, p_min, dflash_head, dflash_emb, dflash_emb_type, dflash.stream(), e))
                return -1;
            dfl_out.clear();
            // (the cumulative-confidence gate, as the pack path sizes its window: draft_finish stops
            // the walk once the product of selector confidences falls below --draft-conf - unset:
            // STRATA_GLM_DFLASH_CUM, else 0.7; an explicit --draft-conf 0 disables it)
            static const float dflash_env_cum = std::getenv("STRATA_GLM_DFLASH_CUM")
                ? (float) std::atof(std::getenv("STRATA_GLM_DFLASH_CUM")) : -1.0f;
            const float p_cum = o.draft_conf_set ? (float) o.draft_conf
                                                 : (dflash_env_cum >= 0.0f ? dflash_env_cum : 0.7f);
            if (!dflash.draft_finish(dfl_out, e, nullptr, 0, p_cum)) return -1;
            const int n = (int) std::min<size_t>(dfl_out.size(), (size_t) room);
            for (int i = 0; i < n; ++i) d[i] = dfl_out[i];
            return n;
        };
        mem_mark("the verifier and the drafter's binding");
        ver.set_sampling(sp);   // the CLI's own sampling (until 0.1.19 this loop was always greedy); no penalties here
        ver.set_split(o.spec_split > 0);
        // auto: the copy kernel for every pack.  DMA (the native packs' default until 0.1.13) has the host call
        // cudaMemcpyAsync + cudaLaunchHostFunc inside a verify window while the GPU spins on the flag they raise;
        // issue #31's thread dumps show the host stuck in that cudaMemcpyAsync on a driver lock for good.  The copy
        // kernel needs no host CUDA call there, and costs ~1-3% decode on IQ3_S (45.3 -> 44.8 tok/s, 8 requests).
        ver.set_pcie_mode(o.pcie_mode == "dma" ? 0 : o.pcie_mode == "direct" ? 1 : 2);
        ver.set_pcie_active(o.pcie_frac > 0.0);
        drive.d.plan = ver.plan_sink();
        drive.d.pcie_num = (int) (o.pcie_frac * 256.0 + 0.5);
        if (drive.d.pcie_num < 0) drive.d.pcie_num = 0;
        if (drive.d.pcie_num > 256) drive.d.pcie_num = 256;
        drive.d.tail_skip = o.tail_skip;
        const int64_t pcie0 = drive.d.pcie_experts;
        if (o.adapt_every > 0 && o.adapt_swaps > 0) drive.d.usage.assign((size_t) (g.n_layers * g.n_expert), 0.0f);
        int64_t swaps_total = 0;
        double ms_adapt = 0;
        cudaStream_t adapt_stream = nullptr;
        if (!drive.d.usage.empty() && cudaStreamCreateWithFlags(&adapt_stream, cudaStreamNonBlocking) != cudaSuccess) {
            std::fprintf(stderr, "mntq generate: cannot create the refill stream\n");
            return 1;
        }
        // plan v0.3 P6: swaps in flight - (residency index, slot) admitted when adapt_ev has completed
        std::vector<std::pair<int32_t, int32_t>> pending;
        int pending_age = 0;   // the windows the pending swaps have waited (STRATA_ADAPT_LAG)
        cudaEvent_t adapt_ev = nullptr;
        cudaEventCreateWithFlags(&adapt_ev, cudaEventDisableTiming);
        auto apply_pending = [&](bool wait) {
            if (pending.empty()) return;
            if (wait) cudaEventSynchronize(adapt_ev);
            else if (cudaEventQuery(adapt_ev) != cudaSuccess) return;
            for (const auto& [i, slot] : pending) host_res[(size_t) i] = slot;
            pending.clear();
            pending_age = 0;
            if (d_res != nullptr)
                cudaMemcpy(d_res, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        };
        // STRATA_ADAPT_LAG: hold the commit until the swaps are lag windows old, then wait (they have landed);
        // lag 1 (default) is the plain nowait poll.
        auto apply_pending_lagged = [&]() {
            if (adapt_lag() <= 1 || pending.empty()) { apply_pending(false); return; }
            if (++pending_age >= adapt_lag()) apply_pending(true);
        };
        // Plan v0.3 P6: the VRAM tier follows the conversation.  Candidates are missing experts routed at least
        // twice (decayed); each is paired with its layer's least-routed resident expert and swapped when it was
        // routed clearly more often.  Copies run between rounds, when the GPU is idle.
        auto adapt = [&]() -> bool {
            const Clock::time_point ta = Clock::now();
            if (!pending.empty()) return true;   // the previous swaps are still in flight
            struct Swap { float gain; int32_t layer, in, out; };
            std::vector<Swap> swaps;
            std::vector<std::pair<float, int32_t>> cand, vict;
            for (int64_t l = 0; l < g.n_layers; ++l) {
                cand.clear();
                vict.clear();
                const float* u = drive.d.usage.data() + l * g.n_expert;
                const int32_t* r = host_res.data() + l * g.n_expert;
                for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                    // A swap changes which expert a VRAM slot holds, so whatever it evicts has to have a home
                    // behind it.  The RAM tier holds the experts the GPUs left, and with --expert-mirror also
                    // the VRAM tenants themselves; only a victim the source calls `stable` can be evicted,
                    // because then the next route falls back to the CPU pool instead of the model file.
                    // The candidate must be stable too: `blob` on a non-stable expert returns the staging ring,
                    // which another thread may refill while this copy reads it.
                    if (r[e] < 0) {
                        if (u[e] >= 2.0f && srcp->stable(l, e)) cand.emplace_back(u[e], e);
                    } else if (srcp->stable(l, e)) {
                        vict.emplace_back(u[e], e);
                    }
                }
                static const bool adapt_dbg = std::getenv("MNTQ_ADAPT_DEBUG") != nullptr;
                if (adapt_dbg && l == 0)
                    std::fprintf(stderr, "adapt dbg: candidates=%zu victims=%zu cand_top=%.1f vict_low=%.1f\n",
                                 cand.size(), vict.size(), cand.empty() ? -1.0f : cand[0].first,
                                 vict.empty() ? -1.0f : vict.back().first);
                if (cand.empty() || vict.empty()) continue;
                std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
                const size_t nc = std::min(cand.size(), vict.size());
                std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                                  [](auto& a, auto& b) { return a.first < b.first; });
                for (size_t i = 0; i < nc; ++i) {
                    if (cand[i].first < vict[i].first + o.adapt_gain) break;
                    swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second});
                }
            }
            std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
            if ((int) swaps.size() > o.adapt_swaps) swaps.resize((size_t) o.adapt_swaps);
            for (const Swap& s : swaps) {
                const size_t in = (size_t) s.layer * g.n_expert + s.in, out = (size_t) s.layer * g.n_expert + s.out;
                const int32_t slot = host_res[out];
                const uint8_t* b = srcp->blob(s.layer, s.in);
                // asynchronous: the copies run while the MTP drafts; the next window waits for them
                if (slot < 0 || b == nullptr ||
                    cudaMemcpyAsync(xcache.device_slot(slot), b, (size_t) strata::kernels::cpu::expert_layout().blob_bytes(s.layer),
                                    cudaMemcpyHostToDevice, adapt_stream) != cudaSuccess) {
                    std::fprintf(stderr, "mntq generate: an adaptive refill failed\n");
                    return false;
                }
                if (!xcache.swap_resident(s.layer, s.out, s.in, slot)) {
                    std::fprintf(stderr, "mntq generate: an adaptive refill failed (residency)\n");
                    return false;
                }
                host_res[out] = strata::core::kNotResident;   // evicted now: the CPU computes it meanwhile
                pending.emplace_back((int32_t) in, slot);      // resident once the copy has landed
            }
            if (!swaps.empty()) cudaEventRecord(adapt_ev, adapt_stream);
            for (float& v : drive.d.usage) v *= 0.7f;
            swaps_total += (int64_t) swaps.size();
            ms_adapt += std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
            return true;
        };
        int64_t p = spec_pos;
        int32_t x = (int32_t) tok;
        /// This request reads its prompt from position 0: the chunked serve prompt path is safe for it (it builds
        /// the state from zero).  A resumed turn restores a checkpoint/live state and its delta stays on the verify
        /// windows - a chunked read at p > 0 after a restore produced `N N N`, found by a two-turn test.
        bool read_fresh = false;
        /// This request may use the chunked path.  Set at the request start from `read_fresh`: every fresh
        /// conversation may, because the whole prompt is read in one run and `ctx_reset` rebuilds the module, so
        /// nothing of the clobbered borrowed arena is reused across conversations.
        bool chunk_ok = false;
        // --dump-logits (issue #658): the rows of the positions a window keeps, in order.  A native pack's prompt
        // positions the batched path left (--prefill-until) are read here first, through teacher-forced windows
        // (every token committed, the draft layer given their residuals as the batched chunks give it), so their rows
        // are written too and the answer starts after the whole prompt
        std::vector<float> dump_rows(dump != nullptr ? (size_t) o.spec * (size_t) n_vocab : 0);
        auto dump_window = [&](int64_t pos0, int rows) -> bool {
            if (dump == nullptr || rows <= 0) return true;
            if (!ver.read_head_logits(rows, dump_rows.data(), err)) return false;
            for (int r = 0; r < rows; ++r) {
                if (!strata::program::logits_selection::selected(pos0 + r, dump_positions, o.logits_stride)) continue;
                if (std::fwrite(dump_rows.data() + (size_t) r * (size_t) n_vocab, sizeof(float), (size_t) n_vocab, dump) !=
                    (size_t) n_vocab) {
                    err = "cannot write logits at position " + std::to_string(pos0 + r);
                    return false;
                }
            }
            return true;
        };
        // A native pack whose prompt the batched path did not cover (--prefill 0, or --prefill-until short of the
        // prompt) reads those positions through teacher-forced verify windows: every token is committed, so the
        // state advances exactly as the batched chunks would leave it.  qwen35moe has no batched path at all
        // (glm_prefill.cu is shaped for the artifact), so this is how its prompt is read.
        if (native_pack && p < n_prompt - 1) {
#if defined(STRATA_HAVE_DFLASH2)
            if (use_df2pak && !df2_batched_primed) df2pak.reset();   // a fresh ring for this prompt (a resumed state replays through here too); the batched read already primed it
#endif
            ver.set_head_sampling(false);
            // --prompt-window: a wide window groups each layer's routed experts over all its tokens, so their weights
            // are read once for every token that uses them.  At --spec the reuse is negligible (measured: T 4->8 =
            // +12%); it is the whole point of the option.  0 keeps the --spec-sized window.
            const int pw = o.prompt_window > 0 ? o.prompt_window : (int) o.spec;
            ver.set_split(o.spec_split > 0);   // prompt windows: whole unless --spec-split (the decode chooser sets its own)
            std::vector<int32_t> win((size_t) pw), outw((size_t) pw), nxt((size_t) pw);
            while (p < n_prompt - 1) {
                const int T = (int) std::min<int64_t>(pw, n_prompt - 1 - p);
                for (int t = 0; t < T; ++t) {
                    win[(size_t) t] = (int32_t) o.tokens[(size_t) (p + t)];
                    nxt[(size_t) t] = (int32_t) o.tokens[(size_t) (p + t + 1)];
                }
                drive.d.layers = 0;
                drive.d.experts = 0;
                drive.d.failed = false;
                if (!ver.run(T, win.data(), p, &drive_pool_multi, &drive, outw.data(), err) || drive.d.failed ||
                    !ver.commit(T, err) || (use_mtp && !use_dflash && !use_df2pak && !mtp.prefill(ver.final_R_all(), nxt.data(), T, p, err)) ||
                    !dump_window(p, T)) {
                    if (drive.d.failed && drive.d.fail) err = drive.d.fail;
                    std::fprintf(stderr, "mntq generate: reading the prompt for --dump-logits: %s\n", err.c_str());
                    return 1;
                }
#if defined(STRATA_HAVE_DFLASH2)
                if (use_df2pak) {   // the window's taps enter the drafter's ring (the prompt read above)
                    df2pak.note_rows(win.data(), T, p);
                    if (!df2pak.context(ver.tap_dev(), T, p, err)) {
                        std::fprintf(stderr, "mntq generate: --draft dflash2: %s\n", err.c_str());
                        return 1;
                    }
                }
#endif
                p += T;
            }
            ver.set_head_sampling(true);
            x = (int32_t) o.tokens[(size_t) p];
        }
        std::vector<int32_t> drafts((size_t) o.spec, 0);
        std::vector<float> dprob((size_t) o.spec, 1.0f);
        std::vector<int64_t> window_hist((size_t) o.spec + 1, 0);
        // plan v0.3 P6: with a native pack the first window is the last prompt token alone (it produces the first
        // generated token and the MTP's first cell); otherwise the token loop already did that.
        bool first_window = native_pack;
        const int mtp_cap = o.mtp_load_t > 0 ? o.mtp_load_t : o.spec;
        // The MTP is loaded with mtp_load_t (the pre-lookup --spec); never draft wider than its loaded graphs.
        const int S_mtp = std::min(o.mtp_max_t > 0 ? o.mtp_max_t : o.spec, std::min(o.spec, mtp_cap));
        if (use_mtp && S_mtp < o.spec) mtp.set_max_drafts(S_mtp - 1);
        if (use_mtp && !first_window &&
            !mtp.draft_first(S_mtp, ss.R, x, p - 1, drafts.data(), err, dprob.data(), (float) o.spec_min_p)) {
            std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
            return 1;
        }
        std::vector<int32_t> window((size_t) o.spec), outv((size_t) o.spec);
        std::vector<int64_t> accepted_hist((size_t) o.spec, 0);
        int64_t rounds = 0, drafts_total = 0, drafts_ok = 0, corrupt_counter = 0;
        // --lookup-max-t: a wide lookup window is verified, then the MTP catches up from the last accepted row.
        // Keep that draft at S_mtp rows (the upstream draft_long split) so a 12-row lookup does not make the MTP
        // draft 11 rows nobody proposed.  A lookup that accepted past the MTP's reach first replays those cells.
        const auto draft_after_commit = [&](int win, const int32_t* toks, int64_t pos0, int a, int32_t* d, float* pr,
                                            std::string& e) -> bool {
            if (a < S_mtp) return mtp.draft(std::min(win, S_mtp), toks, pos0, a, d, e, pr, (float) o.spec_min_p);
            if (!mtp.prefill(ver.final_R_all(), toks, a + 1, pos0, e)) return false;
            return mtp.draft_first(1, ver.final_R(a), toks[a], pos0 + a, d, e, pr, (float) o.spec_min_p);
        };
#if defined(STRATA_HAVE_DFLASH2)
        // DFlash2 pack: the just-committed window's tap rows (still in ver.tap_dev()) enter the drafter's
        // ring and the block drafts the next window from the anchor (Flash2's draft_next). `acc` accepted
        // rows of the window at pos0 committed (acc + 1 rows incl. the anchor's own row); the anchor token
        // toks[acc] sits at pos0 + acc + 1. Fills drafts[]/dprob[] (up to df2pak_maxd) for the next round.
        int df2pak_ndraft = 0;   // the ready drafts' count (the loop above cuts the window by confidence)
        auto df2pak_round = [&](int acc, int64_t pos0, const int32_t* toks, int32_t anchor, std::string& e) -> bool {
            df2pak.note_rows(toks, acc + 1, pos0);
            int32_t dd[strata::core::Dflash2Drafter::kDrafts];
            float pp[strata::core::Dflash2Drafter::kDrafts];
            if (!df2pak.draft(ver.tap_dev(), acc + 1, pos0, anchor, dd, pp, e)) return false;
            df2pak_ndraft = 0;
            for (int i = 0; i < df2pak_maxd && i < strata::core::Dflash2Drafter::kDrafts && i + 1 < (int) drafts.size(); ++i) {
                drafts[(size_t) i] = dd[i];
                dprob[(size_t) i] = pp[i];
                ++df2pak_ndraft;
            }
            return true;
        };
#endif
        strata::spec::SuffixDrafter sfx(std::max(1, o.suffix_draft), 64, (size_t) o.max_context + 4096);
        strata::spec::DraftPolicy policy(o.spec);   // MTP or lookup window (see draft_policy.hpp)
        policy.set_sizes(lookup_size_mask(o));      // --lookup-max-t: MTP sizes plus the lookup-only widths
        strata::core::Rtx30SpecSelector evsel(!strata::core::rtx30_q4_resident_card());   // STRATA_RTX30_EV (Tier-2)
        evsel.reset_calibration(use_df2pak);   // the mode's calibration prior until the first begin_request
        // PolyStrata's timing choice of whole vs split-halves verify windows (strata/spec/window_split.hpp).
        strata::spec::WindowSplitPolicy wsplit;
        std::vector<int32_t> sbuf((size_t) o.spec, 0);
        int64_t sfx_windows = 0, sfx_drafts = 0, sfx_ok = 0;
        if (o.suffix_draft > 0) {
            for (int64_t t : o.tokens) sfx.append((int32_t) t);
            for (int64_t t : produced) sfx.append((int32_t) t);
        }
        const double pool_ms0 = drive.cpu_ms;
        const int64_t misses0 = drive.d.multi_misses, entries0 = drive.d.multi_entries;
        // --repl: whether the prompt's own answer ended at the EOS or ran into the cap, reported in its DONE line so
        // the client knows whether the assistant message it is about to append to is closed.
        bool prompt_answer_stopped = false;
        while ((int64_t) produced.size() < o.max_new) {
            const Clock::time_point t0 = Clock::now();
            int T = S_mtp;
            if (use_mtp && !use_df2pak && o.spec_min_p > 0.0) {
                T = 1;
                while (T < S_mtp && dprob[(size_t) T - 1] >= (float) o.spec_min_p) ++T;
            }
            if (first_window) T = 1;
            if (sp.greedy && !use_dflash && !use_df2pak) T = 1;   // greedy: single-token windows, as in the serve loop above (a pack window's argmax is greedy, so it still speculates)
            // DFlash2 (--dflash): the drafter drafts the whole block from the last accepted token; the window's
            // argmax after each row IS greedy, so the accept rule below is unchanged and a greedy request still
            // speculates.  The first window reads its token alone (no committed predecessor row for the ring); a
            // draft failure falls back to the single-token window.
            bool dfl_this = false;
            if (use_dflash && !first_window) {
                int room = (int) std::min<int64_t>((int64_t) (o.spec - 1), (int64_t) (o.max_context - p - 1));
                if (o.spec_draft_n_max > 0 && room > o.spec_draft_n_max) room = o.spec_draft_n_max;  // --spec-draft-n-max
                if (room > 0) {
                    // No confidence gate unless --spec-min-p sets one (see the serve loop): a 0.95 fallback cut the
                    // whole block away while the drafter still paid for it.
                    const float pmin = o.spec_min_p > 0.0 ? (float) o.spec_min_p : 0.0f;
                    const int n = dflash_round(x, p, room, pmin, drafts.data(), err);
                    if (n < 0) { std::fprintf(stderr, "mntq generate: %s\n", err.c_str()); return 1; }
                    T = n > 0 ? 1 + n : 1;
                    dfl_this = true;
                } else {
                    T = 1;
                }
            }
#if defined(STRATA_HAVE_DFLASH2)
            // DFlash2 pack: size the window to the ready drafts by confidence (--draft-conf's cumulative
            // product, Flash2's window rule; else --spec-min-p's per-draft floor). Verification decides,
            // so a loose cut only costs speed. (Suffix lookup defers to the pack in this port: below.)
            if (use_df2pak && !first_window) {
                int keep = 0;
                double cum = 1.0;
                while (keep < df2pak_ndraft) {
                    const double pr = dprob[(size_t) keep];
                    if (o.draft_conf > 0.0) {
                        cum *= pr;
                        if (cum < o.draft_conf) break;
                    } else if (o.spec_min_p > 0.0 && pr < (float) o.spec_min_p) {
                        break;
                    }
                    ++keep;
                }
                T = 1 + keep;
                dfl_this = true;
            }
#endif
            // Tier-2 (STRATA_RTX30_EV=1): EV sizing of the MTP/DF2 window (see the serve loop's site).
            if (rtx30_ev_on() && !first_window && !use_dflash && (use_df2pak || !sp.greedy)) {
                evsel.set_context(p);
                const int cap = use_df2pak ? 1 + df2pak_ndraft : S_mtp;
                T = evsel.choose_linear_T(dprob.data(), cap);
            }
            bool from_sfx = false;
            int sfx_match = 0;
            int sfx_k = 0;
            if (o.suffix_draft > 0 && !first_window && !sp.greedy && !use_dflash && !use_df2pak) {
                const int k = sfx.propose(o.spec - 1, sbuf.data());
                sfx_match = sfx.last_match();
                if (k > 0 && (!use_mtp || sbuf[0] == drafts[0])) {
                    const strata::spec::DraftPolicy::Pick pk = policy.choose(T, k, sfx_match);
                    if (pk.lookup) { T = pk.t; from_sfx = true; sfx_k = k; }
                }
            }
            // A ROW NOBODY PROPOSED CANNOT COMMIT, AND IT IS NOT FREE: every row of a window costs a router
            // evaluation, an expert fetch and a share of the CPU pool on EVERY layer.  A --repl native pack has no
            // MTP and the oracle holds nothing, so with no lookup either the window was pure filler - and measured,
            // that is half of every decode round (`--spec 6`: T = mtp_max_t = 2, drafts accepted 0 of 127).  Size
            // the window to the drafts that actually exist, on every path.
            if (!use_mtp && !from_sfx && !dfl_this)
                while (T > 1 && (size_t) (produced.size() - 1 + (size_t) (T - 1)) >= oracle.size()) --T;
            if (from_sfx && T > sfx_k + 1) T = sfx_k + 1;
            const bool timed_round = !first_window;
            ++window_hist[(size_t) T];
            if (p + T > o.max_context) {
                std::fprintf(stderr, "mntq generate: ran out of context at position %lld\n", (long long) p);
                return 2;
            }
            window[0] = x;
            for (int i = 1; i < T; ++i) {
                const size_t at = produced.size() - 1 + (size_t) i;
                int32_t d = from_sfx ? sbuf[(size_t) i - 1] : (use_mtp || dfl_this) ? drafts[(size_t) i - 1]
                                                    : at < oracle.size() ? (int32_t) oracle[at] : 0;
                if (o.spec_corrupt > 0 && (++corrupt_counter % o.spec_corrupt) == 0) d = (d + 1) % (int32_t) n_vocab;
                window[(size_t) i] = d;
            }
            drive.d.layers = 0;
            drive.d.experts = 0;
            drive.d.failed = false;
            apply_pending_lagged();
            // whole vs split-halves: timed per window width by `wsplit` unless --spec-split / --no-spec-split fixes it
            const bool split_win = o.spec_split < 0 ? wsplit.split(T) : o.spec_split > 0;
            ver.set_split(split_win);
            const bool measured_win = ver.has_graph(T, split_win);   // a capture window's time is not a sample
            const Clock::time_point vw0 = Clock::now();
            if (!ver.run(T, window.data(), p, &drive_pool_multi, &drive, outv.data(), err)) {
                std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
                return 1;
            }
            if (!drive.d.failed && measured_win)
                wsplit.observe(T, split_win, std::chrono::duration<double, std::milli>(Clock::now() - vw0).count());
            if (drive.d.failed) {
                std::fprintf(stderr, "mntq generate: the expert pool failed at layer %lld expert %lld: %s\n",
                             (long long) drive.d.fail_layer, (long long) drive.d.fail_expert,
                             drive.d.fail ? drive.d.fail : "(no message)");
                return 1;
            }
            int a = 0;
            while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
            if (first_window) {
                first_window = false;
                ttft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
            }
            // plan v0.3 P6: the adaptive tier's host work (ranking, copy submission) runs on its own thread while the
            // GPU commits and drafts; it touches only the residency tables, which nothing reads until the next window
            std::thread adapt_thr;
            bool adapt_ok = true;
            if (std::getenv("MNTQ_ADAPT_DEBUG") != nullptr)
                std::fprintf(stderr, "adapt check: usage=%zu rounds=%lld every=%d\n", drive.d.usage.size(),
                             (long long) rounds, o.adapt_every);
            if (!drive.d.usage.empty() && ((rounds + 1) % o.adapt_every) == 0)
                adapt_thr = std::thread([&] { adapt_ok = adapt(); });
            const size_t produced0 = produced.size();
            bool eos = false;
            int emit = 0;
            while (emit <= a && (int64_t) produced.size() < o.max_new && !eos) {
                produced.push_back(outv[(size_t) emit]);
                if (o.suffix_draft > 0) sfx.append(outv[(size_t) emit]);
                eos = o.stop_eos && std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) outv[(size_t) emit]) != o.eos_ids.end();
                ++emit;
            }
            const int emitted = (int) (produced.size() - produced0);
            // A REPL turn must end with the state exactly at its last emitted token.  A window that overshot the
            // turn's end - an accepted draft past the EOS, or the cap struck mid-window - would strand the state a
            // row or two ahead, and the next turn would read the wrong context.  So at a turn's end the REPL commits
            // only the rows it emitted, leaves the last of them pending, and hands over to the REPL block below; its
            // `read_turn` reads that pending token back first.  Every window short of the turn's end takes the
            // ordinary path below, which commits the whole window - the same thing when no row was dropped.
            const bool turn_over = eos || (int64_t) produced.size() >= o.max_new;
            if ((o.repl || native_serve) && turn_over) {
                if (!ver.commit(emitted, err)) {
                    if (adapt_thr.joinable()) adapt_thr.join();
                    std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
                    return 1;
                }
                ++rounds;
                drafts_total += T - 1;
                drafts_ok += a;
                ++accepted_hist[(size_t) a];
                if (from_sfx) { ++sfx_windows; sfx_drafts += T - 1; sfx_ok += a; }
                if (!dump_window(p, emitted)) {
                    if (adapt_thr.joinable()) adapt_thr.join();
                    std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
                    return 1;
                }
                if (adapt_thr.joinable()) adapt_thr.join();
                if (!adapt_ok) return 1;
                x = outv[(size_t) (emitted - 1)];
                p += emitted;
                const double rm = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                total_ms += rm;
                if (timed_round) policy.observe(from_sfx, T, a, sfx_match, rm);
                if (rtx30_ev_on() && timed_round && !from_sfx) evsel.observe(T, rm, a);
                prompt_answer_stopped = eos;
                break;   // the REPL block answers the rest of the conversation
            }
            if (!ver.commit(a + 1, err)) {
                if (adapt_thr.joinable()) adapt_thr.join();
                std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
                return 1;
            }
            ++rounds;
            drafts_total += T - 1;
            drafts_ok += a;
            ++accepted_hist[(size_t) a];
            if (from_sfx) { ++sfx_windows; sfx_drafts += T - 1; sfx_ok += a; }
            if (!dump_window(p, emitted)) {
                if (adapt_thr.joinable()) adapt_thr.join();
                std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
                return 1;
            }
            if (eos) {
                if (adapt_thr.joinable()) adapt_thr.join();
                total_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                break;
            }
            // Greedy: T=1 every round (above), so a draft here would be computed and thrown away (measured
            // 1.66 ms/token at --mtp-max-t 2, 4.89 at 4, on Qwopus) - skip it, as the repl loop does.
            // DFlash2: the next round's draft already ran at the top of the loop (the window's own commit injects
            // the kept rows into the drafter's ring), so there is nothing left to draft here.
#if defined(STRATA_HAVE_DFLASH2)
            const bool drafted = use_df2pak ? df2pak_round(a, p, outv.data(), outv[(size_t) a], err)
                                : use_dflash ? true
                                : !use_mtp || sp.greedy || (int64_t) produced.size() >= o.max_new ||
                                  draft_after_commit(T, outv.data(), p, a, drafts.data(), dprob.data(), err);
#else
            const bool drafted = use_dflash ? true
                                : !use_mtp || sp.greedy || (int64_t) produced.size() >= o.max_new ||
                                  draft_after_commit(T, outv.data(), p, a, drafts.data(), dprob.data(), err);
#endif
            if (adapt_thr.joinable()) adapt_thr.join();
            if (!adapt_ok) return 1;
            if (!drafted) {
                std::fprintf(stderr, "mntq generate: %s\n", err.c_str());
                return 1;
            }
            x = outv[(size_t) a];
            p += a + 1;
            const double round_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            total_ms += round_ms;
            if (timed_round) policy.observe(from_sfx, T, a, sfx_match, round_ms);
            if (rtx30_ev_on() && timed_round && !from_sfx) evsel.observe(T, round_ms, a);
            if (rounds % 64 == 0)
                std::fprintf(stderr, "mntq generate: position %lld, %lld tokens, %lld rounds\n", (long long) p,
                             (long long) produced.size(), (long long) rounds);
        }
        std::printf("%-24s %lld rounds of %d, drafts accepted %lld of %lld (%.3f), %.2f tokens per round\n",
                    "speculation", (long long) rounds, o.spec, (long long) drafts_ok, (long long) drafts_total,
                    drafts_total > 0 ? (double) drafts_ok / (double) drafts_total : 0.0,
                    rounds > 0 ? (double) (drafts_ok + rounds) / (double) rounds : 0.0);
        if (o.spec_min_p > 0.0) {
            std::printf("%-24s", "window sizes");
            for (size_t i = 1; i < window_hist.size(); ++i) std::printf(" T%zu:%lld", i, (long long) window_hist[i]);
            std::printf("  (min draft probability %.2f)\n", o.spec_min_p);
        }
        if (const std::string wtxt = wsplit.text(); !wtxt.empty())
            std::printf("%-24s %s\n", "window split", wtxt.c_str());
        if (o.suffix_draft > 0)
            std::printf("%-24s %lld windows, drafts accepted %lld of %lld\n", "suffix drafts", (long long) sfx_windows,
                        (long long) sfx_ok, (long long) sfx_drafts);
        std::printf("%-24s", "accepted per round");
        for (size_t i = 0; i < accepted_hist.size(); ++i) std::printf(" %zu:%lld", i, (long long) accepted_hist[i]);
        std::printf("\n");
        if (rounds > 0)
            std::printf("%-24s wait for rings %.3f  pool %.3f  host %.3f  commit %.3f ms/round; CPU experts %.2f "
                        "distinct / %.2f routed per layer\n",
                        "verify window", ver.ms_wait / rounds, ver.ms_pool / rounds, ver.ms_host / rounds,
                        ver.ms_commit / rounds,
                        (double) (drive.d.multi_misses - misses0) / (double) (rounds * g.n_layers),
                        (double) (drive.d.multi_entries - entries0) / (double) (rounds * g.n_layers));
        if (rounds > 0) {
            const std::string pr = ver.profile_report();
            if (!pr.empty()) std::printf("%-24s%s\n", "GPU stages (ms/window):", pr.c_str());
        }
        if (rounds > 0)
            std::printf("%-24s gate/up %.3f  quantize %.3f  down %.3f ms/round; %.1f GB/s over the rows phases; "
                        "CPU pool call %.3f ms/round\n", "pool multi", pool.ms_multi_gu / rounds,
                        pool.ms_multi_q / rounds, pool.ms_multi_down / rounds,
                        (double) pool.multi_bytes / 1e6 / std::max(1e-9, pool.ms_multi_gu + pool.ms_multi_down),
                        (drive.cpu_ms - pool_ms0) / rounds);
        if (rounds > 0)
            std::printf("%-24s plan %.3f  activation quantize %.3f  jobs %.3f  run %.3f ms/round\n", "dispatch",
                        drive.d.ms_plan / rounds, drive.d.ms_actq / rounds, drive.d.ms_jobs / rounds,
                        drive.d.ms_run / rounds);
        if (rounds > 0 && !drive.d.usage.empty())
            std::printf("%-24s %lld experts swapped into the VRAM tier (every %d rounds, %.3f ms/round)\n", "adaptive tier",
                        (long long) swaps_total, o.adapt_every, ms_adapt / rounds);
        if (rounds > 0 && drive.d.tail_picks > 0)
            std::printf("%-24s %lld of %lld CPU expert picks dropped (%.1f%%, rank >= %d)\n", "tail skip",
                        (long long) drive.d.tail_dropped, (long long) drive.d.tail_picks,
                        drive.d.tail_picks ? 100.0 * (double) drive.d.tail_dropped / (double) drive.d.tail_picks : 0.0,
                        drive.d.tail_skip);
        if (rounds > 0 && drive.d.pcie_num > 0)
            std::printf("%-24s %.2f distinct experts per layer read over PCIe (share %d/256 of the misses)\n",
                        "pcie experts", (double) (drive.d.pcie_experts - pcie0) / (double) (rounds * g.n_layers),
                        drive.d.pcie_num);
        (void) pool_ms0;
        if (use_mtp && rounds > 0)
            std::printf("%-24s %.3f ms/round drafting (%lld rounds), MTP prompt %.1f ms, %.0f MiB of VRAM\n", "mtp",
                        mtp.ms_draft / (double) mtp.rounds, (long long) mtp.rounds, mtp.ms_prefill,
                        (double) mtp.vram_bytes() / 1048576.0);

        // ==================== the resident request loop (native pack, --repl / --serve) ====================
        //
        // --serve keeps the engine resident but routes every request through the batched prompt path and the MTP
        // drafter, both shaped for the artifact's qwen4exp geometry, so a pack the batched path does not cover -
        // qwen35moe has no `glm_prefill.cu` - cannot use it.  The alternative would be a new process per chat
        // turn, and the load alone is ~30 s.  This is the same residency without those two pieces, and two clients
        // share it:
        //
        //   * `--repl` (tools/chat_qwen35moe_web.py, the standalone client): the prompt on the command line is
        //     answered first, then one `GEN <max_new> <id,id,...>` line per turn arrives on stdin carrying only
        //     what the turn ADDS - the pending token is read back first, then the new ones.
        //   * `--serve` (serve/server.py, the main Mantiq web UI): `READY` first, then the WHOLE conversation on
        //     every `GEN`, exactly as the artifact engine takes it.  The prefix the resident state already holds
        //     is matched off `hist` and only the tail is read - the saving the artifact gets from its conversation
        //     cache.  The wire contract is the one server.py speaks: `T <id>` lines, then `DONE <generated>
        //     <prompt> <prompt_ms> <decode_ms> <finish> <accepted> <offered> <reused>`.
        //
        // Either way nothing is re-read beyond that tail, so a turn pays only for what it adds and what it answers.
        // ---- the conversation cache's RAM budget: a checkpoint is the running state (~64 MiB on qwen35moe, ~118 MiB
        // on GLM-5.3); the cache takes what it holds, up to 8 GiB, and less when little RAM is left free once the
        // model is loaded (the expert arena and the VRAM cache are allocated by now).  --prompt-cache N wins.
        int64_t cache_ram_budget = o.prompt_cache_ram_mib << 20;
        const uint64_t free_ram0 = host_available_bytes();
        const uint64_t reserve0 = std::min<uint64_t>(512ULL << 20, free_ram0 / 4);   // the OS and request buffers
        if (free_ram0 > reserve0)
            cache_ram_budget = std::min<int64_t>(cache_ram_budget, (int64_t) (free_ram0 - reserve0));
        if (o.serve && o.prompt_cache > 0 && !o.prompt_cache_given) {
            const ConvStateSizes cz = conv_state_sizes(g);
            const int64_t per = (int64_t) (cz.gdn + cz.ple + cz.tail * (size_t) g.n_qsa_layers()) + (1 << 20);
            const uint64_t free_ram = free_ram0;
            int64_t budget = cache_ram_budget;
            int64_t slots = per > 0 ? budget / per : o.prompt_cache;
            if (slots < 1 && free_ram > (uint64_t) per) slots = 1;   // one conversation is always worth keeping
            slots = std::clamp<int64_t>(slots, 0, 256);
            std::fprintf(stderr, "mntq serve: conversation cache: %lld checkpoints of %.1f MiB (budget %.1f GiB, "
                                 "free RAM %.1f GiB)\n", (long long) slots, (double) per / 1048576.0,
                         (double) o.prompt_cache_ram_mib / 1024.0, (double) free_ram / 1073741824.0);
            o.prompt_cache = (int) slots;
        }
        if ((o.repl || native_serve) && native_pack) {
            auto turn_failed = [&](const std::string& m) {
                std::fprintf(stderr, "mntq repl: %s\n", m.c_str());
                std::printf("ERR %s\n", m.c_str());
                std::fflush(stdout);
            };
            // THE STATE'S OWN RECORD OF ITSELF: the tokens the resident sequence represents, positions 0..p, the
            // last of them (the pending `x`) not yet committed.  `--serve` sends the whole conversation every
            // request, so this is the record its prefix is matched against; `--repl` only ever needs the tail.
            std::vector<int64_t> hist;
            bool fresh = false;
            // CONVERSATION CHECKPOINTS.  A K/V cache can be truncated at any position; a GDN recurrence (and a
            // QSA indexer tail) cannot, so prefix reuse needs a snapshot of the running state at every point a
            // client may branch from: the system-prompt root, each turn boundary, the generation seam (`open=N`,
            // where a re-sent turn drops the `<think>` block), and - for prompts with no turn tokens - periodic
            // chunk ends.  Kept as a chain sorted by length; the shortest (root) is pinned and the rest rotate on
            // LRU (`--prompt-cache N`, ~63 MiB each on qwen35moe).  A request resumes from the LONGEST checkpoint
            // whose tokens are a prefix of its own, so a divergence in an older tool turn re-reads only from
            // there - the llama.cpp prompt cache's behaviour, which one generation-seam checkpoint cannot give.
            std::vector<ConvCheckpoint> checks;
            uint64_t check_clock = 0;
            std::vector<uint64_t> req_keep;   // keep=<hash>,... of the current request (see the other serve loop)
            int64_t req_minreuse = 0;         // minreuse=N (see the other serve loop)
            // IMAGE REQUESTS (GENI): `row_ptr` is a row per prompt position (null: the token's own embedding) and
            // `img_rows` its backing store, for the chunked prompt path to embed a picture's <|image_pad|> cells in
            // place.  `req_imgs`/`live_imgs` are the pictures among the current request's and the resident state's
            // tokens: token ids alone do NOT tell two prompts apart, because a picture is a RUN of identical
            // <|image_pad|> tokens whichever picture it holds (see ImgKey), so a checkpoint is only reused when its
            // pictures match too.  `mrope_identity` tracks whether the device tables still hold the identity.
            constexpr int64_t kImagePad = 248056;   // qwen4exp.ple.image_token_id (the PLE hash reads it for image cells)
            bool geni_req = false;                  // the current request carried a picture
            bool mrope_identity = true;             // the device tables hold the identity (no picture is resident)
            std::vector<float> img_rows;            // the current request's embeddings, in prompt order
            std::vector<const float*> row_ptr;      // ... and a row per prompt position (null: the token's embedding)
            std::vector<ImgKey> live_imgs, req_imgs;
            const auto imgs_below = [](const std::vector<ImgKey>& all, int64_t L) {
                std::vector<ImgKey> v;
                for (const ImgKey& k : all) if (k.start < L) v.push_back(k);
                return v;
            };
            // FULL CONVERSATION SNAPSHOTS.  The chain above only follows one branch of history: another
            // conversation overwrites the positional K/V, so its checkpoints cannot come back.  A snapshot keeps a
            // conversation's running state and the K/V cells it actually used, so it starts at ~64 MiB (the GDN
            // recurrence) and grows by ~1.1 KiB per token - not the whole 786 MiB session arena.
            struct ConvSnapshot {
                std::vector<int32_t> ids;
                ConvCheckpoint base;          // gdn, ple, idx_tail: the running state
                std::vector<uint8_t> kv;      // the used K/V pages, in kv_arrays order
                std::vector<uint8_t> pooled;  // the indexer's complete pooled rows
                int32_t ple_prev[2] = {-1, -1};
                int32_t ple_token = -1;
                int32_t x = 0;
                uint64_t used = 0;
                uint64_t hits = 0;   // restores served (eviction prefers never-restored snapshots)
            };
            std::vector<ConvSnapshot> snaps;
            uint64_t snap_clock = 0;
            const strata::kernels::QsaShapes qsnap = [&] {
                strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
                s.n_head_kv = g.n_head_kv;
                s.head_dim = g.head_dim;
                s.idx_dim = g.idx_key_dim;
                return s;
            }();
            const ConvStateSizes cz0 = conv_state_sizes(g);
            const int64_t check_bytes = (int64_t) (cz0.gdn + cz0.ple + cz0.tail * (size_t) g.n_qsa_layers()) +
                                        (1 << 20);
            // Conversation snapshots ON by default (MNTQ_CONV_SNAPSHOTS=0 disables): they are the only
            // reuse that survives a branch switch - ctx_reset clears the checkpoint chain (its K/V
            // belongs to the sequence being left), so after any divergent request (e.g. a compaction
            // prompt) the previous conversation could only be re-read from token 0.  A snapshot carries
            // its own K/V copy, so restoring it needs no re-read of the shared prefix.
            bool snap_on = [&] {
                const char* v = std::getenv("MNTQ_CONV_SNAPSHOTS");
                if (v != nullptr && v[0] == '0') return false;
                return native_serve && stages.empty() && o.prompt_cache_ram_mib > 0 &&
                       g.n_qsa_layers() > 0 && ss.qsa_states[0].kv_mode == 0;
            }();
            // The snapshots get the full prompt-cache RAM budget: the checkpoint chain is count-capped
            // (o.prompt_cache), not byte-capped, and its checkpoints die at every branch switch anyway -
            // subtracting their worst-case size here (the old formula) starved the snapshots to ~1 GiB,
            // so a divergent request's own snapshots evicted the working conversation's and the next
            // turn re-read from token 0.
            const int64_t snap_budget = std::max<int64_t>(0, cache_ram_budget);
            snap_on = snap_on && snap_budget > 0;
            if (snap_on)
                std::fprintf(stderr, "mntq serve: conversation snapshots: %.1f GiB for growing states (%d checkpoints)\n",
                             (double) snap_budget / 1073741824.0, o.prompt_cache);
            // The reader thread's own flag (set up below): a STOP has to reach a request that is still running.
            std::atomic<bool> stop_req{false};
            // Prompt progress for the server window; the qwen35moe prefill callback reports each chunk against
            // these (the artifact path above has its own, in a different scope).
            int64_t pp_total = 0, pp_from = 0;
            Clock::time_point pp_t0 = Clock::now();
            // A NEW CONVERSATION ON THE SAME RESIDENCY (`RESET`, the page's New chat; also a `--serve` request
            // whose conversation is not a continuation of this state).  Everything that makes the current
            // sequence what it is goes back to its start - the K/V, the GDN recurrence and the PLE history
            // through `session_zero`, the verifier's window bookkeeping, the draft layer's own K/V - while the
            // weights, the VRAM expert tier and the RAM pool stay exactly where they are.  The next `GEN` then
            // carries a WHOLE prompt rather than a delta (`fresh`): there is no pending token to read back,
            // because the sequence that token belonged to no longer exists.
            auto ctx_reset = [&]() -> bool {
                // The last turn's windows ran on the verifier's and the drafter's OWN streams, and neither waits
                // on the session's: drain everything before a single byte is overwritten, or the zeroing races a
                // window still reading the cells it clears.
                auto synced = [&](const char* what) {
                    const cudaError_t se = cudaDeviceSynchronize();
                    if (se == cudaSuccess) return true;
                    std::fprintf(stderr, "mntq repl: ctx_reset: cudaDeviceSynchronize %s: %s\n", what,
                                 cudaGetErrorString(se));
                    cudaGetLastError();   // (a stale error must not mask the next step's)
                    return false;
                };
                if (!synced("after the last turn")) return false;
                strata::core::session_zero(ss, g, nullptr, main_cs);
                if (use_mtp) mtp.reset();
                if (o.suffix_draft > 0) sfx.reset();
                // and wait for the zeroing itself: the next window runs on another stream again.
                if (!synced("after the reset")) return false;
                ver.reset();
                // The chunked serve prompt path's module holds device state from the sequence that just ended; a
                // new conversation must build it again (a reused module decoded the next prompt to CJK garbage).
                q4pf.reset();
                q4pf_borrowed = false;
                hist.clear();
                live_imgs.clear();
                // The checkpoint chain survives: a checkpoint is only ever restored when its token
                // prefix matches the request exactly (the search below verifies every id), and the
                // K/V cells below its cut then hold exactly those tokens' KV whoever wrote them - so
                // a post-compaction turn can restore the last pre-divergence checkpoint instead of
                // re-reading from token 0.  (Snapshots above carry their own KV and also survive.)
                p = 0;
                x = 0;
                fresh = true;
                return true;
            };
            // Snapshot the running state at the current position (`hist.size() == p`) unless an equal
            // snapshot (same length AND same tokens - the chain now survives branch switches, so a
            // same-length checkpoint from the other branch must not suppress this one) already exists.
            // Sorted by length so the chain stays a chain; eviction pins the root and drops the least
            // recently used leaf (conv_cache.hpp).  Only the GDN recurrence, the QSA tails and the PLE
            // history are copied - the positional K/V under the cut stays put and the tail overwrites it.
            // save_check_ids: same, for an explicit token prefix - the chunked read calls it at chunk
            // boundaries mid-read (hist does not name the in-flight prefix there), so a checkpoint exists
            // near the start of the prompt for a later divergent continuation to restore from.
            auto save_check_ids = [&](const std::vector<int64_t>& ids_all, const char* why) {
                const int64_t at_pos = (int64_t) ids_all.size();
                if (o.prompt_cache <= 0 || !native_serve || !stages.empty() || at_pos < 1)
                    return;
                const uint64_t hh = strata::program::conv_cache::token_hash(ids_all);
                const std::vector<ImgKey> cimgs = imgs_below(req_imgs, at_pos);
                for (auto& c : checks)
                    if ((int64_t) c.ids.size() == at_pos && c.hash == hh && c.imgs == cimgs) {
                        c.used = ++check_clock;
                        return;
                    }
                // Placement: a save too close to the deepest checkpoint on this branch buys almost no
                // shorter re-read for a full running-state copy (~118 MiB + a device sync).  Chunk saves
                // stride by --checkpoint-stride new tokens; turn/generation saves need >= 512.  The first
                // checkpoint on a branch (the root) always saves.
                {
                    int64_t prev_len = 0;
                    for (const auto& q : checks) {
                        const int64_t ql = (int64_t) q.ids.size();
                        if (ql >= at_pos || ql <= prev_len) continue;
                        bool pref = true;
                        for (int64_t j = 0; j < ql; ++j)
                            if (q.ids[(size_t) j] != (int32_t) ids_all[(size_t) j]) { pref = false; break; }
                        if (pref) prev_len = ql;
                    }
                    const int64_t min_delta = why != nullptr && std::strcmp(why, "generation") == 0
                        ? 512 : o.prompt_cache_every;
                    if (prev_len > 0 && at_pos - prev_len < min_delta) return;
                }
                ConvCheckpoint c;
                if (cudaDeviceSynchronize() != cudaSuccess || !checkpoint_save(c, ss, g)) {
                    std::fprintf(stderr, "mntq repl: checkpoint at %lld NOT saved\n", (long long) at_pos);
                    return;
                }
                c.ids.assign(ids_all.begin(), ids_all.end());
                c.hash = strata::program::conv_cache::token_hash(c.ids);
                c.imgs = cimgs;
                c.used = ++check_clock;
                const auto at = std::upper_bound(checks.begin(), checks.end(), at_pos,
                    [](int64_t v, const ConvCheckpoint& q) { return v < (int64_t) q.ids.size(); });
                checks.insert(at, std::move(c));
                while ((int64_t) checks.size() > o.prompt_cache) {
                    std::vector<uint64_t> stamps, hashes;
                    stamps.reserve(checks.size());
                    hashes.reserve(checks.size());
                    for (const auto& q : checks) {
                        stamps.push_back(q.used);
                        hashes.push_back(q.hash);
                    }
                    // Protect the shortest checkpoint of each conversation root (first 64 ids): it is
                    // the one a post-compaction continuation can still restore (the compacted prompt
                    // shares only the early prefix with the pre-compaction conversation), so a long
                    // divergent read's own chunk checkpoints must not evict it en masse.  Candidates:
                    // non-shortest, non-keep-protected, LRU first; else the stock policy.
                    auto root_hash = [](const ConvCheckpoint& q) {
                        const size_t m = std::min<size_t>(q.ids.size(), 64);
                        return fnv1a(q.ids.data(), m * sizeof(int32_t));
                    };
                    // LRU by last-use stamp (the just-inserted checkpoint is never its own victim: with a
                    // hits-first preference it self-evicts whenever it is the only never-restored entry -
                    // seen live 2026-12-22, every chunk save logging slot=<size> and vanishing, restores
                    // pinned at an old checkpoint).  hits stays telemetry/future policy, not eviction order.
                    const uint64_t fresh_stamp = stamps.empty() ? 0 : *std::max_element(stamps.begin(), stamps.end());
                    size_t victim = checks.size();
                    for (size_t i = 0; i < checks.size(); ++i) {
                        if (stamps[i] == fresh_stamp) continue;   // the entry this save just inserted
                        bool shortest = true;
                        for (size_t j = 0; j < checks.size() && shortest; ++j)
                            if (j != i && root_hash(checks[j]) == root_hash(checks[i]) &&
                                checks[j].ids.size() < checks[i].ids.size())
                                shortest = false;
                        bool kept = false;
                        for (uint64_t kh : req_keep)
                            if (hashes[i] == kh) kept = true;
                        if (shortest || kept) continue;
                        if (victim == checks.size() || stamps[i] < stamps[victim])
                            victim = i;
                    }
                    if (victim == checks.size())
                        victim = strata::program::conv_cache::eviction_victim(
                            stamps.data(), hashes.data(), req_keep.data(), req_keep.size(), stamps.size(),
                            o.prompt_cache);
                    checks.erase(checks.begin() + (ptrdiff_t) victim);
                }
                std::fprintf(stderr, "mntq repl:   -> checkpoint at %lld (%s), %zu in chain\n",
                             (long long) at_pos, why, checks.size());
                {
                    size_t slot = checks.size();
                    int64_t ram = 0;
                    for (size_t i = 0; i < checks.size(); ++i) {
                        ram += (int64_t) (checks[i].gdn.size() + checks[i].ple.size() + checks[i].tails.size() +
                                          checks[i].ids.size() * sizeof(int32_t));
                        if ((int64_t) checks[i].ids.size() == at_pos && checks[i].hash == hh) slot = i;
                    }
                    for (const auto& s : snaps)
                        ram += (int64_t) (s.base.gdn.size() + s.base.ple.size() + s.base.tails.size() + s.kv.size() +
                                          s.pooled.size());
                    std::fprintf(stderr, "mntq repl:   -> CHECKPOINT_SAVED slot=%zu pos=%lld ram_used=%.1f MiB\n",
                                 slot, (long long) at_pos, (double) ram / 1048576.0);
                }
            };
            auto save_check = [&](const char* why) {
                if (p < 1 || (size_t) p != hist.size()) return;
                save_check_ids(hist, why);
            };
            // The K/V arrays of a state and the bytes per (cell, head) row: fp16, INT8, Q4 or hybrid.
            auto snap_kv_arrays = [&](strata::core::QsaState& st) {
                std::vector<std::pair<void*, int64_t>> a;
                const int64_t kvb = qsnap.head_dim;
                const int64_t scb = (qsnap.head_dim / 64) * 2;
                const int64_t q4b = (int64_t) strata::kernels::kv_q4_bytes_per_head((int) qsnap.head_dim);
                if (st.kv_q4) a = {{st.k_q4, q4b}, {st.v_q4, q4b}};
                else if (st.kv_hybrid) a = {{st.k_q, kvb}, {st.v_q4, q4b}, {st.k_scale, scb}};
                else if (st.kv_int8) a = {{st.k_q, kvb}, {st.v_q, kvb}, {st.k_scale, scb}, {st.v_scale, scb}};
                else a = {{st.k_pool, qsnap.head_dim * 2}, {st.v_pool, qsnap.head_dim * 2}};
                return a;
            };
            auto snap_bytes_of = [&](const ConvSnapshot& s) -> int64_t {
                return (int64_t) (s.base.gdn.size() + s.base.ple.size() + s.base.tails.size() + s.kv.size() +
                                  s.pooled.size());
            };
            // A conversation snapshot: the running state (checkpoint_save) plus the K/V cells this conversation
            // actually used and the indexer's complete pooled rows.  It starts at the ~64 MiB running state and
            // grows by ~1.1 KiB per token, instead of copying the whole 786 MiB session arena.
            auto save_snap = [&](const char* why) {
                if (!snap_on || p < 1 || (size_t) p != hist.size()) return;
                for (auto& s : snaps)
                    if ((int64_t) s.ids.size() == p && std::equal(s.ids.begin(), s.ids.end(), hist.begin()) &&
                        s.base.imgs == imgs_below(req_imgs, p)) {
                        s.used = ++snap_clock;
                        return;
                    }
                if (cudaDeviceSynchronize() != cudaSuccess) return;
                const int64_t L = p;
                const int64_t pages = (L + qsnap.page_size - 1) / qsnap.page_size;
                int64_t kv_bytes = 0;
                for (int64_t i = 0; i < g.n_qsa_layers(); ++i)
                    for (const auto& [pool, w] : snap_kv_arrays(ss.qsa_states[i]))
                        kv_bytes += pages * qsnap.n_head_kv * qsnap.page_size * w;
                const int64_t pooled_bytes = (L / qsnap.idx_block) * qsnap.idx_dim * 4 * g.n_qsa_layers();
                const int64_t new_bytes = check_bytes + kv_bytes + pooled_bytes;
                // The RAM cap is strict: a snapshot that alone exceeds it is skipped (logged), never
                // allocated over budget and never allowed to fail the turn.
                if (new_bytes > snap_budget) {
                    std::fprintf(stderr, "mntq repl: conversation snapshot at %lld skipped (%.1f MiB over the "
                                         "%.1f MiB checkpoint RAM cap)\n",
                                 (long long) p, (double) new_bytes / 1048576.0,
                                 (double) snap_budget / 1048576.0);
                    return;
                }
                // Make room BEFORE allocating: the peak must stay inside the budget.
                while (!snaps.empty()) {
                    int64_t total = new_bytes;
                    for (const auto& q : snaps) total += snap_bytes_of(q);
                    if (total <= snap_budget) break;
                    // Victim: the least recently used snapshot that is NOT the shortest of its
                    // conversation root (first 64 ids).  The shortest snapshot is the one a
                    // post-compaction continuation can still restore (its prompt shares only the
                    // early prefix with the pre-compaction conversation), so a divergent request's
                    // own large snapshots must not evict it - they evict longer same-root snapshots
                    // and, failing those, the LRU snapshot overall.
                    auto root_hash = [](const ConvSnapshot& q) {
                        const size_t m = std::min<size_t>(q.ids.size(), 64);
                        return fnv1a(q.ids.data(), m * sizeof(int32_t));
                    };
                    size_t v = snaps.size();
                    for (size_t i = 0; i < snaps.size(); ++i) {
                        bool shortest = true;
                        for (size_t j = 0; j < snaps.size() && shortest; ++j)
                            if (j != i && root_hash(snaps[j]) == root_hash(snaps[i]) &&
                                snaps[j].ids.size() < snaps[i].ids.size())
                                shortest = false;
                        if (shortest) continue;
                        if (v == snaps.size() || snaps[i].used < snaps[v].used) v = i;
                    }
                    if (v == snaps.size()) {
                        v = 0;
                        for (size_t i = 1; i < snaps.size(); ++i)
                            if (snaps[i].used < snaps[v].used) v = i;
                    }
                    snaps.erase(snaps.begin() + (ptrdiff_t) v);
                }
                ConvSnapshot s;
                if (std::getenv("MNTQ_SNAP_DEBUG") != nullptr)
                    std::fprintf(stderr, "mntq snapdbg: entry L=%lld pages=%lld kv=%lld pooled=%lld\n",
                                 (long long) p, (long long) pages, (long long) kv_bytes, (long long) pooled_bytes);
                if (!checkpoint_save(s.base, ss, g)) {
                    std::fprintf(stderr, "mntq repl: conversation snapshot at %lld NOT saved\n", (long long) p);
                    return;
                }
                s.ids.resize(hist.size());
                for (size_t i = 0; i < hist.size(); ++i) s.ids[i] = (int32_t) hist[i];
                s.base.imgs = imgs_below(req_imgs, L);
                if (std::getenv("MNTQ_SNAP_DEBUG") != nullptr) std::fprintf(stderr, "mntq snapdbg: base saved\n");
                s.kv.resize((size_t) kv_bytes);
                if (std::getenv("MNTQ_SNAP_DEBUG") != nullptr) std::fprintf(stderr, "mntq snapdbg: kv resized\n");
                size_t at = 0;
                for (int64_t i = 0; i < g.n_qsa_layers(); ++i)
                    for (const auto& [pool, w] : snap_kv_arrays(ss.qsa_states[i])) {
                        const size_t bytes = (size_t) (pages * qsnap.n_head_kv * qsnap.page_size * w);
                        if (cudaMemcpy(s.kv.data() + at, pool, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                            std::fprintf(stderr, "mntq repl: conversation snapshot at %lld NOT saved\n",
                                         (long long) p);
                            return;
                        }
                        at += bytes;
                    }
                if (std::getenv("MNTQ_SNAP_DEBUG") != nullptr)
                    std::fprintf(stderr, "mntq snapdbg: kv copied at=%zu\n", at);
                s.pooled.resize((size_t) pooled_bytes);
                at = 0;
                for (int64_t i = 0; i < g.n_qsa_layers(); ++i) {
                    const size_t bytes = (size_t) ((L / qsnap.idx_block) * qsnap.idx_dim * 4);
                    if (bytes && cudaMemcpy(s.pooled.data() + at, ss.qsa_states[i].idx_pooled, bytes,
                                            cudaMemcpyDeviceToHost) != cudaSuccess) {
                        std::fprintf(stderr, "mntq repl: conversation snapshot at %lld NOT saved\n", (long long) p);
                        return;
                    }
                    at += bytes;
                }
                s.ple_prev[0] = ss.ple_prev[0];
                s.ple_prev[1] = ss.ple_prev[1];
                s.ple_token = ss.ple_token;
                s.x = x;
                s.used = ++snap_clock;
                snaps.push_back(std::move(s));
                std::fprintf(stderr, "mntq repl:   -> conversation snapshot at %lld (%s), %zu in RAM, %.1f MiB\n",
                             (long long) p, why, snaps.size(), (double) new_bytes / 1048576.0);
                {
                    int64_t ram = 0;
                    for (const auto& q : snaps)
                        ram += (int64_t) (q.base.gdn.size() + q.base.ple.size() + q.base.tails.size() + q.kv.size() +
                                          q.pooled.size());
                    std::fprintf(stderr, "mntq repl:   -> CHECKPOINT_SAVED slot=%zu pos=%lld ram_used=%.1f MiB\n",
                                 snaps.size() - 1, (long long) p, (double) ram / 1048576.0);
                }
            };
            // Read a turn's tokens.  `t[0]` is the token pending at the current position `p` (the last one the
            // engine emitted), the rest follow it; every token but the last is committed and the last becomes the
            // new `x` - the same invariant the decode loop above starts from.  A long prompt is many windows, so
            // each one beats the progress clock (the serve watchdog ends the process after 60 s of silence).
            auto read_turn = [&](const std::vector<int64_t>& t, std::string& e) -> bool {
                // A prompt read must not feed the adaptive tier's usage counters: its broad routing would swap
                // the decode hot-set away on the next adapt (RustingStrata's `settle`).  Restored on every exit.
                // STRATA_SETTLE=0 restores the old behaviour (the prompt's routing counts).
                const char* settle_env = std::getenv("STRATA_SETTLE");
                const bool settle = settle_env == nullptr || std::atoi(settle_env) != 0;
                struct UsageOff {
                    bool* f; bool prev; bool on;
                    ~UsageOff() { if (on) *f = prev; }
                } usage_off{&drive.d.record_usage, drive.d.record_usage, settle};
                if (settle) drive.d.record_usage = false;
                // ---- qwen35moe reads its prompts through its own chunk path.  A serve turn IS a prompt, so
                // this is the path a real request takes; the verify windows below stay for every other native
                // architecture and as the fallback when the module cannot be set up (no `--prefill`, no room).
                if (qm_prompt && o.prefill_chunk > 0 && (int64_t) t.size() > 1 && !use_dflash && !use_df2pak) {
                    // qwen35moe's chunk path can BORROW the expert cache's tail, the GLM path's lend/refill: the
                    // arena is laid out over the cache's last slots, whose experts are un-admitted here, streamed
                    // during the prompt (they were misses anyway) and refilled from the RAM arena when it ends.
                    // That is what lets the decode cache keep the slots the arena used to take - ~1800 vs ~400 on
                    // an 8 GB card, and the ~20% decode that goes with them.
                    int64_t qk = 0;                    // cache slots the arena needs from the tail
                    int32_t qfirst = -1;               // the first of them
                    const bool can_borrow = !o.no_prefill_borrow && o.expert_cache > 0 && xcache.valid() &&
                                            !host_res.empty() && d_res != nullptr;
                    // The startup sizing fit the chunk against the pre-shrink cache estimate; the cache as
                    // written can be smaller, and then the 4096 arena no longer fits beside a real decode
                    // cache.  Halve the chunk until it does instead of giving up on the batched path (which
                    // left serve prompts to the verify windows at decode speed on this box).
                    int64_t qchunk = o.prefill_chunk;
                    if (can_borrow) {
                        const int64_t blob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
                        for (int64_t c = o.prefill_chunk; c >= 256; c /= 2) {
                            const uint64_t need = strata::prefill::Qwen35MoePrefill::bytes_needed(g, ss, c);
                            int64_t k = (int64_t) ((need + (uint64_t) blob - 1) / (uint64_t) blob);
                            if (xcache.slot_offsets() != nullptr) {   // sized slots: take from the end until they hold it
                                k = 0;
                                while (k < xcache.slots() &&
                                       (uint64_t) (xcache.bytes() - (int64_t) xcache.slot_offsets()[xcache.slots() - k]) <
                                           need)
                                    ++k;
                            }
                            // keep a real decode cache, and cap what the arena may take by BYTES (slot sizes vary in
                            // a sized native cache, so a slot-count cap is wrong in both directions)
                            if (k > 0) {
                                const uint64_t tail =
                                    xcache.slot_offsets() != nullptr
                                        ? (uint64_t) (xcache.bytes() - (int64_t) xcache.slot_offsets()[xcache.slots() - k])
                                        : (uint64_t) k * (uint64_t) blob;
                                if ((int64_t) (xcache.slots() - k) >= 256 &&
                                    tail * 100 <= 85 * (uint64_t) xcache.bytes()) {
                                    qk = k;
                                    qfirst = (int32_t) (xcache.slots() - k);
                                    qchunk = c;
                                    break;
                                }
                            }
                            if (c == 256) break;
                        }
                    }
                    std::vector<std::pair<int32_t, int32_t>> qlent;   // (residency index, slot), refilled below
                    if (qk > 0) {
                        for (size_t i = 0; i < host_res.size(); ++i)
                            if (host_res[i] >= qfirst) {
                                qlent.emplace_back((int32_t) i, host_res[i]);
                                host_res[i] = strata::core::kNotResident;
                            }
                        cudaMemcpy(d_res, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
                    }
                    // Give the slots back on EVERY exit: a failed or cancelled prompt must not leave the decode
                    // cache short of the experts it lent the arena.
                    auto refill_lent = [&] {
                        if (qlent.empty()) return;
                        cudaStreamSynchronize((cudaStream_t) main_cs);   // the arena is no longer written
                        std::string re;
                        for (const auto& [i, slot] : qlent) {
                            const int64_t l = i / g.n_expert, ex = i % g.n_expert;
                            const uint8_t* b = srcp != nullptr ? srcp->blob(l, ex) : nullptr;
                            const int64_t nb = (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(l);
                            if (b != nullptr && xcache.fill_slot_blocking(slot, b, re, nb))
                                host_res[(size_t) i] = slot;
                            else
                                std::fprintf(stderr, "mntq repl: refilling a lent cache slot failed: %s\n", re.c_str());
                        }
                        cudaMemcpy(d_res, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
                        std::fprintf(stderr, "mntq repl: prompt path refilled %zu lent cache slots\n", qlent.size());
                        qlent.clear();
                    };
                    const bool qwen_own = !qm_borrow;   // the module allocates its own arena (sizing left room)
                    if (!qpf && (qk > 0 || qwen_own)) {
                        auto m = std::make_unique<strata::prefill::Qwen35MoePrefill>();
                        std::string ie;
                        const uint64_t qborrow_bytes =
                            qk <= 0 ? 0
                                    : xcache.slot_offsets() != nullptr
                                          ? (uint64_t) (xcache.bytes() - (int64_t) xcache.slot_offsets()[qfirst])
                                          : (uint64_t) qk *
                                                (uint64_t) strata::kernels::cpu::expert_layout().max_blob;
                        if (m->init(wt, g, ss, srcp, o.expert_cache > 0 ? &xcache : nullptr,
                                    host_res.empty() ? nullptr : host_res.data(), qchunk, main_cs, ie, &pool,
                                    qk > 0 ? xcache.device_slot(qfirst) : nullptr, qborrow_bytes)) {
                            std::fprintf(stderr, "mntq repl: qwen35moe prompt path: %lld-token chunks, %.1f MiB of "
                                                 "buffers%s\n", (long long) m->chunk(),
                                         (double) strata::prefill::Qwen35MoePrefill::bytes_needed(g, ss, m->chunk()) /
                                             1048576.0,
                                         qk > 0 ? " (borrowed from the expert cache)" : "");
                            qpf = std::move(m);
                            qpf_borrowed = qk > 0;
                        } else {
                            std::fprintf(stderr, "mntq repl: %s; reading prompts through verify windows\n", ie.c_str());
                        }
                    }
                    // A borrowed module may only run when this request lent it the region; an own-arena one always.
                    const bool qwen_run = qpf && (qk > 0 || !qpf_borrowed);
                    if (qwen_run) {
                        const int64_t base0 = p;
                        std::function<bool(const float*, int64_t, int64_t, std::string&)> mh;
                        if (use_mtp)
                            mh = [&](const float* R_rows, int64_t T, int64_t p0, std::string& ee) -> bool {
                                // cell i pairs R_i with the token at i + 1: the turn's own next token, the
                                // last of them being the pending `x` - every one of them is in `t`.
                                std::vector<int32_t> nxt((size_t) T);
                                for (int64_t q = 0; q < T; ++q)
                                    nxt[(size_t) q] = (int32_t) t[(size_t) (p0 - base0 + q + 1)];
                                return mtp.prefill(R_rows, nxt.data(), T, p0, ee);
                            };
                        qpf->on_chunk = [&, mh](const float* R_rows, int64_t T, int64_t p0, std::string& ee) -> bool {
                            strata::core::progress_beat();   // a chunk can outlast the serve watchdog's silence
                            if (!dump_prompt_rows(R_rows, T, p0, ee) || (mh && !mh(R_rows, T, p0, ee))) return false;
                            if (o.serve) {
                                // PP <position reached> <prompt tokens> <ms> <fresh tok/s> <reused>: the native
                                // qwen35moe path used to read a whole prompt without reporting chunks, so the
                                // server's "reading the prompt" line showed the total even when a checkpoint
                                // restored most of it.  The reused prefix is the 5th field, as in the artifact path.
                                // The last prompt token is the pending one and is consumed by the first decode window.
                                // Count it here so the chunk bar and the closing bar both finish at pp_total.
                                const int64_t done = std::min(pp_total, p0 + T + 1);
                                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
                                std::printf("PP %lld %lld %.0f %.1f %lld\n", (long long) done,
                                            (long long) pp_total, ms,
                                            ms > 0.0 ? 1000.0 * (double) (done - pp_from) / ms : 0.0,
                                            (long long) pp_from);
                                strata::core::progress_at("reading the prompt (native qwen), done up to token", done);
                                std::fflush(stdout);
                            }
                            return true;
                        };
                        qpf->should_stop = [&] { return stop_req.load(); };
                        const bool ran = guarded([&] { return qpf->run(t.data(), (int64_t) t.size() - 1, base0, e); }, e);
                        refill_lent();   // the prompt is read: the cache gets its slots back
                        if (ran) {
                            if (native_serve)
                                for (size_t q = 0; q + 1 < t.size(); ++q) hist.push_back(t[q]);
                            p = base0 + (int64_t) t.size() - 1;
                            x = (int32_t) t.back();
                            return true;
                        }
                        if (stop_req.load()) { e = "cancelled"; return false; }
                        // The chunk path could not run - cuBLAS/host RAM is the usual reason on a 32 GB PC with a
                        // ~20 GB model.  Fall through to the verify windows below (no cuBLAS): slower, but the
                        // turn still answers instead of failing.  The failure happens at the GEMM handle, before
                        // any position is written, so `p`/`x` still describe the pending token.
                        std::fprintf(stderr, "mntq repl: the chunk prompt read failed (%s); reading the prompt "
                                             "through verify windows\n", e.c_str());
                        e.clear();
                    }
                    refill_lent();   // the module could not be set up: give the slots back before the windows
                }
                // MNTQ_DUMP_R_FILE (diagnostic): append final residuals every 64th position, both read paths,
                // so chunked-vs-window divergence can be profiled per position (records: int64 pos + row).
                auto dump_r_rows = [&](const float* R, int64_t T, int64_t p0) {
                    static const char* df = std::getenv("MNTQ_DUMP_R_FILE");
                    if (df == nullptr) return;
                    const int64_t stride = (int64_t) (g.residual_streams() * g.n_embd);
                    std::vector<float> row((size_t) stride);
                    if (std::FILE* f = std::fopen(df, "ab")) {
                        for (int64_t t = 0; t < T; ++t) {
                            const int64_t pos = p0 + t;
                            if (pos % 64 != 0 && pos >= 256) continue;
                            if (cudaMemcpy(row.data(), R + (size_t) t * (size_t) stride,
                                           (size_t) stride * sizeof(float),
                                           cudaMemcpyDeviceToHost) != cudaSuccess)
                                break;
                            std::fwrite(&pos, sizeof pos, 1, f);
                            std::fwrite(row.data(), sizeof(float), row.size(), f);
                        }
                        std::fclose(f);
                    }
                };
                // ---- qwen4exp: the generic chunked Prefill, the same read the command line uses (the verify
                // windows cost ~10 ms a token at 4K; the chunked path measured 0.7 ms).  It is the serve
                // default (see q4_prefill_on below).  The read must still start with a
                // full chunk (the padding rows past its picks, below), and the module's chunk floor is 256
                // tokens, so a segment under that stays on the windows.  The module allocates its OWN buffers here, never the cache tail: over borrowed
                // slots the second and later reads of a process degenerate (`N N N` from token 2 after a reset,
                // and on deltas after a dozen decode tokens) with finite, sane-scale state - every carved buffer
                // zeroed and residency audited clean, the read's residual bit-identical to the own-buffers run,
                // yet the reply loops.  Own buffers (the command line's fallback when nothing lends) are clean
                // in every arm measured; until the borrowed-region interaction is found, they are the serve path.
                // ON by default (the chunked read).  It was briefly default-off (2026-12-13) when its
                // output diverged from the token path's (token-2 logit gap -0.28 vs window +0.75 on the
                // captured 9,523-token prompt, greedy confabulating missing definitions); the cause was
                // a hardcoded 24-head Q layout in the prefill QSA section - this geometry has 16 Q
                // heads, so split_q/rope/gate_attn scrambled Q for every token after the first in each
                // chunk.  Fixed to the geometry's head counts; chunked now matches the window read
                // (gap +0.74).  MNTQ_SERVE_PREFILL=0 restores the window read for every segment.
                static const bool q4_prefill_on = [] {
                    const char* v = std::getenv("MNTQ_SERVE_PREFILL");
                    return v == nullptr || std::atoi(v) != 0;   // on unless MNTQ_SERVE_PREFILL=0
                }();
                // A module carved for a longer chunk must not read a shorter segment: the MoE's padding rows past
                // this chunk's picks then hold whatever the borrowed slots held when the module was built - pristine
                // at the first prompt, expert blobs after a refill, and those bytes are NaN as floats.  0 * NaN
                // poisons the block: the serve `N N N`.  Every chunked read therefore starts with a full chunk; a
                // segment shorter than the module's chunk stays on the verify windows.
                // A module left from an earlier read sat over slots the refill gave back to the experts, so its
                // buffers are gone.  Rebuild it for every read; the carve then matches THIS read's size (a delta
                // can be shorter than the prompt before it).
                // MNTQ_SERVE_PREFILL_TAIL=N (diagnostic): the chunk path reads all but the last N tokens and
                // the verify windows below read the tail - bisects whether the chunked read's exported state
                // (KV/GDN/PLE/indexer) or its numerics carry the serve-vs-dump divergence.
                static const int64_t prefill_tail = [] {
                    const char* v = std::getenv("MNTQ_SERVE_PREFILL_TAIL");
                    return v != nullptr ? std::atoll(v) : 0;
                }();
                int64_t window_from = 0;   // tokens the chunk path already read (tail mode)
                if (q4pf != nullptr && !read_fresh) { q4pf.reset(); q4pf_borrowed = false; }
                const bool q4_fits = q4pf == nullptr || (int64_t) t.size() - 1 >= q4pf->chunk();
                // An image request always takes the chunked read, even below the 256-token floor the text path
                // uses: only this path embeds a picture's <|image_pad|> cells from `embd_rows` (the verify windows
                // below embed one token per row and would answer about a blank picture), and a picture prompt can
                // be shorter than 256 tokens (a small image) - the module reads it as one remainder chunk.
                if (!qm_prompt && q4_prefill_on && chunk_ok && q4_fits && o.prefill_chunk > 0 &&
                    ((int64_t) t.size() - 1 >= 256 || geni_req)) {
                    int64_t chunk = std::max<int64_t>(
                        256, std::min<int64_t>(o.prefill_auto ? 1024 : o.prefill_chunk, (int64_t) t.size() - 1));
                    int64_t qk = 0;
                    int32_t qfirst = -1;
                    const bool can_borrow = false;   // own buffers only in serve (see the comment above)
                    // The borrow must leave 256 slots and 15% of the cache's bytes.  A chunk that does not fit is no
                    // reason to hand the prompt to the verify windows: try half of it (2048 misses the 96-slot ring
                    // and 1024 drops to the 8-slot one, which needs far less).  Without a borrow the chunk is as asked.
                    while (can_borrow) {
                        const uint64_t need = strata::prefill::Prefill::bytes_needed(g, ss, chunk);
                        const int64_t blob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
                        qk = (int64_t) ((need + (uint64_t) blob - 1) / (uint64_t) blob);
                        if (xcache.slot_offsets() != nullptr) {
                            qk = 0;
                            while (qk < xcache.slots() &&
                                   (uint64_t) (xcache.bytes() - (int64_t) xcache.slot_offsets()[xcache.slots() - qk]) <
                                       need)
                                ++qk;
                        }
                        qfirst = -1;
                        if (qk > 0) {
                            const uint64_t tail =
                                xcache.slot_offsets() != nullptr
                                    ? (uint64_t) (xcache.bytes() - (int64_t) xcache.slot_offsets()[xcache.slots() - qk])
                                    : (uint64_t) qk * (uint64_t) blob;
                            if ((int64_t) (xcache.slots() - qk) < 256 || tail * 100 > 85 * (uint64_t) xcache.bytes())
                                qk = 0;
                            else
                                qfirst = (int32_t) (xcache.slots() - qk);
                        }
                        if (qk > 0 || chunk <= 512) break;
                        chunk = std::max<int64_t>(512, chunk - 256);
                    }
                    std::vector<std::pair<int32_t, int32_t>> qlent;
                    if (qk > 0) {
                        for (size_t i = 0; i < host_res.size(); ++i)
                            if (host_res[i] >= qfirst) {
                                qlent.emplace_back((int32_t) i, host_res[i]);
                                host_res[i] = strata::core::kNotResident;
                            }
                        cudaMemcpy(d_res, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
                    }
                    auto refill_q4 = [&] {
                        if (qlent.empty()) return;
                        cudaStreamSynchronize((cudaStream_t) main_cs);
                        std::string re;
                        for (const auto& [i, slot] : qlent) {
                            const int64_t l = i / g.n_expert, ex = i % g.n_expert;
                            const uint8_t* b = srcp != nullptr ? srcp->blob(l, ex) : nullptr;
                            const int64_t nb = (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(l);
                            if (b != nullptr && xcache.fill_slot_blocking(slot, b, re, nb))
                                host_res[(size_t) i] = slot;
                            else
                                std::fprintf(stderr, "mntq repl: refilling a lent cache slot failed: %s\n", re.c_str());
                        }
                        cudaMemcpy(d_res, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
                        std::fprintf(stderr, "mntq repl: prompt path refilled %zu lent cache slots\n", qlent.size());
                        qlent.clear();
                    };
                    if (!q4pf && (qk > 0 || !can_borrow)) {
                        const uint64_t bbytes =
                            qk <= 0 ? 0
                                    : xcache.slot_offsets() != nullptr
                                          ? (uint64_t) (xcache.bytes() - (int64_t) xcache.slot_offsets()[qfirst])
                                          : (uint64_t) qk * (uint64_t) strata::kernels::cpu::expert_layout().max_blob;
                        // Own buffers that do not fit at this chunk (a cache sized before this read, a
                        // longer prompt than the reserve assumed): halve the chunk and retry on a fresh
                        // module (the failed one's partial allocations are freed with it) down to 256,
                        // where the arena is a few hundred MiB. Only then hand the prompt to the verify
                        // windows - whose own allocations are the ones that used to kill the process here.
                        for (int64_t c_try = chunk;; c_try = std::max<int64_t>(256, c_try / 2)) {
                            auto m = std::make_unique<strata::prefill::Prefill>();
                            std::string ie;
                            if (m->init(wt, g, ss, srcp, o.expert_cache > 0 ? &xcache : nullptr,
                                        host_res.empty() ? nullptr : host_res.data(), c_try, main_cs, ie,
                                        qk > 0 ? xcache.device_slot(qfirst) : nullptr, bbytes)) {
                                // Automatic headroom preflight (init stage only, before any run, so no position
                                // or state has been written yet): the arena fitting is not enough - run() still
                                // allocates the MMQ scratch pool and cuBLAS state lazily, and on a card the
                                // expert cache has filled to ~100 MiB free those allocations fail mid-run
                                // ("prefill mmq: iota: out of memory") and the prompt drops to the 16-token
                                // verify windows.  Below the serve LOW threshold (256 MiB free with everything
                                // loaded), free this arena and halve the chunk instead: the smaller arena and
                                // its smaller MMQ tiles fit beside what is already resident, with no user
                                // config change.  At the 256 floor the module is accepted as-is.
                                size_t free_b = 0, total_b = 0;
                                cudaMemGetInfo(&free_b, &total_b);
                                if (c_try > 256 && (int64_t) (free_b >> 20) < 256) {
                                    std::fprintf(stderr, "mntq repl: qwen4 prompt path: %lld MiB of VRAM free after "
                                                         "a %lld-token arena; halving the chunk so the prompt's own "
                                                         "allocations fit\n",
                                                 (long long) (free_b >> 20), (long long) c_try);
                                    continue;
                                }
                                std::fprintf(stderr, "mntq repl: qwen4 prompt path: %lld-token chunks%s\n",
                                             (long long) m->chunk(),
                                             qk > 0 ? " (borrowed from the expert cache)" : " (own buffers)");
                                q4pf = std::move(m);
                                q4pf_borrowed = qk > 0;
                                break;
                            }
                            if (c_try <= 256) {
                                std::fprintf(stderr, "mntq repl: %s; reading prompts through verify windows\n", ie.c_str());
                                break;
                            }
                        }
                    }
                    const bool q4_run = q4pf && (qk > 0 || !q4pf_borrowed);
                    if (q4_run) {
                        const int64_t base0 = p;
                        // an image request's <|image_pad|> cells embed the picture (host rows by absolute position);
                        // every other position, and every text request, embeds its token (null rows)
                        q4pf->embd_rows = geni_req && !row_ptr.empty() ? row_ptr.data() : nullptr;
                        q4pf->on_chunk = [&](const float* R_rows, int64_t T, int64_t p0, std::string& ee) -> bool {
                            strata::core::progress_beat();
                            // Prime the MTP drafter from the chunk, as the windows below and the command line's
                            // batched read do (cell i pairs R_i with the token at i + 1, in `t`): RustingStrata
                            // fills its draft layer during the prefill chunk for the same reason.  Without this
                            // the drafter's KV held none of the prompt this read covered.
                            if (use_mtp) {
                                std::vector<int32_t> nxt((size_t) T);
                                for (int64_t qq = 0; qq < T; ++qq)
                                    nxt[(size_t) qq] = (int32_t) t[(size_t) (p0 - base0 + qq + 1)];
                                const bool batched = q4pf->draft_kv(mtp, R_rows, nxt.data(), T, p0, ee);
                                if (!ee.empty() || (!batched && !mtp.prefill(R_rows, nxt.data(), T, p0, ee)))
                                    return false;
                            }
                            dump_r_rows(R_rows, T, p0);
                            // Checkpoint at this chunk boundary (see save_check_ids): a later divergent
                            // continuation (e.g. after a compaction) can restore the shared prefix here
                            // instead of re-reading from token 0.  hist still names the pre-turn prefix.
                            {
                                std::vector<int64_t> ids_all = hist;
                                const int64_t upto = (p0 + T) - base0;
                                if (upto > 0 && upto <= (int64_t) t.size())
                                    ids_all.insert(ids_all.end(), t.begin(), t.begin() + (ptrdiff_t) upto);
                                save_check_ids(ids_all, "chunk");
                            }
                            if (!dump_prompt_rows(R_rows, T, p0, ee)) return false;
                            if (o.serve) {
                                const int64_t done = std::min(pp_total, p0 + T + 1);
                                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
                                std::printf("PP %lld %lld %.0f %.1f %lld\n", (long long) done,
                                            (long long) pp_total, ms,
                                            ms > 0.0 ? 1000.0 * (double) (done - pp_from) / ms : 0.0,
                                            (long long) pp_from);
                                strata::core::progress_at("reading the prompt (native qwen), done up to token", done);
                                std::fflush(stdout);
                            }
                            return true;
                        };
                        q4pf->should_stop = [&] { return stop_req.load(); };
                        const int64_t full_n = (int64_t) t.size() - 1;
                        const int64_t chunk_n =
                            prefill_tail > 0 ? std::max<int64_t>(0, full_n - prefill_tail) : full_n;
                        const bool tail_ok = chunk_n == full_n || chunk_n >= q4pf->chunk();
#if defined(STRATA_HAVE_DFLASH2)
                        if (use_df2pak && !df2pak_dead) {
                            std::vector<int32_t> tt32(t.size());
                            for (size_t i = 0; i < t.size(); ++i) tt32[i] = (int32_t) t[i];
                            q4pf->set_taps(df2pak.tap_layers(), base0, 2048, df2pak_block_input);
                            q4pf->on_taps = [&, tt32](const float* taps, int64_t rows, int64_t p0, std::string& ee) -> bool {
                                const int64_t off = p0 - base0;
                                if (off >= 0 && off + rows <= (int64_t) tt32.size())
                                    df2pak.note_rows(tt32.data() + off, rows, p0);
                                return df2pak.context(taps, rows, p0, ee);
                            };
                        }
#endif
                        // guarded: a Failure thrown from the MMQ scratch pool (a full card at a long
                        // prompt) must end in the verify-window fallback below, not terminate the engine.
                        const bool ran = tail_ok && guarded([&] { return q4pf->run(t.data(), chunk_n, base0, e); }, e);
#if defined(STRATA_HAVE_DFLASH2)
                        if (use_df2pak) q4pf->clear_taps();
#endif
                        if (ran && chunk_n < full_n) window_from = chunk_n;
                        if (ran) {
                            const strata::prefill::PrefillStats& qs = q4pf->stats();
                            std::fprintf(stderr, "mntq repl: qwen4 chunk read %lld tokens in %.1f ms (%.1f tok/s), "
                                                 "PLE %.1f ms, streamed %lld\n",
                                         (long long) qs.tokens, qs.ms_total,
                                         qs.ms_total > 0 ? 1000.0 * (double) qs.tokens / qs.ms_total : 0.0,
                                         qs.ms_ple, (long long) qs.experts_streamed);
                        }
                        refill_q4();
                        if (ran && chunk_n == full_n) {
                            if (native_serve)
                                for (size_t q = 0; q + 1 < t.size(); ++q) hist.push_back(t[q]);
                            p = base0 + (int64_t) t.size() - 1;
                            x = (int32_t) t.back();
                            return true;
                        }
                        if (!ran && tail_ok) {
                            if (stop_req.load()) { e = "cancelled"; return false; }
                            std::fprintf(stderr, "mntq repl: the chunk prompt read failed (%s); reading the prompt "
                                                 "through verify windows\n", e.c_str());
                            e.clear();
                            window_from = 0;
                        }
                        // ran && chunk_n < full_n: tail mode - the windows below read the rest from
                        // window_from.  !tail_ok: too little left for the module, windows read it all.
                    }
                    refill_q4();
                }
                if (geni_req) {
                    // an image prompt is only correct through the chunk path's embedding rows: the verify windows
                    // below embed a token per row and a picture's <|image_pad|> cells have no token embedding that
                    // means anything, so a read that fell back to them must fail rather than answer about a blank
                    // picture.  (An image prompt is never short: its pads alone are hundreds of tokens.)
                    e = "the image prompt could not be read through the chunk path (MNTQ_SERVE_PREFILL=0?)";
                    return false;
                }
                // The prompt read's window: `--prompt-window` when set, the decode window (`o.spec`) otherwise.
                // The verifier was `init`ed with `max(o.spec, o.prompt_window)`, so a `--prompt-window`-sized
                // window fits the arena and its captured graph; a wider prompt window changes only how the
                // prompt is read and leaves the decode rounds' own window alone.
                const int pw = o.prompt_window > 0 ? o.prompt_window : (int) o.spec;
                std::vector<int32_t> rin((size_t) pw), rout((size_t) pw), rnxt((size_t) pw);
                const int64_t base = p;
                ver.set_head_sampling(false);
                ver.set_split(o.spec_split > 0);   // prompt windows: whole unless --spec-split
                for (int64_t i = window_from; i + 1 < (int64_t) t.size();) {
                    if (stop_req.load()) {   // the server's Esc (or a client that went away) while the prompt was read
                        e = "cancelled";
                        ver.set_head_sampling(true);
                        return false;
                    }
                    const int T = (int) std::min<int64_t>(pw, (int64_t) t.size() - 1 - i);
                    for (int q = 0; q < T; ++q) {
                        rin[(size_t) q] = (int32_t) t[(size_t) (i + q)];
                        rnxt[(size_t) q] = (int32_t) t[(size_t) (i + q + 1)];
                    }
                    drive.d.layers = 0;
                    drive.d.experts = 0;
                    drive.d.failed = false;
                    strata::core::progress_beat();
                    // DFlash2 bring-up: the same trace the window and the drafter carry (MNTQ_DFLASH_TRACE, on by
                    // default), split so a crash names the call it died in: this loop is the one prompt-read path
                    // that does not gate `mtp.prefill` behind `!use_dflash` as the serve loop does.
                    static const bool dfl_tr = [] {
                        const char* v = std::getenv("MNTQ_DFLASH_TRACE");
                        return v == nullptr || std::atoi(v) != 0;
                    }();
#define DTR_REPL(...) do { if (dfl_tr) { std::fprintf(stderr, "mntq dflash: " __VA_ARGS__); std::fflush(stderr); } } while (0)
                    DTR_REPL("repl prompt: T=%d pos0=%lld -> run\n", T, (long long) (base + i));
                    if (!guarded([&] { return ver.run(T, rin.data(), base + i, &drive_pool_multi, &drive, rout.data(), e); }, e) || drive.d.failed) {
                        if (drive.d.failed && drive.d.fail) e = drive.d.fail;
                        ver.set_head_sampling(true);
                        return false;
                    }
                    DTR_REPL("repl prompt: T=%d pos0=%lld -> commit\n", T, (long long) (base + i));
                    if (!guarded([&] { return ver.commit(T, e); }, e)) {
                        ver.set_head_sampling(true);
                        return false;
                    }
                    DTR_REPL("repl prompt: T=%d pos0=%lld -> dump/mtp\n", T, (long long) (base + i));
                    // DFlash2: the window's own tap + commit warm the drafter's ring, so the MTP prefill is
                    // skipped - exactly as the serve loop does at read_windows (mirrors `!use_dflash` there).
                    // Running mtp.prefill under DFlash here is the crash the portable log died on
                    // (T=14 pos0=0 -> dump/mtp, no -> done): the MTP device-input prefill graph faults once the
                    // verify graphs are captured between segments.
                    if (!guarded([&] {
                            return dump_window(base + i, T) &&
                                   (!use_mtp || use_dflash || use_df2pak || mtp.prefill(ver.final_R_all(), rnxt.data(), T, base + i, e));
                        }, e)) {
                        ver.set_head_sampling(true);
                        return false;
                    }
#if defined(STRATA_HAVE_DFLASH2)
                    if (use_df2pak && !df2pak_dead) {   // the pack taps enter the drafter's ring (the prompt read above)
                        df2pak.note_rows(rin.data(), T, base + i);
                        if (!df2pak.context(ver.tap_dev(), T, base + i, e)) {
                            std::fprintf(stderr, "mntq repl: --draft dflash2: %s\n", e.c_str());
                            ver.set_head_sampling(true);
                            return false;
                        }
                    }
#endif
                    DTR_REPL("repl prompt: T=%d pos0=%lld -> done\n", T, (long long) (base + i));
                    dump_r_rows(ver.final_R_all(), T, base + i);
                    // MNTQ_DUMP_QKV_FILE (diagnostic): this window's normed+roped K/V/Q and attention
                    // output at sampled positions (the stage's last QSA layer - pair with MNTQ_VER_LE=4).
                    if (static const char* qf = std::getenv("MNTQ_DUMP_QKV_FILE"); qf != nullptr) {
                        static const int64_t poss[] = {4, 5, 9, 16, 64, 128};
                        std::vector<float> buf(1024 + (size_t) g.n_head * (size_t) g.head_dim);
                        if (std::FILE* f = std::fopen(qf, "ab")) {
                            for (int64_t pp : poss) {
                                if (pp < base + i || pp >= base + i + T) continue;
                                const int64_t lt = pp - (base + i);
                                const int32_t pl = (int32_t) pp;
                                std::fwrite(&pl, 4, 1, f);
                                cudaMemcpy(buf.data(), ver.dbg_kcur() + (size_t) lt * 512, 512 * 4, cudaMemcpyDeviceToHost);
                                cudaMemcpy(buf.data() + 512, ver.dbg_vcur() + (size_t) lt * 512, 512 * 4, cudaMemcpyDeviceToHost);
                                cudaMemcpy(buf.data() + 1024, ver.dbg_qcur() + (size_t) lt * (size_t) g.n_head * (size_t) g.head_dim, (size_t) g.n_head * (size_t) g.head_dim * 4, cudaMemcpyDeviceToHost);
                                std::fwrite(buf.data(), 4, buf.size(), f);
                            }
                            std::fclose(f);
                        }
                        std::vector<float> qbuf(2 * (size_t) g.n_head * (size_t) g.head_dim);
                        const std::string pf = std::string(qf) + ".qf";
                        if (std::FILE* f = std::fopen(pf.c_str(), "ab")) {
                            for (int64_t pp : poss) {
                                if (pp < base + i || pp >= base + i + T) continue;
                                const int64_t lt = pp - (base + i);
                                const int32_t pl = (int32_t) pp;
                                std::fwrite(&pl, 4, 1, f);
                                cudaMemcpy(qbuf.data(), ver.dbg_qfull() + (size_t) lt * 2 * (size_t) g.n_head * (size_t) g.head_dim, 2 * (size_t) g.n_head * (size_t) g.head_dim * 4, cudaMemcpyDeviceToHost);
                                std::fwrite(qbuf.data(), 4, qbuf.size(), f);
                            }
                            std::fclose(f);
                        }
                        {
                            const std::string pf2 = std::string(qf) + ".pos";
                            std::vector<int32_t> pbuf(480);
                            if (std::FILE* f = std::fopen(pf2.c_str(), "ab")) {
                                cudaMemcpy(pbuf.data(), ver.dbg_pos(), (size_t) pbuf.size() * 4, cudaMemcpyDeviceToHost);
                                std::fwrite(pbuf.data(), 4, pbuf.size(), f);
                                std::fclose(f);
                            }
                        }
                        std::vector<float> abuf((size_t) g.n_head * (size_t) g.head_dim);
                        const std::string af = std::string(qf) + ".attn";
                        if (std::FILE* f = std::fopen(af.c_str(), "ab")) {
                            for (int64_t pp : poss) {
                                if (pp < base + i || pp >= base + i + T) continue;
                                const int64_t lt = pp - (base + i);
                                const int32_t pl = (int32_t) pp;
                                std::fwrite(&pl, 4, 1, f);
                                cudaMemcpy(abuf.data(), ver.dbg_attn() + (size_t) lt * (size_t) g.n_head * (size_t) g.head_dim, (size_t) g.n_head * (size_t) g.head_dim * 4, cudaMemcpyDeviceToHost);
                                std::fwrite(abuf.data(), 4, abuf.size(), f);
                            }
                            std::fclose(f);
                        }
                    }
                    // MNTQ_DUMP_HAND_FILE (diagnostic): the stage hand-off rows [R | bo | inj] verbatim,
                    // so the folded residual can be reconstructed exactly (R += bo * 2*sigmoid(inj/HC)).
                    if (static const char* hf = std::getenv("MNTQ_DUMP_HAND_FILE"); hf != nullptr && ver_hand_out != nullptr) {
                        const int64_t hs = strata::core::Verifier::handoff_floats(g);
                        std::vector<float> row((size_t) hs);
                        if (std::FILE* f = std::fopen(hf, "ab")) {
                            for (int64_t t = 0; t < T; ++t) {
                                const int64_t pos = base + i + t;
                                if (pos % 64 != 0 && pos >= 256) continue;
                                if (cudaMemcpy(row.data(), ver_hand_out + (size_t) t * (size_t) hs,
                                               (size_t) hs * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
                                    break;
                                std::fwrite(&pos, sizeof pos, 1, f);
                                std::fwrite(row.data(), sizeof(float), row.size(), f);
                            }
                            std::fclose(f);
                        }
                    }
                    i += T;
                }
                ver.set_head_sampling(true);
                // the committed prefix the state now represents: every token read except the last, which stays
                // pending (`x`) at position `p`.  `--serve` matches the next request's conversation against this.
                if (native_serve)
                    for (size_t i = 0; i + 1 < t.size(); ++i) hist.push_back(t[i]);
                p = base + (int64_t) t.size() - 1;
                x = (int32_t) t.back();
                return true;
            };
            // stdin is read on its own thread, exactly as the artifact's `--serve` does: a STOP line has to reach a
            // request that is still running (the server's Esc, or a client that went away), and the flag is checked
            // between verify windows and between rounds.  read(2) rather than std::cin - glibc's exit() flushes every
            // stdio stream and waits on stdin's lock, which getline holds while it waits for input.
            std::mutex in_mu;
            std::condition_variable in_cv;
            std::deque<std::string> in_lines;
            bool in_eof = false;
            std::thread([&] {
                std::string buf;
                char chunk[4096];
                auto getline_fd = [&](std::string& out) -> bool {
                    for (;;) {
                        const size_t nl = buf.find('\n');
                        if (nl != std::string::npos) {
                            out.assign(buf, 0, nl);
                            buf.erase(0, nl + 1);
                            return true;
                        }
#if defined(_WIN32)
                        const int n = _read(0, chunk, (unsigned) sizeof chunk);
#else
                        const ssize_t n = ::read(0, chunk, sizeof chunk);
                        if (n < 0 && errno == EINTR) continue;
#endif
                        if (n <= 0) {
                            if (buf.empty()) return false;
                            out.swap(buf);
                            buf.clear();
                            return true;
                        }
                        buf.append(chunk, (size_t) n);
                    }
                };
                std::string l;
                while (getline_fd(l)) {
                    if (!l.empty() && l.back() == '\r') l.pop_back();
                    if (l == "STOP") { stop_req.store(true); continue; }
                    std::lock_guard<std::mutex> lk(in_mu);
                    in_lines.push_back(l);
                    in_cv.notify_one();
                }
                std::lock_guard<std::mutex> lk(in_mu);
                in_eof = true;
                in_cv.notify_one();
            }).detach();
            auto next_line = [&](std::string& out) -> bool {
                std::unique_lock<std::mutex> lk(in_mu);
                in_cv.wait(lk, [&] { return !in_lines.empty() || in_eof; });
                if (in_lines.empty()) return false;
                out = std::move(in_lines.front());
                in_lines.pop_front();
                return true;
            };
            struct BusyScope {
                BusyScope() { strata::core::progress().busy.store(true); strata::core::progress_at("request"); }
                ~BusyScope() {
                    strata::core::progress_beat();
                    strata::core::progress().busy.store(false);
                    strata::core::progress_at("idle");
                }
            };
            // #477 (the Qwen path): what the VRAM expert tier learned, written as the profile the NEXT start's
            // warm-up follows.  The CPU engine's serve loop saves after every request and so does the GLM pack's;
            // this is the same moment - the request's DONE is already out, so the client is not kept waiting.
            // The residency is the slot table itself, and the heat is the routing the decode counted per
            // (layer, expert) (`drive.d.usage`, the counter --adapt-every/--adapt-swaps shares).
            const auto save_profile = [&](const char* why) {
                if (o.expert_profile_save.empty()) return;
                const int64_t NL = g.n_layers, NE = g.n_expert;
                std::vector<uint8_t> resident((size_t) (NL * NE), 0);
                for (int64_t il = 0; il < NL; ++il)
                    for (int64_t e = 0; e < NE; ++e) {
                        // host_res/d_res are what the token graph and the adaptive tier keep current;
                        // xcache.slot_of is the startup plan and no longer tracks swaps.
                        const int32_t slot = !host_res.empty() ? host_res[(size_t) (il * NE + e)]
                                                              : xcache.slot_of(il, e);
                        if (slot != strata::core::kNotResident) resident[(size_t) (il * NE + e)] = 1;
                    }
                const std::vector<double> heat(drive.d.usage.begin(), drive.d.usage.end());
                // The Qwen path keeps heat ahead of residency: resident-first can only reorder what is already in
                // VRAM, and on this card the cache holds ~17% of the experts, so the hot misses are the win.
                // `MNTQ_PROFILE_RESIDENT_FIRST=1` restores the old order.
                const bool heat_first = std::getenv("MNTQ_PROFILE_RESIDENT_FIRST") == nullptr;
                std::string e;
                if (strata::core::write_expert_profile(o.expert_profile_save, NL, NE,
                        strata::core::rank_learned_profile(NL, NE, resident, heat, profile, heat_first), e))
                    std::fprintf(stderr, "mntq repl: expert profile saved to %s (%s)\n",
                                 o.expert_profile_save.c_str(), why);
                else
                    std::fprintf(stderr, "mntq repl: the expert profile was not saved: %s\n", e.c_str());
            };
            // The prompt the CLI was started with (`--tokens-file`, the `--repl` client's first message) is answered
            // by the decode loop ABOVE, before this block runs and before any `GEN` arrives.  The client is streaming
            // that answer right now, so hand it over here: the tokens it produced, then its DONE line, whose finish
            // says whether the assistant message is closed ("stop") or was cut at the cap ("length").
            if (o.repl && !native_serve) {
                for (int64_t t : produced) std::printf("T %lld\n", (long long) t);
                std::printf("DONE %lld %s\n", (long long) produced.size(),
                            prompt_answer_stopped ? "stop" : "length");
                std::fflush(stdout);
                save_profile("request");   // the CLI prompt is the first request: its expert profile too
            }
            // `--serve` (serve/server.py, the main Mantiq UI): the handshake it waits for - the INFO facts the Monitor
            // shows, then READY - and a CLEAN start.  The CLI seeded a dummy prompt for `o.serve` (one token, one
            // step) so the prompt path had something to chew on; the reset throws that state away, so the FIRST
            // `GEN` carries a whole conversation rather than being read as its continuation.
            // Several conversations at once (QwenRows): `--parallel N` builds N row contexts below and the server
            // sends each request a rid.  Capped at 4 rows: each Verifier keeps its own window buffers (~220 MB),
            // and on an 8 GB card the expert cache needs the rest.  The rows are attempted BEFORE READY, so
            // `multi=` is advertised only when the multi-row loop genuinely runs; a failed attempt (a row's
            // session/Verifier did not fit) falls back to the one-conversation loop instead of failing the start.
            // --parallel 1 (the default) never reaches the attempt: no rows allocated, READY carries no multi=,
            // and the single-sequence path below is byte-for-byte the pre-parallel one.
            const int row_cap = std::min(std::max(o.parallel, 1), 4);
            // (rows/row_df2/row_ple_* are declared before the expert-cache autosize above: their sessions
            // were allocated there so the autosizer measured them in free VRAM; verifiers/clones follow here)
            bool rows_active = false;
            // (rows need tap capture on their verifiers for the per-row clones (set_taps precedes init))
            const bool rows_want_df2 = use_df2pak && !qm_prompt;
            const std::vector<int> rows_taps = rows_want_df2 ? df2pak.tap_layers()
                                                              : std::vector<int>{};
            // (one row's PLE wiring and drafter clone, shared by the boot init and lazy promotion: qwen4exp's
            // PLE is per-session state over the shared table/weights; a clone that does not fit disables
            // drafting for its row only, exactly as at boot)
            auto wire_row_ple = [&](int i) -> bool {
                if (qm_prompt || !ss.ple.ready()) return true;   // (nothing to wire)
                if (row_ple_host.size() <= (size_t) i) row_ple_host.resize((size_t) i + 1);
                auto& rss = rows.state(i);
                rss.ple = ss.ple;
                rss.ple.token = &rss.ple_token;
                rss.ple.prev = rss.ple_prev;
                rss.ple.hist = rss.ple_hist;
                row_ple_host[(size_t) i].assign(strata::kernels::NG_N_EMBD, 0.0f);
                rss.ple.emb_host = row_ple_host[(size_t) i].data();
                void *emb_dev = nullptr, *scratch = nullptr;
                if (cudaMalloc(&emb_dev, (size_t) strata::kernels::NG_N_EMBD * 4) != cudaSuccess ||
                    cudaMalloc(&scratch, strata::core::ple_run_scratch_bytes()) != cudaSuccess) {
                    cudaGetLastError();
                    if (emb_dev) cudaFree(emb_dev);
                    if (scratch) cudaFree(scratch);
                    std::fprintf(stderr, "mntq serve rows: row %d's PLE buffers did not fit\n", i);
                    return false;
                }
                rss.ple.emb_dev = (float*) emb_dev;
                rss.ple.scratch = (float*) scratch;
                row_ple_dev.push_back(emb_dev);
                row_ple_dev.push_back(scratch);
                return true;
            };
            auto make_row_clone = [&](int i) -> bool {
                if (row_df2.size() <= (size_t) i) row_df2.resize((size_t) i + 1);
                rows.state(i).ple.table = ss.ple.table;
                auto df = std::make_unique<strata::core::Dflash2Drafter>();
                std::string ce;
                if (!df->clone_alloc(df2pak, ce) || !df->clone_bind(df2pak, ce)) {
                    std::fprintf(stderr, "mntq serve rows: row %d's drafter clone failed (%s) - that "
                                         "row decodes without drafting\n", i, ce.c_str());
                    return false;
                }
                df->set_max_drafts(df2pak_maxd);
                if (!df->prepare(rows.verifier(i).tap_dev(), ce)) {
                    std::fprintf(stderr, "mntq serve rows: row %d's drafter prepare failed (%s) - "
                                         "that row decodes without drafting\n", i, ce.c_str());
                    return false;
                }
                df->init_ring_log();
                row_df2[(size_t) i] = std::move(df);
                return true;
            };
            if (native_serve && row_cap > 1 && stages.empty()) {
                if (ver.arena_bytes() > 0) {   // (the main verifier served the seeded dummy prompt; in rows
                              // mode it is dead weight - release its arena + captured graphs for the rows'
                              // verifiers. The fallback below re-inits it if the rows do not come up.)
                    std::fprintf(stderr, "mntq serve rows: released the main verifier (%llu MiB arena + graphs) for the rows\n",
                                 (unsigned long long) (ver.arena_bytes() >> 20));
                    ver.release();
                }
                if (ss_arena) {   // (rows mode's main session is dead weight: free its arena BEFORE the rows
                              // allocate, so the autosizer's credited session is genuinely available to them
                              // and the peak never holds cache + main session + all rows at once. The fallback
                              // below re-creates it lazily if the rows do not come up.)
                    std::fprintf(stderr, "mntq serve rows: freed the main session arena (%llu MiB) for the rows\n",
                                 (unsigned long long) (strata::core::session_bytes(g, o.max_context, K) >> 20));
                    cudaFree(ss_arena);
                    ss_arena = nullptr;
                }
                if (rows_lazy) {
                    const int64_t base_slots = std::min<int64_t>(rows_base_slots, xcache.slots());
                    rows_keep_bytes = base_slots >= xcache.slots()
                        ? (uint64_t) xcache.bytes()
                        : (uint64_t) (xcache.device_slot((int32_t) base_slots) - xcache.device_slot(0));
                    std::fprintf(stderr, "mntq serve rows: lazy rows armed - boot cache %lld slots, lend floor "
                                         "%lld slots (%llu MiB kept), bursts promote on demand\n",
                                 (long long) xcache.slots(), (long long) base_slots,
                                 (unsigned long long) (rows_keep_bytes >> 20));
                }
                const bool rows_inited = rows_sessions_done
                    ? rows.init_verifiers(wt, g, vh, native_head.loaded() ? &native_head : nullptr,
                                          ver_max_t, rows_taps, df2pak_block_input, err)
                    : rows.init(wt, g, vh, native_head.loaded() ? &native_head : nullptr, o.max_context, K,
                                rows_lazy ? 1 : row_cap, ver_max_t, 0, main_cs, err, rows_taps, df2pak_block_input);
                if (rows_inited) {
                    rows_active = true;
                    const int rows_now = rows.size();
                    if (!rows_lazy && rows_now < row_cap)
                        std::fprintf(stderr, "mntq serve rows: %d of %d requested rows fit - running with %d\n",
                                     rows_now, row_cap, rows_now);
                    for (int i = 0; i < rows_now; ++i) {
                        rows.verifier(i).set_pcie_mode(o.pcie_mode == "dma" ? 0 : o.pcie_mode == "direct" ? 1 : 2);
                        rows.verifier(i).set_pcie_active(o.pcie_frac > 0.0);
                        rows.verifier(i).set_split(o.spec_split > 0);
                    }
                    if (!qm_prompt && ss.ple.ready()) {
                        for (int i = 0; i < rows_now && rows_active; ++i)
                            if (!wire_row_ple(i)) rows_active = false;
                        if (!rows_active) {
                            for (void* p : row_ple_dev) cudaFree(p);
                            row_ple_dev.clear();
                            rows.free();
                        }
                    }
                    if (rows_active && rows_want_df2) {
                        row_df2.resize((size_t) rows_now);
                        for (int i = 0; i < rows_now; ++i) make_row_clone(i);
                        int drafting = 0;
                        for (auto& d : row_df2) drafting += d ? 1 : 0;
                        std::fprintf(stderr, "mntq serve rows: DFlash2 drafting on %d of %d rows\n", drafting, rows_now);
                    } else if (rows_active && use_dflash) {
                        std::fprintf(stderr, "mntq serve rows: parallel decoding runs without the drafter "
                                             "(one-token steps per row)\n");
                    }
                } else {
                    std::fprintf(stderr, "mntq serve rows: %s - falling back to one conversation\n", err.c_str());
                    rows.free();
                }
                if (rows_active) {
                    // (the rows fit at init, but their verify graphs allocate lazily on first windows:
                    // step down one row at a time until the 256 MiB reserve floor holds; READY then
                    // advertises only the rows that genuinely run)
                    size_t free_b = 0, total_b = 0;
                    while (rows.size() > 1 &&
                           cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < (256ull << 20)) {
                        const int last = rows.size() - 1;
                        if (row_df2.size() > (size_t) last) row_df2.resize((size_t) last);
                        while (row_ple_dev.size() > (size_t) (2 * last)) {
                            cudaFree(row_ple_dev.back());
                            row_ple_dev.pop_back();
                        }
                        if ((int) row_ple_host.size() > last) row_ple_host.pop_back();
                        rows.shrink_to(last);
                        std::fprintf(stderr, "mntq serve rows: only %.0f MiB VRAM free - stepped down to %d row(s)\n",
                                     (double) (free_b >> 20), last);
                    }
                    if (!rows_lazy && rows.size() <= 1) {   // (lazy mode boots with exactly one row by design)
                        std::fprintf(stderr, "mntq serve rows: falling back to one conversation\n");
                        row_df2.clear();
                        for (void* p : row_ple_dev) cudaFree(p);
                        row_ple_dev.clear();
                        row_ple_host.clear();
                        rows.free();
                        rows_active = false;
                    }
                }
                if (!rows_active && rows_want_df2 && use_df2pak && !df2pak_dead) {
                    // (the parent prepare was skipped for the rows attempt: prepare it now for the
                    // single-conversation fallback below)
                    std::string perr;
                    if (!df2pak.prepare(ver.tap_dev(), perr)) {
                        std::fprintf(stderr, "mntq serve rows: parent drafter prepare failed (%s) - MTP drafts\n",
                                     perr.c_str());
                        df2pak_dead = true;
                    }
                }
            }
            if (!rows_active && o.parallel > 1 && native_serve && stages.empty()) {
                // (rows were planned (main verifier init + parent prepare skipped for the clones, main
                // session arena freed) but did not come up: bring the single-conversation path up now,
                // lazily, exactly as it would have been built above - the parent drafter prepare above
                // already ran for this fallback, so it is not repeated here)
                if (!ss_arena) {
                    if (cudaMalloc(&ss_arena, strata::core::session_bytes(g, o.max_context, K)) != cudaSuccess ||
                        strata::core::session_init(g, o.max_context, K, ss_arena, ss) == 0) {
                        std::fprintf(stderr, "mntq serve rows: fallback main session re-allocation failed\n");
                        return 1;
                    }
                    if (ss.ple_hist) { ss.ple.hist = ss.ple_hist; ss.ple.prev = ss.ple_prev; }   // (session_init re-carved the PLE history)
                    std::fprintf(stderr, "mntq serve rows: re-created the main session arena for the fallback\n");
                }
                if (!ver.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, ver_max_t, err)) {
                    std::fprintf(stderr, "mntq serve rows: fallback verifier init failed (%s)\n", err.c_str());
                    return 1;
                }
                if (use_mtp && (!ensure_mtp_loaded() || !mtp.bind(wt, &native_head, ver.final_R_all(), err)))
                    std::fprintf(stderr, "mntq serve rows: MTP bind on fallback failed (%s) - drafting off\n", err.c_str());
            }
            if (native_serve) {
                std::printf("INFO context=%lld kv=%s spec=%d mtp_max=%d lookup=%d lookup_max=%d dflash=%d engine=" STRATA_VERSION "\n",
                            (long long) o.max_context, o.kv.c_str(), o.spec, o.mtp_max_t, o.suffix_draft,
                            o.lookup_max_t, (use_dflash || use_df2pak) ? 1 : 0);
                std::printf("INFO engine_kind=qwen experts=%lld vram_slots=%lld mtp=%d dflash=%d vision_lend=0\n",
                            (long long) (g.n_layers * g.n_expert), (long long) xcache.slots(),
                            o.mtp.empty() ? 0 : 1, (use_dflash || use_df2pak) ? 1 : 0);
                std::fflush(stdout);
                if (!rows_active && !ctx_reset()) {   // (rows mode: the main session/verifier do not exist; each row resets its own state)
                    turn_failed("the context reset failed");
                    return 0;
                }
                start_serve_watchdog(60);   // one step (a prompt layer, a verify window) takes seconds
                // (lazy rows advertise the full --parallel: bursts promote rows on demand and park
                // overflow GENs engine-side until one frees, so the server's FIFO admits row_cap)
                if (rows_active) std::printf("READY %lld stop multi=%d\n", (long long) o.max_context, rows_lazy ? row_cap : (int) rows.size());
                else std::printf("READY %lld stop\n", (long long) o.max_context);
                std::fflush(stdout);
            }
            // ---- several conversations at once (QwenRows; include/strata/core/qwen_rows.hpp): qwen35moe and
            // qwen4exp alike.  Each admitted GEN gets a row (its own SessionState + Verifier over the shared
            // weights/head/cache); each step feeds one token per row and emits `T <rid> <tok>`.
            if (rows_active) {
                // (lazy rows: capacity is the full --parallel from the first request - rows beyond the
                // boot row are promoted on burst and overflow GENs park engine-side; static rows as before)
                const int n_rows = rows_lazy ? row_cap : (int) rows.size();   // (the main session arena was freed before the rows init)
                struct RowReq {
                    int rid = -1;
                    int row = -1;
                    int64_t max_new = 0, produced = 0, pos = 0;
                    int32_t pending = -1;
                    bool active = false;
                    const char* finish = "length";
                    std::vector<int32_t> prompt;   // tokens whose prompt is not read yet
                    bool prompt_read = false;
                    int64_t prompt_pos = 0;        // (prompt tokens read so far: sliced across rounds, the last token stays pending)
                    bool prompt_began = false;     // (reset_row + clone begin_request done)
                    bool prompt_taps = true;       // (clone priming usable for this request)
                    bool prompt_chunked = false;   // (this request's prompt reads via the chunked Prefill module)
                    int64_t prompt_reused = 0;     // (tokens restored from a prefix snapshot, for the PP line)
                    int64_t next_bound_at = 1024;  // (next prefix length at which to snapshot/checkpoint mid-read)
                    std::vector<int32_t> live_prompt;    // (prompt kept after its read: the row's retained prefix)
                    std::vector<int32_t> produced_ids;   // (tokens emitted, for the retained prefix)
                    bool prompt_chunk_decided = false;   // (chunked attempt settled: on, or verify-window fallback)
                    int prompt_defer = 0;        // (rounds waited for a prefill module to fit, before reading any token)
                    Clock::time_point t_prompt_start;   // (first slice: the PP progress clock)
                    int64_t prompt_tokens = 0;     // (the prompt's size, kept for DONE after prompt.clear())
                    std::chrono::steady_clock::time_point t_admit, t_prompt;   // (DONE's prompt/decode times)
                    strata::kernels::SamplerParams sp;
                    // (per-row DFlash2 state: drafts ready for the next window, and whether the row's
                    // clone is usable - a failed draft disables it for this row only, never the row itself)
                    int drafts[7] = {};
                    float dprob[7] = {};
                    int ndraft = 0;
                    bool first = true;             // (no committed predecessor row for the ring yet)
                    bool df2_dead = false;
                    int64_t draft_offered = 0, draft_accepted = 0;   // (this row's rounds, for DONE)
                };
                std::vector<RowReq> reqs((size_t) n_rows);
                std::vector<int> free_rows;
                for (int i = (int) rows.size() - 1; i >= 0; --i) free_rows.push_back(i);   // (allocated rows only; lazy rows join on promotion)
                // (lazy promotion state: when each row went idle, GENs parked for want of a row, the cache
                // experts evicted for promoted rows and the bytes lent per promoted row)
                std::vector<Clock::time_point> row_idle_since((size_t) n_rows);
                // (per-row live prefix: the committed token stream this row's state still holds. A new
                // prompt that extends it exactly resumes in place - no reset, no snapshot copy - which
                // works under KV streaming too, where snapshots are unavailable. Cleared whenever the
                // row's state is replaced (reset/restore) or the row is freed)
                struct RowLive {
                    std::vector<int32_t> ids;
                    bool valid = false;
                };
                std::vector<RowLive> row_live((size_t) n_rows);
                std::vector<std::vector<ConvCheckpoint>> row_ckpts((size_t) n_rows);   // (per-row boundary checkpoints)
                uint64_t row_ckpt_seq = 0;
                std::vector<std::string> pending_gens;
                std::unordered_map<int, Clock::time_point> park_since;   // (affinity parks: first parked at)
                std::vector<std::pair<int32_t, int32_t>> rows_lent;
                std::vector<uint64_t> rows_lent_bytes;
                uint64_t rows_restore_bytes = 0;   // (bytes lent by failed promotions, reclaimed with the next successful row's release)
                bool rows_changed_since_park = true;   // (a row finished/ freed: worth retrying a parked GEN)
                std::function<bool()> promote_row;   // (assigned after the adapt lambdas below)
                // (chunked-prefill prompt modules, one per row currently reading a prompt: created at a
                // request's first slice and destroyed when its prompt completes - the single loop's
                // lifecycle. At most 2 alive, and only when free VRAM covers the module plus margin;
                // otherwise the request reads through verify windows instead)
                const bool rows_chunked_on = !qm_prompt && native_pack &&
                    !(std::getenv("MNTQ_ROWS_CHUNKED_PREFILL") &&
                      std::atoi(std::getenv("MNTQ_ROWS_CHUNKED_PREFILL")) == 0);
                // (the module's chunk is chosen at creation as the largest of {2048, 1024, 512} whose
                // bytes_needed fits free VRAM + 256 MiB margin - the same routine and chunk the
                // single loop uses (1024 auto on an 8 GB card, ~1690 tok/s measured); a 512 layout
                // measured 12x slower, so it is only the last resort. Per round, a reading row runs
                // the REST of its prompt in one run() call when no other row is decoding, and a
                // bounded slice (MNTQ_ROWS_PROMPT_SLICE tokens, default 2048; 0 = always whole) while
                // another row decodes, so the fast path stays non-blocking)
                const int64_t rows_slice_tokens = std::getenv("MNTQ_ROWS_PROMPT_SLICE")
                    ? std::atoll(std::getenv("MNTQ_ROWS_PROMPT_SLICE")) : 2048;
                if (rows_chunked_on)
                    std::fprintf(stderr, "mntq serve rows: chunked prompt prefill on (module chunk adapts "
                                         "512..1024 to free VRAM; interleave slice %lld tokens)\n",
                                 (long long) rows_slice_tokens);
                std::vector<std::unique_ptr<strata::prefill::Prefill>> row_prefill((size_t) n_rows);
                int rows_prefill_alive = 0;
                std::vector<uint64_t> rows_module_lent((size_t) n_rows, 0);   // (cache bytes lent to fund each row's module)
                std::function<void()> rows_refill_lent;   // (assigned with the adapt lambdas below)
                auto destroy_row_prefill = [&](int row) {
                    if (row < 0 || row >= (int) row_prefill.size()) return;
                    if (row_prefill[(size_t) row]) {
                        row_prefill[(size_t) row]->clear_taps();
                        row_prefill[(size_t) row].reset();
                        --rows_prefill_alive;
                    }
                    if (rows_module_lent[(size_t) row] > 0) {
                        uint64_t g2 = 0;
                        std::string e2;
                        xcache.reclaim_bytes(rows_module_lent[(size_t) row], g2, e2);
                        rows_module_lent[(size_t) row] = 0;
                        if (rows_refill_lent) rows_refill_lent();
                    }
                };
                // (the idle release exists to return a promoted row's VRAM/pinned RAM, but releasing
                // destroys that row's retained prefix and checkpoints - the very state the next
                // continuation turn reuses. Human-paced clients pause well over 30 s between turns,
                // which made most continuations land on a freshly promoted row and re-read in full.
                // Five minutes keeps the memory win for genuinely abandoned rows; KV-streaming has
                // no cross-row snapshot to fall back on, so the retained state is worth more)
                const int rows_idle_timeout_s = std::getenv("MNTQ_ROWS_IDLE_S")
                    ? std::atoi(std::getenv("MNTQ_ROWS_IDLE_S")) : 300;   // (0 = never release)
                auto row_of = [&](int rid) -> RowReq* {
                    for (auto& r : reqs)
                        if (r.active && r.rid == rid) return &r;
                    return nullptr;
                };
                auto finish_row = [&](RowReq& r) {
                    // (the full single-loop DONE shape after the rid: the server's parser reads generated,
                    // prompt tokens, prompt_ms, decode_ms, finish - an abbreviated line broke it outright)
                    const auto now = std::chrono::steady_clock::now();
                    const double prompt_ms = r.t_prompt.time_since_epoch().count()
                        ? std::chrono::duration<double, std::milli>(r.t_prompt - r.t_admit).count() : 0.0;
                    const double decode_ms = r.t_prompt.time_since_epoch().count()
                        ? std::chrono::duration<double, std::milli>(now - r.t_prompt).count() : 0.0;
                    std::printf("DONE %d %lld %lld %.1f %.1f %s %lld %lld 0\n", r.rid, (long long) r.produced,
                                (long long) r.prompt_tokens, prompt_ms, decode_ms, r.finish,
                                (long long) r.draft_accepted, (long long) r.draft_offered);
                    r.active = false;
                    free_rows.push_back(r.row);
                    if (r.row >= 0 && r.row < n_rows) {
                        // (retain the committed stream for live reuse: the full prompt plus every emitted
                        // token but the last - the last is still pending, never committed as an input;
                        // with nothing emitted the prompt's own last token is the pending one)
                        auto& liv = row_live[(size_t) r.row];
                        liv.ids.clear();
                        liv.valid = false;
                        if (r.prompt_read && !r.live_prompt.empty()) {
                            liv.ids = r.live_prompt;
                            if (r.produced_ids.empty())
                                liv.ids.pop_back();
                            else
                                liv.ids.insert(liv.ids.end(), r.produced_ids.begin(), r.produced_ids.end() - 1);
                            liv.valid = true;
                        }
                    }
                    destroy_row_prefill(r.row);
                    rows_changed_since_park = true;
                    if (r.row >= 0 && r.row < n_rows) row_idle_since[(size_t) r.row] = now;
                };
                auto admit = [&](const std::string& ln) -> int {   // (0 admitted, 1 parked by the caller, -1 rejected)
                    char* endp = nullptr;
                    const long long cap = std::strtoll(ln.c_str() + 4, &endp, 10);
                    int rid = -1;
                    strata::kernels::SamplerParams sp;
                    sp.greedy = true;
                    sp.temperature = 0.0f;
                    sp.top_p = 1.0f;
                    sp.top_k = 20;
                    sp.min_p = 0.0f;
                    sp.seed = 0;
                    for (;;) {
                        while (endp != nullptr && *endp == ' ') ++endp;
                        char* const tok0 = endp;
                        while (endp != nullptr && *endp != '\0' && *endp != ' ') ++endp;
                        if (tok0 == nullptr || *tok0 == '\0' || endp == tok0) break;
                        const std::string ktok(tok0, (size_t) (endp - tok0));
                        const size_t eq = ktok.find('=');
                        if (eq == std::string::npos) { endp = tok0; break; }
                        const std::string key = ktok.substr(0, eq);
                        const char* val = ktok.c_str() + eq + 1;
                        if (key == "rid") rid = std::atoi(val);
                        else if (key == "temperature") { sp.temperature = std::strtof(val, nullptr); sp.greedy = sp.temperature <= 0.0f; }
                        else if (key == "top_p") sp.top_p = std::strtof(val, nullptr);
                        else if (key == "min_p") sp.min_p = std::clamp(std::strtof(val, nullptr), 0.0f, 1.0f);
                        else if (key == "top_k") sp.top_k = std::atoi(val);
                        else if (key == "seed") sp.seed = std::strtoull(val, nullptr, 10);
                    }
                    if (sp.seed == 0) {
                        // (no seed forwarded - the server sends one only when the client/config sets it:
                        // fresh per request, exactly as both single-loop serve paths seed theirs. A
                        // fixed 0 here made every sampled rows request replay Philox(0, pos) and emit
                        // character-identical text)
                        static std::atomic<uint64_t> seed_mix{0};
                        const uint64_t c = seed_mix.fetch_add(0x9E3779B97F4A7C15ull, std::memory_order_relaxed);
                        sp.seed = (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() ^ c;
                        if (sp.seed == 0) sp.seed = c | 1ull;
                    }
                    std::vector<int64_t> ids;
                    std::string perr;
                    if (cap < 1 || endp == nullptr || !parse_i64_list(endp, ids, perr) || ids.empty() ||
                        (int64_t) ids.size() > o.max_context) {
                        std::printf("ERR %d bad token list\n", rid);
                        std::fflush(stdout);
                        return -1;
                    }
                    RowReq* slot = nullptr;
                    for (auto& r : reqs)
                        if (!r.active) { slot = &r; break; }
                    if (slot != nullptr && free_rows.empty() && promote_row && promote_row()) {
                        // (a burst just promoted a fresh row into free_rows)
                    }
                    if (slot == nullptr || free_rows.empty()) {
                        if (rows_lazy && pending_gens.size() < 64) return 1;   // (parked engine-side; drained below)
                        std::printf("ERR %d no free row\n", rid);
                        std::fflush(stdout);
                        return -1;
                    }
                    // (row affinity: the recency stack alone lets a side request steal the row holding a
                    // conversation's retained prefix - destroying it - and the continuation then lands
                    // on the wrong row and re-reads everything. Prefer the free row whose retained
                    // stream / checkpoints match this prompt longest. A non-matching prompt spends a
                    // row with no valuable retained prefix; if every free row holds one, promote a
                    // fresh row instead of overwriting it (the side request pays the promotion stall,
                    // the conversation keeps its prefix))
                    int row = free_rows.back();
                    {
                        const int64_t plen = (int64_t) ids.size();
                        int64_t best_score = 0;
                        size_t best_pos = free_rows.size() - 1;
                        for (size_t i = 0; i < free_rows.size(); ++i) {
                            const int rr = free_rows[i];
                            int64_t score = 0;
                            const auto& liv = row_live[(size_t) rr];
                            if (liv.valid) {
                                const int64_t lim = std::min<int64_t>((int64_t) liv.ids.size(), plen);
                                int64_t j = 0;
                                while (j < lim && liv.ids[(size_t) j] == ids[(size_t) j]) ++j;
                                if (j == (int64_t) liv.ids.size()) score = std::max(score, j);   // (exact live extension)
                            }
                            for (const auto& c : row_ckpts[(size_t) rr]) {
                                const int64_t len = (int64_t) c.ids.size();
                                if (len >= 1024 && len <= plen &&
                                    std::equal(c.ids.begin(), c.ids.end(), ids.begin()))
                                    score = std::max(score, len);
                            }
                            if (score > best_score) { best_score = score; best_pos = i; }
                            if (std::getenv("STRATA_ROWS_LIVE_DEBUG") != nullptr)
                                std::fprintf(stderr, "mntq serve rows: affinity rid=%d row %d score %lld (liv %zu valid=%d ckpts %zu)\n",
                                             rid, rr, (long long) score, liv.ids.size(), (int) liv.valid,
                                             row_ckpts[(size_t) rr].size());
                        }
                        auto row_valuable = [&](int rr) {
                            const auto& liv = row_live[(size_t) rr];
                            return liv.valid && (int64_t) liv.ids.size() >= 4096;
                        };
                        if (best_score > 0) {
                            row = free_rows[best_pos];
                        } else {
                            // (park-for-affinity: no free row matches, but a BUSY row's checkpoints match
                            // strongly - its retained prefix is mid-generation and will be reusable the
                            // moment it frees. Park briefly (<=3 s) and retry on drain instead of
                            // re-reading the whole prompt on the wrong row)
                            for (const auto& o2 : reqs) {
                                if (!o2.active) continue;
                                int64_t bscore = 0;
                                for (const auto& c : row_ckpts[(size_t) o2.row]) {
                                    const int64_t len = (int64_t) c.ids.size();
                                    if (len >= 4096 && len <= plen &&
                                        std::equal(c.ids.begin(), c.ids.end(), ids.begin()))
                                        bscore = std::max(bscore, len);
                                }
                                if (bscore >= 4096) {
                                    auto it = park_since.find(rid);
                                    if (it == park_since.end()) {
                                        park_since[rid] = Clock::now();
                                        return 1;
                                    }
                                    if (std::chrono::duration_cast<std::chrono::milliseconds>(
                                            Clock::now() - it->second).count() < 3000)
                                        return 1;
                                    park_since.erase(it);   // (waited long enough: take the free row)
                                    break;
                                }
                            }
                            row = -1;
                            for (size_t i = free_rows.size(); i-- > 0;)
                                if (!row_valuable(free_rows[i])) { row = free_rows[i]; best_pos = i; break; }
                            if (row < 0 && rows_lazy && promote_row && promote_row()) {
                                row = free_rows.back();   // (the promoted row, appended last)
                                best_pos = free_rows.size() - 1;
                            }
                            if (row < 0) { row = free_rows.back(); best_pos = free_rows.size() - 1; }
                        }
                        free_rows.erase(free_rows.begin() + (ptrdiff_t) best_pos);
                    }
                    if (row >= 0 && row < n_rows) row_idle_since[(size_t) row] = {};
                    std::vector<int32_t> ids32(ids.size());
                    for (size_t i = 0; i < ids.size(); ++i) ids32[i] = (int32_t) ids[i];
                    // The prompt is stored, not read yet: the step loop reads every unread row's prompt before its
                    // round's decode (concurrently in concurrent mode), so a burst's prompts overlap and the
                    // decode cache settles before the first token.
                    *slot = RowReq{};
                    slot->rid = rid;
                    slot->row = row;
                    slot->max_new = cap;
                    slot->pos = (int64_t) ids32.size() - 1;
                    slot->pending = ids32.back();
                    slot->prompt_tokens = (int64_t) ids32.size();
                    slot->t_admit = std::chrono::steady_clock::now();
                    slot->prompt = std::move(ids32);
                    slot->prompt_read = false;
                    slot->active = true;
                    slot->finish = "length";
                    slot->sp = sp;
                    return 0;
                };
                bool quitting = false;   // a QUIT drains the requests already running, then ends
                // Concurrent row decode (STRATA_QWEN_ROWS_CONCURRENT=1): each row's verifier runs on its own thread
                // and CUDA stream, so one row's GPU work overlaps another's pool/compute.  The CPU expert pool is
                // serialized inside drive_pool_multi.  Default off: the sequential path stays the tested one.
                std::vector<Drive> row_drives((size_t) n_rows, drive);
                const char* rows_conc_env = std::getenv("STRATA_QWEN_ROWS_CONCURRENT");
                const bool rows_conc = rows_conc_env == nullptr || std::atoi(rows_conc_env) != 0;   // default on
                std::fprintf(stderr, "mntq serve rows: %d conversations at once (%s decode)\n", n_rows,
                             rows_conc ? "concurrent" : "sequential");
                const auto take_token = [&](RowReq& r, int32_t out) {
                    ++r.produced;
                    r.produced_ids.push_back(out);
                    std::printf("T %d %d\n", r.rid, out);
                    r.pos += 1;
                    r.pending = out;
                    bool stop = r.produced >= r.max_new;
                    if (!stop && o.stop_eos &&
                        std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) out) != o.eos_ids.end()) {
                        stop = true;
                        r.finish = "stop";
                    }
                    if (stop) finish_row(r);
                };
                // (per-row window-split policy + the adaptive tier between rounds, as the single loop runs
                // them: splitW chosen per width by timing, adapt swaps promoted on the main loop thread
                // between rounds over the rows' merged usage - never from a row thread, so a swap can
                // never rewrite a slot another row's in-flight window is reading)
                std::vector<strata::spec::WindowSplitPolicy> row_wsplit((size_t) n_rows);
                const bool rows_adapt_on = o.adapt_every > 0 && o.adapt_swaps > 0;
                cudaStream_t rows_adapt_stream = nullptr;
                cudaEvent_t rows_adapt_ev = nullptr;
                std::vector<std::pair<int32_t, int32_t>> rows_pending;   // (residency index, slot) in flight
                if (rows_adapt_on) {
                    if (cudaStreamCreateWithFlags(&rows_adapt_stream, cudaStreamNonBlocking) != cudaSuccess ||
                        cudaEventCreateWithFlags(&rows_adapt_ev, cudaEventDisableTiming) != cudaSuccess) {
                        std::fprintf(stderr, "mntq serve rows: the adaptive tier's stream did not fit - rows "
                                             "decode without it\n");
                        if (rows_adapt_stream) { cudaStreamDestroy(rows_adapt_stream); rows_adapt_stream = nullptr; }
                    }
                }
                const bool rows_adapt = rows_adapt_stream != nullptr;
                auto slot_is_lent = [&](int32_t slot, int64_t idx) -> bool {
                    if (!xcache.lent() || slot < 0) return false;
                    const uint8_t* base = xcache.device_slot(0);
                    const int64_t layer = idx / g.n_expert;
                    const uint64_t end = (uint64_t) (((slot + 1 < xcache.slots()) ? xcache.device_slot(slot + 1)
                        : xcache.device_slot(slot) + strata::kernels::cpu::expert_layout().blob_bytes(layer)) - base);
                    return end > xcache.lent_from();
                };
                auto apply_rows_pending = [&](bool wait) {
                    if (rows_pending.empty()) return;
                    if (wait) cudaEventSynchronize(rows_adapt_ev);
                    else if (cudaEventQuery(rows_adapt_ev) != cudaSuccess) return;
                    for (const auto& [idx, slot] : rows_pending) {
                        if (slot_is_lent(slot, idx)) {
                            // (the slot was lent after the swap queued: un-claim it in both tables
                            // instead of marking it resident in unmapped memory)
                            xcache.release_resident(idx / g.n_expert, (int32_t) (idx % g.n_expert), slot);
                            continue;
                        }
                        host_res[(size_t) idx] = slot;
                    }
                    rows_pending.clear();
                    if (d_res != nullptr)
                        cudaMemcpy(d_res, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
                };
                // (lazy rows: refill the experts a promotion evicted, once their slots are mapped again -
                // the VLEND reclaim pattern; records whose slots are still lent stay recorded)
                auto rows_res_upload = [&]() {
                    if (d_res != nullptr)
                        cudaMemcpy(d_res, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
                };
                rows_refill_lent = [&]() -> bool {
                    if (rows_lent.empty()) return true;
                    const uint64_t frontier = xcache.lent() ? xcache.lent_from() : (uint64_t) xcache.bytes();
                    const uint8_t* base = xcache.device_slot(0);
                    std::vector<std::pair<int32_t, int32_t>> done, keep;
                    bool filled = true;
                    for (const auto& rec : rows_lent) {
                        const int64_t idx = rec.first, slot = rec.second;
                        const int64_t l = idx / g.n_expert, ex = idx % g.n_expert;
                        const int64_t nb = (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(l);
                        const uint64_t off = (uint64_t) (xcache.device_slot(slot) - base);
                        if (off + (uint64_t) nb > frontier) { keep.push_back(rec); continue; }
                        const uint8_t* b = srcp->blob(l, ex);
                        const bool blocking = refill_blocking() || !srcp->stable(l, ex);
                        std::string e;
                        if (b == nullptr || !(blocking ? xcache.fill_slot_blocking(slot, b, e, nb)
                                                       : xcache.fill_slot_queued(slot, b, e, nb))) {
                            std::fprintf(stderr, "mntq serve rows: refilling a lent expert failed (%s)\n", e.c_str());
                            filled = false;
                            keep.push_back(rec);
                            continue;
                        }
                        done.push_back(rec);
                    }
                    std::string se;
                    if (!xcache.sync_queued(se)) filled = false;
                    for (const auto& [idx, slot] : done) host_res[(size_t) idx] = slot;
                    if (!done.empty()) rows_res_upload();
                    rows_lent = keep;
                    return filled;
                };
                // (lazy promotion: lend one voucher of cache tail - evicting its experts as VLEND does -
                // and grow a fresh row into the freed VRAM. Rounds are fork-join and admission runs
                // between them, so no row thread is decoding while the residency table mutates.)
                // (promotion-failure cooldown: a failed session_init (pinned RAM exhausted at 131k
                // streaming) costs seconds of main-loop time per attempt - RoPE build, per-layer
                // syncs - and drain retries would repeat it on every finish. One failure parks
                // further attempts for 10 s or until the row count changes (a release frees pinned RAM))
                Clock::time_point promote_fail_at{};
                int promote_fail_rows = -1;
                auto promote_note_fail = [&]() {
                    promote_fail_at = Clock::now();
                    promote_fail_rows = (int) rows.size();
                };
                promote_row = [&]() -> bool {
                    if (!rows_lazy || (int) rows.size() >= row_cap) return false;
                    if (promote_fail_rows == (int) rows.size() && promote_fail_at.time_since_epoch().count() &&
                        std::chrono::duration_cast<std::chrono::milliseconds>(
                            Clock::now() - promote_fail_at).count() < 10000)
                        return false;
                    const int idx = (int) rows.size();
                    const uint64_t sess_b = strata::core::session_bytes(g, o.max_context, K);
                    const uint64_t ver_b = strata::core::Verifier::arena_bytes_needed(
                        g, o.max_context, K, ver_max_t, n_vocab, (int64_t) rows_taps.size());
                    const uint64_t ple_b = (uint64_t) strata::kernels::NG_N_EMBD * 4 +
                                           strata::core::ple_run_scratch_bytes();
                    const uint64_t clone_b = rows_want_df2 && rows_voucher_bytes > sess_b + ver_b
                        ? rows_voucher_bytes - sess_b - ver_b : 0;
                    const uint64_t need = sess_b + ver_b + ple_b + clone_b;
                    const uint64_t margin = 256ull << 20;   // (the boot gate's floor, kept after promotion)
                    size_t free_now = 0, total_now = 0;
                    cudaMemGetInfo(&free_now, &total_now);
                    // (lendable = still-MAPPED cache bytes above the floor. lend_tail also counts
                    // already-unmapped pieces as given, which frees nothing - the frontier delta below
                    // is the honest newly-unmapped measure, and reclaiming a failed lend's bytes from
                    // the frontier's near end would ratchet earlier vouchers: failures keep their lend
                    // recorded for the idle-release reclaim instead of undoing it)
                    const uint64_t mapped_lendable = xcache.lendable()
                        ? (xcache.lent() ? xcache.lent_from() : (uint64_t) xcache.bytes()) - rows_keep_bytes : 0;
                    if ((uint64_t) free_now + mapped_lendable < need + margin) {
                        std::fprintf(stderr, "mntq serve rows: row %d cannot promote yet (%llu MiB free + %llu MiB "
                                             "lendable < %llu MiB row + margin) - request waits\n", idx,
                                     (unsigned long long) (free_now >> 20), (unsigned long long) (mapped_lendable >> 20),
                                     (unsigned long long) (need >> 20));
                        return false;
                    }
                    const uint64_t want_lend = (uint64_t) free_now >= need + margin ? 0 : need + margin - free_now;
                    if (rows_adapt) apply_rows_pending(true);   // (no swap may still be copying into the slots about to go)
                    const uint64_t unmapped_before = xcache.lent() ? (uint64_t) xcache.bytes() - xcache.lent_from() : 0;
                    // (lend_tail counts already-unmapped pieces toward its request, so ask for the
                    // cumulative unmapped total or later promotions under-lend by the earlier vouchers)
                    const uint64_t want_total = unmapped_before + want_lend;
                    uint64_t given = 0, from = 0;
                    std::string lerr;
                    if (want_lend > 0 && !xcache.lend_tail(want_total, rows_keep_bytes, from, given, lerr)) {
                        std::fprintf(stderr, "mntq serve rows: lending the cache tail failed (%s)\n", lerr.c_str());
                        given = 0;
                    }
                    const uint64_t unmapped_after = xcache.lent() ? (uint64_t) xcache.bytes() - xcache.lent_from() : 0;
                    const uint64_t newly = unmapped_after > unmapped_before ? unmapped_after - unmapped_before : 0;
                    size_t evicted = 0;
                    int64_t live_slots = xcache.slots();
                    if (xcache.lent()) {   // (evict before any further check: unmapped slots must never be readable)
                        const uint64_t frontier = xcache.lent_from();
                        const uint8_t* base = xcache.device_slot(0);
                        int32_t first = 0;
                        while (first < (int32_t) xcache.slots() &&
                               (first + 1 < (int32_t) xcache.slots()
                                    ? (uint64_t) (xcache.device_slot(first + 1) - base)
                                    : (uint64_t) xcache.bytes()) <= frontier)
                            ++first;
                        live_slots = first;
                        for (size_t i = 0; i < host_res.size(); ++i)
                            if (host_res[i] >= first) {
                                rows_lent.emplace_back((int32_t) i, host_res[i]);
                                host_res[i] = strata::core::kNotResident;
                                ++evicted;
                            }
                        rows_res_upload();
                    }
                    size_t free_after = free_now;
                    cudaMemGetInfo(&free_after, &total_now);
                    auto fail_keeps_lent = [&]() -> bool {
                        rows_restore_bytes += newly;   // (reclaimed with the next successful row's release)
                        promote_note_fail();
                        return false;
                    };
                    if ((uint64_t) free_after < need + margin) {   // (the driver gave back less than measured)
                        std::fprintf(stderr, "mntq serve rows: row %d promotion paused - only %llu MiB free after "
                                             "lending %llu MiB (needs %llu MiB + margin); the lent tail stays out "
                                             "until an idle release reclaims it\n", idx,
                                     (unsigned long long) (free_after >> 20), (unsigned long long) (newly >> 20),
                                     (unsigned long long) (need >> 20));
                        return fail_keeps_lent();
                    }
                    std::string aerr;
                    if (!rows.add_row(wt, g, vh, native_head.loaded() ? &native_head : nullptr, o.max_context, K,
                                      ver_max_t, 0, main_cs, aerr, rows_taps, df2pak_block_input)) {
                        std::fprintf(stderr, "mntq serve rows: row %d promotion failed (%s) - lent tail kept for "
                                             "the idle-release reclaim\n", idx, aerr.c_str());
                        return fail_keeps_lent();
                    }
                    rows.verifier(idx).set_pcie_mode(o.pcie_mode == "dma" ? 0 : o.pcie_mode == "direct" ? 1 : 2);
                    rows.verifier(idx).set_pcie_active(o.pcie_frac > 0.0);
                    rows.verifier(idx).set_split(o.spec_split > 0);
                    if (!wire_row_ple(idx)) {   // (tiny buffers, but a row without them cannot run PLE)
                        rows.shrink_to(idx);
                        std::fprintf(stderr, "mntq serve rows: row %d promotion failed (PLE wiring) - lent tail kept\n", idx);
                        return fail_keeps_lent();
                    }
                    if (rows_want_df2) make_row_clone(idx);
                    rows_lent_bytes.push_back(newly + rows_restore_bytes);
                    rows_restore_bytes = 0;
                    free_rows.push_back(idx);
                    std::fprintf(stderr, "mntq serve rows: promoted row %d on burst (lent %llu MiB of cache tail, "
                                         "%zu experts evicted, %lld cache slots live)\n", idx,
                                 (unsigned long long) (newly >> 20), evicted, (long long) live_slots);
                    return true;
                };
                auto adapt_rows = [&]() {
                    if (!rows_pending.empty()) return;   // (the previous swaps are still in flight)
                    struct Swap { float gain; int32_t layer, in, out; };
                    std::vector<Swap> swaps;
                    std::vector<std::pair<float, int32_t>> cand, vict;
                    std::vector<float> merged((size_t) (g.n_layers * g.n_expert), 0.0f);
                    for (auto& drv : row_drives)
                        for (size_t i = 0; i < merged.size() && i < drv.d.usage.size(); ++i) merged[i] += drv.d.usage[i];
                    for (int64_t l = 0; l < g.n_layers; ++l) {
                        cand.clear();
                        vict.clear();
                        const float* u = merged.data() + l * g.n_expert;
                        const int32_t* r = host_res.data() + l * g.n_expert;
                        for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                            if (r[e] < 0) {
                                if (u[e] >= 2.0f && srcp->stable(l, e)) cand.emplace_back(u[e], e);
                            } else if (srcp->stable(l, e)) {
                                vict.emplace_back(u[e], e);
                            }
                        }
                        if (cand.empty() || vict.empty()) continue;
                        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
                        const size_t nc = std::min(cand.size(), vict.size());
                        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                                          [](auto& a, auto& b) { return a.first < b.first; });
                        for (size_t i = 0; i < nc; ++i) {
                            if (cand[i].first < vict[i].first + o.adapt_gain) break;
                            swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second});
                        }
                    }
                    std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
                    if ((int) swaps.size() > o.adapt_swaps) swaps.resize((size_t) o.adapt_swaps);
                    for (const Swap& s : swaps) {
                        const size_t in = (size_t) s.layer * g.n_expert + s.in, out = (size_t) s.layer * g.n_expert + s.out;
                        const int32_t slot = host_res[out];
                        const uint8_t* b = srcp->blob(s.layer, s.in);
                        if (slot < 0 || b == nullptr) continue;
                        if (slot_is_lent(slot, (int64_t) out)) continue;          // (unmapped right now)
                        if (xcache.slot_of(s.layer, s.out) != slot) continue;    // (tables disagree: never copy under a live victim)
                        // (swap the tables FIRST, then copy: if the copy cannot queue, roll the tables
                        // back - the previous order queued the copy before the residency swap, so a
                        // failed swap left new contents under the still-resident victim, and aborted
                        // every later batch on the same swap)
                        if (!xcache.swap_resident(s.layer, s.out, s.in, slot)) continue;
                        const cudaError_t me = cudaMemcpyAsync(xcache.device_slot(slot), b,
                                            (size_t) strata::kernels::cpu::expert_layout().blob_bytes(s.layer),
                                            cudaMemcpyHostToDevice, rows_adapt_stream);
                        if (me != cudaSuccess) {
                            xcache.swap_resident(s.layer, s.in, s.out, slot);   // (roll back)
                            static std::atomic<int> shown{0};
                            if (shown.fetch_add(1) < 5)
                                std::fprintf(stderr, "mntq serve rows: adaptive refill copy failed (%s) slot=%d\n",
                                             cudaGetErrorString(me), slot);
                            continue;
                        }
                        host_res[out] = strata::core::kNotResident;   // evicted now: the CPU computes it meanwhile
                        rows_pending.emplace_back((int32_t) in, slot);  // resident once the copy has landed
                    }
                    if (!swaps.empty()) cudaEventRecord(rows_adapt_ev, rows_adapt_stream);
                    for (auto& drv : row_drives)
                        for (float& v : drv.d.usage) v *= 0.7f;
                };
                int64_t rows_round = 0;
                // One decode round for a row: with a live clone, a speculative window (the anchor pending
                // token plus the drafts the previous round prepared, confidence-cut as the single loop
                // cuts them); without one, the one-token step rows always had. Verify decides either way,
                // so a bad draft costs speed, never correctness. Runs on the caller's thread (rows_conc
                // gives each row its own); the CPU pool serializes inside drive_pool_multi.
                std::function<bool(RowReq&, Drive&, std::string&)> row_step;
                row_step = [&](RowReq& r, Drive& drv, std::string& e) -> bool {
                    const int row = r.row;
                    auto& v = rows.verifier(row);
                    v.set_sampling(r.sp);
                    strata::core::Dflash2Drafter* df = (!r.df2_dead && row_df2.size() > (size_t) row && row_df2[(size_t) row])
                        ? row_df2[(size_t) row].get() : nullptr;
                    int keep = 0;
                    if (df && !r.first) {
                        double cum = 1.0;
                        while (keep < r.ndraft) {
                            const double pr = r.dprob[keep];
                            if (o.draft_conf > 0.0) {
                                cum *= pr;
                                if (cum < o.draft_conf) break;
                            } else if (r.sp.min_p > 0.0f && pr < r.sp.min_p) break;
                            ++keep;
                        }
                    }
                    int T = 1 + keep;
                    const int64_t room = o.max_context - r.pos;
                    if (T > room) T = (int) std::max<int64_t>(room, 1);
                    int32_t window[8], outv[8];
                    window[0] = r.pending;
                    for (int i = 1; i < T; ++i) window[i] = r.drafts[i - 1];
                    const int64_t pos0 = r.pos;
                    const bool split_win = o.spec_split < 0 ? row_wsplit[(size_t) row].split(T) : o.spec_split > 0;
                    v.set_split(split_win);
                    const bool measured_win = v.has_graph(T, split_win);
                    const auto vw0 = Clock::now();
                    const bool win_ok = v.run(T, window, pos0, &drive_pool_multi, &drv, outv, e);
                    if (win_ok && !drv.d.failed && measured_win)
                        row_wsplit[(size_t) row].observe(T, split_win,
                                                         std::chrono::duration<double, std::milli>(Clock::now() - vw0).count());
                    if (!win_ok) return false;
                    int a = 0;
                    while (a < T - 1 && window[a + 1] == outv[a]) ++a;
                    r.draft_offered += T - 1;
                    r.draft_accepted += a;
                    if (!v.commit(a + 1, e)) return false;
                    r.first = false;
                    // (emit the accepted tokens; take_token advances pos/pending and finishes on eos/cap -
                    // accepted rows past the finish are already committed, and the row resets at admission)
                    for (int i = 0; i <= a && r.active; ++i) take_token(r, outv[i]);
                    if (df && r.active) {
                        df->note_rows(outv, a + 1, pos0);
                        int32_t dd[strata::core::Dflash2Drafter::kDrafts];
                        float pp[strata::core::Dflash2Drafter::kDrafts];
                        if (!df->draft(v.tap_dev(), a + 1, pos0, outv[a], dd, pp, e)) {
                            std::fprintf(stderr, "mntq serve rows: row %d's draft failed (%s) - it decodes "
                                                 "without drafting from here\n", row, e.c_str());
                            r.df2_dead = true;
                            df->reset();
                        } else {
                            r.ndraft = 0;
                            for (int i = 0; i < df2pak_maxd && i < strata::core::Dflash2Drafter::kDrafts; ++i) {
                                r.drafts[i] = dd[i];
                                r.dprob[i] = pp[i];
                                ++r.ndraft;
                            }
                        }
                    }
                    return true;
                };
                // (sliced prompt reads: a long prompt (an agent harness's 15-30k tokens) reads a bounded
                // slice per round instead of blocking every other row's decode for minutes at the
                // fork-join barrier. read_prompt[_taps] is resumable by position and the row state
                // persists between slices, so slicing changes only the scheduling - the same windows,
                // the same experts, no extra cache churn. The slice is a whole number of prompt windows
                // (min 64 tokens); MNTQ_ROWS_PROMPT_SLICE overrides it in tokens (0 = read whole).
                const int64_t prompt_slice_w = std::max<int64_t>(1, o.prompt_window);
                const int64_t prompt_slice =
                    ((std::max<int64_t>(prompt_slice_w, 64) + prompt_slice_w - 1) / prompt_slice_w) * prompt_slice_w;
                // (rows prefix cache: a RAM snapshot of a completed prompt read - running state + used
                // K/V pages + pooled rows, the single loop's ConvSnapshot shape - so a later request on
                // ANY row restores the shared prefix and reads only the delta. Without it every row
                // reset and re-read the whole prompt: (0 cached) on every multi-turn continuation)
                // (per-row GDN checkpoints at read boundaries: when a later prompt diverges from this
                // row's retained stream (an edited message, a re-rendered assistant turn), the live
                // prefix cannot roll back - but the checkpoint at the last matching boundary can:
                // restore it, keep the KV cells below it (still resident, untouched), read the delta.
                // Works under KV streaming too, where snapshots are unavailable)
                auto capture_row_ckpt = [&](RowReq& r, int64_t L, void* sync_stream = nullptr) {
                    if (L < 1024) return;
                    auto& vec = row_ckpts[(size_t) r.row];
                    for (auto& c : vec)
                        if ((int64_t) c.ids.size() == L &&
                            std::equal(c.ids.begin(), c.ids.end(), r.prompt.begin())) {
                            c.used = ++row_ckpt_seq;
                            return;
                        }
                    // (the chunked path writes this row's state on its module stream only, so syncing
                    // that stream suffices there; verify-window reads use the verifier's own stream,
                    // hence the device-wide sync when no stream is named)
                    if (sync_stream ? cudaStreamSynchronize((cudaStream_t) sync_stream) != cudaSuccess
                                    : cudaDeviceSynchronize() != cudaSuccess)
                        return;
                    ConvCheckpoint c;
                    if (!checkpoint_save(c, rows.state(r.row), g)) return;
                    c.ids.assign(r.prompt.begin(), r.prompt.begin() + (ptrdiff_t) L);
                    c.used = ++row_ckpt_seq;
                    vec.push_back(std::move(c));
                    while (vec.size() > 8) vec.erase(vec.begin());
                    auto ckpt_bytes = [](const ConvCheckpoint& c2) {
                        return (int64_t) (c2.gdn.size() + c2.ple.size() + c2.tails.size());
                    };
                    int64_t tot = 0;
                    for (auto& v2 : row_ckpts) for (auto& c2 : v2) tot += ckpt_bytes(c2);
                    while (tot > (int64_t) (1ll << 30)) {
                        uint64_t oldest = UINT64_MAX;
                        for (auto& v2 : row_ckpts) for (auto& c2 : v2) oldest = std::min(oldest, c2.used);
                        if (oldest == UINT64_MAX) break;
                        for (auto& v2 : row_ckpts) {
                            auto it = std::find_if(v2.begin(), v2.end(),
                                                   [&](const ConvCheckpoint& c2) { return c2.used == oldest; });
                            if (it != v2.end()) { tot -= ckpt_bytes(*it); v2.erase(it); break; }
                        }
                    }
                };
                auto restore_row_ckpt = [&](RowReq& r) -> bool {
                    const int64_t total = (int64_t) r.prompt.size() - 1;
                    ConvCheckpoint* best = nullptr;
                    int64_t best_len = 0;
                    for (auto& c : row_ckpts[(size_t) r.row]) {
                        const int64_t len = (int64_t) c.ids.size();
                        if (len < 1024 || len > total || len <= best_len) continue;
                        if (std::equal(c.ids.begin(), c.ids.end(), r.prompt.begin())) { best = &c; best_len = len; }
                    }
                    if (!best) return false;
                    if (cudaDeviceSynchronize() != cudaSuccess ||
                        !checkpoint_restore(*best, rows.state(r.row), g))
                        return false;
                    r.prompt_pos = best_len;
                    r.prompt_reused = best_len;
                    std::fprintf(stderr, "mntq serve rows: row %d restored live checkpoint (%lld cached, delta %lld)\n",
                                 r.row, (long long) best_len, (long long) (total - best_len));
                    return true;
                };
                struct RowSnapshot {
                    ConvCheckpoint base;
                    std::vector<int32_t> ids;      // (committed prompt tokens: all but the pending last)
                    std::vector<uint8_t> kv, pooled;
                    int32_t ple_prev[2] = {-1, -1};
                    int32_t ple_token = -1;
                    uint64_t used = 0, hits = 0;
                };
                std::vector<RowSnapshot> row_snaps;
                uint64_t row_snap_clock = 0;
                const bool rows_snap_on = [&] {
                    const char* v = std::getenv("MNTQ_CONV_SNAPSHOTS");
                    if (v != nullptr && v[0] == '0') return false;
                    return g.n_qsa_layers() > 0 && o.prompt_cache_ram_mib > 0 &&
                           rows.state(0).qsa_states[0].kv_mode == 0;
                }();
                const int64_t row_snap_budget = std::max<int64_t>(0, (int64_t) o.prompt_cache_ram_mib << 20);
                auto row_snap_bytes_of = [](const RowSnapshot& s) -> int64_t {
                    return (int64_t) (s.base.gdn.size() + s.base.ple.size() + s.base.tails.size() + s.kv.size() +
                                      s.pooled.size());
                };
                auto capture_row_snap = [&](RowReq& r) {
                    if (!rows_snap_on) return;
                    const int64_t L = r.prompt_pos;
                    if (L < 1024) return;
                    for (auto& s : row_snaps)
                        if ((int64_t) s.ids.size() == L &&
                            std::equal(s.ids.begin(), s.ids.end(), r.prompt.begin())) {
                            s.used = ++row_snap_clock;
                            return;
                        }
                    auto& rss = rows.state(r.row);
                    const int64_t pages = (L + qsnap.page_size - 1) / qsnap.page_size;
                    int64_t kv_bytes = 0;
                    for (int64_t i = 0; i < g.n_qsa_layers(); ++i)
                        for (const auto& [pool, w] : snap_kv_arrays(rss.qsa_states[i]))
                            kv_bytes += pages * qsnap.n_head_kv * qsnap.page_size * w;
                    const int64_t pooled_bytes = (L / qsnap.idx_block) * qsnap.idx_dim * 4 * g.n_qsa_layers();
                    const ConvStateSizes cz = conv_state_sizes(g);
                    const int64_t new_bytes = (int64_t) (cz.gdn + cz.ple + cz.tail * (size_t) g.n_qsa_layers()) +
                                              kv_bytes + pooled_bytes;
                    if (new_bytes > row_snap_budget) return;
                    while (!row_snaps.empty()) {
                        int64_t total = new_bytes;
                        for (const auto& q : row_snaps) total += row_snap_bytes_of(q);
                        if (total <= row_snap_budget) break;
                        size_t v = 0;
                        for (size_t i = 1; i < row_snaps.size(); ++i)
                            if (row_snaps[i].used < row_snaps[v].used) v = i;
                        row_snaps.erase(row_snaps.begin() + (ptrdiff_t) v);
                    }
                    if (cudaDeviceSynchronize() != cudaSuccess) return;
                    RowSnapshot s;
                    if (!checkpoint_save(s.base, rss, g)) return;
                    s.ids.assign(r.prompt.begin(), r.prompt.begin() + (ptrdiff_t) L);
                    s.base.ids = s.ids;
                    s.kv.resize((size_t) kv_bytes);
                    size_t at = 0;
                    for (int64_t i = 0; i < g.n_qsa_layers(); ++i)
                        for (const auto& [pool, w] : snap_kv_arrays(rss.qsa_states[i])) {
                            const size_t bytes = (size_t) (pages * qsnap.n_head_kv * qsnap.page_size * w);
                            if (cudaMemcpy(s.kv.data() + at, pool, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return;
                            at += bytes;
                        }
                    s.pooled.resize((size_t) pooled_bytes);
                    at = 0;
                    for (int64_t i = 0; i < g.n_qsa_layers(); ++i) {
                        const size_t bytes = (size_t) ((L / qsnap.idx_block) * qsnap.idx_dim * 4);
                        if (bytes && cudaMemcpy(s.pooled.data() + at, rss.qsa_states[i].idx_pooled, bytes,
                                                cudaMemcpyDeviceToHost) != cudaSuccess)
                            return;
                        at += bytes;
                    }
                    s.ple_prev[0] = rss.ple_prev[0];
                    s.ple_prev[1] = rss.ple_prev[1];
                    s.ple_token = rss.ple_token;
                    s.used = ++row_snap_clock;
                    row_snaps.push_back(std::move(s));
                    std::fprintf(stderr, "mntq serve rows: prefix snapshot saved at %lld tokens (%zu held, %.1f MiB)\n",
                                 (long long) L, row_snaps.size(), (double) new_bytes / 1048576.0);
                };
                auto restore_row_snap = [&](RowReq& r) -> bool {
                    if (!rows_snap_on) return false;
                    const int64_t total = (int64_t) r.prompt.size() - 1;
                    RowSnapshot* best = nullptr;
                    int64_t best_len = 0;
                    for (auto& s : row_snaps) {
                        const int64_t len = (int64_t) s.ids.size();
                        if (len < 1024 || len > total || len <= best_len) continue;
                        if (std::equal(s.ids.begin(), s.ids.end(), r.prompt.begin())) { best = &s; best_len = len; }
                    }
                    if (!best) return false;
                    auto& rss = rows.state(r.row);
                    const int64_t L = best_len;
                    const int64_t pages = (L + qsnap.page_size - 1) / qsnap.page_size;
                    if (cudaDeviceSynchronize() != cudaSuccess || !checkpoint_restore(best->base, rss, g)) return false;
                    size_t at = 0;
                    for (int64_t i = 0; i < g.n_qsa_layers(); ++i)
                        for (const auto& [pool, w] : snap_kv_arrays(rss.qsa_states[i])) {
                            const size_t bytes = (size_t) (pages * qsnap.n_head_kv * qsnap.page_size * w);
                            if (cudaMemcpy(pool, best->kv.data() + at, bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                                return false;
                            at += bytes;
                        }
                    at = 0;
                    for (int64_t i = 0; i < g.n_qsa_layers(); ++i) {
                        const size_t bytes = (size_t) ((L / qsnap.idx_block) * qsnap.idx_dim * 4);
                        if (bytes && cudaMemcpy(rss.qsa_states[i].idx_pooled, best->pooled.data() + at, bytes,
                                                cudaMemcpyHostToDevice) != cudaSuccess)
                            return false;
                        at += bytes;
                    }
                    rss.ple_prev[0] = best->ple_prev[0];
                    rss.ple_prev[1] = best->ple_prev[1];
                    rss.ple_token = best->ple_token;
                    r.prompt_pos = L;
                    r.prompt_reused = L;
                    best->used = ++row_snap_clock;
                    best->hits++;
                    std::fprintf(stderr, "mntq serve rows: row %d restored prefix snapshot (%lld cached, delta %lld)\n",
                                 r.row, (long long) L, (long long) (total - L));
                    return true;
                };
                std::vector<int64_t> pf_toks;   // (the chunked path's token scratch, main thread only)
                std::function<bool(RowReq&, Drive&, std::string&)> read_prompt_slice = [&](RowReq& r, Drive& drv, std::string& e) -> bool {
                    const int row = r.row;
                    drv.d.plan = rows.verifier(row).plan_sink();
                    strata::core::Dflash2Drafter* df = nullptr;
                    if (!r.prompt_began) {
                        r.prompt_began = true;
                        r.t_prompt_start = Clock::now();
                        bool live_hit = false;
                        {
                            auto& liv = row_live[(size_t) row];
                            const int64_t total_now = (int64_t) r.prompt.size() - 1;
                            if (liv.valid && (int64_t) liv.ids.size() <= total_now &&
                                std::equal(liv.ids.begin(), liv.ids.end(), r.prompt.begin())) {
                                r.prompt_pos = (int64_t) liv.ids.size();
                                r.prompt_reused = r.prompt_pos;
                                live_hit = true;
                                std::fprintf(stderr, "mntq serve rows: row %d reused its live prefix (%lld cached, delta %lld)\n",
                                             row, (long long) r.prompt_pos, (long long) (total_now - r.prompt_pos));
                            }
                        }
                        if (!live_hit) {
                            auto& liv = row_live[(size_t) row];
                            if (liv.valid && (int64_t) liv.ids.size() >= 1024) {
                                int64_t common = 0;
                                const int64_t lim = std::min<int64_t>((int64_t) liv.ids.size(), (int64_t) r.prompt.size());
                                while (common < lim && liv.ids[(size_t) common] == r.prompt[(size_t) common]) ++common;
                                std::fprintf(stderr, "mntq serve rows: row %d live miss: retained %lld, common %lld, "
                                                     "retained tok %d vs prompt tok %lld\n", row,
                                             (long long) liv.ids.size(), (long long) common,
                                             common < (int64_t) liv.ids.size() ? liv.ids[(size_t) common] : -1,
                                             common < (int64_t) r.prompt.size() ? (long long) r.prompt[(size_t) common] : -1LL);
                            }
                            liv.ids.clear();
                            liv.valid = false;   // (checkpoint/snapshot restore or reset replaces the retained state)
                            bool restored = restore_row_ckpt(r);
                            if (!restored) restored = restore_row_snap(r);
                            if (!restored) {
                                row_ckpts[(size_t) row].clear();
                                if (rows_lazy && rows_restore_bytes > 0) {
                                    // (bytes lent by failed promotions are still out: with VRAM this low
                                    // the reset's KV-stream map launch can fail - reclaim them first)
                                    size_t fb = 0, tb = 0;
                                    cudaMemGetInfo(&fb, &tb);
                                    if (fb < (256ull << 20)) {
                                        uint64_t g2 = 0;
                                        std::string e2;
                                        if (xcache.reclaim_bytes(rows_restore_bytes, g2, e2)) {
                                            rows_restore_bytes -= g2;
                                            if (rows_refill_lent) rows_refill_lent();
                                        }
                                    }
                                }
                                if (!rows.reset_row(row, main_cs, e)) return false;
                            }
                        }
                        df = row_df2.size() > (size_t) row && row_df2[(size_t) row] ? row_df2[(size_t) row].get() : nullptr;
                        bool cold = false;
                        if (df && !df->begin_request(r.prompt.data(), (int64_t) r.prompt.size(), 0, &cold)) {
                            std::fprintf(stderr, "mntq serve rows: row %d's drafter begin_request "
                                                 "failed (%s) - no drafting for it\n", row, e.c_str());
                            r.prompt_taps = false;
                        }
                    }
                    if (rows_chunked_on && !r.prompt_chunked && !r.prompt_chunk_decided) {
                        const int64_t total_all = (int64_t) r.prompt.size() - 1;
                        if (total_all < 1024) {
                            r.prompt_chunk_decided = true;   // (verify windows read a short prompt in under a second)
                        } else if (rows_prefill_alive >= 2) {
                            if (++r.prompt_defer >= 20) {
                                r.prompt_chunk_decided = true;
                                std::fprintf(stderr, "mntq serve rows: row %d chunked prefill unavailable (2 modules alive) - verify-window reads\n", row);
                            } else {
                                return true;   // (retry next round, before any token is read)
                            }
                        } else {
                            size_t free_now = 0, total_now = 0;
                            cudaMemGetInfo(&free_now, &total_now);
                            const bool can_lend = rows_lazy && xcache.lendable();
                            const uint64_t frontier0 = xcache.lent() ? xcache.lent_from() : (uint64_t) xcache.bytes();
                            const uint64_t lendable = can_lend && frontier0 > rows_keep_bytes ? frontier0 - rows_keep_bytes : 0;
                            int64_t chunk_pick = 0;
                            uint64_t pick_bytes = 0;
                            for (const int64_t cand : {1024, 512}) {   // (1024 = the single loop's own auto chunk; its on_chunk granularity is also the checkpoint granularity)
                                const uint64_t need_b = strata::prefill::Prefill::bytes_needed(g, rows.state(row), cand);
                                if ((uint64_t) free_now + lendable >= need_b + (128ull << 20)) { chunk_pick = cand; pick_bytes = need_b; break; }
                            }
                            if (chunk_pick == 0) {
                                if (++r.prompt_defer < 20) return true;
                                r.prompt_chunk_decided = true;
                                std::fprintf(stderr, "mntq serve rows: row %d chunked prefill unavailable (no layout fits, even lent; pre-funded %lld MiB) - verify-window reads\n", row,
                                             (long long) rows_prefill_reserved_mib);
                            } else {
                                // (fund the shortfall from the cache tail down to the rows floor - the
                                // promotion lend, reclaimed when this module is destroyed)
                                uint64_t lend_new = 0;
                                if ((uint64_t) free_now < pick_bytes + (128ull << 20)) {
                                    const uint64_t shortfall = pick_bytes + (128ull << 20) - free_now;
                                    if (rows_adapt) apply_rows_pending(true);
                                    const uint64_t unmapped_before = xcache.lent() ? (uint64_t) xcache.bytes() - xcache.lent_from() : 0;
                                    uint64_t given = 0, from = 0;
                                    std::string lerr;
                                    if (xcache.lend_tail(unmapped_before + shortfall, rows_keep_bytes, from, given, lerr)) {
                                        const uint64_t unmapped_after = xcache.lent() ? (uint64_t) xcache.bytes() - xcache.lent_from() : 0;
                                        lend_new = unmapped_after > unmapped_before ? unmapped_after - unmapped_before : 0;
                                        if (lend_new > 0) {
                                            const uint64_t frontier = xcache.lent_from();
                                            const uint8_t* base = xcache.device_slot(0);
                                            int32_t first = 0;
                                            while (first < (int32_t) xcache.slots() &&
                                                   (first + 1 < (int32_t) xcache.slots()
                                                        ? (uint64_t) (xcache.device_slot(first + 1) - base)
                                                        : (uint64_t) xcache.bytes()) <= frontier)
                                                ++first;
                                            for (size_t i = 0; i < host_res.size(); ++i)
                                                if (host_res[i] >= first) {
                                                    rows_lent.emplace_back((int32_t) i, host_res[i]);
                                                    host_res[i] = strata::core::kNotResident;
                                                }
                                            rows_res_upload();
                                            rows_module_lent[(size_t) row] = lend_new;
                                        }
                                    } else {
                                        std::fprintf(stderr, "mntq serve rows: lending for row %d's prefill module failed (%s)\n", row, lerr.c_str());
                                    }
                                }
                                for (int64_t cand = chunk_pick; cand >= 512 && !r.prompt_chunked; cand /= 2) {
                                    auto m = std::make_unique<strata::prefill::Prefill>();
                                    std::string ie;
                                    if (!m->init(wt, g, rows.state(row), srcp, &xcache,
                                                 host_res.empty() ? nullptr : host_res.data(),
                                                 cand, main_cs, ie)) {
                                        std::fprintf(stderr, "mntq serve rows: row %d chunked prefill init at %lld failed (%s) - trying smaller\n", row, (long long) cand, ie.c_str());
                                        continue;
                                    }
                                    chunk_pick = cand;
                                    pick_bytes = strata::prefill::Prefill::bytes_needed(g, rows.state(row), cand);
                                    m->should_stop = [&]() { return stop_req.load(); };
                                    m->on_chunk = [&r, &capture_row_ckpt, main_cs](const float*, int64_t T, int64_t p0, std::string&) -> bool {
                                        const int64_t done = std::min<int64_t>(p0 + T, (int64_t) r.prompt.size() - 1);
                                        const double ms = std::chrono::duration<double, std::milli>(
                                            Clock::now() - r.t_prompt_start).count();
                                        std::printf("PP %d %lld %lld %.1f %.1f %lld\n", r.rid, (long long) done,
                                                    (long long) r.prompt.size() - 1, ms,
                                                    ms > 0 ? 1000.0 * (double) done / ms : 0.0,
                                                    (long long) r.prompt_reused);
                                        strata::core::progress_beat();
                                        if (done >= r.next_bound_at && done < (int64_t) r.prompt.size() - 1) {
                                            capture_row_ckpt(r, done, main_cs);
                                            r.next_bound_at = done + (done >= 4096 ? 2048 : 1024);
                                        }
                                        return true;
                                    };
                                    df = r.prompt_taps && row_df2.size() > (size_t) row && row_df2[(size_t) row]
                                        ? row_df2[(size_t) row].get() : nullptr;
                                    if (df && rows_want_df2) {
#if defined(STRATA_HAVE_DFLASH2)
                                        m->set_taps(df2pak.tap_layers(), 0, 2048, df2pak_block_input);
                                        m->on_taps = [df, &r](const float* taps, int64_t trows, int64_t p0,
                                                            std::string& ee) -> bool {
                                            if (p0 >= 0 && p0 + trows <= (int64_t) r.prompt.size())
                                                df->note_rows(r.prompt.data() + p0, trows, p0);
                                            return df->context(taps, trows, p0, ee);
                                        };
#endif
                                    }
                                    row_prefill[(size_t) row] = std::move(m);
                                    ++rows_prefill_alive;
                                    r.prompt_chunked = true;
                                    r.prompt_chunk_decided = true;
                                    std::fprintf(stderr, "mntq serve rows: row %d reads its prompt via chunked prefill (%lld-token module, %llu MiB, %llu MiB lent%s)\n", row,
                                                 (long long) chunk_pick, (unsigned long long) (pick_bytes >> 20),
                                                 (unsigned long long) (lend_new >> 20),
                                                 rows_prefill_reserved_mib > 0 ? ", pre-funded" : "");
                                }
                                if (!r.prompt_chunked) {
                                    r.prompt_chunk_decided = true;
                                    if (rows_module_lent[(size_t) row] > 0) {
                                        uint64_t g2 = 0;
                                        std::string e2;
                                        xcache.reclaim_bytes(rows_module_lent[(size_t) row], g2, e2);
                                        rows_module_lent[(size_t) row] = 0;
                                        if (rows_refill_lent) rows_refill_lent();
                                    }
                                    std::fprintf(stderr, "mntq serve rows: row %d chunked prefill unavailable (all layouts failed init) - verify-window reads\n", row);
                                }
                            }
                        }
                    }
                    const int64_t total = (int64_t) r.prompt.size() - 1;
                    const int64_t remain = total - r.prompt_pos;
                    if (remain <= 0) return true;
                    if (r.prompt_chunked && row_prefill[(size_t) row]) {
                        auto* m = row_prefill[(size_t) row].get();
                        if (m->chunk() < 1024) {
                            // (module upgrade: created at 512 under momentary VRAM pressure; once the
                            // pressure eases (a lent voucher reclaimed, another row finished), swap it
                            // for a 1024 module mid-read - the state lives in the session, only the
                            // module's buffers are replaced. Conservative: only when free VRAM covers
                            // the new module even with the old one still alive)
                            size_t fb = 0, tb = 0;
                            cudaMemGetInfo(&fb, &tb);
                            const uint64_t need1024 = strata::prefill::Prefill::bytes_needed(g, rows.state(row), 1024);
                            const uint64_t cur_bytes = strata::prefill::Prefill::bytes_needed(g, rows.state(row), m->chunk());
                            if ((uint64_t) fb >= need1024 + (128ull << 20) + cur_bytes) {
                                destroy_row_prefill(row);
                                r.prompt_chunked = false;
                                r.prompt_chunk_decided = false;
                                std::fprintf(stderr, "mntq serve rows: row %d upgraded its prefill module to 1024 tokens mid-read\n", row);
                                return read_prompt_slice(r, drv, e);   // (re-enter: creation picks 1024 now)
                            }
                        }
                        bool others_decoding = false;
                        for (const auto& o2 : reqs)
                            if (&o2 != &r && o2.active && o2.prompt_read) others_decoding = true;
                        // (a 512-layout module runs ~130 tok/s: slice it by its own chunk so a round
                        // never stalls the decoding rows for ~15 s; >=1024 layouts take the full slice)
                        const int64_t slice_cap = m->chunk() >= 1024 ? rows_slice_tokens : m->chunk();
                        const int64_t n = (others_decoding && slice_cap > 0)
                            ? std::min<int64_t>(slice_cap, remain) : remain;
                        pf_toks.resize((size_t) n);
                        for (int64_t i = 0; i < n; ++i) pf_toks[(size_t) i] = r.prompt[(size_t) (r.prompt_pos + i)];
                        const bool ok = guarded([&]() { return m->run(pf_toks.data(), n, r.prompt_pos, e); }, e);
                        if (!ok) {
                            if (e == "cancelled") return false;
                            // (a mid-prompt failure (e.g. a lazy allocation on a full card) leaves the
                            // chunk's state half-applied: discard the module, reset the row, and re-read
                            // from position 0 through verify windows - slow, but exactly correct)
                            std::fprintf(stderr, "mntq serve rows: row %d chunked prefill failed (%s) at %lld "
                                                 "tokens - re-reading via verify windows\n", row, e.c_str(),
                                         (long long) r.prompt_pos);
                            destroy_row_prefill(row);
                            row_live[(size_t) row].ids.clear();
                            row_live[(size_t) row].valid = false;   // (the reset below replaces the state)
                            r.prompt_chunked = false;
                            r.prompt_pos = 0;
                            std::string e2;
                            if (!rows.reset_row(row, main_cs, e2)) { e = e2; return false; }
                            e.clear();
                            return true;
                        }
                        r.prompt_pos += n;
                        strata::core::progress_beat();
                        return true;
                    }
                    df = r.prompt_taps && row_df2.size() > (size_t) row && row_df2[(size_t) row]
                        ? row_df2[(size_t) row].get() : nullptr;
                    const int64_t n = prompt_slice > 0 ? std::min<int64_t>(prompt_slice, remain) : remain;
                    const bool ok = df ? rows.read_prompt_taps(row, r.prompt.data() + r.prompt_pos, n, r.prompt_pos,
                                                               &drive_pool_multi, &drv, df, e)
                                       : rows.read_prompt(row, r.prompt.data() + r.prompt_pos, n, r.prompt_pos,
                                                          &drive_pool_multi, &drv, e);
                    if (ok) r.prompt_pos += n;
                    return ok;
                };
                auto emit_prompt_pp = [&](const RowReq& r) {
                    // (the server's prompt-progress line, tagged by rid: read/total/ms/rate/reuse - also
                    // the keep-alive that resets its 10 s wait during a long read)
                    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r.t_prompt_start).count();
                    const double rate = ms > 0 ? (double) r.prompt_pos * 1000.0 / ms : 0.0;
                    std::printf("PP %d %lld %lld %.1f %.1f %lld\n", r.rid, (long long) r.prompt_pos,
                                (long long) r.prompt.size() - 1, ms, rate, (long long) r.prompt_reused);
                };
                auto prompt_slice_done = [&](RowReq& r) {
                    if (r.prompt_pos < (int64_t) r.prompt.size() - 1) return;
                    r.prompt.clear();
                    r.prompt_read = true;
                    r.t_prompt = Clock::now();
                };
                for (;;) {
                    std::vector<std::string> got;
                    {
                        std::lock_guard<std::mutex> lk(in_mu);
                        while (!in_lines.empty()) { got.push_back(std::move(in_lines.front())); in_lines.pop_front(); }
                    }
                    for (auto& l : got) {
                        if (l == "QUIT" || l == "quit") { quitting = true; continue; }
                        if (l.rfind("STOP", 0) == 0) {
                            const int rid = l.size() > 5 ? std::atoi(l.c_str() + 5) : -1;
                            if (rid < 0) { for (auto& r : reqs) if (r.active) finish_row(r); }
                            else if (RowReq* r = row_of(rid)) finish_row(*r);
                            else {   // (a parked GEN: drop it so it never runs)
                                for (size_t i = 0; i < pending_gens.size();) {
                                    const size_t p = pending_gens[i].find("rid=");
                                    const int prid = p == std::string::npos ? -1
                                        : std::atoi(pending_gens[i].c_str() + p + 4);
                                    if (prid == rid) pending_gens.erase(pending_gens.begin() + (long) i);
                                    else ++i;
                                }
                            }
                            continue;
                        }
                        if (!quitting && l.rfind("GEN ", 0) == 0) {
                            if (admit(l) == 1) pending_gens.push_back(l);   // (parked: no row free or promotable yet)
                            continue;
                        }
                    }
                    if (rows_lazy && (!pending_gens.empty() &&
                                      (rows_changed_since_park || !free_rows.empty()))) {
                        // (drain parked GENs when something changed - a row freed; retrying every round
                        // would only re-lend nothing and spam the paused-promotion log)
                        rows_changed_since_park = false;
                        while (!pending_gens.empty()) {
                            std::string ln = std::move(pending_gens.front());
                            pending_gens.erase(pending_gens.begin());
                            if (admit(ln) == 1) { pending_gens.insert(pending_gens.begin(), std::move(ln)); break; }
                        }
                    }
                    {
                        // Read a bounded slice of every not-yet-read row's prompt before this round's decode
                        // (concurrent mode: their verifiers on their own streams; the pool is serialized, so
                        // the slices still serialize on the pool - but each round's slice is short, and the
                        // other rows decode between slices instead of waiting out a whole long prompt).
                        std::vector<size_t> unread;
                        for (size_t ri = 0; ri < reqs.size(); ++ri)
                            if (reqs[ri].active && !reqs[ri].prompt_read) unread.push_back(ri);
                        // (slices run on this thread: the chunked module is per-row state, and the pool
                        // serialized the slices anyway - decode threads still fork-join below)
                        for (size_t ri : unread) {
                            RowReq& r = reqs[ri];
                            if (!read_prompt_slice(r, drive, err)) {
                                std::printf("ERR %d %s\n", r.rid, err.c_str());
                                r.finish = "stop";
                                finish_row(r);
                                continue;
                            }
                            emit_prompt_pp(r);
                            if (r.prompt_pos >= (int64_t) r.prompt.size() - 1) {
                                capture_row_snap(r);
                                capture_row_ckpt(r, r.prompt_pos, r.prompt_chunked ? main_cs : nullptr);
                                if (r.live_prompt.empty()) r.live_prompt = r.prompt;
                            } else if (r.prompt_pos >= r.next_bound_at) {
                                capture_row_snap(r);
                                capture_row_ckpt(r, r.prompt_pos, r.prompt_chunked ? main_cs : nullptr);
                                r.next_bound_at = r.prompt_pos + (r.prompt_pos >= 4096 ? 2048 : 1024);
                            }
                            prompt_slice_done(r);
                            if (r.prompt_read) destroy_row_prefill(r.row);   // (the module's job is done)
                        }
                    }
                    // (while a row is still slicing its prompt, give decoding rows several steps per
                    // slice: one step per ~2048-token slice starved them to single-digit tok/s for the
                    // whole read; a short burst smooths it without changing the total work)
                    bool any_slicing = false;
                    for (const auto& r : reqs) any_slicing = any_slicing || (r.active && !r.prompt_read);
                    const int decode_burst = any_slicing ? 4 : 1;
                    for (int burst = 0; burst < decode_burst; ++burst) {
                    if (rows_conc) {
                        std::vector<std::thread> th;
                        std::vector<char> okv(reqs.size(), 0);
                        std::vector<std::string> errv(reqs.size());
                        for (size_t ri = 0; ri < reqs.size(); ++ri) {
                            RowReq& r = reqs[ri];
                            if (!r.active || !r.prompt_read) continue;   // (still slicing its prompt)
                            th.emplace_back([&, ri]() {
                                const int row = reqs[ri].row;
                                row_drives[(size_t) row].d.plan = rows.verifier(row).plan_sink();
                                okv[ri] = row_step(reqs[ri], row_drives[(size_t) row], errv[ri]) ? 1 : 0;
                            });
                        }
                        for (auto& t : th) t.join();
                        for (size_t ri = 0; ri < reqs.size(); ++ri) {
                            RowReq& r = reqs[ri];
                            if (!r.active || !r.prompt_read) continue;
                            if (!okv[ri]) {
                                std::printf("ERR %d %s\n", r.rid, errv[ri].c_str());
                                r.finish = "stop";
                                finish_row(r);
                            }
                        }
                    } else {
                        for (auto& r : reqs) {
                            if (!r.active || !r.prompt_read) continue;
                            drive.d.plan = rows.verifier(r.row).plan_sink();   // the pool publishes to THIS row's plan
                            if (!row_step(r, drive, err)) {
                                std::printf("ERR %d %s\n", r.rid, err.c_str());
                                r.finish = "stop";
                                finish_row(r);
                            }
                        }
                    }
                    bool any_ready = false;
                    for (const auto& r : reqs) any_ready = any_ready || (r.active && r.prompt_read);
                    if (!any_ready) break;
                    }   // decode burst
                    if (rows_adapt) {
                        apply_rows_pending(false);
                        if (rows_pending.empty() && o.adapt_every > 0 && (rows_round + 1) % o.adapt_every == 0)
                            adapt_rows();
                    }
                    if (rows_lazy && rows_idle_timeout_s > 0 && rows.size() > 1 && pending_gens.empty()) {
                        // (idle release: the tail row has sat unused past the timeout - free it, remap its
                        // voucher and refill the experts it evicted, so the cache returns to boot size)
                        const int tail = (int) rows.size() - 1;
                        bool tail_busy = false;
                        for (auto& r : reqs) tail_busy = tail_busy || (r.active && r.row == tail);
                        const auto since = row_idle_since[(size_t) tail];
                        if (!tail_busy && since.time_since_epoch().count() &&
                            std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - since).count() >= rows_idle_timeout_s) {
                            destroy_row_prefill(tail);
                            row_live[(size_t) tail].ids.clear();
                            row_live[(size_t) tail].valid = false;
                            row_ckpts[(size_t) tail].clear();
                            promote_fail_at = {};
                            promote_fail_rows = -1;   // (a release freed pinned RAM: promotions may retry)
                            if (row_df2.size() > (size_t) tail) row_df2.resize((size_t) tail);
                            while ((int) row_ple_host.size() > tail) row_ple_host.pop_back();
                            while ((int) row_ple_dev.size() > 2 * tail) {
                                cudaFree(row_ple_dev.back());
                                row_ple_dev.pop_back();
                            }
                            rows.shrink_to(tail);
                            free_rows.erase(std::remove(free_rows.begin(), free_rows.end(), tail), free_rows.end());
                            row_idle_since[(size_t) tail] = {};
                            uint64_t lent_b = 0;
                            if (!rows_lent_bytes.empty()) { lent_b = rows_lent_bytes.back(); rows_lent_bytes.pop_back(); }
                            std::string rerr;
                            uint64_t rgiven = 0;
                            const bool remapped = lent_b == 0 || xcache.reclaim_bytes(lent_b, rgiven, rerr);
                            if (!remapped) {
                                rows_lent_bytes.push_back(lent_b);   // (retry next round)
                                std::fprintf(stderr, "mntq serve rows: idle row %d released, cache reclaim failed (%s) - retrying\n",
                                             tail, rerr.c_str());
                            } else {
                                rows_refill_lent();
                                std::fprintf(stderr, "mntq serve rows: released idle row %d (reclaimed %llu MiB of "
                                                     "cache tail, %zu lent experts still out)\n", tail,
                                             (unsigned long long) (rgiven >> 20), rows_lent.size());
                            }
                        }
                    }
                    if (rows_lazy && rows.size() == 1 && rows_restore_bytes > 0 && pending_gens.empty() &&
                        rows_idle_timeout_s > 0) {
                        // (failed promotions lent bytes no row ever claimed: once the boot row has sat
                        // idle past the timeout too, remap them and refill - retries would thrash otherwise)
                        bool any_active = false;
                        for (auto& r : reqs) any_active = any_active || r.active;
                        const auto since = row_idle_since[0];
                        if (!any_active && since.time_since_epoch().count() &&
                            std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - since).count() >= rows_idle_timeout_s) {
                            std::string rerr;
                            uint64_t rgiven = 0;
                            if (xcache.reclaim_bytes(rows_restore_bytes, rgiven, rerr)) {
                                rows_restore_bytes -= rgiven;
                                rows_refill_lent();
                                std::fprintf(stderr, "mntq serve rows: reclaimed %llu MiB lent by failed promotions "
                                                     "(%zu lent experts still out)\n",
                                             (unsigned long long) (rgiven >> 20), rows_lent.size());
                            }
                        }
                    }
                    ++rows_round;
                    std::fflush(stdout);
                    bool any = false;
                    for (auto& r : reqs) any = any || r.active;
                    if (quitting && !any) break;
                    if (!any) {
                        std::unique_lock<std::mutex> lk(in_mu);
                        if (in_lines.empty() && !in_eof) in_cv.wait_for(lk, std::chrono::milliseconds(50));
                        if (in_lines.empty() && in_eof) break;
                    }
                }
                std::fflush(stdout);
                apply_rows_pending(true);
                if (rows_adapt_stream) cudaStreamDestroy(rows_adapt_stream);
                if (rows_adapt_ev) cudaEventDestroy(rows_adapt_ev);
                for (void* p : row_ple_dev) cudaFree(p);
                return 0;
            }
            std::string line;
            while (next_line(line)) {
                if (line == "QUIT" || line == "quit") break;
                stop_req.store(false);   // a STOP that arrived between requests is stale
                if (line == "RESET") {   // a new conversation: the model stays, the sequence does not
                    if (ctx_reset()) std::printf("RESET ok\n");
                    else turn_failed("the context reset failed");
                    std::fflush(stdout);
                    continue;
                }
                const bool geni = line.rfind("GENI ", 0) == 0;
                if (!geni && line.rfind("GEN ", 0) != 0) {
                    turn_failed("expected `GEN <max_new> [keys] <id,id,...>`, "
                                "`GENI <max_new> [keys] <embeddings> <id,id,...>`, RESET or QUIT");
                    continue;
                }
                BusyScope busy;
                // `GEN <max_new> [key=value ...] <id,id,...>`, the line serve/server.py writes.  The sampling keys
                // land between max_new and the ids; a key this engine does not implement (penalties, the thinking
                // budget, the tuning keys) is skipped, and a `--repl` client that sends none keeps the CLI's own.
                // `GENI` is the same line with the prompt's pictures' embeddings file between the keys and the ids.
                char* endp = nullptr;
                const long long cap = std::strtoll(line.c_str() + (geni ? 5 : 4), &endp, 10);
                float req_temperature = 0.0f, req_top_p = 1.0f, req_min_p = 0.0f;
                int req_top_k = 20;
                unsigned long long req_seed = 0;
                int req_open = 0;   // `open=<n>`: tokens the template's generation prompt wrote at the prompt's end
                int64_t req_think_budget = 0;   // `think_budget=<n> think_end=<id>`: the frontend's thinking cap
                int32_t req_think_end = -1;
                bool have_keys = false;
                req_keep.clear();
                req_minreuse = 0;
                for (;;) {
                    while (endp != nullptr && *endp == ' ') ++endp;
                    char* const tok0 = endp;
                    while (endp != nullptr && *endp != '\0' && *endp != ' ') ++endp;
                    if (tok0 == nullptr || *tok0 == '\0' || endp == tok0) break;
                    const std::string ktok(tok0, (size_t) (endp - tok0));
                    const size_t eq = ktok.find('=');
                    if (eq == std::string::npos) {   // no `=`: the token list starts here, `endp` goes back to it
                        endp = tok0;
                        break;
                    }
                    const std::string key = ktok.substr(0, eq);
                    const char* val = ktok.c_str() + eq + 1;
                    have_keys = true;
                    if (key == "temperature") req_temperature = std::strtof(val, nullptr);
                    else if (key == "top_p") req_top_p = std::strtof(val, nullptr);
                    else if (key == "min_p") req_min_p = std::strtof(val, nullptr);
                    else if (key == "top_k") req_top_k = std::atoi(val);
                    else if (key == "seed") req_seed = std::strtoull(val, nullptr, 10);
                    else if (key == "open") req_open = std::atoi(val);
                    else if (key == "keep") {
                        for (const char* at = val; *at;) {
                            char* next = nullptr;
                            req_keep.push_back(std::strtoull(at, &next, 10));
                            if (next == nullptr || *next != ',') break;
                            at = next + 1;
                        }
                    }
                    else if (key == "minreuse") req_minreuse = std::atoll(val);
                    else if (key == "think_budget") req_think_budget = std::max<int64_t>(0, std::atoll(val));
                    else if (key == "think_end") req_think_end = (int32_t) std::atoll(val);
                    // a key this engine does not implement (penalties, the tuning keys) is
                    // skipped, exactly as the artifact's serve does
                }
                std::string emb_path;
                if (geni && endp != nullptr) {
                    // the first token without an `=`: the embeddings file.  The ids follow it.
                    while (*endp == ' ') ++endp;
                    char* gap = std::strchr(endp, ' ');
                    if (gap != nullptr) { emb_path.assign(endp, (size_t) (gap - endp)); endp = gap; }
                }
                std::vector<int64_t> ids;
                std::string perr;
                if (cap < 1 || endp == nullptr || (geni && emb_path.empty()) || !parse_i64_list(endp, ids, perr)) {
                    turn_failed("bad token list: " + (perr.empty() ? std::string("max_new") : perr));
                    continue;
                }
                // ---- the request's pictures: read `GENI`'s embeddings file (mntq-vision records), build the per-cell
                // M-rope table and the row per position the chunked prompt path embeds in place of the token (see the
                // other serve loop).  A text request - or one after an image - restores the identity table.
                req_imgs.clear();
                geni_req = geni;
                row_ptr.clear();
                if (geni && !o.vision) {
                    turn_failed("this engine was started without --vision");
                    continue;
                }
                if (geni || !mrope_identity) {
                    std::string ve;
                    row_ptr.assign(ids.size(), nullptr);
                    const int64_t cells = (int64_t) mrope_host.size() / 3;
                    auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
                        mrope_host[(size_t) c * 3] = (int32_t) t;
                        mrope_host[(size_t) c * 3 + 1] = (int32_t) h;
                        mrope_host[(size_t) c * 3 + 2] = (int32_t) w;
                    };
                    if (!geni) {
                        for (int64_t c = 0; c < cells; ++c) put(c, c, c, c);
                    } else {
                        struct Img { int64_t n, nx, ny; size_t off; };
                        std::vector<Img> imgs;
                        img_rows.clear();
                        std::FILE* f = std::fopen(emb_path.c_str(), "rb");
                        if (!f) ve = "cannot open " + emb_path;
                        while (f && ve.empty()) {
                            int32_t hdr[5];
                            const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
                            if (got == 0) break;
                            if (got != 5 || hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[2] < 1 || hdr[3] < 1 ||
                                (int64_t) hdr[2] * hdr[3] != hdr[1] || hdr[4] != (int32_t) g.n_embd) {
                                ve = "bad embeddings file (expected mntq-vision records of width " +
                                     std::to_string((long long) g.n_embd) + ")";
                                break;
                            }
                            const size_t off = img_rows.size(), cnt = (size_t) hdr[1] * (size_t) hdr[4];
                            img_rows.resize(off + cnt);
                            if (std::fread(img_rows.data() + off, sizeof(float), cnt, f) != cnt) {
                                ve = "short embeddings file";
                                break;
                            }
                            imgs.push_back({hdr[1], hdr[2], hdr[3], off});
                        }
                        if (f) std::fclose(f);
                        const int64_t n = (int64_t) ids.size();
                        int64_t pc = 0, i = 0;
                        size_t k = 0;
                        while (ve.empty() && i < n) {
                            if (ids[(size_t) i] != kImagePad) { put(i, pc, pc, pc); ++pc; ++i; continue; }
                            if (k >= imgs.size()) { ve = "the prompt has more images than the embeddings file"; break; }
                            const Img& im = imgs[k++];
                            {   // what the conversation cache compares: a picture is its grid and its embeddings
                                const int64_t grid[3] = {im.n, im.nx, im.ny};
                                uint64_t h = fnv1a(grid, sizeof grid);
                                h = fnv1a(img_rows.data() + im.off, (size_t) im.n * (size_t) g.n_embd * sizeof(float), h);
                                req_imgs.push_back({i, h});
                            }
                            for (int64_t j = 0; j < im.n && ve.empty(); ++j)
                                if (i + j >= n || ids[(size_t) (i + j)] != kImagePad)
                                    ve = "image " + std::to_string(k) + " has " + std::to_string((long long) im.n) +
                                         " rows but fewer <|image_pad|> tokens";
                            for (int64_t j = 0; j < im.n && ve.empty(); ++j) {
                                const int64_t y = j / im.nx, x = j % im.nx;
                                put(i + j, pc, pc + y, pc + x);
                                row_ptr[(size_t) (i + j)] = img_rows.data() + im.off + (size_t) j * (size_t) g.n_embd;
                            }
                            i += im.n;
                            pc += std::max(im.nx, im.ny);
                        }
                        if (ve.empty() && k != imgs.size()) ve = "the embeddings file has more images than the prompt";
                        if (ve.empty() && n > 0 && ids[(size_t) (n - 1)] == kImagePad)
                            ve = "the prompt cannot end in an image";
                        for (int64_t c = n; ve.empty() && c < cells; ++c)
                            put(c, pc + (c - n), pc + (c - n), pc + (c - n));
                    }
                    auto upload_mrope = [&]() -> bool {
                        if (d_mrope == nullptr) return false;
                        bool ok = cudaMemcpy(d_mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t),
                                             cudaMemcpyHostToDevice) == cudaSuccess;
                        for (auto& st : stages) {
                            const strata::core::OnDevice on(st->dev);
                            cudaDeviceSynchronize();
                            ok = ok && cudaMemcpy(st->mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t),
                                                  cudaMemcpyHostToDevice) == cudaSuccess;
                        }
                        return ok;
                    };
                    if (ve.empty()) {
                        cudaDeviceSynchronize();
                        if (!upload_mrope()) ve = "the image position upload failed";
                    }
                    if (!ve.empty()) {
                        // leave the table as the identity so the next request is untouched
                        for (int64_t c = 0; c < cells; ++c) put(c, c, c, c);
                        upload_mrope();
                        mrope_identity = true;
                        geni_req = false;
                        req_imgs.clear();
                        turn_failed(ve);
                        continue;
                    }
                    mrope_identity = !geni;
                }
                const bool req_greedy = have_keys && req_temperature <= 0.0f;
                if (have_keys) {   // this request's own sampler; the verifier applies it OUTSIDE the captured graph
                    strata::kernels::SamplerParams rsp;
                    rsp.greedy = req_temperature <= 0.0f;
                    rsp.temperature = req_temperature;
                    rsp.top_p = req_top_p;
                    rsp.top_k = req_top_k;
                    rsp.min_p = std::clamp(req_min_p, 0.0f, 1.0f);
                    rsp.seed = req_seed != 0
                                  ? req_seed
                                  : (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count();
                    ver.set_sampling(rsp);
                }
                // The tokens this turn ADDS to the resident state.  A `--repl` client sends only what the turn adds
                // (after the pending token); `--serve` sends the WHOLE conversation every request, so what the
                // state already holds is matched off `hist` and only the tail is read - the saving the artifact
                // gets from its conversation cache.
                std::vector<int64_t> turn;
                int64_t reused = 0;
                bool whole_prompt = fresh;
                bool salvage_done = false;   // a KV-shift salvage ran for this request (native_serve block below)
                int64_t salvage_len = 0, salvage_new = -1, salvage_R = 0;
                Clock::time_point salvage_t0 = Clock::now();
                if (native_serve) {
                    // The resident state holds `hist` (positions 0..p-1) and the pending `x` at p.  A request is
                    // a continuation when its tokens extend exactly that prefix with `x` at the split - then only
                    // the new tail is read.  Otherwise search the checkpoint chain for the LONGEST snapshot whose
                    // tokens are a prefix of this request and rewind there: a divergence in an older tool turn
                    // then costs only the tokens after that turn, not the whole conversation.
                    size_t L = 0;
                    while (L < hist.size() && L < ids.size() && hist[L] == ids[L]) ++L;
                    // the live state also continues only if the PICTURES below the split are the same ones: two
                    // prompts with the same <|image_pad|> run are the same tokens but not the same pictures
                    const bool cont = (L == hist.size() && L < ids.size() && ids[L] == (int64_t) x &&
                                       imgs_below(req_imgs, (int64_t) hist.size()) == live_imgs);
                    if (!cont && L > 0 && L < hist.size())   // the resent prompt changed early: only a checkpoint at or before L can be reused (the usual cause of a full re-read every turn)
                        std::fprintf(stderr, "mntq repl:   -> prompt diverges from the resident history at token %zu (a checkpoint at or before it is all that can be reused)\n", L);
                    int64_t best = -1;
                    size_t best_i = 0;
                    bool from_live = false;
                    if (cont) { best = (int64_t) L; from_live = true; }
                    for (size_t i = 0; i < checks.size(); ++i) {
                        const int64_t cl = (int64_t) checks[i].ids.size();
                        if (cl <= best || cl >= (int64_t) ids.size()) continue;
                        bool match = checks[i].imgs == imgs_below(req_imgs, cl);
                        for (int64_t j = 0; match && j < cl; ++j)
                            if (checks[i].ids[(size_t) j] != ids[(size_t) j]) { match = false; break; }
                        if (match) { best = cl; best_i = i; from_live = false; }
                    }
                    size_t best_snap_i = 0;
                    bool from_snap = false;
                    for (size_t i = 0; i < snaps.size(); ++i) {
                        const int64_t s_len = (int64_t) snaps[i].ids.size();
                        if (s_len <= best || s_len >= (int64_t) ids.size()) continue;
                        bool match = snaps[i].base.imgs == imgs_below(req_imgs, s_len);
                        for (int64_t j = 0; match && j < s_len; ++j)
                            if (snaps[i].ids[(size_t) j] != ids[(size_t) j]) { match = false; break; }
                        if (match) { best = s_len; best_snap_i = i; from_snap = true; }
                    }
                    if (from_snap) from_live = false;
                    if (!cont) {
                        // Diagnostic: where does this prompt first leave the resident history and the best
                        // checkpoint's path?  (A restore at the root checkpoint every turn means the renders
                        // differ inside the first checkpoint span; the token ids name what sits there.)
                        int64_t mlen = 0;
                        size_t m_at = 0;
                        for (size_t i = 0; i < checks.size(); ++i) {
                            const int64_t cl = (int64_t) checks[i].ids.size();
                            int64_t j = 0;
                            while (j < cl && j < (int64_t) ids.size() && checks[i].ids[(size_t) j] == ids[(size_t) j]) ++j;
                            if (j > mlen) { mlen = j; m_at = (size_t) cl; }
                        }
                        std::fprintf(stderr, "mntq repl:   -> diverge diag: hist common %zu (hist tok %lld, prompt tok %lld), "
                                             "longest checkpoint prefix %lld (of %zu), best full checkpoint %lld, chain %zu\n",
                                     L, L < hist.size() ? (long long) hist[L] : -1LL,
                                     L < ids.size() ? (long long) ids[L] : -1LL, (long long) mlen, m_at,
                                     (long long) best, checks.size());
                    }
                    if (!from_live && best >= 0 && best < req_minreuse) best = -1;   // minreuse
                    whole_prompt = (best < 0);
                    // Cache-hit telemetry + KV-shift candidate analysis: when the prompt diverged early, a
                    // matching block later in the resident sequence could be salvaged by RoPE-shifting its
                    // KV instead of re-reading it - on a pure-RoPE fp16-KV model (the gate above).  The
                    // finder below locates the longest such block; the executor branch after it shifts it
                    // when eligible, hybrid/recurrent models log KV_SHIFT_BLOCKED and keep the restore.
                    if (whole_prompt)
                        std::fprintf(stderr, "mntq repl:   -> kv-cache: FULL_PREFILL reused=0 tokens=%lld\n",
                                     (long long) ids.size());
                    else
                        std::fprintf(stderr, "mntq repl:   -> kv-cache: EXACT_CHECKPOINT reused=%lld tail=%lld\n",
                                     (long long) best, (long long) ids.size() - best);
                    int64_t cand_len = 0, cand_old = -1, cand_new = -1;
                    if (!cont && L + 8 < ids.size() && hist.size() > L + 8) {
                        // Longest block common to the resident suffix and the prompt suffix past the
                        // divergence, seeded by 8-token hashes (the extension verifies token by token, so a
                        // hash collision costs time, never correctness).  Bucket positions are capped so a
                        // highly repetitive prompt stays near-linear.
                        const int64_t W = 8;
                        auto whash = [&](const std::vector<int64_t>& v, int64_t at) -> uint64_t {
                            uint64_t h = 1469598103934665603ull;
                            for (int64_t k = 0; k < W; ++k) {
                                const uint64_t t = (uint64_t) v[(size_t) (at + k)];
                                for (int b = 0; b < 8; ++b) { h ^= (t >> (8 * b)) & 0xff; h *= 1099511628211ull; }
                            }
                            return h;
                        };
                        std::unordered_map<uint64_t, std::vector<int64_t>> hpos;
                        hpos.reserve(hist.size() - L);
                        for (int64_t hp = (int64_t) L + 1; hp + W <= (int64_t) hist.size(); ++hp) {
                            auto& bucket = hpos[whash(hist, hp)];
                            if (bucket.size() < 16) bucket.push_back(hp);
                        }
                        for (int64_t np = (int64_t) L + 1; np + W <= (int64_t) ids.size(); ++np) {
                            auto it = hpos.find(whash(ids, np));
                            if (it == hpos.end()) continue;
                            for (int64_t hp : it->second) {
                                int64_t f = 0;
                                while (np + f < (int64_t) ids.size() && hp + f < (int64_t) hist.size() &&
                                       ids[(size_t) (np + f)] == hist[(size_t) (hp + f)])
                                    ++f;
                                if (f < W) continue;
                                int64_t b = 0;
                                while (hp - b - 1 >= (int64_t) L + 1 && np - b - 1 >= (int64_t) L + 1 &&
                                       hist[(size_t) (hp - b - 1)] == ids[(size_t) (np - b - 1)])
                                    ++b;
                                if (f + b > cand_len) {
                                    cand_len = f + b;
                                    cand_old = hp - b;
                                    cand_new = np - b;
                                }
                            }
                        }
                        if (cand_len >= o.kv_shift_min_block) {
                            if (kv_shift_ok)
                                std::fprintf(stderr, "mntq repl:   -> kv-cache: KV_SHIFT_CANDIDATE salvaged=%lld tokens "
                                                     "old=%lld new=%lld delta=%lld (eligible)\n",
                                             (long long) cand_len, (long long) cand_old, (long long) cand_new,
                                             (long long) cand_new - cand_old);
                            else
                                std::fprintf(stderr, "mntq repl:   -> kv-cache: KV_SHIFT_BLOCKED salvaged=%lld tokens "
                                                     "old=%lld new=%lld delta=%lld (%s)\n",
                                             (long long) cand_len, (long long) cand_old, (long long) cand_new,
                                             (long long) cand_new - cand_old, kv_shift_why.c_str());
                        }
                    }
                    // KV-shift executor (pure-RoPE fp16-KV models only - the gate above): stage the salvaged
                    // block out of the pools, restore the checkpoint at or before it, write the block back at
                    // its new position de-rotated by delta, read the segment before it, then skip over it
                    // (hist/p/x advance past the salvaged cells; the generic read below takes the tail).
                    // R = best is the exact checkpoint the normal path would restore; R = 0 stages the block
                    // to host RAM first because ctx_reset's session_zero memsets the pools.  A failure before
                    // the first pool write falls through to the normal restore untouched; after it, the turn
                    // fails rather than decode on a half-moved block.
                    if (kv_shift_ok && !cont && !from_live && !from_snap && !geni_req && req_imgs.empty() &&
                        live_imgs.empty() && stages.empty() && !qm_prompt && !use_dflash && !use_df2pak &&
                        cand_len >= std::max<int64_t>(o.kv_shift_min_block, 1) && cand_old >= 0 &&
                        (best < 0 || best <= cand_new)) {
                        const int64_t R = best >= 0 ? best : 0;
                        auto kv_shift_move = [&]() -> int {
                            const strata::kernels::QsaShapes sh = strata::core::qsa_shapes(g);
                            const int64_t ps = sh.page_size, nkv = g.n_head_kv, hd = g.head_dim, nrot = sh.n_rot;
                            const int64_t nl = g.n_qsa_layers();
                            if (ps <= 0 || nkv <= 0 || hd <= 0 || nrot <= 0 || nrot > hd || nrot % 2 != 0)
                                return 1;
                            const int64_t half = nrot / 2;
                            const double delta = (double) (cand_new - cand_old);
                            std::vector<float> hc((size_t) half), hs((size_t) half);
                            for (int64_t i = 0; i < half; ++i) {
                                const double ang = delta * std::pow(strata::kernels::qsa_freq_base(),
                                                                     -2.0 * (double) i / (double) nrot);
                                hc[(size_t) i] = (float) std::cos(ang);
                                hs[(size_t) i] = (float) std::sin(ang);
                            }
                            float *dcos = nullptr, *dsin = nullptr;
                            uint16_t *sk = nullptr, *sv = nullptr;
                            const size_t layer_bytes = (size_t) cand_len * (size_t) nkv * (size_t) hd * 2;
                            auto cleanup = [&] {
                                if (dcos) cudaFree(dcos);
                                if (dsin) cudaFree(dsin);
                                if (sk) cudaFree(sk);
                                if (sv) cudaFree(sv);
                            };
                            if (cudaMalloc(&dcos, (size_t) half * sizeof(float)) != cudaSuccess ||
                                cudaMalloc(&dsin, (size_t) half * sizeof(float)) != cudaSuccess ||
                                cudaMalloc(&sk, layer_bytes) != cudaSuccess ||
                                cudaMalloc(&sv, layer_bytes) != cudaSuccess ||
                                cudaMemcpy(dcos, hc.data(), (size_t) half * sizeof(float),
                                           cudaMemcpyHostToDevice) != cudaSuccess ||
                                cudaMemcpy(dsin, hs.data(), (size_t) half * sizeof(float),
                                           cudaMemcpyHostToDevice) != cudaSuccess) {
                                cudaGetLastError();
                                cleanup();
                                return 1;
                            }
                            auto stage_layer = [&](int64_t li) -> bool {
                                const auto& st = ss.qsa_states[li];
                                return st.k_pool != nullptr && st.v_pool != nullptr &&
                                       strata::kernels::kv_shift_stage_layer(
                                           st.k_pool, st.v_pool, st.page_table, ps, nkv, hd, cand_old, cand_len,
                                           sk, sv, main_cs);
                            };
                            auto write_layer = [&](int64_t li) -> bool {
                                auto& st = ss.qsa_states[li];
                                return strata::kernels::kv_shift_write_layer(sk, sv, st.k_pool, st.v_pool,
                                                                              st.page_table, ps, nkv, hd, nrot,
                                                                              cand_new, cand_len, dcos, dsin,
                                                                              main_cs);
                            };
                            if (R == 0) {
                                // per layer the host slot holds K then V (2 * layer_bytes); ctx_reset between
                                // staging and writing memsets the pools, hence the host round-trip.
                                const size_t slot = 2 * layer_bytes;
                                const size_t total = slot * (size_t) nl;
                                if (total > (2ull << 30)) { cleanup(); return 1; }
                                std::vector<uint8_t> hostbuf(total);
                                for (int64_t li = 0; li < nl; ++li) {
                                    if (!stage_layer(li) || cudaStreamSynchronize(main_stream) != cudaSuccess ||
                                        cudaMemcpy(hostbuf.data() + (size_t) li * slot, sk, layer_bytes,
                                                   cudaMemcpyDeviceToHost) != cudaSuccess ||
                                        cudaMemcpy(hostbuf.data() + (size_t) li * slot + layer_bytes, sv,
                                                   layer_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                                        cudaGetLastError();
                                        cleanup();
                                        return 1;   // nothing written to the pools yet
                                    }
                                }
                                if (!ctx_reset()) { cleanup(); return 2; }
                                for (int64_t li = 0; li < nl; ++li) {
                                    if (cudaMemcpy(sk, hostbuf.data() + (size_t) li * slot, layer_bytes,
                                                   cudaMemcpyHostToDevice) != cudaSuccess ||
                                        cudaMemcpy(sv, hostbuf.data() + (size_t) li * slot + layer_bytes,
                                                   layer_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                                        !write_layer(li)) {
                                        cudaGetLastError();
                                        cleanup();
                                        return 2;
                                    }
                                }
                            } else {
                                bool mutated = false;
                                for (int64_t li = 0; li < nl; ++li) {
                                    if (!stage_layer(li)) { cleanup(); return mutated ? 2 : 1; }
                                    if (!write_layer(li)) { cleanup(); return 2; }
                                    mutated = true;
                                }
                            }
                            cleanup();
                            return 0;
                        };
                        const int mv = kv_shift_move();
                        if (mv == 2) {
                            turn_failed("the kv-shift salvage failed part-way (see the log)");
                            continue;
                        }
                        if (mv == 0) {
                            if (R > 0) {
                                if (cudaDeviceSynchronize() != cudaSuccess ||
                                    !checkpoint_restore(checks[best_i], ss, g)) {
                                    turn_failed("the context restore failed");
                                    continue;
                                }
                                if (use_mtp) mtp.reset();
                                if (o.suffix_draft > 0) sfx.reset();
                                ver.reset();
                                checks[best_i].used = ++check_clock;
                                checks[best_i].hits++;
                                std::fprintf(stderr, "mntq repl:   -> CHECKPOINT_RESTORE slot=%zu matched=%lld/%lld "
                                                     "prefill_delta=%lld state=KV+GDN\n",
                                             best_i, (long long) best, (long long) ids.size(),
                                             (long long) ids.size() - best);
                                checks.erase(std::remove_if(checks.begin(), checks.end(),
                                                            [&](const ConvCheckpoint& q) {
                                                                if ((int64_t) q.ids.size() > best) return true;
                                                                for (size_t j = 0; j < q.ids.size(); ++j)
                                                                    if (q.ids[j] != ids[j]) return true;
                                                                return false;
                                                            }),
                                               checks.end());
                            }
                            hist.assign(ids.begin(), ids.begin() + (ptrdiff_t) R);
                            p = R;
                            x = 0;
                            read_fresh = (p == 0);
                            chunk_ok = !use_dflash && !(use_df2pak && qm_prompt);
                            salvage_t0 = Clock::now();
                            pp_total = (int64_t) ids.size();
                            pp_from = R;
                            pp_t0 = salvage_t0;
                            std::vector<int64_t> segA(ids.begin() + (ptrdiff_t) R,
                                                      ids.begin() + (ptrdiff_t) (cand_new + 1));
                            std::string se;
                            if (!read_turn(segA, se)) {
                                turn_failed(se);
                                continue;
                            }
                            const int64_t E = cand_new + cand_len;
                            for (int64_t q = cand_new; q < E; ++q) hist.push_back(ids[(size_t) q]);
                            if (E < (int64_t) ids.size()) {
                                p = E;
                                x = (int32_t) ids[(size_t) E];
                                turn.assign(ids.begin() + (ptrdiff_t) E, ids.end());
                            } else {
                                hist.pop_back();
                                p = E - 1;
                                x = (int32_t) ids.back();
                                turn.assign(ids.begin() + (ptrdiff_t) p, ids.end());
                            }
                            reused = E;
                            pp_from = reused;
                            salvage_done = true;
                            salvage_len = cand_len;
                            salvage_new = cand_new;
                            salvage_R = R;
                            std::fprintf(stderr, "mntq repl:   -> kv-cache: KV_SHIFT_SALVAGED salvaged=%lld tokens "
                                                 "old=%lld new=%lld delta=%lld restored=%lld\n",
                                         (long long) cand_len, (long long) cand_old, (long long) cand_new,
                                         (long long) (cand_new - cand_old), (long long) R);
                        }
                    }
                    if (salvage_done) {
                        // the tail read below takes `turn` (the segments after the salvaged block)
                    } else if (best >= 0) {
                        if (from_snap) {
                            ConvSnapshot& s = snaps[best_snap_i];
                            const int64_t L = (int64_t) s.ids.size();
                            const int64_t pages = (L + qsnap.page_size - 1) / qsnap.page_size;
                            std::fprintf(stderr, "mntq repl:   -> snapshot restore begin pp=%lld\n", (long long) L);
                            bool ok = cudaDeviceSynchronize() == cudaSuccess && checkpoint_restore(s.base, ss, g);
                            std::fprintf(stderr, "mntq repl:   -> snapshot restore checkpoint ok=%d\n", (int) ok);
                            size_t at = 0;
                            for (int64_t i = 0; ok && i < g.n_qsa_layers(); ++i)
                                for (const auto& [pool, w] : snap_kv_arrays(ss.qsa_states[i])) {
                                    const size_t bytes = (size_t) (pages * qsnap.n_head_kv * qsnap.page_size * w);
                                    ok = cudaMemcpy(pool, s.kv.data() + at, bytes, cudaMemcpyHostToDevice) ==
                                         cudaSuccess;
                                    at += bytes;
                                }
                            std::fprintf(stderr, "mntq repl:   -> snapshot restore kv ok=%d\n", (int) ok);
                            at = 0;
                            for (int64_t i = 0; ok && i < g.n_qsa_layers(); ++i) {
                                const size_t bytes = (size_t) ((L / qsnap.idx_block) * qsnap.idx_dim * 4);
                                if (bytes)
                                    ok = cudaMemcpy(ss.qsa_states[i].idx_pooled, s.pooled.data() + at, bytes,
                                                    cudaMemcpyHostToDevice) == cudaSuccess;
                                at += bytes;
                            }
                            std::fprintf(stderr, "mntq repl:   -> snapshot restore pooled ok=%d\n", (int) ok);
                            if (!ok) {
                                turn_failed("the conversation snapshot restore failed");
                                continue;
                            }
                            ss.ple_prev[0] = s.ple_prev[0];
                            ss.ple_prev[1] = s.ple_prev[1];
                            ss.ple_token = s.ple_token;
                            if (use_mtp) mtp.reset();
                            if (o.suffix_draft > 0) sfx.reset();
                            ver.reset();
                            std::fprintf(stderr, "mntq repl:   -> snapshot restore resets done\n");
                            hist.assign(s.ids.begin(), s.ids.end());
                            p = (int64_t) hist.size();
                            x = 0;   // read_turn sets it from the turn's own first token
                            reused = p;
                            turn.assign(ids.begin() + (ptrdiff_t) p, ids.end());
                            s.used = ++snap_clock;
                            s.hits++;
                            std::fprintf(stderr, "mntq repl:   -> CHECKPOINT_RESTORE slot=%zu matched=%lld/%lld "
                                                 "prefill_delta=%lld state=KV+GDN\n",
                                         best_snap_i, (long long) L, (long long) ids.size(),
                                         (long long) turn.size());
                            // Checkpoint chain retained (see ctx_reset): prefix-verified restores stay
                            // safe after a snapshot restore overwrote the pool with the same prefix's KV.
                            std::fprintf(stderr, "mntq repl:   -> conversation snapshot restore at pp=%lld, "
                                                 "tail %lld tokens\n", (long long) p, (long long) turn.size());
                        } else if (from_live) {
                            reused = best;
                            turn.reserve(ids.size() - L);
                            turn.push_back((int64_t) x);   // the pending token is read back first
                            turn.insert(turn.end(), ids.begin() + (ptrdiff_t) (L + 1), ids.end());
                            std::fprintf(stderr, "mntq repl:   -> delta reuse %lld\n", (long long) L);
                        } else {
                            if (cudaDeviceSynchronize() != cudaSuccess ||
                                !checkpoint_restore(checks[best_i], ss, g)) {
                                turn_failed("the context restore failed");
                                continue;
                            }
                            if (use_mtp) mtp.kv_restore(best);
                            checks[best_i].used = ++check_clock;
                            checks[best_i].hits++;
                            std::fprintf(stderr, "mntq repl:   -> CHECKPOINT_RESTORE slot=%zu matched=%lld/%lld "
                                                 "prefill_delta=%lld state=KV+GDN\n",
                                         best_i, (long long) best, (long long) ids.size(),
                                         (long long) ids.size() - best);
                            // the checkpoint's own ids, not a resize of the resident history: after a
                            // cross-branch restore the resident vector disagrees with this prompt past the
                            // divergence point, and every checkpoint saved from it afterwards would record
                            // those wrong tokens and never match a real prompt again (the snapshot branch
                            // above already assigns; the KV-shift branch assigns from the prompt)
                            hist.assign(checks[best_i].ids.begin(), checks[best_i].ids.end());
                            p = best;
                            x = 0;   // read_turn sets it from the turn's own last token
                            reused = best;
                            turn.assign(ids.begin() + (ptrdiff_t) best, ids.end());
                            // every snapshot past the resume point belongs to the branch we are leaving
                            checks.erase(std::remove_if(checks.begin(), checks.end(), [&](const ConvCheckpoint& q) {
                                if ((int64_t) q.ids.size() > best) return true;
                                for (size_t j = 0; j < q.ids.size(); ++j)
                                    if (q.ids[j] != ids[j]) return true;
                                return false;
                            }), checks.end());
                            std::fprintf(stderr, "mntq repl:   -> checkpoint restore at pp=%lld, tail %lld tokens\n",
                                         (long long) best, (long long) turn.size());
                        }
                    } else {
                        if (!fresh && !ctx_reset()) {
                            turn_failed("the context reset failed");
                            continue;
                        }
                        turn = ids;
                        std::fprintf(stderr, "mntq repl:   -> ctx_reset, prompt %lld tokens\n",
                                     (long long) ids.size());
                    }
                } else if (whole_prompt) {
                    turn = ids;
                } else {
                    turn.reserve(ids.size() + 1);
                    turn.push_back((int64_t) x);
                    turn.insert(turn.end(), ids.begin(), ids.end());
                }
                fresh = false;
                if (turn.empty() || p + (int64_t) turn.size() > o.max_context) {
                    turn_failed(turn.empty() ? "empty prompt" : "the prompt exceeds the context");
                    continue;
                }
                std::string e;
                const Clock::time_point read_t0 = Clock::now();
                pp_total = (int64_t) ids.size();   // the whole re-sent prompt, reused prefix included
                pp_from = reused;                  // what this request did not read again
                pp_t0 = read_t0;
                // READ THE TURN, SAVING A CHECKPOINT AT EACH TURN/SEAM BOUNDARY.  The cut points are indices in
                // `turn` (whose element 0 is the pending token): the generation seam (`open=N`), every
                // `<|im_start|>` after the first (a conversation turn), and periodic chunk ends.  read_turn takes
                // the boundary token as the NEXT segment's pending one, so consecutive segments overlap there.
                // A re-sent conversation that diverges at any of them rewinds to that point instead of reading
                // the whole prompt again - llama.cpp's prefix cache, which one seam snapshot could not give.
                std::vector<int64_t> cut_at;
                if (native_serve && o.prompt_cache > 0 && stages.empty() && turn.size() > 2) {
                    const int64_t n = (int64_t) turn.size();
                    if (req_open > 0 && n - req_open > 0 && n - req_open < n - 1)
                        cut_at.push_back(n - req_open);
                    if (o.turn_token >= 0)
                        for (int64_t i = 1; i + 1 < n; ++i)
                            if (turn[(size_t) i] == (int64_t) o.turn_token) cut_at.push_back(i);
                    if (o.prompt_cache_every > 0)
                        for (int64_t i = o.prompt_cache_every; i + 1 < n; i += o.prompt_cache_every)
                            cut_at.push_back(i);
                    std::sort(cut_at.begin(), cut_at.end());
                    cut_at.erase(std::unique(cut_at.begin(), cut_at.end()), cut_at.end());
                }
#if defined(STRATA_HAVE_DFLASH2)
                if (use_df2pak && !df2pak_dead) {
                    // The drafter's ring for this turn: rebuild the window the resume leaves un-read from
                    // the ring log when the lineage agrees (begin_request), else a cold ring (drafts are
                    // poor for the first rounds, never wrong: the verify decides). The full sequence is
                    // the resident prefix plus this turn (turn[0] sits at p).
                    std::vector<int32_t> full;
                    full.reserve(hist.size() + turn.size());
                    for (int64_t t : hist) full.push_back((int32_t) t);
                    for (int64_t t : turn) full.push_back((int32_t) t);
                    bool cold = false;
                    if (rtx30_ev_on())
                        evsel.begin_request((int64_t) full.size(), use_df2pak,
                                            !strata::core::rtx30_q4_resident_card());
                    if (!df2pak.begin_request(full.data(), (int64_t) full.size(), p, &cold)) {
                        std::fprintf(stderr, "mntq repl: --draft dflash2: begin_request failed (%s); ring reset\n",
                                     e.c_str());
                        df2pak.reset();
                    }
                }
#endif
                bool read_ok = true;
                read_fresh = (p == 0);   // (a fresh conversation builds its state from zero)
                // Every read may use the chunked path, a delta included: q4_whole_prompt keeps each read to one run
                // and the module is rebuilt for it, so a delta continues the restored state instead of a rebuilt one.
                // DFlash2 (GGUF): the batched read captures no hidden states, so every turn goes through the verify
                // windows (the window tap fills the drafter's ring). The DF2P pack primes from the chunked
                // read's taps instead (q4pf set_taps in read_turn).
                chunk_ok = !use_dflash && !(use_df2pak && qm_prompt);   // the chunked read primes the pack drafter via Prefill taps (below); qwen35moe's own chunk path has no taps
                // The chunked read runs the WHOLE prompt in one call: the module borrows the cache tail, and each
                // refill after a segment writes expert blobs over the module's own buffers - a later, shorter chunk
                // then read NaN padding rows (`N N N`).  One run means one borrow and one refill, no reuse after it,
                // and no slow verify windows for the prompt.  The checkpoint chain keeps the generation snapshot.
                static const bool q4_whole_prompt = [] {
                    const char* v = std::getenv("MNTQ_SERVE_PREFILL");
                    return v == nullptr || std::atoi(v) != 0;   // on unless MNTQ_SERVE_PREFILL=0 (see read_turn)
                }();
                if (!qm_prompt && q4_whole_prompt && chunk_ok && o.prefill_chunk > 0 &&
                    ((int64_t) turn.size() - 1 >= 256 || geni_req))
                    cut_at.clear();
                if (cut_at.empty()) {
                    if (!turn.empty() && !read_turn(turn, e)) read_ok = false;
                } else {
                    int64_t from = 0;
                    for (const int64_t b : cut_at) {
                        if (b <= from || b >= (int64_t) turn.size()) continue;
                        std::vector<int64_t> seg(turn.begin() + (ptrdiff_t) from,
                                                 turn.begin() + (ptrdiff_t) (b + 1));
                        if (!read_turn(seg, e)) { read_ok = false; break; }
                        save_check(turn[(size_t) b] == (int64_t) o.turn_token ? "turn" : "seam");
                        from = b;
                    }
                    if (read_ok && from < (int64_t) turn.size()) {
                        std::vector<int64_t> seg(turn.begin() + (ptrdiff_t) from, turn.end());
                        if (!read_turn(seg, e)) read_ok = false;
                    }
                }
                if (!read_ok) {
                    turn_failed(e);
                    continue;
                }
                if (pp_total > 0) {   // the last prompt token is the pending one; close the progress bar at N
                    const int64_t done = pp_total;
                    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
                    std::printf("PP %lld %lld %.0f %.1f %lld\n", (long long) done, (long long) pp_total, ms,
                                ms > 0.0 ? 1000.0 * (double) (done - pp_from) / ms : 0.0, (long long) pp_from);
                    strata::core::progress_at("reading the prompt (native qwen), done up to token", done);
                    std::fflush(stdout);
                }
                double prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - read_t0).count();
                if (salvage_done) {
                    // the salvaged read began before read_t0 (segment A): charge the whole salvage read, and
                    // report the prefills the shift skipped at this read's own fresh-token rate
                    prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - salvage_t0).count();
                    const int64_t fresh_read = (salvage_new - salvage_R) +
                        std::max<int64_t>(0, (int64_t) ids.size() - (salvage_new + salvage_len));
                    const double saved_ms = fresh_read > 0
                        ? prompt_ms * (double) salvage_len / (double) fresh_read : 0.0;
                    std::fprintf(stderr, "mntq repl:   -> kv-cache: KV_SHIFT_SALVAGED saved ~%.0f ms "
                                         "(%lld tokens not re-read, prompt %.0f ms)\n",
                                 saved_ms, (long long) salvage_len, prompt_ms);
                }
                // ALWAYS keep one snapshot at the generation start, not only when the chain is empty: a client
                // that re-sends the same conversation (a retry, or a turn whose answer was dropped) resumes here
                // and re-reads one token instead of falling back to the last periodic chunk - measured at 80 to
                // 1104 tokens re-read with `--prompt-cache-every` on and 1 token with it off.  `save_check`
                // de-duplicates by position, so a prompt whose end is already in the chain costs nothing.
                // MNTQ_DUMP_KV_FILE (diagnostic): the first QSA layer's page table + K/V pool pages as the
                // prompt read left them (both read paths) - separates KV-write from attend divergence.
                if (const char* kf = std::getenv("MNTQ_DUMP_KV_FILE"); kf != nullptr && native_serve && g.n_qsa_layers() > 0) {
                    cudaDeviceSynchronize();
                    const auto& st0 = ss.qsa_states[0];
                    const int64_t pg = 64, per = (int64_t) g.n_head_kv * 4 * (int64_t) g.head_dim;
                    std::vector<uint16_t> buf((size_t) pg * (size_t) per);
                    std::vector<int32_t> tab((size_t) pg);
                    if (st0.k_pool != nullptr && st0.v_pool != nullptr && st0.page_table != nullptr &&
                        cudaMemcpy(tab.data(), st0.page_table, (size_t) pg * 4, cudaMemcpyDeviceToHost) == cudaSuccess) {
                        if (std::FILE* f = std::fopen(kf, "wb")) {
                            std::fwrite(tab.data(), 4, tab.size(), f);
                            cudaMemcpy(buf.data(), st0.k_pool, buf.size() * 2, cudaMemcpyDeviceToHost);
                            std::fwrite(buf.data(), 2, buf.size(), f);
                            cudaMemcpy(buf.data(), st0.v_pool, buf.size() * 2, cudaMemcpyDeviceToHost);
                            std::fwrite(buf.data(), 2, buf.size(), f);
                            std::fclose(f);
                        }
                    }
                }
                if (native_serve && stages.empty()) {
                    save_check("generation");
                    save_snap("generation");
                }
                // The suffix drafter was seeded with the CLI's prompt and answer; a whole prompt here takes all of
                // the turn's tokens, a delta skips its first one (the pending token, already in the drafter).
                if (o.suffix_draft > 0)
                    for (size_t i = whole_prompt ? 0 : 1; i < turn.size(); ++i) sfx.append((int32_t) turn[i]);
                bool fw = true;
                // The thinking budget (as the non-native loop's force_end): tokens of thinking left; when it
                // runs out at an emitted token, the next window reads it alone and its output is replaced by
                // think_end, so the answer/tool call follows in the same decode instead of the request
                // burning its whole cap inside <think> (finish=length, no tool call, retry/compaction loop).
                int64_t think_left = req_think_budget > 0 && req_think_end >= 0 ? req_think_budget : 0;
                bool force_end = false;
                int64_t n_out = 0;
                int64_t turn_rounds = 0, turn_drafted = 0, turn_accepted = 0;   // MTP, reported alongside DONE
                const double mtp_ms0 = mtp.ms_draft;
                const char* finish = "length";
#if defined(STRATA_HAVE_DFLASH2)
                // DFlash2 pack: the just-committed window's tap rows (still in ver.tap_dev()) enter the
                // drafter's ring and the block drafts the next window from the anchor (acc accepted rows
                // of the window at pos0 committed, acc + 1 rows incl. the anchor's; anchor toks[acc] sits
                // at pos0+acc+1). A failure kills the drafter for this server (the MTP drafts from here
                // on) but never the turn. Fills drafts[]/dprob[] (up to df2pak_maxd).
                int df2pak_ndraft = 0;
                auto df2pak_round = [&](int acc, int64_t pos0, const int32_t* toks, int32_t anchor, std::string& ee) -> bool {
                    if (df2pak_dead) return true;
                    df2pak.note_rows(toks, acc + 1, pos0);
                    int32_t dd[strata::core::Dflash2Drafter::kDrafts];
                    float pp[strata::core::Dflash2Drafter::kDrafts];
                    if (!df2pak.draft(ver.tap_dev(), acc + 1, pos0, anchor, dd, pp, ee)) {
                        std::fprintf(stderr, "mntq repl: --draft dflash2 draft failed (%s); the MTP drafts from here\n",
                                     ee.c_str());
                        df2pak_dead = true;
                        df2pak.reset();
                        if (!mtp_loaded && !o.mtp.empty()) {   // (solo pack: its MTP was never loaded - bring it up now, the fallback it always was)
                            std::string le;
                            if (ensure_mtp_loaded()) mtp.bind(wt, &native_head, ver.final_R_all(), le);
                        }
                        return true;
                    }
                    df2pak_ndraft = 0;
                    for (int i = 0; i < df2pak_maxd && i < strata::core::Dflash2Drafter::kDrafts && i + 1 < (int) drafts.size(); ++i) {
                        drafts[(size_t) i] = dd[i];
                        dprob[(size_t) i] = pp[i];
                        ++df2pak_ndraft;
                    }
                    return true;
                };
#endif
                const Clock::time_point turn_t0 = Clock::now();
                // the counters a decode-timing line reports as per-turn deltas (STRATA_DECODE_TIMING=1)
                const double turn_wait0 = ver.ms_wait, turn_pool0 = ver.ms_pool, turn_host0 = ver.ms_host;
                const double turn_cpu0 = drive.cpu_ms;
                const int64_t turn_miss0 = drive.d.multi_misses, turn_hit0 = drive.d.cache_hits,
                              turn_pcie0 = drive.d.pcie_experts;
                const int64_t turn_tail0 = drive.d.tail_dropped, turn_picks0 = drive.d.tail_picks;
                while (n_out < cap) {
                    if (stop_req.load()) { finish = "cancel"; break; }   // the server's Esc (or a client that went away)
                    const Clock::time_point t0 = Clock::now();
                    int T = S_mtp;
                    bool from_sfx = false;
                    bool dfl_this = false;
                    int sfx_match = 0;
                    if (fw || force_end || (req_greedy && !use_dflash && !use_df2pak)) {
                        // Greedy requests verify one token per window through the token path.  A batched
                        // verify forward can flip near-ties against the prefill/dump head (measured at
                        // token 1 on the captured OpenCode prompt: prefill argmax 's vs batched
                        // verify argmax ' me, a 0.58-nat llama gap), so greedy must not ride MTP or
                        // suffix-drafted multi-row windows.  DFlash is exempt (as in the serve/CLI loops):
                        // each row's argmax IS greedy, so a greedy request still speculates.
                        T = 1;
                    } else if (o.suffix_draft > 0 && !use_dflash && !use_df2pak) {
                        const int k = sfx.propose(o.spec - 1, sbuf.data());
                        sfx_match = sfx.last_match();
                        if (k > 0 && (!use_mtp || sbuf[0] == drafts[0])) {
                            const strata::spec::DraftPolicy::Pick pk = policy.choose(T, k, sfx_match);
                            if (pk.lookup) { T = pk.t; from_sfx = true; }
                        }
                    }
                    // DFlash2 (--dflash): the drafter proposes the whole block from the last accepted token and
                    // the window verifies it.  Each row's argmax IS greedy, so the accept rule below is
                    // unchanged and a greedy request still speculates (the MTP T=1 path is bypassed).  The
                    // first window (and a forced reasoning end) read their token alone - there is no committed
                    // predecessor row for the drafter's ring.  A draft failure falls back to the single-token
                    // window; the request is not lost.  Mirrors the serve loop at read_windows.
                    if (use_dflash && !fw && !force_end) {
                        int room = (int) std::min<int64_t>((int64_t) (o.spec - 1),
                                                         (int64_t) (o.max_context - p - 1));
                        if (o.spec_draft_n_max > 0 && room > o.spec_draft_n_max) room = o.spec_draft_n_max;  // --spec-draft-n-max
                        if (room > 0) {
                            // No per-token gate unless --spec-min-p sets one; the cumulative gate is inside dflash_round (see the serve loop).
                            const float pmin = o.spec_min_p > 0.0 ? (float) o.spec_min_p : 0.0f;
                            const int n = dflash_round(x, p, room, pmin, drafts.data(), e);
                            if (n < 0) std::fprintf(stderr, "mntq repl: dflash draft: %s\n", e.c_str());
                            T = n > 0 ? 1 + n : 1;
                            dfl_this = true;
                        } else {
                            T = 1;
                        }
                    } else if (!use_mtp && !from_sfx) {
                        T = 1;   // nothing to draft with: one row per window
                    }
#if defined(STRATA_HAVE_DFLASH2)
                    // DFlash2 pack: size the window to the ready drafts by confidence (--draft-conf's
                    // cumulative product, Flash2's window rule; else --spec-min-p's per-draft floor).
                    if (use_df2pak && !df2pak_dead && !fw && !force_end) {
                        int keep = 0;
                        double cum = 1.0;
                        while (keep < df2pak_ndraft) {
                            const double pr = dprob[(size_t) keep];
                            if (o.draft_conf > 0.0) {
                                cum *= pr;
                                if (cum < o.draft_conf) break;
                            } else if (o.spec_min_p > 0.0 && pr < (float) o.spec_min_p) {
                                break;
                            }
                            ++keep;
                        }
                        T = 1 + keep;
                        dfl_this = true;
                    }
#endif
                    // Tier-2 (STRATA_RTX30_EV=1): EV sizing of the MTP/DF2 window (see the serve loop's site).
                    if (rtx30_ev_on() && !fw && !force_end && !use_dflash && !from_sfx &&
                        (use_df2pak || !req_greedy)) {
                        evsel.set_context(p);
                        const int cap = use_df2pak ? 1 + df2pak_ndraft : T;
                        T = evsel.choose_linear_T(dprob.data(), cap);
                    }
                    if (p + T > o.max_context) break;
                    const bool win_force = force_end;   // this window's output is replaced by the think-end token: no pack draft from it
                    window[0] = x;
                    for (int i = 1; i < T; ++i)
                        window[(size_t) i] = from_sfx ? sbuf[(size_t) i - 1]
                                            : (use_mtp || dfl_this) ? drafts[(size_t) i - 1]
                                                       : 0;
                    drive.d.layers = 0;
                    drive.d.experts = 0;
                    drive.d.failed = false;
                    apply_pending_lagged();
                    // whole vs split-halves: timed per window width by `wsplit` unless --spec-split / --no-spec-split fixes it
                    const bool split_win = o.spec_split < 0 ? wsplit.split(T) : o.spec_split > 0;
                    ver.set_split(split_win);
                    const bool measured_win = ver.has_graph(T, split_win);   // a capture window's time is not a sample
                    const Clock::time_point vw0 = Clock::now();
                    if (!ver.run(T, window.data(), p, &drive_pool_multi, &drive, outv.data(), e) || drive.d.failed) {
                        if (drive.d.failed && drive.d.fail) e = drive.d.fail;
                        turn_failed(e);
                        return 0;   // the session's state is not trustworthy after a fault: end the process
                    }
                    if (measured_win)
                        wsplit.observe(T, split_win, std::chrono::duration<double, std::milli>(Clock::now() - vw0).count());
                    // MNTQ_DEBUG_LOGITS=1: the first rounds' head logits (bisects prefill-state divergence
                    // quantitatively: ids 579/728 are 's / ' me on the captured OpenCode prompt).
                    static const bool dbg_logits = std::getenv("MNTQ_DEBUG_LOGITS") != nullptr;
                    if (dbg_logits && n_out < 6) {
                        static std::vector<float> dbgbuf;
                        dbgbuf.assign((size_t) T * (size_t) n_vocab, 0.0f);
                        std::string de;
                        if (ver.read_head_logits(T, dbgbuf.data(), de)) {
                            int32_t ti = -1, tj = -1;
                            float tv = -1e30f, tw = -1e30f;
                            for (int64_t v = 0; v < n_vocab; ++v) {
                                const float L = dbgbuf[(size_t) v];
                                if (L > tv) { tw = tv; tj = ti; tv = L; ti = (int32_t) v; }
                                else if (L > tw) { tw = L; tj = (int32_t) v; }
                            }
                            std::fprintf(stderr,
                                         "mntq dbglogits: pos=%lld T=%d win0=%d out0=%d L579=%.4f L728=%.4f "
                                         "top=%d:%.3f/%d:%.3f\n",
                                         (long long) p, T, window[0], outv[0], (double) dbgbuf[579],
                                         (double) dbgbuf[728], ti, (double) tv, tj, (double) tw);
                            std::fflush(stderr);
                        }
                    }
                    int a = 0;
                    while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
                    if (force_end) {                       // (the budget: the answer starts here, whatever came out)
                        outv[0] = req_think_end;
                        force_end = false;
                        think_left = 0;
                        a = 0;
                    } else if (think_left > 0) {           // (the window's tokens count against the budget, in order)
                        for (int i = 0; i <= a; ++i) {
                            if (outv[(size_t) i] == req_think_end) { think_left = 0; break; }
                            if (--think_left == 0) { a = i; force_end = true; break; }   // (kept up to here)
                        }
                    }
                    const bool timed = !fw;
                    fw = false;
                    if (timed) { ++turn_rounds; turn_drafted += T - 1; turn_accepted += a; }
                    if (!drive.d.usage.empty() && o.adapt_every > 0 && ((rounds + 1) % o.adapt_every) == 0 &&
                        !adapt()) {
                        turn_failed("an adaptive refill failed");
                        return 0;
                    }
                    // Emit the accepted rows and commit EXACTLY those.  A turn that ends at the EOS or at the cap
                    // mid-window must leave the state at its last emitted row with that row still pending, so the
                    // next turn's `read_turn` reads it back first; committing the whole window instead would
                    // strand the state on the un-emitted draft rows.
                    int emit = 0;
                    bool eos = false;
                    while (emit <= a && n_out < cap && !eos) {
                        const int32_t id = outv[(size_t) emit];
                        if (o.suffix_draft > 0) sfx.append(id);
                        std::printf("T %lld\n", (long long) id);
                        ++n_out;
                        eos = o.stop_eos &&
                              std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) id) != o.eos_ids.end();
                        ++emit;
                    }
                    if (!ver.commit(emit, e)) {
                        turn_failed(e);
                        return 0;
                    }
                    // The state's own record of the committed prefix: the window's first row (the token that was
                    // pending) and every emitted row but the last, which stays pending as the new `x`.
                    if (native_serve) {
                        hist.push_back((int64_t) x);
                        for (int i = 0; i + 1 < emit; ++i) hist.push_back((int64_t) outv[(size_t) i]);
                    }
                    ++rounds;
                    x = outv[(size_t) (emit - 1)];
                    // `draft` reads the window's final residuals, which stand at rows p .. p+T-1: it takes the
                    // position the window STARTED at, so the increment waits until after the call (`x` above moves
                    // to the next window's first token, but the residuals are still the ones just verified).
                    const int64_t p0 = p;
                    p += emit;
                    std::fflush(stdout);
                    if (eos) { finish = "stop"; break; }
                    if (n_out >= cap) break;
                    const double round_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                    if (timed) policy.observe(from_sfx, T, a, sfx_match, round_ms);
                    if (rtx30_ev_on() && timed && !from_sfx) evsel.observe(T, round_ms, a);
                    // DFlash2: the next round's block draft runs at the top of the loop (the commit above
                    // injected the accepted rows into the drafter's ring), so there is nothing to draft here.
                    // The pack drafter instead drafts here, from this window's tap rows (emit committed).
#if defined(STRATA_HAVE_DFLASH2)
                    if (use_df2pak && !df2pak_dead) {
                        if (!win_force) df2pak_round(emit - 1, p0, window.data(), outv[(size_t) (emit - 1)], e);
                    } else if (use_mtp && !use_dflash && !req_greedy &&
                        !draft_after_commit(T, outv.data(), p0, a, drafts.data(), dprob.data(), e)) {
                        turn_failed(e);
                        return 0;
                    }
#else
                    if (use_mtp && !use_dflash && !req_greedy &&
                        !draft_after_commit(T, outv.data(), p0, a, drafts.data(), dprob.data(), e)) {
                        turn_failed(e);
                        return 0;
                    }
#endif
                }
                if (native_serve) {
                    save_snap("turn");
                    // the pictures the resident state's tokens now hold: the next request may continue from
                    // here only if its own pictures below the split are the same (see the reuse search)
                    live_imgs = imgs_below(req_imgs, (int64_t) hist.size());
                }
                const double turn_ms = std::chrono::duration<double, std::milli>(Clock::now() - turn_t0).count();
                std::fprintf(stderr,
                             "mntq repl: turn answered %lld tokens in %.1f ms (%.1f tok/s), prompt %.1f ms, "
                             "reused %lld\n",
                             (long long) n_out, turn_ms, turn_ms > 0 ? 1000.0 * (double) n_out / turn_ms : 0.0,
                             prompt_ms, (long long) reused);
                // STRATA_DECODE_TIMING=1: where a serve/repl turn's decode time goes (one line per turn)
                static const bool dec_timing_srv = std::getenv("STRATA_DECODE_TIMING") != nullptr;
                if (dec_timing_srv && turn_rounds > 0) {
                    const double w = (double) turn_rounds, layers = (double) g.n_layers;
                    std::fprintf(stderr, "mntq decode timing: %lld windows, %.2f tokens/window, %.2f ms/window; draft "
                                         "%.2f ms/window; GPU-reach wait %.2f, per-layer host %.2f, stage %.2f, CPU pool "
                                         "%.2f ms/window; per layer-window: CPU experts %.2f, VRAM hits %.2f, PCIe %.2f\n",
                                 (long long) turn_rounds, (double) n_out / w, turn_ms / w,
                                 (mtp.ms_draft - mtp_ms0) / w, (ver.ms_wait - turn_wait0) / w,
                                 (ver.ms_pool - turn_pool0) / w, (ver.ms_host - turn_host0) / w,
                                 (drive.cpu_ms - turn_cpu0) / w,
                                 (double) (drive.d.multi_misses - turn_miss0) / (w * layers),
                                 (double) (drive.d.cache_hits - turn_hit0) / (w * layers),
                                 (double) (drive.d.pcie_experts - turn_pcie0) / (w * layers));
                    const std::string pr = ver.profile_report();
                    if (!pr.empty()) std::fprintf(stderr, "mntq decode GPU stages (ms/window):%s\n", pr.c_str());
                }
                // MTP, one line per turn, ahead of DONE so a client can attach it to the answer it just streamed
                // (`tools/chat_qwen35moe_web.py` prints it in the header): rounds, drafts accepted, drafts
                // offered, and the drafting milliseconds this turn spent.
                if (use_mtp)
                    std::printf("MTP %lld %lld %lld %.3f\n", (long long) turn_rounds, (long long) turn_accepted,
                                (long long) turn_drafted, mtp.ms_draft - mtp_ms0);
                if (drive.d.tail_picks > turn_picks0)
                    std::fprintf(stderr, "mntq repl: tail skip dropped %lld of %lld CPU expert picks this turn (rank >= %d)\n",
                                 (long long) (drive.d.tail_dropped - turn_tail0),
                                 (long long) (drive.d.tail_picks - turn_picks0), drive.d.tail_skip);
                if (native_serve)
                    // `--serve`'s own DONE, the one serve/server.py parses (`_parse_done` needs six fields; the
                    // seventh and eighth are the drafting report, the ninth what the resident state already held).
                    std::printf("DONE %lld %lld %.1f %.1f %s %lld %lld %lld\n", (long long) n_out,
                                (long long) ids.size(), prompt_ms, turn_ms, finish, (long long) turn_accepted,
                                (long long) turn_drafted, (long long) reused);
                else
                    std::printf("DONE %lld %s\n", (long long) n_out, finish);
                std::fflush(stdout);
                save_profile("request");   // this request's end (DONE already out), as the CPU/GLM serve loops save
            }
            save_profile("quit");   // the profile the last request left, once more on the way out (#477)
            return 0;
        }
    }

    if (dump != nullptr && std::fclose(dump) != 0) {
        std::fprintf(stderr, "mntq generate: cannot finish logits dump\n");
        return 1;
    }
    if (layer_dump != nullptr) {
        std::fclose(layer_dump);
        cudaFreeHost(layer_stage);
        std::printf("%-24s %s (%lld layers + the input x %d streams x %lld per position)\n", "layers dumped",
                    o.dump_layers.c_str(), (long long) g.n_layers, (int) g.hc, (long long) g.n_embd);
    }
    if (half_dump != nullptr) {
        std::fclose(half_dump);
        cudaFreeHost(half_stage);
        std::printf("%-24s %s (%lld layers x %llu per position)\n", "halves dumped", o.dump_halves.c_str(),
                    (long long) g.n_layers, (unsigned long long) half_stride);
    }
    if (routing != nullptr) {
        std::fclose(routing);
        drive.routing = nullptr;
        std::printf("%-24s %s (%lld records of layer, k, ids, weights)\n", "routing dumped",
                    o.dump_routing.c_str(), (long long) drive.calls);
    }
    if (o.stage_timing) strata::core::stage_timing_report(g.n_layers);

    const int64_t decoded = (int64_t) produced.size();
    std::printf("prompt  :");
    for (int64_t t : o.tokens) std::printf(" %lld", (long long) t);
    std::printf("\noutput  :");
    for (int64_t t : produced) std::printf(" %lld", (long long) t);
    std::printf("\n");
    const double decode_ms = decoded > 0 ? total_ms / (double) decoded : 0.0;
    std::printf("%-24s %lld tokens in %.1f ms  ->  %.2f tok/s\n", "decode", (long long) decoded, total_ms,
                decode_ms > 0.0 ? 1000.0 / decode_ms : 0.0);
    if (n_prompt > 1)
        std::printf("%-24s %lld tokens in %.1f ms  ->  %.2f tok/s  (time to first token %.1f ms)\n", "prefill",
                    (long long) (n_prompt - 1), prefill_ms,
                    prefill_ms > 0 ? 1000.0 * (double) (n_prompt - 1) / prefill_ms : 0.0, ttft_ms);
    if (!o.dump_mixed.empty()) {
        std::vector<float> mx((size_t) g.n_embd);
        if (cudaMemcpy(mx.data(), ss.block.mixed, mx.size() * sizeof(float), cudaMemcpyDeviceToHost) !=
            cudaSuccess) {
            std::fprintf(stderr, "mntq generate: reading mixed back failed\n");
            return 1;
        }
        std::FILE* mf = std::fopen(o.dump_mixed.c_str(), "wb");
        if (mf == nullptr) {
            std::fprintf(stderr, "mntq generate: cannot write %s\n", o.dump_mixed.c_str());
            return 1;
        }
        std::fwrite(mx.data(), sizeof(float), mx.size(), mf);
        std::fclose(mf);
        double s2 = 0, mag = 0;
        for (float v : mx) { s2 += (double) v * (double) v; mag += std::fabs((double) v); }
        std::printf("%-24s %s (n_embd %lld, rms %.5g, mean|.| %.5g)\n", "mixed dumped", o.dump_mixed.c_str(),
                    (long long) g.n_embd, std::sqrt(s2 / (double) mx.size()), mag / (double) mx.size());
    }

    // ---- the residual, for bisecting the head against the layers (see `dump_residual`'s note)
    if (!o.dump_residual.empty()) {
        std::vector<float> R((size_t) g.residual_streams() * g.n_embd);
        if (cudaMemcpy(R.data(), ss.R, R.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "mntq generate: reading R back failed\n");
            return 1;
        }
        std::FILE* rf = std::fopen(o.dump_residual.c_str(), "wb");
        if (rf == nullptr) {
            std::fprintf(stderr, "mntq generate: cannot write %s\n", o.dump_residual.c_str());
            return 1;
        }
        const int32_t hdr[2] = {(int32_t) g.hc, (int32_t) g.n_embd};
        std::fwrite(hdr, sizeof hdr, 1, rf);
        std::fwrite(R.data(), sizeof(float), R.size(), rf);
        std::fclose(rf);
        double mag = 0, mx = 0;
        int bad = 0;
        for (float v : R) {
            if (!std::isfinite(v)) ++bad;
            else { mag += std::fabs((double) v); mx = std::max(mx, (double) std::fabs((double) v)); }
        }
        std::printf("%-24s %s (%d x %lld, nonfinite %d, mean|.| %.4g, max|.| %.4g)\n", "residual dumped",
                    o.dump_residual.c_str(), (int) g.hc, (long long) g.n_embd, bad, mag / (double) R.size(), mx);
    }

    if (o.stats) {
        std::printf("%-24s %.3f ms/token (WALL CLOCK: embed, layers, head, sample)\n", "  per token", decode_ms);
        // **THE PER-TOKEN HOST TERM, WHICH `--gpu-only-full` CANNOT SEE.**  That measurement never enters the
        // token loop, so it excludes all six of these.  On the 78-token fixture + 200 generated tokens the six
        // sum to ~9 ms of non-layer work against ~1.5 ms of actual head GPU work - 16% of the token, and it is
        // not the pool.
        if (phase_tokens > 0) {
            const double pt = (double) phase_tokens;
            std::printf("%-24s PLE %.3f  embed %.3f  LAYERS %.3f  head %.3f  readback %.3f  sample %.3f  "
                        "(sum %.3f of %.3f ms)\n",
                        "  token host phases", ms_ple / pt, ms_embed / pt, ms_layers / pt, ms_head / pt,
                        ms_readback / pt, ms_sample / pt,
                        (ms_ple + ms_embed + ms_layers + ms_head + ms_readback + ms_sample) / pt, decode_ms);
        }
        if (const std::string io = ple_table.io_report(); !io.empty()) std::printf("  %s\n", io.c_str());
        // **THE DENOMINATOR IS THE POSITIONS THE POOL ACTUALLY RAN ON, NOT THE DECODED TOKENS (A6).**
        // `drive_pool` is called once per layer per position and PREFILL runs the loop too, so accumulating
        // `cpu_ms` over prefill and then dividing by `decoded` inflates this figure.  `drive.calls / n_layers`
        // is the number of positions - the same correction the ring counters below already received, which is
        // why they print "of 192" rather than "240 of 192".
        const double pool_positions = g.n_layers > 0 ? (double) drive.calls / (double) g.n_layers : 0.0;
        std::printf("%-24s %.3f ms/token over %lld layers (%.0f positions, %lld dispatches)\n",
                    "  the CPU expert pool", pool_positions > 0.0 ? drive.cpu_ms / pool_positions : 0.0,
                    (long long) g.n_layers, pool_positions, (long long) drive.calls);
        // **AND WHERE INSIDE `run()` IT WENT.**  Three phases per layer and they were one number, which cannot
        // tell a pool that is slow at the WORK from one that is slow at the SYNCHRONISATION - opposite fixes.
        // Wait-for-park is expected to be ~0 (the workers re-parked at the end of the previous layer); the
        // question is whether the time is in the drain or in the re-park barrier.
        if (pool_positions > 0.0) {
            double wp = 0, dr = 0, rp = 0;
            pool.phase_ms(wp, dr, rp);
            const double per = pool_positions;
            std::printf("%-24s   wait-park %.3f  drain %.3f  re-park %.3f  ms/token\n",
                        "  pool phases", wp / per, dr / per, rp / per);
        }
        std::printf("%-24s %lld blobs read\n", "  expert blobs", (long long) srcp->reads());
        for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0)
            std::printf("  CUDA%d experts           %lld routed entries computed\n",
                        r + 1, (long long) remote_experts[(size_t) r].computed());
        // ---- **R4's DISPATCH MEASUREMENT: h, ON THE ENGINE'S OWN ROUTING.**  No offline trace, no corpus
        // question, no k-fold - these are the ids the router actually produced on this run.  Reported as
        // hits/lookups so it can be read directly as the h the cache would deliver, and alongside `refused`
        // so a full cache is visible rather than silently capping the rate.
        if (o.expert_cache > 0) {
            const int64_t look = drive.d.cache_hits + drive.d.cache_admitted + drive.d.cache_refused;
            const int64_t hl = drive.d.hit_ready + drive.d.hit_late;
            std::printf("%-24s %lld of %lld layers the hit work was DONE when the pool returned\n",
                        "  R4 overlap", (long long) drive.d.hit_ready, (long long) hl);
            std::printf("%-24s %lld of %lld = %.4f      (%lld admitted, %lld refused, cache %.4f%% full)\n",
                        "  R4 expert-cache hits", (long long) drive.d.cache_hits, (long long) look,
                        look > 0 ? (double) drive.d.cache_hits / (double) look : 0.0,
                        (long long) drive.d.cache_admitted, (long long) drive.d.cache_refused,
                        100.0 * (double) (drive.d.cache_admitted + drive.d.cache_hits > 0
                                              ? (double) xcache.resident() / (double) xcache.slots()
                                              : 0.0));
            // R4.3: the eviction side of the same traffic.  `refused` above is the pool turning a miss away;
            // this is the pool taking one by reclaiming a slot, so the two together say which half of the
            // policy is doing the work.
            if (o.expert_cache_evict)
                std::printf("%-24s %lld slots reclaimed (LRU victim past the LFU gate)\n",
                            "  R4 evictions", (long long) xcache.evictions());
            // R4.3d: the miss stream split by whether a background fill could have helped.  `repeat` is the
            // ceiling - the misses a fill issued at the first sight of the expert would have turned into hits.
            std::printf("%-24s %lld compulsory + %lld repeat = %lld (repeat share %.4f)\n",
                        "  R4 miss kinds", (long long) xcache.compulsory_misses(),
                        (long long) xcache.repeat_misses(),
                        (long long) (xcache.compulsory_misses() + xcache.repeat_misses()),
                        (xcache.compulsory_misses() + xcache.repeat_misses()) > 0
                            ? (double) xcache.repeat_misses() /
                                  (double) (xcache.compulsory_misses() + xcache.repeat_misses())
                            : 0.0);
        }
        if (tgraph.captured && tgraph.calls > 0) {
            const double per = (double) tgraph.calls;
            std::printf("%-24s wait for rings %.3f  pool %.3f ms/token  (%lld flushes over %lld positions)\n",
                        "  token graph", tgraph.ms_wait / per, tgraph.ms_pool / per, (long long) tgraph.flushes,
                        (long long) tgraph.calls);
        }
        if (gr.captured && gr.calls_total > 0) {
            // The counters are CUMULATIVE over every `session_loop` call, and PREFILL runs the loop too - so
            // the denominator is the number of positions, not the number of generated tokens.  Dividing by
            // `n_layers * decoded` printed "240 of 192", which is a reporting bug that looks like a ring
            // firing more often than it should.
            const int64_t positions = gr.calls_total;
            std::printf("%-24s %lld of %lld over %lld positions\n", "  rings seen MID-GRAPH",
                        (long long) gr.rings_mid_graph, (long long) (g.n_layers * positions),
                        (long long) positions);
            std::printf("%-24s %.3f ms of a %.3f ms layer\n", "  ring latency",
                        gr.ms_to_ring / (double) (g.n_layers * positions), decode_ms / (double) g.n_layers);
            // **THE ROUND TRIP, SPLIT AT THE RING.**  `ring latency` is the first half and stops when the ring
            // is seen; this is the second half - the driver calls after it, during which the GPU is IDLE
            // because `post[l]` has not been launched yet.  `--no-pool` is the arm that isolates it: 38.73
            // ms/token against a 26.32 ms pure-GPU floor is 12.4 ms of round trip with no expert work at all.
            //
            // Same denominator as the pool line above (the positions the loop actually ran on), so the two can
            // be added without one of them being inflated by prefill.
            const double perlap = (double) (g.n_layers * positions);
            std::printf("%-24s %.3f ms/token over %.0f positions (%.3f ms/layer, after the ring)\n",
                        "  host after ring", pool_positions > 0.0 ? gr.ms_host / pool_positions : 0.0,
                        pool_positions, gr.ms_host / perlap);
        }
    }

    if (dump != nullptr) std::printf("%-24s %s\n", "logits dumped", o.dump_logits.c_str());

    strata::core::session_graphs_free(gr);
    strata::core::doorbell_free(db);
    cudaFree(d_next);
    cudaFree(d_logits);
    cudaFree(d_emb);
    cudaFree(d_parts);
    cudaFree(ss_arena);   // (null if rows mode already freed it)
    cudaFree(arena);
    return 0;
}

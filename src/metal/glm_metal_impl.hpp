// src/metal/glm_metal_impl.hpp - GlmMetal's private state, shared by the loader (glm_metal_load.cpp) and the
// graph (glm_metal.cpp).
#pragma once

#include "expert_pool.hpp"
#include "glm_metal.hpp"

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mntq::metal {

struct TensorLoc {
    int fd = -1;
    uint64_t offset = 0;      // file offset of the tensor data
    ggml_tensor* meta = nullptr;
    uint64_t size = 0;        // the file's size, so a truncated shard is caught at load
    int64_t rows0 = 0, rows1 = -1;   // row slice [rows0, rows1) of meta's rows (a fused tensor's part:
                                     // llama.cpp-layout qwen4exp fuses qkv+gate etc. - the split views are
                                     // these rows; -1 = the whole tensor)
    bool conv = false;        // an NVFP4 tensor: load it converted to Q4_K, this .scale sidecar folded in
    float scale = 1.0f;
};

size_t free_memory();   // glm_metal_load.cpp: what this Mac could give the process now

// tensors read from GGUF files into GPU-mapped arenas: one buffer per 8 GiB, the weights by name
struct Weights {
    ggml_context* ctx = nullptr;
    std::vector<ggml_backend_buffer_t> bufs;
    std::vector<std::pair<void*, size_t>> mem;
    std::unordered_map<std::string, ggml_tensor*> by_name;
    size_t bytes = 0;
    ~Weights();
    ggml_tensor* get(const std::string& name) const;   // nullptr if absent
    bool load(const std::vector<std::pair<std::string, TensorLoc>>& tensors, ggml_backend_dev_t dev, int io_threads,
              std::string& err);
};

// the DFlash2 drafter (glm_metal_dflash.cpp): its weights, hyperparameters and KV ring
struct DFlash {
    int n_layer = 0, n_head = 0, n_head_kv = 0, head_dim = 128, n_ff = 0, block = 8, taps = 2, group = 16;
    int rank = 0, top_k = 16, window = 2048, ring = 0;
    float eps = 1e-5f, freq_base = 10000.0f;
    int32_t mask_id = -1;
    std::vector<int> targets;            // trunk layers whose input streams' mean the drafter reads
    gguf_context* gguf = nullptr;
    ggml_context* meta = nullptr;
    int fd = -1;
    Weights w;
    ggml_context* sctx = nullptr;
    ggml_backend_buffer_t sbuf = nullptr;
    std::vector<ggml_tensor*> ring_k, ring_v;   // per layer [head_dim, n_head_kv, ring] F16
    std::vector<int64_t> kv_pos;                // per ring slot: the position it holds, -1 none
    ~DFlash();
};

struct LayerState {             // what a layer keeps between tokens
    ggml_tensor* conv = nullptr;    // KDA: [d_conv-1, d_inner, 3] q/k/v conv history, oldest first
                                    // qwen35moe GDN: [d_conv-1, 2*key_dim + value_dim, 1]
    ggml_tensor* ssm = nullptr;     // KDA: [S, S, H] recurrent state
                                    // qwen35moe GDN: [S_v, S_v, H_v, 1]
    ggml_tensor* k_cache = nullptr; // qwen35moe full attention: [n_embd_head, n_head_kv, n_ctx]
    ggml_tensor* v_cache = nullptr; // qwen35moe full attention: [n_embd_head, n_head_kv, n_ctx]
    ggml_tensor* lat = nullptr;     // DSA: [kv_lora, n_ctx + 1] latent per cell (+ the zero "null" cell)
    ggml_tensor* ikg = nullptr;     // DSA: [2*idx_key, n_ctx] indexer key | pool gate per cell
    ggml_tensor* pooled = nullptr;  // DSA: [idx_key, n_ctx/kpool] pooled key per completed pool
    ggml_tensor* conv_snap = nullptr;   // KDA: snapshot copies
    ggml_tensor* ssm_snap = nullptr;
    ggml_tensor* conv_win = nullptr;    // KDA, verify window: [dc + W, d_inner, 3] the conv inputs of the window
    ggml_tensor* ssm_win = nullptr;     // KDA, verify window: [S*S*H, W] the state after each row, newest first
    ggml_tensor* ple_hist = nullptr;    // qwen4exp PLE: [(kern-1)*ngram, hc_dim] causal-conv history, oldest first
    ggml_tensor* ple_hist_snap = nullptr;   // its snapshot (the serve loop's prompt reuse)
    ggml_tensor* ple_hist_win = nullptr;    // qwen4exp PLE, verify window: [hist, hc_dim, W] the history after each row
};

struct GlmMetal::Impl {
    GlmOptions o;
    GlmGeometry g;
    GlmStats st;

    // files
    std::string model_path;   // the GGUFs this model was opened from (PLE-table borrowing looks beside them)
    std::vector<gguf_context*> ggufs;
    std::vector<ggml_context*> metas;
    std::vector<int> fds;
    std::unordered_map<std::string, TensorLoc> loc;

    // backends
    ggml_backend_dev_t gpu_dev = nullptr;
    ggml_backend_t gpu = nullptr;
    ggml_backend_t cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;

    // dense weights
    Weights wts;
    TensorLoc embd;                 // read row by row on the CPU (as the CUDA engine does)
    std::vector<int64_t> img_pos;   // absolute positions whose embedding is an image row
    std::vector<float> img_rows;
    std::vector<int32_t> hist;      // qwen4exp PLE: the last two tokens before the current slice, oldest first

    // state + carries between the graphs of one slice
    ggml_context* sctx = nullptr;
    ggml_backend_buffer_t sbuf = nullptr;
    std::vector<LayerState> ls;
    ggml_tensor* pool_tab = nullptr;    // [kpool, n_ctx/kpool] I32: pool p's member cells
    ggml_tensor* c_res = nullptr;       // [n_embd, hc, n_ubatch] residual streams entering the FFN half
    ggml_tensor* c_post = nullptr;      // [hc, n_ubatch]
    ggml_tensor* c_comb = nullptr;      // [hc, hc, n_ubatch]
    ggml_tensor* c_x = nullptr;         // [n_embd, n_ubatch] ffn_norm output
    ggml_tensor* c_w = nullptr;         // [1, n_expert_used, n_ubatch] routing weights
    ggml_tensor* c_shexp = nullptr;     // [n_embd, n_ubatch] shared expert output
    ggml_tensor* c_qadd = nullptr;      // qwen35moe: [n_embd, n_ubatch] the residual the MoE output adds to
    ggml_tensor* hid = nullptr;         // [n_embd, max(W, 1)] the trunk's final hidden state of the last forward
    int hid_rows = 0;
    std::vector<float> hid_host;        // the same on the host, read after every forward
    // (no debug tensor slots)
    int64_t hx_pos = -1;                // the position whose trunk hidden state is hid_host column hx_col (-1: none)
    int hx_col = 0;
    std::vector<float> hid_snap;        // hx's row at snapshot_save()
    int64_t hx_snap = -1;
    std::vector<float> mtp_hx;          // the last MTP step's own hidden state (the next chained step's input)
    ggml_tensor* c_mres = nullptr;      // [n_embd] the MTP step's residual across its expert cut
    int win_T = 0;                      // the open window's rows (0: none)
    std::vector<int32_t> win_tok;       // the open window's tokens (accept keeps the first n in hist)
    int64_t win_p0 = 0;

    std::vector<uint8_t> arena;         // the graphs' ggml context (metadata only), kept between forwards
    ExpertPool pool;
    std::vector<std::vector<float>> exp_scales;   // per (layer*2+role) NVFP4 expert .scale values (owned here;
                                                  // ExpertMatrix::scales points into these)
    // DFlash2: the drafter, the trunk features it reads (the streams' mean entering its target layers, every row of
    // the last slice: [n_embd * targets, n_ubatch]) and which layer fills which slot (-1: none)
    std::unique_ptr<DFlash> df;
    ggml_tensor* feat = nullptr;
    std::vector<int> feat_slot;
    std::vector<std::pair<int, int>> ranked;   // the profile the pool started from (layer, expert), most used first
    int64_t n_ctx = 0;
    int64_t pos = 0;
    int64_t snap_pos = -1;

    ~Impl();
    bool open_files(const std::string& path, std::string& err);
    bool open_mtp_file(std::string& err);   // an external NextN (MTP) GGUF: its blk.<n_layers>.* into loc
    bool borrow_ple_table();   // no table in the model's own shards: take a validated sibling GGUF's
    bool read_geometry(std::string& err);
    bool init_backends(std::string& err);
    bool load_weights(std::string& err);
    bool init_experts(std::string& err);
    bool init_state(std::string& err);
    ggml_tensor* w(const std::string& name) const;     // nullptr if absent
    ggml_tensor* wl(int il, const char* suffix) const; // blk.<il>.<suffix>
    bool embed(const int32_t* tok, int n, std::vector<float>& out, std::string& err) const;   // rows pos .. pos+n-1
    bool embed_raw(const int32_t* tok, int n, std::vector<float>& out, std::string& err) const;   // no image rows
    // qwen4exp PLE: the sixteen n-gram rows of `prev2`/`tok`, and one raw row dequantized to PLE_HEAD_DIM floats
    void ple_ngram_rows(const int32_t* prev2, int32_t tok, uint32_t* rows) const;
    bool ple_row(uint32_t row, float* out, std::string& err) const;
    size_t graph_size(int T) const;   // tensors a T-token slice's graph may hold
    bool run_slice(const int32_t* tok, int n, std::vector<float>& logits, std::string& err, bool window = false);
    bool load_dflash(std::string& err);
    bool dflash_inject(int64_t p0, int n, std::string& err);   // rows 0..n-1 of feat = positions p0..p0+n-1
    void dflash_forget(int64_t from);                         // positions >= from leave the drafter's ring
    bool compute(ggml_cgraph* gf, const std::vector<std::pair<ggml_tensor*, std::vector<uint8_t>>>& up,
                 std::string& err);
};

}  // namespace mntq::metal

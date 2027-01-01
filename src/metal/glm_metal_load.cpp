// src/metal/glm_metal_load.cpp - GlmMetal: GGUF shards, geometry, backends, weights, expert pool, state.
#include "platform.hpp"

#include "glm_metal_impl.hpp"

#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <regex>
#include <thread>

namespace mntq::metal {

namespace {

constexpr size_t kAlign = 256;               // tensor alignment inside the dense arena
constexpr size_t kArenaChunk = 8ull << 30;   // one GPU buffer per 8 GiB of dense weights

size_t align_up(size_t n, size_t a) { return (n + a - 1) / a * a; }

// split GGUFs: "<stem>-00001-of-00003.gguf" -> every shard; anything else is one file
std::vector<std::string> shard_paths(const std::string& path) {
    static const std::regex re("^(.*)-(\\d{5})-of-(\\d{5})\\.gguf$");
    std::smatch m;
    if (!std::regex_match(path, m, re)) return {path};
    const int n = std::stoi(m[3].str());
    if (n < 1) return {path};   // "-of-00000": not a split set (open() then names the file)
    std::vector<std::string> out;
    for (int i = 1; i <= n; ++i) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "-%05d-of-%05d.gguf", i, n);
        out.push_back(m[1].str() + buf);
    }
    return out;
}

struct Meta {
    const gguf_context* c;
    std::string arch;

    int64_t key(const std::string& k) const {
        for (const char* pre : {"glm5-next.", "glm5next.", "qwen35moe.", "qwen35.", "qwen4exp."}) {
            const int64_t id = gguf_find_key(c, (pre + k).c_str());
            if (id >= 0) return id;
        }
        return -1;
    }
    static size_t type_size(enum gguf_type t) {
        switch (t) {
            case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL: return 1;
            case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: return 2;
            case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: return 8;
            default: return 4;
        }
    }
    static double scalar(const gguf_context* c, int64_t id, size_t i) {
        enum gguf_type t = gguf_get_kv_type(c, id);
        const void* p = nullptr;
        if (t == GGUF_TYPE_ARRAY) {
            t = gguf_get_arr_type(c, id);
            const size_t n = gguf_get_arr_n(c, id);
            if (n == 0 || t == GGUF_TYPE_STRING || t == GGUF_TYPE_ARRAY) return 0;
            if (i >= n) i = n - 1;
            p = (const char*) gguf_get_arr_data(c, id) + i * type_size(t);
        } else {
            p = gguf_get_val_data(c, id);
        }
        switch (t) {
            case GGUF_TYPE_UINT8: return *(const uint8_t*) p;
            case GGUF_TYPE_INT8: return *(const int8_t*) p;
            case GGUF_TYPE_UINT16: return *(const uint16_t*) p;
            case GGUF_TYPE_INT16: return *(const int16_t*) p;
            case GGUF_TYPE_UINT32: return *(const uint32_t*) p;
            case GGUF_TYPE_INT32: return *(const int32_t*) p;
            case GGUF_TYPE_UINT64: return (double) *(const uint64_t*) p;
            case GGUF_TYPE_INT64: return (double) *(const int64_t*) p;
            case GGUF_TYPE_FLOAT32: return *(const float*) p;
            case GGUF_TYPE_FLOAT64: return *(const double*) p;
            case GGUF_TYPE_BOOL: return *(const int8_t*) p ? 1.0 : 0.0;
            default: return 0.0;
        }
    }
    double num(const std::string& k, double def, size_t i = 0) const {
        const int64_t id = key(k);
        return id < 0 ? def : scalar(c, id, i);
    }
    bool has(const std::string& k) const { return key(k) >= 0; }
};

}  // namespace

// what the machine could give this process now (the dense weights and the state are already allocated, so they are not
// in it)
size_t free_memory() { return plat::free_memory(); }

namespace {

// true when the expert pool lives in a card's own memory: the Vulkan build on a discrete GPU.  Metal's device is a GPU
// type too, but on Apple silicon its memory IS the machine's RAM - the pool shares it with every other program, and so
// does an integrated GPU's (the Vulkan backend reports those as an IGPU).  What differs is what the pool must leave
// free: a RAM headroom where the OS lives in the same memory, the card's own driver and graph buffers where it does not.
bool card_local_memory(ggml_backend_dev_t dev, const ggml_backend_dev_props& props) {
    return props.type == GGML_BACKEND_DEVICE_TYPE_GPU &&
           std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "Vulkan") == 0;
}

}  // namespace

GlmMetal::Impl::~Impl() {
    if (sched) ggml_backend_sched_free(sched);
    if (sbuf) ggml_backend_buffer_free(sbuf);
    if (sctx) ggml_free(sctx);
    if (gpu) ggml_backend_free(gpu);
    if (cpu) ggml_backend_free(cpu);
    for (auto* c : ggufs) gguf_free(c);
    for (auto* m : metas) ggml_free(m);
    for (int fd : fds) plat::file_close(fd);
}

bool GlmMetal::Impl::open_files(const std::string& path, std::string& err) {
    model_path = path;
    for (const std::string& p : shard_paths(path)) {
        ggml_context* meta = nullptr;
        gguf_init_params ip{true, &meta};
        gguf_context* c = gguf_init_from_file(p.c_str(), ip);
        if (!c) {
            err = "cannot read GGUF " + p;
            return false;
        }
        const int fd = plat::file_open_ro(p.c_str());
        if (fd < 0) {
            err = "cannot open " + p;
            return false;
        }
        plat::file_nocache(fd);
        ggufs.push_back(c);
        metas.push_back(meta);
        fds.push_back(fd);
        const size_t base = gguf_get_data_offset(c);
        for (int64_t i = 0; i < gguf_get_n_tensors(c); ++i) {
            const char* name = gguf_get_tensor_name(c, i);
            loc[name] = {fd, base + gguf_get_tensor_offset(c, i), ggml_get_tensor(meta, name),
                         (uint64_t) plat::file_size(fd)};
        }
    }
    return true;
}

// An external NextN (MTP) drafter GGUF (GlmOptions::mtp_file): register its blk.<n_layers>.* tensors into `loc`,
// so the dense weights and the expert pool read that block instead of the model's own - the loader and the pool
// are otherwise unchanged (a name already in loc is what a later registration overrides).  Only the NextN block
// is taken: the file may also carry a token_embd/output head, whose model copy stands.
bool GlmMetal::Impl::open_mtp_file(std::string& err) {
    const std::string pre = "blk." + std::to_string(g.n_layers) + ".";
    size_t n = 0;
    for (const std::string& p : shard_paths(o.mtp_file)) {
        ggml_context* meta = nullptr;
        gguf_init_params ip{true, &meta};
        gguf_context* c = gguf_init_from_file(p.c_str(), ip);
        if (!c) {
            if (meta) ggml_free(meta);
            err = "cannot read the MTP file " + p;
            return false;
        }
        const int fd = plat::file_open_ro(p.c_str());
        if (fd < 0) {
            gguf_free(c);
            ggml_free(meta);
            err = "cannot open the MTP file " + p;
            return false;
        }
        plat::file_nocache(fd);
        ggufs.push_back(c);
        metas.push_back(meta);
        fds.push_back(fd);
        const size_t base = gguf_get_data_offset(c);
        const uint64_t fsize = (uint64_t) plat::file_size(fd);
        for (int64_t i = 0; i < gguf_get_n_tensors(c); ++i) {
            const char* name = gguf_get_tensor_name(c, i);
            if (std::strncmp(name, pre.c_str(), pre.size()) != 0) continue;
            loc[name] = {fd, base + gguf_get_tensor_offset(c, i), ggml_get_tensor(meta, name), fsize};
            ++n;
        }
    }
    if (n == 0) {
        err = std::filesystem::path(o.mtp_file).filename().string() + " carries no blk." +
              std::to_string(g.n_layers) + ".* NextN block for this model";
        return false;
    }
    std::fprintf(stderr, MNTQ_EXE_NAME ": MTP drafter taken from %s (%zu tensors, the blk.%d block)\n",
                 std::filesystem::path(o.mtp_file).filename().string().c_str(), n, g.n_layers);
    return true;
}

// Some published quants (REAP-pruned abliterated builds) ship without the PLE table tensor, which
// llama.cpp's loader also refuses. The table is architecture furniture, not model-specific: every
// qwen4exp file we have seen carries identical PLE metadata (head offsets/vocab sizes). When the
// model's own shards have no table, borrow a sibling GGUF's - only from a file whose PLE layout
// matches this model's metadata exactly. Returns true when a table was registered in loc.
bool GlmMetal::Impl::borrow_ple_table() {
    std::error_code ec;
    const std::filesystem::path dir = std::filesystem::path(model_path).parent_path();
    std::vector<std::string> own;
    for (const std::string& p : shard_paths(model_path))
        own.push_back(std::filesystem::path(p).filename().string());
    std::vector<std::filesystem::path> cands;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) break;
        const std::filesystem::path pth = e.path();
        if (!e.is_regular_file(ec) || pth.extension() != ".gguf") continue;
        if (std::find(own.begin(), own.end(), pth.filename().string()) != own.end()) continue;
        cands.push_back(pth);
    }
    std::sort(cands.begin(), cands.end());
    // a dedicated *PLE* sidecar (the `--no-ple` releases ship one) outranks unrelated model files
    std::stable_partition(cands.begin(), cands.end(), [](const std::filesystem::path& p) {
        std::string n = p.filename().string();
        for (char& c : n) c = (char) std::tolower((unsigned char) c);
        return n.find("ple") != std::string::npos;
    });
    uint64_t need_rows = 0;
    for (size_t i = 0; i < g.ple_head_offsets.size() && i < g.ple_head_vocab.size(); ++i)
        need_rows = std::max(need_rows, g.ple_head_offsets[i] + g.ple_head_vocab[i]);
    for (const auto& cand : cands) {
        ggml_context* meta = nullptr;
        gguf_init_params ip{true, &meta};
        gguf_context* c = gguf_init_from_file(cand.string().c_str(), ip);
        if (!c) {
            if (meta) ggml_free(meta);
            continue;
        }
        int64_t tidx = -1;
        for (int64_t i = 0; i < gguf_get_n_tensors(c); ++i)
            if (std::strcmp(gguf_get_tensor_name(c, i), "per_layer_token_embd.weight") == 0) tidx = i;
        ggml_tensor* t = tidx >= 0 ? ggml_get_tensor(meta, "per_layer_token_embd.weight") : nullptr;
        Meta dm{c, "qwen4exp"};
        bool ok = t != nullptr && t->ne[0] == g.ple_head_dim && (uint64_t) t->ne[1] >= need_rows &&
                  (int) dm.num("ple.ngram_size", -1) == g.ple_ngram &&
                  (int) dm.num("ple.heads_per_ngram", -1) == g.ple_heads_per_ngram &&
                  (int) dm.num("embedding_length_per_layer_input", -1) == g.ple_head_dim;
        if (ok)   // the layout arrays must match element for element (and in length: Meta clamps indexes)
            for (const char* key : {"ple.head_offsets", "ple.head_vocab_sizes"}) {
                const int64_t id = gguf_find_key(c, (std::string("qwen4exp.") + key).c_str());
                const std::vector<uint64_t>& want =
                    std::string(key).ends_with("offsets") ? g.ple_head_offsets : g.ple_head_vocab;
                if (id < 0 || gguf_get_arr_n(c, id) != want.size()) { ok = false; break; }
                for (size_t i = 0; i < want.size() && ok; ++i)
                    ok = dm.num(key, -1.0, i) == (double) want[i];
                if (!ok) break;
            }
        if (!ok) {
            gguf_free(c);
            ggml_free(meta);
            continue;
        }
        const int fd = plat::file_open_ro(cand.string().c_str());
        if (fd < 0) {
            gguf_free(c);
            ggml_free(meta);
            continue;
        }
        plat::file_nocache(fd);
        ggufs.push_back(c);
        metas.push_back(meta);
        fds.push_back(fd);
        loc["per_layer_token_embd.weight"] = {fd, gguf_get_data_offset(c) + gguf_get_tensor_offset(c, tidx), t,
                                              (uint64_t) plat::file_size(fd)};
        std::fprintf(stderr, MNTQ_EXE_NAME ": PLE table borrowed from %s (the model file has none)\n",
                     cand.filename().string().c_str());
        return true;
    }
    return false;
}

bool GlmMetal::Impl::read_geometry(std::string& err) {
    const gguf_context* c = ggufs[0];
    const int64_t a = gguf_find_key(c, "general.architecture");
    const std::string arch = a >= 0 && gguf_get_kv_type(c, a) == GGUF_TYPE_STRING ? gguf_get_val_str(c, a) : "";
    if (arch == "qwen4exp") {
        g.arch = GlmGeometry::Arch::Qwen4;
    } else if (arch == "qwen35moe" || arch == "qwen35") {
        g.arch = GlmGeometry::Arch::Qwen;
    } else if (arch == "glm5-next" || arch == "glm5next") {
        g.arch = GlmGeometry::Arch::Glm;
    } else {
        err = "not a GLM-5.3-Flash or Qwen3.5/3.6-MoE GGUF (architecture '" + arch + "')";
        return false;
    }
    Meta m{c, arch};
    if (g.arch == GlmGeometry::Arch::Qwen4) {
        const int blocks = (int) m.num("block_count", 40);
        // Qwen4-35B-A3B (qwen4exp): 4-stream hyper-connections around a hybrid GDN/QSA trunk, a 256-expert
        // top-8 MoE and the one n-gram PLE layer.  The table itself is not a dense weight: it is read on the host.
        g.n_layers = (int) m.num("block_count", 40) - (int) m.num("nextn_predict_layers", 0);
        g.n_embd = (int) m.num("embedding_length", 2048);
        g.n_head = (int) m.num("attention.head_count", 16);
        g.n_head_kv = (int) m.num("attention.head_count_kv", 2);
        g.n_embd_head = (int) m.num("attention.key_length", 256);
        g.rms_eps = (float) m.num("attention.layer_norm_rms_epsilon", 1e-6);
        g.n_rot = (int) m.num("rope.dimension_count", 64);
        for (int i = 0; i < 4; ++i) g.rope_sections[i] = (int) m.num("rope.dimension_sections", 0.0, (size_t) i);
        g.rope_freq_base = (float) m.num("rope.freq_base", 1e7);
        g.hc = (int) m.num("hyper_connection.count", 4);
        g.hc_lr = (int) m.num("hyper_connection.low_rank", 256);
        g.hc_eps = (float) m.num("hyper_connection.epsilon", 1e-6);
        g.d_conv = (int) m.num("ssm.conv_kernel", 4);
        g.gdn_head_dim = (int) m.num("ssm.state_size", 128);
        g.gdn_k_heads = (int) m.num("ssm.group_count", 16);
        g.gdn_v_heads = (int) m.num("ssm.time_step_rank", 32);
        g.gdn_key_dim = g.gdn_head_dim * g.gdn_k_heads;
        g.gdn_value_dim = g.gdn_head_dim * g.gdn_v_heads;
        g.gdn_conv_channels = 2 * g.gdn_key_dim + g.gdn_value_dim;
        g.n_ff_exp = (int) m.num("expert_feed_forward_length", 512);
        g.n_ff_shexp = (int) m.num("expert_shared_feed_forward_length", 512);
        g.n_expert = (int) m.num("expert_count", 256);
        g.n_expert_used = (int) m.num("expert_used_count", 8);
        g.n_dense_lead = 0;
        g.expert_weights_scale = (float) m.num("expert_weights_scale", 1.0);
        g.expert_weights_norm = m.num("expert_weights_norm", 1) != 0;
        g.idx_heads = (int) m.num("attention.indexer.head_count", 4);
        g.idx_key = (int) m.num("attention.indexer.key_length", 128);
        g.idx_top_k = (int) m.num("attention.indexer.top_k", 2048);
        g.ple_layer = (int) m.num("ple.layers", -1, 0);
        g.ple_head_dim = (int) m.num("embedding_length_per_layer_input", 128);
        g.ple_ngram = (int) m.num("ple.ngram_size", 3);
        g.ple_heads_per_ngram = (int) m.num("ple.heads_per_ngram", 8);
        g.ple_conv = (int) m.num("ple.conv_kernel", 4);
        g.ple_eos = (int32_t) m.num("ple.eos_token_id", -1);
        for (int i = 0; i < g.ple_ngram; ++i)
            g.ple_mult.push_back((uint64_t) m.num("ple.layer_multipliers", 0.0, (size_t) i));
        const int ple_heads_cfg = (g.ple_ngram - 1) * g.ple_heads_per_ngram;
        for (int i = 0; i < ple_heads_cfg; ++i) {
            g.ple_head_offsets.push_back((uint64_t) m.num("ple.head_offsets", 0.0, (size_t) i));
            g.ple_head_vocab.push_back((uint64_t) m.num("ple.head_vocab_sizes", 0.0, (size_t) i));
        }
        if (g.ple_layer >= 0 && loc.find("per_layer_token_embd.weight") == loc.end())
            borrow_ple_table();   // a sibling GGUF's table, layout-validated (the model file has none)
        const auto ple_tab = loc.find("per_layer_token_embd.weight");
        if (ple_tab != loc.end() && ple_tab->second.meta) {
            const ggml_tensor* pt = ple_tab->second.meta;
            g.ple_rows = (uint64_t) pt->ne[1];
            const uint64_t need = (uint64_t) ggml_nbytes(pt);
            const uint64_t row = (uint64_t) ggml_row_size(pt->type, g.ple_head_dim);
            if (pt->ne[0] != g.ple_head_dim || row * g.ple_rows != need) {
                err = "the PLE table's rows do not match its type and head width";
                return false;
            }
            if (ple_tab->second.size != 0 && ple_tab->second.offset + need > ple_tab->second.size) {
                err = "the GGUF is truncated: the PLE table needs " + std::to_string(need) + " bytes at offset " +
                      std::to_string(ple_tab->second.offset) + ", but the file is " +
                      std::to_string(ple_tab->second.size) + " bytes - rebuild the combined trunk with "
                      "qwen4_split_gguf.py --with-ple";
                return false;
            }
        } else if (g.ple_layer >= 0) {
            // No PLE table in the file (REAP-pruned quants drop it): run without PLE instead of refusing
            // the model. llama.cpp loads these with a lazy zero-filled table; not adding the layer's PLE
            // embedding is the same trade, and it is said out loud here.
            std::fprintf(stderr, MNTQ_EXE_NAME ": no per_layer_token_embd table: qwen4exp runs without PLE\n");
            g.ple_layer = -1;
        }
        if (g.n_embd <= 0 || g.n_layers <= 0 || g.n_head <= 0 || g.n_head_kv <= 0 || g.n_embd_head <= 0 ||
            g.hc != 4 || g.hc_lr <= 0 || g.n_expert <= 0 || g.n_expert_used <= 0 ||
            (int) g.ple_head_offsets.size() != ple_heads_cfg || g.ple_head_dim <= 0) {
            err = "inconsistent qwen4exp geometry (heads, hyper-connections, experts or PLE)";
            return false;
        }
        if (g.ple_layer >= 0 && (g.ple_ngram != 3 || g.ple_conv < 2 || g.ple_mult.size() != 3 ||
                                 g.ple_rows == 0 || g.ple_eos < 0)) {
            err = "qwen4exp PLE geometry is incomplete (ngram, conv, constants or table)";
            return false;
        }
        const bool has_rec = m.has("attention.recurrent_layers");
        // the NextN block is a full-attention qwen4exp layer (QSA + its own MoE), fed by the trunk's hidden state
        g.mtp = o.mtp && (blocks > g.n_layers || !o.mtp_file.empty());
        const int held = g.n_layers + (g.mtp ? 1 : 0);
        g.recurrent.assign((size_t) held, 0);
        g.compress_ratio.assign((size_t) held, 0);
        for (int l = 0; l < g.n_layers; ++l) {
            g.recurrent[(size_t) l] = has_rec ? (int) m.num("attention.recurrent_layers", 0.0, (size_t) l)
                                               : ((l + 1) % 4 != 0 ? 1 : 0);
            if (!g.recurrent[(size_t) l])
                g.compress_ratio[(size_t) l] = (int) m.num("attention.compress_ratios", 0.0, (size_t) l);
        }
        g.clamp_exp.assign((size_t) held, 0.0f);
        g.clamp_shexp.assign((size_t) held, 0.0f);
        const auto emb = loc.find("token_embd.weight");
        if (emb == loc.end() || !emb->second.meta || emb->second.meta->ne[0] != g.n_embd) {
            err = "inconsistent qwen4exp geometry (token_embd width)";
            return false;
        }
        embd = emb->second;
        g.n_vocab = (int) embd.meta->ne[1];
        return true;
    }
    if (g.arch == GlmGeometry::Arch::Qwen) {
        const int blocks = (int) m.num("block_count", 41);
        g.n_layers = blocks - (int) m.num("nextn_predict_layers", 0);
        g.n_embd = (int) m.num("embedding_length", 2048);
        g.n_head = (int) m.num("attention.head_count", 16);
        g.n_head_kv = (int) m.num("attention.head_count_kv", 2);
        g.n_embd_head = (int) m.num("attention.key_length", 256);
        g.rms_eps = (float) m.num("attention.layer_norm_rms_epsilon", 1e-6);
        g.n_rot = (int) m.num("rope.dimension_count", 64);
        for (int i = 0; i < 4; ++i) g.rope_sections[i] = (int) m.num("rope.dimension_sections", 0.0, (size_t) i);
        g.rope_freq_base = (float) m.num("rope.freq_base", 1e7);
        g.d_conv = (int) m.num("ssm.conv_kernel", 4);
        g.gdn_head_dim = (int) m.num("ssm.state_size", 128);
        g.gdn_k_heads = (int) m.num("ssm.group_count", 16);
        g.gdn_v_heads = (int) m.num("ssm.time_step_rank", 32);
        g.gdn_key_dim = g.gdn_head_dim * g.gdn_k_heads;
        g.gdn_value_dim = g.gdn_head_dim * g.gdn_v_heads;
        g.gdn_conv_channels = 2 * g.gdn_key_dim + g.gdn_value_dim;
        g.n_ff = (int) m.num("feed_forward_length", 0);
        g.n_ff_exp = (int) m.num("expert_feed_forward_length", 512);
        g.n_ff_shexp = (int) m.num("expert_shared_feed_forward_length", 512);
        g.n_expert = (int) m.num("expert_count", 256);
        g.n_expert_used = (int) m.num("expert_used_count", 8);
        g.n_dense_lead = 0;
        g.expert_weights_scale = (float) m.num("expert_weights_scale", 1.0);
        g.expert_weights_norm = m.num("expert_weights_norm", 1) != 0;
        if (g.n_ff_exp <= 0 || g.n_ff_shexp <= 0 || g.n_expert <= 0 || g.n_expert_used <= 0 ||
            g.n_expert_used > g.n_expert || g.n_head_kv <= 0 || g.n_embd_head <= 0) {
            err = "inconsistent qwen35moe geometry (experts, heads or widths)";
            return false;
        }
        if (g.n_rot <= 0 || g.n_rot % 2 != 0 || g.n_rot > g.n_embd_head) {
            err = "qwen35moe needs a positive, even rope.dimension_count within the head width";
            return false;
        }
        const auto emb = loc.find("token_embd.weight");
        if (emb == loc.end() || !emb->second.meta || emb->second.meta->ne[0] != g.n_embd || g.n_layers <= 0) {
            err = "inconsistent geometry (token_embd width or block count)";
            return false;
        }
        // the NextN block is a full-attention qwen35moe layer (GQA + MoE), fed by the trunk's hidden state
        g.mtp = o.mtp && (blocks > g.n_layers || !o.mtp_file.empty());
        const int held = g.n_layers + (g.mtp ? 1 : 0);
        g.recurrent.assign((size_t) held, 0);
        g.clamp_exp.assign((size_t) held, 0.0f);
        g.clamp_shexp.assign((size_t) held, 0.0f);
        const bool has_rec = m.has("attention.recurrent_layers");
        const int interval = (int) m.num("full_attention_interval", 4);
        for (int l = 0; l < g.n_layers; ++l)
            g.recurrent[(size_t) l] =
                has_rec ? (int) m.num("attention.recurrent_layers", 0.0, (size_t) l)
                        : ((l + 1) % interval != 0 ? 1 : 0);
        if (g.mtp) g.recurrent[(size_t) g.n_layers] = 0;   // the NextN block is a full-attention layer
        embd = emb->second;
        g.n_vocab = (int) embd.meta->ne[1];
        return true;
    }
    const int blocks = (int) m.num("block_count", 45);
    g.n_layers = blocks - (int) m.num("nextn_predict_layers", 0);
    g.n_embd = (int) m.num("embedding_length", 4096);
    g.n_head = (int) m.num("attention.head_count", 64);
    g.hc = (int) m.num("hyper_connection.count", 4);
    g.hc_iters = (int) m.num("hyper_connection.sinkhorn_iterations", 20);
    g.hc_eps = (float) m.num("hyper_connection.epsilon", 1e-6);
    g.rms_eps = (float) m.num("attention.layer_norm_rms_epsilon", 1e-5);
    g.norm_eps = (float) m.num("attention.layer_norm_epsilon", 1e-5);
    g.kda_head_dim = (int) m.num("kda.head_dim", 128);
    g.d_conv = (int) m.num("ssm.conv_kernel", 4);
    g.kda_lower_bound = (float) m.num("kda.gate_lower_bound", -5.0);
    g.q_lora = (int) m.num("attention.q_lora_rank", 1536);
    g.kv_lora = (int) m.num("attention.kv_lora_rank", 512);
    g.head_k_mla = (int) m.num("attention.key_length_mla", 256);
    g.head_v_mla = (int) m.num("attention.value_length_mla", 256);
    g.idx_heads = (int) m.num("attention.indexer.head_count", 32);
    g.idx_key = (int) m.num("attention.indexer.key_length", 128);
    g.idx_top_k = (int) m.num("attention.indexer.top_k", 2048);
    g.idx_kpool = (int) m.num("attention.indexer.kpool", 4);
    g.idx_select_tail = m.num("attention.indexer.kpool_select_tail", 0) != 0;
    g.n_ff = (int) m.num("feed_forward_length", 12288);
    g.n_expert = (int) m.num("expert_count", 288);
    g.n_expert_used = (int) m.num("expert_used_count", 8);
    g.n_ff_exp = (int) m.num("expert_feed_forward_length", 2048);
    g.n_dense_lead = (int) m.num("leading_dense_block_count", 0);
    g.expert_weights_scale = (float) m.num("expert_weights_scale", 1.0);
    g.expert_weights_norm = m.num("expert_weights_norm", 1) != 0;
    if (m.num("rope.dimension_count", 0) != 0) {
        err = "GLM-5.3-Flash's MLA is nope-only; this GGUF has rope dimensions";
        return false;
    }
    if (m.num("expert_gating_func", 2) != 2) {
        err = "only sigmoid expert gating is implemented";
        return false;
    }
    if (g.hc != 4 || g.idx_kpool < 2 || g.idx_top_k % g.idx_kpool != 0) {
        err = "unsupported mHC / indexer geometry";
        return false;
    }
    const auto emb = loc.find("token_embd.weight");
    if (emb == loc.end() || !emb->second.meta || emb->second.meta->ne[0] != g.n_embd || g.n_layers <= 0 ||
        g.n_dense_lead > g.n_layers || g.n_expert_used <= 0 || g.n_expert_used > g.n_expert) {
        err = "inconsistent geometry (token_embd width, block, leading dense or expert counts)";
        return false;
    }
    g.mtp = o.mtp && (blocks > g.n_layers || !o.mtp_file.empty());
    const int held = g.n_layers + (g.mtp ? 1 : 0);
    g.recurrent.assign((size_t) held, 0);
    g.clamp_exp.assign((size_t) held, 0.0f);
    g.clamp_shexp.assign((size_t) held, 0.0f);
    for (int l = 0; l < held; ++l) {
        g.recurrent[(size_t) l] = m.num("attention.head_count_kv", 0, (size_t) l) == 0 ? 1 : 0;
        if (m.has("attention.indexer.types") && m.num("attention.indexer.types", 1, (size_t) l) == 0) {
            err = "shared-indexer (non-full) DSA layers are not used by GLM-5.3-Flash and not implemented";
            return false;
        }
        if (m.num("expert_feed_forward_length", g.n_ff_exp, (size_t) l) != g.n_ff_exp) {
            err = "per-layer expert widths are not implemented";
            return false;
        }
        g.clamp_exp[(size_t) l] = (float) m.num("swiglu_clamp_exp", 0.0, (size_t) l);
        g.clamp_shexp[(size_t) l] =
            (float) (m.has("swiglu_clamp_shexp") ? m.num("swiglu_clamp_shexp", 0.0, (size_t) l)
                                                 : g.clamp_exp[(size_t) l]);
    }
    if (g.mtp && !o.mtp_file.empty() && blocks == g.n_layers) {
        // the NextN block comes from an external file (the model file carries none): its own layer has no
        // metadata here, so set it as the architecture's NextN block - a full-attention (DSA) layer, unclamped
        g.recurrent[(size_t) g.n_layers] = 0;
        g.clamp_exp[(size_t) g.n_layers] = 0.0f;
        g.clamp_shexp[(size_t) g.n_layers] = 0.0f;
    }
    const auto ev = loc.find("token_embd.weight");
    if (ev == loc.end()) {
        err = "token_embd.weight missing";
        return false;
    }
    embd = ev->second;
    g.n_vocab = (int) embd.meta->ne[1];
    return true;
}

void GlmMetal::Impl::ple_ngram_rows(const int32_t* prev2, int32_t tok, uint32_t* rows) const {
    // qwen4exp's host hash (src/kernels/ngram.cpp): ctx[0] is the token, the two older tokens follow; a missing or
    // EOS predecessor cuts the window and every position from there on is EOS.
    int64_t ctx[3];
    ctx[0] = tok;
    bool cut = false;
    for (int s = 1; s < 3; ++s) {
        const int32_t t = cut ? g.ple_eos : prev2[s - 1];
        cut = cut || t < 0 || t == g.ple_eos;
        ctx[s] = cut ? g.ple_eos : t;
    }
    for (int n = 2; n <= 3; ++n) {
        uint64_t mixed = (uint64_t) ctx[0] * g.ple_mult[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * g.ple_mult[(size_t) j];
        const int base = (n - 2) * g.ple_heads_per_ngram;
        for (int h = 0; h < g.ple_heads_per_ngram; ++h) {
            const size_t i = (size_t) base + (size_t) h;
            rows[i] = (uint32_t) (mixed % g.ple_head_vocab[i] + g.ple_head_offsets[i]);
        }
    }
}

bool GlmMetal::Impl::ple_row(uint32_t row, float* out, std::string& err) const {
    const auto it = loc.find("per_layer_token_embd.weight");
    if (it == loc.end() || !it->second.meta) {
        err = "per_layer_token_embd.weight is missing";
        return false;
    }
    const ggml_tensor* t = it->second.meta;
    const int64_t row_bytes = ggml_row_size(t->type, g.ple_head_dim);
    if (row >= (uint32_t) t->ne[1]) {
        std::memset(out, 0, sizeof(float) * (size_t) g.ple_head_dim);
        return true;
    }
    std::vector<uint8_t> raw((size_t) row_bytes);
    const int64_t got = plat::file_pread(it->second.fd, raw.data(), raw.size(),
                                         it->second.offset + (uint64_t) row * (uint64_t) row_bytes);
    if (got != (int64_t) raw.size()) {
        err = "cannot read PLE row " + std::to_string(row);
        return false;
    }
    const ggml_type_traits* tr = ggml_get_type_traits(t->type);
    if (!tr || !tr->to_float) {
        err = "the PLE table's type has no dequantizer";
        return false;
    }
    tr->to_float(raw.data(), out, g.ple_head_dim);
    return true;
}

bool GlmMetal::Impl::init_backends(std::string& err) {
    if (o.use_gpu) {
        gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!gpu_dev) gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
        if (!gpu_dev) {
            err = "no Metal GPU found";
            return false;
        }
        // a GPU without Apple7-class simdgroup support (an Intel Mac's GPU, a virtual Mac's) runs no matrix product in
        // Metal: the graphs would fall back to the CPU and stop at the first one whose weights sit in GPU-only memory
        // (a ggml assert) - say so up front instead.  MNTQ_METAL_ALLOW_ANY_GPU=1 starts anyway (CI's virtual Macs).
        const char* any = std::getenv("MNTQ_METAL_ALLOW_ANY_GPU");
        if (!(any && *any && *any != '0')) {
            ggml_init_params ip = {3 * ggml_tensor_overhead(), nullptr, true};
            ggml_context* c = ggml_init(ip);
            ggml_tensor* a = ggml_new_tensor_2d(c, GGML_TYPE_F32, 64, 64);
            ggml_tensor* b = ggml_new_tensor_2d(c, GGML_TYPE_F32, 64, 8);
            const bool mm = ggml_backend_dev_supports_op(gpu_dev, ggml_mul_mat(c, a, b));
            ggml_free(c);
            if (!mm) {
                err = std::string("this Mac's GPU (") + ggml_backend_dev_description(gpu_dev) +
                      ") cannot run mntq-metal's matrix products: Mantiq on a Mac needs Apple silicon (M1 or newer)";
                return false;
            }
        }
        gpu = ggml_backend_dev_init(gpu_dev, nullptr);
        if (!gpu) {
            err = "cannot start the Metal backend";
            return false;
        }
    }
    cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!cpu) {
        err = "cannot start the CPU backend";
        return false;
    }
    int threads = o.cpu_threads;
    if (threads <= 0) {
        const int perf = plat::physical_cores();
        threads = perf > 0 ? perf : (int) std::max(1u, std::thread::hardware_concurrency());
    }
    ggml_backend_cpu_set_n_threads(cpu, threads);
    std::fprintf(stderr, MNTQ_EXE_NAME ": %d compute threads\n", threads);
    std::vector<ggml_backend_t> be;
    if (gpu) be.push_back(gpu);
    be.push_back(cpu);
    sched = ggml_backend_sched_new(be.data(), nullptr, (int) be.size(),
                                   graph_size(std::max(o.n_ubatch, o.max_window)), false, false);
    return sched != nullptr;
}

ggml_tensor* GlmMetal::Impl::w(const std::string& name) const {
    return wts.get(name);
}

ggml_tensor* GlmMetal::Impl::wl(int il, const char* suffix) const {
    return w("blk." + std::to_string(il) + "." + suffix);
}

Weights::~Weights() {
    for (auto* b : bufs) ggml_backend_buffer_free(b);
    for (auto& m : mem) host_free(m.first, m.second);
    if (ctx) ggml_free(ctx);
}

ggml_tensor* Weights::get(const std::string& name) const {
    const auto it = by_name.find(name);
    return it == by_name.end() ? nullptr : it->second;
}

bool Weights::load(const std::vector<std::pair<std::string, TensorLoc>>& tensors, ggml_backend_dev_t dev,
                   int io_threads, std::string& err) {
    ggml_init_params ip{ggml_tensor_overhead() * (tensors.size() + 8), nullptr, true};
    ctx = ggml_init(ip);
    ParallelReader reader(io_threads);
    // Metal wraps host memory with the tensor's own address; a device that cannot (Vulkan) gets real buffers and the
    // bytes are read into a host section and copied in, one tensor at a time
    bool host_ptr = true;
    if (dev) {
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        host_ptr = props.caps.buffer_from_host_ptr;
    }
    std::vector<uint8_t> stage;
    size_t i = 0;
    while (i < tensors.size()) {
        size_t chunk = 0, j = i;
        while (j < tensors.size() &&
               (chunk == 0 || chunk + align_up(ggml_nbytes(tensors[j].second.meta), kAlign) <= kArenaChunk))
            chunk += align_up(ggml_nbytes(tensors[j++].second.meta), kAlign);
        chunk = align_up(chunk, plat::page_size());
        ggml_backend_buffer_t buf = nullptr;
        char* base = nullptr;
        if (dev && !host_ptr) {
            buf = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev), chunk);
            base = buf ? (char*) ggml_backend_buffer_get_base(buf) : nullptr;
        } else {
            void* m = host_alloc(chunk);
            if (!m) {
                err = "cannot allocate " + std::to_string(chunk >> 20) + " MiB for weights";
                return false;
            }
            mem.push_back({m, chunk});
            host_pin(m, chunk);
            buf = dev ? ggml_backend_dev_buffer_from_host_ptr(dev, m, chunk, chunk)
                      : ggml_backend_cpu_buffer_from_ptr(m, chunk);
            base = (char*) m;
        }
        if (!buf) {
            err = "the GPU could not map the weights";
            return false;
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        bufs.push_back(buf);
        const size_t begin = i;
        size_t at = 0;
        std::vector<ReadJob> jobs;
        for (; i < j; ++i) {
            const auto& [name, l] = tensors[i];
            ggml_tensor* t = ggml_dup_tensor(ctx, l.meta);
            ggml_set_name(t, name.c_str());
            if (l.conv) {
                // NVFP4 converts to Q4_K below (same bytes per value): the type change needs the block
                // strides recomputed for Q4_K, or mul_mat sees NVFP4 strides on a Q4_K tensor and asserts
                t->type = GGML_TYPE_Q4_K;
                t->nb[0] = ggml_type_size(t->type);
                t->nb[1] = t->nb[0] * (t->ne[0] / ggml_blck_size(t->type));
                t->nb[2] = t->nb[1] * t->ne[1];
                t->nb[3] = t->nb[2] * t->ne[2];
            }
            uint64_t rowoff = l.offset;
            if (l.rows1 > l.rows0) {   // a row slice of a fused tensor (see TensorLoc): narrow the copy
                const uint64_t rb = ggml_nbytes(l.meta) / (uint64_t) l.meta->ne[1];
                rowoff += (uint64_t) l.rows0 * rb;
                t->ne[1] = l.rows1 - l.rows0;
            }
            if (ggml_backend_tensor_alloc(buf, t, base + at) != GGML_STATUS_SUCCESS) {
                err = "cannot place " + name;
                return false;
            }
            if (host_ptr || !dev) {
                jobs.push_back({l.fd, rowoff, base + at, ggml_nbytes(t)});
            } else {
                const size_t n = ggml_nbytes(t);
                if (stage.size() < n) stage.resize(n);
                std::vector<ReadJob> one{{l.fd, rowoff, stage.data(), n}};
                if (!reader.read(one, err)) return false;
                if (l.conv) nvfp4_to_q4k(stage.data(), t->ne[0] * t->ne[1], l.scale, stage.data());
                ggml_backend_tensor_set(t, stage.data(), 0, n);
            }
            by_name[name] = t;
            at += align_up(ggml_nbytes(t), kAlign);
        }
        if (!jobs.empty() && !reader.read(jobs, err)) return false;
        {   // NVFP4 tensors arrived raw: convert them to Q4_K in place, sidecar scale folded in
            size_t at2 = 0;
            for (size_t k = begin; k < j; ++k) {
                const auto& [name, l] = tensors[k];
                ggml_tensor* t = by_name[name];
                if (l.conv) {
                    uint8_t* p = (uint8_t*) t->data;
                    nvfp4_to_q4k(p, t->ne[0] * t->ne[1], l.scale, p);
                }
                at2 += align_up(ggml_nbytes(t), kAlign);
            }
        }
        bytes += chunk;
    }
    return true;
}

bool GlmMetal::Impl::load_weights(std::string& err) {
    // every trunk tensor except the token embedding (CPU rows) and the routed experts (the pool)
    std::vector<std::pair<std::string, TensorLoc>> dense;
    // llama.cpp-layout qwen4exp fuses four dense tensors; the graph reads them split. Register each fused
    // tensor as its two row slices (the cuts tools/qwen4_split_gguf.py makes as a file, here as views, so the
    // published shards load as they are)
    struct FusedPart { const char* fused; const char* first; const char* second; int64_t cut; };
    const int64_t qkv_w = 2 * (int64_t) g.gdn_head_dim * g.gdn_k_heads + g.gdn_value_dim;
    const FusedPart fused_parts[] = {
        {"attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight", qkv_w},
        {"hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight", g.hc_lr},
        {"hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight", g.hc_lr},
    };
    for (const auto& [name, l] : loc) {
        if (name == "token_embd.weight" || name == "per_layer_token_embd.weight" ||
            name.find("_exps.") != std::string::npos) continue;
        if (name.rfind("blk.", 0) == 0 && std::strtol(name.c_str() + 4, nullptr, 10) >= g.n_layers + (g.mtp ? 1 : 0))
            continue;
        TensorLoc ll = l;
        if (ll.meta != nullptr && ll.meta->type == GGML_TYPE_NVFP4) {
            // ModelOpt NVFP4 dense tensors carry a .scale sidecar ggml does not know: without folding it
            // in, the tensor is off by that multiplier (0.125x-4x) and the output is garbage. Convert to
            // Q4_K at load (Weights::load), which needs the sidecar value - refuse the model without it.
            const std::string sname = name.ends_with(".weight")
                                          ? name.substr(0, name.size() - 7) + ".scale"
                                          : name + ".scale";
            const auto sit = loc.find(sname);
            if (sit == loc.end() || !sit->second.meta) {
                err = name + ": NVFP4 tensor without its .scale sidecar (its scale cannot be folded in)";
                return false;
            }
            if (plat::file_pread(sit->second.fd, &ll.scale, sizeof ll.scale, sit->second.offset) !=
                (int64_t) sizeof ll.scale) {
                err = name + ": cannot read its .scale sidecar";
                return false;
            }
            ll.conv = true;
        }
        bool expanded = false;
        if (g.arch == GlmGeometry::Arch::Qwen4 && l.meta != nullptr) {
            const int64_t R = l.meta->ne[1];
            auto push_slice = [&](const std::string& pname, int64_t r0, int64_t r1) {
                TensorLoc s = ll;
                s.rows0 = r0;
                s.rows1 = r1;
                dense.push_back({pname, s});
            };
            for (const auto& fp : fused_parts) {
                const std::string suf = std::string(".") + fp.fused;
                if (!name.ends_with(suf)) continue;
                const int64_t want = (std::string(fp.fused) == "attn_qkv_gate.weight")
                                         ? fp.cut + g.gdn_value_dim
                                         : fp.cut + g.hc;
                if (R != want || fp.cut <= 0 || fp.cut >= R) {
                    err = name + ": " + std::to_string(R) + " fused rows do not match the geometry (" +
                          std::to_string(fp.cut) + " + " + std::to_string(want - fp.cut) + ")";
                    return false;
                }
                const std::string pre = name.substr(0, name.size() - std::string(fp.fused).size());
                push_slice(pre + fp.first, 0, fp.cut);
                push_slice(pre + fp.second, fp.cut, R);
                expanded = true;
                break;
            }
            if (!expanded && name.ends_with(".ssm_beta_alpha.weight")) {
                if (R % 2 != 0) {
                    err = name + ": odd fused row count " + std::to_string(R) + " cannot split beta/alpha";
                    return false;
                }
                const std::string pre = name.substr(0, name.size() - std::string("ssm_beta_alpha.weight").size());
                push_slice(pre + "ssm_beta.weight", 0, R / 2);
                push_slice(pre + "ssm_alpha.weight", R / 2, R);
                expanded = true;
            }
        }
        if (!expanded) dense.push_back({name, ll});
    }
    std::sort(dense.begin(), dense.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
    if (!wts.load(dense, gpu_dev, o.io_threads, err)) return false;
    st.dense_bytes += wts.bytes;

    // every tensor the graph reads must be there: fail at load, not mid-forward
    std::vector<std::string> need = {"output_norm.weight", "output.weight"};
    if (g.arch == GlmGeometry::Arch::Qwen4) {
        need.clear();
        for (const char* s : {"output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", "output.weight"})
            need.push_back(s);
        for (int l = 0; l < g.n_layers; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            for (const char* s : {"hc_attn_norm.weight", "hc_attn_down.weight", "hc_attn_up.weight",
                                  "hc_attn_inject.weight", "hc_ffn_norm.weight", "hc_ffn_down.weight",
                                  "hc_ffn_up.weight", "hc_ffn_inject.weight", "ffn_gate_inp.weight",
                                  "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
                                  "ffn_gate_inp_shexp.weight"})
                need.push_back(b + s);
            if (g.recurrent[(size_t) l]) {
                for (const char* s : {"attn_qkv.weight", "attn_gate.weight", "ssm_conv1d.weight", "ssm_dt.bias",
                                      "ssm_a", "ssm_beta.weight", "ssm_alpha.weight", "ssm_norm.weight",
                                      "ssm_out.weight"})
                    need.push_back(b + s);
            } else {
                for (const char* s : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_q_norm.weight",
                                      "attn_k_norm.weight", "attn_output.weight", "indexer.q_proj.weight",
                                      "indexer.k_proj.weight", "indexer.q_norm.weight", "indexer.k_norm.weight"})
                    need.push_back(b + s);
            }
            if (l == g.ple_layer) {
                for (const char* s : {"ple_key.weight", "ple_value.weight", "ple_norm_key.weight",
                                      "ple_norm_query.weight", "ple_norm_conv.weight", "ple_conv1d.weight"})
                    need.push_back(b + s);
            }
        }
        if (g.mtp) {   // the NextN block: a QSA layer (hc mixers + indexer) with its own MoE, fed by the trunk
            const std::string b = "blk." + std::to_string(g.n_layers) + ".";
            for (const char* s : {"nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight",
                                  "hc_attn_norm.weight", "hc_attn_down.weight", "hc_attn_inject.weight",
                                  "hc_attn_up.weight", "hc_ffn_norm.weight", "hc_ffn_down.weight",
                                  "hc_ffn_inject.weight", "hc_ffn_up.weight", "nextn.hc_head_norm.weight",
                                  "nextn.hc_head_down.weight", "nextn.hc_head_up.weight", "attn_q.weight",
                                  "attn_k.weight", "attn_v.weight", "attn_q_norm.weight", "attn_k_norm.weight",
                                  "attn_output.weight", "indexer.q_proj.weight", "indexer.k_proj.weight",
                                  "indexer.q_norm.weight", "indexer.k_norm.weight", "ffn_gate_inp.weight",
                                  "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
                                  "ffn_gate_inp_shexp.weight"})
                need.push_back(b + s);
            if (g.recurrent[(size_t) g.n_layers]) {
                err = "the NextN block is not an attention layer";
                return false;
            }
        }
        for (const std::string& n : need)
            if (!w(n)) {
                err = "the GGUF has no " + n;
                return false;
            }
        return true;
    }
    if (g.arch == GlmGeometry::Arch::Qwen) {
        for (int l = 0; l < g.n_layers; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            need.push_back(b + "attn_norm.weight");
            need.push_back(b + "post_attention_norm.weight");
            if (g.recurrent[(size_t) l]) {
                for (const char* s : {"attn_qkv.weight", "attn_gate.weight", "ssm_conv1d.weight", "ssm_dt.bias",
                                      "ssm_a", "ssm_beta.weight", "ssm_alpha.weight", "ssm_norm.weight",
                                      "ssm_out.weight"})
                    need.push_back(b + s);
            } else {
                for (const char* s : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_q_norm.weight",
                                      "attn_k_norm.weight", "attn_output.weight"})
                    need.push_back(b + s);
            }
            for (const char* s : {"ffn_gate_inp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                                  "ffn_down_shexp.weight", "ffn_gate_inp_shexp.weight"})
                need.push_back(b + s);
        }
        if (g.mtp) {   // the NextN block: a full-attention layer with its own MoE, fed by the trunk's hidden state
            const std::string b = "blk." + std::to_string(g.n_layers) + ".";
            for (const char* s : {"nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight",
                                  "nextn.shared_head_norm.weight", "attn_norm.weight", "post_attention_norm.weight",
                                  "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_q_norm.weight",
                                  "attn_k_norm.weight", "attn_output.weight", "ffn_gate_inp.weight",
                                  "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
                                  "ffn_gate_inp_shexp.weight"})
                need.push_back(b + s);
        }
        for (const std::string& n : need)
            if (!w(n)) {
                err = "the GGUF has no " + n;
                return false;
            }
        return true;
    }
    for (int l = 0; l < g.n_layers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        for (const char* s : {"attn_norm.weight", "ffn_norm.weight", "hc_attn_fn.weight", "hc_attn_base.weight",
                              "hc_attn_scale.weight", "hc_ffn_fn.weight", "hc_ffn_base.weight", "hc_ffn_scale.weight"})
            need.push_back(b + s);
        if (g.recurrent[(size_t) l]) {
            for (const char* s : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "ssm_conv1d_q.weight",
                                  "ssm_conv1d_k.weight", "ssm_conv1d_v.weight", "ssm_f_a.weight", "ssm_f_b.weight",
                                  "ssm_beta.weight", "ssm_a", "ssm_dt.bias", "ssm_g_a.weight", "ssm_g_b.weight",
                                  "ssm_norm.weight", "attn_output.weight"})
                need.push_back(b + s);
        } else {
            for (const char* s : {"attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight",
                                  "attn_kv_a_mqa.weight", "attn_kv_a_norm.weight", "attn_k_b.weight",
                                  "attn_v_b.weight", "attn_output.weight", "indexer.attn_k.weight",
                                  "indexer.k_norm.weight", "indexer.k_norm.bias", "indexer.attn_q_b.weight",
                                  "indexer.proj.weight", "indexer_compressor_gate.weight",
                                  "indexer_compressor_ape.weight"})
                need.push_back(b + s);
        }
        if (l < g.n_dense_lead) {
            for (const char* s : {"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) need.push_back(b + s);
        } else {
            for (const char* s : {"ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_gate_shexp.weight",
                                  "ffn_up_shexp.weight", "ffn_down_shexp.weight"})
                need.push_back(b + s);
        }
    }
    if (g.mtp) {   // the NextN block: a DSA layer with its own MoE, fed by the trunk's hidden state
        const std::string b = "blk." + std::to_string(g.n_layers) + ".";
        for (const char* s : {"nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight", "attn_norm.weight",
                              "ffn_norm.weight", "attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight",
                              "attn_kv_a_mqa.weight", "attn_kv_a_norm.weight", "attn_k_b.weight", "attn_v_b.weight",
                              "attn_output.weight", "indexer.attn_k.weight", "indexer.k_norm.weight",
                              "indexer.k_norm.bias", "indexer.attn_q_b.weight", "indexer.proj.weight",
                              "indexer_compressor_gate.weight", "indexer_compressor_ape.weight", "ffn_gate_inp.weight",
                              "exp_probs_b.bias", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"})
            need.push_back(b + s);
        if (g.recurrent[(size_t) g.n_layers]) {
            err = "the NextN block is not an attention layer";
            return false;
        }
    }
    for (const std::string& n : need)
        if (!w(n)) {
            err = "the GGUF has no " + n;
            return false;
        }
    return true;
}

bool GlmMetal::Impl::init_experts(std::string& err) {
    const int held = g.n_layers + (g.mtp ? 1 : 0);
    std::vector<std::vector<ExpertMatrix>> layers((size_t) held);
    exp_scales.assign((size_t) held * 2, {});
    size_t total = 0;
    for (int l = g.n_dense_lead; l < held; ++l) {
        int w = 0;
        for (const char* role : {"gate", "up", "down"}) {
            const std::string name = "blk." + std::to_string(l) + ".ffn_" + role + "_exps.weight";
            const auto it = loc.find(name);
            if (it == loc.end()) {
                err = "the GGUF has no " + name;
                return false;
            }
            const ggml_tensor* t = it->second.meta;
            if (t->ne[2] != g.n_expert) {
                err = name + " does not hold " + std::to_string(g.n_expert) + " experts";
                return false;
            }
            ExpertMatrix m;
            m.fd = it->second.fd;
            m.offset = it->second.offset;
            m.expert_bytes = (size_t) t->nb[2];
            m.type = (int) t->type;
            m.src_type = (int) t->type;
            m.ne0 = t->ne[0];
            m.ne1 = t->ne[1];
            if (w < 2 && t->type == GGML_TYPE_NVFP4) {
                // NVFP4 experts convert to Q4_K in the pool, each expert's .scale sidecar value folded in
                // (the CUDA staging conversion in expert_source.cpp, here at stream time).
                m.type = GGML_TYPE_Q4_K;
                const std::string sname =
                    name.substr(0, name.size() - 7) + ".scale";   // blk.<l>.ffn_<role>_exps.scale
                const auto sit = loc.find(sname);
                if (sit == loc.end() || !sit->second.meta) {
                    err = name + ": NVFP4 experts without their .scale sidecar (cannot fold their scales)";
                    return false;
                }
                const int64_t n_scales = ggml_nelements(sit->second.meta);
                std::vector<float> vals((size_t) std::max<int64_t>(n_scales, 1));
                if (plat::file_pread(sit->second.fd, vals.data(), vals.size() * sizeof(float),
                                     sit->second.offset) != (int64_t) (vals.size() * sizeof(float))) {
                    err = name + ": cannot read its .scale sidecar";
                    return false;
                }
                if (n_scales == 1) vals.assign((size_t) g.n_expert, vals[0]);
                if ((int64_t) vals.size() != g.n_expert) {
                    err = name + ": .scale sidecar has " + std::to_string(vals.size()) + " values, expected 1 or " +
                          std::to_string(g.n_expert);
                    return false;
                }
                exp_scales[(size_t) l * 2 + (size_t) w] = std::move(vals);
            }
            if (!gpu_dev) {
                // grid IQ types in the file, their streaming types in a CPU pool: converted at stream time
                // (expert_pool.cpp); a GPU pool keeps the file's types (ggml-cuda reads them).
                // MNTQ_IQ_REPACK=0 keeps them all; MNTQ_IQ1S_T=0 keeps IQ1_S.
                const char* off = std::getenv("MNTQ_IQ_REPACK");
#if 0   // the IQ*_T streaming types left ggml (current llama.cpp): repack stays off, file types are kept
        // (== MNTQ_IQ_REPACK=0).  Re-enable when ggml carries the streaming types again.
                if (!off || off[0] != '0') {
                    switch (t->type) {
                        case GGML_TYPE_IQ1_S: {
                            const char* v = std::getenv("MNTQ_IQ1S_T");
                            if (!v || v[0] != '0') m.type = GGML_TYPE_IQ1_S_T;
                            break;
                        }
                        case GGML_TYPE_IQ2_XXS: m.type = GGML_TYPE_IQ2_XXS_T; break;
                        case GGML_TYPE_IQ2_XS:  m.type = GGML_TYPE_IQ2_XS_T;  break;
                        case GGML_TYPE_IQ1_M:   m.type = GGML_TYPE_IQ1_M_T;   break;
                        default: break;
                    }
                }
#endif
            }
            layers[(size_t) l].push_back(m);
            total += (size_t) ggml_row_size((ggml_type) m.type, m.ne0) * (size_t) m.ne1 * (size_t) g.n_expert;   // the pool's bytes (a converted type may be larger)
            ++w;
        }
    }
    for (int l = g.n_dense_lead; l < held; ++l)   // the scale pointers, taken once the storage is final
        for (int w = 0; w < 2 && w < (int) layers[(size_t) l].size(); ++w)
            if (layers[(size_t) l][(size_t) w].src_type == GGML_TYPE_NVFP4)
                layers[(size_t) l][(size_t) w].scales =
                    exp_scales[(size_t) l * 2 + (size_t) w].data();
    size_t budget = o.expert_budget, cap = budget;
    if (budget == 0) {
        // Where the pool lives decides what it must leave free.  In unified memory (Apple silicon, an integrated GPU)
        // it shares every byte with the OS and every other program, and a pool past what is free gets compressed or
        // swapped - a graph that reads it then stalls for seconds (measured: 20-57 s) instead of 10 ms; there the
        // headroom is large, MNTQ_GLM_RAM_HEADROOM_GB (default 6).  In a discrete card's VRAM the pool owns its
        // memory and only the card's driver and the graph's own buffers must fit beside it, so a small headroom
        // (default 1.5 GB) leaves the rest of the VRAM to the experts: the fixed 6 GB there cut an 8.6 GB card's pool
        // to 1 GB (measured 10.2 tok/s, 57% of routed experts resident) where 4 GB holds 85% and runs at 20 tok/s.
        ggml_backend_dev_props props{};
        bool card_local = false;
        if (gpu_dev) {
            ggml_backend_dev_get_props(gpu_dev, &props);
            card_local = card_local_memory(gpu_dev, props);
        }
        const char* hv = std::getenv("MNTQ_GLM_RAM_HEADROOM_GB");
        const double head_gb = hv && *hv ? std::atof(hv) : (card_local ? 1.5 : 6.0);
        const size_t head = (size_t) (head_gb * (double) (1ull << 30));
        // what may be kept resident, less the dense weights, the state and that headroom: the GPU's VRAM, or this
        // machine's whole RAM for the CPU backend - sized from the TOTAL, not from what is free now, because the OS
        // reclaims its cache for the pages a program writes.  Sizing from free memory would leave the pool short of
        // the expert set on a machine that holds it, and the graph is cut at every router unless EVERY expert has a
        // slot (15 graphs vs 615: measured 20.9 tok/s vs 7.5 on an i7-12700K with a 21.2 GB model in 32 GB).
        const size_t working = gpu_dev ? props.memory_total : plat::total_memory();
        // what is free NOW, in the pool's own memory: the card's VRAM when the pool lives there, else this machine's
        const size_t avail_now = card_local ? props.memory_free : free_memory();
        const size_t reserve = st.dense_bytes + st.state_bytes + head;
        budget = working > reserve ? working - reserve : (size_t) 1 << 30;
        cap = budget;   // what the pool may grow to as memory frees up (GlmMetal::grow_pool)
        // a pool that cannot hold the whole expert set streams instead, and then it must stay within what is free
        // now: a streaming pool that oversubscribes would swap and stall all the same.  On a card the headroom above
        // is already a margin of the card's whole memory - what is free now is the ceiling as it stands, and taking
        // the headroom out again would count it twice (measured: it held the pool at 3.3 GB where 4.2 runs at 18 vs
        // 10 tok/s).  In unified memory the headroom is what every other program shares, so it comes out of what is
        // free now as well.
        if (total > budget) {
            const size_t fits = card_local ? avail_now : (avail_now > head ? avail_now - head : 0);
            if (fits < budget) {
                std::fprintf(stderr, MNTQ_EXE_NAME ": %.1f GB free now (headroom %.1f GB): the expert pool takes %.1f GB, not %.1f\n",
                             avail_now / 1e9, head_gb, fits / 1e9, budget / 1e9);
                budget = std::max(fits, (size_t) 1 << 30);
            }
        }
    }
    const int min_slots = g.n_expert + g.n_expert_used;   // one slice may touch every expert of a layer
    // The host cache of the experts the pool evicts (--expert-ram-gb): a pool miss is then a memory copy, not an
    // SSD read.  Off unless asked for - measured on an 8.6 GB card it does not help: a streaming pool's io is bound
    // by the copy into VRAM (~9.5 GB at ~3.5 GB/s), not by the SSD read the cache removes (9.49 -> 2.03 GB left io
    // and tok/s unchanged), so it only adds the second copy a miss then pays.
    if (!pool.init(layers, g.n_expert, min_slots, std::min(budget, total), std::min(cap, total), o.pool_slots,
                   o.expert_ram_bytes, gpu_dev, o.io_threads, err))
        return false;
    // the learned profile when there is one, else the shipped one: the pool starts with their first experts
    for (const std::string& path : {o.expert_profile_save, o.expert_profile}) {
        if (path.empty() || !ranked.empty()) continue;
        // STRP v1 (tools/make_profile.py): magic, version, layers, experts, slots, n, then n (u16 layer, u16 expert)
        if (FILE* f = std::fopen(path.c_str(), "rb")) {
            char magic[4] = {};
            uint32_t h[5] = {};
            if (std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "STRP", 4) == 0 && std::fread(h, 4, 5, f) == 5 &&
                h[0] == 1 && (int) h[2] == g.n_expert && h[4] <= (uint32_t) (h[1] * h[2])) {
                std::vector<uint16_t> pairs((size_t) h[4] * 2);
                if (std::fread(pairs.data(), 2, pairs.size(), f) == pairs.size())
                    for (size_t i = 0; i < pairs.size(); i += 2) ranked.push_back({pairs[i], pairs[i + 1]});
            }
            std::fclose(f);
            if (ranked.empty())
                std::fprintf(stderr, MNTQ_EXE_NAME ": %s is not a GLM expert profile, skipped\n", path.c_str());
        }
    }
    if (!ranked.empty() && !pool.all_resident() && !pool.warm(ranked, err)) return false;
    st.pool_slots = pool.slots_total();
    st.pool_bytes = pool.bytes();
    st.experts_all_resident = pool.all_resident();
    return true;
}

bool GlmMetal::Impl::init_state(std::string& err) {
    if (g.arch == GlmGeometry::Arch::Qwen4) {
        const int held = g.n_layers + (g.mtp ? 1 : 0);
        const int64_t hc_dim = (int64_t) g.hc * g.n_embd;
        const int64_t hist = (int64_t) (g.ple_conv - 1) * g.ple_ngram;
        ggml_init_params ip{ggml_tensor_overhead() * (size_t) (held * 10 + 24), nullptr, true};
        sctx = ggml_init(ip);
        ls.assign((size_t) held, LayerState{});
        for (int l = 0; l < held; ++l) {
            LayerState& s = ls[(size_t) l];
            if (g.recurrent[(size_t) l]) {
                s.conv = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, g.d_conv - 1, g.gdn_conv_channels, 1);
                s.ssm = ggml_new_tensor_4d(sctx, GGML_TYPE_F32, g.gdn_head_dim, g.gdn_head_dim, g.gdn_v_heads, 1);
                s.conv_snap = ggml_dup_tensor(sctx, s.conv);
                s.ssm_snap = ggml_dup_tensor(sctx, s.ssm);
                if (o.max_window > 0) {   // a verify window's per-row states (accept's rollback reads them)
                    s.conv_win = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, g.d_conv - 1 + o.max_window,
                                                    g.gdn_conv_channels, 1);
                    s.ssm_win = ggml_new_tensor_2d(sctx, GGML_TYPE_F32,
                                                   (int64_t) g.gdn_head_dim * g.gdn_head_dim * g.gdn_v_heads,
                                                   o.max_window);
                }
            } else {
                // dense attention until the block indexer lands: every cached cell is attended
                s.k_cache = ggml_new_tensor_3d(sctx, GGML_TYPE_F16, g.n_embd_head, g.n_head_kv, n_ctx);
                s.v_cache = ggml_new_tensor_3d(sctx, GGML_TYPE_F16, g.n_embd_head, g.n_head_kv, n_ctx);
            }
            if (l == g.ple_layer) {
                s.ple_hist = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, hc_dim, hist);
                s.ple_hist_snap = ggml_dup_tensor(sctx, s.ple_hist);
                if (o.max_window > 0)   // a verify window's per-row histories (accept's rollback reads them)
                    s.ple_hist_win = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, hc_dim, hist, o.max_window);
            }
        }
        const int64_t U = o.n_ubatch;
        c_x = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, g.n_embd, U);
        c_w = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, 1, g.n_expert_used, U);
        c_shexp = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, g.n_embd, U);
        c_qadd = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, g.n_embd, U);
        // with MTP the carried hidden is the flat residual (hc streams) the NextN pairing reads; else the mixed stream
        hid = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, g.mtp ? (int64_t) g.hc * g.n_embd : g.n_embd,
                                 std::max(o.max_window, 1));
        sbuf = ggml_backend_alloc_ctx_tensors_from_buft(sctx, ggml_backend_cpu_buffer_type());
        if (!sbuf) {
            err = "cannot allocate the Qwen4 state for " + std::to_string(n_ctx) + " tokens";
            return false;
        }
        st.state_bytes = ggml_backend_buffer_get_size(sbuf);
        return true;
    }
    const int held0 = g.n_layers + (g.mtp ? 1 : 0);
    if (g.arch == GlmGeometry::Arch::Qwen) {
        ggml_init_params qip{ggml_tensor_overhead() * (size_t) ((held0 + 1) * 8 + 16), nullptr, true};
        sctx = ggml_init(qip);
        ls.assign((size_t) held0, LayerState{});
        int n_full = 0, n_rec = 0;
        for (int l = 0; l < held0; ++l) {
            LayerState& s = ls[(size_t) l];
            if (g.recurrent[(size_t) l]) {
                s.conv = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, g.d_conv - 1, g.gdn_conv_channels, 1);
                s.ssm = ggml_new_tensor_4d(sctx, GGML_TYPE_F32, g.gdn_head_dim, g.gdn_head_dim, g.gdn_v_heads, 1);
                s.conv_snap = ggml_dup_tensor(sctx, s.conv);
                s.ssm_snap = ggml_dup_tensor(sctx, s.ssm);
                if (o.max_window > 0) {
                    s.conv_win = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, g.d_conv - 1 + o.max_window,
                                                    g.gdn_conv_channels, 1);
                    s.ssm_win = ggml_new_tensor_2d(sctx, GGML_TYPE_F32,
                                                   (int64_t) g.gdn_head_dim * g.gdn_head_dim * g.gdn_v_heads,
                                                   o.max_window);
                }
                ++n_rec;
            } else {
                s.k_cache = ggml_new_tensor_3d(sctx, GGML_TYPE_F16, g.n_embd_head, g.n_head_kv, n_ctx);
                s.v_cache = ggml_new_tensor_3d(sctx, GGML_TYPE_F16, g.n_embd_head, g.n_head_kv, n_ctx);
                ++n_full;
            }
        }
        const int64_t U = o.n_ubatch;
        c_x = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, g.n_embd, U);
        c_w = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, 1, g.n_expert_used, U);
        c_shexp = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, g.n_embd, U);
        c_qadd = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, g.n_embd, U);
        hid = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, g.n_embd, std::max(o.max_window, 1));
        c_mres = ggml_new_tensor_1d(sctx, GGML_TYPE_F32, g.n_embd);
        ggml_backend_buffer_type_t qbt =
            gpu_dev ? ggml_backend_dev_buffer_type(gpu_dev) : ggml_backend_cpu_buffer_type();
        sbuf = ggml_backend_alloc_ctx_tensors_from_buft(sctx, qbt);
        if (!sbuf) {
            err = "cannot allocate the KV cache and state for " + std::to_string(n_ctx) + " tokens";
            return false;
        }
        st.state_bytes = ggml_backend_buffer_get_size(sbuf);
        (void) n_full;
        (void) n_rec;
        return true;
    }
    const int kp = g.idx_kpool;
    const int64_t n_pools = n_ctx / kp + 1;
    ggml_init_params ip{ggml_tensor_overhead() * (size_t) ((g.n_layers + 1) * 9 + 16), nullptr, true};
    sctx = ggml_init(ip);
    const int held = g.n_layers + (g.mtp ? 1 : 0);
    ls.assign((size_t) held, LayerState{});
    const int64_t d_inner = (int64_t) g.kda_head_dim * g.n_head;
    for (int l = 0; l < held; ++l) {
        LayerState& s = ls[(size_t) l];
        if (g.recurrent[(size_t) l]) {
            s.conv = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, g.d_conv - 1, d_inner, 3);
            s.ssm = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, g.kda_head_dim, g.kda_head_dim, g.n_head);
            s.conv_snap = ggml_dup_tensor(sctx, s.conv);
            s.ssm_snap = ggml_dup_tensor(sctx, s.ssm);
            if (o.max_window > 0) {
                s.conv_win = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, g.d_conv - 1 + o.max_window, d_inner, 3);
                s.ssm_win = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, (int64_t) g.kda_head_dim * g.kda_head_dim * g.n_head,
                                               o.max_window);
            }
        } else {
            // dsa_mm on the GPU rounds the gathered latent to half in mul_mm's tiles anyway: keeping it in F16 loses
            // nothing more and halves the gather and its transpose (the CPU oracle keeps F32)
            const bool lat16 = o.kv_f16 || (o.dsa_mm && gpu_dev && !o.kv_f32);
            s.lat = ggml_new_tensor_2d(sctx, lat16 ? GGML_TYPE_F16 : GGML_TYPE_F32, g.kv_lora, n_ctx + 1);
            s.ikg = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, 2 * g.idx_key, n_ctx);
            s.pooled = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, g.idx_key, n_pools);
        }
    }
    pool_tab = ggml_new_tensor_2d(sctx, GGML_TYPE_I32, kp, n_pools);
    const int64_t U = o.n_ubatch;
    c_res = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, g.n_embd, g.hc, U);
    c_post = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, g.hc, U);
    c_comb = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, g.hc, g.hc, U);
    c_x = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, g.n_embd, U);
    c_w = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, 1, g.n_expert_used, U);
    c_shexp = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, g.n_embd, U);
    hid = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, g.n_embd, std::max(o.max_window, 1));
    c_mres = ggml_new_tensor_1d(sctx, GGML_TYPE_F32, g.n_embd);
    ggml_backend_buffer_type_t bt =
        gpu_dev ? ggml_backend_dev_buffer_type(gpu_dev) : ggml_backend_cpu_buffer_type();
    sbuf = ggml_backend_alloc_ctx_tensors_from_buft(sctx, bt);
    if (!sbuf) {
        err = "cannot allocate the KV cache and state for " + std::to_string(n_ctx) + " tokens";
        return false;
    }
    st.state_bytes = ggml_backend_buffer_get_size(sbuf);
    std::vector<int32_t> tab((size_t) (kp * n_pools));
    for (size_t i = 0; i < tab.size(); ++i) tab[i] = (int32_t) i;   // pool p = cells p*kp .. p*kp+kp-1
    ggml_backend_tensor_set(pool_tab, tab.data(), 0, tab.size() * sizeof(int32_t));
    return true;
}

bool GlmMetal::Impl::embed(const int32_t* tok, int n, std::vector<float>& out, std::string& err) const {
    if (!embed_raw(tok, n, out, err)) return false;
    for (size_t k = 0; k < img_pos.size(); ++k)   // an image's rows in place of its <|image|> tokens' embeddings
        if (img_pos[k] >= pos && img_pos[k] < pos + n)
            std::memcpy(out.data() + (size_t) (img_pos[k] - pos) * g.n_embd, img_rows.data() + k * (size_t) g.n_embd,
                        sizeof(float) * (size_t) g.n_embd);
    return true;
}

bool GlmMetal::Impl::embed_raw(const int32_t* tok, int n, std::vector<float>& out, std::string& err) const {
    const ggml_tensor* t = embd.meta;
    const size_t row = (size_t) t->nb[1];
    const auto* tr = ggml_get_type_traits(t->type);
    std::vector<uint8_t> buf(row);
    out.resize((size_t) n * g.n_embd);
    for (int i = 0; i < n; ++i) {
        if (tok[i] < 0 || tok[i] >= g.n_vocab) {
            err = "token id " + std::to_string(tok[i]) + " is outside the vocabulary";
            return false;
        }
        if (plat::file_pread(embd.fd, buf.data(), row, embd.offset + (uint64_t) tok[i] * row) != (int64_t) row) {
            err = "cannot read the token embedding";
            return false;
        }
        if (t->type == GGML_TYPE_F32)
            std::memcpy(out.data() + (size_t) i * g.n_embd, buf.data(), row);
        else
            tr->to_float(buf.data(), out.data() + (size_t) i * g.n_embd, g.n_embd);
    }
    return true;
}

}  // namespace mntq::metal

// src/core/mtp.cpp - see include/strata/core/mtp.hpp.
#include "strata/core/mtp.hpp"
#include "strata/core/on_device.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/dequant_bf16.hpp"

#include "strata/core/native_head.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <sstream>
#include <vector>

namespace strata::core {
namespace {

constexpr float EPS = 1e-6f;
constexpr int GGML_Q8_0 = 8;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

// FP16 -> FP32 by bit math (this file is host-compiled; the device dequantizers cover the quantized types, the
// plain F32/F16/BF16 sources of the small tensors are converted here).
float half_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const int exp = (h >> 10) & 0x1f;
    uint32_t frac = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {   // subnormal: normalize
            int e = -1;
            do { frac <<= 1; ++e; } while ((frac & 0x400u) == 0);
            frac &= 0x3ffu;
            bits = sign | ((uint32_t) (127 - 15 - e) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | (0xffu << 23) | (frac << 13);
    } else {
        bits = sign | ((uint32_t) (exp + 112) << 23) | (frac << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}
uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
bool ends_with_ci(const std::string& s, const char* suf) {
    const size_t n = std::strlen(suf);
    if (s.size() < n) return false;
    for (size_t i = 0; i < n; ++i) {
        char a = s[s.size() - n + i], b = suf[i];
        if (a >= 'A' && a <= 'Z') a = (char) (a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = (char) (b - 'A' + 'a');
        if (a != b) return false;
    }
    return true;
}

bool mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

strata::kernels::QsaShapes shapes_of(const ModelGeometry& g) {
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    // The plain-residual architecture (`qwen35moe`) has no DSA indexer: its selection is the identity over every
    // stored cell, which is what `qsa_set_indexer_free` says (`idx_block = 1`, `idx_top_k = kTopkMaxCells`).
    // `verify.cpp`'s `shapes_of` does the same, so the drafter's gather agrees with the decode path's.
    if (g.arch == ModelArch::Qwen35Moe) strata::kernels::qsa_set_indexer_free(s);
    return s;
}

// 64-bit seek/tell on a `FILE*`: `fseek`/`ftell` take a 32-bit `long` on Windows and would wrap past 2 GiB.
#if defined(_WIN32)
#define STRATA_FILE_SEEK64(f, o, w) _fseeki64((f), (long long) (o), (w))
#define STRATA_FILE_TELL64(f) _ftelli64(f)
#else
#define STRATA_FILE_SEEK64(f, o, w) fseeko((f), (off_t) (o), (w))
#define STRATA_FILE_TELL64(f) ftello(f)
#endif

bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    // Loader fix (0.1.15+loaderfix.2): `ifstream::read` reaches the disk as 4095-byte reads on MSVC - the same
    // split `load_experts_ranges` had - so the drafter's 111 MiB dense blob paid 4 KiB per operation on a cold
    // start.  `fread` passes a request bigger than the stream buffer straight to `ReadFile()`.
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    // A `FILE*` has no destructor and the short-read path below returns early: the guard closes on every path.
    struct Closer {
        FILE* f;
        ~Closer() { if (f != nullptr) std::fclose(f); }
    } closer{f};
    if (STRATA_FILE_SEEK64(f, 0, SEEK_END) != 0) return false;
    const long long n = (long long) STRATA_FILE_TELL64(f);
    if (n < 0 || STRATA_FILE_SEEK64(f, 0, SEEK_SET) != 0) return false;
    out.resize((size_t) n);
    return n == 0 || std::fread(out.data(), 1, (size_t) n, f) == (size_t) n;
}

}  // namespace

MtpDrafter::~MtpDrafter() {
    if (cs_) cudaStreamSynchronize(cs_);
    for (auto& e : prefill_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : prefill_dev_exec_) if (e) cudaGraphExecDestroy(e);
    if (pf_dev_) cudaFree(pf_dev_);
    for (auto& e : round_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : step_exec_) if (e) cudaGraphExecDestroy(e);
    if (cs_) cudaStreamDestroy(cs_);
    for (auto& t : tensors_) if (t.dev) cudaFree(t.dev);
    if (dense_) cudaFree(dense_);
    if (experts_ && !experts_arena_.ok()) cudaFree(experts_);
    experts_arena_.close();
    if (state_arena_) cudaFree(state_arena_);
    if (arena_) cudaFree(arena_);
    if (head_logits_) cudaFree(head_logits_);
    if (dhead_) cudaFree(dhead_);
    if (dvocab_) cudaFree(dvocab_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_row_, h_out_, h_prob_};
    for (void* h : hosts) if (h) cudaFreeHost(h);
}

const float* MtpDrafter::f32(const char* name) const {
    for (const auto& t : tensors_)
        if (t.name == name && t.kind == "f32") return t.dev ? (const float*) t.dev : (const float*) (dense_ + t.off);
    return nullptr;
}
const uint16_t* MtpDrafter::bf16(const char* name) const {
    for (const auto& t : tensors_)
        if (t.name == name && t.kind == "bf16") return t.dev ? (const uint16_t*) t.dev : (const uint16_t*) (dense_ + t.off);
    return nullptr;
}
const void* MtpDrafter::q8(const char* name) const {
    for (const auto& t : tensors_)
        if (t.name == name && t.kind == "q8_0") return t.dev ? (const void*) t.dev : (const void*) (dense_ + t.off);
    return nullptr;
}
int MtpDrafter::ttype(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name) return t.ggml_type;
    return GGML_Q8_0;
}

bool MtpDrafter::lend_experts(uint64_t bytes, uint64_t& given, std::string& err) {
    given = 0;
    if (!experts_arena_.ok()) { err = "the draft layer's experts are one allocation here"; return false; }
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    uint64_t from = 0;
    return experts_arena_.lend_tail(bytes, 0, from, given, err);
}

bool MtpDrafter::reclaim_experts(std::string& err) {
    if (!experts_arena_.lent()) return true;
    const OnDevice on_device(device_);
    const uint64_t from = experts_arena_.lent_from();
    if (!experts_arena_.reclaim_tail(err)) return false;
    // the lent part's bytes are gone: read again from the file they came from (the same bytes as at load)
    FILE* f = std::fopen((rt_dir_ + "/experts.bin").c_str(), "rb");
    bool ok = f != nullptr;
    if (ok && from < experts_bytes_) {
#if defined(_WIN32)
        ok = _fseeki64(f, (long long) from, SEEK_SET) == 0;
#else
        ok = fseeko(f, (off_t) from, SEEK_SET) == 0;
#endif
        std::vector<uint8_t> chunk(64u << 20);
        for (uint64_t off = from; ok && off < experts_bytes_;) {
            const uint64_t n = std::min<uint64_t>(chunk.size(), experts_bytes_ - off);
            ok = std::fread(chunk.data(), 1, (size_t) n, f) == (size_t) n &&
                 cudaMemcpy(experts_ + off, chunk.data(), n, cudaMemcpyHostToDevice) == cudaSuccess;
            off += n;
        }
    }
    if (f != nullptr) std::fclose(f);
    if (!ok) {
        err = "the draft layer's experts could not be read again from " + rt_dir_ + "/experts.bin";
        return false;
    }
    return true;
}

// ---- the direct-GGUF load: blk.<last> read as it shipped, no converted pack on disk --------------------------
// The routed experts keep the block's own GGUF blocks (the layout `native_expert_layout` describes, gathered
// expert by expert into one VRAM arena); the large projections keep their shipped type and go through the typed
// MMVQ; only the small BF16/F32 tensors are converted at load (the device dequantizers for quantized sources,
// host conversion for F32/F16/BF16 ones).  `eh_proj` arrives as one (H, 2H) tensor: its two halves are row
// slices of the raw blocks.  The hyper-connection down/inject pair arrives either split (canonical files) or
// combined in one (low_rank + hc) rows tensor (q4_lite files) - split here.  Drafts are verified by the model
// itself, so a direct-load mistake costs acceptance, never correctness of the emitted tokens.
bool MtpDrafter::load_gguf_direct(const std::string& path, const ModelGeometry& g, std::string& err) {
    using namespace strata::kernels;
    try {
        const GgufFile f(path);
        const MetaValue* arch_m = f.get("general.architecture");
        if (!arch_m) { err = "mtp: " + path + " has no general.architecture"; return false; }
        const std::string arch = arch_m->s;
        auto meta_i = [&](const std::string& key) -> int64_t {
            const MetaValue* m = f.get(key);
            return m ? (int64_t) m->num() : -1;
        };
        const int64_t blocks = meta_i(arch + ".block_count"), nextn = meta_i(arch + ".nextn_predict_layers");
        if (blocks < 1 || nextn < 1) { err = "mtp: " + path + " carries no NextN block (no drafter to load)"; return false; }
        const std::string b = std::to_string(blocks - nextn);
        const int64_t H = meta_i(arch + ".embedding_length") > 0 ? meta_i(arch + ".embedding_length") : g.n_embd;
        const int64_t FF = meta_i(arch + ".expert_feed_forward_length") > 0 ? meta_i(arch + ".expert_feed_forward_length")
                     : (meta_i(arch + ".feed_forward_length") > 0 ? meta_i(arch + ".feed_forward_length") : g.n_ff);
        const int64_t NE = meta_i(arch + ".expert_count") > 0 ? meta_i(arch + ".expert_count") : g.n_expert;
        auto T = [&](const std::string& suffix) -> const TensorInfo* { return f.find("blk." + b + "." + suffix); };
        auto need = [&](const std::string& suffix) -> const TensorInfo* {
            const TensorInfo* t = T(suffix);
            if (!t) throw std::runtime_error("blk." + b + "." + suffix + " is missing");
            return t;
        };
        uint64_t dense_off = 0;
        auto upload = [&](const void* src, size_t bytes) -> uint8_t* {
            uint8_t* p = nullptr;
            if (cudaMalloc(&p, bytes) != cudaSuccess || cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                throw std::runtime_error("mtp: a drafter allocation failed");
            vram_ += bytes;
            return p;
        };
        auto reg = [&](const char* name, const char* kind, int type, uint8_t* dev, uint64_t bytes, int64_t rows, int64_t cols) {
            Tensor t;
            t.name = name; t.kind = kind; t.rows = rows; t.cols = cols; t.off = dense_off; t.bytes = bytes;
            t.ggml_type = type; t.dev = dev;
            dense_off += (bytes + 255) & ~255ull;
            tensors_.push_back(std::move(t));
        };
        auto row_bytes = [&](const TensorInfo& t) -> uint64_t {
            int be = 0, bb = 0;
            if (!block_geometry(t.type, be, bb) || be == 0) throw std::runtime_error(t.name + ": unknown block type " + std::to_string(t.type));
            return (t.shape[0] / (uint64_t) be) * (uint64_t) bb;
        };
        // raw bytes of rows [row0, row0+rows), columns [col0, col0+cols) elems (whole blocks only), as shipped
        auto raw_slice = [&](const TensorInfo& t, int64_t row0, int64_t rows, int64_t col0, int64_t cols) {
            int be = 0, bb = 0;
            if (!block_geometry(t.type, be, bb)) throw std::runtime_error(t.name + ": unknown block type");
            const uint64_t rb = row_bytes(t), sb = (uint64_t) (cols / be) * (uint64_t) bb, co = (uint64_t) (col0 / be) * (uint64_t) bb;
            std::vector<uint8_t> out((size_t) rows * (size_t) sb);
            for (int64_t r = 0; r < rows; ++r)
                std::memcpy(out.data() + (size_t) r * (size_t) sb, f.tensor_data(t) + (size_t) (row0 + r) * (size_t) rb + (size_t) co, (size_t) sb);
            return out;
        };
        auto whole_rows = [&](const TensorInfo& t) { return t.shape.size() > 1 ? (int64_t) t.shape[1] : 1; };
        auto whole_cols = [&](const TensorInfo& t) { return (int64_t) t.shape[0]; };
        // the small tensors, converted: F32/F16/BF16 on the host, everything else through the device dequantizer
        auto to_bf16 = [&](const TensorInfo& t, int64_t row0, int64_t rows) {
            const int64_t cols = whole_cols(t), n = rows * cols;
            std::vector<uint16_t> out((size_t) n);
            if (t.type == 0 || t.type == 1 || t.type == 30) {
                const size_t step = t.type == 0 ? 4 : 2;
                const uint8_t* d = f.tensor_data(t) + (size_t) row0 * (size_t) cols * step;
                for (int64_t i = 0; i < n; ++i) {
                    const uint8_t* p = d + (size_t) i * step;
                    const float v = t.type == 0 ? *(const float*) p
                        : t.type == 1 ? half_to_f32((uint16_t) (p[0] | (p[1] << 8)))
                                      : [&] { uint32_t u = (uint32_t) (p[0] | (p[1] << 8)) << 16; float fv; std::memcpy(&fv, &u, 4); return fv; }();
                    out[(size_t) i] = t.type == 30 ? (uint16_t) (p[0] | (p[1] << 8)) : f32_to_bf16_bits(v);
                }
                return out;
            }
            if (!dequant_bf16_supported((int) t.type)) throw std::runtime_error(t.name + ": type " + std::to_string(t.type) + " cannot be converted here (build the pack with tools/mtp_from_gguf.py and pass its directory)");
            uint8_t* raw = upload(f.tensor_data(t), (size_t) row_bytes(t) * (size_t) whole_rows(t));
            uint16_t* staged = nullptr;
            if (cudaMalloc((void**) &staged, (size_t) n * 2) != cudaSuccess) { cudaFree(raw); throw std::runtime_error("mtp: staging allocation failed"); }
            dequant_bf16((int) t.type, raw, row0, rows, cols, staged, nullptr);
            const cudaError_t e = cudaDeviceSynchronize();
            cudaMemcpy(out.data(), staged, (size_t) n * 2, cudaMemcpyDeviceToHost);
            cudaFree(staged);
            cudaFree(raw);
            vram_ -= row_bytes(t) * (size_t) whole_rows(t);   // the staging copies were never resident weight
            if (e != cudaSuccess) throw std::runtime_error(t.name + ": dequantize failed");
            return out;
        };
        auto to_f32 = [&](const TensorInfo& t) {
            const int64_t n = (int64_t) t.elements();
            std::vector<float> out((size_t) n);
            if (t.type == 0) {
                std::memcpy(out.data(), f.tensor_data(t), (size_t) n * 4);
                return out;
            }
            if (t.type == 1 || t.type == 30) {
                const uint8_t* d = f.tensor_data(t);
                for (int64_t i = 0; i < n; ++i) {
                    const uint8_t* p = d + (size_t) i * 2;
                    if (t.type == 1) out[(size_t) i] = half_to_f32((uint16_t) (p[0] | (p[1] << 8)));
                    else { uint32_t u = (uint32_t) (p[0] | (p[1] << 8)) << 16; std::memcpy(&out[(size_t) i], &u, 4); }
                }
                return out;
            }
            if (!dequant_bf16_supported((int) t.type)) throw std::runtime_error(t.name + ": type " + std::to_string(t.type) + " cannot be converted here (build the pack with tools/mtp_from_gguf.py and pass its directory)");
            uint8_t* raw = upload(f.tensor_data(t), (size_t) row_bytes(t) * (size_t) whole_rows(t));
            float* staged = nullptr;
            if (cudaMalloc((void**) &staged, (size_t) n * 4) != cudaSuccess) { cudaFree(raw); throw std::runtime_error("mtp: staging allocation failed"); }
            dequant_f32((int) t.type, raw, 0, whole_rows(t), whole_cols(t), staged, nullptr);
            const cudaError_t e = cudaDeviceSynchronize();
            cudaMemcpy(out.data(), staged, (size_t) n * 4, cudaMemcpyDeviceToHost);
            cudaFree(staged);
            cudaFree(raw);
            vram_ -= row_bytes(t) * (size_t) whole_rows(t);   // the staging copies were never resident weight
            if (e != cudaSuccess) throw std::runtime_error(t.name + ": dequantize failed");
            return out;
        };
        auto reg_mmvq = [&](const char* name, const TensorInfo& t) {
            if (!native_mmvq_supported((int) t.type))
                throw std::runtime_error(t.name + ": type " + std::to_string(t.type) + " has no MMVQ here (build the pack with tools/mtp_from_gguf.py and pass its directory)");
            auto bytes = raw_slice(t, 0, whole_rows(t), 0, whole_cols(t));
            reg(name, "q8_0", (int) t.type, upload(bytes.data(), bytes.size()), bytes.size(), whole_rows(t), whole_cols(t));
        };
        auto reg_bf16 = [&](const char* name, const TensorInfo& t, int64_t row0, int64_t rows) {
            auto v = to_bf16(t, row0, rows);
            reg(name, "bf16", (int) t.type, upload(v.data(), v.size() * 2), v.size() * 2, rows, whole_cols(t));
        };
        auto reg_f32 = [&](const char* name, const TensorInfo& t) {
            auto v = to_f32(t);
            reg(name, "f32", 0, upload(v.data(), v.size() * 4), v.size() * 4, whole_rows(t), whole_cols(t));
        };
        // ---- the row-sliced eh_proj halves and the shipped-type projections (MMVQ)
        {
            const TensorInfo& eh = *need("nextn.eh_proj.weight");
            const int64_t rows = whole_rows(eh), cols = whole_cols(eh);
            if (cols != 2 * H) throw std::runtime_error(eh.name + ": " + std::to_string(cols) + " inputs, expected 2 x " + std::to_string(H));
            if (!native_mmvq_supported((int) eh.type)) throw std::runtime_error(eh.name + ": type " + std::to_string(eh.type) + " has no MMVQ here (build the pack instead)");
            auto emb = raw_slice(eh, 0, rows, 0, H);
            auto hid = raw_slice(eh, 0, rows, H, H);
            reg("fc_embedding.weight", "q8_0", (int) eh.type, upload(emb.data(), emb.size()), emb.size(), rows, H);
            reg("fc_hidden.weight", "q8_0", (int) eh.type, upload(hid.data(), hid.size()), hid.size(), rows, H);
        }
        reg_mmvq("self_attn.q_proj.weight", *need("attn_q.weight"));
        reg_mmvq("self_attn.k_proj.weight", *need("attn_k.weight"));
        reg_mmvq("self_attn.v_proj.weight", *need("attn_v.weight"));
        reg_mmvq("self_attn.o_proj.weight", *need("attn_output.weight"));
        reg_mmvq("mlp.shared_expert.gate_proj.weight", *need("ffn_gate_shexp.weight"));
        reg_mmvq("mlp.shared_expert.up_proj.weight", *need("ffn_up_shexp.weight"));
        reg_mmvq("mlp.shared_expert.down_proj.weight", *need("ffn_down_shexp.weight"));
        // ---- the hyper-connection mixes (BF16) and the norms (F32)
        auto hc_mixes = [&](const char* which) {
            const std::string w = which;
            const std::string pre = std::string(w == "attn" ? "attn_hyper_connection" : "mlp_hyper_connection");
            if (const TensorInfo* dinj = T("hc_" + w + "_down_inject.weight")) {
                const int64_t rows_all = whole_rows(*dinj);
                const int64_t hc = meta_i(arch + ".hyper_connection.count") > 0 ? meta_i(arch + ".hyper_connection.count") : 4;
                const int64_t lr = meta_i(arch + ".hyper_connection.low_rank") > 0 ? meta_i(arch + ".hyper_connection.low_rank") : rows_all - hc;
                reg_bf16((pre + ".input_mix_weight_down.weight").c_str(), *dinj, 0, lr);
                reg_bf16((pre + ".block_inject_weight.weight").c_str(), *dinj, lr, hc);
            } else {
                reg_bf16((pre + ".input_mix_weight_down.weight").c_str(), *need("hc_" + w + "_down.weight"), 0, whole_rows(*need("hc_" + w + "_down.weight")));
                reg_bf16((pre + ".block_inject_weight.weight").c_str(), *need("hc_" + w + "_inject.weight"), 0, whole_rows(*need("hc_" + w + "_inject.weight")));
            }
            reg_bf16((pre + ".input_mix_weight_up.weight").c_str(), *need("hc_" + w + "_up.weight"), 0, whole_rows(*need("hc_" + w + "_up.weight")));
        };
        reg_f32("pre_fc_norm_embedding.weight", *need("nextn.enorm.weight"));
        reg_f32("pre_fc_norm_hidden.weight", *need("nextn.hnorm.weight"));
        reg_f32("self_attn.q_norm.weight", *need("attn_q_norm.weight"));
        reg_f32("self_attn.k_norm.weight", *need("attn_k_norm.weight"));
        if (T("hc_attn_norm.weight")) { hc_mixes("attn"); hc_mixes("ffn");
            reg_f32("attn_hyper_connection.hc_norm.weight", *need("hc_attn_norm.weight"));
            reg_f32("mlp_hyper_connection.hc_norm.weight", *need("hc_ffn_norm.weight"));
            reg_f32("hyper_connection_mixer.hc_norm.weight", *need("nextn.hc_head_norm.weight"));
            reg_bf16("hyper_connection_mixer.input_mix_weight_down.weight", *need("nextn.hc_head_down.weight"), 0, whole_rows(*need("nextn.hc_head_down.weight")));
            reg_bf16("hyper_connection_mixer.input_mix_weight_up.weight", *need("nextn.hc_head_up.weight"), 0, whole_rows(*need("nextn.hc_head_up.weight")));
        }
        if (T("attn_norm.weight")) {   // the plain-residual architecture's own norms (same names its pack carries)
            reg_f32("attn_norm.weight", *need("attn_norm.weight"));
            reg_f32("post_attention_norm.weight", *need("post_attention_norm.weight"));
            reg_f32("output_norm.weight", *need("nextn.shared_head_norm.weight"));
        }
        reg_bf16("mlp.gate.weight", *need("ffn_gate_inp.weight"), 0, whole_rows(*need("ffn_gate_inp.weight")));
        reg_bf16("mlp.shared_expert_gate.weight", *need("ffn_gate_inp_shexp.weight"), 0, 1);
        // ---- the routed experts: their own blocks, gathered expert by expert (native layout, no relayout)
        {
            const TensorInfo& gt = *need("ffn_gate_exps.weight");
            const TensorInfo& ut = *need("ffn_up_exps.weight");
            const TensorInfo& dt = *need("ffn_down_exps.weight");
            expert_gu_type_ = (int) gt.type;
            expert_up_type_ = (int) ut.type;
            expert_d_type_ = (int) dt.type;
            const NativeExpertLayout L = native_expert_layout(expert_gu_type_, expert_up_type_, expert_d_type_, H, FF);
            const uint64_t gu_row = row_bytes(gt), d_row = row_bytes(dt);
            if (L.bytes != 2 * (uint64_t) FF * gu_row + (uint64_t) H * d_row || L.gu_row != gu_row || L.d_row != d_row)
                throw std::runtime_error("the NextN experts' geometry does not match this build's kernels");
            const int64_t ne = gt.shape.size() > 2 ? (int64_t) gt.shape[2] : NE;
            std::vector<uint8_t> blob((size_t) ne * (size_t) L.bytes);
            for (int64_t e = 0; e < ne; ++e) {
                uint8_t* dst = blob.data() + (size_t) e * (size_t) L.bytes;
                std::memcpy(dst, f.tensor_data(gt) + (size_t) e * (size_t) FF * (size_t) gu_row, (size_t) FF * (size_t) gu_row);
                std::memcpy(dst + (size_t) FF * (size_t) gu_row, f.tensor_data(ut) + (size_t) e * (size_t) FF * (size_t) gu_row, (size_t) FF * (size_t) gu_row);
                std::memcpy(dst + 2 * (size_t) FF * (size_t) gu_row, f.tensor_data(dt) + (size_t) e * (size_t) H * (size_t) d_row, (size_t) H * (size_t) d_row);
            }
            experts_ = upload(blob.data(), blob.size());
            experts_bytes_ = blob.size();
            expert_blob_ = L.bytes;
            native_experts_ = true;
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
}

bool MtpDrafter::load(const std::string& rt_dir, const ModelGeometry& g, SessionState& ss, int max_t, std::string& err,
                      int64_t window) {
    cudaGetDevice(&device_);   // a layer split's last stage on another GPU: the drafter lives there
    g_ = &g;
    ss_ = &ss;
    max_t_ = max_t;
    rt_dir_ = rt_dir;
    // The plain-residual architecture (`qwen35moe`'s `blk.40`) differs in one storage decision - its experts keep
    // the block's OWN GGUF blocks - and in every derived buffer width: one residual stream, an identity selection.
    const bool plain = (g.arch == ModelArch::Qwen35Moe);
    if (max_t < 1 || max_t > strata::kernels::kVerifyMaxT) { err = "mtp: max_t out of range"; return false; }
    // Loader fix (0.1.15+loaderfix.2): the two reads below are the whole “drafter files” cost; reporting
    // them apart from the rest of the stage is what makes the next regression visible.
    const auto t_files = std::chrono::steady_clock::now();
    direct_gguf_ = ends_with_ci(rt_dir, ".gguf");
    if (direct_gguf_) {
        if (!load_gguf_direct(rt_dir, g, err)) return false;
    } else {
    // ---- the index and the dense weights
    {
        std::ifstream idx(rt_dir + "/dense.txt");
        if (!idx) { err = "mtp: cannot open " + rt_dir + "/dense.txt (run tools/mtp_from_gguf.py)"; return false; }
        std::string line;
        while (std::getline(idx, line)) {
            if (line.empty()) continue;
            std::istringstream is(line);
            Tensor t;
            is >> t.name >> t.kind >> t.rows >> t.cols >> t.off >> t.bytes;
            if (!is) { err = "mtp: malformed dense.txt line: " + line; return false; }
            tensors_.push_back(t);
        }
        std::vector<uint8_t> blob;
        if (!read_file(rt_dir + "/dense.bin", blob)) { err = "mtp: cannot read dense.bin"; return false; }
        const cudaError_t alloc = cudaMalloc((void**) &dense_, blob.size());
        if (alloc != cudaSuccess) {
            size_t free_bytes = 0, total_bytes = 0;
            const cudaError_t info = cudaMemGetInfo(&free_bytes, &total_bytes);
            err = "mtp: dense weights allocation failed (" + std::string(cudaGetErrorString(alloc)) +
                  "), requested " + std::to_string(blob.size() >> 20) + " MiB, CUDA0 free " +
                  (info == cudaSuccess ? std::to_string(free_bytes >> 20) + " MiB" : "unknown");
            return false;
        }
        cudaMemcpy(dense_, blob.data(), blob.size(), cudaMemcpyHostToDevice);
        vram_ += blob.size();
    }
    // ---- the routed experts, one blob each.  qwen4exp ships them as Q2_0 (`cpu::BLOB`); qwen35moe keeps the
    // block's OWN GGUF blocks, whose layout `experts.txt` names (`native_expert_layout`, the same description
    // `verify.cpp` builds from the pack's own `expert_layout()`).
    {
        uint64_t bytes = 0;
        if (plain) {
            std::ifstream et(rt_dir + "/experts.txt");
            if (!et) { err = "mtp: cannot open " + rt_dir + "/experts.txt (run tools/mtp_from_gguf.py)"; return false; }
            int64_t ne = 0, nff = 0;
            if (!(et >> expert_gu_type_ >> expert_up_type_ >> expert_d_type_ >> ne >> nff)) {
                // a v3 pack's experts.txt names one type for gate and up (gu_type d_type n_embd n_ff)
                et.clear();
                et.seekg(0);
                if (!(et >> expert_gu_type_ >> expert_d_type_ >> ne >> nff)) {
                    err = "mtp: malformed experts.txt (gu_type [up_type] d_type n_embd n_ff)";
                    return false;
                }
                expert_up_type_ = expert_gu_type_;
            }
            const strata::kernels::NativeExpertLayout E =
                strata::kernels::native_expert_layout(expert_gu_type_, expert_up_type_, expert_d_type_, ne, nff);
            if (E.bytes == 0) { err = "mtp: experts.txt names a block layout the grouped kernel cannot read"; return false; }
            expert_blob_ = E.bytes;
            bytes = E.bytes * (uint64_t) g.n_expert;
        } else {
            bytes = (uint64_t) g.n_expert * strata::kernels::cpu::BLOB;
        }
        // Loader fix (0.1.15+loaderfix.2): each 64 MiB read below reached the disk as ~16k 4095-byte reads under
        // MSVC's `basic_filebuf::xsgetn`, which is what made 675 MiB of drafter experts take minutes.
        FILE* f = std::fopen((rt_dir + "/experts.bin").c_str(), "rb");
        if (f == nullptr) { err = "mtp: cannot open experts.bin"; return false; }
        struct Closer {
            FILE* f;
            ~Closer() { if (f != nullptr) std::fclose(f); }
        } closer{f};
        // lendable (an on-demand vision encoder): mapped in pieces, else (no virtual memory API) one cudaMalloc
        std::string lerr;
        if (want_lend_ && experts_arena_.open(bytes, lerr)) experts_ = experts_arena_.data();
        else if (want_lend_)
            std::fprintf(stderr, "mntq mtp: the draft layer's experts cannot be mapped in pieces on this GPU (%s)\n",
                         lerr.c_str());
        if (experts_ == nullptr && cudaMalloc((void**) &experts_, bytes) != cudaSuccess) {
            experts_ = nullptr;
            err = "mtp: the draft layer's experts do not fit in VRAM (" + std::to_string(bytes >> 20) + " MiB)";
            return false;
        }
        experts_bytes_ = bytes;
        std::vector<uint8_t> chunk(64u << 20);
        for (uint64_t off = 0; off < bytes;) {
            const uint64_t n = std::min<uint64_t>(chunk.size(), bytes - off);
            if (std::fread(chunk.data(), 1, (size_t) n, f) != (size_t) n) { err = "mtp: experts.bin is truncated"; return false; }
            cudaMemcpy(experts_ + off, chunk.data(), n, cudaMemcpyHostToDevice);
            off += n;
        }
        vram_ += bytes;
    }
    }   // pack-dir load; the direct path filled the same tables from the GGUF above
    const char* required[] = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
                              "self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.shared_expert.gate_proj.weight",
                              "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"};
    for (const char* n : required) if (!q8(n)) { err = std::string("mtp: ") + n + " is missing (q8_0)"; return false; }

    // ---- the layer's own K/V (dense attention: no indexer state is read)
    const strata::kernels::QsaShapes s = shapes_of(g);
    const int64_t max_cells = ss.qsa_states[0].max_cells;
    // KV streaming: the drafter only reads its last `window` cells, so with streaming on its K/V is a ring of the
    // window (plus the cells a round writes ahead of its queries) over a host copy, refilled on a resume. The host copy
    // is pinned after the expert arena has pinned what it could: if it does not fit, the K/V stays whole in VRAM.
    int64_t ring = (window > 0 && window < max_cells) ? window + 4 * (int64_t) max_t + 64 : 0;
    // K8V4 never applies to the drafter: its own attention paths (below, and verify.cpp) handle whole formats
    // only, whatever ring shape it takes (0, a window, or the -1 fully-resident fallback).
    const bool kv_hybrid_was = qsa_kv_hybrid();
    const bool kv_int8_was = qsa_kv_int8();
    qsa_set_kv_hybrid(false);
    if (kv_hybrid_was) qsa_set_kv_int8(true);   // the drafter under --kv k8v4: plain INT8
    uint64_t sb = qsa_state_bytes(g, max_cells, false, ring);
    if (cudaMalloc(&state_arena_, sb) != cudaSuccess) { err = "mtp: the K/V state does not fit"; return false; }
    if (qsa_state_init(g, max_cells, state_arena_, st_, &ss.qsa_states[0], ring) == 0) {
        if (st_.kv_mode == 0) { err = "mtp: state init failed"; return false; }
        std::fprintf(stderr, "mntq mtp: no pinned RAM left for the draft layer's K/V copy; keeping it in VRAM\n");
        cudaGetLastError();
        cudaFree(state_arena_);
        st_ = QsaState{};
        ring = -1;   // fully resident
        sb = qsa_state_bytes(g, max_cells, false, ring);
        if (cudaMalloc(&state_arena_, sb) != cudaSuccess) { err = "mtp: the K/V state does not fit"; return false; }
        if (qsa_state_init(g, max_cells, state_arena_, st_, &ss.qsa_states[0], ring) == 0) { err = "mtp: state init failed"; return false; }
    }
    qsa_set_kv_int8(kv_int8_was);
    qsa_set_kv_hybrid(kv_hybrid_was);
    qsa_state_zero(st_, g, nullptr);
    cudaDeviceSynchronize();
    vram_ += sb;

    // ---- buffers
    window_ = (window > 0 && window < max_cells) ? window : 0;
    // The plain path's selection is the identity over EVERY stored cell (`qsa_set_indexer_free`), so its width is
    // `qsa_selection_width(kTopkMaxCells, s)` - and `topk_512_step` demands at least that many ids per row
    // (`verify.cpp:214-216`).  The qwen4exp path keeps its window-aligned dense-attention width.
    cap_ = plain ? strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s)
                 : (((window_ > 0 ? window_ : max_cells) + 63) / 64) * 64;
    // the batched split-K kernel's per-row scratch, needed on BOTH paths: its shared memory is a constant, where
    // the gather + `qsa_attend` window it replaces is sized from `max_ids` and overflows past ~25k cells
    attn_scratch_floats_ = (int64_t) strata::kernels::qsa_decode_attn_scratch_floats(cap_, s);
    if (plain) max_blocks_ = st_.max_cells / s.idx_block + 2;
    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, K = (uint64_t) ss.k;
    // the residual's STORAGE width: `hc` on qwen4exp, the single stream on the plain path (`hc == 0` there, so
    // `hc * n_embd` would size every buffer to zero bytes)
    const uint64_t HCS = (uint64_t) g.residual_streams(), HC = (uint64_t) g.hc;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t R2 = 2 * T;   // step/pos rows: T catch-up rows + up to T-2 chain steps
    bool ok = mapped(T * 4 + 64, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(R2 * 4 * 4 + 64, (void**) &h_step_, (void**) &m_step_) &&
              mapped(R2 * NH * 4 + 64, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped(64, (void**) &h_row_, (void**) &m_row_) &&
              mapped(T * 4 + 64, (void**) &h_out_, (void**) &m_out_) &&
              mapped(T * 4 + 64, (void**) &h_prob_, (void**) &m_prob_);
    if (!ok) { err = "mtp: mapped staging failed"; return false; }
    auto carve = [&](Bump& b) {
        tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(R2 * 4); pos_ = b.take<int32_t>(R2 * NH); row_ = b.take<int32_t>(4);
        if (!plain) ident_ = b.take<int32_t>(T * (uint64_t) cap_);   // the qwen4exp window's identity selection
        else {
            // the plain path's selection and score field (`verify.cpp:284-288`)
            scores_ = b.take<float>(T * (uint64_t) max_blocks_);
            sel_ = b.take<int32_t>(T * (uint64_t) cap_);
        }
        Rin_ = b.take<float>(T * HCS * N); R_ = b.take<float>(T * HCS * N);
        emb_ = b.take<float>(T * N); en_ = b.take<float>(T * N); e2_ = b.take<float>(T * N);
        hn_ = b.take<float>(T * HCS * N); h2_ = b.take<float>(T * HCS * N);
        mixed_ = b.take<float>(T * N); inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
        lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); bo_ = b.take<float>(T * N);
        xn_ = b.take<float>(T * HCS * N);
        xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes((int) (NH * HD), 8));
        qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
        kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
        attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
        attn_scratch_ = b.take<float>((uint64_t) attn_scratch_floats_);   // the full layer runs one row at a time
        logits_ = b.take<float>(T * (uint64_t) g.n_expert); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
        shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); y_ = b.take<float>(T * N);
        sample_ = b.take<float>(T * N);
        hit_slot_ = b.take<int32_t>(T * K); hit_dst_ = b.take<int32_t>(T * K); hit_count_ = b.take<int32_t>(4);
        grp_ptr_ = b.take<unsigned long long>(T * K); grp_start_ = b.take<int32_t>(T * K + 1);
        grp_counts_ = b.take<int32_t>(4);
        hit_xq_ = b.take<uint8_t>(T * (N / 32) * 34); hit_xs_ = b.take<float>(T * (N / 32));
        if (plain || native_experts_) nat_xq_ = b.take<uint8_t>(T * (N / 32) * 36);   // `quantize_q8_1_rows`, the native grouped input
        // the native grouped kernel (plain, or a direct-GGUF drafter) can need the wider scratch of the two
        const uint64_t hit_bytes = strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff);
        hit_scratch_ = b.take<uint8_t>((plain || native_experts_) ? std::max<uint64_t>(
                                                  hit_bytes, strata::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff))
                                              : hit_bytes);
        sh_scratch_ = (float*) b.take<uint8_t>(strata::kernels::shared_expert_scratch_bytes(g.n_ff));
        x_bf16_ = b.take<uint16_t>(N);
        out_ids_ = b.take<int32_t>(T + 4);
        probs_ = b.take<float>(T + 4);
        dummy_inj_ = b.take<float>(HC);
    };
    Bump count;
    carve(count);
    if (cudaMalloc(&arena_, count.used) != cudaSuccess) { err = "mtp: buffers do not fit"; return false; }
    cudaMemset(arena_, 0, count.used);
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    vram_ += count.used;
    if (!plain) {
        std::vector<int32_t> id((size_t) (T * (uint64_t) cap_));
        for (uint64_t t = 0; t < T; ++t)
            for (int64_t i = 0; i < cap_; ++i) id[(size_t) (t * (uint64_t) cap_ + (uint64_t) i)] = (int32_t) i;
        cudaMemcpy(ident_, id.data(), id.size() * 4, cudaMemcpyHostToDevice);
    }
    if (cudaStreamCreateWithFlags(&cs_, cudaStreamNonBlocking) != cudaSuccess) { err = "mtp: stream"; return false; }
    const double files_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_files).count();
    std::fprintf(stderr, "mntq mtp: draft layer loaded, %.0f MiB of VRAM (experts %.0f, dense %.0f), files read in %.2f s (%.0f MiB/s)\n",
                 (double) vram_ / 1048576.0, (double) experts_bytes_ / 1048576.0,
                 (double) tensors_.back().off / 1048576.0, files_s,
                 files_s > 0 ? ((double) experts_bytes_ + (double) tensors_.back().off) / 1048576.0 / files_s : 0.0);
    return true;
}

bool MtpDrafter::bind(const WeightTable& wt, const NativeHead* head, const float* window_R, std::string& err) {
    const OnDevice on_device(device_);
    wt_ = &wt;
    head_ = head;
    window_R_ = window_R;
    const WeightRef* wo = wt.find("output.weight");
    if (!wo) { err = "mtp: output.weight is missing"; return false; }
    n_vocab_ = wo->ne1;
    if (head == nullptr || !head->loaded()) { err = "mtp: the draft layer needs the native head (--native)"; return false; }
    if (head_logits_ == nullptr &&
        cudaMalloc((void**) &head_logits_, (size_t) max_t_ * (size_t) n_vocab_ * sizeof(float)) != cudaSuccess) {
        err = "mtp: the draft logits do not fit";
        return false;
    }
    // the draft head's token subset, when tools/draft_vocab.py wrote one
    if (dhead_ == nullptr) {
        std::vector<uint8_t> raw;
        if (read_file(rt_dir_ + "/draft_vocab.bin", raw) && raw.size() >= 4 && raw.size() % 4 == 0) {
            n_dvocab_ = (int64_t) (raw.size() / 4);
            const int64_t row_bytes = (int64_t) head->row_bytes();   // a vocabulary row of the native head
            if (cudaMalloc((void**) &dvocab_, raw.size()) != cudaSuccess ||
                cudaMalloc((void**) &dhead_, (size_t) (n_dvocab_ * row_bytes)) != cudaSuccess) {
                err = "mtp: the draft head does not fit";
                return false;
            }
            cudaMemcpy(dvocab_, raw.data(), raw.size(), cudaMemcpyHostToDevice);
            strata::kernels::gather_rows((const uint8_t*) head->weights(), row_bytes, dvocab_, n_dvocab_, dhead_, nullptr);
            cudaDeviceSynchronize();
            vram_ += (uint64_t) (n_dvocab_ * row_bytes) + raw.size();
            std::fprintf(stderr, "mntq mtp: draft head over %lld tokens (%.1f MiB)\n", (long long) n_dvocab_,
                         (double) (n_dvocab_ * row_bytes) / 1048576.0);
        }
    }
    return true;
}

/// The plain-residual architecture's ONLY "GR": `mixed = rms_norm(R, w)` with `w` the architecture's own norm
/// (`attn_norm` / `post_attention_norm` / `output_norm`).  The kernel is in place, so `R` is
/// copied into `mixed` first - it must survive to receive the attention's/MoE's output.  `verify.cpp` repeats this
/// helper locally (`layer.cpp`'s `residual_norm` is a file-local there too).
bool residual_norm_read(float* mixed, const float* R, const float* w, int64_t n_embd, int n_tok, void* stream,
                        std::string& err) {
    if (cudaMemcpyAsync(mixed, R, (size_t) n_tok * (size_t) n_embd * sizeof(float), cudaMemcpyDeviceToDevice,
                        (cudaStream_t) stream) != cudaSuccess) {
        err = "mtp: the plain-residual copy failed";
        return false;
    }
    strata::kernels::rms_norm_weighted(mixed, w, n_tok, n_embd, EPS, stream);
    return true;
}

// The layer for T rows.  full = false stops after the K/V append (the prompt only needs the cache).
bool MtpDrafter::record_forward(int T, int step_row0, cudaStream_t cs, std::string& err) {
    if (g_->arch == ModelArch::Qwen35Moe) return record_forward_plain(T, step_row0, cs, err);
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    // step_row0 >= 0: the full layer on step rows [step_row0, +T); step_row0 < 0: K/V only on rows [-1 - step_row0, +T)
    const bool full = step_row0 >= 0;
    const int row0 = full ? step_row0 : -1 - step_row0;
    if (full && T != 1) { err = "mtp: the full layer runs one row at a time (its attention scratch is sized for one)"; return false; }
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const int32_t* step = step_ + row0 * 4;
    const int32_t* pos = pos_ + row0 * NH;
    try {
        // ---- the two input branches
        const WeightRef* we = wt_->find("token_embd.weight");
        if (!we) { err = "mtp: token_embd.weight is missing"; return false; }
        if (const NativeEmbed* ne = native_embed()) {   // plan v0.3 P6: the GGUF-form table
            ne->gather_dev(tok_, T, emb_, cs);
        } else {
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            embedding_gather_dev(codes, scales, offsets, tok_, T, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                 (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), emb_, cs);
        }
        native_qsa_rms_norm_weighted(emb_, f32("pre_fc_norm_embedding.weight"), en_, (int) N, T, EPS, cs);
        native_quantize_q8_1(en_, xq_, (int) N, T, cs);
        native_mmvq(ttype("fc_embedding.weight"), q8("fc_embedding.weight"), xq_, e2_, (int) N, (int) N, T, cs);
        native_qsa_rms_norm_weighted(Rin_, f32("pre_fc_norm_hidden.weight"), hn_, (int) (HC * N), T, EPS, cs);
        for (int c0 = 0; c0 < T * HC; c0 += 8) {
            const int nc = (int) std::min<int64_t>(8, T * HC - c0);
            native_quantize_q8_1(hn_ + (size_t) c0 * N, xq_, (int) N, nc, cs);
            native_mmvq(ttype("fc_hidden.weight"), q8("fc_hidden.weight"), xq_, h2_ + (size_t) c0 * N, (int) N, (int) N, nc, cs);
        }
        add_streams_broadcast(h2_, e2_, R_, N, (int) HC, T, cs);
        // ---- the attention hyper-connection
        {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32("attn_hyper_connection.hc_norm.weight");
                fa[t].w_down = bf16("attn_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = bf16("attn_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16("attn_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = inj_ + t * HC; fa[t].mixed = mixed_ + t * N;
            }
            fused_gr_read_multi(fa, T, xn_, cs);
        }
        // ---- attention: K/V into the layer's own cache, then (full) dense attention over every cell
        auto norm_rope = [&](float* data, const float* gamma, int rows, int cols, const int32_t* p) {
            native_qsa_rms_norm_weighted(data, gamma, data, cols, rows, EPS, cs);
            if (native_rope_enabled()) native_rope_apply(data, data, rows, cols, (int) s.n_rot, (float) qsa_freq_base(), p, cs);
            else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st_.cos_tab, st_.sin_tab, p, cs);
        };
        native_quantize_q8_1(mixed_, xq_, (int) N, T, cs);
        native_mmvq(ttype("self_attn.k_proj.weight"), q8("self_attn.k_proj.weight"), xq_, kcur_, (int) N, (int) (NKV * HD), T, cs);
        native_mmvq(ttype("self_attn.v_proj.weight"), q8("self_attn.v_proj.weight"), xq_, vcur_, (int) N, (int) (NKV * HD), T, cs);
        for (int t = 0; t < T; ++t) {
            norm_rope(kcur_ + t * NKV * HD, f32("self_attn.k_norm.weight"), (int) NKV, (int) HD, pos + t * NH);
            if (st_.kv_q4) {   // Q4_0 KV (kv_q4.hpp): rotated K and V
                fwht256_inplace_cuda(kcur_ + t * NKV * HD, NKV, cs);
                fwht256_inplace_cuda(vcur_ + t * NKV * HD, NKV, cs);
                kv_append_q4_step(st_.k_q4, st_.v_q4, st_.page_table, step + t * 4, kcur_ + t * NKV * HD,
                                  vcur_ + t * NKV * HD, s, cs, &st_.host);
            } else if (st_.kv_int8)
                kv_append_q8_step(st_.k_q, st_.v_q, st_.k_scale, st_.v_scale, st_.page_table, step + t * 4,
                                  kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &st_.host);
            else
                kv_append_step(st_.k_pool, st_.v_pool, st_.page_table, step + t * 4, kcur_ + t * NKV * HD,
                               vcur_ + t * NKV * HD, s, cs, &st_.host);
        }
        if (!full) return true;
        native_mmvq(ttype("self_attn.q_proj.weight"), q8("self_attn.q_proj.weight"), xq_, qfull_, (int) N, (int) (NH * 2 * HD), T, cs);
        for (int t = 0; t < T; ++t) {
            float* qc = qcur_ + t * NH * HD;
            if (cudaMemcpy2DAsync(qc, (size_t) HD * 4, qfull_ + t * NH * 2 * HD, (size_t) HD * 2 * 4, (size_t) HD * 4,
                                  (size_t) NH, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err = "mtp: q split failed";
                return false;
            }
            norm_rope(qc, f32("self_attn.q_norm.weight"), (int) NH, (int) HD, pos + t * NH);
            if (st_.kv_q4) fwht256_inplace_cuda(qc, NH, cs);
        }
        const QsaAttnPools pools = qsa_attn_pools(st_);
        if (window_ > 0) window_ids(const_cast<int32_t*>(step), T, (int) window_, ident_, cap_, cs);
        qsa_decode_attn_batch(qcur_, pools, ident_, step, cap_, s, attn_scratch_, attn_, T, cs);
        if (st_.kv_q4) fwht256_inplace_cuda(attn_, (int64_t) T * NH, cs);
        for (int t = 0; t < T; ++t)
            native_qsa_gate_apply(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, attn32_ + t * NH * HD, (int) NH, (int) HD, cs);
        native_quantize_q8_1(attn32_, xq_, (int) (NH * HD), T, cs);
        native_mmvq(ttype("self_attn.o_proj.weight"), q8("self_attn.o_proj.weight"), xq_, bo_, (int) (NH * HD), (int) N, T, cs);
        // ---- the MLP hyper-connection (the attention write folded in)
        {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = true;
                fa[t].bo_prev = bo_ + t * N; fa[t].inj_prev = inj_ + t * HC;
                fa[t].w_norm = f32("mlp_hyper_connection.hc_norm.weight");
                fa[t].w_down = bf16("mlp_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = bf16("mlp_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16("mlp_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = inj2_ + t * HC; fa[t].mixed = mixed_ + t * N;
            }
            fused_gr_read_multi(fa, T, xn_, cs);
        }
        // ---- MoE: router, the 512 resident experts, the shared expert, the combine, the write
        for (int t = 0; t < T; ++t) {
            bf16_gemv_fp32_mmvf(mixed_ + t * N, bf16("mlp.gate.weight"), logits_ + t * g.n_expert, (int) N, (int) g.n_expert, cs);
            if (native_router_enabled() && native_router_topk_supported((int) g.n_expert, (int) K))
                native_router_topk(logits_ + t * g.n_expert, ids_ + t * K, w_ + t * K, (int) g.n_expert, (int) K, 1, cs);
            else router_top10(logits_ + t * g.n_expert, 1, (int) g.n_expert, (int) K, ids_ + t * K, w_ + t * K, cs);
        }
        moe_group_resident(ids_, (int) (T * K), (int) K, experts_,
                           (int64_t) (native_experts_ ? expert_blob_ : (uint64_t) strata::kernels::cpu::BLOB), grp_ptr_,
                           grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
        if (native_experts_) {   // direct-GGUF drafter: the block's own blocks through the grouped native kernel
            quantize_q8_1_rows(mixed_, (int64_t) T, N, nat_xq_, cs);
            const NativeExpertLayout L = native_expert_layout(expert_gu_type_, expert_up_type_, expert_d_type_, g.n_embd, g.n_ff);
            native_expert_grouped(L, grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, (int64_t) (T * K),
                                  (int64_t) (T * K), nat_xq_, hit_scratch_, parts_, cs);
        } else {
            quantize_q8_0_scaled(mixed_, hit_xq_, hit_xs_, (int64_t) T * N, cs);
            moe_grouped_s2(grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, (int64_t) (T * K), (int64_t) (T * K), hit_xq_,
                           hit_xs_, hit_scratch_, parts_, cs);
        }
        NativeSharedWeights nsw;
        nsw.gate_type = ttype("mlp.shared_expert.gate_proj.weight"); nsw.gate_data = q8("mlp.shared_expert.gate_proj.weight");
        nsw.up_type = ttype("mlp.shared_expert.up_proj.weight"); nsw.up_data = q8("mlp.shared_expert.up_proj.weight");
        nsw.down_type = ttype("mlp.shared_expert.down_proj.weight"); nsw.down_data = q8("mlp.shared_expert.down_proj.weight");
        nsw.q8_1 = xq_;
        const SForm none{};
        for (int t = 0; t < T; ++t) {
            f32_to_bf16_bulk(mixed_ + t * N, x_bf16_, N, cs);
            shared_expert(nullptr, nullptr, x_bf16_, none, nullptr, nullptr, nullptr, none, nullptr, nullptr, nullptr, none,
                          nullptr, nullptr, nullptr, bf16("mlp.shared_expert_gate.weight"), sh_scratch_, shared_ + t * N,
                          N, g.n_ff, 32, cs, mixed_ + t * N, &nsw);
            if (native_moe_combine_enabled())
                native_moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
            else
                moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
            gr_write(R_ + (size_t) t * HC * N, y_ + t * N, inj2_ + t * HC, gs, R_ + (size_t) t * HC * N, cs);
        }
        // ---- the final mixer and the main model's head
        for (int t = 0; t < T; ++t)
            gr_read(R_ + (size_t) t * HC * N, f32("hyper_connection_mixer.hc_norm.weight"),
                    bf16("hyper_connection_mixer.input_mix_weight_down.weight"),
                    bf16("hyper_connection_mixer.input_mix_weight_up.weight"), nullptr, EPS, gs, ss.block.gr,
                    sample_ + t * N, dummy_inj_, cs);
        native_quantize_q8_1(sample_, xq_, (int) N, T, cs);
        const bool sub = dhead_ != nullptr;
        const int64_t nv = sub ? n_dvocab_ : n_vocab_;
        native_mmvq(head_->type(), sub ? dhead_ : head_->weights(), xq_, head_logits_, (int) N, (int) nv, T, cs);
        SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.0f;
        sample_tokens(head_logits_, T, (int) nv, nullptr, 0, sp, out_ids_, cs);
        row_top_prob(head_logits_, T, (int) nv, out_ids_, probs_, cs);
        if (sub) map_ids(out_ids_, dvocab_, T, cs);
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
    return true;
}

// `qwen35moe`'s `blk.40`: the plain-residual architecture.  `verify.cpp`'s `plain` path is the reference and
// the semantics.  full = false stops after the K/V append (the prompt only needs the cache).
bool MtpDrafter::record_forward_plain(int T, int step_row0, cudaStream_t cs, std::string& err) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const bool full = step_row0 >= 0;
    const int row0 = full ? step_row0 : -1 - step_row0;
    if (full && T != 1) { err = "mtp: the full plain layer runs one row at a time"; return false; }
    const int64_t N = g.n_embd, K = ss.k, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const QsaShapes s = shapes_of(g);
    // `step`/`pos` are the GLOBAL rows (`row0` onward); the scratch the layer writes is the T LOCAL rows.
    const int32_t* step = step_ + row0 * 4;
    const int32_t* pos = pos_ + row0 * NH;
    try {
        // ---- e = fc_embedding(rms(embed(tok), enorm)) ; h = fc_hidden(rms(R, hnorm)) ; R = h + e
        const WeightRef* we = wt_->find("token_embd.weight");
        if (!we) { err = "mtp: token_embd.weight is missing"; return false; }
        if (const NativeEmbed* ne = native_embed()) {   // plan v0.3 P6: the GGUF-form table
            ne->gather_dev(tok_, T, emb_, cs);
        } else {
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            embedding_gather_dev(codes, scales, offsets, tok_, T, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                 (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), emb_, cs);
        }
        native_qsa_rms_norm_weighted(emb_, f32("pre_fc_norm_embedding.weight"), emb_, (int) N, T, EPS, cs);
        native_quantize_q8_1(emb_, xq_, (int) N, T, cs);
        native_mmvq(ttype("fc_embedding.weight"), q8("fc_embedding.weight"), xq_, e2_, (int) N, (int) N, T, cs);
        native_qsa_rms_norm_weighted(Rin_, f32("pre_fc_norm_hidden.weight"), hn_, (int) N, T, EPS, cs);
        native_quantize_q8_1(hn_, xq_, (int) N, T, cs);
        native_mmvq(ttype("fc_hidden.weight"), q8("fc_hidden.weight"), xq_, h2_, (int) N, (int) N, T, cs);
        if (cudaMemcpyAsync(R_, e2_, (size_t) T * N * sizeof(float), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
            err = "mtp: staging the first residual failed";
            return false;
        }
        add_inplace(R_, h2_, (int64_t) T * N, cs);
        // ---- attention: the lone RMSNorm where the GR read was, then K/V into the layer's own cache
        if (!residual_norm_read(mixed_, R_, f32("attn_norm.weight"), N, (int) T, cs, err)) return false;
        auto norm_rope = [&](float* data, const float* gamma, int rows, int cols, const int32_t* p) {
            native_qsa_rms_norm_weighted(data, gamma, data, cols, rows, EPS, cs);
            if (native_rope_enabled()) native_rope_apply(data, data, rows, cols, (int) s.n_rot, (float) qsa_freq_base(), p, cs);
            else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st_.cos_tab, st_.sin_tab, p, cs);
        };
        native_quantize_q8_1(mixed_, xq_, (int) N, T, cs);
        native_mmvq(ttype("self_attn.k_proj.weight"), q8("self_attn.k_proj.weight"), xq_, kcur_, (int) N, (int) (NKV * HD), T, cs);
        native_mmvq(ttype("self_attn.v_proj.weight"), q8("self_attn.v_proj.weight"), xq_, vcur_, (int) N, (int) (NKV * HD), T, cs);
        for (int t = 0; t < T; ++t) {
            norm_rope(kcur_ + t * NKV * HD, f32("self_attn.k_norm.weight"), (int) NKV, (int) HD, pos + t * NH);
            if (st_.kv_q4) {   // Q4_0 KV (kv_q4.hpp): rotated K and V
                fwht256_inplace_cuda(kcur_ + t * NKV * HD, NKV, cs);
                fwht256_inplace_cuda(vcur_ + t * NKV * HD, NKV, cs);
                kv_append_q4_step(st_.k_q4, st_.v_q4, st_.page_table, step + t * 4, kcur_ + t * NKV * HD,
                                  vcur_ + t * NKV * HD, s, cs, &st_.host);
            } else if (st_.kv_int8)
                kv_append_q8_step(st_.k_q, st_.v_q, st_.k_scale, st_.v_scale, st_.page_table, step + t * 4,
                                  kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &st_.host);
            else
                kv_append_step(st_.k_pool, st_.v_pool, st_.page_table, step + t * 4, kcur_ + t * NKV * HD,
                               vcur_ + t * NKV * HD, s, cs, &st_.host);
        }
        if (!full) return true;
        native_mmvq(ttype("self_attn.q_proj.weight"), q8("self_attn.q_proj.weight"), xq_, qfull_, (int) N, (int) (NH * 2 * HD), T, cs);
        for (int t = 0; t < T; ++t) {
            float* qc = qcur_ + t * NH * HD;
            if (cudaMemcpy2DAsync(qc, (size_t) HD * 4, qfull_ + t * NH * 2 * HD, (size_t) HD * 2 * 4, (size_t) HD * 4,
                                  (size_t) NH, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err = "mtp: q split failed";
                return false;
            }
            norm_rope(qc, f32("self_attn.q_norm.weight"), (int) NH, (int) HD, pos + t * NH);
            if (st_.kv_q4) fwht256_inplace_cuda(qc, NH, cs);
        }
        // ---- THE IDENTITY SELECTION, then gather + attend (`verify.cpp:656-695`).  `topk_512`'s ascending
        // tie-break over a CLEARED score field returns exactly [0, 1, ... n_kv-1]: every cached cell, in order.
        const int64_t max_ids = st_.max_cells < cap_ ? st_.max_cells : cap_;
        for (int t = 0; t < T; ++t) {
            if (cudaMemsetAsync(scores_ + (size_t) t * max_blocks_, 0, (size_t) st_.max_cells * 4, cs) != cudaSuccess) {
                err = "mtp: the identity score field's clear failed";
                return false;
            }
            topk_512_step(scores_ + (size_t) t * max_blocks_, s, cap_, step + t * 4, sel_ + (size_t) t * cap_, cs);
        }
        // the batched split-K kernel reads the pools through the page table directly, so neither the gather copy nor
        // `qsa_attend`'s `max_ids`-sized shared window is needed (`verify.cpp` mirrors this structurally)
        qsa_kv_resolve(st_, g, sel_, step, T, max_ids, cs);
        {
            const QsaAttnPools pools = qsa_attn_pools(st_);
            qsa_decode_attn_batch(qcur_, pools, sel_, step, cap_, s, attn_scratch_, attn_, T, cs);
        }
        if (st_.kv_q4 || st_.kv_hybrid) fwht256_inplace_cuda(attn_, (int64_t) T * NH, cs);
        for (int t = 0; t < T; ++t)
            native_qsa_gate_apply(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, attn32_ + t * NH * HD, (int) NH, (int) HD, cs);
        native_quantize_q8_1(attn32_, xq_, (int) (NH * HD), T, cs);
        native_mmvq(ttype("self_attn.o_proj.weight"), q8("self_attn.o_proj.weight"), xq_, bo_, (int) (NH * HD), (int) N, T, cs);
        // ---- R += o_proj(attn), then the second norm read
        add_inplace(R_, bo_, (int64_t) T * N, cs);
        if (!residual_norm_read(mixed_, R_, f32("post_attention_norm.weight"), N, (int) T, cs, err)) return false;
        // ---- MoE: router over 256 experts top-8, every expert resident, the shared expert, `R += y`
        for (int t = 0; t < T; ++t)
            bf16_gemv_fp32_mmvf(mixed_ + t * N, bf16("mlp.gate.weight"), logits_ + t * g.n_expert, (int) N, (int) g.n_expert, cs);
        // the native fused router covers canonical-512x10 and 256x8; anything else takes the generic top-k kernel
        if (native_router_enabled() && native_router_topk_supported((int) g.n_expert, (int) K))
            native_router_topk(logits_, ids_, w_, (int) g.n_expert, (int) K, (int) T, cs);
        else
            router_top10(logits_, (int) T, (int) g.n_expert, (int) K, ids_, w_, cs);
        moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) expert_blob_, grp_ptr_, grp_start_,
                           grp_counts_, hit_dst_, hit_slot_, cs);
        quantize_q8_1_rows(mixed_, (int64_t) T, N, nat_xq_, cs);
        const NativeExpertLayout L = native_expert_layout(expert_gu_type_, expert_up_type_, expert_d_type_, g.n_embd, g.n_ff);
        native_expert_grouped(L, grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, (int64_t) (T * K), (int64_t) (T * K),
                              nat_xq_, hit_scratch_, parts_, cs);
        NativeSharedWeights nsw;
        nsw.gate_type = ttype("mlp.shared_expert.gate_proj.weight"); nsw.gate_data = q8("mlp.shared_expert.gate_proj.weight");
        nsw.up_type = ttype("mlp.shared_expert.up_proj.weight"); nsw.up_data = q8("mlp.shared_expert.up_proj.weight");
        nsw.down_type = ttype("mlp.shared_expert.down_proj.weight"); nsw.down_data = q8("mlp.shared_expert.down_proj.weight");
        nsw.q8_1 = xq_;
        const SForm none{};
        for (int t = 0; t < T; ++t) {
            f32_to_bf16_bulk(mixed_ + t * N, x_bf16_, N, cs);
            shared_expert(nullptr, nullptr, x_bf16_, none, nullptr, nullptr, nullptr, none, nullptr, nullptr, nullptr, none,
                          nullptr, nullptr, nullptr, bf16("mlp.shared_expert_gate.weight"), sh_scratch_, shared_ + t * N,
                          N, g.n_ff, 32, cs, mixed_ + t * N, &nsw);
            if (native_moe_combine_enabled())
                native_moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
            else
                moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
            // `inpL = inpL + moe(cur)`: no `gr_write` gate and no per-stream injection here
            add_inplace(R_ + (size_t) t * N, y_ + t * N, N, cs);
        }
        // ---- rms(R, output_norm) and the main model's head
        if (!residual_norm_read(sample_, R_, f32("output_norm.weight"), N, (int) T, cs, err)) return false;
        native_quantize_q8_1(sample_, xq_, (int) N, T, cs);
        const bool sub = dhead_ != nullptr;
        const int64_t nv = sub ? n_dvocab_ : n_vocab_;
        native_mmvq(head_->type(), sub ? dhead_ : head_->weights(), xq_, head_logits_, (int) N, (int) nv, T, cs);
        SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.0f;
        sample_tokens(head_logits_, T, (int) nv, nullptr, 0, sp, out_ids_, cs);
        row_top_prob(head_logits_, T, (int) nv, out_ids_, probs_, cs);
        if (sub) map_ids(out_ids_, dvocab_, T, cs);
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
    return true;
}

namespace {
bool finish_capture(cudaStream_t cs, bool ok, cudaGraphExec_t& exec, const char* what, std::string& err) {
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess || cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("mtp: ") + what + " capture: " + cudaGetErrorString(ce);
        return false;
    }
    cudaGraphDestroy(graph);
    // an explicit upload: the first launch's implicit one blocked behind a device-side spin (verify.cpp)
    cudaGraphUpload(exec, cs);
    cudaStreamSynchronize(cs);
    return true;
}
}  // namespace

bool MtpDrafter::capture_prefill(int T, std::string& err) {
    if (prefill_exec_[T]) return true;
    using namespace strata::kernels;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    copy_i32_from_mapped(tok_, m_tok_, T, cs_);
    copy_i32_from_mapped(step_, m_step_, (int64_t) T * 4, cs_);
    copy_i32_from_mapped(pos_, m_pos_, (int64_t) T * g_->n_head, cs_);
    const bool ok = record_forward(T, -1, cs_, err);   // K/V only, rows [0, T)
    return finish_capture(cs_, ok, prefill_exec_[T], "prefill", err);
}

bool MtpDrafter::capture_prefill_dev(int T, std::string& err) {
    if (prefill_dev_exec_[T]) return true;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    const bool ok = record_forward(T, -1, cs_, err);   // K/V only, rows [0, T); tok_/step_/pos_ filled before launch
    return finish_capture(cs_, ok, prefill_dev_exec_[T], "prefill (device inputs)", err);
}

bool MtpDrafter::capture_round(int T, std::string& err) {
    if (round_exec_[T]) return true;
    using namespace strata::kernels;
    // `residual_streams()` is `hc > 0 ? hc : 1`: the plain-residual architecture (`qwen35moe`, `hc == 0`) stores
    // ONE stream, so `hc * n_embd` would be zero and every copy below would move nothing.
    const int64_t HCN = g_->residual_streams() * g_->n_embd;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    bool ok = true;
    copy_i32_from_mapped(tok_, m_tok_, T, cs_);
    copy_i32_from_mapped(step_, m_step_, (int64_t) 2 * T * 4, cs_);
    copy_i32_from_mapped(pos_, m_pos_, (int64_t) 2 * T * g_->n_head, cs_);
    copy_i32_from_mapped(row_, m_row_, 2, cs_);
    copy_from_mapped(Rin_, window_R_, (int64_t) T * HCN, cs_);
    // the catch-up: K/V for the window's T cells, then the full layer for row a only (its cell's K/V is written
    // again, identically), staged by the host in step row 2*max_t - 1; the draft chain is one graph per step
    // (`capture_step`) so the host can stop it when a draft is unlikely
    const int ra = 2 * max_t_ - 1;
    ok = record_forward(T, -1, cs_, err);
    if (ok) mtp_select(Rin_, HCN, tok_, row_, Rin_, tok_, nullptr, 0, cs_);
    if (ok) {
        copy_i32_from_mapped(step_ + ra * 4, m_step_ + ra * 4, 4, cs_);
        copy_i32_from_mapped(pos_ + ra * g_->n_head, m_pos_ + ra * g_->n_head, g_->n_head, cs_);
        ok = record_forward(1, ra, cs_, err);
    }
    if (ok) mtp_select(R_, HCN, out_ids_, row_ + 1, Rin_, tok_, m_out_, 0, cs_, probs_, m_prob_);
    return finish_capture(cs_, ok, round_exec_[T], "round", err);
}

// Chain step j (1..max_t-2): one row at the cell staged in step row `max_t + j - 1`, from the previous step's
// residual and token (left in Rin_[0] / tok_[0] by mtp_select); draft j and its probability to the mapped outputs.
bool MtpDrafter::capture_step(int j, std::string& err) {
    if (step_exec_[j]) return true;
    using namespace strata::kernels;
    // `residual_streams()` is `hc > 0 ? hc : 1`: the plain-residual architecture (`qwen35moe`, `hc == 0`) stores
    // ONE stream, so `hc * n_embd` would be zero and every copy below would move nothing.
    const int64_t HCN = g_->residual_streams() * g_->n_embd;
    const int row = max_t_ + j - 1;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    copy_i32_from_mapped(step_ + row * 4, m_step_ + row * 4, 4, cs_);
    copy_i32_from_mapped(pos_ + row * g_->n_head, m_pos_ + row * g_->n_head, g_->n_head, cs_);
    bool ok = record_forward(1, row, cs_, err);
    if (ok) mtp_select(R_, HCN, out_ids_, row_ + 1, Rin_, tok_, m_out_, j, cs_, probs_, m_prob_);
    return finish_capture(cs_, ok, step_exec_[j], "step", err);
}

void MtpDrafter::kv_restore(int64_t upto) {
    const OnDevice on_device(device_);
    if (st_.kv_mode != 2 || upto <= 0) return;
    // the ring's blocks below `upto`, from the host copy: a checkpoint resume may have left later cells in them
    const strata::kernels::QsaShapes s = shapes_of(*g_);
    const int64_t b1 = (upto + s.page_size - 1) / s.page_size, b0 = std::max<int64_t>(0, b1 - st_.n_slots);
    strata::kernels::kv_ring_restore(qsa_attn_pools(st_), st_.host, qsa_kv_format(st_), b0, b1, st_.n_slots, s, cs_);
    cudaStreamSynchronize(cs_);
}

void MtpDrafter::reset() {
    if (g_ == nullptr) return;   // not loaded: nothing to forget
    const OnDevice on_device(device_);
    // the same zeroing `load` finishes with: every K/V cell, the score field and the indexer's tail.  The host
    // copy of a streamed state is deliberately not cleared - `qsa_state_zero` says why, and no reader names a
    // cell this sequence has not written.
    qsa_state_zero(st_, *g_, nullptr);
    prompt_len_ = 0;   // nothing left to skip: a short new prompt is stored in full
    cudaDeviceSynchronize();
}

bool MtpDrafter::prefill(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err) {
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    // `residual_streams()` is `hc > 0 ? hc : 1`: the plain-residual architecture (`qwen35moe`, `hc == 0`) stores
    // ONE stream, so `hc * n_embd` would be zero and every copy below would move nothing.
    const int64_t HCN = g_->residual_streams() * g_->n_embd;
    // cells the window can never reach again need no K/V
    const int64_t first_needed = (window_ > 0 && prompt_len_ > 0) ? prompt_len_ - window_ - 64 : 0;
    // E-4: every group's token / step / position records uploaded at once; each group is then device copies and a
    // graph on the one stream, with a single sync at the end (a group of <= max_t rows used to be staged in mapped
    // memory and synced before the next: ~5,500 host round trips on a 32K prompt).  The same work in the same
    // order.  STRATA_MTP_PREFILL_SYNC=1 keeps the old loop.
    static const bool per_group_sync = std::getenv("STRATA_MTP_PREFILL_SYNC") != nullptr;
    const int64_t NHp = g_->n_head, per_row = 1 + 4 + NHp;
    if (!per_group_sync && n > 0) {
        if (pf_cap_ < n * per_row) {
            if (pf_dev_) cudaFree(pf_dev_);
            pf_dev_ = nullptr;
            pf_cap_ = 0;
            if (cudaMalloc((void**) &pf_dev_, (size_t) (n * per_row) * sizeof(int32_t)) != cudaSuccess) {
                err = "mtp prefill: the input records do not fit";
                return false;
            }
            pf_cap_ = n * per_row;
        }
        std::vector<int32_t> rec((size_t) (n * per_row));
        int32_t* tk = rec.data();
        int32_t* stp = tk + n;
        int32_t* ps = stp + 4 * n;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t cell = cell0 + i;
            tk[i] = next_tokens[i];
            stp[i * 4 + 0] = (int32_t) cell;
            stp[i * 4 + 1] = (int32_t) (cell + 1);
            stp[i * 4 + 2] = (int32_t) ((cell + 1) / 4);
            stp[i * 4 + 3] = (int32_t) (cell + 1);
            for (int64_t h = 0; h < NHp; ++h) ps[i * NHp + h] = (int32_t) cell;
        }
        if (cudaMemcpyAsync(pf_dev_, rec.data(), rec.size() * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
            err = "mtp prefill: the input records upload failed";
            return false;
        }
        const int32_t* d_tk = pf_dev_;
        const int32_t* d_stp = d_tk + n;
        const int32_t* d_ps = d_stp + 4 * n;
        for (int64_t c = 0; c < n; c += max_t_) {
            const int T = (int) std::min<int64_t>(max_t_, n - c);
            if (cell0 + c + T <= first_needed) continue;
            if (!capture_prefill_dev(T, err)) return false;
            if (cudaMemcpyAsync(tok_, d_tk + c, (size_t) T * 4, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                cudaMemcpyAsync(step_, d_stp + c * 4, (size_t) T * 16, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                cudaMemcpyAsync(pos_, d_ps + c * NHp, (size_t) (T * NHp) * 4, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                cudaMemcpyAsync(Rin_, R_rows + (size_t) c * HCN, (size_t) T * HCN * sizeof(float), cudaMemcpyDeviceToDevice,
                                cs_) != cudaSuccess ||
                cudaGraphLaunch(prefill_dev_exec_[T], cs_) != cudaSuccess) {
                err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        ms_prefill += ms_since(t0);
        return true;
    }
    for (int64_t c = 0; c < n; c += max_t_) {
        const int T = (int) std::min<int64_t>(max_t_, n - c);
        if (cell0 + c + T <= first_needed) continue;
        if (!capture_prefill(T, err)) return false;
        for (int t = 0; t < T; ++t) {
            const int64_t cell = cell0 + c + t;
            h_tok_[t] = next_tokens[c + t];
            h_step_[t * 4 + 0] = (int32_t) cell;
            h_step_[t * 4 + 1] = (int32_t) (cell + 1);
            h_step_[t * 4 + 2] = (int32_t) ((cell + 1) / 4);
            h_step_[t * 4 + 3] = (int32_t) (cell + 1);
            for (int64_t h = 0; h < g_->n_head; ++h) h_pos_[t * g_->n_head + h] = (int32_t) cell;
        }
        if (cudaMemcpyAsync(Rin_, R_rows + (size_t) c * HCN, (size_t) T * HCN * sizeof(float), cudaMemcpyDeviceToDevice,
                            cs_) != cudaSuccess ||
            cudaGraphLaunch(prefill_exec_[T], cs_) != cudaSuccess ||
            cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    ms_prefill += ms_since(t0);
    return true;
}

bool MtpDrafter::draft(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
                       float* probs, float min_p, int* n_drafts) {
    const OnDevice on_device(device_);
    if (T < 1 || T > max_t_ || a < 0 || a >= T) { err = "mtp: draft arguments out of range"; return false; }
    if (!capture_round(T, err)) return false;
    const Clock::time_point t0 = Clock::now();
    const int64_t NH = g_->n_head;
    auto put = [&](int row, int64_t cell) {
        h_step_[row * 4 + 0] = (int32_t) cell;
        h_step_[row * 4 + 1] = (int32_t) (cell + 1);
        h_step_[row * 4 + 2] = (int32_t) ((cell + 1) / 4);
        h_step_[row * 4 + 3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < NH; ++h) h_pos_[row * NH + h] = (int32_t) cell;
    };
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        put(t, p + t);
    }
    put(2 * max_t_ - 1, p + a);
    h_row_[0] = a;
    h_row_[1] = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (cudaGraphLaunch(round_exec_[T], cs_) != cudaSuccess || cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    drafts[0] = ((volatile int32_t*) h_out_)[0];
    float pj = ((volatile float*) h_prob_)[0];
    if (probs) probs[0] = pj;
    int n = 1;
    // the chain continues while the last draft is likely enough to be verified
    for (int j = 1; j < std::min(max_t_ - 1, max_drafts_) && pj >= min_p; ++j) {
        if (!capture_step(j, err)) return false;
        put(max_t_ + j - 1, p + a + j);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (cudaGraphLaunch(step_exec_[j], cs_) != cudaSuccess || cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp draft step: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        drafts[j] = ((volatile int32_t*) h_out_)[j];
        pj = ((volatile float*) h_prob_)[j];
        if (probs) probs[j] = pj;
        ++n;
    }
    for (int j = n; j < max_t_ - 1; ++j) { drafts[j] = 0; if (probs) probs[j] = 0.0f; }
    if (n_drafts) *n_drafts = n;
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

bool MtpDrafter::draft_first(int T, const float* R_row, int32_t token, int64_t cell, int32_t* drafts, std::string& err,
                             float* probs, float min_p, int* n_drafts) {
    const OnDevice on_device(device_);
    // row 0 is the real pair; rows 1.. repeat it and only write cells the next round overwrites
    // `residual_streams()` is `hc > 0 ? hc : 1`: the plain-residual architecture (`qwen35moe`, `hc == 0`) stores
    // ONE stream, so `hc * n_embd` would be zero and every copy below would move nothing.
    const int64_t HCN = g_->residual_streams() * g_->n_embd;
    for (int t = 0; t < T; ++t)
        if (cudaMemcpy((void*) (window_R_ + (size_t) t * HCN), R_row, (size_t) HCN * sizeof(float),
                       cudaMemcpyDeviceToDevice) != cudaSuccess) {
            err = "mtp: staging the first residual failed";
            return false;
        }
    std::vector<int32_t> toks((size_t) T, token);
    return draft(T, toks.data(), cell, 0, drafts, err, probs, min_p, n_drafts);
}

}  // namespace strata::core

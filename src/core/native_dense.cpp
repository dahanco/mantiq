#include "strata/core/native_dense.hpp"
#include "strata/core/weights.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <set>

namespace strata::core {
namespace {
bool eligible(const strata::TensorInfo& tensor, bool include_ple_key) {
    const auto& name = tensor.name;
    if (name.rfind("blk.", 0) != 0) return false;
    // Match the native PLE kernel: Q2_0, IQ3_XXS and IQ4_XS. Other keys retain the packed BF16 fallback.
    if (name == "blk.1.ple_key.weight")
        return include_ple_key && (tensor.type == 42 || tensor.type == 18 || tensor.type == 23);
    static const char* suffixes[] = {".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight",
        ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
        ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
// the trunk's layers: a GGUF that ships its MTP block counts it into block_count (nextn_predict_layers more) - the
// runner serves the trunk, so blk.<trunk>.* and above are not its (and have no canonical entry)
int trunk_layers(const strata::GgufFile& gguf) {
    const auto* bc = gguf.get("qwen4exp.block_count");
    const auto* nextn = gguf.get("qwen4exp.nextn_predict_layers");
    if (!bc) {   // the second architecture: the same rule under its own meta prefix
        bc = gguf.get("qwen35moe.block_count");
        nextn = gguf.get("qwen35moe.nextn_predict_layers");
    }
    return bc ? (int) (bc->u - (nextn ? nextn->u : 0)) : INT_MAX;
}
bool in_mtp_block(const strata::TensorInfo& tensor, int trunk) {
    const auto& name = tensor.name;
    if (trunk == INT_MAX || name.rfind("blk.", 0) != 0) return false;
    return std::atoi(name.c_str() + 4) >= trunk;
}
struct DeviceFree { void operator()(void* p) const { if (p) cudaFree(p); } };
using DevicePtr = std::unique_ptr<void, DeviceFree>;
struct Pending {
    WeightRef* ref;
    int type;
    uint64_t bytes;
    DevicePtr data;
};
}

bool NativeDense::served_names(const std::vector<std::string>& shards, bool include_ple_key,
                               std::set<std::string>& out, std::string& err) {
    try {
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            const int trunk = trunk_layers(gguf);
            for (const auto& tensor : gguf.tensors()) {
                if (in_mtp_block(tensor, trunk) || tensor.shape.size() != 2 ||
                    !strata::kernels::native_mmvq_supported(tensor.type))
                    continue;
                // llama.cpp-layout files fuse qkv+gate into one tensor: both split names are served from it
                if (tensor.name.ends_with(".attn_qkv_gate.weight")) {
                    const std::string pre = tensor.name.substr(0, tensor.name.size() - std::string("attn_qkv_gate.weight").size());
                    out.insert(pre + "attn_qkv.weight");
                    out.insert(pre + "attn_gate.weight");
                    continue;
                }
                if (eligible(tensor, include_ple_key)) out.insert(tensor.name);
            }
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

NativeDense::~NativeDense() {
    if (scratch_) cudaFree(scratch_);
    for (void* p : weights_) cudaFree(p);
}

bool NativeDense::load(const std::vector<std::string>& shards, WeightTable& table, std::string& err,
                       bool include_ple_key) {
    if (scratch_ || !weights_.empty()) { err = "native dense: already loaded"; return false; }
    if (shards.empty()) { err = "native dense: at least one GGUF shard is required"; return false; }
    try {
        std::vector<Pending> pending;
        std::set<std::string> seen;
        int max_in = 0;
        uint64_t total = 0;
        uint64_t split_count = 0, split_tensors = 0;
        std::set<uint64_t> split_numbers;
        bool have_architecture = false;
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            const auto* count = gguf.get("split.count");
            const auto* number = gguf.get("split.no");
            const auto* tensors = gguf.get("split.tensors.count");
            if (gguf.get("general.architecture")) {
                err = strata::check_architecture(gguf);
                if (!err.empty()) return false;
                have_architecture = true;
                if (count && number && tensors && number->u == 0 && count->u > 1) {
                    split_count = count->u;
                    split_tensors = tensors->u;
                }
            } else if (!have_architecture || !split_count || !count || !number || !tensors ||
                       count->u != split_count || number->u == 0 || number->u >= split_count ||
                       tensors->u != split_tensors) {
                err = "native dense: additional shard must match the architecture-validated first shard's split metadata";
                return false;
            }
            if (number && !split_numbers.insert(number->u).second) {
                err = "native dense: duplicate split shard number"; return false;
            }
            std::vector<uint64_t> offsets;
            for (const auto& tensor : gguf.tensors()) offsets.push_back(tensor.offset);
            std::sort(offsets.begin(), offsets.end());
            if (std::adjacent_find(offsets.begin(), offsets.end()) != offsets.end()) {
                err = "native dense: tensor payload offsets overlap"; return false;
            }
            // Validate every directory span, including tensors we do not upload:
            // an ignored tensor must not overlap the native matrix that follows it.
            const uint64_t payload = gguf.file_size() - gguf.data_start();
            for (const auto& tensor : gguf.tensors()) {
                int block_elements = 0, block_bytes = 0;
                uint64_t elements = 1;
                if (tensor.shape.empty() || !strata::block_geometry(tensor.type, block_elements, block_bytes) ||
                    tensor.shape[0] % (uint64_t) block_elements != 0) {
                    err = "native dense: invalid block geometry " + tensor.name; return false;
                }
                for (uint64_t dimension : tensor.shape) {
                    if (!dimension || elements > (std::numeric_limits<uint64_t>::max)() / dimension) {
                        err = "native dense: invalid tensor extent " + tensor.name; return false;
                    }
                    elements *= dimension;
                }
                const uint64_t blocks = elements / (uint64_t) block_elements;
                if (blocks > (std::numeric_limits<uint64_t>::max)() / (uint64_t) block_bytes) {
                    err = "native dense: tensor byte count overflow " + tensor.name; return false;
                }
                const uint64_t bytes = blocks * (uint64_t) block_bytes;
                if (tensor.offset > payload || bytes > payload - tensor.offset) {
                    err = "native dense: truncated payload " + tensor.name; return false;
                }
                const auto next = std::upper_bound(offsets.begin(), offsets.end(), tensor.offset);
                if (next != offsets.end() && bytes > *next - tensor.offset) {
                    err = "native dense: overlapping payload " + tensor.name; return false;
                }
            }
            const int trunk = trunk_layers(gguf);
            // one split name over a row range of a (possibly fused) tensor: the canonical ref fixes the shape,
            // the upload copies that range's rows - byte-exact for quantized rows, which are self-contained
            auto attach = [&](const std::string& part_name, const uint8_t* src_data, int64_t rows,
                              uint32_t type) -> bool {
                if (!seen.insert(part_name).second) {
                    err = "native dense: duplicate tensor " + part_name; return false;
                }
                auto found = table.table_.find(part_name);
                if (found == table.table_.end()) {
                    err = "native dense: tensor absent from canonical table: " + part_name; return false;
                }
                auto& ref = found->second;
                if (ref.native_data) { err = "native dense: override already attached"; return false; }
                if (!strata::kernels::native_mmvq_supported(type)) return true;   // canonical copy serves it
                if (!ref.quantized() || ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                    rows != ref.ne1) {
                    err = "native dense: incompatible matrix " + part_name; return false;
                }
                const auto bytes = strata::kernels::native_mmvq_weight_bytes(type, (int) ref.ne0, (int) ref.ne1);
                void* allocation = nullptr;
                auto status = cudaMalloc(&allocation, bytes);
                DevicePtr data(allocation);
                if (status == cudaSuccess)
                    status = cudaMemcpy(data.get(), src_data, bytes, cudaMemcpyHostToDevice);
                if (status != cudaSuccess) {
                    err = "native dense upload " + part_name + ": " + cudaGetErrorString(status); return false;
                }
                max_in = (std::max)(max_in, (int) ref.ne0);
                total += bytes;
                pending.push_back(Pending{&ref, (int) type, bytes, std::move(data)});
                return true;
            };
            for (const auto& tensor : gguf.tensors()) {
                if (in_mtp_block(tensor, trunk)) continue;
                // llama.cpp-layout files fuse the GDN projections: attn_qkv (rows [0, qkv)) + attn_gate (rows
                // [qkv, total)) in one tensor - register both split views over its rows (the trunk-view file
                // tools/qwen4_split_gguf.py writes carries them apart; since the reader accepts both layouts
                // no converted copy is needed)
                if (tensor.name.ends_with(".attn_qkv_gate.weight")) {
                    if (!seen.insert(tensor.name).second) {
                        err = "native dense: duplicate tensor " + tensor.name; return false;
                    }
                    if (tensor.shape.size() != 2) {
                        err = "native dense: incompatible matrix " + tensor.name; return false;
                    }
                    const std::string pre = tensor.name.substr(0, tensor.name.size() -
                        std::string("attn_qkv_gate.weight").size());
                    auto rq = table.table_.find(pre + "attn_qkv.weight");
                    auto rg = table.table_.find(pre + "attn_gate.weight");
                    if (rq == table.table_.end() || rg == table.table_.end()) {
                        err = "native dense: tensor absent from canonical table: " + tensor.name; return false;
                    }
                    const int64_t qkv_rows = rq->second.ne1, gate_rows = rg->second.ne1;
                    if (tensor.shape[0] != (uint64_t) rq->second.ne0 || rq->second.ne0 != rg->second.ne0 ||
                        tensor.shape[1] != (uint64_t) (qkv_rows + gate_rows)) {
                        err = "native dense: incompatible fused matrix " + tensor.name; return false;
                    }
                    int be = 0, bb = 0;
                    if (!strata::block_geometry(tensor.type, be, bb)) {
                        err = "native dense: invalid block geometry " + tensor.name; return false;
                    }
                    const uint64_t row_bytes = tensor.shape[0] / (uint64_t) be * (uint64_t) bb;
                    if (!attach(pre + "attn_qkv.weight", gguf.tensor_data(tensor), qkv_rows, tensor.type) ||
                        !attach(pre + "attn_gate.weight",
                                gguf.tensor_data(tensor) + (size_t) qkv_rows * row_bytes, gate_rows, tensor.type))
                        return false;
                    continue;
                }
                if (!eligible(tensor, include_ple_key)) continue;
                if (tensor.shape.size() != 2) {
                    err = "native dense: incompatible matrix " + tensor.name; return false;
                }
                {
                    auto found = table.table_.find(tensor.name);
                    if (found != table.table_.end() && tensor.shape[0] != (uint64_t) found->second.ne0) {
                        err = "native dense: incompatible matrix " + tensor.name; return false;
                    }
                }
                if (!attach(tensor.name, gguf.tensor_data(tensor), (int64_t) tensor.shape[1], tensor.type))
                    return false;
            }
        }
        // No matrix of a supported quant type in these shards.  That is not an error: an unsloth "UD" quant
        // keeps its dense GDN/QSA projections in BF16 (Qwen4's UD-Q8_K_XL is all-BF16 here), and the pack's
        // canonical copy of every one of them is already in the WeightTable.  With no native override attached
        // the engine reads those, which is exactly what it does for every tensor this path does not cover.
        if (pending.empty()) { bytes_ = 0; return true; }
        void* allocation = nullptr;
        const auto status = cudaMalloc(&allocation, strata::kernels::native_q8_1_bytes(max_in));
        DevicePtr scratch(allocation);
        if (status != cudaSuccess) { err = std::string("native dense scratch: ") + cudaGetErrorString(status); return false; }
        // All checks and allocations finish before publishing any reference.
        weights_.reserve(pending.size());
        for (auto& item : pending) {
            item.ref->native_data = item.data.get();
            item.ref->native_type = item.type;
            item.ref->native_q8_1 = scratch.get();
            weights_.push_back(item.data.release());
        }
        scratch_ = scratch.release();
        bytes_ = total;
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
} // namespace strata::core

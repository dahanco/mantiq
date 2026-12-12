"""tools/iq_pack.py - plan v0.3 P6: a native pack for any of the model files (Q2_0, IQ2_XS, IQ3_XXS).

    python tools/iq_pack.py --gguf <model>-00001-of-00002.gguf --out pack/iq3_xxs            (standalone)
    python tools/iq_pack.py --gguf <model>-00001-of-00002.gguf --base pack/full --out ...    (share dense.bin)

The i-quant experts cannot be re-expressed in the Q2_0 pack form, so this pack keeps every quantized tensor in
its GGUF form:

  experts.bin          per layer, 512 blobs of [gate rows | up rows | down rows], the raw GGUF slices.  Blob
                       size is per layer (the files mix IQ1_M ... IQ3_S gate/up and Q2_0 / IQ4_NL down).
  native_experts.txt   one line per layer: layer gu_type d_type offset blob_bytes
  index.txt            the table the engine loads.  Quantized dense tensors, token_embd and output are served
                       natively from the GGUF by the engine (--native): their rows carry shape only.
  dense.bin            standalone: the BF16/F16/F32 tensors exactly as the GGUF stores them (index kinds 4/5/2).
                       With --base: the base (Q2_0) pack's dense.bin, hard-linked - the float tensors are
                       byte-identical in all three model files (checked) - plus extra.bin for tensors that are
                       float here but quantized in the base pack (blk.1.ple_key).
  tokenizer/           exported from the GGUF (tools/strata_tokenizer.py), with the model's chat template.

Split files: every shard of the model is read (<name>-0000N-of-0000M.gguf beside --gguf), so the layers may be
split anyhow (Swift 1.5's GGUFs put layers 13-47 in shard 2 and the PLE table in shard 1).  A layer whose experts
are not in shard 1 names its shard in native_experts.txt (v3).  Router tensors stored as F32 whose values are
exactly BF16 (Swift 1.5) are written as BF16, the form the engine's router takes; anything else is refused.

For ordinary quants, --compat-bf16 dequantizes the small projections that the engine reads as BF16, using
round-to-nearest-even. This introduces BF16 rounding; it does not reconstruct the original full-precision
weights. Experts, native attention projections, token embeddings and the disk-backed PLE table stay unchanged.

ModelOpt-converted files (ggml NVFP4 tensors with a `.scale` sidecar each) pack from the original file
with --compat-bf16: the scale is folded into the values, shared-expert gate/up land in dense.bin as
resident F16, the BF16-list projections as BF16, and routed gate/up stay in the GGUF - the engine
converts each NVFP4 slice to Q4_K (scale folded in) as it stages it, at the same byte size (both are
0.5625 B/value). --experts-bin instead writes the requantized copy as experts.bin for the mmap path.
The source GGUF is never modified and no second model file is made.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf_reader as G  # noqa: E402

FLOAT = {"BF16", "F32", "F16"}
ROUTERS = ("ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight")
NOT_IN_PACK = {"per_layer_token_embd.weight"}      # the 28.8 GB PLE table: read from its GGUF by the engine

# These small projections are read as BF16 by the residual, router, GDN, QSA and PLE kernels.
# Strata's Qwen files already store them that way. Ordinary GGUF quants (including OrcaRouter's IQ3_XXS)
# quantize them too; --compat-bf16 explicitly dequantizes and rounds ONLY these tensors.
BF16_PROJECTIONS = (
    "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight",
    "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight",
    "ssm_alpha.weight", "ssm_beta.weight", "indexer.q_proj.weight", "indexer.k_proj.weight",
    "ple_value.weight", *ROUTERS,
)
BF16_OUTPUT = {"output_hc_down.weight", "output_hc_up.weight"}

# The dense GDN/QSA/shared-expert projections the native dense path serves from GGUF when they are quantized
# (src/core/native_dense.cpp's `eligible`).  An unsloth "UD" quant may store them all in BF16 instead; there is
# no natively-served quantized copy then, and the engine's projection paths are written for a resident F16
# matrix (`WeightKind::F16InF32`) or native blocks, not BF16 (the BF16 form is reserved for the tensors the
# dedicated BF16 kernels read: the router, the hyper-connections, the indexer, the GDN gates and the PLE key).
# Storing these as F16 is exact for every normal-range BF16 value - F16 has 10 mantissa bits to BF16's 7 and
# covers the range of model weights - and it lets decode, prefill, the shared expert and the verify window all
# use the existing, tested resident-F16 code.
DENSE_PROJECTIONS = (
    ".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight",
    ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
    ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight",
)


def dense_source_f16(name: str, type_name: str) -> bool:
    return type_name == "BF16" and name.startswith("blk.") and name.endswith(DENSE_PROJECTIONS)

# The architectures the packer knows.  The BF16-preserve lists are PER ARCHITECTURE because each
# engine reads different projections as high-precision: qwen4exp's hyper-connections use the
# down/up/inject bottleneck names, glm5-next's mHC uses fn/base/scale, and their indexers do not
# share a single tensor name.
GLM5NEXT_BF16 = (
    # the mHC mixes (the released config keeps these unquantized; the runner's glm_hc kernels
    # consume them per token)
    "hc_attn_fn.weight", "hc_attn_base.weight", "hc_attn_scale.weight",
    "hc_ffn_fn.weight", "hc_ffn_base.weight", "hc_ffn_scale.weight",
    # the indexer - at 1M context the selection IS the model's accuracy
    "indexer.attn_q_b.weight", "indexer.attn_k.weight", "indexer_compressor_gate.weight",
    "indexer_compressor_ape.weight", "indexer.proj.weight", "indexer.k_norm.weight",
    "indexer.k_norm.bias",
    # the router and its noaux_tc selection bias (F32 by config: moe_router_dtype float32)
    "ffn_gate_inp.weight", "exp_probs_b.bias",
    # the KDA gates and norms (gates stay unquantized in the released model); the conv weights
    # seed the whole KDA recurrence, so their quantization noise would accumulate per token
    "ssm_a", "ssm_dt.bias", "ssm_norm.weight", "ssm_beta.weight",
    "ssm_f_a.weight", "ssm_f_b.weight", "ssm_g_a.weight", "ssm_g_b.weight",
    "ssm_conv1d_q.weight", "ssm_conv1d_k.weight", "ssm_conv1d_v.weight",
    # the MLA norms and the 3-D absorbed projections that form the attention scores and values
    "attn_q_a_norm.weight", "attn_kv_a_norm.weight",
    "attn_k_b.weight", "attn_v_b.weight",
)
# The ONLY non-expert tensors a glm5-next pack may serve NATIVELY (quantized, read from the
# GGUF by the Phase-4 driver's native reader): the attention projections and the dense/shared
# FFN weights, which are exactly what dynamic recipes quantize on a real file.  Everything
# else quantized fails the pack CLOSED - the packer errors instead of emitting a row the
# engine would reject at load, far from where the mistake was made.
GLM5NEXT_NATIVE_OK = (
    "attn_q_a.weight", "attn_q_b.weight", "attn_kv_a_mqa.weight", "attn_output.weight",
    # the KDA layers' separate projections (Q5_K in the UD recipe)
    "attn_q.weight", "attn_k.weight", "attn_v.weight",
    "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
    "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
    # the UD-IQ1_S recipe stores even the embedding and the head at Q4_K; the pack loader
    # dequantizes them into the F32 arena at load (2x ~1.2 GB quantized)
    "token_embd.weight", "output.weight",
)
# qwen35moe (Qwen3.5/3.6-MoE, "Qwopus") is the SECOND Qwen path: the same GDN linear mixer, a plain GQA
# full-attention layer (no indexer, no MLA) and a softmax top-8 MoE - but a PLAIN residual (`hc == 0`) and
# two per-layer RMSNorms instead of the hyper-connections.  Its tensor set is a SUBSET of qwen4exp's, so it
# rides the same native-expert path; only the BF16-preserve list differs (see QWEN35MOE_BF16).
QWEN35MOE_BF16 = (
    # the router: `router_top10` reads it as BF16, exactly as on the qwen4exp path
    "ffn_gate_inp.weight",
    # the shared expert's scalar gate is `Bf16InF32` BY CONSTRUCTION (`layout.cpp:109`; the one 1-D
    # exception to "every 1-D tensor is F32")
    "ffn_gate_inp_shexp.weight",
    # the GDN per-head gates: the delta-net recurrence reads `ssm_alpha`/`ssm_beta` as BF16
    "ssm_alpha.weight", "ssm_beta.weight",
)
ARCHITECTURES = ("qwen4exp", "glm5-next", "glm5next", "qwen35moe", "qwen35")   # unsloth spells glm without the hyphen


def needs_bf16(name: str, type_name: str, arch: str = "qwen4exp") -> bool:
    if arch in ("glm5-next", "glm5next"):
        # glm5-next has no PLE and no output_hc; its F32 router stays F32 (the runner reads it
        # as F32 by config), so ONLY the listed projections take the BF16 path.
        return name.startswith("blk.") and name.endswith(GLM5NEXT_BF16)
    if arch in ("qwen35moe", "qwen35"):
        # qwen35moe has none of qwen4exp's BF16 machinery (no hc_*, no indexer.*, no PLE); its
        # router, shared-expert gate and the two GDN gates are the whole list.  The router is F32
        # in a vanilla GGUF, so a real pack needs --compat-bf16 to round it down to the BF16 the
        # engine's bf16_gemv reads (the qwen4exp high-half shortcut is NOT used here: its low 16
        # bits are not zero, and truncating them would be a silent floor-rounding).
        return name.startswith("blk.") and name.endswith(QWEN35MOE_BF16)
    if name in BF16_OUTPUT:
        return True
    if not name.startswith("blk."):
        return False
    # The existing native PLE key supports Q2_0 only. Other key encodings use the BF16 path.
    return name.endswith(BF16_PROJECTIONS) or (name == "blk.1.ple_key.weight" and type_name != "Q2_0")


def index_shape(shape) -> tuple[int, int]:
    """The (ne0, ne1) the flat index row records for a tensor of GGUF shape `shape`.

    The engine reads packed tensors by BYTE OFFSET and the kernels by their own geometry, so a
    3-D tensor (glm5-next's absorbed MLA projections and conv weights) packs as the 2-D view
    (ne0*ne1, ne2): GGUF lays element (i0, i1, i2) at i0 + ne0*i1 + ne0*ne1*i2, which is exactly
    row (i0 + ne0*i1) of the flattened view - byte-identical, no repacking."""
    if len(shape) >= 3:
        return int(shape[0]) * int(shape[1]), int(shape[2])
    ne0 = int(shape[0])
    return ne0, (int(shape[1]) if len(shape) > 1 else 0)


def bf16_bytes_from_values(values: np.ndarray) -> bytes:
    if not np.isfinite(values).all():
        raise ValueError("cannot convert non-finite weights to BF16")
    # ggml's round-to-nearest-even FP32 -> BF16 (ggml_compute_fp32_to_bf16): the same integer add gguf-py's
    # quantizer makes, in one numpy pass instead of its multi-pass uint64 form (identical for finite values,
    # which the check above has just established - the uint64 form only differs on overflow and NaN payloads).
    u = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16).tobytes()


def bf16_bytes(raw: np.ndarray, type_name: str) -> bytes:
    from _paths import add_gguf_py
    add_gguf_py()
    from gguf import GGMLQuantizationType as Q, quants
    return bf16_bytes_from_values(quants.dequantize(raw, Q[type_name]))


def dequantize(raw, type_name: str) -> np.ndarray:
    from _paths import add_gguf_py
    add_gguf_py()
    from gguf import GGMLQuantizationType as Q, quants
    return np.asarray(quants.dequantize(np.asarray(raw), Q[type_name]), dtype=np.float32)


# ModelOpt-converted files store their 4-bit tensors as ggml NVFP4 (type 40) plus a `.scale` sidecar
# holding the conversion's per-tensor weight_scale_2 (shape {1}), or one value per expert for the routed
# experts (shape {n_expert}).  Neither form is runnable as-is: the engine has no NVFP4 dot product, and
# the dequantized values are off by that scale (0.0625x-4x on this file).  The packer folds the scale in
# and lands every NVFP4 tensor in a form the engine already runs: BF16-projection tensors as BF16 (the
# --compat-bf16 lists), shared-expert gate/up as resident F16 (the dense-projection path), and routed
# gate/up requantized to Q4_K in experts.bin.  NVFP4 and Q4_K are both 0.5625 bytes per value, so the
# expert blobs keep their size; only the layout's type fields change.
NVFP4 = "NVFP4"
Q4_K_TYPE = 12


def nvfp4_scaled_values(items, name: str, t, mm, g) -> np.ndarray:
    """NVFP4 tensor `name` dequantized as flat F32 with its `.scale` sidecar folded in."""
    values = dequantize(tensor_bytes(mm, g, t), t.type_name).ravel()
    sname = name[:-len(".weight")] + ".scale" if name.endswith(".weight") else name + ".scale"
    ent = items.get(sname)
    if ent is None:
        raise ValueError("%s is NVFP4 but %s is missing; its scale cannot be folded in" % (name, sname))
    sg, st, smm, _ = ent
    scale = dequantize(tensor_bytes(smm, sg, st), st.type_name).ravel()
    if scale.size == 1:
        return values * float(scale[0])
    if values.size % scale.size:
        raise ValueError("%s: %d values do not split into %d expert scales" % (name, values.size, scale.size))
    return (values.reshape(scale.size, -1) * scale.reshape(-1, 1)).reshape(-1)


def q4k_bytes(values: np.ndarray) -> bytes:
    """Flat F32 values (count a multiple of 256) -> block_q4_K bytes.  gguf-py ships no Q4_K quantizer,
    so this is the plain ggml layout: fp16 d/dmin, the 12 packed sub-scales, then 128 nibble bytes."""
    x = np.ascontiguousarray(values, dtype=np.float32).reshape(-1, 256)
    nb = x.shape[0]
    sub = x.reshape(nb, 8, 32)
    lo = sub.min(-1)
    hi = sub.max(-1)
    shift = np.maximum(0.0, -lo)
    scale = (hi + shift) / 15.0
    max_scale = scale.max(-1)
    max_min = shift.max(-1)
    d16 = (max_scale / 63.0).astype(np.float16)
    dmin16 = (max_min / 63.0).astype(np.float16)
    d = d16.astype(np.float32)
    dmin = dmin16.astype(np.float32)
    d_safe = np.where(d > 0, d, 1.0)
    dmin_safe = np.where(dmin > 0, dmin, 1.0)
    sc = np.clip(np.rint(scale / d_safe[:, None]), 0, 63).astype(np.uint8)
    m = np.clip(np.rint(shift / dmin_safe[:, None]), 0, 63).astype(np.uint8)
    sc = np.where(d[:, None] > 0, sc, 0).astype(np.uint8)
    m = np.where(dmin[:, None] > 0, m, 0).astype(np.uint8)
    denom = d[:, None] * sc
    numer = sub + (dmin[:, None] * m)[:, :, None]
    q = np.zeros_like(numer)
    nz = denom > 0
    q[nz] = np.clip(np.rint(numer[nz] / denom[nz][:, None]), 0, 15)
    q = q.astype(np.uint8).reshape(nb, 256)

    scales = np.zeros((nb, 12), dtype=np.uint8)
    for j in range(8):
        ls, lm = sc[:, j], m[:, j]
        if j < 4:
            scales[:, j] = ls
            scales[:, j + 4] = lm
        else:
            scales[:, j + 4] = (ls & 0x0F) | ((lm & 0x0F) << 4)
            scales[:, j - 4] |= ((ls >> 4) << 6)
            scales[:, j] |= ((lm >> 4) << 6)

    g = q.reshape(nb, 4, 2, 32)
    qs = (g[:, :, 0, :] | (g[:, :, 1, :] << 4)).astype(np.uint8).reshape(nb, 128)

    out = np.empty((nb, 144), dtype=np.uint8)
    out[:, 0:2] = np.ascontiguousarray(d16).view(np.uint8).reshape(nb, 2)
    out[:, 2:4] = np.ascontiguousarray(dmin16).view(np.uint8).reshape(nb, 2)
    out[:, 4:16] = scales
    out[:, 16:144] = qs
    return out.tobytes()


class Model:
    """All shards of one model: name -> (GGUFFile, TensorInfo, memmap, shard path)."""

    def __init__(self, first: pathlib.Path):
        import re
        m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", first.name)
        paths = [first]
        if m:
            total = int(m.group(2))
            paths = [first.with_name(first.name[:m.start()] + "-%05d-of-%05d.gguf" % (i, total))
                     for i in range(1, total + 1)]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError("missing model shards (wait for the download): " + ", ".join(missing))
        self.paths = paths
        self.where = {}
        for p in paths:
            g = G.GGUFFile(p)
            mm = np.memmap(p, dtype=np.uint8, mode="r")
            for t in g.tensors:
                size = t.expected_bytes()
                if size is None or g.data_start + t.offset + size > mm.size:
                    raise ValueError(f"{p.name}: unsupported or truncated tensor {t.name}")
                if t.name in self.where:
                    raise ValueError(f"{p.name}: duplicate tensor {t.name}")
                self.where[t.name] = (g, t, mm, p)

    def bytes(self, name) -> np.ndarray:
        g, t, mm, _ = self.where[name]
        return tensor_bytes(mm, g, t)
ROLES = ("gate", "up", "down")
N_EXPERT = 512
ALIGN = 64


def read_index(path: pathlib.Path):
    rows, header = {}, []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            header.append(line)
            continue
        f = line.split()
        rows[f[0]] = f
    return header, rows


def tensor_bytes(mm, g, t) -> np.ndarray:
    n = t.expected_bytes()
    return mm[g.data_start + t.offset: g.data_start + t.offset + n]


def is_expert(name: str) -> bool:
    return name.startswith("blk.") and name.endswith(("_exps.weight",))


def index_standalone(src, out, model: Model, compat_bf16: bool = False, arch: str = "qwen4exp",
                     block_count: int | None = None) -> int:
    """Every non-expert tensor of the model: floats into dense.bin as stored (exact-BF16 F32 routers as BF16),
    quantized ones native-only.

    Fail-closed for glm5-next: a non-expert tensor that is neither float nor on the BF16 upgrade
    list may only pass if GLM5NEXT_NATIVE_OK names it (the Phase-4 native reader's set); anything
    else is a hard error.  The NextN/MTP block (blk.{block_count}.*, the runner skips MTP) is
    dropped from the pack entirely."""
    dropped = 0
    if not compat_bf16:
        for name, (_, t, _, _) in model.where.items():
            if needs_bf16(name, t.type_name, arch) and t.type_name != "BF16" and not (
                    t.type_name == "F32" and name.endswith(ROUTERS) and arch == "qwen4exp"):
                print(f"{name} is {t.type_name}, but the engine requires BF16; use --compat-bf16")
                return 1
    rows, at = [], 0
    served = 0
    converted = []
    dense_f16 = []
    # llama.cpp-layout qwen4exp GGUFs fuse four dense tensors (attn_qkv_gate, ssm_beta_alpha,
    # hc_*_down_inject); the engine reads them split. Expand each fused tensor into row views - byte-exact
    # slices of the same rows, the cuts tools/qwen4_split_gguf.py makes as a file, here as index entries
    # over the original shards, so no trunk copy has to be written.
    items = model.where
    if arch == "qwen4exp":
        meta = next(iter(model.where.values()))[0].metadata
        def _dim(key):
            v = meta.get("qwen4exp." + key)
            if v is None:
                raise ValueError(f"merged qwen4exp tensors need qwen4exp.{key}")
            return int(v)
        try:
            dims = {k: _dim(k) for k in
                    ("ssm.state_size", "ssm.group_count", "ssm.inner_size",
                     "hyper_connection.count", "hyper_connection.low_rank")}
        except ValueError as e:
            print(e)
            return 1
        def merged_parts(nm, tt):
            if len(tt.shape) != 2:
                return None
            R = int(tt.shape[1])
            st, inner = dims["ssm.state_size"], dims["ssm.inner_size"]
            if nm.endswith(".attn_qkv_gate.weight"):
                qkv_w = 2 * st * dims["ssm.group_count"] + inner
                if R != qkv_w + inner:
                    raise ValueError(f"{nm}: {R} rows is not qkv {qkv_w} + gate {inner}")
                pre = nm[: -len("attn_qkv_gate.weight")]
                return [(pre + "attn_qkv.weight", 0, qkv_w), (pre + "attn_gate.weight", qkv_w, R)]
            if nm.endswith(".ssm_beta_alpha.weight"):
                if R % 2:
                    raise ValueError(f"{nm}: odd row count {R} cannot split beta/alpha")
                pre = nm[: -len("ssm_beta_alpha.weight")]
                return [(pre + "ssm_beta.weight", 0, R // 2), (pre + "ssm_alpha.weight", R // 2, R)]
            for fused, parts in (("hc_attn_down_inject.weight", ("hc_attn_down.weight", "hc_attn_inject.weight")),
                                 ("hc_ffn_down_inject.weight", ("hc_ffn_down.weight", "hc_ffn_inject.weight"))):
                if nm.endswith(fused):
                    lr, hc = dims["hyper_connection.low_rank"], dims["hyper_connection.count"]
                    if R != lr + hc:
                        raise ValueError(f"{nm}: {R} rows is not down {lr} + inject {hc}")
                    pre = nm[: -len(fused)]
                    return [(pre + parts[0], 0, lr), (pre + parts[1], lr, R)]
            return None
        try:
            expanded = {}
            for nm, ent in model.where.items():
                parts = merged_parts(nm, ent[1])
                if not parts:
                    expanded[nm] = ent
                    continue
                tt0 = ent[1]
                row_bytes = tt0.expected_bytes() // int(tt0.shape[1])
                for pname, r0, r1 in parts:
                    tt = copy.copy(tt0)
                    tt.name = pname
                    tt.shape = (tt0.shape[0], r1 - r0) + tuple(tt0.shape[2:])
                    tt.offset += r0 * row_bytes
                    expanded[pname] = (ent[0], tt, ent[2], ent[3])
        except ValueError as e:
            print(e)
            return 1
        items = expanded
    with open(out / "dense.bin", "wb") as fo:
        for name, (g, t, mm, _) in items.items():
            if is_expert(t.name) or t.name in NOT_IN_PACK:
                continue
            # an NVFP4 tensor's `.scale` sidecar is folded into its values below; the sidecar itself
            # is not a tensor the engine reads, so it earns no row of its own
            if t.name.endswith(".scale"):
                wname = t.name[:-len(".scale")] + ".weight"
                if wname in items and items[wname][1].type_name == NVFP4:
                    continue
            if block_count is not None and name.startswith("blk."):
                il = name.split(".")[1]
                if il.isdigit() and int(il) >= block_count:
                    dropped += 1
                    continue
            # a trailing ne3 of 1 adds no bytes: some converters write glm5-next's conv weights as
            # [4, 1, 8192, 1] instead of [4, 1, 8192], and index_shape packs both as (4, 8192)
            dims = len(t.shape) - (len(t.shape) == 4 and int(t.shape[3]) == 1)
            if dims > 2 and not (arch in ("glm5-next", "glm5next") and dims == 3):
                print("tensor %s has %d dimensions; the index holds two" % (t.name, len(t.shape)))
                return 1
            ne0, ne1 = index_shape(t.shape)
            convert = compat_bf16 and needs_bf16(t.name, t.type_name, arch) and t.type_name != "BF16"
            to_f16 = dense_source_f16(t.name, t.type_name)
            # an NVFP4 shared-expert projection cannot be served natively (no NVFP4 dot in the engine);
            # it takes the resident-F16 dense form, exactly like a BF16 source tensor does
            nvfp4_dense = (t.type_name == NVFP4 and name.startswith("blk.")
                           and name.endswith(DENSE_PROJECTIONS))
            if t.type_name in FLOAT or convert or nvfp4_dense:
                raw = tensor_bytes(mm, g, t).tobytes()
                if nvfp4_dense:
                    values = nvfp4_scaled_values(items, t.name, t, mm, g)
                    if not np.isfinite(values).all():
                        raise ValueError(f"{t.name}: non-finite NVFP4 values")
                    narrowed = values.astype(np.float16)
                    if not np.isfinite(narrowed).all():
                        raise ValueError(f"{t.name}: NVFP4 values outside the F16 range")
                    raw = narrowed.tobytes()
                    kind = "5"
                    dense_f16.append({"name": t.name, "source_type": "NVFP4 (scale folded)", "bytes": len(raw)})
                elif to_f16:
                    # BF16 bits -> F32 -> F16 (round to nearest even).  Exact for every normal F16 range
                    # value; a magnitude below F16's smallest subnormal becomes 0, and above 65504 raises.
                    bits = np.frombuffer(raw, dtype=np.uint16)
                    values = (bits.astype(np.uint32) << 16).view(np.float32)
                    if not np.isfinite(values).all():
                        raise ValueError(f"{t.name}: non-finite BF16 values")
                    narrowed = values.astype(np.float16)
                    if not np.isfinite(narrowed).all():
                        raise ValueError(f"{t.name}: BF16 values outside the F16 range")
                    raw = narrowed.tobytes()
                    kind = "5"
                    dense_f16.append({"name": t.name, "source_type": "BF16", "bytes": len(raw)})
                elif t.name == "blk.1.ple_conv1d.weight" and t.type_name in ("BF16", "F32"):
                    # the engine's PLE block reads this one tensor as F16 bits (PleWeights::conv1d_f16);
                    # a BF16 source copied through would be reinterpreted as F16 and scramble layer 1
                    if t.type_name == "BF16":
                        bits = np.frombuffer(raw, dtype=np.uint16)
                        values = (bits.astype(np.uint32) << 16).view(np.float32)
                    else:
                        values = np.frombuffer(raw, dtype=np.float32)
                    if not np.isfinite(values).all():
                        raise ValueError(f"{t.name}: non-finite values")
                    narrowed = values.astype(np.float16)
                    if not np.isfinite(narrowed).all():
                        raise ValueError(f"{t.name}: values outside the F16 range")
                    raw = narrowed.tobytes()
                    kind = "5"
                    dense_f16.append({"name": t.name, "source_type": t.type_name + " (engine reads ple_conv1d as F16)",
                                      "bytes": len(raw)})
                elif convert:
                    if t.type_name == NVFP4:
                        raw = bf16_bytes_from_values(nvfp4_scaled_values(items, t.name, t, mm, g))
                        source_type = "NVFP4 (scale folded)"
                    else:
                        raw = bf16_bytes(np.frombuffer(raw, dtype=np.uint8), t.type_name)
                        source_type = t.type_name
                    kind = "4"
                    converted.append({"name": t.name, "source_type": source_type, "bytes": len(raw)})
                else:
                    kind = {"BF16": "4", "F16": "5", "F32": "2"}[t.type_name]
                if not convert and arch == "qwen4exp" and t.type_name == "F32" and t.name.endswith(ROUTERS):
                    u = np.frombuffer(raw, dtype=np.uint32)
                    if np.count_nonzero(u & 0xFFFF):
                        print("router %s is F32 with values that are not BF16; the engine's router is BF16" % t.name)
                        return 1
                    raw = (u >> 16).astype(np.uint16).tobytes()     # the exact BF16 values
                    kind = "4"
                rows.append([t.name, "0", kind, str(at), str(len(raw)), "0", str(len(raw)), str(ne0), str(ne1),
                             "0", "0", "1"] + ["0"] * 7)
                fo.write(raw)
                pad = (-len(raw)) % ALIGN
                fo.write(b"\0" * pad)
                at += len(raw) + pad
            elif t.type_name == NVFP4:
                print("%s is NVFP4: not a dense projection, not on the BF16 list and not a routed expert, "
                      "so no pack form covers it; refusing to write a native row the engine cannot serve" % t.name)
                return 1
            elif arch in ("glm5-next", "glm5next") and not name.endswith(GLM5NEXT_NATIVE_OK):
                print("%s is %s: not on the BF16 upgrade list nor the glm5-next native set "
                      "(GLM5NEXT_NATIVE_OK); refusing to pack it silently" % (t.name, t.type_name))
                return 1
            else:
                served += 1
                rows.append([t.name, "0", "0", "0", "0", "0", "0", str(ne0), str(ne1), "8", "0", "32"] + ["0"] * 7)
    if dropped:
        # (#327: "the runner skips MTP" read as drafting off - it is not: the engine reads the block from the model's
        #  files itself)
        print("NextN/MTP: %d tensors of blk.%d+ left out of the pack - %s" % (
            dropped, block_count, "the MTP drafter is built from them by tools/mtp_from_gguf.py" if arch == "qwen4exp"
            else "the engine reads the MTP draft block from the model's files itself"))
    write_index(out, rows, src, served, 0)
    if compat_bf16:
        (out / "compat-bf16.json").write_text(json.dumps({
            "source": str(src), "rounding": "nearest-even", "tensors": converted,
            "dense_bf16_to_f16": dense_f16,
        }, indent=2) + "\n", encoding="utf-8")
        print("compat-bf16: %d tensors, %.2f GiB; expert and PLE table bytes unchanged"
              % (len(converted), sum(t["bytes"] for t in converted) / 2**30))
    if dense_f16:
        print("dense -> F16: %d tensors, %.2f GiB (the engine's resident-F16 projection path)"
              % (len(dense_f16), sum(t["bytes"] for t in dense_f16) / 2**30))
    return 0


def write_index(out, rows, src, served, n_extra):
    at = 0
    for r in rows:
        r[5] = str(at)
        at += (int(r[6]) + ALIGN - 1) // ALIGN * ALIGN
    with open(out / "index.txt", "w", encoding="utf-8", newline="\n") as fo:
        fo.write("# strata pack index v3 -- generated by tools/iq_pack.py (native experts) from %s\n" % src.name)
        fo.write("# align %d pool %d tensors %d\n" % (ALIGN, at, len(rows)))
        for r in rows:
            fo.write(" ".join(r) + "\n")
    print("index.txt: %d tensors, %d served natively, %d in extra.bin, arena %.2f GiB"
          % (len(rows), served, n_extra, at / 2**30))


def index_from_base(a, src, base, out, g, T, mm) -> int:
    base_src = pathlib.Path(json.loads((base / "manifest.json").read_text(encoding="utf-8"))["source"]["shard1"])
    if not base_src.exists():
        print("cannot find the base pack's shard 1 from its manifest.json")
        return 1
    bg = G.GGUFFile(base_src)
    BT = {t.name: t for t in bg.tensors}
    bmm = np.memmap(base_src, dtype=np.uint8, mode="r")
    header, rows = read_index(base / "index.txt")
    new_rows, extra = [], []
    served = 0
    for name, f in rows.items():
        t, bt = T.get(name), BT.get(name)
        if t is None or bt is None:
            print("tensor %s missing from one of the models" % name)
            return 1
        if t.type_name in FLOAT and bt.type_name in FLOAT:
            if t.type_name != bt.type_name or t.shape != bt.shape or \
                    not np.array_equal(tensor_bytes(mm, g, t), tensor_bytes(bmm, bg, bt)):
                print("float tensor %s differs from the base model; this pack cannot reuse its dense.bin" % name)
                return 1
            new_rows.append(list(f))
        elif t.type_name in FLOAT:
            if t.type_name != "BF16":
                print("unexpected float type %s for %s" % (t.type_name, name))
                return 1
            nbytes = t.expected_bytes()
            off = sum(len(b) + (-len(b)) % ALIGN for b in extra)
            extra.append(tensor_bytes(mm, g, t).tobytes())
            # file 3 = extra.bin, raw BF16 (index kind 4)
            new_rows.append([name, "3", "4", str(off), str(nbytes), "0", str(nbytes), f[7], f[8]] + ["0"] * 10)
        else:
            served += 1
            new_rows.append([name, f[1], "0", "0", "0", "0", "0", f[7], f[8], "8", "0", "32"] + ["0"] * 7)
    write_index(out, new_rows, src, served, len(extra))
    with open(out / "extra.bin", "wb") as fo:
        for b in extra:
            fo.write(b)
            fo.write(b"\0" * ((-len(b)) % ALIGN))
    dense = out / "dense.bin"
    if not dense.exists():
        try:
            os.link(base / "dense.bin", dense)
        except OSError:
            shutil.copyfile(base / "dense.bin", dense)
    if (base / "tokenizer").exists() and not (out / "tokenizer").exists():
        shutil.copytree(base / "tokenizer", out / "tokenizer")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="the model's shard 1")
    ap.add_argument("--base", help="optional: a Q2_0 canonical pack whose dense.bin holds the shared float tensors")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-experts", action="store_true", help="rewrite the index only")
    ap.add_argument("--compat-bf16", action="store_true",
                    help="dequantize small non-native projections to BF16 for ordinary Qwen4Exp GGUFs "
                         "(rounds weights; leaves experts and the PLE table unchanged)")
    ap.add_argument("--experts-bin", action="store_true",
                    help="also write experts.bin (the engine otherwise reads the experts from the GGUF itself; "
                         "for NVFP4 gate/up it holds the Q4_K requantization the engine otherwise makes per stage)")
    a = ap.parse_args()
    if a.compat_bf16 and a.base:
        ap.error("--compat-bf16 cannot reuse --base dense weights")
    # HF snapshot files are symlinks to hash-named blobs. Keep the shard filename for discovery.
    src = pathlib.Path(a.gguf).absolute()
    base = pathlib.Path(a.base).resolve() if a.base else None
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    g = G.GGUFFile(src)
    mm = np.memmap(src, dtype=np.uint8, mode="r")
    arch = str(g.metadata.get("general.architecture", ""))
    if arch not in ARCHITECTURES:
        print("general.architecture is %r; the packer knows %s" % (arch, " and ".join(ARCHITECTURES)))
        return 1
    if arch in ("glm5-next", "glm5next"):
        # two spellings in the wild: llama.cpp's canonical "glm5-next" (llama-arch.cpp L156) and
        # unsloth's "glm5next" - the KV PREFIX follows the same spelling, so it is read per file
        prefix = "glm5-next." if arch == "glm5-next" else "glm5next."
        print("%s: packing for the Glm5Model runner (quantized dense served natively; the driver "
              "gate remains closed until the pack wiring lands)" % arch)
    block_count = None
    trunk = None
    # (a Qwen GGUF with its MTP block - qwen4exp, nextn_predict_layers 1, block_count 49 - the same: the trunk only)
    if arch not in ("glm5-next", "glm5next"):
        prefix = arch + "."
    if arch in ("glm5-next", "glm5next") or int(g.metadata.get(prefix + "nextn_predict_layers", 0) or 0) > 0:
        bc = g.metadata.get(prefix + "block_count")
        if bc is None:
            print("%s: %sblock_count is missing; cannot tell the trunk from the NextN block" % (arch, prefix))
            return 1
        block_count = int(bc)
        # the NextN/MTP layer counts INTO block_count in the wild (unsloth ships 46 with
        # nextn_predict_layers 1): the servable trunk is what is left after subtracting it
        nextn = int(g.metadata.get(prefix + "nextn_predict_layers", 0) or 0)
        trunk = block_count - nextn
        if trunk < 1:
            print("%s: block_count %d - nextn %d leaves no trunk" % (arch, block_count, nextn))
            return 1
        print("%s: block_count %d, nextn %d -> trunk layers 0..%d" % (arch, block_count, nextn, trunk - 1))
    model = Model(src)
    T = {n: w[1] for n, w in model.where.items()}
    if len(model.paths) > 1:
        print("model shards: " + ", ".join(p.name for p in model.paths))
    if a.base:
        if any(w[3] != src for w in model.where.values() if not w[1].name in NOT_IN_PACK):
            print("--base needs a model whose tensors are all in shard 1")
            return 1
        rc = index_from_base(a, src, base, out, g, {t.name: t for t in g.tensors}, mm)
    else:
        rc = index_standalone(src, out, model, a.compat_bf16, arch, trunk)
    if rc:
        return rc
    if not (out / "tokenizer" / "vocab.json").exists() or not (out / "tokenizer" / "chat_template.jinja").exists():
        subprocess.run([sys.executable, str(HERE / "strata_tokenizer.py"), "--gguf", str(src), "--out", str(out)],
                       check=True)   # writes <out>/tokenizer/

    # ---- the experts
    if trunk is not None:
        # the trunk only: the NextN/MTP layer ships its own experts (a full extra layer) and the
        # runner skips MTP - deriving n_layers from the max expert index would pack the NextN
        # layer as a servable layer the driver must never see
        n_layers = trunk
        trunk_experts = [n for n in T if n.endswith("_exps.weight")
                         and n.startswith("blk.") and 0 <= int(n.split(".")[1]) < trunk]
        if not trunk_experts:
            print("%s: no routed experts in the trunk; the pack has nothing to serve" % arch)
            return 1
        dropped_experts = sum(1 for n in T if n.startswith("blk.%d." % trunk) and n.endswith("_exps.weight"))
        if dropped_experts:
            print("%s: %d NextN expert tensors present (blk.%d.*); the trunk keeps layers 0..%d"
                  % (arch, dropped_experts, trunk, trunk - 1))
    else:
        n_layers = 1 + max(int(n.split(".")[1]) for n in T if n.startswith("blk.") and n.endswith("_exps.weight"))
    # the MoE layers only: the leading dense blocks ship no router and no experts.  The key is read
    # under the model's OWN architecture prefix (qwen4exp has dense layers 0-2; qwen35moe has none,
    # so the key is absent and `lead` is 0 - every layer is MoE, which is the architecture's shape).
    lead = int(g.metadata.get(prefix + "leading_dense_block_count", 0) or 0)
    moe_layers = [l for l in range(n_layers) if l >= lead]
    first_moe = moe_layers[0]
    n_expert = int(T["blk.%d.ffn_gate_inp.weight" % first_moe].shape[1])  # router rows = experts kept
    if any(int(T["blk.%d.ffn_gate_inp.weight" % l].shape[1]) != n_expert for l in moe_layers):
        print("the routers disagree on the expert count; a per-layer pruned model cannot be packed")
        return 1
    layout, offset = [], 0
    nvfp4_expert_layers = 0
    for l in moe_layers:
        ts = [T["blk.%d.ffn_%s_exps.weight" % (l, r)] for r in ROLES]
        per_src = [t.expected_bytes() // n_expert for t in ts]
        per, tys = [], []
        for t in ts[:2]:
            if t.type_name == NVFP4:
                # requantized to Q4_K in experts.bin below (scale folded in); 144 B per 256 values is
                # the same 0.5625 B/value NVFP4 occupies, so the blob size does not move
                elems = t.elements // n_expert
                if elems % 256:
                    print("%s: %d values per expert is not a multiple of 256; cannot requantize NVFP4 to Q4_K"
                          % (t.name, elems))
                    return 1
                per.append(elems // 256 * 144)
                # with --experts-bin the blob in the file is Q4_K; without it the engine converts the
                # GGUF's NVFP4 slices to Q4_K as it stages them (same byte count), so the layout names
                # the source type and no 18 GiB experts.bin duplicate is written
                tys.append(Q4_K_TYPE if a.experts_bin else t.type_id)
                nvfp4_expert_layers += 1
            else:
                per.append(t.expected_bytes() // n_expert)
                tys.append(t.type_id)
        per.append(per_src[2])
        tys.append(ts[2].type_id)
        # Gate and up may differ in type: a mixed-quant model (Apex-35B keeps IQ3_S gate with Q5_K up and
        # down in its last MoE layer) is legal.  The blob is still [gate rows | up rows | down rows], and the
        # engine reads the up rows with up_type and its own row stride (native_experts.txt v5).
        blob = per[0] + per[1] + per[2]
        layout.append((l, tys[0], tys[1], tys[2], offset, blob, ts))
        offset += blob * n_expert
    with open(out / "native_experts.txt", "w", encoding="utf-8", newline="\n") as fo:
        straddle = any(len({w[3] for w in (model.where[t.name] for t in ts)}) != 1
                       for _, _, _, _, _, _, ts in layout)
        # v5: at least one layer's gate and up differ in type (three type fields); else v3/v4 (one gu_type).
        mixed = any(gt != ut for _, gt, ut, _, _, _, _ in layout)
        version = "v5" if mixed else ("v4" if straddle else "v3")
        fo.write("# strata native experts %s: layer %s offset blob_bytes gate_off up_off down_off "
                 "[shard | gate_shard up_shard down_shard] "
                 "(n_expert %d, total %d; absolute offsets in %s, or in the named shard(s) beside it)\n"
                 % (version, "gate_type up_type d_type" if mixed else "gu_type d_type", n_expert, offset, src.name))
        for l, gt, ut, dt, off, blob, ts in layout:
            ws = [model.where[t.name] for t in ts]
            shards = [w[3] for w in ws]
            # each role's offset is absolute in ITS OWN named shard: the data_start of the
            # file that holds the tensor + the tensor's data-section offset.  (Using the
            # gate role's file for every role put layer 25's down 7616 bytes low in the
            # UD-IQ1_S pack: gate/up sat in one shard, down in another.)
            offs = [w[0].data_start + t.offset for w, t in zip(ws, ts)]
            tys = "%d %d %d" % (gt, ut, dt) if mixed else "%d %d" % (gt, dt)
            if len(set(shards)) == 1:
                # v3 row: one shard for the whole blob (omitted when it is shard 1)
                line = "%d %s %d %d %d %d %d" % (l, tys, off, blob, *offs)
                fo.write(line + ("" if shards[0] == src else " " + shards[0].name) + "\n")
            else:
                # v4 row: the layer straddles shards (a shard boundary inside a layer); each
                # role names its own file - shard 1 by name too: the engine splits the row on
                # whitespace, so an empty name would vanish and shift the others.  The engine
                # reads every role from its own shard (gate_shard / up_shard / down_shard) and
                # checks each offset against that shard's directory at load, so gate and up may
                # sit in different files too (a split by size can cut between them).
                names = [s.name for s in shards]
                fo.write("%d %s %d %d %d %d %d %s\n"
                         % (l, tys, off, blob, *offs, " ".join(names)))
    # NVFP4 gate/up experts are converted to Q4_K by the engine as it stages them from the GGUF, so
    # experts.bin is written only when asked for (--experts-bin: the requantized copy, for the mmap path)
    write_experts_bin = a.experts_bin
    if a.skip_experts or not write_experts_bin:
        if (out / "experts.bin").exists() and not a.experts_bin:
            print("note: %s/experts.bin exists; the engine reads it instead of the GGUF" % out)
        elif nvfp4_expert_layers:
            print("NVFP4 experts: left in the GGUF (the engine converts them to Q4_K as it stages them; "
                  "no experts.bin written)")
        return 0
    path = out / "experts.bin"
    # a requantized blob is the same size as the NVFP4 one it replaces, so a stale experts.bin from an
    # older pack of this file has exactly the right size and exactly the wrong bytes: never keep it
    if path.exists() and path.stat().st_size == offset and not nvfp4_expert_layers:
        print("experts.bin exists with the right size; not rewritten")
        return 0
    with open(path, "wb") as fo:
        for l, gt, ut, dt, off, blob, ts in layout:
            parts = []
            for role, t in enumerate(ts):
                if role < 2 and t.type_name == NVFP4:
                    tg, _, tmm, _ = model.where[t.name]
                    enc = q4k_bytes(nvfp4_scaled_values(model.where, t.name, t, tmm, tg))
                    parts.append(np.frombuffer(enc, dtype=np.uint8).reshape(n_expert, -1))
                else:
                    parts.append(model.bytes(t.name).reshape(n_expert, -1))
            chunk = np.concatenate(parts, axis=1)          # (n_expert, blob): gate | up | down per expert
            assert chunk.shape == (n_expert, blob)
            fo.write(chunk.tobytes())
            if l % 8 == 0:
                print("  layer %2d  %-8s/%-7s blob %8d  at %.2f GiB" % (l, ts[0].type_name, ts[2].type_name, blob,
                                                                        off / 2**30), flush=True)
    print("experts.bin: %d layers, %.2f GiB%s" % (n_layers, offset / 2**30,
          "; NVFP4 gate/up requantized to Q4_K with .scale folded in" if nvfp4_expert_layers else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

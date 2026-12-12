#!/usr/bin/env python3
"""Build an opt-in Q2_K shadow sidecar for a native Qwen35Moe GGUF (Mantiq Fast Mode).

Only the ROUTED experts are shadowed; dense/shared weights stay in their original format. For every
(layer, expert) the sidecar stores [gate rows | up rows | down rows] as Q2_K blocks, in exactly the
layout `native_experts.txt` describes, so the engine needs no new kernel: ggml type 10 (Q2_K) is
already dispatched by the native expert, CPU-pool, verify and prefill paths.

    python tools/shadow_pack.py \
        --gguf C:\\gguf\\Qwopus\\...\\Qwopus3.6-35B-A3B-Coder-MTP-Q4_K_M.gguf \
        --pack "C:\\tmp3\\project-mantiq\\models_cfg\\packs\\Qwopus3.6 35B A3B Coder MTP Q4_K_M" \
        --out  C:\\tmp3\\shadow-qwopus-q2k

Then run Mantiq with `MNTQ_SHADOW=<out>`. Without that variable nothing changes.

This is LOSSY (2-bit experts): it cuts RAM/NVMe bytes per token roughly in half, at a small cost in
answer quality. Build takes several minutes and writes about half the size of the original expert set.
"""
import argparse
import ctypes
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from _paths import add_gguf_py  # noqa: E402

add_gguf_py()
import gguf  # noqa: E402

# ggml's ggml_quantize_chunk works in ik_bin\ggml.dll; its dequantize_row_* exports are stubs, so all
# dequantization here goes through gguf.quants.dequantize (verified against the ggml formula).
DEFAULT_DLL = r"C:\tmp3\ik_bin\ggml.dll"
BLOCK_BYTES = {gguf.GGMLQuantizationType.Q2_K: 84, gguf.GGMLQuantizationType.Q3_K: 110,
               gguf.GGMLQuantizationType.Q4_K: 144, gguf.GGMLQuantizationType.Q5_K: 176,
               gguf.GGMLQuantizationType.Q6_K: 210, gguf.GGMLQuantizationType.NVFP4: 36}
TARGET = gguf.GGMLQuantizationType.Q2_K
TARGET_TYPE = 10        # GGML_TYPE_Q2_K
QK = 256                # elements per K-quant block
GU_ROWS = 512           # gate/up rows per expert (expert_feed_forward_length)
DOWN_ROWS = 2048        # down rows per expert (embedding_length)
EXPERTS_PER_CHUNK = 32


def ggml_lib(path):
    lib = ctypes.CDLL(path)
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    return lib


def quantize(lib, floats, n_per_row):
    """One call for a chunk of rows; returns a contiguous uint8 array of Q2_K blocks."""
    # gguf.quants.dequantize returns one row per 256-element block; ggml_quantize_chunk counts rows of
    # n_per_row ELEMENTS (8 blocks for gate/up, 2 for down). Reshape before computing the row count.
    floats = np.ascontiguousarray(floats, dtype=np.float32).reshape(-1, n_per_row)
    rows = floats.shape[0]
    out = np.empty((rows, ggml_row_bytes(n_per_row)), dtype=np.uint8)
    got = lib.ggml_quantize_chunk(TARGET_TYPE, floats.ctypes.data, out.ctypes.data,
                                  0, rows, n_per_row, None)
    want = out.size
    if got != want:
        raise RuntimeError(f"ggml_quantize_chunk wrote {got} B, expected {want}")
    return out


def ggml_row_bytes(n):
    return (n // QK) * BLOCK_BYTES[TARGET]


def read_manifest(pack):
    """(n_layers, n_expert) from the pack's native_experts.txt header and rows."""
    lines = [x for x in (Path(pack) / "native_experts.txt").read_text(encoding="utf-8").splitlines()
             if x.strip() and not x.lstrip().startswith("#")]
    layers = [int(x.split()[0]) for x in lines]
    n_expert = 256
    header = (Path(pack) / "native_experts.txt").read_text(encoding="utf-8")
    at = header.find("(n_expert ")
    if at >= 0:
        import re
        n_expert = int(re.search(r"\d+", header[at + 10:]).group())
    return max(layers) + 1, n_expert


def _build_layer(job):
    """One layer's shadow blobs to its temp file: (layer, gguf, dll, n_expert, tmp_path) -> (layer, bytes)."""
    layer, gguf_path, dll_path, n_expert, tmp_path = job
    r = gguf.GGUFReader(str(gguf_path))
    tensors = {t.name: t for t in r.tensors}
    lib = ggml_lib(dll_path)
    names = [f"blk.{layer}.ffn_{role}_exps.weight" for role in ("gate", "up", "down")]
    ts = [tensors.get(n) for n in names]
    if any(t is None for t in ts):
        raise RuntimeError(f"layer {layer}: missing {[n for n, t in zip(names, ts) if t is None]}")
    src_types = [t.tensor_type for t in ts]
    if src_types[0] != src_types[1]:
        raise RuntimeError(f"layer {layer}: gate/up have different types {src_types[:2]}")
    arrays = [np.asarray(t.data) for t in ts]
    if arrays[0].shape[1] != GU_ROWS or arrays[2].shape[1] != DOWN_ROWS:
        raise RuntimeError(f"layer {layer}: unexpected expert shapes {[a.shape for a in arrays]}")
    gu_row = ggml_row_bytes(2048)
    d_row = ggml_row_bytes(512)
    blob = GU_ROWS * gu_row * 2 + DOWN_ROWS * d_row
    written = 0
    with open(tmp_path, "wb") as f:
        for e0 in range(0, n_expert, EXPERTS_PER_CHUNK):
            e1 = min(n_expert, e0 + EXPERTS_PER_CHUNK)
            n = e1 - e0
            parts = []
            for role in range(3):
                qtype = gguf.GGMLQuantizationType(int(src_types[role]))
                bb = BLOCK_BYTES.get(qtype)
                if bb is None:
                    raise RuntimeError(f"layer {layer}: unsupported source type {src_types[role]}")
                raw = arrays[role][e0:e1].reshape(-1, bb)
                floats = gguf.quants.dequantize(raw, qtype).astype(np.float32)
                if role < 2 and int(src_types[role]) == int(gguf.GGMLQuantizationType.NVFP4):
                    sname = f"blk.{layer}.ffn_{'gate' if role == 0 else 'up'}_exps.scale"
                    st = tensors.get(sname)
                    if st is None:
                        raise RuntimeError(f"layer {layer}: NVFP4 but {sname} is missing")
                    sc = np.asarray(st.data, dtype=np.float32).ravel()
                    if sc.size != 1 and sc.size < e1:
                        raise RuntimeError(f"layer {layer}: {sname} has {sc.size} values for {n_expert} experts")
                    floats = floats.reshape(n, GU_ROWS, -1)
                    floats = floats * (float(sc[0]) if sc.size == 1 else sc[e0:e1].reshape(n, 1, 1))
                    floats = floats.reshape(-1, 2048)
                q = quantize(lib, floats, 2048 if role < 2 else 512)
                parts.append(q.reshape(n, GU_ROWS if role < 2 else DOWN_ROWS, -1))
            for i in range(n):
                for p in parts:
                    f.write(p[i].tobytes())
            written += n * blob
    return layer, written


def build(args):
    t0 = time.time()
    n_layers, n_expert = read_manifest(args.pack)
    if args.max_layers:
        n_layers = min(n_layers, args.max_layers)
    if args.max_experts:
        n_expert = min(n_expert, args.max_experts)
    r = gguf.GGUFReader(str(args.gguf))
    tensors = {t.name: t for t in r.tensors}
    lib = ggml_lib(args.dll)

    gu_row = ggml_row_bytes(2048)
    d_row = ggml_row_bytes(512)
    up_off = GU_ROWS * gu_row
    down_off = up_off + GU_ROWS * gu_row   # up and down share the Q2_K row width here
    blob = down_off + DOWN_ROWS * d_row
    total = n_layers * n_expert * blob

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = [f"# strata native experts v3: layer gu_type d_type offset blob_bytes "
                f"(n_expert {n_expert}, total {total}; Q2_K shadow of the routed experts, "
                f"built by tools/shadow_pack.py)"]
    written = 0
    with open(out_dir / "experts.bin", "wb") as f:
        for layer in range(n_layers):
            names = [f"blk.{layer}.ffn_{role}_exps.weight" for role in ("gate", "up", "down")]
            ts = [tensors.get(n) for n in names]
            if any(t is None for t in ts):
                raise RuntimeError(f"layer {layer}: missing {[n for n, t in zip(names, ts) if t is None]}")
            src_types = [t.tensor_type for t in ts]
            if src_types[0] != src_types[1]:
                raise RuntimeError(f"layer {layer}: gate/up have different types {src_types[:2]}")
            arrays = [np.asarray(t.data) for t in ts]
            if arrays[0].shape[1] != GU_ROWS or arrays[2].shape[1] != DOWN_ROWS:
                raise RuntimeError(f"layer {layer}: unexpected expert shapes "
                                   f"{[a.shape for a in arrays]}")
            manifest.append(f"{layer} {TARGET_TYPE} {TARGET_TYPE} {written} {blob}")
            for e0 in range(0, n_expert, EXPERTS_PER_CHUNK):
                e1 = min(n_expert, e0 + EXPERTS_PER_CHUNK)
                n = e1 - e0
                parts = []
                for role in range(3):
                    qtype = gguf.GGMLQuantizationType(int(src_types[role]))
                    bb = BLOCK_BYTES.get(qtype)
                    if bb is None:
                        raise RuntimeError(f"layer {layer}: unsupported source type {src_types[role]}")
                    raw = arrays[role][e0:e1].reshape(-1, bb)
                    floats = gguf.quants.dequantize(raw, qtype).astype(np.float32)
                    if role < 2 and int(src_types[role]) == int(gguf.GGMLQuantizationType.NVFP4):
                        # ModelOpt NVFP4: the .scale sidecar is a per-expert multiplier the dequantizer
                        # does not apply (same folding iq_pack.py does for the dense tensors)
                        sname = f"blk.{layer}.ffn_{'gate' if role == 0 else 'up'}_exps.scale"
                        st = tensors.get(sname)
                        if st is None:
                            raise RuntimeError(f"layer {layer}: NVFP4 but {sname} is missing")
                        sc = np.asarray(st.data, dtype=np.float32).ravel()
                        if sc.size != 1 and sc.size < e1:
                            raise RuntimeError(f"layer {layer}: {sname} has {sc.size} values for {n_expert} experts")
                        floats = floats.reshape(n, GU_ROWS, -1)
                        floats = floats * (float(sc[0]) if sc.size == 1 else sc[e0:e1].reshape(n, 1, 1))
                        floats = floats.reshape(-1, 2048)
                    q = quantize(lib, floats, 2048 if role < 2 else 512)
                    parts.append(q.reshape(n, GU_ROWS if role < 2 else DOWN_ROWS, -1))
                for i in range(n):
                    for p in parts:
                        f.write(p[i].tobytes())
                written += n * blob
            print(f"layer {layer + 1}/{n_layers}: {written / (1 << 30):.2f} GiB, "
                  f"{time.time() - t0:.0f}s", flush=True)
    size = (out_dir / "experts.bin").stat().st_size
    if size != total:
        raise RuntimeError(f"experts.bin is {size} B, manifest requires {total}")
    (out_dir / "native_experts.txt").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    print(f"done: {out_dir} ({size / (1 << 30):.2f} GiB, {n_layers} layers x {n_expert} experts, "
          f"{time.time() - t0:.0f}s)")
    print("run with: MNTQ_SHADOW=" + str(out_dir))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gguf", required=True)
    p.add_argument("--pack", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dll", default=os.environ.get("MNTQ_GGML_DLL", DEFAULT_DLL))
    p.add_argument("--max-layers", type=int, default=0, help="smoke test: only the first N layers")
    p.add_argument("--max-experts", type=int, default=0, help="smoke test: only the first N experts")
    build(p.parse_args())

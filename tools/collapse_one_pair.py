"""Collapse adjacent GDN blocks 1 and 2 of the source qwen35 GGUF into one block.

Source:  $COLLAPSE_SRC (default Qwen3.8-27B-UD-IQ1_S.gguf)
Output:  $COLLAPSE_DST (default pair1_2_f16.gguf)

Mapping (old -> new block index):
    old 0        -> new 0   (GDN, raw copy)
    old 1, old 2 -> new 1   (GDN, merged: 14 tensors dequantized, averaged, F32)
    old k >= 3   -> new k-1 (raw copy, renamed)

Metadata: copy every key verbatim except qwen35.block_count (64 -> 63),
qwen35.full_attention_interval (kept at 4), and the new
qwen35.attention.recurrent_layers BOOL array of length 63.

Usage:
    python collapse_one_pair.py [--no-recurrent-array] [--no-verify-raw]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, r"C:\tmp4\llama-src\gguf-py")
sys.path.insert(0, r"C:\tmp4\mantiq\tools")

import gguf  # noqa: E402
from gguf import GGUFReader, GGUFValueType, GGMLQuantizationType, GGUFWriter  # noqa: E402
from gguf.quants import dequantize  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402

SRC = Path(os.environ.get("COLLAPSE_SRC", "Qwen3.8-27B-UD-IQ1_S.gguf"))
DST = Path(os.environ.get("COLLAPSE_DST", "pair1_2_f16.gguf"))
OLD_BLOCKS = 64
NEW_BLOCKS = 63
MERGE_OLD = (1, 2)
NEW_MERGED = 1

# The 14 GDN tensors, in a deterministic (file-like alphabetical) order.
GDN_SUFFIXES = [
    "attn_gate.weight",
    "attn_norm.weight",
    "attn_qkv.weight",
    "ffn_down.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "post_attention_norm.weight",
    "ssm_a",
    "ssm_alpha.weight",
    "ssm_beta.weight",
    "ssm_conv1d.weight",
    "ssm_dt.bias",
    "ssm_norm.weight",
    "ssm_out.weight",
]

BLOCK_RE = re.compile(r"^blk\.(\d+)\.")

VIRTUAL_META_KEYS = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count"}
COPIED_ARCH_KEY = "general.architecture"


def log(msg: str) -> None:
    print(msg, flush=True)


def old_to_new(old: int) -> int:
    if old in MERGE_OLD:
        return NEW_MERGED
    if old < min(MERGE_OLD):
        return old
    return old - len(MERGE_OLD) + 1


def sha256_range(path: Path, offset: int, size: int, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        fh.seek(offset)
        remaining = size
        while remaining:
            b = fh.read(min(chunk, remaining))
            if not b:
                raise IOError(f"short read from {path} at {offset}")
            h.update(b)
            remaining -= len(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-recurrent-array", action="store_true",
                    help="Retry without qwen35.attention.recurrent_layers (array)")
    ap.add_argument("--no-verify-raw", action="store_true",
                    help="Skip byte-identical verification of copied tensors")
    args = ap.parse_args()

    t_start = time.time()
    if not SRC.exists():
        log(f"ERROR: source not found: {SRC}")
        return 2
    DST.parent.mkdir(parents=True, exist_ok=True)

    log(f"Reading source tensor info: {SRC} ({SRC.stat().st_size} bytes)")
    src_reader = GGUFReader(SRC)
    src_simple = GGUFFile(SRC)
    log(f"Source: {len(src_reader.tensors)} tensors, "
        f"{len([k for k in src_reader.fields if k not in VIRTUAL_META_KEYS])} metadata keys")

    # --- validate source layout -------------------------------------------------
    by_name = {t.name: t for t in src_reader.tensors}
    if len(by_name) != len(src_reader.tensors):
        raise RuntimeError("duplicate tensor names in source")

    old_blocks: dict[int, set[str]] = {}
    for t in src_reader.tensors:
        m = BLOCK_RE.match(t.name)
        if m:
            old_blocks.setdefault(int(m.group(1)), set()).add(t.name[len(f"blk.{m.group(1)}."):])
    if sorted(old_blocks) != list(range(OLD_BLOCKS)):
        raise RuntimeError(f"unexpected block indices: {sorted(old_blocks)[:5]}...{sorted(old_blocks)[-5:]}")

    old_is_recr: dict[int, bool] = {}
    for k in sorted(old_blocks):
        old_is_recr[k] = "ssm_a" in old_blocks[k]
    src_pattern = "".join("G" if old_is_recr[k] else "F" for k in range(OLD_BLOCKS))
    log(f"Source GDN/FA pattern: {src_pattern}")
    if src_pattern[:8] != "GGGFGGGF":
        raise RuntimeError(f"unexpected leading pattern: {src_pattern[:8]}")

    for k in MERGE_OLD:
        missing = [s for s in GDN_SUFFIXES if f"blk.{k}.{s}" not in by_name]
        if missing:
            raise RuntimeError(f"old block {k} missing GDN tensors: {missing}")
    if len(old_blocks[1]) != len(GDN_SUFFIXES) or len(old_blocks[2]) != len(GDN_SUFFIXES):
        raise RuntimeError(f"old blocks 1/2 tensor sets unexpected: "
                           f"{len(old_blocks[1])} / {len(old_blocks[2])}")

    # recurrent_layers derived from the mapping, not hardcoded.
    new_is_recr: list[bool] = []
    for new in range(NEW_BLOCKS):
        olds = [o for o in range(OLD_BLOCKS) if old_to_new(o) == new]
        if not olds:
            raise RuntimeError(f"no old block maps to new {new}")
        new_is_recr.append(any(old_is_recr[o] for o in olds))
    pattern_new = "".join("G" if x else "F" for x in new_is_recr)
    log(f"Derived new recurrent_layers ({len(new_is_recr)}): {pattern_new}")
    if len(new_is_recr) != NEW_BLOCKS:
        raise RuntimeError("recurrent_layers length mismatch")
    if new_is_recr[0] is not True or new_is_recr[1] is not True or new_is_recr[2] is not False:
        raise RuntimeError("mapping sanity check failed on first three new layers")

    # --- writer -----------------------------------------------------------------
    writer = GGUFWriter(DST, arch="qwen35", use_temp_file=True,
                        endianess=gguf.GGUFEndian.LITTLE)
    writer.data_alignment = int(src_reader.fields.get("general.alignment").contents()) \
        if "general.alignment" in src_reader.fields else 32

    meta_copied = 0
    for key, field in src_reader.fields.items():
        if key in VIRTUAL_META_KEYS or key == COPIED_ARCH_KEY:
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == GGUFValueType.ARRAY else None
        value = field.contents()
        if key == "qwen35.block_count":
            value = NEW_BLOCKS
        elif key == "qwen35.full_attention_interval":
            value = 4
        writer.add_key_value(key, value, val_type, sub_type=sub_type)
        meta_copied += 1
    if not args.no_recurrent_array:
        writer.add_recurrent_layers(new_is_recr)
        log("Metadata: wrote qwen35.attention.recurrent_layers as BOOL array")
    else:
        log("Metadata: NO recurrent_layers array (--no-recurrent-array)")
    log(f"Metadata: copied/overrode {meta_copied} keys (plus general.architecture from writer)")

    # --- tensors ----------------------------------------------------------------
    merged_added = False
    copied = 0
    merged = 0
    raw_bytes_copied = 0
    for t in src_reader.tensors:
        m = BLOCK_RE.match(t.name)
        old = int(m.group(1)) if m else None

        if old in MERGE_OLD:
            if not merged_added:
                log("Merging old blocks 1 and 2 -> new block 1")
                for suffix in GDN_SUFFIXES:
                    n1 = f"blk.{MERGE_OLD[0]}.{suffix}"
                    n2 = f"blk.{MERGE_OLD[1]}.{suffix}"
                    a, b = by_name[n1], by_name[n2]
                    if tuple(a.shape) != tuple(b.shape):
                        raise RuntimeError(f"shape mismatch for {suffix}: "
                                           f"{a.shape} vs {b.shape}")
                    if a.tensor_type != b.tensor_type:
                        log(f"  note: {suffix} dtypes differ ({a.tensor_type.name} vs "
                            f"{b.tensor_type.name}); both dequantized to F32 before merge")
                    da = dequantize(a.data, a.tensor_type).astype(np.float32, copy=False)
                    db = dequantize(b.data, b.tensor_type).astype(np.float32, copy=False)
                    if da.shape != db.shape:
                        raise RuntimeError(f"dequantized shape mismatch for {suffix}")
                    if suffix == "ssm_a":
                        if not (np.all(da < 0) and np.all(db < 0)):
                            raise RuntimeError(f"ssm_a not negative: "
                                               f"max1={float(da.max())} max2={float(db.max())}")
                        out = -np.exp(0.5 * np.log(-da) + 0.5 * np.log(-db))
                        log(f"  ssm_a      log-space merge: a1[{float(da[0]):.6g}...] "
                            f"a2[{float(db[0]):.6g}...] -> [{float(out[0]):.6g}...]")
                    else:
                        out = (da * np.float32(0.5)) + (db * np.float32(0.5))
                    out = np.ascontiguousarray(out, dtype=np.float32)
                    writer.add_tensor(f"blk.{NEW_MERGED}.{suffix}", out)
                    merged += 1
                    del da, db, out
                merged_added = True
            continue

        new_name = t.name
        if old is not None:
            new = old_to_new(old)
            if new >= NEW_BLOCKS:
                raise RuntimeError(f"old block {old} maps out of range: {new}")
            new_name = BLOCK_RE.sub(f"blk.{new}.", t.name, count=1)
        writer.add_tensor(new_name, t.data, raw_shape=t.data.shape, raw_dtype=t.tensor_type)
        copied += 1
        raw_bytes_copied += t.n_bytes

    if not merged_added:
        raise RuntimeError("merged block was never added")
    log(f"Tensors: {copied} raw copies ({raw_bytes_copied} bytes) + {merged} merged F32 tensors "
        f"= {copied + merged} total")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    log(f"Wrote {DST} ({DST.stat().st_size} bytes) in {time.time()-t_start:.1f}s")

    # --- verification ------------------------------------------------------------
    log("Verifying output header ...")
    out_reader = GGUFReader(DST)
    out_simple = GGUFFile(DST)
    out_names = [t.name for t in out_reader.tensors]
    if len(set(out_names)) != len(out_names):
        raise RuntimeError("duplicate tensor names in output")
    expected_count = len(src_reader.tensors) - 2 * len(GDN_SUFFIXES) + len(GDN_SUFFIXES)
    if expected_count != 837:
        raise RuntimeError(f"unexpected expected tensor count {expected_count}")
    if len(out_names) != expected_count:
        raise RuntimeError(f"tensor count {len(out_names)} != {expected_count}")
    log(f"PASS tensor count: {len(out_names)} == {expected_count}")

    out_by_name = {t.name: t for t in out_reader.tensors}
    new_blocks = sorted({int(m.group(1)) for n in out_names if (m := BLOCK_RE.match(n))})
    if new_blocks != list(range(NEW_BLOCKS)):
        raise RuntimeError(f"new block indices wrong: {new_blocks[:5]}...{new_blocks[-5:]}")
    log(f"PASS block indices: 0..{NEW_BLOCKS-1}")

    for suffix in GDN_SUFFIXES:
        n = f"blk.{NEW_MERGED}.{suffix}"
        if n not in out_by_name:
            raise RuntimeError(f"missing merged tensor {n}")
        ot = out_by_name[n]
        st = by_name[f"blk.{MERGE_OLD[0]}.{suffix}"]
        if ot.tensor_type != GGMLQuantizationType.F32:
            raise RuntimeError(f"{n} is {ot.tensor_type}, expected F32")
        if tuple(ot.shape) != tuple(st.shape):
            raise RuntimeError(f"{n} shape {ot.shape} != source {st.shape}")
    log(f"PASS merged tensors: {len(GDN_SUFFIXES)} present, F32, shapes match source")

    out_meta = {k: f.contents() for k, f in out_reader.fields.items() if k not in VIRTUAL_META_KEYS}
    if out_meta["general.architecture"] != "qwen35":
        raise RuntimeError("architecture changed")
    if int(out_meta["qwen35.block_count"]) != NEW_BLOCKS:
        raise RuntimeError("block_count metadata wrong")
    if int(out_meta["qwen35.full_attention_interval"]) != 4:
        raise RuntimeError("full_attention_interval wrong")
    if not args.no_recurrent_array:
        ra = out_meta.get("qwen35.attention.recurrent_layers")
        if ra is None or len(ra) != NEW_BLOCKS:
            raise RuntimeError(f"recurrent_layers missing/wrong length: {ra}")
        if [bool(x) for x in ra] != new_is_recr:
            raise RuntimeError("recurrent_layers values differ from derived pattern")
        log(f"PASS metadata: block_count=63, full_attention_interval=4, "
            f"recurrent_layers len={len(ra)} pattern={''.join('G' if x else 'F' for x in ra)}")
    else:
        log("PASS metadata: block_count=63, full_attention_interval=4 (no array)")

    # Every source key except the 3 changed ones must be present and equal.
    skip = {"qwen35.block_count", "qwen35.full_attention_interval",
            "qwen35.attention.recurrent_layers"}
    src_meta = {k: f.contents() for k, f in src_reader.fields.items() if k not in VIRTUAL_META_KEYS}
    checked = 0
    for k, v in src_meta.items():
        if k in skip:
            continue
        ov = out_meta.get(k)
        if isinstance(v, list):
            if not isinstance(ov, list) or len(ov) != len(v):
                raise RuntimeError(f"metadata array {k} length changed")
            if any(x != y for x, y in zip(v, ov)):
                raise RuntimeError(f"metadata array {k} values changed")
        elif v != ov:
            raise RuntimeError(f"metadata {k} changed: {v!r} != {ov!r}")
        checked += 1
    log(f"PASS metadata verbatim: {checked} keys identical (tokenizer arrays included)")

    if not args.no_verify_raw:
        log("Verifying raw byte identity for all copied tensors ...")
        out_simple_by_name = {t.name: t for t in out_simple.tensors}
        v_start = time.time()
        n_verified = 0
        for t in src_reader.tensors:
            m = BLOCK_RE.match(t.name)
            old = int(m.group(1)) if m else None
            if old in MERGE_OLD:
                continue
            new_name = t.name
            if old is not None:
                new_name = BLOCK_RE.sub(f"blk.{old_to_new(old)}.", t.name, count=1)
            ot = out_simple_by_name.get(new_name)
            if ot is None:
                raise RuntimeError(f"output missing copied tensor {new_name}")
            s_size = t.n_bytes
            o_size = ot.expected_bytes()
            if s_size != o_size:
                raise RuntimeError(f"byte size mismatch {new_name}: {s_size} vs {o_size}")
            hs = sha256_range(SRC, t.data_offset, s_size)
            ho = sha256_range(DST, out_simple.data_start + ot.offset, o_size)
            if hs != ho:
                raise RuntimeError(f"raw bytes differ for {new_name}")
            n_verified += 1
        log(f"PASS raw bytes: {n_verified} copied tensors byte-identical "
            f"({time.time()-v_start:.1f}s)")

    log(f"DONE in {time.time()-t_start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

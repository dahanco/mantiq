"""tools/make_vision_stub.py - a metadata-only GGUF stub for mntq-vision.

mntq-vision loads the text model with vocab_only=true (tools/vision/strata_vision.cpp): it needs the
model's architecture/hparams and tokenizer metadata, never its tensors. Pointing it at a 20 GB text
model - or at shard 1 of a split whose shard 2 is a strata-ple sidecar, which llama.cpp's split loader
rejects - is wasted weight and a failure mode. This writes a tiny standalone GGUF carrying the source
file's full metadata (tokenizer included, so the file is a few MB) with no tensors and no split.* keys:
the header KV segments are copied byte-for-byte, so every value keeps its exact GGUF type.

    python tools/make_vision_stub.py --src Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf \
        --out build/qwen4-35b-vision-stub.gguf
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

_SCALAR = {0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4), 5: ("i", 4),
           6: ("f", 4), 7: ("B", 1), 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8)}


def _read_str(data: bytes, off: int) -> tuple[str, int]:
    (n,) = struct.unpack_from("<Q", data, off)
    return data[off + 8:off + 8 + n].decode("utf-8", "replace"), off + 8 + n


def _skip_value(data: bytes, off: int, t: int) -> int:
    if t in _SCALAR:
        return off + _SCALAR[t][1]
    if t == 8:
        _, off = _read_str(data, off)
        return off
    if t == 9:
        (et,) = struct.unpack_from("<I", data, off)
        (n,) = struct.unpack_from("<Q", data, off + 4)
        off += 12
        for _ in range(n):
            off = _skip_value(data, off, et)
        return off
    raise ValueError(f"unknown GGUF value type {t}")


def split_header(data: bytes):
    """(version, alignment, [(key, raw_segment_bytes)], tensor_count) of a GGUF header."""
    if data[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    version, tensor_count, kv_count = struct.unpack_from("<IQQ", data, 4)
    off = 24
    kvs = []
    alignment = 32
    for _ in range(kv_count):
        start = off
        key, off = _read_str(data, off)
        (t,) = struct.unpack_from("<I", data, off)
        off += 4
        vstart = off
        off = _skip_value(data, off, t)
        if key == "general.alignment":
            if t in _SCALAR:
                (alignment,) = struct.unpack_from("<" + _SCALAR[t][0], data, vstart)
        kvs.append((key, data[start:off]))
    return version, alignment, kvs, tensor_count


def make_stub(src: Path, out: Path) -> Path:
    data = src.read_bytes() if src.stat().st_size < (1 << 31) else None
    if data is None:   # a huge source: read only the header (tensor infos follow the KV section)
        with open(src, "rb") as f:
            head = f.read(1 << 26)
        # the KV section must fit: grow until the segment walk completes
        while True:
            try:
                version, alignment, kvs, _ = split_header(head)
                break
            except (struct.error, IndexError, ValueError):
                more = f.read(1 << 26)
                if not more:
                    raise
                head += more
        kept = [(k, seg) for k, seg in kvs if not k.startswith("split.")]
    else:
        version, alignment, kvs, _ = split_header(data)
        kept = [(k, seg) for k, seg in kvs if not k.startswith("split.")]
    body = b"".join(seg for _, seg in kept)
    header = b"GGUF" + struct.pack("<IQQ", version, 0, len(kept)) + body
    header += b"\x00" * (-len(header) % alignment)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(header)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="the text model GGUF to clone metadata from")
    ap.add_argument("--out", required=True, help="where to write the stub")
    a = ap.parse_args(argv)
    src, out = Path(a.src), Path(a.out)
    if not src.is_file():
        print(f"make_vision_stub: no such file: {src}", file=sys.stderr)
        return 2
    make_stub(src, out)
    print(f"{out}: {out.stat().st_size / 1e6:.2f} MB (from {src.name}, {src.stat().st_size / 1e9:.1f} GB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

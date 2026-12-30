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


def _meta_of(path: Path) -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from gguf_reader import GGUFFile
        return GGUFFile(path).metadata or {}
    except Exception:   # noqa: BLE001 - unreadable header (e.g. declared tensors beyond the head read):
        pass            # fall back to the segment walk below (architecture/embedding keys only)
    try:
        data = Path(path).read_bytes() if Path(path).stat().st_size < (1 << 26) else Path(path).open("rb").read(1 << 26)
        if data[:4] != b"GGUF":
            return {}
        _version, _tensor_count, kv_count = struct.unpack_from("<IQQ", data, 4)
        off, out = 24, {}
        for _ in range(kv_count):
            key, off = _read_str(data, off)
            (t,) = struct.unpack_from("<I", data, off)
            off += 4
            if key in ("general.architecture", "clip.vision.projection_dim") or key.endswith(".embedding_length"):
                if t == 8:
                    out[key], off = _read_str(data, off)
                    continue
                if t in _SCALAR:
                    (out[key],) = struct.unpack_from("<" + _SCALAR[t][0], data, off)
            off = _skip_value(data, off, t)
        return out
    except Exception:   # noqa: BLE001 - still unreadable: no metadata (callers treat as missing)
        return {}


def _embd_of(meta: dict) -> int:
    return next((int(v) for k, v in meta.items() if k.endswith(".embedding_length") and int(v or 0)), 0)


def _shard1_of(src: Path) -> Path | None:
    """Shard 1 beside `src` when it is a later split shard or a strata-ple sidecar (its *-00001-of-* sibling)."""
    import re
    m = re.search(r"-(\d+)-of-(\d+)\.gguf$", src.name)
    if m:
        cand = src.with_name(src.name[:m.start()] + f"-00001-of-{m.group(2)}.gguf")
        return cand if cand.is_file() else None
    sibs = sorted(src.parent.glob("*-00001-of-*.gguf"))
    return sibs[0] if sibs else None


def ensure_vision_stub(source, cache_dir, mmproj=None) -> Path | None:
    """The cached metadata stub for `source` (a text model path or None), generating it on first use.

    Matching is by architecture + embedding length (the stub filename also carries a short hash of the
    source header, so a different metadata set never reuses a stale file). Generation clones shard 1's
    header (a split shard's own header works too - split.* is stripped) via an atomic temp + rename in
    `cache_dir`; a legacy `qwen4-35b-vision-stub.gguf` beside the cache dir counts as a match. When the
    source is missing/unreadable, existing stubs are matched by embedding length against the mmproj's
    clip.vision.projection_dim. None when nothing matches and nothing can be generated."""
    import hashlib
    import os
    import re
    cache = Path(cache_dir)
    try:
        cache.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    src = Path(source) if source else None
    meta = _meta_of(src) if src is not None and src.is_file() else {}
    arch = str(meta.get("general.architecture") or "")
    embd = _embd_of(meta)
    proj = 0
    if mmproj is not None and Path(mmproj).is_file():
        proj = int(_meta_of(Path(mmproj)).get("clip.vision.projection_dim") or 0)

    def stub_embd(p: Path) -> tuple[str, int]:
        m = _meta_of(p)
        return str(m.get("general.architecture") or ""), _embd_of(m)

    def matches(p: Path) -> bool:
        a, e = stub_embd(p)
        if arch and embd:
            return a == arch and e == embd
        return bool(proj and e == proj)

    pool = sorted(cache.glob("*.gguf")) + [cache.parent / "qwen4-35b-vision-stub.gguf"]
    for p in pool:
        if p.is_file() and matches(p):
            return p
    gen_src = src if (src is not None and src.is_file()) else None
    if gen_src is not None and (not embd or arch == "strata-ple"):
        gen_src = _shard1_of(gen_src) or gen_src
    if gen_src is not None and gen_src.is_file():
        gmeta = _meta_of(gen_src)
        garch = str(gmeta.get("general.architecture") or arch)
        gembd = _embd_of(gmeta) or embd
        if gembd:
            stem = re.sub(r"-\d+-of-\d+$", "", gen_src.stem)
            try:
                version, alignment, kvs, _tc = split_header(gen_src.read_bytes() if gen_src.stat().st_size < (1 << 31)
                                                           else gen_src.open("rb").read(1 << 26))
                digest = hashlib.sha256(b"".join(seg for _, seg in kvs)).hexdigest()[:8]
            except Exception:   # noqa: BLE001 - header unreadable in full: key on stem/arch/embd alone
                digest = "00000000"
            name = f"{stem}-{garch}-{gembd}-{digest}.gguf"
            out = cache / name
            if out.is_file() and matches(out):
                return out
            tmp = cache / f".{name}.tmp-{os.getpid()}"
            try:
                make_stub(gen_src, tmp)
                os.replace(tmp, out)
                return out
            except OSError:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                return out if out.is_file() and matches(out) else None
    return None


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

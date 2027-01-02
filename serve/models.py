"""serve/models.py - the web app's Models page: the run configs the setup wrote (mntq-<model>.json beside mntq.py), what
each one runs with, the engine settings the page changes in them, and a model deleted (delete_plan, delete).

A config's settings, as the page shows them (None: the engine's own default, or "auto"):
  both:      context, images, gpus, reserve_mib, env
  GLM:       parallel, draft ("mtp" | "dflash2"), expert_cache, prefill, kv_streaming, kv_resident
  DeepSeek:  parallel, draft ("dspark" | "none"), tp, mmap ("auto" | "on" | "off"), prefill_chunk, cpu_threads
  MiniMax:   parallel, draft ("dspark" | "none"), tp (0: the layers split, no groups), kv_cache, kv_streaming,
             kv_resident, cpu_threads (mntq-mm3 stops at a flag it does not know: only its own are written)
  CYBER-FROST (the `mntq` engine's Qwen path; its server always loads the MTP drafter - "none" is --mtp-max-t 1):
             draft ("none" | "mtp-in" | "mtp" | "dflash2"), mtp_drafts (the drafts its MTP offers a round, 1 by default),
             dflash_kind ("pack" | "gguf": the DF2P .pack or the legacy DFlash2 GGUF),
             dflash_drafts (the most a DFlash2 round may offer, --spec-draft-n-max, 1..7; 3 by default, 7 = the whole block),
             prompt_lookup (--suffix-draft, the prompt lookup), expert_cache, prefill, kv ("fp16" | "int8" |
             "k8v4" | "q4_0"), ram_gb (the experts' RAM tier, MNTQ_EXPERT_RAM_GB); no images (text only)
             on the ggml engine's own builds (backend cpu / vulkan / metal: mntq-cpu, mntq-vulkan, Metal) the same two
             drafting keys go to the environment instead - MNTQ_GLM_MTP_DECODE (1 on, 0 off), MNTQ_GLM_MTP_DRAFT (drafts
             a round) and MNTQ_GLM_NO_MTP (1: the NextN block is not loaded at all, its memory left to the pool)
apply() writes them back into the config's "args", "env", "gpu" and "vision" - its other keys as they are."""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    from serve import tier_alloc  # noqa: E402
except ImportError:  # (loaded as a loose module, beside tier_alloc.py)
    import tier_alloc  # type: ignore[no-redef]  # noqa: E402
import mntq_names  # noqa: E402  (tools/) a setting under either of its names
import mntq_quants  # noqa: E402  (tools/) the quants' names users see, and each config's family

SWITCH_FILE = ".mntq-switch.json"           # the server's note to mntq.py: start this config next (a switch)
DELETE_FILE = ".mntq-delete.json"           # ... and to the next server: delete this config (it was the one running)
CONTEXTS = [8192, 32768, 65536, 131072]       # the setup's choices (a config's own size is offered too)
DS4_CONTEXTS = [32768, 65536, 131072, 262144, 524288, 1048576]   # ... for DeepSeek (mntq.py's DS4_CONTEXTS)
MM3_CONTEXTS = DS4_CONTEXTS                                       # ... and MiniMax (mntq.py's MM3_CONTEXTS)
QWEN_CONTEXTS = [32768, 65536, 131072, 262144]                    # ... and CYBER-FROST (mntq.py's QWEN_CONTEXTS)
CONTEXT_MIN = 4096          # the dashboard's Context size: the smallest it offers ...
CONTEXT_FALLBACK_MAX = 262144   # ... and the largest when the model file does not say what it was trained for
# the largest context the dashboard offers without an "untested" warning, by engine: mntq-ds4 its model's own 1M; the
# GLM engine's 256K, and mntq-mm3's 256K (MiniMax-M3.1 is offered up to its 1M; past 256K it has not been run end to
# end yet)
CONTEXT_TESTED = {"ds4": 1048576, "mm3": 262144}
CONTEXT_TESTED_DEFAULT = 262144
QWEN_KV =("fp16", "int8", "k8v4", "q4_0")                        # the Qwen path's --kv
MM3_KV = ("bf16", "int8", "fp8", "fp4")                           # mntq-mm3 --kv-cache (one format for K and V)
# files the setup's quant list (tools/mntq_quants.py) does not name, by their config's installer key
OTHER_QUANTS = {("deepseek", "abliterated"): "Mix-256G"}
ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# variables that change which code the engine's process loads or runs (a library preloaded, the program search path):
# never set or changed from the page - with remote access on, the page is a network client; a config's own are kept
SECRET = re.compile(r"key|token|secret|password", re.I)   # (the server's report: the same names left out)
MASK = "***"
ENV_LOADER = re.compile(r"^(?:LD_\w*|DYLD_\w*|PYTHON\w*|PATH|PATHEXT|BASH_ENV|ENV|IFS|COMSPEC|SYSTEMROOT)$", re.I)
TIER_KEYS = ("tier_mode", "manual_vram_target_gb", "manual_ram_target_gb")   # (serve/tier_alloc.py)
GLM_KEYS = ("context", "images", "vision_gpu", "gpus", "reserve_mib", "env", "parallel", "draft", "expert_cache",
            "prefill", "kv_streaming", "kv_resident", *TIER_KEYS)
DS4_KEYS = ("context", "images", "gpus", "reserve_mib", "env", "parallel", "draft", "tp", "mmap", "prefill_chunk",
            "cpu_threads", "prompt_lookup", "dspark_conf", *TIER_KEYS)
MM3_KEYS = ("context", "images", "gpus", "env", "parallel", "draft", "tp", "kv_cache", "kv_streaming", "kv_resident",
            "cpu_threads", "reserve_gb", "prefill_chunk", "cache_gb", "dspark_conf", *TIER_KEYS)
QWEN_KEYS = ("context", "images", "vision_gpu", "gpus", "reserve_mib", "env", "draft", "mtp_drafts", "dflash_drafts",
             "dflash_kind", "draft_conf", "prompt_lookup", "expert_cache", "prefill", "kv", "ram_gb", "parallel",
             "fast_mode", *TIER_KEYS)


# ------------------------------------------------------------------ the engine's arguments
def flag(args: list, name: str, default=None):
    """The value after `name` in the arguments, else `default`."""
    args = [str(a) for a in args]
    return args[args.index(name) + 1] if name in args[:-1] else default


def set_flag(args: list, name: str, value) -> list:
    """The arguments with `name value` (replaced where it was, else added at the end)."""
    out = [str(a) for a in args]
    if name in out[:-1]:
        out[out.index(name) + 1] = str(value)
    else:
        out += [name, str(value)]
    return out


def drop_flag(args: list, name: str) -> list:
    out, i, args = [], 0, [str(a) for a in args]
    while i < len(args):
        if args[i] == name and i + 1 < len(args):
            i += 2
            continue
        out.append(args[i])
        i += 1
    return out


def _int(v, default=None):
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return default


def _float(v, default=None):
    try:
        f = float(str(v).strip())
    except (TypeError, ValueError):
        return default
    return f if f == f else default                    # (not NaN)


def family(cfg: dict) -> str:
    """"minimax", "deepseek", "qwen" or "glm" (mntq_quants.family_of, as mntq.py and the server read it)."""
    return mntq_quants.family_of(cfg)


def gpus_of(cfg: dict) -> list:
    g = cfg.get("gpu")
    if isinstance(g, list):
        return [int(x) for x in g if str(x).strip().isdigit()]
    if isinstance(g, int):
        return [g]
    if isinstance(g, str):
        return [int(x) for x in g.split(",") if x.strip().isdigit()]
    return []


def pack_of(cfg: dict) -> Path | None:
    args = cfg.get("args") or []
    p = flag(args, "--glm-pack") or flag(args, "--pack")
    if p:
        return Path(p)
    if flag(args, "--gguf"):                       # Metal: the engine reads the GGUF itself, its pack is the tokenizer's
        tok = cfg.get("tokenizer")
        return Path(tok).parent if tok else None
    return None


def llama_model_of(cfg: dict) -> Path | None:
    """The GGUF a llama-server lane runs: its `-m` (the combined trunk for Qwen4, the model itself for a dense
    lane), else the installer's record of it.  These configs have no MoE pack, which is why `missing` must not
    demand one from them."""
    args = cfg.get("args") or []
    p = flag(args, "-m") or flag(args, "--model")
    if not p:
        inst = cfg.get("installer") or {}
        p = inst.get("trunk") or inst.get("gguf")
    return Path(p) if p else None


def shard_dir_of(cfg: dict) -> Path | None:
    """The folder a config's model files (the GGUF shards) are in.  A GLM pack sits beside the other models' packs,
    under models_cfg/packs, while its GGUF files stay in their own folder, which its "env" names (MNTQ_GLM_SHARD_DIR -
    the engine reads it too, src/core/glm_model.cu); every other family keeps its pack beside its files."""
    pack = pack_of(cfg)
    if pack is None:
        return None
    named = mntq_names.lookup(cfg.get("env") or {}, "MNTQ_GLM_SHARD_DIR")
    return Path(named) if named else pack.parent


# ------------------------------------------------------------------ the context a model was trained for
def trained_context(model_dir) -> int | None:
    """The context the model was trained for (`<arch>.context_length` in its first GGUF's header; GLM-5.3-Flash:
    1,048,576): the top of the dashboard's Context size.  None when there is no readable GGUF."""
    try:
        from gguf_reader import GGUFFile                # (tools/, on the path above)
        shards = sorted(Path(model_dir).glob("*-00001-of-*.gguf")) or sorted(Path(model_dir).glob("*.gguf"))
        if not shards:
            return None
        md = GGUFFile(shards[0]).metadata
        n = md.get(f"{md.get('general.architecture', '')}.context_length")
        return int(n) if isinstance(n, int) and n > 0 else None
    except Exception:  # noqa: BLE001 - a header it can't read: the fallback range
        return None


def trained_context_gguf(path) -> int | None:
    """`<arch>.context_length` from one GGUF file (a llama-lane config names its exact file; the folder may hold
    several models, so the folder glob of `trained_context` is not enough).  None when it cannot be read."""
    try:
        from gguf_reader import GGUFFile
        md = GGUFFile(Path(path)).metadata
        n = md.get(f"{md.get('general.architecture', '')}.context_length")
        return int(n) if isinstance(n, int) and n > 0 else None
    except Exception:  # noqa: BLE001 - a header it can't read: the fallback range
        return None


def trained_context_ds4(pack) -> int | None:
    """DeepSeek's and MiniMax's: the context its pack says the model was trained for (ds4.txt's / mm3.txt's
    max_position_embeddings, from the model's config.json or a GGUF's context_length; V4.1-Flash and M3.1-Flash:
    1,048,576, their native reach), the top of the dashboard's Context size.  None when the pack does not say."""
    for name in ("ds4.txt", "mm3.txt"):
        try:
            with open(Path(pack) / name, encoding="utf-8", errors="replace") as f:
                for line in f:
                    k, _, v = line.strip().partition(" ")
                    if k == "max_position_embeddings":
                        n = int(v.split()[0])
                        return n if n > 0 else None
        except (OSError, ValueError, IndexError):
            continue
    return None


_trained: dict = {}


def trained_context_of(cfg: dict) -> int | None:
    """A config's model's trained context, as the server reads it when it runs that config (GLM: its first GGUF's
    header, in the folder its "env" names, not beside --glm-pack; DeepSeek and MiniMax: --pack's own file); kept once
    found (a header read is not free)."""
    args = [str(x) for x in cfg.get("args") or []]
    if "--glm-pack" in args[:-1]:
        key, read_it = ("gguf", str(shard_dir_of(cfg).resolve())), trained_context   # (the GGUF folder, not the pack's)
    elif "--pack" in args[:-1]:
        key, read_it = ("pack", args[args.index("--pack") + 1]), trained_context_ds4
    else:
        return None
    if key not in _trained:
        n = read_it(key[1])
        if n is None:
            return None                                 # (not kept: the files may still be on their way)
        _trained[key] = n
    return _trained[key]


def context_range(trained: int | None, current: int, engine_kind: str = "") -> dict:
    """The dashboard's Context size slider for one model (Settings > Model for the running one, the Models page's
    Engine settings for each): CONTEXT_MIN up to what the model was trained for (else CONTEXT_FALLBACK_MAX), never
    below the size it has now; `tested`: past it the page says the size is untested on this engine."""
    return {"min": CONTEXT_MIN, "max": max(trained or CONTEXT_FALLBACK_MAX, int(current or 0)), "trained": trained,
            "tested": CONTEXT_TESTED.get(engine_kind, CONTEXT_TESTED_DEFAULT)}


# ------------------------------------------------------------------ what a config can be switched to
def dflash_file(cfg: dict) -> Path | None:
    """GLM's DFlash2 drafter: the one the config drafts with, else one a setup downloaded into its models folder."""
    p = flag(cfg.get("args") or [], "--dflash")
    if p:
        return Path(p)
    models = (cfg.get("installer") or {}).get("models_dir")
    d = Path(models) / "GLM-5.3-Flash-DFlash2" if models else None
    try:
        found = sorted(d.glob("*.gguf")) if d is not None and d.is_dir() else []
    except OSError:
        found = []
    return found[0] if found else None


def qwen_dflash_file(cfg: dict) -> Path | None:
    """The qwen path's DFlash2 drafter: the one the config drafts with (--dflash), else a DFlash2 drafter GGUF found
    in the models folder the config's files were downloaded to ("*DFlash2*.gguf" beside them).  None: none on this PC.
    Several on a PC: the plain drafter over the "-Agent-" variant ("...-DFlash2-Q8_0.gguf" over "...-DFlash2-Agent-...")."""
    p = flag(cfg.get("args") or [], "--dflash")
    if p:
        return Path(p)
    models = (cfg.get("installer") or {}).get("models_dir")
    if not models:
        return None
    try:
        found = sorted(Path(models).rglob("*DFlash2*.gguf"),
                       key=lambda q: ("agent" in q.name.lower(), q.name.lower()))
    except OSError:
        found = []
    return found[0] if found else None


def bundled_dflash_pack() -> Path | None:
    """The DF2P pack bundled with the app (models_cfg/packs/dflash2-q4_0-sel4.pack beside this file's root:
    the repo checkout, or the portable install root wherever it was extracted).  It ships in the portable
    package, so Fast Mode works out of the box with no external download.  None: not bundled here."""
    cand = Path(__file__).resolve().parent.parent / "models_cfg" / "packs" / "dflash2-q4_0-sel4.pack"
    return cand if cand.is_file() else None


def qwen_dflash_pack_file(cfg: dict) -> Path | None:
    """The qwen path's DF2P pack drafter (--draft dflash2 --draft-model, Flash2's pack format): the one the
    config drafts with, else the pack bundled with the app (models_cfg/packs/, first - it is always the
    verified sel4 pack and resolves relative to the install root), else the known pack in the models folder
    the config's files were downloaded to ("Dflash/dflash2-q4_0-sel4.pack", else any "*dflash2*.pack" there).
    None: none on this PC."""
    p = flag(cfg.get("args") or [], "--draft-model")
    if p:
        cand = Path(p)
        if cand.is_file():
            return cand
        # (a stale --draft-model from another PC/install: fall through to the bundled pack, then external)
    bundled = bundled_dflash_pack()
    if bundled is not None:
        return bundled
    models = (cfg.get("installer") or {}).get("models_dir")
    if not models:
        return None
    base = Path(models)
    # the preferred spots: <models>/Dflash/... and, when the models folder is a subfolder of the pack's
    # home (the Flash2 release's models/qwen4/standard beside models/qwen4/dflash2), its parent's too
    for root in (base, base.parent):
        for cand in (root / "Dflash" / "dflash2-q4_0-sel4.pack", root / "dflash2" / "dflash2-q4_0-sel4.pack",
                     root / "DFlash2" / "dflash2-q4_0-sel4.pack"):
            if cand.is_file():
                return cand
    try:
        found = sorted(base.rglob("*dflash2*.pack"), key=lambda q: q.name.lower())
    except OSError:
        found = []
    return found[0] if found else None


def qwen_draft_vocab_file(cfg: dict) -> Path | None:
    """The draft head's token subset the pack drafter binds with (--mtp-draft-vocab): the config's own, else
    <pack>/mtp/draft_vocab.bin, else a draft_vocab.bin found in the models folder. None: the engine runs
    the draft head over the whole vocabulary (correct, a little slower)."""
    p = flag(cfg.get("args") or [], "--mtp-draft-vocab")
    if p and Path(p).is_file():
        return Path(p)
    pack = pack_of(cfg)
    cand = (pack / "mtp" / "draft_vocab.bin") if pack else None
    if cand is not None and cand.is_file():
        return cand
    models = (cfg.get("installer") or {}).get("models_dir")
    if models:
        base = Path(models)
        for anc in (base, *base.parents):   # the Flash2 release layout: <root>/runtime/terminal/data/draft_vocab.bin
            cand = anc / "runtime" / "terminal" / "data" / "draft_vocab.bin"
            if cand.is_file():
                return cand
        try:
            found = sorted(base.rglob("draft_vocab.bin"), key=lambda q: (len(q.parts), str(q).lower()))
        except OSError:
            found = []
        if found:
            return found[0]
    return None


def dflash_source_info(cfg: dict) -> dict:
    """What drafts DFlash2 for this config today, and whether the card lets the user change the file.  On the
    qwen path DFlash2 is the CUDA / HIP (non-ggml) engine's --draft dflash2 (a DF2P .pack, --draft-model),
    with the older --dflash GGUF kept as a legacy choice: `active` is true when the config names its own
    drafter file either way; `external` is that file; `auto` is the drafter found beside the model without
    one; `label` is the file's name the card shows.  `can_change`: this engine takes a DFlash2 drafter
    (the ggml builds do not)."""
    info = {"can_change": False, "active": False, "label": "", "external": None, "auto": None}
    if family(cfg) != "qwen" or ggml(cfg):
        return info
    chosen = flag(cfg.get("args") or [], "--draft-model") if flag(cfg.get("args") or [], "--draft") == "dflash2" \
        else flag(cfg.get("args") or [], "--dflash")
    found = qwen_dflash_pack_file(cfg) or qwen_dflash_file(cfg)
    info.update(can_change=True, active=bool(chosen), external=chosen or None,
                label=Path(chosen).name if chosen else (found.name if found else ""),
                auto=None if chosen else (str(found) if found else None))
    return info


def ds4_has_drafter(cfg: dict) -> bool:
    """DeepSeek's pack holds the DSpark drafter (tools/calibrate_ds4.py's has_drafter)."""
    pack = pack_of(cfg)
    t = pack / "tensors.txt" if pack else None
    try:
        with t.open(encoding="utf-8", errors="replace") as f:
            return any(line.startswith("t mtp.") for line in f)
    except (OSError, AttributeError):
        return False


def ds4_has_vision(cfg: dict) -> bool:
    pack = pack_of(cfg)
    try:
        return any(line.startswith("vision.num_hidden_layers ")
                   for line in (pack / "ds4.txt").read_text(encoding="utf-8", errors="replace").splitlines())
    except (OSError, TypeError):
        return False


def qwen_mtp(cfg: dict) -> Path | None:
    """CYBER-FROST's MTP drafter: the one the config drafts with, else the one its setup built in the pack (<pack>/mtp,
    tools/mtp_from_gguf.py), or None."""
    p = flag(cfg.get("args") or [], "--mtp")
    pack = pack_of(cfg)
    for d in ([Path(p)] if p else []) + ([pack / "mtp"] if pack else []):
        if (d / "dense.txt").is_file():
            return d
    return None


GGML_BACKENDS = ("metal", "cpu", "vulkan")   # the builds of src/metal's engine (mntq.py's is_ggml_engine)


def ggml(cfg: dict) -> bool:
    """True when this config runs on the ggml engine's own build (Metal, mntq-cpu, mntq-vulkan): it reads the GGUF file
    itself and drafts with the NextN block the file carries, its keys the environment's (MNTQ_GLM_MTP_DECODE ...) - not
    the CUDA / HIP engine's --mtp / --mtp-max-t, which it would read as flags it does not know and ignore."""
    return cfg.get("backend") in GGML_BACKENDS


_ggml_mtp: dict = {}


_GGUF_SCALARS = {0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4), 5: ("i", 4),
                 6: ("f", 4), 7: ("?", 1), 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8)}


def _gguf_arch_nextn(gguf, size: int) -> tuple[str, int]:
    """(architecture, nextn_predict_layers) from a GGUF's metadata only: the tensor infos after it (hundreds
    of thousands of names) are never read - the full header parse cost ~0.35 s a model, which is what the
    Models page waited on ("Reading the models…").  Values other than the two keys are skipped by seeking."""
    import struct
    arch, nextn = "", 0
    with open(gguf, "rb") as fh:
        magic, version, _n_tensors, n_kv = struct.unpack("<IIQQ", fh.read(24))
        if magic != 0x46554747 or version != 3 or n_kv > size // 12 + 1:
            raise ValueError("not a GGUF v3 header")
        for _ in range(n_kv):
            (klen,) = struct.unpack("<Q", fh.read(8))
            key = fh.read(klen).decode("utf-8", "replace")
            (t,) = struct.unpack("<I", fh.read(4))
            want = key == "general.architecture" or key.endswith(".nextn_predict_layers")
            if t == 8:                                   # string
                (n,) = struct.unpack("<Q", fh.read(8))
                if want:
                    arch = fh.read(n).decode("utf-8", "replace")
                else:
                    fh.seek(n, 1)
            elif t == 9:                                 # array: skip by element size (strings by length)
                (et,) = struct.unpack("<I", fh.read(4))
                (count,) = struct.unpack("<Q", fh.read(8))
                if et == 8:
                    for _i in range(count):
                        (n,) = struct.unpack("<Q", fh.read(8))
                        fh.seek(n, 1)
                elif et in _GGUF_SCALARS:
                    fh.seek(_GGUF_SCALARS[et][1] * count, 1)
                else:
                    raise ValueError(f"unknown array element type {et}")
            elif t in _GGUF_SCALARS:
                fmt, sz = _GGUF_SCALARS[t]
                if want:
                    val = struct.unpack(f"<{fmt}", fh.read(sz))[0]
                    if key.endswith("nextn_predict_layers"):
                        nextn = int(val or 0)
                else:
                    fh.seek(sz, 1)
            else:
                raise ValueError(f"unknown metadata type {t}")
    return arch, nextn


def _gguf_nextn(gguf) -> bool:
    """Whether a GGUF file carries a NextN block (`nextn_predict_layers` > 0 - the header check mntq.py's
    gguf_has_mtp makes).  False when the file is not there or its header cannot be read; kept once read (a
    header read is not free)."""
    gguf = str(gguf or "")
    if not gguf or not Path(gguf).is_file():
        return False
    if gguf not in _ggml_mtp:
        try:
            _arch, nextn = _gguf_arch_nextn(gguf, Path(gguf).stat().st_size)
            _ggml_mtp[gguf] = nextn > 0
        except Exception:   # noqa: BLE001 - a header it can't read: no MTP offered (not kept: it may still be arriving)
            return False
    return _ggml_mtp[gguf]


def ggml_mtp(cfg: dict) -> bool:
    """Whether the GGUF this config's ggml engine reads carries a NextN draft block: the MTP its settings can turn on."""
    return _gguf_nextn(flag(cfg.get("args") or [], "--gguf"))


def ggml_mtp_file(cfg: dict) -> str:
    """The external NextN (MTP) GGUF this config's ggml engine drafts with (its MNTQ_GLM_MTP_FILE), else ""."""
    return str(mntq_names.lookup(cfg.get("env") or {}, "MNTQ_GLM_MTP_FILE") or "").strip()


def model_gguf_files(cfg: dict) -> list:
    """The model GGUF files a config runs from, in the order its flags name them (the trunk first): what an
    external MTP is validated against, and the shards an in-file MTP can be built from."""
    args = cfg.get("args") or []
    out: list = []
    for name in ("--native", "--gguf", "--native-dense-gguf"):
        v = flag(args, name)
        if v and Path(v).is_file() and Path(v) not in out:
            out.append(Path(v))
    inst = cfg.get("installer") or {}
    for key in ("gguf", "trunk"):
        v = inst.get(key)
        if v and Path(str(v)).is_file() and Path(str(v)) not in out:
            out.append(Path(str(v)))
    lm = llama_model_of(cfg)
    if lm is not None and lm.is_file() and lm not in out:
        out.append(lm)
    return out


def mtp_source_info(cfg: dict) -> dict:
    """What drafts for this config today: the MTP source its card shows and (when this engine could take a
    drafter) lets the user change - "infile" (the model file's own NextN block), "external" (the GGUF the user
    chose: the config's MNTQ_GLM_MTP_FILE or installer.mtp_external, else the pack's mtp-source.json marker), or
    "none".  Both engines take an external drafter; a ggml one reads the chosen GGUF in place of the block its
    own file carries."""
    info = {"can_change": False, "active": "none", "label": "", "external": None, "infile": False}
    if family(cfg) != "qwen":
        return info
    if ggml(cfg):
        pack = pack_of(cfg)
        external = ggml_mtp_file(cfg) or (cfg.get("installer") or {}).get("mtp_external")
        try:
            marker = json.loads((pack / "mtp-source.json").read_text(encoding="utf-8-sig")) if pack else {}
        except (OSError, ValueError):
            marker = {}
        if isinstance(marker, dict) and marker.get("external") and marker.get("gguf"):
            external = marker["gguf"]
        infile = ggml_mtp(cfg)
        files = model_gguf_files(cfg)
        info.update(infile=bool(infile),
                    can_change=bool(infile or external or (pack is not None and pack.is_dir() and files)))
        if external:
            info.update(active="external", label=Path(str(external)).name, external=str(external))
        elif infile:
            info.update(active="infile", label="In-file", infile=True)
        return info
    pack = pack_of(cfg)
    if pack is None:
        return info
    inst = cfg.get("installer") or {}
    external = inst.get("mtp_external")
    try:
        marker = json.loads((pack / "mtp-source.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        marker = {}
    if isinstance(marker, dict) and marker.get("external") and marker.get("gguf"):
        external = marker["gguf"]
    files = model_gguf_files(cfg)
    infile = any(_gguf_nextn(p) for p in files)
    built = qwen_mtp(cfg) is not None
    # The picker is offered whenever this engine could take a drafter - set_model_mtp's own terms: a pack on
    # this PC and a model file to check the drafter against.  So a model whose file carries no NextN block and
    # none built yet can still be given an external one (the picker's "Choose external MTP file…").
    info.update(infile=infile, can_change=bool(built or infile or external or (pack.is_dir() and files)))
    if external:
        info.update(active="external" if built else "none", label=Path(str(external)).name,
                    external=str(external))
    elif built:
        info.update(active="infile", label="In-file")
    return info


def _vision_exe():
    """The image encoder the setup builds (build-vision/bin/mntq-vision), or None when this tree's constants are
    not importable (a bare test run): the Models page reports whether it is built with it (the Images picker compiles
    it through mntq.py's own --build-vision when it is missing)."""
    try:
        from mantiq_core.constants import VEXE
        return Path(VEXE)
    except Exception:   # noqa: BLE001 - no constants on the path: the picker simply reports no encoder
        return None


def vision_source_info(cfg: dict) -> dict:
    """What reads pictures for this config today, and whether the card lets the user change it.  The GLM and Qwen
    native packs read pictures through mntq-vision and an mmproj file, so their card's Images chip opens a picker
    (the config's "vision", kept as "vision_off" while images are switched off).  DeepSeek (ds4) and MiniMax (mm3)
    run their tower in the engine - no file to pick, only the on/off switch.  The ggml builds (metal/cpu/vulkan) read
    pictures through the same mntq-vision (a CPU-only encoder on the CPU lane) and drive the engine with GENI, so
    their card's Images chip opens the same picker.  `encoder`: whether this tree already has the mntq-vision binary;
    false means the picker builds it before applying (mntq.py --build-vision)."""
    exe = _vision_exe()
    info = {"can_change": False, "active": "none", "label": "", "external": None,
            "encoder": bool(exe and exe.is_file())}
    fam = family(cfg)
    if fam not in ("glm", "qwen"):
        return info
    for key in ("vision", "vision_off"):               # (vision_off: an encoder kept while images are switched off)
        v = cfg.get(key)
        if isinstance(v, dict) and v.get("mmproj"):
            info.update(active="encoder", label=Path(str(v["mmproj"])).name, external=str(v["mmproj"]))
            break
    info["can_change"] = True
    return info


def mm3_pack_has(cfg: dict, key: str) -> bool:
    """MiniMax's pack indexes `key` (mm3.txt: "dspark.num_hidden_layers" its drafter, "vision.hidden_size" its vision
    tower - mntq.py's checks)."""
    pack = pack_of(cfg)
    try:
        return any(line.startswith(key + " ")
                   for line in (pack / "mm3.txt").read_text(encoding="utf-8", errors="replace").splitlines())
    except (OSError, TypeError):
        return False


def choices(cfg: dict) -> dict:
    """What this config can be set to beyond what it is: a drafter and an image encoder that exist on this PC."""
    if family(cfg) == "minimax":
        return {"draft": ["dspark", "none"] if mm3_pack_has(cfg, "dspark.num_hidden_layers") else ["none"],
                "images": mm3_pack_has(cfg, "vision.hidden_size")}
    if family(cfg) == "deepseek":
        return {"draft": ["dspark", "none"] if ds4_has_drafter(cfg) else ["none"],
                "images": ds4_has_vision(cfg) or "--vision" not in (cfg.get("args") or [])}
    if family(cfg) == "qwen":                          # (images: the setup's mntq-vision entry, on or kept off)
        # The Drafting dropdown's four ways, in the order the page shows them: Off, MTP-In (the model file's own
        # NextN block, built into the pack by the setup), MTP (an external MTP GGUF the user chose, likewise
        # built), DFlash2. Each MTP is offered only when it is the built source today - switching between them
        # rebuilds the drafter, which the Draft dialog (not a settings save) does.
        src = mtp_source_info(cfg)
        opts = ["none"]
        if src["active"] == "infile" or src["infile"]:
            opts.append("mtp-in")
        if src["active"] == "external" or src["external"]:
            opts.append("mtp")
        if len(opts) == 1 and not ggml(cfg) and qwen_mtp(cfg) is not None \
                and flag(cfg.get("args") or [], "--mtp") and flag(cfg.get("args") or [], "--mtp-max-t") != "1":
            opts.append("mtp-in")   # (already drafting with the built MTP, though its source went unseen)
        # the DFlash2 drafter is the CUDA / HIP engine's alone: the ggml builds draft with the GGUF's own NextN block.
        # (The DF2P .pack is the drafter the page offers; a config already drafting with a --dflash GGUF keeps
        # the choice so its page still saves.)
        dfl = None if ggml(cfg) else (qwen_dflash_pack_file(cfg) or qwen_dflash_file(cfg)
                                      or flag(cfg.get("args") or [], "--dflash")
                                      or flag(cfg.get("args") or [], "--draft-model"))
        if dfl is not None:
            opts.append("dflash2")
        return {"draft": opts, "fast_mode": dfl is not None,
                "images": bool(cfg.get("vision") or cfg.get("vision_off"))}
    f = dflash_file(cfg)
    # ("none" is always offered: the page's Drafting select lists it, and apply() accepts it - a choices list
    # without it rejects every save that re-sends the current drafting value)
    return {"draft": ["mtp", "none"] + (["dflash2"] if f is not None else []),
            "images": bool(cfg.get("vision") or cfg.get("vision_off"))}


# ------------------------------------------------------------------ settings <-> the config
def _vision_gpu(cfg: dict) -> bool:
    """The image encoder's device as the run config carries it (vision.gpu; a kept-off encoder's choice rides
    in vision_off). Absent: CPU, as serve/server.py's vision sync runs it then."""
    v = cfg.get("vision") or cfg.get("vision_off") or {}
    return bool(v.get("gpu")) if isinstance(v, dict) else False


def _check_vision_mmproj(out: dict, cfg: dict) -> None:
    """Refuse (ValueError, nothing saved) a save whose vision entry names an mmproj that does not project
    into this model's embedding (its clip.vision.projection_dim != the model file's embedding length):
    the encoder would run and the engine would refuse its records per request. Checked only when both
    files are readable here - a config whose paths do not resolve on this PC keeps the picker/startup
    checks (serve/server.py's set_model_vision validates strictly against the resolved text model)."""
    v = out.get("vision")
    if not isinstance(v, dict) or not v.get("mmproj"):
        return
    mm = Path(str(v["mmproj"]))
    if not mm.is_file():
        return
    text = None
    if v.get("model") and Path(str(v["model"])).is_file():
        text = Path(str(v["model"]))
    else:
        files = model_gguf_files(cfg)
        text = files[0] if files else None
    if text is None:
        return
    try:
        from mantiq_core.utils import validate_mmproj_compat
    except Exception:   # noqa: BLE001 - no utils importable (a bare test run): the picker still checks
        return
    validate_mmproj_compat(mm, text)


def _apply_vision_gpu(out: dict, s: dict) -> None:
    """The Vision device choice into the config's vision entry (and its kept-off twin, so turning Images back
    on keeps it). No encoder entry: nothing to write (a setup that never added one)."""
    if "vision_gpu" not in s:
        return
    if not isinstance(s["vision_gpu"], bool):
        raise ValueError("Vision device: GPU or CPU")
    for k in ("vision", "vision_off"):
        if isinstance(out.get(k), dict):
            out[k] = {**out[k], "gpu": s["vision_gpu"]}


def settings_of(cfg: dict) -> dict:
    args = cfg.get("args") or []
    env = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}
    context = flag(args, "--max-context")
    if str(cfg.get("engine") or "") == "llama":        # (llama-server's own context flag; no MoE pack settings)
        context = flag(args, "-c") or flag(args, "--ctx-size") or flag(args, "--context") or context
    out = {"context": _int(context, 32768), "gpus": gpus_of(cfg), "env": env,
           "tier_mode": str(cfg.get("tier_mode") or "auto"),
           "manual_vram_target_gb": _float(cfg.get("manual_vram_target_gb")),
           "manual_ram_target_gb": _float(cfg.get("manual_ram_target_gb"))}
    if family(cfg) == "minimax":                       # (mntq-mm3's own defaults where the config names none)
        vision, kvs = flag(args, "--vision"), flag(args, "--kv-streaming")
        out.update(images=vision == "on" or (vision is None and mm3_pack_has(cfg, "vision.hidden_size")),
                   parallel=_int(flag(args, "--parallel"), 1),
                   draft="dspark" if flag(args, "--dspark", "off") not in ("off", "none") else "none",
                   tp=_int(flag(args, "--tp"), 0), kv_cache=flag(args, "--kv-cache", "int8"),
                   kv_streaming=kvs == "on" or (kvs is None and _int(flag(args, "--kv-resident"), 0) > 0),
                   kv_resident=_int(flag(args, "--kv-resident")), cpu_threads=_int(flag(args, "--cpu-threads")),
                   reserve_gb=_float(flag(args, "--reserve-gb")), prefill_chunk=_int(flag(args, "--chunk")),
                   cache_gb=_float(flag(args, "--cache-gb")), dspark_conf=_float(flag(args, "--dspark-conf")))
        return out
    if family(cfg) == "qwen":
        ec, pf = flag(args, "--expert-cache", "auto"), flag(args, "--prefill", "auto")
        ram = mntq_names.lookup(env, "MNTQ_EXPERT_RAM_GB")
        out.update(images=bool(cfg.get("vision")), vision_gpu=_vision_gpu(cfg),
                   reserve_mib=_int(flag(args, "--vram-reserve-mib")),
                   expert_cache=None if ec == "auto" else _int(ec), prefill=None if pf == "auto" else _int(pf),
                   kv=flag(args, "--kv", "fp16"), ram_gb=_int(ram), parallel=_int(flag(args, "--parallel"), 1))
        if ggml(cfg):
            # (the ggml engine drafts with the NextN block its GGUF carries; its keys are the environment's, not the CUDA
            #  engine's --mtp / --mtp-max-t.  MNTQ_GLM_MTP_DECODE=0 or MNTQ_GLM_NO_MTP=1 is off - the latter also keeps
            #  the block out of the model, its memory left to the expert pool.  Nothing set is the engine's own choice:
            #  on where every expert is resident, and for a pool that streams, once most routed experts are; the page
            #  shows it as on, and a change writes the value that decides.)
            dec = mntq_names.lookup(env, "MNTQ_GLM_MTP_DECODE")
            off = str(mntq_names.lookup(env, "MNTQ_GLM_NO_MTP", "") or "").strip() not in ("", "0")
            # an external MTP GGUF (MNTQ_GLM_MTP_FILE) drafts even where the model file carries no NextN block
            has_draft = ggml_mtp(cfg) or bool(ggml_mtp_file(cfg))
            drafting_on = has_draft and not off and _int(dec, 1) != 0
            out.update(draft=("mtp" if mtp_source_info(cfg)["active"] == "external" else "mtp-in")
                       if drafting_on else "none",
                       dflash_kind="pack",
                       mtp_drafts=max(1, min(8, _int(mntq_names.lookup(env, "MNTQ_GLM_MTP_DRAFT"), 1) or 1)),
                       prompt_lookup=_int(flag(args, "--suffix-draft"), 3) != 0)
            return out
        # (--mtp-max-t: the MTP's window, the pending token plus the drafts it offers, so one draft is 2 - the engine's
        # own default.  --suffix-draft: 3 by the engine, the prompt lookup on; a config that leaves the flag out drafts.)
        # (reading the engine's own default here matters: --add-local-model writes the flag out at all, so a 0 read it
        # as off and the page showed a model that drafts as one that does not - and saving that page wrote the 0 in)
        # (--spec-draft-n-max: the most a DFlash2 GGUF round may offer, 1..7; the DF2P pack's width is
        #  --spec - 1 instead (its block is 8 rows), so the stepper reads --spec there. Unset or out of
        #  range reads as the default 3 drafts a round - not the engine's whole-block 7 - so a config
        #  that never named a width drafts 3 until the stepper is moved (7 is still choosable there).)
        pack_draft = flag(args, "--draft") == "dflash2"
        dflash_drafts = (_int(flag(args, "--spec"), 4) - 1) if pack_draft else (_int(flag(args, "--spec-draft-n-max"), 0) or 0)
        drafting_on = bool(flag(args, "--mtp")) and flag(args, "--mtp-max-t") != "1"
        out.update(draft="dflash2" if pack_draft or flag(args, "--dflash") else
                   ("mtp" if mtp_source_info(cfg)["active"] == "external" else "mtp-in") if drafting_on else "none",
                   dflash_kind="pack" if pack_draft else "gguf",
                   mtp_drafts=max(1, _int(flag(args, "--mtp-max-t"), 2) - 1),
                   dflash_drafts=dflash_drafts if 1 <= dflash_drafts <= 7 else 3,
                   draft_conf=_float(flag(args, "--draft-conf"), 0.7),
                   fast_mode="--tree-verify" in args or str(mntq_names.lookup(env, "MNTQ_TREE_VERIFY", "") or "") not in ("", "0"),
                   prompt_lookup=_int(flag(args, "--suffix-draft"), 3) != 0)
        return out
    if family(cfg) == "deepseek":
        dspark = flag(args, "--dspark")
        out.update(images=flag(args, "--vision") != "off",
                   reserve_mib=_int(flag(args, "--reserve-mib")), parallel=_int(flag(args, "--parallel"), 1),
                   draft="none" if dspark == "none" or (dspark is None and not ds4_has_drafter(cfg)) else "dspark",
                   tp=_int(flag(args, "--tp"), 2), mmap=flag(args, "--mmap-experts", "auto"),   # (2: the engine's own)
                   prefill_chunk=_int(flag(args, "--prefill-chunk")), cpu_threads=_int(flag(args, "--cpu-threads")),
                   # (--suffix-draft: the prompt lookup's shortest match, 3 by the engine; 0 off)
                   prompt_lookup=_int(flag(args, "--suffix-draft"), 3) != 0,
                   dspark_conf=_float(flag(args, "--dspark-conf")))
        if out["mmap"] not in ("auto", "on", "off"):
            out["mmap"] = "auto"
        return out
    ec, pf = flag(args, "--expert-cache", "auto"), flag(args, "--prefill", "auto")
    draft = "dflash2" if flag(args, "--dflash") else "mtp"
    if ggml(cfg):
        # (the ggml builds - metal/cpu/vulkan - draft with the NextN block the model file carries; its keys are the
        #  environment's, as the Qwen ggml branch above reads them: MNTQ_GLM_MTP_DECODE=0 or MNTQ_GLM_NO_MTP=1 is off)
        dec = mntq_names.lookup(env, "MNTQ_GLM_MTP_DECODE")
        off = str(mntq_names.lookup(env, "MNTQ_GLM_NO_MTP", "") or "").strip() not in ("", "0")
        draft = "none" if (off or _int(dec, 1) == 0) else "mtp"
    out.update(images=bool(cfg.get("vision")), vision_gpu=_vision_gpu(cfg),
               reserve_mib=_int(flag(args, "--vram-reserve-mib")),
               parallel=_int(flag(args, "--parallel"), 1), draft=draft,
               expert_cache=None if ec == "auto" else _int(ec), prefill=None if pf == "auto" else _int(pf),
               kv_streaming=glm_streams(cfg), kv_resident=_int(flag(args, "--kv-resident")))
    return out


def glm_streams(cfg: dict) -> bool:
    """GLM's KV streaming as the engine runs it: --kv-streaming on/off, else only a window given (--kv-resident or the
    environment's GLM_KV_RESIDENT) streams - a config from before the flag keeps every cell in VRAM."""
    args, env = cfg.get("args") or [], cfg.get("env") or {}
    kvs = flag(args, "--kv-streaming")
    if kvs is not None:
        return kvs != "off"
    return (_int(flag(args, "--kv-resident"), 0) or 0) > 0 or \
        (_int(mntq_names.lookup(env, "MNTQ_GLM_KV_RESIDENT"), 0) or 0) > 0


def _num(s: dict, key: str, lo: int, hi: int, what: str, none_ok: bool = True):
    v = s.get(key)
    if v is None or v == "":
        if none_ok:
            return None
        raise ValueError(f"{what}: a number is needed")
    if isinstance(v, bool) or _int(v) is None:
        raise ValueError(f"{what}: a whole number, please")
    v = _int(v)
    if not lo <= v <= hi:
        raise ValueError(f"{what}: from {lo} to {hi}")
    return v


def _dec(s: dict, key: str, lo: float, hi: float, what: str):
    """A decimal setting: None where empty (the engine's own), else a number from lo to hi."""
    v = s.get(key)
    if v is None or v == "":
        return None
    if isinstance(v, bool) or _float(v) is None:
        raise ValueError(f"{what}: a number, please")
    v = _float(v)
    if not lo <= v <= hi:
        raise ValueError(f"{what}: from {lo:g} to {hi:g}")
    return v


def apply(cfg: dict, settings: dict) -> dict:
    """The config with `settings` written into it (a ValueError says what is wrong, nothing changed).  Keys left out
    keep the config's value."""
    if not isinstance(settings, dict):
        raise ValueError("the settings must be a JSON object")
    fam = family(cfg)
    ds4 = fam == "deepseek"
    known = {"minimax": MM3_KEYS, "deepseek": DS4_KEYS, "qwen": QWEN_KEYS}.get(fam, GLM_KEYS)
    unknown = sorted(set(settings) - set(known))
    if unknown:
        raise ValueError(f"not a setting of this model: {', '.join(unknown)}")
    if str(cfg.get("engine") or "") == "llama":
        # The llama lane has no pack, no GPUs, no expert cache and no drafter flags: its engine setting is the
        # llama-server context (-c/--ctx-size/--context), and its environment.
        s = {**settings_of(cfg), **settings}
        out = copy.deepcopy(cfg)
        args = [str(a) for a in out.get("args") or []]
        ctx = _num(s, "context", 1024, 1048576, "Context size", none_ok=False)
        for key in ("-c", "--ctx-size", "--context"):
            if key in args[:-1]:
                args[args.index(key) + 1] = str(ctx)
                break
        else:
            args += ["-c", str(ctx)]
        out["args"] = args
        env = s.get("env") or {}
        if not isinstance(env, dict):
            raise ValueError("Environment: name = value pairs")
        clean = {}
        for k, v in env.items():
            k = str(k).strip()
            if not k:
                continue
            if not ENV_NAME.match(k):
                raise ValueError(f"Environment: {k!r} is not a variable name (letters, digits and _)")
            if str(v) == MASK and SECRET.search(k) and k in (cfg.get("env") or {}):
                v = (cfg.get("env") or {})[k]
            if ENV_LOADER.match(k) and str((cfg.get("env") or {}).get(k)) != str(v):
                raise ValueError(f"Environment: {k} changes which programs or libraries the engine loads - not from "
                                 "the page (the setup's --env sets it)")
            clean[k] = str(v)
        if clean:
            out["env"] = clean
        else:
            out.pop("env", None)
        return out
    s = {**settings_of(cfg), **settings}
    can = choices(cfg)
    out = copy.deepcopy(cfg)
    args = [str(a) for a in out.get("args") or []]
    args = set_flag(args, "--max-context", _num(s, "context", 1024, 1048576, "Context size", none_ok=False))

    gpus = s.get("gpus")
    if ggml(cfg) and cfg.get("backend") == "cpu":
        gpus = []   # the CPU engine has no GPUs to pick: an empty list is its config, and the page's (empty)
                    # GPU checkboxes must not reject every other setting of this config (draft included)
    elif not isinstance(gpus, list) or not gpus or not all(isinstance(g, int) and not isinstance(g, bool) and 0 <= g < 64
                                                           for g in gpus):
        raise ValueError("GPUs: pick at least one")
    if gpus != gpus_of(cfg):
        out["gpu"] = sorted(set(gpus))

    env = s.get("env") or {}
    if not isinstance(env, dict):
        raise ValueError("Environment: name = value pairs")
    clean = {}
    for k, v in env.items():
        k = str(k).strip()
        if not k:
            continue
        if not ENV_NAME.match(k):
            raise ValueError(f"Environment: {k!r} is not a variable name (letters, digits and _)")
        if str(v) == MASK and SECRET.search(k) and k in (cfg.get("env") or {}):
            v = (cfg.get("env") or {})[k]                # (the page's mask of a secret: its value as it was)
        if ENV_LOADER.match(k) and str((cfg.get("env") or {}).get(k)) != str(v):
            raise ValueError(f"Environment: {k} changes which programs or libraries the engine loads - not from the "
                             "page (the setup's --env sets it)")
        clean[k] = str(v)
    if clean:
        out["env"] = clean
    else:
        out.pop("env", None)

    reserve = _num(s, "reserve_mib", 0, 65536, "VRAM kept free") if fam != "minimax" else None
    if fam == "qwen":
        fast = s.get("fast_mode")
        if fast is not None and not isinstance(fast, bool):
            raise ValueError("Fast Mode: on or off")
        if fast:
            if ggml(cfg):
                raise ValueError("Fast Mode: the ggml engine has no DFlash2 tree verification - the CUDA/HIP engine does")
            # Fast Mode is one switch for the whole recipe: the DF2P pack drafter alone (solo), the full
            # 8-row block, FP16 KV (the tree path's guard), and UBTree verification itself (flags below).
            # Lossless for greedy requests (the target decides every branch); sampled requests keep linear.
            s["draft"] = "dflash2"
            s["dflash_kind"] = "pack"
            s["kv"] = "fp16"
            s["dflash_drafts"] = 7
        if s.get("draft") not in can["draft"]:
            raise ValueError("Drafting: this model file carries no in-file MTP (NextN) block"
                             if s.get("draft") == "mtp-in" and ggml(cfg)
                             else "Drafting: this pack has no in-file MTP drafter (the setup builds it)" if s.get("draft") == "mtp-in"
                             else "Drafting: no external MTP file is set for this model (the Draft button chooses one)" if s.get("draft") == "mtp"
                             else "Drafting: the DFlash2 drafter is not on this PC" if s.get("draft") == "dflash2"
                             else "Drafting: Off, MTP-In, MTP or DFlash2")
        drafts = int(_num(s, "mtp_drafts", 1, 8, "MTP drafts") or 1)
        if ggml(cfg):
            # the ggml engine reads the GGUF itself: the CUDA engine's --mtp / --mtp-max-t mean nothing to it (it reads
            # them as flags it does not know).  Its own keys are the environment's - MNTQ_GLM_MTP_DECODE=1 forces the
            # NextN block to draft, MNTQ_GLM_MTP_DRAFT is how many a round, MNTQ_GLM_NO_MTP=1 keeps the block out of the
            # model (off, and its memory left to the expert pool).
            args = drop_flag(args, "--mtp")
            args = drop_flag(args, "--mtp-max-t")
            env2 = dict(out.get("env") or {})
            for name in (*mntq_names.both_names("MNTQ_GLM_MTP_DECODE"), *mntq_names.both_names("MNTQ_GLM_MTP_DRAFT"),
                         *mntq_names.both_names("MNTQ_GLM_NO_MTP"), *mntq_names.both_names("MNTQ_GLM_MTP_FILE")):
                env2.pop(name, None)
            if s["draft"] in ("mtp-in", "mtp"):
                env2[mntq_names.shown("MNTQ_GLM_MTP_DECODE")] = "1"
                env2[mntq_names.shown("MNTQ_GLM_MTP_DRAFT")] = str(drafts)
                if s["draft"] == "mtp":   # the external file the Draft dialog chose (its record, not a rebuild: ggml reads it in place)
                    ext = mtp_source_info(cfg)["external"]
                    if ext:
                        env2[mntq_names.shown("MNTQ_GLM_MTP_FILE")] = str(ext)
            else:
                env2[mntq_names.shown("MNTQ_GLM_NO_MTP")] = "1"
            out["env"] = env2
        else:
            if s["draft"] == "dflash2":
                # the DFlash kind the page picked: the DF2P .pack or the legacy GGUF. Unset: a pack when one
                # is on this PC, else the GGUF (a config already drafting keeps drafting what it drafts).
                kind = str(s.get("dflash_kind") or "")
                pack = qwen_dflash_pack_file(cfg)
                if kind not in ("pack", "gguf"):
                    # (the config's own flags are the ground truth: a save that does not name a kind - a
                    # stale page payload, a lookup-only toggle - must keep the drafter it already has,
                    # never flip GGUF <-> pack just because the other file also exists on this PC)
                    if flag(args, "--dflash"):
                        kind = "gguf"
                    elif flag(args, "--draft") == "dflash2":
                        kind = "pack"
                    else:
                        kind = "pack" if pack is not None else "gguf"
                dfl_drafts = int(_num(s, "dflash_drafts", 1, 7, "DFlash drafts") or 3)
                if kind == "pack" and pack is None:
                    raise ValueError("Drafting: no DFlash2 .pack drafter is on this PC (the setup's packs folder?)")
                if kind == "gguf" and qwen_dflash_file(cfg) is None:
                    raise ValueError("Drafting: no DFlash2 .gguf drafter is on this PC")
                if kind == "pack":
                    # DFlash2 pack (--draft dflash2 --draft-model PACK): Flash2's DF2P block drafter. It runs
                    # ALONE by default (--draft-fallback none: no MTP layer is loaded, its memory goes to the
                    # expert pool) - so --mtp/--mtp-max-t are STRIPPED here: the engine must not even see
                    # them (their ~359 MiB stays with the expert cache). Switching the page back to MTP is
                    # still one save: the MTP branch below re-adds both from the pack's built drafter.
                    # The block is 8 rows (anchor + 7 drafts), so the window is --spec = drafts + 1 and the
                    # confidence cut is the cumulative selector product (--draft-conf, default 0.7).
                    args = drop_flag(args, "--dflash")
                    args = drop_flag(args, "--spec-draft-n-max")
                    args = drop_flag(args, "--draft-tap")
                    args = drop_flag(args, "--draft-fallback")
                    args = drop_flag(args, "--mtp")          # (solo: no MTP layer loaded - see above)
                    args = drop_flag(args, "--mtp-max-t")
                    args = set_flag(args, "--draft", "dflash2")
                    args = set_flag(args, "--draft-model", pack)
                    vocab = qwen_draft_vocab_file(cfg)
                    args = set_flag(args, "--mtp-draft-vocab", vocab) if vocab is not None \
                        else drop_flag(args, "--mtp-draft-vocab")
                    conf = _float(s.get("draft_conf"), None)
                    if conf is None:
                        conf = _float(flag(args, "--draft-conf"), 0.7)
                    args = set_flag(args, "--draft-conf", f"{conf:g}")
                    args = set_flag(args, "--spec", dfl_drafts + 1)
                else:
                    # DFlash2 GGUF (--dflash, the legacy choice): a block-diffusion drafter made for this model
                    # drafts the whole block a round and the verify window checks it in one pass. It runs ALONE
                    # - no MTP drafter is loaded at all (--mtp and --mtp-max-t are dropped, so its memory goes
                    # to the expert pool). --spec-draft-n-max (1..7) caps the drafts a round may offer; the
                    # whole block (7) is the engine's own default, so it is left out when 7 is chosen -
                    # the default 3 is written out explicitly (see shown_settings). The verify window is
                    # --spec = drafts + 1 (4 at the default 3, like the pack - no 9 floor: wide windows
                    # just drag more tiered experts through RAM/NVMe for drafts the confidence gate in
                    # draft_finish would cut anyway). --draft-conf (0.7) is the same cumulative gate.
                    args = drop_flag(args, "--draft")
                    args = drop_flag(args, "--draft-model")
                    args = drop_flag(args, "--mtp-draft-vocab")
                    args = drop_flag(args, "--mtp")
                    args = drop_flag(args, "--mtp-max-t")
                    args = set_flag(args, "--dflash", qwen_dflash_file(cfg))
                    if dfl_drafts < 7:
                        args = set_flag(args, "--spec-draft-n-max", dfl_drafts)
                    else:
                        args = drop_flag(args, "--spec-draft-n-max")
                    conf_g = _float(s.get("draft_conf"), None)
                    if conf_g is None:
                        conf_g = _float(flag(args, "--draft-conf"), 0.7)
                    args = set_flag(args, "--draft-conf", f"{conf_g:g}")
                    spec = _int(flag(args, "--spec"), 0)
                    if spec < dfl_drafts + 1:
                        args = set_flag(args, "--spec", dfl_drafts + 1)
            else:
                args = drop_flag(args, "--dflash")
                args = drop_flag(args, "--spec-draft-n-max")   # (DFlash2's cap means nothing to the MTP)
                args = drop_flag(args, "--draft")
                args = drop_flag(args, "--draft-model")
                args = drop_flag(args, "--draft-conf")
                args = drop_flag(args, "--mtp-draft-vocab")
                args = drop_flag(args, "--draft-tap")
                args = drop_flag(args, "--draft-fallback")
                if s["draft"] in ("mtp-in", "mtp"):
                    # The built drafter in <pack>/mtp is built from ONE source; switching source rebuilds it,
                    # which a settings save cannot do - the Draft dialog's build does. Say so, write nothing.
                    want = "infile" if s["draft"] == "mtp-in" else "external"
                    src_now = mtp_source_info(cfg)
                    if src_now["active"] != want:
                        raise ValueError("Drafting: switching between MTP-In and MTP rebuilds the drafter - "
                                         "use this model's Draft button for that (nothing was saved)")
                if qwen_mtp(cfg) is not None:   # (loaded either way - the server needs it; "none" keeps its drafts off)
                    args = set_flag(args, "--mtp", qwen_mtp(cfg))
                # Drafting: the MTP offers --mtp-max-t - 1 drafts a round (the window is the pending token plus them),
                # so N drafts is N + 1; off keeps the drafter loaded with its window at 1, no draft at all.  The engine
                # caps the drafter only while --mtp-max-t is below --spec (generate.cpp: `S_mtp < o.spec`), and a window
                # as wide as --spec would leave it at its one-draft default - so the verify cap is raised to fit them.
                if s["draft"] in ("mtp-in", "mtp"):
                    args = set_flag(args, "--mtp-max-t", drafts + 1)
                    spec = _int(flag(args, "--spec"), 0)
                    if spec and spec < drafts + 2:
                        args = set_flag(args, "--spec", drafts + 2)
                else:
                    args = set_flag(args, "--mtp-max-t", 1)
        # the prompt lookup (--suffix-draft): on keeps a config's own shortest match (else the 4 the Qwen configs are
        # tuned to), off is --suffix-draft 0
        if not isinstance(s.get("prompt_lookup"), bool):
            raise ValueError("Prompt lookup: on or off")
        if not s["prompt_lookup"]:
            args = set_flag(args, "--suffix-draft", 0)
        elif not _int(flag(args, "--suffix-draft"), 0):
            args = set_flag(args, "--suffix-draft", 4)
        # Images: the config's "vision" (mntq-vision with the model's mmproj) and the engine's bare --vision flag (GENI
        # requests); off keeps the entry as "vision_off", so Images can be switched on again
        if s.get("images") and not out.get("vision"):
            if not out.get("vision_off"):
                raise ValueError("Images: this model was set up without its vision encoder (the setup adds it)")
            out["vision"] = out.pop("vision_off")
        elif not s.get("images") and out.get("vision"):
            out["vision_off"] = out.pop("vision")
        args = [x for x in args if x != "--vision"] + (["--vision"] if out.get("vision") else [])
        _apply_vision_gpu(out, s)
        _check_vision_mmproj(out, cfg)
        args = set_flag(args, "--vram-reserve-mib", reserve) if reserve is not None else \
            drop_flag(args, "--vram-reserve-mib")
        ec = _num(s, "expert_cache", 1, 1000000, "Expert cache")
        args = set_flag(args, "--expert-cache", "auto" if ec is None else ec)
        # (0 is the engine's own: the batched prompt path off, prompts read token by token - the configs tuned on this
        # PC keep it, so it is a value to offer, not one to refuse)
        pf = _num(s, "prefill", 0, 65536, "Prompt chunk")
        args = set_flag(args, "--prefill", "auto" if pf is None else pf)
        kv = str(s.get("kv") or "fp16")
        if kv not in QWEN_KV:
            raise ValueError("KV cache: " + ", ".join(f.upper() for f in QWEN_KV))
        args = set_flag(args, "--kv", kv) if kv != "fp16" or "--kv" in args else args
        # Fast Mode's own flags (the switch above already forced the drafter, the full block and FP16 KV):
        # --tree-verify is a bare switch; off drops the whole trio so a later save cannot resurrect it.
        if s.get("fast_mode"):
            if "--tree-verify" not in args:
                args.append("--tree-verify")
            args = set_flag(args, "--tree-nodes", 6)
            args = set_flag(args, "--tree-width", 2)
        else:
            args = [a for a in args if a != "--tree-verify"]
            args = drop_flag(args, "--tree-nodes")
            args = drop_flag(args, "--tree-width")
        # A long context held wholly in VRAM leaves nothing for the expert pool (0 slots - and a solo
        # DFlash2 load then fails outright, ending the start): the setup's long-context configs stream
        # the KV (a resident window in VRAM, the rest in pinned RAM), so a settings context past 64K
        # does the same. At or under it the config's own --kv-streaming (or none) stands.
        if (_int(flag(args, "--max-context"), 0) or 0) > 65536 and flag(args, "--kv-streaming") != "on":
            args = set_flag(args, "--kv-streaming", "on")
        # (--parallel: QwenRows conversations at once, 1..4 - the CUDA/HIP engine's cap; 1 is the engine
        #  default and its single-sequence path, written out where it changes. The ggml builds above do not
        #  take it: their branch returned already.)
        par = _num(s, "parallel", 1, 4, "Answers at once", none_ok=False)
        args = set_flag(args, "--parallel", par) if par > 1 or "--parallel" in args else args
        ram = _num(s, "ram_gb", 0, 4096, "Experts in RAM (GB)")
        env2 = dict(out.get("env") or {})
        if ram is None:
            for name in mntq_names.both_names("MNTQ_EXPERT_RAM_GB"):   # (set under either name)
                env2.pop(name, None)
        else:
            for name in mntq_names.both_names("MNTQ_EXPERT_RAM_GB"):
                env2.pop(name, None)
            env2["MNTQ_EXPERT_RAM_GB"] = str(ram)
        if env2:
            out["env"] = env2
        else:
            out.pop("env", None)
    elif fam == "minimax":
        # (mntq-mm3 --parallel: n conversations at once - each its own KV cache in VRAM, so no KV streaming and no DSpark
        #  while it is above 1; those two settings stay as chosen for the day it is 1 again; written where it changes)
        par = _num(s, "parallel", 1, 8, "Answers at once", none_ok=False)
        args = set_flag(args, "--parallel", par) if par > 1 or "--parallel" in args else args
        if s.get("draft") not in can["draft"]:
            raise ValueError("Drafting: this pack has no DSpark drafter" if s.get("draft") == "dspark"
                             else "Drafting: DSpark or none")
        if s["draft"] == "dspark" or "--dspark" in args:
            args = set_flag(args, "--dspark", "on" if s["draft"] == "dspark" else "off")
        if s.get("images") and not can["images"]:
            raise ValueError("Images: this pack has no vision tower")
        args = set_flag(args, "--vision", "on" if s.get("images") else "off") \
            if can["images"] or "--vision" in args else args
        # (0: the layers split across the GPUs; 1, 2 or 4: the tensor-parallel path in groups of that many)
        tp = _num(s, "tp", 0, 4, "Tensor parallel", none_ok=False)
        if tp == 3:
            raise ValueError("Tensor parallel: 1, 2 or 4 GPUs a group, or 0 to split the layers")
        args = set_flag(args, "--tp", tp) if tp else drop_flag(args, "--tp")
        kv = str(s.get("kv_cache") or "int8")
        if kv not in MM3_KV and kv != flag(cfg.get("args") or [], "--kv-cache"):   # (a K,V mix the config has: kept)
            raise ValueError("KV cache: " + ", ".join(f.upper() for f in MM3_KV))
        args = set_flag(args, "--kv-cache", kv) if kv != "int8" or "--kv-cache" in args else args
        args = set_flag(args, "--kv-streaming", "on" if s.get("kv_streaming") else "off")
        kr = _num(s, "kv_resident", 1024, 1048576, "Positions kept in VRAM")
        args = set_flag(args, "--kv-resident", kr) if kr is not None and s.get("kv_streaming") else \
            drop_flag(args, "--kv-resident")
        ct = _num(s, "cpu_threads", 1, 512, "CPU threads")
        args = set_flag(args, "--cpu-threads", ct) if ct is not None else drop_flag(args, "--cpu-threads")
        # (empty: the engine's own - --reserve-gb 1.0, 0.3 with --tp; --chunk the prefill calibration's; --cache-gb 1.5,
        #  read with --tp only; --dspark-conf 0.7)
        for key, name, lo, hi, what in (("reserve_gb", "--reserve-gb", 0, 64, "VRAM kept free"),
                                        ("cache_gb", "--cache-gb", 0, 256, "Expert cache"),
                                        ("dspark_conf", "--dspark-conf", 0, 1, "Draft confidence")):
            v = _dec(s, key, lo, hi, what)
            args = set_flag(args, name, f"{v:g}") if v is not None else drop_flag(args, name)
        ch = _num(s, "prefill_chunk", 16, 65536, "Prompt chunk")
        args = set_flag(args, "--chunk", ch) if ch is not None else drop_flag(args, "--chunk")
    elif ds4:
        # (mntq-ds4 --parallel: n conversations at once - each its own context's caches in VRAM; written where it changes)
        par = _num(s, "parallel", 1, 8, "Answers at once", none_ok=False)
        args = set_flag(args, "--parallel", par) if par > 1 or "--parallel" in args else args
        if s.get("draft") not in can["draft"]:
            raise ValueError("Drafting: this pack has no DSpark drafter" if s.get("draft") == "dspark"
                             else "Drafting: DSpark or none")
        args = set_flag(args, "--dspark", "on" if s["draft"] == "dspark" else "none") \
            if ds4_has_drafter(cfg) or "--dspark" in args else args
        if s.get("images"):
            if not can["images"]:
                raise ValueError("Images: this pack has no vision tower")
            args = drop_flag(args, "--vision")
        else:
            args = set_flag(args, "--vision", "off")
        # (a group of up to every GPU picked - the calibration's 2, 4, 8, 16 or all of them; 2 on one GPU runs its
        #  layers alone, as before)
        tp = _num(s, "tp", 1, max(2, len(set(gpus))), "Tensor parallel", none_ok=False)
        args = set_flag(args, "--tp", tp)
        args = set_flag(args, "--reserve-mib", reserve) if reserve is not None else drop_flag(args, "--reserve-mib")
        if s.get("mmap") not in ("auto", "on", "off"):
            raise ValueError("Experts VRAM does not hold: auto, on or off")
        args = drop_flag(args, "--mmap-experts") if s["mmap"] == "auto" else set_flag(args, "--mmap-experts", s["mmap"])
        for key, name, lo, hi, what in (("prefill_chunk", "--prefill-chunk", 16, 65536, "Prompt chunk"),
                                        ("cpu_threads", "--cpu-threads", 1, 512, "CPU threads")):
            v = _num(s, key, lo, hi, what)
            args = set_flag(args, name, v) if v is not None else drop_flag(args, name)
        # the prompt lookup: on keeps a config's own shortest match (else the engine's 3), off is --suffix-draft 0
        if not isinstance(s.get("prompt_lookup"), bool):
            raise ValueError("Prompt lookup: on or off")
        if not s["prompt_lookup"]:
            args = set_flag(args, "--suffix-draft", 0)
        elif not _int(flag(args, "--suffix-draft"), 0):
            args = drop_flag(args, "--suffix-draft")
        conf = _dec(s, "dspark_conf", 0, 1, "Draft confidence")
        args = set_flag(args, "--dspark-conf", f"{conf:g}") if conf is not None else drop_flag(args, "--dspark-conf")
    else:
        par = _num(s, "parallel", 1, 8, "Answers at once", none_ok=False)
        args = set_flag(args, "--parallel", par) if par > 1 or "--parallel" in args else args
        if s.get("draft") not in can["draft"]:
            raise ValueError("Drafting: the DFlash2 drafter is not on this PC (the setup's --draft dflash2 downloads "
                             "it)" if s.get("draft") == "dflash2" else "Drafting: MTP or DFlash2")
        if s["draft"] == "dflash2":
            args = set_flag(args, "--dflash", dflash_file(cfg))
        else:
            args = drop_flag(args, "--dflash")
        if ggml(cfg) and s["draft"] in ("mtp", "none"):
            # the ggml builds read their drafting keys from the environment, as the Qwen ggml branch above: the CUDA
            # engine's --mtp / --mtp-max-t mean nothing to them.  MNTQ_GLM_MTP_DECODE=1 forces the NextN block to draft,
            # MNTQ_GLM_NO_MTP=1 keeps it out of the model (off, its memory left to the expert pool).
            env2 = dict(out.get("env") or {})
            for name in (*mntq_names.both_names("MNTQ_GLM_MTP_DECODE"), *mntq_names.both_names("MNTQ_GLM_NO_MTP")):
                env2.pop(name, None)
            env2[mntq_names.shown("MNTQ_GLM_MTP_DECODE" if s["draft"] == "mtp" else "MNTQ_GLM_NO_MTP")] = "1"
            out["env"] = env2
        if s.get("images") and not out.get("vision"):
            if not out.get("vision_off"):
                raise ValueError("Images: this model was set up without its image encoder (the setup adds it)")
            out["vision"] = out.pop("vision_off")
        elif not s.get("images") and out.get("vision"):
            out["vision_off"] = out.pop("vision")       # (kept, so Images can be switched on again)
        _apply_vision_gpu(out, s)
        _check_vision_mmproj(out, cfg)
        args = set_flag(args, "--vram-reserve-mib", reserve) if reserve is not None else \
            drop_flag(args, "--vram-reserve-mib")
        # (a flag the config does not have is written only when its value changes: a config from an older setup, run
        #  by the engine it was built with, keeps its command - that engine may not know the newer flags)
        ec = _num(s, "expert_cache", 1, 1000000, "Expert cache")
        if ec is not None or "--expert-cache" in args:
            args = set_flag(args, "--expert-cache", "auto" if ec is None else ec)
        pf = _num(s, "prefill", 64, 65536, "Prompt chunk")
        if pf is not None or "--prefill" in args:
            args = set_flag(args, "--prefill", "auto" if pf is None else pf)
        if "--kv-streaming" in args or bool(s.get("kv_streaming")) != glm_streams(cfg):
            args = set_flag(args, "--kv-streaming", "on" if s.get("kv_streaming") else "off")
        kr = _num(s, "kv_resident", 1024, 1048576, "Positions kept in VRAM")
        args = set_flag(args, "--kv-resident", kr) if kr is not None and s.get("kv_streaming") else \
            drop_flag(args, "--kv-resident")
    # manual memory tiering (serve/tier_alloc.py): the mode and its clamped targets are stored on the
    # config, and the flags/env they imply are written last, so neither the calibrated reserve/expert
    # cache nor a stale page payload can override them.  Auto removes them again (the settings above -
    # reserve, expert cache, the RAM tier - then rule as before).
    tier_mode = str(s.get("tier_mode") or "auto")
    if tier_mode not in ("auto", "manual"):
        raise ValueError("Memory tiering: Auto (Calibrated) or Manual Allocation")
    env_final = dict(out.get("env") or {})
    if tier_mode == "manual":
        vram_req = _dec(s, "manual_vram_target_gb", 0.5, 4096, "Target VRAM usage")
        if vram_req is None:
            raise ValueError("Target VRAM usage: a number of GB is needed in Manual Allocation")
        ram_req = _dec(s, "manual_ram_target_gb", 0, 65536, "Target System RAM usage")
        picked = [g for g in machine_gpus(str(cfg.get("backend") or "cuda")) if g.get("index") in set(gpus)]
        vram_total = sum(g["vram_gb"] for g in picked if g.get("vram_gb")) or None
        clamped = tier_alloc.clamp_targets(vram_req, ram_req, vram_total, tier_alloc.ram_total_gb())
        set_args, set_env, _drop = tier_alloc.manual_flags(fam, clamped)
        for name, value in set_args.items():
            args = set_flag(args, name, value)
        for name, value in set_env.items():   # (both names out first: a stale alias must not survive beside the new value)
            for alias in mntq_names.both_names(name):
                env_final.pop(alias, None)
            env_final[name] = value
        out["tier_mode"] = "manual"
        out["manual_vram_target_gb"] = clamped["vram_gb"]
        if clamped["ram_gb"] is not None:
            out["manual_ram_target_gb"] = clamped["ram_gb"]
        else:
            out.pop("manual_ram_target_gb", None)
    else:
        for key in TIER_KEYS:
            out.pop(key, None)
        for name in mntq_names.both_names("STRATA_SERVE_FREE_FLOOR_MIB"):   # (manual's autosizer cap, either name)
            env_final.pop(name, None)
        if fam == "glm":                                      # (the GLM lane's RAM cap is manual's alone)
            for name in mntq_names.both_names("MNTQ_EXPERT_RAM_GB"):
                env_final.pop(name, None)
        if ds4:
            args = drop_flag(args, "--ssd-cache")             # (manual's RAM store; auto is the engine's off/auto)
    if env_final:
        out["env"] = env_final
    else:
        out.pop("env", None)
    out["args"] = args
    return out


def shown_env(env: dict | None) -> dict:
    """A config's environment as the page gets it: a secret's value (a name with key, token, secret or password in it,
    as the server's report leaves them out) masked - a save that sends the mask back keeps the config's value."""
    return {str(k): (MASK if SECRET.search(str(k)) and str(v) else str(v)) for k, v in (env or {}).items()}


def shown_settings(cfg: dict) -> dict:
    return {**settings_of(cfg), "env": shown_env(cfg.get("env"))}


def command(cfg: dict) -> dict:
    """What the config runs: the engine, its arguments and its environment (the page's preview, secrets masked)."""
    return {"exe": Path(str(cfg.get("exe") or "mntq")).name, "args": [str(a) for a in cfg.get("args") or []],
            "env": shown_env(cfg.get("env"))}


# ------------------------------------------------------------------ the list
def config_paths(root: Path) -> list:
    """The installed models' configs, the most recently used first (mntq.py's configs()): `root` and, beside it a
    models_cfg/ - the setup writes a downloaded model's config next to mntq.py and the dashboard's own Add Local Model
    writes its model's in models_cfg/, so a folder that is the project's holds models in both."""
    try:
        found = [p for base in (Path(root), Path(root) / "models_cfg") for p in base.glob("mntq-*.json")
                 if not p.name.endswith(".shared-settings.json")]
        return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return []


def read(path: Path) -> dict:
    try:
        cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return cfg if isinstance(cfg, dict) else {}
    except (OSError, ValueError):
        return {}


def write(path: Path, cfg: dict):
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def folder_size(pack: Path | None, model_dir: Path | None = None) -> int | None:
    """The model's files: its GGUF folder and its pack, one level each.  A GLM pack sits apart from its files
    (models_cfg/packs), so the folder its config names comes in as `model_dir`; else it is the pack's own."""
    if pack is None:
        return None
    total = 0
    for d in (model_dir or pack.parent, pack):
        try:
            with os.scandir(d) as it:
                for e in it:
                    if e.is_file(follow_symlinks=False):
                        total += e.stat(follow_symlinks=False).st_size
        except OSError:
            continue
    return total or None


_LLAMA_QUANT = re.compile(
    r"(?:^|[-_.])((?:UD-)?(?:IQ\d(?:_[A-Z0-9]+)*|Q\d(?:_[A-Z0-9]+)*|BF16|F16|F32|FP16))$", re.I)


def llama_parts(cfg: dict, path: Path | None = None) -> tuple[str, str | None]:
    """(model name, quant) of a llama-server lane config from its model_name or GGUF file stem.  Dense lanes
    written by add_dense_model have no installer record: "Qwopus3.5-9B-Coder-MTP-Q4_K_M" is shown as
    "Qwopus3.5-9B-Coder-MTP · Q4_K_M" instead of None / a duplicated stem."""
    name = str(cfg.get("model_name") or "").strip()
    if not name:
        lm = llama_model_of(cfg)
        name = lm.stem if lm else (path.stem.removeprefix("mntq-") if path else "")
    if not name:
        return "", None
    name = re.sub(r"-\d{5}-of-\d{5}$", "", name)          # (shard suffix of a split GGUF)
    m = _LLAMA_QUANT.search(name)
    if m and m.start() > 0:
        model = name[:m.start()].rstrip("-_.")
        quant = name[m.start():].lstrip("-_.")
        return model or name, quant or None
    return name, None


def llama_label(cfg: dict, path: Path | None = None) -> str | None:
    """Display label for a llama-server lane config without a setup installer record."""
    if str(cfg.get("engine") or "") != "llama":
        return None
    model, quant = llama_parts(cfg, path)
    if not model:
        return None
    return f"{model} · {quant}" if quant else model


def quant_label(cfg: dict, path: Path) -> str:
    """The files a config runs, as shown after the model's name ("Mantiq-XS", "UD-Q8_K_XL", "EXL3 3.5 bpw" - the setup's
    names, mntq_quants); else its installer key, or the config's own name for one the setup did not write."""
    fam, key = family(cfg), mntq_quants.config_key(cfg)
    what = mntq_quants.tier(fam, key) or mntq_quants.OTHERS.get((fam, key)) or OTHER_QUANTS.get((fam, str(key).lower()))
    if what or key:
        return str(what or key)
    if str(cfg.get("engine") or "") == "llama":
        _, quant = llama_parts(cfg, path)
        if quant:
            return quant
    return path.stem.removeprefix("mntq-").removesuffix("-hip")


def missing(cfg: dict) -> str | None:
    """What keeps a config from starting (mntq.py stops at it - a switch to it would leave no model running): None when
    its engine and pack are named and the pack is on this PC.  A llama-server lane (`engine: "llama"`, e.g. Qwen4 on
    a CPU-only install) has NO MoE pack: its engine and its GGUF are what must be there."""
    if str(cfg.get("engine") or "") == "llama":
        exe = cfg.get("exe")
        if not exe or not Path(exe).is_file():
            return "its llama-server engine is not on this PC"
        model = llama_model_of(cfg)
        if model is None:
            return "its model file is not set"
        if not model.is_file():
            return f"its model file is not on this PC ({model})"
        return None
    pack = pack_of(cfg)
    if not cfg.get("exe") or pack is None:
        return "its engine or pack is not set"
    if not pack.is_dir():
        return f"its model files are not on this PC ({shard_dir_of(cfg)})"
    return None


def describe(path: Path, running: str | None) -> dict:
    cfg = read(path)
    pack = pack_of(cfg)
    lm = llama_model_of(cfg) if str(cfg.get("engine") or "") == "llama" else None
    why = missing(cfg)
    inst = cfg.get("installer") or {}
    script = next((s.name for s in (path.with_name(f"run-{path.stem}.sh"), path.with_name(f"run-{path.stem}.bat"))
                   if s.is_file()), None)
    try:
        used = path.stat().st_mtime
    except OSError:
        used = None
    cur = shown_settings(cfg)
    setup = dict(inst.get("as_set_up") or cur)
    setup["env"] = shown_env(setup.get("env"))
    llama = str(cfg.get("engine") or "") == "llama"
    model_name = cfg.get("model_name") or (llama_parts(cfg, path)[0] if llama else "")
    return {"file": path.name, "path": str(path), "model": model_name, "family": family(cfg),
            "model_label": mntq_quants.config_label(cfg) or (llama_label(cfg, path) if llama else None),   # (the model as users see it: "Qwopus3.6 ... Hermes · Q8_0")
            "quant": quant_label(cfg, path), "backend": cfg.get("backend") or "cuda", "written": inst.get("written"),
            "used": used, "running": running is not None and str(path.resolve()) == str(Path(running).resolve()),
            "port": cfg.get("port"), "script": script,
            "folder": str(lm.parent) if lm else (str(shard_dir_of(cfg)) if pack else None),
            "size": ((lm.stat().st_size if lm.is_file() else None) if lm
                     else folder_size(pack, shard_dir_of(cfg))),
            "ok": why is None, "missing": why,
            "settings": cur, "setup": setup, "choices": choices(cfg), "command": command(cfg),
            "mtp_source": mtp_source_info(cfg),
            "vision_source": vision_source_info(cfg),
            "dflash_source": dflash_source_info(cfg),
            "contexts": {"deepseek": DS4_CONTEXTS, "minimax": MM3_CONTEXTS, "qwen": QWEN_CONTEXTS}.get(family(cfg),
                                                                                                       CONTEXTS),
            # (the Engine settings' Context size slider: the same range as Settings > Model's for this model)
            "context_range": context_range(trained_context_of(cfg), cur.get("context"),
                                           {"deepseek": "ds4", "minimax": "mm3"}.get(family(cfg), ""))}


_gpu_cache: dict = {}


def machine_gpus(backend: str = "cuda") -> list:
    """This PC's GPUs as the setup numbers them ([{index, name, vram_gb}]), asked once a minute."""
    now = time.time()
    hit = _gpu_cache.get(backend)
    if hit and now - hit[0] < 60:
        return hit[1]
    found = []
    try:
        import setup as SU                              # (the project's setup.py: nvidia-smi / the KFD topology)
        if backend == "hip":
            raw = SU.amd_gpus()
        elif backend == "vulkan":                       # (ggml's Vulkan backend: the GPU's own driver, any make)
            raw = SU.gpus() or SU.amd_gpus()
        else:
            raw = SU.gpus()
        found = [{"index": int(g["index"]), "name": g.get("name"), "vram_gb": g.get("vram_gb")} for g in raw or []]
    except (ImportError, OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        found = []
    _gpu_cache[backend] = (now, found)
    return found


def listing(root: Path, running: str | None) -> dict:
    models = [describe(p, running) for p in config_paths(root)]
    backend = next((m["backend"] for m in models if m["running"]), models[0]["backend"] if models else "cuda")
    gpus = machine_gpus(backend)
    seen = {g["index"] for g in gpus}
    for m in models:                                   # (a GPU a config names that the PC does not list now)
        for i in m["settings"]["gpus"]:
            if i not in seen:
                seen.add(i)
                gpus.append({"index": i, "name": None, "vram_gb": None})
    ram_gb = tier_alloc.ram_total_gb()      # (the Memory Tiering sliders' System RAM total)
    return {"models": models, "gpus": sorted(gpus, key=lambda g: g["index"]), "contexts": CONTEXTS,
            "ram_gb": round(ram_gb, 1) if ram_gb else None}


def own_defaults(path: Path) -> bool:
    """A switch to the config at `path` (the Models page): its model's own sampling and thinking level
    (mntq_quants.MODEL_DEFAULTS, as the setup writes them) written into it where they differ - a config from an older
    setup, or with another model's values - the one before kept beside it (<config>.prev).  True when it changed."""
    cfg = read(path)
    if not cfg:
        return False
    sampling, effort = mntq_quants.model_defaults(cfg)
    budget = mntq_quants.thinking_budget_for(cfg)      # (GLM's 8192 where none was set, or still the old 32768)
    if cfg.get("sampling") == sampling and cfg.get("reasoning_effort") == effort and budget is None:
        return False
    p = Path(path)
    p.with_name(p.name + ".prev").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    st = p.stat()
    write(p, {**cfg, "sampling": sampling, "reasoning_effort": effort,
              **({} if budget is None else {"thinking_budget": budget})})
    os.utime(p, (st.st_atime, st.st_mtime))
    return True


# Settings classes for a save on the RUNNING model (serve/server.py's model_settings):
#  hot:     per-request GEN keys the Qwen engine reads each round (draft_conf, mtp_drafts,
#           dflash_drafts, prompt_lookup on/off) - they apply from the next request, clamped
#           down-only to what the running engine loaded. Lowering --spec (the pack's drafts+1)
#           is hot too; raising it widens the verify window loaded at start, so it reloads.
#  swap:    which drafter/file the engine runs (kind or file flags): the resident engine can
#           hot-swap it between requests (its DRAFT command) keeping the trunk weights/KV.
#           Only the native Qwen engine; every other family keeps the reload path.
#  changed: anything else in the engine's command/environment (context, --parallel slots, KV,
#           GPUs, expert cache, vision, ...) sizes buffers/KV/graphs at load - a restart is due
#           (a Turbo marker alone is not one).
HOT_FLAGS = ("--draft-conf", "--spec-draft-n-max", "--mtp-max-t", "--suffix-draft")
SWAP_FLAGS = ("--mtp", "--draft", "--draft-model", "--dflash", "--mtp-draft-vocab",
              "--draft-tap", "--draft-fallback")


def _flag_map(args: list, names) -> dict:
    """{flag: value} for the named flags in `args` (last occurrence wins, as the engine's parse)."""
    out = {}
    for i, a in enumerate(args or []):
        if a in names and i + 1 < len(args):
            out[a] = args[i + 1]
    return out


def _strip_flags(args: list, names) -> list:
    out, skip = [], False
    for a in args or []:
        if skip:
            skip = False
            continue
        if a in names:
            skip = True
            continue
        out.append(a)
    return out


def _classify(cfg: dict, new: dict) -> tuple[bool, bool, bool]:
    """(reload, hot, swap) for writing `new` over `cfg`: see HOT_FLAGS/SWAP_FLAGS above."""
    qwen_native = family(cfg) == "qwen" and not ggml(cfg)
    old_args, new_args = cfg.get("args") or [], new.get("args") or []
    spec_old = _int(flag(old_args, "--spec"), 0) or 0
    spec_new = _int(flag(new_args, "--spec"), 0) or 0
    spec_hot = spec_new <= spec_old        # a narrower verify window than the running one: live-clamped
    strip = list(HOT_FLAGS) + (list(SWAP_FLAGS) if qwen_native else []) + (["--spec"] if spec_hot else [])
    reload_needed = (_strip_flags(old_args, strip) != _strip_flags(new_args, strip)
                     or new.get("gpu") != cfg.get("gpu")
                     or any(new.get(k) != cfg.get(k) for k in ("vision", "vision_off", "env")))
    hot = (_flag_map(old_args, HOT_FLAGS) != _flag_map(new_args, HOT_FLAGS)
           or (spec_old != spec_new and spec_hot))
    swap = bool(qwen_native) and _flag_map(old_args, SWAP_FLAGS) != _flag_map(new_args, SWAP_FLAGS)
    return reload_needed, hot, swap


def _commit(path: Path, cfg: dict, new: dict) -> dict:
    """`new` written over the config at `path` (`cfg` as it was): its settings before kept beside it (<config>.prev), and
    the first time the page changes it, what the setup wrote (installer.as_set_up).  "changed": a RELOAD-class change
    (context, slots, KV, vision, ...) - a restart is due.  "hot": per-request scalars only, live from the next
    request.  "swap": the drafter kind/file changed on a native Qwen config - the running engine hot-swaps it
    between requests when it can (serve/server.py), else it applies from its next start like a reload change."""
    changed, hot, swap = _classify(cfg, new)
    if new == cfg:
        return {"changed": False, "hot": False, "swap": False}
    inst = new.setdefault("installer", {})
    if "as_set_up" not in inst:
        inst["as_set_up"] = settings_of(cfg)
    prev = Path(path).with_name(Path(path).name + ".prev")
    prev.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    st = Path(path).stat()
    write(path, new)
    os.utime(path, (st.st_atime, st.st_mtime))         # (its time says when it last ran: a start picks the latest)
    return {"changed": changed, "hot": hot, "swap": swap, "prev": prev.name}


def save(path: Path, settings: dict) -> dict:
    """The settings written into the config at `path` (its settings before kept beside it, <config>.prev, and the
    first time the page changes it, what the setup wrote: installer.as_set_up, the page's Reset)."""
    cfg = read(path)
    if not cfg:
        raise ValueError(f"{Path(path).name}: not a config Mantiq can read")
    return _commit(path, cfg, apply(cfg, settings))


# ------------------------------------------------------------------ Turbo (the page's Turbo button)
# The fastest settings the engine has, for people who play with speed and run benchmarks.  What the engine needs a start
# for is written into the config (the same "settings saved, Mantiq starts again" flow); the config keeps a "turbo" note:
# what it was before, so that switching Turbo off puts every one of these back.  The request-level half (greedy
# decoding, the fastest thinking level, coding prompts) lives in the page (serve/web/turbo-core.js).
TURBO_CONTEXT = 32768                               # GLM and MiniMax: a smaller context leaves VRAM to the experts ...
TURBO_CONTEXT_FAMILIES = ("glm", "minimax")         # ... DeepSeek's context is cheap, Qwen keeps its own
# Turbo trades quality for speed on purpose (benchmarks, playing with the engine): it goes past the safeguards.
# Expert skipping, where the engine has it: GLM's MISS_SKIP leaves out the light experts VRAM does not
# hold on layers 23 and up, at the highest value the docs measured (0.16: 30.9 vs 27.4 tok/s on Mantiq-S24, KL 0.075;
# _FROM stays 23 - the docs warn the early layers notice it far more); DeepSeek's RAM_SKIP the same rule for every
# expert VRAM does not hold, at the highest value documented (Mantiq-XS, DSpark: 27.8 -> 39.7 tok/s at 0.14).  MiniMax and
# Qwen have no skipping.  DeepSeek's DSPARK_CUM is lowered with the draft floor below (longer verified windows).
# Not used: MNTQ_GLM_TRUNK_KEEP(_MAP) (its layer map is per model, a uniform value hurts the early layers),
# MNTQ_*_DISK_SKIP_* (only for experts that fit neither VRAM nor RAM), MNTQ_GLM_DFLASH_MIN/_CUM (meant for per-request
# tuning, no measured fast value).  The loop guard (MNTQ_LOOP_GUARD) is deliberately NOT touched: it costs no speed and
# stops greedy runaway loops, which would ruin a benchmark.
# Where the whole model is in VRAM those skips have nothing to leave out, so Turbo also caps the routed experts a token
# computes, wherever they live (MNTQ_*_RESIDENT_TOPK; the weight rule MNTQ_*_RESIDENT_SKIP_W is not
# used: on the AMD Strix Halo test PC 0.20 already gave garbage, the rank cap degrades more gently).  The values are the
# fastest whose output was still sound there (a three.js page that parses with `node --check`, short factual answers):
# DeepSeek IQ1_M keeps 3 of its 6 experts a token (40.8 -> 49.5 tok/s with Turbo's other settings), GLM Mantiq-M-Derisked 4
# of its 8 (33.2 -> 38.8; 3 gave a page with a duplicate import and slower drafts).
TURBO_ENV = {"glm": {"MNTQ_GLM_MISS_SKIP_W": "0.16", "MNTQ_GLM_MISS_SKIP_FROM": "23", "MNTQ_GLM_RESIDENT_TOPK": "4"},
             "deepseek": {"MNTQ_DS4_RAM_SKIP_W": "0.14", "MNTQ_DS4_DSPARK_CUM": "0.3", "MNTQ_DS4_RESIDENT_TOPK": "3"}}
# the drafter that goes fastest where the pack has it: DSpark (DeepSeek, MiniMax), MTP (Qwen).  GLM keeps the drafter the
# setup measured for this PC (MTP or DFlash2: which is faster depends on the GPUs).
TURBO_DRAFT = {"deepseek": "dspark", "minimax": "dspark", "qwen": "mtp"}
# DSpark's draft confidence floor (default 0.7), lowered so that longer windows are verified
TURBO_DSPARK_CONF = 0.3
TURBO_DSPARK_FAMILIES = ("deepseek", "minimax")
# The smallest quants (GLM and DeepSeek Mantiq-XS, experts at 1-2 bits) keep every expert a token routes to: on 3x V100 the
# cap gained at most 2-6% there, and GLM Mantiq-XS with 4 of 8 experts invented three.js classes and rambled.
TURBO_NO_TOPK = ("mntq-xs",)


def turbo_smallest_quant(cfg: dict) -> bool:
    """Whether cfg runs one of TURBO_NO_TOPK's quants (the setup's record of the quant, else the pack's folder)."""
    inst = cfg.get("installer") or {}
    names = [str(inst.get(k) or "") for k in ("ds4_quant", "quant", "model_dir")]
    args = cfg.get("args") or []
    names += [str(args[i + 1]) for i, a in enumerate(args[:-1]) if a in ("--pack", "--glm-pack")]
    return any(t in n.lower().replace("_", "-") for n in names for t in TURBO_NO_TOPK)


def turbo_patch(cfg: dict) -> dict:
    """The engine settings Turbo changes in `cfg` (only those that differ from what it has now), for apply()."""
    fam, cur, can = family(cfg), settings_of(cfg), choices(cfg)
    patch = {}
    if fam in TURBO_CONTEXT_FAMILIES and (cur.get("context") or 0) > TURBO_CONTEXT:
        patch["context"] = TURBO_CONTEXT
    if (cur.get("parallel") or 1) > 1:                 # (one answer at a time is the fastest one)
        patch["parallel"] = 1
    want = TURBO_DRAFT.get(fam)
    if want and want in can["draft"] and cur.get("draft") != want:
        patch["draft"] = want
    if fam in TURBO_DSPARK_FAMILIES and (want in can["draft"] or cur.get("draft") == "dspark")             and cur.get("dspark_conf") != TURBO_DSPARK_CONF:
        patch["dspark_conf"] = TURBO_DSPARK_CONF
    if fam == "deepseek" and cur.get("prompt_lookup") is False:
        patch["prompt_lookup"] = True
    env = TURBO_ENV.get(fam)
    if env and turbo_smallest_quant(cfg):              # (no expert cap on the 1-2 bit quants: see TURBO_NO_TOPK)
        env = {k: v for k, v in env.items() if not k.endswith("_RESIDENT_TOPK")}
    if env and any(cur["env"].get(k) != v for k, v in env.items()):
        patch["env"] = {**cur["env"], **env}
    return patch


def turbo_on(cfg: dict) -> bool:
    return isinstance(cfg.get("turbo"), dict)


def turbo_info(cfg: dict) -> dict:
    """What the page needs: whether Turbo is on, and what switching it on would change (before -> after)."""
    cur = settings_of(cfg)
    if turbo_on(cfg):
        return {"on": True, "family": family(cfg), "since": cfg["turbo"].get("since"), "plan": {}}
    patch = turbo_patch(cfg)
    return {"on": False, "family": family(cfg),
            "plan": {k: {"from": cur.get(k), "to": v} for k, v in patch.items() if k != "env"},
            "env": {k: v for k, v in (patch.get("env") or {}).items() if cur["env"].get(k) != v}}


def turbo_enable(path: Path) -> dict:
    """Turbo on: its settings written into the config at `path`, and the note that undoes them.  "changed": the engine
    must start again."""
    cfg = read(path)
    if not cfg:
        raise ValueError(f"{Path(path).name}: not a config Mantiq can read")
    if turbo_on(cfg):
        raise ValueError("Turbo is already on")
    cur, patch = settings_of(cfg), turbo_patch(cfg)
    new = apply(cfg, patch)
    new["turbo"] = {"since": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "before": {k: cur.get(k) for k in patch},            # (the settings Turbo changed, as they were)
                    "args": list(cfg.get("args") or []), "env": cfg.get("env"),   # (and the command and environment whole)
                    "applied": {"args": list(new.get("args") or []), "env": new.get("env")}}
    return _commit(path, cfg, new)


def turbo_disable(path: Path) -> dict:
    """Turbo off: the config as it was before.  The command and environment come back whole when nothing else changed
    them since; if they were changed meanwhile (the context raised, a setting edited), only the settings Turbo changed go
    back to what they were."""
    cfg = read(path)
    if not cfg:
        raise ValueError(f"{Path(path).name}: not a config Mantiq can read")
    note = cfg.get("turbo")
    if not isinstance(note, dict):
        raise ValueError("Turbo is not on")
    applied = note.get("applied") or {}
    if list(cfg.get("args") or []) == applied.get("args") and cfg.get("env") == applied.get("env"):
        new = copy.deepcopy(cfg)
        new["args"] = list(note.get("args") or [])
        if note.get("env"):
            new["env"] = note["env"]
        else:
            new.pop("env", None)
    else:
        new = apply(cfg, dict(note.get("before") or {}))
    new.pop("turbo", None)
    return _commit(path, cfg, new)


# ------------------------------------------------------------------ deleting a model (the page's Delete)
# Off the list: its config, its start scripts and what Mantiq keeps beside it.  With its files: what the setup downloaded
# for it and the pack Mantiq built - never a file another model here runs from, nor one outside the models folder the
# setup downloaded into (a GGUF of your own stays; its pack goes).  Its DFlash2 drafter goes too: another model drafting
# with the same file drafts with MTP from then on (its --dflash taken out).
GGUF_PART = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.I)


def _res(p) -> Path | None:
    try:
        return Path(p).expanduser().resolve() if p else None
    except (OSError, RuntimeError, ValueError, TypeError):
        return None


def _within(p: Path, d: Path) -> bool:
    """`p` is `d` or in it."""
    return p == d or d in p.parents


def drafter_of(cfg: dict) -> Path | None:
    """The DFlash2 drafter a config drafts with (a DF2P pack or a GGUF), or the one its setup downloaded for it."""
    args = cfg.get("args") or []
    p = flag(args, "--draft-model") if flag(args, "--draft") == "dflash2" else flag(args, "--dflash")
    if p:
        return Path(p)
    return dflash_file(cfg) if (cfg.get("installer") or {}).get("draft") == "dflash2" else None


def vision_files(cfg: dict) -> list:
    """GLM's image encoder: its mmproj and vocab files (on or switched off)."""
    out = []
    for key in ("vision", "vision_off"):
        v = cfg.get(key)
        if isinstance(v, dict):
            out += [Path(v[k]) for k in ("mmproj", "model") if isinstance(v.get(k), str) and v[k]]
    return out


def pack_shards(pack: Path, model_dir: Path | None = None) -> list:
    """The model files a pack indexes, in their folder (a GLM pack sits apart from its files: `model_dir` is that
    folder, the pack's own when not given): its sources.json's list, else the GGUF its native_experts.txt names (every
    part of a split one)."""
    names = []
    try:
        rec = json.loads((pack / "sources.json").read_text(encoding="utf-8")).get("files") or []
        names = [r["name"] for r in rec if isinstance(r, dict) and isinstance(r.get("name"), str)]
    except (OSError, ValueError, AttributeError):
        names = []
    if not names:
        try:
            with open(pack / "native_experts.txt", encoding="utf-8") as f:
                m = re.search(r"absolute offsets in ([^,)]+)", f.readline())
        except OSError:
            m = None
        first = Path(m.group(1).strip()).name if m else None
        part = GGUF_PART.match(first) if first else None
        names = ([f"{part.group(1)}-{i:05d}-of-{part.group(3)}.gguf" for i in range(1, int(part.group(3)) + 1)]
                 if part else [first] if first else [])
    return [(model_dir or pack.parent) / Path(n).name for n in names]   # (by name: nothing outside the model's folder)


def runs_from(cfg: dict) -> list:
    """Every path a config runs from: its pack and the model files in it, its drafter, image encoder and tokenizer, and
    the folder or GGUF its setup named."""
    pack = pack_of(cfg)
    found = ([pack] + pack_shards(pack, shard_dir_of(cfg))) if pack else []
    inst = cfg.get("installer") or {}
    found += [Path(inst[k]) for k in ("model_dir", "gguf", "gguf_dir") if isinstance(inst.get(k), str) and inst[k]]
    found += [Path(v) for v in (flag(cfg.get("args") or [], "--dflash"), flag(cfg.get("args") or [], "--mtp"),
                                cfg.get("tokenizer")) if isinstance(v, str) and v]
    found += vision_files(cfg)
    return [r for r in map(_res, found) if r is not None]


def _size(p: Path) -> int:
    try:
        st = os.lstat(p)
    except OSError:
        return 0
    if not stat.S_ISDIR(st.st_mode):
        return st.st_size if stat.S_ISREG(st.st_mode) else 0
    total = 0
    for dp, _, files in os.walk(p):                     # (symlinked folders: not followed)
        for n in files:
            try:
                st = os.lstat(os.path.join(dp, n))
            except OSError:
                continue
            # (a hard link another model's folder also holds - the Engram tables the setup links between folders - frees
            # nothing when this one goes: the data stays with the last link, so it is not counted)
            total += st.st_size if stat.S_ISREG(st.st_mode) and st.st_nlink <= 1 else 0
    return total


def _links_into(roots: list, p: Path) -> bool:
    """Whether a symbolic link under one of `roots` (another model's folders) points into `p`: deleting `p` would leave
    it dangling (the setup links the Engram tables between model folders when it cannot hard link them)."""
    seen = 0
    for r in roots:
        if not r.is_dir():
            continue
        for dp, dirs, files in os.walk(r):
            for n in dirs + files:
                seen += 1
                f = os.path.join(dp, n)
                if os.path.islink(f) and _within(_res(f) or Path(f), p):
                    return True
            if seen > 20000:
                return False
    return False


def delete_plan(root: Path, path: Path) -> dict:
    """What deleting the config at `path` with its files would delete: {"ok", "why" (when not ok), "items": [{"path",
    "what" (folder, pack, gguf, vision, drafter), "bytes"}], "bytes", "folder", "gguf" (model files), "pack", "vision",
    "drafter" (its bytes, or None), "drafter_users" (the other configs drafting with it), "kept" (what stays, said)}."""
    path = Path(path)
    cfg = read(path)
    me = _res(path)
    others = [(p, read(p)) for p in config_paths(root) if _res(p) != me]
    refs = [r for _, c in others for r in runs_from(c)]
    homes = [h for h in (_res(shard_dir_of(c)) for _, c in others) if h is not None]   # (their folders: links in them)
    out = {"ok": False, "why": None, "items": [], "bytes": 0, "folder": None, "gguf": 0, "pack": False,
           "vision": False, "drafter": None, "drafter_users": [], "kept": []}
    models = _res((cfg.get("installer") or {}).get("models_dir"))
    pack = _res(pack_of(cfg))
    if models is None or pack is None:
        out["why"] = "Mantiq's setup did not download this model's files, so it does not know which ones are its own"
        return out
    folder = _res(shard_dir_of(cfg))
    out["folder"] = str(folder)
    project = _res(Path(root))
    items: list = []

    def shared(p: Path) -> bool:                        # (another model runs from it, or from something in it, or links to it)
        return any(_within(r, p) for r in refs) or _links_into(homes + refs, p)

    def covered(p: Path) -> bool:
        return any(_within(p, it) for it, _ in items)

    def add(p: Path, what: str):
        if not covered(p) and (p.exists() or p.is_symlink()):
            items.append((p, what))

    downloaded = _within(folder, models)
    if (downloaded and folder != models and not shared(folder) and not _within(project, folder)
            and not _within(Path.home().resolve(), folder)):
        add(folder, "folder")                           # (its own folder: the files, the pack, the image encoder)
    else:                                               # (a folder other models' files are in too, or your own)
        if not shared(pack):
            add(pack, "pack")
        if downloaded:
            for f in pack_shards(pack, folder):
                if not shared(f):
                    add(f, "gguf")
        else:
            out["kept"].append(f"Your own model files in {folder} stay; only the pack Mantiq built from them goes.")
    # a GLM pack sits beside the other models' packs (models_cfg/packs), apart from its files: the folder above does
    # not hold it, so it is added on its own (it is still Mantiq's, built from these files, and goes with them)
    if not _within(pack, folder) and not shared(pack):
        add(pack, "pack")
    for v in map(_res, vision_files(cfg)):
        if v is not None and _within(v, models) and not shared(v):
            add(v, "vision")
    d = _res(drafter_of(cfg))
    if d is not None and d.is_file() and _within(d, models):
        out["drafter_users"] = [p.name for p, c in others if _res(flag(c.get("args") or [], "--dflash")) == d]
        add(d, "drafter")
    for p, what in items:
        n = _size(p)
        out["items"].append({"path": str(p), "what": what, "bytes": n})
        out["bytes"] += n
        if what == "drafter":
            out["drafter"] = n
        elif what == "vision":
            out["vision"] = True
        elif what == "pack":
            out["pack"] = True
        elif what == "gguf":
            out["gguf"] += 1
        else:                                           # (its folder: the GGUF files in it, the pack, the encoder)
            try:
                out["gguf"] += sum(1 for e in p.iterdir() if e.suffix.lower() == ".gguf" and e.is_file())
                out["pack"] = out["pack"] or pack.is_dir()
                out["vision"] = out["vision"] or any(v is not None and _within(v, p) and v.exists()
                                                     for v in map(_res, vision_files(cfg)))
            except OSError:
                pass
    out["ok"] = True
    return out


def delete(root: Path, path: Path, files: bool = False) -> dict:
    """The config at `path` off the list: it, its start scripts, the settings kept beside it (.prev,
    .shared-settings.json); with `files`, delete_plan's files first (a file that cannot be deleted keeps the config,
    and says which).  {"deleted", "freed" (bytes), "drafter_users" (now drafting with MTP)}."""
    path = Path(path)
    freed, users, errors = 0, [], []
    if files:
        plan = delete_plan(root, path)
        if not plan["ok"]:
            raise ValueError(plan["why"])
        for it in plan["items"]:
            p = Path(it["path"])
            try:
                if p.is_dir() and not p.is_symlink():
                    shutil.rmtree(p)
                else:
                    p.unlink()
                freed += it["bytes"]
            except FileNotFoundError:
                pass
            except OSError as e:
                errors.append(f"{p} ({e.strerror or e})")
                continue
            if it["what"] == "drafter":
                try:
                    p.parent.rmdir()                    # (its folder, when nothing else is in it)
                except OSError:
                    pass
                for name in plan["drafter_users"]:      # (another model drafting with it: with MTP from now on)
                    # (its config: in `root`, or in the models_cfg/ beside it)
                    other = next((q for q in config_paths(root) if q.name == name), None)
                    if other is None:
                        continue
                    cfg = read(other)
                    if not cfg:
                        continue
                    other.with_name(other.name + ".prev").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
                    st = other.stat()
                    write(other, {**cfg, "args": drop_flag(cfg.get("args") or [], "--dflash")})
                    os.utime(other, (st.st_atime, st.st_mtime))
                    users.append(name)
        if errors:
            raise OSError("could not delete " + "; ".join(errors) + " - the model stays on the list")
    for p in (path, path.with_name(f"run-{path.stem}.sh"), path.with_name(f"run-{path.stem}.bat"),
              path.with_name(path.name + ".prev"), path.with_name(path.stem + ".shared-settings.json")):
        try:
            p.unlink()
        except FileNotFoundError:
            pass
    return {"deleted": path.name, "freed": freed, "files": bool(files), "drafter_users": users}


# ------------------------------------------------------------------ files no model here runs from
# What the models folders hold that no config here names: a download whose config was deleted by hand or by an older
# version, a quant set up again into another folder.  Only what is in a folder the setup downloaded into: at its top a
# folder or a file of 100 MB or more (a download's log is not listed), and one level down in a folder another model
# runs from only a folder with a pack of its own (GLM's quants side by side in GLM-5.3-Flash/: DeepSeek's dspark/ and
# vision/ beside its GGUF folder are read through the pack, so a folder without one is never taken for unused).  Never
# a hidden one, the project or the home folder.  Mantiq may not have downloaded it: the page says what is in it, and
# deletes one at a time.
LEFTOVER_MIN = 10 ** 8
PACK_MARKS = ("sources.json", "tensors.txt", "mm3.txt", "ds4.txt", "native_experts.txt", "index.txt")


def models_dirs(root: Path) -> list:
    """The folders the setup downloaded into: each config's, and the setup's own (Mantiq-data/models beside the project)
    - not the home folder, nor one the project is in."""
    project, home = _res(root), Path.home().resolve()
    found = [_res((read(p).get("installer") or {}).get("models_dir")) for p in config_paths(root)]
    found.append(_res(Path(root).parent / "Mantiq-data" / "models"))
    out = []
    for d in found:
        if d is None or d in out or not d.is_dir() or _within(home, d) or (project and _within(project, d)):
            continue
        out.append(d)
    return out


def _has_pack(p: Path) -> bool:
    """A pack Mantiq built is in `p` (or `p` is one), two folders deep at most."""
    try:
        return any(next(p.glob(pat + m), None) is not None for pat in ("", "*/", "*/*/") for m in PACK_MARKS)
    except OSError:
        return False


def leftovers(root: Path) -> dict:
    """{"folders": the models folders, "items": [{"path", "name", "bytes", "folder" (a folder, else a file), "pack" (a
    pack Mantiq built is in it), "hub" (downloaded from the Hugging Face Hub), "modified"}], "bytes"}: what no model here
    runs from, largest first."""
    project, home = _res(root), Path.home().resolve()
    refs = [r for p in config_paths(root) for r in runs_from(read(p))]
    dirs, items = models_dirs(root), []

    def entries(d: Path) -> list:
        try:
            return [e for e in d.iterdir() if not e.name.startswith(".") and not e.is_symlink()]
        except OSError:
            return []

    def add(e: Path):
        n = _size(e)
        if n >= LEFTOVER_MIN:
            items.append({"path": str(e), "name": e.name, "bytes": n, "folder": e.is_dir(),
                          "pack": e.is_dir() and _has_pack(e), "hub": (e / ".cache" / "huggingface").is_dir(),
                          "modified": e.stat().st_mtime})

    for d in dirs:
        for e in entries(d):
            try:
                if not (e.is_dir() or e.is_file()) or (project and _within(project, e)) or _within(home, e):
                    continue
                if not any(_within(r, e) for r in refs):
                    add(e)
                elif e.is_dir() and not any(_within(e, r) for r in refs):   # (another model runs from a part of it)
                    for c in entries(e):
                        if c.is_dir() and not any(_within(r, c) for r in refs) and _has_pack(c):
                            add(c)
            except OSError:
                continue
    items.sort(key=lambda i: -i["bytes"])
    return {"folders": [str(d) for d in dirs], "items": items, "bytes": sum(i["bytes"] for i in items)}


def delete_leftover(root: Path, path) -> dict:
    """One of leftovers()'s items deleted, checked again first (a model set up since may run from it now).
    {"deleted", "freed" (bytes)}."""
    item = next((i for i in leftovers(root)["items"] if i["path"] == str(path or "")), None)
    if item is None:
        raise ValueError(f"{path} is not a file no model uses here (gone, or a model runs from it now)")
    p = Path(item["path"])
    if item["folder"]:
        shutil.rmtree(p)
    else:
        p.unlink()
    return {"deleted": str(p), "freed": item["bytes"]}

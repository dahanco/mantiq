"""General helpers for Mantiq: config/pack reading, GGUF and safetensors header readers, atomic JSON
writes, the Windows rotational-disk check, sampling/profile helpers and port management.

Extracted verbatim from the monolithic mntq.py; depends only on mantiq_core.constants (above it
in the dependency graph).  The one new helper is atomic_write_json, used for every JSON write.
"""
from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import math
import os
import platform
import re
import shlex
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

from .constants import *  # noqa: F401,F403  (constants, and the installer helpers they re-export)

__all__ = [
    'BENCH_MIN_ANSWER', 'BENCH_TOPICS', 'BUILD', 'BUILD_DIRS',
    'CAL', 'CAL4', 'CAL_STORE', 'CD',
    'CDS', 'CONTEXTS', 'CPF', 'CURL_RESUME',
    'DEFAULT_CONTEXT', 'DFLASH', 'DL_JOBS', 'DL_STUCK',
    'DRAFTS', 'DS4', 'DS4_35', 'DS4_ABL',
    'DS4_ABL_ALIAS', 'DS4_ABL_MODEL_NAME', 'DS4_BY_HAND', 'DS4_CONTEXTS',
    'DS4_DEFAULT_CONTEXT', 'DS4_DEFAULT_QUANT', 'DS4_EFFORT', 'DS4_EXE',
    'DS4_EXL3', 'DS4_GGUF_MANIFEST', 'DS4_GGUF_MIN_CC', 'DS4_GGUF_PACK_TOOLS',
    'DS4_KV_BYTES', 'DS4_MANIFEST', 'DS4_MEMORY_GB', 'DS4_MIN_CC',
    'DS4_MNTQ', 'DS4_MODEL_NAME', 'DS4_PACK_TOOLS', 'DS4_PROFILE',
    'DS4_QUANTS', 'DS4_RECOMMENDED_CONTEXT', 'DS4_SAMPLING', 'DS4_UD',
    'DS4_UD_LISTED', 'EFFORT', 'EXE', 'EXL3_GGUF',
    'FAMILIES', 'GGML_BACKENDS', 'GGUF_SAMPLING', 'GLM_ARCHS',
    'GLM_PROFILE_LAYERS', 'Generic', 'HERE', 'HF',
    'HIP_ARCHS', 'HIP_ARCHS_UNVALIDATED', 'HIP_ARCHS_WAVE64', 'KV_STREAMING',
    'MAX_GPUS', 'ME', 'MI', 'MIN_CC',
    'MM3', 'MM3_ALL_PLATFORMS', 'MM3_COMPANIONS', 'MM3_CONTEXTS',
    'MM3_DEFAULT_CONTEXT', 'MM3_DIR', 'MM3_EFFORT', 'MM3_EXE',
    'MM3_GGUF_MANIFEST', 'MM3_GGUF_MIN_CC', 'MM3_GGUF_PACK_TOOLS', 'MM3_INDEX_BYTES',
    'MM3_KV_BYTES', 'MM3_KV_FORMAT', 'MM3_KV_RING', 'MM3_MANIFEST',
    'MM3_MEMORY_GB', 'MM3_MIN_CC', 'MM3_MIN_CC_NOW', 'MM3_MODEL_NAME',
    'MM3_PACK_TOOLS', 'MM3_PARALLEL_VRAM_SHARE', 'MM3_PROFILE', 'MM3_QUANTS',
    'MM3_SAMPLING', 'MM3_TESTED_CONTEXT', 'MM3_TEST_CC_ENV', 'MM3_VISION_FILES',
    'MM3_WIN_APU_KV_SHARE', 'MODELS', 'MODELS_BY_HAND', 'MODEL_NAME',
    'MenuChoice', 'N', 'OLD_NAMES', 'PACKAGE_MODULES',
    'PACK_FILES', 'PACK_SOURCES', 'PARALLEL_FAMILIES', 'PLE_TABLE_TYPES',
    'PREFILL_BIG_RAM_GB', 'PREFILL_RISK_RAM_GB', 'PROBE_CU', 'PROFILE',
    'PROFILES', 'PY_PACKAGES', 'Path', 'Q',
    'QUANT_IN_NAME', 'QWEN', 'QWEN_ARCHS', 'QWEN_CONTEXTS',
    'QWEN_DEFAULT_CONTEXT', 'QWEN_DISTILL', 'QWEN_DISTILL_FOLDER', 'QWEN_DISTILL_MANIFEST',
    'QWEN_DISTILL_MODEL_NAME', 'QWEN_DISTILL_SHOWN', 'QWEN_EFFORT', 'QWEN_KV',
    'QWEN_KV_BYTES', 'QWEN_MANIFEST', 'QWEN_MIN_CC', 'QWEN_MODEL_NAME',
    'QWEN_MOE_MODELS', 'QWEN_PACK_TOOLS', 'QWEN_PROFILE', 'QWEN_SAMPLING',
    'QWEN_SHOWN', 'QWEN_SMALL', 'QWEN_SMALL_CONTEXTS', 'QWEN_SMALL_FOLDER',
    'QWEN_SMALL_KV_BYTES', 'QWEN_SMALL_MANIFEST', 'QWEN_SMALL_MODEL_NAME', 'QWEN_SMALL_QUANT',
    'QWEN_SMALL_SHOWN', 'QWEN_TRACE', 'REPORT_LINES', 'RESTART_EXIT',
    'ROOT', 'S', 'SAMPLING', 'SAMPLING_OK',
    'SHARD_RE', 'STAMP', 'STAT_DECODE', 'STOP_WAIT_S',
    'SWITCH_FILE', 'Sequence', 'T', 'THEROCK_INDEX',
    'THEROCK_VERSION', 'TUI_WHEELS', 'TypeVar', 'UPDATE_EXIT',
    'VALIDATED_CC', 'VBUILD', 'VERIFIED', 'VEXE',
    'VS2026_HIP_HINT', 'VSTAMP', 'WIN', '_await_port_free',
    '_number', 'add_profile', 'annotations', 'argparse',
    'ask', 'ask_text', 'atomic_write_json', 'check_parallel',
    'choose', 'choose_context', 'config_family', 'configs',
    'configs_by_name', 'context_label', 'ctypes', 'dataclass',
    'download_dir', 'ds4_seed_profile', 'end_pid', 'existing',
    'exl3_folder_family', 'exl3_folder_files', 'extract_flag_int', 'extract_flag_str',
    'fail', 'file_incomplete', 'fix_config_names', 'flag_value',
    'folder_sampling', 'free_port', 'ggml_engine_label', 'ggml_expert_profile',
    'gguf_has_mtp', 'gguf_has_tensor', 'gguf_head', 'gguf_metadata',
    'gguf_quant_name', 'gguf_sampling', 'gguf_shards', 'gguf_tensor',
    'glm_expert_profile', 'glm_files', 'glm_model_name', 'glm_pack_home',
    'glm_sampling', 'glm_shard_dir', 'hf_name', 'hf_url',
    'importlib', 'incomplete', 'is_exl3', 'is_ggml_engine',
    'json', 'keep_args', 'keep_profile', 'llama_server_exe',
    'local_first', 'local_shards', 'math', 'mem_gb',
    'migrate_glm_pack', 'migrate_glm_profile', 'missing_packages', 'mntq_version',
    'model_file_stem', 'model_files_missing', 'MTP_MARKER', 'mtp_override', 'mtp_shard',
    'mtp_sidecar', 'mtp_source', 'ok', 'old_names', 'opens_browser', 'read_mtp_marker',
    'validate_external_mtp', 'write_mtp_marker',
    'opens_dashboard', 'os', 'own_sampling', 'own_template',
    'pack_expert_count', 'pack_index_files', 'pack_source', 'pack_stale',
    'parallel_of', 'parse_env', 'pick_cmake', 'platform',
    'port_holders', 'port_is_free', 'present_menu', 'profile_dims',
    'profile_experts', 'put_template', 'quant_of', 'qwen4_ple_gguf',
    'qwen4_trunk_complete', 'qwen_expert_profile', 'qwen_moe_key', 'qwen_moe_model',
    'qwen_moe_pack_mtp', 're', 'read_json', 'recommended_context',
    'refresh_qwen_profiles', 'rename_programs', 'rotational', 'run',
    'safetensors_short', 'say', 'set_arg', 'sha256_ok',
    'shard_names', 'shard_set', 'shlex', 'shutil',
    'signal', 'socket', 'stamp_pack', 'step',
    'struct', 'subprocess', 'sys', 'tempfile',
    'time', 'tool_version', 'tp_keepable', 'venv_tool',
    'warn', 'write_expert_profile', 'zfs_arc_gb',
]

def atomic_write_json(path: Path, data: dict, indent: int = 1) -> None:
    """Write `data` as JSON to `path` atomically: a temporary file in the same directory, flushed and
    closed, then os.replace over the target - a power loss, Ctrl+C or a parallel run mid-write can no
    longer leave a half-written .mntq-verified.json / sources.json / mntq-*.json behind."""
    path = Path(path)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8",
                                      prefix=path.name + ".", suffix=".tmp")
    tmp_path = Path(tmp.name)
    try:
        with tmp as fh:
            fh.write(json.dumps(data, indent=indent))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise

# ------------------------------------------------------------------------------------------------ small helpers
def hf_url(repo: str, revision: str, folder: str, file: str) -> str:
    """A file's download URL on Hugging Face (folder "" = the repo's top)."""
    return HF.format(repo=repo, revision=revision, path=f"{folder}/{file}" if folder else file)


def write_expert_profile(dst: Path, n_layer: int, n_expert: int) -> Path | None:
    """An expert profile for a model of this geometry, written when the tree ships none.

    The prebuilt packages carry no expert profile (the shipped files are Mantiq's own ranking of a model's experts, so
    a package leaves them out), and `--spec` refuses to run without the device residency table a profile builds (it is
    staged only with a non-empty profile, src/program/generate.cpp).  With no learned ranking to start from,
    tools/make_profile.py lays every pair out for us (`--no-base`: interleaved across the layers), so the VRAM slots
    start empty and the adaptive tier learns this PC's routing as it runs.  The profile written, or None."""
    if dst.is_file():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    r = run([sys.executable, str(ROOT / "tools" / "make_profile.py"), "--no-base",
             "--n-layer", str(n_layer), "--n-expert", str(n_expert), "--out", str(dst)], check=False)
    return dst if r.returncode == 0 and dst.is_file() else None


def profile_dims(path: Path) -> tuple[int, int] | None:
    """The (layers, experts) a profile's header declares (expert_cache.hpp's shape), or None when it is not one."""
    try:
        head = path.read_bytes()[:16]
        if len(head) == 16 and head[:4] == b"STRP":
            _, n_layer, n_expert = struct.unpack_from("<3I", head, 4)
            return n_layer, n_expert
    except OSError:
        pass
    return None


def qwen_expert_profile(pack: Path) -> Path | None:
    """The `--expert-profile` this qwen35moe pack's `--spec` needs, kept inside the pack, or None.

    A model's ranking of its experts is its own: the same 40x256 geometry serves many qwen35moe files, but each routes
    a different few of its 256 experts, so a file built for one of them leaves another reading most of its routes from
    RAM (measured on Hermes3.6: 5.3 tok/s on the family's ranking against 8.8 on its own).  The profile therefore
    lives beside the weights (<pack>/expert-profile.bin, as DeepSeek's does) and is built for exactly this pack's
    geometry - read from native_experts.txt (one line a layer, `n_expert N` its header), which read_expert_profile
    also checks the header against (generate.cpp refuses a profile that is not the model's own).

    In order of preference: the pack's own profile, when its header is this geometry (built by an earlier call, or
    learned while the model was served - `--expert-profile-save` writes it back here); then one built from the pack's
    own routing record (<pack>/routing-trace.bin, `tools/glm_expert_coverage.py --capture`), which is what ranks the
    experts the model actually routes; then the family's shipped ranking copied in as a warm start, so a model with no
    record yet still starts better than interleaved.  None when the pack does not say (a --gguf config has no pack):
    the engine then reports the missing residency table itself."""
    f = pack / "native_experts.txt"
    if not f.is_file():
        return None
    text = f.read_text(encoding="utf-8")
    m = re.search(r"n_expert (\d+)", text)
    layers = sum(1 for line in text.splitlines() if line[:1].isdigit())
    if not m or layers < 1:
        return None
    dims = (layers, int(m.group(1)))
    dst = pack / "expert-profile.bin"
    if profile_dims(dst) == dims:
        return dst                                    # this model's own, already built or learned here
    trace = pack / QWEN_TRACE
    if trace.is_file():
        seed = QWEN_PROFILE if profile_dims(QWEN_PROFILE) == dims else None
        args = [sys.executable, str(ROOT / "tools" / "make_profile.py"), "--out", str(dst),
                "--n-layer", str(layers), "--n-expert", str(dims[1])]
        # the record's own pairs first (most routed first), the family's ranking after it, then the rest
        args += (["--reorder", "--base", str(seed)] if seed else ["--no-base"]) + [str(trace)]
        if run(args, check=False).returncode == 0 and profile_dims(dst) == dims:
            return dst
    if profile_dims(QWEN_PROFILE) == dims:
        shutil.copyfile(QWEN_PROFILE, dst)            # no record yet: the family's ranking, but kept per model
        return dst
    return write_expert_profile(dst, layers, dims[1])


def refresh_qwen_profiles(only: Path | None = None) -> bool:
    """Rebuild the VRAM expert profile of EVERY configured qwen35moe model from its own routing.

    This is the general form of the one-off profile fix: no hand-picked model, no shipped ranking.  For each
    config with a 40x256 qwen35moe pack the engine is started once on a fixed synthetic token sequence with
    --dump-routing (prompts are not needed to learn which experts a model routes), the trace is replayed by
    tools/make_profile.py --reorder, and both files are written back into the pack.  Failures are reported and
    skipped: a model that cannot start must keep the profile it had.
    """
    ids = ",".join(str(100 + (i % 200)) for i in range(1024))
    touched = failed = 0
    seen: set[Path] = set()
    for cfg_path in configs():
        if only is not None and cfg_path.resolve() != only.resolve():
            continue
        cfg = read_json(cfg_path)
        args = list(cfg.get("args") or [])
        if "--native" not in args or "--expert-profile" not in args:
            continue
        profile = Path(args[args.index("--expert-profile") + 1])
        if profile in seen:
            continue
        seen.add(profile)
        pack = profile.parent
        native = pack / "native_experts.txt"
        if not native.is_file():
            continue
        text = native.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"n_expert (\d+)", text)
        layers = sum(1 for line in text.splitlines() if line[:1].isdigit())
        if not m or layers < 1:
            continue
        dims = (layers, int(m.group(1)))
        trace = pack / QWEN_TRACE
        used = trace if trace.is_file() and trace.stat().st_size >= 1000 else pack / "routing-trace.refresh.bin"
        if used == trace:
            say(f"  {cfg_path.name}: rebuilding from this model's own routing trace ({dims[0]}x{dims[1]}) ...")
        else:
            say(f"  {cfg_path.name}: capturing this model's routing ({dims[0]} layers x {dims[1]} experts) ...")
            temp_save = pack / "expert-profile.save-refresh.bin"
            cargs = list(args)
            # Never let a capture overwrite the real profile with a one-off learned table.
            if "--expert-profile-save" in cargs:
                i = cargs.index("--expert-profile-save")
                if i + 1 < len(cargs):
                    cargs[i + 1] = str(temp_save)
                else:
                    cargs.append(str(temp_save))
            else:
                cargs += ["--expert-profile-save", str(temp_save)]
            cargs += ["--dump-routing", str(used), "--tokens", ids,
                      "--max-new", "256", "--prefill", "256", "--stats"]
            env = dict(os.environ)
            env.update(cfg.get("env") or {})
            env.pop("MNTQ_EXPERT_PROFILE_SAVE", None)
            try:
                p = subprocess.run([cfg.get("exe") or str(EXE), *cargs],
                                   cwd=cfg.get("cwd") or str(ROOT), env=env,
                                   capture_output=True,
                                   text=True, timeout=1800)
            except (OSError, ValueError, TypeError, subprocess.SubprocessError) as e:                   # no engine, no GPU: leave this model's profile alone
                warn(f"{cfg_path.name}: the capture could not run ({e}); profile left unchanged")
                failed += 1
                continue
            if p.returncode != 0 or not used.is_file() or used.stat().st_size < 1000:
                warn(f"{cfg_path.name}: the capture failed (exit {p.returncode}); profile left unchanged")
                warn((p.stderr or p.stdout or "")[-300:].strip())
                failed += 1
                continue
        new_profile = pack / "expert-profile.refresh.bin"
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "make_profile.py"), str(used),
                            "--base", str(profile), "--reorder", "--n-layer", str(dims[0]),
                            "--n-expert", str(dims[1]), "--out", str(new_profile)],
                           capture_output=True, text=True)
        if r.returncode != 0 or profile_dims(new_profile) != dims:
            warn(f"{cfg_path.name}: the profile rebuild failed; profile left unchanged")
            failed += 1
            continue
        if used != trace:
            shutil.copyfile(used, trace)
        shutil.copyfile(new_profile, profile)
        ok(f"{cfg_path.name}: rebuilt {profile.name} from {trace.name}")
        touched += 1
    ok(f"refreshed {touched} expert profile(s); {failed} failed")
    return touched > 0 or failed == 0


def glm_expert_profile(pack: Path) -> Path:
    """The `--expert-profile` a GLM model reads at load and --expert-profile-save rewrites after each request, kept
    inside the model's own folder (<pack>/expert-profile.bin, as a qwen35moe pack's and DeepSeek's are) so a model's
    ranking is its own and a start reads back what the last request learned.

    A pack with no profile of its own starts from the shipped family ranking (PROFILE, models_cfg/expert-profile-glm.bin)
    copied in, when that ranking is of this pack's geometry.  A pack it does not fit (a pruned model - the engine refuses
    a profile of another size, "a profile for a different artifact") starts from an empty interleaved file written for
    its own geometry (write_expert_profile), which the adaptive tier then learns this PC's routing into.  Metal / the CPU
    engine pass the same pack (their tokenizer and this profile live in it), so the same seeding applies."""
    have = pack_expert_count(pack)
    dst = pack / "expert-profile.bin"
    if have is None:                                   # (no native_experts.txt: the pack does not state its geometry)
        return PROFILE if PROFILE.is_file() else dst
    if dst.is_file():
        return dst                                     # this model's own, seeded before or learned while it served
    if PROFILE.is_file() and profile_experts(PROFILE) == have:
        try:
            shutil.copyfile(PROFILE, dst)              # no profile yet: the family's ranking, but kept per model
            return dst
        except OSError:
            pass
    return write_expert_profile(dst, GLM_PROFILE_LAYERS, have) or dst


def ggml_expert_profile(gguf: Path, dst: Path) -> Path | None:
    """The `--expert-profile` a ggml engine (Metal / the CPU engine / the Vulkan engine) reads, kept at `dst` (the
    model's own folder).

    These engines read the GGUF file itself, so the seed of first resort is the pack's own profile
    (glm_expert_profile / qwen_expert_profile over the pack both engines now share) and this is the fallback for
    when that pack states no geometry.  With no seed and every expert resident (the pool then routes through fixed
    slots and counts no usage, ExpertPool::count is called nowhere), the engine's --expert-profile-save rewrites an
    empty order after every request and the file stays 24 bytes - the header alone, which is what a real CPU
    package's own expert-profile.bin was.  This writes the interleaved profile of the model's own geometry
    (write_expert_profile, tools/make_profile.py --no-base), the "no learned ranking yet" start the packs begin
    from, which the engine reads at load and writes back.  The profile at `dst`, or None when the file does not
    state its geometry (its block_count and expert_count)."""
    if not Path(gguf).is_file():
        return None
    if dst.is_file():
        if dst.stat().st_size > 24:                    # (24 bytes: the header alone, an empty order)
            return dst
        try:
            dst.unlink()                               # ... which a profile that ranks the pairs replaces
        except OSError:
            pass
    meta = gguf_metadata(gguf)
    arch = str(meta.get("general.architecture") or "")
    layers, experts = int(meta.get(f"{arch}.block_count") or 0), int(meta.get(f"{arch}.expert_count") or 0)
    if layers < 1 or experts < 1:
        return None
    return write_expert_profile(dst, layers, experts)


def read_json(path: Path) -> dict:
    try:
        return N.env_in(json.loads(path.read_text(encoding="utf-8-sig")))   # (a config's settings: see mntq_names)
    except (OSError, ValueError):
        return {}


def configs() -> list:
    """The installed models' configs, the most recently used first - not the dashboard's settings the server keeps
    beside each (<config>.shared-settings.json), which a restart took for a config of the CUDA backend."""
    found = (p for base in (ROOT, ROOT / "models_cfg") for p in base.glob("mntq-*.json"))
    return sorted((p for p in found if not p.name.endswith(".shared-settings.json")),
                  key=lambda p: p.stat().st_mtime, reverse=True)


def configs_by_name(paths: list) -> list:
    """The same configs ordered by name, for the start's model list: it reads as a list, not by when each model was
    last run.  The digits in a name compare as numbers, so "Qwen3.10" comes after "Qwen3.6" (and not before it)."""
    return sorted(paths, key=lambda p: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)])


def model_files_missing(cfg_path: Path) -> str:
    """The model's own files this installed config starts from that are not on disk any more ("" when all are there):
    its pack - or its GGUF file, for the ggml engines - and its tokenizer.  The Models page deletes a model with its
    files, and its config and run script outlive them: such a config is left out of the start (server_command's own
    check is what stops, and it must not be reached with a model that is not there any more)."""
    cfg = read_json(cfg_path)
    metal = is_ggml_engine(cfg.get("backend"))
    args = cfg.get("args") or []
    flag = "--gguf" if metal else ("--glm-pack" if config_family(cfg) == "glm" else "--pack")  # (the same flags as the start's)
    pack = Path(args[args.index(flag) + 1]) if flag in args[:-1] else None
    if pack is None or not pack.exists():
        return f"its {'GGUF file' if metal else 'pack'} is missing ({pack})"
    if not (Path(str(cfg.get("tokenizer") or "")) / "vocab.json").exists():
        return f"its tokenizer is missing ({cfg.get('tokenizer')})"
    return ""


def missing_packages(packages=PY_PACKAGES) -> list:
    """The packages of `packages` this Python cannot import (empty when it can import them all): PACKAGE_MODULES says
    what each one imports as, and the ones it does not name (the build tools) are not asked for at all."""
    missing = []
    for p in packages:
        mod = PACKAGE_MODULES.get(p)
        if mod is None:
            continue
        try:
            if importlib.util.find_spec(mod) is None:
                missing.append(p)
        except (ImportError, ValueError):              # (a half-installed package: take it for missing)
            missing.append(p)
    return missing


def zfs_arc_gb(path: str = "/proc/spl/kstat/zfs/arcstats") -> float:
    """What ZFS's ARC holds above its floor (c_min), in GiB: it gives that back under pressure, as the page cache does,
    but MemAvailable leaves it out (#89); 0 without ZFS."""
    vals = {}
    try:
        with open(path) as f:
            for line in f:
                p = line.split()
                if len(p) == 3 and p[0] in ("size", "c_min") and p[2].isdigit():
                    vals[p[0]] = int(p[2])
    except OSError:
        return 0.0
    if "size" not in vals or "c_min" not in vals:
        return 0.0
    return max(0, vals["size"] - vals["c_min"]) / 2**30


def mem_gb() -> tuple:
    """(total, available) RAM in GiB - the engine sizes its RAM tier from MemAvailable and ZFS's reclaimable ARC (on
    Windows ullAvailPhys)."""
    if WIN:
        m = S._memory_status()
        return m.ullTotalPhys / 2**30, m.ullAvailPhys / 2**30
    if sys.platform == "darwin":             # free + inactive + speculative pages: what a new program can take
        vm, total = S.out(["vm_stat"]), S.out(["sysctl", "-n", "hw.memsize"]).strip()
        page = re.search(r"page size of (\d+) bytes", vm)
        pages = sum(int(n) for n in re.findall(r"^Pages (?:free|inactive|speculative):\s+(\d+)", vm, re.M))
        return int(total or 0) / 2**30, pages * int(page.group(1) if page else 0) / 2**30
    info = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                info[k] = int(v.split()[0]) * 1024 / 2**30
    except (OSError, ValueError):
        pass
    avail = info.get("MemAvailable", 0.0)
    return info.get("MemTotal", 0.0), avail + zfs_arc_gb() if avail > 0 else avail


def existing(path: Path) -> Path:
    """`path`, or its nearest folder that exists (where it would be created)."""
    while not path.exists() and path.parent != path:
        path = path.parent
    return path


def rotational(path: Path) -> bool:
    """True when `path` is on a spinning disk (best effort: findmnt + lsblk; on Windows the drive's MediaType)."""
    if WIN:
        drive = existing(path).drive[:1]
        if not drive.isalpha():                 # a UNC path (\\server\share) has no local drive letter
            return False
        # No subprocess (the old PowerShell Get-Partition/Get-PhysicalDisk was slow and interpolated the
        # drive letter into a command string): ask the disk itself through Win32 DeviceIoControl with
        # IOCTL_STORAGE_QUERY_PROPERTY / StorageDeviceSeekPenaltyProperty (7) and read IncursSeekPenalty.
        try:
            kernel32 = ctypes.windll.kernel32
            kernel32.CreateFileW.restype = ctypes.c_void_p
            kernel32.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong,
                                             ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p]
            kernel32.DeviceIoControl.restype = ctypes.c_bool
            kernel32.DeviceIoControl.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p,
                                                 ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong,
                                                 ctypes.POINTER(ctypes.c_ulong), ctypes.c_void_p]
            handle = kernel32.CreateFileW(f"\\\\.\\{drive}:", 0, 0x3, None, 3, 0, None)
            if not handle or handle == ctypes.c_void_p(-1).value:
                return False
            try:
                # STORAGE_PROPERTY_QUERY (PropertyId 7 = StorageDeviceSeekPenaltyProperty, QueryType 0 =
                # PropertyStandardQuery): 12 bytes - the two DWORDs plus AdditionalParameters[1] and its
                # padding; an 8-byte input buffer is refused (ERROR_BAD_LENGTH).
                query = ctypes.create_string_buffer(12)
                ctypes.cast(query, ctypes.POINTER(ctypes.c_ulong))[0] = 7
                # DEVICE_SEEK_PENALTY_DESCRIPTOR: DWORD Version, DWORD Size, BOOLEAN IncursSeekPenalty
                buf = ctypes.create_string_buffer(32)
                returned = ctypes.c_ulong(0)
                ok = kernel32.DeviceIoControl(handle, 0x2D1400, ctypes.byref(query), ctypes.sizeof(query),
                                              ctypes.byref(buf), ctypes.sizeof(buf),
                                              ctypes.byref(returned), None)
                return bool(ok) and returned.value >= 9 and buf.raw[8] != 0
            finally:
                kernel32.CloseHandle(handle)
        except (OSError, ctypes.ArgumentError, AttributeError, ValueError):
            return False
    src = S.out(["findmnt", "-no", "SOURCE", "--target", str(existing(path))]).strip().split("[")[0]
    rota = S.out(["lsblk", "-ndo", "ROTA", src]).split() if src.startswith("/dev/") else []
    return bool(rota) and rota[0] == "1"


def tool_version(exe: str) -> tuple:
    m = re.search(r"(\d+)\.(\d+)", S.out([exe, "--version"]))
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def venv_tool(name: str):
    """A pip-installed tool (cmake, ninja) as the interpreter sees it: beside python.exe in a real .venv, or in
    the interpreter's Scripts\\ (Windows) / bin (POSIX) - where pip puts console scripts when python.exe is a
    plain install rather than a venv, as in the portable build."""
    base = Path(sys.executable).parent
    exe = name + (".exe" if WIN else "")
    for cand in (base / exe, base / "Scripts" / exe, base / "bin" / name):
        if cand.exists():
            return str(cand)
    return None


def pick_cmake():
    """CMake 3.24 or newer: the one pip put into .venv first, then the system's."""
    for c in (venv_tool("cmake"), shutil.which("cmake")):
        if c and tool_version(c) >= (3, 24):
            return c
    return None


T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class MenuChoice(Generic[T]):
    """One menu entry: its presentation row bound to the typed payload the menu returns.

    The row is the (title, badge, description) triple choose() shows; `value` is what the caller gets
    back for that row, so a row and its payload can never drift apart by index."""
    value: T
    title: str
    badge: str | None = None
    description: str | None = None

    def row(self) -> tuple[str, str | None, str | None]:
        """The (label, note, about) triple choose() presents."""
        return (self.title, self.badge, self.description)


def present_menu(title: str, subtitle: Sequence[str], choices: Sequence[MenuChoice[T]],
                 default_value: T, auto_yes: bool) -> T:
    """Ask with choose() over `choices` and return the chosen payload: the default is the choice whose
    value equals `default_value` (the first choice when none does).  No caller arithmetic on indices."""
    if not choices:
        raise ValueError("present_menu needs at least one choice")
    default_index = next((i for i, c in enumerate(choices) if c.value == default_value), 0)
    pick = choose(title, list(subtitle), [c.row() for c in choices], default_index, auto_yes)
    return choices[pick].value


def choose(question: str, intro: list, options: list, default: int, yes: bool, outro: list = ()) -> int:
    """The answer's index among `options`, each (label, note or None, about or None): a menu on the setup's screen
    (tools/setup_tui.py; `about` shows under the highlighted one), else the numbered list and the number typed."""
    if S.UI is not None and not yes:
        pick = S.UI.choose(question, intro, options, default, outro)
        if pick is not None:
            return pick
    say()
    for line in intro:
        say("  " + line)
    for i, (label, note, _) in enumerate(options, 1):
        say(f"  {i}) {label}" + (f"   ({note})" if note else ""))
    for line in outro:
        say("     " + line)
    return int(ask(question, [str(i) for i in range(1, len(options) + 1)], str(default + 1), yes)) - 1


def ask_text(question: str, default: str = "", yes: bool = False) -> str:
    """A free-form answer (a path).  The setup's screen has options only, so this is typed in the terminal (where the
    start's model list runs); an empty answer takes the default."""
    if yes:
        return default
    try:
        return input(f"{question} [{default}]: ").strip() or default
    except EOFError:
        return default


def rename_programs() -> None:
    ext = ".exe" if WIN else ""
    pairs = [(ROOT / d / (old + ext), ROOT / d / (new + ext)) for d in ("build", "build-hip")
             for old, new in (("strata", "mntq"), ("strata-ds4", "mntq-ds4"))]
    pairs.append((VBUILD / "bin" / ("strata-vision" + ext), VBUILD / "bin" / ("mntq-vision" + ext)))
    for old, new in pairs:
        if old.exists() and not new.exists():
            try:
                os.replace(old, new)
            except OSError as e:   # (in use: a server still running; the next start renames it)
                warn(f"could not rename {old} to {new.name} ({e})")
    for d in ("build", "build-hip"):
        stamp = ROOT / d / "MNTQ-BUILD.json"
        meta = read_json(stamp)
        targets = meta.get("targets") or (["strata"] if meta else [])
        if any(t in OLD_NAMES for t in targets):
            meta["targets"] = sorted({OLD_NAMES.get(t, t) for t in targets})
            atomic_write_json(stamp, meta)


def fix_config_names(cfg: dict) -> bool:
    """A config written before v1.1.16 names the programs by their old names: True when it was changed.  A path moves to
    the new name only when the program is there under it (rename_programs renames Mantiq's own builds; a program
    elsewhere keeps its path)."""
    def renamed(p: str) -> str:
        q = Path(p)
        stem, ext = (q.name[:-4], ".exe") if q.name.endswith(".exe") else (q.name, "")
        if stem not in OLD_NAMES:
            return p
        new = q.with_name(OLD_NAMES[stem] + ext)
        return str(new) if (new if new.is_absolute() else ROOT / new).exists() else p
    done = False
    if cfg.get("exe") and renamed(cfg["exe"]) != cfg["exe"]:
        cfg["exe"], done = renamed(cfg["exe"]), True
    v = cfg.get("vision")
    if isinstance(v, dict) and v.get("exe") and renamed(v["exe"]) != v["exe"]:
        v["exe"], done = renamed(v["exe"]), True
    return done


def is_ggml_engine(backend) -> bool:
    """True for the ggml engine's own builds - Metal on Apple Silicon, the CPU one (mntq-cpu), or the Vulkan one
    (mntq-vulkan, for a GPU with no CUDA and no HIP).  They read the GGUF files themselves (no pack), run GLM's GGUF
    quants, read text only, and have no CPU lane for the CUDA tuning."""
    return backend in GGML_BACKENDS


def ggml_engine_label(backend) -> str:
    """How the messages name this ggml engine's build."""
    return {"cpu": "the CPU engine", "vulkan": "the Vulkan engine"}.get(backend, "Metal")


# ------------------------------------------------------------------------------------------------ 2. choices
def context_label(n: int) -> str:
    """A context size as the menus show it: 32768 -> "32K", 1048576 -> "1M"."""
    return f"{n // 1048576}M" if n % 1048576 == 0 else f"{n // 1024}K"


def choose_context(a, prev_ctx, contexts=CONTEXTS, recommended=DEFAULT_CONTEXT) -> int:
    if a.context:
        return a.context
    default = prev_ctx if prev_ctx in contexts else recommended
    pick = choose("Context?", ["Context length = how much text the model sees at once (the chat, files, tool output). "
                               "A longer one takes", "VRAM from the expert cache, so answers get a little slower:"],
                  [(f"{context_label(c)} tokens", "recommended" if c == recommended else None, None) for c in contexts],
                  contexts.index(default), a.yes)
    return contexts[pick]


def recommended_context(choice, pc) -> int:
    """The context the setup recommends for the model chosen: its own (GLM Mantiq-XS: 128K) on a PC with the RAM and the
    card it names (64 GB + 24 GB), else the usual one."""
    m = MODELS.get(choice[1], {}) if choice and choice[0] == "download" else {}
    if not m.get("context") or is_ggml_engine(pc.get("backend")):
        return DEFAULT_CONTEXT
    try:
        vram = max((g.get("vram_gb") or 0 for g in pc.get("gpus") or []), default=0)
        fits = mem_gb()[0] >= m.get("min_ram_gb", 0) * 0.95 and vram >= m.get("min_vram_gb", 0) * 0.95
    except (OSError, ValueError, KeyError, TypeError, AttributeError):  # noqa: BLE001 - no reading of the PC: the usual context
        fits = False
    return m["context"] if fits and m["context"] in CONTEXTS else DEFAULT_CONTEXT


def shard_names(m: dict, pattern: str | None = None) -> list:
    """A download's files under their names on Hugging Face: a GGUF's shards, or an EXL3 model's every file."""
    if "files" in m and pattern is None:
        return list(m["files"])
    return [(pattern or m["file"]).format(i=i, n=m["shards"]) for i in range(1, m["shards"] + 1)]


def is_exl3(quant: str) -> bool:
    return MODELS.get(quant, {}).get("format") == "exl3"


def old_names(m: dict) -> list:
    """The names a model's files had on Hugging Face before ("was", newest first), each as its list of shards."""
    return [shard_names(m, p) for p in m.get("was") or []]


def local_shards(m: dict, d: Path) -> list:
    """The model's files in d: under an earlier name when any of its files is there (a download started or finished
    under it - its run config points at them), else under the name on Hugging Face."""
    for names in old_names(m):
        if any((d / n).exists() for n in names):
            return [d / n for n in names]
    return [d / n for n in shard_names(m)]


def hf_name(m: dict, local: Path) -> str:
    """A local file's name on Hugging Face (a file under an earlier name downloads from, and checks against, it)."""
    for names in old_names(m):
        if local.name in names:
            return shard_names(m)[names.index(local.name)]
    return local.name


def download_dir(models: Path, quant: str) -> Path:
    """A download's folder: <models folder>/<quant> (--models-dir).  Files already there are used where they are:
    in that folder, in <models folder>/glm-5.3-flash-<quant> (an earlier version's downloads), or straight in the
    models folder - under their names on Hugging Face or an earlier one."""
    m = MODELS[quant]
    d = models / quant
    for c in (d, models / f"glm-5.3-flash-{quant}".lower(), models):
        for names in [shard_names(m)] + old_names(m):
            if all((c / n).exists() for n in names):
                return c
    return d


def config_family(cfg: dict) -> str:
    """"minimax" for a MiniMax-M3.1-Flash config (mntq-mm3), "deepseek" for a DeepSeek-V4.1-Flash config (mntq-ds4's
    --pack), else "glm" (mntq_quants.family_of: the server reads configs by it too)."""
    return Q.family_of(cfg)


def check_parallel(a, family: str) -> None:
    if getattr(a, "parallel", None) is not None and family not in PARALLEL_FAMILIES:
        model = DS4 if family == "deepseek" else MM3 if family == "minimax" else QWEN_SHOWN
        fail(f"--parallel is supported by GLM-5.3-Flash, DeepSeek-V4.1-Flash, MiniMax-M3.1-Flash and Qwen 35B-A3B; "
             f"{model} serves one request at a time",
             "remove --parallel; saved conversations do not enable simultaneous decoding")


# ------------------------------------------------------------------------------------------------ 5. the model
def shard_set(first: Path) -> list:
    """All files of a split GGUF from its first one (<name>-00001-of-0000N.gguf), or just the file."""
    m = SHARD_RE.search(first.name)
    if not m:
        return [first]
    n, stem = int(m.group(2)), first.name[:m.start()]
    return [first.with_name(f"{stem}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1)]


def gguf_head(path: Path) -> tuple:
    """(general.architecture, tensor count) from the start of a GGUF header: only the key/values before the
    architecture are read (gguf-py writes it first), so a folder of big files is scanned quickly.  ("", 0) when it
    is not a GGUF file or the key does not come early."""
    import struct

    from gguf_reader import GGUF_MAGIC, GGUF_META
    try:
        with open(path, "rb") as f:
            def blob():
                (n,) = struct.unpack("<Q", f.read(8))
                if n > 1 << 20:
                    raise ValueError("not a GGUF string")
                return f.read(n)
            magic, _, n_tensors, n_kv = struct.unpack("<IIQQ", f.read(24))
            if magic != GGUF_MAGIC:
                return "", 0
            for _ in range(min(n_kv, 32)):
                key = blob()
                kind, size = GGUF_META[struct.unpack("<I", f.read(4))[0]]
                if kind == "string":
                    val = blob()
                    if key == b"general.architecture":
                        return val.decode("utf-8", "replace"), n_tensors
                elif kind == "array":
                    _, esize = GGUF_META[struct.unpack("<I", f.read(4))[0]]
                    (count,) = struct.unpack("<Q", f.read(8))
                    if esize is None:                  # an array of strings (the vocabulary) - the key was not early
                        break
                    f.seek(esize * count, 1)
                else:
                    f.seek(size, 1)
    except (OSError, ValueError, KeyError, struct.error):
        pass
    return "", 0


def glm_files(d: Path) -> list:
    """The GLM-5.3-Flash models in the folder `d`, as their first files (-00001-of- for a split one).  A single file
    without tensors (a vocabulary, like the vision folder's) is no model; unsloth's split models keep only metadata
    in their first file."""
    try:
        files = sorted(d.glob("*.gguf"))
    except OSError:
        return []
    found = []
    for f in files:
        m = SHARD_RE.search(f.name)
        if m and int(m.group(1)) != 1:
            continue
        arch, n = gguf_head(f)
        if arch in GLM_ARCHS and (n > 0 or m):
            found.append(f)
    return found


def local_first(p: Path) -> tuple:
    """(the model's first .gguf file, None) from one of its files or the folder that holds it, or (None, why not)."""
    p = p.expanduser().resolve()
    if p.is_file():
        first = shard_set(p)[0]
        arch = gguf_head(first)[0] if first.exists() else ""
        if first.exists() and arch not in GLM_ARCHS:
            return None, f"{first.name} is " + (f"a {arch!r} model, not GLM-5.3-Flash ({GLM_ARCHS[0]})" if arch else
                                                "not a GGUF file")
        return first, None
    found = glm_files(p) if p.is_dir() else []
    if not found:
        return None, (f"no GLM-5.3-Flash GGUF file in {p}" if p.is_dir() else f"{p} does not exist")
    if len(found) > 1:
        return None, f"{p} holds {len(found)} GLM-5.3-Flash models: name the file (" + \
                     ", ".join(f.name for f in found) + ")"
    return found[0], None


def incomplete(path: Path):
    """Why this GGUF file is not whole, or None when it is: as long as its own tensor directory says (the same test
    as Strata's check_shards, without stopping).  Reads the header only."""
    if not path.exists():
        return "missing"
    from gguf_reader import GGUFFile
    try:
        g = GGUFFile(path)
    except (OSError, ValueError, KeyError, EOFError, struct.error) as e:                             # noqa: BLE001 - a partial header raises anything
        return f"not a whole GGUF file ({e})"
    # a shard of metadata alone (unsloth's first: the tokenizer, no tensors) is whole at its header's end - its writer
    # leaves out the alignment padding no data follows (#83), and the engine reads it so
    need = (g.data_start + max(t.offset + (t.expected_bytes() or 0) for t in g.tensors) if g.tensors
            else g.header_end)
    have = path.stat().st_size
    return None if have >= need else f"short: {have:,} of {need:,} bytes"


def file_incomplete(m: dict, path: Path):
    """Why a download's file is not whole, or None when it is: a GGUF by its own tensor directory (incomplete), an
    EXL3 model's file by its published size."""
    if "files" not in m:
        return incomplete(path)
    if not path.exists():
        return "missing"
    have, want = path.stat().st_size, m["files"][hf_name(m, path)]
    return None if have == want else f"{have:,} of {want:,} bytes"


def quant_of(first: Path) -> str:
    for q, mm in MODELS.items():                       # a Mantiq download, under its name on Hugging Face or its old one
        if "files" in mm:                              # (an EXL3 download is no .gguf file)
            continue
        if first.name in [names[0] for names in [shard_names(mm)] + old_names(mm)]:
            return q
    m = re.match(r"GLM-5\.3-Flash-(.+?)(-\d{5}-of-\d{5})?\.gguf$", first.name, re.I)
    return m.group(1) if m else first.parent.name


def sha256_ok(path: Path, want) -> bool:
    """`want`: the published sha256, or a list of them - a file published again with only its header changed (v1.0.28:
    the architecture spelled as llama.cpp spells it) keeps the earlier download valid."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(64 << 20), b""):
            h.update(b)
    return h.hexdigest() in [w.lower() for w in ([want] if isinstance(want, str) else want)]


# ------------------------------------------------------------------------------------------------ 6. the pack
def pack_source(pack: Path):
    """The first .gguf file a pack indexes (native_experts.txt's header names it), or None (no pack there)."""
    try:
        with open(pack / "native_experts.txt", encoding="utf-8") as f:
            m = re.search(r"absolute offsets in ([^,)]+)", f.readline())
    except OSError:
        return None
    return m.group(1) if m else None


def glm_shard_dir(cfg: dict, pack) -> Path:
    """The folder a GLM pack's GGUF files are in: the one its config names (MNTQ_GLM_SHARD_DIR - a GLM pack sits beside
    the other models' packs, under models_cfg/packs, not with the model files), else beside the pack (the layout an
    earlier version wrote).  The same choice the engine makes (src/core/glm_model.cu, pack_shard_dir)."""
    named = N.lookup(cfg.get("env") or {}, "MNTQ_GLM_SHARD_DIR")
    return Path(named) if named else Path(pack).parent


def glm_pack_home(cfg: dict, cfg_path: Path) -> Path:
    """Where a GLM pack belongs now: beside the other models' packs, models_cfg/packs/<the model's name>, named after
    the GGUF file the config names (glm_model_name - as a Qwen pack and a model of the user's own are); a config with no
    GGUF of its own (an EXL3 folder) keeps its quant's short name."""
    inst = cfg.get("installer") or {}
    return ROOT / "models_cfg" / "packs" / (
        glm_model_name(inst.get("gguf"))
        or str(inst.get("quant") or cfg_path.stem.removeprefix("mntq-")).lower())


def migrate_glm_pack(cfg: dict, cfg_path: Path) -> bool:
    """A GLM config's pack is moved to where it belongs now: beside the other models' packs, models_cfg/packs/<the
    model's name> - from beside the GGUF files (the layout before, where the engine found the shards at <pack>/..), or
    from the short quant id an earlier setup named it by.  The config's --glm-pack, its tokenizer and MNTQ_GLM_SHARD_DIR
    (the folder the GGUF files stay in) are pointed at it, once - so an installed config becomes like a Qwen one's
    without setting up again.  True when `cfg` changed."""
    if config_family(cfg) != "glm":
        return False
    args = cfg.get("args") or []
    if "--glm-pack" not in args[:-1]:
        return False                                   # (no pack: the ggml engines)
    old = Path(flag_value(args, "--glm-pack"))
    named = N.lookup(cfg.get("env") or {}, "MNTQ_GLM_SHARD_DIR")
    new = glm_pack_home(cfg, cfg_path)
    if old.resolve() == new.resolve() or new.exists():
        return False                                   # (already where it belongs, or something else has that name)
    if not old.is_dir() or pack_source(old) is None:
        return False                                   # (no pack there to move: the setup builds one in place)
    shards = Path(named) if named else old.parent
    new.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.move(str(old), str(new))
    except OSError as e:
        warn(f"{cfg_path.name}: the pack could not be moved to {new} ({e}); it stays in {old}")
        return False
    args[args.index("--glm-pack") + 1] = str(new)
    if Path(cfg.get("tokenizer") or "").parent == old:      # (the pack holds the tokenizer: it moved with it)
        cfg["tokenizer"] = str(new / "tokenizer")
    cfg["env"] = {**(cfg.get("env") or {}), "MNTQ_GLM_SHARD_DIR": str(shards)}
    ok(f"{cfg_path.name}: the pack moved to {new}; the GGUF files stay in {shards}")
    return True


def migrate_glm_profile(cfg: dict, cfg_path: Path) -> bool:
    """A GLM config's expert profile is kept inside its pack now (<pack>/expert-profile.bin, as a qwen35moe pack's and
    DeepSeek's are), not beside the configs (models_cfg/expert-profile-glm.bin, where an earlier setup wrote it and a
    start kept rewriting it).  A config that still names a file of its own outside the pack has that file moved in, and
    both --expert-profile and --expert-profile-save are pointed at the pack's file - so an installed config becomes like
    a Qwen one's without setting up again.  True when `cfg` changed."""
    if config_family(cfg) != "glm":
        return False
    args = cfg.get("args") or []
    pack = flag_value(args, "--glm-pack")              # (the ggml engines: no pack, the shipped file stays)
    if pack is None:
        return False
    pack = Path(pack)
    dst = pack / "expert-profile.bin"
    old = flag_value(args, "--expert-profile")
    if old and Path(old).resolve() != dst.resolve() and Path(old).is_file() and not dst.exists():
        try:
            shutil.move(str(old), str(dst))
            ok(f"{cfg_path.name}: the expert profile moved into the pack ({dst})")
        except OSError as e:
            warn(f"{cfg_path.name}: the expert profile could not be moved to {dst} ({e}); it stays in {old}")
            return False
    prof = glm_expert_profile(pack)
    if not prof.is_file():
        return False
    changed = False
    for flag in ("--expert-profile", "--expert-profile-save"):
        if flag in args[:-1]:
            if args[args.index(flag) + 1] != str(prof):
                args[args.index(flag) + 1] = str(prof)
                changed = True
        else:
            args += [flag, str(prof)]
            changed = True
    return changed


def pack_stale(pack: Path, shards: list):
    """Why a pack no longer matches its model files, or None.  The pack holds where every tensor sits in them: a file
    that changed after the pack was built leaves those places wrong (#155: a pack built while a download manager was
    still filling files it had created at full size indexed regions with no data yet, and the engine answered garbage,
    fast).  A pack from before the record (PACK_SOURCES): a model file written after the pack's index counts."""
    rec = read_json(pack / PACK_SOURCES).get("files")
    if rec:
        old = {r.get("name"): r for r in rec}
        for s in shards:
            r, st = old.get(s.name) or {}, s.stat()
            if r.get("size") != st.st_size or r.get("mtime_ns") != st.st_mtime_ns:
                return f"{s.name} changed after the pack was built"
        return None
    try:
        built = (pack / "native_experts.txt").stat().st_mtime
    except OSError:
        return None
    late = [s.name for s in shards if s.stat().st_mtime > built + 60]
    return f"{late[0]} was written after the pack was built" if late else None


def stamp_pack(pack: Path, shards: list) -> None:
    """The model files' sizes and times into the pack (PACK_SOURCES), for pack_stale."""
    files = [{"name": s.name, "size": s.stat().st_size, "mtime_ns": s.stat().st_mtime_ns} for s in shards]
    try:
        atomic_write_json((pack / PACK_SOURCES), {"files": files})
    except OSError:
        pass


def pack_index_files(pack: Path) -> list | None:
    """The model files a DS4 pack's tensors.txt reads (its 'file N <path>' lines, relative to the model folder), or
    None when it names none (an older pack: the caller globs the model folder as before).  A quant that takes its
    Engram tables (or drafter, vision) from a set beside the model folder names them THERE - the pack is built from
    those files, and a same-named file an earlier layout left in the model folder is not one of them."""
    try:
        lines = (pack / "tensors.txt").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    out = []
    for ln in lines:
        m = re.match(r"file \d+ (.+)", ln)
        if m:
            p = Path(m.group(1).strip())
            out.append(p if p.is_absolute() else pack.parent / p)
    return out or None


# ---- an EXL3 folder of the user's own (--model-dir): GLM-5.3-Flash's or MiniMax-M3.1-Flash's, any bits, checked from its
# own index and config, never from the pinned download lists
def exl3_folder_family(path) -> str | None:
    """"glm" or "minimax" for a folder holding an EXL3 quant of GLM-5.3-Flash or MiniMax-M3.1-Flash (its config.json:
    model_type and quantization_config), else None."""
    try:
        conf = json.loads((Path(path).expanduser() / "config.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(conf, dict) or (conf.get("quantization_config") or {}).get("quant_method") != "exl3":
        return None
    return {"glm5_next": "glm", "minimax_m3_vl": "minimax"}.get(conf.get("model_type"))


def safetensors_short(path: Path) -> str | None:
    """Why a .safetensors file is not whole, or None: the last tensor its header names must end inside the file."""
    if not path.is_file():
        return "missing"
    try:
        with path.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            head = json.loads(f.read(n)) if n < 1 << 30 else None
        have = path.stat().st_size
    except (OSError, struct.error, ValueError):
        head = None
    if not isinstance(head, dict):
        return "not a whole .safetensors file"
    ends = []
    for k, v in head.items():
        if k == "__metadata__":
            continue
        offs = v.get("data_offsets") if isinstance(v, dict) else None
        if not isinstance(offs, (list, tuple)) or len(offs) != 2 or not all(isinstance(x, int) for x in offs):
            return "not a whole .safetensors file"
        ends.append(offs[1])
    need = 8 + n + (max(ends) if ends else 0)
    return None if have >= need else f"short: {have:,} of {need:,} bytes"


def exl3_folder_files(d: Path, needs: tuple = ("config.json",)) -> list:
    """The .safetensors files of an EXL3 folder of the user's own - the ones its model.safetensors.index.json names and any
    other beside them - each checked whole by its own header, and the small files the pack needs; the setup stops with
    what is missing."""
    index = d / "model.safetensors.index.json"
    try:
        names = sorted(set(json.loads(index.read_text(encoding="utf-8-sig"))["weight_map"].values()))
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        fail(f"{index} is missing or is no safetensors index", f"{d} is no whole EXL3 download: fetch the repo's files "
                                                               "into it again")
    files = [d / n for n in names] + [p for p in sorted(d.glob("*.safetensors")) if p.name not in names]
    for f in files:
        if (why := safetensors_short(f)):
            fail(f"{f}: {why}", f"finish copying or downloading it, then run {ME} again")
    for n in needs:
        if not (d / n).is_file():
            fail(f"{d / n} is missing", f"fetch the repo's {n} into {d}, then run {ME} again")
    return files


def put_template(pack: Path, text: bytes | None) -> bool:
    """`text` as the chat template the server reads from the pack's tokenizer folder (nothing to put: None).  True when
    the file changed."""
    dst = pack / "tokenizer" / "chat_template.jinja"
    if text is None or (dst.is_file() and dst.read_bytes() == text):
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(text)
    return True


def own_template(d: Path, base: Path | None = None) -> tuple:
    """(the chat template, what it is) of a model folder of the user's own: its chat_template.jinja, or the chat_template
    its tokenizer_config.json carries, when it ships one; else the base model's `base` (None: the pack's own copy of it)."""
    if (d / "chat_template.jinja").is_file():
        return (d / "chat_template.jinja").read_bytes(), "the folder's own (chat_template.jinja)"
    tpl = read_json(d / "tokenizer_config.json").get("chat_template") if (d / "tokenizer_config.json").is_file() else None
    if isinstance(tpl, str) and tpl.strip():
        return tpl.encode("utf-8"), "the folder's own (tokenizer_config.json)"
    return (base.read_bytes() if base is not None and base.is_file() else None), "the base model's (the folder ships none)"


# ------------------------------------------------------------------------------------------------ 8. config + start
def parse_env(items) -> dict:
    env = {}
    for it in items:
        k, sep, v = it.partition("=")
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
            fail(f"--env takes KEY=VALUE, e.g. --env MNTQ_GLM_RAM_HEADROOM_GB=4, not {it!r}")
        env[N.read_as(k)] = v                          # (in memory under the name the code reads; MNTQ_ on disk)
    return env


def own_sampling(found: dict, base: dict) -> dict:
    """The sampling defaults of a model of the user's own: the ones the model ships (`found`, each in the range the
    server takes; a float32's 0.949999988 as 0.95), else the base model's `base` - never another model's."""
    mine = {}
    for key, v in (found or {}).items():
        if key in SAMPLING_OK and SAMPLING_OK[key](v):
            mine[key] = int(v) if key in ("top_k", "penalty_last_n") else round(float(v), 6)
    return mine or dict(base)


def folder_sampling(folder, base: dict) -> dict:
    """An EXL3 folder's own sampling: its generation_config.json (HF's keys; `do_sample: false` names none), else
    `base`."""
    try:
        gen = json.loads((Path(folder) / "generation_config.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        gen = {}
    if not isinstance(gen, dict) or gen.get("do_sample") is False:
        gen = {}
    return own_sampling(gen, base)


def gguf_sampling(first, base: dict) -> dict:
    """A GGUF's own sampling: the general.sampling.* keys it carries, else `base`."""
    try:
        from gguf_reader import GGUFFile
        meta = GGUFFile(Path(first)).metadata
    except (OSError, ValueError, KeyError, EOFError, struct.error):  # noqa: BLE001 - a header that does not read: the base model's
        meta = {}
    return own_sampling({v: meta["general.sampling." + k] for k, v in GGUF_SAMPLING.items()
                         if "general.sampling." + k in meta}, base)


def glm_sampling(choice: tuple | None, quant: str) -> dict:
    """The `sampling` of a GLM config: GLM's for Mantiq's own and listed downloads (as before); for a GGUF Mantiq does not
    list (--gguf-dir) or an EXL3 folder (--model-dir) the model's own, else GLM's."""
    if choice and choice[0] == "exl3":
        return folder_sampling(choice[1], SAMPLING)
    if choice and choice[0] == "local" and quant not in MODELS:
        return gguf_sampling(choice[1], SAMPLING)
    return dict(Q.QUANT_SAMPLING.get(("glm", Q.tier("glm", quant)), SAMPLING))   # (Mantiq-XS: its own)


def set_arg(args: list, flag: str, value) -> None:
    """`flag value` in the engine arguments: its value replaced, or the pair added (`args` is changed in place)."""
    if flag in args[:-1]:
        args[args.index(flag) + 1] = str(value)
    else:
        args += [flag, str(value)]


def keep_args(old: list, new: list, flags: tuple) -> list:
    """The engine arguments `flags` as the old config had them (edited by hand, or written by an earlier setup):
    their values replace the new ones, or are added.  `new` is changed in place; what was kept is returned."""
    kept = []
    for flag in flags:
        if flag not in old[:-1]:
            continue
        v = old[old.index(flag) + 1]
        if flag in new[:-1]:
            if new[new.index(flag) + 1] == v:
                continue
            new[new.index(flag) + 1] = v
        else:
            new += [flag, v]
        kept.append(f"{flag} {v}")
    return kept


def extract_flag_str(args: Sequence[str], flag: str) -> str | None:
    """The value of `flag` in an argument list, or None: `["--flag", "val"]` and `["--flag=val"]` both
    read (the first occurrence wins, as the old args.index(flag) did).  A trailing bare flag has no
    value and reads as absent."""
    prefix = flag + "="
    for i, arg in enumerate(args):
        if arg == flag:
            return args[i + 1] if i + 1 < len(args) else None
        if arg.startswith(prefix):
            return arg[len(prefix):]
    return None


def extract_flag_int(args: Sequence[str], flag: str, default: int | None = None) -> int | None:
    """extract_flag_str as an int: the default when the flag is absent or its value is not a number
    (a hand-edited config used to raise ValueError out of the setup's first lines)."""
    value = extract_flag_str(args, flag)
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def flag_value(args: Sequence[str], flag: str) -> str | None:
    """The value of `flag` in an argument list, or None (see extract_flag_str)."""
    return extract_flag_str(args, flag)


def tp_keepable(old: dict, pc: dict) -> bool:
    """Whether the config before's --tp (tensor-parallel group size) may stay: it was written for the same GPUs as
    chosen now (its "gpu" list), and it still fits them.  Else a setup works --tp out again from the GPUs (#436)."""
    try:
        now = [int(g["index"]) for g in pc.get("gpus") or []]
        before = [int(i) for i in old.get("gpu") or []]
        tp = int(flag_value(old.get("args") or [], "--tp") or 1)
    except (TypeError, ValueError, KeyError):
        return False
    return bool(now) and before == now and 1 <= tp <= len(now)


def pack_expert_count(pack) -> int | None:
    """The routed experts a layer of a GLM pack's model has: the `n_expert N` in the header of its native_experts.txt
    (both packers write it; the engine reads the same line), or None when the pack does not say."""
    try:
        with open(Path(pack) / "native_experts.txt", encoding="utf-8") as f:
            head = f.readline()
    except OSError:
        return None
    m = re.search(r"\(n_expert (\d+)", head)
    return int(m.group(1)) if m else None


def profile_experts(path) -> int | None:
    """The experts a layer an expert profile file ranks (its header: STRP, version, layers, experts), or None."""
    try:
        with open(path, "rb") as f:
            magic, _, _, experts = struct.unpack("<4sIII", f.read(16))
    except (OSError, struct.error):
        return None
    return experts if magic == b"STRP" else None


def add_profile(cfg: dict) -> bool:
    """A config with no --expert-profile (written before setup passed one) gets its profile, as a setup would write
    it: an update restarts the installed config without setting up again.  A pack config takes its pack's profile;
    a --gguf one (the ggml engines, which read the model file itself and have no pack) has its model's own
    interleaved profile written where its --expert-profile-save looks for it, so the engine reads a ranking at load
    instead of rewriting an empty order (a 24-byte file) after every request.  True when `cfg` changed."""
    args = cfg.get("args")
    if (not isinstance(args, list) or not any(f in args[:-1] for f in ("--glm-pack", "--gguf"))
            or "--expert-profile" in args):
        return False
    pack = flag_value(args, "--glm-pack")              # (a Metal config has no pack: --gguf names the model file)
    if pack is not None:
        prof = glm_expert_profile(Path(pack))
    else:
        save = flag_value(args, "--expert-profile-save")
        gguf = flag_value(args, "--gguf")
        prof = ggml_expert_profile(Path(gguf), Path(save)) if save and gguf else None
    if prof is None or not prof.is_file():
        return False
    args += ["--expert-profile", str(prof)]
    return True


def ds4_seed_profile(cfg: dict) -> Path | None:
    """A DeepSeek config whose pack has no expert profile yet (a fresh setup, or one from before the shipped profile)
    and that names no other one (--expert-profile): the shipped DS4_PROFILE copied into the pack, where the engine
    reads it and saves what it learns.  Only a profile of the pack's geometry (its layers x routed experts).  The
    profile written, or None."""
    args = cfg.get("args") or []
    pack = flag_value(args, "--pack")
    if pack is None or "--expert-profile" in args[:-1] or not DS4_PROFILE.is_file():
        return None
    dst = Path(pack) / "expert-profile.bin"
    if dst.exists():
        return None
    geo = {}
    try:
        for line in (Path(pack) / "ds4.txt").read_text(encoding="utf-8").splitlines():
            k, _, v = line.partition(" ")
            geo[k] = v.strip()
        want = int(geo["num_hidden_layers"]) * int(geo["n_routed_experts"]) * 4
    except (OSError, KeyError, ValueError):
        return None
    if DS4_PROFILE.stat().st_size != want:
        return None
    try:
        shutil.copyfile(DS4_PROFILE, dst)
    except OSError:
        return None
    return dst


def keep_profile(old: list, new: list) -> list:
    """A learned expert profile wired in by hand: the old config's --expert-profile replaces the
    shipped one only when it is another file that still exists (a moved or deleted one falls back to the shipped
    profile).  `new` is changed in place; what was kept is returned."""
    mine, shipped = flag_value(old, "--expert-profile"), flag_value(new, "--expert-profile")
    if not mine or mine == shipped or not Path(mine).exists():
        return []                                         # (the shipped one, or another copy's own)
    # a GLM profile now lives in the pack and is named expert-profile.bin there (as a Qwen pack's and DeepSeek's are),
    # so the old file itself (PROFILE.name, beside the configs) and any pack's own default are not "wired in by hand"
    if Path(mine).name in (PROFILE.name, "expert-profile.bin"):
        return []
    if shipped is not None:
        new[new.index("--expert-profile") + 1] = mine
    else:
        new += ["--expert-profile", mine]
    return ["--expert-profile " + mine]


def parallel_of(cfg: dict) -> int:
    args = cfg.get("args") or []
    v = args[args.index("--parallel") + 1] if "--parallel" in args[:-1] else "1"
    return int(v) if str(v).isdigit() else 1


def port_holders(port: int) -> list:
    """[(pid, program)] listening on the TCP port `port`: lsof on macOS and Linux, netstat on Windows (its program
    name, best effort).  [] when nothing is listening or the listing is not available."""
    try:
        if WIN:
            out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, errors="replace",
                                 timeout=15).stdout
            pids = []
            for line in out.splitlines():
                f = line.split()
                if len(f) >= 5 and f[0].upper() == "TCP" and f[3].upper() == "LISTENING" and f[1].endswith(f":{port}"):
                    pids.append(int(f[-1]))
            return [(p, "") for p in dict.fromkeys(pids)]
        out = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"], capture_output=True, text=True,
                             errors="replace", timeout=15).stdout
        holders = []
        for line in out.splitlines()[1:]:              # (the first line is lsof's own header)
            f = line.split()
            if len(f) >= 2 and f[1].isdigit():
                holders.append((int(f[1]), f[0]))
        return list(dict.fromkeys(holders))
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def port_is_free(port: int, host: str = "127.0.0.1") -> bool:
    """Is anyone listening on (host, port) right now?  A connect probe, not a bind test: on Windows a
    bind with SO_REUSEADDR (as http.server sets it) SUCCEEDS even while another program is listening
    on the port, so the old bind-with-reuse said "free" with a leftover engine (llama-server included)
    holding the port - and both servers then listened at once, answering fetches at random.  A refused
    connection (nothing listening, a TIME_WAIT included) is free; an accepted one is busy."""
    target = host or "127.0.0.1"
    if target in ("0.0.0.0", "::"):
        target = "::1" if ":" in target or target == "::" else "127.0.0.1"
    family = socket.AF_INET6 if ":" in target else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            s.connect((target, port))
    except OSError:
        return True
    return False


def end_pid(pid: int, hard: bool = False) -> None:
    """End a process: SIGTERM (SIGKILL when hard), or taskkill on Windows.  Silent - it may be gone already."""
    try:
        if WIN:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, timeout=15)
        else:
            os.kill(pid, signal.SIGKILL if hard else signal.SIGTERM)
    except (OSError, subprocess.SubprocessError):
        pass


def _await_port_free(port: int, host: str, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while not port_is_free(port, host):
        if time.monotonic() >= end:
            return False
        time.sleep(0.2)
    return True


def free_port(port: int, host: str = "127.0.0.1", wait_s: float = 15.0) -> bool:
    """Nothing else may hold the port the server is about to listen on: a start that a closed terminal, a crash or a
    service left behind still holds it (its server and engine resident), and this start would only fail with "port
    ... is already in use".  Such a holder is ended here - before anything starts - and the port waited for.  Quiet
    when the port is free already; True when it is free at the end."""
    if port_is_free(port, host):
        return True
    holders = [(p, n) for p, n in port_holders(port) if p and p != os.getpid()]
    if not holders:                                    # (held by something else, or not this user's to see: the server reports it)
        return False
    who = ", ".join(f"PID {p}" + (f" ({n})" if n else "") for p, n in holders)
    say(f"  Port {port} is held by {who}: ending it before this start ...")
    for p, _ in holders:
        end_pid(p)
    if _await_port_free(port, host, wait_s):
        ok(f"port {port} is free now")
        return True
    for p, _ in holders:                               # (a process that ignored SIGTERM: end it outright)
        end_pid(p, hard=True)
    if _await_port_free(port, host, 5.0):
        ok(f"port {port} is free now")
        return True
    warn(f"port {port} is still in use ({who} did not end): the server will report it")
    return False


def gguf_metadata(path: Path) -> dict:
    """A GGUF file's header metadata (tools/gguf_reader.py: no ggml, no gguf-py), or {} when it cannot be read."""
    if str(ROOT / "tools") not in sys.path:
        sys.path.insert(0, str(ROOT / "tools"))
    import gguf_reader as G
    try:
        return G.GGUFFile(Path(path)).metadata
    except (OSError, ValueError, KeyError, struct.error):
        return {}


def gguf_shards(src: Path) -> list:
    """The model file and, when it is shard 1 of several, the shards beside it (the pack builder reads every shard)."""
    m = SHARD_RE.search(src.name)
    return sorted(src.parent.glob(src.name[:m.start()] + "-*of-*.gguf")) if m else [src]


def mtp_shard(files: list) -> Path:
    """The model file that holds the NextN draft block (its metadata's nextn_predict_layers > 0), else the first: the
    MTP drafter is built from that one, a model whose block is not in shard 1 (tools/mtp_from_gguf.py says why)."""
    for f in files:
        meta = gguf_metadata(f)
        arch = str(meta.get("general.architecture") or "")
        if int(meta.get(f"{arch}.nextn_predict_layers") or 0) > 0:
            return f
    return files[0]


def gguf_has_mtp(src) -> bool:
    """Whether the model file carries a NextN draft block (nextn_predict_layers > 0), i.e. whether the model supports
    MTP: every path that adds a model builds its drafter when it does, and one that does not is told so."""
    meta = gguf_metadata(src)
    arch = str(meta.get("general.architecture") or "")
    return int(meta.get(f"{arch}.nextn_predict_layers") or 0) > 0


def gguf_has_tensor(src, needle: str) -> bool:
    """Whether a GGUF file carries a tensor whose name contains `needle` (the header only; no tensor data is read)."""
    if str(ROOT / "tools") not in sys.path:
        sys.path.insert(0, str(ROOT / "tools"))
    import gguf_reader as G
    try:
        return bool(G.GGUFFile(Path(src)).find(needle))
    except (OSError, ValueError, KeyError, struct.error):
        return False


def gguf_tensor(src, needle: str):
    """The TensorInfo of a GGUF's tensor named exactly `needle` (else the first containing it), or None."""
    if str(ROOT / "tools") not in sys.path:
        sys.path.insert(0, str(ROOT / "tools"))
    import gguf_reader as G
    try:
        hits = G.GGUFFile(Path(src)).find(needle)
    except (OSError, ValueError, KeyError, struct.error):
        return None
    return next((t for t in hits if t.name == needle), hits[0] if hits else None)


def qwen4_ple_gguf(src: Path, files: list, types: tuple | None = PLE_TABLE_TYPES) -> Path | None:
    """The GGUF that holds qwen4exp's per_layer_token_embd.weight when the model's own file does not.  The official
    Qwen4 split keeps the table in its last shard; a REAP/pruned repack - and the `--no-ple` mixed-precision
    releases (Yanyun233's v4/v4.2 Pi-Agent GGUFs) - drop it from the model file entirely, so a dedicated
    *PLE*.gguf sidecar beside the model is preferred, then the model's own shards, then any other .gguf
    beside it.  A candidate counts only when its table fits this model's PLE geometry (the head dim and the
    head_offsets/head_vocab_sizes layout, when the candidate carries them) and - on the native lanes, where
    `types` is PLE_TABLE_TYPES - its table is stored in a type the engine reads: a sibling whose table is
    Q5_0 (a full model of another quant kept in the same folder) must not be borrowed for the CUDA engine,
    which refuses it at start.  None when no usable table is found."""
    meta = gguf_metadata(src)
    head_dim = int(meta.get("qwen4exp.embedding_length_per_layer_input") or 0)
    off, siz = meta.get("qwen4exp.ple.head_offsets"), meta.get("qwen4exp.ple.head_vocab_sizes")
    need_rows = max((o + s for o, s in zip(off or [], siz or [], strict=False)), default=0)

    def usable(p: Path) -> bool:
        t = gguf_tensor(p, "per_layer_token_embd.weight")
        if t is None or (types and t.type_name not in types):
            return False
        if head_dim and (len(t.shape) != 2 or t.shape[0] != head_dim or (need_rows and t.shape[1] < need_rows)):
            return False
        dm = gguf_metadata(p)
        doff, dsiz = dm.get("qwen4exp.ple.head_offsets"), dm.get("qwen4exp.ple.head_vocab_sizes")
        return not (off and siz and doff and dsiz) or (list(doff) == list(off) and list(dsiz) == list(siz))

    # the model's own shards first (the split's last shard carries the table), then a *PLE* sidecar,
    # then any other sibling - the sidecar outranks unrelated models only once the model's own files
    # have been passed over, so a split model never borrows a stranger's table over its own shard's
    for p in reversed(files):
        if usable(p):
            return p
    cands = [p for p in sorted(src.parent.glob("*.gguf")) if p not in files]
    named = [p for p in cands if "ple" in p.name.lower()]
    for p in named + [p for p in cands if p not in named]:
        if usable(p):
            return p
    return None


MTP_MARKER = "mtp-source.json"          # a pack's record of what its mtp/ was built from (see mtp_override)


def _mtp_trunk_blocks(meta: dict, arch: str) -> int:
    """A GGUF's own trunk block count: block_count minus the NextN block(s) it carries at its end - the blk
    index of the NextN block itself is this number (tools/mtp_from_gguf.py's `b = blocks - nextn`)."""
    return int(meta.get(f"{arch}.block_count") or 0) - int(meta.get(f"{arch}.nextn_predict_layers") or 0)


def validate_external_mtp(src: Path, cand: Path) -> None:
    """Raise ValueError unless `cand` is a standalone NextN (MTP) GGUF that can draft for the model `src`:
    the model's architecture, embedding length and expert count, a NextN block at blk.<trunk> (the model's
    trunk = its block_count minus its own nextn_predict_layers - 41-1=40 for a model that already carries
    the block, not blk.41), and no trunk of its own (a full model file is not a drafter)."""
    cand = Path(cand)
    if not cand.is_file():
        raise ValueError(f"{cand}: no such file")
    if cand.suffix.lower() != ".gguf":
        raise ValueError(f"{cand.name}: not a .gguf file")
    meta, dm = gguf_metadata(Path(src)), gguf_metadata(cand)
    arch = str(meta.get("general.architecture") or "")
    if not arch or not int(meta.get(f"{arch}.block_count") or 0):
        raise ValueError(f"{Path(src).name}: cannot read its architecture/block count to check an MTP file against")
    trunk = _mtp_trunk_blocks(meta, arch)
    if trunk <= 0:
        raise ValueError(f"{Path(src).name}: its block count does not leave a trunk to draft for")
    darch = str(dm.get("general.architecture") or "")
    if darch != arch:
        raise ValueError(f"{cand.name}: architecture {darch or '?'} does not match this model's {arch}")
    if not int(dm.get(f"{arch}.nextn_predict_layers") or 0):
        raise ValueError(f"{cand.name}: carries no NextN (MTP) block (nextn_predict_layers is 0 or absent)")
    if int(dm.get(f"{arch}.embedding_length") or 0) != int(meta.get(f"{arch}.embedding_length") or 0):
        raise ValueError(f"{cand.name}: embedding length {dm.get(f'{arch}.embedding_length')} does not match "
                         f"this model's {meta.get(f'{arch}.embedding_length')}")
    if int(dm.get(f"{arch}.expert_count") or 0) != int(meta.get(f"{arch}.expert_count") or 0):
        raise ValueError(f"{cand.name}: expert count {dm.get(f'{arch}.expert_count')} does not match "
                         f"this model's {meta.get(f'{arch}.expert_count')}")
    if gguf_has_tensor(cand, "blk.0.ffn_gate_exps.weight"):
        raise ValueError(f"{cand.name}: is a full model file, not a standalone MTP drafter")
    cand_trunk = _mtp_trunk_blocks(dm, arch)
    if cand_trunk != trunk:
        raise ValueError(f"{cand.name}: its NextN block is blk.{cand_trunk}, but this model's trunk is "
                         f"{trunk} blocks (blk.{trunk} expected)")
    if not gguf_has_tensor(cand, f"blk.{trunk}.nextn.eh_proj.weight"):
        raise ValueError(f"{cand.name}: no blk.{trunk}.nextn.eh_proj.weight - not the draft block for this model")


def validate_vision_mmproj(cand) -> None:
    """Raise ValueError unless `cand` is an image encoder (mmproj) GGUF that `mntq-vision` can read: llama.cpp's
    mtmd projector, whose header carries the clip.* keys (clip.has_vision_encoder and the tower's geometry).  The
    Models page's Images picker calls this before it writes the config's "vision" entry, so a stray or truncated
    file is refused with a clear reason rather than at the model's next start."""
    cand = Path(cand)
    if not cand.is_file():
        raise ValueError(f"{cand}: no such file")
    if cand.suffix.lower() != ".gguf":
        raise ValueError(f"{cand.name}: not a .gguf file")
    meta = gguf_metadata(cand)
    if not meta:
        raise ValueError(f"{cand.name}: its GGUF header cannot be read (still downloading, or damaged)")
    if not any(str(k).startswith("clip.") for k in meta):
        raise ValueError(f"{cand.name}: carries no vision tower (not an mmproj file)")
    if "clip.has_vision_encoder" in meta and not int(meta.get("clip.has_vision_encoder") or 0):
        raise ValueError(f"{cand.name}: its header names no vision encoder (clip.has_vision_encoder is 0)")


def validate_mmproj_compat(cand, text_model) -> None:
    """Raise ValueError unless the mmproj `cand` projects into the text model `text_model`'s embedding:
    a clip projector whose clip.vision.projection_dim is the model's embedding length. A projector made
    for a wider/narrower trunk (e.g. Qwen3.8-Flash-Next's 2560 against Qwen4-35B's 2048) encodes fine but
    the engine refuses its records per request ("bad embeddings file ... width 2048") - refuse it here,
    at selection/save time, with the numbers named. A regular LLM GGUF (its architecture is not clip)
    and a strata-ple sidecar are rejected the same way."""
    cand, text_model = Path(cand), Path(text_model)
    validate_vision_mmproj(cand)
    meta = gguf_metadata(cand)
    arch = str(meta.get("general.architecture") or "")
    if arch and arch != "clip":
        raise ValueError(f"{cand.name}: not an mmproj file (its architecture is {arch!r}, not 'clip') - "
                         "choose the vision projector made for this model")
    proj = int(meta.get("clip.vision.projection_dim") or 0)
    if not proj:
        raise ValueError(f"{cand.name}: its header names no clip.vision.projection_dim")
    tmeta = gguf_metadata(text_model)
    tarch = str(tmeta.get("general.architecture") or "")
    n_embd = int(tmeta.get(f"{tarch}.embedding_length") or 0) if tarch else 0
    if not n_embd:
        raise ValueError(f"{text_model.name}: cannot read its embedding length to check a vision projector against")
    if proj != n_embd:
        raise ValueError(f"{cand.name}: incompatible vision projector - its projection_dim is {proj}, but "
                         f"{text_model.name} requires {n_embd} (its embedding length). Choose the mmproj made "
                         f"for this model, not another model's projector")


def read_mtp_marker(pack: Path) -> dict | None:
    """A pack's mtp-source.json (what its mtp/ was built from), or None."""
    try:
        rec = json.loads((Path(pack) / MTP_MARKER).read_text(encoding="utf-8-sig"))
        return rec if isinstance(rec, dict) else None
    except (OSError, ValueError):
        return None


def write_mtp_marker(pack: Path, gguf, external: bool) -> None:
    """Record what <pack>/mtp was built from, so a re-add rebuilds the user's chosen drafter (mtp_override)
    instead of silently returning to the model's in-file NextN block."""
    atomic_write_json(Path(pack) / MTP_MARKER,
                      {"gguf": str(gguf) if gguf else None, "external": bool(external),
                       "file": Path(gguf).name if gguf else None, "time": time.strftime("%Y-%m-%d %H:%M")})


def mtp_override(pack: Path, src: Path) -> Path | None:
    """The external MTP GGUF the user chose for this pack (its mtp-source.json marker), when that file is
    still there and still validates against `src`; else None (the model's own NextN block drafts)."""
    rec = read_mtp_marker(pack)
    if not rec or not rec.get("external") or not rec.get("gguf"):
        return None
    cand = Path(str(rec["gguf"]))
    try:
        validate_external_mtp(src, cand)
    except (ValueError, OSError):
        return None
    return cand


def mtp_sidecar(src: Path, files: list) -> Path | None:
    """A standalone NextN-block GGUF beside a model that ships without one (`mtp-Qwen4-35B-A3B-Q8_0.gguf` beside
    the `--no-nextn` mixed-precision releases): a `mtp-*.gguf` holding only the draft block (blk.<trunk>),
    the model's own architecture and geometry, nextn_predict_layers > 0.  A full model file that merely has
    MTP in its name is not a sidecar - it carries blk.0 tensors.  None when no such file sits beside `src`."""
    meta = gguf_metadata(src)
    arch = str(meta.get("general.architecture") or "")
    if not arch or not int(meta.get(f"{arch}.block_count") or 0):
        return None
    scored = []
    for cand in sorted(src.parent.glob("mtp-*.gguf")) + sorted(src.parent.glob("*-mtp-*.gguf")):
        if cand in files or cand == src:
            continue
        try:
            validate_external_mtp(src, cand)
        except (ValueError, OSError):
            continue
        stem = src.stem.lower()
        scored.append((len(os.path.commonprefix([stem, cand.stem.lower()])), cand))
    return max(scored, key=lambda c: c[0])[1] if scored else None


def mtp_source(src: Path, files: list) -> Path:
    """The GGUF holding the NextN block the drafter is built from: the model's own shard that carries it, else
    the standalone `mtp-*.gguf` sidecar beside it, else the first shard (no drafter anywhere)."""
    for f in files:
        if gguf_has_mtp(f):
            return f
    return mtp_sidecar(src, files) or files[0]


def model_file_stem(src) -> str:
    """The name a model of the user's own is saved under: the model file's own name, read back with spaces and with its
    quant after it ("Qwen3.8 35B A3B Q4_K_M").  The file's own name leads, and not the model's short internal name,
    because that short name drops the size and the variant - a 9B build and a 35B-A3B build both read "Qwen3.8", which
    would give two different model files one config.  A character a file name cannot hold becomes a space; the quant is
    left off only when the file's own name states none."""
    file_stem = Path(src).stem
    quant = gguf_quant_name(src)
    if quant == "gguf":
        stem = file_stem
    else:
        base = QUANT_IN_NAME.sub("", file_stem).strip(" -_.") or (Q.gguf_model_name(src) or file_stem)
        stem = f"{base} {quant.upper()}"
    return re.sub(r"\s+", " ", re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", stem.replace("-", " "))).strip(" .") or "model"


def qwen4_trunk_complete(path: Path) -> bool:
    """A Qwen4 trunk view whose last tensor fits inside the file.  An interrupted split left a truncated GGUF that
    reads plausibly until a high PLE row ("cannot read PLE row N"); the add flow rebuilds it instead of reusing it."""
    try:
        from gguf_reader import GGUFFile
        g = GGUFFile(path)
        if not g.tensors:
            return False
        end = max(g.data_start + t.offset + (t.expected_bytes() or 0) for t in g.tensors)
        return end <= path.stat().st_size
    except (OSError, ValueError, KeyError, EOFError, struct.error):
        return False


def gguf_quant_name(src: Path) -> str:
    """The quant a GGUF file's own name states ("...-Q4_K_M.gguf" -> "q4_k_m"), or "gguf" when its name states none;
    shown beside the model's name (mntq_quants.shown upper-cases it)."""
    found = QUANT_IN_NAME.findall(Path(src).stem)
    return found[-1].lower() if found else "gguf"


def glm_model_name(first) -> str:
    """The name a GLM model is known by, from its GGUF file: the file's own name read back with its quant
    (model_file_stem), less the split's -00001-of-0000N part - so GLM-5.3-Flash-Maya-XS-IQ1_S-00001-of-00002.gguf reads
    "GLM 5.3 Flash Maya XS IQ1_S", and a GLM config and its pack are named like a Qwen one's (not the short quant id the
    setup used to write, mntq-mantiq-xs-iq1_s).  "" for a model that is no GGUF file (an EXL3 folder keeps its quant's
    own name)."""
    p = Path(first) if first else Path("")
    if p.suffix.lower() != ".gguf":
        return ""
    return model_file_stem(p.with_name(SHARD_RE.sub(".gguf", p.name)))


def llama_server_exe() -> Path | None:
    """The external llama-server for the dense/llama lane: $MNTQ_LLAMA_EXE, the portable package's llama/ folder, bin/,
    then build/ (the portable CUDA package bundles the trimmed b13171 server beside the engine, sharing its cuBLAS)."""
    name = "llama-server.exe" if WIN else "llama-server"
    env = os.environ.get("MNTQ_LLAMA_EXE")
    for c in ([Path(env)] if env else []) + [ROOT / "llama" / name, ROOT / "bin" / name, ROOT / "build" / name]:
        if c.is_file():
            return c
    return None


# ------------------------------------------------------------------------------------------------ main
def mntq_version() -> str:
    return (HERE / "VERSION").read_text(encoding="utf-8").strip() if (HERE / "VERSION").exists() else "?"


def opens_dashboard(a) -> bool:
    """Whether this run ends in a dashboard - a model's start, or the Models page when none is set up: the starts
    that get their own terminal and their own browser window.  The setup, the checks, the report, the bench and the tuning
    tools keep the terminal they are run from (and open no browser)."""
    return not (getattr(a, "setup", False) or getattr(a, "check", False) or getattr(a, "no_start", False) or
                getattr(a, "report", False) or getattr(a, "bench", False) or getattr(a, "calibrate", False) or
                getattr(a, "speed_calibration", False) or getattr(a, "import_model", None) or
                getattr(a, "add_local_model", None) or getattr(a, "add_dense_model", None) or
                getattr(a, "refresh_profiles", False))


def opens_browser() -> bool:
    """Whether the server this start runs opens the dashboard in a browser.  A desktop, and not a start that takes
    over from a page already showing Mantiq: `MNTQ_NO_BROWSER` marks the mntq.py that starts again for a switch, a
    settings change, an update or a deleted last model (after_server), whose page reloads itself when the server is
    back - one browser window, not a second one beside the page that asked for the start."""
    return ((WIN or sys.platform == "darwin" or os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
            and not os.environ.get("MNTQ_NO_BROWSER"))

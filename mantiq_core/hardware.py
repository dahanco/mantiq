"""Hardware detection for Mantiq: check_pc / check_hip_pc / check_metal_pc / check_cpu_pc /
check_vulkan_pc, the ROCm/CUDA/Vulkan probes, P2P topology (p2p_pairs, gpu_env) and the memory
calculations they feed.

Extracted verbatim from the monolithic mntq.py; depends on constants, utils and builder (the
toolchain discovery the checks call: select_build_backend, the nvcc candidates, cmdline).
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
from pathlib import Path
from typing import Any

from .builder import *  # noqa: F401,F403
from .constants import *  # noqa: F401,F403
from .utils import *  # noqa: F401,F403

__all__ = [
    'Any', 'BENCH_MIN_ANSWER', 'BENCH_TOPICS', 'BUILD',
    'BUILD_DIRS', 'BuildPaths', 'CAL', 'CAL4',
    'CAL_STORE', 'CD', 'CDS', 'CONTEXTS',
    'CPF', 'CURL_RESUME', 'DEFAULT_CONTEXT', 'DFLASH',
    'DL_JOBS', 'DL_STUCK', 'DRAFTS', 'DS4',
    'DS4_35', 'DS4_ABL', 'DS4_ABL_ALIAS', 'DS4_ABL_MODEL_NAME',
    'DS4_BY_HAND', 'DS4_CONTEXTS', 'DS4_DEFAULT_CONTEXT', 'DS4_DEFAULT_QUANT',
    'DS4_EFFORT', 'DS4_EXE', 'DS4_EXL3', 'DS4_GGUF_MANIFEST',
    'DS4_GGUF_MIN_CC', 'DS4_GGUF_PACK_TOOLS', 'DS4_KV_BYTES', 'DS4_MANIFEST',
    'DS4_MEMORY_GB', 'DS4_MIN_CC', 'DS4_MNTQ', 'DS4_MODEL_NAME',
    'DS4_PACK_TOOLS', 'DS4_PROFILE', 'DS4_QUANTS', 'DS4_RECOMMENDED_CONTEXT',
    'DS4_SAMPLING', 'DS4_UD', 'DS4_UD_LISTED', 'EFFORT',
    'EXE', 'EXL3_GGUF', 'FAMILIES', 'GGML_BACKENDS',
    'GGUF_SAMPLING', 'GLM_ARCHS', 'GLM_PROFILE_LAYERS', 'Generic',
    'HERE', 'HF', 'HIP_ARCHS', 'HIP_ARCHS_UNVALIDATED',
    'HIP_ARCHS_WAVE64', 'KV_STREAMING', 'MAX_GPUS', 'ME',
    'MI', 'MIN_CC', 'MM3', 'MM3_ALL_PLATFORMS',
    'MM3_COMPANIONS', 'MM3_CONTEXTS', 'MM3_DEFAULT_CONTEXT', 'MM3_DIR',
    'MM3_EFFORT', 'MM3_EXE', 'MM3_GGUF_MANIFEST', 'MM3_GGUF_MIN_CC',
    'MM3_GGUF_PACK_TOOLS', 'MM3_INDEX_BYTES', 'MM3_KV_BYTES', 'MM3_KV_FORMAT',
    'MM3_KV_RING', 'MM3_MANIFEST', 'MM3_MEMORY_GB', 'MM3_MIN_CC',
    'MM3_MIN_CC_NOW', 'MM3_MODEL_NAME', 'MM3_PACK_TOOLS', 'MM3_PARALLEL_VRAM_SHARE',
    'MM3_PROFILE', 'MM3_QUANTS', 'MM3_SAMPLING', 'MM3_TESTED_CONTEXT',
    'MM3_TEST_CC_ENV', 'MM3_VISION_FILES', 'MM3_WIN_APU_KV_SHARE', 'MODELS',
    'MODELS_BY_HAND', 'MODEL_NAME', 'MenuChoice', 'N',
    'OLD_NAMES', 'PACKAGE_MODULES', 'PACK_FILES', 'PACK_SOURCES',
    'PARALLEL_FAMILIES', 'PLE_TABLE_TYPES', 'PREFILL_BIG_RAM_GB', 'PREFILL_RISK_RAM_GB',
    'PROBE_CU', 'PROFILE', 'PROFILES', 'PY_PACKAGES',
    'Path', 'Q', 'QUANT_IN_NAME', 'QWEN',
    'QWEN_ARCHS', 'QWEN_CONTEXTS', 'QWEN_DEFAULT_CONTEXT', 'QWEN_DISTILL',
    'QWEN_DISTILL_FOLDER', 'QWEN_DISTILL_MANIFEST', 'QWEN_DISTILL_MODEL_NAME', 'QWEN_DISTILL_SHOWN',
    'QWEN_EFFORT', 'QWEN_KV', 'QWEN_KV_BYTES', 'QWEN_MANIFEST',
    'QWEN_MIN_CC', 'QWEN_MODEL_NAME', 'QWEN_MOE_MODELS', 'QWEN_PACK_TOOLS',
    'QWEN_PROFILE', 'QWEN_SAMPLING', 'QWEN_SHOWN', 'QWEN_SMALL',
    'QWEN_SMALL_CONTEXTS', 'QWEN_SMALL_FOLDER', 'QWEN_SMALL_KV_BYTES', 'QWEN_SMALL_MANIFEST',
    'QWEN_SMALL_MODEL_NAME', 'QWEN_SMALL_QUANT', 'QWEN_SMALL_SHOWN', 'QWEN_TRACE',
    'REPORT_LINES', 'RESTART_EXIT', 'ROOT', 'S',
    'SAMPLING', 'SAMPLING_OK', 'SHARD_RE', 'STAMP',
    'STAT_DECODE', 'STOP_WAIT_S', 'SWITCH_FILE', 'Sequence',
    'T', 'THEROCK_INDEX', 'THEROCK_VERSION', 'TUI_WHEELS',
    'TypeVar', 'UPDATE_EXIT', 'VALIDATED_CC', 'VBUILD',
    'VERIFIED', 'VEXE', 'VS2026_HIP_HINT', 'VSTAMP',
    'WIN', '_all_gpus_within_vram_limit', '_await_port_free', '_number',
    '_safe_query_gpus', '_safe_query_gpus_or_none', '_safe_total_system_memory_gb', '_stamp_geometry',
    '_sync_build_globals', '_total_vram_and_ram_gb', 'add_profile', 'annotations',
    'apple_silicon', 'apu_kind', 'arch_setting', 'argparse',
    'ask', 'ask_text', 'atomic_write_json', 'build_step',
    'built_backend', 'cached_generator', 'check_cpu_pc', 'check_hip_pc',
    'check_metal_pc', 'check_parallel', 'check_pc', 'check_vulkan_pc',
    'choose', 'choose_context', 'choose_gpus', 'cmake_steps',
    'cmdline', 'compile_engine', 'compile_engine_cpu', 'compile_engine_hip',
    'compile_engine_metal', 'compile_engine_vulkan', 'compile_vision', 'config_family',
    'configs', 'configs_by_name', 'context_label', 'copy_hip_dlls',
    'ctypes', 'cuda_lib_dirs', 'dataclass', 'download_dir',
    'ds4_seed_profile', 'end_pid', 'engine_built', 'engine_name',
    'exe_for_target', 'existing', 'exl3_folder_family', 'exl3_folder_files',
    'extract_flag_int', 'extract_flag_str', 'fail', 'file_incomplete',
    'find_nvcc', 'fix_config_names', 'flag_value', 'folder_sampling',
    'free_port', 'get_build_paths', 'ggml_engine_label', 'ggml_expert_profile',
    'gguf_has_mtp', 'gguf_has_tensor', 'gguf_head', 'gguf_metadata',
    'gguf_quant_name', 'gguf_sampling', 'gguf_shards', 'gguf_tensor',
    'glm_expert_profile', 'glm_files', 'glm_model_name', 'glm_pack_home',
    'glm_sampling', 'glm_shard_dir', 'gpu_env', 'gpu_env_changes',
    'gpu_label', 'hf_name', 'hf_url', 'hip_clang',
    'hip_gpu_report', 'hip_info', 'hip_reserve_mib', 'hip_toolchain',
    'hip_unified_memory', 'importlib', 'incomplete', 'install_rocm',
    'is_exl3', 'is_ggml_engine', 'json', 'keep_args',
    'keep_profile', 'llama_server_exe', 'local_first', 'local_shards',
    'math', 'mem_gb', 'metal_gpus', 'migrate_glm_pack',
    'migrate_glm_profile', 'missing_packages', 'mm3_gpus', 'mm3_min_cc',
    'mntq_version', 'model_file_stem', 'model_files_missing', 'mtp_shard',
    'mtp_sidecar', 'mtp_source', 'nvcc_candidates', 'nvcc_range',
    'ok', 'old_names', 'oomd_active', 'opens_browser',
    'opens_dashboard', 'os', 'own_sampling', 'own_template',
    'p2p_pairs', 'pack_expert_count', 'pack_index_files', 'pack_source',
    'pack_stale', 'parallel_of', 'parse_env', 'path_unquoted',
    'pick_cmake', 'pick_nvcc', 'platform', 'port_holders',
    'port_is_free', 'present_menu', 'profile_dims', 'profile_experts',
    'put_template', 'q4lite_exe', 'quant_of', 'qwen4_ple_gguf',
    'qwen4_trunk_complete', 'qwen_expert_profile', 'qwen_moe_key', 'qwen_moe_model',
    'qwen_moe_pack_mtp', 're', 'read_json', 'recommended_context',
    'refresh_engine', 'refresh_qwen_profiles', 'rename_programs', 'rocm_devel_links',
    'rocm_devices_missing', 'rocm_pip', 'rocm_report', 'rocm_sdk',
    'rocm_sdk_site', 'rotational', 'run', 'safetensors_short',
    'say', 'select_build_backend', 'set_arg', 'sha256_ok',
    'shard_names', 'shard_set', 'shell_join', 'shlex',
    'shutil', 'signal', 'socket', 'stamp_pack',
    'step', 'struct', 'subprocess', 'sys',
    'tempfile', 'time', 'tool_version', 'toolchain_for',
    'toolkit_hint', 'toolkit_root_defs', 'tools_step', 'tp_keepable',
    'venv_tool', 'vs_2026', 'vs_env', 'vulkan_glslc',
    'vulkan_loader', 'vulkan_sdk', 'warn', 'windows_rocm',
    'write_expert_profile', 'zfs_arc_gb',
]

def apple_silicon() -> bool:
    """macOS on an M-series Mac: the machine of the Metal backend."""
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def metal_gpus() -> list:
    """The Mac's one GPU, which shares its unified memory with the CPU.
    shortcut: 85% of the RAM stands for what Metal lets a program use (MTLDevice.recommendedMaxWorkingSetSize), the
    real figure is not asked - ask the engine for it if the estimate misleads."""
    return [{"index": 0, "name": S.out(["sysctl", "-n", "machdep.cpu.brand_string"]).strip() or "Apple GPU",
             "vram_gb": 0.85 * mem_gb()[0], "vendor": "apple"}]


def gpu_label(g) -> str:
    if g.get("vendor") == "amd":
        return f"GPU {g['index']} ({g['name']}, {g['vram_gb']:.0f} GB, {g['arch']})"
    if g.get("unified_memory"):
        return f"GPU {g['index']} ({g['name']}, {g['vram_gb']:.0f} GB shared with the system)"
    return f"GPU {g['index']} ({g['name']}, {g['vram_gb']:.0f} GB)"


def _safe_query_gpus() -> list[dict[str, Any]]:
    """S.gpus() without the exception: [] when no NVIDIA tool answers (an AMD-only PC, a missing
    nvidia-smi): the caller reads that as no cards, not as a failed setup."""
    try:
        return list(S.gpus() or [])
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError):
        return []


def _safe_query_gpus_or_none() -> list[dict[str, Any]] | None:
    """_safe_query_gpus with the failure kept distinct from an empty answer (None), for callers whose
    old inline try showed no figure at all when the tool raised."""
    try:
        return list(S.gpus() or [])
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError):
        return None


def _safe_total_system_memory_gb() -> float | None:
    """mem_gb()'s total without the exception: None when the RAM reading itself fails."""
    try:
        return float(mem_gb()[0])
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, subprocess.SubprocessError):
        return None


def _total_vram_and_ram_gb() -> float | None:
    """All GPUs' VRAM plus total RAM (the figure the family menu shows), or None when either reading
    fails - the old inline try's contract."""
    gpus = _safe_query_gpus_or_none()
    mem = _safe_total_system_memory_gb()
    if gpus is None or mem is None:
        return None
    try:
        return sum(float(g["vram_gb"]) for g in gpus if g.get("vram_gb")) + mem
    except (KeyError, TypeError, ValueError):
        return None


def _all_gpus_within_vram_limit(max_vram_gb: float) -> bool:
    """True when at least one GPU answered and every card with a VRAM figure is at most
    `max_vram_gb` (the Mantiq-S24 recommendation's test): no answer is False, as the old
    `cards and all(...)` read."""
    cards = [g for g in _safe_query_gpus() if g.get("vram_gb")]
    return bool(cards) and all(g["vram_gb"] <= max_vram_gb for g in cards)


def hip_unified_memory(g) -> bool:
    # gfx1151 is Strix Halo / Gorgon Halo, even when KFD/sysfs has no product name or reports
    # only a tiny firmware VRAM carve-out. This is independent of vram_gb.
    return g.get("arch") == "gfx1151" or bool(g.get("integrated")) or bool(
        re.search(r"Ryzen AI Max|Radeon(?:\s*\(TM\))?\s+80[4-6]\dS", g.get("name", ""), re.I))


def hip_reserve_mib(gpus) -> int:
    """The VRAM (MiB) an engine on these AMD GPUs leaves free on each: the desktop runs on them and allocates after
    the engine has filled its expert pool - 3072, but 1024 on a Linux APU (its pool is sized from the RAM it shares;
    Windows draws its desktop from the APU's carve-out too)."""
    if any(hip_unified_memory(g) for g in gpus) and not WIN:
        return 1024
    return 3072


def rocm_sdk() -> str | None:
    """TheRock's rocm-sdk (AMD's ROCm wheels for Windows): ROCM_VENV's, this .venv's, else the one on PATH."""
    venv = os.environ.get("ROCM_VENV")
    for c in (venv and str(Path(venv) / "Scripts" / "rocm-sdk.exe"), venv_tool("rocm-sdk"), shutil.which("rocm-sdk")):
        if c and Path(c).exists():
            return c
    return None


def rocm_devel_links(site: Path, repair: bool = True) -> tuple:
    """TheRock's device-library links (rocBLAS's / hipBLASLt's kernels for each GPU) in an expanded ROCm SDK, checked
    and repaired: `rocm-sdk init` hard-links each file of a rocm-sdk-device-<arch> wheel's .devel_links manifest into
    _rocm_sdk_devel, but tests its target as <dest folder>/../../.. unnormalized, and under a long install folder that
    path passes Windows' 260 characters: the link is skipped without a word and rocBLAS crashes on its first call
    (0xC0000005, #574). Here each target is normalized first, and an absent link is made from it (extended-length
    paths, so the long-path setting does not matter). -> (links made, [relpaths still absent]); (0, []) without an
    expanded SDK in `site`."""
    devel, made, absent = site / "_rocm_sdk_devel", 0, []
    if not devel.is_dir():
        return 0, []
    long = (lambda p: "\\\\?\\" + str(p)) if WIN else str
    for manifest in sorted((site / "_rocm_sdk_libraries" / ".devel_links").glob("*.json")):
        try:
            links = json.loads(manifest.read_text(encoding="utf-8")).get("links") or []
        except (OSError, ValueError):
            continue
        for link in links:
            rel, target = link.get("relpath"), link.get("target")
            if not rel or not target:
                continue
            dest = devel / rel
            if os.path.isfile(long(dest)):
                continue
            source = os.path.normpath(os.path.join(str(dest.parent), target))
            if repair and os.path.isfile(long(source)):
                try:
                    os.makedirs(long(dest.parent), exist_ok=True)
                    os.link(long(source), long(dest))
                    made += 1
                    continue
                except OSError:
                    pass
            absent.append(rel)
    return made, absent


def rocm_sdk_site(sdk: str) -> Path:
    """The site-packages of the environment a rocm-sdk(.exe) belongs to (<env>/Scripts/rocm-sdk.exe on Windows)."""
    env = Path(sdk).resolve().parent.parent
    return env / "Lib" / "site-packages" if WIN else next(iter(sorted(env.glob("lib/python*/site-packages"))), env)


def windows_rocm() -> tuple:
    """(ROCm's root, the folder of its DLLs) on Windows, or (None, None): ROCM_PATH, else TheRock's wheels, else AMD's
    HIP SDK for Windows (HIP_PATH, which its installer sets, else the newest in C:\\Program Files\\AMD\\ROCm)."""
    if os.environ.get("ROCM_PATH"):
        root = Path(os.environ["ROCM_PATH"]).resolve()
        return root, root / "bin"
    sdk = rocm_sdk()
    if sdk is not None:
        # the first `rocm-sdk init` unpacks the compiler, the headers and the libraries (about 3 GB, minutes) and links
        # the device wheels in; later ones only check. Before any `rocm-sdk path`: that would unpack it too, unseen and
        # within S.out's minute, and start over on every run (as llama.cpp's Windows CI does: init, then path)
        say("  AMD's ROCm SDK: rocm-sdk init (the first time it unpacks about 3 GB) ...")
        run([sdk, "init"], check=False)
        made, absent = rocm_devel_links(rocm_sdk_site(sdk))
        if made:
            say(f"  AMD's ROCm SDK: linked {made} GPU library file(s) rocm-sdk init had left out (a long folder path)")
        if absent:
            fail(f"AMD's ROCm SDK is missing {len(absent)} GPU library file(s) after rocm-sdk init (e.g. "
                 f"{absent[0]}): rocBLAS would crash on its first call",
                 f"install Mantiq in a shorter folder (e.g. C:\\Mantiq) and run {ME} there")
        def path(what):
            return (S.out([sdk, "path", what]).strip().splitlines() or [""])[-1].strip()
        root = path("--root")
        if root:
            return Path(root), Path(path("--bin") or Path(root) / "bin")
    base = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "AMD" / "ROCm"
    sdks = sorted(base.glob("[0-9]*"), key=lambda p: [int(x) for x in re.findall(r"\d+", p.name)], reverse=True)
    for root in ([Path(os.environ["HIP_PATH"])] if os.environ.get("HIP_PATH") else []) + sdks:
        if hip_clang(root) is not None:
            return root.resolve(), root.resolve() / "bin"
    return None, None


def rocm_devices_missing(archs) -> list:
    """Of these architectures, those whose library kernels (TheRock's rocm-sdk-device-<arch> wheel) are not in this
    .venv; [] for a ROCm SDK elsewhere (ROCM_PATH, ROCM_VENV, PATH: not checked)."""
    if os.environ.get("ROCM_PATH") or rocm_sdk() is None or rocm_sdk() != venv_tool("rocm-sdk"):
        return []
    from importlib import invalidate_caches, metadata
    invalidate_caches()
    missing = []
    for arch in dict.fromkeys(archs):
        try:
            metadata.version(f"rocm-sdk-device-{arch}")
        except metadata.PackageNotFoundError:
            missing.append(arch)
    return missing


def hip_info(bindir) -> str | None:
    """ROCm's hipInfo (on Windows: lists the GPUs as HIP numbers them, with their architecture)."""
    p = Path(bindir) / "hipInfo.exe" if bindir else None
    return str(p) if p and p.exists() else shutil.which("hipInfo")


def rocm_pip(archs) -> list:
    """pip's command that puts AMD's ROCm SDK for these GPUs into this Python (.venv): the compiler, the libraries and
    their kernels for each architecture."""
    devices = ",".join(f"device-{x}" for x in sorted(set(archs)))
    return [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--index-url", THEROCK_INDEX,
            f"rocm[libraries,devel,{devices}]=={THEROCK_VERSION}"]


def install_rocm(a, chosen) -> None:
    """Windows: AMD's ROCm SDK with the kernels for these GPUs into Mantiq's .venv (asked first; nothing goes outside
    this folder), else the command."""
    archs = sorted({g["arch"] for g in chosen})
    cmd = rocm_pip(archs)
    what = f"AMD's ROCm SDK for Windows with the kernels for {', '.join(archs)}"
    if getattr(a, "check", False) or sys.prefix == sys.base_prefix:
        fail(f"{what} is not installed", f"install it into Mantiq's Python environment: {cmdline(cmd)}"
             f" - then run {ME} again (or set ROCM_PATH / ROCM_VENV to a ROCm 7 that has one)")
    if ask(f"Install {what} ({THEROCK_VERSION}) into .venv now (pip, from repo.amd.com)?",
           ["y", "n"], "y", getattr(a, "yes", False)) != "y":
        fail("Mantiq's HIP engine is compiled with AMD's ROCm SDK", f"install it with: {cmdline(cmd)}")
    run(cmd)
    if windows_rocm()[0] is None:
        fail("pip installed AMD's ROCm SDK, but rocm-sdk does not answer", f"run {cmdline(cmd)} again and check its "
             "messages")


def check_hip_pc(a, installed=False, text_only=True) -> dict:
    if not WIN and (not sys.platform.startswith("linux") or S.is_wsl()):
        fail("Mantiq's experimental HIP backend runs on native Linux or Windows")
    vcvars = S.find_vcvars(cuda=False) if WIN else None
    if WIN and vcvars is None:      # (before ROCm's download: ROCm's clang needs its headers)
        fail("Visual Studio Build Tools (2022 or 2026) are needed: ROCm's compiler uses their headers and libraries",
             "winget install -e --id Microsoft.VisualStudio.2022.BuildTools --override \"--wait --passive --add "
             "Microsoft.VisualStudio.Workload.VCTools --includeRecommended\" - or "
             "https://visualstudio.microsoft.com/visual-cpp-build-tools/ with 'Desktop development with C++'")
    if vs_2026(vcvars):
        warn("only Visual Studio 2026's Build Tools were found - " + VS2026_HIP_HINT)
    root, bindir = windows_rocm() if WIN else (None, None)
    hipinfo = hip_info(bindir) if WIN else None
    found = S.amd_gpus(hipinfo) if WIN else S.amd_gpus()
    usable = [g for g in found if g["arch"] in HIP_ARCHS + HIP_ARCHS_UNVALIDATED + HIP_ARCHS_WAVE64]
    for g in found:
        say(f"    {gpu_label(g)} - " + ("can be used" if g in usable else "not supported by Mantiq's HIP build"))
    if not usable:
        fail("no supported AMD GPU found", "this port targets RX 7900 XT / XTX (gfx1100), RX 9070 / AI PRO R9700 "
             "(gfx1201), and Strix Halo / Gorgon Halo, Radeon 8050S / 8060S / 8065S (gfx1151); experimental, not "
             "validated: RX 6800 / 6900, Radeon PRO V620 / W6800 (gfx1030)")
    if WIN and hipinfo and all(g.get("source") == "registry" for g in found):
        warn(f"ROCm's hipInfo sees no AMD GPU (the list above is Windows'): the engine cannot start until it does - "
             f"update AMD's driver (AMD Software: Adrenalin Edition, https://www.amd.com/en/support), restart, and "
             f"check with {hipinfo}")
    elif WIN and len(found) > 1 and any(g.get("source") == "registry" for g in found):
        warn("these GPU numbers are Windows' order (ROCm's hipInfo was not found): HIP's own can differ")
    if a.gpus:
        # two or more cards split the layers (each caches the experts of its own portion); the larger card goes first, as it
        # takes the bigger first portion - the order measured on an R9700 + RX 7900 XT
        try:
            want = [int(x) for x in str(a.gpus).split(",") if x.strip()]
        except ValueError:
            fail(f"--gpus takes GPU numbers as --check shows them, e.g. --gpus 0,1, not {a.gpus!r}")
        if not 2 <= len(want) <= MAX_GPUS or len(set(want)) != len(want):
            fail("Mantiq's HIP port runs on one GPU or splits the model across two or more: --gpu 0, or --gpus 0,1,2,3")
        picked = [next((g for g in usable if g["index"] == i), None) for i in want]
        for i, g in zip(want, picked, strict=False):
            if g is None:
                fail(f"GPU {i} is not a supported AMD card")
        # A mixed pair puts the discrete GPU first and the unified-memory APU last.
        chosen = sorted(picked, key=lambda g: (hip_unified_memory(g), -g["vram_gb"]))
    else:
        one = next((g for g in usable if g["index"] == a.gpu), None) if a.gpu is not None else max(
            usable, key=lambda g: g["vram_gb"])
        if one is None:
            fail(f"GPU {a.gpu} is not a supported AMD card")
        chosen = [one]
    if WIN:
        # no ROCm SDK, or Mantiq's without the library kernels (rocm-sdk-device-<arch>) for a chosen GPU: offered once,
        # then checked again with ROCm there (its hipInfo numbers the GPUs as HIP does)
        missing = sorted({g["arch"] for g in chosen}) if root is None else rocm_devices_missing(g["arch"] for g in chosen)
        if missing and not installed and (root is None or not getattr(a, "check", False)):   # (--check: says so below)
            install_rocm(a, chosen)
            return check_hip_pc(a, installed=True)
        if root is None:
            fail("AMD's ROCm SDK for Windows was not found after its install", f"run {ME} again")
        if missing:
            warn(f"the ROCm SDK still has no library kernels for {', '.join(missing)} (rocm-sdk-device-...): hipBLAS "
                 f"fails on that GPU - {cmdline(rocm_pip(g['arch'] for g in chosen))}")
        if hip_clang(root) is None or not (list(root.glob("lib/hipblas*.lib")) or list(bindir.glob("hipblas*.dll"))):
            fail(f"ROCm's HIP compiler and hipBLAS are not in {root}",
                 f"install AMD's ROCm SDK into Mantiq's .venv: {cmdline(rocm_pip(g['arch'] for g in chosen))} - or set "
                 "ROCM_PATH to the root of a ROCm 7 for Windows")
        hipcc = next((p for p in (bindir / "hipcc.exe", root / "bin" / "hipcc.exe") if p.exists()), None)
        if hipcc is not None and tool_version(str(hipcc)) < (7, 0):
            fail("Mantiq's HIP port requires ROCm 7 or newer")
    else:
        root = Path(os.environ.get("ROCM_PATH") or "/opt/rocm")
        if not os.environ.get("ROCM_PATH") and not root.exists():
            # versioned installs without the /opt/rocm link (e.g. /opt/rocm-7.2.2): the newest one
            versions = sorted(Path("/opt").glob("rocm-[0-9]*"),
                              key=lambda p: [int(x) for x in re.findall(r"\d+", p.name)])
            if versions:
                root = versions[-1]
            elif (Path("/usr/bin/hipcc").exists() and hip_clang(Path("/usr")) is not None):
                root = Path("/usr")   # a distribution's own ROCm packages (Fedora's: /usr/lib64/rocm/llvm, lib64)
        root = root.resolve()
        clang = hip_clang(root)
        if (clang is None or clang.parent == root / "bin"
                or not any(list((root / d).glob("libhipblas.so*")) for d in ("lib", "lib64"))):
            fail("ROCm's HIP compiler and hipBLAS are required", "install ROCm 7, or set ROCM_PATH to its root")
        if tool_version(str(root / "bin/hipcc")) < (7, 0):
            fail("Mantiq's HIP port requires ROCm 7 or newer")
        if not shutil.which("c++"):
            fail("a C++ compiler is needed", "Ubuntu/Debian: sudo apt install build-essential")
    cpu, avx2, avx512 = S.cpu_info()
    if not avx2:
        fail(f"the CPU ({cpu}) needs AVX2 for the expert lane")
    total, avail = mem_gb()
    split = f"{len(chosen)} GPUs (layer split)" if len(chosen) > 1 else "one GPU"
    ok(f"using {' + '.join(gpu_label(g) for g in chosen)}; experimental HIP, {split}" +
       (", text only" if text_only else ""))
    ok(f"ROCm: {root}; CPU: {cpu} ({'AVX-512' if avx512 else 'AVX2'})")
    ok(f"RAM: {total:.0f} GB, {avail:.0f} GB available now")
    if any(hip_unified_memory(g) for g in chosen) and WIN:
        # Windows gives the APU's GPU a fixed carve-out, which it does not count as RAM: the engine sizes the pool
        # from it as on a discrete card (src/core/glm_fast_path.cu, fast_setup)
        vram = sum(g["vram_gb"] for g in chosen)
        ok(f"APU: {vram:.0f} GB of the memory is the GPU's (Windows' share for it): the engine fills it with experts "
           "and keeps the next ones in RAM")
        if vram < total:
            warn(f"the GPU has {vram:.0f} GB and Windows {total:.0f} GB: set Variable Graphics Memory higher (AMD "
                 "Software: Performance > Tuning, or the iGPU memory size in the BIOS), e.g. 96 GB on a 128 GB PC, "
                 "and restart - the experts on the GPU are the fastest")
        # Windows charges every allocation on the APU's GPU to its commit (RAM + page file), though the carve-out is
        # not RAM it counts (a Radeon 8065S: the free commit fell by each one): the engine fills the GPU's share, the
        # RAM holds Windows and the other programs, so the page file needs the GPU's share and the margin both
        # engines keep free for the others, max(8 GB, 10% of the RAM) - with less, experts stay off the GPU or the
        # other programs run out of memory while the model runs (the page file on a Windows APU)
        pf = S.page_file_gb()
        need_pf = math.ceil(vram + max(8.0, 0.1 * total))
        if pf is not None and pf < need_pf:
            warn(f"Windows' page file is {pf:.0f} GB: set it to at least {need_pf} GB ({need_pf * 1024} MB, with that "
                 f"much free disk). Windows charges all of the GPU's memory ({vram:.0f} GB, as HIP reports it) to its "
                 "commit (RAM + page file), so with a smaller one fewer experts fit on the GPU (slower answers) or "
                 "other programs run out of memory while the model runs - "
                 "System > About > Advanced system settings > Performance > Settings > Advanced > Virtual memory > "
                 "Change: a custom size (initial and maximum), then restart Windows")
        elif pf is not None:
            ok(f"page file {pf:.0f} GB: Windows' commit holds the GPU's {vram:.0f} GB beside the other programs")
    elif any(hip_unified_memory(g) for g in chosen):
        ok("APU / unified memory: the engine sizes the GPU expert pool from available system RAM")
    unvalidated = sorted({g["arch"] for g in chosen if g["arch"] in HIP_ARCHS_UNVALIDATED})
    if unvalidated:
        warn(f"{', '.join(unvalidated)} (RDNA 2) is experimental: it builds and has the portable kernels, but Mantiq has "
             "not been validated on such a card yet - please report how it goes in an issue "
             "(https://github.com/dahanco/mantiq/issues)")
    select_build_backend("hip")
    return {"backend": "hip", "gpus": chosen, "archs": sorted({g["arch"] for g in chosen}), "rocm": str(root),
            **({"rocm_bin": str(bindir)} if WIN else {})}


def check_metal_pc(a) -> dict:
    """The Metal backend's PC check: macOS on Apple Silicon (its GPU always does Metal), the Xcode command line tools'
    C++ compiler, CMake, RAM and free disk.  Nothing asks nvidia-smi."""
    if not apple_silicon():
        fail("Mantiq's Metal backend runs on macOS on Apple Silicon (an M-series Mac)",
             "other PCs: --backend cuda (NVIDIA) or --backend hip (AMD)")
    if a.gpus or a.gpu is not None:
        warn("--gpu / --gpus do not apply on a Mac: the one Apple GPU is used")
    problems = []
    gpu = metal_gpus()[0]
    total, avail = mem_gb()
    ok(f"using {gpu['name']} ({total:.0f} GB unified memory, about {gpu['vram_gb']:.0f} GB of it for the GPU); "
       "experimental Metal: text only, one conversation at a time")
    if total < 100:
        warn(f"the model is about 95-100 GB (Mantiq-S) and this Mac has {total:.0f} GB of unified memory: the routed experts "
             "stream from the SSD while it answers, so decode speed is limited by the SSD (an internal NVMe drive)")
    ok(f"RAM: {total:.0f} GB, {avail:.0f} GB available now")
    if not S.out(["xcode-select", "-p"]).strip() or not S.out(["xcrun", "--find", "clang++"]).strip():
        problems.append(("no C++ compiler (the Xcode command line tools)", "xcode-select --install"))
    else:
        ok("C++ compiler: " + (S.out(["xcrun", "clang++", "--version"]).splitlines() or ["clang++"])[0])
    sc = pick_cmake() or shutil.which("cmake")
    scv = tool_version(sc) if sc else (0, 0)
    if scv >= (3, 24):
        ok(f"CMake {scv[0]}.{scv[1]}")
    else:
        ok((f"CMake {scv[0]}.{scv[1]} is older than 3.24" if sc else "no CMake on PATH") +
           ": a current one goes into .venv in step 3 (pip)")
    ok(f"Python {sys.version.split()[0]} ({sys.prefix})")
    free = shutil.disk_usage(ROOT).free / 1e9
    if free < 5:
        problems.append((f"only {free:.0f} GB free disk in {ROOT}: the engine's build needs a few GB", "free some space"))
    else:
        ok(f"free disk: {free:.0f} GB here")
    if problems:
        say()
        for what, how in problems:
            say(f"  [X] {what}")
            say(f"      {how}")
        fail("something Mantiq needs is missing (above)", f"install it and run {ME} again - the script installs nothing system-wide")
    select_build_backend("metal")
    return {"backend": "metal", "gpus": [gpu]}


def check_cpu_pc(a) -> dict:
    """The CPU backend's PC check: a C++ compiler, CMake, RAM and free disk.  No GPU is asked for - mntq-cpu is the
    same engine as mntq-metal on ggml's CPU backend alone (GLM-5.3-Flash's GGUF quants; it drafts with the model's own
    MTP (NextN) block and reads pictures through mntq-vision, a CPU-only encoder - still no GPU)."""
    ok("the CPU engine (mntq-cpu): ggml's CPU backend alone, no GPU - GLM-5.3-Flash's GGUF quants, MTP drafting and "
       "images through the CPU image encoder (mntq-vision)")
    if a.gpus or a.gpu is not None:
        warn("--gpu / --gpus do not apply: the CPU engine uses no GPU")
    problems = []
    if WIN:
        if S.find_vcvars(cuda=False) is None:
            # a package that ships the compiled engine needs no compiler: --check must not fail for it (the engine
            # itself is looked for below, and every start skips the build when it is there)
            if (ROOT / "build-cpu" / "mntq-cpu.exe").exists():
                ok("C++ compiler: not needed (mntq-cpu is already compiled)")
            else:
                problems.append(("no Visual Studio C++ compiler (the Build Tools with 'Desktop development with C++')",
                                 "install the Visual Studio Build Tools, then run again"))
        else:
            ok("C++ compiler: Visual Studio's (found vcvars64.bat)")
    else:
        cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        if cxx is None:
            problems.append(("no C++ compiler", "install a C++ toolchain (g++ or clang++)"))
        else:
            ok("C++ compiler: " + (S.out([cxx, "--version"]).splitlines() or [cxx])[0])
    sc = pick_cmake() or shutil.which("cmake")
    scv = tool_version(sc) if sc else (0, 0)
    if scv >= (3, 24):
        ok(f"CMake {scv[0]}.{scv[1]}")
    else:
        ok((f"CMake {scv[0]}.{scv[1]} is older than 3.24" if sc else "no CMake on PATH") +
           ": a current one goes into .venv in step 3 (pip)")
    ok(f"Python {sys.version.split()[0]} ({sys.prefix})")
    total, avail = mem_gb()
    ok(f"RAM: {total:.0f} GB, {avail:.0f} GB available now")
    if total < 100:
        warn(f"the model is about 95-100 GB (Mantiq-S) and this PC has {total:.0f} GB of RAM: the routed experts stream "
             "from the SSD while it answers, so decode speed is limited by the SSD")
    free = shutil.disk_usage(ROOT).free / 1e9
    if free < 5:
        problems.append((f"only {free:.0f} GB free disk in {ROOT}: the engine's build needs a few GB", "free some space"))
    else:
        ok(f"free disk: {free:.0f} GB here")
    if problems:
        say()
        for what, how in problems:
            say(f"  [X] {what}")
            say(f"      {how}")
        fail("something Mantiq needs is missing (above)", f"install it and run {ME} again - the script installs nothing system-wide")
    select_build_backend("cpu")
    return {"backend": "cpu", "gpus": []}


def vulkan_loader() -> str | None:
    """This PC's Vulkan loader, or None.  The GPU's own driver installs vulkan-1.dll on Windows (NVIDIA, AMD and Intel
    each ship it); on Linux it is libvulkan.so.1, the loader package the driver's ICD plugs into."""
    if WIN:
        dll = Path(os.environ.get("SystemRoot") or r"C:\Windows") / "System32" / "vulkan-1.dll"
        return str(dll) if dll.exists() else None
    for p in ("/usr/lib/x86_64-linux-gnu/libvulkan.so.1", "/usr/lib64/libvulkan.so.1", "/usr/lib/libvulkan.so.1",
              "/usr/lib/aarch64-linux-gnu/libvulkan.so.1", "/usr/lib/i386-linux-gnu/libvulkan.so.1"):
        if Path(p).exists():
            return p
    return None


def vulkan_glslc(sdk: Path | None) -> Path | None:
    """The glslc that compiles ggml's Vulkan shaders: the SDK's bin/glslc (Bin\\glslc.exe on Windows), or the one on
    PATH when there is no SDK root."""
    if sdk:
        glslc = sdk / "Bin" / "glslc.exe" if WIN else sdk / "bin" / "glslc"
        if glslc.exists():
            return glslc
    found = shutil.which("glslc")
    return Path(found) if found else None


def check_vulkan_pc(a) -> dict:
    """The Vulkan backend's PC check: the GPU driver's Vulkan loader, a C++ compiler, CMake, RAM and free disk - and the
    Vulkan SDK when the engine has to be built (glslc compiles ggml's shaders).  No GPU of a particular make is asked
    for: mntq-vulkan is the same engine as mntq-cpu, on ggml's Vulkan backend, for a GPU with no CUDA (and no HIP) -
    text only, GLM-5.3-Flash's GGUF quants."""
    ok("the Vulkan engine (mntq-vulkan): ggml's Vulkan backend on this PC's GPU - text only, GLM-5.3-Flash's GGUF quants")
    if a.gpus or a.gpu is not None:
        warn("--gpu / --gpus do not apply: the Vulkan engine runs on the device ggml picks")
    problems = []
    engine = ROOT / "build-vulkan" / ("mntq-vulkan.exe" if WIN else "mntq-vulkan")
    loader = vulkan_loader()
    if loader is None:
        problems.append(("no Vulkan loader (the GPU's driver installs it)",
                         "install your GPU's current driver (NVIDIA, AMD or Intel: each one ships Vulkan), restart, "
                         f"and run {ME} again"))
    else:
        ok("Vulkan loader: " + loader)
    try:
        cards = [g["name"] for g in (S.gpus() or [])] or [g["name"] for g in (S.amd_gpus() or [])]
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError):  # noqa: BLE001 - no GPU tool answered: the loader is what the check needs
        cards = []
    if cards:
        ok("GPU: " + ", ".join(cards))
    if engine.exists():
        ok("Vulkan SDK: not needed (mntq-vulkan is already compiled)")
    else:
        sdk = vulkan_sdk()
        if vulkan_glslc(sdk) is None:
            problems.append(("no Vulkan SDK (glslc, the Vulkan headers and vulkan-1 are what the build needs)",
                             "install LunarG's SDK from https://vulkan.lunarg.com (its installer sets VULKAN_SDK), "
                             "then run again"))
        else:
            ok(f"Vulkan SDK: {sdk or 'glslc found on PATH'}")
    if WIN:
        if S.find_vcvars(cuda=False) is None:
            if engine.exists():                        # (a package that ships the compiled engine needs no compiler)
                ok("C++ compiler: not needed (mntq-vulkan is already compiled)")
            else:
                problems.append(("no Visual Studio C++ compiler (the Build Tools with 'Desktop development with C++')",
                                 "install the Visual Studio Build Tools, then run again"))
        else:
            ok("C++ compiler: Visual Studio's (found vcvars64.bat)")
    else:
        cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        if cxx is None:
            problems.append(("no C++ compiler", "install a C++ toolchain (g++ or clang++)"))
        else:
            ok("C++ compiler: " + (S.out([cxx, "--version"]).splitlines() or [cxx])[0])
    sc = pick_cmake() or shutil.which("cmake")
    scv = tool_version(sc) if sc else (0, 0)
    if scv >= (3, 24):
        ok(f"CMake {scv[0]}.{scv[1]}")
    else:
        ok((f"CMake {scv[0]}.{scv[1]} is older than 3.24" if sc else "no CMake on PATH") +
           ": a current one goes into .venv in step 3 (pip)")
    ok(f"Python {sys.version.split()[0]} ({sys.prefix})")
    total, avail = mem_gb()
    ok(f"RAM: {total:.0f} GB, {avail:.0f} GB available now")
    if total < 100:
        warn(f"the model is about 95-100 GB (Mantiq-S) and this PC has {total:.0f} GB of RAM: the routed experts stream "
             "from the SSD while it answers, so decode speed is limited by the SSD")
    free = shutil.disk_usage(ROOT).free / 1e9
    if free < 5:
        problems.append((f"only {free:.0f} GB free disk in {ROOT}: the engine's build needs a few GB", "free some space"))
    else:
        ok(f"free disk: {free:.0f} GB here")
    if problems:
        say()
        for what, how in problems:
            say(f"  [X] {what}")
            say(f"      {how}")
        fail("something Mantiq needs is missing (above)", f"install it and run {ME} again - the script installs nothing system-wide")
    select_build_backend("vulkan")
    return {"backend": "vulkan", "gpus": []}


# ------------------------------------------------------------------------------------------------ 1. the PC
def choose_gpus(a, found, min_cc: int = MIN_CC, family: str = "") -> list:
    """The GPUs the model runs on: --gpu / --gpus, else asked when several can share it (all of them recommended)."""
    byid = {g["index"]: g for g in found}
    usable = [g for g in found if int(g["arch"]) >= min_cc]
    if a.gpus or a.gpu is not None:
        try:
            want = [int(x) for x in str(a.gpus).split(",") if x.strip()] if a.gpus else [a.gpu]
        except ValueError:
            fail(f"--gpus takes GPU numbers as nvidia-smi numbers them, e.g. --gpus 0,1, not {a.gpus!r}")
        if not 1 <= len(want) <= MAX_GPUS or len(set(want)) != len(want):
            fail(f"Mantiq runs on one GPU or splits the model's layers across up to {MAX_GPUS}: --gpu 0, or "
                 "--gpus 0,1,2,3 (each number once)")
        for i in want:
            if i not in byid or int(byid[i]["arch"]) < min_cc:
                fail(f"GPU {i} cannot be used" + ("" if i in byid else " (not found)"),
                     "use one of: " + ", ".join(str(g["index"]) for g in usable))
        return [byid[i] for i in want]
    if not usable:
        fail("none of the GPUs can run this model",
             f"it needs an NVIDIA GPU of compute capability {min_cc / 10:.1f} or newer (" +
             ("V100 and newer; Pascal - Tesla P40 / P100, GTX 10 - is experimental)" if min_cc < 80 else
              "RTX 30 / A100 and newer)"))
    best = sorted(usable, key=lambda g: (-round(g["vram_gb"]), g["index"]))
    if len(best) == 1:
        return best
    opts = ([best[:MAX_GPUS]] if len(best) > 2 else []) + [best[:2], best[:1]]
    labels = []
    for gs in opts:
        if len(gs) > 2:
            labels.append(f"all {len(gs)} together: GPUs " + ", ".join(str(g["index"]) for g in gs) +
                          f" ({sum(g['vram_gb'] for g in gs):.0f} GB of VRAM)")
        elif len(gs) == 2:
            labels.append(f"{gpu_label(gs[0])} + {gpu_label(gs[1])} together")
        else:
            labels.append(f"{gpu_label(gs[0])} only")
    intro = (["MiniMax-M3.1-Flash runs best on all of them: the GPUs share the layers (or split them in groups where",
              "that measures faster), and the more VRAM, the fewer experts the CPU computes."]
             if family == "minimax" else
             ["DeepSeek-V4.1-Flash runs best on all of them: pairs of equal GPUs split each of their layers (tensor",
              "parallel), the pairs take the layers in turn, and the more VRAM, the fewer experts the CPU computes."]
             if min_cc >= DS4_MIN_CC else
             ["Mantiq can run on one GPU, or split the model's layers across several: each then caches the experts "
              "of its", "own layers, so together they hold more of them (V100s: ~50 tok/s benchmark on two, ~24 "
              "on one)."])
    pick = choose("Which GPUs?", intro,
                  [(label, "recommended" if i == 0 else None, None) for i, label in enumerate(labels)], 0,
                  a.yes or a.check,
                  ["(--gpus picks any others, e.g. --gpus 0,2,5; a model with a draft block drafts tokens on two GPUs "
                   "or more)"] if len(best) > 2 and S.UI is None else [])   # (the plain setup's; not on the screen)
    return opts[pick]


def oomd_active() -> bool:
    """Linux: systemd-oomd runs (stock Ubuntu 22.04 and newer; it ends a session's whole scope when its memory pressure
    stays over 50% for 20 s - a long load's page-cache reclaim can do that, #497)."""
    if WIN or not sys.platform.startswith("linux"):
        return False
    return S.out(["systemctl", "is-active", "systemd-oomd"]).strip() == "active"


def check_pc(a, family: str = "glm", gguf: bool = False, ds4_quant: str = "exl3") -> dict:
    step(1, "checking this PC")
    ds4 = family == "deepseek"
    mm3 = family == "minimax"
    if mm3 and a.backend == "hip" and not gguf:   # (as GLM's EXL3 quants on AMD: experimental)
        warn(f"{MM3}'s EXL3 quant on AMD is experimental: its kernels pass their tests on AMD GPUs, but the whole "
             f"model has not been run on one yet - Mantiq's GGUF quants (--model minimax-mntq-xs / minimax-mntq-s) are the tested "
             "way there")
    if mm3 and WIN and not MM3_ALL_PLATFORMS:
        fail(f"{MM3}'s engine (mntq-mm3) runs on Linux only for now (its Windows build is on the way)",
             f"set it up on a Linux PC with an NVIDIA GPU ({mm3_gpus()})")
    if a.backend == "hip":
        if ds4 and not gguf:   # (as GLM's and MiniMax's EXL3 quants on AMD: experimental)
            warn(f"{DS4}'s EXL3 quants on AMD are experimental: their kernels pass their tests on AMD GPUs, but the "
                 f"whole model has not been measured on one - Mantiq's GGUF quants (--model deepseek-mntq-s / "
                 "deepseek-mntq-xs) are the tested way there")
        return check_hip_pc(a, text_only=not mm3)
    if a.backend == "metal":
        if family not in ("glm", "qwen"):
            fail(f"Mantiq's Metal engine runs GLM-5.3-Flash and Qwen3.5/3.6-MoE only (no Metal engine for {ds4 and DS4 or mm3 and MM3})",
                 "other models: an NVIDIA or AMD GPU (--backend cuda / --backend hip)")
        return check_metal_pc(a)
    if a.backend == "cpu":
        if family not in ("glm", "qwen"):
            fail(f"Mantiq's CPU engine runs GLM-5.3-Flash and Qwen3.5/3.6-MoE only (no CPU engine for {ds4 and DS4 or mm3 and MM3})",
                 "other models: an NVIDIA or AMD GPU (--backend cuda / --backend hip)")
        return check_cpu_pc(a)
    if a.backend == "vulkan":
        if family not in ("glm", "qwen"):
            fail(f"Mantiq's Vulkan engine runs GLM-5.3-Flash and Qwen3.5/3.6-MoE only (no Vulkan engine for {ds4 and DS4 or mm3 and MM3})",
                 "other models: an NVIDIA or AMD GPU (--backend cuda / --backend hip)")
        return check_vulkan_pc(a)
    if ds4 and not gguf and S.ARM:
        # the EXL3 quant's expert kernels are x86 (AVX2/AVX-512): this CPU has neither
        fail(f"{DS4}'s EXL3 quants need the x86 expert kernels (AVX2/AVX-512), which this ARM CPU does not have",
             f"set up one of Mantiq's GGUF quants instead: {ME} --setup --model deepseek-mntq-s (or deepseek-mntq-xs)")
    if not (WIN or sys.platform.startswith("linux")):
        fail("Mantiq runs on Linux and Windows (and on Apple Silicon: --backend metal)",
             "the engine needs an NVIDIA GPU and CUDA")
    min_cc = ((DS4_GGUF_MIN_CC if gguf else DS4_MIN_CC) if ds4 else (MM3_GGUF_MIN_CC if gguf else mm3_min_cc()) if mm3
              else QWEN_MIN_CC if family == "qwen" else MIN_CC)
    if WIN:
        warn("Windows support is new (experimental): Mantiq is developed and measured on Linux - tell us how it runs")
    if S.is_wsl():
        warn("this is WSL2, which Mantiq does not support: WSL2's driver pins only about 1 GB of "
             "RAM for the GPU, and Mantiq's RAM tier pins tens of GB. Use a native Linux install.")
    found = S.gpus()
    if not found:
        fail("no NVIDIA GPU found (nvidia-smi did not answer)",
             ("install the NVIDIA driver (https://www.nvidia.com/drivers)" if WIN else
              "install the NVIDIA driver (Ubuntu: sudo ubuntu-drivers install)") + f", restart, and run {ME} again")
    say("  NVIDIA GPUs:")
    for g in found:
        say(f"    {gpu_label(g)} - " + ("can be used" if int(g["arch"]) >= max(min_cc, VALIDATED_CC) else
                                       "can be used (Pascal: experimental)" if int(g["arch"]) >= min_cc else
                                       f"too old (this model needs compute capability {min_cc / 10:.1f} or newer)"))
    chosen = choose_gpus(a, found, min_cc, family)
    archs = sorted({int(g["arch"]) for g in chosen})
    vram = sum(g["vram_gb"] for g in chosen)
    ok("using " + " + ".join(gpu_label(g) for g in chosen) +
       (f": the model's layers are split across the {len(chosen)}" if len(chosen) > 1 else ""))
    if any(g.get("unified_memory") for g in chosen):
        say("  the GPU's memory is the system's RAM: the engine fills it with the most-used experts and leaves the "
            "rest to the RAM tier and the SSD, so the free RAM at the start is what the pool can take")
    if vram < 23 and not ds4 and not mm3 and family != "qwen":
        say(f"  {vram:.0f} GB of VRAM in total: the engine fills it with the most-used experts and serves the rest from "
            "RAM and the SSD - give it a try (more VRAM is faster; tell us your speed)")
    if min(archs) < VALIDATED_CC:
        warn("Pascal (compute capability 6.x) is experimental: the engine builds for it with its portable kernels "
             "(the prompt attention on the F32 cores) and caches global loads in L1 there, but Mantiq has not been "
             "validated on such a card yet - tell us how it goes in an issue")
    problems = []                                      # (what is wrong, how to fix it): all of them at once

    nvcc, nv = find_nvcc(archs, a.nvcc)
    lo, hi = nvcc_range(archs)
    want = f"CUDA {lo[0]}.{lo[1]} or newer" + (
        f" but older than {hi[0]}.0 (CUDA 13 dropped Volta and Pascal)" if hi else "")
    if nvcc is None:
        problems.append((f"the CUDA toolkit (nvcc) is not installed; these GPUs need {want}", toolkit_hint(archs)))
    elif nv is None:
        problems.append((f"{nvcc} does not say its version (nvcc --version)", "pass the toolkit's nvcc with --nvcc"))
    elif nv < lo or (hi is not None and nv >= hi):
        problems.append((f"nvcc {nv[0]}.{nv[1]} ({nvcc}) cannot build for these GPUs; they need {want}",
                         toolkit_hint(archs) + " (toolkits can be installed side by side: the newest that fits is "
                                                "used, or pass one with --nvcc)"))
    else:
        ok(f"CUDA toolkit {nv[0]}.{nv[1]}: {nvcc}")

    drv = min(S.driver_major(g) for g in chosen)
    need_drv = 580 if nv and nv >= (13, 0) else 525
    if drv < need_drv:
        problems.append((f"the NVIDIA driver {chosen[0]['driver']} is too old: {need_drv} or newer is needed",
                         ("" if WIN else "Ubuntu: sudo ubuntu-drivers install, then restart; or ") +
                         "https://www.nvidia.com/drivers"))
    else:
        ok(f"NVIDIA driver {chosen[0]['driver']}")

    if WIN:
        vcvars = S.find_vcvars(nvcc=nvcc)
        if vcvars is None:
            problems.append(("the C++ compiler (Visual Studio Build Tools, 'Desktop development with C++') is "
                             "not installed", "https://visualstudio.microsoft.com/visual-cpp-build-tools/ - in the "
                             "installer tick 'Desktop development with C++' (CUDA 12.x needs 2019 or 2022; "
                             + ("CUDA 12.x does not take 2026 - install 2022 alongside it, or use CUDA 13.2+"
                                if nv and nv < (13, 2) else "2026 works with CUDA 13.2 and newer") + ")"))
        else:
            ok(f"C++ compiler: Visual Studio Build Tools ({vcvars})")
    elif a.host_compiler:
        if shutil.which(a.host_compiler) is None:
            problems.append((f"--host-compiler {a.host_compiler} is not installed",
                             f"Ubuntu/Debian: sudo apt-get install -y {Path(a.host_compiler).name}"))
        else:
            ok(f"C++ compiler for nvcc: {a.host_compiler}")
    elif shutil.which("g++") is None:
        problems.append(("the C++ compiler (g++) is not installed", "Ubuntu/Debian: sudo apt-get install -y build-essential"))
    else:
        ok("C++ compiler: " + (S.out(["g++", "--version"]).splitlines() or ["g++"])[0])

    sc = pick_cmake() or shutil.which("cmake")
    scv = tool_version(sc) if sc else (0, 0)
    if scv >= (3, 24):
        ok(f"CMake {scv[0]}.{scv[1]}")
    else:
        ok((f"CMake {scv[0]}.{scv[1]} is older than 3.24" if sc else "no CMake on PATH") +
           ": a current one goes into .venv in step 3 (pip)")
    ok(f"Python {sys.version.split()[0]} ({sys.prefix})")

    total, avail = mem_gb()
    msg = f"RAM: {total:.0f} GB, {avail:.0f} GB available now"
    if ds4:   # (below DS4_MEMORY_GB the engine reads the experts RAM cannot hold from the SSD: --mmap-experts auto)
        if gguf:   # (a GGUF's: VRAM first, the rest read in place - RAM through the page cache, then the SSD;
            # --mmap-experts off copies them into RAM)
            ok(msg + f"; with {vram:.0f} GB of VRAM the most-used experts sit in VRAM, the others in RAM and on the "
                     "SSD (more RAM is faster)")
        elif vram + total < DS4_EXL3.get(ds4_quant, DS4_EXL3["exl3"])["memory_gb"]:
            q = DS4_EXL3.get(ds4_quant, DS4_EXL3["exl3"])
            warn(f"{msg}; with {vram:.0f} GB of VRAM that is below the ~{q['memory_gb']} GB that hold all of {DS4}'s "
                 f"{q['weights_gb']} GB of weights at {q['bits']} bits, so the experts that do not fit are read from the "
                 "model's files on the SSD, much slower (2.9 bits, one RTX 3090 and 64 GB measured: prompts ~50 "
                 "tokens/s, answers ~4-5 tokens/s). More GPUs (--gpus) or RAM make it faster")
        else:
            ok(msg + f"; with {vram:.0f} GB of VRAM that holds {DS4} at {DS4_EXL3.get(ds4_quant, DS4_EXL3['exl3'])['bits']} bits")
        if len(chosen) % 2 or len({round(g["vram_gb"]) for g in chosen}) > 1:
            ok("tensor parallel pairs equal GPUs: a GPU without an equal neighbour runs its layers alone")
    else:
        ok(msg + ("" if total >= 60 else " - it runs with 32 GB; more RAM keeps more experts close and is faster"))
    pf = S.page_file_gb()
    need_pf = int(vram + 8.999)   # the card's memory and the pinned RAM tier are both charged to RAM + page file
    if pf is not None and pf < need_pf:
        warn(f"Windows' page file is {pf:.0f} GB; set it to at least {need_pf} GB. Under Windows every allocation on "
             f"the graphics card ({vram:.0f} GB here) and the engine's pinned RAM tier are both charged to RAM + page "
             f"file, so with {pf:.0f} GB the RAM tier stays about {need_pf - pf:.0f} GB short of your free RAM and "
             "those experts are read from the SSD (issue #20: 2.4-4.1 -> 8.4-11 tokens/s on an RTX 5090). \"System "
             f"managed\" can stay small (8 GB on a 128 GB PC): set a custom size of {need_pf} GB or more - System > "
             "About > Advanced system settings > Performance > Advanced > Virtual memory - and restart")
    if oomd_active() and (ds4 or mm3 or total >= 128):
        warn("systemd-oomd is running: while a large RAM tier loads (the page cache reclaimed for minutes), it can "
             "end the terminal's whole session - Mantiq, the setup's own tuning - with nothing in dmesg (issue #497: "
             "~200 GB of DeepSeek experts on stock Ubuntu 22.04, 'systemd-oomd killed ... processes' in the journal). "
             "Stop it for the run (sudo systemctl stop systemd-oomd) or exempt your session.")
    cpu, avx2, avx512 = S.cpu_info()
    if S.ARM:
        ok(f"CPU: {cpu} (ARM64, {os.cpu_count()} threads; the expert kernels use ggml-cpu's NEON paths)")
    elif not avx2:
        warn(f"the CPU ({cpu}) has no AVX2: the engine runs, its CPU expert lane on ggml's own kernels (slower; "
             "on 2x Xeon E5-2660 v2 it still added ~15% to 4-GPU decode). MNTQ_GLM_CPU_LANE=0 turns it off")
    else:
        ok(f"CPU: {cpu} ({'AVX-512' if avx512 else 'AVX2'}, {os.cpu_count()} threads)")

    if problems:
        say()
        for what, how in problems:
            say(f"  [X]  {what}")
            say(f"       {how}")
        fail("something Mantiq needs is missing (above)",
             f"install it and run {ME} again - this script installs nothing system-wide")
    select_build_backend("cuda")
    return {"backend": "cuda", "gpus": chosen, "archs": archs, "nvcc": nvcc,
            "vcvars": str(vcvars) if WIN else None}


def p2p_pairs(indices: list) -> dict:
    """Which pairs of these GPUs (nvidia-smi's numbers) read each other's memory directly: {"0-1": "OK", "0-2": "NS",
    ...} from `nvidia-smi topo -p2p r` ({} when it says nothing)."""
    txt = re.sub(r"\x1b\[[0-9;]*m", "", S.out(["nvidia-smi", "topo", "-p2p", "r"]) or "")   # (its header is underlined)
    cols, rows = [], {}
    for line in txt.splitlines():
        t = line.split()
        if t and all(re.fullmatch(r"GPU\d+", x) for x in t):
            cols = [int(x[3:]) for x in t]
        elif t and cols and re.fullmatch(r"GPU\d+", t[0]) and len(t) > len(cols):
            rows[int(t[0][3:])] = dict(zip(cols, t[1:len(cols) + 1], strict=False))
    sel = sorted(set(indices))
    return {f"{i}-{j}": rows[i][j] for n, i in enumerate(sel) for j in sel[n + 1:] if j in rows.get(i, {})}


def gpu_env(cfg: dict) -> dict:
    """What a measured setting depends on beyond the hardware key (#419): the NVIDIA driver, the config's GPUs' PCI
    places and, on a split, which pairs of them read each other's memory directly - a P2P driver changes the last
    without any change to the config, and the CPU lane's split tuned before it halved the decode.  {} where nvidia-smi
    says nothing (AMD, no GPU): nothing to compare."""
    if cfg.get("backend") == "hip":
        return {}
    found = {g["index"]: g for g in S.gpus() or []}
    sel = [found[i] for i in cfg.get("gpu") or [] if i in found]
    if not sel:
        return {}
    out = {"driver": sel[0].get("driver") or "?", "pci": ",".join(g.get("pci") or "?" for g in sel)}
    if len(sel) > 1:
        out["p2p"] = p2p_pairs([g["index"] for g in sel])
    return out


def gpu_env_changes(was: dict, now: dict) -> list:
    """What differs between a measurement's gpu_env and this PC's: ["driver 595.58 -> 615.71", ...].  A part either
    side does not know (an older record, nvidia-smi silent once) is no change."""
    out = []
    for k, what in (("driver", "driver"), ("pci", "GPU slots"), ("p2p", "P2P")):
        a, b = (was or {}).get(k), (now or {}).get(k)
        if not a or not b or a == "?" or b == "?" or a == b:
            continue
        if k == "p2p":
            a, b = (" ".join(f"{p}:{s}" for p, s in sorted(x.items())) for x in (a, b))
            if a == b:
                continue
        out.append(f"{what} {a} -> {b}")
    return out


def hip_gpu_report(rocm: Path, bindir=None) -> str:
    """Static AMD details, with KFD's HIP indices/architectures even when no SMI tool is installed.

    Keep the SMI JSON in its own device order: its DRM indices need not match KFD's HIP indices.
    This also retains driver/VRAM fields across the different versions of the two tools.
    On Windows: ROCm's hipInfo (HIP's indices), else Windows' display adapters.
    """
    import platform
    if WIN:
        exe = hip_info(bindir or rocm / "bin")
        gpus = S.amd_gpus(exe)
        lines = [("hipInfo" if exe else "Windows' display adapters (no hipInfo)") + " (HIP GPU indices):"]
        lines += [f"{gpu_label(g)}; driver {g.get('driver', '?')}" for g in gpus] or ["no AMD GPUs found"]
        lines.append(f"Windows {platform.version()}")
        return "\n".join(lines)
    gpus = S.amd_gpus()
    lines = ["KFD topology (HIP GPU indices):"]
    lines += [f"{gpu_label(g)}; driver {g.get('driver', 'amdgpu')}" for g in gpus]
    if not gpus:
        lines.append("no AMD GPUs found in KFD topology")
    try:
        driver = Path("/sys/module/amdgpu/version").read_text().strip()
    except OSError:
        driver = ""
    lines.append(f"amdgpu driver: {driver or 'in-tree'}, kernel {platform.release()}")
    for name, args in (("rocm-smi", ["--showproductname", "--showmeminfo", "vram", "--showdriverversion", "--json"]),
                       ("amd-smi", ["static", "--json"])):
        exe = shutil.which(name)
        if not exe and (rocm / "bin" / name).is_file():
            exe = str(rocm / "bin" / name)
        if not exe:
            continue
        try:
            data = json.loads(S.out([exe, *args]))
        except ValueError:
            continue
        if isinstance(data, (dict, list)) and data:
            lines += [f"\n{name} (tool GPU indices):", json.dumps(data, indent=2)]
            break
    else:
        lines.append("rocm-smi / amd-smi unavailable or did not answer; using KFD topology")
    return "\n".join(lines)


def rocm_report(rocm: Path) -> str:
    """ROCm's install version file first, then hipcc; reporting never requires the compiler."""
    version = ""
    for name in ("version", "version-dev"):
        try:
            version = (rocm / ".info" / name).read_text().strip()
        except OSError:
            continue
        if version:
            break
    if not version:
        hipcc = next((p for p in (rocm / "bin/hipcc", rocm / "bin/hipcc.exe") if p.is_file()), None)
        if hipcc is not None:
            version = S.out([str(hipcc), "--version"]).strip()
    return f"path {rocm}\nversion {version or 'unknown (ROCm version file / hipcc unavailable)'}"


# ------------------------------------------------------------------------------------------------ MiniMax-M3.1-Flash
def mm3_min_cc() -> int:
    """The GPUs mntq-mm3's setup takes: DeepSeek's EXL3 reach (MM3_MIN_CC, V100 on) once MM3_ALL_PLATFORMS is on;
    until then RTX 30 / A100 or newer (MM3_MIN_CC_NOW), or - for testing, opt-in - from the compute capability
    MNTQ_MM3_MIN_CC names (70: V100 on - the engine's portable kernels before sm_80)."""
    if MM3_ALL_PLATFORMS:
        return MM3_MIN_CC
    v = os.environ.get(MM3_TEST_CC_ENV, "").strip()
    if v.isdigit() and 70 <= int(v) < MM3_MIN_CC_NOW:
        warn(f"{MM3_TEST_CC_ENV}={v}: GPUs before RTX 30 / A100 are taken for testing - {MM3}'s engine has not been "
             "validated on them")
        return int(v)
    return MM3_MIN_CC_NOW


def mm3_gpus() -> str:
    """The NVIDIA GPUs the setup offers MiniMax on, in words."""
    return "V100 / RTX 20 or newer" if MM3_ALL_PLATFORMS else "RTX 30 / A100 or newer"


def apu_kind(gpus: list) -> str | None:
    """"win" / "linux" when the GPUs include a unified-memory APU (hip_unified_memory: Strix Halo) on Windows / Linux,
    else None.  Windows gives it a fixed carve-out (its VRAM) beside the RAM it counts; Linux's engine draws the GPU's
    memory from the RAM, so there VRAM and RAM are one memory."""
    if not any(hip_unified_memory(g) for g in gpus or []):
        return None
    return "win" if WIN else "linux"

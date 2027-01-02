"""Runtime for Mantiq: calibrations (calibrate_*, speed_calibration*, the first-start hardware
calibration), the config writers, bench, report, and the server lifecycle (server_command,
run_server, after_server).

Extracted verbatim from the monolithic mntq.py; depends on every module below it in
mantiq_core (constants, utils, builder, hardware, downloader).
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

from .builder import *  # noqa: F401,F403
from .constants import *  # noqa: F401,F403
from .downloader import *  # noqa: F401,F403
from .hardware import *  # noqa: F401,F403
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
    '_sync_build_globals', '_total_vram_and_ram_gb', 'add_dense_model', 'add_profile',
    'after_server', 'annotations', 'apple_silicon', 'apu_kind',
    'arch_setting', 'argparse', 'ask', 'ask_text',
    'atomic_write_json', 'base_template', 'bench', 'bench_chat',
    'bench_decode_mean', 'bench_exe', 'bench_gen_line', 'bench_reply',
    'build_step', 'built_backend', 'busy_gpus', 'cached_generator',
    'calibrate_config', 'calibrate_ds4_config', 'check_cpu_pc', 'check_hip_pc',
    'check_metal_pc', 'check_parallel', 'check_pc', 'check_sha256',
    'check_vulkan_pc', 'choose', 'choose_context', 'choose_ds4_quant',
    'choose_gpus', 'choose_mm3_quant', 'cmake_steps', 'cmdline',
    'compile_engine', 'compile_engine_cpu', 'compile_engine_hip', 'compile_engine_metal',
    'compile_engine_vulkan', 'compile_vision', 'config_family', 'configs',
    'configs_by_name', 'context_label', 'copy_hip_dlls', 'ctypes',
    'cuda_lib_dirs', 'curl_drops_auth', 'dataclass', 'delete_model_now',
    'dense_draft_for', 'disk_of', 'download_dir', 'drafter_file',
    'drafter_step', 'drafting_choice', 'ds4_abl_engram_gb', 'ds4_abl_engram_step',
    'ds4_abl_engram_there', 'ds4_abl_recommended', 'ds4_dir', 'ds4_drafter_model',
    'ds4_drafter_step', 'ds4_earlier', 'ds4_gguf_model', 'ds4_kv_gb',
    'ds4_link_engram', 'ds4_memory_gb', 'ds4_mntq_drafter_model', 'ds4_mntq_published',
    'ds4_model', 'ds4_model_step', 'ds4_own_table', 'ds4_pack_has_vision',
    'ds4_pack_step', 'ds4_quant_drafter', 'ds4_recommended_context', 'ds4_seed_profile',
    'ds4_shards', 'ds4_share_step', 'ds4_shared_tables', 'ds4_table_dupes',
    'ds4_table_homes', 'ds4_tier_files', 'ds4_trim_files', 'ds4_tuned',
    'ds4_unused', 'ds4_upgrade_drop', 'ds4_upgrade_from', 'ds4_upgrade_note',
    'ds4_upgrade_wanted', 'ds4_vision_blocker', 'ds4_vision_dir', 'ds4_vision_model',
    'ds4_vision_step', 'end_pid', 'engine_built', 'engine_name',
    'exe_for_target', 'existing', 'exl3_folder_family', 'exl3_folder_files',
    'exl3_pack_step', 'external_server_command', 'extract_flag_int', 'extract_flag_str',
    'fail', 'fetch', 'fetch_files', 'file_incomplete',
    'file_url', 'find_nvcc', 'first_start_hardware_calibration', 'fix_config_names',
    'flag_value', 'folder_sampling', 'free_port', 'get_build_paths',
    'ggml_engine_label', 'ggml_expert_profile', 'gguf_has_mtp', 'gguf_has_tensor',
    'gguf_head', 'gguf_metadata', 'gguf_quant_name', 'gguf_sampling',
    'gguf_shards', 'gguf_tensor', 'glm_expert_profile', 'glm_files',
    'glm_model_name', 'glm_pack_home', 'glm_sampling', 'glm_shard_dir',
    'gpu_env', 'gpu_env_changes', 'gpu_label', 'hardware_key',
    'hf_name', 'hf_token', 'hf_url', 'hip_clang',
    'hip_gpu_report', 'hip_info', 'hip_reserve_mib', 'hip_toolchain',
    'hip_unified_memory', 'import_catalog', 'import_model', 'importlib',
    'incomplete', 'install_rocm', 'is_exl3', 'is_ggml_engine',
    'json', 'keep_args', 'keep_drafting', 'keep_profile',
    'last_line', 'linked_downloads', 'llama_server_exe', 'load_calibrations',
    'local_first', 'local_shards', 'math', 'mem_gb',
    'metal_gpus', 'migrate_glm_pack', 'migrate_glm_profile', 'missing_packages',
    'mm3_companions_step', 'mm3_context_limit', 'mm3_context_notes', 'mm3_dir',
    'mm3_gguf_entry', 'mm3_gguf_model_step', 'mm3_gguf_published', 'mm3_gpus',
    'mm3_kv_format', 'mm3_kv_gb', 'mm3_kv_vram_gb', 'mm3_memory_gb',
    'mm3_min_cc', 'mm3_model_step', 'mm3_models', 'mm3_own_dir',
    'mm3_own_step', 'mm3_pack_has_vision', 'mm3_pack_step', 'mm3_recommended_context',
    'mntq_version', 'model_file_stem', 'model_files_missing', 'model_step',
    'mtp_shard', 'mtp_sidecar', 'mtp_source', 'needs_prefill_calibration',
    'needs_speed_calibration', 'nvcc_candidates', 'nvcc_range', 'offer_download',
    'ok', 'old_names', 'oomd_active', 'opens_browser',
    'opens_dashboard', 'os', 'own_sampling', 'own_template',
    'p2p_pairs', 'pack_expert_count', 'pack_index_files', 'pack_source',
    'pack_stale', 'pack_step', 'parallel_of', 'parse_env',
    'path_unquoted', 'pick_cmake', 'pick_nvcc', 'platform',
    'port_holders', 'port_is_free', 'prefill_calibration', 'prefill_tips',
    'present_menu', 'profile_dims', 'profile_experts', 'put_template',
    'q4lite_exe', 'quant_of', 'qwen4_ple_gguf', 'qwen4_trunk_complete',
    'qwen_decode_rate', 'qwen_dir', 'qwen_draft_calibration', 'qwen_entry',
    'qwen_expert_profile', 'qwen_kv_gb', 'qwen_model_step', 'qwen_moe_dir',
    'qwen_moe_entry', 'qwen_moe_key', 'qwen_moe_model', 'qwen_moe_model_step',
    'qwen_moe_pack_mtp', 'qwen_moe_pack_step', 'qwen_pack_step', 'qwen_recommended_context',
    'qwen_vision_model', 'qwen_vision_step', 're', 'read_json',
    'recommended_context', 'refresh_engine', 'refresh_qwen_profiles', 'rename_programs',
    'report', 'rocm_devel_links', 'rocm_devices_missing', 'rocm_pip',
    'rocm_report', 'rocm_sdk', 'rocm_sdk_site', 'rotational',
    'run', 'run_server', 'safetensors_short', 'saved_calibration',
    'say', 'select_build_backend', 'serve_no_model', 'serve_on_screen',
    'server_command', 'set_arg', 'setup_screen', 'sha256_checked',
    'sha256_ok', 'shard_names', 'shard_set', 'share_file',
    'shell_join', 'shlex', 'shutil', 'signal',
    'skip_start_calibrations', 'socket', 'speed_calibration', 'speed_calibration_ds4',
    'speed_lines', 'stale_tuning', 'stamp_pack', 'start',
    'start_llama', 'step', 'stop_signals', 'struct',
    'subprocess', 'sys', 'tempfile', 'time',
    'tool_version', 'toolchain_for', 'toolkit_hint', 'toolkit_root_defs',
    'tools_step', 'tp_keepable', 'unattended_start', 'venv_tool',
    'vision_encoder_ready', 'vision_step', 'vs_2026', 'vs_env',
    'vulkan_glslc', 'vulkan_loader', 'vulkan_sdk', 'warn',
    'windows_rocm', 'write_config', 'write_config_ds4', 'write_config_mm3',
    'write_config_qwen', 'write_config_qwen_moe', 'write_expert_profile', 'write_run_script',
    'zfs_arc_gb',
]

def write_run_script(cfg_path: Path, port: int) -> Path:
    """run-<config>.sh (.bat): this config's start through mntq.py - plain text in a terminal as before, on the screen
    itself with --screen (its loading and dashboard), else (no terminal: a service) the server's text as it prints."""
    # a portable package carries its own Python (python/python.exe, or python/bin/python3 elsewhere): its start
    # scripts must use that one, not the Python that happened to write them (a target PC may not have it)
    interp = next((p for p in (ROOT / "python" / "python.exe", ROOT / "python" / "bin" / "python3") if p.exists()),
                  Path(sys.executable))
    cmd = [str(interp), str(HERE / "mntq.py"), "--config", str(cfg_path), "--port", str(port)]
    if WIN:
        script = ROOT / f"run-{cfg_path.stem}.bat"
        script.write_text(f'@echo off\r\nrem starts the Mantiq dashboard and API (written by mntq.py; {ME} does '
                          f'the same)\r\ncd /d "{ROOT}" || exit /b 1\r\n{cmdline(cmd)} %*\r\n', encoding="utf-8")
        return script
    script = ROOT / f"run-{cfg_path.stem}.sh"
    script.write_text("#!/bin/sh\n# starts the Mantiq dashboard and API (written by mntq.py; ./mntq.sh does the "
                      "same)\ncd " + shlex.quote(str(ROOT)) + " || exit 1\nexec " + shlex.join(cmd) + ' "$@"\n',
                      encoding="utf-8")
    script.chmod(0o755)
    return script


def write_config(a, pc, meta, pack: Path, quant: str, ctx: int, models: Path, vision: dict | None,
                 choice: tuple | None = None, dflash: Path | None = None, gguf: Path | None = None,
                 shards_dir: Path | None = None) -> Path:
    step(8, "the configuration and the start script")
    port = a.port or 7711
    metal = is_ggml_engine(pc.get("backend"))   # a ggml engine: ggml reads the GGUF files itself
    # --expert-cache auto: the expert pool takes the VRAM left free less the reserve (--vram-reserve-mib, 500 MiB) and
    # is checked again once written; a number set by hand caps it at that many experts (a setup again keeps it)
    # --expert-cache-per-layer is NOT passed here: it makes `slots_ / n_layers` leave a remainder, so the pool is
    # never 100% full and the startup residency snapshot (`d.host_res`) desyncs from the live cache - the CPU pool
    # and the GPU hit kernel then both compute the same expert and the layer sums it twice.  Measured on Qwopus
    # 35B-A3B (40x256, 2130 slots): coherent output at 100% full, a single repeated token whenever it is below.
    # --expert-cache-evict is NOT passed here either: it lets the live cache drop an expert the snapshot still
    # calls resident, which is the same desync (it stayed safe only because no eviction actually fired).
    # --prefill auto (as Strata's setup writes it): the engine picks its prompt chunk - the largest its expert pool
    # can lend, up to 8192; a number (`32768`) sets the chunk itself
    cfg = {"exe": str(EXE), "args": ["--glm-pack", str(pack), "--max-context", str(ctx), "--expert-cache", "auto",
                                     "--prefill", "auto", "--kv-streaming", KV_STREAMING],
           "cwd": str(ROOT),
           "tokenizer": str(pack / "tokenizer"), "model_name": MODEL_NAME, "gpu": [g["index"] for g in pc["gpus"]],
           "sampling": glm_sampling(choice, quant), "reasoning_effort": EFFORT,
           "lib_dirs": meta.get("lib_dirs") or [], "port": port}
    if MODELS.get(quant, {}).get("kv") and not metal:   # a quant with its own KV format (GLM Mantiq-XS: int8)
        cfg["args"] += ["--kv", MODELS[quant]["kv"]]
    # the expert profile both engines read and write, kept inside the pack (<pack>/expert-profile.bin, as a qwen35moe
    # pack's and DeepSeek's are): --expert-profile names it and --expert-profile-save rewrites it after each request -
    # the ggml engines read {save, profile} and the CUDA one the same, so a start reads back what the last request
    # learned.  glm_expert_profile seeds a pack with no profile of its own from the shipped family ranking
    # (models_cfg/expert-profile-glm.bin) when it is of this pack's geometry; a pack it does not fit (a pruned model -
    # RCO-152E keeps 152 a layer) starts from an empty interleaved one and learns this PC's routing, because the engine
    # refuses a profile of another size.
    prof = glm_expert_profile(pack)
    if metal:                      # ggml reads the GGUF files itself: no pack to load, no expert cache / prefill / KV streaming
        # its pack is the same one the CUDA / HIP engine loads (models_cfg/packs/<model>): the tokenizer the server
        # reads, and this profile - seeded from the pack's own routing table and rewritten after each request, so a
        # start reads back what the last request learned.  ggml_expert_profile replaces a file that is only its header
        # (24 bytes), which the engine would otherwise rewrite as an empty order after every request
        prof = ggml_expert_profile(gguf, pack / "expert-profile.bin") or prof
        cfg["args"] = ["--gguf", str(gguf), "--max-context", str(ctx),
                       "--expert-profile", str(prof), "--expert-profile-save", str(prof)]
        cfg["backend"] = pc.get("backend")
    else:                          # the CUDA/HIP engine reads and writes the same learned profile
        cfg["args"] += ["--expert-profile", str(prof), "--expert-profile-save", str(prof)]
    if dflash is not None:                         # DFlash2 drafts instead of the MTP block (the engine loads no MTP)
        cfg["args"] += ["--dflash", str(dflash)]
    env = parse_env(a.env)
    if shards_dir is not None and not metal:
        # the pack the CUDA/HIP engine loads (--glm-pack) sits beside the other models' packs under models_cfg/packs,
        # while the GGUF files it indexes stay in their own folder (the user's, or Mantiq's models folder).  The engine
        # reads those shards from the folder this names (src/core/glm_model.cu, pack_shard_dir: STRATA_GLM_SHARD_DIR over
        # its pack/.. default); written as MNTQ_GLM_SHARD_DIR and both names go to the engine's process (#686).
        env["MNTQ_GLM_SHARD_DIR"] = str(shards_dir)
    if pc.get("backend") == "hip":
        cfg["backend"] = "hip"
        # Leave space for the Linux desktop. The engine sizes its prompt chunk from
        # the available prompt-memory budget; forcing 256 here severely slows HIP.
        hip_env = {"STRATA_GLM_RESERVE_MB": str(hip_reserve_mib(pc["gpus"])), "STRATA_GLM_RAM_HEADROOM_GB": "16"}
        gpus = pc["gpus"]
        if len(gpus) == 1:
            hip_env["STRATA_GLM_SPLIT"] = "0"   # two or more cards: the engine picks the split (and drafts with MTP)
        # Larger prompt sub-batches feed the matrix cores much better (7900 XT: ~250 -> ~410 tok/s); they need
        # a bigger prompt budget, borrowed from the expert pool only while a prompt runs.
        if any(hip_unified_memory(g) for g in gpus):
            if len(gpus) > 1:
                # Pin the first part's RAM tier before the APU measures the shared memory left.
                hip_env["STRATA_GLM_PARALLEL_LOAD"] = "0"
            total_ram, _ = mem_gb()
            if WIN:     # Windows counts the GPU's carve-out apart from its RAM, and its desktop runs on that GPU
                total_ram += sum(g.get("vram_gb", 0) for g in gpus)
            hip_env.update({"STRATA_GLM_PREFILL_SUB": "1024",
                            "STRATA_GLM_PREFILL_MB": "6144" if total_ram >= 96 else "4096"})
        elif min(g.get("vram_gb", 0) for g in gpus) >= 20:
            hip_env.update({"STRATA_GLM_PREFILL_SUB": "1024", "STRATA_GLM_PREFILL_MB": "4096"})
        # Pass every available version per architecture: the engine's existing header guard selects the
        # table matching each card and its installed hipBLASLt, or keeps plain hipBLAS when none matches.
        # A version can have more than one table (<version>.txt, then <version>-b.txt, ...: builds of one hipBLASLt
        # version that number their solutions differently); the engine takes, per shape, the first one its build
        # accepts, so each version's own file comes first.
        tables = []
        for arch in dict.fromkeys(g.get("arch", "") for g in gpus):
            found = sorted((ROOT / "tools" / "hip").glob(f"{arch}-glm-hipblaslt-*.txt"),
                           key=lambda p: (p.stem.split("-")[3], p.stem))
            tables.extend(str(path) for path in found)
        if tables:
            # the OS's path-list separator: a ':' would also split a Windows drive letter (C:\...)
            hip_env["STRATA_HIPBLASLT_TUNING"] = os.pathsep.join(tables)
        env = {**hip_env, **env}
    if env:
        cfg["env"] = env
    suffix = {"hip": "-hip", "metal": "-metal", "cpu": "-cpu", "vulkan": "-vulkan"}.get(
        pc.get("backend"), "")
    # the config lives beside the other models' (models_cfg), as Qwen's and the models of the user's own do, and is
    # named after the model: the GGUF file's own name (glm_model_name), else the quant's short id (an EXL3 folder)
    cfg_path = ROOT / "models_cfg" / f"mntq-{glm_model_name(gguf) or quant.lower()}{suffix}.json"
    old_cfg = read_json(cfg_path)
    # the server's own settings from the config before (the address it listens on, its API key, ...): kept, as the
    # DeepSeek, MiniMax and Qwen setups keep them - a GLM setup run again dropped them; --host / --api-key given now win
    for k in ("host", "api_key", "cors_origins", "mcp_servers"):
        if old_cfg.get(k) is not None:
            cfg[k] = old_cfg[k]
    if a.host:
        cfg["host"] = a.host
    if a.api_key:
        cfg["api_key"] = a.api_key
    if vision:
        cfg["vision"] = vision
    cfg["log"] = str(ROOT / f"{cfg_path.stem}.log")   # (the logs sit beside mntq.py, as the other models' configs do)
    local = choice[1] if choice and choice[0] == "local" else None   # (choose_model's answer)
    if cfg_path.exists():
        old = old_cfg.get("args") or []
        kept = keep_args(old, cfg["args"],
                         ("--expert-cache", "--vram-reserve-mib", "--vram-reserve-later-mib", "--prefill",
                          "--parallel", "--expert-profile-save", "--expert-profile-save-every", "--kv-streaming",
                          "--kv-resident"))
        kept += keep_profile(old, cfg["args"])
        if kept:
            ok("kept from the config before: " + ", ".join(kept))
    if getattr(a, "parallel", None) and not metal:      # (Metal: one conversation)
        set_arg(cfg["args"], "--parallel", a.parallel)
    if getattr(a, "vram_reserve_mib", None) is not None and not metal:   # given now: written, and a later setup keeps it
        set_arg(cfg["args"], "--vram-reserve-mib", a.vram_reserve_mib)
        ok(f"VRAM kept free beside the expert pool: {a.vram_reserve_mib} MiB (--vram-reserve-mib)")
    for line in prefill_tips(cfg["args"], mem_gb()[0], len(pc["gpus"])):
        ok(line)
    gguf_dir = local.parent if local else Path(a.gguf_dir).expanduser().resolve() if a.gguf_dir else None
    cfg["installer"] = {"models_dir": str(models), "quant": quant, "gguf": str(local) if local else None,
                        "gguf_dir": str(gguf_dir) if gguf_dir else None, "draft": "dflash2" if dflash else "mtp",
                        **({"model_dir": str(choice[1])} if choice and choice[0] == "exl3" else {}),
                        "written": time.strftime("%Y-%m-%d %H:%M")}
    if cfg_path.exists():                              # a setup again: the budget the user set stays (GLM's 8192 else)
        before = read_json(cfg_path)
        if before.get("thinking_budget") is not None:
            cfg["thinking_budget"] = before["thinking_budget"]
            if (before.get("installer") or {}).get("thinking_budget_set"):
                cfg["installer"]["thinking_budget_set"] = True
    if Q.thinking_budget_for(cfg) is not None:         # (the default 8192; a config still at the old 32768 migrates)
        cfg["thinking_budget"] = Q.thinking_budget_for(cfg)
    cal = saved_calibration(cfg, any_context=True)     # tuned on this PC for this model (and context) before
    if cal is not None:
        tuned = CAL.apply(cfg.get("env") or {}, cal.get("settings") or {})
        tuned.update(env)                              # (an --env given now wins)
        if tuned:
            cfg["env"] = tuned
        if cal.get("gpu_env"):                         # (where it was measured: stale_tuning at a start compares)
            cfg["installer"]["tuned_on"] = cal["gpu_env"]
        ok("the settings tuned for this PC earlier are used" + (f" ({cal['date']})" if cal.get("date") else "") +
           (": " + ", ".join(f"{k}={v}" for k, v in cal["settings"].items()) if cal.get("settings") else ""))
        if cal.get("context"):
            ok(f"(tuned at context {cal['context']}: {ME} --calibrate tunes this context too)")
    cfg_path.parent.mkdir(parents=True, exist_ok=True)   # (models_cfg: a first setup on a machine that has none yet)
    atomic_write_json(cfg_path, N.env_out(cfg))
    ok(f"config: {cfg_path}")
    ok(f"start script: {write_run_script(cfg_path, port)}")
    return cfg_path


def prefill_tips(args: list, ram: float, gpus: int = 2) -> list:
    """Strata's --prefill recommendations for a split (one GPU's auto already takes up to 32768): text only, nothing in
    the config changes."""
    prefill = args[args.index("--prefill") + 1] if "--prefill" in args[:-1] else None
    if gpus < 2:
        return []
    if prefill is not None and prefill.isdigit() and int(prefill) > 8192 and ram < PREFILL_RISK_RAM_GB:
        return [f"warning: --prefill {prefill} on {ram:.0f} GB of RAM: on a split, 32768-token chunks read prompts "
                "slower than --prefill auto with little RAM (two V100s, 30 GB: 551 against 709 tok/s); they paid off "
                "(+21-35%) with 96 GB in community benchmarks"]
    if prefill == "auto" and ram >= PREFILL_BIG_RAM_GB:
        return [f"tip: with {ram:.0f} GB of RAM, --prefill 32768 in the config's args read prompts 21-35% faster in "
                "community benchmarks; not set, nothing changes"]
    return []


def hardware_key(cfg: dict) -> str:
    """What a calibration is valid for: these GPUs, this CPU and RAM, the model (its quant), the context, text or
    images (the context's KV cache and the image encoder take VRAM from the expert pool)."""
    found = {g["index"]: g for g in S.gpus() or []}
    sel = [found.get(i) or {} for i in cfg.get("gpu") or []]
    a = cfg.get("args") or []
    ctx = a[a.index("--max-context") + 1] if "--max-context" in a[:-1] else "?"
    inst = cfg.get("installer") or {}
    quant = inst.get("quant") or cfg.get("model_name", "?")
    if inst.get("ds4_quant"):   # (DeepSeek's quants: each its own tuning)
        quant = f"{quant}/{inst['ds4_quant']}"
    return "|".join([" + ".join(g.get("name", "?") for g in sel) or "?",
                     f"{sum(g.get('vram_gb', 0) for g in sel):.0f}GB", S.cpu_info()[0], f"{S.ram_gb():.0f}GB", quant,
                     str(ctx), "images" if cfg.get("vision") else "text"] + (["dflash2"] if "--dflash" in a else []))


def load_calibrations() -> dict:
    try:
        return json.loads(CAL_STORE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def saved_calibration(cfg: dict, any_context=False) -> dict | None:
    """The settings an earlier tuning found for this PC, model and context, if any (CUDA only, as the tuning).
    any_context: else the ones tuned at the nearest other context, with that context in "context" - the CPU lane's
    split depends on the PC far more than on the context, and a setup for another context used to drop them (#57: the
    engine's own settings, half the speed on a two-socket DDR3 PC)."""
    if cfg.get("backend") == "hip" or is_ggml_engine(cfg.get("backend")):
        return None
    store, key = load_calibrations(), hardware_key(cfg)
    now = None

    def current(v):                                    # (one measured under another driver or P2P layout: stale, #419)
        nonlocal now
        if not isinstance(v, dict) or not v.get("gpu_env"):
            return True
        now = gpu_env(cfg) if now is None else now
        return not gpu_env_changes(v["gpu_env"], now)
    if key in store or not any_context:
        v = store.get(key)
        return v if v is None or current(v) else None
    want = key.split("|")
    best, best_d = None, None
    for k, v in store.items():
        have = k.split("|")
        if len(have) != len(want) or have[:5] != want[:5] or have[6:] != want[6:]:
            continue
        try:
            d = abs(math.log(int(have[5]) / int(want[5])))
        except (ValueError, ZeroDivisionError):
            continue
        if isinstance(v, dict) and (best_d is None or d < best_d) and current(v):
            best, best_d = dict(v, context=int(have[5])), d
    return best


def stale_tuning(cfg: dict) -> str | None:
    """The CPU lane's tuned settings in the config's env (CAL.KEYS: setup's calibration, or one kept by hand) left out
    when the driver, the GPUs' slots or their P2P layout changed since they were measured (#419: a P2P driver installed
    later made a split's STRATA_GLM_PCIE_SHARE=0.25 pin the wrong experts - 25 tok/s instead of 40), so the engine
    measures again at its start.  `cfg` is changed in place; the message, or None (nothing changed).  Settings without
    a record of where they were measured (an older config) get this PC's now, so the next change is seen."""
    env = cfg.get("env") or {}
    keys = [k for k in CAL.KEYS if k in env]
    if not keys:
        return None
    now = gpu_env(cfg)
    if not now:
        return None
    inst = cfg.setdefault("installer", {})
    was = inst.get("tuned_on")
    if not was:
        inst["tuned_on"] = now
        return ""
    diff = gpu_env_changes(was, now)
    if not diff:
        return None
    dropped = ", ".join(f"{N.shown(k)}={env[k]}" for k in keys)
    rest = {k: v for k, v in env.items() if k not in keys}
    if rest:
        cfg["env"] = rest
    else:
        cfg.pop("env", None)
    inst.pop("tuned_on", None)
    return (f"{dropped} was measured on this PC before a change ({'; '.join(diff)}): left out, so the engine "
            f"measures it again at its start ({ME} --calibrate tunes it again)")


def first_start_hardware_calibration(cfg_path: Path, cfg: dict, a=None) -> bool:
    """First-start hardware calibration for Mantiq's CUDA / HIP engine (GLM and Qwen).

    Runs once per config before `serve/server.py` starts the engine.  The default (`safe`) mode is non-disruptive:
    it inspects this PC's GPU VRAM/unified-memory, RAM, CPU and driver, chooses conservative defaults only for flags
    the user did not set, and records `installer.hardware_calibration`.  It does not load the model again.  Set
    `MNTQ_FIRST_START_CALIBRATION=measure` to also run the existing measured `calibrate_config` once (MTP/prefill/
    CPU-lane calibration where supported), or `MNTQ_FIRST_START_CALIBRATION=0` / `--no-speed-calibration` to skip.
    Existing explicit `--expert-cache`, `--vram-reserve-mib`, `--prompt-window`, `--prefill`, `--prompt-cache`,
    `--prompt-cache-ram` and `--mtp-max-t` values are not overridden.  Returns True when it changed/ran calibration.
    """
    if getattr(a, "no_speed_calibration", False):
        return False
    if os.environ.get("MNTQ_FIRST_START_CALIBRATION", "").lower() in ("0", "off", "no", "false"):
        return False
    inst = cfg.setdefault("installer", {})
    if inst.get("hardware_calibration"):
        return False
    # The flags below are the CUDA / HIP engine's alone.  DeepSeek (mntq-ds4) and MiniMax (mntq-mm3) have their own
    # engines and spell prompt chunking differently (--prefill-chunk, --chunk; their calibration sets it), and the
    # ggml builds read the GGUF files themselves: none of them takes --prefill or the expert-cache flags.
    backend = cfg.get("backend") or "cuda"
    if config_family(cfg) not in ("glm", "qwen") or is_ggml_engine(backend):
        return False

    args = list(cfg.get("args") or [])
    found = {g["index"]: g for g in S.gpus() or []}
    selected = [found.get(i) or {} for i in (cfg.get("gpu") or [0])]
    ram_gb = float(S.ram_gb() or 0.0)
    try:
        cpu_name = S.cpu_info()[0]
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
        cpu_name = "?"
    vram_gb = sum(float(g.get("vram_gb") or 0.0) for g in selected)
    unified_memory = any(bool(g.get("unified_memory")) for g in selected)

    profile = {
        "hardware_key": hardware_key(cfg),
        "gpu_env": gpu_env(cfg),
        "backend": backend,
        "gpus": selected,
        "gpu_count": len(selected),
        "vram_gb": vram_gb,
        "unified_memory": unified_memory,
        "ram_gb": ram_gb,
        "cpu_count": os.cpu_count() or 0,
        "cpu": cpu_name,
    }

    applied = {}

    def has(flag: str) -> bool:
        return flag in args[:-1]

    def add_if_missing(flag: str, value, key: str) -> None:
        if has(flag):
            return
        set_arg(args, flag, value)
        applied[key] = str(value)

    # Hardware-fit default: keep 500 MiB free beside the expert pool in all cases (the engine's own default
    # and the launcher's Windows floor) - a larger reserve starved the auto expert cache to 0 slots on
    # heavy quants / 8 GB cards and refused --spec.
    if not has("--vram-reserve-mib"):
        reserve_mib = 500
        add_if_missing("--vram-reserve-mib", reserve_mib, "vram_reserve_mib")
    if not has("--expert-cache"):
        add_if_missing("--expert-cache", "auto", "expert_cache")
    if not has("--prompt-window"):
        add_if_missing("--prompt-window", 8, "prompt_window")
    if not has("--prefill"):
        add_if_missing("--prefill", "auto", "prefill")
    if not has("--prompt-cache"):
        add_if_missing("--prompt-cache", 16, "prompt_cache")
    if not has("--prompt-cache-ram"):
        prompt_cache_ram_mib = 512 if ram_gb and ram_gb < 8 else \
            min(4096, max(1024, int(ram_gb * 1024 * 0.125))) if ram_gb else 2048
        add_if_missing("--prompt-cache-ram", prompt_cache_ram_mib, "prompt_cache_ram_mib")
    if not has("--mtp-max-t"):
        add_if_missing("--mtp-max-t", 2, "mtp_max_t")

    cfg["args"] = args
    mode = os.environ.get("MNTQ_FIRST_START_CALIBRATION", "safe").lower()
    record = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "version": mntq_version(),
        "mode": mode,
        "measured": False,
        "profile": profile,
        "applied": applied,
    }
    inst["hardware_calibration"] = record
    atomic_write_json(cfg_path, N.env_out(cfg))

    if mode in ("measure", "full", "speed", "calibrate"):
        try:
            record["measured"] = bool(calibrate_config(cfg_path))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, subprocess.SubprocessError, struct.error) as e:  # calibration must never make first start impossible
            record["measure_error"] = str(e)[:300]
            warn(f"first-start measured calibration did not finish ({e}); keeping safe hardware defaults")
        # calibrate_config rewrites cfg; retain our hardware record if it did not preserve it.
        now = read_json(cfg_path)
        now.setdefault("installer", {}).setdefault("hardware_calibration", record)["measured"] = record["measured"]
        if "measure_error" in record:
            now["installer"]["hardware_calibration"]["measure_error"] = record["measure_error"]
        atomic_write_json(cfg_path, N.env_out(now))

    return True


def busy_gpus(cfg: dict) -> list:
    """The config's GPUs with more than 1 GiB of VRAM in use (another engine on them): [(index, MiB)]."""
    try:
        txt = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    used = {}
    for line in txt.splitlines():
        i, _, m = line.partition(",")
        try:
            used[int(i)] = int(float(m))
        except ValueError:
            pass
    return [(i, used[i]) for i in cfg.get("gpu") or [] if used.get(i, 0) > 1024]


def calibrate_config(cfg_path: Path) -> bool:
    """Tune the CPU lane on this PC (tools/calibrate_glm.py): the result goes into the config's env and into
    CAL_STORE for this PC, model and context (a setup again applies it)."""
    cfg = read_json(cfg_path)
    if config_family(cfg) == "deepseek":
        return calibrate_ds4_config(cfg_path)
    if config_family(cfg) == "minimax":   # (mntq-mm3 sizes its CPU lane by this PC's cores and its pools by its memory:
        #  what it reads prompts with is measured - the prefill calibration)
        return prefill_calibration(cfg_path, "asked for")
    if config_family(cfg) == "qwen":      # (the Qwen path sizes its CPU pool and its prompt chunks itself; what can be
        #  measured is its drafter - MTP when the model's pack carries one, and prompt lookup alone needs no measuring)
        model = qwen_moe_model(cfg)
        if model and qwen_moe_pack_mtp(cfg) is None:
            ok(f"{QWEN_MOE_MODELS[model]['shown']} drafts with the engine's prompt lookup alone (--suffix-draft): "
               "nothing to measure")
            return True
        return bool(qwen_draft_calibration(cfg_path) is not None)
    if cfg.get("backend") == "hip":
        warn("the tuning measures the CUDA engine's CPU lane (NVIDIA GPUs): the HIP port keeps its own settings")
        return False
    if cfg.get("backend") == "metal":
        warn("the tuning measures the CUDA engine's CPU lane: it does not apply to the Metal engine")
        return False
    if cfg.get("backend") == "cpu":
        warn("the tuning measures the CUDA engine's CPU lane: it does not apply to the CPU engine")
        return False
    if cfg.get("backend") == "vulkan":
        warn("the tuning measures the CUDA engine's CPU lane: it does not apply to the Vulkan engine")
        return False
    busy = busy_gpus(cfg)
    if busy:
        warn("the tuning needs the GPU(s) to itself: " + ", ".join(f"GPU {i} has {m} MiB in use" for i, m in busy) +
             " (a model server still running?) - stop it, then run ./mntq.sh --calibrate")
        return False
    say()
    say("  Tuning Mantiq for this PC: the output speed is measured with a few splits of the work between the CPU and")
    say("  the PCIe link, and with fewer and more CPU threads. It takes about 10-15 minutes (the model loads first);")
    say("  the PC is busy meanwhile.")
    log = cfg.get("log")
    since = os.path.getsize(log) if log and os.path.isfile(log) else 0
    try:
        res = CAL.run(cfg, say=say)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, subprocess.SubprocessError, struct.error) as e:                             # never stops a setup: the engine's own choices stay
        warn(f"the tuning did not finish ({e}): the engine's own settings stay")
        why = CAL.engine_error(log, since)
        if why:
            say(f"       the engine said: {why}")
        return False
    env = CAL.apply(cfg.get("env") or {}, res["settings"])
    if env:
        cfg["env"] = env
    else:
        cfg.pop("env", None)
    ge = gpu_env(cfg)                                  # (where it was measured: a driver or P2P change re-measures, #419)
    if ge:
        cfg.setdefault("installer", {})["tuned_on"] = ge
    atomic_write_json(cfg_path, N.env_out(cfg))
    store = load_calibrations()
    store[hardware_key(cfg)] = {"settings": res["settings"], "tok_s": res["report"].get("tok_s"),
                                "date": time.strftime("%Y-%m-%d"), **({"gpu_env": ge} if ge else {})}
    try:
        CAL_STORE.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(CAL_STORE, store)
    except OSError as e:
        warn(f"could not save {CAL_STORE} ({e}): {cfg_path.name} has the settings, a setup again does not")
    speed = f" ({res['report']['tok_s']} tok/s)" if res["report"].get("tok_s") else ""
    if res["settings"]:
        ok("tuned for this PC: " + ", ".join(f"{k}={v}" for k, v in res["settings"].items()) + speed)
    else:
        ok("tuned for this PC: the engine's own settings are already the fastest here" + speed)
    return True


def ds4_tuned(chosen: dict) -> str:
    """A DeepSeek calibration's settings as the engine arguments they are ("--tp 8, the engine's own CPU threads")."""
    return ", ".join(f"{k} {v}" if v is not None else f"the engine's own {k[2:].replace('-', ' ')}"
                     for k, v in chosen.items())


def calibrate_ds4_config(cfg_path: Path) -> bool:
    """Tune mntq-ds4 on this PC (tools/calibrate_ds4_tp.py): --tp and --cpu-threads go into the config's args and
    into CAL_STORE for this PC, quant and context (a setup again applies them where the config before had none)."""
    cfg = read_json(cfg_path)
    busy = busy_gpus(cfg)
    if busy:
        warn("the tuning needs the GPU(s) to itself: " + ", ".join(f"GPU {i} has {m} MiB in use" for i, m in busy) +
             " (a model server still running?) - stop it, then run ./mntq.sh --calibrate")
        return False
    found = {g["index"]: g for g in S.gpus() or []}
    vram = [found[i]["vram_gb"] for i in cfg.get("gpu") or [] if i in found]
    n_tp = len(CAL4.tp_candidates(vram)) or 1
    say()
    say(f"  Tuning {DS4} for this PC: the output speed with each tensor parallel grouping of the GPUs that differs")
    say(f"  ({n_tp} here) and with fewer CPU threads. Every setting is a start of the model of its own, so it takes")
    say(f"  about {6 * (n_tp + 1)}-{10 * (n_tp + 3)} minutes; the PC is busy meanwhile.")   # (9 GPUs: 7-8 starts, 6-12 min each)
    log = cfg.get("log")
    since = os.path.getsize(log) if log and os.path.isfile(log) else 0
    try:
        res = CAL4.run(cfg, vram, say=say)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, subprocess.SubprocessError, struct.error) as e:                             # the config stays as it was
        warn(f"the tuning did not finish ({e}): the config's settings stay")
        why = CAL.engine_error(log, since)
        if why:
            say(f"       the engine said: {why}")
        return False
    cfg["args"] = CAL4.apply(cfg.get("args") or [], res["args"])
    cfg.setdefault("installer", {})["calibration"] = {"date": time.strftime("%Y-%m-%d %H:%M"), **res["report"]}
    atomic_write_json(cfg_path, cfg)
    store = load_calibrations()
    ge = gpu_env(cfg)                                  # (a driver or P2P change: not offered again by a setup, #419)
    store[hardware_key(cfg)] = {"args": res["args"], "tok_s": res["report"].get("tok_s"),
                                "prompt_tok_s": res["report"].get("prompt_tok_s"), "date": time.strftime("%Y-%m-%d"),
                                **({"gpu_env": ge} if ge else {})}
    try:
        CAL_STORE.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(CAL_STORE, store)
    except OSError as e:
        warn(f"could not save {CAL_STORE} ({e}): {cfg_path.name} has the settings, a setup again does not")
    r = res["report"]
    speed = f" ({r['tok_s']} tok/s answering, the config's own {r['own_tok_s']})" if r.get("tok_s") else ""
    groups = r.get("effective_tp")
    effective = "/".join(map(str, groups)) if groups is not None else "unknown"
    ok(f"tuned for this PC: {ds4_tuned(res['args'])}; effective TP per GPU: {effective}{speed}")
    return True


def drafter_file(cfg: dict) -> Path | None:
    """The DFlash2 drafter this config drafts with (--dflash), else the one a setup downloaded into its models folder
    when it is there; None: no drafter on this PC."""
    args = cfg.get("args") or []
    if "--dflash" in args[:-1]:
        return Path(args[args.index("--dflash") + 1])
    models = (cfg.get("installer") or {}).get("models_dir")
    f = Path(models) / "GLM-5.3-Flash-DFlash2" / DFLASH["file"] if models else None
    return f if f is not None and f.is_file() else None


def unattended_start(a) -> str | None:
    """Why this start has nobody to wait for it, else None: --yes, no terminal on stdin (a service, a pipe), or a
    systemd unit (INVOCATION_ID / NOTIFY_SOCKET).  An unattended start never runs a calibration by itself: it loads the
    model two more times, and a service manager that kills the start after its timeout would repeat that forever (#690)."""
    if getattr(a, "yes", False):
        return "--yes"
    if os.environ.get("INVOCATION_ID") or os.environ.get("NOTIFY_SOCKET"):
        return "started by systemd"
    try:
        if not sys.stdin.isatty():
            return "no terminal"
    except (AttributeError, ValueError, OSError):      # (stdin closed or replaced)
        return "no terminal"
    return None


def skip_start_calibrations(cfg_path: Path, cfg: dict, why: str) -> None:
    """The one line an unattended start prints instead of measuring: what is skipped, and the command to run later."""
    todo = []
    if needs_prefill_calibration(cfg):
        todo.append(("prefill calibration", "--calibrate"))
    if needs_speed_calibration(cfg):
        todo.append(("speed calibration", "--speed-calibration"))
    if todo:
        say("  Calibration skipped on this start (" + why + "): the model starts with its default settings. Run it once "
            "when you can wait for it: " + "; ".join(f"{ME} --config {cfg_path} {flag} --no-start ({name})"
                                                      for name, flag in todo))


def needs_speed_calibration(cfg: dict) -> bool:
    """A config that drafts with DFlash2 but has no speed calibration yet (set up before there was one, or its
    calibration could not run then - the GPUs were busy): its next start measures first.  Not with --parallel above 1:
    the engine then decodes without the drafter."""
    args = cfg.get("args") or []
    if cfg.get("backend") == "metal":                  # (CUDA's measurement: on a Mac MTP or DFlash2 is the user's choice)
        return False
    if cfg.get("backend") == "cpu":                    # (the CPU engine: MTP or DFlash2 is the user's choice too)
        return False
    if cfg.get("backend") == "vulkan":                 # (as the CPU engine: MTP or DFlash2 is the user's choice too)
        return False
    if config_family(cfg) == "qwen":                   # (CYBER-FROST: measured at its setup, or --speed-calibration)
        return False
    if config_family(cfg) in ("deepseek", "minimax"):  # (their DSpark drafter: measured once too)
        return CDS.has_drafter(cfg) and "speed_calibration" not in (cfg.get("installer") or {}) and             not (config_family(cfg) == "minimax" and parallel_of(cfg) > 1)   # (mntq-mm3 --parallel: no drafting)
    return "--dflash" in args[:-1] and parallel_of(cfg) <= 1 and \
        "speed_calibration" not in (cfg.get("installer") or {})


def speed_calibration(cfg_path: Path, why: str = "") -> bool:
    """The speed calibration (tools/calibrate_draft.py): this config's sustained decode speed with the DFlash2 drafter
    and without it (the MTP block; one GPU: no drafting), measured on this PC.  The config keeps the faster - DFlash2
    only when it wins by more than CD.MIN_GAIN - and the result (installer.speed_calibration), so it runs once: a setup
    that chooses DFlash2, or --speed-calibration, measures again.  False: not measured (the reason is shown; nothing
    changed, and a failure is recorded so that a start does not try again by itself)."""
    cfg = read_json(cfg_path)
    if cfg.get("backend") == "metal":
        warn("no speed calibration on Metal: MTP and DFlash2 are both exact, which is faster here is your choice "
             f"({ME} --setup --draft mtp|dflash2)")
        return False
    if cfg.get("backend") == "cpu":
        warn("no speed calibration on the CPU engine: MTP and DFlash2 are both exact, which is faster here is your "
             f"choice ({ME} --setup --draft mtp|dflash2)")
        return False
    if cfg.get("backend") == "vulkan":
        warn("no speed calibration on the Vulkan engine: MTP and DFlash2 are both exact, which is faster here is your "
             f"choice ({ME} --setup --draft mtp|dflash2)")
        return False
    if config_family(cfg) == "qwen":                   # (the MTP drafter in the pack, or none)
        model = qwen_moe_model(cfg)
        if model and qwen_moe_pack_mtp(cfg) is None:
            ok(f"{QWEN_MOE_MODELS[model]['shown']} drafts with the engine's prompt lookup alone (--suffix-draft): "
               "nothing to measure")
            return False
        return bool(qwen_draft_calibration(cfg_path) is not None)
    if config_family(cfg) in ("deepseek", "minimax"):
        return speed_calibration_ds4(cfg_path, cfg, why)
    drafter = drafter_file(cfg)
    if drafter is None or not drafter.is_file():
        warn("the speed calibration compares the DFlash2 drafter with the MTP block, and the drafter is not on this "
             f"PC: {ME} --setup --draft dflash2 downloads it")
        return False
    if parallel_of(cfg) > 1:
        warn("with --parallel above 1 the engine decodes without the DFlash2 drafter: no speed calibration")
        return False
    one = len(cfg.get("gpu") or [0]) < 2
    other = "no drafting" if one else "the MTP block"
    busy = busy_gpus(cfg)
    if busy:
        warn("the speed calibration needs the GPU(s) to itself: " +
             ", ".join(f"GPU {i} has {m} MiB in use" for i, m in busy) +
             f" (a model server still running?) - it runs at the next start, or: {ME} --speed-calibration")
        return False
    without = CD.without_dflash(cfg)
    cal = saved_calibration(without)                   # the CPU lane tuned on this PC without DFlash2: that side as so
    if cal is not None and cal.get("settings") is not None:
        env = CAL.apply(without.get("env") or {}, cal["settings"])
        if env:
            without["env"] = env
        else:
            without.pop("env", None)
    with_d = CD.with_dflash(cfg, drafter)
    say()
    say("  Speed calibration: DFlash2 or " + other + "?" + (f" ({why})" if why else ""))
    say("  DFlash2 makes some PCs faster and others slower: it depends on how much of the model fits in the GPUs'")
    say("  memory, and on the CPU and the RAM. So Mantiq measures both here, the way you will use it. It loads the")
    say(f"  model twice ({other}, then DFlash2); each time it reads a long document, writes about {CD.MIN_TOKENS} "
        "tokens")
    say("  of answers after a warm-up, and the sustained speeds are compared. About 5-20 minutes; the PC is busy.")
    log = cfg.get("log")
    since = os.path.getsize(log) if log and os.path.isfile(log) else 0
    try:
        res = CD.run(without, with_d, say=say, other_label=other)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, subprocess.SubprocessError, struct.error) as e:                             # never stops a setup or a start: the config stays as it was
        now = "DFlash2" if "--dflash" in (cfg.get("args") or [])[:-1] else other
        warn(f"the speed calibration did not finish ({e}): nothing changed - Mantiq keeps {now}; "
             f"{ME} --speed-calibration tries again")
        why_not = CAL.engine_error(log, since)
        if why_not:
            say(f"       the engine said: {why_not}")
        cfg.setdefault("installer", {})["speed_calibration"] = {"date": time.strftime("%Y-%m-%d %H:%M"),
                                                                "failed": str(e)[:300]}
        atomic_write_json(cfg_path, N.env_out(cfg))
        return False
    o, d = res["other"]["tok_s"], res["dflash2"]["tok_s"]
    keep = res["keep"] == "dflash2"
    out = with_d if keep else without
    inst = out.setdefault("installer", {})
    inst["draft"] = "dflash2" if keep else "mtp"
    inst["speed_calibration"] = {"date": time.strftime("%Y-%m-%d %H:%M"), "version": mntq_version(),
                                 "dflash2_tok_s": d, ("no_drafting" if one else "mtp") + "_tok_s": o,
                                 "tokens": [res["other"]["tokens"], res["dflash2"]["tokens"]], "kept": inst["draft"]}
    atomic_write_json(cfg_path, N.env_out(out))
    say()
    if keep:
        ok(f"speed calibration: DFlash2 is faster on this PC - {d:.1f} against {o:.1f} tokens/s with {other} "
           f"(+{res['gain'] * 100:.0f}%): Mantiq drafts with DFlash2")
    else:
        ok(f"speed calibration: DFlash2 is not faster on this PC - {d:.1f} against {o:.1f} tokens/s with {other}: "
           "Mantiq " + ("decodes without drafting" if one else "drafts with the MTP block"))
        say(f"       (saved in {cfg_path.name}; to draft with DFlash2 anyway: {ME} --setup --draft dflash2 "
            "--no-speed-calibration)")
    return True


def needs_prefill_calibration(cfg: dict) -> bool:
    """A MiniMax config whose prompt settings were never measured on this PC (set up before there was the prefill
    calibration): its next start measures them once (a failed one is not tried again by itself: --calibrate)."""
    return config_family(cfg) == "minimax" and "prefill_calibration" not in (cfg.get("installer") or {})


def prefill_calibration(cfg_path: Path, why: str = "") -> bool:
    """MiniMax's prefill calibration (tools/calibrate_mm3_prefill.py): the chunk a prompt is read in and the dense GEMMs'
    backend, measured on this PC by the engine itself and kept by it for this PC (the pack's prefill-tune.txt, read at
    every start); the result also in the config (installer.prefill_calibration).  False: not measured (the reason is
    shown; the engine then reads prompts with its defaults)."""
    cfg = read_json(cfg_path)
    busy = busy_gpus(cfg)
    if busy:
        warn("the prefill calibration needs the GPU(s) to itself: " +
             ", ".join(f"GPU {i} has {m} MiB in use" for i, m in busy) +
             f" (a model server still running?) - {ME} --calibrate measures it later")
        return False
    say()
    say("  Prefill calibration: how this PC reads prompts fastest" + (f" ({why})" if why else ""))
    say("  The engine reads a ~4K-token text with a few settings - the chunk of tokens a step takes, and the matrix")
    say("  products' library - and keeps the fastest for this PC. One start of the model (two where most experts stay")
    say("  in RAM: a larger chunk's decode is checked against the default's); a few minutes.")
    log = cfg.get("log")
    since = os.path.getsize(log) if log and os.path.isfile(log) else 0
    try:
        res = CPF.run(cfg, say=say)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, subprocess.SubprocessError, struct.error) as e:                             # never stops a setup or a start: the engine's defaults stay
        warn(f"the prefill calibration did not finish ({e}): the engine reads prompts with its defaults; "
             f"{ME} --calibrate tries again")
        why_not = CAL.engine_error(log, since)
        if why_not:
            say(f"       the engine said: {why_not}")
        cfg.setdefault("installer", {})["prefill_calibration"] = {"date": time.strftime("%Y-%m-%d %H:%M"),
                                                                  "failed": str(e)[:300]}
        atomic_write_json(cfg_path, N.env_out(cfg))
        return False
    cfg.setdefault("installer", {})["prefill_calibration"] = {
        "date": time.strftime("%Y-%m-%d %H:%M"), "version": mntq_version(), "chunk": res.get("chunk"),
        "gemm": res.get("gemm"), "tok_s": res.get("tok_s"), "default_tok_s": res.get("default_tok_s"),
        "tokens": res.get("tokens"), "file": res.get("file")}
    atomic_write_json(cfg_path, N.env_out(cfg))
    t, d = res.get("tok_s") or 0, res.get("default_tok_s") or 0
    gemm = {"hipblaslt": "hipBLASLt", "blas": "the BLAS's"}.get(res.get("gemm"), res.get("gemm"))
    gain = f" (+{(t / d - 1) * 100:.0f}% over the defaults' {d:.0f})" if d > 0 and t > d * 1.005 else \
        " (the engine's defaults are the fastest here)"
    ok(f"prefill calibration: chunks of {res.get('chunk')} tokens, {gemm} matrix products - {t:.0f} tokens/s "
       f"reading a {res.get('tokens')}-token prompt{gain}; kept for this PC")
    return True


def speed_calibration_ds4(cfg_path: Path, cfg: dict, why: str = "") -> bool:
    """DeepSeek's and MiniMax's speed calibration (tools/calibrate_ds4.py): the sustained decode speed with the DSpark
    drafter and without it (--dspark none / off), measured on this PC's GPUs; the config keeps the faster - the drafter
    only when it wins by more than CDS.MIN_GAIN - and the result (installer.speed_calibration)."""
    if config_family(cfg) == "minimax" and parallel_of(cfg) > 1:
        warn("with --parallel above 1 mntq-mm3 decodes without the DSpark drafter: no speed calibration")
        return False
    if not CDS.has_drafter(cfg):
        warn(f"the speed calibration compares the model's DSpark drafter with no drafting, and this pack has no "
             f"drafter: {ME} --setup downloads it")
        return False
    busy = busy_gpus(cfg)
    if busy:
        warn("the speed calibration needs the GPU(s) to itself: " +
             ", ".join(f"GPU {i} has {m} MiB in use" for i, m in busy) +
             f" (a model server still running?) - it runs at the next start, or: {ME} --speed-calibration")
        return False
    say()
    say("  Speed calibration: the DSpark drafter or none?" + (f" ({why})" if why else ""))
    say("  Drafting makes some PCs faster and others slower: it depends on how much of the model fits in the GPUs'")
    say("  memory, and on the CPU, the RAM and the SSD. So Mantiq measures both here, the way you will use it. It loads")
    say(f"  the model twice; each time it warms up, then writes about {CDS.MIN_TOKENS} tokens of answers, and the "
        "sustained")
    say("  speeds are compared. About 10-30 minutes; the PC is busy.")
    log = cfg.get("log")
    since = os.path.getsize(log) if log and os.path.isfile(log) else 0
    try:
        res = CDS.run(cfg, say=say)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, subprocess.SubprocessError, struct.error) as e:                             # never stops a setup or a start: the config stays as it was
        warn(f"the speed calibration did not finish ({e}): nothing changed; {ME} --speed-calibration tries again")
        why_not = CAL.engine_error(log, since)
        if why_not:
            say(f"       the engine said: {why_not}")
        cfg.setdefault("installer", {})["speed_calibration"] = {"date": time.strftime("%Y-%m-%d %H:%M"),
                                                                "failed": str(e)[:300]}
        atomic_write_json(cfg_path, N.env_out(cfg))
        return False
    o, d = res["none"]["tok_s"], res["dspark"]["tok_s"]
    keep = res["keep"] == "dspark"
    out = CDS.with_dspark(cfg, "on" if keep else "none")
    out.setdefault("installer", {})["speed_calibration"] = {
        "date": time.strftime("%Y-%m-%d %H:%M"), "version": mntq_version(), "dspark_tok_s": d, "no_drafting_tok_s": o,
        "drafts_accepted": [res["dspark"]["drafts_accepted"], res["dspark"]["drafts_offered"]],
        "tokens": [res["none"]["tokens"], res["dspark"]["tokens"]], "kept": "dspark" if keep else "none"}
    atomic_write_json(cfg_path, N.env_out(out))
    say()
    if keep:
        ok(f"speed calibration: the DSpark drafter is faster on this PC - {d:.1f} against {o:.1f} tokens/s "
           f"(+{res['gain'] * 100:.0f}%): Mantiq drafts with it")
    else:
        ok(f"speed calibration: the DSpark drafter is not faster on this PC - {d:.1f} against {o:.1f} tokens/s: "
           "Mantiq decodes without drafting (and its memory holds more of the model)")
    return True


def drafting_choice(a, drafter: str, minutes: str) -> str:
    """How a setup settles its drafter: "measure" (the speed calibration), or the user's own choice without
    measuring - "on" (draft with it) or "off".  --drafting, or --no-speed-calibration (= on), else asked; --yes
    measures."""
    if getattr(a, "drafting", None):
        return a.drafting
    if getattr(a, "no_speed_calibration", False):
        return "on"
    say()
    say(f"  {drafter}: Mantiq can measure on this PC whether drafting makes answers faster ({minutes} minutes, the")
    say("  model loaded twice), or you choose now and skip the measuring.")
    r = ask("  m = measure, y = draft with it, n = no drafting (m/y/n)", ["m", "y", "n"], "m", a.yes)
    return {"m": "measure", "y": "on", "n": "off"}[r]


def keep_drafting(cfg_path: Path, on: bool) -> None:
    """The user's choice instead of the speed calibration: the config drafts with its drafter (on) or not, and
    installer.speed_calibration records the choice - so a start does not measure by itself (--speed-calibration
    measures any time)."""
    cfg = read_json(cfg_path)
    ds4 = config_family(cfg) in ("deepseek", "minimax")   # (DSpark: DeepSeek's and MiniMax's drafter)
    if config_family(cfg) == "qwen":                       # (CYBER-FROST: the MTP drafter in its pack, or none)
        args = cfg.get("args") or []
        if "--mtp-max-t" in args[:-1]:
            i = args.index("--mtp-max-t")
            del args[i:i + 2]
        if "--mtp" not in args[:-1]:   # (the server needs the drafter loaded either way)
            args += ["--mtp", str(Path(args[args.index("--pack") + 1]) / "mtp")]
        if not on:
            args += ["--mtp-max-t", "1"]
        cfg.setdefault("installer", {})["mtp_calibration"] = {"date": time.strftime("%Y-%m-%d %H:%M"),
                                                               "skipped": "chosen", "kept": "mtp" if on else "none"}
        atomic_write_json(cfg_path, N.env_out(cfg))
        ok(f"speed calibration skipped: Mantiq {'drafts with the MTP drafter' if on else 'decodes without drafting'}, "
           "as chosen")
        return
    if ds4:
        out, kept = CDS.with_dspark(cfg, "on" if on else "none"), ("dspark" if on else "none")
    else:
        out = cfg if on else CD.without_dflash(cfg)
        kept = out.setdefault("installer", {})["draft"] = "dflash2" if on else "mtp"
    out.setdefault("installer", {})["speed_calibration"] = {"date": time.strftime("%Y-%m-%d %H:%M"),
                                                            "version": mntq_version(), "skipped": "chosen",
                                                            "kept": kept}
    atomic_write_json(cfg_path, N.env_out(out))
    name = "the DSpark drafter" if ds4 else "DFlash2"
    if on:
        ok(f"speed calibration skipped: Mantiq drafts with {name}, as chosen")
    elif ds4:
        ok("speed calibration skipped: Mantiq decodes without drafting, as chosen")
    else:
        one = len(cfg.get("gpu") or [0]) < 2
        ok("speed calibration skipped: Mantiq " + ("decodes without drafting" if one else "drafts with the MTP block") +
           ", as chosen")
    say(f"       ({ME} --speed-calibration measures which is faster on this PC any time)")


def external_server_command(cfg_path: Path, cfg: dict, a) -> tuple:
    """The dashboard's server for a llama-lane model: Mantiq serves its dashboard and API, and serve/server.py runs
    the bundled llama-server as the engine (Qwen4's qwen4exp on a CPU-only install).  There is no MoE pack and no
    engine build: the config's exe, GGUF and tokenizer are the whole set."""
    args = [str(x) for x in cfg.get("args") or []]

    def arg(name):
        return args[args.index(name) + 1] if name in args[:-1] else None

    model = arg("-m") or arg("--model") or (cfg.get("installer") or {}).get("trunk")
    # A config written before the dashboard drove this lane names no tokenizer: export it now (the model's own
    # GGUF carries it), so an existing Qwen4 CPU config upgrades without being added again.
    tok_dir = Path(str(cfg.get("tokenizer") or ""))
    # (the GGUF the tokenizer is exported from: the installer's own for an installer lane, else the model
    # file itself - a dense-lane config switched to from the dashboard names no installer record)
    src = (cfg.get("installer") or {}).get("gguf") or model
    if not (tok_dir / "vocab.json").exists() and src and Path(src).is_file():
        tok_dir = ROOT / "models_cfg" / "packs" / cfg_path.stem.removeprefix("mntq-") / "tokenizer"
        if not (tok_dir / "vocab.json").exists():
            say("  Exporting the model's tokenizer (once) ...")
            run([sys.executable, str(ROOT / "tools" / "strata_tokenizer.py"), "--gguf", str(src),
                 "--out", str(tok_dir.parent)],
                env=dict(os.environ, STRATA_GGUF_PY=str(ROOT / "third_party" / "llama.cpp" / "gguf-py")))
        cfg["tokenizer"] = str(tok_dir)
        cfg.setdefault("backend", "cpu")
        atomic_write_json(cfg_path, cfg)
    checks = ((Path(str(cfg.get("exe") or "")), "the llama-server engine"),
              (Path(model) if model else None, "the model file"),
              (tok_dir / "vocab.json", "the tokenizer"))
    for p, what in checks:
        if p is None or not p.exists():
            fail(f"{cfg_path.name}: {what} is missing ({p})", f"run {ME} --setup to repair it")
    cfg_path.touch()                                   # the most recently used model
    port = a.port or cfg.get("port") or 7711
    host = a.host or cfg.get("host") or "127.0.0.1"
    key = a.api_key or cfg.get("api_key")
    free_port(port, host)                              # before the minutes of loading: nothing else may hold it
    cmd = [sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "llama", "--config", str(cfg_path),
           "--port", str(port)]
    if a.host:
        cmd += ["--host", a.host]
    if a.api_key:
        cmd += ["--api-key", a.api_key]
    if opens_browser():
        cmd.append("--open")
    here = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    ctx = arg("-c") or arg("--ctx-size") or arg("--context")
    info = {"model": cfg.get("model_name", MODEL_NAME), "quant": (cfg.get("installer") or {}).get("quant"),
            "label": Q.config_label(cfg), "context": ctx, "dashboard": f"http://{here}:{port}/",
            "api": f"http://{here}:{port}/v1", "log": cfg.get("log"), "key": (key or "").split(",")[0], "gpus": []}
    env = dict(os.environ, MNTQ_RESTART_ON_UPDATE="1", MANTIQ_BACKEND=cfg.get("backend") or "cpu")
    if S.UI is not None:
        env["PYTHONUNBUFFERED"] = "1"          # (the setup's screen reads the server's output from a pipe)
    info["vram"] = {}                          # (a CPU lane: no GPU starts to list)
    return cmd, env, info


def server_command(cfg_path: Path, a) -> tuple:
    """The dashboard's server for an installed config: (its command, its environment, what the setup's screen shows of
    it).  The engine is compiled again first when its source changed (an update)."""
    cfg = read_json(cfg_path)
    if str(cfg.get("engine") or "") == "llama":
        return external_server_command(cfg_path, cfg, a)
    check_parallel(a, config_family(cfg))
    rename_programs()
    renamed = fix_config_names(cfg)                    # (v1.1.16's names: the programs, and the settings as MNTQ_*)
    try:
        old_env = any(str(k).startswith(N.OLD) for k in
                      json.loads(cfg_path.read_text(encoding="utf-8-sig")).get("env") or {})
    except (OSError, ValueError, AttributeError):
        old_env = False
    if renamed or old_env:
        atomic_write_json(cfg_path, N.env_out(cfg))
    if renamed:
        ok(f"{cfg_path.name}: the programs are named after Mantiq now ({Path(cfg['exe']).name})")
    if migrate_glm_pack(cfg, cfg_path):                # (a pack from the layout before, beside the GGUF files)
        atomic_write_json(cfg_path, N.env_out(cfg))
    if migrate_glm_profile(cfg, cfg_path):             # (a profile from the layout before, beside the configs)
        atomic_write_json(cfg_path, N.env_out(cfg))
    if getattr(a, "parallel", None):                   # --parallel given at a start: kept in the config
        set_arg(cfg.setdefault("args", []), "--parallel", a.parallel)
        atomic_write_json(cfg_path, N.env_out(cfg))
    select_build_backend(cfg.get("backend", "cuda"))
    args = cfg.get("args") or []
    ds4 = config_family(cfg) == "deepseek"
    metal = is_ggml_engine(cfg.get("backend"))
    flag = "--gguf" if metal else ("--glm-pack" if config_family(cfg) == "glm" else "--pack")  # (mntq-ds4/mntq-mm3: --pack)
    pack = Path(args[args.index(flag) + 1]) if flag in args[:-1] else None       # (the ggml engines: the first GGUF file)
    for p, what in ((Path(cfg.get("exe", "")), "the engine"), (pack, "the model's GGUF file" if metal else "the pack"),
                    (Path(cfg.get("tokenizer", "")) / "vocab.json", "the tokenizer")):
        if p is None or not p.exists():
            fail(f"{cfg_path.name}: {what} is missing ({p})", f"run {ME} --setup to repair it")
    # a model file changed after its pack was built (pack_stale, #155): the pack's places in it are wrong
    if ds4 and pack is not None and (pack / PACK_SOURCES).exists():
        rec = {r.get("name") for r in read_json(pack / PACK_SOURCES).get("files") or []}
        files = pack_index_files(pack)                     # the files the pack's index itself reads: a shared Engram
        if files is None:                                  # set (or drafter, vision) lives beside the model folder, so
            files = ds4_shards(pack.parent)                # match those, not a same-named file an earlier layout
        why = pack_stale(pack, [s for s in files if s.exists() and (s.name in rec or not rec)])   # left there
        if why is not None:
            fail(f"{cfg_path.name}: {why}, so its index of where the tensors sit is wrong",
                 f"run {ME} --setup --repack to build it again (a minute)")
    if metal:                                          # (no pack: the engine reads every shard of the model itself)
        for s in shard_set(pack):
            if not s.exists():
                fail(f"{cfg_path.name}: the model's file {s.name} is missing ({s.parent})", f"run {ME} --setup to repair it")
    src = None if metal else pack_source(pack)
    # a GLM pack sits beside the other models' packs (models_cfg/packs) while its GGUF files stay in their own folder
    # (glm_shard_dir reads MNTQ_GLM_SHARD_DIR from the config); every other family keeps its pack beside its files
    shard_dir = glm_shard_dir(cfg, pack) if config_family(cfg) == "glm" else pack.parent
    if src is not None and src != EXL3_GGUF and all(s.exists() for s in shard_set(shard_dir / src)):
        why = pack_stale(pack, shard_set(shard_dir / src))
        if why is not None:
            fail(f"{cfg_path.name}: {why}, so its index of where the tensors sit is wrong",
                 f"run {ME} --setup --repack to build it again (a few minutes)")
        if not (pack / PACK_SOURCES).exists():
            stamp_pack(pack, shard_set(shard_dir / src))
    if add_profile(cfg):                               # a config written before the expert profile (an update)
        atomic_write_json(cfg_path, N.env_out(cfg))
        ok(f"{cfg_path.name}: starts from the expert profile now")
    stale = stale_tuning(cfg)                          # tuned before a driver / P2P change: measured again (#419)
    if stale is not None:
        atomic_write_json(cfg_path, N.env_out(cfg))
        if stale:
            warn(f"{cfg_path.name}: {stale}")
    if ds4 and ds4_seed_profile(cfg):                  # (DeepSeek's: a pack that has not learned one yet)
        ok(f"{cfg_path.name}: starts from DeepSeek's shipped expert profile ({DS4_PROFILE.name}, copied into the pack)")
    cfg_path.touch()                                   # the most recently used model
    refresh_engine(cfg)
    if first_start_hardware_calibration(cfg_path, cfg, a):   # one-time first start: choose safe settings for this PC
        cfg = read_json(cfg_path)
        args = cfg.get("args") or []
    unattended = unattended_start(a)
    if unattended:                                     # nobody to wait: no calibration (it loads the model two more times)
        skip_start_calibrations(cfg_path, cfg, unattended)
    if not unattended and needs_prefill_calibration(cfg):   # MiniMax set up before the prefill calibration: measured once
        prefill_calibration(cfg_path, "once, for a setup from before it")
        cfg = read_json(cfg_path)
        args = cfg.get("args") or []
    if not unattended and needs_speed_calibration(cfg):     # a drafter set up without its speed calibration: measured once
        drafter = {"deepseek": "DeepSeek's DSpark drafter", "minimax": "MiniMax's DSpark drafter"}.get(
            config_family(cfg), "DFlash2")
        if speed_calibration(cfg_path, f"once, for a setup that drafts with {drafter}"):
            cfg = read_json(cfg_path)
            args = cfg.get("args") or []
    port = a.port or cfg.get("port") or 7711
    host = a.host or cfg.get("host") or "127.0.0.1"
    key = a.api_key or cfg.get("api_key")
    free_port(port, host)                              # before the minutes of loading: nothing else may hold the port
    cmd = [sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "mntq", "--config", str(cfg_path),
           "--port", str(port)]
    if a.host:
        cmd += ["--host", a.host]
    if a.api_key:
        cmd += ["--api-key", a.api_key]
    if a.gpus or a.gpu is not None:                    # this start only, on these cards
        cmd += ["--gpu", str(a.gpus or a.gpu)]
    if opens_browser():
        cmd.append("--open")                           # a desktop: the browser opens when the model is ready
    here = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    ctx = args[args.index("--max-context") + 1] if "--max-context" in args[:-1] else None
    gpus = str(a.gpus or a.gpu if a.gpus or a.gpu is not None else cfg.get("gpu", 0)).strip("[]").split(",")
    info = {"model": cfg.get("model_name", MODEL_NAME), "quant": (cfg.get("installer") or {}).get("quant"),
            "label": Q.config_label(cfg),                # ("MiniMax M3.1 · Mantiq-XS": what the screen's card shows)
            "context": ctx, "dashboard": f"http://{here}:{port}/", "api": f"http://{here}:{port}/v1",
            "log": cfg.get("log"), "key": (key or "").split(",")[0],      # (its dashboard reads /metrics with it)
            "gpus": [int(g) for g in gpus if g.strip().isdigit()]}         # (its load: one part each, in this order)
    env = dict(os.environ, MNTQ_RESTART_ON_UPDATE="1",   # (the dashboard may update Mantiq)
               MANTIQ_BACKEND=cfg.get("backend", "cuda"))  # (its "Add Local Model" adds to this engine's build)
    if S.UI is not None:                               # (the setup's screen shows the same in its card, and reads
        env["PYTHONUNBUFFERED"] = "1"                  # the server's output from a pipe)
        found = (S.amd_gpus() if cfg.get("backend") == "hip" else
                 metal_gpus() if cfg.get("backend") == "metal" else
                 [] if cfg.get("backend") == "cpu" else S.gpus())
        info["vram"] = {g["index"]: g["vram_gb"] for g in found}   # (its load: a GPU not started yet, by its VRAM)
        return cmd, env, info
    say()
    say("  " + "-" * 100)
    say(f"  Starting {info['label'] or cfg.get('model_name', MODEL_NAME)} ({cfg_path.name}).")
    say(f"  Dashboard:        http://{here}:{port}/")
    say(f"  API (OpenAI):     http://{here}:{port}/v1        (any model name; the API key: "
        + ("the one you set)" if key else "any)"))
    say(f"  API (Anthropic):  http://{here}:{port}/v1/messages")
    if host not in ("127.0.0.1", "localhost", "::1"):
        say("  Other devices:    the server prints this machine's addresses when it is ready" +
            ("" if key else " - WARNING: no API key, anyone on your network can use it (--api-key KEY)"))
    if config_family(cfg) == "minimax":
        say("  Loading takes a few minutes: the engine places the experts in VRAM by how often they are used and keeps")
        say("  the rest in pinned RAM for its CPU lane - the first answers are the slowest.")
    elif config_family(cfg) == "qwen":
        say("  Loading takes a few minutes: the engine places the most-used experts in VRAM, the next ones in RAM as far")
        say("  as the free RAM goes (MNTQ_EXPERT_RAM_GB caps it) and reads the rest from the SSD when they are routed.")
    elif ds4:
        say("  Loading takes a few minutes: the engine places the experts in VRAM by how often they are used, copies the")
        say("  rest into RAM for its CPU lane and pins them - the first answers are the slowest.")
    elif metal:
        say("  Loading takes a few minutes: the engine reads the GGUF files; with less unified memory than the model the")
        say("  experts stream from the SSD while it answers (decode speed is SSD-bound) - the first answers are the slowest.")
    else:
        say("  Loading takes a few minutes: the engine pins up to all but about 6 GB of the free RAM for its expert tier")
        say("  (MNTQ_GLM_RAM_HEADROOM_GB changes the 6) and warms its caches - the first answers are the slowest.")
    say("  Ctrl+C (or closing this terminal) stops it. Engine log: " + str(cfg.get("log", "")))
    say("  " + "-" * 100)
    return cmd, env, info


def dense_draft_for(model: Path) -> Path | None:
    """The MTP companion shipped beside a dense GGUF, if any.  The longest shared name prefix decides it."""
    stem = model.stem.lower()
    best = None
    best_n = 8
    for cand in model.parent.glob("mtp-*.gguf"):
        n = len(os.path.commonprefix([stem, cand.stem[4:].lower()]))
        if n > best_n:
            best, best_n = cand, n
    return best


def add_dense_model(path: Path) -> int:
    """Add a dense GGUF as a separate engine lane.  Mantiq's MoE engine is not involved: no pack, no profile,
    no change to any existing config, so MoE decode speed and output hashes stay exactly as they are."""
    model = path.resolve()
    if not model.is_file() or model.suffix.lower() != ".gguf":
        fail(f"not a GGUF file: {model}")
    sys.path.insert(0, str(ROOT / "tools"))
    from gguf_reader import GGUFFile
    meta = GGUFFile(str(model)).metadata
    arch = meta.get("general.architecture", "")
    moe = any(k.startswith(arch + ".") and "expert" in k for k in meta)
    # Opt-in upstream MoE lane (MNTQ_LLAMA_MOE_LANE=1): -cmoe keeps the experts in host RAM and the b13171+
    # MoE cache holds the hot ones on the GPU. Measured on this PC (RTX 3070, greedy, llama-b13171):
    # IQ1_S: -cmoe alone 43 tok/s, --moe-cache-mib 2048 80-82 tok/s, +draft-mtp 90 tok/s.
    # UD-Q4_K_M (experts ~4x larger): 2048 is neutral (40-41 tok/s, too few experts held), 4096 gives
    # 55-62 tok/s, 6144 oversubscribes the 8 GB card and collapses to 26 tok/s. Sampled chat differs from
    # the greedy bench: diverse expert routing needs the cache more (IQ1_S essay 47 tok/s @2048, 55 @4096)
    # and draft acceptance halves with depth - with n-max 2 the same essay measures 73 tok/s chat / 118
    # greedy, while cpu-share 0.5 stays slower at every size. Default: 4096 MiB, never so large that
    # dense+KV+cache exceeds VRAM.
    moe_lane = bool(moe and os.environ.get("MNTQ_LLAMA_MOE_LANE") == "1" and arch not in ("glm4", "glm5", "deepseek", "minimax"))
    if moe and not moe_lane:
        warn(f"{arch} has routed experts: use --add-local-model (the Mantiq engine) instead")
        return 1
    if arch in ("glm4", "glm5", "deepseek", "minimax"):
        warn(f"{arch} has routed experts: use --add-local-model (the Mantiq engine) instead")
        return 1
    exe = llama_server_exe()
    if exe is None:
        fail("llama-server was not found: set MNTQ_LLAMA_EXE to your llama-server, "
             "or place llama-server in bin/ or llama/")
    if not exe.is_file():
        fail(f"the dense engine is missing: {exe}", "set MNTQ_LLAMA_EXE to your llama-server.exe")
    draft = dense_draft_for(model)
    # The MoE lane is measured at ctx 8192 (its KV still fits beside a 4096 MiB cache on 8 GB); the dense
    # lane keeps its historical 2048 unless MNTQ_LLAMA_CTX says otherwise.
    ctx = int(os.environ.get("MNTQ_LLAMA_CTX") or ("8192" if moe_lane else "2048"))
    # -ub 64 is lossless and helped both code and prose in our A/B; p_min is left out because it regressed prose.
    args = ["-m", str(model), "-ngl", "99", "-c", str(ctx), "-ub", "64", "--host", "127.0.0.1",
            "--parallel", "1"]
    if moe_lane:
        # Default 4096 MiB: greedy bench texts saturate at 2048, but sampled chat (diverse experts)
        # measured 47 -> 55 tok/s from 2048 -> 4096 on IQ1_S, and Q4_K_M needs 4096 at any sampling.
        args += ["-cmoe", "--moe-cache-mib", os.environ.get("MNTQ_LLAMA_MOE_CACHE_MIB") or "4096"]
        # The dense lane's -ub 64 costs ~3x prompt time on MoE (measured IQ1_S: 4000-token prompt
        # 9.6-14.3 s at ub 64 vs 3.4-5.1 s at the default 512, for ~5% decode). MoE lane defaults to
        # 512; MNTQ_LLAMA_UBATCH overrides either lane.
        args[args.index("-ub") + 1] = os.environ.get("MNTQ_LLAMA_UBATCH") or "512"
    elif os.environ.get("MNTQ_LLAMA_UBATCH"):
        args[args.index("-ub") + 1] = os.environ["MNTQ_LLAMA_UBATCH"]
        # No -ot for the ~11.5 GiB per-layer embedding table: b13171 spills it to host RAM on its own
        # (measured on UD-Q4_K_M and IQ1_S alike), while forcing it to CPU with -ot tripled prompt time
        # on IQ1_S (3.4-5.1 s -> 10.9-14.0 s per 4000 tokens) for no decode gain.
    merged_mtp = False
    merged_ok = arch in ("qwen35", "qwen3next", "qwen4exp") and gguf_has_mtp(model) \
        and (not moe_lane or os.environ.get("MNTQ_LLAMA_MERGED_MTP") == "1")
    # The NextN block merged in the model file itself drafts in place (no -md). Measured on this PC
    # (llama-b13171, greedy): IQ1_S merged draft-mtp 82 -> 89-95 tok/s (acceptance 0.44-0.46), beating
    # the external mtp-Q8_0 companion on the same model (78-84 tok/s, acceptance 0.38) - so in the MoE
    # lane an enabled merged block wins over a companion file. UD-Q4_K_M merged is SLOWER at every cache
    # size (62 -> 54 tok/s at 4096, acceptance 0.44 - each verify round pulls more CPU experts), hence
    # opt-in there (MNTQ_LLAMA_MERGED_MTP=1); the dense lane (verify stays on the GPU) keeps it on, with
    # a companion file still preferred when one sits beside the model (41 -> 53 tok/s measured pairs).
    # Draft depth: sampled chat acceptance collapses with depth (IQ1_S essay: n-max 4 acceptance 0.24,
    # 55 tok/s; n-max 2 acceptance 0.48, 73 tok/s - and greedy bench 118 vs 90). The MoE lane therefore
    # defaults to 2; the dense lane keeps the measured 4. MNTQ_LLAMA_SPEC_NMAX overrides either.
    spec_nmax = os.environ.get("MNTQ_LLAMA_SPEC_NMAX") or ("2" if moe_lane else "4")
    if merged_ok and (draft is None or moe_lane):
        args += ["--spec-type", "draft-mtp", "--spec-draft-n-max", spec_nmax]
        merged_mtp = True
    elif draft is not None:
        args += ["-md", str(draft), "--spec-type", "draft-mtp", "--spec-draft-n-max", spec_nmax]
    # MoE cache (upstream b13171+): measured on this PC with a CPU-expert MoE GGUF, -cmoe alone decoded
    # 43 tok/s, --moe-cache-mib 2048 gave 80-82 tok/s, +draft-mtp 90 tok/s; --moe-cache-cpu-share 0.5 was
    # SLOWER (72-75) with pinned experts. Off unless asked: the dense lane has no experts to cache.
    if os.environ.get("MNTQ_LLAMA_MOE_CACHE_MIB") and not moe_lane:
        args += ["--moe-cache-mib", os.environ["MNTQ_LLAMA_MOE_CACHE_MIB"]]
    if os.environ.get("MNTQ_LLAMA_MOE_CACHE_CPU_SHARE"):
        args += ["--moe-cache-cpu-share", os.environ["MNTQ_LLAMA_MOE_CACHE_CPU_SHARE"]]
    if os.environ.get("MNTQ_LLAMA_THREADS"):
        args += ["-t", os.environ["MNTQ_LLAMA_THREADS"], "--threads-batch", os.environ["MNTQ_LLAMA_THREADS"]]
    port = 7712
    cfg = {"engine": "llama", "exe": str(exe), "args": args, "cwd": str(ROOT), "port": port,
           "model_name": model.stem, "architecture": arch,
           **({"draft": str(draft)} if draft and not merged_mtp else {}), **({"mtp_merged": True} if merged_mtp else {})}
    cfg_path = ROOT / "models_cfg" / f"mntq-{re.sub(r'[^A-Za-z0-9._-]', '_', model.stem)}.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)   # a fresh portable package ships no models_cfg/
    atomic_write_json(cfg_path, cfg)
    bat = ROOT / f"run-{cfg_path.stem}.bat"
    bat.write_text('@echo off\r\ncd /d "%~dp0"\r\npython mntq.py --config "%~dp0models_cfg\\' + cfg_path.name + '"\r\n',
                   encoding="utf-8")
    ok(f"dense model added: {model.name} ({arch})")
    ok(f"config: {cfg_path}")
    ok(f"start script: {bat}")
    if merged_mtp:
        ok("MTP draft: the model file's own NextN block (--spec-type draft-mtp)")
    elif draft:
        ok(f"MTP draft: {draft.name} (-28.5% decode time on code rewrites)")
    if moe_lane:
        ok("MoE lane: experts in host RAM (-cmoe) with the GPU MoE cache (--moe-cache-mib)")
    say("  This model runs in a separate llama-server lane; no MoE config or engine file was changed.")
    return 0


def start_llama(cfg_path: Path, a) -> int:
    """Start an external llama-server for a dense model.  Nothing in the MoE engine path is loaded."""
    cfg = read_json(cfg_path)
    exe = Path(cfg["exe"])
    env = dict(os.environ)
    env["PATH"] = str(exe.parent) + os.pathsep + env.get("PATH", "")
    # The configs written since the Qwen4 CPU lane name their port in `args` (a config must start on its own too);
    # an explicit --port here overrides it, and an older config without one gets it added.
    args = list(cfg.get("args", []))
    want = getattr(a, "port", None)
    if want is not None and "--port" in args:
        args[args.index("--port") + 1] = str(want)
    elif want is not None:
        args += ["--port", str(want)]
    elif "--port" not in args:
        args += ["--port", str(cfg.get("port", 7712))]
    cmd = [str(exe), *args]
    if getattr(a, "host", None):
        cmd += ["--host", a.host]
    say(f"  Starting the dense engine: {exe.name} ({cfg.get('model_name', 'model')})")
    # run_server() adds Mantiq's own --parent-pipe protocol; an external engine cannot parse it.
    try:
        p = subprocess.Popen(cmd, cwd=cfg.get("cwd") or str(ROOT), env=env)
        return p.wait()
    except KeyboardInterrupt:
        p.terminate()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
        return 0


def start(cfg_path: Path, a) -> int:
    """Mantiq's server for an installed config: on a screen of its own in a terminal (tools/setup_tui.py: its
    dashboard - the Monitor's numbers from the engine - and its log), else in the terminal as it prints."""
    # Every llama-server lane config runs behind Mantiq's dashboard: serve/server.py drives the llama-server
    # engine on a private port, and Mantiq owns the public port.  A dense model added by add_dense_model has
    # no MoE pack; running llama-server directly on the public port put its own UI (and its 404 route for the
    # dashboard's address) in front of the user and left New Chat without Mantiq's model.  The wrapped start
    # serves the dashboard, API, chats and the model's real label on every start path (run script, --config,
    # dashboard switch).  start_llama() stays for callers that explicitly want the raw engine.
    if setup_screen(a, asks=False):
        import setup_tui
        rc = setup_tui.run(lambda: serve_on_screen(cfg_path, a), mntq_version(), None, ME, steps=False)
        return after_server(rc, a)
    cmd, env, _ = server_command(cfg_path, a)
    return after_server(run_server(cmd, env=env), a)


def serve_no_model(a, models: int = 0) -> int:
    """Mantiq's dashboard in this terminal and in the browser, on the Models page: no model is asked for here and no
    name is typed as a number.  With nothing set up, a model of the user's own is added there (Add Local Model);
    with `models` set up, one of them is started there (Switch to this) and Mantiq starts again with it - nothing is
    downloaded, and the start stops asking which model to run."""
    # A fresh download reaches here (START-MNTQ.bat / ./mntq.sh: .venv is made, then mntq.py runs), and the server's
    # Python packages are otherwise installed by the setup's own step.  The dashboard IS a Python server, so they are
    # installed here too - before it starts, or its `import jinja2` ends in a traceback instead of the Models page.
    stamp = Path(sys.prefix) / ".strata-pip.json"        # S.pip_install's own record of what it installed
    try:
        have = json.loads(stamp.read_text()) if stamp.exists() else []
    except ValueError:                                  # half written (power loss): ask Python instead
        have = []
    # The stamp alone is not the answer: a portable package (START-MNTQ.bat's python\python.exe) ships the packages
    # ready to import and carries no pip, so its stamp-less start tried to pip-install what it already had and stopped
    # on "command failed (exit 1)" - the moment the last model was deleted.  Python is asked instead, and only what it
    # really cannot import is installed
    missing = [p for p in missing_packages() if p not in have]
    if missing and importlib.util.find_spec("pip") is None:
        warn("this Python has no pip: " + ", ".join(missing) + " cannot be installed here; Mantiq's dashboard needs "
             "the packages its package ships (jinja2, psutil, requests, ...)")
    elif missing:
        S.pip_install(missing, "Mantiq's Python packages")
    port = a.port or 7711
    host = a.host or "127.0.0.1"
    here = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    free_port(port, host)                              # before this start: nothing else may hold the port
    cmd = [sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "mntq", "--port", str(port)]
    if a.host:
        cmd += ["--host", a.host]
    if a.api_key:
        cmd += ["--api-key", a.api_key]
    if opens_browser():
        cmd.append("--open")                           # a desktop: the browser opens on the Models page
    say()
    say("  " + "-" * 100)
    say(f"  Mantiq's dashboard opens in the browser: start a model there ({models} set up here)." if models else
        "  No model is set up here yet: Mantiq's dashboard opens in the browser.")
    say(f"  Dashboard:        http://{here}:{port}/#models")
    say("  Start one there:  Models > the model's row > Switch to this" if models else
        "  Add one there:    Models > Add Local Model (a GGUF file on this PC)")
    say("  Ctrl+C (or closing this terminal) stops it.")
    say("  " + "-" * 100)
    env = dict(os.environ, MNTQ_RESTART_ON_UPDATE="1",   # (switching to the model added: Mantiq starts again with it)
               MANTIQ_BACKEND=a.backend)                 # (its "Add Local Model" adds to this engine's build)
    return after_server(run_server(cmd, env=env), a)


def run_server(cmd, env=None, wait_s: float = STOP_WAIT_S) -> int:
    """Mantiq's server in this terminal until it ends: its exit code.  It ends with this process, however this one
    ends: its stdin is a pipe from here (--parent-pipe), so when this process ends - Ctrl+C, SIGTERM or SIGHUP (a
    service manager, `kill`, the terminal closed: KeyboardInterrupt here, stop_signals), a crash, even SIGKILL - the
    pipe closes and the server stops as on Ctrl+C: the request in progress answers, the engine gets QUIT and keeps its
    conversation.  On Windows a job object also ends the server and everything it started at once when this process
    ends without the time for that (setup.end_with_me: the console closed, taskkill /F).  A stop here closes the pipe
    and waits for the server (up to `wait_s` seconds, then it is ended)."""
    p = subprocess.Popen(list(cmd) + ["--parent-pipe"], env=env, stdin=subprocess.PIPE)
    S.end_with_me(p)
    deadline = None
    while True:
        try:
            return p.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            if deadline is not None and time.monotonic() > deadline:
                say(f"  (the server did not end within {wait_s:.0f} s of the stop: ended)")
                p.kill()
                return p.wait()
        except KeyboardInterrupt:                      # (the server gets Ctrl+C itself; a signal here: the pipe says it)
            if deadline is None:
                deadline = time.monotonic() + wait_s
                try:
                    p.stdin.close()
                except OSError:
                    pass


def stop_signals() -> None:
    """SIGTERM and SIGHUP (and Windows' SIGBREAK: Ctrl+Break, the console closed) stop mntq.py as Ctrl+C does - a
    KeyboardInterrupt - so a service manager, `kill <pid>` or a closed terminal stop the setup, or the server it runs
    (run_server), the same way.  A signal that is ignored (nohup) stays ignored."""
    import signal

    def stop(signum, frame):
        raise KeyboardInterrupt
    for name in ("SIGTERM", "SIGHUP", "SIGBREAK"):
        sig = getattr(signal, name, None)
        try:
            if sig is not None and signal.getsignal(sig) is not signal.SIG_IGN:
                signal.signal(sig, stop)
        except (OSError, RuntimeError, ValueError):     # (not the main thread: an embedding caller)
            pass


def serve_on_screen(cfg_path: Path, a) -> int:
    """Mantiq's server on the setup's screen (setup.UI): its exit code; one it did not choose stops there, with the
    last line its engine logged in this start (mostly the reason: "strata generate: pack: out of memory")."""
    cmd, env, info = server_command(cfg_path, a)
    log = Path(info["log"]) if info.get("log") else None
    seen = log.stat().st_size if log is not None and log.is_file() else 0
    rc = S.UI.serve(cmd, env, info)
    if rc not in (0, UPDATE_EXIT, RESTART_EXIT):
        last = last_line(log, seen)
        fail(f"Mantiq stopped: its server ended with exit code {rc}",
             (f"its engine's last line: {last} (the whole log: {log})" if last else "the reason is in its output")
             + f"; {ME} starts it again")
    return rc


def last_line(path: Path | None, since: int) -> str:
    """The last line written to `path` after byte `since` ("": none, or no such file)."""
    try:
        with open(path, "rb") as f:
            f.seek(max(since, f.seek(0, os.SEEK_END) - 8192))
            lines = [s.strip() for s in f.read().decode(errors="replace").splitlines() if s.strip()]
    except (OSError, TypeError):
        return ""
    return lines[-1][:200] if lines else ""


def delete_model_now(path: Path, files: bool) -> bool:
    """A model the Models page deleted while it ran and no other was set up: take it off the list now that its engine is
    down (serve/models.py's own delete: its start scripts and the settings kept beside it go too, and its downloaded
    files when asked)."""
    import serve.models as M
    if not path.is_file():
        return False
    try:
        out = M.delete(ROOT, path, files)
    except (OSError, ValueError) as e:
        warn(f"{path.name} was not deleted: {e}")
        return False
    ok(f"{path.name} deleted" + (f", and its files ({out['freed'] / 2**30:.1f} GB)" if out["files"]
                                else " (its files stay)"))
    return True


def after_server(rc: int, a) -> int:
    """The server ended: its exit code - or About > Updates moved this folder to a new release, and the new version
    starts: its mntq.py compiles what changed in the engine and loads the same model (the most recently used, so no
    question)."""
    if rc not in (UPDATE_EXIT, RESTART_EXIT):
        return rc
    again = [sys.executable, str(HERE / "mntq.py"), "--yes"]
    # (a new port from the dashboard: not this start's --port - the config's, which it saved, applies)
    port = None if rc == RESTART_EXIT else a.port
    backend, config = a.backend, getattr(a, "config", None)
    # the Models page: another model to start (a switch), or this one with its new engine settings - the server's
    # note says which config, on the port it listened on (so the page finds it again).  The server keeps the note
    # beside the configs (models_root(): the running config's folder), so look in every folder configs() reads them
    # from, not only the root.
    note, note_path = {}, None
    if rc == RESTART_EXIT:
        for d in dict.fromkeys([p.parent for p in configs()] + [ROOT]):
            got = read_json(d / SWITCH_FILE)
            if got:
                note, note_path = got, d / SWITCH_FILE
                break
    if note_path:
        try:
            note_path.unlink()
        except OSError:
            pass
    why = None
    if note.get("why") == "delete-last":
        # (the Models page deleted the model running now and no other was set up: its engine is down, so it goes now,
        #  and Mantiq starts again with nothing set up - the dashboard opens on the Models page)
        delete_model_now(Path(str(note.get("config") or "")), bool(note.get("files")))
        config, why, port = None, "delete-last", note.get("port") or port
    elif note_path and note.get("why") == "switch" and "config" in note and not note.get("config"):
        # (a switch cancelled back to a dashboard-only start: its note names no config - this start's own
        # --config (the target it just left) must not reload it)
        config, why, port = None, "switch", note.get("port") or port
    elif note.get("config") and Path(note["config"]).is_file() and time.time() - float(note.get("time") or 0) < 600:
        config, why = Path(note["config"]), note.get("why")
        backend = read_json(config).get("backend", "cuda")
        port = note.get("port") or port
    for flag, v in (("--backend", backend), ("--port", port), ("--host", a.host), ("--api-key", a.api_key),
                    ("--gpu", a.gpu), ("--gpus", a.gpus), ("--config", config)):
        if v is not None:
            again += [flag, str(v)]
    say()
    say("  Updated from the dashboard: starting the new version ..." if rc != RESTART_EXIT else
        "  Deleting the last model and starting again with none ..." if why == "delete-last" else
        "  Back to the dashboard with no model (the switch was cancelled) ..." if why == "switch" and not config else
        f"  Switching to {config.name} from the dashboard ..." if why == "switch" else
        f"  {config.name}'s engine settings changed from the dashboard: starting Mantiq again with them ..."
        if why == "settings" else "  The port changed from the dashboard: starting Mantiq again on it ...")
    sys.stdout.flush()
    # The page that asked for this start puts itself back when the server is: the Models page reloads into the model
    # that now runs (models.js, watchRestart), the About page when an update compiled - so this start opens no second
    # browser window beside it (MNTQ_NO_BROWSER, opens_browser).  A start again on ANOTHER port is the exception: the
    # Port setting saved one and the page still on the old one cannot follow it, so that start opens the browser.
    env = dict(os.environ)
    env.pop("MNTQ_SWITCH_FROM", None)                # (this start's own switch-from, from its note only:
    if note.get("cancelled"):                        #  a start a cancel sent back: cancelling its load settles
        env["MNTQ_SWITCH_FROM"] = "-"                #  on no model, not bouncing forward to the target again)
    elif note.get("from"):                           #  a Cancel while it loads goes back to that config)
        env["MNTQ_SWITCH_FROM"] = str(note["from"])
    if rc == UPDATE_EXIT or note_path is not None:
        env["MNTQ_NO_BROWSER"] = "1"
    else:
        env.pop("MNTQ_NO_BROWSER", None)               # (a new port: this start opens the browser, even after one that did not)
    if WIN:
        return subprocess.call(again, env=env)
    os.execve(sys.executable, again, env)
    return 0


def speed_lines(text) -> list:
    """The log lines REPORT_LINES picks.  A request that only read a prompt (one token out) has no decode to report:
    its "glm stat" line keeps only the prompt part, not a meaningless decode speed (96,000 tokens/s, issue #8)."""
    picked = []
    for x in text:
        if not REPORT_LINES.search(x.strip()) or "warming the expert tiers" in x:
            continue
        m = STAT_DECODE.search(x)   # no decode: under 1 ms a token, or no expert touched (one prompt token out)
        if m and (float(m.group(1)) < 1.0 or "vram hit 0.00%" in x) and "| prompt " in x:
            x = "glm stat (prompt only): prompt " + x.split("| prompt ", 1)[1]
        picked.append(x.strip())
    return picked


def report(version: str, backend: str | None = None, cfg_path: Path | None = None) -> int:
    """--report: mntq-report.txt in the Mantiq folder - this PC, the installed setup and the engine log's speed lines,
    for a bug or speed report.  Nothing is sent anywhere; the home folder is written as ~ and API keys are left out."""
    home = str(Path.home())
    lines = []
    have = [cfg_path] if cfg_path is not None else configs()
    cfg = {}
    for p in have:
        candidate = read_json(p)
        if backend is None or candidate.get("backend", "cuda") == backend:
            cfg = candidate
            break
    backend = backend or cfg.get("backend", "cuda")
    select_build_backend(backend)
    stamp = read_json(STAMP)

    def add(title, text=""):
        lines.append(f"## {title}")
        lines.extend(str(text).rstrip().replace(home, "~").splitlines() or ["(nothing)"])
        lines.append("")

    git = S.out(["git", "-C", str(ROOT), "log", "-1", "--format=%h %cd", "--date=short"]).strip()
    add("Mantiq", f"version {version}, commit {git or '?'}, Python {sys.version.split()[0]}, "
                f"{sys.platform}{' (WSL)' if S.is_wsl() else ''}")
    import platform
    add("System", f"{platform.platform()}")
    if backend == "hip":
        rocm = Path((cfg.get("env") or {}).get("ROCM_PATH") or os.environ.get("ROCM_PATH")
                    or stamp.get("rocm") or "/opt/rocm").expanduser().resolve()
        add("GPUs", hip_gpu_report(rocm, (stamp.get("lib_dirs") or [None])[0] if WIN else None))
        add("ROCm", rocm_report(rocm))
    elif backend == "metal":
        add("GPUs", S.out(["system_profiler", "SPDisplaysDataType"]) or "system_profiler did not answer")
    elif backend == "cpu":
        add("GPUs", "none: the CPU engine (mntq-cpu) runs on ggml's CPU backend")
    elif backend == "vulkan":
        # the Vulkan engine runs on the device ggml picks: the GPU's own driver is what answers here, so any make
        try:
            cards = [g["name"] for g in (S.gpus() or [])] or [g["name"] for g in (S.amd_gpus() or [])]
        except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError):  # noqa: BLE001 - no GPU tool answered: say so instead of the cards
            cards = []
        add("GPUs", ", ".join(cards) if cards else
            "not listed here: the Vulkan engine (mntq-vulkan) runs on the device ggml picks")
    else:
        add("GPUs", S.out(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version,"
                                         "pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,power.limit,"
                                         "temperature.gpu", "--format=csv"]) or "nvidia-smi did not answer")
    cpu, avx2, avx512 = S.cpu_info()
    total, avail = mem_gb()
    pf = S.page_file_gb()
    add("CPU and RAM", f"{cpu}, {os.cpu_count()} threads, {'AVX-512' if avx512 else 'AVX2' if avx2 else 'no AVX2'}\n"
                       f"RAM {total:.1f} GB, {avail:.1f} GB available now" +
                       (f", page file {pf:.0f} GB" if pf is not None else ""))
    if WIN:
        disks = S.out(["powershell", "-NoProfile", "-Command", "Get-PhysicalDisk | Format-Table -AutoSize "
                                                              "FriendlyName,MediaType,BusType,Size | Out-String -Width 200"])
    else:
        disks = S.out(["lsblk", "-d", "-o", "NAME,MODEL,ROTA,TRAN,SIZE"])
    add("Disks", disks)
    keys = ("backend", "archs", "rocm", "date") if backend == "hip" else ("backend", "version", "date") if backend in ("metal", "cpu") else ("archs", "nvcc", "host_compiler", "date")
    add("Engine build", json.dumps({k: stamp.get(k) for k in keys})
        if stamp else "not compiled yet")
    if not have:
        add("Setup", f"no mntq-*.json yet: {ME} has not finished a setup here")
    for c in have:
        cfg = read_json(c)
        args = cfg.get("args") or []
        pack = next((Path(args[args.index(k) + 1]) for k in ("--glm-pack", "--pack") if k in args[:-1]), None)
        ctx = args[args.index("--max-context") + 1] if "--max-context" in args[:-1] else "?"
        # the GGUF files (a GLM pack's shards) live in their own folder, not beside the pack (models_cfg/packs)
        d = (glm_shard_dir(cfg, pack) if config_family(cfg) == "glm" else pack.parent) if pack else None
        if config_family(cfg) == "deepseek":   # (mntq-ds4 runs its vision tower itself: on unless --vision off, #416)
            images = "off" if "--vision" in args[:-1] and args[args.index("--vision") + 1] == "off" else "on"
        elif config_family(cfg) == "minimax":   # (mntq-mm3's too: --vision on when the pack has it, left out without)
            images = "on" if flag_value(args, "--vision") == "on" else "off"
        else:
            images = "on" if cfg.get("vision") else "off"
        where = ""
        if d is not None and d.exists():
            gb = sum(p.stat().st_size for p in d.glob("*.gguf")) / 1e9
            where = (f"\nmodel folder {d}: {gb:.1f} GB of GGUF, {shutil.disk_usage(d).free / 1e9:.0f} GB free, "
                     f"{'a spinning hard disk' if rotational(d) else 'not a hard disk'}")
        add(f"Setup {c.name}", f"model {Q.config_label(cfg) or '?'} ({Q.config_key(cfg) or '?'}), context {ctx}, "
                               f"GPUs {cfg.get('gpu')}, images {images}, "
                               f"settings {json.dumps(cfg.get('env') or {})}" + where)
        log = Path(cfg.get("log") or c.with_suffix(".log"))
        if log.exists():
            text = log.read_text(encoding="utf-8", errors="replace").splitlines()
            picked = speed_lines(text)
            add(f"Engine log {log.name}: the speed and memory lines (last 80 of {len(picked)})", "\n".join(picked[-80:]))
            add(f"Engine log {log.name}: the last 25 lines", "\n".join(text[-25:]))
        else:
            add(f"Engine log {log.name}", "not written yet (start Mantiq once and ask it something)")
    bench_txt = ROOT / "mntq-bench.txt"
    if bench_txt.exists():
        add("Benchmark (mntq-bench.txt, from --bench)", bench_txt.read_text(encoding="utf-8", errors="replace"))
    out = ROOT / "mntq-report.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    say()
    ok(f"written: {out}")
    say("  Attach this file to your report (GitHub issue, X, or wherever you are asking). It has this PC's hardware,")
    say("  your Mantiq setup and the engine's speed lines - no API key, and your home folder is shown as ~.")
    say("  Best: run it right after a slow answer, so the log has that answer's numbers.")
    return 0


def bench_exe(cfg: dict) -> Path:
    """Which engine binary a HIP config's --bench should relaunch - config_family(cfg)'s target, through the same
    exe_for_target every build step uses, so this can't drift out of sync with either."""
    return exe_for_target({"deepseek": "mntq-ds4", "minimax": "mntq-mm3"}.get(config_family(cfg), "mntq"))


def bench_chat(family: str, tokenizer_dir: Path):
    """--bench's prompt for a question, in the model family's own chat format, thinking off: GLM's markers, DeepSeek's
    (#416), MiniMax's through its chat template as the server renders it (#549: it got GLM's markers)."""
    if family == "deepseek":
        return "<｜begin▁of▁sentence｜><｜User｜>{}<｜Assistant｜></think>".format
    if family == "minimax":
        from serve.frontend import ChatTemplate
        path = Path(tokenizer_dir) / "chat_template.jinja"
        tpl = ChatTemplate(path if path.exists() else ROOT / "tools" / "mm3" / "chat_template.jinja")
        return lambda q: tpl.render([{"role": "user", "content": q}], enable_thinking=False)
    if family == "qwen":       # (Qwen's turns, the think block closed: the answer itself)
        return "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n".format
    return "[gMASK]<sop><|user|>\n{}<|assistant|>\n</think>".format


def bench_gen_line(n_new: int, ids, multi: bool) -> str:
    """The GEN line --bench sends: an engine that runs several conversations (READY ... multi=<n>, a --parallel config)
    takes a request only with its id (#420, #509: 'GEN needs rid=<id>')."""
    return f"GEN {n_new} temperature=0{' rid=0' if multi else ''} " + ",".join(map(str, ids)) + "\n"


def bench_reply(line: str, multi: bool):
    """A DONE / ERR line's fields as a one-conversation engine writes them (several conversations: DONE <rid> ...,
    the id dropped); None for another request's line or one that is neither."""
    f = line.split()
    if not f or f[0] not in ("DONE", "ERR"):
        return None
    if multi and len(f) > 1 and f[1].isdigit():
        if f[1] != "0":
            return None
        f = f[:1] + f[2:]
    return f


def bench_decode_mean(results) -> tuple[float, int]:
    """The decode mean of --bench's answers and how many it covers: the answers of BENCH_MIN_ANSWER tokens or more (a
    short one - an answer the model ended early - says little about the speed, #549); all of them when none is."""
    dec = [r for r in results if r[0] == "decode"]
    full = [r for r in dec if r[3] >= BENCH_MIN_ANSWER] or dec
    return (sum(r[2] for r in full) / len(full) if full else 0.0), len(full)


def bench(cfg_path: Path, version: str) -> int:
    """--bench: a standard speed test of the installed model on this PC - decode (writing an answer) on three
    questions and prefill (reading a prompt) at 2k and 8k tokens of this folder's docs - through the engine alone, the
    way the dashboard starts it.  Writes mntq-bench.txt (--report includes it).  A few minutes."""
    import urllib.request
    cfg = read_json(cfg_path)
    select_build_backend(cfg.get("backend", "cuda"))
    if cfg.get("backend") == "hip":
        cfg["exe"] = str(bench_exe(cfg))
    port = cfg.get("port") or 7711
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
        fail(f"Mantiq is running (port {port}): the benchmark needs the GPU memory it holds",
             "stop it (Ctrl+C in its window), then run --bench again")
    except OSError:
        pass
    sys.path.insert(0, str(ROOT))
    import strata_tokenizer as ST

    import serve.server as SV  # the server's own engine command and environment
    args = cfg.get("args") or []
    pack = Path(args[args.index("--glm-pack") + 1]) if "--glm-pack" in args[:-1] else None
    tp = Path(cfg.get("tokenizer") or (pack / "tokenizer" if pack else ""))
    if not (tp / "vocab.json").exists():
        fail(f"{cfg_path.name}: the tokenizer is missing ({tp})", f"run {ME} --setup to repair it")
    tok = ST.Tokenizer.from_dir(tp)
    ctx = int(args[args.index("--max-context") + 1]) if "--max-context" in args[:-1] else 32768
    # The prefill prompts are the repo's own prose.  The README alone is shorter than they are, so it is
    # repeated until the longest prompt this context allows is covered (the engine reads a long English
    # prompt either way, and the slices below start at a different offset in each copy).
    text = (ROOT / "README.md").read_text(encoding="utf-8", errors="replace")
    doc = tok.encode(text)
    want = max([n for n in (2048, 8192) if n + 64 <= ctx] or [0])
    while doc and len(doc) < want:
        doc = doc + doc
    lens = [n for n in (2048, 8192) if n + 64 <= ctx and n <= len(doc)]
    log_path = ROOT / "mntq-bench.log"
    step(1, f"benchmark: {cfg_path.name} (loading the model first - a minute or a few)")
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        p = subprocess.Popen([cfg["exe"], "--serve"] + SV.engine_args(cfg), stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=log, text=True, env=SV.child_env(cfg),
                             cwd=cfg.get("cwd") or str(ROOT), bufsize=1)

        multi = False   # (READY ... multi=<n>: a --parallel config's engine - its requests carry an id)

        def gen(ids, n_new):
            p.stdin.write(bench_gen_line(n_new, ids, multi))
            p.stdin.flush()
            while True:
                line = p.stdout.readline()
                if not line:
                    fail("the engine stopped during the benchmark", f"its log: {log_path}")
                f = bench_reply(line, multi)
                if f is not None:
                    return f

        while True:
            line = p.stdout.readline()
            if not line:
                fail("the engine stopped while loading", f"its log: {log_path}")
            if line.startswith("READY"):
                multi = any(w.startswith("multi=") for w in line.split())
                break
        ok(f"loaded in {time.time() - t0:.0f} s")
        fmt = bench_chat(config_family(cfg), tp)   # (each family's own chat format, thinking off - #416, #549)
        chat = lambda q: tok.encode(fmt(q), parse_special=True)   # noqa: E731
        gen(chat("Say hello in five languages."), 64)          # warm-up: the first answer after a start is slower
        results = []
        for q in BENCH_TOPICS:
            f = gen(chat(q), 256)
            if f[0] == "DONE" and float(f[4]) > 0:
                results.append(("decode", q, int(f[1]) / float(f[4]) * 1000.0, int(f[1])))
                say(f"  decode  {results[-1][2]:6.1f} tokens/s   {q[:60]} ({f[1]} tokens)")
            elif f[0] == "ERR":
                warn("the engine refused a benchmark request: " + " ".join(f[1:]))
        if lens:                                            # warm-up: the first prompt after a start is slower
            gen(doc[-lens[0]:], 1)                          # (cold caches, issue #8); its opening is not reused below
        for i, n in enumerate(lens):
            f = gen(doc[i * 997:i * 997 + n], 1)            # different openings: nothing reused between them
            if f[0] == "DONE" and float(f[3]) > 0:
                results.append(("prefill", f"{n} tokens", n / float(f[3]) * 1000.0))
                say(f"  prefill {results[-1][2]:6.0f} tokens/s   a {n}-token prompt")
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        try:
            p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            p.kill()
    stats = speed_lines(log_path.read_text(encoding="utf-8", errors="replace").splitlines())
    mean, n_mean = bench_decode_mean(results)
    found = S.amd_gpus() if cfg.get("backend") == "hip" else S.gpus()
    if cfg.get("backend") == "hip" and SV.gpu_list(cfg):
        by_index = {g["index"]: g for g in found}
        found = [by_index[i] for i in SV.gpu_list(cfg) if i in by_index]
    gpus = ", ".join(f"{g['name']} {g['vram_gb']:.0f} GB" for g in found) or (
        {"metal": "the Apple GPU (Metal)", "cpu": "the CPU (mntq-cpu)",
         "vulkan": "this PC's GPU (ggml's Vulkan backend)"}.get(cfg.get("backend"), "?"))
    total, _ = mem_gb()
    lines = [f"Mantiq v{version} benchmark, {time.strftime('%Y-%m-%d %H:%M')}",
             f"GPUs: {gpus}; RAM {total:.0f} GB; CPU {S.cpu_info()[0]}",
             f"setup: {cfg_path.name}, context {ctx}, GPUs {cfg.get('gpu')}",
             f"decode (writing the answer): mean {mean:.1f} tokens/s over {n_mean} answers of up to 256 tokens "
             f"(greedy, thinking off)"]
    lines += [f"  {r[2]:6.1f} tokens/s  {r[1]}" + (f" ({r[3]} tokens: not in the mean)" if r[3] < BENCH_MIN_ANSWER and
                                                    n_mean < sum(x[0] == "decode" for x in results) else "")
              for r in results if r[0] == "decode"]
    lines += [f"prefill (reading the prompt): {r[2]:.0f} tokens/s, {r[1]}" for r in results if r[0] == "prefill"]
    lines += ["", "engine lines:"] + [x.replace(str(Path.home()), "~") for x in stats[-40:]]
    out = ROOT / "mntq-bench.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    say()
    for x in lines[:4 + len(results)]:
        say("  " + x)
    ok(f"written: {out} - attach it (with {ME} --report) to a speed report")
    return 0


def setup_screen(a, asks: bool = True) -> bool:
    """Whether the setup - or Mantiq, `asks` False: nothing to answer - runs on a screen of its own (tools/setup_tui.py):
    only with --screen, in a terminal (nor a setup with --yes: nobody there to answer).  Its library comes with Mantiq
    (TUI_WHEELS) and goes into .venv from there the first time: nothing is downloaded.  False: plain text, the default."""
    if not getattr(a, "screen", False) or (asks and getattr(a, "yes", False)) or os.environ.get("TERM") == "dumb" or \
            not (sys.stdin.isatty() and sys.stdout.isatty()):
        return False
    wheel = max(TUI_WHEELS.glob("textual-*.whl"), default=None)
    if wheel is None:
        return False
    want = wheel.name.split("-")[1]
    from importlib import invalidate_caches, metadata
    try:
        if metadata.version("textual") == want:
            return True
    except metadata.PackageNotFoundError:
        pass
    if sys.prefix == sys.base_prefix:                  # not Mantiq's .venv: nothing goes into a system Python
        return False
    say("  Preparing the setup's screen (Textual, from third_party/wheels: nothing is downloaded) ...")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "--no-index",
                        "--find-links", str(TUI_WHEELS), f"textual=={want}"], capture_output=True, text=True)
    if r.returncode != 0:
        why = (r.stderr or r.stdout).strip().splitlines()
        warn("the setup's screen could not be installed, so the setup runs in plain text" +
             (f" ({why[-1]})" if why else ""))
        return False
    invalidate_caches()
    return True


def write_config_ds4(a, pc: dict, meta: dict, pack: Path, ctx: int, models: Path, d: Path,
                     quant: str = "exl3", vision: bool | None = None) -> Path:
    """mntq-ds4.json and run-mntq-ds4.sh.  A setup again keeps what the config before says that this one does not
    ask: the engine settings below, the thinking level and sampling, where the server listens and its key.  vision:
    whether the engine runs the vision tower (default: the EXL3 quant's own; a GGUF's when its pack has one)."""
    step(8, "the configuration and the start script")
    port = a.port or 7711
    hip = pc.get("backend") == "hip"
    cfg_path = ROOT / ("mntq-ds4-hip.json" if hip else "mntq-ds4.json")
    old = read_json(cfg_path)
    # --tp is the tensor-parallel group: two equal GPUs per group (a GPU without an equal neighbour runs
    # its layers alone).  On one GPU that group must be the GPU itself: with --tp 2 the prompt path falls
    # back to 16-token windows, and the chunked path (--threads on there) is what makes prompts fast.
    # Measured on an RTX 4000 Ada 20 GB, one GPU: --tp 1 --threads on reads a 2.7K-token prompt at
    # 205 tok/s against 103 with --tp 2, and a 63.8K one at 595 against 571 (decode 10.8 against 8.5).
    gpus = len(pc["gpus"])
    args = ["--pack", str(pack), "--max-context", str(ctx), "--tp", str(min(2, gpus))]
    if gpus <= 1 and "--threads" not in args[:-1]:
        args += ["--threads", "on"]
    # (--tp follows the GPUs chosen now: the config before's is kept only for the same GPUs - #436, two GPUs -> one
    #  kept --tp 2 and the engine failed later)
    same_gpus = tp_keepable(old, pc)
    kept = keep_args(old.get("args") or [], args, (("--tp",) if same_gpus else ()) +
                     ("--prefill-chunk", "--reserve-mib", "--vram-experts", "--cpu-threads", "--threads", "--dspark",
                      "--dspark-conf", "--expert-profile", "--mmap-experts", "--parallel", "--ssd-cache",
                      "--ssd-policy"))
    if getattr(a, "parallel", None):   # given now: written, and a later setup keeps it
        set_arg(args, "--parallel", a.parallel)
        ok(f"answers at once: {a.parallel} (--parallel; each its own context's caches in VRAM)")
    if not same_gpus and flag_value(old.get("args") or [], "--tp") not in (None, flag_value(args, "--tp")):
        ok(f"--tp {flag_value(args, '--tp')} for the GPU{'s' if gpus != 1 else ''} chosen now (the config before had "
           f"--tp {flag_value(old['args'], '--tp')} for GPUs {old.get('gpu')})")
    if getattr(a, "mmap_experts", None):   # given now: written, and a later setup keeps it (issue #422)
        set_arg(args, "--mmap-experts", a.mmap_experts)
        ok(f"the CPU lane's experts: --mmap-experts {a.mmap_experts}")
    if vision is None:                   # (a GGUF has none of its own: vision_pack.py's, when the pack has it)
        vision = quant in DS4_EXL3 or ds4_pack_has_vision(pack)
    # (the EXL3 quant's tower is the same as the GGUF's - the checkpoint's vision.* in the pack, the same BF16 cuBLAS
    #  GEMMs (src/ds4/ds4_vision.cu) - so it reads pictures on every GPU the model runs on, V100 included)
    if a.no_vision or not vision:
        args += ["--vision", "off"]
    if "--dspark" not in args[:-1] and CDS.has_drafter({"args": args}):
        args += ["--dspark", "none"]                   # (until the speed calibration finds that drafting pays here)
    if getattr(a, "vram_reserve_mib", None) is not None:   # given now: written, and a later setup keeps it
        set_arg(args, "--reserve-mib", a.vram_reserve_mib)
        ok(f"VRAM kept free on each GPU: {a.vram_reserve_mib} MiB (--vram-reserve-mib)")
    elif hip and "--reserve-mib" not in args[:-1]:
        mib = hip_reserve_mib(pc["gpus"])
        set_arg(args, "--reserve-mib", mib)
        ok(f"VRAM kept free on each GPU: {mib} MiB (the desktop and other programs on an AMD GPU allocate beside the "
           "engine; --vram-reserve-mib changes it)")
    cfg = {"exe": str(DS4_EXE), "args": args, "cwd": str(ROOT), "tokenizer": str(pack / "tokenizer"),
           **({"backend": "hip"} if hip else {}),
           "model_name": DS4_ABL_MODEL_NAME if quant in DS4_ABL else DS4_MODEL_NAME,
           "gpu": [g["index"] for g in pc["gpus"]],
           "sampling": dict(DS4_SAMPLING), "reasoning_effort": DS4_EFFORT,   # (the model's own, every setup)
           "lib_dirs": meta.get("lib_dirs") or old.get("lib_dirs") or [], "port": port}
    for k in ("host", "api_key", "cors_origins", "mcp_servers"):
        if old.get(k) is not None:
            cfg[k] = old[k]
            kept.append(k)
    env = {**(old.get("env") or {}), **parse_env(a.env)}
    if env:
        cfg["env"] = env
    if a.host:
        cfg["host"] = a.host
    if a.api_key:
        cfg["api_key"] = a.api_key
    if kept:
        ok("kept from the config before: " + ", ".join(kept))
    cfg["log"] = str(cfg_path.with_suffix(".log"))
    cfg["installer"] = {"family": "deepseek", "models_dir": str(models), "quant": DS4, "ds4_quant": quant,
                        "model_dir": str(d), "written": time.strftime("%Y-%m-%d %H:%M")}
    cal = saved_calibration(cfg, any_context=True)     # --tp and the CPU threads tuned on this PC for this quant before
    if cal is not None and isinstance(cal.get("args"), dict):
        had = [f for f in CAL4.KEYS if f in (old.get("args") or [])[:-1] and   # (the config before's own values win,
               (f != "--tp" or same_gpus)]                                       #  its --tp for the same GPUs only)
        new = {k: v for k, v in cal["args"].items() if k not in had}
        if new:
            cfg["args"] = CAL4.apply(cfg["args"], new)
            ok("the settings tuned for this PC earlier are used" + (f" ({cal['date']})" if cal.get("date") else "") +
               f": {ds4_tuned(new)}")
            if cal.get("context"):
                ok(f"(tuned at context {cal['context']}: {ME} --calibrate tunes this context too)")
    atomic_write_json(cfg_path, N.env_out(cfg))
    ok(f"config: {cfg_path}")
    ok(f"start script: {write_run_script(cfg_path, port)}")
    if ds4_seed_profile(cfg):
        ok("expert profile: the pack starts from DeepSeek's shipped one (the most-routed experts placed in VRAM and "
           "read ahead first); the engine adds what this PC routes to it")
    return cfg_path


def write_config_mm3(a, pc: dict, meta: dict, pack: Path, ctx: int, models: Path, d: Path,
                     quant: str = "exl3", own: bool = False) -> Path:
    """mntq-mm3.json and run-mntq-mm3.sh (a Mantiq GGUF quant: mntq-minimax-mntq-xs.json - mntq_quants.config_stem).  A
    setup again keeps what the config before says that this one does not ask: the engine settings below, the thinking
    level and sampling, where the server listens and its key - a GGUF quant's first config takes them from the EXL3
    one (they shared mntq-mm3.json before the naming scheme; such a config of this quant is moved to its new name)."""
    step(8, "the configuration and the start script")
    port = a.port or 7711
    hip = pc.get("backend") == "hip"   # (AMD: a GGUF quant - a config of its own, as DeepSeek's)
    suffix = "-hip" if hip else ""
    legacy = ROOT / f"mntq-mm3{suffix}.json"
    cfg_path = ROOT / f"{Q.config_stem('minimax', quant) or 'mntq-mm3'}{suffix}.json"
    if own:   # (a folder of your own: a config of its own, named after the folder - the pinned quant's stays as it is)
        cfg_path = ROOT / f"mntq-{re.sub(r'[^a-z0-9._-]+', '-', d.name.lower()).strip('-') or 'mm3-own'}{suffix}.json"
    old = read_json(cfg_path) if cfg_path.exists() else {} if own else read_json(legacy)
    moved = not own and cfg_path != legacy and (old.get("installer") or {}).get("mm3_quant") == quant and \
        not cfg_path.exists()
    gguf = quant != "exl3"
    args = ["--pack", str(pack), "--max-context", str(ctx)]
    if MM3_PROFILE.exists():
        args += ["--profile", str(MM3_PROFILE)]
    # (a GGUF: the layer split - the EXL3 config's tensor-parallel settings not kept; pictures / drafting as its pack
    #  has them: a kept --vision on without a tower in the pack dropped)
    # (--tp: the config before's for the same GPUs only, else worked out again below from the GPUs chosen now - #436)
    keep = ("--chunk", "--staging", "--cpu-threads", "--reserve-gb", "--resident-cap", "--kv-cache", "--kv-streaming",
            "--kv-resident", "--dspark", "--dspark-conf", "--vision-gpu", "--parallel") + \
        (() if gguf else (("--tp",) if tp_keepable(old, pc) else ()) + ("--cache-gb",))
    kept = keep_args(old.get("args") or [], args, keep)
    if getattr(a, "parallel", None):   # given now: written, and a later setup keeps it
        set_arg(args, "--parallel", a.parallel)
        ok(f"answers at once: {a.parallel} (--parallel; each its own KV cache in VRAM)")
    par = int(flag_value(args, "--parallel") or 1)
    if "--vision" in args[:-1] and args[args.index("--vision") + 1] == "on" and not mm3_pack_has_vision(pack):
        i = args.index("--vision")
        del args[i:i + 2]
    has_draft = "dspark.num_hidden_layers" in (pack / "mm3.txt").read_text(encoding="utf-8")
    for k in ("--dspark", "--dspark-conf"):
        if k in args[:-1] and not has_draft:
            i = args.index(k)
            del args[i:i + 2]
    # KV streaming (mntq-mm3 --kv-streaming on), as the GLM engine's: 32768 positions of each layer's K / V in VRAM
    # (--kv-resident N sets another window), all of them in pinned RAM - a longer context leaves the VRAM to experts;
    # MM3_KV_BYTES of RAM a context token by the cache's format (BF16: 15 GB at 128K, 120 GB at 1M)
    # (--parallel above 1: the engine runs each conversation's whole cache in VRAM and turns streaming off with a NOTE -
    #  so a new config does not ask for it; one kept from the config before stays, for the day --parallel is 1 again)
    if "--kv-streaming" not in args[:-1] and par <= 1:
        args += ["--kv-streaming", "on"]
    # tensor parallel (mntq-mm3 --tp): the GPUs in groups of 4 (or 2), the first alone when the others make whole
    # groups - each layer's work spread over a group's GPUs; on 3090 + 8 x 5060 Ti decode 27.7 -> 38 tok/s (code),
    # ~19 -> 32 (prose), prompts 35-70 -> ~100 tok/s
    n = len(pc["gpus"])
    if "--tp" not in args[:-1] and not gguf:   # (a GGUF pack: the layer split - mntq-mm3's tensor parallel is EXL3's)
        for tp in (4, 2):
            if n > tp and ((n - 1) % tp == 0 or n % tp == 0):
                args += ["--tp", str(tp)]
                break
    # DSpark (the draft in the pack: tools/mm3/pack.py indexes dspark/): drafts verified by the model, the same tokens
    # it would answer alone - about 1.6x the decode on the 3090 + 8x 5060 Ti it was measured on, but where most experts
    # run on the CPU the drafts' windows cost more than they save (DeepSeek's lesson): off until this PC's speed
    # calibration (tools/calibrate_ds4.py, as DeepSeek's) or the user's choice says it pays (set_up_mm3)
    if "--dspark" not in args[:-1] and "dspark.num_hidden_layers" in (pack / "mm3.txt").read_text(encoding="utf-8"):
        args += ["--dspark", "off"]
    # pictures, ON by default: the pack's vision tower in the engine (in RAM, on a GPU only during a picture) - a setup
    # again turns them on (a config's --vision off is not kept); --no-vision frees it for experts
    if getattr(a, "no_vision", False):
        set_arg(args, "--vision", "off")
    elif mm3_pack_has_vision(pack):
        set_arg(args, "--vision", "on")
    if hip and "--reserve-gb" not in args[:-1]:   # (as DeepSeek's on AMD: the desktop's allocations beside the engine)
        mib = hip_reserve_mib(pc["gpus"])
        set_arg(args, "--reserve-gb", f"{mib / 1024:.1f}")
        ok(f"VRAM kept free on each GPU: {mib / 1024:.1f} GB (the desktop and other programs on an AMD GPU allocate "
           "beside the engine)")
    cfg = {"exe": str(MM3_EXE), "args": args, "cwd": str(ROOT), "tokenizer": str(pack / "tokenizer"),
           **({"backend": "hip"} if hip else {}),
           "model_name": MM3_MODEL_NAME, "gpu": [g["index"] for g in pc["gpus"]],
           # (the model's own, every setup - an EXL3 folder of the user's own: its generation_config.json's)
           "sampling": folder_sampling(d, MM3_SAMPLING) if own else dict(MM3_SAMPLING),
           "reasoning_effort": MM3_EFFORT,
           "lib_dirs": meta.get("lib_dirs") or old.get("lib_dirs") or [], "port": port}
    for k in ("host", "api_key", "cors_origins", "mcp_servers"):
        if old.get(k) is not None:
            cfg[k] = old[k]
            kept.append(k)
    env = {**(old.get("env") or {}), **parse_env(a.env)}
    if env:
        cfg["env"] = env
    if a.host:
        cfg["host"] = a.host
    if a.api_key:
        cfg["api_key"] = a.api_key
    if kept:
        ok("kept from the config before: " + ", ".join(kept))
    cfg["log"] = str(cfg_path.with_suffix(".log"))
    cfg["installer"] = {"family": "minimax", "models_dir": str(models),
                        "quant": MM3 if quant == "exl3" else MM3_QUANTS[quant], "mm3_quant": quant,
                        "model_dir": str(d), **({"own": True} if own else {}),
                        "written": time.strftime("%Y-%m-%d %H:%M")}
    atomic_write_json(cfg_path, N.env_out(cfg))
    ok(f"config: {cfg_path}")
    ok(f"start script: {write_run_script(cfg_path, port)}")
    if moved:   # (this quant's config under the name before: its dashboard settings come along, the old files go)
        shared = legacy.with_suffix(".shared-settings.json")
        if shared.exists() and not cfg_path.with_suffix(".shared-settings.json").exists():
            shared.replace(cfg_path.with_suffix(".shared-settings.json"))
        for p in (legacy, ROOT / f"run-{legacy.stem}.{'bat' if WIN else 'sh'}"):
            p.unlink(missing_ok=True)
        ok(f"{legacy.name} (this quant's config before) is now {cfg_path.name}")
    if MM3_PROFILE.exists():
        ok("expert profile: the most-routed experts (data/expert-profile-mm3.bin) are placed in VRAM")
    return cfg_path


def write_config_qwen(a, pc: dict, meta: dict, pack: Path, gguf: Path, ctx: int, models: Path, d: Path,
                      vision: dict | None = None) -> Path:
    """mntq-cyber-frost.json (mntq-cyber-frost-hip.json on AMD) and its start script.  A setup again keeps what the
    config before says that this one does not ask: its engine settings, the thinking level and sampling, where the
    server listens and its key."""
    step(8, "the configuration and the start script")
    port = a.port or 7711
    hip = pc.get("backend") == "hip"
    cfg_path = ROOT / f"{Q.config_stem('qwen', 'q5_k_m')}{'-hip' if hip else ''}.json"
    old = read_json(cfg_path)
    profile = qwen_expert_profile(pack)                # (this model's own ranking, built inside the pack if the pack
                                                       #  was stamped before this call existed)
    # the Qwen path, the settings the working configs are tuned to (SignOfFour): the pack, the model file for its
    # native weights and its n-gram table, decode windows of up to 4 tokens (prompt-lookup drafts, --suffix-draft),
    # MTP drafts off (--mtp-max-t 1), prompts read in adaptive chunks (--prefill auto: the largest the expert cache
    # can lend, up to 8192) and stopping at the model's own end token, the experts re-picked every 16 rounds, the
    # expert cache sized from the free VRAM
    args = ["--pack", str(pack), "--native", str(gguf), "--ple-gguf", str(gguf), "--max-context", str(ctx),
            "--spec", "4", "--prompt-window", "16", "--suffix-draft", "4", "--mtp-max-t", "1",
            "--expert-cache", "auto", "--prefill", "auto", "--stop-eos", "--adapt-every", "16", "--kv", QWEN_KV]
    if profile:
        args += ["--expert-profile", str(profile), "--expert-profile-save", str(profile)]
    if vision:                                         # (pictures: GENI requests, each image's rows at its pad tokens)
        args.append("--vision")
    kept = keep_args(old.get("args") or [], args, ("--mtp-max-t", "--kv", "--vram-reserve-mib", "--pool-workers",
                                                   "--experts-from-gguf"))
    cfg = {"exe": str(EXE), "args": args, "cwd": str(ROOT), "tokenizer": str(pack / "tokenizer"),
           **({"backend": "hip"} if hip else {}),
           "model_name": QWEN_MODEL_NAME, "gpu": [g["index"] for g in pc["gpus"]],
           "sampling": dict(QWEN_SAMPLING), "reasoning_effort": QWEN_EFFORT,   # (the model's own, every setup)
           "lib_dirs": meta.get("lib_dirs") or old.get("lib_dirs") or [], "port": port,
           **({"vision": vision} if vision else {})}
    for k in ("host", "api_key", "cors_origins", "mcp_servers", "layer_split"):
        if old.get(k) is not None:
            cfg[k] = old[k]
            kept.append(k)
    # Do NOT force a headroom here: the engine picks a safe one (12% of RAM, at least 6 GiB).  A hard-coded 2 GiB
    # starves cuBLAS on a 32 GB PC with a ~20 GB model (cublasCreate failed, the engine never starts).  A config
    # before and --env still win below.
    env = {}
    env.update(old.get("env") or {})
    env.update(parse_env(a.env))
    if env:
        cfg["env"] = env
    if a.host:
        cfg["host"] = a.host
    if a.api_key:
        cfg["api_key"] = a.api_key
    if kept:
        ok("kept from the config before: " + ", ".join(kept))
    cfg["log"] = str(cfg_path.with_suffix(".log"))
    cfg["installer"] = {"family": "qwen", "models_dir": str(models), "quant": QWEN, "qwen_quant": "q5_k_m",
                        "model_dir": str(d), "written": time.strftime("%Y-%m-%d %H:%M")}
    atomic_write_json(cfg_path, N.env_out(cfg))
    ok(f"config: {cfg_path}")
    ok(f"start script: {write_run_script(cfg_path, port)}")
    # A fresh install builds its own VRAM residency table from this model's own routing, not from a shipped
    # ranking: that is what makes the decode profile general across models instead of tuned for one file.
    if not os.environ.get("MNTQ_SKIP_PROFILE_CAPTURE"):
        refresh_qwen_profiles(only=cfg_path)
    return cfg_path


def qwen_decode_rate(cfg: dict, ids: list, extra: list, log) -> float | None:
    """The config's engine through its server protocol, as the dashboard runs it (a layer split over several GPUs
    works only there): a warm-up answer, then `ids` answered greedily, 192 tokens - its decode rate, or None."""
    sys.path.insert(0, str(ROOT))
    import serve.server as SV
    try:
        p = subprocess.Popen([cfg["exe"], "--serve"] + SV.engine_args(cfg) + extra, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=log, text=True, env=SV.child_env(cfg),
                             cwd=cfg.get("cwd") or str(ROOT), bufsize=1)
    except OSError:
        return None

    def gen(n_new):
        p.stdin.write(f"GEN {n_new} temperature=0 " + ",".join(map(str, ids)) + "\n")
        p.stdin.flush()
        for line in p.stdout:
            if line.startswith("DONE") or line.startswith("ERR"):
                return line.split()
        return ["EOF"]

    try:
        for line in p.stdout:
            if line.startswith("READY"):
                break
        else:
            return None
        gen(32)                                          # (warm-up: the first answer after a start is slower)
        f = gen(192)
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.wait(timeout=120)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        p.kill()
        return None
    # DONE <generated> <prompt> <prompt ms> <decode ms> ...
    return int(f[1]) / float(f[4]) * 1000.0 if f[0] == "DONE" and len(f) > 4 and float(f[4]) > 0 else None


def qwen_draft_calibration(cfg_path: Path) -> bool | None:
    """The MTP drafter, measured on this PC: the same answer decoded with its drafts and without them (the engine's
    own decode rate, greedy - the same tokens either way).  The engine's server always loads the drafter (--mtp); its
    drafts are turned off with --mtp-max-t 1 (windows of one token, prompt-lookup drafts only), kept only when drafting
    is not at least 3% faster.  True / False: drafting on / off; None: not measured (the reason said)."""
    cfg = read_json(cfg_path)
    args = cfg.get("args") or []
    pack = Path(args[args.index("--pack") + 1])
    mtp = pack / "mtp"
    if not (mtp / "dense.txt").exists():
        warn("no MTP drafter in the pack: decoding without it")
        return None
    sys.path.insert(0, str(ROOT / "tools"))
    import strata_tokenizer as ST
    tok = ST.Tokenizer.from_dir(Path(cfg["tokenizer"]))
    ids = tok.encode("<|im_start|>user\n" + BENCH_TOPICS[0] + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                     parse_special=True)
    for k in ("--mtp", "--mtp-max-t"):
        if k in args[:-1]:
            i = args.index(k)
            del args[i:i + 2]
    args += ["--mtp", str(mtp)]
    say()
    say("  Measuring the MTP drafter on this PC: the same answer written with and without it (the model loads twice,")
    say("  a few minutes) ...")
    with open(ROOT / "mntq-mtp-calibration.log", "w", encoding="utf-8") as log:
        off = qwen_decode_rate(dict(cfg, args=args), ids, ["--mtp-max-t", "1"], log)
        on = qwen_decode_rate(dict(cfg, args=args), ids, [], log)
    if off is None or on is None:
        warn("the drafter could not be measured (mntq-mtp-calibration.log says why): decoding without it")
        return None
    use = on >= off * 1.03
    if not use:
        args += ["--mtp-max-t", "1"]
    cfg["args"] = args
    cfg.setdefault("installer", {})["mtp_calibration"] = {"off": off, "on": on, "date": time.strftime("%Y-%m-%d")}
    atomic_write_json(cfg_path, N.env_out(cfg))
    ok(f"MTP drafting {'ON' if use else 'off'}: {on / off:.2f}x the decode without it on this PC")
    return use


def write_config_qwen_moe(a, pc: dict, meta: dict, pack: Path, gguf: Path, ctx: int, models: Path, d: Path,
                          model: str) -> Path:
    """The model's config (mntq-qwen38-distill.json for the distill, mntq-escha-w2.json for Escha-W2; …-hip.json on
    AMD) and its start script.  A setup again keeps what the config before says that this one does not ask: its engine
    settings, the thinking level and sampling, where the server listens and its key."""
    e = QWEN_MOE_MODELS[model]
    step(8, "the configuration and the start script")
    port = a.port or 7711
    hip = pc.get("backend") == "hip"
    cfg_path = ROOT / f"{Q.config_stem('qwen', e['key'])}{'-hip' if hip else ''}.json"
    old = read_json(cfg_path)
    # the same Qwen path as CYBER-FROST's, without the pieces a qwen35moe file has none of: no --ple-gguf (no n-gram
    # table to open); prompts read in adaptive chunks (--prefill auto: qwen35moe's own chunked prompt path sizes the
    # chunk from the free VRAM, up to 8192).  --mtp carries the drafter the setup
    # built from the model's NextN block when it has one (--mtp-max-t 2: drafts of up to two tokens), and the engine's
    # prompt lookup (--suffix-draft) drafts alongside it.  --expert-profile carries this model's own file, built inside
    # its pack (qwen_expert_profile: --spec needs the device residency table the profile builds), and
    # --expert-profile-save writes back what the tiers learn, so a served model's ranking is its own and improves.
    mtp = (pack / "mtp" / "dense.txt").exists()
    args = ["--pack", str(pack), "--native", str(gguf), "--max-context", str(ctx),
            "--spec", "4", "--prompt-window", "16", "--suffix-draft", "4", "--mtp-max-t", "2" if mtp else "1",
            "--expert-cache", "auto", "--prefill", "auto", "--stop-eos", "--adapt-every", "16", "--kv", QWEN_KV]
    if mtp:
        args += ["--mtp", str(pack / "mtp")]
    prof = qwen_expert_profile(pack)
    if prof:
        args += ["--expert-profile", str(prof), "--expert-profile-save", str(prof)]
    kept = keep_args(old.get("args") or [], args, ("--mtp-max-t", "--kv", "--vram-reserve-mib", "--pool-workers",
                                                   "--experts-from-gguf"))
    cfg = {"exe": str(EXE), "args": args, "cwd": str(ROOT), "tokenizer": str(pack / "tokenizer"),
           **({"backend": "hip"} if hip else {}),
           "model_name": e["model_name"], "gpu": [g["index"] for g in pc["gpus"]],
           "sampling": dict(QWEN_SAMPLING), "reasoning_effort": QWEN_EFFORT,   # (the family's own, every setup)
           "lib_dirs": meta.get("lib_dirs") or old.get("lib_dirs") or [], "port": port}
    for k in ("host", "api_key", "cors_origins", "mcp_servers", "layer_split"):
        if old.get(k) is not None:
            cfg[k] = old[k]
            kept.append(k)
    # Do NOT force a headroom: the engine's default (12% of RAM, >= 6 GiB) is safe; a hard 2 GiB starves cuBLAS on a
    # 32 GB PC with a ~20 GB model.  A config before and --env still win below.
    env = {}
    env.update(old.get("env") or {})
    env.update(parse_env(a.env))
    if env:
        cfg["env"] = env
    if a.host:
        cfg["host"] = a.host
    if a.api_key:
        cfg["api_key"] = a.api_key
    if kept:
        ok("kept from the config before: " + ", ".join(kept))
    cfg["log"] = str(cfg_path.with_suffix(".log"))
    # (no "gguf" key: this one's config name is the setup's own, and normalize_model_names renames every config that
    #  carries a GGUF path to that file's own name - model_dir is what the Models page deletes it by)
    cfg["installer"] = {"family": "qwen", "qwen_model": model, "models_dir": str(models), "quant": e["quant"],
                        "qwen_quant": e["key"], "model_dir": str(d), "draft": "mtp" if mtp else "none",
                        "written": time.strftime("%Y-%m-%d %H:%M")}
    atomic_write_json(cfg_path, N.env_out(cfg))
    ok(f"config: {cfg_path}")
    ok(f"start script: {write_run_script(cfg_path, port)}")
    return cfg_path

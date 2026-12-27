#!/usr/bin/env python3
"""Mantiq - set up and start GLM-5.3-Flash, DeepSeek-V4.1-Flash-1017, MiniMax-M3.1-Flash or Qwen-3.8-Flash-Next
(CYBER-FROST) on your own GPU(s).  Qwen-3.8-Flash-Next (CYBER-FROST): CUDA from V100 on and HIP, Linux and Windows, pictures too.
GLM-5.3-Flash: CUDA on Linux and Windows (experimental); HIP: experimental gfx1100/gfx1201/gfx1151 (gfx1030: not
validated), Linux and Windows, text only; Metal: experimental, macOS on Apple Silicon, GLM-5.3-Flash only, text only,
one conversation at a time; Vulkan: ggml's Vulkan backend on a GPU with no CUDA and no HIP, text only.
DeepSeek-V4.1-Flash-1017 and MiniMax-M3.1-Flash: CUDA from V100 on, Linux
and Windows; their GGUFs on HIP too (their EXL3 quants: experimental there).
The quants are named model first, then the tier by the experts' bits (XS, S, M, L): --model glm-mntq-s,
deepseek-mntq-xs, minimax-mntq-xs ... (tools/mntq_quants.py); every name used before still works.

    ./mntq.sh                 the first run sets everything up and starts the dashboard; later runs just start it
    ./mntq.sh --setup         set up again (other GPUs, another context length, another model folder)
    ./mntq.sh --check         only check this PC
    ./mntq.sh --backend hip --gpu 0 --check    check an RX 7900 XT / XTX with system ROCm 7

On Windows START-MNTQ.bat takes the same options.  Both make the private Python environment (.venv) and run this
file.  Its helpers (setup.py) do the PC checks, pip, llama.cpp's source and resumable downloads.

Plain text in the terminal by default, as before.  With --screen, in a terminal, the setup runs on a screen of its own
(tools/setup_tui.py): the steps, what runs now with a progress bar, and the questions as menus - then Mantiq runs on the
same screen, and every later start too: its dashboard (the Monitor's numbers from the engine's GET /metrics), its
server's output, Ctrl+C stops it.  Its library, Textual, comes with Mantiq (third_party/wheels) and goes into .venv
from there - nothing is downloaded.  --yes: the setup in plain text.

What the first run does (each step is skipped when it is already done) - first it asks which model: GLM-5.3-Flash
(the steps below) or DeepSeek-V4.1-Flash-1017 (the same steps for its own engine, build/mntq-ds4: LibertAIDAI's EXL3
quant at 2.9 bits, 211 GB, and its two Engram tables from DeepSeek's base repo, 203 GB; its pack is tools/ds4/pack.py's;
its vision tower runs in the engine - a GGUF's comes from DeepSeek's own checkpoint, 0.97 GB, shown and asked first;
no tuning step - it balances its own split):

  1. checks the PC: NVIDIA GPU(s) of compute capability 7.0+ (6.x, Pascal: experimental), driver, CUDA toolkit (nvcc),
     the C++ compiler (g++; on Windows Visual Studio's Build Tools - 2019/2022 always, 2026 with CUDA 13.2+), CMake,
     RAM, CPU; HIP checks AMD gfx1100/gfx1201/gfx1151 and ROCm 7 instead
     (on Windows AMD's ROCm SDK wheels in .venv, offered when they are not there)
  2. asks: which GPUs (one, or several that split the layers), how much context, which model to download (GLM-5.3 ·
     Maya-S, Maya-S24, Maya-M, Maya-M-Derisked or Maya-L; or turboderp's EXL3 quant at 3.05 or 4.05 bits or the
     self-calibrated one at 4.10, experimental: NVIDIA, and AMD)
  3. Python packages into .venv, llama.cpp's source at the pinned commit (it lists them and asks first)
  4. compiles the engine (`build/mntq`, or `build-hip/mntq`) for your GPU(s): 10-30 minutes, once
  5. the model: GGUF files you already have (--gguf-dir), or a download it shows you first - the exact commands
     and the size - and starts only after you answer y (or pass --download-model)
  6. builds the pack (the engine's index of the model files) inside the model folder
  7. images: compiles the vision encoder (`build-vision/bin/mntq-vision`) and fetches the model's vision files
     (1.1 GB, shown and asked first like the model; --no-vision skips it)
  8. writes mntq-<model>.json and run-mntq-<model>.sh (.bat on Windows) - with the settings tuned for this PC
     earlier, or it offers the tuning (./mntq.sh --calibrate does it any time) - and starts the dashboard on
     http://127.0.0.1:7711

The tuning (tools/calibrate_glm.py): decode speed measured with a few splits of the RAM-tier
experts between the CPU and the PCIe link, with fewer and more CPU threads, and - when part of the model is read from
the SSD - with smaller disk reads, in one engine run (~10-15 minutes, the model loads first); a setting is kept when
it is more than 3% faster than the engine's own choice.  The result goes into the config's "env" (STRATA_GLM_PCIE_SHARE,
STRATA_GLM_CPU_LANE, STRATA_GLM_READ_CHUNKS) and into ~/.config/project-mantiq/calibration.json for this PC, model and
context, so a setup again keeps it.  DeepSeek-V4.1-Flash-1017's (tools/calibrate_ds4_tp.py, ./mntq.sh --calibrate only):
decode speed with each --tp that groups the GPUs differently and with fewer CPU threads, an engine start each (~25-40
minutes on 9 GPUs); a setting is kept when it is more than 5% faster and still reads a long prompt at 60% of the
config's own speed.  The result goes into the config's args (--tp, --cpu-threads) and into calibration.json.

Nothing is installed system-wide: a missing tool is reported with the command that installs it.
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
from dataclasses import dataclass, field
from pathlib import Path

from mantiq_core.builder import (  # noqa: F401
    BuildPaths,
    _stamp_geometry,
    _sync_build_globals,
    arch_setting,
    build_step,
    built_backend,
    cached_generator,
    cmake_steps,
    cmdline,
    compile_engine,
    compile_engine_cpu,
    compile_engine_hip,
    compile_engine_metal,
    compile_engine_vulkan,
    compile_vision,
    copy_hip_dlls,
    cuda_lib_dirs,
    engine_built,
    engine_name,
    exe_for_target,
    find_nvcc,
    get_build_paths,
    hip_clang,
    hip_toolchain,
    nvcc_candidates,
    nvcc_range,
    path_unquoted,
    pick_nvcc,
    q4lite_exe,
    refresh_engine,
    select_build_backend,
    shell_join,
    toolchain_for,
    toolkit_hint,
    toolkit_root_defs,
    tools_step,
    vs_2026,
    vs_env,
    vulkan_sdk,
)
from mantiq_core.connect import (  # noqa: F401
    SUPPORTED_HARNESSES,
    CheckResult,
    ConnectTarget,
    ConnectWriteResult,
    audit_config,
    config_path_for,
    merge_provider_config,
    probe_server,
    probe_tool_call,
    provider_config,
    resolve_target,
    run_connect,
    write_connect_config,
)

# Re-exports (backward compatible): every symbol the monolithic mntq.py defined is still
# reachable as mntq.<name>, now defined in mantiq_core (see mantiq_core/__init__.py for the
# map).  Imports are explicit and grouped by defining module; __all__ below is the root
# module's deterministic export list (core modules carry their own __all__ tables).
from mantiq_core.constants import (  # noqa: F401
    BENCH_MIN_ANSWER,
    BENCH_TOPICS,
    BUILD,
    BUILD_DIRS,
    CAL,
    CAL4,
    CAL_STORE,
    CD,
    CDS,
    CONTEXTS,
    CPF,
    CURL_RESUME,
    DEFAULT_CONTEXT,
    DFLASH,
    DL_JOBS,
    DL_STUCK,
    DRAFTS,
    DS4,
    DS4_35,
    DS4_ABL,
    DS4_ABL_ALIAS,
    DS4_ABL_MODEL_NAME,
    DS4_BY_HAND,
    DS4_CONTEXTS,
    DS4_DEFAULT_CONTEXT,
    DS4_DEFAULT_QUANT,
    DS4_EFFORT,
    DS4_EXE,
    DS4_EXL3,
    DS4_GGUF_MANIFEST,
    DS4_GGUF_MIN_CC,
    DS4_GGUF_PACK_TOOLS,
    DS4_KV_BYTES,
    DS4_MANIFEST,
    DS4_MEMORY_GB,
    DS4_MIN_CC,
    DS4_MNTQ,
    DS4_MODEL_NAME,
    DS4_PACK_TOOLS,
    DS4_PROFILE,
    DS4_QUANTS,
    DS4_RECOMMENDED_CONTEXT,
    DS4_SAMPLING,
    DS4_UD,
    DS4_UD_LISTED,
    EFFORT,
    EXE,
    EXL3_GGUF,
    FAMILIES,
    GGML_BACKENDS,
    GGUF_SAMPLING,
    GLM_ARCHS,
    GLM_PROFILE_LAYERS,
    HERE,
    HF,
    HIP_ARCHS,
    HIP_ARCHS_UNVALIDATED,
    HIP_ARCHS_WAVE64,
    KV_STREAMING,
    MAX_GPUS,
    ME,
    MI,
    MIN_CC,
    MM3,
    MM3_ALL_PLATFORMS,
    MM3_COMPANIONS,
    MM3_CONTEXTS,
    MM3_DEFAULT_CONTEXT,
    MM3_DIR,
    MM3_EFFORT,
    MM3_EXE,
    MM3_GGUF_MANIFEST,
    MM3_GGUF_MIN_CC,
    MM3_GGUF_PACK_TOOLS,
    MM3_INDEX_BYTES,
    MM3_KV_BYTES,
    MM3_KV_FORMAT,
    MM3_KV_RING,
    MM3_MANIFEST,
    MM3_MEMORY_GB,
    MM3_MIN_CC,
    MM3_MIN_CC_NOW,
    MM3_MODEL_NAME,
    MM3_PACK_TOOLS,
    MM3_PARALLEL_VRAM_SHARE,
    MM3_PROFILE,
    MM3_QUANTS,
    MM3_SAMPLING,
    MM3_TEST_CC_ENV,
    MM3_TESTED_CONTEXT,
    MM3_VISION_FILES,
    MM3_WIN_APU_KV_SHARE,
    MODEL_NAME,
    MODELS,
    MODELS_BY_HAND,
    OLD_NAMES,
    PACK_FILES,
    PACK_SOURCES,
    PACKAGE_MODULES,
    PARALLEL_FAMILIES,
    PLE_TABLE_TYPES,
    PREFILL_BIG_RAM_GB,
    PREFILL_RISK_RAM_GB,
    PROBE_CU,
    PROFILE,
    PROFILES,
    PY_PACKAGES,
    QUANT_IN_NAME,
    QWEN,
    QWEN_ARCHS,
    QWEN_CONTEXTS,
    QWEN_DEFAULT_CONTEXT,
    QWEN_DISTILL,
    QWEN_DISTILL_FOLDER,
    QWEN_DISTILL_MANIFEST,
    QWEN_DISTILL_MODEL_NAME,
    QWEN_DISTILL_SHOWN,
    QWEN_EFFORT,
    QWEN_KV,
    QWEN_KV_BYTES,
    QWEN_MANIFEST,
    QWEN_MIN_CC,
    QWEN_MODEL_NAME,
    QWEN_MOE_MODELS,
    QWEN_PACK_TOOLS,
    QWEN_PROFILE,
    QWEN_SAMPLING,
    QWEN_SHOWN,
    QWEN_SMALL,
    QWEN_SMALL_CONTEXTS,
    QWEN_SMALL_FOLDER,
    QWEN_SMALL_KV_BYTES,
    QWEN_SMALL_MANIFEST,
    QWEN_SMALL_MODEL_NAME,
    QWEN_SMALL_QUANT,
    QWEN_SMALL_SHOWN,
    QWEN_TRACE,
    REPORT_LINES,
    RESTART_EXIT,
    ROOT,
    SAMPLING,
    SAMPLING_OK,
    SHARD_RE,
    STAMP,
    STAT_DECODE,
    STOP_WAIT_S,
    SWITCH_FILE,
    THEROCK_INDEX,
    THEROCK_VERSION,
    TUI_WHEELS,
    UPDATE_EXIT,
    VALIDATED_CC,
    VBUILD,
    VERIFIED,
    VEXE,
    VS2026_HIP_HINT,
    VSTAMP,
    WIN,
    N,
    Q,
    S,
    _number,
    annotations,
    ask,
    fail,
    ok,
    qwen_moe_key,
    qwen_moe_model,
    qwen_moe_pack_mtp,
    run,
    say,
    step,
    warn,
)
from mantiq_core.downloader import (  # noqa: F401
    base_template,
    check_sha256,
    choose_ds4_quant,
    choose_mm3_quant,
    curl_drops_auth,
    disk_of,
    drafter_step,
    ds4_abl_engram_gb,
    ds4_abl_engram_step,
    ds4_abl_engram_there,
    ds4_abl_recommended,
    ds4_dir,
    ds4_drafter_model,
    ds4_drafter_step,
    ds4_earlier,
    ds4_gguf_model,
    ds4_kv_gb,
    ds4_link_engram,
    ds4_memory_gb,
    ds4_mntq_drafter_model,
    ds4_mntq_published,
    ds4_model,
    ds4_model_step,
    ds4_own_table,
    ds4_pack_has_vision,
    ds4_pack_step,
    ds4_quant_drafter,
    ds4_recommended_context,
    ds4_shards,
    ds4_share_step,
    ds4_shared_tables,
    ds4_table_dupes,
    ds4_table_homes,
    ds4_tier_files,
    ds4_trim_files,
    ds4_unused,
    ds4_upgrade_drop,
    ds4_upgrade_from,
    ds4_upgrade_note,
    ds4_upgrade_wanted,
    ds4_vision_blocker,
    ds4_vision_dir,
    ds4_vision_model,
    ds4_vision_step,
    exl3_pack_step,
    fetch,
    fetch_files,
    file_url,
    hf_token,
    import_catalog,
    import_model,
    linked_downloads,
    mm3_companions_step,
    mm3_context_limit,
    mm3_context_notes,
    mm3_dir,
    mm3_gguf_entry,
    mm3_gguf_model_step,
    mm3_gguf_published,
    mm3_kv_format,
    mm3_kv_gb,
    mm3_kv_vram_gb,
    mm3_memory_gb,
    mm3_model_step,
    mm3_models,
    mm3_own_dir,
    mm3_own_step,
    mm3_pack_has_vision,
    mm3_pack_step,
    mm3_recommended_context,
    model_step,
    offer_download,
    pack_step,
    qwen_dir,
    qwen_entry,
    qwen_kv_gb,
    qwen_model_step,
    qwen_moe_dir,
    qwen_moe_entry,
    qwen_moe_model_step,
    qwen_moe_pack_step,
    qwen_pack_step,
    qwen_recommended_context,
    qwen_vision_model,
    qwen_vision_step,
    sha256_checked,
    share_file,
    vision_encoder_ready,
    vision_step,
)
from mantiq_core.hardware import (  # noqa: F401
    Any,
    _all_gpus_within_vram_limit,
    _safe_query_gpus,
    _safe_query_gpus_or_none,
    _safe_total_system_memory_gb,
    _total_vram_and_ram_gb,
    apple_silicon,
    apu_kind,
    check_cpu_pc,
    check_hip_pc,
    check_metal_pc,
    check_pc,
    check_vulkan_pc,
    choose_gpus,
    gpu_env,
    gpu_env_changes,
    gpu_label,
    hip_gpu_report,
    hip_info,
    hip_reserve_mib,
    hip_unified_memory,
    install_rocm,
    metal_gpus,
    mm3_gpus,
    mm3_min_cc,
    oomd_active,
    p2p_pairs,
    rocm_devel_links,
    rocm_devices_missing,
    rocm_pip,
    rocm_report,
    rocm_sdk,
    rocm_sdk_site,
    vulkan_glslc,
    vulkan_loader,
    windows_rocm,
)
from mantiq_core.runtime import (  # noqa: F401
    add_dense_model,
    after_server,
    bench,
    bench_chat,
    bench_decode_mean,
    bench_exe,
    bench_gen_line,
    bench_reply,
    busy_gpus,
    calibrate_config,
    calibrate_ds4_config,
    delete_model_now,
    dense_draft_for,
    drafter_file,
    drafting_choice,
    ds4_tuned,
    external_server_command,
    first_start_hardware_calibration,
    hardware_key,
    keep_drafting,
    last_line,
    load_calibrations,
    needs_prefill_calibration,
    needs_speed_calibration,
    prefill_calibration,
    prefill_tips,
    qwen_decode_rate,
    qwen_draft_calibration,
    report,
    run_server,
    saved_calibration,
    serve_no_model,
    serve_on_screen,
    server_command,
    setup_screen,
    skip_start_calibrations,
    speed_calibration,
    speed_calibration_ds4,
    speed_lines,
    stale_tuning,
    start,
    start_llama,
    stop_signals,
    unattended_start,
    write_config,
    write_config_ds4,
    write_config_mm3,
    write_config_qwen,
    write_config_qwen_moe,
    write_run_script,
)
from mantiq_core.utils import (  # noqa: F401
    Generic,
    MenuChoice,
    Sequence,
    T,
    TypeVar,
    _await_port_free,
    add_profile,
    ask_text,
    atomic_write_json,
    check_parallel,
    choose,
    choose_context,
    config_family,
    configs,
    configs_by_name,
    context_label,
    download_dir,
    ds4_seed_profile,
    end_pid,
    existing,
    exl3_folder_family,
    exl3_folder_files,
    extract_flag_int,
    extract_flag_str,
    file_incomplete,
    fix_config_names,
    flag_value,
    folder_sampling,
    free_port,
    ggml_engine_label,
    ggml_expert_profile,
    gguf_has_mtp,
    gguf_has_tensor,
    gguf_head,
    gguf_metadata,
    gguf_quant_name,
    gguf_sampling,
    gguf_shards,
    gguf_tensor,
    glm_expert_profile,
    glm_files,
    glm_model_name,
    glm_pack_home,
    glm_sampling,
    glm_shard_dir,
    hf_name,
    hf_url,
    incomplete,
    is_exl3,
    is_ggml_engine,
    keep_args,
    keep_profile,
    llama_server_exe,
    local_first,
    local_shards,
    mem_gb,
    migrate_glm_pack,
    migrate_glm_profile,
    missing_packages,
    mntq_version,
    model_file_stem,
    model_files_missing,
    mtp_override,
    mtp_shard,
    mtp_sidecar,
    mtp_source,
    write_mtp_marker,
    old_names,
    opens_browser,
    opens_dashboard,
    own_sampling,
    own_template,
    pack_expert_count,
    pack_index_files,
    pack_source,
    pack_stale,
    parallel_of,
    parse_env,
    pick_cmake,
    port_holders,
    port_is_free,
    present_menu,
    profile_dims,
    profile_experts,
    put_template,
    quant_of,
    qwen4_ple_gguf,
    qwen4_trunk_complete,
    qwen_expert_profile,
    read_json,
    recommended_context,
    refresh_qwen_profiles,
    rename_programs,
    rotational,
    safetensors_short,
    set_arg,
    sha256_ok,
    shard_names,
    shard_set,
    stamp_pack,
    tool_version,
    tp_keepable,
    venv_tool,
    write_expert_profile,
    zfs_arc_gb,
)

__all__ = [
    'Any', 'BENCH_MIN_ANSWER', 'BENCH_TOPICS', 'BUILD',
    'BUILD_DIRS', 'BuildPaths', 'CAL', 'CAL4',
    'CAL_STORE', 'CD', 'CDS', 'CONTEXTS',
    'CPF', 'CURL_RESUME', 'CheckResult', 'ConnectTarget',
    'ConnectWriteResult', 'DEFAULT_CONTEXT', 'DFLASH', 'DL_JOBS',
    'DL_STUCK', 'DRAFTS', 'DS4', 'DS4_35',
    'DS4_ABL', 'DS4_ABL_ALIAS', 'DS4_ABL_MODEL_NAME', 'DS4_BY_HAND',
    'DS4_CONTEXTS', 'DS4_DEFAULT_CONTEXT', 'DS4_DEFAULT_QUANT', 'DS4_EFFORT',
    'DS4_EXE', 'DS4_EXL3', 'DS4_GGUF_MANIFEST', 'DS4_GGUF_MIN_CC',
    'DS4_GGUF_PACK_TOOLS', 'DS4_KV_BYTES', 'DS4_MANIFEST', 'DS4_MEMORY_GB',
    'DS4_MIN_CC', 'DS4_MNTQ', 'DS4_MODEL_NAME', 'DS4_PACK_TOOLS',
    'DS4_PROFILE', 'DS4_QUANTS', 'DS4_RECOMMENDED_CONTEXT', 'DS4_SAMPLING',
    'DS4_UD', 'DS4_UD_LISTED', 'EFFORT', 'EXE',
    'EXL3_GGUF', 'FAMILIES', 'GGML_BACKENDS', 'GGUF_SAMPLING',
    'GLM_ARCHS', 'GLM_PROFILE_LAYERS', 'Generic', 'HERE',
    'HF', 'HIP_ARCHS', 'HIP_ARCHS_UNVALIDATED', 'HIP_ARCHS_WAVE64',
    'KV_STREAMING', 'MAX_GPUS', 'ME', 'MI',
    'MIN_CC', 'MM3', 'MM3_ALL_PLATFORMS', 'MM3_COMPANIONS',
    'MM3_CONTEXTS', 'MM3_DEFAULT_CONTEXT', 'MM3_DIR', 'MM3_EFFORT',
    'MM3_EXE', 'MM3_GGUF_MANIFEST', 'MM3_GGUF_MIN_CC', 'MM3_GGUF_PACK_TOOLS',
    'MM3_INDEX_BYTES', 'MM3_KV_BYTES', 'MM3_KV_FORMAT', 'MM3_KV_RING',
    'MM3_MANIFEST', 'MM3_MEMORY_GB', 'MM3_MIN_CC', 'MM3_MIN_CC_NOW',
    'MM3_MODEL_NAME', 'MM3_PACK_TOOLS', 'MM3_PARALLEL_VRAM_SHARE', 'MM3_PROFILE',
    'MM3_QUANTS', 'MM3_SAMPLING', 'MM3_TESTED_CONTEXT', 'MM3_TEST_CC_ENV',
    'MM3_VISION_FILES', 'MM3_WIN_APU_KV_SHARE', 'MODELS', 'MODELS_BY_HAND',
    'MODEL_NAME', 'MenuChoice', 'N', 'OLD_NAMES',
    'PACKAGE_MODULES', 'PACK_FILES', 'PACK_SOURCES', 'PARALLEL_FAMILIES',
    'PLE_TABLE_TYPES', 'PREFILL_BIG_RAM_GB', 'PREFILL_RISK_RAM_GB', 'PROBE_CU',
    'PROFILE', 'PROFILES', 'PY_PACKAGES', 'Path',
    'Q', 'QUANT_IN_NAME', 'QWEN', 'QWEN_ARCHS',
    'QWEN_CONTEXTS', 'QWEN_DEFAULT_CONTEXT', 'QWEN_DISTILL', 'QWEN_DISTILL_FOLDER',
    'QWEN_DISTILL_MANIFEST', 'QWEN_DISTILL_MODEL_NAME', 'QWEN_DISTILL_SHOWN', 'QWEN_EFFORT',
    'QWEN_KV', 'QWEN_KV_BYTES', 'QWEN_MANIFEST', 'QWEN_MIN_CC',
    'QWEN_MODEL_NAME', 'QWEN_MOE_MODELS', 'QWEN_PACK_TOOLS', 'QWEN_PROFILE',
    'QWEN_SAMPLING', 'QWEN_SHOWN', 'QWEN_SMALL', 'QWEN_SMALL_CONTEXTS',
    'QWEN_SMALL_FOLDER', 'QWEN_SMALL_KV_BYTES', 'QWEN_SMALL_MANIFEST', 'QWEN_SMALL_MODEL_NAME',
    'QWEN_SMALL_QUANT', 'QWEN_SMALL_SHOWN', 'QWEN_TRACE', 'REPORT_LINES',
    'RESTART_EXIT', 'ROOT', 'S', 'SAMPLING',
    'SAMPLING_OK', 'SHARD_RE', 'STAMP', 'STAT_DECODE',
    'STOP_WAIT_S', 'SUPPORTED_HARNESSES', 'SWITCH_FILE', 'Sequence',
    'SetupContext', 'T', 'THEROCK_INDEX', 'THEROCK_VERSION',
    'TUI_WHEELS', 'TypeVar', 'UPDATE_EXIT', 'VALIDATED_CC',
    'VBUILD', 'VERIFIED', 'VEXE', 'VS2026_HIP_HINT',
    'VSTAMP', 'WIN', '_all_gpus_within_vram_limit', '_await_port_free',
    '_console_window', '_finalize_glm_setup', '_number', '_offer_drafting_measure',
    '_resolve_models_directory', '_resolve_previous_config', '_safe_query_gpus', '_safe_query_gpus_or_none',
    '_safe_total_system_memory_gb', '_stamp_geometry', '_sync_build_globals', '_total_vram_and_ram_gb',
    'add_dense_model', 'add_glm_model_flow', 'add_model_flow', 'add_model_setup',
    'add_profile', 'after_server', 'annotations', 'apple_silicon',
    'apu_kind', 'arch_setting', 'argparse', 'ask',
    'ask_text', 'atomic_write_json', 'audit_config', 'base_template',
    'bench', 'bench_chat', 'bench_decode_mean', 'bench_exe',
    'bench_gen_line', 'bench_reply', 'build_step', 'built_backend',
    'busy_gpus', 'cached_generator', 'calibrate_config', 'calibrate_ds4_config',
    'check_cpu_pc', 'check_hip_pc', 'check_metal_pc', 'check_parallel',
    'check_pc', 'check_sha256', 'check_vulkan_pc', 'choose',
    'choose_context', 'choose_draft', 'choose_ds4_quant', 'choose_family',
    'choose_gpus', 'choose_mm3_quant', 'choose_model', 'cmake_steps',
    'cmdline', 'compile_engine', 'compile_engine_cpu', 'compile_engine_hip',
    'compile_engine_metal', 'compile_engine_vulkan', 'compile_vision', 'config_family',
    'config_path_for', 'configs', 'configs_by_name', 'context_label',
    'copy_hip_dlls', 'ctypes', 'cuda_lib_dirs', 'curl_drops_auth',
    'dataclass', 'delete_model_now', 'dense_draft_for', 'disk_of',
    'download_dir', 'drafter_file', 'drafter_step', 'drafting_choice',
    'ds4_abl_engram_gb', 'ds4_abl_engram_step', 'ds4_abl_engram_there', 'ds4_abl_recommended',
    'ds4_dir', 'ds4_drafter_model', 'ds4_drafter_step', 'ds4_earlier',
    'ds4_gguf_model', 'ds4_kv_gb', 'ds4_link_engram', 'ds4_memory_gb',
    'ds4_mntq_drafter_model', 'ds4_mntq_published', 'ds4_model', 'ds4_model_step',
    'ds4_own_table', 'ds4_pack_has_vision', 'ds4_pack_step', 'ds4_quant_drafter',
    'ds4_recommended_context', 'ds4_seed_profile', 'ds4_shards', 'ds4_share_step',
    'ds4_shared_tables', 'ds4_table_dupes', 'ds4_table_homes', 'ds4_tier_files',
    'ds4_trim_files', 'ds4_tuned', 'ds4_unused', 'ds4_upgrade_drop',
    'ds4_upgrade_from', 'ds4_upgrade_note', 'ds4_upgrade_wanted', 'ds4_vision_blocker',
    'ds4_vision_dir', 'ds4_vision_model', 'ds4_vision_step', 'end_pid',
    'engine_built', 'engine_name', 'exe_for_target', 'existing',
    'exl3_folder_family', 'exl3_folder_files', 'exl3_pack_step', 'external_server_command',
    'extract_flag_int', 'extract_flag_str', 'fail', 'fetch',
    'fetch_files', 'field', 'file_incomplete', 'file_url',
    'find_nvcc', 'first_start_hardware_calibration', 'fix_config_names', 'flag_value',
    'folder_sampling', 'free_port', 'get_build_paths', 'ggml_engine_label',
    'ggml_expert_profile', 'gguf_has_mtp', 'gguf_has_tensor', 'gguf_head',
    'gguf_metadata', 'gguf_quant_name', 'gguf_sampling', 'gguf_shards',
    'gguf_tensor', 'glm_expert_profile', 'glm_files', 'glm_model_name',
    'glm_pack_home', 'glm_sampling', 'glm_shard_dir', 'gpu_env',
    'gpu_env_changes', 'gpu_label', 'hardware_key', 'hf_name',
    'hf_token', 'hf_url', 'hip_clang', 'hip_gpu_report',
    'hip_info', 'hip_reserve_mib', 'hip_toolchain', 'hip_unified_memory',
    'import_catalog', 'import_model', 'importlib', 'incomplete',
    'install_rocm', 'is_exl3', 'is_ggml_engine', 'json',
    'keep_args', 'keep_drafting', 'keep_profile', 'last_line',
    'linked_downloads', 'llama_server_exe', 'load_calibrations', 'local_first',
    'local_shards', 'main', 'math', 'mem_gb',
    'merge_provider_config', 'metal_gpus', 'migrate_glm_pack', 'migrate_glm_profile',
    'missing_packages', 'mm3_companions_step', 'mm3_context_limit', 'mm3_context_notes',
    'mm3_dir', 'mm3_gguf_entry', 'mm3_gguf_model_step', 'mm3_gguf_published',
    'mm3_gpus', 'mm3_kv_format', 'mm3_kv_gb', 'mm3_kv_vram_gb',
    'mm3_memory_gb', 'mm3_min_cc', 'mm3_model_step', 'mm3_models',
    'mm3_own_dir', 'mm3_own_step', 'mm3_pack_has_vision', 'mm3_pack_step',
    'mm3_recommended_context', 'mntq_version', 'model_file_stem', 'model_files_missing',
    'model_option', 'model_step', 'mtp_override', 'mtp_shard', 'mtp_sidecar',
    'mtp_source', 'write_mtp_marker', 'needs_prefill_calibration', 'needs_speed_calibration',
    'normalize_model_names',
    'nvcc_candidates', 'nvcc_range', 'offer_download', 'ok',
    'old_names', 'oomd_active', 'open_start_terminal', 'opens_browser',
    'opens_dashboard', 'os', 'own_sampling', 'own_template',
    'p2p_pairs', 'pack_expert_count', 'pack_index_files', 'pack_source',
    'pack_stale', 'pack_step', 'parallel_of', 'parse_env',
    'path_unquoted', 'pick_cmake', 'pick_nvcc', 'platform',
    'port_holders', 'port_is_free', 'prefill_calibration', 'prefill_tips',
    'present_menu', 'probe_server', 'probe_tool_call', 'profile_dims',
    'profile_experts', 'provider_config', 'put_template', 'q4lite_exe',
    'quant_of', 'qwen4_ple_gguf', 'qwen4_trunk_complete', 'qwen_decode_rate',
    'qwen_dir', 'qwen_draft_calibration', 'qwen_entry', 'qwen_expert_profile',
    'qwen_kv_gb', 'qwen_model_step', 'qwen_moe_dir', 'qwen_moe_entry',
    'qwen_moe_key', 'qwen_moe_model', 'qwen_moe_model_step', 'qwen_moe_pack_mtp',
    'qwen_moe_pack_step', 'qwen_pack_step', 'qwen_recommended_context', 'qwen_vision_model',
    'qwen_vision_step', 're', 'read_json', 'recommended_context',
    'refresh_engine', 'refresh_qwen_profiles', 'rename_programs', 'report',
    'resolve_target', 'rocm_devel_links', 'rocm_devices_missing', 'rocm_pip',
    'rocm_report', 'rocm_sdk', 'rocm_sdk_site', 'rotational',
    'run', 'run_connect', 'run_server', 'safetensors_short',
    'saved_calibration', 'say', 'select_build_backend', 'serve_no_model',
    'serve_on_screen', 'server_command', 'set_arg', 'set_up',
    'set_up_and_serve', 'set_up_ds4', 'set_up_mm3', 'set_up_qwen',
    'set_up_qwen_moe', 'setup_screen', 'sha256_checked', 'sha256_ok',
    'shard_names', 'shard_set', 'share_file', 'shell_join',
    'shlex', 'shutil', 'signal', 'skip_start_calibrations',
    'socket', 'speed_calibration', 'speed_calibration_ds4', 'speed_lines',
    'stale_tuning', 'stamp_pack', 'start', 'start_llama',
    'step', 'stop_signals', 'struct', 'subprocess',
    'sys', 'tempfile', 'time', 'tool_version',
    'toolchain_for', 'toolkit_hint', 'toolkit_root_defs', 'tools_step',
    'tp_keepable', 'unattended_start', 'venv_tool', 'vision_encoder_ready',
    'vision_step', 'vs_2026', 'vs_env', 'vulkan_glslc',
    'vulkan_loader', 'vulkan_sdk', 'warn', 'windows_rocm',
    'write_config', 'write_config_ds4', 'write_config_mm3', 'write_config_qwen',
    'write_config_qwen_moe', 'write_connect_config', 'write_expert_profile', 'write_run_script',
    'zfs_arc_gb',
]

def choose_draft(a: argparse.Namespace, pc: dict, inst: dict) -> str:
    """"mtp" (the model's own MTP block; the default) or "dflash2" (a DFlash2 drafter, downloaded in step 5): --draft,
    else asked - the earlier setup's answer is the default.  AMD (HIP) setups keep MTP, except one Ryzen AI Max APU
    (hip_unified_memory: Strix / Gorgon Halo), where DFlash2 is measured (a Radeon 8060S with every expert in its
    memory: DFlash2 passes; --bench decode +9% against the MTP block, the speed calibration +5%).  So do NVIDIA
    GPUs before sm_80 (RTX 30 / A100): on Tesla V100s DFlash2 decoded slower than the MTP block (one GPU and two).  A
    DFlash2 answer is then checked on this PC by the speed calibration (speed_calibration): it stays only where it is
    faster.  On the ggml engines (Metal, the CPU engine and the Vulkan engine) both are exact and neither is measured:
    MTP is the default, the choice is yours."""
    if getattr(a, "draft", None):
        return a.draft
    gpus = pc.get("gpus") or []
    one_apu = pc.get("backend") == "hip" and len(gpus) == 1 and hip_unified_memory(gpus[0])
    if pc.get("backend") == "hip" and not one_apu:
        return "mtp"
    if pc.get("backend") != "hip" and pc.get("archs") and min(int(x) for x in pc["archs"]) < 80:
        return "mtp"
    default: str = inst.get("draft") if inst.get("draft") in DRAFTS else "mtp"
    metal = pc.get("backend") == "metal"
    ggml = is_ggml_engine(pc.get("backend"))
    if ggml:
        mtp_where = ""
    elif one_apu:
        mtp_where = " It drafts on this one GPU (an APU that holds the model in its memory)."
    else:
        mtp_where = " On two GPUs or more; one GPU decodes without drafting."
    if metal:
        dflash_note = "same answers either way. Not measured on a Mac: which one is faster is yours to try. "
    elif ggml:
        dflash_note = ("same answers either way. Not measured on " + ggml_engine_label(pc.get("backend")) +
                       ": which one is faster is yours to try. ")
    else:
        dflash_note = ("same answers, faster. Mantiq-L: +44% on nine GPUs and +12% on two against the MTP block, "
                       "+19% on one RTX 3090. A speed calibration then measures it against the MTP block on this PC "
                       "(5-20 minutes) and keeps it only if it is faster here. ")
    choices = [
        MenuChoice("mtp", "the model's MTP block", "default",
                   "The model's own draft block guesses the next token, which the model then checks." + mtp_where),
        MenuChoice("dflash2", f"a DFlash2 drafter (download {DFLASH['bytes'] / 1e9:.1f} GB from Hugging Face)", None,
                   "A small drafter made for GLM-5.3-Flash drafts up to 7 tokens a round, which the model then "
                   f"checks: the {dflash_note}The drafter's license is {DFLASH['license']}: non-commercial use only."),
    ]
    return present_menu("Drafting?", ["How the model drafts tokens ahead (the answers are the same either way):"],
                        choices, default, a.yes)


def choose_family(a: argparse.Namespace, prev: dict) -> tuple[str, str | None]:
    """("glm" | "deepseek" | "minimax" | "qwen", the qwen family's key or None): what the options say (--model,
    --gguf-dir, --draft), else asked - the model set up before is the default, and a first setup's is Qwen-3.8-35B-A3B
    (Distill), the list's first.  The qwen family has three published models, told apart by the key: the distill's
    QWEN_DISTILL, the small model's QWEN_SMALL_QUANT (iq2_xxs) or CYBER-FROST's q5_k_m."""
    if a.model:
        if a.model == DS4:
            return "deepseek", None
        if a.model == MM3:
            return "minimax", None
        if a.model == QWEN_SMALL:
            return "qwen", QWEN_SMALL_QUANT
        if a.model == QWEN_DISTILL:
            return "qwen", QWEN_DISTILL
        return ("qwen", "q5_k_m") if a.model == QWEN else ("glm", None)
    metal = is_ggml_engine(getattr(a, "backend", None))
    if a.gguf_dir or a.draft or (metal and not a.model_dir):     # (the ggml engines: GLM only, no question)
        return "glm", None
    if a.model_dir:                                    # (an EXL3 folder of GLM or MiniMax; else DeepSeek's files)
        return (exl3_folder_family(a.model_dir) or "deepseek"), None
    default: tuple[str, str | None]
    if prev and config_family(prev) == "qwen":
        model = qwen_moe_model(prev)
        default = ("qwen", QWEN_MOE_MODELS[model]["key"] if model else "q5_k_m")
    elif prev:
        default = (config_family(prev), None)
    else:
        default = ("qwen", QWEN_DISTILL)               # (a first setup: the list's first, preselected)
    have = _total_vram_and_ram_gb()   # (no reading from the tools: no figure for this PC)
    here = f" (this PC: {have:.0f} GB)" if have else ""
    distill, small, cyber = qwen_moe_entry(QWEN_DISTILL), qwen_moe_entry(QWEN_SMALL), qwen_entry()
    choices = [MenuChoice(("qwen", QWEN_DISTILL), Q.shown("qwen", QWEN_DISTILL, distill["download_gb"]), "new",
             f"{QWEN_DISTILL_SHOWN}: 35B, 8 of 256 experts a token - the list's first and a first setup's default; "
             "empero-ai's distillation of Qwen3.8-35B-A3B (Apache-2.0) in its own GGUF, on Mantiq's own Qwen path; "
             f"NVIDIA from V100 on or AMD, Linux or Windows; the whole model in about {distill['memory_gb']:.0f} GB of "
             f"VRAM and RAM together{here}, with less the others read from the SSD; tool calls, its thinking levels and "
             "up to a 256K context; text only."),
            MenuChoice(("qwen", QWEN_SMALL_QUANT), Q.shown("qwen", QWEN_SMALL_QUANT, small["download_gb"]), "new",
             f"{QWEN_SMALL_SHOWN}: 35B, 8 of 256 experts a token - the list's smallest; "
             "EschaLabs' Qwen3.5/3.6-MoE fine-tune (Apache-2.0) in peasantsmith's GGUF, on Mantiq's own Qwen path; "
             f"NVIDIA from V100 on or AMD, Linux or Windows; the whole model in about {small['memory_gb']:.0f} GB of "
             f"VRAM and RAM together{here}, with less the others read from the SSD; tool calls, its thinking levels and "
             "up to a 256K context; text only."),
            MenuChoice(("glm", None), "GLM-5.3-Flash", None,
             "Z.ai's GLM-5.3-Flash in Mantiq's GGUF quants (GLM-5.3-Flash-Maya-S to -Mantiq-L, 95-156 GB) or "
             "turboderp's EXL3 quants: from one GPU up, the experts that do not fit in VRAM from RAM and the SSD; "
             "NVIDIA (AMD: experimental); pictures with its vision encoder."),
            MenuChoice(("deepseek", None), DS4, "experimental",
             "DeepSeek's DeepSeek-V4.1-Flash-1017 (748B) on its own engine: unsloth's GGUF (UD-Q8_K_XL, 508 GB; "
             "NVIDIA from V100 on or AMD, Linux or Windows), orcarouter's abliterated one (Mix-128G or "
             "Mix-256G, its refusals removed) or LibertAIDAI's EXL3 quants at 2.9 or "
             "3.5 bits with DeepSeek's two Engram tables (414 / 461 GB; NVIDIA V100 or newer, DSpark drafting, "
             "pictures from RTX 30 / A100 on); "
             f"fast with about {DS4_MEMORY_GB} GB of VRAM and RAM together{here}, with less the experts that do not "
             "fit are read from the SSD; tensor parallel across pairs of equal GPUs, a 256K context."),
            MenuChoice(("minimax", None), MM3, "new",
             "MiniMax's MiniMax-M3.1-Flash (428B, 23B active per token) on its own engine: Mia-AiLab's EXL3 quant at "
             f"3.5 bits (197 GB); NVIDIA {mm3_gpus()}{' on Linux and Windows (Windows: new)' if MM3_ALL_PLATFORMS else ' on Linux'}; about "
             f"{MM3_MEMORY_GB} GB of VRAM and RAM together{here}; the layers split across the GPUs, the experts that "
             "do not fit computed on the CPU; tool calls, MiniMax's thinking levels, pictures, DSpark drafting and "
             "up to a 1M context" + ("; or Mantiq's own GGUF quants (MiniMax-M3.1-Flash-Mantiq-XS ~93 GB, -Mantiq-S ~122 "
                                     "GB: NVIDIA from V100 on and AMD)"
                                     if any(map(mm3_gguf_published, ("gguf-xs", "gguf-s"))) else "") + "."),
            MenuChoice(("qwen", "q5_k_m"), Q.shown("qwen", "q5_k_m", cyber["download_gb"]), "new",
             f"{QWEN_SHOWN}: 180B, 10 of 512 experts a token; Blackfrost-AI's cybersecurity fine-tune of Qwen3.8-Flash-Next "
             "in peasantsmith's GGUF, on Mantiq's own Qwen path; NVIDIA from V100 on or AMD, Linux or Windows; all its "
             f"experts in about {cyber['memory_gb']:.0f} GB of VRAM and RAM together{here}, with less the others "
             "read from the SSD; tool calls, its three reasoning efforts, MTP drafting, up to a 256K context; text only.")]
    return present_menu("Model?", ["Which model to set up:"], choices, default, a.yes)


def choose_model(a: argparse.Namespace, models: Path, inst: dict) -> tuple:
    """("download", one of MODELS) or ("local", the model's first .gguf file): --gguf-dir, --model, else asked among
    the downloads - the earlier download is the default.  ("exl3", the folder): --model-dir naming an EXL3 folder of
    GLM-5.3-Flash."""
    metal = is_ggml_engine(getattr(a, "backend", None))
    ggml_where = ggml_engine_label(getattr(a, "backend", None))
    if getattr(a, "model_dir", None) and exl3_folder_family(a.model_dir) == "glm":
        if metal:
            fail("an EXL3 quant runs on NVIDIA GPUs only", f"a GGUF quant runs on {ggml_where}: {ME} --setup --model {next(iter(MODELS))}")
        return "exl3", Path(a.model_dir).expanduser().resolve()
    if a.gguf_dir:
        first, why = local_first(Path(a.gguf_dir))
        if first is None:
            fail(why, "--gguf-dir takes the folder that holds the GLM-5.3-Flash .gguf files, or the (first) .gguf file")
        return "local", first
    if a.model:
        if metal and is_exl3(a.model):
            fail(f"{a.model} runs on NVIDIA GPUs only", f"a GGUF quant runs on {ggml_where}: {ME} --setup --model {next(iter(MODELS))}")
        return "download", a.model
    opts = [q for q in MODELS if (q not in MODELS_BY_HAND or q == inst.get("quant"))
            and not (metal and is_exl3(q))]   # (a chosen-by-hand download: only where it is installed; Metal: GGUFs)
    # cards of 24 GB or less: Mantiq-S24 (its 4-bit attention leaves ~1.5 GB more of the card for experts - decode about
    # 14% faster there), else Mantiq-S
    rec = "Mantiq-S24" if _all_gpus_within_vram_limit(24.5) and "Mantiq-S24" in MODELS else opts[0]
    default = inst["quant"] if inst.get("quant") in MODELS else rec
    choices: list[MenuChoice[str]] = []
    for q in opts:
        m, d = MODELS[q], download_dir(models, q)
        have = all(p.exists() for p in local_shards(m, d))
        title = f"{Q.shown('glm', q)}: " + (f"downloaded, in {d}" if have else
                                            f"download {m['download_gb']:.1f} GB from Hugging Face")
        if q == rec:
            badge = "recommended for cards of 24 GB or less" if q == "Mantiq-S24" else "recommended"
        elif is_exl3(q):
            badge = "experimental"
        else:
            badge = None
        choices.append(MenuChoice(q, title, badge, str(m["about"])))
    return "download", present_menu("Which GLM-5.3-Flash?",
                                    ["The model to download (GLM-5.3-Flash GGUF files you already have: "
                                     "--gguf-dir <file or folder>):"], choices, default, a.yes)


@dataclass
class SetupContext:
    """One setup run's resolved state: the parsed args, the previous config its answers come from, and
    what the PC check found.  The set_up* pipelines build one of these instead of threading loose locals
    (inst, prev_args, pc, metal...) through their stages."""
    args: argparse.Namespace
    prev: dict
    family: str = ""
    qwen_model: str | None = None
    pc_info: dict | None = None
    is_ggml_backend: bool = False

    @property
    def installer_meta(self) -> dict:
        """The previous config's installer record ({} when it has none)."""
        return self.prev.get("installer") or {}

    @property
    def prev_args(self) -> list:
        """The previous config's engine flags."""
        return list(self.prev.get("args") or [])

    def previous_context(self) -> int | None:
        """The previous config's --max-context, or None (absent or unreadable)."""
        return extract_flag_int(self.prev_args, "--max-context")

    def previous_parallel(self) -> int:
        """The previous config's --parallel, kept when unreadable or absent (1)."""
        value = extract_flag_int(self.prev_args, "--parallel", 1)
        return 1 if value is None else value


def _resolve_previous_config(args: argparse.Namespace, prev: dict, family: str,
                             qwen_model: str | None = None) -> dict:
    """The config this setup starts from: `prev` when it is already this family's (for qwen, also this
    qwen model - each published qwen model keeps its own answers), else the newest config of the family
    on this backend, else {}."""
    if family == "qwen":
        if Q.qwen_model(prev) != qwen_model:
            return next((c for c in map(read_json, configs()) if config_family(c) == "qwen" and
                         Q.qwen_model(c) == qwen_model and c.get("backend", "cuda") == args.backend), {})
        return prev
    if config_family(prev) != family:
        return next((c for c in map(read_json, configs()) if config_family(c) == family and
                     c.get("backend", "cuda") == args.backend), {})
    return prev


def _resolve_models_directory(args: argparse.Namespace, installer_meta: dict, use_data_dir: bool = False) -> Path:
    """Where downloads live: --models-dir, else the folder set up before, else Mantiq-data/models next to
    this folder.  `use_data_dir` (the GLM setup alone) also honours a pre-option config's data_dir."""
    if args.models_dir:
        return Path(args.models_dir).expanduser().resolve()
    if installer_meta.get("models_dir"):
        return Path(installer_meta["models_dir"])
    if use_data_dir and installer_meta.get("data_dir"):
        return Path(installer_meta["data_dir"]) / "models"
    return ROOT.parent / "Mantiq-data" / "models"


def _offer_drafting_measure(a: argparse.Namespace, cfg_path: Path, label: str, minutes: str,
                            measure_step: str, measure) -> None:
    """The drafting choice every family ends with: measure it on this PC, or keep it on/off as chosen."""
    how = drafting_choice(a, label, minutes)
    if how != "measure":
        keep_drafting(cfg_path, how == "on")
    else:
        if S.UI is not None:                       # (the screen shows it in the tuning's tab)
            S.UI.step(9, measure_step)
        measure(cfg_path)


def _finalize_glm_setup(a: argparse.Namespace, pc: dict, cfg_path: Path, dflash: Path | None, metal: bool) -> None:
    """The GLM setup's after-config steps: the DFlash2 answer (measured on CUDA/HIP, never on the ggml
    engines) and the tuning offer."""
    if dflash is not None and metal:                   # (the speed calibration is CUDA's: here the choice is yours)
        ok("DFlash2 drafts on the " + ("CPU engine" if pc["backend"] == "cpu" else
                                       "Vulkan engine" if pc["backend"] == "vulkan" else "Mac") +
           ", not measured against the MTP block (both are exact): "
           f"{ME} --setup --draft mtp goes back")
    elif dflash is not None:                           # DFlash2: kept only if it makes THIS PC faster (measured)
        how = drafting_choice(a, "DFlash2", "5-20")
        if how != "measure":                           # (or as the user chose)
            keep_drafting(cfg_path, how == "on")
        else:
            if S.UI is not None:                       # (the screen shows it in the tuning's tab)
                S.UI.step(9, "speed calibration: DFlash2 or the MTP block")
            speed_calibration(cfg_path)
    # the tuning: asked for (--calibrate), or offered when nothing was tuned for this PC and model yet and someone
    # answers (--yes and --no-start setups are not held up by it)
    tuned = None
    cfg = read_json(cfg_path)
    offer = (cfg.get("backend") not in GGML_BACKENDS and cfg.get("backend") != "hip"
             and saved_calibration(cfg, any_context=True) is None
             and not a.yes and not a.no_start)
    if metal and a.calibrate:
        warn("--calibrate does not apply to " + ggml_engine_label(pc["backend"]) + ": there is no CPU lane to tune")
    if (a.calibrate and not metal) or (offer and ask(
            "Tune Mantiq for this PC now? It measures the split of the work between the CPU and the PCIe link and the "
            "CPU threads (about 10-15 minutes; later: ./mntq.sh --calibrate)", ["y", "n"], "y", a.yes) == "y"):
        if S.UI is not None:                           # (the screen lists the tuning as a step of its own)
            S.UI.step(9, "tuning Mantiq for this PC")
        tuned = calibrate_config(cfg_path)
    if tuned is False:
        say()
        warn("this PC is NOT tuned (the reason is above): ./mntq.sh --calibrate tries again")


def set_up(a: argparse.Namespace, prev: dict) -> Path | None:
    """Steps 1-8, then the tuning: the config written, or None when the model was not downloaded.  `prev`: the
    config of the setup before (its answers are the defaults).  The model comes first: GLM-5.3-Flash or DeepSeek-V4.1-
    Flash-1017 (set_up_ds4), each then with the answers of its own setup before."""
    family, qkey = choose_family(a, prev)
    check_parallel(a, family)
    model = qwen_moe_key(qkey) if family == "qwen" else None
    # (each family - and each published qwen model - starts from its own config, never another's answers)
    prev = _resolve_previous_config(a, prev, family, model)
    setup_ctx = SetupContext(args=a, prev=prev, family=family, qwen_model=model)
    if family == "deepseek":
        return set_up_ds4(a, prev)
    if family == "minimax":
        return set_up_mm3(a, prev)
    if family == "qwen":
        return set_up_qwen_moe(a, prev, model) if model else set_up_qwen(a, prev)
    inst = setup_ctx.installer_meta
    prev_ctx = setup_ctx.previous_context()
    pc = check_pc(a)                                   # 1
    setup_ctx.pc_info, setup_ctx.is_ggml_backend = pc, is_ggml_engine(pc["backend"])
    metal = setup_ctx.is_ggml_backend
    step(2, "your choices")                            # 2
    # the models folder: --models-dir, else the one set up before (a config from before the option has its data
    # folder, whose models/ held the downloads), else Mantiq-data/models next to this folder
    models = _resolve_models_directory(a, inst, use_data_dir=True)
    choice = choose_model(a, models, inst)
    if choice[0] == "download":
        ok(f"model: {Q.shown('glm', choice[1])}, in {download_dir(models, choice[1])}")
    else:
        ok(f"model: {choice[1]} (yours)")
    ctx = choose_context(a, prev_ctx, recommended=recommended_context(choice, pc))
    ok(f"context: {ctx} tokens")
    draft = choose_draft(a, pc, inst)
    ok("drafting: " + ("a DFlash2 drafter (downloaded with the model)" if draft == "dflash2" else "the MTP block"))
    llama = tools_step(a)                              # 3
    meta = build_step(a, pc, llama)                    # 4
    got = model_step(a, models, choice)                # 5
    if got is None:
        return None
    d, shards, quant = got
    dflash = drafter_step(models) if draft == "dflash2" else None
    # 6: the pack every engine reads its model through - models_cfg/packs/<the model>, the same files whether the
    # CUDA / HIP engine loads it (--glm-pack) or the ggml ones read the GGUF files themselves and take only
    # its tokenizer and its expert-profile.bin from there
    pack = pack_step(a, d, shards, llama, quant)
    vision = vision_step(a, pc, meta, llama, d, quant)  # 7
    cfg_path = write_config(a, pc, meta, pack, quant, ctx, models, vision, choice, dflash,
                            shards[0], d)   # 8   (gguf: the model's first file - Metal runs it, every engine names the config after it)
    _finalize_glm_setup(a, pc, cfg_path, dflash, metal)
    return cfg_path


def set_up_ds4(a: argparse.Namespace, prev: dict) -> Path | None:
    """DeepSeek-V4.1-Flash-1017's steps 1-8: the PC (Linux, RTX 30 / A100 or newer, the memory), the context, its
    engine (build/mntq-ds4), the files, the pack, the config.  No tuning: the engine balances its own split."""
    setup_ctx = SetupContext(args=a, prev=prev, family="deepseek")
    inst, prev_ctx = setup_ctx.installer_meta, setup_ctx.previous_context()
    quant = choose_ds4_quant(a, prev)
    gguf = quant not in DS4_EXL3
    pc = check_pc(a, "deepseek", gguf, quant)          # 1
    setup_ctx.pc_info = pc
    step(2, "your choices")                            # 2
    ok(f"files: {Q.shown('deepseek', quant)}" + (" (Mantiq's quant)" if quant in DS4_MNTQ else
                                                 " (a gated repo: your Hugging Face token)" if quant in DS4_ABL else
                                                 " (unsloth's GGUF)" if gguf else
                                                 f" (LibertAIDAI's EXL3 quant at {DS4_EXL3[quant]['bits']} bits)"))
    vram = sum(g.get("vram_gb", 0) for g in pc["gpus"])
    par = getattr(a, "parallel", None) or setup_ctx.previous_parallel()   # (--parallel: kept)
    rec = ds4_recommended_context(vram, mem_gb()[0], ds4_memory_gb(quant), len(pc["gpus"]), par)
    ctx = choose_context(a, prev_ctx, DS4_CONTEXTS, rec)
    ok(f"context: {ctx} tokens" + (" (recommended for this PC's memory)" if ctx == rec else "") +
       (f", for each of {par} conversations at once (--parallel)" if par > 1 else ""))
    models = _resolve_models_directory(a, inst)
    d = ds4_dir(a, models, prev, quant)
    ok(f"model folder: {d}")
    llama = tools_step(a, PY_PACKAGES + ["tokenizers"])   # 3 (the pack's Engram token map normalizes with it)
    meta = build_step(a, pc, llama, "mntq-ds4")      # 4
    m = ds4_gguf_model(quant) if gguf else ds4_model(quant)
    if not gguf:                                       # (the Engram tables from the other EXL3 quant's folder)
        ds4_link_engram(d, m, models, prev)
    old = ds4_earlier(m, d) if gguf else None          # (an earlier layout of the files, whole: used as it is)
    upgrade = ds4_upgrade_from(m, d) if gguf else None   # (Mantiq-XS v1 whole: v2 is downloaded, the old model files go last)
    if upgrade and not ds4_upgrade_wanted(a, m, d):    # (kept: the earlier layout used as it is, as ds4_earlier's)
        old, upgrade = dict(upgrade, engram=None, layout="earlier"), None
    if upgrade:
        ds4_upgrade_note(m, d)
    shared = None
    look = gguf and old is None and quant not in DS4_ABL and quant != "mntq-xs"
    if look:                                           # (its checks of the other model's tables print under the heading)
        step(5, f"the model ({DS4})")
        shared = ds4_shared_tables(quant, d, models, m)
    if shared:                                         # (the same Q6_K tables are there: unsloth's UD-IQ3_S <-> Mantiq's)
        ok(f"{shared['what']}: {(m['download_gb'] - shared['model']['download_gb']):.0f} GB less to download")
        m = shared["model"]
    # every DeepSeek quant takes its n-gram tables from Mantiq's repo (Q6_K): unsloth's own table shard is left out unless
    # it is there whole already (nothing is downloaded twice), Mantiq-XS's tables are not among its model shards
    own_table = ds4_own_table(quant) if gguf and old is None and not shared and quant not in DS4_ABL + DS4_MNTQ else None
    if own_table and own_table in m["files"] and not (
            (d / own_table).is_file() and (d / own_table).stat().st_size == m["files"][own_table]):
        m = ds4_trim_files(m, [own_table])
    else:
        own_table = None
    tabled = gguf and old is None and bool(own_table or quant == "mntq-xs" or (quant in DS4_ABL and m.get("table")))
    if tabled and not ds4_abl_engram_there(d, models):  # (the tables follow: room for them too)
        m = dict(m, also_gb=ds4_abl_engram_gb(), also_what="Mantiq's Q6_K n-gram tables, downloaded after it")
    files = ds4_model_step(a, d, old or m, announce=not look)             # 5
    if files is None:
        return None
    if gguf and old is None and not upgrade:
        ds4_unused(m, d)
    engram = old and old["engram"]                     # (v1.1.16's Mantiq-S: its Engram tables beside it)
    without = [m["table"]] if quant in DS4_ABL and m.get("table") else [own_table] if own_table else None
    if without or (tabled and quant == "mntq-xs"):     # (Mantiq's Q6_K tables; the quant's own table shard, if any, left out)
        if without and (d / without[0]).exists():
            warn(f"{d / without[0]}: the n-gram table the model's publisher ships, not used - Mantiq's Q6_K tables are "
                 f"read instead; you can delete it ({(d / without[0]).stat().st_size / 1e9:.1f} GB)")
        engram = ds4_abl_engram_step(a, d, models)
        if engram is None:
            return None
    if shared:
        engram, without = ds4_share_step(shared), shared["without"]
    drafter = gguf and ds4_drafter_step(a, d.parent / "dspark", quant)   # (the EXL3 quant has its own)
    own = ds4_quant_drafter(quant) if gguf else None   # (Mantiq-XS: its own drafter beside the shared one)
    dj = d.parent / "dspark" / own["json"] if own is not None and drafter else None
    pack = ds4_pack_step(a, d, gguf, engram=engram, files=files, drafter=dj, without=without)   # 6
    if gguf:                                           # 7 (DeepSeek's checkpoint's tower, added to the pack)
        vision = ds4_vision_step(a, pc, d, mmproj=quant in DS4_UD)   # (UD quants: unsloth's mmproj, the same tower)
        if vision and not ds4_pack_has_vision(pack):
            pack = ds4_pack_step(a, d, gguf, announce=False, engram=engram, files=files, drafter=dj, without=without)
        vision = vision and ds4_pack_has_vision(pack)
    else:
        step(7, "images (the vision tower)")
        vision = not a.no_vision
        if a.no_vision:
            ok("skipped (--no-vision): the model reads text only")
        else:
            ok("the model's own vision tower runs in the engine: its weights in RAM, no VRAM between pictures (about "
               "320 MB of the first GPU's while one is read); the server resizes the pictures")
    if upgrade:                                        # (the new files are whole and packed: the old model files go)
        ds4_upgrade_drop(upgrade, m, d)
    if gguf:                                           # (an earlier layout's copy of the shared tables: one copy, #777)
        ds4_table_dupes(pack, d)
    cfg_path = write_config_ds4(a, pc, meta, pack, ctx, models, d, quant, vision)   # 8
    if (drafter or not gguf) and CDS.has_drafter(read_json(cfg_path)):
        _offer_drafting_measure(a, cfg_path, "The DSpark drafter", "10-30",
                                "speed calibration: the DSpark drafter or none", speed_calibration)
    return cfg_path


def set_up_mm3(a: argparse.Namespace, prev: dict) -> Path | None:
    """MiniMax-M3.1-Flash's steps 1-8: the files (EXL3, or Mantiq's GGUF quants), the PC (NVIDIA - mm3_gpus(); a GGUF also
    AMD; the memory), the context (recommended by this PC's memory), its engine (build/mntq-mm3), the files, the pack,
    pictures, the config."""
    setup_ctx = SetupContext(args=a, prev=prev, family="minimax")
    inst, prev_args, prev_ctx = setup_ctx.installer_meta, setup_ctx.prev_args, setup_ctx.previous_context()
    quant = choose_mm3_quant(a, prev)
    gguf = quant != "exl3"
    own = mm3_own_dir(a, quant)                        # --model-dir: an EXL3 folder of your own, not the pinned download
    need = mm3_memory_gb(quant, own)
    pc = check_pc(a, "minimax", gguf=gguf)             # 1
    setup_ctx.pc_info = pc
    total, _ = mem_gb()
    vram = sum(g["vram_gb"] for g in pc["gpus"])
    name = MM3 if not gguf else Q.shown("minimax", quant)
    if vram + total < need:
        warn(f"{vram:.0f} GB of VRAM and {total:.0f} GB of RAM: below the ~{need:.0f} GB that hold all of {name} "
             "(the engine reads what does not fit from the SSD as the page cache allows - slower)")
    step(2, "your choices")                            # 2
    ok(f"files: {name}" + (" (Mantiq's quant)" if gguf else " (your EXL3 folder)" if own else " (Mia-AiLab's EXL3 quant)"))
    fmt = mm3_kv_format(prev_args)                     # (a setup again keeps the config's --kv-cache)
    par = getattr(a, "parallel", None) or setup_ctx.previous_parallel()   # (--parallel: kept)
    apu = apu_kind(pc["gpus"])
    rec = mm3_recommended_context(vram, total, fmt, need, par, apu)
    ctx = choose_context(a, prev_ctx, MM3_CONTEXTS, rec)
    ok(f"context: {ctx} tokens" + (" (recommended for this PC's memory)" if ctx == rec else "") +
       (f", for each of {par} conversations at once (--parallel)" if par > 1 else ""))
    mm3_context_notes(ctx, vram, total, fmt, need, par, apu)
    models = _resolve_models_directory(a, inst)
    d = mm3_dir(a, models, prev, quant)
    ok(f"model folder: {d}")
    llama = tools_step(a)                              # 3
    meta = build_step(a, pc, llama, "mntq-mm3")        # 4
    files = mm3_gguf_model_step(a, d, quant) if gguf else mm3_own_step(d) if own else mm3_model_step(a, d)   # 5
    if files is None:
        return None
    companions = mm3_companions_step(a, d, a.backend == "hip") if gguf else None  # (a GGUF's pictures and draft)
    pack = mm3_pack_step(a, d, files, gguf, companions)  # 6
    if own:                                            # the folder's own chat template, else MiniMax's (the pack's copy)
        body, label = own_template(d)
        put_template(pack, body)
        ok(f"chat template: {label.replace('the base model', 'MiniMax')}")
    step(7, "images (the vision tower)")
    if a.no_vision:
        ok("pictures: off (--no-vision): the model reads text only")
    elif mm3_pack_has_vision(pack):
        ok("pictures: ON - the model's own vision tower runs in the engine; it stays in RAM and comes to the GPU only "
           "while a picture is read (no VRAM kept for it); the server resizes the pictures, the Chat's picture button "
           "is shown")
    elif gguf:
        ok(f"pictures: none - no vision tower beside {name}: text only")
    else:
        ok("no vision tower in this pack: text only")
    cfg_path = write_config_mm3(a, pc, meta, pack, ctx, models, d, quant, bool(own))   # 8
    if S.UI is not None:                               # 9: how this PC reads prompts fastest, measured
        S.UI.step(9, "prefill calibration")
    prefill_calibration(cfg_path, "once, for this setup")
    par = parallel_of(read_json(cfg_path))             # (as written: the config before's --parallel may be another quant's)
    if par > 1:                                        # (the engine drafts for one conversation only: nothing to measure)
        ok(f"DSpark: off while {par} conversations are answered at once; --parallel 1 brings it back")
    elif CDS.has_drafter(read_json(cfg_path)):         # 9: the DSpark drafter, measured on this PC (or chosen)
        _offer_drafting_measure(a, cfg_path, "MiniMax's DSpark drafter", "10-30",
                                "speed calibration: the DSpark drafter or none", speed_calibration)
    return cfg_path


def set_up_qwen(a: argparse.Namespace, prev: dict) -> Path | None:
    """CYBER-FROST-3.8-PS's steps 1-8: the PC (NVIDIA from V100, or AMD), the context (recommended by this PC's VRAM),
    the engine (build/mntq), the file (pinned, sha256-checked), the pack and the MTP drafter, the config; then the
    drafter measured."""
    if is_ggml_engine(a.backend):
        # (this setup's work is the CUDA/HIP engine's alone: the pack and the MTP drafter are its own formats, and
        #  every flag written below - --pack, --native, --mtp - is one it takes.  mntq-metal and mntq-cpu read the
        #  GGUF themselves (--gguf), so a Qwen MoE file of the user's own is added on them instead)
        fail(f"{QWEN_SHOWN} runs on Mantiq's CUDA or HIP engine only: its pack and its MTP drafter are that engine's",
             f"on {ggml_engine_label(a.backend)} add a Qwen3.5/3.6-MoE GGUF file you already "
             f"have instead: {ME} --add-local-model <file.gguf>")
    setup_ctx = SetupContext(args=a, prev=prev, family="qwen")
    inst, prev_ctx = setup_ctx.installer_meta, setup_ctx.previous_context()
    m = qwen_entry()
    pc = check_pc(a, "qwen")                           # 1
    setup_ctx.pc_info = pc
    total, _ = mem_gb()
    vram = sum(g["vram_gb"] for g in pc["gpus"])
    if vram + total < m["memory_gb"]:
        warn(f"{vram:.0f} GB of VRAM and {total:.0f} GB of RAM: below the ~{m['memory_gb']:.0f} GB that hold all of its "
             "experts - the engine reads the others from the SSD when they are routed (slower)")
    step(2, "your choices")                            # 2
    ok(f"model: {Q.shown('qwen', 'q5_k_m', m['download_gb'])} - a fine-tune of Qwen3.8-Flash-Next "
       "(Qwen Community License 1.0: LICENSE.qwen-community-1.0; a Model-as-a-Service business needs Qwen's own license)")
    rec = qwen_recommended_context(vram, vram + total < m["memory_gb"])
    ctx = choose_context(a, prev_ctx, QWEN_CONTEXTS, rec)
    ok(f"context: {ctx} tokens" + (" (recommended for this PC's VRAM)" if ctx == rec else "") +
       f"; its KV cache: {qwen_kv_gb(ctx):.1f} GB of VRAM")
    models = _resolve_models_directory(a, inst)
    d = qwen_dir(a, models, prev)
    ok(f"model folder: {d}")
    llama = tools_step(a)                              # 3
    meta = build_step(a, pc, llama)                    # 4
    files = qwen_model_step(a, d)                      # 5
    if files is None:
        return None
    pack = qwen_pack_step(a, d, files, llama)          # 6
    vision = qwen_vision_step(a, pc, meta, llama, d, files[0])   # 7
    cfg_path = write_config_qwen(a, pc, meta, pack, files[0], ctx, models, d, vision)   # 8
    if "mtp_calibration" not in (read_json(cfg_path).get("installer") or {}) or a.calibrate:
        _offer_drafting_measure(a, cfg_path, "the MTP drafter", "10-40",
                                "speed calibration: the MTP drafter or none", qwen_draft_calibration)
    return cfg_path


def set_up_qwen_moe(a: argparse.Namespace, prev: dict, model: str) -> Path | None:
    """A qwen35moe model's steps 1-6 and 8: the PC (NVIDIA from V100, or AMD), the context (recommended by this PC's
    VRAM), the engine (build/mntq), the file (pinned, sha256-checked), the pack and its MTP drafter, the config; then
    the drafter measured, when the model file carried a NextN block to build one from.  Text only (no vision tower)."""
    e = QWEN_MOE_MODELS[model]
    if is_ggml_engine(a.backend):
        # (as set_up_qwen: the pack, the MTP drafter and the flags written below are the CUDA/HIP engine's formats)
        fail(f"{e['shown']} runs on Mantiq's CUDA or HIP engine only: its pack and its MTP drafter are that engine's",
             f"on {ggml_engine_label(a.backend)} add a Qwen3.5/3.6-MoE GGUF file you already "
             f"have instead: {ME} --add-local-model <file.gguf>")
    setup_ctx = SetupContext(args=a, prev=prev, family="qwen", qwen_model=model)
    inst, prev_ctx = setup_ctx.installer_meta, setup_ctx.previous_context()
    m = qwen_moe_entry(model)
    pc = check_pc(a, "qwen")                           # 1
    setup_ctx.pc_info = pc
    total, _ = mem_gb()
    vram = sum(g["vram_gb"] for g in pc["gpus"])
    if vram + total < m["memory_gb"]:
        warn(f"{vram:.0f} GB of VRAM and {total:.0f} GB of RAM: below the ~{m['memory_gb']:.0f} GB the model runs in - "
             "the engine reads the experts that do not fit from the SSD when they are routed (slower)")
    step(2, "your choices")                            # 2
    ok(f"model: {Q.shown('qwen', e['key'], m['download_gb'])} - {e['blurb']}; "
       "35B parameters, 8 of 256 experts routed a token, text only")
    rec = qwen_recommended_context(vram, vram + total < m["memory_gb"], QWEN_SMALL_KV_BYTES, QWEN_SMALL_CONTEXTS)
    ctx = choose_context(a, prev_ctx, QWEN_SMALL_CONTEXTS, rec)
    ok(f"context: {ctx} tokens" + (" (recommended for this PC's VRAM)" if ctx == rec else "") +
       f"; its KV cache: {qwen_kv_gb(ctx, QWEN_SMALL_KV_BYTES):.1f} GB of VRAM")
    models = _resolve_models_directory(a, inst)
    d = qwen_moe_dir(a, models, prev, model)
    ok(f"model folder: {d}")
    llama = tools_step(a)                              # 3
    meta = build_step(a, pc, llama)                    # 4
    files = qwen_moe_model_step(a, d, model)           # 5
    if files is None:
        return None
    pack = qwen_moe_pack_step(a, d, files, llama)      # 6
    step(7, "images (the vision encoder)")             # 7
    ok("none: this model reads text only (a qwen35moe file carries no vision tower)")
    cfg_path = write_config_qwen_moe(a, pc, meta, pack, files[0], ctx, models, d, model)   # 8
    if (pack / "mtp" / "dense.txt").exists() and \
            ("mtp_calibration" not in (read_json(cfg_path).get("installer") or {}) or a.calibrate):
        _offer_drafting_measure(a, cfg_path, "the MTP drafter", "10-40",
                                "speed calibration: the MTP drafter or none", qwen_draft_calibration)
    return cfg_path


def add_model_setup(a) -> Path:
    """What adding a model needs of the setup besides the file itself: llama.cpp's gguf-py and the engine.

    The pack builder rounds the router and the GDN gates with llama.cpp's gguf-py alone (tools/iq_pack.py
    --compat-bf16 through tools/_paths.py), and the model can only be started once the engine is compiled.  A
    portable download ships both (its third_party/llama.cpp carries gguf-py/, its build/ the engine), so adding a
    model there needs no download and no compile - this stays fully offline.  Only a tree that must actually
    compile the engine fetches llama.cpp's source (step 3, below).  Returns llama.cpp's folder."""
    llama = (Path(a.llama_dir).expanduser().resolve() if getattr(a, "llama_dir", None)
             else ROOT / "third_party" / "llama.cpp")
    if not getattr(a, "backend", None):              # (--add-local-model: main has not picked this PC's backend yet)
        # the engine this tree already has first (a portable download ships one): without it a PC with a card built
        # a CUDA engine here - and a CPU download's tree has no llama.cpp source for that build to use
        a.backend = built_backend() or ("metal" if apple_silicon() else
                                        "hip" if not S.gpus() and any(g["arch"] in HIP_ARCHS for g in S.amd_gpus())
                                        else "cuda")
    select_build_backend(a.backend)                  # (exe_for_target must look in this backend's build folder)
    # Step 3 (the Python packages and llama.cpp's source) runs only when this tree must compile an engine here (none
    # is present), or when the pack builder's own gguf-py is missing: neither the pack builder (gguf-py alone) nor a
    # shipped engine needs llama.cpp's source.  Requiring ggml/CMakeLists.txt merely because it is absent made every
    # portable download pull the source on its first model - exactly the download this avoids.
    if not (llama / "gguf-py").is_dir() or not exe_for_target("mntq").exists():
        llama = tools_step(a)                        # 3: the Python packages and llama.cpp's source
    if not exe_for_target("mntq").exists():
        pc = check_pc(a, "qwen")                     # 1: this PC
        build_step(a, pc, llama)                     # 4: the engine (10-30 minutes, once)
    return llama


def build_vision_only(a) -> bool:
    """The Models page's Images picker, on a copy whose image encoder was never built: compile it alone
    (build-vision/bin/mntq-vision) and exit.  The setup's own step 7 is what this runs - this PC (step 1), llama.cpp's
    source and a built engine (steps 3 and 4, both kept: an engine already compiled here is not recompiled), the
    engine's stamp, then the encoder for the same GPUs.  serve/server.py runs it as `mntq.py --build-vision --yes
    --no-start` and streams its lines into the Images picker's log (no terminal window is opened: --yes)."""
    llama = add_model_setup(a)
    pc = check_pc(a, "qwen")
    meta = build_step(a, pc, llama)
    return vision_encoder_ready(a, pc, meta, llama)


def add_glm_model_flow(a, src: Path) -> Path | None:
    """A GLM-5.3-Flash GGUF file of the user's own (glm5-next): its pack, under models_cfg/packs beside the other
    models' packs (the GGUF files stay where they are; pack_step uses a pack that already indexes them as it is), and
    the config write_config writes (models_cfg/mntq-<the model's name>.json, from the GGUF file), so the model is
    offered with the others on the next start.  The engine settings this PC's own GLM config carries - its VRAM reserve,
    KV format, expert cache and environment - stay for the new model too."""
    files = gguf_shards(src)
    quant = quant_of(files[0])
    cfg_path = ROOT / "models_cfg" / f"mntq-{glm_model_name(files[0]) or quant.lower()}.json"
    if cfg_path.exists():
        ok(f"{cfg_path.name} is already in the list: nothing was added")
        return cfg_path
    prev = next((c for c in map(read_json, configs()) if Q.family_of(c) == "glm"), {})
    ctx = int(flag_value(prev.get("args") or [], "--max-context") or DEFAULT_CONTEXT)
    llama = add_model_setup(a)                       # (llama.cpp's gguf-py for the pack, and the engine to run it)
    pc = check_pc(a, "glm")
    d = files[0].parent
    pack = pack_step(a, d, files, llama, quant)     # (the pack every engine reads the model through)
    cfg_path = write_config(a, pc, read_json(STAMP), pack, quant, ctx, d, None,
                            ("local", files[0]), None, files[0], d)
    cfg = read_json(cfg_path)
    metal = is_ggml_engine(pc.get("backend"))
    kept = [] if metal else keep_args(prev.get("args") or [], cfg["args"],
                                      ("--kv", "--vram-reserve-mib", "--expert-cache", "--kv-streaming"))
    if prev.get("env"):
        # (the hand-tuned environment of this PC's GLM setup: this portable build needs its own, e.g. a tiny pool)
        cfg["env"] = {**prev["env"], **(cfg.get("env") or {})}
        kept += [f"env {k}" for k in prev["env"]]
    if kept:
        ok("kept from the config before: " + ", ".join(kept))
        atomic_write_json(cfg_path, N.env_out(cfg))
    say()
    say(f"  {quant} ({src.name}) was added: start {ME} again and it is in the list.")
    return cfg_path


def add_model_flow(a) -> Path | None:
    """The model list's last line ("Add Your Model"): a GLM-5.3-Flash or Qwen3.5/3.6-MoE GGUF file of the user's own.
    It asks for the file's full path, builds its pack - the engine's index of the model file, and the MTP drafter from
    its NextN block when it has one - beside the project's other packs and writes its config, so the model is offered
    with the others on the next start.  The engine, the GPUs, the port and the environment are taken from the newest
    config of the same family (this PC's own setup) when there is one."""
    say()
    say("  Add a model of your own: a GLM-5.3-Flash (glm5-next) or a Qwen3.5/3.6-MoE (qwen35moe) GGUF file.")
    given = str(getattr(a, "add_local_model", "") or "").strip().strip('"').strip("'")
    if not given:                                    # (--add-local-model: the Models page's button, no question asked)
        given = ask_text("  Its full path (.gguf)", "", a.yes).strip().strip('"').strip("'")
    if not given:
        warn("no path was given: nothing was added")
        return None
    src = Path(given).expanduser()
    if not src.is_file():
        fail(f"{src} is not a file", "give the full path of the model's .gguf file (shard 1, when it is split)")
    meta = gguf_metadata(src)
    arch = str(meta.get("general.architecture") or "")
    if arch in GLM_ARCHS:
        return add_glm_model_flow(a, src)
    if arch not in QWEN_ARCHS:
        fail(f"{src.name}: its general.architecture is {arch or 'unreadable'}, neither GLM-5.3-Flash (glm5-next) "
             "nor a Qwen MoE (qwen35moe)",
             "this flow takes glm5-next / glm5next and qwen35moe / qwen4exp GGUF files")
    if not int(meta.get(f"{arch}.expert_count") or 0):
        # a dense Qwen (qwen35: no ffn_*_exps.weight and no expert_count): the engine serves routed experts only, so
        # its pack would have nothing to serve - say so here, before the pack builder spends minutes and then fails
        fail(f"{src.name}: a dense Qwen ({arch}), not a MoE - it has no routed experts for this engine to serve",
             "a served Qwen file is a qwen35moe (Qwen3.5/3.6-MoE) or a qwen4exp one, and it carries expert_count")
    name = model_file_stem(src)
    cfg_path = ROOT / "models_cfg" / f"mntq-{name}.json"
    if cfg_path.exists():
        # a config written before Qwen4's MTP drafter was built for it: its pack has no mtp/ yet -
        # build the drafter into the pack now (the same automatic step as a fresh add), so the folder
        # is never something the user has to make by hand
        _files = gguf_shards(src)
        _pack = ROOT / "models_cfg" / "packs" / name
        _mtpsrc = mtp_source(src, _files)
        if arch == "qwen4exp" and int(meta.get("qwen4exp.embedding_length") or 0) == 2048 and \
                gguf_has_mtp(_mtpsrc) and not (_pack / "mtp" / "dense.txt").exists():
            say(f"  The MTP drafter from {_mtpsrc.name}'s NextN block (requantized for the drafts; about a minute) ...")
            _env = dict(os.environ, STRATA_GGUF_PY=str(ROOT / "third_party" / "llama.cpp" / "gguf-py"))
            _r = run([sys.executable, str(ROOT / "tools" / "mtp_from_gguf.py"), "--gguf", str(_mtpsrc),
                      "--out", str(_pack / "mtp")], env=_env, check=False)
            if _r.returncode == 0 and (_pack / "mtp" / "dense.txt").exists():
                ok(f"MTP drafter built: {_pack / 'mtp'}")
            else:
                warn("no MTP drafter could be built from this model file: drafting falls back to prompt lookup alone")
        # a CPU-lane config whose pack has no index/dense/experts yet: build the full pack now (the same
        # automatic step as a fresh add), so the pack is complete on every lane without a manual step
        if read_json(cfg_path).get("backend") == "cpu" and \
                not all((_pack / f).exists() for f in PACK_FILES):
            say(f"  Building the pack of {src.name} in {_pack} (a few minutes) ...")
            _envq = dict(os.environ, STRATA_GGUF_PY=str(ROOT / "third_party" / "llama.cpp" / "gguf-py"))
            _tools = S.source_hash(QWEN_PACK_TOOLS)
            run([sys.executable, str(ROOT / "tools" / "iq_pack.py"), "--gguf", str(_files[0]), "--out", str(_pack),
                 "--compat-bf16"], env=_envq)
            if all((_pack / f).exists() for f in PACK_FILES):
                qwen_expert_profile(_pack)
                stamp_pack(_pack, _files)
                _rec = read_json(_pack / PACK_SOURCES)
                _rec["tools"] = _tools
                atomic_write_json((_pack / PACK_SOURCES), _rec)
                ok(f"pack: {_pack}")
            else:
                warn("the pack builder did not finish: the CPU engine still runs from the GGUF itself")
        # a CPU-lane config whose pack has no mtp/ yet: build the drafter folder now (the same automatic step
        # as a fresh add), so the folder is never something the user has to make by hand
        if read_json(cfg_path).get("backend") == "cpu" and gguf_has_mtp(_mtpsrc) and \
                not (_pack / "mtp" / "dense.txt").exists():
            say(f"  The MTP drafter from {_mtpsrc.name}'s NextN block (requantized for the drafts; about a minute) ...")
            _env = dict(os.environ, STRATA_GGUF_PY=str(ROOT / "third_party" / "llama.cpp" / "gguf-py"))
            _r = run([sys.executable, str(ROOT / "tools" / "mtp_from_gguf.py"), "--gguf", str(_mtpsrc),
                      "--out", str(_pack / "mtp")], env=_env, check=False)
            if _r.returncode == 0 and (_pack / "mtp" / "dense.txt").exists():
                ok(f"MTP drafter built: {_pack / 'mtp'}")
            else:
                warn("no MTP drafter folder could be built from this model file (the CPU engine drafts from the "
                     "file's NextN block directly, so nothing is lost)")
        # a CPU-lane config written while the qwen4exp MTP block was not drafted with: drop --no-mtp (and the
        # lookup it took with it) so the engine drafts from the file's own NextN block, as it does everywhere else
        cfg_now = read_json(cfg_path)
        if cfg_now.get("backend") == "cpu" and "--no-mtp" in (cfg_now.get("args") or []):
            a2 = [x for x in (cfg_now.get("args") or []) if x != "--no-mtp"]
            if "--suffix-draft" not in a2[:-1]:
                a2 += ["--suffix-draft", "3"]
            else:
                i = a2.index("--suffix-draft")
                if a2[i + 1] == "0":
                    a2[i + 1] = "3"
            cfg_now["args"] = a2
            atomic_write_json(cfg_path, cfg_now)
            ok(f"{cfg_path.name}: drafting enabled (MTP from the file's NextN block)")
        # a --ple-gguf written before donor selection checked the table's type points at the first sibling
        # carrying a table (for the `--no-ple` releases, an unrelated model's Q5_0 table, which the native
        # engine refuses at start): repoint it at a donor this lane's engine can read
        cfg_now = read_json(cfg_path)
        if arch == "qwen4exp" and int(meta.get("qwen4exp.embedding_length") or 0) == 2048 and \
                "--ple-gguf" in (cfg_now.get("args") or []):
            _types = None if is_ggml_engine(cfg_now.get("backend")) or is_ggml_engine(built_backend()) \
                else PLE_TABLE_TYPES
            _ple = qwen4_ple_gguf(src, _files, _types)
            _args = list(cfg_now.get("args") or [])
            _i = _args.index("--ple-gguf")
            if _ple is not None and _i + 1 < len(_args) and Path(_args[_i + 1]) != _ple:
                _args[_i + 1] = str(_ple)
                cfg_now["args"] = _args
                atomic_write_json(cfg_path, cfg_now)
                ok(f"{cfg_path.name}: PLE table now borrowed from {_ple.name}")
            elif _ple is None:
                warn(f"{cfg_path.name}: no GGUF beside {src.name} carries a PLE table this engine can read "
                     f"({'any quantized type' if _types is None else '/'.join(PLE_TABLE_TYPES)}): download "
                     "Qwen4-35B-A3B-PLE-Q4.gguf into that folder and add the model again")
        # a qwen35moe config written for the canonical engine moves to the q4_lite one (which serves it
        # with the same speed - see the fresh-add exe choice): re-adding the model is enough to merge
        cfg_now = read_json(cfg_path)
        lite = q4lite_exe()
        if arch == "qwen35moe" and cfg_now.get("backend") in (None, "cuda") and \
                Path(cfg_now.get("exe") or "").resolve() == EXE.resolve() and \
                (lite is None or Path(cfg_now.get("exe") or "").resolve() != lite.resolve()):
            if lite is not None:
                cfg_now["exe"] = str(lite)
                cfg_now["lib_dirs"] = [str(lite.parent)]
                atomic_write_json(cfg_path, cfg_now)
                ok(f"{cfg_path.name}: now served by the q4_lite engine ({lite})")
            else:
                warn(f"{cfg_path.name}: the q4_lite engine is not built, so it keeps the canonical engine - "
                     "run build-q4lite-portable.bat to build it (it also serves Qwen4)")
        # a ggml-lane's config whose exe names a build folder this tree does not carry (the CUDA default
        # build/mntq.exe, written when a backend switch did not reach the setup's own globals): point it at
        # this backend's engine, which the tree does carry, so re-adding the model repairs the config
        cfg_now = read_json(cfg_path)
        if is_ggml_engine(cfg_now.get("backend")) and not Path(cfg_now.get("exe") or "").is_file():
            _fixed = get_build_paths(cfg_now["backend"]).exe
            if _fixed.is_file():
                cfg_now["exe"] = str(_fixed)
                cfg_now["lib_dirs"] = [str(_fixed.parent)]
                atomic_write_json(cfg_path, cfg_now)
                ok(f"{cfg_path.name}: engine corrected to this tree's {_fixed.name} ({_fixed.parent})")
        ok(f"{cfg_path.name} is already in the list: nothing was added")
        return cfg_path
    files = gguf_shards(src)
    pack = ROOT / "models_cfg" / "packs" / name
    # Qwen4-35B-A3B is `qwen4exp` at the q4_lite geometry.  Its published file is llama.cpp's merged layout
    # (attn_qkv_gate, ssm_beta_alpha, hc_*_down_inject) with the 41st block as the in-file MTP block; the
    # q4_lite engine wants the 40-block trunk with those tensors split, and its PLE table is in the last shard.
    ggml_lane = is_ggml_engine(a.backend) or is_ggml_engine(built_backend())
    q4lite = (arch == "qwen4exp" and int(meta.get("qwen4exp.embedding_length") or 0) == 2048)
    # the ggml lanes dequantize the PLE table with ggml's generic kernels (any type); the native CUDA/HIP
    # engine's PleTable reads only IQ4_NL/Q8_0/BF16 rows, so its donor must be one of those
    ple_gguf = (qwen4_ple_gguf(src, files, None if ggml_lane else PLE_TABLE_TYPES) if q4lite else None)
    # The engine reads the published file as it is: iq_pack and both loaders make the trunk cuts (split the
    # fused tensors, drop the MTP block) as views over the original shards, so no trunk copy is written any
    # more (tools/qwen4_split_gguf.py still makes one for other tools).  `trunk` below is shard 1 itself.
    env_trunk = dict(os.environ, STRATA_GGUF_PY=str(ROOT / "third_party" / "llama.cpp" / "gguf-py"))
    if q4lite and ggml_lane and ple_gguf is None:
        fail(f"{src.name} has no per_layer_token_embd.weight, and no other GGUF beside it carries one",
             "download Qwen4-35B-A3B-PLE-Q4.gguf (or the model's official last shard) into the same "
             "folder and add the model again")
    trunk = files[0] if q4lite else None
    pack_src = trunk if q4lite else files[0]
    if q4lite and ggml_lane:
        # The native Mantiq CPU engine now implements qwen4exp itself (hyper-connections, GDN, QSA, PLE, MoE): the
        # published shards run in mntq-cpu as they are (its loader splits the fused tensors and reads the PLE
        # table from the shard that carries it) through the same serve protocol the dashboard drives every
        # Mantiq engine with.  No llama-server lane.
        exe = ROOT / BUILD_DIRS["cpu"] / engine_name("cpu")
        if not exe.is_file():
            fail(f"the native CPU engine is not built ({exe})",
                 "run build-cpu.bat, or use a portable package that carries build-cpu")
        # The full pack, built exactly as the CUDA lane builds it (index, dense.bin, native_experts.txt,
        # compat-bf16.json, the tokenizer, the expert profile, the stamp): the CPU engine reads the GGUF itself
        # and needs only the tokenizer from it, but the pack is the model's one index on every lane - complete,
        # identical, and ready if the model is later served by the CUDA engine.  Built again when its tools or
        # the model file changed (the same freshness gate as the other pack steps).
        tools = S.source_hash(QWEN_PACK_TOOLS)
        need = list(PACK_FILES) + ["expert-profile.bin"]
        if a.repack or read_json(pack / PACK_SOURCES).get("tools") != tools or \
                not all((pack / f).exists() for f in need) or pack_stale(pack, files) is not None:
            try:
                pack.parent.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                fail(f"{pack.parent} cannot be made: the pack is written beside the other models' packs "
                     f"(models_cfg/packs)", str(e))
            if not os.access(pack.parent, os.W_OK):
                fail(f"{pack.parent} is not writable: the pack is written beside the other models' packs "
                     f"(models_cfg/packs)", f"make {ROOT / 'models_cfg'} writable, or run Mantiq from a folder you can write")
            say(f"  Building the pack of {src.name} in {pack} (a few minutes) ...")
            run([sys.executable, str(ROOT / "tools" / "iq_pack.py"), "--gguf", str(pack_src), "--out", str(pack),
                 "--compat-bf16"], env=env_trunk)
            missing = [f for f in PACK_FILES if not (pack / f).exists()]
            if missing:
                fail(f"the pack builder did not write {pack / missing[0]}", "the reason is in the messages above")
            qwen_expert_profile(pack)                  # (this model's own ranking, inside the pack)
            stamp_pack(pack, files)
            rec = read_json(pack / PACK_SOURCES)
            rec["tools"] = tools
            atomic_write_json((pack / PACK_SOURCES), rec)
            ok(f"pack: {pack}")
        # Mantiq's dashboard tokenizes the prompt itself and drives the engine with token ids: export the GGUF's
        # tokenizer and chat template for it (the same export a CUDA pack gets).
        tok_dir = pack / "tokenizer"
        # The MTP drafter, built into <pack>/mtp exactly as the CUDA pack's is (the same automatic step, so the
        # folder exists on every lane): the CPU engine drafts from the file's own NextN block as it runs - it
        # never reads this folder - but the pack is complete and identical either way, and a later switch to the
        # CUDA engine finds its drafter already built.
        _mtpsrc = mtp_source(src, files)
        if gguf_has_mtp(_mtpsrc) and not (pack / "mtp" / "dense.txt").exists():
            say(f"  The MTP drafter from {_mtpsrc.name}'s NextN block (requantized for the drafts; about a minute) ...")
            r = run([sys.executable, str(ROOT / "tools" / "mtp_from_gguf.py"), "--gguf", str(_mtpsrc),
                     "--out", str(pack / "mtp")], env=env_trunk, check=False)
            if r.returncode == 0 and (pack / "mtp" / "dense.txt").exists():
                ok(f"MTP drafter built: {pack / 'mtp'}")
            else:
                warn("no MTP drafter folder could be built from this model file (the CPU engine drafts from the "
                     "file's NextN block directly, so nothing is lost)")
        port = 7712
        # MTP on: the CPU engine loads the NextN block straight from the GGUF, and the prompt lookup drafts
        # alongside it where the text repeats - both exact, the window verifies every token.
        args = ["--gguf", str(trunk), "--max-context", "32768", "--suffix-draft", "3"]
        cfg = {"exe": str(exe), "args": args, "cwd": str(ROOT), "port": port,
               "backend": "cpu", "gpu": [],
               "tokenizer": str(tok_dir),
               "model_name": "qwen4exp", "architecture": "qwen4exp",
               "sampling": dict(Q.MODEL_DEFAULTS["qwen"][0]),
               "log": str(ROOT / f"{cfg_path.stem}.log"),
               "installer": {"family": "qwen", "models_dir": str(src.parent), "quant": f"pack-{name}",
                             "qwen_quant": gguf_quant_name(src), "gguf": str(src),
                             "geometry": "q4_lite", "trunk": str(trunk), "lane": "mntq-cpu",
                             "written": time.strftime("%Y-%m-%d %H:%M")}}
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(cfg_path, cfg)
        ok(f"config: {cfg_path}")
        ok(f"start script: {write_run_script(cfg_path, port)}")
        say()
        say(f"  {Q.shown('qwen', cfg['installer']['qwen_quant'], name=name)} was added to the native Mantiq CPU engine.")
        return cfg_path
    llama = add_model_setup(a)                       # (llama.cpp's gguf-py for the pack, and the engine to run it)
    # the previous qwen config seeds the context/port (and, when no backend was named, the lane): with an
    # explicit --backend, a config of another lane (a CPU-lane model beside CUDA ones) must not be picked
    # just for being the most recently touched file, or the new config gets that lane's engine flags.
    prevs = [c for c in map(read_json, configs()) if Q.family_of(c) == "qwen"]
    if a.backend:
        prev = next((c for c in prevs if c.get("backend") in (None, a.backend)), {})
    else:
        prev = prevs[0] if prevs else {}
    ctx = int(flag_value(prev.get("args") or [], "--max-context") or DEFAULT_CONTEXT)
    port = int(prev.get("port") or 7711)
    metal = is_ggml_engine(a.backend) or is_ggml_engine(prev.get("backend")) or (q4lite and ggml_lane)
    gpulist = S.gpus() or []
    vram_gbs = [g.get("vram_gb", 0) for g in gpulist]
    def _cc(g):                                      # CUDA reports an int; a HIP arch is a string ("gfx1151")
        try:
            return int(g.get("arch", 0) or 0)
        except (TypeError, ValueError):
            return 0
    gpu_archs = [_cc(g) for g in gpulist]
    # Maxwell/Pascal have no tensor cores and a small-card pipeline; anything below Volta (70) or
    # below 6 GB of VRAM needs the conservative settings.  This covers a 8 GB Quadro M5000 (sm_52)
    # as well as a 4 GB GTX 1050 Ti (sm_61) and small Turing cards.
    small_gpu = bool((gpu_archs and min(gpu_archs) < 70) or (vram_gbs and min(vram_gbs) < 6))
    small_vram = min(vram_gbs) if vram_gbs else 4
    mtp = False
    say()
    # the pack is built for every engine - models_cfg/packs/<the model>: the CUDA / HIP engine loads it (--pack) while
    # the ggml one reads the GGUF file itself and takes the pack's tokenizer and its expert-profile.bin, so one model's
    # files are the same whichever engine serves it
    env = dict(os.environ, STRATA_GGUF_PY=str(llama / "gguf-py"))
    say(f"  Building the pack of {src.name} in {pack} (a few minutes) ...")
    run([sys.executable, str(ROOT / "tools" / "iq_pack.py"), "--gguf", str(pack_src), "--out", str(pack),
         "--compat-bf16"], env=env)
    missing = [f for f in PACK_FILES if not (pack / f).exists()]
    if missing:
        fail(f"the pack builder did not write {pack / missing[0]}", "the reason is in the messages above")
    if metal:
        # ggml reads the GGUF file itself (as write_config's metal branch): none of the CUDA / HIP engine's flags.
        # Its profile is the pack's own, seeded from the routing table its native_experts.txt records (just written) -
        # without one --expert-profile-save would rewrite an empty order after every request
        model_gguf = trunk if q4lite else files[0]
        args = ["--gguf", str(model_gguf), "--max-context", str(ctx),
                "--expert-profile-save", str(pack / "expert-profile.bin")]
        prof = qwen_expert_profile(pack) or ggml_expert_profile(model_gguf, pack / "expert-profile.bin")
        if prof:
            args += ["--expert-profile", str(prof)]
    else:
        if q4lite:
            if ple_gguf is None:
                fail(f"{src.name} has no usable per_layer_token_embd.weight table, and no GGUF beside it carries one "
                     "the engine can read (IQ4_NL, Q8_0 or BF16)",
                     "download Qwen4-35B-A3B-PLE-Q4.gguf (or the model's official last shard) into the same folder "
                     "and add the model again")
            # Qwen4's MTP block (blk.40, nextn.hc_*): built into <pack>/mtp automatically, exactly like every
            # other model's NextN block (tools/mtp_from_gguf.py reads this file's own q4_lite geometry); a file
            # whose block does not convert falls back to prompt lookup alone, and is told so.  A `--no-nextn`
            # file's block lives in the standalone mtp-*.gguf beside it (mtp_source finds it); the external
            # MTP the user chose for this pack (its mtp-source.json marker) outranks both, so a re-add keeps it.
            override = mtp_override(pack, src)
            mtp_src = override or mtp_source(src, files)
            mtp = gguf_has_mtp(mtp_src)
            if mtp:
                say(f"  The MTP drafter from {mtp_src.name}'s NextN block (requantized for the drafts; about a minute) ...")
                r = run([sys.executable, str(ROOT / "tools" / "mtp_from_gguf.py"), "--gguf", str(mtp_src),
                         "--out", str(pack / "mtp")], env=env, check=False)
                if r.returncode != 0 or not (pack / "mtp" / "dense.txt").exists():
                    warn("no MTP drafter could be built from this model file: drafting falls back to prompt lookup alone")
                    mtp = False
                else:
                    write_mtp_marker(pack, mtp_src, override is not None)
            args = ["--pack", str(pack), "--native", str(trunk),
                    "--native-dense-gguf", str(trunk),
                    # ram: warm the n-gram table into RAM after the expert arena loads. Its 16 random rows a token
                    # otherwise fault (2.4 ms/token): 4K prefill measured 325 -> 1362 tok/s, 8K 352 -> 1675. The
                    # engine keeps the mapping when the table would not fit beside the arena.
                    "--ple-gguf", str(ple_gguf), "--ple-io", "ram",
                    "--max-context", str(ctx),
                    "--spec", "2", "--prompt-window", "16", "--suffix-draft", "4",
                    "--mtp-max-t", "2" if mtp else "1",
                    # a 2 GiB conversation cache: the 8 GiB default fights the PLE table's 10.7 GiB for RAM
                    "--prompt-cache-ram", "2048",
                    "--expert-cache", "auto", "--prefill", "auto", "--stop-eos", "--adapt-every", "16"]
        else:
            override = mtp_override(pack, src)      # (the user's chosen external MTP: see the q4lite branch above)
            mtp_src = override or mtp_source(src, files)
            mtp = gguf_has_mtp(mtp_src)
            if mtp:
                say(f"  The MTP drafter from {mtp_src.name}'s NextN block (a few minutes) ...")
                r = run([sys.executable, str(ROOT / "tools" / "mtp_from_gguf.py"), "--gguf", str(mtp_src),
                         "--out", str(pack / "mtp")], env=env, check=False)
                if r.returncode != 0 or not (pack / "mtp" / "dense.txt").exists():
                    warn("no MTP drafter could be built from this model file: drafting falls back to prompt lookup alone")
                    mtp = False
                else:
                    write_mtp_marker(pack, mtp_src, override is not None)
            # (PLE is qwen4exp's alone: the engine opens a --ple-gguf table whenever it is given one, and a qwen35moe / qwen35
            # file has no per_layer_token_embd.weight to open, so passing it there fails the start)
            args = ["--pack", str(pack), "--native", str(src)]
            if arch not in ("qwen35moe", "qwen35"):
                args += ["--ple-gguf", str(src)]
            # (prompts read in adaptive chunks: --prefill auto sizes the chunk from what the expert cache can lend, up to
            #  8192, instead of writing a fixed chunk - the fast path for every native pack, qwen35moe's included)
            args += ["--max-context", str(ctx),
                     "--spec", "4", "--prompt-window", "16", "--suffix-draft", "4", "--mtp-max-t", "2" if mtp else "1",
                     "--expert-cache", "auto", "--prefill", "auto", "--stop-eos", "--adapt-every", "16"]
        # (--spec needs the device residency table a profile builds: this pack's own, built from its geometry and its
        #  routing record when it has one - the family's shipped file is only a model's warm start, never the ranking)
        prof = qwen_expert_profile(pack)
        if q4lite and not prof:
            run([sys.executable, str(ROOT / "tools" / "make_profile.py"), "--no-base", "--n-layer", "40",
                 "--n-expert", "256", "--out", str(pack / "expert-profile.bin")], check=False)
            prof = qwen_expert_profile(pack)
        if prof:
            args += ["--expert-profile", str(prof), "--expert-profile-save", str(prof)]
        if mtp:
            args += ["--mtp", str(pack / "mtp")]
    if small_gpu and not metal:
        # Two tiers, both written with no user input:
        #   6-12 GB (an 8 GB Quadro M5000): let the engine size the pool from the free VRAM.  `auto` gives about
        #     3.8 GiB / 2100 of the 10240 (layer, expert) pairs on 8 GB with MTP kept - a ~29% hit rate and real
        #     GPU work (~17.7 tok/s measured).  A fixed 150 slots is 1.5% of the experts, the old 1.5% utilisation.
        #   under 6 GB (a 4 GB GTX 1050 Ti): the settings measured working on that card.
        if small_vram < 6:
            # A 4 GB card has no room for the MTP drafter (~600 MiB) and still decode reliably.
            rm = ("--mtp", "--suffix-draft", "--mtp-max-t")
            out, i = [], 0
            while i < len(args):
                if args[i] in rm:
                    i += 2
                    continue
                out.append(args[i])
                i += 1
            args = out
            mtp = False
        if small_vram >= 6:
            tier = (("--max-context", "4096"), ("--prefill", "auto"),
                    ("--expert-cache", "auto"), ("--spec", "2"),
                    ("--prompt-window", "8"), ("--vram-reserve-mib", "500"))
            # (no --pool-workers: the engine defaults to the performance cores - the tier's old fixed 6/4
            # caps undersized the CPU expert pool on many-core boxes; a hand-tuned value is still kept below)
            note = "small GPU detected: expert cache sized from free VRAM (auto, ~2400 slots on 8 GB); MTP kept"
        else:
            tier = (("--max-context", "2048"), ("--prefill", "auto"),
                    ("--expert-cache", "150"), ("--spec", "2"),
                    ("--prompt-window", "8"), ("--vram-reserve-mib", "500"))
            note = "small GPU detected: wrote conservative 4 GB settings automatically"
        for flag, value in tier:
            set_arg(args, flag, value)
        ok(note)
    ok(f"pack: {pack}")
    # (the engine settings this PC's own qwen setup tuned by hand stay for the new model too - its VRAM reserve, pool
    # workers, KV format and expert source.  This flow writes a config of its own and asks for none of them, so without
    # this a hand-tuned value was silently dropped the moment a model of the user's own was added)
    kept = [] if metal else keep_args(prev.get("args") or [], args, ("--kv", "--vram-reserve-mib", "--pool-workers",
                                                                     "--experts-from-gguf"))
    if kept:
        ok("kept from the config before: " + ", ".join(kept))
    sampling, effort = Q.MODEL_DEFAULTS["qwen"]
    gpus = list(prev.get("gpu") or [g.get("index", 0) for g in (S.gpus() or [])][:1] or [0])
    # (the 2 GB of RAM the expert pool must leave the OS goes under the name the engine that starts looks up:
    #  Metal reads MNTQ_GLM_RAM_HEADROOM_GB, the CUDA/ROCm engine reads MNTQ_EXPERT_HEADROOM_GB)
    headroom = N.read_as("MNTQ_GLM_RAM_HEADROOM_GB" if metal else "MNTQ_EXPERT_HEADROOM_GB")
    env0 = dict(prev.get("env") or {headroom: "1" if small_gpu else "2"})
    if small_gpu:
        env0[headroom] = "1"
        env0["MNTQ_EXPDEC"] = "0"
        env0["MNTQ_LOOKUP_MAX_T"] = "0"
    q4exe = None
    # qwen35moe runs on the q4_lite engine too: every dimension that build bakes in (2048 wide, 512 FF,
    # 256 experts, top-8, 40 layers) is the same number for Qwen3.5-MoE, and what differs (no hyper-
    # connections, no indexer, no PLE) is already selected at run time from the file's own geometry.
    # Measured on Qwopus3.6-35B-A3B-Q4_K_M against the canonical engine: identical prefill speed,
    # decode within noise - so one exe serves both qwen families (the canonical engine keeps GLM and
    # the canonical Flash-Next shape).
    if (q4lite or arch == "qwen35moe") and not metal:
        q4exe = q4lite_exe()
        if q4exe is None:
            fail("the Qwen q4_lite engine is not built (it serves Qwen4 and qwen35moe alike)",
                 "run build-q4lite-portable.bat, or use a portable package that carries build/mntq.exe")
    cfg = {"exe": str(q4exe or EXE), "args": args, "cwd": str(ROOT),
           "env": env0,
           "tokenizer": str(pack / "tokenizer"), "model_name": ("qwen4exp" if q4lite else "qwen35moe"), "gpu": gpus,
           "sampling": dict(sampling), "reasoning_effort": effort,
           "lib_dirs": ([str(q4exe.parent)] if q4exe else (prev.get("lib_dirs") or [str(EXE.parent)])), "port": port,
           "log": str(ROOT / f"{cfg_path.stem}.log"),
           "installer": {"family": "qwen", "models_dir": str(src.parent), "quant": f"pack-{name}",
                         "qwen_quant": gguf_quant_name(src), "gguf": str(src),
                         **({"geometry": "q4_lite", "trunk": str(trunk)} if q4lite else {}),
                         "draft": "mtp" if mtp else "none", "written": time.strftime("%Y-%m-%d %H:%M")}}
    if metal:
        cfg["backend"] = (a.backend if is_ggml_engine(a.backend)
                          else prev.get("backend") if is_ggml_engine(prev.get("backend"))
                          else built_backend())
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(cfg_path, N.env_out(cfg))
    ok(f"config: {cfg_path}")
    ok(f"start script: {write_run_script(cfg_path, port)}")
    say()
    say(f"  {Q.shown('qwen', cfg['installer']['qwen_quant'], name=name)} was added: start {ME} "
        "again and it is in the list.")
    return cfg_path


def normalize_model_names() -> None:
    """Give a model of the user's own the name the model itself carries: mntq-<its own name> <QUANT>.json, as
    add_model_flow writes it - not the short form an earlier list used.  A GLM config is named after its GGUF file too
    (glm_model_name: the short quant id mntq-mantiq-xs-iq1_s an earlier setup wrote becomes mntq-<the model's name>).
    A config that already carries that name is left alone, and so is one whose name another file holds; the config's
    own log and its .prev move with it, and its start script is written again under the new name (only when one was
    there)."""
    folder = ROOT / "models_cfg"
    if not folder.is_dir():
        return
    for old in sorted(folder.glob("mntq-*.json")):
        if old.name.endswith(".shared-settings.json"):
            continue
        cfg = read_json(old)
        gguf = (cfg.get("installer") or {}).get("gguf")
        if not gguf:                                   # (the published models' own configs keep the names they had)
            continue
        # a GLM config is named after its GGUF file too (glm_model_name leaves the split's -00001-of-0000N off)
        name = glm_model_name(gguf) if config_family(cfg) == "glm" else model_file_stem(gguf)
        new = old.with_name(f"mntq-{name}.json")
        if new.name == old.name:
            continue
        if new.exists():
            warn(f"{old.name} would be {new.name}, but that name is taken: left as it is")
            continue
        cfg["log"] = str(ROOT / f"{new.stem}.log")     # (the logs sit beside mntq.py, as the setup's do)
        atomic_write_json(new, N.env_out(cfg))
        for a, b in ((old.with_name(old.name + ".prev"), new.with_name(new.name + ".prev")),
                     (old.with_name(old.stem + ".shared-settings.json"),
                      new.with_name(new.stem + ".shared-settings.json")),
                     (ROOT / f"{old.stem}.log", ROOT / f"{new.stem}.log")):
            if a.exists() and not b.exists():
                a.replace(b)
        old.unlink()
        script = ROOT / f"run-{old.stem}{'.bat' if WIN else '.sh'}"
        if script.exists():
            script.unlink()
            write_run_script(new, int(cfg.get("port") or 7711))
        ok(f"{old.name} -> {new.name}")


def set_up_and_serve(a, prev: dict) -> tuple | None:
    """On the setup's screen: the setup, then Mantiq running on the same screen - its server's output there, Ctrl+C
    stops it.  (The config, the server's exit code or None when it was not started), or None when the model was not
    downloaded."""
    cfg_path = set_up(a, prev)
    if cfg_path is None or a.no_start:
        return cfg_path and (cfg_path, None)
    return cfg_path, serve_on_screen(cfg_path, a)


def model_option(a) -> str | None:
    """--model as typed -> what the setup reads (in place): a.model a GLM download (a MODELS key), DS4 or MM3, and a
    DeepSeek / MiniMax quant's files as --ds4-quant / --mm3-quant.  It takes a setup id (glm-mntq-s, deepseek-mntq-xs,
    minimax-mntq-xs ...), a quant's full name (MiniMax-M3.1-Flash-Mantiq-XS) or any name it took before (Mantiq-S24,
    EXL3-3.05bpw, DeepSeek-V4.1-Flash-1017 ...; --mm3-quant gguf-xs as mntq-xs).  The error for a name it does not
    know, or for a quant --ds4-quant / --mm3-quant names otherwise; else None."""
    if getattr(a, "mm3_quant", None):
        a.mm3_quant = Q.MM3_QUANT_ALIASES.get(a.mm3_quant, a.mm3_quant)
    if not a.model:
        return None
    hit = Q.resolve(a.model, list(MODELS))
    if hit is None:
        return (f"--model {a.model}: not a model Mantiq knows - one of " + ", ".join(i for _, _, _, i in Q.QUANTS) +
                f", {DS4}, {MM3}, cyber-frost = {QWEN_SHOWN}, {Q.QWEN_DISTILL} = {QWEN_DISTILL_SHOWN}, "
                f"{Q.QWEN_SMALL} = {QWEN_SMALL_SHOWN}, or a GLM-5.3-Flash download: " + ", ".join(MODELS))
    family, key = hit
    if family == "glm":
        a.model = key
        return None
    if family == "qwen":                                 # (the family's three published models: one GGUF each, no quant)
        a.model = qwen_moe_key(key) or QWEN
        return None
    a.model, flag = (DS4, "ds4_quant") if family == "deepseek" else (MM3, "mm3_quant")
    if key is not None:
        given = getattr(a, flag, None)
        if given and given != key:
            return (f"--model {Q.setup_id(family, key)} is {Q.shown(family, key)}, but --{flag.replace('_', '-')} "
                    f"says {given}: give one of them")
        setattr(a, flag, key)
    return None


def _console_window() -> bool:
    """Windows: whether this process already has a visible console window - a terminal someone can read.  False for
    a start with none (a shortcut, pythonw) and for a hidden one (a launcher's window that is not shown)."""
    if not WIN:
        return False
    try:
        import ctypes
        hwnd = ctypes.windll.kernel32.GetConsoleWindow()
        return bool(hwnd) and bool(ctypes.windll.user32.IsWindowVisible(hwnd))
    except (AttributeError, OSError):
        return False


def open_start_terminal(a) -> int | None:
    """A start with no terminal - a shortcut, a launcher that hid the console, a pipe on stdin - opens Mantiq's own
    window: the engine's loading and the server's lines stay visible there (the browser follows it, fresh, when the
    model is ready).  None: this start already has a terminal (START-MNTQ.bat, a shell) and runs in it.  It is the
    same start again, in the new window (`MNTQ_TERMINAL` keeps that one from opening another); this process only
    says so and leaves.  A service manager, --yes and the tools that open no dashboard are never given a window."""
    if not WIN or os.environ.get("MNTQ_TERMINAL"):
        return None
    if getattr(a, "yes", False) or os.environ.get("INVOCATION_ID") or os.environ.get("NOTIFY_SOCKET"):
        return None
    if _console_window():                              # (a terminal is already showing this start: keep it)
        return None
    if not opens_dashboard(a):
        return None
    try:
        # `cmd /c start` gives the window the console's own handles.  A child made with CREATE_NEW_CONSOLE instead
        # keeps the pipes this start was given (a launcher's redirect), so its log would go there, out of sight.
        subprocess.Popen(["cmd.exe", "/c", "start", "", sys.executable, str(HERE / "mntq.py"), *sys.argv[1:]],
                         cwd=str(HERE), env=dict(os.environ, MNTQ_TERMINAL="1"))
    except OSError as e:
        warn(f"Mantiq could not open its own terminal ({e}): it runs in this one")
        return None
    say("  Mantiq opens in its own terminal window, and the dashboard opens in a new browser window when the model is ready.")
    return 0


def main() -> int:
    N.alias_env(os.environ)   # (MNTQ_* settings under the names the code and the engines read, for all it starts)
    stop_signals()            # (SIGTERM / SIGHUP stop it as Ctrl+C does: the server it runs with it)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["cuda", "hip", "metal", "cpu", "vulkan"],
                    help="engine backend (HIP: experimental gfx1100/gfx1201/gfx1151 on Linux and Windows; Metal: "
                         "experimental, Apple Silicon Macs, text only; CPU: ggml's CPU backend alone, no GPU needed, "
                         "text only, GLM-5.3-Flash's GGUF quants; Vulkan: ggml's Vulkan backend on the GPU of a PC "
                         "with no CUDA and no HIP, text only; the default on a Mac)")
    ap.add_argument("--setup", action="store_true", help="set up again instead of starting the installed model")
    ap.add_argument("--check", action="store_true", help="only check this PC and exit")
    ap.add_argument("--no-start", action="store_true", help="set up, but do not start the dashboard")
    ap.add_argument("--yes", action="store_true",
                    help="take the recommended answers (the model download still needs --download-model)")
    ap.add_argument("--screen", action="store_true",
                    help="run on the setup's own screen (Textual): its steps and progress bar, then Mantiq's dashboard")
    ap.add_argument("--import-model", metavar="FOLDER",
                    help="use model files downloaded some other way (a download manager, a copy from another PC, a "
                         "Hugging Face cache): finds Mantiq's published files in FOLDER by size and sha256 (any names, "
                         "any subfolders) and moves them into the models folder, or copies them with --copy when "
                         "they are on another drive")
    ap.add_argument("--copy", action="store_true",
                    help="with --import-model: copy files that cannot be moved (another drive); the originals stay")
    ap.add_argument("--add-local-model", metavar="GGUF",
                    help="add a model of your own without asking (the Models page's 'Add Local Model' button): a "
                         "Qwen3.5/3.6-MoE GGUF file's full path - builds its pack and writes its config and start "
                         "script, as the model list's last line does, then leaves")
    ap.add_argument("--add-dense-model", metavar="GGUF",
                    help="add a dense GGUF as a separate llama.cpp engine lane (with MTP speculation when a "
                         "companion draft exists); leaves every MoE config, pack and profile untouched")
    ap.add_argument("--download-model", action="store_true",
                    help="download the model without asking (the commands and the size are still printed)")
    ap.add_argument("--model", metavar="MODEL",
                    help="which model and files (default: asked): a Mantiq quant - "
                         + ", ".join(i for _, _, _, i in Q.QUANTS) +
                         f" - or {DS4} / {MM3} (their files asked, or --ds4-quant / --mm3-quant), {Q.QWEN_DISTILL} = "
                         f"{QWEN_DISTILL_SHOWN} (the default), {Q.QWEN_SMALL} = {QWEN_SMALL_SHOWN} or cyber-frost = "
                         f"{QWEN_SHOWN}, or a GLM-5.3-Flash "
                         "download by its name (" + ", ".join(MODELS) + "; every name used before still works)")
    ap.add_argument("--model-dir", help=f"use the files you already have of {DS4}, MiniMax or the Qwen models: their "
                                        "folder (a GGUF's shards, or the EXL3 quant's files and the Engram shards 47 / "
                                        "48 of DeepSeek's repo), or an EXL3 folder of GLM-5.3-Flash or "
                                        "MiniMax-M3.1-Flash at any bit rate (whole by its own index; its own sampling "
                                        "and chat template are used); it must be writable - the pack is written inside "
                                        "it")
    ap.add_argument("--ds4-quant", choices=list(DS4_QUANTS) + [DS4_ABL_ALIAS],
                    help=f"{DS4}'s files: mntq-s = Mantiq's quant (the experts in 2-3 bits; the default once "
                         "published; mntq-m: 3.4 bits, once published; mntq-xs: ~1.6 bits, with its own "
                         "2-bit drafter: the whole model in a 128 GB PC's memory), gguf-q8 = unsloth's UD-Q8_K_XL GGUF, gguf-q4 = its UD-Q4_K_XL "
                         "(dense weights Q8_0: less VRAM; chosen by hand only, not in the setup's list), gguf-iq1_s / gguf-iq1_m / "
                         "gguf-iq2_xxs / gguf-q2_k_xl / gguf-iq3_xxs / gguf-iq3_s / gguf-q3_k_xl = its smaller UD quants (experts "
                         "1.6-3.5 bits; chosen by hand too), exl3 = LibertAIDAI's EXL3 quant at 2.9 bits, exl3-3.5 = its "
                         "3.5-bit quant (closer to the original; ~280 GB of VRAM + RAM; both V100 or newer, AMD experimental); "
                         "abliterated-128g / abliterated-256g = orcarouter's abliterated model (its refusals removed) "
                         "as its Mix-128G / Mix-256G GGUF (~114 / ~236 GB of VRAM + RAM, with Mantiq's Q6_K n-gram "
                         "tables; a gated repo: HF_TOKEN or `hf auth login`), abliterated = the one that fits this "
                         "PC; a Mantiq "
                         "quant also as --model deepseek-mntq-s / -mntq-m / -mntq-xs")
    ap.add_argument("--mm3-quant", choices=list(MM3_QUANTS) + list(Q.MM3_QUANT_ALIASES),
                    help=f"{MM3}'s files: exl3 = Mia-AiLab's EXL3 quant at 3.5 bits (NVIDIA; pictures, DSpark), "
                         "mntq-xs (or gguf-xs) = Mantiq's MiniMax-M3.1-Flash-Mantiq-XS (experts ~1.6 bits, ~93 GB: a 128 GB "
                         "PC), mntq-s (gguf-s) = MiniMax-M3.1-Flash-Mantiq-S (~2.1 bits, ~122 GB) - the GGUFs on NVIDIA "
                         "from V100 on and on AMD; with --model-dir: the files you have (the same as --model "
                         "minimax-mntq-xs / minimax-mntq-s)")
    ap.add_argument("--draft", choices=list(DRAFTS),
                    help="how the model drafts: mtp = its MTP block (the default), dflash2 = a DFlash2 drafter "
                         f"(downloads {DFLASH['bytes'] / 1e9:.1f} GB; NVIDIA RTX 30 / A100 and newer, Apple Silicon, "
                         "and one AMD Ryzen AI Max APU)")
    ap.add_argument("--no-vision", action="store_true", help="text only: no image encoder (saves its build and "
                                                             "its 1.1 GB of files)")
    ap.add_argument("--build-vision", action="store_true",
                    help="build the image encoder (build-vision/bin/mntq-vision) alone and exit: the Models page's "
                         "Images picker runs this, with --yes --no-start, when the encoder is not built yet")
    ap.add_argument("--gguf-dir", help="use GLM-5.3-Flash GGUF files you already have: the folder with all of them, "
                                       "or the .gguf file (the first one of a split model) when the folder holds "
                                       "several models; it must be writable - the pack is written inside it "
                                       "(without this option the setup lists the ones it finds in ~/models*)")
    ap.add_argument("--models-dir", help="where downloaded models go, each in a folder named after it, e.g. "
                                         "<DIR>/Mantiq-L/ (default: Mantiq-data/models next to this folder); use "
                                         "a fast NVMe SSD with ~100 GB free")
    ap.add_argument("--gpu", type=int, help="run on this one GPU (CUDA: nvidia-smi; HIP: KFD topology order, on Windows hipInfo's)")
    ap.add_argument("--gpus", help=f"split the model's layers across these GPUs (up to {MAX_GPUS}), e.g. 0,1 or "
                                   "0,1,2,3")
    ap.add_argument("--context", type=int, help=f"context length in tokens (default {DEFAULT_CONTEXT})")
    ap.add_argument("--parallel", type=int, choices=range(1, 9), metavar="N",
                    help="GLM-5.3-Flash, DeepSeek-V4.1-Flash and MiniMax-M3.1-Flash: answer up to N requests at once "
                         "(1-8, default 1), kept in the config: they are decoded together, more tokens per second in "
                         "all; each extra conversation keeps its own context in VRAM, which the expert cache gives "
                         "up (MiniMax: no KV streaming and no DSpark while N is above 1)")
    ap.add_argument("--vram-reserve-mib", type=int, metavar="N",
                    help="VRAM in MiB the expert pool leaves free on each GPU for the driver, the desktop and other "
                         "programs (default 700), kept in the config")
    ap.add_argument("--mmap-experts", choices=["auto", "on", "off"],
                    help="DeepSeek: the experts VRAM does not hold - read in place from the files (auto, the default), "
                         "or off: copied into RAM (with DS4_REQUIRE_ALL_RAM=1 all of them); kept in the config")
    ap.add_argument("--port", type=int, help="the dashboard's and the API's port (default 7711)")
    ap.add_argument("--host", help="where the server listens: 127.0.0.1 = this machine only (default), 0.0.0.0 = also "
                                   "other devices on your network (set --api-key too)")
    ap.add_argument("--api-key", help="require this key from API clients and the dashboard")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                    help="an engine setting kept in the config, e.g. MNTQ_GLM_RAM_HEADROOM_GB=4")
    ap.add_argument("--nvcc", help="the CUDA toolkit's nvcc to build with (default: the newest that fits your GPUs)")
    ap.add_argument("--host-compiler", help="the C++ compiler nvcc uses, e.g. g++-12 (when the default g++ is newer "
                                            "than your CUDA accepts)")
    ap.add_argument("--llama-dir", help="a llama.cpp checkout at the pinned commit, instead of downloading its source")
    ap.add_argument("--rebuild", action="store_true", help="compile the engine again")
    ap.add_argument("--repack", action="store_true", help="build the pack again")
    ap.add_argument("--refresh-profiles", action="store_true",
                    help="rebuild every qwen35moe model's VRAM expert profile from a fresh capture of its own routing "
                         "(one short engine run per model; no prompt data needed) and exit")
    ap.add_argument("--report", action="store_true", help="write mntq-report.txt - this PC, the setup and the engine's "
                                                          "speed lines - to attach when you report a problem or a "
                                                          "speed (nothing is sent anywhere)")
    ap.add_argument("--bench", action="store_true", help="a standard speed test of the installed model (a few "
                                                         "minutes, with Mantiq stopped): decode on three questions and "
                                                         "prefill at 2k / 8k tokens; writes mntq-bench.txt")
    ap.add_argument("--calibrate", action="store_true",
                    help="tune the engine's CPU lane for this PC (the PCIe share and the CPU threads, ~10-15 minutes; "
                         f"{DS4}: the tensor parallel groups and the CPU threads, an engine start each, ~25-40 "
                         "minutes on 9 GPUs), then start the model (with --no-start: only tune)")
    ap.add_argument("--speed-calibration", action="store_true",
                    help="measure on this PC whether the drafter (DFlash2, or DeepSeek's DSpark) decodes faster than "
                         "without it (sustained speed, ~5-30 minutes, the model loaded twice) and keep the faster; "
                         "then start the model "
                         "(with --no-start: only measure)")
    ap.add_argument("--drafting", choices=("measure", "on", "off"),
                    help="the drafter (DFlash2 with --draft dflash2, DeepSeek's DSpark): measure = the speed "
                         "calibration keeps it only if it is faster on this PC (the default with --yes; asked "
                         "otherwise), on = draft with it, off = without it - both skip the measuring")
    ap.add_argument("--no-speed-calibration", action="store_true",
                    help="the same as --drafting on: draft with the drafter without measuring it")
    ap.add_argument("--config", type=Path, help="the installed JSON config to start (its run-mntq-<model>.sh does), or "
                                              "for --bench or --report (default: most recently used)")
    ap.add_argument("--connect", choices=list(SUPPORTED_HARNESSES), metavar="HARNESS",
                    help="write Mantiq's provider into OpenCode's, Pi's or Hermes' own config (merged, with a "
                         "timestamped backup); --url sets the server address, --dry-run only prints it")
    ap.add_argument("--connect-check", choices=list(SUPPORTED_HARNESSES), metavar="HARNESS",
                    help="check the saved harness config and probe the running server with one tool call "
                         "(--connect <harness> --check does the same)")
    ap.add_argument("--url", help="the server address for --connect/--connect-check (default: from the newest "
                                  "mntq-*.json config, else http://127.0.0.1:7711)")
    ap.add_argument("--dry-run", action="store_true",
                    help="with --connect: print the merged config without writing anything")
    a = ap.parse_args()
    why = model_option(a)
    if why:
        ap.error(why)
    if a.vram_reserve_mib is not None and a.vram_reserve_mib < 0:
        ap.error("--vram-reserve-mib takes a number of MiB, 0 or more, e.g. --vram-reserve-mib 2048")
    if a.config is not None:
        if not a.config.is_file():
            ap.error(f"config not found: {a.config}")
        if a.backend and read_json(a.config).get("backend", "cuda") != a.backend:
            ap.error(f"{a.config}: config backend does not match --backend {a.backend}")
    if not WIN and sys.prefix == sys.base_prefix and not os.environ.get("MNTQ_SH"):
        # started as `python3 mntq.py`: a system Python takes no pip installs (PEP 668, "externally-managed-
        # environment") - mntq.sh makes the private .venv and runs this file with its Python
        say("Starting through ./mntq.sh, which runs Mantiq with its own Python environment (.venv) ...")
        sys.stdout.flush()
        os.execve("/bin/sh", ["/bin/sh", str(HERE / "mntq.sh"), *sys.argv[1:]], dict(os.environ, MNTQ_SH="1"))
    if a.connect or a.connect_check:
        return run_connect(a.connect_check or a.connect, check=bool(a.connect_check or a.check),
                           url=a.url, dry_run=a.dry_run,
                           config_dicts=[read_json(p) for p in configs()])
    rc = open_start_terminal(a)                        # a desktop start with no terminal: Mantiq's own window
    if rc is not None:
        return rc
    version = mntq_version()
    if a.refresh_profiles:
        return 0 if refresh_qwen_profiles() else 1
    if a.build_vision:                                 # (the Models page's Images picker, when the encoder is missing)
        return 0 if build_vision_only(a) else 1
    if a.report:
        return report(version, a.backend, a.config)
    if a.import_model:
        return import_model(a, a.import_model)
    if a.add_local_model:                            # (the Models page's "Add Local Model": add, then leave)
        return 0 if add_model_flow(a) else 1
    if a.add_dense_model:
        return add_dense_model(Path(a.add_dense_model))
    if a.bench:
        have = [a.config] if a.config is not None else configs()
        if a.backend:
            have = [p for p in have if read_json(p).get("backend", "cuda") == a.backend]
        if not have:
            fail("Mantiq is not set up here yet", f"run {ME} first")
        return bench(have[0], version)

    if a.config is None:
        normalize_model_names()          # (a model of the user's own: named by the model itself, before the list is read)
    have = configs() if a.config is None else [a.config.resolve()]   # (--config: that one, no question)
    # A model the Models page deleted the files of keeps its config and its run script: left out here, so the start
    # offers the models that are really there, and its own run script opens the dashboard on the Models page instead of
    # stopping with "the pack is missing" (the portable packages hit this the moment a model was deleted)
    for p in list(have):
        # A dense-engine lane has no MoE pack; it is validated by start_llama() against its own exe/model paths.
        if read_json(p).get("engine") == "llama":
            continue
        why = model_files_missing(p)
        if why:
            have.remove(p)
            warn(f"{p.name}: {why}, so it is left out - {ME} --setup brings its files back, or delete that config")
    if a.backend:
        have = [p for p in have if read_json(p).get("backend", "cuda") == a.backend]
    elif have:
        a.backend = read_json(have[0]).get("backend") if read_json(have[0]).get("backend") in ("hip", "metal", "cpu", "vulkan") else "cuda"
    else:
        # nothing set up yet (START-MNTQ.bat / ./mntq.sh without --backend): the engine this tree already carries
        # (the portable downloads ship one), else Metal on a Mac with Apple Silicon, HIP on a PC with a supported AMD
        # GPU and no NVIDIA one (e.g. Strix Halo), else CUDA.  The carried engine comes first: guessing CUDA on a PC
        # with a card had the portable CPU install's dashboard ("Add Local Model") build a second engine from source
        a.backend = ("metal" if apple_silicon() else
                     "hip" if not S.gpus() and any(g["arch"] in HIP_ARCHS for g in S.amd_gpus()) else "cuda")
        carried = built_backend()
        if carried and not engine_built(a.backend):
            a.backend = carried
    setting_up = a.setup or a.check or a.gguf_dir or a.model or a.model_dir or a.rebuild or a.repack or \
        a.download_model
    if not have and not setting_up and not a.calibrate and not a.no_start:
        # nothing is set up yet and nothing was asked for: the dashboard opens on the Models page in the browser - no
        # model is asked for, nothing is downloaded, and no name is shown (a model of the user's own is added there)
        return serve_no_model(a)
    if have and not setting_up and (a.calibrate or a.speed_calibration or not a.no_start):
        if a.config is not None:
            pick = have[0]               # (--config: that one, no question - a run script and a switch land here)
        elif not (a.calibrate or a.speed_calibration):
            # a start of its own (START-MNTQ.bat / ./mntq.sh, nothing asked for): no model is asked for in this
            # terminal - the dashboard opens in the browser on the Models page, where the model is started (its
            # "Switch to this"), which starts Mantiq again with it, also with no question
            return serve_no_model(a, len(have))
        else:
            say()
            shown = configs_by_name(have)  # (by name: the list reads as a list, not by when each model was last run)
            for i, c in enumerate(shown, 1):
                say(f"  {i}) {c.name}")
            add = len(shown) + 1
            # the last line: a model of the user's own - add_model_flow builds its pack and config, then leaves, so
            # the next start offers it with the others.  (--calibrate and --speed-calibration are the only starts that
            # still ask: the model they measure must be named here, the dashboard cannot tune one)
            say(f"  {add}) Add Your Model (example: GLM-5.3..gguf or Qwen3.6..gguf)")
            choice = int(ask("Which one?", [str(i) for i in range(1, add + 1)], "1", a.yes))
            if choice == add:
                add_model_flow(a)
                return 0
            pick = shown[choice - 1]
        check_parallel(a, config_family(read_json(pick)))
        if a.mmap_experts:   # (#422: given on a start too - written into a DeepSeek config, which keeps it)
            cfg = read_json(pick)
            if config_family(cfg) != "deepseek":
                warn("--mmap-experts is a DeepSeek setting: this GLM-5.3-Flash config does not use it")
            else:
                set_arg(cfg.setdefault("args", []), "--mmap-experts", a.mmap_experts)
                atomic_write_json(pick, cfg)
                ok(f"{pick.name}: --mmap-experts {a.mmap_experts}")
        if (a.calibrate or a.speed_calibration) and read_json(pick).get("backend") in ("metal", "cpu"):
            ok(f"the {'CPU' if read_json(pick).get('backend') == 'cpu' else 'Metal'} engine has no CPU lane to tune "
               "and no drafter to measure: nothing to tune")
            a.calibrate = a.speed_calibration = False
            if a.no_start:
                return 0
        # (DeepSeek too: --speed-calibration measures its DSpark drafter against none - speed_calibration_ds4 - and keeps
        #  the faster; it used to stop here with "nothing to tune", so a config the setup wrote with --dspark none until
        #  that measurement could never get it - #393.  --calibrate tunes its --tp and CPU threads)
        if a.calibrate:
            refresh_engine(read_json(pick))            # (the engine the tuning measures is the current one)
            if not calibrate_config(pick):
                say()
                warn("this PC is NOT tuned (the reason is above): the model " +
                     ("keeps" if a.no_start else "starts with") + " the engine's own settings")
            if a.no_start:
                return 0
        if a.speed_calibration:
            refresh_engine(read_json(pick))            # (the engine it measures is the current one)
            speed_calibration(pick, "asked for")
            if a.no_start:
                return 0
        return start(pick, a)
    if not have and a.calibrate:
        say("Nothing is set up yet: the setup runs first, then the tuning.")
    prev = read_json(have[0]) if have else {}
    if a.check:
        ds4 = a.model == DS4 or bool(a.model_dir) and exl3_folder_family(a.model_dir) is None
        quant = choose_ds4_quant(a, prev) if ds4 else None
        pc = check_pc(a, "deepseek" if ds4 else "glm", gguf=ds4 and quant != "exl3")
        say()
        if a.backend == "metal":
            say(f"This Mac can run Mantiq on Metal (experimental). Run {ME} without --check to set it up.")
        elif a.backend == "cpu":
            say(f"This PC can run Mantiq on its CPU alone (mntq-cpu: ggml's CPU backend, text only). "
                f"Run {ME} --backend cpu without --check to set it up.")
        elif a.backend == "vulkan":
            say(f"This PC can run Mantiq on its GPU through Vulkan (mntq-vulkan: ggml's Vulkan backend, text only). "
                f"Run {ME} --backend vulkan without --check to set it up.")
        elif a.backend == "hip":
            pick = (f"--gpus {','.join(str(g['index']) for g in pc['gpus'])}" if len(pc["gpus"]) > 1
                    else f"--gpu {pc['gpus'][0]['index']}")
            say(f"HIP prerequisites found. Run {ME} --backend hip {pick} to try the experimental port.")
        else:
            say(f"This PC can run Mantiq. Run {ME} without --check to set it up.")
        return 0
    rc = None                                          # the server's exit code, when it ran on the setup's screen
    if setup_screen(a):
        import setup_tui
        cfg_path, rc = setup_tui.run(lambda: set_up_and_serve(a, prev), version, ROOT / "mntq-setup.log",
                                     ME) or (None, None)
    else:
        cfg_path = set_up(a, prev)
    if cfg_path is None:                               # the model was not downloaded (what to do next is above)
        return 0
    if rc is not None:
        return after_server(rc, a)
    if a.no_start:
        say()
        say(f"All set. Start it with {ME} (or " + (f"run-{cfg_path.stem}.bat" if WIN else f"./run-{cfg_path.stem}.sh")
            + ").")
        return 0
    return start(cfg_path, a)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        say("\nstopped.")
        sys.exit(1)

"""Downloads and packs for Mantiq: the parallel curl downloader (fetch_files), offer_download,
sha256 verification records, the model/drafter/vision download steps for every family, the pack
steps and the --import-model logic.

Extracted verbatim from the monolithic mntq.py; depends on constants, utils, builder and hardware.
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
    '_sync_build_globals', '_total_vram_and_ram_gb', 'add_profile', 'annotations',
    'apple_silicon', 'apu_kind', 'arch_setting', 'argparse',
    'ask', 'ask_text', 'atomic_write_json', 'base_template',
    'build_step', 'built_backend', 'cached_generator', 'check_cpu_pc',
    'check_hip_pc', 'check_metal_pc', 'check_parallel', 'check_pc',
    'check_sha256', 'check_vulkan_pc', 'choose', 'choose_context',
    'choose_ds4_quant', 'choose_gpus', 'choose_mm3_quant', 'cmake_steps',
    'cmdline', 'compile_engine', 'compile_engine_cpu', 'compile_engine_hip',
    'compile_engine_metal', 'compile_engine_vulkan', 'compile_vision', 'config_family',
    'configs', 'configs_by_name', 'context_label', 'copy_hip_dlls',
    'ctypes', 'cuda_lib_dirs', 'curl_drops_auth', 'dataclass',
    'disk_of', 'download_dir', 'drafter_step', 'ds4_abl_engram_gb',
    'ds4_abl_engram_step', 'ds4_abl_engram_there', 'ds4_abl_recommended', 'ds4_dir',
    'ds4_drafter_model', 'ds4_drafter_step', 'ds4_earlier', 'ds4_gguf_model',
    'ds4_kv_gb', 'ds4_link_engram', 'ds4_memory_gb', 'ds4_mntq_drafter_model',
    'ds4_mntq_published', 'ds4_model', 'ds4_model_step', 'ds4_own_table',
    'ds4_pack_has_vision', 'ds4_pack_step', 'ds4_quant_drafter', 'ds4_recommended_context',
    'ds4_seed_profile', 'ds4_shards', 'ds4_share_step', 'ds4_shared_tables',
    'ds4_table_dupes', 'ds4_table_homes', 'ds4_tier_files', 'ds4_trim_files',
    'ds4_unused', 'ds4_upgrade_drop', 'ds4_upgrade_from', 'ds4_upgrade_note',
    'ds4_upgrade_wanted', 'ds4_vision_blocker', 'ds4_vision_dir', 'ds4_vision_model',
    'ds4_vision_step', 'end_pid', 'engine_built', 'engine_name',
    'exe_for_target', 'existing', 'exl3_folder_family', 'exl3_folder_files',
    'exl3_pack_step', 'extract_flag_int', 'extract_flag_str', 'fail',
    'fetch', 'fetch_files', 'file_incomplete', 'file_url',
    'find_nvcc', 'fix_config_names', 'flag_value', 'folder_sampling',
    'free_port', 'get_build_paths', 'ggml_engine_label', 'ggml_expert_profile',
    'gguf_has_mtp', 'gguf_has_tensor', 'gguf_head', 'gguf_metadata',
    'gguf_quant_name', 'gguf_sampling', 'gguf_shards', 'gguf_tensor',
    'glm_expert_profile', 'glm_files', 'glm_model_name', 'glm_pack_home',
    'glm_sampling', 'glm_shard_dir', 'gpu_env', 'gpu_env_changes',
    'gpu_label', 'hf_name', 'hf_token', 'hf_url',
    'hip_clang', 'hip_gpu_report', 'hip_info', 'hip_reserve_mib',
    'hip_toolchain', 'hip_unified_memory', 'import_catalog', 'import_model',
    'importlib', 'incomplete', 'install_rocm', 'is_exl3',
    'is_ggml_engine', 'json', 'keep_args', 'keep_profile',
    'linked_downloads', 'llama_server_exe', 'local_first', 'local_shards',
    'math', 'mem_gb', 'metal_gpus', 'migrate_glm_pack',
    'migrate_glm_profile', 'missing_packages', 'mm3_companions_step', 'mm3_context_limit',
    'mm3_context_notes', 'mm3_dir', 'mm3_gguf_entry', 'mm3_gguf_model_step',
    'mm3_gguf_published', 'mm3_gpus', 'mm3_kv_format', 'mm3_kv_gb',
    'mm3_kv_vram_gb', 'mm3_memory_gb', 'mm3_min_cc', 'mm3_model_step',
    'mm3_models', 'mm3_own_dir', 'mm3_own_step', 'mm3_pack_has_vision',
    'mm3_pack_step', 'mm3_recommended_context', 'mntq_version', 'model_file_stem',
    'model_files_missing', 'model_step', 'mtp_override', 'mtp_shard', 'mtp_sidecar',
    'mtp_source', 'write_mtp_marker', 'nvcc_candidates', 'nvcc_range', 'offer_download',
    'ok', 'old_names', 'oomd_active', 'opens_browser',
    'opens_dashboard', 'os', 'own_sampling', 'own_template',
    'p2p_pairs', 'pack_expert_count', 'pack_index_files', 'pack_source',
    'pack_stale', 'pack_step', 'parallel_of', 'parse_env',
    'path_unquoted', 'pick_cmake', 'pick_nvcc', 'platform',
    'port_holders', 'port_is_free', 'present_menu', 'profile_dims',
    'profile_experts', 'put_template', 'q4lite_exe', 'quant_of',
    'qwen4_ple_gguf', 'qwen4_trunk_complete', 'qwen_dir', 'qwen_entry',
    'qwen_expert_profile', 'qwen_kv_gb', 'qwen_model_step', 'qwen_moe_dir',
    'qwen_moe_entry', 'qwen_moe_key', 'qwen_moe_model', 'qwen_moe_model_step',
    'qwen_moe_pack_mtp', 'qwen_moe_pack_step', 'qwen_pack_step', 'qwen_recommended_context',
    'qwen_vision_model', 'qwen_vision_step', 're', 'read_json',
    'recommended_context', 'refresh_engine', 'refresh_qwen_profiles', 'rename_programs',
    'rocm_devel_links', 'rocm_devices_missing', 'rocm_pip', 'rocm_report',
    'rocm_sdk', 'rocm_sdk_site', 'rotational', 'run',
    'safetensors_short', 'say', 'select_build_backend', 'set_arg',
    'sha256_checked', 'sha256_ok', 'shard_names', 'shard_set',
    'share_file', 'shell_join', 'shlex', 'shutil',
    'signal', 'socket', 'stamp_pack', 'step',
    'struct', 'subprocess', 'sys', 'tempfile',
    'time', 'tool_version', 'toolchain_for', 'toolkit_hint',
    'toolkit_root_defs', 'tools_step', 'tp_keepable', 'venv_tool',
    'vision_encoder_ready', 'vision_step', 'vs_2026', 'vs_env',
    'vulkan_glslc', 'vulkan_loader', 'vulkan_sdk', 'warn',
    'windows_rocm', 'write_expert_profile', 'zfs_arc_gb',
]

def sha256_checked(path: Path, want) -> bool:
    """sha256_ok, read once: a file that matched is remembered (VERIFIED) with its size and modification time, and not
    read again until either changes."""
    book = read_json(path.parent / VERIFIED)
    st = path.stat()
    seen = book.get(path.name) or {}
    if seen.get("size") == st.st_size and seen.get("mtime_ns") == st.st_mtime_ns:
        return True
    say(f"  checking {path.name}'s sha256 ...")
    if not sha256_ok(path, want):
        return False
    book[path.name] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    try:
        atomic_write_json((path.parent / VERIFIED), book)
    except OSError:
        pass
    return True


def import_catalog(models: Path) -> list:
    """Every published model file Mantiq's setup would put under the models folder, for --import-model: {"label": the
    model's folder, "rel": the file's place, "size": its published size (None for a GGUF the table lists by sha256
    only), "sha": the accepted sha256 values}, with the layout the setup downloads into."""
    import contextlib
    import io
    cat = []

    def add(label: str, base: str, names: dict, sizes: dict | None = None):
        for name, sha in names.items():
            cat.append({"label": label, "rel": f"{base}/{name}", "size": (sizes or {}).get(name),
                        "sha": [x.lower() for x in ([sha] if isinstance(sha, str) else sha)]})

    def entry(label: str, base: str, m: dict):
        if m.get("files"):
            add(label, base, m["sha256"], m["files"])
        else:                                          # (a GLM GGUF: shards, the sha256 per name)
            add(label, base, {n: m["sha256"][n] for n in shard_names(m) if n in m["sha256"]})

    for quant, m in MODELS.items():
        entry(quant, quant, m)
        v = m.get("vision")
        if v:
            add(quant, f"{quant}/{v['folder']}", v["sha256"])
    cat.append({"label": "GLM-5.3-Flash-DFlash2", "rel": f"GLM-5.3-Flash-DFlash2/{DFLASH['file']}",
                "size": DFLASH["bytes"], "sha": [DFLASH["sha256"].lower()]})
    quiet = contextlib.redirect_stdout(io.StringIO())

    def tolerant(make, *args):                         # (a manifest that is not published yet: fail() exits)
        try:
            with quiet:
                return make(*args)
        except (SystemExit, OSError, KeyError, ValueError):
            return None
    nsa = argparse.Namespace(model_dir=None)
    for quant in DS4_QUANTS:
        m = tolerant(ds4_gguf_model, quant)
        if m and m.get("files"):
            d = ds4_dir(nsa, models, {}, quant)
            entry(d.relative_to(models).as_posix(), d.relative_to(models).as_posix(), m)
    for spec in DS4_EXL3.values():
        files = (read_json(spec["manifest"]).get("files") or {})
        base = spec["dir"]
        if files:
            add(base, base, {k: v[1] for k, v in files.items()}, {k: v[0] for k, v in files.items()})
    vision = tolerant(ds4_vision_model)
    if vision:
        entry(f"{DS4}-GGUF/vision", f"{DS4}-GGUF/vision", vision)
    mm = tolerant(mm3_models)
    if mm:
        entry(MM3_DIR, MM3_DIR, mm[0])
        entry(f"{MM3_DIR}/dspark", f"{MM3_DIR}/{mm[1]['folder']}", mm[1])
    for quant, shown in MM3_QUANTS.items():
        m = tolerant(mm3_gguf_entry, quant) if quant != "exl3" else None
        if m and m.get("files") and all(m["sha256"].values()):
            entry(shown, shown, m)
    q = tolerant(qwen_entry)
    if q:
        entry(QWEN, QWEN, q)
    return cat


def import_model(a, folder: str) -> int:
    """--import-model <folder>: find the published model files in a folder by their size and sha256 (whatever the
    downloader named them, in whatever subfolders, also a Hugging Face cache's blobs/snapshots), and move them (same
    drive) or copy them (another drive: --copy) into the models folder's layout; then print what was found, what
    is missing and what did not match.  Nothing that did not match is touched; nothing is deleted."""
    src = Path(folder).expanduser().resolve()
    if not src.is_dir():
        fail(f"{folder} is not a folder", f"{ME} --import-model <the folder with the downloaded files>")
    have = configs()
    inst = (read_json(have[0]).get("installer") or {}) if have else {}
    models = (Path(a.models_dir).expanduser().resolve() if a.models_dir else
              Path(inst["models_dir"]) if inst.get("models_dir") else
              Path(inst["data_dir"]) / "models" if inst.get("data_dir") else ROOT.parent / "Mantiq-data" / "models")
    cat = import_catalog(models)
    say(f"  Looking in {src} for Mantiq's model files (by size and sha256, not by name); they go to {models}")
    got = MI.find(src, cat, progress=say)
    placed, shared = MI.choose(got["found"])
    if not placed and not shared:
        warn("none of the files there is one of Mantiq's published model files")
    for path, _, size, hits in placed:
        say(f"  found  {path.name}  ({size / 1e9:.2f} GB)  ->  {hits[0]['rel']}" +
            (f" (+{len(hits) - 1} more places)" if len(hits) > 1 else ""))
    for path, labels in shared:
        say(f"  shared {path.name}: used by several models ({', '.join(labels[:3])}, ...) and none of them is in this "
            "folder - left where it is (the setup downloads it with the model)")
    have_lines, missing_lines = MI.report_lines(cat, placed, models)
    for label, absent in missing_lines:
        if absent:
            say(f"  missing for {label}: " + ", ".join(absent[:6]) + (f" and {len(absent) - 6} more" if len(absent) > 6 else ""))
        else:
            say(f"  {label}: every file is here")
    skipped = [(p, s) for p, s in got["unmatched"] if s >= (1 << 20)]
    if skipped:
        say(f"  {len(skipped)} file(s) there did not match any published file and are left alone"
            + (" (a download that is not finished, another version, or another model):" if len(skipped) <= 20 else
               " - the first 20:"))
        for p, s in skipped[:20]:
            say(f"      {p}  ({s / 1e9:.2f} GB)" if s >= 1e8 else f"      {p}  ({s / 1e6:.1f} MB)")
    if not placed:
        return 1
    anchor = next(p for p in [models, *models.parents] if p.exists())
    apart = [p for p, r, _, _ in placed if not MI.same_drive(r, anchor) or os.path.abspath(p) != str(r)]
    copy = bool(a.copy)
    if apart and not copy:
        say()
        say(f"  {len(apart)} file(s) are on another drive than {models} (or are links into a cache): they can only be "
            "copied - the original stays where it is, so the space is used twice.")
        copy = ask("  Copy them? (y/n)", ["y", "n"], "n", a.yes) == "y"
    elif not (a.yes or a.copy):
        say()
        if ask(f"  Move {len(placed)} file(s) into {models}? (y/n)", ["y", "n"], "y", False) != "y":
            say("  Nothing was moved.")
            return 0
    moved = copied = 0
    skipped_now = []
    for path, real, size, hits in placed:
        r = MI.place(path, real, size, hits, models, copy, say)
        moved, copied = moved + r["moved"], copied + r["copied"]
        skipped_now += r["skipped"]
    for line in skipped_now:
        warn(line)
    ok(f"{moved} file(s) moved, {copied} copied into {models}; they are recorded as verified (no second check)")
    say(f"  Now run {ME} --setup and pick the model (or {ME} --setup --model <name>): the files are used where they are.")
    return 0


def file_url(m: dict, name: str) -> str:
    """A download's file on Hugging Face: from the model's repo, or the one its "sources" names for it (DeepSeek's
    Engram tables: DeepSeek's base repo)."""
    repo, revision = (m.get("sources") or {}).get(name) or (m["repo"], m["revision"])
    folder = (m.get("source_folders") or {}).get(name, m["folder"]) if name in (m.get("sources") or {}) else m["folder"]
    return hf_url(repo, revision, folder, name)


def hf_token() -> str | None:
    """The user's Hugging Face token, for a gated repo's files (download_gguf.json's "gated"): HF_TOKEN (or
    HUGGING_FACE_HUB_TOKEN), else the one `hf auth login` saved (<HF_HOME, or ~/.cache/huggingface>/token)."""
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(k, "").strip():
            return os.environ[k].strip()
    try:
        t = (Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "token").read_text(
            encoding="utf-8").strip()
    except OSError:
        return None
    return t or None


def curl_drops_auth(curl: str) -> bool:
    """Whether this curl leaves a custom Authorization header out of a redirect to another host (7.58.0 and later -
    a gated repo's files redirect to its CDN, which must not get the token); False when its version cannot be read."""
    try:
        out = subprocess.run([curl, "--version"], capture_output=True, text=True, timeout=20).stdout
        v = tuple(int(x) for x in re.match(r"curl (\d+)\.(\d+)", out).groups())
    except (OSError, subprocess.SubprocessError, AttributeError, ValueError):
        return False
    return v >= (7, 58)


def fetch_files(m: dict, shards: list, missing: list, urls: dict) -> None:
    """The missing files with curl, DL_JOBS at a time, each resumed where it stopped and run again whenever its
    connection drops or stalls - a download stopped half way (a dropped line, Ctrl+C, a restart) loses nothing: the
    next run continues every file from its size on disk.  One line says how far the model is.  A gated repo's ("gated"):
    the token in an Authorization header, read by curl from a file only the user can read (not on its command line)."""
    want = {s: (m.get("files") or {}).get(hf_name(m, s)) for s in shards}
    auth = None
    token = hf_token() if m.get("gated") else None
    queue, running = list(missing), {}
    try:   # (from here: whatever happens, the finally removes the token's file)
        if token:
            import tempfile
            auth = Path(tempfile.mkdtemp(prefix="mntq-hf-")) / "header"   # (mkdtemp's folder: the user's alone)
            fd = os.open(auth, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(f"Authorization: Bearer {token}\n")
        total = sum(want.values()) if all(want.values()) else m.get("download_gb", 0) * 1e9
        size = lambda s: s.stat().st_size if s.exists() else 0   # noqa: E731
        stuck, after, start_size = {s: 0 for s in missing}, {s: 0.0 for s in missing}, {}
        errs: dict = {}
        t0, base, last = time.time(), sum(size(s) for s in shards), 0.0
        while queue or running:
            now = time.time()
            for s in [q for q in queue if after[q] <= now][:max(0, DL_JOBS - len(running))]:
                queue.remove(s)
                start_size[s] = size(s)
                cmd = ["curl", "-sS", "-L", "--fail"] + (["-H", f"@{auth}"] if auth else []) + CURL_RESUME + \
                    ["-o", str(s), urls[s]]
                # curl's stderr lands in a temp file, not a pipe: a chatty failure that fills a 64 KB pipe
                # would block curl forever (poll() would never return and the wait loop would hang)
                errf = tempfile.TemporaryFile()
                running[s] = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errf)
                errs[s] = errf
            time.sleep(1)
            for s, p in list(running.items()):
                rc = p.poll()
                if rc is None:
                    continue
                del running[s]
                errf = errs.pop(s, None)
                raw = b""
                if errf is not None:
                    errf.seek(0)
                    raw = errf.read()
                    errf.close()
                err = (raw or b"").decode(errors="replace").strip().splitlines()
                have = size(s)
                if want[s] is not None and have > want[s]:   # (more than the file: its tail is wrong - start it over)
                    s.unlink()
                    have = 0
                if want[s] is None and rc == 0 or want[s] is not None and have == want[s]:
                    continue
                stuck[s] = 0 if have > start_size[s] else stuck[s] + 1
                if stuck[s] >= DL_STUCK:
                    S.progress()
                    fail(f"the download of {s.name} keeps stopping without progress "
                         f"({err[-1] if err else f'curl exit code {rc}'})",
                         f"check the connection, then run {ME} --download-model again: it continues where it stopped")
                after[s] = time.time() + min(60, 5 * stuck[s])   # (again at once after progress, slower when stuck)
                queue.append(s)
            if time.time() - last > 2 or not (queue or running):
                last = time.time()
                have = sum(size(s) for s in shards)
                rate = (have - base) / max(1e-3, last - t0)
                eta = (total - have) / rate if rate > 0 and total > have else 0
                left = f" · {int(eta // 3600)} h {int(eta % 3600 // 60):02d} min left" if eta else ""
                share = f" ({100 * have / total:.0f}%)" if total else ""
                S.progress(f"{have / 1e9:.1f} / {total / 1e9:.1f} GB{share} · {rate / 1e6:.0f} MB/s{left} · "
                         f"{len(running)} files at once", have / total if total else None)
    finally:
        for p in running.values():   # (stopped half way: no curl keeps writing behind the setup's back)
            p.terminate()
        if auth is not None:
            auth.unlink(missing_ok=True)
            try:
                auth.parent.rmdir()
            except OSError:
                pass
        S.progress()


def disk_of(path: Path):
    """An id of the disk path is on (its st_dev)."""
    return os.stat(path).st_dev


def linked_downloads(m: dict, d: Path, missing: list) -> dict:
    """The part of a download that lands on another disk than d's: a shard that is a link (a symlink, on Windows too)
    to a file on that disk is written there, not into d.  {the folder it lands in: (GB free on that disk, GB still to
    download into it)}; only for the GGUFs whose shard sizes the manifest lists (m["files"])."""
    out: dict = {}
    if "files" not in m:
        return out
    try:
        home = disk_of(existing(d))
    except OSError:
        return out
    for s in missing:
        if not s.is_symlink():
            continue
        try:
            target = Path(os.path.realpath(s))
            where = existing(target.parent)
            if disk_of(where) == home:
                continue
            have = target.stat().st_size if target.exists() else 0
            need = max(0, m["files"].get(hf_name(m, s), 0) - have) / 1e9
            free = shutil.disk_usage(where).free / 1e9
        except (OSError, KeyError):
            continue
        prev = out.get(str(where), (free, 0.0))
        out[str(where)] = (free, prev[1] + need)
    return out


def offer_download(a, quant: str, d: Path, shards: list, m: dict | None = None) -> bool:
    """Shows what would be downloaded - the source, the size, the exact commands - and downloads only after a yes
    (or --download-model).  False: nothing was downloaded."""
    m = m or MODELS[quant]
    missing = [s for s in shards if file_incomplete(m, s)]
    urls = {s: file_url(m, hf_name(m, s)) for s in shards}
    on_disk = sum(s.stat().st_size for s in shards if s.exists()) / 1e9
    remaining = max(0.0, m["download_gb"] - on_disk)
    free = shutil.disk_usage(existing(d)).free / 1e9
    curl = shutil.which("curl")
    if curl and m.get("gated") and not curl_drops_auth(curl):   # (an old curl would send the token on to the CDN)
        curl = None
    cmds = [["mkdir"] + ([] if WIN else ["-p"]) + [str(d)]] + \
        [["curl", "-L", "--fail", "--retry", "5"] + CURL_RESUME + ["-o", str(s), urls[s]] for s in missing]
    say(f"  {quant}: {m['about']}.")
    say(f"  Source: https://huggingface.co/{m['repo']}" + (f" (folder {m['folder']}/)" if m["folder"] else "") +
        (f" (branch {m['branch']})" if m.get("branch") else "") + "; the files' own license applies.")
    for repo in dict.fromkeys(r for r, _ in (m.get("sources") or {}).values()):
        names = [n for n, (r, _) in m["sources"].items() if r == repo]
        say(f"  And from https://huggingface.co/{repo}: " + ", ".join(names))
    token = hf_token() if m.get("gated") else None
    if m.get("gated"):
        say(f"  The repo is gated: accept its terms at https://huggingface.co/{m['repo']} with your account; the download "
            "sends your Hugging Face token (" + ("found" if token else "none found here") + ").")
    say(f"  The model is {m['download_gb']:.1f} GB in {len(shards)} file{'s' if len(shards) != 1 else ''}; "
        f"{len(missing)} still to download, about "
        f"{remaining:.0f} GB, into")
    say(f"    {d}   ({free:.0f} GB free there)")
    also = float(m.get("also_gb") or 0)   # (what the setup downloads after it, beside it: the space for both)
    if also:
        say(f"  Then {m.get('also_what', 'more files')}: {also:.0f} GB more.")
    linked = linked_downloads(m, d, missing)   # (a shard that is a link to another disk lands on that disk)
    here = remaining - sum(need for _, need in linked.values())
    for where, (gb_free, need) in linked.items():
        say(f"    {need:.0f} GB of it, linked from there, into {where}   ({gb_free:.0f} GB free)")
    if free < here + also + 3:
        fail(f"not enough free space in {d}: about {here + also + 3:.0f} GB are needed (the model" +
             (f", {m.get('also_what', 'more files')}" if also else "") + " + its pack)",
             f"free some space, or put the model on another drive: {ME} --setup --models-dir " +
             (r"D:\Mantiq-models" if WIN else "/path/on/nvme"))
    for where, (gb_free, need) in linked.items():
        if gb_free < need + 3:
            fail(f"not enough free space in {where}: about {need + 3:.0f} GB of the model are linked into it from {d}",
                 "free some space there, or link the files to another drive")
    if rotational(d):
        warn(f"{d} is on a spinning hard disk: the engine reads experts from these files while it answers - use an "
             "NVMe SSD (--models-dir)")
    say("  The exact commands (resumable: running them again continues an interrupted download):")
    bearer = '-H "Authorization: Bearer %HF_TOKEN%" ' if WIN else '-H "Authorization: Bearer $HF_TOKEN" '
    for c in cmds:   # (a gated repo's: the token as the shell expands it, never the token itself)
        line = shell_join(c)
        say("    " + ("curl " + bearer + line[5:] if m.get("gated") and c[0] == "curl" else line))
    if "files" in m:                                   # (--gguf-dir takes GGUF files only)
        say(f"  You can also run them yourself (or download the files any other way into that folder), then run {ME}")
        say("  again.")
    else:
        say("  You can also run them yourself (or download the files any other way into that folder, or pass")
        say(f"  --gguf-dir <folder with the files>), then run {ME} again.")
    say(f"  Files you downloaded with another program, under any names: {ME} --import-model <their folder> finds them")
    say("  by size and sha256 and moves them into place.")
    if not curl:
        warn("curl is not installed" + ("" if WIN else " (sudo apt-get install -y curl)") + ": if you say yes, the "
             "same URLs are downloaded with Python instead (also resumable)")
    if m.get("gated") and not token and missing:
        fail(f"{m['repo']} is gated and no Hugging Face token was found",
             f"accept its terms at https://huggingface.co/{m['repo']}, then set HF_TOKEN (a read token from "
             f"https://huggingface.co/settings/tokens) or run `hf auth login`, and run {ME} again")
    if not a.download_model and ask(f"  Download about {remaining:.0f} GB now with these commands? (y/n)",
                                    ["y", "n"], "n", False) != "y":
        say()
        say(f"Nothing was downloaded. When the files are in place, run {ME} again "
            f"({ME} --download-model downloads them without asking).")
        return False
    d.mkdir(parents=True, exist_ok=True)
    if curl:
        fetch_files(m, shards, missing, urls)
    for s in missing:
        if not curl:
            S.download(urls[s], s, headers={"Authorization": f"Bearer {token}"} if token else None)
        why = file_incomplete(m, s)
        if why:
            fail(f"{s.name} after the download: {why}", f"delete it and run {ME} --download-model again")
        want = m["sha256"].get(hf_name(m, s))
        if want and not sha256_checked(s, want):
            s.unlink(missing_ok=True)                  # complete by size but damaged: kept, it would pass as done
            fail(f"{s.name}: the sha256 does not match the published one (the file was removed)",
                 f"run {ME} --download-model again")
        ok(f"{s.name} downloaded")
    return True


def model_step(a, models: Path, choice: tuple):
    """(model folder, shards, quant name), or None when the files are not there and were not downloaded."""
    step(5, "the model (GLM-5.3-Flash)")
    kind, what = choice
    if kind == "exl3":                                 # an EXL3 folder of your own (--model-dir): complete by its own index
        d, quant = what, what.name
        shards = exl3_folder_files(d, ("config.json", "tokenizer.json", "tokenizer_config.json"))
        warn(f"{quant}: experimental - only {', '.join(MODELS)} has been measured with Mantiq (README.md)")
    elif kind == "local":
        shards, quant, d = shard_set(what), quant_of(what), what.parent
        for s in shards:
            why = incomplete(s)
            if why:
                fail(f"{s.name}: {why}", f"finish copying or downloading it, then run {ME} again")
        if quant not in MODELS:
            warn(f"{quant}: experimental - only {', '.join(MODELS)} has been measured with Mantiq (README.md)")
    else:
        quant = what
        m = MODELS[quant]
        d = download_dir(models, quant)
        shards = local_shards(m, d)
        if any(file_incomplete(m, s) for s in shards) and not offer_download(a, quant, d, shards):
            return None
    if kind == "exl3" or (is_exl3(quant) and kind != "local"):
        conf = read_json(d / "config.json")
        method = (conf.get("quantization_config") or {}).get("quant_method")
        if conf.get("model_type") != "glm5_next" or method != "exl3":
            fail(f"{d / 'config.json'}: a {conf.get('model_type')!r} model quantized as {method!r}, not GLM-5.3-Flash "
                 "in EXL3 (glm5_next, exl3)")
    else:
        from gguf_reader import GGUFFile
        arch = str(GGUFFile(shards[0]).metadata.get("general.architecture", ""))
        if arch not in GLM_ARCHS:
            fail(f"{shards[0].name} is a {arch!r} model, not GLM-5.3-Flash (glm5-next)")
    gb = sum(s.stat().st_size for s in shards) / 1e9
    ok(f"{quant}: {len(shards)} file(s), {gb:.1f} GB in {d}")
    if rotational(d):
        warn(f"{d} is on a spinning hard disk: expect slow answers (the engine reads experts from it) - an NVMe SSD "
             "is strongly recommended")
    return d, shards, quant


def drafter_step(models: Path) -> Path:
    """The DFlash2 drafter's file in the models folder (GLM-5.3-Flash-DFlash2/): downloaded and its sha256 checked
    unless it is there already."""
    dst = models / "GLM-5.3-Flash-DFlash2" / DFLASH["file"]
    size = dst.stat().st_size if dst.exists() else 0
    if size == DFLASH["bytes"] and sha256_ok(dst, DFLASH["sha256"]):
        ok(f"the DFlash2 drafter: {dst}")
        return dst
    if size >= DFLASH["bytes"]:                    # complete but not this file: a fresh download, not a resumed one
        dst.unlink()
    say(f"  the DFlash2 drafter: {DFLASH['bytes'] / 1e9:.1f} GB from Hugging Face ({DFLASH['repo']}; license "
        f"{DFLASH['license']}: non-commercial use only)")
    fetch(hf_url(DFLASH["repo"], DFLASH["revision"], "", DFLASH["file"]), dst, DFLASH["sha256"])
    ok(f"the DFlash2 drafter: {dst}")
    return dst


def check_sha256(shards: list, quant: str | None) -> None:
    """The files a pack is built from (or Metal reads): a Mantiq download's against its published sha256 (once a file - a
    download is checked as it lands), so a file still being written or damaged stops here, not as garbage answers (#155)."""
    m = MODELS.get(quant or "") or {}
    for s in shards:
        want = (m.get("sha256") or {}).get(hf_name(m, s)) if m else None
        if want and not sha256_checked(s, want):
            fail(f"{s.name}: the sha256 does not match the published one - still being downloaded, or damaged",
                 f"let the download finish, or delete the file and run {ME} --download-model")


def pack_step(a, d: Path, shards: list, llama: Path, quant: str | None = None) -> Path:
    step(6, "the pack (the engine's index of the model files)")
    if quant is not None and is_exl3(quant):
        return exl3_pack_step(a, d)
    if shards and shards[0].suffix == ".safetensors":  # an EXL3 folder of your own (--model-dir)
        pack = exl3_pack_step(a, d)
        body, label = own_template(d, ROOT / "serve" / "glm5_chat_template.jinja")
        put_template(pack, body)
        ok(f"chat template: {label.replace('the base model', 'GLM-5')}")
        return pack
    # the pack lives beside the other models' packs (models_cfg/packs/<model>), as Qwen's and a model of the user's own
    # does; the engine reads the GGUF shards from their own folder through MNTQ_GLM_SHARD_DIR (write_config sets it to
    # that folder - src/core/glm_model.cu, pack_shard_dir), so the pack no longer has to sit next to them.  A pack an
    # earlier version built beside the files (pack/, or pack-<model>/ when pack/ indexed another model of the same
    # folder) is moved into place, once: it is the index of these same files, so nothing is built again.
    name = glm_model_name(shards[0]) if shards else ""
    pack = ROOT / "models_cfg" / "packs" / (name or (quant or quant_of(shards[0])).lower())
    if pack_source(pack) != shards[0].name:
        for old in (d / "pack", d / f"pack-{quant_of(shards[0])}".lower()):
            if pack_source(old) == shards[0].name and not pack.exists():
                pack.parent.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.move(str(old), str(pack))
                    ok(f"the pack moved beside the other models' packs: {pack}")
                except OSError as e:
                    warn(f"the pack could not be moved out of {old} ({e}): it is built again in {pack.parent}")
                break
    if not a.repack and pack_source(pack) == shards[0].name and all((pack / f).exists() for f in PACK_FILES):
        why = pack_stale(pack, shards)
        if why is None:
            if not (pack / PACK_SOURCES).exists():
                stamp_pack(pack, shards)
            ok(f"pack already built: {pack}")
            base_template(pack)
            return pack
        warn(f"the pack is built again: {why}")
    check_sha256(shards, quant)
    try:
        pack.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        fail(f"{pack.parent} cannot be made: the pack is written beside the configs (models_cfg/packs)", str(e))
    if not os.access(pack.parent, os.W_OK):
        fail(f"{pack.parent} is not writable: the pack is written beside the other models' packs (models_cfg/packs)",
             f"make {ROOT / 'models_cfg'} writable, or run Mantiq from a folder you can write")
    say("  Writing the index of every tensor, the small float weights (about 1 GB) and the tokenizer; the experts")
    say("  stay in the GGUF files (a few minutes) ...")
    env = dict(os.environ, STRATA_GGUF_PY=str(llama / "gguf-py"))
    # --compat-bf16: the GLM pack stores the projections its kernels read as BF16 (router, indexer, absorbed MLA,
    # KDA gates) in BF16 even where the GGUF quantized them or keeps them F32 (tools/iq_pack.py GLM5NEXT_BF16)
    run([sys.executable, str(ROOT / "tools" / "iq_pack.py"), "--gguf", str(shards[0]), "--out", str(pack),
         "--compat-bf16"], env=env)
    missing = [f for f in PACK_FILES if not (pack / f).exists()]
    if missing:
        fail(f"the pack builder did not write {pack / missing[0]}", "the reason is in the messages above")
    stamp_pack(pack, shards)
    ok(f"pack: {pack}")
    base_template(pack)
    return pack


def base_template(pack: Path) -> None:
    """A GLM pack whose GGUF carried no chat template gets GLM-5's: the server would take its generic one otherwise (a
    GGUF with a template of its own keeps it)."""
    base = ROOT / "serve" / "glm5_chat_template.jinja"
    if not (pack / "tokenizer" / "chat_template.jinja").is_file() and base.is_file():
        put_template(pack, base.read_bytes())
        ok("chat template: GLM-5's (the GGUF carries none)")


def exl3_pack_step(a, d: Path) -> Path:
    """An EXL3 model's pack (tools/exl3_pack.py): the engine reads the EXL3 weights in place from the safetensors; the
    pack names them, and a small GGUF beside them holds the unquantized tensors and the tokenizer."""
    pack = d / "pack"
    if not a.repack and pack_source(pack) == EXL3_GGUF and (d / EXL3_GGUF).exists() and \
            all((pack / f).exists() for f in PACK_FILES + ("exl3.txt",)):
        ok(f"pack already built: {pack}")
        return pack
    if not os.access(d, os.W_OK):
        fail(f"{d} is not writable: the pack and {EXL3_GGUF} are written next to the model's files")
    say(f"  Writing {EXL3_GGUF} (the unquantized tensors and the tokenizer, about 2 GB), the index of every tensor,")
    say("  the small float weights (about 1 GB) and the tokenizer; the EXL3 weights stay in the safetensors (a few")
    say("  minutes) ...")
    run([sys.executable, str(ROOT / "tools" / "exl3_pack.py"), "--model", str(d), "--out", str(pack)])
    missing = [f for f in PACK_FILES + ("exl3.txt",) if not (pack / f).exists()] + \
        ([] if (d / EXL3_GGUF).exists() else [f"../{EXL3_GGUF}"])
    if missing:
        fail(f"the pack builder did not write {pack / missing[0]}", "the reason is in the messages above")
    ok(f"pack: {pack}")
    return pack


# ------------------------------------------------------------------------------------------------ 7. images
def fetch(url: str, dst: Path, want: str | None) -> None:
    """One file, resumable (curl -C -, else Python), then its sha256 when one is published."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("curl"):
        if run(["curl", "-L", "--fail", "--retry", "5", "-C", "-", "-o", str(dst), url], check=False).returncode != 0:
            fail(f"the download of {dst.name} stopped (the reason is above)", f"run {ME} --setup again: it "
                                                                              "continues where it stopped")
    else:
        S.download(url, dst)
    if want and not sha256_ok(dst, want):
        dst.unlink(missing_ok=True)
        fail(f"{dst.name}: the sha256 does not match the published one (the file was removed)",
             f"run {ME} --setup again to download it again")


def vision_step(a, pc, meta, llama: Path, d: Path, quant: str) -> dict | None:
    """The config's "vision" entry - the image encoder and its files - or None (images off).  The server starts the
    encoder only while a request's new pictures are encoded, in GPU memory the model lends it, and measures on the
    first start how much that is on this GPU (serve/server.py, vision_footprint).  On a Mac (Metal: one memory, no
    lending) it stays resident beside the model."""
    step(7, "images (the vision encoder)")
    # a GGUF of your own reads pictures with the same files: the vision tower and the tokenizer are the same in
    # every GLM-5.3-Flash quant
    spec = MODELS.get(quant) or MODELS[next(iter(MODELS))]
    m = spec.get("vision")
    if a.no_vision:
        ok("skipped (--no-vision): the model reads text only")
        return None
    if m is None:
        warn(f"no vision files are published for {quant}: the model reads text only")
        return None
    vd = d / m["folder"]
    files = {k: vd / m[k] for k in ("mmproj", "vocab")}
    missing = [p for p in files.values() if not p.exists() or (m["sha256"].get(p.name) and p.stat().st_size == 0)]
    if missing:
        repo, rev = m.get("repo", spec["repo"]), m.get("revision", spec["revision"])
        src_url = {p: hf_url(repo, rev, m["folder"], p.name) for p in missing}
        say(f"  The vision encoder's files ({m['download_gb']:.2f} GB) from https://huggingface.co/"
            f"{repo} (folder {m['folder']}/), into {vd}:")
        for p in missing:
            say("    " + shell_join(["curl", "-L", "--fail", "-C", "-", "-o", str(p), src_url[p]]))
        if not (a.download_model or a.yes) and ask("  Download them now? (y/n)", ["y", "n"], "y", False) != "y":
            warn(f"not downloaded: the model reads text only ({ME} --setup asks again)")
            return None
        for p in missing:
            fetch(src_url[p], p, m["sha256"].get(p.name))
            ok(f"{p.name} downloaded")
    src = S.source_hash(("tools/vision",))
    vmeta = read_json(VSTAMP)
    if not (VEXE.exists() and not a.rebuild and vmeta.get("src") == src
            and set(meta.get("archs") or pc.get("archs") or []) <= set(vmeta.get("archs", []))):
        if not compile_vision(pc, meta, llama, src):
            warn("the vision encoder did not compile (the reason is above): the model reads text only - "
                 f"{ME} --setup --rebuild tries again")
            return None
    ok(f"vision encoder: {VEXE}")
    return {"exe": str(VEXE), "mmproj": str(files["mmproj"]), "model": str(files["vocab"]),
            "gpu": False}   # (CPU by default; Engine Settings -> Vision device switches it to the GPU)


# ------------------------------------------------------------------------------------------------ DeepSeek-V4.1-Flash
def ds4_mntq_published(quant: str) -> bool:
    """Whether Mantiq's quant of DeepSeek has its files in download_gguf.json (they are listed once uploaded)."""
    q = ((read_json(DS4_GGUF_MANIFEST).get("mntq") or {}).get("quants") or {}).get(DS4_QUANTS[quant]) or {}
    return bool(q.get("files"))


def ds4_gguf_model(quant: str) -> dict:
    """A GGUF of DeepSeek as a MODELS entry (offer_download's form): its shards, sizes, sha256, repo folder - unsloth's,
    Mantiq's (the Engram tables in its own shards) or orcarouter's abliterated one ("gated": its download sends a token) -
    and "earlier": the layouts its files had before, each in the same form (ds4_earlier)."""
    man = read_json(DS4_GGUF_MANIFEST)
    gated = False
    if quant in DS4_ABL:
        ab = man.get("abliterated") or {}
        q = (ab.get("quants") or {}).get(DS4_QUANTS[quant]) or {}
        if not q.get("files"):
            fail(f"{DS4_GGUF_MANIFEST} is missing or damaged", "restore it (git checkout tools/ds4/download_gguf.json)")
        about, repo, revision = (f"{ab.get('name', DS4 + '-abliterated')} {DS4_QUANTS[quant]}, orcarouter's abliterated "
                                 f"model as GGUFs ({q.get('about', 'the experts in 2-4 bits')}; its shard 2, the n-gram "
                                 "table alone, left out: Mantiq's Q6_K tables are read instead)", ab["repo"],
                                 ab["revision"])
        gated = bool(ab.get("gated"))
        q = dict(q, files={k: v for k, v in q["files"].items() if k != q.get("table")})
    elif quant in DS4_MNTQ:
        my = man.get("mntq") or {}
        q = (my.get("quants") or {}).get(DS4_QUANTS[quant]) or {}
        if not q.get("files"):
            fail(f"{DS4} {DS4_QUANTS[quant]} is not published yet",
                 f"set up unsloth's GGUF meanwhile: {ME} --setup --model {DS4} --ds4-quant gguf-q8")
        about, repo, revision = (f"{DS4} {DS4_QUANTS[quant]}, Mantiq's quant ({q.get('about', 'the experts in 2-3 bits')})",
                                 my["repo"], my["revision"])
    else:
        q = (man.get("quants") or {}).get(DS4_QUANTS[quant]) or {}
        if not q.get("files"):
            fail(f"{DS4_GGUF_MANIFEST} is missing or damaged", "restore it (git checkout tools/ds4/download_gguf.json)")
        about, repo, revision = (f"{DS4} as unsloth's {DS4_QUANTS[quant]} GGUF ("
                                 + (q.get("about") or f"dense weights {'BF16' if quant == 'gguf-q8' else 'Q8_0'}, "
                                                      "experts MXFP4, the Engram tables MXFP8") + ")",
                                 man["repo"], q.get("revision") or man["revision"])   # (DS4_UD: their own revision)

    def form(files: dict, rev: str) -> dict:
        files = {Path(k).name: v for k, v in files.items()}
        return {"about": about, "format": "ds4-gguf", "repo": repo, "revision": rev, "folder": DS4_QUANTS[quant],
                "files": {k: v[0] for k, v in files.items()}, "sha256": {k: v[1] for k, v in files.items()},
                "download_gb": sum(v[0] for v in files.values()) / 1e9, **({"gated": True} if gated else {})}
    m = form(q["files"], revision)
    if quant in DS4_ABL and q.get("table"):
        m["table"] = Path(q["table"]).name   # (listed in the manifest, never fetched)
    m["earlier"] = [dict(form(e["files"], e["revision"]), engram=[form(s, e["revision"]) for s in e.get("engram") or []],
                         upgrade=bool(e.get("upgrade")))
                    for e in q.get("earlier") or []]
    m["tables"] = [Path(k).name for k in q.get("tables") or {}]   # (shared table shards: kept by an upgrade)
    return m


def ds4_earlier(m: dict, d: Path) -> dict | None:
    """An earlier layout of m's files (ds4_gguf_model's "earlier") that d holds whole, used as it is - nothing
    downloaded again: unsloth's GGUFs before they were re-sharded on 2026-10-19, or v1.1.16's Mantiq-S (its 4 shards, the
    Engram tables apart: unsloth's MXFP8 shard of them in <...-GGUF>/Engram, either of its layouts; as "engram" the
    folder then).  None: m's own files are whole, or no earlier layout is."""
    if not any(file_incomplete(m, d / n) for n in m["files"]):
        return None
    for e in m.get("earlier") or []:
        if e.get("upgrade") or any(file_incomplete(e, d / n) for n in e["files"]):
            continue                                   # (an "upgrade" layout is replaced: ds4_upgrade_from)
        if not e["engram"]:
            return dict(e, engram=None, layout="earlier")
        eg = d.parent / "Engram"
        if any(not any(file_incomplete(s, eg / n) for n in s["files"]) for s in e["engram"]):
            return dict(e, engram=eg, layout="earlier")
    return None


def ds4_upgrade_from(m: dict, d: Path) -> dict | None:
    """The earlier layout of m's files that d holds whole and the manifest marks "upgrade": the setup then downloads m's
    own files instead (keeping the shards both layouts share: m["tables"]) and drops the old ones last
    (ds4_upgrade_drop).  None: m's own files are whole, or no such layout is there."""
    if not any(file_incomplete(m, d / n) for n in m["files"]):
        return None
    for e in m.get("earlier") or []:
        if e.get("upgrade") and not any(file_incomplete(e, d / n) for n in e["files"]):
            return e
    return None


def ds4_upgrade_wanted(a, m: dict, d: Path) -> bool:
    """Ask before an upgrade's download: the newer version, or the one on disk as it is (--yes keeps it: no large
    download nobody asked for)."""
    gb = sum(v for n, v in m["files"].items() if file_incomplete(m, d / n)) / 1e9
    rows = [(f"Download the newer {m['folder']}", f"{gb:.0f} GB", "Closer to the original model and faster; the n-gram "
             "table files you have are kept, and the old model files are deleted once the new ones are complete."),
            (f"Keep my current {m['folder']}", "no download", "Starts with the version already on this PC. Run the "
             "setup again later to update.")]
    return choose(f"A newer {m['folder']} is available", [f"A newer version of {m['folder']} is out."], rows,
                  1, a.yes) == 0


def ds4_upgrade_note(m: dict, d: Path) -> None:
    """The one line that says an upgrade is under way and how much it downloads."""
    gb = sum(v for n, v in m["files"].items() if file_incomplete(m, d / n)) / 1e9
    say(f"  Updating {m['folder']} to its newer version: {gb:.0f} GB to download "
        f"({len(m['files'])} model files; the n-gram table files you have are kept).")


def ds4_table_dupes(pack: Path, d: Path) -> list:
    """A second copy of a file the pack reads from beside the model folder (a shared Engram set: Engram-Q6_K) left in
    the model folder d under the same name - Mantiq-XS v1's table shards after the update to v2 (#777): a hard link to
    the shared copy takes its place, so the disk holds one copy and any path to either name still works.  Only when
    both were checked against the same published sha256 (VERIFIED, size and time unchanged) - else left as they are.
    The names relinked."""
    done = []
    for f in pack_index_files(pack) or []:
        if f.parent.resolve() == d.resolve() or not f.is_file():
            continue
        old = d / f.name
        try:
            if not old.is_file() or os.path.samefile(old, f) or old.stat().st_size != f.stat().st_size:
                continue
        except OSError:
            continue

        def verified(p: Path) -> bool:
            seen, st = read_json(p.parent / VERIFIED).get(p.name) or {}, p.stat()
            return seen.get("size") == st.st_size and seen.get("mtime_ns") == st.st_mtime_ns

        if not (verified(old) and verified(f)):
            continue
        tmp = old.with_name(old.name + ".link")
        try:
            os.link(f, tmp)
            os.replace(tmp, old)
            done.append(old.name)
            book, st = read_json(d / VERIFIED), old.stat()   # (the same checked file now: not read again)
            book[old.name] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
            atomic_write_json((d / VERIFIED), book)
        except OSError as x:
            tmp.unlink(missing_ok=True)
            warn(f"{old}: a second copy of {f} ({x}) - you can delete it")
    if done:
        ok(f"{len(done)} second cop{'ies' if len(done) != 1 else 'y'} of the n-gram tables in {d.name} now share "
           f"{f.parent.name}'s ({sum((d / n).stat().st_size for n in done) / 1e9:.0f} GB back)")
    return done


def ds4_upgrade_drop(old: dict, m: dict, d: Path) -> list:
    """After the upgrade: delete the old layout's files that m does not use (not m's own, not m["tables"]), but only
    when every one of m's files is whole - an interrupted download leaves the old model working.  The deleted names."""
    if any(file_incomplete(m, d / n) for n in m["files"]):
        return []
    gone = []
    for n in old["files"]:
        if n in m["files"] or n in (m.get("tables") or []):
            continue
        try:
            (d / n).unlink()
            gone.append(n)
        except OSError as x:
            warn(f"{d / n}: could not delete the old file ({x}) - you can delete it")
    if gone:
        ok(f"the earlier version's {len(gone)} model file{'s' if len(gone) != 1 else ''} deleted")
    return gone


def ds4_unused(m: dict, d: Path) -> None:
    """A note for the files of an earlier layout in d (and its Engram tables beside it), now that m's own are used: the
    user may delete them."""
    for where, names in ((d, [n for e in m.get("earlier") or [] for n in e["files"]]),
                         (d.parent / "Engram", [n for e in m.get("earlier") or [] for s in e["engram"] for n in s["files"]])):
        names = [n for n in dict.fromkeys(names) if (where / n).exists() and n not in m["files"]
                 and n not in (m.get("tables") or [])]
        if names:
            warn(f"{where}: {len(names)} file{'s' if len(names) != 1 else ''} of an earlier layout of the model, not "
                 f"used - you can delete {'them' if len(names) != 1 else 'it'} ({', '.join(names[:2])}"
                 f"{', ...' if len(names) > 2 else ''})")


def ds4_drafter_model() -> dict:
    """DeepSeek's DSpark drafter (the GGUFs leave it out) as offer_download's form: the three shards of DeepSeek's own
    checkpoint that hold only its blocks (download_gguf.json's "drafter")."""
    man = (read_json(DS4_GGUF_MANIFEST).get("drafter") or {})
    if not man.get("files"):
        fail(f"{DS4_GGUF_MANIFEST} is missing or damaged", "restore it (git checkout tools/ds4/download_gguf.json)")
    return {"about": "DeepSeek's DSpark drafter (it drafts a few tokens at a time for the model to check: faster "
                     "answers on PCs where that pays - measured after the setup), from DeepSeek's own checkpoint",
            "format": "ds4-drafter", "repo": man["repo"], "revision": man["revision"], "folder": "",
            "files": {k: v[0] for k, v in man["files"].items()}, "sha256": {k: v[1] for k, v in man["files"].items()},
            "download_gb": sum(v[0] for v in man["files"].values()) / 1e9}


def ds4_mntq_drafter_model() -> dict | None:
    """The DSpark drafter Mantiq ships (download_gguf.json's "mntq" / "drafter": DeepSeek's FP4 experts as released, its
    FP8 dense weights in Q8_0 - the formats the engine reads, nothing to convert) as offer_download's form, or None
    while it is not pinned there."""
    my = read_json(DS4_GGUF_MANIFEST).get("mntq") or {}
    dr = my.get("drafter") or {}
    if not dr.get("files") or not my.get("revision"):
        return None
    files = {Path(k).name: v for k, v in dr["files"].items()}
    return {"about": "the model's DSpark drafter (it drafts a few tokens at a time for the model to check: faster "
                     "answers on PCs where that pays - measured after the setup), from Mantiq's repo: DeepSeek's FP4 "
                     "experts, its dense weights in 8-bit", "format": "ds4-drafter", "repo": my["repo"],
            "revision": my["revision"], "folder": "dspark",
            "files": {k: v[0] for k, v in files.items()}, "sha256": {k: v[1] for k, v in files.items()},
            "download_gb": sum(v[0] for v in files.values()) / 1e9}


def ds4_quant_drafter(quant: str) -> dict | None:
    """A Mantiq quant's own DSpark drafter (download_gguf.json's mntq / quants / <quant> / "drafter": e.g. Mantiq-XS's, its
    experts in 2 bits) as offer_download's form plus "json" (its .json's name in dspark/), or None: the shared one."""
    if quant not in DS4_MNTQ:
        return None
    my = read_json(DS4_GGUF_MANIFEST).get("mntq") or {}
    dr = ((my.get("quants") or {}).get(DS4_QUANTS[quant]) or {}).get("drafter") or {}
    if not dr.get("files") or not dr.get("json"):
        return None
    files = {Path(k).name: v for k, v in dr["files"].items()}
    return {"about": f"{Q.shown('deepseek', quant)}'s DSpark drafter ({dr.get('about', 'its own formats')})",
            "format": "ds4-drafter", "repo": my["repo"], "revision": my["revision"], "folder": "dspark",
            "files": {k: v[0] for k, v in files.items()}, "sha256": {k: v[1] for k, v in files.items()},
            "download_gb": sum(v[0] for v in files.values()) / 1e9, "json": dr["json"]}


def ds4_drafter_step(a, d: Path, quant: str | None = None) -> bool:
    """The DSpark drafter in d (beside the GGUFs' folders, shared by both): downloaded when it is not there, then made
    the GGUF path's formats (tools/ds4/drafter_pack.py: dspark.bin) - its three shards are removed after that.  A quant
    with its own drafter (ds4_quant_drafter) gets that one instead.  False: not there (not downloaded): the model runs
    without it."""
    own = ds4_quant_drafter(quant) if quant else None
    if own is not None:
        want = [d / n for n in own["files"]]
        if any(file_incomplete(own, f) for f in want) and not offer_download(a, "the DSpark drafter", d, want, own):
            warn("the DSpark drafter was not downloaded: the model runs without it")
            return False
        ok(f"the DSpark drafter: {d / own['json']}")
        return True
    if (d / "dspark.bin").is_file() and (d / "dspark.json").is_file():
        ok(f"the DSpark drafter: {d / 'dspark.bin'}")
        return True
    mm = ds4_mntq_drafter_model()
    if mm is not None:                                  # (Mantiq's: ready to use, nothing to convert)
        want = [d / n for n in mm["files"]]
        if any(file_incomplete(mm, f) for f in want) and not offer_download(a, "the DSpark drafter", d, want, mm):
            warn("the DSpark drafter was not downloaded: the model runs without it")
            return False
        ok(f"the DSpark drafter: {d / 'dspark.bin'}")
        return True
    m = ds4_drafter_model()
    shards = [d / n for n in m["files"]]
    if any(file_incomplete(m, f) for f in shards) and not offer_download(a, "the DSpark drafter", d, shards, m):
        warn("the DSpark drafter was not downloaded: the model runs without it")
        return False
    say("  Converting the drafter to the GGUF's formats (exactly the same values; under a minute) ...")
    run([sys.executable, str(ROOT / "tools" / "ds4" / "drafter_pack.py"), "--dir", str(d)])
    if not (d / "dspark.bin").is_file():
        fail("the drafter's conversion did not write dspark.bin", "the reason is in the messages above")
    for f in shards:                                   # (the setup's own download, now in dspark.bin)
        f.unlink(missing_ok=True)
    ok(f"the DSpark drafter: {d / 'dspark.bin'}")
    return True


def ds4_vision_model(mmproj: bool = False) -> dict:
    """DeepSeek's vision tower (the GGUFs leave it out; every GGUF of the model shares it) as offer_download's form:
    shard 1 of DeepSeek's own checkpoint (only the tower and its aligner) and config.json (download_gguf.json's
    "vision"; its "marks" - 30 KB of shard 2 - are read by tools/ds4/vision_pack.py).  mmproj (unsloth's UD quants):
    unsloth's mmproj-BF16.gguf from the quant's own repo instead ("vision" / "mmproj": the same weights, vision_pack.py
    --mmproj makes the same vision.bin from it, byte for byte)."""
    man = (read_json(DS4_GGUF_MANIFEST).get("vision") or {})
    if not man.get("files") or not man.get("marks"):
        fail(f"{DS4_GGUF_MANIFEST} is missing or damaged", "restore it (git checkout tools/ds4/download_gguf.json)")
    mp = man.get("mmproj") or {}
    if mmproj and mp.get("files"):
        return {"about": "DeepSeek's vision tower (it lets the model read pictures), unsloth's mmproj of it",
                "format": "ds4-vision", "repo": mp["repo"], "revision": mp["revision"], "folder": "", "mmproj": True,
                "files": {k: v[0] for k, v in mp["files"].items()}, "sha256": {k: v[1] for k, v in mp["files"].items()},
                "download_gb": sum(v[0] for v in mp["files"].values()) / 1e9}
    return {"about": "DeepSeek's vision tower (it lets the model read pictures), from DeepSeek's own checkpoint",
            "format": "ds4-vision", "repo": man["repo"], "revision": man["revision"], "folder": "",
            "files": {k: v[0] for k, v in man["files"].items()}, "sha256": {k: v[1] for k, v in man["files"].items()},
            "download_gb": sum(v[0] for v in man["files"].values()) / 1e9}


def ds4_vision_dir(d: Path) -> Path:
    """The vision tower's folder: beside the GGUFs' folders (as the drafter's), shared by every quant there."""
    return d.parent / "vision"


def ds4_pack_has_vision(pack: Path) -> bool:
    """The pack holds a vision tower (its geometry is in ds4.txt: pack.py's from the EXL3 model, pack_gguf.py's from
    vision_pack.py's files)."""
    try:
        return any(line.startswith("vision.num_hidden_layers ")
                   for line in (pack / "ds4.txt").read_text(encoding="utf-8", errors="replace").splitlines())
    except OSError:
        return False


def ds4_vision_blocker(pc: dict) -> str | None:
    """Why the vision tower cannot run on this PC, or None: it needs ~1 GB of RAM (its weights, streamed from there)
    and, while a picture is read, ~320 MB of the first GPU's memory (lent, none between pictures) - every GPU the GGUF
    path runs on has the BF16 matrix products it uses."""
    total = mem_gb()[0]
    if 0 < total < 16:
        return f"{total:.0f} GB of RAM is too little beside the model"
    return None


def ds4_vision_step(a, pc: dict, d: Path, mmproj: bool = False) -> bool:
    """Step 7 for a GGUF: the vision tower in ds4_vision_dir(d) - downloaded when it is not there (shard 1 of
    DeepSeek's checkpoint, 0.97 GB, and its config.json), then made the GGUF path's file (tools/ds4/vision_pack.py:
    vision.bin, with the picture markers read from shard 2 by a 30 KB range request); the shard is removed after
    that.  mmproj (unsloth's UD quants): unsloth's mmproj-BF16.gguf (0.97 GB) instead, made into the same vision.bin.
    False: no vision tower (skipped, cannot run here, or not downloaded): the model reads text only."""
    step(7, "images (the vision tower)")
    if a.no_vision:
        ok("skipped (--no-vision): the model reads text only")
        return False
    why = ds4_vision_blocker(pc)
    if why:
        warn(f"{why}: the model reads text only - the vision tower's weights (~1 GB) are held in pinned RAM while the "
             f"model runs; with 16 GB of RAM or more {ME} --setup turns pictures on")
        return False
    v = ds4_vision_dir(d)
    if (v / "vision.bin").is_file() and (v / "vision.json").is_file():
        ok(f"the vision tower: {v / 'vision.bin'} (its weights in RAM; no VRAM between pictures - about 320 MB of the "
           "first GPU's while one is read; the server resizes the pictures)")
        return True
    if not os.access(existing(v), os.W_OK):
        warn(f"{existing(v)} is not writable: no vision tower, the model reads text only")
        return False
    m = ds4_vision_model(mmproj)
    files = [v / n for n in m["files"]]
    if any(file_incomplete(m, f) for f in files) and not offer_download(a, "the vision tower", v, files, m):
        warn("the vision tower was not downloaded: the model reads text only")
        return False
    for f in files:                                    # (offer_download checked the ones it fetched; these too)
        if not sha256_checked(f, m["sha256"][f.name]):
            f.unlink(missing_ok=True)                  # else the next run finds it complete and fails here again
            fail(f"{f}: the sha256 does not match the published one (the file was removed)", "run the setup again")
    if m.get("mmproj"):
        say("  Copying the mmproj's tower into one file (exactly the same values; a few seconds) ...")
    else:
        say("  Reading the picture markers (30 KB of DeepSeek's shard 2, a range request) and copying the tower into one "
            "file (exactly the same values; a few seconds) ...")
    r = run([sys.executable, str(ROOT / "tools" / "ds4" / "vision_pack.py"), "--dir", str(v)]
            + (["--mmproj", str(files[0])] if m.get("mmproj") else []), check=False)
    if r.returncode != 0 or not (v / "vision.bin").is_file():
        warn("the vision tower was not made (the reason is above): the model reads text only - the setup tries again "
             "next time, without downloading the shard again")
        return False
    for f in files:                                    # (the setup's own download, now in vision.bin)
        f.unlink(missing_ok=True)
    ok(f"the vision tower: {v / 'vision.bin'} (its weights in RAM; no VRAM between pictures - about 320 MB of the first "
       "GPU's while one is read; the server resizes the pictures)")
    return True


def choose_ds4_quant(a, prev: dict) -> str:
    """--ds4-quant, else the one set up before, else asked (the GGUF at Q8 recommended)."""
    if getattr(a, "ds4_quant", None):
        return ds4_abl_recommended(getattr(a, "backend", None) == "hip") if a.ds4_quant == DS4_ABL_ALIAS else a.ds4_quant
    hip = getattr(a, "backend", None) == "hip"
    mntq = [k for k in DS4_MNTQ if ds4_mntq_published(k)]
    # the EXL3 quants where they run: NVIDIA V100 or newer (compute capability 7.0+), and AMD (experimental, as GLM's
    # EXL3 quants there) - a PC whose NVIDIA GPUs are all older is not offered them (nvidia-smi silent: offered, the
    # PC check says)
    try:
        ccs = [] if hip else [int(g["arch"]) for g in S.gpus()]
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError):  # noqa: BLE001 - no NVIDIA tools
        ccs = []
    exl3_ok = hip or not ccs or max(ccs) >= DS4_MIN_CC
    before = (prev.get("installer") or {}).get("ds4_quant")
    keys = mntq + list(DS4_ABL) + list(DS4_UD_LISTED) + [
        k for k in DS4_QUANTS if k not in DS4_MNTQ + DS4_ABL + DS4_UD_LISTED and (exl3_ok or k not in DS4_EXL3)
                                   and (k not in DS4_BY_HAND + DS4_UD or k == before)]   # (a chosen-by-hand one: only where it is installed)
    abl = ds4_abl_recommended(hip)
    default = before if before in keys else mntq[0] if mntq else DS4_DEFAULT_QUANT
    gb = {k: ds4_gguf_model(k)["download_gb"] for k in mntq + [k for k in DS4_ABL + DS4_UD if k in keys]}
    for k in DS4_ABL + ("mntq-xs",):   # (as the other entries: the whole download, Mantiq's n-gram tables with it)
        if k in gb:
            gb[k] += ds4_abl_engram_gb()
    gb.update({"gguf-q8": 508, "gguf-q4": 501, "exl3": 414})
    for k in ("gguf-q8", "gguf-q4") + DS4_UD:   # (unsloth's: its table shard left out, Mantiq's Q6_K tables instead)
        t = ds4_own_table(k)
        if t and k in keys:
            mk = ds4_gguf_model(k)
            gb[k] = mk["download_gb"] - mk["files"].get(t, 0) / 1e9 + ds4_abl_engram_gb()
    if "exl3-3.5" in keys:
        gb["exl3-3.5"] = ds4_model("exl3-3.5")["download_gb"]
    about = {"mntq-s": "Mantiq's quant: experts in 2-3 bits, the most of it in memory",
             "mntq-m": "Mantiq's quant: experts in 3.4 bits, closer to the original",
             "mntq-xs": "Mantiq's smallest quant: experts in ~1.6 bits, the whole model in a 128 GB PC's memory",
             "gguf-q8": ("unsloth's GGUF, the closest to the original model (DeepSeek's own formats: dense weights BF16, "
                         "experts MXFP4): KLD 0.047, 96.4% the same top token as the full-precision original (our scorer, "
                         "the same scale as the UD-IQ3_S and Mantiq-S numbers); about 306 GB of VRAM + RAM hold it, plus the "
                         "203 GB of n-gram tables (MXFP8) read from the SSD - not shareable with Mantiq's Q6_K tables"),
             "gguf-q4": "unsloth's GGUF: dense weights Q8_0 (less VRAM), experts MXFP4",
             "exl3": "LibertAIDAI's quant, with the DSpark drafter and the vision tower",
             "exl3-3.5": f"closer to the original, slower: ~{DS4_EXL3['exl3-3.5']['memory_gb']} GB of VRAM + RAM "
                         "hold it",
             "abliterated-128g": "orcarouter's model with its refusals removed: experts ~1.6 bits, ~114 GB of VRAM + "
                                 "RAM hold it; its 161 GB of n-gram tables are Mantiq's, shared with Mantiq's DeepSeek "
                                 "quants (downloaded once); a gated repo: your Hugging Face token",
             "abliterated-256g": "orcarouter's model with its refusals removed: experts 2.5-4.25 bits by layer (IQ2_S / "
                                 "IQ3_XXS / IQ3_S / MXFP4), ~236 GB of VRAM + RAM hold it; its 161 GB of n-gram tables are "
                                 "Mantiq's, shared with Mantiq's DeepSeek quants (downloaded once); a gated repo: your "
                                 "Hugging Face token"}
    for k in DS4_UD:   # (download_gguf.json's own words: the experts' and dense weights' types, the tables')
        q = ((read_json(DS4_GGUF_MANIFEST).get("quants") or {}).get(DS4_QUANTS[k]) or {})
        about[k] = f"unsloth's GGUF: {q.get('about', 'experts in 1.6-3.5 bits')}; ~{q.get('memory_gb', '?')} GB of VRAM + RAM hold it"
    about["gguf-iq1_m"] = ("unsloth's UD-IQ1_M: KLD 0.198 against the original, 90.3% the same top token (our scorer; "
                           "the same scale as the other KLD numbers here); about 140 GB of VRAM + RAM plus 110 GB of "
                           "n-gram tables (IQ4_NL, not shareable with Mantiq's Q6_K tables) read from the SSD; for PCs "
                           "with about 150 GB of VRAM + RAM")
    about["gguf-iq3_s"] = ("unsloth's UD-IQ3_S: close to Q8's quality (KLD 0.061 vs Q8's 0.047; Mantiq-S 0.119), about 262 GB of "
                           "VRAM + RAM plus the 161 GB n-gram tables read from the SSD; for PCs with about 270 GB or more of "
                           "VRAM + RAM - below that it reads experts from the disk and gets slow")
    label = {k: (Q.shown("deepseek", k, gb.get(k)), about[k]) for k in DS4_QUANTS}
    pick = choose(f"Which files of {DS4}?", ["The GGUFs run on any NVIDIA GPU from Volta (V100) on and on AMD, whatever "
                                             "the memory: the experts that do not", "fit in VRAM are read from RAM and "
                                             "the SSD. The EXL3 quants need a V100 or newer (AMD: experimental) and "
                                             "~230 / ~280 GB of VRAM + RAM:"],
                  [(label[k][0], "recommended" if k == keys[0] else
                    "abliterated: fits this PC" if k == abl else
                    "experimental on AMD" if hip and k in DS4_EXL3 else None, label[k][1]) for k in keys],
                  keys.index(default), a.yes or a.check)
    return keys[pick]


def ds4_memory_gb(quant: str) -> float:
    """The VRAM + RAM that hold DeepSeek in these files, the context aside: the EXL3 quants' (DS4_EXL3); a Mantiq
    quant's "memory_gb" (download_gguf.json: its files but the Engram tables, which stay on the SSD, and its drafter);
    else the GGUF's files (unsloth's); DS4_MEMORY_GB when the manifest lists none."""
    if quant in DS4_EXL3:
        return float(DS4_EXL3[quant]["memory_gb"])
    man = read_json(DS4_GGUF_MANIFEST)
    q = ((man.get("mntq") if quant in DS4_MNTQ else man.get("abliterated") if quant in DS4_ABL else man) or {}).get(
        "quants", {}).get(DS4_QUANTS.get(quant)) or {}
    if q.get("memory_gb"):
        return float(q["memory_gb"])
    return sum(v[0] for v in (q.get("files") or {}).values()) / 1e9 or float(DS4_MEMORY_GB)


def ds4_abl_recommended(hip: bool = False) -> str:
    """The orcarouter version this PC's VRAM + RAM hold (as MiniMax's XS / S): the larger that fits, else the smaller."""
    total, _ = mem_gb()
    try:
        vram = sum(g["vram_gb"] for g in (S.amd_gpus() if hip else S.gpus()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError):  # noqa: BLE001 - no GPU tools
        vram = 0.0
    fit = [k for k in DS4_ABL if vram + total >= ds4_memory_gb(k)]
    return max(fit, key=ds4_memory_gb) if fit else min(DS4_ABL, key=ds4_memory_gb)


def ds4_tier_files(my: dict, tier: str) -> dict:
    """A Mantiq quant's files in the manifest, with its Q6_K n-gram table shards ("tables": the pair Mantiq-XS shares with
    Mantiq-S, not among its own model files)."""
    q = (my.get("quants") or {}).get(tier) or {}
    return {**(q.get("files") or {}), **(q.get("tables") or {})}


def ds4_table_homes(models: Path, d: Path | None = None) -> list:
    """Folders where a whole copy of Mantiq's Q6_K tables may be on this PC: each Mantiq quant's own folder (as published),
    and the Engram-Q6_K folders the setups make (Mantiq's, orcarouter's, unsloth's)."""
    man = read_json(DS4_GGUF_MANIFEST)
    eg = (man.get("abliterated") or {}).get("engram") or {}
    f = eg.get("folder", "Engram-Q6_K")
    homes = [models / f"{DS4}-Mantiq-GGUF" / t for t in (eg.get("from") or {})]
    homes += [models / g / f for g in (f"{DS4}-Mantiq-GGUF", f"{DS4}-abliterated-GGUF", f"{DS4}-GGUF")]
    return homes


def ds4_trim_files(m: dict, names: list) -> dict:
    """m without the files in names (their sizes and sha256 too, the download smaller by them)."""
    files = {k: v for k, v in m["files"].items() if k not in names}
    return dict(m, files=files, sha256={k: v for k, v in m["sha256"].items() if k in files},
                download_gb=sum(files.values()) / 1e9)


def ds4_own_table(quant: str) -> str | None:
    """The shard of a unsloth GGUF that holds only the n-gram tables (download_gguf.json's "table"): left out, Mantiq's
    Q6_K tables are read instead (every DeepSeek quant takes them from Mantiq's repo)."""
    q = ((read_json(DS4_GGUF_MANIFEST).get("quants") or {}).get(DS4_QUANTS.get(quant, "")) or {})
    return Path(q["table"]).name if q.get("table") else None


def ds4_abl_engram_gb() -> float:
    """GB of Mantiq's Q6_K n-gram tables an orcarouter version reads (the pair the setup downloads when none is there)."""
    man = read_json(DS4_GGUF_MANIFEST)
    eg = (man.get("abliterated") or {}).get("engram") or {}
    tier = eg.get("download", "Mantiq-XS")
    files = ds4_tier_files(man.get("mntq") or {}, tier)
    return sum(files[n][0] for n in (eg.get("from") or {}).get(tier, []) if n in files) / 1e9


def ds4_abl_engram_there(d: Path, models: Path) -> bool:
    """Whether a copy of Mantiq's Q6_K n-gram tables is there for a quant in d - in its Engram-Q6_K folder, or anywhere a
    Mantiq setup keeps them in <models> on the same drive (linked, not downloaded) - by the files' sizes."""
    man = read_json(DS4_GGUF_MANIFEST)
    eg, my = (man.get("abliterated") or {}).get("engram") or {}, man.get("mntq") or {}
    e = d.parent / eg.get("folder", "Engram-Q6_K")
    try:
        dev = os.stat(existing(d)).st_dev
    except OSError:
        dev = None
    for tier, names in (eg.get("from") or {}).items():
        files = {Path(n).name: ds4_tier_files(my, tier)[n][0] for n in names}
        for where in [e] + ds4_table_homes(models):
            try:
                if all((where / f).stat().st_size == n for f, n in files.items()) and \
                        (where == e or os.stat(where).st_dev == dev):
                    return True
            except OSError:
                continue
    return False


def ds4_abl_engram_step(a, d: Path, models: Path) -> Path | None:
    """Mantiq's Q6_K Engram tables for a quant whose own table shard is left out (orcarouter's, unsloth's, Mantiq-XS's: all
    take them from Mantiq's repo): in
    <d's parent>/Engram-Q6_K, shared by both versions - there already (either Mantiq quant's pair of shards, whole and as
    published), else hard-linked from a Mantiq quant set up in <models> on the same drive (no second copy), else downloaded
    from Mantiq's repo (Mantiq-XS's pair).  The folder, or None when nothing was downloaded."""
    man = read_json(DS4_GGUF_MANIFEST)
    eg, my = (man.get("abliterated") or {}).get("engram") or {}, man.get("mntq") or {}
    if not eg.get("from"):
        fail(f"{DS4_GGUF_MANIFEST} is missing or damaged", "restore it (git checkout tools/ds4/download_gguf.json)")
    e = d.parent / eg.get("folder", "Engram-Q6_K")
    pairs = {t: {Path(n).name: ds4_tier_files(my, t)[n] for n in names} for t, names in eg["from"].items()}

    def whole(where: Path, files: dict) -> bool:
        return all((where / f).is_file() and (where / f).stat().st_size == v[0] for f, v in files.items())

    def checked(files: dict) -> bool:
        return all(sha256_checked(e / f, v[1]) for f, v in files.items())

    for _tier, files in pairs.items():
        if whole(e, files):
            if not checked(files):
                fail(f"{e}: the Engram tables do not match their published sha256", "delete them and run the setup again")
            ok(f"the n-gram (Engram) tables: Mantiq's Q6_K, {e} ({sum(v[0] for v in files.values()) / 1e9:.1f} GB)")
            return e
    for _tier, files in pairs.items():   # (a Mantiq quant of DeepSeek beside it: its own pair, linked)
        src = next((h for h in ds4_table_homes(models) if h != e and whole(h, files)), None)
        if src is None:
            continue
        try:
            e.mkdir(parents=True, exist_ok=True)
            for f in files:
                if not (e / f).exists():
                    os.link(src / f, e / f)
        except OSError as x:
            warn(f"the Engram tables of {src} could not be linked into {e} ({x}): downloaded instead")
            break
        book, theirs = read_json(e / VERIFIED), read_json(src / VERIFIED)   # (the same files: checked there once)
        for f in files:
            if f in theirs and theirs[f].get("size") == (e / f).stat().st_size:
                book[f] = theirs[f]
        try:
            atomic_write_json((e / VERIFIED), book)
        except OSError:
            pass
        if not checked(files):
            fail(f"{src}: the Engram tables do not match their published sha256", "delete them and run the setup again")
        ok(f"the n-gram (Engram) tables: Mantiq's Q6_K, linked from {src} (no second copy) into {e}")
        return e
    tier = eg.get("download", "Mantiq-XS")
    files = pairs[tier]
    m = {"about": f"Mantiq's Q6_K n-gram (Engram) tables (DeepSeek's released ones; the two {tier} shards that hold them), "
                  "read instead of orcarouter's own IQ4_NL table - one copy for both orcarouter versions",
         "format": "ds4-engram", "repo": my["repo"], "revision": my["revision"], "folder": tier,
         "files": {f: v[0] for f, v in files.items()}, "sha256": {f: v[1] for f, v in files.items()},
         "download_gb": sum(v[0] for v in files.values()) / 1e9}
    shards = [e / f for f in files]
    if any(file_incomplete(m, s) for s in shards) and not offer_download(a, "the n-gram tables", e, shards, m):
        return None
    if not checked(files):
        fail(f"{e}: the Engram tables do not match their published sha256", "delete them and run the setup again")
    ok(f"the n-gram (Engram) tables: Mantiq's Q6_K, {e}")
    return e


def ds4_shared_tables(quant: str, d: Path, models: Path, m: dict) -> dict | None:
    """One copy of the Q6_K n-gram (Engram) tables for unsloth's UD-IQ3_S and Mantiq's quants, whichever is on the disk
    first (download_gguf.json: unsloth's table shard holds the same bytes as Mantiq's pair of shards, compared in full;
    "tables_as_mntq").  Only when the other side's files are whole, by size AND sha256 (never assumed): a UD quant is
    then set up without its table shard (the Mantiq pair is read), a Mantiq quant without its pair (unsloth's shard is
    read).  None: nothing to share.  Else {"model": m without the files left out, "without": their names, "src":
    {name: path} of the copy to read, "folder": where the pack reads it from, "what": a sentence for the user}."""
    man = read_json(DS4_GGUF_MANIFEST)
    pairs = {t: [Path(n).name for n in names] for t, names in ((man.get("abliterated") or {}).get("engram") or {})
             .get("from", {}).items()}
    uds = {k: v for k, v in (man.get("quants") or {}).items() if v.get("tables_as_mntq")}

    told = []

    def whole(path: Path, size: int, sha: str) -> bool:
        try:
            if path.is_file() and path.stat().st_size == size and not told:
                told.append(1)
                say("  The other model's n-gram (Engram) tables are on this disk: checking they are the same bytes "
                    "(sha256, read once - a few minutes), so that there is one copy of them ...")
            return path.is_file() and path.stat().st_size == size and sha256_checked(path, sha)
        except OSError:
            return False

    def trimmed(names: list) -> dict:
        files = {k: v for k, v in m["files"].items() if k not in names}
        return dict(m, files=files, sha256={k: v for k, v in m["sha256"].items() if k in files},
                    download_gb=sum(files.values()) / 1e9)
    mine = DS4_QUANTS[quant]
    if mine in uds:                                      # unsloth's quant, Mantiq's pair there?
        table = Path(uds[mine]["table"]).name
        if table not in m["files"] or not pairs:
            return None
        for tier, names in pairs.items():
            q = ds4_tier_files(man.get("mntq") or {}, tier)
            full = {Path(n).name: v for n, v in q.items() if Path(n).name in names}
            for where in (models / f"{DS4}-Mantiq-GGUF" / tier, d.parent / "Engram-Q6_K"):   # (Mantiq's folder first: its
                # files were checked there, a rerun does not read the 161 GB again through the link)
                if len(full) == len(names) and all(whole(where / n, v[0], v[1]) for n, v in full.items()):
                    return {"model": trimmed([table]), "without": [table], "src": {n: where / n for n in full},
                            "folder": d.parent / "Engram-Q6_K",
                            "what": f"Mantiq's Q6_K n-gram tables ({tier}'s pair of shards, {where}) are read for "
                                    f"{mine}'s too: its own table shard ({table}) is left out"}
        return None
    tier = mine                                          # a Mantiq quant, unsloth's shard there?
    names = pairs.get(tier)
    if not names or not all(n in m["files"] for n in names):
        return None
    if all(whole(d / n, m["files"][n], m["sha256"][n]) for n in names):
        return None                                      # (its own pair is there already)
    for other, onames in pairs.items():                  # the other Mantiq quant's pair (or the shared Engram-Q6_K copy), #776
        if other == tier:
            continue
        q = ds4_tier_files(man.get("mntq") or {}, other)
        full = {Path(n).name: v for n, v in q.items() if Path(n).name in onames}
        for where in (models / f"{DS4}-Mantiq-GGUF" / other, d.parent / "Engram-Q6_K"):
            if len(full) == len(onames) and all(whole(where / n, v[0], v[1]) for n, v in full.items()):
                return {"model": trimmed(names), "without": names, "src": {n: where / n for n in full},
                        "folder": d.parent / "Engram-Q6_K",
                        "what": f"Mantiq's Q6_K n-gram tables ({other}'s pair of shards, {where}) are read for {tier} too: "
                                f"its own pair is left out"}
    for ud, v in uds.items():
        table = Path(v["table"]).name
        want = {Path(n).name: x for n, x in v["files"].items()}[table]
        where = models / f"{DS4}-GGUF" / ud
        if whole(where / table, want[0], want[1]):
            return {"model": trimmed(names), "without": names, "src": {table: where / table},
                    "folder": d.parent / "Engram-UD-Q6_K",
                    "what": f"unsloth's {ud} table shard ({where / table}) holds the same Q6_K n-gram tables as "
                            f"{tier}'s pair of shards: read for {tier} too, the pair is left out"}
    return None


def share_file(src: Path, dst: Path) -> str:
    """dst as src's one copy: already there, else a hard link (same disk), else a symbolic link, else a copy.  Returns
    which ("there", "hard link", "symbolic link" or "copy")."""
    if dst.exists() or dst.is_symlink():
        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            return "there"
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        return "hard link"
    except OSError:
        pass
    try:
        os.symlink(src.resolve(), dst)
        return "symbolic link"
    except OSError:
        pass
    need = src.stat().st_size / 1e9
    if shutil.disk_usage(dst.parent).free / 1e9 < need + 3:
        fail(f"not enough free space in {dst.parent} to copy {src.name} ({need:.0f} GB): it could not be linked",
             "free some space, or put the models on one drive (--models-dir)")
    shutil.copy2(src, dst)
    return "copy"


def ds4_share_step(plan: dict) -> Path:
    """Puts the shared tables where the pack reads them (plan["folder"]) and says what was done."""
    how = {share_file(p, plan["folder"] / n) for n, p in plan["src"].items()}
    ok(f"the n-gram (Engram) tables: {plan['what']}; {'/'.join(sorted(how))} into {plan['folder']}"
       + ("" if "copy" in how else " (no second copy of the 161 GB)"))
    return plan["folder"]


def ds4_kv_gb(ctx: int, gpus: int = 1) -> float:
    """GB of VRAM the context's caches take, on all the GPUs together (each holds its layers' caches, every member of
    a tensor-parallel group the group's: counted on each GPU - the upper bound)."""
    return ctx * DS4_KV_BYTES * max(1, gpus) / 2**30


def ds4_recommended_context(vram: float, ram: float, need: float, gpus: int = 1, parallel: int = 1) -> int:
    """The context the setup recommends on this PC, as MiniMax's (mm3_recommended_context): the largest from
    DS4_DEFAULT_CONTEXT up to DS4_RECOMMENDED_CONTEXT (256K) whose caches fit in what VRAM + RAM hold beyond the
    model's files (need: ds4_memory_gb) - else DS4_DEFAULT_CONTEXT (64K), also when the RAM could not be read: a PC
    that reads experts from the SSD reads a long prompt slowly.  parallel: --parallel's conversations, each a whole
    context's caches - the memory is shared among them (and below 64K for several, the largest that fits)."""
    if ram <= 0:
        return DS4_DEFAULT_CONTEXT
    spare = vram + ram - need
    n = max(1, int(parallel or 1))
    lo = DS4_DEFAULT_CONTEXT if n == 1 else DS4_CONTEXTS[0]
    fits = [c for c in DS4_CONTEXTS if lo <= c <= DS4_RECOMMENDED_CONTEXT and n * ds4_kv_gb(c, gpus) <= spare]
    return max(fits) if fits else (DS4_DEFAULT_CONTEXT if n == 1 else DS4_CONTEXTS[0])


def ds4_model(quant: str = "exl3") -> dict:
    """The DeepSeek download as a MODELS entry (offer_download's form): every file, its size, sha256 and repo."""
    q = DS4_EXL3[quant]
    man = read_json(q["manifest"])
    eg = man.get("engram") or {}
    if not man.get("files") or not eg.get("files"):
        fail(f"{q['manifest']} is missing or damaged", f"restore it (git checkout tools/ds4/{q['manifest'].name})")
    both = {**man["files"], **eg["files"]}
    return {"about": f"{DS4} in LibertAIDAI's EXL3 quant at {q['bits']} bits per weight (with its DSpark drafter and "
                     "vision tower), and the two Engram tables of DeepSeek's base repo", "format": "ds4",
            "repo": man["repo"], "revision": man["revision"], "folder": "",
            "files": {k: v[0] for k, v in both.items()}, "sha256": {k: v[1] for k, v in both.items()},
            "sources": {k: (eg["repo"], eg["revision"]) for k in eg["files"]},
            "source_folders": {k: eg["folder"] for k in eg["files"]} if eg.get("folder") else {},
            "download_gb": sum(v[0] for v in both.values()) / 1e9}


def ds4_shards(d: Path) -> list:
    """The files a DeepSeek pack indexes (the EXL3 shards and the Engram tables, or a GGUF's shards)."""
    return sorted(p for p in d.glob("*.safetensors")) or sorted(p for p in d.glob("*.gguf"))


def ds4_dir(a, models: Path, prev: dict, quant: str = "exl3") -> Path:
    """The model's folder: --model-dir, else the folder of the DeepSeek setup before when it holds the same files
    (its pack is inside it), else <models folder>/DeepSeek-V4.1-Flash-1017 (a GGUF: .../DeepSeek-V4.1-Flash-1017-GGUF/
    <its folder>)."""
    if a.model_dir:
        return Path(a.model_dir).expanduser().resolve()
    args = prev.get("args") or []
    if "--pack" in args[:-1] and (prev.get("installer") or {}).get("ds4_quant", "exl3") == quant:
        d = Path(args[args.index("--pack") + 1]).parent
        if (d / "config.json").exists() or (quant not in DS4_EXL3 and ds4_shards(d)):
            return d
    if quant in DS4_EXL3:
        return models / DS4_EXL3[quant]["dir"]
    return models / (f"{DS4}-abliterated-GGUF" if quant in DS4_ABL else f"{DS4}-GGUF") / DS4_QUANTS[quant]


def ds4_link_engram(d: Path, m: dict, models: Path, prev: dict):
    """The Engram tables are the same for every EXL3 quant: missing in d but whole in another DeepSeek folder (the
    other quant's folder, the configs' model folders), hard-linked from it - no second download, no second copy on the
    disk - with its sha256 record.  Anything else (another drive: no hard link) leaves them to the download."""
    dirs = [models / q["dir"] for q in DS4_EXL3.values()] + [Path(p) for p in
            [((read_json(c).get("installer") or {}).get("model_dir")) for c in configs()] + [(prev.get("installer") or
            {}).get("model_dir")] if p]
    for name in (m.get("sources") or {}):
        dst = d / name
        if dst.exists():
            continue
        for o in dict.fromkeys(x.resolve() for x in dirs if x.exists()):
            src = o / name
            if o == d.resolve() or not src.exists() or src.stat().st_size != m["files"][name]:
                continue
            try:
                d.mkdir(parents=True, exist_ok=True)
                os.link(src, dst)
            except OSError:
                continue
            seen = read_json(o / VERIFIED).get(name)
            if seen:   # (a hard link: the same size and time - its check still holds)
                book = read_json(d / VERIFIED)
                book[name] = seen
                try:
                    atomic_write_json((d / VERIFIED), book)
                except OSError:
                    pass
            ok(f"{name}: linked from {o} (the same Engram table for every quant)")
            break


def ds4_model_step(a, d: Path, m: dict, announce: bool = True):
    """The model's files in d (downloaded when they are not there): their list, or None when nothing was
    downloaded.  announce=False: the step heading was printed already."""
    if announce:
        step(5, f"the model ({DS4})")
    files = [d / n for n in m["files"]]
    if any(file_incomplete(m, f) for f in files) and not offer_download(a, DS4, d, files, m):
        return None
    if m.get("format") == "ds4-gguf":
        ok(f"{DS4} ({m['folder']}): {len(files)} files, {sum(f.stat().st_size for f in files) / 1e9:.1f} GB in {d}" +
           (" - an earlier layout of its files, used as it is" if m.get("layout") == "earlier" else ""))
        if m.get("engram"):
            eg = sorted(m["engram"].glob("*.gguf"))
            ok(f"the Engram tables: {m['engram']} ({sum(f.stat().st_size for f in eg) / 1e9:.1f} GB, unsloth's MXFP8 "
               "shard of them from an earlier setup)")
        if rotational(d):
            warn(f"{d} is on a spinning hard disk: the engine reads experts and the Engram tables from it while it "
                 "answers - use an NVMe SSD (--models-dir)")
        return files
    conf = read_json(d / "config.json")
    method = (conf.get("quantization_config") or {}).get("quant_method")
    if conf.get("model_type") != "deepseek_v41" or method != "exl3":
        fail(f"{d / 'config.json'}: a {conf.get('model_type')!r} model quantized as {method!r}, not {DS4} in EXL3 "
             "(deepseek_v41, exl3)")
    ok(f"{DS4}: {len(files)} files, {sum(f.stat().st_size for f in files) / 1e9:.1f} GB in {d}")
    if rotational(d):
        warn(f"{d} is on a spinning hard disk: the engine reads the Engram tables from it for every token - use an "
             "NVMe SSD (--models-dir)")
    return files


def ds4_pack_step(a, d: Path, gguf: bool = False, announce: bool = True, engram: Path | None = None,
                  files: list | None = None, drafter: Path | None = None, without: list | None = None) -> Path:
    """tools/ds4/pack.py's pack in <model>/mntq-ds4: the geometry, where every tensor sits in the safetensors (read
    in place), the Engram hash tables and the tokenizer - built again when its tools or the model's files changed, or
    (a GGUF) when the drafter or the vision tower arrived after it.  announce=False: no step heading (step 7 adds the
    vision tower it just made).  files: a GGUF's shards (default: every .gguf in d; the folder may also hold an
    earlier layout's).  engram: the folder of the Engram tables v1.1.16's Mantiq-S leaves out (ds4_earlier's) - a pack of
    other files is built again."""
    if announce:
        step(6, "the pack (the engine's index of the model files)")
    pack = d / "mntq-ds4"
    tools = S.source_hash(DS4_GGUF_PACK_TOOLS if gguf else DS4_PACK_TOOLS)
    need = ("ds4.txt", "tensors.txt", "engram.bin", "tokenizer/vocab.json", "tokenizer/chat_template.jinja")
    shards = list(files) if gguf and files else ds4_shards(d)
    if gguf and engram is not None:                    # (v1.1.16's Mantiq-S: its Engram tables are beside it)
        shards += sorted(engram.glob("*.gguf"))
    drafter_new = gguf and (drafter or d.parent / "dspark" / "dspark.json").is_file() and not CDS.has_drafter(
        {"args": ["--pack", str(pack)]})               # (the drafter arrived after the pack was built)
    vision_new = gguf and (ds4_vision_dir(d) / "vision.json").is_file() and not ds4_pack_has_vision(pack)
    if not a.repack and read_json(pack / PACK_SOURCES).get("tools") == tools and not drafter_new and \
            not vision_new and all((pack / f).exists() for f in need) and pack_stale(pack, shards) is None:
        ok(f"pack already built: {pack}")
        return pack
    if not os.access(d, os.W_OK):
        fail(f"{d} is not writable: the pack is written inside the model's folder")
    say(f"  Indexing every tensor of the {'GGUF' if gguf else 'safetensors'} (the weights stay where they are), the "
        "Engram hash tables and the")
    say("  tokenizer (about a minute) ...")
    run([sys.executable, str(ROOT / "tools" / "ds4" / ("pack_gguf.py" if gguf else "pack.py")), "--model", str(d),
         "--out", str(pack)] + (["--vision", str(ds4_vision_dir(d))] if gguf else []) +
        (["--engram", str(engram)] if gguf and engram is not None else []) +
        (["--drafter", str(drafter)] if gguf and drafter is not None else []) +
        (["--shards"] + [Path(f).name for f in files] if gguf and files else []) +
        (["--without"] + list(without) if gguf and without else []))
    missing = [f for f in need if not (pack / f).exists()]
    if missing:
        fail(f"the pack builder did not write {pack / missing[0]}", "the reason is in the messages above")
    stamp_pack(pack, shards)
    rec = read_json(pack / PACK_SOURCES)
    rec["tools"] = tools
    atomic_write_json((pack / PACK_SOURCES), rec)
    ok(f"pack: {pack}")
    return pack


def mm3_kv_format(args: list) -> str:
    """The KV cache's format a mntq-mm3 config runs with: its --kv-cache, else the engine's default."""
    return args[args.index("--kv-cache") + 1] if "--kv-cache" in args[:-1] else MM3_KV_FORMAT


def mm3_kv_gb(ctx: int, fmt: str) -> float:
    """GB of pinned RAM the KV cache takes at a context (KV streaming: every position in RAM)."""
    k, _, v = fmt.partition(",")

    def half(x):
        return MM3_KV_BYTES.get(x, MM3_KV_BYTES["bf16"]) / 2

    return ctx * (half(k) + half(v or k)) / 2**30


def mm3_kv_vram_gb(ctx: int, fmt: str) -> float:
    """GB of VRAM the KV cache takes at a context with KV streaming: the ring of the newest positions, the index keys."""
    return mm3_kv_gb(min(ctx, MM3_KV_RING), fmt) + ctx * MM3_INDEX_BYTES / 2**30


def mm3_context_limit(ctx: int, vram: float, ram: float, fmt: str, need: float = MM3_MEMORY_GB,
                      apu: str | None = None) -> str | None:
    """Why a context's KV cache (streamed: all of it pinned in RAM, a ring and the index keys in VRAM) would cost speed
    on this PC, None when it does not: "ram" - the pinned cache does not fit in the RAM the model leaves (a VRAM that has
    room beyond the model does not hold it: the cache is in RAM); "shared" - a Windows APU, the cache past what Windows
    maps for the GPU (MM3_WIN_APU_KV_SHARE of the RAM); "vram" - what the context adds in VRAM pushes experts out of it
    beyond the share Qwen's context keeps (12% of the VRAM, 6% when VRAM + RAM do not hold the model; not on a Linux
    APU, where the GPU's memory is the RAM)."""
    kv = mm3_kv_gb(ctx, fmt)
    if kv > ram - max(0.0, need - vram):
        return "ram"
    if apu == "win" and kv > MM3_WIN_APU_KV_SHARE * ram:
        return "shared"
    grown = mm3_kv_vram_gb(ctx, fmt) - mm3_kv_vram_gb(MM3_CONTEXTS[0], fmt)
    if apu != "linux" and need + mm3_kv_vram_gb(ctx, fmt) > vram and \
            grown > (0.06 if vram + ram < need else 0.12) * vram:
        return "vram"
    return None


def mm3_recommended_context(vram: float, ram: float, fmt: str, need: float = MM3_MEMORY_GB, parallel: int = 1,
                            apu: str | None = None) -> int:
    """The context the setup recommends on this PC: the largest (up to MM3_TESTED_CONTEXT) whose KV cache costs no
    speed here (mm3_context_limit: it fits in the RAM the model leaves - need: MM3_MEMORY_GB, a GGUF quant's own -, on a
    Windows APU in what Windows maps for the GPU, and pushes no more experts out of VRAM than Qwen's) - else the
    smallest; MM3_DEFAULT_CONTEXT when the RAM could not be read.  parallel: --parallel's conversations (above 1: no KV
    streaming - each conversation's whole cache in VRAM, MM3_PARALLEL_VRAM_SHARE).  apu: apu_kind(the GPUs)."""
    n = max(1, int(parallel or 1))
    if n > 1:
        fits = [c for c in MM3_CONTEXTS if c <= MM3_TESTED_CONTEXT and n * mm3_kv_gb(c, fmt) <= vram * MM3_PARALLEL_VRAM_SHARE]
        return max(fits) if fits else MM3_CONTEXTS[0]
    if ram <= 0:
        return MM3_DEFAULT_CONTEXT
    fits = [c for c in MM3_CONTEXTS if c <= MM3_TESTED_CONTEXT and mm3_context_limit(c, vram, ram, fmt, need, apu) is None]
    return max(fits) if fits else MM3_CONTEXTS[0]


def mm3_context_notes(ctx: int, vram: float, ram: float, fmt: str, need: float = MM3_MEMORY_GB,
                      parallel: int = 1, apu: str | None = None) -> None:
    """What a context costs here, and the warnings (as the dashboard's): past what was run end to end, a cache that
    costs speed here (mm3_context_limit).  With --parallel above 1 the caches are in VRAM, a whole context each."""
    n = max(1, int(parallel or 1))
    kv = mm3_kv_gb(ctx, fmt)
    why = mm3_context_limit(ctx, vram, ram, fmt, need, apu) if n == 1 and ram > 0 else None
    rec = context_label(mm3_recommended_context(vram, ram, fmt, need, n, apu))
    if n > 1:
        ok(f"{n} conversations at once (--parallel): each its own KV cache of about {kv:.1f} GB ({fmt.upper()}), "
           f"{n * kv:.1f} GB of VRAM in all - no KV streaming and no DSpark while it is above 1")
    else:
        ok(f"the context's KV cache: about {kv:.0f} GB of pinned RAM ({fmt.upper()}), its newest 32K positions in VRAM too")
    if ctx > MM3_TESTED_CONTEXT:
        warn(f"past {context_label(MM3_TESTED_CONTEXT)} the engine has not been run end to end yet, and a prompt that "
             "long reads slowly - tell us how it goes")
    if n > 1:
        if n * kv > vram * MM3_PARALLEL_VRAM_SHARE:
            warn(f"{vram:.0f} GB of VRAM: {n} caches of a {context_label(ctx)} context leave fewer experts in VRAM "
                 "(answers slower), and the engine shortens the context where they do not fit - "
                 f"{rec} fits this PC for {n}")
    elif why == "ram":
        warn(f"{vram:.0f} GB of VRAM and {ram:.0f} GB of RAM: with a {context_label(ctx)} context's cache, fewer "
             f"experts stay in RAM (answers slower) and the engine may not start - {rec} fits this PC")
    elif why == "shared":
        warn(f"{ram:.0f} GB of RAM beside the GPU's {vram:.0f} GB: a {context_label(ctx)} context's {kv:.0f} GB cache "
             "fills the RAM Windows lets the GPU use (answers slower) - "
             f"{rec} fits this PC")
    elif why == "vram":
        warn(f"{vram:.0f} GB of VRAM: a {context_label(ctx)} context's index keys "
             f"({mm3_kv_vram_gb(ctx, fmt):.1f} GB in VRAM) leave fewer experts there (answers slower) - {rec} "
             "keeps more of them")


def mm3_models() -> tuple:
    """The MiniMax download as MODELS entries (offer_download's form): the model's files, and its DSpark draft's (in
    the repo's dspark/ folder, so a folder of its own beside them)."""
    man = read_json(MM3_MANIFEST)
    if not man.get("files") or not (man.get("dspark") or {}).get("files"):
        fail(f"{MM3_MANIFEST} is missing or damaged", "restore it (git checkout tools/mm3/download.json)")

    def entry(files: dict, folder: str, about: str) -> dict:
        return {"about": about, "format": "mm3", "repo": man["repo"], "revision": man["revision"], "folder": folder,
                "files": {k: v[0] for k, v in files.items()}, "sha256": {k: v[1] for k, v in files.items()},
                "download_gb": sum(v[0] for v in files.values()) / 1e9}
    return (entry(man["files"], "", f"{MM3} in Mia-AiLab's EXL3 quant at 3.5 bits per weight (EAQ v1), with its "
                                    "vision tower"),
            entry(man["dspark"]["files"], man["dspark"]["folder"], f"{MM3}'s DSpark draft (speculative decoding)"))


def mm3_gguf_entry(quant: str) -> dict:
    """Mantiq's GGUF quant of MiniMax (download_gguf.json) as a MODELS entry (offer_download's form): its shards and the
    dense layers' indexers file, their sizes and sha256 (empty until published), the repo's folder (the tier's:
    Mantiq-XS), the VRAM + RAM that hold it (memory_gb), and "earlier_names": the names its files had before, in the same
    order."""
    man = read_json(MM3_GGUF_MANIFEST)
    q = (man.get("quants") or {}).get(MM3_QUANTS[quant]) or {}
    if not q.get("files"):
        fail(f"{MM3_GGUF_MANIFEST} is missing or damaged", "restore it (git checkout tools/mm3/download_gguf.json)")
    files = {Path(k).name: v for k, v in q["files"].items()}
    folder = Path(next(iter(q["files"]))).parent.as_posix()
    return {"about": f"Mantiq's quant of {MM3} ({q.get('about', 'GGUF')})", "format": "mm3-gguf",
            "repo": man["repo"], "revision": man.get("revision") or "", "folder": "" if folder == "." else folder,
            "files": {k: v[0] for k, v in files.items()}, "sha256": {k: v[1] for k, v in files.items()},
            "download_gb": sum(v[0] for v in files.values()) / 1e9, "memory_gb": q.get("memory_gb", MM3_MEMORY_GB),
            "earlier_names": list(q.get("was") or [])}   # (not "was": GLM's name patterns, old_names)


def mm3_gguf_published(quant: str) -> bool:
    """Whether Mantiq's quant has been uploaded: download_gguf.json names the commit and every file's sha256."""
    m = mm3_gguf_entry(quant)
    return bool(m["revision"]) and all(m["sha256"].values())


def mm3_memory_gb(quant: str, own: Path | None = None) -> float:
    """The VRAM + RAM that hold MiniMax in these files (the KV cache aside).  A folder of your own (mm3_own_dir): the
    pinned quant's headroom (MM3_MEMORY_GB less its download) on top of the folder's size."""
    if own is not None:
        size = sum(f.stat().st_size for f in own.rglob("*.safetensors")) / 1e9
        return size + max(MM3_MEMORY_GB - mm3_models()[0]["download_gb"], 0.0)
    return MM3_MEMORY_GB if quant == "exl3" else float(mm3_gguf_entry(quant)["memory_gb"])


def choose_mm3_quant(a, prev: dict) -> str:
    """--mm3-quant, else the one set up before, else asked among those this PC runs: Mantiq's GGUF quants once published
    and the EXL3 quant (on AMD: experimental) - by this PC's memory the one recommended."""
    if getattr(a, "mm3_quant", None):
        return a.mm3_quant
    if mm3_own_dir(a, "exl3") is not None:            # --model-dir names an EXL3 folder of your own: its files are the quant
        return "exl3"
    hip = getattr(a, "backend", None) == "hip"
    ggufs = [k for k in ("gguf-xs", "gguf-s") if mm3_gguf_published(k)]
    keys = ["exl3"] + ggufs
    before = (prev.get("installer") or {}).get("mm3_quant")
    total, _ = mem_gb()
    try:
        vram = sum(g["vram_gb"] for g in (S.amd_gpus() if hip else S.gpus()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError):  # noqa: BLE001 - no NVIDIA tools
        vram = 0.0
    have = vram + total
    fit = [k for k in keys if have >= mm3_memory_gb(k)]
    rec = "exl3" if "exl3" in fit else max(fit, key=mm3_memory_gb) if fit else min(keys, key=mm3_memory_gb)
    if len(keys) == 1:
        return keys[0]
    gb = {k: mm3_models()[0]["download_gb"] if k == "exl3" else mm3_gguf_entry(k)["download_gb"] for k in keys}
    about = {"exl3": f"Mia-AiLab's quant: pictures and DSpark drafting; ~{MM3_MEMORY_GB} GB of VRAM + RAM" + ("; experimental on AMD" if hip else ""),
             "gguf-xs": "Mantiq's quant: experts in ~1.6 bits, the whole model in a 128 GB PC's memory",
             "gguf-s": "Mantiq's quant: experts in ~2.1 bits"}
    pics = "; pictures and DSpark drafting (their files, ~4 GB, beside it)"
    label = {k: (Q.shown("minimax", k, gb[k]), about[k] + ("" if k == "exl3" else pics)) for k in keys}
    order = sorted(keys, key=lambda k: k != rec)
    default = before if before in order else rec
    pick = choose(f"Which files of {MM3}?", ["Mantiq's GGUF quants run on NVIDIA from V100 on and on AMD; the EXL3 quant "
                                             "on NVIDIA (on AMD: experimental):"],
                  [(label[k][0], "recommended" if k == rec else None, label[k][1]) for k in order],
                  order.index(default), a.yes or a.check)
    return order[pick]


def mm3_dir(a, models: Path, prev: dict, quant: str = "exl3") -> Path:
    """The model's folder: --model-dir, else the folder of the MiniMax setup before when it holds the same quant (its
    pack is inside it), else <models folder>/MiniMax-M3.1-Flash-EXL3-3.5bpw (a GGUF: <models folder>/<its name>)."""
    if a.model_dir:
        return Path(a.model_dir).expanduser().resolve()
    args = prev.get("args") or []
    inst = prev.get("installer") or {}
    if "--pack" in args[:-1] and inst.get("mm3_quant", "exl3") == quant and not inst.get("own"):   # (not a folder of your own)
        d = Path(args[args.index("--pack") + 1]).parent
        if (d / "config.json").exists() or (quant != "exl3" and any(d.glob("*.gguf"))):
            return d
    return models / (MM3_DIR if quant == "exl3" else MM3_QUANTS[quant])


def mm3_gguf_model_step(a, d: Path, quant: str) -> list | None:
    """Mantiq's GGUF quant's files in d (downloaded once published, when they are not there): the files, or None when
    nothing was downloaded.  Before it is published: the files already in d (--model-dir), by their sizes.  Files
    under the names they had before (the manifest's "was": made before the naming scheme), whole, are used as they
    are."""
    name = Q.shown("minimax", quant)
    step(5, f"the model ({name})")
    m = mm3_gguf_entry(quant)
    files = [d / n for n in m["files"]]
    missing = [f for f in files if file_incomplete(m, f)]
    old = [d / n for n in m["earlier_names"]]
    if missing and len(old) == len(files) and all(o.is_file() and o.stat().st_size == size
                                                  for o, size in zip(old, m["files"].values(), strict=False)):
        ok(f"{name}: its files under their earlier names ({old[0].name}, ...) - used as they are")
        files, missing = old, []
    for f in list(missing):                 # (the indexers' file as v1.1.30 named it: .gguf, the same bytes - renamed)
        o = f.with_suffix(".gguf")
        if f.suffix == ".bin" and not f.exists() and o.is_file() and o.stat().st_size == m["files"][f.name]:
            o.rename(f)
            ok(f"{o.name} renamed {f.name} (its name from v1.1.31 on)")
            missing.remove(f)
    if missing and not mm3_gguf_published(quant):
        fail(f"{name} is not published yet (and {missing[0]} is {file_incomplete(m, missing[0])})",
             f"with its files in a folder: {ME} --setup --model {Q.setup_id('minimax', quant)} --model-dir <folder>")
    if missing and not offer_download(a, name, d, files, m):
        return None
    if not mm3_gguf_published(quant):
        warn(f"{name} is not published yet: the files in {d} are taken by their sizes (no published sha256 to check)")
    ok(f"{name}: {len(files)} files, {sum(f.stat().st_size for f in files) / 1e9:.1f} GB in {d}")
    if rotational(d):
        warn(f"{d} is on a spinning hard disk: loading reads all {m['download_gb']:.0f} GB from it - use an NVMe SSD "
             "(--models-dir)")
    return files


def mm3_own_dir(a, quant: str) -> Path | None:
    """The folder --model-dir names when it holds an EXL3 quant of MiniMax that is not the pinned one (Mia-AiLab's 3.5
    bits: the shards and index download.json lists) - another bit rate, another maker: the user's own, which the setup
    takes as it is, whole by its own index.  None: the pinned download (a folder of it half downloaded included: the
    setup carries on with it)."""
    model_dir = getattr(a, "model_dir", None)
    if quant != "exl3" or not model_dir or exl3_folder_family(model_dir) != "minimax":
        return None
    d = Path(model_dir).expanduser().resolve()
    index = d / "model.safetensors.index.json"
    try:
        names = set(json.loads(index.read_text(encoding="utf-8-sig"))["weight_map"].values())
        size = index.stat().st_size
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return None                                    # (no index of its own: nothing to go by)
    pinned = mm3_models()[0]["files"]
    shards = {n for n in pinned if n.startswith("model-0") and n.endswith(".safetensors")}
    return d if names != shards or size != pinned.get("model.safetensors.index.json") else None


def mm3_own_step(d: Path) -> list:
    """The files of a MiniMax EXL3 folder of the user's own (mm3_own_dir): its shards and its draft's (dspark/) whole by
    their own headers, the small files the pack reads there - never the pinned list, nothing is downloaded."""
    step(5, f"the model ({MM3}, the EXL3 files in your folder)")
    files = exl3_folder_files(d, ("config.json", "tokenizer.json", "special_tokens_map.json", "generation_config.json"))
    if (d / "dspark" / "model.safetensors.index.json").is_file():
        files += exl3_folder_files(d / "dspark", ("config.json",))
    else:
        warn("no dspark/ folder (MiniMax's draft) beside the model: it decodes without drafting")
    if read_json(d / "config.json").get("vision_config") and not list(d.glob("model-vision-*.safetensors")):
        warn("no model-vision-*.safetensors beside the model: it reads text only")
    ok(f"{MM3}: {len(files)} files, {sum(f.stat().st_size for f in files) / 1e9:.1f} GB in {d}")
    if rotational(d):
        warn(f"{d} is on a spinning hard disk: loading reads all of it from there - use an NVMe SSD")
    return files


def mm3_model_step(a, d: Path) -> list | None:
    """The model's files in d and its draft's in d/dspark (downloaded when they are not there): the model's files, or
    None when nothing was downloaded."""
    step(5, f"the model ({MM3})")
    m, dm = mm3_models()
    files = [d / n for n in m["files"]]
    if any(file_incomplete(m, f) for f in files) and not offer_download(a, MM3, d, files, m):
        return None
    dd = d / dm["folder"]
    dfiles = [dd / n for n in dm["files"]]
    if any(file_incomplete(dm, f) for f in dfiles) and not offer_download(a, MM3 + " DSpark", dd, dfiles, dm):
        return None
    conf = read_json(d / "config.json")
    method = (conf.get("quantization_config") or {}).get("quant_method")
    if conf.get("model_type") != "minimax_m3_vl" or method != "exl3":
        fail(f"{d / 'config.json'}: a {conf.get('model_type')!r} model quantized as {method!r}, not {MM3} in EXL3 "
             "(minimax_m3_vl, exl3)")
    ok(f"{MM3}: {len(files) + len(dfiles)} files, {sum(f.stat().st_size for f in files + dfiles) / 1e9:.1f} GB in {d}")
    if rotational(d):
        warn(f"{d} is on a spinning hard disk: loading reads all {m['download_gb']:.0f} GB from it - use an NVMe SSD "
             "(--models-dir)")
    return files + dfiles


def mm3_companions_step(a, d: Path, hip: bool) -> Path | None:
    """A GGUF quant's pictures and drafting: the EXL3 repo's vision tower (MM3_VISION_FILES; not with --no-vision) and
    DSpark draft (dspark/) - download.json's pinned files - in <models folder>/MiniMax-M3.1-Flash-companions, downloaded
    when they are not there (a whole EXL3 download beside the GGUF is used as it is).  The folder pack_gguf.py takes, or
    None: text only, no draft (the download declined).  NVIDIA and AMD alike (hip: kept for the callers)."""
    exl3 = d.parent / MM3_DIR
    if all((exl3 / n).exists() for n in MM3_VISION_FILES) and (exl3 / "dspark" / "config.json").exists():
        ok(f"pictures and drafting: from the EXL3 download beside it ({exl3})")
        return exl3
    m, dm = mm3_models()
    names = ["config.json"] + ([] if a.no_vision else [n for n in MM3_VISION_FILES if n != "config.json"])
    c = d.parent / MM3_COMPANIONS
    vm = dict(m, about=f"{MM3}'s vision tower and its configs from Mia-AiLab's EXL3 repo (pictures with any quant)",
              files={n: m["files"][n] for n in names}, sha256={n: m["sha256"][n] for n in names})
    vm["download_gb"] = sum(vm["files"].values()) / 1e9
    vf, dfiles = [c / n for n in names], [c / dm["folder"] / n for n in dm["files"]]
    if any(file_incomplete(vm, f) for f in vf) and not offer_download(a, "the vision tower", c, vf, vm):
        warn("pictures and drafting: not downloaded - the model reads text only, without the DSpark draft")
        return None
    if any(file_incomplete(dm, f) for f in dfiles) and not offer_download(a, MM3 + " DSpark", c / dm["folder"], dfiles,
                                                                           dm):
        warn("the DSpark draft: not downloaded - no drafting")
    ok(f"pictures{' (off: --no-vision)' if a.no_vision else ''} and drafting: the EXL3 repo's files in {c}")
    return c


def mm3_pack_step(a, d: Path, files: list, gguf: bool = False, companions: Path | None = None) -> Path:
    """tools/mm3/pack.py's pack in <model>/mntq-mm3 (a GGUF's: pack_gguf.py's): the geometry, where every tensor sits in
    the safetensors / the GGUF's shards (read in place) and the tokenizer - built again when its tools or the model's
    files changed."""
    step(6, "the pack (the engine's index of the model files)")
    pack = d / "mntq-mm3"
    tools = S.source_hash(MM3_GGUF_PACK_TOOLS if gguf else MM3_PACK_TOOLS)
    need = ("mm3.txt", "tensors.txt", "tokenizer/vocab.json", "tokenizer/chat_template.jinja")
    shards = [f for f in files if f.suffix == (".gguf" if gguf else ".safetensors")]
    if not a.repack and read_json(pack / PACK_SOURCES).get("tools") == tools and \
            all((pack / f).exists() for f in need) and pack_stale(pack, shards) is None:
        ok(f"pack already built: {pack}")
        return pack
    if not os.access(d, os.W_OK):
        fail(f"{d} is not writable: the pack is written inside the model's folder")
    say(f"  Indexing every tensor of the {'GGUF' if gguf else 'safetensors'} (the weights stay where they are) and the "
        "tokenizer ...")
    if gguf:
        run([sys.executable, str(ROOT / "tools" / "mm3" / "pack_gguf.py"), "--model", str(d), "--out", str(pack)] +
            (["--companions", str(companions)] if companions else ["--text-only"]) +
            ["--shards"] + [f.name for f in shards])
    else:
        run([sys.executable, str(ROOT / "tools" / "mm3" / "pack.py"), "--model", str(d), "--out", str(pack)])
    missing = [f for f in need if not (pack / f).exists()]
    if missing:
        fail(f"the pack builder did not write {pack / missing[0]}", "the reason is in the messages above")
    stamp_pack(pack, shards)
    rec = read_json(pack / PACK_SOURCES)
    rec["tools"] = tools
    atomic_write_json((pack / PACK_SOURCES), rec)
    ok(f"pack: {pack}")
    return pack


def mm3_pack_has_vision(pack: Path) -> bool:
    """The pack indexes the model's vision tower (tools/mm3/pack.py's vision.* lines)."""
    try:
        return "vision.hidden_size" in (pack / "mm3.txt").read_text(encoding="utf-8")
    except OSError:
        return False


# ------------------------------------------------------------------------------------------------ CYBER-FROST-3.8-PS
def qwen_entry() -> dict:
    """CYBER-FROST-3.8-PS's download (tools/qwen/download.json) as a MODELS entry (offer_download's form)."""
    man = read_json(QWEN_MANIFEST)
    if not man.get("files") or not man.get("revision"):
        fail(f"{QWEN_MANIFEST} is missing or damaged", "restore it (git checkout tools/qwen/download.json)")
    return {"about": f"{QWEN_SHOWN} in peasantsmith's GGUF ({man.get('about', 'Q5_K_M')}); "
                     f"{man.get('license', 'the Qwen Community License')}",
            "format": "qwen-gguf", "repo": man["repo"], "revision": man["revision"], "folder": "",
            "files": {k: v[0] for k, v in man["files"].items()}, "sha256": {k: v[1] for k, v in man["files"].items()},
            "download_gb": sum(v[0] for v in man["files"].values()) / 1e9,
            "memory_gb": float(man.get("memory_gb") or 84)}


def qwen_kv_gb(ctx: int, kv_bytes: int = QWEN_KV_BYTES) -> float:
    """GB of VRAM the context's KV cache takes (the GatedDeltaNet layers' state is fixed: ~0.1 GB)."""
    return ctx * kv_bytes / 2**30


def qwen_recommended_context(vram: float, starved: bool = False, kv_bytes: int = QWEN_KV_BYTES,
                             contexts: list | None = None) -> int:
    """The context the setup recommends here: the largest whose KV cache takes at most ~12% of the VRAM (the rest stays
    the experts' - a longer context makes every answer slower), at least the smallest.  On a PC where VRAM and RAM
    together cannot hold every expert (starved) the rest are read from the SSD, and every expert slot in VRAM saves
    those reads - the KV cache then takes at most ~6% (a V100 32 GB with 30 GB of RAM: 128K, not 256K).  kv_bytes is
    the model's own per-token KV size (QWEN_KV_BYTES / QWEN_SMALL_KV_BYTES) and contexts its own list."""
    contexts = contexts or QWEN_CONTEXTS
    fits = [c for c in contexts if qwen_kv_gb(c, kv_bytes) <= (0.06 if starved else 0.12) * vram]
    return max(fits) if fits else contexts[0]


def qwen_dir(a, models: Path, prev: dict) -> Path:
    """The model's folder: --model-dir, else the folder of the setup before (its pack is inside it), else
    <models folder>/CYBER-FROST-3.8-PS."""
    if a.model_dir:
        return Path(a.model_dir).expanduser().resolve()
    args = prev.get("args") or []
    if "--native" in args[:-1]:
        d = Path(args[args.index("--native") + 1]).parent
        if d.is_dir():
            return d
    return models / QWEN


def qwen_model_step(a, d: Path) -> list | None:
    """The GGUF in d (downloaded when it is not there, then checked against its published sha256): [the file], or None
    when nothing was downloaded."""
    step(5, f"the model ({QWEN_SHOWN})")
    m = qwen_entry()
    files = [d / n for n in m["files"]]
    missing = [f for f in files if file_incomplete(m, f)]
    if missing and not offer_download(a, Q.shown("qwen", "q5_k_m", m["download_gb"]), d, files, m):
        return None
    for f in files:                                    # (a file that was already there: checked once, then remembered)
        if not sha256_checked(f, m["sha256"][f.name]):
            fail(f"{f.name}: the sha256 does not match the published one - still being downloaded, or damaged",
                 f"let the download finish, or delete the file and run {ME} --download-model")
    ok(f"{QWEN_SHOWN}: {sum(f.stat().st_size for f in files) / 1e9:.1f} GB in {d}")
    if rotational(d):
        warn(f"{d} is on a spinning hard disk: the engine reads the n-gram table (52 GB) from it row by row on every "
             "token, and the experts RAM cannot hold - use an NVMe SSD (--models-dir)")
    return files


def qwen_pack_step(a, d: Path, files: list, llama: Path, mtp: bool = True) -> Path:
    """tools/iq_pack.py's pack in <model>/pack (the index of every tensor, the small float weights, the tokenizer with
    the GGUF's chat template); with mtp, also the MTP drafter built from the GGUF's NextN block (<pack>/mtp,
    tools/mtp_from_gguf.py) - built again when its tools or the model file changed.  A model file with no NextN block
    gets no drafter and is told so: drafting falls back to prompt lookup."""
    step(6, "the pack (the engine's index of the model file) and the MTP drafter")
    pack = d / "pack"
    tools = S.source_hash(QWEN_PACK_TOOLS)
    need = list(PACK_FILES) + (["mtp/dense.txt", "mtp/experts.bin"] if mtp else [])
    if not a.repack and read_json(pack / PACK_SOURCES).get("tools") == tools and \
            all((pack / f).exists() for f in need) and pack_stale(pack, files) is None:
        ok(f"pack already built: {pack}")
        return pack
    if not os.access(d, os.W_OK):
        fail(f"{d} is not writable: the pack is written next to the GGUF file")
    env = dict(os.environ, STRATA_GGUF_PY=str(llama / "gguf-py"))
    say("  Writing the index of every tensor, the small float weights (about 1.5 GB) and the tokenizer; the experts and")
    say("  the n-gram table stay in the GGUF file (a few minutes) ...")
    # (--compat-bf16: the projections the engine reads as BF16 - the hyper-connections' mixes, the router - are
    #  quantized in this GGUF: they are dequantized and rounded to BF16, the experts and the n-gram table unchanged)
    run([sys.executable, str(ROOT / "tools" / "iq_pack.py"), "--gguf", str(files[0]), "--out", str(pack),
         "--compat-bf16"], env=env)
    missing = [f for f in PACK_FILES if not (pack / f).exists()]
    if missing:
        fail(f"the pack builder did not write {pack / missing[0]}", "the reason is in the messages above")
    if mtp:
        override = mtp_override(pack, files[0])       # (the user's chosen external MTP, kept across a re-add)
        mtp_src = override or mtp_source(files[0], files)
        say("  The MTP drafter from the model's NextN block (requantized for the drafts; a few minutes) ...")
        r = run([sys.executable, str(ROOT / "tools" / "mtp_from_gguf.py"), "--gguf", str(mtp_src),
                 "--out", str(pack / "mtp")], env=env, check=False)
        if r.returncode != 0 or not (pack / "mtp" / "dense.txt").exists():
            warn("no MTP drafter could be built from this model file: drafting falls back to prompt lookup alone")
        else:
            write_mtp_marker(pack, mtp_src, override is not None)
    qwen_expert_profile(pack)                          # (the ranking of the experts that start in VRAM: built for
    stamp_pack(pack, files)                            #  this model's own geometry, inside the pack - no copy to make)
    rec = read_json(pack / PACK_SOURCES)
    rec["tools"] = tools
    atomic_write_json((pack / PACK_SOURCES), rec)
    ok(f"pack: {pack}")
    return pack


def qwen_vision_model() -> dict | None:
    """The model's vision tower as offer_download's form (tools/qwen/download.json's "vision": llama.cpp's mmproj of the
    base model's tower, which the fine-tune left as it was), or None when the manifest names none."""
    man = read_json(QWEN_MANIFEST).get("vision") or {}
    if not man.get("files") or not man.get("repo") or not man.get("revision"):
        return None
    return {"about": f"{QWEN_SHOWN}'s vision tower (it lets the model read pictures): llama.cpp's mmproj of the base "
                     "model Qwen3.8-Flash-Next's tower, the same weights", "format": "mmproj",
            "repo": man["repo"], "revision": man["revision"], "folder": man.get("folder", ""),
            "files": {k: v[0] for k, v in man["files"].items()}, "sha256": {k: v[1] for k, v in man["files"].items()},
            "download_gb": sum(v[0] for v in man["files"].values()) / 1e9}


def vision_encoder_ready(a, pc: dict, meta: dict, llama: Path) -> bool:
    """build-vision's mntq-vision for this PC's GPUs, compiled when it is not there or its source changed."""
    src = S.source_hash(("tools/vision",))
    vmeta = read_json(VSTAMP)
    if VEXE.exists() and not a.rebuild and vmeta.get("src") == src \
            and set(meta.get("archs") or pc.get("archs") or []) <= set(vmeta.get("archs", [])):
        return True
    if compile_vision(pc, meta, llama, src):
        return True
    warn("the vision encoder did not compile (the reason is above): the model reads text only - "
         f"{ME} --setup --rebuild tries again")
    return False


def qwen_vision_step(a, pc: dict, meta: dict, llama: Path, d: Path, gguf: Path) -> dict | None:
    """Step 7: the config's "vision" entry - mntq-vision with the model's mmproj (in <model folder>/vision) and the
    GGUF's vocabulary - or None (text only, said why).  The server starts the encoder when a request carries a picture;
    the engine places its rows at the <|image_pad|> tokens with their M-RoPE positions (--vision: GENI requests)."""
    step(7, "images (the vision encoder)")
    if a.no_vision:
        ok("skipped (--no-vision): the model reads text only")
        return None
    m = qwen_vision_model()
    if m is None:
        warn(f"{QWEN_MANIFEST} names no vision tower: the model reads text only")
        return None
    vd = d / "vision"
    files = [vd / n for n in m["files"]]
    if any(file_incomplete(m, f) for f in files) and not offer_download(a, "the vision tower", vd, files, m):
        warn(f"the vision tower was not downloaded: the model reads text only ({ME} --setup asks again)")
        return None
    for f in files:                                    # (offer_download checked the ones it fetched; these too)
        if not sha256_checked(f, m["sha256"][f.name]):
            f.unlink(missing_ok=True)                  # else the next run finds it complete and fails here again
            fail(f"{f}: the sha256 does not match the published one (the file was removed)", "run the setup again")
    if not vision_encoder_ready(a, pc, meta, llama):
        return None
    ok(f"pictures: ON - the vision encoder {VEXE} with {files[0].name} ({m['download_gb']:.1f} GB on the SSD); it "
       "runs on the CPU by default (Engine Settings -> Vision device: GPU moves it onto the first GPU)")
    return {"exe": str(VEXE), "mmproj": str(files[0]), "model": str(gguf),
            "gpu": False}   # (CPU by default; Engine Settings -> Vision device switches it to the GPU)


# ----------------------- the qwen35moe models: Qwen-3.8-35B-A3B (Distill), the setup's first, and Escha-W2's
def qwen_moe_entry(model: str) -> dict:
    """A qwen35moe model's download (its manifest, QWEN_MOE_MODELS) as a MODELS entry (offer_download's form)."""
    e = QWEN_MOE_MODELS[model]
    man = read_json(e["manifest"])
    if not man.get("files") or not man.get("revision"):
        fail(f"{e['manifest']} is missing or damaged",
             f"restore it (git checkout tools/qwen/{Path(e['manifest']).name})")
    return {"about": f"{e['shown']} in {e['publisher']} GGUF ({man.get('about', e['quant'])}); "
                     f"{man.get('license', 'Apache-2.0')}",
            "format": "qwen-gguf", "repo": man["repo"], "revision": man["revision"], "folder": man.get("folder", ""),
            "files": {k: v[0] for k, v in man["files"].items()}, "sha256": {k: v[1] for k, v in man["files"].items()},
            "download_gb": sum(v[0] for v in man["files"].values()) / 1e9,
            "memory_gb": float(man.get("memory_gb") or 12)}


def qwen_moe_dir(a, models: Path, prev: dict, model: str) -> Path:
    """The model's folder: --model-dir, else the folder of the setup before (its pack is inside it), else
    <models folder>/<the model's own folder>."""
    if a.model_dir:
        return Path(a.model_dir).expanduser().resolve()
    args = prev.get("args") or []
    if "--native" in args[:-1]:
        d = Path(args[args.index("--native") + 1]).parent
        if d.is_dir():
            return d
    return models / QWEN_MOE_MODELS[model]["folder"]


def qwen_moe_model_step(a, d: Path, model: str) -> list | None:
    """The model's GGUF in d (downloaded when it is not there, then checked against its published sha256): [the file],
    or None when nothing was downloaded."""
    e = QWEN_MOE_MODELS[model]
    step(5, f"the model ({e['shown']})")
    m = qwen_moe_entry(model)
    files = [d / n for n in m["files"]]
    missing = [f for f in files if file_incomplete(m, f)]
    if missing and not offer_download(a, Q.shown("qwen", e["key"], m["download_gb"]), d, files, m):
        return None
    for f in files:                                    # (a file that was already there: checked once, then remembered)
        if not sha256_checked(f, m["sha256"][f.name]):
            fail(f"{f.name}: the sha256 does not match the published one - still being downloaded, or damaged",
                 f"let the download finish, or delete the file and run {ME} --download-model")
    ok(f"{e['shown']}: {sum(f.stat().st_size for f in files) / 1e9:.1f} GB in {d}")
    if rotational(d):
        warn(f"{d} is on a spinning hard disk: the engine reads experts from it while it answers - use an NVMe SSD "
             "(--models-dir)")
    return files


def qwen_moe_pack_step(a, d: Path, files: list, llama: Path) -> Path:
    """tools/iq_pack.py's pack in <model>/pack (the index of every tensor, the small float weights, the tokenizer with
    the GGUF's chat template), built for the GGUF in place: the experts stay in the file.  When the model file carries
    a NextN block (nextn_predict_layers > 0), its MTP drafter is built into <pack>/mtp (tools/mtp_from_gguf.py) - every
    model that supports MTP gets its drafter, and one that does not is told.  No expert profile here: the shipped
    512-expert profile does not fit this file's 256 (qwen_expert_profile supplies the family's 40x256 one instead)."""
    step(6, "the pack (the engine's index of the model file) and the MTP drafter")
    pack = d / "pack"
    override = mtp_override(pack, files[0])           # (the user's chosen external MTP, kept across a re-add)
    mtp_src = override or mtp_source(files[0], files)
    mtp = gguf_has_mtp(mtp_src)
    tools = S.source_hash(QWEN_PACK_TOOLS)
    need = list(PACK_FILES) + (["mtp/dense.txt", "mtp/experts.bin"] if mtp else [])
    if not a.repack and read_json(pack / PACK_SOURCES).get("tools") == tools and \
            all((pack / f).exists() for f in need) and pack_stale(pack, files) is None:
        ok(f"pack already built: {pack}")
        return pack
    if not os.access(d, os.W_OK):
        fail(f"{d} is not writable: the pack is written next to the GGUF file")
    env = dict(os.environ, STRATA_GGUF_PY=str(llama / "gguf-py"))
    say("  Writing the index of every tensor, the small float weights and the tokenizer; the experts stay in the GGUF")
    say("  file (a few minutes) ...")
    # (--compat-bf16: the router, F32 in this GGUF, is rounded to the BF16 the engine reads it as - the experts unchanged)
    run([sys.executable, str(ROOT / "tools" / "iq_pack.py"), "--gguf", str(files[0]), "--out", str(pack),
         "--compat-bf16"], env=env)
    missing = [f for f in PACK_FILES if not (pack / f).exists()]
    if missing:
        fail(f"the pack builder did not write {pack / missing[0]}", "the reason is in the messages above")
    if mtp:
        say("  The MTP drafter from the model's NextN block (requantized for the drafts; a few minutes) ...")
        r = run([sys.executable, str(ROOT / "tools" / "mtp_from_gguf.py"), "--gguf", str(mtp_src),
                 "--out", str(pack / "mtp")], env=env, check=False)
        if r.returncode != 0 or not (pack / "mtp" / "dense.txt").exists():
            warn("no MTP drafter could be built from this model file: drafting falls back to prompt lookup alone")
        else:
            write_mtp_marker(pack, mtp_src, override is not None)
    else:
        ok("no NextN block in this model file: no MTP drafter to build, drafting is prompt lookup alone (--suffix-draft)")
    stamp_pack(pack, files)
    rec = read_json(pack / PACK_SOURCES)
    rec["tools"] = tools
    atomic_write_json((pack / PACK_SOURCES), rec)
    ok(f"pack: {pack}")
    return pack

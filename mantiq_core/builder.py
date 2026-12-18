"""Engine and vision compilation for Mantiq: BuildPaths/get_build_paths, toolchain discovery
(toolchain_for, hip_toolchain, the nvcc candidates), CMake execution and the compile_engine* /
compile_vision / build_step / refresh_engine steps.

Extracted verbatim from the monolithic mntq.py; depends on constants and utils only.  The
legacy BUILD/EXE/STAMP/DS4_EXE/MM3_EXE globals select_build_backend maintains are kept in sync
across every mantiq_core module (see _sync_build_globals).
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
from dataclasses import dataclass
from pathlib import Path

from .constants import *  # noqa: F401,F403
from .utils import *  # noqa: F401,F403

__all__ = [
    'BENCH_MIN_ANSWER', 'BENCH_TOPICS', 'BUILD', 'BUILD_DIRS',
    'BuildPaths', 'CAL', 'CAL4', 'CAL_STORE',
    'CD', 'CDS', 'CONTEXTS', 'CPF',
    'CURL_RESUME', 'DEFAULT_CONTEXT', 'DFLASH', 'DL_JOBS',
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
    'STOP_WAIT_S', 'SWITCH_FILE', 'Sequence', 'T',
    'THEROCK_INDEX', 'THEROCK_VERSION', 'TUI_WHEELS', 'TypeVar',
    'UPDATE_EXIT', 'VALIDATED_CC', 'VBUILD', 'VERIFIED',
    'VEXE', 'VS2026_HIP_HINT', 'VSTAMP', 'WIN',
    '_await_port_free', '_number', '_stamp_geometry', '_sync_build_globals',
    'add_profile', 'annotations', 'arch_setting', 'argparse',
    'ask', 'ask_text', 'atomic_write_json', 'build_step',
    'built_backend', 'cached_generator', 'check_parallel', 'choose',
    'choose_context', 'cmake_steps', 'cmdline', 'compile_engine',
    'compile_engine_cpu', 'compile_engine_hip', 'compile_engine_metal', 'compile_engine_vulkan',
    'compile_vision', 'config_family', 'configs', 'configs_by_name',
    'context_label', 'copy_hip_dlls', 'ctypes', 'cuda_lib_dirs',
    'dataclass', 'download_dir', 'ds4_seed_profile', 'end_pid',
    'engine_built', 'engine_name', 'exe_for_target', 'existing',
    'exl3_folder_family', 'exl3_folder_files', 'extract_flag_int', 'extract_flag_str',
    'fail', 'file_incomplete', 'find_nvcc', 'fix_config_names',
    'flag_value', 'folder_sampling', 'free_port', 'get_build_paths',
    'ggml_engine_label', 'ggml_expert_profile', 'gguf_has_mtp', 'gguf_has_tensor',
    'gguf_head', 'gguf_metadata', 'gguf_quant_name', 'gguf_sampling',
    'gguf_shards', 'gguf_tensor', 'glm_expert_profile', 'glm_files',
    'glm_model_name', 'glm_pack_home', 'glm_sampling', 'glm_shard_dir',
    'hf_name', 'hf_url', 'hip_clang', 'hip_toolchain',
    'importlib', 'incomplete', 'is_exl3', 'is_ggml_engine',
    'json', 'keep_args', 'keep_profile', 'llama_server_exe',
    'local_first', 'local_shards', 'math', 'mem_gb',
    'migrate_glm_pack', 'migrate_glm_profile', 'missing_packages', 'mntq_version',
    'model_file_stem', 'model_files_missing', 'mtp_shard', 'mtp_sidecar',
    'mtp_source', 'nvcc_candidates', 'nvcc_range', 'ok',
    'old_names', 'opens_browser', 'opens_dashboard', 'os',
    'own_sampling', 'own_template', 'pack_expert_count', 'pack_index_files',
    'pack_source', 'pack_stale', 'parallel_of', 'parse_env',
    'path_unquoted', 'pick_cmake', 'pick_nvcc', 'platform',
    'port_holders', 'port_is_free', 'present_menu', 'profile_dims',
    'profile_experts', 'put_template', 'q4lite_exe', 'quant_of',
    'qwen4_ple_gguf', 'qwen4_trunk_complete', 'qwen_expert_profile', 'qwen_moe_key',
    'qwen_moe_model', 'qwen_moe_pack_mtp', 're', 'read_json',
    'recommended_context', 'refresh_engine', 'refresh_qwen_profiles', 'rename_programs',
    'rotational', 'run', 'safetensors_short', 'say',
    'select_build_backend', 'set_arg', 'sha256_ok', 'shard_names',
    'shard_set', 'shell_join', 'shlex', 'shutil',
    'signal', 'socket', 'stamp_pack', 'step',
    'struct', 'subprocess', 'sys', 'tempfile',
    'time', 'tool_version', 'toolchain_for', 'toolkit_hint',
    'toolkit_root_defs', 'tools_step', 'tp_keepable', 'venv_tool',
    'vs_2026', 'vs_env', 'vulkan_sdk', 'warn',
    'write_expert_profile', 'zfs_arc_gb',
]

def exe_for_target(target: str) -> Path:
    """The engine binary for a build target name ("mntq" or "mntq-ds4"; EXE's and DS4_EXE's own stems) - resolved
    fresh on every call since select_build_backend() reassigns EXE/DS4_EXE once the backend (cuda/hip) is known."""
    return {"mntq": EXE, "mntq-ds4": DS4_EXE, "mntq-mm3": MM3_EXE}[target]


def _stamp_geometry(exe: Path) -> str:
    """The geometry a build folder's stamp was written with ("" when there is no stamp, or none names one)."""
    return read_json(exe.parent / "MNTQ-BUILD.json").get("geometry", "") or ""


def q4lite_exe() -> Path | None:
    """The q4_lite engine binary, wherever this tree keeps it.  `build/` is its home now (the merged qwen
    build: Qwen4 and qwen35moe alike - see the fresh-add exe choice), so a `build/mntq.exe` whose stamp
    names the q4_lite geometry, or which stands alone with no legacy build-q4lite* exe, is it.  A canonical
    `build/` (a stamp without the geometry, legacy folders present) is passed over for those folders, which
    are q4_lite builds by construction."""
    exe_name = "mntq.exe" if WIN else "mntq"
    legacy = [ROOT / "build-q4lite-portable" / exe_name, ROOT / "build-q4lite" / exe_name]
    build_exe = ROOT / "build" / exe_name
    if build_exe.is_file() and (_stamp_geometry(build_exe) == "q4_lite"
                                or not any(c.is_file() for c in legacy)):
        return build_exe
    return next((c for c in legacy if c.is_file()), None)


def engine_name(backend: str) -> str:
    """The engine binary's file name under its backend's build folder."""
    return {"metal": "mntq-metal", "cpu": "mntq-cpu.exe" if WIN else "mntq-cpu",
            "vulkan": "mntq-vulkan.exe" if WIN else "mntq-vulkan"}.get(
        backend, "mntq.exe" if WIN else "mntq")


@dataclass(frozen=True)
class BuildPaths:
    """One backend's build folder and engine paths (immutable: select_build_backend's legacy globals are
    derived from this, so no caller has to guess which global a backend switch has updated)."""
    build_dir: Path
    exe: Path
    stamp: Path
    ds4_exe: Path
    mm3_exe: Path


def get_build_paths(backend: str) -> BuildPaths:
    """The build paths for `backend` ("cuda" is the plain build/ folder), without changing any global."""
    build = ROOT / BUILD_DIRS.get(backend, "build")
    return BuildPaths(build_dir=build, exe=build / engine_name(backend),
                      stamp=build / "MNTQ-BUILD.json",
                      ds4_exe=build / ("mntq-ds4.exe" if WIN else "mntq-ds4"),
                      mm3_exe=build / ("mntq-mm3.exe" if WIN else "mntq-mm3"))


def _sync_build_globals(paths: BuildPaths) -> None:
    """Publish `paths` as the legacy BUILD/EXE/STAMP/DS4_EXE/MM3_EXE globals in every loaded mantiq_core
    module (and in the root mntq module, when it is the importer): the split package has one namespace per
    module, so a backend switch must reach them all the way the monolith's globals reached every function.
    Run as a script the root module is __main__, not mntq: it is synced too when its file is mntq.py, or
    the setup code defined there keeps the default (CUDA) build paths on a CPU install."""
    values = {"BUILD": paths.build_dir, "EXE": paths.exe, "STAMP": paths.stamp,
              "DS4_EXE": paths.ds4_exe, "MM3_EXE": paths.mm3_exe}
    for mod in list(sys.modules.values()):
        name = getattr(mod, "__name__", "")
        is_main_mntq = name == "__main__" and Path(str(getattr(mod, "__file__", ""))).name == "mntq.py"
        if mod is None or not (name == "mntq" or name.startswith("mantiq_core") or is_main_mntq):
            continue
        for key, value in values.items():
            setattr(mod, key, value)


def select_build_backend(backend: str) -> None:
    """Separate build folders and stamps prevent reusing a binary from the other backend."""
    global BUILD, EXE, STAMP, DS4_EXE, MM3_EXE
    paths = get_build_paths(backend)
    BUILD, EXE, STAMP, DS4_EXE, MM3_EXE = (paths.build_dir, paths.exe, paths.stamp,
                                           paths.ds4_exe, paths.mm3_exe)
    _sync_build_globals(paths)


def engine_built(backend: str) -> bool:
    """True when this backend's engine is already built here: the portable downloads ship one (a CPU one in
    build-cpu), and the setup's own build leaves one."""
    return (ROOT / BUILD_DIRS.get(backend, "build") / engine_name(backend)).exists()


def built_backend() -> str | None:
    """The backend whose engine this tree already carries, or None when it carries none.  A download that ships the
    engine runs that one: guessing this PC's fastest backend instead (CUDA on any PC with a card) made the portable
    CPU install's "Add Local Model" compile a second engine from source - in a tree with no llama.cpp to build from."""
    return next((b for b in ("cuda", "hip", "metal", "cpu", "vulkan") if engine_built(b)), None)


def hip_clang(root: Path) -> Path | None:
    """ROCm's clang++: <root>/llvm/bin (a system ROCm on Linux), <root>/lib/llvm/bin (TheRock's wheels),
    <root>/lib/llvm/<version>/bin (a distribution's LLVM slot, e.g. Gentoo's), <root>/lib64/rocm/llvm/bin (a
    distribution's own ROCm packages under /usr, e.g. Fedora's), or <root>/bin (AMD's HIP SDK for Windows)."""
    exe = "clang++.exe" if WIN else "clang++"
    slots = sorted((root / "lib" / "llvm").glob(f"*/bin/{exe}"),
                   key=lambda p: [int(x) for x in re.findall(r"\d+", p.parent.parent.name)],
                   reverse=True) if not WIN else []
    return next((p for p in (root / "llvm" / "bin" / exe, root / "lib" / "llvm" / "bin" / exe,
                             root / "lib64" / "rocm" / "llvm" / "bin" / exe, *slots, root / "bin" / exe)
                 if p.exists()), None)


def vs_2026(vcvars) -> bool:
    """Whether a vcvars64.bat is Visual Studio 2026's or newer (its folder is named by its major version, 18; 2019 and
    2022 by their year)."""
    from pathlib import PureWindowsPath  # (a Windows path, read the same on any OS: the tests run on Linux too)
    return vcvars is not None and any(p.isdigit() and 18 <= int(p) < 1000 for p in PureWindowsPath(str(vcvars)).parts)


def vulkan_sdk() -> Path | None:
    """The Vulkan SDK's root, which a build from source needs: $VULKAN_SDK, else the newest C:\\VulkanSDK\\<version>
    (Windows).  None: a Linux distribution whose own Vulkan headers, vulkan-1 library and glslc are installed -
    find_package finds those without a root."""
    env = os.environ.get("VULKAN_SDK")
    if env and Path(env).is_dir():
        return Path(env)
    if WIN and Path("C:/VulkanSDK").is_dir():
        roots = [p for p in Path("C:/VulkanSDK").iterdir() if (p / "Include" / "vulkan").is_dir()]
        if roots:
            return max(roots, key=lambda p: [int(x) for x in re.findall(r"\d+", p.name)] or [0])
    return None


def nvcc_range(archs) -> tuple:
    """The CUDA toolkit versions that can build for these GPUs: (lowest, first too new or None)."""
    lo = (12, 8) if max(archs) >= 100 else (12, 0)  # Blackwell needs 12.8
    hi = (13, 0) if min(archs) < 75 else None       # CUDA 13 no longer compiles for Volta (sm_70) or Pascal (sm_6x)
    return lo, hi


def find_nvcc(archs, given=None) -> tuple:
    """(nvcc, version) for these GPUs: --nvcc, else the newest toolkit that can build for them (Strata's find_nvcc
    takes the newest of all, but CUDA 13 cannot build for Volta), else the newest found (reported as unfit), else
    (None, None)."""
    if given:
        return given, S.nvcc_version(given)
    return pick_nvcc([(c, S.nvcc_version(c)) for c in dict.fromkeys(c for c in nvcc_candidates() if c and Path(c).exists())],
                     archs)


def nvcc_candidates() -> list:
    """Every place a CUDA toolkit's nvcc may be (some do not exist): PATH, CUDA_PATH, the default install folders."""
    exe = "nvcc.exe" if WIN else "nvcc"
    cands = [shutil.which("nvcc"), os.environ.get("CUDA_PATH") and str(Path(os.environ["CUDA_PATH"]) / "bin" / exe)]
    if WIN:
        base = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA GPU Computing Toolkit" / "CUDA"
        return cands + [str(p / "bin" / exe) for p in sorted(base.glob("v*"))]
    cands += [str(p / "bin" / exe) for p in sorted(Path("/usr/local").glob("cuda*"))]
    return cands + [str(p / "bin" / exe) for p in sorted(Path("/opt").glob("cuda*"))] + ["/usr/bin/nvcc"]


def pick_nvcc(found, archs) -> tuple:
    """Of [(nvcc, version)], the newest that can build for `archs`, else the newest, else (None, None)."""
    found = sorted([f for f in found if f[1]], key=lambda f: f[1], reverse=True)
    lo, hi = nvcc_range(archs)
    fit = [f for f in found if f[1] >= lo and (hi is None or f[1] < hi)]
    return (fit or found or [(None, None)])[0]


def toolkit_hint(archs) -> str:
    if WIN:
        return ("NVIDIA's CUDA Toolkit 12.8 for Windows (the driver can stay as it is): "
                "https://developer.nvidia.com/cuda-12-8-0-download-archive" +
                (" - Volta (V100) and Pascal need 12.x, CUDA 13 dropped them" if min(archs) < 75 else ""))
    if min(archs) < 75:
        return ("Volta (V100) and Pascal need CUDA 12.x - Ubuntu 24.04: sudo apt-get install -y nvidia-cuda-toolkit "
                "(CUDA 12.0), "
                "or NVIDIA's cuda-toolkit-12-8 package: https://developer.nvidia.com/cuda-12-8-0-download-archive")
    if max(archs) >= 100:
        return "NVIDIA's cuda-toolkit-12-8 (or newer) package: https://developer.nvidia.com/cuda-downloads"
    return ("Ubuntu 24.04: sudo apt-get install -y nvidia-cuda-toolkit (CUDA 12.0), or NVIDIA's packages: "
            "https://developer.nvidia.com/cuda-downloads")


def cuda_lib_dirs(nvcc: str) -> list:
    """The toolkit's library folders for the engine's LD_LIBRARY_PATH (none for a distribution's /usr/bin/nvcc); on
    Windows its DLL folders (bin, and bin\\x64 in CUDA 13) for the engine's PATH."""
    if WIN:
        b = Path(nvcc).parent
        return [str(p) for p in (b, b / "x64") if p.is_dir()]
    base = Path(nvcc).resolve().parent.parent
    if base == Path("/usr"):
        return []
    return [str(p) for p in (base / "lib64", base / "targets" / "x86_64-linux" / "lib") if p.is_dir()]


# ------------------------------------------------------------------------------------------------ 3. tools
def tools_step(a, packages=PY_PACKAGES) -> Path:
    """The Python packages (into .venv) and llama.cpp's source at the pinned commit - listed, and asked, first."""
    step(3, "Python packages and llama.cpp's source")
    stamp = Path(sys.prefix) / ".strata-pip.json"          # S.pip_install's record of what it installed
    have = read_json(stamp) if stamp.exists() else []
    need = [p for p in packages if p not in (have if isinstance(have, list) else [])]
    llama = Path(a.llama_dir).expanduser().resolve() if a.llama_dir else ROOT / "third_party" / "llama.cpp"
    llama_ok = (llama / "ggml" / "CMakeLists.txt").exists() and (llama / "gguf-py").is_dir()
    if a.llama_dir and not llama_ok:
        fail(f"{llama} is not a llama.cpp checkout (its ggml/ and gguf-py/ folders are missing)")
    downloads = []
    if need:
        downloads.append("Python packages from PyPI into .venv: " + ", ".join(need) + " (roughly 50-100 MB)")
    if not llama_ok:
        downloads.append(f"llama.cpp's source at the pinned commit {S.LLAMA_CPP_COMMIT[:10]} from GitHub, "
                         f"{S.LLAMA_CPP_ZIP} (tens of MB): ggml for the engine build, gguf-py for the pack builder")
    if downloads:
        say("  This step downloads:")
        for d in downloads:
            say("    - " + d)
        if ask("  Download them now?", ["y", "n"], "y", a.yes) != "y":
            fail("nothing was downloaded", f"run {ME} again when you are ready (or pass --llama-dir with a "
                                           f"llama.cpp checkout at commit {S.LLAMA_CPP_COMMIT[:10]})")
    S.pip_install(list(packages), ", ".join(packages))
    if not llama_ok:
        llama = S.get_llama_cpp()
    ok(f"llama.cpp {S.LLAMA_CPP_COMMIT[:10]}: {llama}")
    return llama


# ------------------------------------------------------------------------------------------------ 4. the engine
def cached_generator():
    """The CMake generator build/ was configured with before (another one cannot be used there), or None."""
    m = re.search(r"^CMAKE_GENERATOR:INTERNAL=(.*)$", (BUILD / "CMakeCache.txt").read_text(errors="replace"), re.M) \
        if (BUILD / "CMakeCache.txt").exists() else None
    return m.group(1).strip() if m else None


def arch_setting(archs) -> str:
    """CMAKE_CUDA_ARCHITECTURES for these GPUs: the compute capabilities of the cards choose_gpus() took, by name -
    never "native", which also builds for every other card in the PC (a Quadro P400 display card beside V100s: sm_61,
    which mntq-mm3's kernels cannot be compiled for).  CMakeLists.txt takes sm_60 and newer (Pascal experimental)."""
    return ";".join(str(x) for x in archs)


def toolkit_root_defs(nvcc) -> list:
    """CUDAToolkit_ROOT for the toolkit whose nvcc builds the engine.  Without it CMake can take cudart and cuBLAS from
    another toolkit: with --nvcc /opt/cuda-13.0/bin/nvcc on Ubuntu 24.04 that also has the distribution's CUDA 12.0
    (nvidia-cuda-toolkit), the engine was compiled with the 13.0 headers but linked libcudart.so.12 from
    /usr/lib/x86_64-linux-gnu.  The distribution's own nvcc (/usr/bin) keeps CMake's search as before (Strata #1359)."""
    root = Path(nvcc).resolve().parent.parent
    return [] if root == Path("/usr") else [f"-DCUDAToolkit_ROOT={root}"]


def compile_engine(archs, gpu_ids, nvcc, host_compiler, llama: Path, src: str, soft=False,
                   target: str = "mntq") -> dict | None:
    """cmake configure + build of the `mntq` target (DeepSeek: `mntq-ds4`) in build/; the exact commands are
    printed as they run.  soft: a failure warns and returns None (the engine already there keeps working) instead of
    stopping."""
    def stop(what):
        msg = f"the engine build stopped while {what} (the reason is above)"
        hint = ("common causes: 'unsupported Microsoft Visual Studio version' - CUDA 12.x needs Visual Studio 2019 or "
                "2022 (its Build Tools are enough; only CUDA 13.2 and newer take 2026);" if WIN else
                "common causes: 'unsupported GNU version' - install an older g++ your CUDA accepts (e.g. g++-13) and run "
                "again (it is found by itself), or pass --host-compiler g++-13;") + (
                "\n       'Unsupported gpu architecture compute_70' (or compute_61) - CUDA 13 cannot build for Volta "
                "or Pascal, install CUDA 12.x;\n       the compiler killed (out of memory) - close programs and run it "
                "again "
                "(it continues)")
        if soft:
            warn(msg + "; starting the engine compiled before")
            return None
        fail(msg, hint)

    cmake = pick_cmake()
    if cmake is None:
        return stop(f"looking for CMake 3.24+ (pip installs one into .venv: run {ME} --setup)")
    gen = cached_generator()
    ninja = venv_tool("ninja") or shutil.which("ninja")
    conf = [cmake]
    if ninja and gen in (None, "Ninja"):
        conf += ["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja}"]
    cuda_archs = arch_setting(archs)
    conf += ["-S", str(ROOT), "-B", str(BUILD), "-DCMAKE_BUILD_TYPE=Release",
             "-DSTRATA_ENABLE_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={cuda_archs}",
             "-DSTRATA_NATIVE_EXPERTS=ON", "-DSTRATA_BUILD_TESTS=OFF",
             f"-DCMAKE_CUDA_COMPILER={nvcc}", *toolkit_root_defs(nvcc), f"-DSTRATA_GGML_DIR={llama}"]
    if S.ARM and S.arm_cpu_arch():
        conf.append(f"-DGGML_CPU_ARM_ARCH={S.arm_cpu_arch()}")
    if host_compiler:
        conf.append(f"-DCMAKE_CUDA_HOST_COMPILER={shutil.which(host_compiler) or host_compiler}")
    # (CMake's compiler checks see only the chosen cards, numbered as nvidia-smi numbers them)
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(str(i) for i in gpu_ids))
    # nvcc takes 2-4 GB per job on the big kernels: half the threads, and no more jobs than RAM / 4 GB
    jobs = max(2, min((os.cpu_count() or 4) // 2, int(mem_gb()[0] // 4) or 2))
    build = [cmake, "--build", str(BUILD), "--target", target, "--parallel", str(jobs)]
    say("  Compiling the engine for " + ", ".join(f"sm_{x}" for x in archs) +
        " (10-30 minutes the first time, a few minutes after an update) ...")
    stopped = cmake_steps(conf, build, env, "build-mntq.bat", nvcc=nvcc)
    if stopped:
        return stop(stopped)
    # the targets compiled from this source for these GPUs (a GLM-5.3-Flash and a DeepSeek setup share build/)
    old = read_json(STAMP)
    same = old.get("src") == src and old.get("archs") == archs and old.get("nvcc") == nvcc
    meta = {"src": src, "archs": archs, "gpu_ids": list(gpu_ids), "nvcc": nvcc, "host_compiler": host_compiler,
            "llama": str(llama), "lib_dirs": cuda_lib_dirs(nvcc), "date": time.strftime("%Y-%m-%d %H:%M"),
            "targets": sorted({target} | (set(old.get("targets") or ["mntq"]) if same else set()))}
    atomic_write_json(STAMP, meta)
    ok(f"engine compiled: {exe_for_target(target)}")
    return meta


def cmdline(cmd) -> str:
    """One command as a line of a Windows .bat."""
    return " ".join(f'"{x}"' if re.search(r'[\s;&|<>^()]', str(x)) else str(x) for x in cmd)


def shell_join(cmd) -> str:
    """One command as it is typed here: a POSIX shell, or Windows' cmd."""
    return cmdline(cmd) if WIN else shlex.join(cmd)


def path_unquoted(value: str) -> str:
    """A Windows PATH with the double quotes taken out of its entries (an entry that is quoted because it holds a ';'
    is left out: it cannot be written without them)."""
    entries, cur, quoted = [], [], False
    for ch in value:
        if ch == '"':
            quoted = not quoted
        elif ch == ";" and not quoted:
            entries.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    entries.append("".join(cur))
    return ";".join(e for e in entries if ";" not in e)


def vs_env(env=None) -> dict:
    """The environment for a .bat that calls Visual Studio's vcvars64.bat: PATH's entries without quotes.  A quoted
    entry with a parenthesis in it - "C:\\Program Files (x86)\\NVIDIA Corporation\\PhysX\\Common", as some installers
    write it - stops vcvars64.bat at once with '\\NVIDIA was unexpected at this time.' and the build or the toolkit
    probe with it (issue #251); Windows finds the same programs without the quotes."""
    env = dict(os.environ if env is None else env)
    for k in [k for k in env if k.upper() == "PATH"]:
        if '"' in env[k]:
            env[k] = path_unquoted(env[k])
    return env


def cmake_steps(conf, build, env, bat_name: str, vcvars=None, nvcc=None) -> str | None:
    """CMake's configure, then its build (once more when that stops: it continues where it stopped).  None when both
    worked, else what stopped.  On Windows both run in a .bat that first calls Visual Studio's vcvars64.bat - the
    compiler's environment - the way Strata's setup.py builds there (cmake_build).  `nvcc` says which toolkit the
    CUDA build uses: its release decides whether a VS 2026-only PC is usable (S.find_vcvars)."""
    if not WIN:
        if run(conf, env=env, check=False).returncode != 0:
            return "configuring"
        if run(build, env=env, check=False).returncode != 0:
            say("  (the build stopped - trying it once more: it continues where it stopped)")
            if run(build, env=env, check=False).returncode != 0:
                return "compiling"
        return None
    vcvars = vcvars or S.find_vcvars(nvcc=nvcc)
    if vcvars is None:
        return "looking for Visual Studio's C++ compiler (the Build Tools with 'Desktop development with C++')"
    bat = ROOT / bat_name
    bat.write_text(f'@echo off\r\ncall "{vcvars}" >nul\r\n{cmdline(conf)} || exit /b 3\r\n{cmdline(build)} && exit /b 0'
                   '\r\necho   (the build stopped - trying it once more: it continues where it stopped)\r\n'
                   f'{cmdline(build)} || exit /b 4\r\n', encoding="utf-8")
    say(f"  > {bat}   (Visual Studio's environment, then:)")
    say("  > " + cmdline(conf))
    say("  > " + cmdline(build))
    rc = run(["cmd", "/c", str(bat)], env=vs_env(env), check=False, echo=False).returncode
    return None if rc == 0 else "compiling" if rc == 4 else "configuring"


def toolchain_for(archs, nvcc_given: str | None, hc_given: str | None) -> tuple:
    """(nvcc, host compiler or None for the default) that compile the engine's kind of CUDA here.  Every installed
    toolkit that can build for these GPUs (newest first; --nvcc alone if given) with the default g++, then each
    installed g++-N (newest first; --host-compiler alone if given), on a small file the way the engine compiles:
    C++20 and the math functions the kernels use.  A toolkit refuses a g++ newer than it supports, and a newer
    glibc's own rsqrtf/sinpi declarations clash with older CUDA headers - nothing but trying tells which pair works
    on a given system.  On Windows the compiler is Visual Studio's (in its vcvars64.bat environment): only the
    toolkits are tried."""
    import tempfile

    if nvcc_given:
        nvccs = [nvcc_given]
    else:
        seen, found = set(), []
        for c in nvcc_candidates():
            if c and Path(c).exists() and os.path.realpath(c) not in seen:
                seen.add(os.path.realpath(c))
                found.append((c, S.nvcc_version(c)))
        lo, hi = nvcc_range(archs)
        nvccs = [c for c, v in sorted((f for f in found if f[1]), key=lambda f: f[1], reverse=True)
                 if v >= lo and (hi is None or v < hi)]
    hcs = [None] if WIN else [hc_given] if hc_given else [None] + sorted(
        {q.name for d in ("/usr/bin", "/usr/local/bin") for q in Path(d).glob("g++-[0-9]*")
         if re.fullmatch(r"g\+\+-\d+", q.name)}, key=lambda n: -int(n[4:]))
    say("  Finding a CUDA toolkit and C++ compiler that build the engine here ...")
    with tempfile.TemporaryDirectory() as t:
        src = Path(t) / "probe.cu"
        src.write_text(PROBE_CU, encoding="utf-8")
        for nv in nvccs:
            vcvars = S.find_vcvars(nvcc=nv) if WIN else None   # which VS a toolkit takes is in its release (S.find_vcvars)
            for c in hcs:
                cmd = [nv, "-std=c++20", "-c", str(src), "-o", str(Path(t) / "probe.o")] + \
                      (["-ccbin", shutil.which(c) or c] if c else [])
                if vcvars:                             # cl.exe is on PATH only inside Visual Studio's environment
                    bat = Path(t) / "probe.bat"
                    bat.write_text(f'@echo off\r\ncall "{vcvars}" >nul\r\n{cmdline(cmd)}\r\n', encoding="utf-8")
                    cmd = ["cmd", "/c", str(bat)]
                if subprocess.run(cmd, capture_output=True, text=True,
                                  env=vs_env() if vcvars else None).returncode == 0:
                    ok(f"{nv} with " + ("Visual Studio's C++ compiler" if WIN else c or "the default g++"))
                    return nv, c
    warn("no installed CUDA toolkit and C++ compiler pair compiled a test file: the build will show why (" +
         toolkit_hint(archs) + ")")
    return (nvccs[0] if nvccs else nvcc_given), hc_given


def hip_toolchain(pc: dict) -> tuple:
    """(ROCm root, its clang++, its bin folder, the build's environment) for a HIP build - the engine's and, on
    Windows, the vision encoder's (#345)."""
    root = Path(pc["rocm"])
    clang = hip_clang(root) or root / "llvm/bin/clang++"
    bindir = Path(pc.get("rocm_bin") or root / "bin")
    env = dict(os.environ, HIP_PLATFORM="amd", HIP_COMPILER="clang", HIP_RUNTIME="rocclr",
               ROCM_PATH=str(root), HIP_PATH=str(root))
    env["PATH"] = os.pathsep.join([str(bindir), str(clang.parent), env.get("PATH", "")])
    if not WIN:
        libs = [str(root / d) for d in ("lib", "lib64") if (root / d).is_dir() and root != Path("/usr")]
        env["LD_LIBRARY_PATH"] = os.pathsep.join(libs + [env.get("LD_LIBRARY_PATH", "")]).rstrip(os.pathsep)
    # Keep compiler-cache writes inside this project, including when run in a workspace sandbox.
    env.setdefault("CCACHE_DIR", str(BUILD / ".ccache"))
    if WIN:
        env["HIP_DEVICE_LIB_PATH"] = str(clang.parent.parent / "amdgcn" / "bitcode")
    return root, clang, bindir, env


def copy_hip_dlls(bindir: Path, dest: Path) -> None:
    # Windows takes a program's DLLs from its own folder, then System32 - where AMD's driver puts its own HIP
    # runtime - and PATH only after: the runtime the program was built with goes next to it (as llama.cpp's
    # Windows builds do; with the driver's, cudaMemGetInfo failed there)
    for pattern in ("amdhip64*.dll", "amd_comgr*.dll", "rocm_kpack*.dll"):
        for dll in bindir.glob(pattern):
            try:
                shutil.copy2(dll, dest)
            except OSError as e:                   # (in use: a program still running keeps the one it has)
                warn(f"could not copy {dll.name} next to {dest} ({e})")


def compile_engine_hip(pc: dict, llama: Path, src: str, soft=False, target: str = "mntq") -> dict | None:
    cmake = pick_cmake()
    if not cmake:
        fail("CMake 3.24 or newer is needed")
    root, clang, bindir, env = hip_toolchain(pc)
    conf = [cmake]
    if WIN:
        # as tools\hip\build_mntq_windows.bat, which built it on Windows (#54): ROCm's clang for the host code too, in
        # Visual Studio's environment (cmake_steps), with Ninja, the paths with forward slashes; AVX2 ggml
        ninja = venv_tool("ninja") or shutil.which("ninja")
        if not ninja:
            fail("Ninja is needed to compile the HIP engine on Windows", f"run {ME} --setup again (pip puts it into .venv)")
        bitcode = Path(env["HIP_DEVICE_LIB_PATH"])
        conf += ["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={Path(ninja).as_posix()}",
                 f"-DCMAKE_C_COMPILER={(clang.parent / 'clang.exe').as_posix()}",
                 f"-DCMAKE_CXX_COMPILER={clang.as_posix()}", f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={root.as_posix()}",
                 "-DSTRATA_PORTABLE=ON"]
        if " " not in str(root) + str(bitcode):        # (with a space in them, clang takes HIP_PATH and the above)
            conf.append(f"-DCMAKE_HIP_FLAGS=--rocm-path={root.as_posix()} --rocm-device-lib-path={bitcode.as_posix()}")
    conf += ["-S", str(ROOT), "-B", str(BUILD), "-DCMAKE_BUILD_TYPE=Release",
             "-DSTRATA_ENABLE_HIP=ON", "-DSTRATA_ENABLE_CUDA=OFF", "-DSTRATA_PREFILL_MMQ=ON",
             "-DSTRATA_NATIVE_EXPERTS=ON", "-DSTRATA_BUILD_TESTS=OFF",
             f"-DCMAKE_HIP_ARCHITECTURES={';'.join(pc['archs'])}",
             f"-DCMAKE_HIP_COMPILER={clang.as_posix()}", f"-DCMAKE_PREFIX_PATH={root.as_posix()}",
             f"-DSTRATA_GGML_DIR={llama.as_posix()}"]
    if not WIN and root == Path("/usr"):   # a distribution's ROCm: CMake's HIP check looks for hip-lang under this root
        conf.append(f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={root.as_posix()}")
    jobs = max(1, min(4, (os.cpu_count() or 4) // 2))
    say("  Compiling Mantiq for AMD " + ", ".join(pc["archs"]) + " ...")
    vcvars = S.find_vcvars(cuda=False) if WIN else None
    if cmake_steps(conf, [cmake, "--build", str(BUILD), "--target", target, "--parallel", str(jobs)], env,
                   "build-mntq-hip.bat", vcvars=vcvars):
        if soft:
            warn("HIP rebuild failed; starting the previous engine")
            return None
        fail("the HIP engine build failed", "see the compiler output above" +
             (" - " + VS2026_HIP_HINT if vs_2026(vcvars) else ""))
    if WIN:
        copy_hip_dlls(bindir, EXE.parent)              # (lib_dirs keeps the libraries)
    old = read_json(STAMP)   # (the targets compiled from this source: a GLM-5.3-Flash and a DeepSeek setup share it)
    same = old.get("backend") == "hip" and old.get("src") == src and old.get("archs") == pc["archs"]
    meta = {"backend": "hip", "src": src, "archs": pc["archs"], "rocm": str(root),
            "gpu_ids": [g["index"] for g in pc["gpus"]], "llama": str(llama),
            "lib_dirs": [str(bindir if WIN else root / "lib")], "date": time.strftime("%Y-%m-%d %H:%M"),
            "targets": sorted({target} | (set(old.get("targets") or ["mntq"]) if same else set()))}
    atomic_write_json(STAMP, meta)
    ok(f"engine compiled: {exe_for_target(target)}")
    return meta


def compile_engine_metal(llama: Path, src: str, soft=False) -> dict | None:
    """`mntq-metal` (GLM-5.3-Flash on ggml's Metal backend) in build-metal/; the commands are printed as they run.
    soft: a failure warns and returns None (the engine compiled before keeps working) instead of stopping."""
    cmake = pick_cmake()
    if cmake is None:
        fail("CMake 3.24 or newer is needed", f"pip installs one into .venv: run {ME} --setup")
    gen = cached_generator()
    ninja = venv_tool("ninja") or shutil.which("ninja")
    conf = [cmake]
    if ninja and gen in (None, "Ninja"):
        conf += ["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja}"]
    conf += ["-S", str(ROOT), "-B", str(BUILD), "-DMNTQ_ENABLE_METAL=ON",
             f"-DMNTQ_GGML_DIR={llama}", "-DCMAKE_BUILD_TYPE=Release"]
    say("  Compiling Mantiq for Apple Silicon (Metal) ... (a few minutes first time)")
    if cmake_steps(conf, [cmake, "--build", str(BUILD), "--target", "mntq-metal", "--parallel", str(os.cpu_count() or 4)],
                   dict(os.environ), ""):
        if soft:
            warn("the Metal engine's rebuild failed; starting the previous engine")
            return None
        fail("the Metal engine build failed", "see the compiler output above (no compiler: xcode-select --install)")
    meta = {"backend": "metal", "src": src, "llama": str(llama), "version": mntq_version(),
            "date": time.strftime("%Y-%m-%d %H:%M"), "targets": ["mntq-metal"]}
    atomic_write_json(STAMP, meta)
    ok(f"engine compiled: {EXE}")
    return meta


def compile_engine_cpu(llama: Path, src: str, soft=False) -> dict | None:
    """`mntq-cpu`: the same engine as mntq-metal, on ggml's CPU backend alone (MNTQ_ENABLE_CPU,
    cmake/cpu_backend.cmake) in build-cpu/; the commands are printed as they run.  soft: a failure warns and returns
    None (the engine compiled before keeps working) instead of stopping."""
    cmake = pick_cmake()
    if cmake is None:
        fail("CMake 3.24 or newer is needed", f"pip installs one into .venv: run {ME} --setup")
    gen = cached_generator()
    ninja = venv_tool("ninja") or shutil.which("ninja")
    conf = [cmake]
    if ninja and gen in (None, "Ninja"):
        conf += ["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja}"]
    conf += ["-S", str(ROOT), "-B", str(BUILD), "-DMNTQ_ENABLE_CPU=ON",
             f"-DMNTQ_GGML_DIR={llama}", "-DCMAKE_BUILD_TYPE=Release"]
    say("  Compiling Mantiq for this PC's CPU (ggml's CPU backend: AVX2/NEON, no GPU) ... (a few minutes first time)")
    vcvars = S.find_vcvars(cuda=False) if WIN else None
    if cmake_steps(conf, [cmake, "--build", str(BUILD), "--target", "mntq-cpu", "--parallel", str(os.cpu_count() or 4)],
                   dict(os.environ), "build-mntq-cpu.bat", vcvars=vcvars):
        if soft:
            warn("the CPU engine's rebuild failed; starting the previous engine")
            return None
        fail("the CPU engine build failed", "see the compiler output above")
    meta = {"backend": "cpu", "src": src, "llama": str(llama), "version": mntq_version(),
            "date": time.strftime("%Y-%m-%d %H:%M"), "targets": ["mntq-cpu"]}
    atomic_write_json(STAMP, meta)
    ok(f"engine compiled: {EXE}")
    return meta


def compile_engine_vulkan(llama: Path, src: str, soft=False) -> dict | None:
    """`mntq-vulkan`: the same engine as mntq-cpu and mntq-metal, on ggml's Vulkan backend (MNTQ_ENABLE_VULKAN,
    cmake/vulkan_backend.cmake) in build-vulkan/ - for a GPU with no CUDA (and no HIP); the commands are printed as
    they run.  soft: a failure warns and returns None (the engine compiled before keeps working) instead of stopping."""
    cmake = pick_cmake()
    if cmake is None:
        fail("CMake 3.24 or newer is needed", f"pip installs one into .venv: run {ME} --setup")
    gen = cached_generator()
    ninja = venv_tool("ninja") or shutil.which("ninja")
    conf = [cmake]
    if ninja and gen in (None, "Ninja"):
        conf += ["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja}"]
    conf += ["-S", str(ROOT), "-B", str(BUILD), "-DMNTQ_ENABLE_VULKAN=ON",
             f"-DMNTQ_GGML_DIR={llama}", "-DCMAKE_BUILD_TYPE=Release"]
    env = dict(os.environ)
    sdk = vulkan_sdk()
    if sdk:                                            # find_package(Vulkan), in ggml's own CMakeLists, reads it
        env["VULKAN_SDK"] = str(sdk)
    say("  Compiling Mantiq for this PC's GPU (ggml's Vulkan backend: no CUDA, no HIP) ... (a few minutes first time)")
    vcvars = S.find_vcvars(cuda=False) if WIN else None
    if cmake_steps(conf, [cmake, "--build", str(BUILD), "--target", "mntq-vulkan", "--parallel", str(os.cpu_count() or 4)],
                   env, "build-mntq-vulkan.bat", vcvars=vcvars):
        if soft:
            warn("the Vulkan engine's rebuild failed; starting the previous engine")
            return None
        fail("the Vulkan engine build failed",
             "see the compiler output above (glslc and the Vulkan headers are the SDK's: https://vulkan.lunarg.com)")
    meta = {"backend": "vulkan", "src": src, "llama": str(llama), "version": mntq_version(),
            "date": time.strftime("%Y-%m-%d %H:%M"), "targets": ["mntq-vulkan"]}
    atomic_write_json(STAMP, meta)
    ok(f"engine compiled: {EXE}")
    return meta


def build_step(a, pc, llama: Path, target: str = "mntq") -> dict:
    step(4, "the engine")
    src = S.source_hash(S.ENGINE_SOURCES)              # src/, include/, third_party/ggml, CMakeLists.txt
    meta = read_json(STAMP)
    exe = exe_for_target(target)
    if pc.get("backend") == "metal":
        if exe.exists() and not a.rebuild and meta.get("backend") == "metal" and meta.get("src") == src:
            ok(f"Metal engine already compiled: {exe}")
            return meta
        return compile_engine_metal(llama, src)
    if pc.get("backend") == "cpu":
        if exe.exists() and not a.rebuild and meta.get("backend") == "cpu" and meta.get("src") == src:
            ok(f"CPU engine already compiled: {exe}")
            return meta
        return compile_engine_cpu(llama, src)
    if pc.get("backend") == "vulkan":
        if exe.exists() and not a.rebuild and meta.get("backend") == "vulkan" and meta.get("src") == src:
            ok(f"Vulkan engine already compiled: {exe}")
            return meta
        return compile_engine_vulkan(llama, src)
    if pc.get("backend") == "hip":
        if (exe.exists() and not a.rebuild and meta.get("backend") == "hip" and meta.get("src") == src
                and meta.get("archs") == pc["archs"] and meta.get("rocm") == pc["rocm"]
                and target in (meta.get("targets") or ["mntq"])):
            ok(f"HIP engine already compiled: {exe}")
            return meta
        return compile_engine_hip(pc, llama, src, target=target)
    lite = q4lite_exe()
    if pc.get("backend") in (None, "cuda") and lite is not None and exe.resolve() == lite.resolve():
        # build/ holds the q4_lite build (the merged qwen engine): compiling the canonical geometry
        # into it would overwrite that exe, so setup keeps it as the engine for qwen models.  GLM and
        # the canonical Flash-Next shape still need the canonical build (build-mntq.bat, into build/).
        ok(f"q4_lite engine already compiled: {exe} (build/ is the q4_lite build - Qwen4 and qwen35moe; "
           "the canonical GLM/Flash-Next engine is build-mntq.bat's)")
        return meta
    if (exe.exists() and not a.rebuild and meta.get("src") == src and set(pc["archs"]) <= set(meta.get("archs", []))
            and target in (meta.get("targets") or ["mntq"])
            and (not a.nvcc or a.nvcc == meta.get("nvcc"))
            and (not a.host_compiler or a.host_compiler == meta.get("host_compiler"))):
        ok("engine already compiled for " + ", ".join(f"sm_{x}" for x in meta["archs"]) + f": {exe}")
        return meta
    nvcc, hc = toolchain_for(pc["archs"], a.nvcc, a.host_compiler)
    pc["nvcc"] = nvcc or pc["nvcc"]
    return compile_engine(pc["archs"], [g["index"] for g in pc["gpus"]], pc["nvcc"], hc, llama, src, target=target)


def refresh_engine(cfg: dict) -> None:
    """At a start: the engine's source changed since it was compiled (a git pull) - compile what changed.  Also when
    the stamp has this source but not this target: another model's start compiled only its own engine after the pull
    (the targets share one stamp), so this one is still the old build."""
    meta = read_json(STAMP)
    exe = Path(cfg["exe"]).resolve()
    target = "mntq-ds4" if exe == DS4_EXE.resolve() else "mntq-mm3" if exe == MM3_EXE.resolve() else "mntq"
    lite = q4lite_exe()
    if lite is not None and exe.resolve() == lite.resolve():
        return   # the q4_lite build (in build/ now): a canonical recompile would overwrite its geometry
    if not meta or exe not in (EXE.resolve(), DS4_EXE.resolve(), MM3_EXE.resolve()):
        return
    src = S.source_hash(S.ENGINE_SOURCES)
    # (a ggml backend's build folder holds one engine only, and its stamp names that engine mntq-cpu / mntq-metal /
    # mntq-vulkan: the targets check below is the CUDA / HIP one - applying it here rebuilt the ggml engine at every
    # start, and in a package that ships it compiled, without llama.cpp's source, that rebuild only warned)
    if meta.get("src") == src and (cfg.get("backend") in GGML_BACKENDS or target in (meta.get("targets") or ["mntq"])):
        return
    if cfg.get("backend") == "hip":
        root = Path(meta.get("rocm") or "/opt/rocm")
        llama = Path(meta.get("llama") or ROOT / "third_party/llama.cpp")
        if hip_clang(root) is None or not (llama / "ggml/CMakeLists.txt").exists():
            warn("HIP compiler or llama.cpp source is missing; starting the previous engine")
            return
        pc = {"rocm": str(root), "archs": meta["archs"],
              "gpus": [{"index": i} for i in cfg.get("gpu", [0])]}
        if WIN and meta.get("lib_dirs"):
            pc["rocm_bin"] = meta["lib_dirs"][0]
        compile_engine_hip(pc, llama, src, soft=True, target=target)
        return
    if cfg.get("backend") == "metal":
        llama = Path(meta.get("llama") or ROOT / "third_party/llama.cpp")
        if not (llama / "ggml/CMakeLists.txt").exists():
            warn("llama.cpp's source is missing; starting the previous engine")
            return
        compile_engine_metal(llama, src, soft=True)
        return
    if cfg.get("backend") == "cpu":
        llama = Path(meta.get("llama") or ROOT / "third_party/llama.cpp")
        if not (llama / "ggml/CMakeLists.txt").exists():
            warn("llama.cpp's source is missing; starting the previous engine")
            return
        compile_engine_cpu(llama, src, soft=True)
        return
    if cfg.get("backend") == "vulkan":
        llama = Path(meta.get("llama") or ROOT / "third_party/llama.cpp")
        if not (llama / "ggml/CMakeLists.txt").exists():
            warn("llama.cpp's source is missing; starting the previous engine")
            return
        compile_engine_vulkan(llama, src, soft=True)
        return
    say("  The engine's source changed since it was compiled (an update): compiling what changed ...")
    nvcc, llama = meta.get("nvcc"), Path(meta.get("llama") or ROOT / "third_party" / "llama.cpp")
    if not nvcc or not Path(nvcc).exists() or not (llama / "ggml" / "CMakeLists.txt").exists():
        warn("the compiler or llama.cpp's source it was built with is gone: starting the engine compiled before "
             f"({ME} --setup --rebuild compiles it again)")
        return
    gpu_ids = meta.get("gpu_ids") or (cfg.get("gpu") if isinstance(cfg.get("gpu"), list) else [0])
    compile_engine(meta["archs"], gpu_ids, nvcc, meta.get("host_compiler"), llama, src, soft=True, target=target)


def compile_vision(pc, meta, llama: Path, src: str) -> bool:
    """mntq-vision: llama.cpp's mtmd at the pinned commit with GLM-5.3-Flash's vision tower added
    (tools/vision/glm5next_patch.py, idempotent), for the same GPUs and toolkit as the engine.  A CPU (or Vulkan) lane
    builds it for ggml's CPU kernels alone (no CUDA toolkit: STRATA_VISION_CUDA off)."""
    if not (llama / "tools" / "mtmd").is_dir():
        # A portable download ships llama.cpp's gguf-py alone (never its source), so a shipped encoder is the only
        # one such a tree has: one it no longer matches (an edited tools/vision, say) cannot be compiled here -
        # say so and read text only, rather than fail the whole add on a missing anchor.
        warn(f"llama.cpp's source is not in this tree ({llama} has no tools/mtmd): the image encoder cannot be "
             f"compiled here - the model reads text only (a package that ships {VEXE.name} under build-vision/ "
             "needs no compile)")
        return False
    cmake = pick_cmake()
    if cmake is None:
        return False
    run([sys.executable, str(ROOT / "tools" / "vision" / "glm5next_patch.py"), str(llama)])
    gen = re.search(r"^CMAKE_GENERATOR:INTERNAL=(.*)$", (VBUILD / "CMakeCache.txt").read_text(errors="replace"), re.M) \
        if (VBUILD / "CMakeCache.txt").exists() else None
    ninja = venv_tool("ninja") or shutil.which("ninja")
    conf = [cmake]
    use_ninja = bool(ninja) and (gen is None or gen.group(1).strip() == "Ninja")
    if use_ninja:
        conf += ["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja}"]
    # Ninja is single-config and puts a Release build straight in bin/. Without it (a portable whose pip install of
    # ninja left no binary, say) cmake picks a multi-config generator - Visual Studio on Windows, Xcode on macOS -
    # which ignores -DCMAKE_BUILD_TYPE and appends the configuration's name to the output directory: the build below
    # asks for Release explicitly, and tools/vision/CMakeLists.txt keeps the exe in bin/ for those generators too.
    gen_name = gen.group(1).strip() if gen else ("Visual Studio" if WIN and not use_ninja else "")
    multi = gen_name == "Xcode" or gen_name == "Ninja Multi-Config" or gen_name.startswith("Visual Studio")
    metal = pc.get("backend") == "metal"
    cpu_only = pc.get("backend") in ("cpu", "vulkan")   # (a CPU / Vulkan lane: ggml's CPU kernels, no toolkit)
    archs = meta.get("archs") or pc.get("archs") or []
    conf += ["-S", str(ROOT / "tools" / "vision"), "-B", str(VBUILD), "-DCMAKE_BUILD_TYPE=Release",
             f"-DLLAMA_DIR={llama}"]
    if os.environ.get("STRATA_PORTABLE"):
        # The pack ships this encoder to other PCs, where nothing is installed: /MT (no VC++ redist) and ggml's CPU
        # kernels without OpenMP (no vcomp140.dll), exactly as the portable engine (build-q4lite-portable.bat).  A
        # user's own build leaves it off - their machine has the runtime, and the flag only slows the build.
        conf.append("-DSTRATA_PORTABLE=ON")
    hip = pc.get("backend") == "hip"
    env = vcvars = bindir = None
    if hip:
        conf += ["-DSTRATA_VISION_HIP=ON",
                 "-DSTRATA_VISION_HIP_TARGETS=" + ";".join(str(x) for x in archs),
                 "-DAMDGPU_TARGETS=" + ";".join(str(x) for x in archs),
                 "-DCMAKE_HIP_ARCHITECTURES=" + ";".join(str(x) for x in archs)]
        if WIN:
            # ggml's HIP backend compiles its kernels as C++ on Windows (CMake has no HIP language there): ROCm's
            # clang for C and C++, in Visual Studio's environment, as the engine (compile_engine_hip)
            root, clang, bindir, env = hip_toolchain(pc)
            conf += [f"-DCMAKE_C_COMPILER={(clang.parent / 'clang.exe').as_posix()}",
                     f"-DCMAKE_CXX_COMPILER={clang.as_posix()}", f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={root.as_posix()}"]
            vcvars = S.find_vcvars(cuda=False)
        else:
            conf.append("-DCMAKE_EXE_LINKER_FLAGS=-no-pie")
        if S.ARM and S.arm_cpu_arch():
            conf.append(f"-DGGML_CPU_ARM_ARCH={S.arm_cpu_arch()}")
    elif cpu_only:
        # A CPU (or Vulkan) lane builds the encoder for ggml's CPU kernels alone: tools/vision/CMakeLists.txt defaults
        # STRATA_VISION_CUDA to OFF, so no CUDA toolkit is needed (no nvcc), and the engine reads the picture rows the
        # encoder writes (GENI) exactly as the CUDA lane's does.
        conf.append("-DSTRATA_VISION_CUDA=OFF")
        if S.ARM and S.arm_cpu_arch():
            conf.append(f"-DGGML_CPU_ARM_ARCH={S.arm_cpu_arch()}")
    elif not metal:                                    # (macOS: ggml builds its Metal backend by default, no CUDA)
        conf += ["-DSTRATA_VISION_CUDA=ON",
                 "-DCMAKE_CUDA_ARCHITECTURES=" + ";".join(str(x) for x in archs),
                 f"-DCMAKE_CUDA_COMPILER={meta.get('nvcc') or pc['nvcc']}",
                 *toolkit_root_defs(meta.get('nvcc') or pc['nvcc'])]
        if S.ARM and S.arm_cpu_arch():
            conf.append(f"-DGGML_CPU_ARM_ARCH={S.arm_cpu_arch()}")
    if meta.get("host_compiler") and not metal and not hip and not cpu_only:
        conf.append(f"-DCMAKE_CUDA_HOST_COMPILER={shutil.which(meta['host_compiler']) or meta['host_compiler']}")
    jobs = max(2, min((os.cpu_count() or 4) // 2, int(mem_gb()[0] // 4) or 2))
    say("  Compiling the vision encoder (llama.cpp's image library with ggml's " +
        ("Metal backend: a minute or two" if metal else
         "CPU kernels: a few minutes" if cpu_only else
         ("HIP" if hip else "CUDA") + " kernels: 10-20 minutes") +
        ", once) ...")
    build = [cmake, "--build", str(VBUILD), "--target", "mntq-vision", "--parallel", str(jobs)]
    if multi:                                          # a multi-config generator builds Debug unless told otherwise
        build += ["--config", "Release"]
    if cmake_steps(conf, build,
                   dict(os.environ) if metal else env, "" if metal else "build-mntq-vision.bat", vcvars=vcvars,
                   nvcc=None if metal or hip or cpu_only else meta.get("nvcc") or pc["nvcc"]):
        return False
    if bindir is not None and VEXE.exists():
        copy_hip_dlls(bindir, VEXE.parent)
    atomic_write_json(VSTAMP, {"src": src, "archs": archs, "llama": str(llama),
                           "backend": pc.get("backend"),
                           "date": time.strftime("%Y-%m-%d %H:%M")})


    return VEXE.exists()

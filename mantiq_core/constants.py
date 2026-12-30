"""Mantiq constants and model tables.

Extracted verbatim from the monolithic mntq.py (the repository-root entry point): every constant,
model dictionary (MODELS, DS4_*, MM3_*, QWEN_*) and compiled regex, with its comments and pinned
sha256 checksums unchanged.  This module is the bottom of mantiq_core's dependency graph: it
imports only the standard library and the installer helpers in setup.py / tools/, nothing from
the other mantiq_core modules.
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

# HERE is the repository root (this file's parent's parent), as it was when mntq.py sat in the root.
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))
import calibrate_draft as CD  # noqa: E402  the speed calibration: DFlash2 or the MTP block on this PC
import calibrate_ds4 as CDS  # noqa: E402  DeepSeek's: the DSpark drafter or none, on this PC
import calibrate_ds4_tp as CAL4  # noqa: E402  DeepSeek's: --tp and the CPU threads (./mntq.sh --calibrate)
import calibrate_glm as CAL  # noqa: E402  the CPU lane's tuning for this PC (./mntq.sh --calibrate)
import calibrate_mm3_prefill as CPF  # noqa: E402  MiniMax's: how this PC reads prompts fastest (chunk, GEMMs)
import mntq_import as MI  # noqa: E402  --import-model: model files downloaded some other way, found by size + sha256
import mntq_names as N  # noqa: E402  the settings' names users see (MNTQ_*) and the older ones the code reads
import mntq_quants as Q  # noqa: E402  the quants' names users see (MiniMax M3.1 · Maya-XS) and the older ones as aliases

import setup as S  # noqa: E402  Strata's installer: PC checks, pip, llama.cpp, downloads (nothing runs on import)
from setup import ask, fail, ok, run, say, step, warn  # noqa: E402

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
    'GLM_PROFILE_LAYERS', 'HERE', 'HF', 'HIP_ARCHS',
    'HIP_ARCHS_UNVALIDATED', 'HIP_ARCHS_WAVE64', 'KV_STREAMING', 'MAX_GPUS',
    'ME', 'MI', 'MIN_CC', 'MM3',
    'MM3_ALL_PLATFORMS', 'MM3_COMPANIONS', 'MM3_CONTEXTS', 'MM3_DEFAULT_CONTEXT',
    'MM3_DIR', 'MM3_EFFORT', 'MM3_EXE', 'MM3_GGUF_MANIFEST',
    'MM3_GGUF_MIN_CC', 'MM3_GGUF_PACK_TOOLS', 'MM3_INDEX_BYTES', 'MM3_KV_BYTES',
    'MM3_KV_FORMAT', 'MM3_KV_RING', 'MM3_MANIFEST', 'MM3_MEMORY_GB',
    'MM3_MIN_CC', 'MM3_MIN_CC_NOW', 'MM3_MODEL_NAME', 'MM3_PACK_TOOLS',
    'MM3_PARALLEL_VRAM_SHARE', 'MM3_PROFILE', 'MM3_QUANTS', 'MM3_SAMPLING',
    'MM3_TESTED_CONTEXT', 'MM3_TEST_CC_ENV', 'MM3_VISION_FILES', 'MM3_WIN_APU_KV_SHARE',
    'MODELS', 'MODELS_BY_HAND', 'MODEL_NAME', 'N',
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
    'STAT_DECODE', 'STOP_WAIT_S', 'SWITCH_FILE', 'THEROCK_INDEX',
    'THEROCK_VERSION', 'TUI_WHEELS', 'UPDATE_EXIT', 'VALIDATED_CC',
    'VBUILD', 'VERIFIED', 'VEXE', 'VS2026_HIP_HINT',
    'VSTAMP', 'WIN', '_number', 'annotations',
    'argparse', 'ask', 'ctypes', 'fail',
    'importlib', 'json', 'math', 'ok',
    'os', 'platform', 'qwen_moe_key', 'qwen_moe_model',
    'qwen_moe_pack_mtp', 're', 'run', 'say',
    'shlex', 'shutil', 'signal', 'socket',
    'step', 'struct', 'subprocess', 'sys',
    'tempfile', 'time', 'warn',
]

WIN = S.WIN
ME = "START-MNTQ.bat" if WIN else "./mntq.sh"      # how this is started, for the messages
UPDATE_EXIT = 75                                   # the server's exit after the dashboard updated Mantiq (serve/update.py)
RESTART_EXIT = 76                                  # ... after it saved a new port: start again on the saved one
SWITCH_FILE = ".mntq-switch.json"                  # ... or the Models page's note: the config to start (serve/models.py)
ROOT = S.ROOT
BUILD = ROOT / "build"
EXE = BUILD / ("mntq.exe" if WIN else "mntq")
STAMP = BUILD / "MNTQ-BUILD.json"                  # what the engine in build/ was compiled from and for
VBUILD = ROOT / "build-vision"
VEXE = VBUILD / "bin" / ("mntq-vision.exe" if WIN else "mntq-vision")  # the image encoder (llama.cpp's mtmd)
_unified_vexe = BUILD / ("mntq-vision.exe" if WIN else "mntq-vision")
if _unified_vexe.is_file():   # unified layout: the encoder beside the engine, sharing its CUDA DLLs
    VEXE = _unified_vexe
VSTAMP = VBUILD / "MNTQ-BUILD.json"
MIN_CC = 60                                        # Pascal and newer (the GLM path; see arch_setting) ...
VALIDATED_CC = 70                                  # ... Volta (V100) and newer validated, Pascal experimental (#212)
MAX_GPUS = 16                                      # the layer split's parts at most (glm_model.hpp, kMaxParts)
HIP_ARCHS = ("gfx1100", "gfx1201", "gfx1151")        # Mantiq also supports Strix Halo (unified memory)
HIP_ARCHS_UNVALIDATED = ("gfx1030",)               # RDNA 2 (RX 6800 / 6900, Radeon PRO V620 / W6800), experimental: not
                                                   # validated on a card; no matrix cores, the portable kernels; compiled
                                                   # only when such a GPU is chosen
HIP_ARCHS_WAVE64 = ("gfx908", "gfx906", "gfx942", "gfx950")  # CDNA 1 (MI100), Vega 20 (gfx906), CDNA 3 (MI300X / MI325X),
                                                   # CDNA 4 (MI350X / MI355X): wave64, run through the hip_compat layer's
                                                   # logical-32-lane half-wavefront warp mapping; experimental
PY_PACKAGES = list(S.PY_PACKAGES)                  # (pillow: pictures in formats other than JPEG/PNG/BMP/GIF)
# The module each of those packages provides, for asking Python itself what is really there: a portable package
# ships them ready to import and never wrote .strata-pip.json (S.pip_install's record of what pip installed), and its
# Python carries no pip at all - checking that stamp alone had the no-model start pip-install packages it already had,
# which failed.  cmake and ninja are build tools, not imports, and are deliberately not here
PACKAGE_MODULES = {"numpy": "numpy", "jinja2": "jinja2", "regex": "regex", "pyyaml": "yaml", "tqdm": "tqdm",
                   "requests": "requests", "pillow": "PIL", "psutil": "psutil", "jsonschema>=4.18,<5": "jsonschema"}
CONTEXTS = [8192, 32768, 65536, 131072]
DEFAULT_CONTEXT = 32768
# KV streaming, on in every config (--kv-streaming on): the attention layers' latent cache lives in RAM and 32768
# positions of each layer in VRAM (--kv-resident N, beside it, sets another window) - from a context above that (a
# shorter one is not streamed); 12 KB of RAM a context token, 1.6 GB at 128K.  "--kv-streaming", "off" in the config's
# args turns it off; a setup again keeps what the config says
KV_STREAMING = "on"
MODEL_NAME = "glm-5.3-flash"
SAMPLING, EFFORT = Q.MODEL_DEFAULTS["glm"]        # GLM's own sampling (its generation_config) and level (Max) -
#                                                    the dashboard's and the API's defaults for requests that set none
HF = "https://huggingface.co/{repo}/resolve/{revision}/{path}"
# The models the installer can download: Mantiq's own quants, made from Z.ai's FP8 release (their model card
# has the measurements against it).
# Another glm5-next GGUF can be used with --gguf-dir (experimental).  "folder": the files' folder in the repo ("" =
# its top).  "file": the names on Hugging Face, with the quant label its file list groups (and adds up) them by -
# one label per model; "was": the names they had there before (v1.0.18 and earlier: no label; v1.0.19: Maya-S24 as
# IQ2_XXS, which Hugging Face added to Maya-S's) - a download under them is used as it is.  "sha256" per file name (the
# Hugging Face one): every download is verified; a list holds every version published (v1.0.28: the first shards' header
# names the architecture "glm5-next", as llama.cpp does - the data is the same, so a download of either is good).  "vision": the image encoder's files (the mmproj,
# made from the official vision tower, and the tokenizer it reads its markers with) - from "repo" / "revision" when
# it names them, else the model's own repo.
MODELS = {
    "Mantiq-S-v2-IQ2_XXS": {
        "about": "Maya-S, Mantiq's compact quant: error-feedback-rounded IQ2_XXS gate/up experts, "
                 "IQ2_S/IQ3_XXS down projections, Q6_K attention, the MTP draft block, made from Z.ai's FP8 release",
        "repo": "peasantsmith/GLM-5.3-Flash-Maya-GGUF", "revision": "main", "folder": "Maya-S-v2-IQ2_XXS",
        "file": "GLM-5.3-Flash-Maya-S-v2-IQ2_XXS-{i:05d}-of-{n:05d}.gguf", "shards": 3, "download_gb": 96.5,
        "sha256": {
            "GLM-5.3-Flash-Maya-S-v2-IQ2_XXS-00001-of-00003.gguf":
                ["e56ef50efd71d81ddf6249e08bd2ef5af96ed348c2b7a004491d46168d0ecaa7",    # "glm5-next" (v1.0.28)
                 "a507f2b7b25e04624ee55c631d3b281caea7cfffc747e5247970cd5a7ea91b3f"],   # "glm5next", before
            "GLM-5.3-Flash-Maya-S-v2-IQ2_XXS-00002-of-00003.gguf":
                "2d65d88a69f8dc124c8d24bd33b33161ddab218918b4253ad4f500aeede84df5",
            "GLM-5.3-Flash-Maya-S-v2-IQ2_XXS-00003-of-00003.gguf":
                "a6a981c4fee7a53d78bdbd97d8f465d48ddf439cf938ff90617f395e0351b5a6"},
        "vision": {
            "folder": "vision", "mmproj": "mmproj-GLM-5.3-Flash-F16.gguf", "vocab": "GLM-5.3-Flash-vocab.gguf",
            "download_gb": 1.14,
            "sha256": {"mmproj-GLM-5.3-Flash-F16.gguf":
                           "3627575df16bd152db0f3fd7e488d270b33f3a9e6c7fa3b1b8ac381faafde882",
                       "GLM-5.3-Flash-vocab.gguf":
                           "8f53cb1bd2e631c14ef413e3284735d9e53f3c508d07a6f609e705b487105912"}}},
    "Mantiq-S24": {
        "about": "Maya-S24, Maya-S with Q4_K attention and shared experts: about 1.5 GB less that stays on the GPU, so "
                 "24 GB cards hold more experts (decode about 14% faster there, 11% on 32 GB), close to Maya-S in "
                 "quality",
        "repo": "peasantsmith/GLM-5.3-Flash-Maya-GGUF", "revision": "main", "folder": "Maya-S24",
        "file": "GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-{i:05d}-of-{n:05d}.gguf",
        "was": ["GLM-5.3-Flash-Maya-S24-IQ2_XXS-{i:05d}-of-{n:05d}.gguf",
                "GLM-5.3-Flash-Maya-S24-{i:05d}-of-{n:05d}.gguf"], "shards": 3, "download_gb": 94.7,
        "sha256": {
            "GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-00001-of-00003.gguf":
                ["8ebd5c74bcf65ece2a8699b7b6fd2b8d177f350ed252cee252fdd99b86a0138c",
                 "3dc347757686c1435eae36c4872f5c151191cc5063bc188ce699b97700aae076"],
            "GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-00002-of-00003.gguf":
                "4bd445da3a0128a9c5b32228c924e0a622aa4a132c7a8dc9a2c207a4beea8e34",
            "GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-00003-of-00003.gguf":
                "a6fd4e88007ac49b431c7d02be34e43ab7a09224d53a0c52782327613cb41917"},
        "vision": {
            "folder": "vision", "mmproj": "mmproj-GLM-5.3-Flash-F16.gguf", "vocab": "GLM-5.3-Flash-vocab.gguf",
            "download_gb": 1.14,
            "sha256": {"mmproj-GLM-5.3-Flash-F16.gguf":
                           "3627575df16bd152db0f3fd7e488d270b33f3a9e6c7fa3b1b8ac381faafde882",
                       "GLM-5.3-Flash-vocab.gguf":
                           "8f53cb1bd2e631c14ef413e3284735d9e53f3c508d07a6f609e705b487105912"}}},
    "Mantiq-XS-IQ1_S": {
        "about": "Maya-XS, Mantiq's smallest GLM quant: about 73 GB, for PCs with 64 GB of RAM and a 24 GB "
                 "card at 128K context (KV cache in int8; thinking budget 8192)",
        "repo": "peasantsmith/GLM-5.3-Flash-Maya-GGUF", "revision": "6728cf78a5b198a6a6f84b7fb88956a17ec56521",
        "folder": "Maya-XS", "file": "GLM-5.3-Flash-Maya-XS-IQ1_S-{i:05d}-of-{n:05d}.gguf", "shards": 2,
        "download_gb": 73.4, "kv": "int8", "context": 131072, "min_ram_gb": 64, "min_vram_gb": 24,
        "sha256": {
            "GLM-5.3-Flash-Maya-XS-IQ1_S-00001-of-00002.gguf": "711b427e55fa6da1cbe28933eb00174424f6201f0210b5e4a216d5e33b6222c7",
            "GLM-5.3-Flash-Maya-XS-IQ1_S-00002-of-00002.gguf": "a9841bc37abef5e3e5bc84e49e753b67f7e249098e8e9bc3dd17415104112885"},
        "vision": {
            "repo": "peasantsmith/GLM-5.3-Flash-Maya-GGUF", "revision": "main",
            "folder": "vision", "mmproj": "mmproj-GLM-5.3-Flash-F16.gguf", "vocab": "GLM-5.3-Flash-vocab.gguf",
            "download_gb": 1.14,
            "sha256": {"mmproj-GLM-5.3-Flash-F16.gguf":
                           "3627575df16bd152db0f3fd7e488d270b33f3a9e6c7fa3b1b8ac381faafde882",
                       "GLM-5.3-Flash-vocab.gguf":
                           "8f53cb1bd2e631c14ef413e3284735d9e53f3c508d07a6f609e705b487105912"}}},
    "Mantiq-M": {
        "about": "Maya-M, Mantiq's larger quant: error-feedback-rounded IQ2_S gate/up experts, IQ3_XXS down "
                 "projections (IQ3_S in the most sensitive layers), Q6_K attention, the MTP draft block, made from "
                 "Z.ai's FP8 release",
        "repo": "peasantsmith/GLM-5.3-Flash-Maya-GGUF", "revision": "main", "folder": "Maya-M",
        "file": "GLM-5.3-Flash-Maya-M-IQ2_S-{i:05d}-of-{n:05d}.gguf",
        "was": ["GLM-5.3-Flash-Maya-M-{i:05d}-of-{n:05d}.gguf"], "shards": 3, "download_gb": 116.0,
        "sha256": {
            "GLM-5.3-Flash-Maya-M-IQ2_S-00001-of-00003.gguf":
                ["3f740d1b1022b4a0ddad50cd861bb071dd415bde94afa1292d0476641186c638",
                 "3ac0f066ec45af3432d59b33de49bdfb29156432b627240b35769c7d02cc6c02"],
            "GLM-5.3-Flash-Maya-M-IQ2_S-00002-of-00003.gguf":
                "285951d2afa0cd98285b03d0dc4aa68d83daf1a6f4a2594fe40b0cdd27ade485",
            "GLM-5.3-Flash-Maya-M-IQ2_S-00003-of-00003.gguf":
                "ebf1ce713f71207747e10eeebed87597969d8b5e1d9dd817420d2c2f7ca51e0e"},
        "vision": {
            "folder": "vision", "mmproj": "mmproj-GLM-5.3-Flash-F16.gguf", "vocab": "GLM-5.3-Flash-vocab.gguf",
            "download_gb": 1.14,
            "sha256": {"mmproj-GLM-5.3-Flash-F16.gguf":
                           "3627575df16bd152db0f3fd7e488d270b33f3a9e6c7fa3b1b8ac381faafde882",
                       "GLM-5.3-Flash-vocab.gguf":
                           "8f53cb1bd2e631c14ef413e3284735d9e53f3c508d07a6f609e705b487105912"}}},
    # Maya-M with Blackfrost_AI's weight edit, in a repo of its own (the same label as Maya-M's: Hugging Face groups by
    # it per repo); the vision files are Maya's, from the main repo
    "Mantiq-M-Derisked": {
        "about": "Maya-M-Derisked, Maya-M with a directional weight edit by Blackfrost_AI that reduces blanket "
                 "refusals: the same IQ2_S quant, files and size, some of its weights changed (experimental)",
        "repo": "peasantsmith/GLM-5.3-Flash-Maya-M-Derisked-IQ2_S-GGUF", "revision": "main", "folder": "",
        "file": "GLM-5.3-Flash-Maya-M-Derisked-IQ2_S-{i:05d}-of-{n:05d}.gguf", "shards": 3, "download_gb": 116.0,
        "sha256": {
            "GLM-5.3-Flash-Maya-M-Derisked-IQ2_S-00001-of-00003.gguf":
                "da6a9755946f85a68aed34e80e86a7cf942f4ca637e605be81481979c871591e",
            "GLM-5.3-Flash-Maya-M-Derisked-IQ2_S-00002-of-00003.gguf":
                "afc0705798bb293495168889a63186193fcd84e271aea3cde53c4814e9c96449",
            "GLM-5.3-Flash-Maya-M-Derisked-IQ2_S-00003-of-00003.gguf":
                "e397c79669b84e8f54b7c946def0ea94f59771eecd7575766a3f70abfdd12157"},
        "vision": {
            "repo": "peasantsmith/GLM-5.3-Flash-Maya-GGUF", "revision": "main",
            "folder": "vision", "mmproj": "mmproj-GLM-5.3-Flash-F16.gguf", "vocab": "GLM-5.3-Flash-vocab.gguf",
            "download_gb": 1.14,
            "sha256": {"mmproj-GLM-5.3-Flash-F16.gguf":
                           "3627575df16bd152db0f3fd7e488d270b33f3a9e6c7fa3b1b8ac381faafde882",
                       "GLM-5.3-Flash-vocab.gguf":
                           "8f53cb1bd2e631c14ef413e3284735d9e53f3c508d07a6f609e705b487105912"}}},
    "Mantiq-L": {
        "about": "Maya-L, Mantiq's largest quant: error-feedback-rounded IQ3_S gate/up experts, IQ4_XS down "
                 "projections (Q5_K in the most sensitive layers), Q6_K attention, the MTP draft block, made from "
                 "Z.ai's FP8 release",
        "repo": "peasantsmith/GLM-5.3-Flash-Maya-GGUF", "revision": "main", "folder": "Maya-L",
        "file": "GLM-5.3-Flash-Maya-L-IQ3_S-{i:05d}-of-{n:05d}.gguf",
        "was": ["GLM-5.3-Flash-Maya-L-{i:05d}-of-{n:05d}.gguf"], "shards": 4, "download_gb": 156.3,
        "sha256": {
            "GLM-5.3-Flash-Maya-L-IQ3_S-00001-of-00004.gguf":
                ["c41aeaf3a3e0022150b7c355e7f4df6c92ba68c4794e3e827e02e56b54886b9e",
                 "5fc82a6c9af4c6898e8d45cf32964f9a7b10640caf51e82be735d2d50e9f3d45"],
            "GLM-5.3-Flash-Maya-L-IQ3_S-00002-of-00004.gguf":
                "351d59366afb7be7dfc3fb7af91281f7ccf00760b17dc45f82090325a7b34f64",
            "GLM-5.3-Flash-Maya-L-IQ3_S-00003-of-00004.gguf":
                "3685962fdfeaf130b74f98d3ce703ee33d818aa9991725932cb305b7c48db8af",
            "GLM-5.3-Flash-Maya-L-IQ3_S-00004-of-00004.gguf":
                "1af62cd72de6460c85369d988abbb790d6ec3a97507df51faf9bf32aa2b600d0"},
        "vision": {
            "folder": "vision", "mmproj": "mmproj-GLM-5.3-Flash-F16.gguf", "vocab": "GLM-5.3-Flash-vocab.gguf",
            "download_gb": 1.14,
            "sha256": {"mmproj-GLM-5.3-Flash-F16.gguf":
                           "3627575df16bd152db0f3fd7e488d270b33f3a9e6c7fa3b1b8ac381faafde882",
                       "GLM-5.3-Flash-vocab.gguf":
                           "8f53cb1bd2e631c14ef413e3284735d9e53f3c508d07a6f609e705b487105912"}}},
    # turboderp's EXL3 (exllamav3) quants, read in place from their safetensors: the pack (tools/exl3_pack.py) puts a
    # small GGUF of the unquantized tensors beside them.  "files": every file of the branch with its size (what is
    # downloaded, and how a download is known whole); "revision": the branch's commit the hashes belong to.
    "EXL3-3.05bpw": {
        "about": "turboderp's EXL3 quant at 3.05 bits per weight (exllamav3's trellis format, which the engine reads "
                 "in place from its safetensors), with the MTP draft block - experimental (NVIDIA; AMD too)",
        "format": "exl3", "repo": "turboderp/GLM-5.3-Flash-exl3", "branch": "3.05bpw",
        "revision": "332ab457b709b7ba30dd9a448be5de03b80a7ac9", "folder": "", "download_gb": 125.3,
        "files": {
            "config.json": 86509, "LICENSE": 1070, "README.md": 7238, "chat_template.jinja": 8617,
            "generation_config.json": 194, "kpool_aux.safetensors": 11548768,
            "model-00001-of-00015.safetensors": 8589636152, "model-00002-of-00015.safetensors": 8588356452,
            "model-00003-of-00015.safetensors": 8590179904, "model-00004-of-00015.safetensors": 8588365508,
            "model-00005-of-00015.safetensors": 8588365508, "model-00006-of-00015.safetensors": 8588365500,
            "model-00007-of-00015.safetensors": 8590186912, "model-00008-of-00015.safetensors": 8588365508,
            "model-00009-of-00015.safetensors": 8588365508, "model-00010-of-00015.safetensors": 8588365500,
            "model-00011-of-00015.safetensors": 8590186912, "model-00012-of-00015.safetensors": 8588365508,
            "model-00013-of-00015.safetensors": 8588365508, "model-00014-of-00015.safetensors": 8590694168,
            "model-00015-of-00015.safetensors": 2059162376, "model.safetensors.index.json": 15960981,
            "mtp.safetensors": 2862645889, "processor_config.json": 909, "quantization_config.json": 47905678,
            "tokenizer.json": 20217442, "tokenizer_config.json": 761},
        "sha256": {
            "config.json":
                "0bef79e79b28fa9c51d57c49bd53adc59005c916832879ad3f0862e284a7bc06",
            "LICENSE":
                "30b85b6b9659f2e78aa259f8faf5d920a68dee7c9ced3fa6dba1f19f2bc4fca1",
            "README.md":
                "4f46db37e6a7cbe3a494d6d7f616a96f4fffe6d1de68be361199a715c8d928fc",
            "chat_template.jinja":
                "41cff9af7b3a86c96751b107a8444f245fbda0bd5320b636a5bb1f7f4ba1a5c3",
            "generation_config.json":
                "230c30609ecbbb9e6583bedde8e7bdda0c6eb8fe5fad0eaeb3d1b293d751cb4f",
            "kpool_aux.safetensors":
                "39053cd051c75e81b7e608818111a4b4c3c57da540599089419fe11b51ca02d3",
            "model-00001-of-00015.safetensors":
                "6b6b96190a5114a55d058e3f4ae8a4350ac334dfcf804f61c39d5c6e40340ba4",
            "model-00002-of-00015.safetensors":
                "29fda4953918a156758169afa120929fdd35407860eddf5cad0cb747f65475ed",
            "model-00003-of-00015.safetensors":
                "9844130df84df3138706a0a708775c8d010a7ed370539880e327cac6bec7f2b7",
            "model-00004-of-00015.safetensors":
                "4f2a6fb68fb6cceab231d9c4a54b96174b4ec2b1bbf5cf042a6e4be37c739e29",
            "model-00005-of-00015.safetensors":
                "73cd6d0b5ba7f6d0ce23982729c6342d38114dd89d8a884a2fa08133ef52b47a",
            "model-00006-of-00015.safetensors":
                "160fcfc258b61c7aa7cbc27c4d6a33daee8bfe6dbb0e7dd5e73ce901789f391e",
            "model-00007-of-00015.safetensors":
                "a94f480c4256b7e5311b5384574471caff4f4fc0def8c3e1c57c411222cb1ce4",
            "model-00008-of-00015.safetensors":
                "e513ba853f8b8cb7dac8f17ff9f281787a63cc67daea15fc288591f93eec62f5",
            "model-00009-of-00015.safetensors":
                "825928573f534c09dc8e157356359bc525e883933777fa0d09d7a30a3f13d8b0",
            "model-00010-of-00015.safetensors":
                "f82170395c010c1b40b3695bcca439ac54445b268936ee71eb48c28f347d0d0d",
            "model-00011-of-00015.safetensors":
                "240ece46708e5c41aaf365bb2659ed7da2134bc12d9fa9b5393555c103228c6f",
            "model-00012-of-00015.safetensors":
                "2738042b40d05e144e54ed3c1013831d7dc156b694a1d68a49d55b25369ac8d9",
            "model-00013-of-00015.safetensors":
                "cf097956efdf8c307a6e560786445f1715c7bba9b2bddfb300f7346b1e1eb3ba",
            "model-00014-of-00015.safetensors":
                "1add7e6d8f4866e5aeecf77ac9ca2aacce3f071455fa9c167fa9bc678551c923",
            "model-00015-of-00015.safetensors":
                "d14a0087710b04a680f2d2a8769fa26f4e53dd3c1d5ce5391798ba25da1947f4",
            "model.safetensors.index.json":
                "559538d5006f757c809ef0a545062c2f79abb0140667399d590af0da96f26735",
            "mtp.safetensors":
                "7274f06d75842edfa258830c836fd790a19324513134e05cd1e931929c4c384d",
            "processor_config.json":
                "aae38374c94b08cc9b0547c6e64f05b951bd9735cea571c6988f5ed552bed3ed",
            "quantization_config.json":
                "308d9a4b28407e2ada887f512bc8793c608586a73d9e0108ca258220ac714280",
            "tokenizer.json":
                "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d",
            "tokenizer_config.json":
                "98b1271574f41abf89427ae2dda030d94dc9478f0edc5a8bd240db213c6fd5fc"},
        # the pictures: the vision tower and its tokenizer are the same in every GLM-5.3-Flash quant
        "vision": {
            "repo": "peasantsmith/GLM-5.3-Flash-Maya-GGUF", "revision": "main", "folder": "vision",
            "mmproj": "mmproj-GLM-5.3-Flash-F16.gguf", "vocab": "GLM-5.3-Flash-vocab.gguf", "download_gb": 1.14,
            "sha256": {"mmproj-GLM-5.3-Flash-F16.gguf":
                           "3627575df16bd152db0f3fd7e488d270b33f3a9e6c7fa3b1b8ac381faafde882",
                       "GLM-5.3-Flash-vocab.gguf":
                           "8f53cb1bd2e631c14ef413e3284735d9e53f3c508d07a6f609e705b487105912"}}},
    # the same at 4.05 bits: 4-bit routed experts (3-bit at 3.05), mostly 6-bit dense weights; the indexer's kpool
    # tensors are in its shards (3.05bpw has them in kpool_aux.safetensors)
    "EXL3-4.05bpw": {
        "about": "turboderp's EXL3 quant at 4.05 bits per weight (exllamav3's trellis format, which the engine reads "
                 "in place from its safetensors), with the MTP draft block - experimental (NVIDIA; AMD too)",
        "format": "exl3", "repo": "turboderp/GLM-5.3-Flash-exl3", "branch": "4.05bpw",
        "revision": "2a30229e67012798ba9f0cd832bb78abf4c363d5", "folder": "", "download_gb": 165.2,
        "files": {
            "config.json": 86509, "LICENSE": 1070, "README.md": 7238, "chat_template.jinja": 8617,
            "generation_config.json": 194, "model-00001-of-00019.safetensors": 8587818716,
            "model-00002-of-00019.safetensors": 8587936824, "model-00003-of-00019.safetensors": 8590375904,
            "model-00004-of-00019.safetensors": 8590340084, "model-00005-of-00019.safetensors": 8590383216,
            "model-00006-of-00019.safetensors": 8587986708, "model-00007-of-00019.safetensors": 8590342372,
            "model-00008-of-00019.safetensors": 8590383800, "model-00009-of-00019.safetensors": 8587944528,
            "model-00010-of-00019.safetensors": 8590383896, "model-00011-of-00019.safetensors": 8590342356,
            "model-00012-of-00019.safetensors": 8590383392, "model-00013-of-00019.safetensors": 8587986540,
            "model-00014-of-00019.safetensors": 8590342372, "model-00015-of-00019.safetensors": 8590383888,
            "model-00016-of-00019.safetensors": 8590341500, "model-00017-of-00019.safetensors": 8587986956,
            "model-00018-of-00019.safetensors": 8590342372, "model-00019-of-00019.safetensors": 6661824340,
            "model.safetensors.index.json": 15963650, "mtp.safetensors": 3793519833, "processor_config.json": 909,
            "quantization_config.json": 47905678, "tokenizer.json": 20217442, "tokenizer_config.json": 761},
        "sha256": {
            "config.json":
                "df80c17a68120aeae4c1eca8a9aa67866603484f0487cd5458c08dfd3c45156d",
            "LICENSE":
                "30b85b6b9659f2e78aa259f8faf5d920a68dee7c9ced3fa6dba1f19f2bc4fca1",
            "README.md":
                "4f46db37e6a7cbe3a494d6d7f616a96f4fffe6d1de68be361199a715c8d928fc",
            "chat_template.jinja":
                "41cff9af7b3a86c96751b107a8444f245fbda0bd5320b636a5bb1f7f4ba1a5c3",
            "generation_config.json":
                "230c30609ecbbb9e6583bedde8e7bdda0c6eb8fe5fad0eaeb3d1b293d751cb4f",
            "model-00001-of-00019.safetensors":
                "1c7a87b0fb108521d0cf3e495ca63c37732a06744131e8933ca12d2df0d8806e",
            "model-00002-of-00019.safetensors":
                "a67cd8e559ac013fc0d1dc58b66bd105e54bee0a31147b295089b2537646d4dc",
            "model-00003-of-00019.safetensors":
                "d069cea25c6082a70b2dbc601725687f8d164a5dd047894acb58476b4175c1af",
            "model-00004-of-00019.safetensors":
                "d222d3137bec069a165219542d49d02defef2df69763464e93463a176e2ba935",
            "model-00005-of-00019.safetensors":
                "6fdd4557f29e1b77248b6bbd6b35c691ef4b1dc63b7305c9f5cb0080e1c82836",
            "model-00006-of-00019.safetensors":
                "3e9c1f39a631dedd5cce7614947d1f3eab71c93dbb4c79bd2eec0ab413236055",
            "model-00007-of-00019.safetensors":
                "62eca4decce10159107948a320083d8e9dcf60f25e058877a1662b80f1412220",
            "model-00008-of-00019.safetensors":
                "e8f8762fa1c6a698fc74d50760b82ec72d6043fb9ef6e05dac4032999f57d7c5",
            "model-00009-of-00019.safetensors":
                "f9d2e2df7fc7a65c33514a584e5a228d5eb4bec72fc516d9c649c94b06e3d00e",
            "model-00010-of-00019.safetensors":
                "5eb19bda8461e44323898172492f9f5c948f5c8ad00816b0e004feaf8b11ccfa",
            "model-00011-of-00019.safetensors":
                "f2e687a3d410af6bd48f90d5770fac1054ad5c337d3cfa2bd56a5600387ba36a",
            "model-00012-of-00019.safetensors":
                "caee2cdd11e781195a3bbb70b53da0c08c4add3485e200a4a28119d238201523",
            "model-00013-of-00019.safetensors":
                "094d5b9341505d25852993e0eef6d137ba75c4179bec2204bd067af264da5dd1",
            "model-00014-of-00019.safetensors":
                "765f21794314da81bccdf6a1c9b3fff3f86711d34d83f7551667455a9775dc1a",
            "model-00015-of-00019.safetensors":
                "f08d208c8ad27b3bb9c75c42c90e33a3e8acd722ccf5f4f74df1638084d46067",
            "model-00016-of-00019.safetensors":
                "e4c0bbf93639fd96eddb9a38505c4de99d650f82d376c0e303a7c3fd38544c3d",
            "model-00017-of-00019.safetensors":
                "8e954f3e1660889a50974f46e66ad75a4e3bcadb0398a91646d58a09d9c2f54c",
            "model-00018-of-00019.safetensors":
                "bad6f1e51e7bd25a4da4fe55efe4f91512bf4e82085db2baa5cce1adea027c58",
            "model-00019-of-00019.safetensors":
                "de2031315b49f89e3d091e92bead8b239ea46e304236f34b5734a68b0b07d547",
            "model.safetensors.index.json":
                "ee1f2dbea800dea0b4225c38193f7ef41180ed42dd51f80a0cee58daf44cf606",
            "mtp.safetensors":
                "1bd09bd4eff4adc568e4ac3e92efb436c2d3aa5f0dceab4c72005d796066822d",
            "processor_config.json":
                "aae38374c94b08cc9b0547c6e64f05b951bd9735cea571c6988f5ed552bed3ed",
            "quantization_config.json":
                "d18c35bf6184a67a3b612b15c216bdfdf9e81505c0e02b646152925b13fafef3",
            "tokenizer.json":
                "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d",
            "tokenizer_config.json":
                "98b1271574f41abf89427ae2dda030d94dc9478f0edc5a8bd240db213c6fd5fc"},
        "vision": {
            "repo": "peasantsmith/GLM-5.3-Flash-Maya-GGUF", "revision": "main", "folder": "vision",
            "mmproj": "mmproj-GLM-5.3-Flash-F16.gguf", "vocab": "GLM-5.3-Flash-vocab.gguf", "download_gb": 1.14,
            "sha256": {"mmproj-GLM-5.3-Flash-F16.gguf":
                           "3627575df16bd152db0f3fd7e488d270b33f3a9e6c7fa3b1b8ac381faafde882",
                       "GLM-5.3-Flash-vocab.gguf":
                           "8f53cb1bd2e631c14ef413e3284735d9e53f3c508d07a6f609e705b487105912"}}},
    # turboderp's self-calibrated quant at 4.10 bits (exllamav3 1.6): 4-bit routed experts (5-bit in the first MoE
    # layer), 8-bit attention and shared experts, 6-bit dense layers and output; the MTP block is in its shards (layer
    # 45 of the index, no mtp.safetensors)
    "EXL3-sc_4.10bpw": {
        "about": "turboderp's self-calibrated EXL3 quant at 4.10 bits per weight (exllamav3's trellis format, which the "
                 "engine reads in place from its safetensors): 4-bit routed experts like EXL3-4.05bpw, 8-bit "
                 "attention and shared experts, with the MTP draft block - experimental (NVIDIA; AMD too)",
        "format": "exl3", "repo": "turboderp/GLM-5.3-Flash-exl3", "branch": "sc_4.10bpw",
        "revision": "c6b8ac3f6069173343e253e1cba90536ed2c72dc", "folder": "", "download_gb": 167.8,
        "files": {
            "config.json": 7866, "LICENSE": 1070, "README.md": 8033, "chat_template.jinja": 10950,
            "generation_config.json": 194, "model-00001-of-00023.safetensors": 6756990246,
            "model-00002-of-00023.safetensors": 7614064514, "model-00003-of-00023.safetensors": 7615704591,
            "model-00004-of-00023.safetensors": 7614064514, "model-00005-of-00023.safetensors": 7615711593,
            "model-00006-of-00023.safetensors": 7614071504, "model-00007-of-00023.safetensors": 7615711593,
            "model-00008-of-00023.safetensors": 7614071504, "model-00009-of-00023.safetensors": 7615711593,
            "model-00010-of-00023.safetensors": 7614071504, "model-00011-of-00023.safetensors": 7615711593,
            "model-00012-of-00023.safetensors": 7614071504, "model-00013-of-00023.safetensors": 7615711593,
            "model-00014-of-00023.safetensors": 7614071504, "model-00015-of-00023.safetensors": 7615711593,
            "model-00016-of-00023.safetensors": 7614071504, "model-00017-of-00023.safetensors": 7615711593,
            "model-00018-of-00023.safetensors": 7614071504, "model-00019-of-00023.safetensors": 7615711593,
            "model-00020-of-00023.safetensors": 7614071504, "model-00021-of-00023.safetensors": 7615711593,
            "model-00022-of-00023.safetensors": 8567785824, "model-00023-of-00023.safetensors": 107056658,
            "model.safetensors.index.json": 16343098, "processor_config.json": 909,
            "quantization_config.json": 47833416, "tokenizer.json": 20217442, "tokenizer_config.json": 761},
        "sha256": {
            "config.json":
                "8e27397f93723062062d2a379d9c2a30e338906f5ad838183459ad44242a35aa",
            "LICENSE":
                "30b85b6b9659f2e78aa259f8faf5d920a68dee7c9ced3fa6dba1f19f2bc4fca1",
            "README.md":
                "5c48ce1a84c5901ab96d602333e9201fa385a73e9c298fab3467183b8b95a549",
            "chat_template.jinja":
                "0c4099f3382d6c92700dfb99725025360966fd73032f0ecf32377c0d9e6309c5",
            "generation_config.json":
                "230c30609ecbbb9e6583bedde8e7bdda0c6eb8fe5fad0eaeb3d1b293d751cb4f",
            "model-00001-of-00023.safetensors":
                "d53ec79f27568969924ae5675e47da913f15d2641f5713a5a1821855951b5508",
            "model-00002-of-00023.safetensors":
                "41bec1004e051021fe70b169ebbcca54d2cddb4cb74a256f8fcc4100e7c4e5ac",
            "model-00003-of-00023.safetensors":
                "bb608460adf5844fc022fd26611d6a349875a1a12d57fa215fc4eb105b065e8b",
            "model-00004-of-00023.safetensors":
                "a96a54b70bb9e12212435c1a546927b2fb6499a8681c7f9f8f3801bc2851addb",
            "model-00005-of-00023.safetensors":
                "4d237d5f8fb96662948c863b4887221f8fa84cd313431b0094fd51f78b3a04d2",
            "model-00006-of-00023.safetensors":
                "d2c9f343e5e085c28ec46e8e41362d3944cd6359ec203c2f27eb217e0aac2867",
            "model-00007-of-00023.safetensors":
                "340bf0d4c5947397eb4486bcbcf37c36519d3da9ac6448145aaae78b6f54046f",
            "model-00008-of-00023.safetensors":
                "fc74dfd79a539ec720f046c76858ab76a0e53f5600f5d9313b095e06935e67cd",
            "model-00009-of-00023.safetensors":
                "caf28ef4a95c8bdf4e6ad7d06c570ab729837f635cb2734d55bf51a92627003c",
            "model-00010-of-00023.safetensors":
                "2e0e1e6bd27c54d53115e70e9eb84d396538db4b645cc14b53cc5ace1809707d",
            "model-00011-of-00023.safetensors":
                "19f264dbf6da1876a0b9eea32a1d468e9e938130af6c69a0f2e076ab9736c09d",
            "model-00012-of-00023.safetensors":
                "1306d044b597fed6ea88146c7d08e5b0da55ec736cbd2b4311d319cca9a78dcb",
            "model-00013-of-00023.safetensors":
                "cfda30da128c7f1787a3cf7c60abda6bab15a1d3c693698d4a8fd59f7f1a3966",
            "model-00014-of-00023.safetensors":
                "2fe60640bdf58982d1f39a0e7bfc93a37c54cf8249f31b9feb39098aa99bddb1",
            "model-00015-of-00023.safetensors":
                "eeb92d7822dd2bdd66b8541251d060b10b1c8c26b98455ab727a208f7dfccb76",
            "model-00016-of-00023.safetensors":
                "7ef771a0105c0e33df8335f75336a21f7b5836ab88c068153b5ec8eff38ae105",
            "model-00017-of-00023.safetensors":
                "bcddb8f5ba687ccec306153884a3201b6c15ba01e0a077e797adf3d8dd0e67f3",
            "model-00018-of-00023.safetensors":
                "1df5395e73a10e2bf93427c7bb5c726e2c3a81bc611b0a6c61ef2d9b25d51090",
            "model-00019-of-00023.safetensors":
                "e151f871e76e03ec729f11d41d56f56e85b6308f590853047b1871c7a480ca70",
            "model-00020-of-00023.safetensors":
                "eee4dcc5b46b2ecc206d1836a3b881ad1649dd8f3772451df90f0e4552d73566",
            "model-00021-of-00023.safetensors":
                "7fa6316ec90aa7ce3273fd48a4e7f0826af3b8b28643079cce1239db88a3fdbf",
            "model-00022-of-00023.safetensors":
                "0cd44a37d30d7651ab95474ff97c9b7368b61ff349041b42dc61edddd2608d14",
            "model-00023-of-00023.safetensors":
                "7cce8ab6fd899ccbe40db8cf9952647fe8e50fcdaab2787cac0a5f9cbeaf0d58",
            "model.safetensors.index.json":
                "aaae0dd2761dc33c3d56ddc54a5943877096b25739a963fb2ab83cc931a09f13",
            "processor_config.json":
                "aae38374c94b08cc9b0547c6e64f05b951bd9735cea571c6988f5ed552bed3ed",
            "quantization_config.json":
                "82dc427917ec37c3aebb25950f1a16378d7a2a7175fb37b5cf464a4add1e1b1e",
            "tokenizer.json":
                "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d",
            "tokenizer_config.json":
                "98b1271574f41abf89427ae2dda030d94dc9478f0edc5a8bd240db213c6fd5fc"},
        "vision": {
            "repo": "peasantsmith/GLM-5.3-Flash-Maya-GGUF", "revision": "main", "folder": "vision",
            "mmproj": "mmproj-GLM-5.3-Flash-F16.gguf", "vocab": "GLM-5.3-Flash-vocab.gguf", "download_gb": 1.14,
            "sha256": {"mmproj-GLM-5.3-Flash-F16.gguf":
                           "3627575df16bd152db0f3fd7e488d270b33f3a9e6c7fa3b1b8ac381faafde882",
                       "GLM-5.3-Flash-vocab.gguf":
                           "8f53cb1bd2e631c14ef413e3284735d9e53f3c508d07a6f609e705b487105912"}}},
}
# Downloads the setup's model list no longer offers (the owner, v1.1.34): they stay in MODELS, so --model EXL3-sc_4.10bpw,
# an install's update and a config that names them work as before; the list shows one only on a PC that has it set up
# (its default there: a setup again, --yes included, keeps the model).
MODELS_BY_HAND = ("EXL3-sc_4.10bpw",)
# The DFlash2 drafter the setup offers instead of drafting with the model's MTP block (--dflash): a small block drafter
# made for GLM-5.3-Flash (any of the quants above), pinned to the revision it was measured with and verified.
DFLASH = {"repo": "Anbeeld/GLM-5.3-Flash-DFlash2-GGUF", "revision": "f3569acb7f9cee95e66d24442d75536eb00ab842",
          "file": "GLM-5.3-Flash-DFlash2-Q4_K_M.gguf", "bytes": 697017248,
          "sha256": "f4158ffb805b26c4fe439669c2009908a80ea89e1576ecea4d03eaded18f017c",
          "license": "CC BY-NC-ND 4.0"}   # (the repo's: non-commercial use only, shown wherever it is offered)
DRAFTS = ("mtp", "dflash2")                        # the setup's drafting choices; MTP the default
# DeepSeek-V4.1-Flash-1017: its own engine (src/ds4, build/mntq-ds4) reads LibertAIDAI's EXL3 quant at 2.9 bits in
# place from its safetensors; its two Engram tables come from DeepSeek's base repo.  Every file is pinned and checked
# (tools/ds4/download.json).  Linux and NVIDIA RTX 30 / A100 or newer only: its vision tower's BF16 GEMMs, the CPU
# lane's NUMA memory.  Tensor parallel across pairs of equal GPUs (--tp 2; ./mntq.sh --calibrate measures the others),
# the rest of the experts in RAM.
DS4 = "DeepSeek-V4.1-Flash-1017"
DS4_EXE = BUILD / ("mntq-ds4.exe" if WIN else "mntq-ds4")
DS4_MANIFEST = ROOT / "tools" / "ds4" / "download.json"
DS4_PACK_TOOLS = ("tools/ds4/pack.py", "tools/ds4/engram_hash.py", "tools/ds4/st.py", "tools/ds4/chat_template.jinja")
DS4_MIN_CC = 70                                    # (V100 on: the experts' kernels before sm_80 since v1.1.20)
# ... or unsloth's GGUFs (tools/ds4/download_gguf.json, packed by tools/ds4/pack_gguf.py): dense weights BF16 (UD-Q8_K_XL)
# or Q8_0 (UD-Q4_K_XL), routed experts MXFP4, read in place - the experts VRAM does not hold come from RAM or, through
# the OS page cache, from the SSD, so it runs whatever the memory; Volta or newer.  The DSpark drafter and the vision
# tower, which the GGUFs leave out, come from DeepSeek's own checkpoint (download_gguf.json's "drafter" and "vision").
# Mantiq's own quants of it (download_gguf.json's "mntq": Mantiq-S, the experts in 2-3 bits; Mantiq-M once published) are
# each one GGUF split with everything in it, the two Engram tables in Q6_K (made from DeepSeek's released weights).
# Files of an earlier layout are used as they are when a folder holds them whole (ds4_earlier): v1.1.16's Mantiq-S (4
# shards + unsloth's MXFP8 shard of the Engram tables in <...-GGUF>/Engram), unsloth's GGUFs before their re-shard.
DS4_GGUF_MANIFEST = ROOT / "tools" / "ds4" / "download_gguf.json"
DS4_GGUF_PACK_TOOLS = ("tools/ds4/pack_gguf.py", "tools/ds4/chat_template.jinja")
DS4_QUANTS = {"gguf-q8": "UD-Q8_K_XL", "gguf-q4": "UD-Q4_K_XL", "mntq-s": "Mantiq-S", "mntq-m": "Mantiq-M", "mntq-xs": "Mantiq-XS",
              "exl3": "EXL3 2.9bpw", "exl3-3.5": "EXL3 3.5bpw", "abliterated-128g": "Mix-128G",
              "abliterated-256g": "Mix-256G", "gguf-iq1_s": "UD-IQ1_S", "gguf-iq1_m": "UD-IQ1_M",
              "gguf-iq2_xxs": "UD-IQ2_XXS", "gguf-q2_k_xl": "UD-Q2_K_XL", "gguf-iq3_xxs": "UD-IQ3_XXS",
              "gguf-iq3_s": "UD-IQ3_S", "gguf-q3_k_xl": "UD-Q3_K_XL"}
DS4_MNTQ = ("mntq-s", "mntq-m", "mntq-xs")
# unsloth's UD-Q4_K_XL is no longer in the setup's list (the owner, v1.1.34): --ds4-quant gguf-q4 and an install of it
# work as before; the list shows it only on a PC that has it set up
DS4_BY_HAND = ("gguf-q4",)
# unsloth's smaller UD quants (its re-upload of 2026-10-28, each pinned to that revision in download_gguf.json): the
# experts 1.6-3.5 bits by layer, the dense weights Q5_K - BF16, the Engram tables in the last shard (IQ4_NL, Q5_K,
# Q6_K or MXFP8; read from the SSD as every quant's).  --ds4-quant names one; as UD-Q4_K_XL, the list shows one only on
# a PC that has it set up - but for DS4_UD_LISTED, which the list always shows
DS4_UD = ("gguf-iq1_s", "gguf-iq1_m", "gguf-iq2_xxs", "gguf-q2_k_xl", "gguf-iq3_xxs", "gguf-iq3_s", "gguf-q3_k_xl")
DS4_UD_LISTED = ("gguf-iq1_m", "gguf-iq3_s")   # (UD-IQ3_S: close to Q8's quality; listed between Mantiq-S and the Q8, the owner, v1.1.43; UD-IQ1_M before UD-IQ3_S, v1.1.44)
# ... and orcarouter's abliterated model (its refusals removed from the weights) as GGUFs (download_gguf.json's
# "abliterated": Mix-128G and Mix-256G, the experts in other low-bit types layer by layer; a gated repo, so its download
# sends the user's Hugging Face token), in <models>/DeepSeek-V4.1-Flash-1017-abliterated-GGUF/<version>, served under a
# name of its own.  Each version's shard 2 holds only the n-gram (Engram) table - DeepSeek's own, quantized - so it is
# left out and Mantiq's Q6_K tables are read instead (ds4_abl_engram_step: one copy for both versions).  --ds4-quant
# abliterated: the version that fits this PC's VRAM + RAM (ds4_abl_recommended)
DS4_ABL = ("abliterated-128g", "abliterated-256g")
DS4_ABL_ALIAS = "abliterated"
DS4_ABL_MODEL_NAME = "deepseek-v4.1-flash-abliterated"
DS4_DEFAULT_QUANT = "gguf-q8"
DS4_GGUF_MIN_CC = 70
# (the model's own reach, natively: 1M positions - its config's max_position_embeddings, nothing scaled; 512K and 1M
# cost VRAM from the expert cache, about 1.1 KB a position on each GPU of a tensor-parallel group, and a full prompt
# there reads slowly: the indexer's work grows with the square of its length)
DS4_CONTEXTS = [32768, 65536, 131072, 262144, 524288, 1048576]
# the context the setup recommends: 256K where the PC's VRAM + RAM hold the model's files and the context's caches
# (ds4_recommended_context, as MiniMax's), else - a PC that reads experts from the SSD, or RAM not readable - 64K
DS4_DEFAULT_CONTEXT = 65536
DS4_RECOMMENDED_CONTEXT = 262144
DS4_KV_BYTES = 1126                                 # a position's caches on each GPU (~1.1 KB: FP4 KV, index keys)
DS4_MODEL_NAME = "deepseek-v4.1-flash"
DS4_SAMPLING, DS4_EFFORT = Q.MODEL_DEFAULTS["deepseek"]   # DeepSeek's own (its card; encoding.py's default: an
#                                                           effort of 75)
DS4_MEMORY_GB = 230                                 # VRAM + RAM that hold it all (211 GB of weights, the pinned
                                                    # tables); with less the engine reads experts from the SSD
DS4_35 = DS4 + "-3.5bpw"                            # the same model in LibertAIDAI's EXL3 quant at 3.5 bits
# LibertAIDAI's EXL3 quants: each one's manifest, the GB of its weights, the VRAM + RAM that hold all of it and its folder
# (<models>/<dir>) - their card: perplexity over the unquantized model's on held-out code / prose +1.8% / +0.4% at 2.9
# bits, +0.8% / +0.1% at 3.5
DS4_EXL3 = {"exl3": {"bits": "2.9", "manifest": DS4_MANIFEST, "weights_gb": 211, "memory_gb": DS4_MEMORY_GB, "dir": DS4},
            "exl3-3.5": {"bits": "3.5", "manifest": ROOT / "tools" / "ds4" / "download-3.5bpw.json", "weights_gb": 258,
                         "memory_gb": 280, "dir": DS4_35}}
# MiniMax-M3.1-Flash: its own engine (src/mm3, build/mntq-mm3) reads Mia-AiLab's EXL3 quant at 3.5 bits (EAQ v1) in place
# from its safetensors; every file is pinned and checked (tools/mm3/download.json, its DSpark draft a download of its
# own).  NVIDIA: the layers split across the GPUs, the most-routed experts in VRAM (data/expert-profile-mm3.bin), the
# others computed on the CPU from RAM.  Its chat template is Mantiq's own (tools/mm3/chat_template.jinja: MiniMax's plus Off).
MM3 = "MiniMax-M3.1-Flash"
MM3_EXE = BUILD / ("mntq-mm3.exe" if WIN else "mntq-mm3")
MM3_MANIFEST = ROOT / "tools" / "mm3" / "download.json"
MM3_PACK_TOOLS = ("tools/mm3/pack.py", "tools/mm3/st.py", "tools/strata_tokenizer.py", "tools/mm3/chat_template.jinja")
MM3_DIR = "MiniMax-M3.1-Flash-EXL3-3.5bpw"
# Where its EXL3 quant is offered: everywhere DeepSeek's EXL3 runs (NVIDIA from V100, cc 7.0 = DS4_MIN_CC; Linux and
# Windows) once mntq-mm3 builds and runs there - MM3_ALL_PLATFORMS, the one switch.  Until then: Linux, RTX 30 / A100 or
# newer (validated on sm_86 and sm_120); MNTQ_MM3_MIN_CC=70 takes a V100 for testing.  AMD (HIP): experimental, as GLM's
# EXL3 quants there - mntq-mm3's EXL3 kernels take the shared exl3.cu's HIP paths (their tests pass on a Radeon 8065S).
MM3_ALL_PLATFORMS = True
MM3_MIN_CC = 70                                    # (with MM3_ALL_PLATFORMS: DeepSeek's EXL3 reach)
MM3_MIN_CC_NOW = 80                                # (until then)
MM3_TEST_CC_ENV = "MNTQ_MM3_MIN_CC"                # (testing only: 70 lets the setup take a V100 - see mm3_min_cc)
# Context: the model's own reach is 1M positions (config.json's max_position_embeddings).  With KV streaming (the
# setup's default) every position's K / V sits in pinned RAM - per token, by the cache's format (mntq-mm3 --kv-cache;
# 60 layers x 4 KV heads x 128 dims x K and V, plus the scales) - and a ring of the newest 32K positions in VRAM; the
# setup recommends the largest size whose cache fits beside the model in this PC's VRAM + RAM (mm3_recommended_context).
MM3_CONTEXTS = [32768, 65536, 131072, 262144, 524288, 1048576]
MM3_DEFAULT_CONTEXT = 65536                        # (the smallest the setup recommends with the memory for it)
MM3_TESTED_CONTEXT = 262144                        # (past it: not run end to end yet - said, as the dashboard does)
# pinned RAM a context token, by --kv-cache format: half for K, half for V (the engine's row sizes: 60 x 4 rows of 256
# bytes BF16, 128 + 4 INT8 / FP8, 64 + 8 FP4); "K,V" mixes add K's half and V's half
MM3_KV_BYTES = {"bf16": 122880, "int8": 63360, "fp8": 63360, "fp4": 34560}
MM3_KV_FORMAT = "int8"                             # the format the engine uses when the config names none
# VRAM a context takes with KV streaming: the ring of each layer's newest K / V (MM3_KV_RING positions, any context
# past it) and every position's indexer key (60 layers x 128 dims in BF16) - the share of it that grows with the
# context is bounded where it would push experts out of VRAM (mm3_context_limit: as Qwen's, 12% of the VRAM, 6% on a
# PC that reads experts from the SSD)
MM3_KV_RING = 32768
MM3_INDEX_BYTES = 60 * 128 * 2
# Windows on an APU (Strix Halo): the GPU's carve-out holds the model, and the pinned KV cache is GPU-visible RAM, which
# Windows caps at half of the RAM it has (its "shared GPU memory") - the cache takes at most three quarters of that, the
# rest left to the engine's other host buffers (#663: a 31.7 GB Radeon 8065S PC halved its decode with 256K's 15.5 GB)
MM3_WIN_APU_KV_SHARE = 0.5 * 0.75
# --parallel above 1: no KV streaming, every conversation's whole cache in VRAM (~61 KB a position with INT8) - the setup
# recommends the context at which the caches take at most this share of the GPUs' memory, the rest left to the dense
# weights and the expert pool (the engine shortens a context that does not fit, with a NOTE)
MM3_PARALLEL_VRAM_SHARE = 1 / 3
MM3_MODEL_NAME = "minimax-m3.1-flash"
# MiniMax's model card and generation_config.json (54e4e69): temperature 1.0, top-p 0.95 - no top-k, no min-p
MM3_SAMPLING = Q.MODEL_DEFAULTS["minimax"][0]
# thinking level for requests that name none: "auto" - the card names no default effort, so none is set and the
# template's own default applies (adaptive: the model decides whether to think); the card's five efforts low .. max
MM3_EFFORT = Q.MODEL_DEFAULTS["minimax"][1]
MM3_MEMORY_GB = 250                                # VRAM + RAM: 179 GiB of weights, the experts not in VRAM pinned
# the shipped expert profiles live beside the configs (models_cfg), not in the upstream layout's data/
PROFILES = ROOT / "models_cfg"
MM3_PROFILE = PROFILES / "expert-profile-mm3.bin"
# ... or Mantiq's own GGUF quants of it (tools/mm3/download_gguf.json, packed by tools/mm3/pack_gguf.py): the routed
# experts in ~1.6 bits (Mantiq-XS, ~93 GB) or ~2.1 bits (Mantiq-S, ~122 GB) on mntq-ds4's low-bit kernels - NVIDIA from V100
# on and AMD (HIP), Linux and Windows; pictures and DSpark drafting from the companion files (MM3_COMPANIONS, below).
# Listed (and offered) once published: until then --model minimax-mntq-xs / minimax-mntq-s (--mm3-quant gguf-xs /
# gguf-s before) with --model-dir takes files already there.  Named as every Mantiq quant (tools/mntq_quants.py): the
# model first, in the repo peasantsmith/MiniMax-M3.1-Flash-Mantiq-GGUF (Mantiq-XS/, Mantiq-S/), each in <models folder>/<its
# full name> on this PC, its config mntq-minimax-mntq-xs.json; the manifest's "was": the names its files had before,
# used as they are.
MM3_GGUF_MANIFEST = ROOT / "tools" / "mm3" / "download_gguf.json"
MM3_QUANTS = {"exl3": "EXL3 3.5 bits", "gguf-xs": "MiniMax-M3.1-Flash-Mantiq-XS", "gguf-s": "MiniMax-M3.1-Flash-Mantiq-S"}
MM3_GGUF_PACK_TOOLS = ("tools/mm3/pack_gguf.py", "tools/ds4/pack_gguf.py", "tools/mm3/pack.py", "tools/mm3/st.py",
                       "tools/mm3/chat_template.jinja")
# the GGUFs' pictures and drafting: the EXL3 repo's vision tower (model-vision-00001-of-00001.safetensors, 1.7 GB, with
# config.json / preprocessor_config.json) and DSpark draft (dspark/, 2.3 GB) - download.json's own pinned files, the same
# for any quant - in <models folder>/MiniMax-M3.1-Flash-companions (the repo's layout; a whole EXL3 download beside the
# GGUF serves as well), indexed by pack_gguf.py.  NVIDIA and AMD: the tower's and the draft's matrix products run on
# cuBLAS / hipBLAS.
MM3_COMPANIONS = "MiniMax-M3.1-Flash-companions"
MM3_VISION_FILES = ("config.json", "preprocessor_config.json", "model-vision-00001-of-00001.safetensors")
MM3_GGUF_MIN_CC = 70                               # (mntq-ds4's GGUF kernels' reach: V100 on)
# CYBER-FROST-3.8-PS (v1.1.32): Blackfrost-AI's fine-tune of Qwen/Qwen3.8-Flash-Next (qwen4exp: 512 experts, 10 a token;
# GatedDeltaNet and sparse-attention layers; hyper-connections; an n-gram table; an MTP block) in peasantsmith's one
# GGUF (tools/qwen/download.json: pinned, sha256-checked).  It runs on the `mntq` engine's own Qwen path from the file
# in place: the experts in VRAM, the next-most-used in RAM as far as this PC's RAM goes, the rest read from the SSD; the
# 52 GB n-gram table read from the SSD row by row (never in RAM).  Pictures: the base model's vision tower (the fine-tune
# kept it byte for byte) as llama.cpp's mmproj, read by mntq-vision when a picture arrives (download.json's "vision").  Its chat
# template is the GGUF's (thinking always on, reasoning effort low / medium / xhigh; Qwen's XML tool calls); sampling
# its card's (general.sampling: temperature 1.0, top-p 0.95, top-k 20).  The MTP drafter is built from the GGUF's
# NextN block (tools/mtp_from_gguf.py) and kept where it measures faster on this PC.
QWEN = "CYBER-FROST-3.8-PS"                        # (its id: the folder, the installer record, --model; never shown)
QWEN_SHOWN = Q.SHOWN["qwen"]                       # (its name on screen: "Qwen-3.8-Flash-Next (CYBER-FROST)")
QWEN_MANIFEST = ROOT / "tools" / "qwen" / "download.json"
QWEN_PACK_TOOLS = ("tools/iq_pack.py", "tools/strata_tokenizer.py", "tools/mtp_from_gguf.py", "tools/mtp_rt.py")
QWEN_MODEL_NAME = "cyber-frost-3.8-ps"
QWEN_SAMPLING, QWEN_EFFORT = Q.MODEL_DEFAULTS["qwen"]   # (its card's; its template's default level: Qwen's "xhigh")
QWEN_CONTEXTS = [32768, 65536, 131072, 262144]     # (the model's native reach: 256K)
QWEN_DEFAULT_CONTEXT = 65536
QWEN_MIN_CC = 70                                   # (V100 on: the Qwen path's kernels are validated from Volta)
QWEN_PROFILE = PROFILES / "expert-profile-qwen.bin"
# a qwen35moe pack's own routing record (`tools/glm_expert_coverage.py --capture ... --trace <pack>/routing-trace.bin`):
# the experts THIS model routes, in frequency order - what builds its own profile (qwen_expert_profile)
QWEN_TRACE = "routing-trace.bin"
# KV bytes a context token: 12 attention layers x K and V (2 heads x 256) in INT8 with an FP16 scale a 64 values, and the
# indexer's pooled keys.  INT8 is the setup's KV format (--kv int8: the model card's own llama.cpp line runs q8_0 K / V;
# the attention's time the same as FP16's, half its VRAM left to experts)
QWEN_KV = "int8"
QWEN_KV_BYTES = 12 * (2 * 2 * 256 + 2 * 2 * 256 // 64 * 2 + 128)
# Qwen-3.6-35B-A3B-Escha-W2: EschaLabs' Apache-2.0 Qwen3.5/3.6-MoE fine-tune (qwen35moe) in peasantsmith's GGUF
# (tools/qwen/download-small.json: pinned, sha256-checked) - 35B parameters, 8 of 256 experts routed a token.  The same
# Qwen path as CYBER-FROST's, without the pieces a qwen35moe file has none of: no n-gram table (--ple-gguf); prompts
# are read in adaptive chunks (--prefill auto).  Its MTP drafter is built from the file's own NextN block
# (tools/mtp_from_gguf.py) exactly as CYBER-FROST's is, and its drafts are kept when the measuring says they are faster.
# Text only.
QWEN_SMALL = Q.QWEN_SMALL                            # (its id: the installer record, --model; never shown)
QWEN_SMALL_SHOWN = Q.QWEN_SMALL_SHOWN                # (its name on screen: "Qwen-3.6-35B-A3B (Escha-W2)")
QWEN_SMALL_MANIFEST = ROOT / "tools" / "qwen" / "download-small.json"
QWEN_SMALL_QUANT = Q.QWEN_SMALL_QUANTS[0]            # (the smallest quant its repo publishes, and the one pinned)
QWEN_SMALL_FOLDER = "Qwen3.6-35B-A3B-Escha-W2"       # (its folder in the models folder)
QWEN_SMALL_MODEL_NAME = "qwen3.6-35b-a3b-escha-w2"   # (its config's model_name: the id an API's "model" field carries)
# Qwen-3.8-35B-A3B (Distill) - the setup's first and a first setup's default: empero-ai's Apache-2.0 distillation of
# Qwen/Qwen3.8-35B-A3B in its own GGUF (tools/qwen/download-distill.json: pinned, sha256-checked) - 35B parameters, 8 of
# 256 experts routed a token, the same qwen35moe shape as Escha-W2's, so the same Qwen path (no --ple-gguf; prompts
# read in adaptive chunks, --prefill auto; the MTP drafter built from the file's NextN block).  Text only.
QWEN_DISTILL = Q.QWEN_DISTILL                        # (its id: the installer record, --model; never shown)
QWEN_DISTILL_SHOWN = Q.QWEN_DISTILL_SHOWN            # (its name on screen: "Qwen-3.8-35B-A3B (Distill)")
QWEN_DISTILL_MANIFEST = ROOT / "tools" / "qwen" / "download-distill.json"
QWEN_DISTILL_FOLDER = "Qwen3.8-35B-A3B-Distill"      # (its folder in the models folder)
QWEN_DISTILL_MODEL_NAME = "qwen3.8-35b-a3b-distill"  # (its config's model_name: the id an API's "model" field carries)
# The qwen35moe models the setup downloads, by their id: the family's own files and the Qwen path they share.  Each
# entry: the name on screen, the manifest its file is pinned in, the folder in the models folder, the config's
# model_name, "quant" (the installer record's quant) and "key" (what the family's --model and the config are keyed by:
# for Escha-W2 its pinned quant, for the distill its id - a single GGUF), whose GGUF the file is, and the setup's own
# words for the model.
# Both are 35B, 8 of 256 experts a token, up to a 256K context and share QWEN_SMALL_KV_BYTES / QWEN_SMALL_CONTEXTS.
QWEN_MOE_MODELS = {
    QWEN_DISTILL: {"shown": QWEN_DISTILL_SHOWN, "manifest": QWEN_DISTILL_MANIFEST, "folder": QWEN_DISTILL_FOLDER,
                   "model_name": QWEN_DISTILL_MODEL_NAME, "quant": QWEN_DISTILL, "key": QWEN_DISTILL,
                   "publisher": "empero-ai's",
                   "blurb": "empero-ai's distillation of Qwen3.8-35B-A3B (Apache-2.0) in its own GGUF"},
    QWEN_SMALL: {"shown": QWEN_SMALL_SHOWN, "manifest": QWEN_SMALL_MANIFEST, "folder": QWEN_SMALL_FOLDER,
                 "model_name": QWEN_SMALL_MODEL_NAME, "quant": QWEN_SMALL, "key": QWEN_SMALL_QUANT,
                 "publisher": "peasantsmith's",
                 "blurb": "EschaLabs' Qwen3.5/3.6-MoE fine-tune (Apache-2.0) in peasantsmith's GGUF"},
}
QWEN_SMALL_CONTEXTS = [32768, 65536, 131072, 262144]   # (both models' native reach: 256K)
# KV bytes a context token with --kv int8: 10 full-attention layers x K and V (2 kv heads x 256) at a byte a value, with
# an FP16 scale a 64 values.  qwen35moe has no indexer (no pooled keys), and its 30 GatedDeltaNet layers keep a fixed
# recurrence state, not a KV cache.
QWEN_SMALL_KV_BYTES = 10 * (2 * 2 * 256 + 2 * 2 * 256 // 64 * 2)
FAMILIES = ("glm", "deepseek", "minimax", "qwen")


def qwen_moe_key(key: str | None) -> str | None:
    """The qwen35moe model id a family key names (QWEN_DISTILL / QWEN_SMALL), or None for CYBER-FROST's."""
    if key == QWEN_DISTILL:
        return QWEN_DISTILL
    return QWEN_SMALL if key in Q.QWEN_SMALL_QUANTS else None


def qwen_moe_model(cfg: dict) -> str | None:
    """The qwen35moe model a config runs (its installer's "qwen_model"), or None for CYBER-FROST - the family's own,
    and every qwen config written before the moe models existed."""
    got = Q.qwen_model(cfg)
    return got if got in QWEN_MOE_MODELS else None


def qwen_moe_pack_mtp(cfg: dict) -> Path | None:
    """A qwen35moe config's MTP drafter in its pack (<pack>/mtp), or None when its pack carries none - the model file
    had no NextN block, so drafting falls back to the engine's prompt lookup alone."""
    args = cfg.get("args") or []
    if "--pack" not in args[:-1]:
        return None
    mtp = Path(args[args.index("--pack") + 1]) / "mtp"
    return mtp if (mtp / "dense.txt").exists() else None

# the architectures the qwen path serves: a model of the user's own (the model list's "Add Your Model") must be one
QWEN_ARCHS = ("qwen35moe", "qwen35", "qwen4exp")
SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")
GLM_ARCHS = ("glm5-next", "glm5next")             # llama.cpp's spelling and unsloth's
# GLM's shipped expert profile (tools/make_profile.py --glm): the family's ranking of every (layer, expert) pair, which
# decides each layer's VRAM slots and which experts start there.  It is a pack's warm start now, not what a model serves
# from: a GLM pack keeps its own profile inside itself (<pack>/expert-profile.bin, glm_expert_profile), seeded from this
# file when the pack has none and this ranking is of its geometry, and --expert-profile-save rewrites that pack file
PROFILE = PROFILES / "expert-profile-glm.bin"
# the geometry Mantiq writes a GLM profile with itself (tools/make_profile.py's GLM_LAYER/GLM_EXPERT: 45 decoder layers
# plus the NextN block, 288 routed experts) - only the pack of a model the shipped ranking does not fit needs one
GLM_PROFILE_LAYERS = 46
# DeepSeek's starting expert profile (tools/ds4/profile.py): a pack without a profile of its own starts from it - the
# engine reads it to place the most-routed experts in VRAM and read the next ones ahead, then adds this PC's routing to
# it and saves it in the pack (<pack>/expert-profile.bin); its counts are scaled to a few thousand tokens' worth, so
# what this PC routes soon outweighs it
DS4_PROFILE = PROFILES / "expert-profile-ds4.bin"
PACK_FILES = ("index.txt", "native_experts.txt", "dense.bin", "tokenizer/vocab.json", "tokenizer/merges.txt",
              "tokenizer/token_type.json", "tokenizer/chat_template.jinja")


# v1.1.16 named the programs after Mantiq: the ones an earlier version compiled are renamed in place (nothing compiled
# again), their build stamps and the configs' paths follow (rename_programs, fix_config_names)
OLD_NAMES = {"strata": "mntq", "strata-ds4": "mntq-ds4", "strata-vision": "mntq-vision"}


GGML_BACKENDS = ("metal", "cpu", "vulkan")   # the builds of src/metal's engine: ggml's Metal, CPU or Vulkan backend


BUILD_DIRS = {"hip": "build-hip", "metal": "build-metal", "cpu": "build-cpu",
              "vulkan": "build-vulkan"}                            # (CUDA: "build")


THEROCK_INDEX = "https://repo.amd.com/rocm/whl-multi-arch/"   # AMD's ROCm for Windows: TheRock's pip wheels
THEROCK_VERSION = "7.14.1"                                     # 7.14: the first with Gorgon Halo (Ryzen AI Max 400)


VS2026_HIP_HINT = ("with Visual Studio 2026's Build Tools alone, ROCm 7.2's compiler can stop on its C++ library's math "
                   "headers ('__device__ function 'isgreater' cannot overload __host__ __device__ function', #544): "
                   "install the VS 2022 Build Tools beside it (winget install -e --id "
                   "Microsoft.VisualStudio.2022.BuildTools; the setup takes 2022 first), delete the build-hip folder "
                   "and run the setup again")


# the models whose engine answers several requests at once (--parallel): GLM-5.3-Flash's, DeepSeek-V4.1-Flash's
# (mntq-ds4 --parallel: a conversation's state each, their tokens decoded together), MiniMax-M3.1-Flash's (mntq-mm3
# --parallel: a KV cache each in VRAM - no KV streaming, no DSpark), and the Qwen 35B-A3B path (QwenRows: each
# request its own SessionState + Verifier, the rows decoded a step at a time; drafting is not used with it)
PARALLEL_FAMILIES = ("glm", "deepseek", "minimax", "qwen")


PROBE_CU ="""#include <cmath>
#include <string>
#include <vector>
__global__ void k(float* x) { x[0] = rsqrtf(x[0]) + sinf(x[1]) + expf(x[2]) + __expf(x[3]) + sqrtf(x[4]); }
int main() { std::vector<std::string> v(1); return (int) std::cos(0.0) - 1 + (int) v.size() - 1; }
"""


VERIFIED = ".mntq-verified.json"                   # in a model folder: the files whose sha256 matched, by size and time


# curl's part of every model download: resume a file where it stopped, and give up on a connection that stalls (under
# 1 KB/s for a minute) so it is run again instead of hanging
CURL_RESUME = ["-C", "-", "--speed-limit", "1024", "--speed-time", "60", "--connect-timeout", "30"]
DL_JOBS = 4         # files fetched at once (Hugging Face sends several streams faster than one)
DL_STUCK = 30       # runs of curl in a row that add nothing to a file before the setup gives up on it


PACK_SOURCES = "sources.json"                      # in a pack: its model files' sizes and times when it was built


EXL3_GGUF = "mntq-exl3.gguf"                       # what tools/exl3_pack.py writes beside an EXL3 model's files


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


# the config's `sampling` keys and the values the server takes (serve/server.py, sampling_defaults_from_config: a value
# outside these refuses to start the server, so a model's own value outside them is left out)
SAMPLING_OK = {
    "temperature": lambda v: _number(v) and v >= 0,
    "top_p": lambda v: _number(v) and 0 < v <= 1,
    "min_p": lambda v: _number(v) and 0 <= v <= 1,
    "top_k": lambda v: _number(v) and v == int(v) and 1 <= v <= 64,
    "presence_penalty": lambda v: _number(v) and v >= 0,
    "frequency_penalty": lambda v: _number(v) and v >= 0,
    "repetition_penalty": lambda v: _number(v) and v > 0,
    "penalty_last_n": lambda v: _number(v) and v == int(v) and v >= -1,
}
# llama.cpp's general.sampling.<key> of a GGUF -> the config's key
GGUF_SAMPLING = {"temp": "temperature", "top_p": "top_p", "top_k": "top_k", "min_p": "min_p",
                 "penalty_repeat": "repetition_penalty", "penalty_last_n": "penalty_last_n"}


PREFILL_BIG_RAM_GB = 96        # Strata's benchmarks: 32768-token chunks +21-35% at 96 GB, ~3x slower at 32 GB
PREFILL_RISK_RAM_GB = 64       # below this a chunk set above 8192 is warned about


# ------------------------------------------------------------------------------------------------ calibration
CAL_STORE = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "project-mantiq" / "calibration.json"


STOP_WAIT_S = 150   # a stop's longest wait for the server: its request in progress (40 s) and the engine's QUIT (50 s)


# ------------------------------------------------------------------------------------------------ the report
# the engine log's lines that tell where the time goes: how the model was split across VRAM / RAM / the SSD, the
# prompt path's chunks, and the per-token breakdown ("glm stat": VRAM hits, RAM fetches, disk reads, CPU lane)
REPORT_LINES = re.compile(r"glm fast:|glm prefill: (?:CUDA|HIP)|glm split|glm stat|glm slots|glm vram|ds4 serve: prompt read|glm prefill: \d|ERR|error|failed|"
                          r"out of memory|"
                          # mntq-ds4's placement and speed lines (issue #416), not its loading progress
                          r"^ds4: (?!copying experts |experts \d+ / |loading \d)|^ds4 (?:slots|cache):|^mntq-ds4:|"
                          r"^(?:prompt|decode): \d+ tokens in |^decode per token:|^decode (?:reads|left out)|^dspark|"
                          # mntq-mm3's: where the model went (its --serve start) and each answer's prompt / decode speed
                          r"^mntq-mm3:|^mntq mm3 serve: (?:prompt|DSpark) ",
                          re.I)
STAT_DECODE = re.compile(r"glm stat: decode ([\d.]+) ms/tok")


# ------------------------------------------------------------------------------------------------ the benchmark
# the same three questions on every machine (greedy, thinking off), after one warm-up answer, so speeds compare
BENCH_TOPICS = [
    "Write a Python function that parses a CSV file into a list of dictionaries, with type hints and a docstring.",
    "Explain how photosynthesis works, step by step, for a high-school student.",
    "Write a complete HTML page with a canvas that draws a bouncing ball animation in JavaScript.",
]


BENCH_MIN_ANSWER = 64   # an answer shorter than this (the model stopped early) is listed, not in the decode mean (#549)


# ------------------------------------------------------------------------------------------------ the setup
TUI_WHEELS = ROOT / "third_party" / "wheels"       # the setup's screen: Textual (MIT) and what it needs, pure Python


# The per_layer_token_embd.weight row types the native CUDA/HIP engine's PLE table reads
# (src/kernels/ngram.cpp PleTable::open). The ggml lanes (CPU/Metal/Vulkan) dequantize the
# table with ggml's generic to_float, so they accept any quantized type - the type filter
# below applies to the native lanes only.
PLE_TABLE_TYPES = ("IQ4_NL", "Q8_0", "BF16")


QUANT_IN_NAME = re.compile(r"[iI]?[Qq]\d+(?:_[A-Za-z0-9]+)*")

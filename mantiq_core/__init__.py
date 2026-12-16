"""Mantiq's installer core, split out of the monolithic mntq.py.

The repository-root mntq.py is the entry point (CLI, setup orchestration and
backward-compatible re-exports); everything it used to define now lives in
one of the submodules below, in dependency order (constants at the bottom,
then utils, builder, hardware, downloader, runtime):

    constants    every constant, model dictionary and compiled regex
    utils        general helpers, atomic_write_json, GGUF/safetensors readers,
                 port management, config/pack helpers
    builder      BuildPaths, toolchain discovery, CMake/compilation steps
    hardware     PC checks (CUDA/HIP/Metal/CPU/Vulkan), P2P topology, probes
    downloader   the curl downloader, sha256 records, download/pack steps
    runtime      calibrations, config writers, bench/report, server lifecycle

Importing this package re-exports the whole public surface, as the monolith's
single namespace did; `import mntq` (the root module) does the same.
"""
from .constants import *  # noqa: F401,F403
from .constants import _number  # noqa: F401  (private in the monolith, re-exported for name compatibility)
from .utils import *  # noqa: F401,F403
from .builder import *  # noqa: F401,F403
from .builder import _stamp_geometry, _sync_build_globals  # noqa: F401
from .hardware import *  # noqa: F401,F403
from .downloader import *  # noqa: F401,F403
from .runtime import *  # noqa: F401,F403
from .utils import _await_port_free  # noqa: F401
from .connect import *  # noqa: F401,F403

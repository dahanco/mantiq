$ErrorActionPreference = 'Stop'
$src = 'C:\tmp4\mantiq'
# The single CUDA download: one engine (the q4_lite build in build/, serving Qwen4 and qwen35moe).
$dst = 'C:\tmp4\dist\Mantiq-Portable-CUDA'
$py  = 'C:\Users\doko\AppData\Local\Programs\Python\Python314'
$cpuPy = 'C:\tmp4\portable-runtime\python'   # the portable Python both packages ship (interpreter + packages)
$cudaBin = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64'

if (Test-Path $dst) { Remove-Item $dst -Recurse -Force }
New-Item -ItemType Directory -Path $dst | Out-Null

# ---- the program's own files (the engine's source is kept: the start checks its hash, nothing is built)
foreach ($f in @('mntq.py','setup.py','START-MNTQ.bat','VERSION','CMakeLists.txt',
                 'LICENSE','LICENSE.deepseek-v41','LICENSE.minimax-m31','LICENSE.qwen-community-1.0','README.md')) {
    Copy-Item (Join-Path $src $f) $dst
}
foreach ($d in @('mantiq_core','serve','tools','src','include','cmake','assets')) {
    robocopy (Join-Path $src $d) (Join-Path $dst $d) /E /XD __pycache__ /NFL /NDL /NJH /NJS /NP | Out-Null
}
robocopy (Join-Path $src 'third_party\ggml')      (Join-Path $dst 'third_party\ggml')      /E /NFL /NDL /NJH /NJS /NP | Out-Null
# whisper model weights never ship (ggml-*.bin downloads on demand from the mic button): only the
# lightweight CPU-only whisper-cli binary under tools\whisper\ rides along
Get-ChildItem $dst -Recurse -Filter 'ggml-*.bin' -ErrorAction SilentlyContinue | Remove-Item -Force
robocopy (Join-Path $src 'third_party\wheels')    (Join-Path $dst 'third_party\wheels')    /E /NFL /NDL /NJH /NJS /NP | Out-Null
robocopy (Join-Path $src 'third_party\llama.cpp\gguf-py') (Join-Path $dst 'third_party\llama.cpp\gguf-py') /E /XD __pycache__ /NFL /NDL /NJH /NJS /NP | Out-Null
foreach ($d in @('third_party\beellama.cpp','third_party\exllamav3')) {
    robocopy (Join-Path $src $d) (Join-Path $dst $d) /E /NFL /NDL /NJH /NJS /NP | Out-Null
}

# ---- one engine: the q4_lite build (Qwen4-35B-A3B and qwen35moe, whose baked dimensions are the same -
# mntq.py picks build/mntq.exe for both when the user adds the model).
$engine = Join-Path $src 'build\mntq.exe'
$folder = Join-Path $dst 'build'
if (-not (Test-Path $engine)) { throw "missing engine: $engine" }
New-Item -ItemType Directory -Path $folder -Force | Out-Null
Copy-Item $engine (Join-Path $folder 'mntq.exe')
foreach ($dll in @('cublas64_13.dll','cublasLt64_13.dll')) {
    Copy-Item (Join-Path $cudaBin $dll) (Join-Path $folder $dll)
}

# ---- the bundled DF2P drafter (Fast Mode's pack): models_cfg/packs/dflash2-q4_0-sel4.pack, resolved by
# serve/models.py (bundled_dflash_pack) relative to this install root, so Fast Mode works out of the box
# without any external download.  Verified by checksum in the repo copy; a missing file only warns here.
$df2pack = Join-Path $src 'models_cfg\packs\dflash2-q4_0-sel4.pack'
if (Test-Path $df2pack) {
    New-Item -ItemType Directory -Force (Join-Path $dst 'models_cfg\packs') | Out-Null
    Copy-Item $df2pack (Join-Path $dst 'models_cfg\packs\dflash2-q4_0-sel4.pack')
    Write-Output "bundled DF2P drafter (dflash2-q4_0-sel4.pack) <- $df2pack"
} else {
    Write-Warning "bundled DF2P pack not found at $df2pack - Fast Mode falls back to an external pack scan"
}
# ---- the engineering notes for the speed flags the app exposes
foreach ($doc in @('MASS_SKIP.md', 'UBTREE_DF2.md')) {
    $d = Join-Path $src "docs\$doc"
    if (Test-Path $d) {
        New-Item -ItemType Directory -Force (Join-Path $dst 'docs') | Out-Null
        Copy-Item $d (Join-Path $dst "docs\$doc")
    }
}

# ---- the image encoder beside the engine (build\mntq-vision.exe, the unified layout): Qwen4 reads pictures
# through it with an mmproj file.  A portable download must neither compile nor fetch it - mntq.py's
# --build-vision needs llama.cpp's source, which this package deliberately does not carry (only its gguf-py) -
# so a working encoder ships here, sharing the one CUDA 13.5 DLL set in build\ above (no duplication).
$vexe = Join-Path $src 'build-vision\bin\mntq-vision.exe'
if (Test-Path $vexe) {
    Copy-Item $vexe (Join-Path $folder 'mntq-vision.exe')
    Write-Output "vision encoder (mntq-vision) <- $vexe (into build\, unified layout)"
} else {
    Write-Warning "vision encoder not found at $vexe - the package ships without pictures (mntq.py would try to compile it)"
}
# ---- the metadata-only Qwen4 vision stub (tools/make_vision_stub.py): the encoder loads its text model
# vocab-only, so this ~11 MB stub replaces a 10-20 GB text file (and never trips on split strata-ple
# shards).  Shipped when one is on this machine (build\ from a previous run, else C:\gguf\vision\).
$stub = @((Join-Path $src 'build\qwen4-35b-vision-stub.gguf'), 'C:\gguf\vision\qwen4-35b-vision-stub.gguf') |
    Where-Object { Test-Path $_ } | Select-Object -First 1
if ($stub) {
    Copy-Item $stub (Join-Path $folder 'qwen4-35b-vision-stub.gguf')
    Write-Output "vision stub (qwen4-35b-vision-stub.gguf) <- $stub"
} else {
    Write-Warning "vision stub not found - regenerate with tools/make_vision_stub.py (split/ple models then read the text file whole)"
}

# ---- the bundled llama-server (b13171, trimmed) beside the engine: mntq.py's llama lane resolves build/llama-server.exe
# first among its fallbacks, sharing the cuBLAS copies above. Without it the MoE-lane gains (moe-cache + draft-mtp)
# need a separately installed llama.cpp. Skipped with a warning when the source tree is not on this machine.
$llamaSrc = 'C:\tmp4\llama-b13171-bin-win-cuda-13.5-x64'
if (Test-Path (Join-Path $llamaSrc 'llama-server.exe')) {
    foreach ($f in @('llama-server.exe','llama-server-impl.dll','llama-common.dll','llama.dll','mtmd.dll',
                     'ggml.dll','ggml-base.dll','ggml-cuda.dll','ggml-rpc.dll','libomp.dll','cudart64_13.dll')) {
        Copy-Item (Join-Path $llamaSrc $f) $folder
    }
    Get-ChildItem (Join-Path $llamaSrc 'ggml-cpu-*.dll') | Copy-Item -Destination $folder
    Write-Output "bundled llama-server (trimmed b13171) <- $llamaSrc"
} else {
    Write-Warning "llama-server source not found at ${llamaSrc} - package ships without the bundled llama lane server"
}

# ---- the build stamp.  mntq.py's refresh_engine compares "src" against the packaged source hash and rebuilds when
# they differ (it skips the q4_lite engine in build/: a canonical recompile would overwrite its geometry).
# The stamp records the q4_lite geometry.
$stampPy = Join-Path $env:TEMP 'mntq-portable-qwen4-stamp.py'
@'
import json, pathlib, sys, time
root = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
import setup
src = setup.source_hash(setup.ENGINE_SOURCES)
version = (root / "VERSION").read_text(encoding="utf-8").strip()
for folder, geom in (("build", "q4_lite"),):
    meta = {"backend": "cuda", "src": src, "archs": [75, 86, 90, 100, 120],
            "nvcc": r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\nvcc.exe",
            "llama": str(root / "third_party" / "llama.cpp"),
            "lib_dirs": [str(root / folder)],
            "version": version,
            "date": time.strftime("%Y-%m-%d %H:%M"), "targets": ["mntq"]}
    if geom:
        meta["geometry"] = geom
    (root / folder / "MNTQ-BUILD.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
# the image encoder's own stamp: vision_encoder_ready accepts a shipped mntq-vision when its tools/vision hash and
# its GPUs match this, so Qwen4's pictures need no compile on a download (its archs cover the engine's).
if (root / "build" / "mntq-vision.exe").is_file():
    (root / "build-vision").mkdir(parents=True, exist_ok=True)
    vmeta = {"src": setup.source_hash(("tools/vision",)), "archs": [75, 86, 90, 100, 120],
             "llama": str(root / "third_party" / "llama.cpp"), "backend": "cuda",
             "date": time.strftime("%Y-%m-%d %H:%M")}
    (root / "build-vision" / "MNTQ-BUILD.json").write_text(json.dumps(vmeta, indent=1), encoding="utf-8")
print("stamp: src=" + src + " version=" + version)
'@ | Set-Content -Path $stampPy -Encoding UTF8
& (Join-Path $py 'python.exe') $stampPy $dst
Remove-Item $stampPy -Force

# ---- Python, inside the package: nothing to install, nothing on PATH (the portable runtime both packages ship)
robocopy $cpuPy (Join-Path $dst 'python') /E /XF NEWS.txt /NFL /NDL /NJH /NJS /NP | Out-Null

Write-Output ("python + packages: {0:N1} MB" -f ((Get-ChildItem (Join-Path $dst 'python') -Recurse -File | Measure-Object Length -Sum).Sum / 1MB))
Write-Output ("whole tree:        {0:N1} MB" -f ((Get-ChildItem $dst -Recurse -File | Measure-Object Length -Sum).Sum / 1MB))

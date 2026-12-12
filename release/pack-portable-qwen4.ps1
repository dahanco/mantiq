$ErrorActionPreference = 'Stop'
$src = 'C:\tmp3\project-mantiq'
# The single CUDA download: the canonical engine plus build-q4lite, so this tree serves every CUDA model.
$dst = 'C:\tmp3\dist\Mantiq-Portable-CUDA'
$py  = 'C:\Users\doko\AppData\Local\Programs\Python\Python314'
$cpuPy = 'C:\tmp3\portable-runtime\python'   # the portable Python both packages ship (interpreter + packages)
$cudaBin = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64'

if (Test-Path $dst) { Remove-Item $dst -Recurse -Force }
New-Item -ItemType Directory -Path $dst | Out-Null

# ---- the program's own files (the engine's source is kept: the start checks its hash, nothing is built)
foreach ($f in @('mntq.py','setup.py','chat.py','START-MNTQ.bat','VERSION','CMakeLists.txt',
                 'LICENSE','LICENSE.deepseek-v41','LICENSE.minimax-m31','LICENSE.qwen-community-1.0','README.md')) {
    Copy-Item (Join-Path $src $f) $dst
}
foreach ($d in @('serve','tools','src','include','cmake','assets')) {
    robocopy (Join-Path $src $d) (Join-Path $dst $d) /E /XD __pycache__ /NFL /NDL /NJH /NJS /NP | Out-Null
}
robocopy (Join-Path $src 'third_party\ggml')      (Join-Path $dst 'third_party\ggml')      /E /NFL /NDL /NJH /NJS /NP | Out-Null
robocopy (Join-Path $src 'third_party\wheels')    (Join-Path $dst 'third_party\wheels')    /E /NFL /NDL /NJH /NJS /NP | Out-Null
robocopy (Join-Path $src 'third_party\llama.cpp\gguf-py') (Join-Path $dst 'third_party\llama.cpp\gguf-py') /E /XD __pycache__ /NFL /NDL /NJH /NJS /NP | Out-Null
foreach ($d in @('third_party\beellama.cpp','third_party\exllamav3')) {
    robocopy (Join-Path $src $d) (Join-Path $dst $d) /E /NFL /NDL /NJH /NJS /NP | Out-Null
}

# ---- two engines: the canonical one (GLM and the canonical Flash-Next) and the q4_lite one
# (Qwen4-35B-A3B and qwen35moe, whose baked dimensions are the same - mntq.py picks build-q4lite
# for both when the user adds the model).
foreach ($pair in @(@('build-cuda\Release\mntq.exe', 'build'), @('build-q4lite-portable\mntq.exe', 'build-q4lite'))) {
    $engine = Join-Path $src $pair[0]
    $folder = Join-Path $dst $pair[1]
    if (-not (Test-Path $engine)) { throw "missing engine: $engine" }
    New-Item -ItemType Directory -Path $folder -Force | Out-Null
    Copy-Item $engine (Join-Path $folder 'mntq.exe')
    foreach ($dll in @('cublas64_13.dll','cublasLt64_13.dll')) {
        Copy-Item (Join-Path $cudaBin $dll) (Join-Path $folder $dll)
    }
}

# ---- the build stamps.  mntq.py's refresh_engine compares "src" against the packaged source hash and rebuilds when
# they differ; the canonical stamp also names the target.  The q4_lite stamp records its geometry.
$stampPy = Join-Path $env:TEMP 'mntq-portable-qwen4-stamp.py'
@'
import json, pathlib, sys, time
root = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
import setup
src = setup.source_hash(setup.ENGINE_SOURCES)
version = (root / "VERSION").read_text(encoding="utf-8").strip()
for folder, geom in (("build", ""), ("build-q4lite", "q4_lite")):
    meta = {"backend": "cuda", "src": src, "archs": [75, 86, 90, 100],
            "nvcc": r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\nvcc.exe",
            "llama": str(root / "third_party" / "llama.cpp"),
            "lib_dirs": [str(root / folder)],
            "version": version,
            "date": time.strftime("%Y-%m-%d %H:%M"), "targets": ["mntq"]}
    if geom:
        meta["geometry"] = geom
    (root / folder / "MNTQ-BUILD.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
print("stamp: src=" + src + " version=" + version)
'@ | Set-Content -Path $stampPy -Encoding UTF8
& (Join-Path $py 'python.exe') $stampPy $dst
Remove-Item $stampPy -Force

# ---- Python, inside the package: nothing to install, nothing on PATH (the portable runtime both packages ship)
robocopy $cpuPy (Join-Path $dst 'python') /E /XF NEWS.txt /NFL /NDL /NJH /NJS /NP | Out-Null

Write-Output ("python + packages: {0:N1} MB" -f ((Get-ChildItem (Join-Path $dst 'python') -Recurse -File | Measure-Object Length -Sum).Sum / 1MB))
Write-Output ("whole tree:        {0:N1} MB" -f ((Get-ChildItem $dst -Recurse -File | Measure-Object Length -Sum).Sum / 1MB))

# Builds whisper-cli (CPU-only: no CUDA/Vulkan/Metal backends, so it can never allocate VRAM) from
# the pinned whisper.cpp commit and puts the binary + its DLLs in tools\whisper\ next to this script.
# serve/stt.py finds it there (tools/whisper/whisper-cli.exe); the Models page downloads the model.
# Requires git + CMake + a C++ compiler (the same MSVC the engine builds use).
param([string]$Commit = "c331e9ca30b539cb5104150cabd654b6d6cd011c")
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$src = Join-Path $env:TEMP "mntq-whisper.cpp"
if (-not (Test-Path "$src\.git")) {
    git clone https://github.com/ggml-org/whisper.cpp $src
}
git -C $src fetch --depth 1 origin $Commit
git -C $src checkout $Commit
cmake -S $src -B "$src\build-cpu" -DCMAKE_BUILD_TYPE=Release `
    -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_METAL=OFF -DGGML_AVX2=ON `
    -DWHISPER_BUILD_SERVER=OFF -DWHISPER_BUILD_TESTS=OFF
cmake --build "$src\build-cpu" --config Release --target whisper-cli -j 8
$dest = Join-Path $PSScriptRoot "whisper"
New-Item -ItemType Directory -Force $dest | Out-Null
foreach ($f in @("whisper-cli.exe", "whisper.dll", "ggml.dll", "ggml-base.dll", "ggml-cpu.dll")) {
    Copy-Item "$src\build-cpu\bin\Release\$f" $dest -Force
}
Write-Host "whisper-cli installed to $dest (commit $Commit, CPU-only)"

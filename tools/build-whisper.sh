#!/bin/sh
# Builds whisper-cli (CPU-only: no CUDA/Vulkan/Metal backends, so it can never allocate VRAM) from
# the pinned whisper.cpp commit and installs it to tools/whisper/ next to this script.
# serve/stt.py finds it there (tools/whisper/whisper-cli); the Models page downloads the model.
# Requires git + CMake + a C++ compiler.
set -eu
COMMIT="${1:-c331e9ca30b539cb5104150cabd654b6d6cd011c}"
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
SRC="${TMPDIR:-/tmp}/mntq-whisper.cpp"
[ -d "$SRC/.git" ] || git clone https://github.com/ggml-org/whisper.cpp "$SRC"
git -C "$SRC" fetch --depth 1 origin "$COMMIT"
git -C "$SRC" checkout "$COMMIT"
cmake -S "$SRC" -B "$SRC/build-cpu" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_METAL=OFF \
    -DWHISPER_BUILD_SERVER=OFF -DWHISPER_BUILD_TESTS=OFF
cmake --build "$SRC/build-cpu" --config Release --target whisper-cli -j 8
DEST="$ROOT/tools/whisper"
mkdir -p "$DEST"
cp "$SRC/build-cpu/bin/whisper-cli" "$DEST/"
echo "whisper-cli installed to $DEST (commit $COMMIT, CPU-only)"

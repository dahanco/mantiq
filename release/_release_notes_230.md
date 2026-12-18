## Mantiq 2.3.0 - Native image input on Qwen4, and a 500 MiB VRAM reserve default

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (q4_lite: Qwen4-35B-A3B and qwen35moe/Qwopus, sm_75/86/90 SASS + PTX for Blackwell) + shipped `build-vision/mntq-vision.exe` image encoder + bundled trimmed `llama-server.exe` (b13171) | NVIDIA, compute capability 7.5+ |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` (native qwen4exp, MTP drafting; text only - no image encoder) + `llama/llama-server.exe` lane | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |

## What changed since 2.2.2

- **Qwen4-35B-A3B accepts pictures end to end.** The native serve loop now implements `GENI`: a request's picture
  embeddings (`SVE1` records) and its M-RoPE table are uploaded, and the chunked prompt read embeds each picture's
  `<|image_pad|>` cells from image rows instead of one token per row. A picture prompt shorter than the 256-token
  floor still takes the chunked read (a single remainder chunk), and picture identity is keyed into the
  checkpoint/snapshot chain so a continuation reuses the cached prefix only when its images match. The encoder is
  the separate `mntq-vision` helper (llama.cpp mtmd + a Qwen4 mmproj GGUF, patched for the qwen4 pre-tokenizer);
  the README links the Qwen4 mmproj. On the RTX 3070 8 GB box image decode measured 96.7 tok/s - image support adds
  no per-token cost to ordinary text decode (about 0.4 MB of M-RoPE table, no encoder resident, no decode branch).
- **Server and dashboard.** The chat API accepts OpenAI `image_url` parts and Anthropic image blocks (data-URI
  included); the Models page sets up a model's mmproj vision projector.
- **VRAM reserve default lowered to 500 MiB everywhere.** A 1536 MiB reserve could size `--expert-cache auto` to 0
  slots for heavy quants (a Q8_K_XL dense pack on 8 GB) and then `--spec` refused to start. Auto-sizing now
  shrinks the reserved qwen4 prompt chunk (down to 128) until at least 8 slots fit, grants the slots that fit beside
  the reserve alone as a last resort, and keeps at least one slot when shrinking an auto cache; the `--spec` abort
  names the fix. Verified end to end with Qwen4-35B-A3B UD-Q8_K_XL at 32768 context.
- **Adding a local model is fully offline.** A portable package ships llama.cpp's `gguf-py` (the pack builder's
  dequantizers) but never its source, and `add_model_setup` also required `ggml/CMakeLists.txt` - so "Add Local
  Model" downloaded llama.cpp's whole checkout. That step is now gated on `gguf-py` (or a missing engine): a tree
  with a shipped engine and `gguf-py` builds and fetches nothing. The CUDA package also ships the prebuilt
  `build-vision/mntq-vision.exe` image encoder (`/MT`, no OpenMP), so Qwen4's pictures need no compile or fetch;
  on a tree with no llama.cpp source a vision build now reports text-only instead of failing the add.

`VERSION` is 2.3.0 in the main tree and both portable packages; the `MNTQ-BUILD.json` version fields are synced.
Both portable binaries were rebuilt from this tree and embed 2.3.0; `release\_zip_verify.py` confirmed it. The
portable packages ship no `models_cfg` - no model configs or expert packs included; models are added on first
start.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `3567E73CC06150BF0FFF47C638B1B36BA6BF02218926A3ECE88C8D62C8342C60` |
| `Mantiq-Portable-CUDA.zip` | `82B824F807BB2FBFA78CF38A49A308F9FB192B4D03614F81260915EFD12C6333` |

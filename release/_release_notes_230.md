## Mantiq 2.3.0 - Native image input on Qwen4, and a 500 MiB VRAM reserve default

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (q4_lite: Qwen4-35B-A3B and qwen35moe/Qwopus, sm_75/86/90 SASS + PTX for Blackwell) + bundled trimmed `llama-server.exe` (b13171) | NVIDIA, compute capability 7.5+ |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` (native qwen4exp, MTP drafting) + `llama/llama-server.exe` lane | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |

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

`VERSION` is 2.3.0 in the main tree and both portable packages; the `MNTQ-BUILD.json` version fields are synced.
Both portable binaries were rebuilt from this tree and embed 2.3.0; `release\_zip_verify.py` confirmed it. The
portable packages ship no `models_cfg` - no model configs or expert packs included; models are added on first
start.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `9C5F9075FE31F00635B88CE0E051FC2CBC6EC12590D9A0C707E06C5F3071B9AE` |
| `Mantiq-Portable-CUDA.zip` | `B7CE11F9DA3F485391A877F37B3BF3E1BADBA9E1C333FFC42DBDFDF150558857` |

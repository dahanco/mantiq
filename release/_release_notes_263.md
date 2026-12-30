## Mantiq 2.6.3 - Hot draft swaps, vision hardening, CUDA 13.5 unified build, MMQ mixed-type fix

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (q4_lite: Qwen4-35B-A3B and qwen35moe/Qwopus, sm_75/86/90/120 SASS + sm_100 PTX, built with CUDA 13.5) + `build/mntq-vision.exe` image encoder beside it (one shared CUDA 13.5 DLL set) + bundled trimmed `llama-server.exe` (b13171) + `build/qwen4-35b-vision-stub.gguf` | NVIDIA, compute capability 7.5+ (Blackwell consumer cards sm_120 included) |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` (native qwen4exp, MTP drafting, pictures through the CPU image encoder `mntq-vision`) + `llama/llama-server.exe` lane | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |

## What changed since 2.6.2

- **Hot draft settings + in-engine draft hot-swap.** Draft confidence, MTP/DFlash draft counts and prompt lookup apply from the next request (per-request GEN keys, clamped down-only to what the engine loaded). Switching the drafter kind/file (MTP pack, DFlash2 pack/GGUF, off) hot-swaps it inside the resident engine between requests — the trunk weights and conversation KV stay loaded; a bad file rolls back to the previous drafter. Context size, parallel slots and vision stay on the reload path, and the settings save now classifies changes as hot / swap / reload accordingly.
- **Vision device selector + CPU by default.** Model Card → Engine Settings gains a Vision device (GPU/CPU) control wired end-to-end. CPU is the default for new setups and picker choices; CPU encoding now uses physical-core threads and a 512-token cap (measured 4.6s → 2.9s on the test image). On GPU the Qwen loop now lends VRAM to the on-demand encoder (VLEND/VRECLAIM) like the other loops.
- **mmproj compatibility is validated before it is saved.** An incompatible projector (e.g. a 2560-wide Flash-Next file against a 2048 model) is rejected at selection/save time with the numbers named, instead of failing per image request.
- **Metadata-only vision stub, generated on demand.** `mntq-vision` loads its text model vocab-only, so split/strata-ple models now resolve to a ~11 MB stub (`build/qwen4-35b-vision-stub.gguf`, generated automatically into `build/vision-stubs/` on first use via `tools/make_vision_stub.py`) instead of a 10–20 GB text file.
- **CUDA 13.5 unified portable layout.** Both exes build against CUDA 13.5 and ship together in `build\` sharing one DLL set (no more duplicate CUDA 12/13 copies).
- **Grouped-MMQ mixed-type fix (the `ampampamp…` bug).** Layers whose gate and up experts use different GGUF types (IQ1_S packs: layers 8+ gate IQ1_S, up IQ2_XS) were misread at the gate's stride by the MMQ prompt path, producing non-finite activations from layer 8 on in any chunked prompt read — including image prompts. Those layers now take the FP16 path; image descriptions and long chunked prompts are coherent again.

`VERSION` is 2.6.3 in the main tree and both portable packages; the `MNTQ-BUILD.json` stamps are synced. Both portable binaries were rebuilt from this tree (CUDA 13.5; CPU AVX2 portable) and embed 2.6.3; `release\_zip_verify.py` confirmed the embedded versions, the package structure and the hashes below. The portable packages ship no `models_cfg` and no Whisper weights - models are added/downloaded on first start.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `3C33CFA6E21CF7A4759CD647AE6808DCAFCD1CBAE1F039821096AAB3F5487536` |
| `Mantiq-Portable-CUDA.zip` | `DE5EEACFCBF0575D7ACDC7B54834036A6B257C6F4083BCA5D645F0B4978E589F` |

## Mantiq 2.3.1 - the CPU lane drafts with MTP and reads pictures, all from the model card

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (q4_lite: Qwen4-35B-A3B and qwen35moe/Qwopus, sm_75/86/90 SASS + PTX for Blackwell) + shipped `build-vision/mntq-vision.exe` image encoder + bundled trimmed `llama-server.exe` (b13171) | NVIDIA, compute capability 7.5+ |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` (native qwen4exp, MTP drafting, pictures through the CPU image encoder `mntq-vision`) + `llama/llama-server.exe` lane | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |

## What changed since 2.3.0

- **The CPU lane drafts with MTP, and the Models page drives it.** The ggml engine (`mntq-cpu`) now loads an external
  NextN (MTP) GGUF on request - `--mtp-file F`, or `MNTQ_GLM_MTP_FILE` in the config's environment - and registers its
  `blk.<n_layers>.*` tensors in place of the block the model file carries (which a file may not have at all). The
  card's Drafting chip (MTP / Off) works on the CPU lane: it writes the ggml drafting keys (`MNTQ_GLM_MTP_DECODE`,
  `MNTQ_GLM_NO_MTP`) and the MTP picker points the engine at the chosen GGUF with no converter and no pack build.
- **The CPU lane reads pictures too.** The ggml builds (Metal/CPU/Vulkan) read images through the same `mntq-vision`
  encoder as the CUDA lane - built for ggml's CPU kernels alone (`STRATA_VISION_CUDA=OFF`, no CUDA toolkit) - and drive
  the engine with `GENI`: the encoder's rows take the image placeholder's places, which id marks them being the
  architecture's (GLM-5.3-Flash's `<|image|>` or qwen4exp's `<|image_pad|>`). The Images chip opens the picker for
  ggml models, and the config's `vision.gpu` follows the backend so a CPU/Vulkan lane runs the encoder without `--gpu`.
- **An external-MTP change now reaches a running engine.** A reload reused the environment the server captured at
  startup (`StrataEngine.restart` -> `__init__(*self.spawn)`), so a config edit alone did not reach a resident engine
  until the next server start. The MTP picker now refreshes the spawn environment from the config it just wrote, so
  the reload picks up `MNTQ_GLM_MTP_FILE` (and loses it again on a revert) without a restart.

`VERSION` is 2.3.1 in the main tree and both portable packages; the `MNTQ-BUILD.json` version fields are synced.
Both portable binaries were rebuilt from this tree and embed 2.3.1; `release\_zip_verify.py` confirmed the embedded
version, the package structure and the hashes below. Neither portable package ships `build-vision/MNTQ-BUILD.json`
in this release. The portable packages ship no `models_cfg` - no model configs or expert packs included; models are
added on first start.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `A0E05D2AC174912E052A133DBE4207EDB96BB24CFA346F6EFDDD8851DA656A07` |
| `Mantiq-Portable-CUDA.zip` | `6469B67B011CB0FE66BB80DEC3C11F9BE63481462AE578B9A5E99E0FC450D08C` |

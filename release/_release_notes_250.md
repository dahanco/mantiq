## Mantiq 2.5.0 - dashboard load progress, speech-to-text, warm-up

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (q4_lite: Qwen4-35B-A3B and qwen35moe/Qwopus, sm_75/86/90/120 SASS — native Blackwell code — plus sm_100 PTX) + shipped `build-vision/mntq-vision.exe` image encoder (sm_75/86/90/100/120) + bundled trimmed `llama-server.exe` (b13171) | NVIDIA, compute capability 7.5+ (Blackwell consumer cards sm_120 included) |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` (native qwen4exp, MTP drafting, pictures through the CPU image encoder `mntq-vision`) + `llama/llama-server.exe` lane | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |

## What changed since 2.4.4

- **Model loading is visible.** Load, switch, add and reload show a progress bar (global top bar + the model's card) driven by megabytes actually read — sampled from the engine process (memory growth, disk reads, private working set) against the model's own file sizes, anchored by the engine's log lines, and eased through the silent stretches between them. The HTTP server now answers during a load, so a switch shows live stages instead of a dead page.
- **Cancel buttons.** Add-model, switch and in-process Load can all be cancelled from the bar: an add stops its setup; a switch settles with no model loaded (the previous model is not reloaded); a cancelled Load stays unloaded until you press Load again. Unloaded and switching-away models render as normal cards ("Switch to this", no Load/Unload button, no "Stopping…"/"Unloaded" pill).
- **Speech-to-text.** A mic button in the chat box records, converts to 16 kHz WAV in the browser, and transcribes with a CPU-only `whisper-cli` subprocess (capped threads, deprioritized, exits after each job — zero VRAM, nothing resident). `POST /v1/audio/transcriptions` serves the same path for API clients. The model downloads on first mic click via a popover prompt (Whisper Large-v3-Turbo, 574 MB); no weights are bundled in these packages.
- **Engine warm-up.** After every load/reload, one tiny bounded generation faults in the prefill/decode kernels and experts, so the first real answer doesn't pay for them.
- **Thinking effort defaults to Off** in new dashboard chats (a level picked in Settings still sticks per model).
- **Faster Models page.** Model description no longer parses entire GGUF headers (~7× faster listing), and the page renders the last known list instantly while refreshing.

`VERSION` is 2.5.0 in the main tree and both portable packages; the `MNTQ-BUILD.json` stamps are synced. Both portable binaries were rebuilt from this tree and embed 2.5.0; `release\_zip_verify.py` confirmed the embedded version, the package structure and the hashes below. The portable packages ship no `models_cfg` and no Whisper weights - models are added/downloaded on first start. The CUDA package's engine and vision encoder fatbins include native sm_120 code for Blackwell cards.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `D52EEF94EC1819EEC23C91285AC7CA50341107E563839C41AAEF4CB4F585CBAC` |
| `Mantiq-Portable-CUDA.zip` | `1F355C8BE2A1147B491DC14133A26AED08F5841BB8C3FD867A3C400B797CDC1D` |

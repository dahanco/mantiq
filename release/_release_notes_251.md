## Mantiq 2.5.1 - Hermes connect, DFlash tuning, VRAM maximization

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (q4_lite: Qwen4-35B-A3B and qwen35moe/Qwopus, sm_75/86/90/120 SASS � native Blackwell code plus sm_100 PTX, built with CUDA 13.5) + shipped `build-vision/mntq-vision.exe` image encoder + bundled trimmed `llama-server.exe` (b13171) | NVIDIA, compute capability 7.5+ (Blackwell consumer cards sm_120 included) |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` (native qwen4exp, MTP drafting, pictures through the CPU image encoder `mntq-vision`) + `llama/llama-server.exe` lane | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |

## What changed since 2.5.0

- **Hermes in the Connect page.** `--connect hermes` (and the dashboard card) writes Mantiq's provider into Hermes Agent's real config (`config.yaml` under `$HERMES_HOME` / `%LOCALAPPDATA%\hermes` on Windows / `~/.hermes`), with the per-model `context_length` Hermes honors, merged with a backup - `hermes --provider mantiq -m <model>` then works. OpenCode and Pi unchanged.
- **DFlash drafts 3 a round by default** (was the whole 7-token block): the cumulative selector-confidence gate (`--draft-conf 0.7`, already in `draft_finish`) is now applied on the legacy GGUF `--dflash` path too, the `--spec 9` floors are gone (window = drafts + 1), and stale expert traffic from over-wide verify windows is gone with them. Greedy output is unchanged (verification is lossless; gated vs ungated token streams are identical).
- **DFlash tap hygiene.** A load warning names early (<10) tap layers in a GGUF drafter file, and `--dflash-tap-override "19,23,27,31,35"` overrides `dflash.target_layers` - the late semantic taps the DF2P pack uses, recommended on heavily quantized bases where layer-36 taps are noisy. (Files built with 256-dim heads - the Q4_0/BF16/Q8_0/MXFP4 GGUFs - remain unloadable in this engine and fall back loudly in the log; the Q4_K_M GGUF and the DF2P pack are the supported drafters.)
- **DFlash/MTP changes now show progress on the card.** Applying an external MTP or a DFlash file renames the model's Draft chip to the incoming drafter immediately, then shows stage + elapsed, the experts/progress bar and the reload's load bar - in the dialog and on the card after it closes. The MTP converter reports progress from expert 0, every 32 experts.
- **Stale-spawn reload fix.** Drafter/vision switches write the config but previously reloaded the engine with the spawn command captured at server start, so a pack<->GGUF switch silently kept drafting with (or falling back from) the old file until the next full restart. Engine spawns are now refreshed from the written config before every such reload.
- **Draft-accept % in the header.** The Qwen INFO line now reports `dflash=`, so the finished-answer status shows the kept percentage (`85% draft accept`) next to tok/s again.
- **Automatic VRAM maximization (8 GB cards).** Idle subsystems no longer claim VRAM before the expert cache is sized: the MTP layer's load is deferred and skipped entirely behind a solo DFlash pack or a bound GGUF drafter (~359 MiB freed to the cache; it lazy-loads only as a fallback), the penalty-history buffer allocates on first use, and solo-pack configs strip `--mtp`/`--mtp-max-t`. On GPUs <= 8.5 GiB the auto prefill chunk caps at 2048 (halved arena), the serve free floor is 350 MiB (your `--vram-reserve-mib` honored down to a 300 MiB hard floor), and the post-cache deduction now charges each active drafter's real footprint. Startup logs print the exact reserved MiB and slot counts before/after the clamp.

`VERSION` is 2.5.1 in the main tree and both portable packages; the `MNTQ-BUILD.json` stamps are synced. Both portable binaries were rebuilt from this tree (CUDA 13.5) and embed 2.5.1; `release\_zip_verify.py` confirmed the embedded version, the package structure and the hashes below. The portable packages ship no `models_cfg` and no Whisper weights - models are added/downloaded on first start.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `14BF8FFBF48CCD921CB0BBFCB7FAF19C0638F26509189660198594DAAC489BA1` |
| `Mantiq-Portable-CUDA.zip` | `2F0D05005AB8DAC857D7101476BD5E54A2D6BCA0638A8968F80E24965F3A2AD1` |

Assets refreshed after first publish with the Hermes prompt-reuse fix (session affinity + checkpoint retention pin, commit `2871a8f`); engine binaries unchanged apart from that fix's rebuild.

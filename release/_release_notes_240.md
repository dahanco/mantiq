## Mantiq 2.4.0 - DFlash2 drafting, batched prompt reads with it, and a server that survives bad settings

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (q4_lite: Qwen4-35B-A3B and qwen35moe/Qwopus, sm_75/86/90 SASS + PTX for Blackwell) + shipped `build-vision/mntq-vision.exe` image encoder + bundled trimmed `llama-server.exe` (b13171) | NVIDIA, compute capability 7.5+ |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` (native qwen4exp, MTP drafting, pictures through the CPU image encoder `mntq-vision`) + `llama/llama-server.exe` lane | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |

## What changed since 2.3.1

- **DFlash2 drafting for Qwen4 (CUDA).** The DF2P block-diffusion drafter (`--draft dflash2 --draft-model PACK`,
  ported from Flash2's Strata engine) drafts up to 7 tokens a round instead of MTP's 1-2, in the CLI and both
  serve loops. Measured on an RTX 3070 (Qwen4 UD-IQ1_S, greedy): 105-115 tok/s against 73-86 for MTP, 89-99%
  acceptance; output verified token-identical to Flash2's own engine on the same pack and weights.
- **Prompts stay batched with DFlash2 on.** The chunked prefill now captures the drafter's taps during the read
  (`Prefill::set_taps`), so an 8,000-token harness prompt reads in ~8 s instead of ~59 s through verify windows.
- **The Drafting choice is clearer.** The model card's front Draft button is a four-item dropdown - Off /
  MTP-In / MTP / DFlash: MTP opens the external-MTP picker (then rebuilds), DFlash opens the drafter picker
  (.pack or .gguf). Inside Engine settings it is Off / MTP / DFlash. Selecting a drafter file applies at once.
- **Long contexts cannot crash the start.** Above 64K tokens KV streaming turns on by itself (settings writer
  and engine alike); an engine that still cannot start leaves the dashboard up with a clear error and retries
  on the next load, instead of the process dying on a traceback.
- **Any harness's reasoning_effort is safe.** Every spelling a client may send ("medium", "ultra", numbers,
  objects) is normalized to a supported level - and any other prepare/template failure now answers a JSON
  error instead of dropping the connection with a traceback.
- The prompt-cache log now names the exact token where a resent prompt diverges from the resident history,
  which is what limits reuse on harness turns.

`VERSION` is 2.4.0 in the main tree and both portable packages; the `MNTQ-BUILD.json` version fields are synced.
Both portable binaries were rebuilt from this tree and embed 2.4.0; `release\_zip_verify.py` confirmed the embedded
version, the package structure and the hashes below. The portable packages ship no `models_cfg` - no model configs
or expert packs included; models are added on first start.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `7D9503C7BF12E40185D522C02D0C8A522AE368A39CBD58EE3314A9E54904AA6A` |
| `Mantiq-Portable-CUDA.zip` | `2CBC3625DCF554328ABAF556AD7BBFA44FA36308F4F741FD33D4A5B25999358E` |

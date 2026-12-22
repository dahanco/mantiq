## Mantiq 2.4.2 - harness prompt-cache fixes: stable effort head, rolling checkpoints, KV-shift

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (q4_lite: Qwen4-35B-A3B and qwen35moe/Qwopus, sm_75/86/90 SASS + PTX for Blackwell) + shipped `build-vision/mntq-vision.exe` image encoder + bundled trimmed `llama-server.exe` (b13171) | NVIDIA, compute capability 7.5+ |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` (native qwen4exp, MTP drafting, pictures through the CPU image encoder `mntq-vision`) + `llama/llama-server.exe` lane | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |

## What changed since 2.4.1

- **No more full re-reads from effort flips.** The chat template writes the reasoning-effort level into the system prompt's first line, so a low↔high flip between requests (harness sessions, the web picker) diverged the prompt at token ~9 and pinned every restore at the root checkpoint — the whole conversation was re-read every turn. The level is now normalized out of the render for every request (harness and web): the head always shows the run-config effort or template default, and the requested level rides the decode-time budget instead (`low` 1024 … `max` 8192 tokens; explicit numeric budgets still win). `MNTQ_HARNESS_STABLE_HEAD=0` restores the plain behaviour.
- **Prompt prefill no longer OOMs into the slow path on 8 GB cards.** Startup sizing now reserves the qwen4 prompt arena against what loads after the expert cache (the DFlash2 drafter's ~1.2 GiB included), plus a free-VRAM preflight that halves the chunk at init instead of failing mid-prompt into 16-token verify windows (~80 tok/s → ~860 tok/s measured; decode unchanged).
- **Rolling multi-point checkpoints.** Placement gates (stride for chunk saves, ≥512 new tokens for turn/generation saves), LFU-aware eviction on top of LRU with the per-root checkpoint still pinned, hit counts, a strict snapshot RAM cap (`--checkpoint-ram-mib`; also `--max-checkpoints`, `--checkpoint-stride`), and `CHECKPOINT_SAVED` / `CHECKPOINT_RESTORE slot=… matched=…/… prefill_delta=… state=KV+GDN` telemetry on every turn.
- **KV-shift salvage (`--kv-shift auto|on|off`).** On pure-RoPE fp16-KV models a matching block after an early prefix mutation is salvaged by staged RoPE de-rotation instead of re-read; the llama.cpp lane sends `cache_reuse` for the same effect. Hybrid/GDN models (Qwen4/Qwen3.5) never shift — recurrent state can't be repositioned — and log `KV_SHIFT_BLOCKED` with the salvaged length and reason, keeping the exact checkpoint restore.
- **Truthful progress lines.** The phase follows the engine (a resumed call's prompt re-read no longer prints the previous turn's stale thinking count with a decaying rate), prompt reads use their own clock, generation shows the live windowed rate, and held forced-call tokens read as `generating`, not `reading the prompt`.
- **Vision follows the config on model restart.** Adding/removing `vision` in setup no longer needs a full server restart: an engine restart re-reads the run config, respawns with `--vision` and the lend room, and builds/wires the encoder.
- **Forced tool calls parse as calls again** (prefill closes the open think block).

`VERSION` is 2.4.2 in the main tree and both portable packages; the `MNTQ-BUILD.json` version fields are synced (src 54bd163c21e368e4). Both portable binaries were rebuilt from this tree and embed 2.4.2; `release\_zip_verify.py` confirmed the embedded version, the package structure and the hashes below. The vision encoder is unchanged since 2.3.0 and re-shipped as-is. The portable packages ship no `models_cfg` - no model configs or expert packs included; models are added on first start.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `59542D0A8D24D7BC176E4ACB77134C12C73ACE8E7764A30C1D20EBE169F40E56` |
| `Mantiq-Portable-CUDA.zip` | `43C35DAB511D646472584DE1CE6A172D4276721066E1F6563EB6FE80E8FF9355` |

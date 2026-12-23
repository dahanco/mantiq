## Mantiq 2.4.3 - checkpoint correctness fixes and stable-head completion

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (q4_lite: Qwen4-35B-A3B and qwen35moe/Qwopus, sm_75/86/90 SASS + PTX for Blackwell) + shipped `build-vision/mntq-vision.exe` image encoder + bundled trimmed `llama-server.exe` (b13171) | NVIDIA, compute capability 7.5+ |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` (native qwen4exp, MTP drafting, pictures through the CPU image encoder `mntq-vision`) + `llama/llama-server.exe` lane | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |

## What changed since 2.4.2

- **Checkpoint restore no longer poisons later checkpoints.** After a cross-branch restore, `hist` kept the resident (other-branch) token vector past the divergence point, so every checkpoint saved afterwards recorded wrong tokens and could never match a real prompt again — restores stayed pinned at an old checkpoint and its tail was re-read every turn. The restore now assigns the checkpoint's own ids (as the snapshot and KV-shift branches already did).
- **Checkpoint eviction fixed (LRU again).** The LFU hits-first preference made each just-saved checkpoint evict *itself* whenever it was the only never-restored entry (visible as `CHECKPOINT_SAVED slot=<pool size>` and restores stuck at one old checkpoint while fresh chunk checkpoints vanished). Eviction is LRU by last-use stamp again, with the just-inserted entry explicitly exempt; hits remain as telemetry.
- **Compaction keeps the stable head.** The compaction policy's `enable_thinking=False` rendered `off` into the head's effort line, diverging at token ~9 from every checkpoint — a 62,800-token compaction prompt full-prefilled from zero. Compaction now carries its brief thinking through the decode budget (256 tokens) and never touches the head, so it restores deep and reads only the delta.
- **No more reasoning echoed as the answer.** After a budget close the resumed model sometimes restates its just-sent thinking verbatim as the answer opening (seen live on IQ2_S). A repetition guard holds the first content while it matches the reasoning prefix: full verbatim repeats are dropped, divergent content flushes unchanged, a tool call after a held prefix drops the prefix. Linear-time (parts list, one join), zero measurable cost after disarm.
- **Progress lines say `generating`** for held forced-call tokens instead of the stale `reading the prompt` phase.

`VERSION` is 2.4.3 in the main tree and both portable packages; the `MNTQ-BUILD.json` version fields are synced (src 057d10ac4055d94c). Both portable binaries were rebuilt from this tree and embed 2.4.3; `release\_zip_verify.py` confirmed the embedded version, the package structure and the hashes below. The vision encoder is unchanged since 2.3.0 and re-shipped as-is. The portable packages ship no `models_cfg` - no model configs or expert packs included; models are added on first start.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `C87A83872005E77873163A6DB8DA010269D8F3E293EC811505EB1FFA0141B9B1` |
| `Mantiq-Portable-CUDA.zip` | `AD09B834848636C0204D1C1080F19C30A74D897572D9757B7B54EE7A34B919CC` |

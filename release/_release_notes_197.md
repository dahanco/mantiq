## Mantiq 1.9.7 — NVFP4 models, session-aware cache, loop-guard and tool-call fixes

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (canonical, sm_75/86/90 + PTX for Blackwell) + `build-q4lite/mntq.exe` (Qwen4) | NVIDIA, compute capability 7.5+ |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` (native qwen4exp, MTP drafting) | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |

## What changed since 1.9.6

- **NVFP4 (ModelOpt) GGUFs run as-is.** Routed gate/up experts stored as ggml NVFP4 (type 40) are
  converted to Q4_K at stage time with their per-expert `.scale` sidecar folded in (scalar path plus a
  new AVX2 kernel), shared-expert and dense projections land in their resident F16/BF16 forms in the
  pack builder, and the shadow pack applies the same scale folding. ModelOpt-converted Qwen4 files
  (e.g. the NVFP4 IQ4_NL quant) add and run without a separate conversion step.
- **Session-aware prefix cache.** The server now tracks agent sessions (Claude Code / OpenCode / Codex
  session headers, or a Responses `prompt_cache_key`): a per-session ledger (turns, in-flight requests
  — never evicted — token totals, TTL) and a block-hash prefix index that predicts how much of a new
  prompt is already cached, scored against what the engine actually reused (`mntq:prefix_predicted_*`
  metrics). Paused sessions' seam checkpoints are protected from eviction engine-side (`keep=` hashes,
  word-wise FNV-1a in `conv_cache.hpp`), and checkpoint mounts shorter than a predicted minimum are
  skipped as not worth their restore (`minreuse=`). A TTFT histogram and completed/cancelled/failed
  outcome counters joined `/metrics`.
- **Priority queueing.** `service_tier` (`priority` > `auto`/`default` > `flex`) is accepted on the
  Responses API and stamps the request's queue priority server-side: the fair lock picks priority
  waiters for a free place with aging (`MNTQ_PRIORITY_AGING_S`, default 60 s per tier step), and
  background Responses jobs dispatch by priority then submission order. On this one-machine server the
  tiers order work; they do not add capacity.
- **Loop guard, second verse.** A near-repeat guard watches prose outside tool calls: the same long
  sentence (≥40 chars, ≥6 words) written again — 3× in the answer, 4× in thinking, not necessarily
  back to back — gets the penalty, then the thinking is closed / the answer ended, like an exact
  loop. Code-shaped and short lines never count. And a tool call whose loop survives its one
  penalty now ends the answer as `length` (half-written call, client must not run it) instead of
  filling an argument to the token cap.
- **Qwen4 tool-call parsing is more forgiving.** The frontend now also reads Qwen4's shorthand
  `<P>value</P>` parameters, salvages a call whose `<function=name>` lost its closing `>`, resolves
  tool names case-insensitively to the declared schema name, maps parameter aliases to the declared
  names (`oldText` → `oldString`, search text in `code`/`query` → `pattern`, …), coerces boolean
  parameter text (`True`/`TRUE` → `true`), and accepts a parameter closed with its own name as the
  end tag. An unclosed `<parameter=` is malformed (#706), and a streamed call the parser marked
  incomplete finishes as `length`, never as a runnable `tool_use`.
- **Build.** The portable CUDA default is now explicit: SASS for sm_75/86/90 plus one PTX
  (100-virtual) that JITs on Blackwell, with compressed fatbins and stripped Release binaries
  (no PDBs); the pack stamp's arch list matches the shipped targets. `mntq.py` builds with
  `cmake --parallel` (CMake 4).

`VERSION` is 1.9.7 in the main tree and both portable packages; the `MNTQ-BUILD.json` version fields are
synced. Both portable binaries were rebuilt from this tree and embed 1.9.7; `release\_zip_verify.py`
confirmed it. The portable packages ship no `models_cfg` — no model configs or expert packs included;
models are added on first start.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `C7D2B65E01636A873398134F0482EB6B773119B8D0FF1551D73E75B6E354BB37` |
| `Mantiq-Portable-CUDA.zip` | `85AD3700EB1EAAC6FC9AC228F499E60094680BCE266A11D613F176FB31E5736C` |

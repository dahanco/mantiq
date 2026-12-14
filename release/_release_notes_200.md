## Mantiq 2.0.0 - its own terminal and a fresh browser on start, FP32-exact prefill, llama.cpp API parity

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (q4_lite: Qwen4-35B-A3B and qwen35moe/Qwopus, sm_75/86/90 SASS + PTX for Blackwell) + bundled trimmed `llama-server.exe` (b13171) | NVIDIA, compute capability 7.5+ |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` (native qwen4exp, MTP drafting) + `llama/llama-server.exe` lane | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |

## What changed since 1.9.9

- **Mantiq starts in its own terminal.** A start with no visible console (a shortcut, a launcher that hid the
  window, a pipe on stdin) reopens in a window of its own, so the engine's loading lines and the server's
  addresses stay readable; `MNTQ_TERMINAL` keeps the new window from opening another. A start that already has
  a terminal (`START-MNTQ.bat`, a shell), a service manager, `--yes`, and the setup/check/report/bench/tuning
  runs keep the terminal they were run from.
- **The dashboard opens in a fresh browser.** On Windows the page opens in Chrome (or Edge) with a throwaway
  profile, a new window with no cache - the same read Ctrl+Shift+R forces, on every start - and `index.html` is
  served `Cache-Control: no-store` so the page shipped with the running version is always the one used. Neither
  browser: the default browser. Profiles older than a day are swept. Starting a model from the Models page
  (Switch to this), changing its engine settings, updating, or deleting the last model reloads the page that
  asked for it when the server is back - one window, not a second one beside it; only a restart on a new port
  opens a window.
- **FP32-exact dense projections (opt-in, `STRATA_PREFILL_FP32=1`).** Prefill dequantizes weights and keeps
  activations in FP32 (`native32` / `bf16f32` GEMMs, `h2f`), removing the double rounding of the FP16/BF16
  path that made the chunked read diverge from the verify-window read (~15% RMS in the final residuals within
  the first tokens; logit gap -0.28 vs +0.75 nats on the captured prompt). The token path is unchanged (Q8_1
  activations over exact dequantized weights, as llama.cpp).
- **Prefill memory sizing fixed.** The qwen4 serve arena is reserved in the cache sizing and halved on an init
  failure, so a long first prompt no longer OOMs into the verify-window fallback; an explicit `--prefill` is
  clamped to what fits (an 8192 chunk no longer sizes the cache to 0 slots and refuses `--spec`).
- **llama.cpp API parity for harnesses.** The Chat, Anthropic Messages and Responses APIs now match llama.cpp
  and keep harnesses usable: an operator-side `force_tool_choice` (run config / `MNTQ_FORCE_TOOL_CHOICE`); a
  loop guard on tool-bearing API requests (off by default); tool templates rendered byte for byte as llama.cpp
  does (dropped `strict`, the flat `{"type":"function","name":X}` form, near-miss names and parameter aliases
  resolved against the declared schemas); Responses accepts `include: reasoning.encrypted_content` and
  `reasoning.summary` and passes an undeclared function name through instead of failing the turn; the thinking
  budget closes reasoning at the hard limit in llama-server's own terms (a budget at or above the cap is
  answered); compaction summaries are not thought out; a tiny `max_tokens` from a full-window harness is
  answered from the room the engine really has; streaming deltas and usage follow llama.cpp's shape (empty
  `content` on a tool-only answer, `reasoning_content` present, the completion's thinking share); the model is
  listed while it (re)starts; `/props` carries the full sampler defaults.
- **llama lane: b13171, measured defaults, bundled server.** `llama-server` b13171 is the default, the MoE
  cache lane is opt-in, the merged-MTP spec and the cache/context/ubatch rules come from sampled-chat
  measurements (MoE cache 4096 + draft n-max 2: 73 tok/s vs 47 at 2048/n4). `llama-server` is also resolved
  from `build/`, and both portable packages bundle a trimmed b13171 beside the engine, so the lane works
  without a separate download.
- **Dense lane** creates `models_cfg/` on the first add (a fresh portable package ships without it).
- **Quant tool** sampling defaults per family (glm, deepseek, minimax, qwen) match llama.cpp's own defaults.
- Harness-compatibility tests added (`tests/test_harness_compat.py`: tool-choice forms for every API, the forced
  tool choice, llama.cpp-shaped streaming/usage).

`VERSION` is 2.0.0 in the main tree and both portable packages; the `MNTQ-BUILD.json` version fields are synced.
Both portable binaries were rebuilt from this tree and embed 2.0.0; `release\_zip_verify.py` confirmed it. The
portable packages ship no `models_cfg` - no model configs or expert packs included; models are added on first
start.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `933E929458D240AA46FE77FD123D042A6B19EE496EAF7C6B20DC731561D6F36F` |
| `Mantiq-Portable-CUDA.zip` | `9266AB863667FB1AA65B6375744FAD5CE76AD641311B21B7F732300FFBA3C867` |

## Mantiq 2.2.0 - Connect your coding agents, tougher tool-call parsing

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (q4_lite: Qwen4-35B-A3B and qwen35moe/Qwopus, sm_75/86/90 SASS + PTX for Blackwell) + bundled trimmed `llama-server.exe` (b13171) | NVIDIA, compute capability 7.5+ |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` (native qwen4exp, MTP drafting) + `llama/llama-server.exe` lane | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |

## What changed since 2.1.2

- **Connect your coding agents.** `./mntq.sh --connect opencode` (or `pi`) writes Mantiq's provider into
  OpenCode's (`~/.config/opencode/opencode.json`) or Pi's (`~/.pi/agent/models.json`) config — merged,
  never destructive, with a timestamped backup — and `--connect-check` audits the saved config and probes
  the running server with one real tool call. The dashboard gains a **Connect** tab with the same actions,
  per-agent status badges, copyable JSON snippets and live step-by-step check results
  (`GET /api/connect/status`, `POST /api/connect/apply`, `POST /api/connect/check`).
- **Tool calls survive truncation.** The model-output parser now recovers like Strata's: lenient JSON
  (trailing commas, single quotes, Python spellings, unclosed brackets, ```json fences), cut-argument
  recovery for calls cut short by token caps (in live parsing, streaming, and replayed history across
  OpenAI/Anthropic/Responses), declared-type coercion through `anyOf`/`oneOf`, and JSON-form calls.
  History rendering shows the recovered members instead of a raw `{"arguments": …}` blob or a 400.
- **The thinking log line tells the truth.** Progress now reads `thinking: 1987 / 5999 cap (ctx 49152)`
  (the harness cap / configured budget) instead of conflating the request's output limit with the
  thinking limit.
- **Inside:** `mntq.py` is now a thin CLI over the `mantiq_core` package (constants, utils, builder,
  hardware, downloader, runtime, connect) with every name still reachable as `mntq.<symbol>`;
  explicit exports, MenuChoice menus, `SetupContext` setup pipelines, defensive flag-extraction and
  hardware-query helpers. Ruff, mypy and pytest are configured in `pyproject.toml` and run in CI on
  Ubuntu/Windows × Python 3.10/3.12. The fused 256/8 route + resident-plan verify port and the
  greedy-round draft skip (measured in `docs/UPSTREAM_PORTS.md`) are in this build.
- Removed with 2.2.0: `chat.py` (the dashboard chat replaces it) and `build-q4lite.bat` (the one CUDA
  engine is built by `build-q4lite-portable.bat`).

`VERSION` is 2.2.0 in the main tree and both portable packages; the `MNTQ-BUILD.json` version fields are synced.
Both portable binaries were rebuilt from this tree and embed 2.2.0; `release\_zip_verify.py` confirmed it. The
portable packages ship no `models_cfg` - no model configs or expert packs included; models are added on first
start.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `2A6235DA04728AF7F7D8717DEDF53CC36BC8B7C82D4A174C298CB8D62FC4218D` |
| `Mantiq-Portable-CUDA.zip` | `7D75FCDF7DDA11EC36768703FD15C19B135DA75FD9998777C2A6035A31A4B6E2` |

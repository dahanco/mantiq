# Mantiq with agentic coding harnesses (OpenCode, Pi, Hermes, Cline, Claude Code)

Mantiq serves an OpenAI-compatible API (`/v1/chat/completions`, `/v1/responses`)
and an Anthropic-compatible one (`/v1/messages`) on port **7711** by default.
The presets in this directory point a harness at it:

- `opencode.json` — merge the `provider.mantiq` block into
  `~/.config/opencode/opencode.json` (or `opencode.jsonc`), then run
  `opencode --model mantiq/qwen35moe`.
- `pi-agent.json` — merge the `providers.mantiq` block into
  `~/.pi/agent/models.json`, then run `pi --provider mantiq --model qwen35moe`.
  Headless: `pi -p --provider mantiq --model qwen35moe "your task"`.
- `hermes.yaml` — merge the `providers.mantiq` block into Hermes' `config.yaml`
  (`%LOCALAPPDATA%\hermes\config.yaml` on Windows, `$HERMES_HOME\config.yaml` if set, else
  `~/.hermes/config.yaml`), then run `hermes --provider mantiq -m qwen35moe`.
  (The dashboard's Connect page and `mntq.py --connect hermes` write this for you.)

## Launch

```bat
START-MNTQ.bat
```

(or `./mntq.sh` / `python mntq.py --yes --backend cuda --port 7711` with an
existing model config). The first run builds the engine pack and the model
config; later runs just start. The server log's startup lines confirm the
effective thinking settings:

```
[mntq] thinking budget: 8192 tokens (then the answer)
[mntq] harness requests (tools, not the web chat): thinking capped at 5999 tokens (under 6000), ...
```

## Settings that matter for agents

| Knob | Where | Default | Effect |
|---|---|---|---|
| Context size | model config (`contexts`/ctx) | 32768 | Match the harness's `limit.context` / `contextWindow` to this. Larger harness values only shrink the output room Mantiq can offer. |
| `thinking_budget` | model config | **8192** | Reasoning tokens before the budget closes thinking and the answer/tool call follows. `0` = no budget. Dashboard-editable. |
| Harness thinking cap | `MNTQ_HARNESS_THINK_CAP` env | 5999 | For tool-bearing API requests only (not the web chat): thinking never reaches 6000 tokens, whatever the config or client asks. `0` disables. |
| Tool-step thinking | `MNTQ_HARNESS_STEP_THINK` env | 1024 | Budget for requests that follow a tool result (each tool result is a new request). Turns that start a task use the cap above. `0` = no thinking on follow-ups — not recommended: the model then reasons in its answer text. |
| `reasoning_effort` | per request | config's level | `none/low/medium/high/xhigh/auto` map to the template's levels. Anthropic `thinking.budget_tokens` is honoured as an upper bound (the harness cap still wins). |
| Prompt cache | built in | on | Seam checkpoints (`open=`) plus per-session prefix reuse: appending a tool result re-reads only the new tail; paused sessions' checkpoints are spared from eviction (`keep=`). Nothing to enable. |
| KV-shift salvage | engine `--kv-shift` / `MNTQ_KV_SHIFT` | auto | When a rendered prefix mutates early (timestamp, file tree), exact prefix matching fails past the mutation. On pure-RoPE fp16-KV models the matching block after it is salvaged natively: staged out of the KV pools, de-rotated by the position delta, written at its new position (`KV_SHIFT_SALVAGED` in the log; the llama.cpp lane uses its `cache_reuse` for the same). Hybrid/GDN models never shift — recurrent state can't be repositioned — and log `KV_SHIFT_BLOCKED` with the salvaged length and reason, keeping the exact checkpoint restore. `off` disables salvage everywhere. |
| Prefill pipeline | `MNTQ_QM_PREFILL_PIPE` env (engine) | on | Pipelined prefill; set `=0` to revert on machines where it misbehaves. |
| Loop guard on API | `MNTQ_LOOP_GUARD_API=1` env | off | llama.cpp-style faithful pipe by default. Opt in only if a model loops on repeated identical calls. |
| Anti-loop guard | `MNTQ_HARNESS_ANTI_LOOP=0` env / `"harness_anti_loop": false` config / `--no-harness-anti-loop` | **on** | Counts consecutive probe-only turns (bash/execute/read/…). At the threshold it appends a steering note at the tail (prefix cache untouched); one probe later it opens the turn with a declared `edit`/`write` call. Only fires when the request declares a mutation tool. Log: `[harness-guard] …`. |
| Max probe loops | `MNTQ_MAX_PROBE_LOOPS` env / `"max_probe_loops"` config / `--max-probe-loops N` | 3 | Probe turns before the nudge; forcing at N+1. Also fires one turn early when the identical probe repeats verbatim. After a compaction it nudges probes to trust the summary and implement instead of re-deriving. |
| RAM reserve | `--ram-reserve-mb` / `MNTQ_RAM_RESERVE_MB` env / `"ram_reserve_mb"` config | 4096 (Windows) | Free physical RAM the memory guard keeps in reserve. Below it, paused session checkpoints are evicted (oldest idle first, never in-flight) and garbage is collected before the next prefill is admitted. `0` disables. |
| Prompt-cache RAM cap | `--max-cache-ram-mb` / `MNTQ_MAX_CACHE_RAM_MB` env / `"max_cache_ram_mb"` config | auto: 25% of free RAM | Cap on the session ledger's checkpoint-metadata footprint; oldest idle sessions fall first when exceeded. `0` = no cap. |

**Windows responsiveness guard** (always on for the engine process): the engine
subprocess runs at `BELOW_NORMAL_PRIORITY_CLASS` and its CPU threads are capped
at *(logical cores − 2)*, and its VRAM reserve flag is raised to at least
1536 MiB — so Windows keeps cores for the UI/harness terminals and the expert
pool never pushes allocation into slow PCIe shared-memory fallback that stalls
`dwm.exe`. For belt-and-braces, also set **NVIDIA Control Panel → Manage 3D
Settings → CUDA – Sysmem Fallback Policy = Prefer No Sysmem Fallback**.

## Behavior notes

- **Streaming tool calls** follow the OpenAI spec: `index`, `id`,
  `type: "function"`, name first, then incremental `function.arguments`
  pieces, ending with `finish_reason: "tool_calls"`.
  `stream_options.include_usage` returns a final usage chunk with
  `prompt_tokens_details.cached_tokens` and
  `completion_tokens_details.reasoning_tokens` — use it for compaction
  triggers.
- **Reasoning separation:** reasoning streams as `reasoning_content`
  (OpenAI) / `thinking` blocks (Anthropic); `delta.content` never carries
  `<think>` tags.
- **Unknown fields** (`metadata`, `store`, `extra_body`, …) are ignored,
  never a 400. Sampling fields with unreadable values are the only 400s.
- **Cancellation:** closing the client connection (Esc/Ctrl-C in the
  harness) aborts the decode promptly and leaves the prompt cache intact.
- **Overflow:** if `prompt + max_tokens` exceeds the context but the prompt
  fits with ≥1024 tokens to spare, Mantiq answers with up to the room left
  instead of rejecting (a reject makes harnesses compact-and-resend in a
  loop). The log line says so when it happens.
- **Parallel/sub-agents:** requests are served FIFO with fair slicing;
  per-session checkpoint sparing keeps paused sub-agents' prefixes mounted.
  `parallel_tool_calls: false` (OpenAI) / `disable_parallel_tool_use`
  (Anthropic) is honoured.
- Temperature: leave sampling to the harness; absent fields use the model
  config's sampling defaults (`temperature: 0` in the request means greedy).

## Process & thread hygiene

- **Bounded server concurrency:** at most 16 request handlers run at once
  (`MNTQ_HTTP_CONCURRENCY`); excess connections wait in the listen backlog
  instead of piling up threads. Keep harness sub-agents at **1–2 parallel**
  against one GPU — more just queue.
- **Timeouts:** keep harness tool timeouts finite (≤120 s recommended). On
  disconnect/abort the server cancels the decode immediately; a tool that
  ignores its timeout leaves the *harness* waiting, not the server.
- **Windows process trees:** bash/execute tools spawn child processes
  (node, git, …) that can outlive their turn. If orphans accumulate, kill by
  tree, not by name: `taskkill /PID <pid> /T /F`. Prefer harness settings
  that terminate the whole tree on timeout where offered.
- **Verifying quiescence:** `GET /status` reports `active_threads` —
  after a turn (or an abort) it returns to the idle baseline within a
  second. The engine runs below-normal priority with its threads capped at
  cores−2 (see the Windows guard), so an idle server costs ~0% CPU while
  the harness runs its tools.
- **Strict single-user isolation (optional):** start Mantiq with
  `MNTQ_HTTP_CONCURRENCY=4` (PowerShell: `$env:MNTQ_HTTP_CONCURRENCY="4"`)
  and keep sub-agents at 1–2; one GPU cannot usefully prefill in parallel.
- **Compaction:** presets reserve 8192 tokens (compact at ~75% of a 32768
  context). Match the harness-side `limit.context`/`contextWindow` to the
  model config's context so the reserve means what it says.

Cleanup helper for orphaned harness/tool children on Windows (paste into
PowerShell; kills a process *tree*, the children a bash tool spawned):

```powershell
function Stop-HarnessTree([int]$ProcessId) {
    # Stop a harness/tool process and everything it spawned (node, git, shells).
    taskkill /PID $ProcessId /T /F 2>$null
}
# example: stop a stuck Pi/OpenCode tree by its top process id
Get-Process node -ErrorAction SilentlyContinue | Select-Object Id, ProcessName
Stop-HarnessTree <pid>
```

## Troubleshooting

- *Thinking runs very long on turn 1:* the budget in the log line is the
  config's; the harness cap only applies to tool-bearing requests. Lower
  `thinking_budget` in the model config or send `reasoning_effort`.
- *Turns end empty:* the model stopped inside its thinking. Mantiq's
  harness "act now" retry fires once for exactly this case; if it recurs,
  the model is the limit — a higher quant helps more than settings.
- *Cache misses every turn:* the harness is reordering tools or editing
  history mid-conversation. Tool order is stabilised server-side; edited
  history re-reads from the edit point only. A harness that flips
  `enable_thinking` between requests is the same fault by another door: the
  template writes that flag into the FIRST line of the system prompt
  ("Reasoning effort is set to …"), so every flip rewrote the cacheable
  prefix and the whole conversation was read again. Mantiq carries a harness
  request's "no thinking" through the engine's decode-time budget instead, so
  the head stays put; set `MNTQ_HARNESS_STABLE_HEAD=0` to opt out.

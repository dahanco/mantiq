# Ideas from llm-d-router (llm-d/llm-d-router), and where they landed

llm-d-router is a Kubernetes/Gateway-API routing layer over fleets of
vLLM/SGLang pods (Envoy + Endpoint Picker plugins, a P/D sidecar, and a
coordinator pipeline). Mantiq is one process on one machine, so its
fleet concepts were translated as: *pod → --parallel slot / conversation
checkpoint*, *fleet load → queue + in-flight tokens*. Concepts only were
borrowed (llm-d is Apache-2.0; nothing was copied).

## Landed (serve layer + engine eviction protection)

* **Checkpoint protection via `keep=`** (the follow-up this file originally
  listed first): the ledger stores each session's seam/last/end token
  hashes (word-wise FNV-1a, `conv_cache::token_hash` — identical in Python
  `sessioncache.token_hash`), and `run()` stamps the most recent other
  sessions' hashes as `keep=<hash>,...` on the GEN line. Engines that
  implement it skip those checkpoints during eviction while they remain
  valid (native loops via the new `eviction_victim` overload in
  `include/strata/program/conv_cache.hpp`; GLM loop via `slot_lru` and
  `ckpt_keep` victim choice). Root pinning is unchanged, and if every
  candidate is protected the plain LRU still applies, so eviction always
  makes progress. DS4/MM3 parsers ignore the unknown key for now.

* **Session identity + accounting** (`serve/sessioncache.py`, adapted from
  llm-d's agent-identity / session-state-producer): identity from
  `x-claude-code-session-id`, `x-session-affinity` (OpenCode),
  `x-opencode-session-id`, `x-llm-d-session-id`, `session-id`/`session_id`,
  else a Responses `prompt_cache_key`. Bounded ledger (TTL
  `MNTQ_SESSION_TTL_S`, default 3600 s; `MNTQ_MAX_SESSIONS`, default 4096)
  tracks turns, in-flight, prompt/output/reused tokens per session and
  never evicts a session with a request in flight. Wired at
  `Service.run()` (begin at the engine turn, finish at DONE) via the
  `_session` sampling key the handlers stamp.
* **Prefix-reuse prediction** (adapted from approx-prefix-cache-producer):
  chained block hashes (default 256 tokens, `MNTQ_PREFIX_BLOCK_TOKENS`) of
  finished prompts predict how much of a new prompt was already available;
  the engine's delivered reuse is scored against it. Exported as
  `mntq:prefix_predicted_reused_tokens_total`,
  `mntq:prefix_prompt_tokens_total` (delivered reuse is the existing
  `mntq:prefix_delivered_reused_tokens_total` / `llamacpp:prompt_tokens_cached_total`).
  Predicted ≫ delivered means checkpoint eviction is losing reuse.
* **Outcome / outlen / TTFT metrics**: `mntq:requests_{completed,cancelled,failed}_total`,
  `mntq:outlen_{short,long,unknown}_total` (llm-d outlen-bucket rules), and
  an `mntq:ttft_seconds` histogram on `/metrics/prometheus`; the same series
  plus session aggregates are in the `/metrics` JSON (`totals`, `sessions`).
* **Background-job priority** (from flow-control priority bands): Responses
  `service_tier` flex/priority now accepted and stamped server-side as a
  job priority (`serve/sessioncache.tier_priority`);
  `serve/response_jobs.py` dispatches highest-priority first, FIFO within a
  tier. Priority 0 (the default) is the previous plain FIFO.

Tests: `tests/test_sessioncache.py` (`python -m unittest tests.test_sessioncache`).

* **Sync-request priority** (llm-d's priority bands): the FairLock FIFO now
  carries a per-waiter priority (Responses/chat `service_tier`, stamped
  server-side; background jobs already had it). With one place, the highest
  effective priority goes next — aging (+10 per `MNTQ_PRIORITY_AGING_S`,
  default 60 s; 0 = strict) keeps flex from starving. With several places
  (`--parallel`) the FIFO is unchanged, so an all-places waiter (image
  encode, reload) is never leapfrogged. Same-priority waits stay FIFO.
* **`--validate-config`** (`python -m serve.server --validate-config
  --engine <engine> --config <file>`): parses the run config and checks the
  fields/startup paths the server consumes (exe exists for real engines,
  tokenizer dir/vocab, arg/env/sampling shapes, gpu forms, reasoning level),
  printing warnings for things the server would silently skip (missing
  lib_dirs, unknown backend). Exit 0/1, nothing started.

* **`keep=` + `minreuse=` in DS4/MM3** (their shapes differ from the native
  loops, so the semantics are slot choice, not eviction): a sequence/slot
  whose cached tokens start with a paused session's seam hash
  (`conv_cache::prefix_hash_in`) is spared while another idle one exists —
  MM3 in `pick_slot` (`SlotView.spared`), DS4 in the multi-conversation
  admit. `minreuse=` (llm-d selective-kv's threshold form) makes a shared
  start shorter than N tokens count as none in slot/conversation choice
  and in the native loops' checkpoint mounts; a continued resident state
  is exempt everywhere (nothing is restored for it). The serve layer
  stamps `minreuse=` from the reuse prediction under queue pressure
  (`MNTQ_MIN_REUSE_TOKENS`, default 512; 0 = off). DS4's single-sequence
  loop does not apply `minreuse=` yet. Note MM3/DS4 slot choice already
  had llm-d's reuse-then-LRU shape (`pick_slot`, DS4 admit) — `keep=` adds
  the paused-session protection on top.

## Deliberately not done yet (next steps, in order)

1. **Burst co-location** for `--parallel` (llm-d's burst-prefix producer):
   group same-prefix requests arriving within a short window onto one
   conversation/slot. Slot choice itself already prefers reuse then LRU
   (MM3 `pick_slot`, DS4 admit, GLM slots).
2. **Multimodal embedding cache** (resized pictures are cached today;
   checkpoints are text-only, so vision turns re-encode).
3. **Tune `MNTQ_MIN_REUSE_TOKENS` from data**: the predicted-vs-delivered
   series now shows what mounts exist; whether skipping sub-threshold
   restores under pressure helps on a real engine is measurable from it.

## Not applicable

Gateway API / InferencePool / Envoy ext-proc, Helm/HPA/leader election,
Redis cross-replica sync, NIXL/Mooncake/SGLang KV connectors (no second
pod to pull KV from), LoRA affinity (one model per process), topology
affinity across racks, multicluster rendezvous, and chunked decode
(llm-d deprecated it; the fair slice is the in-engine equivalent here).

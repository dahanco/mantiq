# Upstream Strata ports (Mantiq 1.8.2 work tree)

Three ports from upstream Strata `3142b66b` are present in this work tree. Guarded suffix-lookup windows are
promoted to the default on one-GPU CUDA; PLE compact/copy-stream and EXPDEC remain opt-in and off by default.
The released `v1.7.7` binaries contain the promoted lookup window and the EXPDEC/PLE code behind their flags; the 1.8.0 build adds tunable adaptive expert promotion and a trace-built expert profile.
The promoted CUDA build is `build-cuda`
(CUDA 13.4, `sm_75;80;86;89`, `STRATA_NATIVE_EXPERTS=ON`, `STRATA_PORTABLE=ON`).

## DFlash2 pack drafter (`--draft dflash2`) — Flash2's Niko-Strata DF2P port

Ported from `zgsndzq/qwen4-35b-flash2` (itself Niko1221/Strata main): the generic DF2P pack drafter
(`src/core/dflash2.cpp`, `src/kernels/cuda/dflash2.cu`, `include/strata/core/dflash2.hpp`,
`kernels/dflash2.hpp` + `dflash2_mask.hpp`) for Qwen4, beside the existing GLM GGUF drafter
(`--dflash`, exclusive with it). Verbatim copies except: Green-Context wiring removed (streams are
plain), UBTree mode removed (the linear selector only; `tree_mode_` stays false), `kVerifyLongT`
is 16 (Mantiq's widest window), and the causal-attention geometry is the literal `"flash_next"`.
The draft head runs Flash2's interleaved path: `native_q8_1_interleave` (kernel + wrapper ported
into `native_mmvq.cu`, same IL layout) feeding `native_mmvq_il` when the format/width is supported
(`STRATA_DF2_HEAD_IL=0` falls back to plain `native_mmvq`). Small deps copied with
them: `core/tap_plan.hpp`, `core/dflash2_attention_mode.hpp`, `kernels/gfx_arch.hpp`,
`kernels/pdl.hpp` + `core/dispatch_stats.hpp` (PDL definitions in `src/kernels/cuda/pdl_defs.cu`:
scope never set by Mantiq's recorder yet), `core/per_device_flag.hpp`, `core/sm120_series.hpp`,
`core/nv8211.hpp`, `core/emulate.hpp`, `core/defaults_026.hpp`. `dp4a.hpp` gained Flash2's
`STRATA_DP4A` macro; `NativeHead` gained a dead `is_split()/gather_rows()` stub (no peer head).

Verifier taps (`set_taps` in `verify.hpp`/`verify.cpp`): the pack's requested layers
(`cfg taps`, e.g. RadixArk pack 19/23/27/31/35) are captured per window row into the existing
`tap_dev_` buffer — block-input style from the layer's `mixed_` after its HC read (the Qwen4 tap),
output style from the completed residual. Style resolution is `tap_plan`'s (pack `cfg tap`, else
Qwen4/RadixArk packs default to block-input), overridable with `--draft-tap`.

Wiring (`--draft dflash2 --draft-model PACK`, `--draft-conf`, `--draft-fallback mtp|none`,
`--mtp-draft-vocab`; default fallback none = solo, no MTP layer loaded, as Flash2): the pack loads
before the prompt read, binds after `ver.init`, and drafts in
`draft_after_commit`'s place from the committed window's taps. Window size by cumulative selector
probability (`--draft-conf`) else `--spec-min-p`. Suffix lookup is deferred to the pack in this
port. All three loops are wired: CLI, the artifact serve loop, and the repl/rows loop that
`--serve` on a native pack actually routes to (`native_serve`). In the browser it is selected
like any other drafter: the model card's front Draft chip is a four-item dropdown - Off / MTP-In /
MTP / DFlash (MTP-In = the model file's own NextN block; choosing MTP opens the file picker for an
external MTP .gguf and rebuilds, choosing DFlash opens the picker for a .pack or .gguf) - and
Settings > Model shows the same choices reduced to Off / MTP / DFlash - the settings
writer (`serve/models.py`) discovers the pack beside the model (`Dflash/dflash2-q4_0-sel4.pack`
under the installer's models folder, or the Flash2 release's `models/qwen4/dflash2/`) and writes
`--draft dflash2 --draft-model <pack> --draft-conf 0.7 --spec 8`, plus `--mtp-draft-vocab` when
one is found; the Draft dialog's file picker accepts the same `.pack`. The serve/repl loops call
`begin_request` per turn (ring-log rebuild over the resume point; a cold ring only costs draft
quality, never correctness) and `note_rows` on every committed window. The prompt reads **batched**
with DF2 on: `Prefill::set_taps` captures the tapped layers during the chunked read (block-input at
the HC read, output at the half-1 write) and hands each chunk to the drafter's `context()` — measured
on an 8,000-token serve prompt: 7.9 s (~1000 tok/s) instead of ~59 s through verify windows, with
acceptance unchanged (71/74 that turn, 11/12 on the resume turn). A mid-request draft
failure kills the drafter for the server and the MTP drafts from there on; the turn is never lost.

Measured on this machine (RTX 3070 8 GB, Qwen4 UD-IQ1_S `pack-orig`, 199-token prompt, greedy,
128 decoded, `--spec 8`; drafts via `dflash2-q4_0-sel4.pack` + the release `draft_vocab.bin`):

| Arm | Decode | Acceptance |
|---|---:|---|
| MTP baseline (greedy: T=1, drafts skipped) | 73.2 tok/s | — |
| MTP non-greedy (temp 0.7, the mode MTP drafts in) | 85.7 tok/s | 57/71 |
| **DFlash2 pack, greedy** | **105.0 / 106.3 tok/s** (repeat) | 81/91 (89%) |
| DFlash2 pack, non-greedy | 115.4 tok/s | 91/92 (99%) |

Greedy output is deterministic across repeats and diverges from the T=1 token path at one
near-tie token (the known batched-window vs token-path effect); corrupting every second draft
drops acceptance to 16% with the continuation still coherent, so verification is doing its job.
Solo mode (no `--mtp` at all) verified working. The IL head is bitwise the plain head: a greedy
128-token run with `STRATA_DF2_HEAD_IL` on/off produced identical tokens.

Serve (`--serve`, native pack → repl loop, same prompt, GEN1 128 + GEN2 resume 32):
MTP 1436 ms decode (59/68 accepted) → **DF2 `--draft-conf 0.7`: 1327 ms (78/86; resume turn
25/25)**. `--draft-conf 0` offers 259 drafts but decodes slower (1647 ms): on 8 GB the wider
windows' expert traffic beats the extra accepted tokens, which is what the confidence cut is for.
On this repetitive prompt MTP already accepts well, so the serve gain is modest (+8%); the CLI
ladder above is the wider-window comparison.

## PLE compact read-ahead — `MNTQ_PLE_COMPACT`, `MNTQ_PLE_COPY_STREAM`

* `PleTable::gather_raw_iq4nl()` copies a chunk's 16 rows/token as raw IQ4_NL bytes (90 B/row) instead of
  dequantizing them on the host into 10,240 floats/token. Out-of-table rows are encoded as `d=0`, code 8 so
  the device dequant produces `+0.0f`, exactly matching the host `gather_batch()` path.
* `ple_iq4nl_dequant()` runs the upstream one-thread-per-value kernel on the compute stream.
* `MNTQ_PLE_COPY_STREAM=1` uploads those raw bytes on a non-blocking side stream. `ple_raw_free` prevents the
  single raw device staging buffer being overwritten before the previous chunk's dequant; `ple_copied` keeps
  the host-side double-buffer reuse guard correct, and `PleCopyDrain` drains the side stream on every exit.
* Requires an in-memory PLE table (`--ple-io mmap`, the default for a PLE-enabled qwen4exp model). Direct SSD
  mode has no mapping and automatically falls back to `gather_batch()`.
* Status: compiles and links (`iq_kernels.cu`/`ple.cu` syntax checks and the full CUDA build are clean); the
  flag strings and kernel are present in `build-ab\Release\mntq.exe`. **No local A/B measurement**: the active
  Qwopus/Qwen35Moe model has no `blk.1.ple_*` module (`PLE off`), and no qwen4exp PLE-table artifact is present
  on this machine. A PLE A/B needs a PLE-enabled model plus `--ple-gguf <table> --ple-io mmap`.

## EXPDEC shared-memory staging — `MNTQ_EXPDEC`, `MNTQ_EXPDEC_NC`

* `expdec_gu_kernel` / `expdec_gu_role_kernel` stage `NC` entries' q8_1 activations into dynamic shared memory,
  then apply each decoded weight block to all `NC` entries. `MNTQ_EXPDEC_NC` accepts 1..8; only 1, 2, 4 and 8 have
  kernels, so other values snap down to the next supported width (3->2, 5/6/7->4; default 4). The down projection
  stays on the default path.
* The k/lane order and `warp_sum` tree are unchanged from `native_gu_kernel`, so each column's sum is bitwise
  identical. A/B runs compare the `output :` line hash; all arms matched.
* Status: compiles and links; verified with B-A-B runs via `C:\tmp4\ab_flags.ps1`.

### Measured A/B (RTX 3070, Qwopus 35B A3B, `_p1024.txt`, 64 generated tokens)

| `MNTQ_EXPDEC_NC` | baseline tok/s | EXPDEC tok/s | change | output hash |
|---:|---:|---:|---:|---|
| 2 | 65.18 | 64.00 | -1.8% | identical |
| 4 | 63.78 | 64.75 | +1.5% | identical |
| 4 | 65.38 | 63.94 | -2.2% | identical |
| 4 | 64.63 | 65.12 | +0.8% | identical |
| 4 | 62.63 | 65.47 | +4.5% | identical |
| 8 | 66.40 | 64.48 | -2.9% | identical |

Conclusion: the port is output-identical but **performance-neutral within noise** on this model/GPU; the
short repetitive `tokens_2048.txt` prompt hits EOS after three tokens and produces misleadingly large swings,
so it is not used for the conclusion. Keep `MNTQ_EXPDEC` opt-in.

Raw logs: `C:\tmp4\_mntq_bench\expdec_ab_p1024_*.txt`, `expdec_ab_final_confirm.txt`.

## Guarded suffix-lookup window — promoted (`--lookup-max-t`, `MNTQ_LOOKUP_MAX_T`)

* Ported upstream Strata's long suffix-lookup verify window: a repeated n-gram in the context can fill a window
  wider than the MTP's, so one verification commits many more tokens on rewrites/agent edit turns. The MTP still
  loads only `--spec` rows (its MMVQ graphs support a small set of widths); `draft_after_commit()` splits the
  follow-up draft so the MTP never proposes 11 rows nobody filled.
* `policy.choose()` only takes a window wider than `max(t_mtp + 2, 4)` after that match-length bucket has shown a
  real continuation (`seen >= kProbes`, `q >= 0.95`). A coincidental match in ordinary prose cannot unlock it.
* Promotion: with no `--lookup-max-t` and no `MNTQ_LOOKUP_MAX_T`, the engine enables `12` only when one CUDA GPU
  is visible, there is no layer split, `--suffix-draft > 0`, `--spec >= 2` and `--mtp-max-t > 0`. Everything else
  keeps the old off-by-default behaviour. `--lookup-max-t 0` / `MNTQ_LOOKUP_MAX_T=0` still disables it. The
  dashboard configs and launchers also set `MNTQ_LOOKUP_MAX_T=12` explicitly.
* No prompt-read win was proven: prefill deltas in the A/B runs were noisy (`+2.9% .. +9.6%` on the edit prompt),
  so this promotion is for decode speed only.

### Final guarded A/B (RTX 3070, Qwopus 35B A3B Coder, `--spec 4 --suffix-draft 4 --mtp-max-t 2`, 128 new tokens)

| Prompt | rep | baseline decode | lookup decode | change | prefill change | output |
|---|---:|---:|---:|---:|---:|---|
| code rewrite | 1 | 74.42 | 86.42 | +16.1% | +2.9% | identical |
| code rewrite | 2 | 74.93 | 87.92 | +17.3% | +4.6% | identical |
| code rewrite | 3 | 73.77 | 87.96 | +19.2% | +9.6% | identical |
| normal control | 1 | 64.79 | 67.45 | +4.1% | +14.7% | pre-existing nondeterminism |
| normal control | 2 | 66.46 | 64.45 | -3.0% | -4.3% | identical |

The code-edit output hash was `4496D96897A63679` in every arm. The control has two hashes that also occur in
baseline arms (`A4A431D54B4238DD`, `3CC1D0E806B35BE9`), so a single mismatch there is not attributable to lookup.
The control took only 5 lookup windows with narrow `7/8` drafts; its decode rate is neutral within noise.

Baseline: `C:\tmp4\baseline-v175-expdec-mntq.exe`, SHA-256 `EBDE9940A3315B74F1073AAD6DE450088AF80BEEB88F8FC9BC4C27476C2B60AD`.
Tested guarded variant: SHA-256 `7403DF95930CA329A74EDF96CF476A103C1F4F7823B5A0C35BFE47F0B9035ABF`
(historical A/B artifact; not retained in the tree).
Promoted binary: `C:\tmp4\mantiq\build-cuda\Release\mntq.exe`, SHA-256
`BE196E6FA34DA79C039990D3FFD8869E81DBB8D78B8C5B033C7327634D48B705`.

Raw logs: `C:\tmp4\_mntq_bench\lookup_ab_code3.log`, `lookup_ab_control2.log`; harness `C:\tmp4\lookup_ab.ps1`.

## Fused 256/8 route + resident plan — `MNTQ_FUSED_ROUTE_PLAN` (inside `STRATA_VERIFY_DEVICE_PLAN`)

Ported upstream Strata's `route_and_plan_256x8` (the qwen4-opt commit stack, since merged upstream): Qwen4/Qwen3.6's
256-expert top-8 routing and the all-resident expert plan in one kernel launch instead of `native_router_topk` +
the one-thread `resident_plan`. `topk_256x8_warp` is `route_topk<256,8>`'s arithmetic verbatim (same warp argmax
order/tie-break, same `expf(sel-top0)` warp-sum renormalisation), and the plan layout/order is `resident_plan`'s;
adapted to Mantiq's skip/ring contract (success: plan written, `*skip = ring`; any non-resident pick: `*skip = 0`,
counts zeroed, the host plan is used exactly as before).

Gating, deliberately narrow so the shipping default cannot change speed or output:

* Only inside the existing device-plan path (`STRATA_VERIFY_DEVICE_PLAN=1`, still **off by default** — upstream
  measured it neutral and kept it opt-in). With it off, every launch is the pre-port one.
* Only `NE=256, K=8, 2<=n<=8` windows. `n==1` stays on `moe_route`, because its router GEMV is the row-split
  `project_bf16`, whose summation order differs from `bf16_gemv_fp32_mmvf_multi`'s in the last ulp (measured:
  joining the batched branch at `n==1` diverged greedy output at token 36; at `n>1` both arms already use mmvf).
  The t1 kernel is ported but not wired into the verifier for that reason.
* `MNTQ_FUSED_ROUTE_PLAN=0` restores the separate topk + `resident_plan` launches inside the device-plan path.

### Measured A/B (RTX 3070, greedy, `--spec 2`, 1999-token prompt, 128 decode)

Deterministic arms (`--adapt-every 0 --pcie-frac 0 --expert-cache 4500`, `STRATA_IQ_MT_MIN=1`; identical hashes
within each arm across reps):

| Model | unfused decode | fused decode | tokens identical |
|---|---:|---:|---|
| Qwen4 UD-IQ1_S (`pack-orig`) | 65.39 tok/s (2 reps) | **66.54 tok/s** (2 reps) | **128/128** |
| Qwen-35B SignOfFour Q4_K_M (`pack-signfour`) | 58.36 tok/s (2 reps) | 58.55 tok/s (2 reps) | **128/128** |

Shipping-config arms (adaptive tier on, `pack-orig`, 3 reps each): default (host plan) 75.48 tok/s decode /
1065 tok/s prefill; device-plan unfused 74.63 / 1120; device-plan fused **75.22 / 1085** — i.e. fused ≥ unfused
(+0.8% decode) and indistinguishable from the current default, which is why the default stays host-plan.
Prefill is the chunked path and does not touch this code; its spread across identical arms (±5%) is the noise
floor of these runs. **No arm measured slower than the pre-port binary** (`mntq-baseline`, 75.03 tok/s decode).

## Greedy rounds no longer draft — CLI and artifact-serve loops

Found while measuring speculative windows: in greedy mode every verify window is `T=1` (a batched window can flip
near-ties against the token path), yet the CLI loop and the artifact-serve loop still ran the MTP drafter after
every round and threw the drafts away — `drafts accepted 0 of 0` at 1.66 ms/round (`--mtp-max-t 2`) or
4.89 ms/round (`--mtp-max-t 4`) on Qwopus. The repl loop already skipped the draft when greedy; the other two
loops now do the same (`sp.greedy` / `req_sp.greedy` short-circuits `draft_after_commit`). Non-greedy rounds are
untouched (drafts, `dprob` and the policy's round timing all behave as before), and a greedy round never reads
`drafts[]` afterwards (suffix lookup is also off in greedy), so the output is unchanged.

### Measured A/B (RTX 3070, Qwopus3.6 Coder MTP, CLI one-shot, greedy, 256 decode)

| Prompt | Arm | before | after |
|---|---|---:|---:|
| 2K | `--mtp-max-t 2` | 57.83 tok/s | **63.19 tok/s** (+9.3%) |
| 2K | `--mtp-max-t 4` | 48.41 tok/s | **62.92 tok/s** (+30%) |
| 4K | `--mtp-max-t 2` | 53.58 tok/s | **58.49 tok/s** (+9.2%) |
| 4K | `--mtp-max-t 4` | 45.75 tok/s | **58.64 tok/s** (+28%) |

Output token-for-token identical before/after in every arm (256/256); prefill unchanged (512–533 tok/s both
sides). Serve caveat: Qwopus `--serve` takes the repl loop, which already had the guard — the artifact-serve
loop (`!native_serve`, Strata-format packs) has the same fix by inspection but no such pack is on this machine
to A/B it. Non-greedy sanity (`--temperature 0.7`): 170 rounds, drafts accepted 87/172 MTP + 18/20 suffix —
drafting still runs exactly as before.

## Interleaved multi-column MMVQ — `MNTQ_MMVQ_IL`, `MNTQ_MMVQ_IL_ROWS`

Ported from Xolotl's interleaved MMVQ design (`STRATA_MMVQ_IL`). The verify window's Q8_1 activations are copied once
into a position-major/block-major layout where one aligned `int4` carries the same code position of 4 or 8 columns.
The K-quant / IQ4_XS dot then decodes a weight block once for the whole window instead of once per column.

* `native_quantize_q8_1_il()` writes the plain Q8_1 image and the interleaved copy in one launch (a 4-lane butterfly
  forms each packed int). `native_mmvq_il()` runs the IL kernel for Q2_K..Q6_K and IQ4_XS, 2..8 columns.
  Other formats and wider windows stay on the existing exact path.
* The four virtual warps walk the weight blocks in the same order as the exact multi-column kernel and are summed
  in the same order before the XOR reduction, so a column's value is intended to be **bit-identical**. Verification:
  `mmvq_il_parity` compares the copy and all widths 2..8 against `native_mmvq` on synthetic finite blocks.
* Default **on** on CUDA. `MNTQ_MMVQ_IL=0` restores the old kernels and the old arena size (no interleaved scratch is
  allocated). `MNTQ_MMVQ_IL_ROWS=1|2` selects rows per warp; values above 2 snap to 2 (occupancy limit).

Status: compiled and parity-checked. `mmvq_il_parity` reports 0 bits different for the q8_1 copy and for all
widths 2..8 of Q2_K, Q3_K, Q4_K, Q5_K, Q6_K and IQ4_XS.

### Measured A/B (RTX 3070, Qwopus 35B A3B, `tokens_lookup_code.txt`, 128 new tokens)

| Arm | `MNTQ_MMVQ_IL` | decode (tok/s) | prefill (tok/s) | output hash |
|---|---:|---:|---:|---|
| base 1 | 0 | 104.18 | 244.0 | `7B9A083713C5B7C9` |
| variant | 1 | 109.66 | 272.0 | `7B9A083713C5B7C9` |
| base 2 | 0 | 101.18 | 285.3 | `7B9A083713C5B7C9` |
| B-A-B #1 | - | 102.68 -> **109.66 (+6.8%)** | 264.7 -> 272.0 (+2.8%) | identical |
| base 1 | 0 | 99.08 | 260.2 | `7B9A083713C5B7C9` |
| variant | 1 | 103.49 | 261.6 | `7B9A083713C5B7C9` |
| base 2 | 0 | 101.39 | 257.7 | `7B9A083713C5B7C9` |
| B-A-B #2 | - | 100.24 -> **103.49 (+3.2%)** | 259.0 -> 261.6 (+1.0%) | identical |

The parity tool also times plain vs interleaved calls, but its single-run numbers swing by tens of percent on this
WDDM card (e.g. Q4_K at 8 columns measured +28% then -41% across two runs), so they are **not** used to gate any
format. The end-to-end B-A-B above is the authoritative measurement. Q2_K and Q3_K were added afterwards and pass
the same parity check; the A/B numbers above were taken with the original four formats.

One further repeat was invalidated by the 8 GB card refusing the 221 MiB verify arena after several back-to-back
engine launches (`verify: the device arena ... does not fit`), and later single runs by host-RAM pressure
(`cudaHostRegister of the whole arena FAILED (out of memory)`, then `cublasCreate failed`). Both are resource
exhaustion on this 8 GB / 32 GB box, not the IL path: they happen in both arms, and `MNTQ_MMVQ_IL=0` runs show the
same failures. The harness reduces the expert cache/prompt chunk to fit repeated runs; that changes absolute tok/s
but is identical in every arm.

Raw logs and harness: `C:\tmp4\mmvq_il_ab.ps1`, `C:\tmp4\_il_ab_final.log`, `C:\tmp4\_il_ab_confirm2.log`,
`C:\tmp4\_mntq_bench\mmvqil_*.out`.

## Fast Mode — opt-in Q2_K expert shadow — `MNTQ_SHADOW`

Ported from Xolotl's compress-then-correct fast mode. A one-time build writes a **Q2_K shadow** of the routed
experts; at runtime the engine reads those 2-bit blobs instead of the original Q4_K/Q6_K ones. Dense weights,
the MTP drafter and the head are untouched. No new kernel: ggml type 10 (Q2_K) is already dispatched by the
native expert, CPU pool, verify and prefill paths.

* Build once (`python tools/shadow_pack.py --gguf <model.gguf> --pack <pack dir> --out <sidecar dir>`). It
  dequantizes each Q4_K/Q6_K expert to f32 and requantizes to Q2_K with ggml's `ggml_quantize_chunk`, writing
  `experts.bin` plus a `native_experts.txt` manifest in the same `[gate|up|down]` per-expert layout.
* Run with `MNTQ_SHADOW=<sidecar dir>`. The env var is read at layout load time, BEFORE any source or cache is
  sized, so every consumer picks up the smaller blob geometry (more experts fit in VRAM). Without the variable
  the original path is bit-identical.
* **Lossy by design**: 2-bit experts change about one token in a hundred in Xolotl's tests; quality A/B reports
  greedy token agreement and first divergence below. The sidecar is ~9.9 GiB instead of ~18.2 GiB of expert
  bytes, so RAM/NVMe traffic per token roughly halves.

Status: built (9.84 GiB sidecar), plumbing verified, and A/B measured. A weight-level check on layer-0 gate
expert 0 gives cosine 0.952 and relative RMSE 0.319 against the original Q4_K values — comparable to Xolotl's
Q2_K shadow error, and the reason this mode is opt-in.

The first integration used `FileExpertSource` (mmap) and measured **-24.8% decode / -39.7% prefill**: it lost the
pinned RAM tier. Switching to `ArenaExpertSource` keeps the tiering and reverses the result:

### Measured A/B (RTX 3070, Qwopus 35B A3B, `tokens_lookup_code.txt`, 128 new tokens)

| Run | baseline decode | shadow decode | change | baseline prefill | shadow prefill | tokens identical |
|---|---:|---:|---:|---:|---:|---:|
| v3 (B-A, plus a separately re-run B) | 91.61 | **126.90** | **+38.5%** | 144.2 | 248.0 | 128/128 |
| v4 (adjacent A-B pair; the first B arm failed on host RAM) | 83.23 | **110.49** | **+32.7%** | 147.6 | 230.4 | 128/128 |

The greedy output was token-for-token identical on this prompt in both runs; the weight error above and Xolotl's
~1-token-in-100 observation mean other prompts may diverge — this mode stays opt-in. Baseline arms occasionally
fail with `cublasCreate failed` after back-to-back loads on this 32 GB box; the shadow arm loads ~1.9 GiB less
pinned data and was the only arm to complete in two of the four harness runs.

Harness: `C:\tmp4\shadow_ab.ps1`; logs `C:\tmp4\_shadow_ab_v1.log` .. `_v4.log`, `C:\tmp4\_mntq_bench\shadow_*.out`.

## B6 MMVQ rows — `MNTQ_B6_MMVQ_ROWS` (opt-in, default off)

Ported the B6 row layout from Xolotl: each column's Q8_1 fragment is loaded once per weight block and reused across
R output rows. Same block walk, same per-(column,row) addition order and same warp reduction, so bit-exact.
`mmvq_il_parity` confirms 0 bits different for modes 1/2/4/8, all widths 2..8, Q2_K..Q6_K and IQ4_XS.

Default **off**. A/B on this model (RTX 3070, Qwopus 35B A3B, 128 new tokens, IL on in both arms):

| Rep | Decode off → on | Prefill off → on | Output |
|---|---:|---:|---|
| 1 | 83.48 → 84.45 (+1.2%) | 82.6 → 80.4 (−2.7%) | identical |
| 2 | 83.69 → 82.91 (−0.9%) | 91.1 → 87.1 (−4.4%) | identical |

Within noise / slightly worse: Xolotl's +8% was on a dense 27B with 8-token DFlash2 windows, while this engine's
verify windows are 2–4 tokens and expert traffic dominates. Kept as an opt-in knob for other models.
Harness: `C:\tmp4\b6_ab.ps1`; log `C:\tmp4\_b6_ab.log`.

## Route tail skip - `--tail-skip R`, `STRATA_TAIL_SKIP` (opt-in, default off)

Ported from PolyStrata's route tail skip through RustingStrata (`--tail-skip`, `src/cpu_worker.rs`). An expert that is
**outside VRAM** and whose best routed rank in the verify window is `R` or lower is neither read nor computed; its
weight is dropped (the other weights are not rescaled). Resident (VRAM/PCIe) experts always run. `router_top10` emits
the picks in descending router weight, so an entry's rank is its position in its token, and the decision is per
expert: if any token of the window ranks it above `R`, the expert runs for every row.

* `expert_pool_dispatch_multi` computes the per-expert best rank and leaves a dropped pick's `out` row zero, which
  `moe_combine` adds as `weight * 0` (the one failure mode - a stale row from the reused pinned buffer - is why the
  row is written, not skipped). The single-token dispatch does the same by router position.
* A dropped pick is also removed from the adaptive tier's `usage` counters. Without that, the tier promotes the
  dropped expert into VRAM, where GPU picks always run, and the skip stops paying: measured +9.7% with a static
  placement but only +5-6% before the fix.
* `R = 0` is off. `R = 8` drops nothing (checked: output identical to `R = 0`), so the threshold is the router width.
* Interacts with the verify window: an expert needed by one token at rank < R runs for all tokens of the window,
  which is also how RustingStrata defines it. Not applied to the prefill path, which streams experts to the GPU.

### Measured A/B (128-expert REAP50 Q4_K_XL, RTX 3070, `build-q4lite`, profile + adaptive tier at defaults)

200-token README prompt, 32 new tokens, greedy, three runs per arm. Decode tok/s (mean):

| Arm | Dropped CPU picks | Decode | Change | Output |
|---|---:|---:|---:|---|
| `--tail-skip 0` | - | 49.79 | - | baseline |
| `--tail-skip 7` | 14.8% | 51.59 | +3.6% | identical 32/32 |
| `--tail-skip 6` | 25.0% | 53.64 | +7.7% | identical 32/32 |
| `--tail-skip 5` | 44.0% | 56.16 | +12.8% | identical 32/32 |
| `--tail-skip 4` | 57.4% | 57.64 | +15.8% | identical 32/32 |

Static placement (`--adapt-every 0`), same prompt, two runs per arm: `0` 46.32, `6` 50.81 (+9.7%), `4` 57.02 (+23.1%).

Quality is **prompt-dependent**: a second 180-token technical prompt with 64 new tokens diverged at token 3-4 even at
`--tail-skip 6` (near-ties; the rest of the reply follows). The skip is therefore opt-in and off by default.
`--tail-skip 7` is the conservative setting (drops at most the last of 8 picks); `6` drops the last two.


## Prompt-batch attention (cuBLAS) + split GDN norm - PolyStrata BACKENDS tuning

Two prefill changes ported from PolyStrata's `strata-poly` tuning table (`docs/BACKENDS.md`, "What was
tuned"), adapted to engines that already had their own shapes. Both are on by default on the qwen35moe
prefill path, each with its old kernel behind an env switch.

### cuBLAS prompt-batch attention - `qsa_prefill_attn_identity` (`MNTQ_QSA_PREFILL_TC=0` off, `MNTQ_QSA_PREFILL_PV=0` fused-PV fallback)

The qwen35 batched full-attention half handed `qsa_decode_attn_batch` 8 queries at a time (FP32 scores, a
warp reduction per head/cell, split-K partials through global scratch - PolyStrata's pre-fix shape). The new
path (`src/kernels/cuda/qsa_prompt_attn.cu`) runs the whole chunk's queries together: Q is repacked once to
`[kv_head][token][gqa][hd]` FP16, KV rows are gathered from the paged FP16 pool in blocks of 1024 (padded to
a multiple of 16), scores are one FP16-in/FP32-out cuBLAS GEMM per KV head per 256-token query tile
(`CUBLAS_OP_T` on the K operand, its row-major storage read as the transposed column-major matrix), and the
softmax/PV per (tile, block) is a probs kernel (online rescaling of the running max/sum between blocks,
FP16 probabilities) plus a second GEMM for P.V and a rescale-add. One warmup FP16 GEMM at handle creation
pays the ~75 ms first-product cost once. FP16 pools and GQA 4/8 only; anything else refuses and the caller
keeps the tiled decode kernel. All scratch is `cudaMallocAsync` on the caller's stream, freed in stream
order at return.

Unit check (synthetic paged pool, T=37 at pos0=100, vs a CPU reference): max error 5.3e-05 (PV-GEMM),
1.4e-05 (fused-PV fallback). Engine A/B (Qwopus3.6 Q4_K_M, RTX 3070, greedy; deterministic arms
`--adapt-every 0 --pcie-frac 0 --expert-cache 1200`, `STRATA_IQ_MT_MIN=1`):

| Prompt | old tiled | fused PV | PV-GEMM | tokens (PV vs old) |
|---|---|---|---|---|
| 4096 | 688 tok/s | 708 | **743** | 48/48 |
| 16000 (9559 read) | 610 | 641 | **745** | first token same; free-running arms diverge later (the adaptive cache's own nondeterminism, present old-vs-old too) |

### Split GDN output norm - `gdn_step_norm_split_multi` (`MNTQ_GDN_SPLIT=0` fused)

`gdn_step_norm_multi` fused the output RMS norm into the recurrence (two extra `__syncthreads` and warp
reductions per token, on the rg=0 group only). The split form (`src/kernels/cuda/verify_kernels.cu`) spreads
a head's value columns over 4 blocks of 32 (the D-2 shape `prefill/kernels.cu` already uses for qwen4exp),
writes the pre-norm output, and norms in its own launch. Same arithmetic in the same order - bit-identical.
A/B (same deterministic config, ~9.5K prompt, PV-GEMM on in both): fused 755-759 tok/s, split **781-790**,
tokens 32/32 identical. The qwen4exp prefill already ran the split shape; this brings the parametric
(qwen35) kernels to it.

### Not ported: GLM indexer scores as one cuBLAS product

PolyStrata's GLM indexer gain (546 -> 813 tok/s) was against a scalar kernel at under 2 TFLOPS. Mantiq's
`gb::dsa_score` already has the tensor-core tiled kernel as its CUDA default (`dsa_score_tc_kernel`, wmma;
its comment records dsa_index 826 -> 495 ms on a 27K prompt) and `dsa_select` already runs on the GPU. A
cuBLAS scores-plus-epilogue form might still beat the 4-token wmma tiles, but there is no GLM model on the
bench machine to measure it against, so `glm_batch.cu` is unchanged.

## Verify window: whole vs split halves, chosen by timing - `strata::spec::WindowSplitPolicy`

PolyStrata's strata-poly rule (`docs/BACKENDS.md`, "What was tuned"): a verify window can run its tokens as one call
("whole": the card and the CPU pool take turns at each layer; the layer's weights are read once) or in two token
halves ("halves": the card works on one half's layer while the CPU computes the other's experts; the layer is read
twice).  Which is faster depends on the card, the CPU and how much of a token is left to the CPU - so the engine
times both for every window width, three windows each, takes the faster and gives the other every 32nd window.

Mantiq already had both shapes: the default window, and plan v0.3 P6's `--spec-split` (groups A = [0, T/2 up), B =
the rest; the stream ordered `pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B) | ...`), but the split
was opt-in only and its comment called it "~7% slower" (the overlap study).  Measured again on the 8 GB / 32 GB
RTX 3070 box, Qwopus3.6 35B-A3B MTP Q4_K_M, 399-token prompt, `--spec 4 --mtp`, temperature 0.7, seed 1, 256
tokens (window width T=2, one draft; all arms 256/256 tokens identical):

| arm | decode tok/s | T=2 window ms |
| --- | ---: | ---: |
| whole (`--no-spec-split`) | 70.9 / 72.1 | 23.6-24.4 |
| halves (`--spec-split`) | 81.1 / 81.8 | 19.1-20.1 |
| default (adaptive) | 81.2 / 80.5 | 19.6-20.0 |

On this CPU-bound card halves is ~13-15% faster; where every expert fits VRAM it can be slower (the dense weights
are read twice), which is the case the old comment measured.  So the decode loops (CLI, `--serve` and native serve)
now choose by timing through `strata::spec::WindowSplitPolicy` (`include/strata/spec/window_split.hpp`): per window
width, the first 3 non-capture windows run whole, the next 3 halves (the first window of each mode captures its
graph, and `Verifier::has_graph` makes the loops skip that window's sample), the faster mean is kept, and every
32nd window runs the other mode again (its mean moves half way to that sample; the mode in use follows a 0.75 EMA)
so a workload that flips from CPU-bound to GPU-bound can flip the choice back.  `Verifier` now keeps one captured
graph per (mode, T) (`exec_[2][MAXT+1]`, `groups_[2][MAXT+1]`, `last_split_` for commit/slots), so switching modes
between windows costs nothing.  `--spec-split` / `--no-spec-split` still force one mode; prompt-window reads reset
to whole unless `--spec-split`.  `STRATA_WINDOW_SPLIT_DEBUG=1` prints a line whenever a width's choice changes;
the CLI prints a `window split` summary line.  Smoke-tested through `--serve`: auto picked halves there too (26.2
-> 21.2 ms/window), and the whole/auto/halves arms matched 128/128 tokens; one extra whole run differed at token 6
because its expert cache was sized 1529 slots against 1540 from varying free VRAM (the known GPU-vs-CPU rounding
nondeterminism, not the split).

### Decode & Windows items checked and already present (no change)

- Windows EcoQoS / power throttling opt-out: `SetProcessInformation(ProcessPowerThrottling, EXECUTION_SPEED off)`
  at startup (`generate.cpp`, #114).
- CPU pool workers sleep on the batch epoch instead of spinning (`src/kernels/cpu/pool.cpp`, issue #4).
- Worker count: pool workers pinned to performance cores, `--pool-workers` override (measured better than an
  all-cores or 70%-of-CPUs default on the hybrid i7-12700K).
- Guess cost: `row_top_prob` finds the draft token and its probability on the device (`verify_kernels.cu`), so only
  the 8-byte result comes back; `DraftPolicy` already has per-width cost EMAs, outlier caps, probes and stale
  re-measurement (kStale 256 rounds).
- Fewer launches per token: resident experts are one grouped launch per layer (`s2_expert_grouped`, 40 graph nodes
  for 40 layers), and the verify window is captured per width T (a 1-token window graph has 2,562 nodes on Qwopus).

## PLE table in RAM - `--ple-io ram` (opt-in, default `direct`)

RustingStrata keeps Qwen4's 14.3 GiB n-gram table in RAM ("the second shard holds the n-gram table, which stays
in RAM", docs/MODELS.md). Mantiq's PLE gather reads sixteen random rows a token from an 11-27 GiB mapping, and on
Windows each row is a page fault: **2.1-2.6 ms a token**, which was 78% of a 4K prefill. `--ple-io ram` keeps the
mapping and, after the expert arena has loaded, faults every page once (`PleTable::warm`); the mapping's pages are
the file cache, so the resident cost is the table once, not a copy. The prefetch pass is issued in 64 MiB ranges,
then a touch per 4 KiB page waits for them.

* The warm runs in `generate.cpp` right after `session is up`, not in `PleTable::open`: warming at open was measured
  useless because the 10 GiB expert arena that loads next evicted every page.
* `warm` checks free RAM first and keeps the mapping when the table would not fit beside the arena (table + 2 GiB);
  `PleIo::Ram` then degrades to `Mmap`, which keeps its per-token prefetch. So the flag is safe on a 16 GB box.
* The cost is ~5.5 s of load time for 10.7 GiB on this NVMe.

### Measured A/B (128-expert REAP50 Q4_K_XL, RTX 3070, `build-q4lite`, profile + adaptive tier)

Greedy, one run an arm; the `output :` line was **identical** in every pair.

| Prompt | Prefill `mmap` | Prefill `ram` | PLE time `mmap` | PLE time `ram` | Decode `mmap` | Decode `ram` |
|---|---:|---:|---:|---:|---:|---:|
| 200 tokens | 166.8 tok/s | **194.6** | 575 ms | **14 ms** | 53.0 | 56.0 |
| 3999 tokens | 325.6 tok/s | **1361.8** | 9344 ms | **10.5** | 50.6 | 51.6 |
| 7999 tokens | 352.1 tok/s | **1674.8** | 17444 ms | **10.9** | 41.2 | 43.2 |

Warm: 10.7 GiB in 5.5-5.6 s with the prefetch pass (9.4-10.2 s when the pages were faulted one at a time).

## Prefill dispatch - RustingStrata's method everywhere

Every prompt reader now dispatches the way RustingStrata's `GpuModel::prefill_with` does: below a short threshold
the decode-shaped read (verify windows / token steps), at or above it the chunked batched prefill - and the chunked
read primes the MTP drafter from each chunk's residuals (`draft_kv`, the E-9 hook), as both engines' windows and
the command line already did.

* **Native `--serve`, qwen4exp**: the chunked `Prefill` is the default read (was opt-in `MNTQ_SERVE_PREFILL=1`, see
  the next section); `MNTQ_SERVE_PREFILL=0` restores the verify windows for every segment (the A/B arm). The
  branch runs a segment of 256 read tokens or more (the module's chunk floor; `q4_fits` still keeps a shorter
  segment off a module carved for a longer chunk), whole-prompt in one run. Its `on_chunk` now also primes the
  MTP drafter (`draft_kv` with the `mtp.prefill` fallback, the command line's pattern) - before, this branch fed
  the drafter nothing, unlike the windows it replaced. The module allocates its **own buffers** in serve, never
  the cache tail: over borrowed slots the second and later reads of a process degenerate (`N N N` from token 2 on
  a fresh-after-reset read, and on deltas after a dozen decode tokens) with finite, sane-scale state - every
  carved buffer zeroed, residency audited clean, the read's residual bit-identical to the own-buffers run, yet
  the reply loops. Own buffers (the command line's fallback when nothing lends) are clean in every arm measured
  (fresh, delta, fresh-after-reset); the borrowed-region interaction is not yet found. `Prefill::run` also zeroes
  the grouped MoE activation rows once per run: their padding rows are never written by the gather, and over
  borrowed slots they held expert blobs (NaN as floats/q8 scales, `0 * NaN` in the combine) - the first-read
  version of the same hazard.
* **Native `--serve`, qwen35moe**: chunked `Qwen35MoePrefill` as before, for every read length (a <32-token
  windows routing was tried and reverted: the windows read for this architecture crashes on small deltas in this
  build, pre-existing and unrelated to the dispatch change).
* **Artifact `--serve`**: `--short-read` defaults to 32 (was 64), RustingStrata's `--short`; segments at or above
  it take the batched path, below it the windows.
* **DS4 (`mntq-ds4`)**: a prompt the chunked layout covers takes the chunked pass, always - no per-prompt timing
  choice, so the same prompt rounds the same way in every run (RustingStrata's DeepSeek prefill chunks every
  prompt). The learned timing pick is still there behind `DS4_PROMPT_PICK=auto` (and `=length[:N]`, `=windows`);
  the load no longer times the paths unless `=auto` asks for it.
* Unchanged, deliberately: the CLI's `--prefill-until` tail and `--prefill 0` read (the dump-logits rows come from
  the verifier's head; with no batched path RustingStrata also falls back to its decode step), the concurrent-rows
  serve (`QwenRows` per-row verifiers are the correctness baseline its batched step will replace), and the Metal
  lane (ggml has no RustingStrata counterpart; its Qwen4 ubatch stays 1 until the RAM-pool limit behind it is
  lifted). The chunked engines themselves (`Prefill`, `Qwen35MoePrefill`, GLM, DS4 flow, MM3) already were
  RustingStrata's method - chunked, layer-major, experts grouped and read once per chunk, misses staged beside
  compute - and keep their measured staging.
* **Decode thread defaults are the measured-fastest sizing** (i7-12700K, 8P+4E/20 logical, Qwen4 IQ1_S,
  2000-token prompt, 128 greedy decode, 2026-12-08): expert pool on the performance cores only (7 workers +
  host, the engine default) **70.8 tok/s**; all physical cores (11) 54.1; `--pool-workers 12/20` 54.4/43.6;
  `--pool-workers 4` 67.3. The barrier-synchronised pool waits on its slowest worker, so efficiency cores and
  SMT siblings only subtract. The CPU lane (`mntq-cpu`, ggml) shows the same shape: 8 threads (P-cores)
  17.3 tok/s, 12 threads 14.8, 20 threads 9.5 - its default already sizes to the performance cores. The
  prefill/arena stager counts do not move decode (70.5 vs 69.8 tok/s for phys-2 vs the old cap of 4, within
  noise); they are sized from the physical cores for cold-cache streaming headroom. `STRATA_POOL_ALL_CORES=1`
  and `--pool-workers N` remain as overrides.
* **Qwen4exp original GGUFs run as published** (no trunk copy): the published file is llama.cpp's layout (41
  blocks incl. the MTP block, four fused dense tensors). `iq_pack` expands the fused tensors into split index
  rows over the original shards, `NativeDense` registers the attn_qkv/gate split views for its MMVQ override,
  the CPU lane registers all four splits as row slices and trims `block_count` by `nextn_predict_layers`, and
  the add-model flow no longer writes `-trunk40`/`-trunk40-ple` files (existing configs pointing at them keep
  working - both layouts load). Verified token-identical against the trunk view on IQ1_S (CUDA CLI and
  `mntq-cpu`, same prompt/flags).

## Chunked prompt reads in `--serve` (native qwen4) - `MNTQ_SERVE_PREFILL`

The serve path for a native pack reads a prompt through **teacher-forced verify windows** (`read_turn`), not the
chunked `Prefill` the command line uses: a 4K prompt measured **38.5 s** (98 tok/s). The chunked path on the same
file measures **1362 tok/s**. The branch in `read_turn` runs the generic `Prefill` for a prompt segment of 256
read tokens or more, borrowing the expert cache's tail exactly as qwen35moe's module does and refilling it after;
the verify windows stay for short segments (their first-call setup is ~1.4 s) and as the fallback when the module
cannot be set up. It is the **default** (`MNTQ_SERVE_PREFILL=0` restores the windows), for every read - a fresh
conversation and a delta alike (below).

* The chunked branch runs for **every read** - a fresh conversation and a delta (a `checkpoint restore` at `p > 0`
  plus new tokens) - as one run for that read (`q4_whole_prompt`). The module is rebuilt for each read (`q4pf`
  reset when `!read_fresh`), so it never sits over slots a refill gave back to the experts. History, each case a
  test that still applies:
  - a chunked read at `p > 0` after a restore decoded to `N N N N ...` with the old segmented read (the first fix
    pinned the branch to `p == 0`). One run plus a rebuilt module fixed it: a 4029-token delta after a restore at
    `pp=6669` read in 2.9 s (1382 tok/s) and answered correctly;
  - a *second* fresh conversation after a `RESET` decoded to CJK/N garbage with the old segmented read, flakily.
    One run per read and `q4pf.reset()` on every `ctx_reset` removed that. Verified with two different fresh
    6670-token prompts on one process: 970 and 1312 tok/s, both correct;
  - a segment **shorter than the module's chunk** (the old request was cut at `<|im_start|>` turns and 2048-token
    seams, so a turn could leave 513..1023 tokens before the next seam) decoded to `N N N` when it was the *first*
    chunk of a run. A shorter chunk reads the MoE's padding rows past its picks; after the refill that gives the
    borrowed slots back those rows hold expert blobs, and those bytes are NaN as floats. `0 * NaN` poisons every
    row the mask was meant to drop. Found with the real OpenCode request (6670 tokens: a 3239-token tools turn,
    then the system turn): the 857-token segment after the turn was the first short chunk, and `STRATA_DBG_NAN=1`
    showed `GU 0`, `H 0`, `Dm 114688`, `bo 114688` non-finite for that chunk, then 8192/8192 in the prompt-end
    residual. The same request with `--prefill 512` (every chunked run starts with a full 512) answers and reports
    no non-finite values at all.
    The fix is `q4_whole_prompt`: the chunked path reads the **whole prompt in one run** (the cut points exist for
    the checkpoint chain, which the chunked path then skips), so the module is borrowed once and refilled once,
    and never reused after the refill overwrote its buffers. `q4_fits` in `read_turn` stays as a second guard for
    any short segment that reaches the path. Measured on the 6670-token OpenCode prompt, one run each: 8.7 s (all
    chunks, the broken run), 32.5 s with the windows fallback, 8.6 s at a 1024 chunk (775 tok/s), 7.2 s at 1536
    (926), 6.5 s at 1792 (1025), 6.7 s at 1920 (989). A 2048 chunk needs the deep ring to fit the borrow
    (`STRATA_PREFILL_RING=96`, the model config writes it): 5.6 s end to end (1199 tok/s, 1570 in the chunk read)
    with the decode tier intact (786 slots, 57 tok/s). 2048 is also `STREAM_ALL_MIN`, so that chunk runs every
    layer's experts through the deep ring instead of the 8-slot staging one. When a start has less VRAM than the
    run that measured this, the read retries in 256-token steps (a 720-slot cache gives 1792: 5.1-6.9 s,
    970-1312 tok/s in two runs) before it gives up on the chunk path - the windows cost 149 tok/s.
* The chunk is `min(--prefill, 1024)` under `--prefill auto`: 2048-token chunks borrowed more of the cache and
  measured slower with the decode tier squeezed.
* `--prompt-cache-ram 2048` is written by the add-model flow: the 8 GiB default leaves the PLE table's warm with
  ~12.2 GiB free against 10.7 GiB + headroom, and the guard then keeps the mapping (PLE back to 2.4 ms/token).
* The first generated token matches the command line's batched read at 8K (2933).

Measured on the REAP50 Q4_K_XL, `build-q4lite`, `--serve` GEN line, `--ple-io ram`, one run an arm:

| Prompt | Verify windows (old) | Chunked serve (new) | Gain |
|---|---:|---:|---:|
| 200 tokens | 1.39 s | 1.39 s (windows, by design) | - |
| 4K | 38.5 s | **5.75 s** | 6.7x |
| 8K | (not measured) | **10.16 s** | - |


## Layer-major super-chunk prefill - audited, not ported

Xolotl's layer-major prompt path (`prefill.cpp:5967-7141`) walks a super-chunk of S tokens layer by layer and runs
each routed expert once for all S rows, with attention in sub-chunks. Mantiq's `qwen35moe_prefill.cu` already has
that shape: the chunk IS the super-chunk (`run()` at `:1192`, layer loop at `:1232`), all `T*K` routing entries are
grouped and each distinct expert runs once via `native_expert_grouped` (`:779`, `:1054`), while GDN recurrence is
sub-chunked at 256 (`:499`) and attention at 8 queries (`:634`). So there is no loop structure to port.

The only remaining lever is a larger chunk S. On this 8 GB / 32 GB box, `--prefill 4096` needs ~1.9 GiB of
arena plus cublas workspace and repeatedly failed with `qwen35moe prefill: bad allocation` / `cublasCreate
failed`, even with the expert cache cut to 300 slots and 8 GiB of pinned RAM. `--prefill 256` (263 MiB arena)
is stable and measured 143.63 tok/s on the 5311-token prompt. Larger S works in some full-server launches
(logged `4096-token chunks, 1873.0 MiB of buffers`) but is not reliable standalone, so no code change was made:
the structural optimization is already present and the memory budget here does not support a bigger super-chunk.

**But a small memory reduction makes it work.** Keeping `--prefill 256` as a tiny safe default, reducing the prefill
arena headroom, and lowering the expert-cache floor unlocks a 4096-token chunk. Two added knobs (defaults preserve
current behaviour):

- `MNTQ_QM_PREFILL_HEADROOM_MIB` (`qwen35moe_prefill.cu`, default 256) — VRAM held back from the chunk arena.
- `MNTQ_QM_PREFILL_MIN_SLOTS` (`generate.cpp`, default 256) — expert-cache slots required after reserving the arena.

**Measured A/B (RTX 3070, Qwopus 35B A3B, `tokens_5312.txt`, cache 300, `MNTQ_MMVQ_IL=1`, clean standalone, nothing
else running):**

| `--prefill` | Prefill time | tok/s | Chunks | Output (8 tokens) |
|---|---:|---:|---:|---|
| 256 | 32.81 s | 161.87 | 21 | `213 214 215 216 217 218 219 220` |
| 4096 | 25.32 s | **209.76** | 2 | `213 214 215 216 217 218 219 220` (identical) |

Recommended: `--prefill 4096 MNTQ_QM_PREFILL_HEADROOM_MIB=96 MNTQ_QM_PREFILL_MIN_SLOTS=128`. Note a 4096-token chunk
needs ~1.9 GiB of arena; on an 8 GB card with a busy desktop or a second model running, it can still fail to
allocate. `--prefill 256` is the robust fallback. Bigger prefill is no longer blocked by LMCache/CacheBlend ideas;
it was blocked by 252 MiB of headroom and a 256-slot floor, not by math.

## Tier-1 sm_86 port from upstream Strata (2026-12-21, RTX 3070 A/Bs)

Ports of upstream's sm_86 work (the `rtx30` PR series of 2026-12-15 and the `nv_defaults` sm_86 bitwise
table), adapted to Mantiq's stripped engines. Bench harness: `C:\tmp4\tier1_bench.py` (deterministic arms:
`--adapt-every 0 --expert-cache 4500`, pack-orig UD-IQ1_S, output-token hash compared per arm; logs
`C:\tmp4\tier1_*.log`). Headline stacked result (all switches on vs all off, 8K prompt, 256 greedy):
**output 256/256 identical, prefill +6.1% (1622 -> 1717 tok/s), decode +1.7% avg (64.1 -> 65.2 tok/s)**.
Upstream's larger stacked figure (+10% on a 3060) includes members whose gains Mantiq already had
(nowait polling, below) or measured neutral here (B6 rows) - the delta above is what is actually new.

### Prefill ring relaxation: one 4608 chunk instead of two 2048s - `STRATA_RTX30_Q4=1` (opt-in)

Upstream `39920c2` (PR8). The 8192-cliff rule it guards against does not exist in Mantiq (the header rule is
dead code, no caller), and there is no `lm_run` layer-major walk to borrow-tail - so the portable core is the
ring trick only: with `STRATA_RTX30_Q4=1` on sm_86 and no user-named `STRATA_PREFILL_RING`, a `--prefill 4096`
request retries at ring=256 with a single 4608-token chunk under the same `fits` margins as the 2048 path
(`generate.cpp` clamp block; the same retry exists in `plan_lend`'s auto branch for serve). `ring_slots()`
re-reads the env per call, so the relaxed ring is what sizes the real arena. Also ported:
`Prefill::chunk_max()` and `include/strata/core/rtx30_q4.hpp` (upstream, MIT, verbatim).

| Prompt | Gate off (2048 cap) | Gate on (4608, ring 256) | Change |
|---|---:|---:|---:|
| 3999 tok | 1535.6 tok/s, 2 chunks, 1466 cache slots | **1759.9 tok/s, 1 chunk, 531 slots** | **+14.6%** |
| 7999 tok | 1622.4 tok/s, 4 chunks | **1814.4 tok/s**, 2 chunks | **+11.8%** |

Decode unchanged (63.3 -> 63.1 tok/s). At a fixed expert cache the output is 128/128 identical (the chunk
size does not change the arithmetic); under auto-cache sizing the output differs in 2/128 tokens because the
bigger arena reserve leaves 531 vs 1466 slots - the documented residency-rounding effect, not a chunk effect.
Stays opt-in like upstream; serve model configs that want it write `STRATA_RTX30_Q4=1` and `--prefill 4096`.
The `plan_lend` serve-site retry is compiled but was not A/B'd through `--serve` (the clamp path above was).

### sm_86 bitwise switches

| Switch | Port | Default here | Measured on the 3070 |
|---|---|---|---|
| `STRATA_ATTN_DAILY` | pre75 chunk + merge_v2 (`qsa_decode_attn.cu`, upstream PR #540 arithmetic; no PDL/fp8 modes) | **on for sm_86** (`=0` / `STRATA_SM86_PERF=0` off) | output 256/256 identical; decode neutral (+0.3%); prefill +5% |
| `STRATA_QSA_ROWS` | register-resident block scores, NQ<=4 (`qsa_select.cu`; upstream SMEM 5..8 variant not ported) | **on for sm_86** (same opt-outs) | output 256/256 identical; decode neutral at 8K (upstream measured the win at 131K context) |
| `STRATA_CPU_IQ_ALL_EXACT1` | existing runtime-bit-checked exact one-token rows wired into the blob path (`native_expert.cpp`); upstream's `Fmt32` rewrite not ported | **on** (`=0` off); per-type picker still gates | inert for IQ1_S here (no AVX-512, type 19 uncovered); IQ3_XXS/S types are bit-checked against ggml at startup before use |
| `STRATA_GR_UP75` | hoisted-load up kernel (`fused_gr.cu`, 3+ tokens) | LR=256 build: explicit `=2` only (upstream's rule); LR=320: sm_86 default in code | output 256/256 identical (seeded non-greedy); decode neutral |
| `STRATA_ADAPT_LAG` | pending swaps commit only once `lag` windows old, then wait (`generate.cpp` all three loops) | 1 = unchanged nowait poll; `=2` opt-in | tier on: decode equal-or-steadier (73.1-77.3 -> 77.4-77.9), output identical in all reps; no default flip (Mantiq's unconditional nowait already had lag's stall avoidance) |
| `STRATA_ADAPT_NOWAIT` | already unconditional in Mantiq (`apply_pending(false)` polling) | n/a (nothing to port; upstream's is sm_60-only anyway) | - |
| `MNTQ_B6_MMVQ_ROWS` | already present | off (unchanged) | measured neutral on this card earlier (see B6 section) - not flipped |

### Not ported (evidence)

- **PR7 prefill experiments** (`8ed9a598e`: P2 prompt-attn, Ozaki selector, GDN-TC tiles/NP, `PF_R16`,
  `PF_SG_DOT`, `PF_FUSE_INJECT`, fused combine+HC write): the commit only re-gates existing upstream
  experiments behind `rtx30_q4_pf_exp()` (itself *reduced-precision, non-bitwise* per its header). None of
  those kernels exists in Mantiq (`git grep` for `pf_fuse_combine_write|launch_i8_v4|gdn_rec_tc|pf_r16|
  PF_FUSE_INJECT` over `src/ include/` is empty); porting PR7 means porting the experiments.
- **`STRATA_SIDE_MIXER=2`**: upstream runs the GDN gates / QSA query chain on side streams of the verify
  graph (`verify.cpp` `g_side_mixer()`, `verify.hpp:984`). Mantiq's verify records one stream inline; this is
  a graph restructure, not a kernel port.
- **`STRATA_GU_SWIGLU`**: upstream's fused kernel only replaces its 16-lane `native_gu_multi_kernel` path
  (n_embd 2560 split formats / sub64 IQ). Mantiq has no multi-kernel family to fuse into - its grouped path
  is the 256-thread `native_gu_kernel` - so this needs that family first.

## Tier-2 sm_86 ports (2026-12-21, RTX 3070 A/Bs)

Three further upstream sm_86 items, each ported behind its upstream gate and measured before any default
decision. Harnesses: `C:\tmp4\tier1_bench.py` (modes `il86`, `ev`), `C:\tmp4\tier2_df2_bench.py`; logs
`C:\tmp4\tier1_*.log` / `tier2_*.log`.

### 1. IL rows tables for sm_86 - `STRATA_RTX30_Q4=1` (opt-in, upstream gate kept)

Upstream `kIlRows_86_rtx30` / `kIlRows58_86` (PR9, measured on a 3090 Ti) ported into `native_mmvq.cu`:
per-(type, n_out class, columns) rows-a-warp replacing the `ncols<=4 && n_out>=1024 ? 2 : 1` heuristic,
0 cells decline the interleaved kernel, 4 rows instantiate at <=4 columns (2 at 5..8, upstream's rule).
The pf-variant tables (Q6_K hoisted-load kernels) are not ported - Mantiq's IL kernel has no pf bodies.
A/B (seeded non-greedy MTP, 4K prompt, 4 reps/arm): **output 256/256 identical in all arms**; decode median
63.3 -> 64.1 tok/s (**+1.3%**, one outlier rep), prefill neutral. The table was measured on an 84-SM 3090 Ti;
on this 46-SM 3070 the edge is within noise, so it stays behind upstream's `STRATA_RTX30_Q4=1` gate
(`STRATA_RTX30_Q4_MMVQ_IL58=0` opts out) rather than joining the sm_86 defaults.

### 2. EV spec-width selector (PR10) - `STRATA_RTX30_EV=1` + `STRATA_RTX30_Q4=1` (opt-in)

Upstream `rtx30_q4_draft.hpp` ported (`include/strata/core/`; Tree16 sizing dropped - no tree verification
here) and wired into all three decode loops: it sizes MTP/DF2 windows by calibrated expected tokens per ms
(per-depth calibration, context-bucketed round costs, hysteresis) in place of the static confidence cuts.
`DraftPolicy`'s MTP-vs-lookup choice is untouched and still applies after it. Lossless by construction
(widths only); verify rounds are observed back into it (lookup rounds excluded).

| Path | Off | EV on | Output |
|---|---:|---:|---|
| MTP, 4K prompt, adapt off | 63.9 / 64.3 tok/s, 420 offered / 115 accepted | **83.6 / 83.9**, 114 offered / 112 accepted | 256/256 identical |
| MTP, 8K prompt, adapt off | 57.2 | **77.4** | identical |
| MTP, 8K prompt, adapt on (shipping) | 65.3 | **87.0** | diverges at token 56 (residency-timing rounding, the known class; adapt-off twin identical) |
| DF2 pack, 2K prompt, `--draft-conf 0.7` | 97.6 / 97.7, 80 offered / 78 accepted | 89.7 / 88.3, 138 offered / 87 accepted | identical |
| DF2 pack, 512 tok | 85.4, 258 offered | 83.3, 568 offered | identical |

MTP decode **+30..35%**: the selector stops verifying rows that will not be accepted (this prompt's deep MTP
drafts almost never hold, and each row costs spilled expert traffic). DF2 at the tuned `--draft-conf 0.7` is
already near-optimal on this prompt and the selector's 3090 Ti cost priors *widen* past it (**-2..-9%**, still
slower at 512 tokens - not converged). Recommendation: enable for MTP configs; leave DF2 on `--draft-conf`.
Stays opt-in: the priors are another card's, and the gain is workload-shaped (low deep-acceptance drafters).

### 3. INT8-TC / FP16-accum dense prefill (PR5) - `STRATA_RTX30_Q4=1` + `STRATA_RTX30_Q4_PF_EXP=1` (opt-in, lossy)

Upstream `gemm_ampere_i8.cuh` ported into `src/prefill/` with `Gemm` hooks in `bf16()`/`f16()`/`native()`
(Q8_0 direct or dequant-then-quantize; block32 mode skipped - its kernel family is absent here), plus
`Gemm::invalidate_x_cache()` epoch bumps at every activation rewrite in `prefill.cpp` (PLE sub-batches, HC
norm/silu/mix, GDN recurrence, MoE experts, draft-KV builder) so the shared quantized-X cache can never serve
stale bytes. Qwen4exp prefill only (the QM path has its own GEMMs). This path is reduced-precision by design
(upstream's `PF_EXP` gate; excluded under `STRATA_RTX30_Q4_EXACT=1`), so the gate is output divergence at a
fixed cache, greedy:

| Arm | Prefill | Output vs stock |
|---|---:|---|
| stock, 2048 chunks | 1626 tok/s | - |
| INT8, 2048 chunks | 1622 (neutral) | 20/128 tokens differ, first at 27 |
| F16Acc, 2048 chunks | 1643 (+1%) | 2/128 differ (tokens 35, 78 - the known near-ties) |
| stock, 4608 single chunk | 1839 tok/s | identical to 2048 stock |
| INT8, 4608 chunk | 1869 (+1.7% over its chunk-mate) | 2/128 differ (35, 78) |
| F16Acc, 4608 chunk | 1875 (+1.9%) | 1/128 differs (78) |

Dense projections are a small slice of this prefill (expert streaming dominates), so even the best shape buys
**<=2% prefill** - and INT8 at small chunks pays 20/128 divergent tokens for nothing. Verdict: ported and
available behind upstream's exact opt-in (`STRATA_RTX30_Q4_PF_EXP=1`, or `..._PF_DENSE_MODE=f16acc|i8|hybrid`),
**not recommended as a default** on this machine; F16Acc is the least-lossy of the three if a dense-heavy
workload appears. Quality beyond token-divergence (KL/perplexity) was not measured - the divergence counts
above are the gate used here.

## strata-relic v0.3.0 ports (2027-01-02, RTX 3070 / sm_86, `-DMNTQ_GEOM_Q4_LITE=1`)

Audit of [KyokoTanaami/strata-relic](https://github.com/KyokoTanaami/strata-relic) `v0.3.0`
(`a385be3`, patch vs Strata v0.2.47 `03bfd7f`, MIT - see `ATTRIBUTION.md` there and the Strata
contributors line in this repo's `LICENSE`). Each item below was ported adapted to Mantiq's stripped
engines (upstream's files are 3-10x larger; hunks were re-expressed, not applied) and measured on this
machine. Kind-multi hoisting, `--mass-skip`, `--tree-verify` and Fast Mode are untouched paths.

### DXGI WDDM budget guard - `include/strata/core/local_video_budget.hpp`, `generate.cpp` autosizer

Per-adapter `IDXGIAdapter3::QueryVideoMemoryInfo(LOCAL)` matched by LUID (`cudaDeviceProp`'s luid +
node mask; upstream also cross-checks the driver API - Mantiq reads the prop of the device
`cudaGetDevice` names and validates a single-node mask, avoiding a libcuda link). Desktop-output
detection via `EnumOutputs`/`AttachedToDesktop`. At cache sizing the free reading is clamped to
`min(cudaFree, Budget - CurrentUsage)` and the measured late-allocation floor (640 MiB desktop /
576 MiB headless, `MNTQ_WDDM_FLOOR_MIB` overrides) is added to the reserve; `MNTQ_WDDM_GUARD=0`
disables. Fixed-cache runs only trace (`stage=fixed/cache`).

Measured (IQ1_S pack, `--expert-cache auto`, desktop on the 3070): `budget=7602176000
usage=2623537152 headroom=4978638848`, `desktop=1`, floor 640 MiB, cache sized 4483 slots, decode
clean. The budget itself moved between sizing and cache stage (7.60 -> 7.34 GB in the same run) -
the dynamic quantity the guard exists for.

### Exact tiled wide hyper-connections, T=1..64 - `fused_gr_read_wide` (`src/kernels/cuda/fused_gr.cu`)

Mantiq's verify sliced HC reads into 8-token groups (`fused_gr_read_multi`, re-reading w_down/w_up
per group). The wide form launches all token tiles in one grid per step (`blockIdx.y` = tile); each
tile's body is the multi kernel verbatim, so every value is bitwise the sliced read's. Adapted to
Mantiq's BF16 weights (upstream's tiled kernel is its Q8 path; an SMEM-partial variant was built
first and measured 2x slower - occupancy, not bandwidth, was the sliced path's cost). On sm_86 a
verify segment of 9..64 tokens runs wide (`MNTQ_HC_WIDE_TILE=0` restores slicing); dynamic-SMEM
opt-in failure falls back to sliced multi internally.

Micro-test (standalone, `-DMNTQ_GEOM_Q4_LITE=1`, this machine): **bitwise identical to sliced
multi for every T=1..64, apply on and off** (lo/inject/mixed/R all compared); T=64 full read
**443 us vs 684 us sliced (-35%)**. Upstream's Q8-path figure is -61% on a 3060; the BF16 weight
decode here is a bit-shift, so the remaining win is occupancy/L2 sharing.

### Zero `--use_fast_math` (CMake)

Removed from the `native_*` adapter files and from `strata_mmq` (upstream removed it from its
prefill targets and the same adapter list). `build.ninja` now contains 0 `use_fast_math`/`/fp:fast`
commands. Old-vs-new binary on the deterministic DF2 workload below: **output identical**,
decode within noise (102.8 vs 102.0 tok/s). Stale "compile with fast math" comments updated.

### SSE streaming - `serve/server.py` (upstream #10915, VitalyAnkh, MIT)

Mantiq already set `TCP_NODELAY` inside `_sse()`; now `Handler.disable_nagle_algorithm = True`
covers every accepted connection (incl. `/models/sse`). The closing finish/usage OpenAI chunks are
held and written with `data: [DONE]` in one `wfile.write` (3 -> 1 writes with `include_usage`);
content chunks still flush per token. `StrataEngine.generate()` and `_generate_multi()` drain
already-queued `T ` burst lines with `get_nowait()` after each token (logprobs keep the existing
path; a non-`T` line is carried untouched; cancel is checked per token). `tests/test_sse_nodelay_burst.py`
pins all three (live-socket NODELAY=1, closing-chunk classification, <=1 timed get per burst).

### GDN AB kburst - `gdn_ab_wide_kburst_kernel` (upstream #11831)

Upstream's kernel transplanted into `verify_kernels.cu`; dispatch behind `STRATA_GDN_AB_KBURST=1`
on sm_86 (T=4..8 at n_embd 2048/h_v 32/aligned, any T>8 with n_embd % 256 == 0), exactly upstream's
gate. Micro-test: **hashes identical off/on at T=4,5,8,16,64**; 11.3->8.2 us (T=4), 13.3->8.1 (T=5),
17.2->8.2 (T=8), 18.4->14.1 (T=64).

### Paired Q6_K head - `q6k_il_two_groups` (upstream #12484)

Transplanted with its `ldg_nc_*`/`i2f_small` helpers and additive `qbase/dbase/qat/dat` on
`Q81Il`; dispatch in `native_mmvq_il` behind `STRATA_Q6_HEAD_PAIRS=1` (sm_86, Q6_K, n_in 2048,
n_out 248320, cols 5..8), as upstream. Micro-test vs the plain IL kernel: **bitwise identical**;
cols=5: 1538->1024 us (-33%), cols=8: 1799->1035 us (-42%). (This pack's target head is Q5_K, so
the path is exercised by the micro-test, not the end-to-end runs.)

### Q8 narrow-row - aligned pair + few-rows (upstream #12482)

`AlignedQ8Pair` (aligned 8-byte payload loads, cols 2..3, sm_86, `MNTQ_Q8_ALIGNED_PAIR=0` off)
with upstream's `SmallTraits<Q80Block,8>` specialization - same DP4A/scale order, so values are
bitwise the generic path's. `q8_few_rows` for the narrow shapes (512x2048 cols<=4, 2048x512/1024
cols<=5): default **on** on sm_86 (upstream pushes `STRATA_Q8_FEW_ROWS=1` in nv_defaults for
sm_86+q4_lite; Mantiq has no such injection, `STRATA_Q8_FEW_ROWS=0` opts out). Micro-tests:
**all hashes identical**; few-rows 7.0->5.1, 10.0->7.2, 7.1->6.1, 11.3->10.2 us across its shapes;
aligned-pair timing-neutral at these launch-bound sizes.

### Serve timer - `generate.cpp` (`STRATA_SERVE_TIMER=1`)

Scoped `timeBeginPeriod(1)` for the process run (released at normal exit) plus the
`PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION` opt-out beside the existing EcoQoS
EXECUTION_SPEED opt-out; winmm linked on the mntq target. Opt-in, off by default, as upstream.

### End-to-end A/B (RTX 3070, Qwen4 UD-IQ1_S pack, DF2 pack drafter, seed 1, temp 0.7, 128 tokens)

| Arm | Decode | Output vs baseline |
|---|---:|---|
| Previous release binary (dist) | 102.8 tok/s | - |
| This build, all new envs off | 102.0 tok/s | identical |
| This build, `STRATA_GDN_AB_KBURST=1 STRATA_Q6_HEAD_PAIRS=1 STRATA_Q8_FEW_ROWS=1` | 103.4 tok/s | identical |

### Audited, not ported (incompatible with Mantiq's stripped engines)

- `mapped_expert_rows.cuh` + wide host-plan verify wiring: Mantiq's verify has its own
  session-scoped `kind_multi` plan and an opt-in device-plan path; upstream's wide-window host
  plan does not map onto it without rewriting the plan contract.
- `ple_reader` prefix/retire + `preload_heads` (RAM-heads auto): Mantiq's `PleTable` keeps one
  ticket in flight and always collects before reuse (no discard path for the retire fix to
  protect), and `--ple-io ram` warm already covers the RAM-resident case (measured 4x prefill
  in the PLE section above).
- `ranked_host_memory` (read-time-ranked host pages) and `exchange_storage` (expert-sized
  exchange buffers): no counterpart allocation sites in Mantiq's arena/expert-source design.
- Indexed IL head (`native_mmvq_il_indexed`, DF2 selector book): Mantiq's DF2 port binds its own
  head copy; adopting the indexed read means reworking `dflash2` bind.
- Prefill route-callback staging: Mantiq's `Prefill` has no `on_routes` consumer.
- DF2 copy-confirmation / narrow-tree predictor series in `generate.cpp`/`dflash2.cpp`:
  Mantiq's DF2 port is the linear selector (see the DF2 section above); the confirmation policy
  belongs with that port's tree-mode work, already tracked there.
- `nv_defaults` sm_86 table: Mantiq hardcodes its sm_86 gates in-kernel (`rtx30_q4`); only the
  Q8-few-rows default above follows upstream's push.

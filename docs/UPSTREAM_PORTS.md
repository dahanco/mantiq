# Upstream Strata ports (Mantiq 1.8.2 work tree)

Three ports from upstream Strata `3142b66b` are present in this work tree. Guarded suffix-lookup windows are
promoted to the default on one-GPU CUDA; PLE compact/copy-stream and EXPDEC remain opt-in and off by default.
The released `v1.7.7` binaries contain the promoted lookup window and the EXPDEC/PLE code behind their flags; the 1.8.0 build adds tunable adaptive expert promotion and a trace-built expert profile.
The promoted CUDA build is `build-cuda`
(CUDA 13.4, `sm_75;80;86;89`, `STRATA_NATIVE_EXPERTS=ON`, `STRATA_PORTABLE=ON`).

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
* Status: compiles and links; verified with B-A-B runs via `C:\tmp3\ab_flags.ps1`.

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

Raw logs: `C:\tmp3\_mntq_bench\expdec_ab_p1024_*.txt`, `expdec_ab_final_confirm.txt`.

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

Baseline: `C:\tmp3\baseline-v175-expdec-mntq.exe`, SHA-256 `EBDE9940A3315B74F1073AAD6DE450088AF80BEEB88F8FC9BC4C27476C2B60AD`.
Tested guarded variant: SHA-256 `7403DF95930CA329A74EDF96CF476A103C1F4F7823B5A0C35BFE47F0B9035ABF`
(historical A/B artifact; not retained in the tree).
Promoted binary: `C:\tmp3\project-mantiq\build-cuda\Release\mntq.exe`, SHA-256
`BE196E6FA34DA79C039990D3FFD8869E81DBB8D78B8C5B033C7327634D48B705`.

Raw logs: `C:\tmp3\_mntq_bench\lookup_ab_code3.log`, `lookup_ab_control2.log`; harness `C:\tmp3\lookup_ab.ps1`.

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

Raw logs and harness: `C:\tmp3\mmvq_il_ab.ps1`, `C:\tmp3\_il_ab_final.log`, `C:\tmp3\_il_ab_confirm2.log`,
`C:\tmp3\_mntq_bench\mmvqil_*.out`.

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

Harness: `C:\tmp3\shadow_ab.ps1`; logs `C:\tmp3\_shadow_ab_v1.log` .. `_v4.log`, `C:\tmp3\_mntq_bench\shadow_*.out`.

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
Harness: `C:\tmp3\b6_ab.ps1`; log `C:\tmp3\_b6_ab.log`.

## Layer-major super-chunk prefill — audited, not ported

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

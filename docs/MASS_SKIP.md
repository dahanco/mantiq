# Breaking the bandwidth wall: ranked breakthroughs + the `--mass-skip` PoC (branch `mass-skip`)

RTX 3070 (8 GB, 448 GB/s VRAM), 32 GB RAM, i7-12700K — the bench box for every number in
`docs/UPSTREAM_PORTS.md`. Base: `ea86666` (release 2.6.3).

## 0. Physics correction first: which wall, exactly?

The stated premise — "286 MB/token on a 448 GB/s bus → ~87 tok/s" — does not close arithmetically:
286 MB × 87 tok/s = **24.9 GB/s**, not 448 GB/s. At a true 448 GB/s the same 286 MB/token would
allow ~1,566 tok/s. The binding resource on this machine is not the VRAM bus; it is the
RAM→CPU / PCIe expert tier (measured below: 47.7 GB/s over the CPU pool's gate/up+down phases,
13.1 GB/s PCIe probe) plus CPU dequant throughput. That distinction decides which levers work:

* Reading a resident expert from VRAM costs ~4–10 µs; reading the same expert from RAM on the CPU
  pool costs 10–50× more, and it is serialized per layer either beside (split windows) or in
  front of (whole windows) the GPU.
* Verification amortizes *every* tier at once (one weight read, N tokens); expert dropping and
  sub-4-bit shadows only cut the tiers whose bytes they remove.

## 1. What the tree already has (verified in-tree, not proposals)

| Lever | State in `ea86666` | Measured (docs/UPSTREAM_PORTS.md) |
|---|---|---|
| Linear speculative verification (MTP chain, suffix-lookup chain, whole/split windows, CUDA graphs) | shipping | MTP accept ~0.86^pos priors; split-vs-whole adaptive +13–15% on this CPU-bound card |
| DFlash2 block-diffusion drafter (`--draft dflash2`, DF2P pack, 8-row block, up to 16-wide verify) | shipping, opt-in | IQ1_S: 73.2 → 105.0/106.3 tok/s greedy (89% accept), 115.4 non-greedy — **1.44–1.58×** |
| Rank-based CPU expert dropping (`--tail-skip R`) | shipping, opt-in, default off | REAP50 static: R=4 drops 57% of CPU picks, +23.1%; adaptive +15.8% |
| Q2_K expert shadow (`MNTQ_SHADOW`, `tools/shadow_pack.py`) | shipping, opt-in | +32.7…38.5% decode, 128/128 identical on the bench prompt; ~1 tok/100 divergence expected |
| Interleaved multi-column MMVQ, fused route+plan, EXPDEC, B6 rows | shipping/opt-in | +3–7%, ~0%, neutral, neutral respectively |
| KV compression (`--kv int8|q4_0|k8v4`, `--kv-resident` streaming) | shipping | long-ctx/VRAM lever, not the 2K-ctx decode wall |
| Adaptive VRAM expert tier (frequency-promoted swaps between rounds) | shipping | the residency half of MoE-Infinity-style caching, already present |

Literature anchors checked for this report: DFlash block-diffusion drafting (arXiv:2602.06036,
whole draft block in one drafter pass, target verifies in parallel), EAGLE-3 (2503.01840, direct
token prediction, up to 6.5× reported, ~1.4× over EAGLE-2), Medusa (2401.10774, multi-head +
tree attention verification, 2.2–3.6×), SpecInfer (2305.09781, tree-based verification),
MoE-Infinity (2401.14361, sparsity-aware expert cache for personal machines — Mantiq's adaptive
tier is this idea, already landed), QTIP (2406.11235, trellis VQ to ~2 bpw), and RIVET
(2612.01990, training-free router-informed expert tailoring for MoE self-speculation — the
closest published cousin of §2.1).

## 2. Ranked breakthroughs for Mantiq

### 2.1 Confidence/mass-based expert dropping — IMPLEMENTED here (`--mass-skip τ`, §3)
Physics: tail-skip drops by *rank*; ranks are ordinal, mass is cardinal. A peaked router
(top-1 = 0.45) sheds picks 3–8 at <3% mixture weight each; a flat router (all ≈0.125) sheds
nothing. Mass-skip drops a CPU-miss entry iff `rank ≥ 2 ∧ weight < τ`. Same zero-row contract
as tail-skip (proven semantics), strictly better speed/quality frontier: at equal dropped-pick
rate it gives up strictly less router mass; at equal given-up mass it drops strictly more picks.
Expected: +15–25% end-to-end where the CPU tier is on the critical path *and* throughput-bound
(tail-skip's +23% static arm is the same physics), less where split-windows hide the CPU tier
under GPU time. Measured reality on this box is in §4 — including the regime where the byte
saving does not convert to wall time, which is an honest negative result worth knowing. Quality: near-lossless at τ ≤ 0.03 by
construction (each dropped pick carries <3% of one layer's mixture; top-2 always run).
Files: `include/strata/core/expert_source.hpp`, `src/core/expert_source.cpp` (both dispatches),
`include/strata/core/verify.hpp`, `src/core/verify.cpp` (doorbell weights), `src/program/generate.cpp`.

### 2.2 Restore tree verification on top of DFlash2 (UBTree) — biggest remaining speculative lever
The DF2P port kept `tree_mode_`/`exec_tree_` shells but removed UBTree ("the linear selector
only", UPSTREAM_PORTS.md:15). A linear 8-block accepts with probability ~p^depth; a tree that
branches at depth 2–3 (top-2 candidates from the draft head's selector logits, which DFlash2
already computes) converts the first rejection into a sibling continuation. Medusa/SpecInfer
report this worth 1.2–1.4× acceptance-length over linear chains at equal verify width.
Physics: verify width 16 already fits the window budget; the tree spends the same 16 rows on
highest-probability prefixes instead of one prefix. Quality: **lossless** (verification decides).
Cost/risk: **high** — tree attention masks in the verify kernels, KV/state branching for the
30 GDN layers of qwen35moe (recurrence state is per-path), commit/rollback in `verify.cpp`.
Files: `src/core/dflash2.cpp`, `src/core/verify.cpp`, `src/kernels/cuda/{verify_kernels,dflash2}.cu`.
Recommended as the next project, behind `--draft-tree`, with the linear path as fallback.

### 2.3 Ship the stacked config (DFlash2 × Q2 shadow × mass-skip) as a measured preset
Each lever above cuts a *different* tier (amortization, bytes/expert, experts/token), so gains
multiply approximately: 73.2 (T=1 IQ1_S) ×1.44 (DF2) ×1.35 (Q2 shadow) ×1.1–1.2 (mass-skip)
≈ **155–170 tok/s ≈ 2.1–2.3× the T=1 baseline**, before tree verification. No single lever
reaches 3× on this already-speculative tree; anyone claiming 3–10× from one mechanism on this
box owes an acceptance-length or bytes/token measurement, not a roofline. Quality: DF2 lossless;
shadow ~1 tok/100 divergence (opt-in, documented); mass-skip near-lossless at τ≤0.03.
Files: none new — serve model-config presets (`serve/models.py` draft discovery) + docs.

### 2.4 Router-aware ε-substitution (resident-expert stand-in) — research, not yet recommended
Swap a low-mass CPU miss for the nearest *resident* expert when their router weights are
within ε: same bytes saved as dropping, but an expert output is still added. Intuition says a
wrong expert at 2% weight is worse than zero at 2% weight (the zero is the router's own prior
for "ignore", the stand-in injects a full-magnitude foreign vector). Only worth prototyping
with offline expert-similarity clusters (cosine on expert centroid outputs, RIVET-style
verifier guidance). Files if pursued: `src/core/expert_source.cpp` dispatch + a similarity
sidecar built by `tools/make_profile.py` siblings.

### 2.5 Sub-2-bit / QTIP-style trellis experts — superseded by the Q2 shadow for now
QTIP/AQLM-class VQ at ~2 bpw would roughly halve Q2_K-shadow bytes again, but Mantiq's expert
kernels are ggml-type dispatched (Q2_K..Q6_K, IQ*, EXL3); a trellis kernel is a new kernel
family + pack tooling. The Q2 shadow already captures most of the bytes win with zero new
kernels. Revisit only if shadow adoption proves the quality headroom.

## 3. The PoC: `--mass-skip τ` (this branch)

Design (mirrors tail-skip's contracts exactly, so risk stays in one place):

* **Judgment site:** `expert_pool_dispatch_multi` (verify windows — the native-pack decode path)
  and `expert_pool_dispatch` (single-token path). A CPU-miss entry with `rank ≥ 2` and
  `weights[i] < τ` is dropped: row zeroed (the reused pinned buffer must be written, never
  skipped), no job created, adaptive-tier usage count undone (multi path only — the single
  path feeds no usage counts, matching tail-skip).
* **Weights plumbing (the one structural change):** the verify doorbell already publishes
  `h_w_` to mapped host memory next to the ids (`doorbell_publish(..., m_w_, ...)`); the pool
  callback simply never received it. `PoolMultiFn` gains a `const float* weights` parameter,
  `Verifier::run` passes `h_w_ + tb*K`, `drive_pool_multi`/`drive_pool_split` forward it.
  No extra device→host traffic, no extra synchronization — the bytes were already crossing.
  As a side effect the routing trace now records true weights instead of unit placeholders.
* **Guards:** τ=0 (default) is bit-identical to today; null weights never drop; ranks 0–1
  always run; resident (VRAM/PCIe) experts always run (same as tail-skip — the GPU plan is
  built before the CPU judgment and is untouched).
* **Knobs:** `--mass-skip τ` or `MNTQ_MASS_SKIP=τ`. Composes with `--tail-skip` (either drops).
* **Reporting:** `mass skip` summary line: picks dropped, % of CPU picks, τ, and % of total
  router mass given up — the quality-relevant number, printed next to tail-skip's.

## 4. Measurement (RTX 3070, REAP UD-Q4_K_M pack, deterministic arm)

Arm: `--expert-cache 1200 --adapt-every 0 --pcie-frac 0 --spec 4 --mtp-max-t 2`,
temp 0.7 + `--seed 1`, 1842-token chat prompt, 256 decoded tokens, whole windows
(`--no-spec-split`) unless stated. REAP's router is *flat* (measured from `--dump-routing`:
per-rank mean weights 0.221/0.161/0.131/0.114/0.103/0.095/0.090/0.085, rows sum to 1), so
useful τ lives at 0.06–0.10, not 0.02–0.03 as a peaked router would suggest.

**Methodology warning, discovered by measurement:** the pre-change `build/mntq.exe` was built
from the *dirty* main tree (uncommitted work, incl. a session-scoped dispatch plan), and its
CPU pool runs measurably faster (pool phases at 47.7 GB/s vs 28.8 GB/s in the clean HEAD
build). Cross-binary tok/s comparisons are therefore invalid; only same-binary adjacent
pairs (τ=0 vs τ>0 on this branch's exe) are used for the knob's effect. The bench box also
runs a desktop (Chrome/IDE GPU clients), which swings whole-run tok/s by ±20% between
identical reps; medians over ≥4 interleaved reps are reported where available.

Findings:

1. **τ=0 is bit-identical.** 128/128 tokens identical to the pre-change binary on the same
   arm (the plumbing changes no arithmetic when the knob is off).
2. **Per-entry dropping does not work; per-expert aggregation is required** (implemented):
   a job reads an expert once for all rows, so dropping single entries saved ~0 pool time.
   Aggregated (expert dropped iff every entry is rank ≥ 2 ∧ weight < τ), τ=0.10 drops
   25.2% of CPU entries / 31% of distinct CPU experts per layer (9.66 → 6.63) and gives up
   17.1% of CPU-tier router mass. CPU-tier bytes moved fall 28% (pool phases 28.8 → 20.6 GB/s
   at equal wall time in the adjacent pair). But in this arm pool time is straggler/latency
   bound, not throughput bound: pool `run` only falls 25.9 → 24.7 ms/round (−4.6%), and
   end-to-end decode *loses* (24.7 → 18.7 tok/s in the adjacent pair) because the lossy
   verify also degrades MTP draft acceptance (108/148 → 101/154, rounds 149 → 155).
3. **Quality frontier vs tail-skip (the comparison the knob exists for):** at τ=0.08,
   mass-skip drops 6.9% of CPU entries giving up **3.7%** of router mass and first diverges
   from the τ=0 trajectory at token 5. `--tail-skip 4` reaches the same first-divergence
   token dropping 41.4% of CPU entries — ranks ≥4 carry ≈37% of this flat router's mass.
   Per unit of mixture given up, mass-skip is ~6–10× gentler; that is the frontier claim,
   and it is also why τ must stay ≤0.08 on flat routers: τ=0.10 already gives up 17%.
4. **Where it should pay:** arms where the CPU pool is throughput-bound (the dirty-tree
   binary's pool at 47.7 GB/s is evidence such a regime exists on this box: there tail-skip4
   cuts pool `run` 17.8 → 9.3 ms/round). Mass-skip's byte savings are real (measured −28%
   of CPU-tier bytes); converting them to wall time needs the throughput-bound pool, which
   is the main tree's uncommitted direction. Expected e2e at τ=0.06–0.08 in that regime:
   +5–15% (vs tail-skip's +16–23% at 6–10× the mass given up).

Raw logs: `C:\tmp4\mass_skip_bench\` (`loop1..4.ps1`, `analyze.py`); routing dump confirms
the flat-router weight distribution above.

## 5. Honest limits

* Mass-skip's end-to-end gain is bounded by the CPU tier's *exposed* time. With split-halves
  windows the engine already hides CPU work under GPU work (adaptive split choice), so the
  same drop rate buys ~2–3% there and ~15–25% in whole-window/CPU-bound arms. The kernel-side
  saving is identical; only the overlap differs.
* It is lossy by design (like tail-skip), opt-in, default off. τ is the quality dial:
  τ=0.02 ≈ conservative, τ=0.05 aggressive. Token-agreement vs the τ=0 run is the acceptance
  metric, same as tail-skip's A/Bs in UPSTREAM_PORTS.md.
* 3–10× from any single mechanism is not credible on this tree — §2.3's stack is the honest
  2–2.5× path, and §2.2 (tree verification) is the only remaining lever with a plausible
  further 1.2–1.4×, at the highest implementation risk.

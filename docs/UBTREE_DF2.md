# UBTree: tree-based speculative verification over DFlash2 (`--tree-verify`, branch `ubtree-df2`)

RTX 3070 (8 GB), `-DMNTQ_GEOM_Q4_LITE=1`, base `9b739b0` (main incl. `--mass-skip`).

## Archaeology

The DF2P port (`1db6b4a`) kept `exec_tree_`/`tree_mode_` shells in `Dflash2Drafter` but removed
UBTree mode ("the linear selector only"). In the ported drafter the head computes a genuine
top-16 per draft row (`df2_topk`) and the selector walk picks one chain from it — the tree's raw
material was already on the GPU every round; nothing consumed the runners-up.

## Design (what shipped)

One verify window whose rows are tree nodes in DFS order (root = pending token, ≤16 nodes),
captured per node-count (whole windows only). Topology (`parent[]`) lives in mapped staging and
is copied in-graph, so one graph serves every round's tree. Draft side: `top_candidates()`
exports the head's per-depth top-16 (token, logit); the CLI loop builds a best-first tree by
cumulative probability (`--tree-width` candidates/depth, `--tree-nodes` budget).

The four hard problems and their answers:

* **GDN (36 recurrent layers):** the window graph already left recurrent state untouched and
  replayed it at commit. Tree nodes replay their *ancestor chain* from the untouched state
  (`gdn_step_tree_node`: same per-token arithmetic as `gdn_step_norm_multi`, output only for the
  node itself; `gdn_conv_tree_node` reads the conv window from ancestor qkv rows + committed
  history). No snapshots, no sibling contamination, state never written in-window.
* **QSA attention:** window K/V are *not* appended to the pools (siblings share positions).
  Prior-context attention runs the existing split-K batch over prior cells only
  (`qsa_decode_attn_batch_ml`, which also exports the merge kernels' per-head softmax partials);
  intra-tree attention runs over the scratch K/V of ancestors only (`tree_attn`, one block per
  node/head, online softmax along the path — K/V rounded through the pool's FP16 converter,
  without which scores differ at 1e-3); `tree_attn_merge` combines the two partials into the
  exact union softmax. Indexer appends are deferred like KV.
* **PLE:** per-node history scratch; a node's history is its parent's advanced by the parent's
  token (`tree_hist_set` + existing `ple_block`/`ple_history_advance`); the commit restores the
  last accepted node's snapshot row.
* **Commit (`commit_tree`):** gathers the accepted path's rows into the prefix of the per-layer
  buffers the existing commit graph reads (qkv/h/gate/beta/idx_raw — all already per-layer
  persistent), appends the path's K/V from per-layer snapshots taken in-window (`tree_kcur_`/
  `tree_vcur_` — `kcur_` itself is reused every layer and only holds the last one by commit
  time), restores the indexer tail and re-appends, advances GDN state and PLE history along
  the path, and lands the path's tap rows in `tap_dev_`'s prefix for the drafter's next round.

Guards (fall back to linear, never corrupt): greedy only (per-node recorded argmax; stochastic
sampling would need per-node Philox counters), no penalty history, no layer split, FP16 KV
only, single stage. CLI loop only for now (serve/repl keep linear DF2).

## Correctness evidence

* **Bitwise machinery check:** a 1-node tree (root only through the tree path) vs plain T=1
  decode: logits **bitwise identical for the first 4 decode windows** (all 40 layers, via
  `STRATA_VERIFY_DUMP` ladders), then fp32 summation-order drift appears (split prior/tree
  softmax vs the linear kernel's single chunked softmax — the same deviation class this
  codebase already accepts between batched windows and the token path at near-ties; here it is
  mostly absorbed by the q8 activation quantization downstream). Free-running greedy first
  diverges from linear DF2 at token 16 on the bench prompt (a near-tie flip under accumulated
  drift; argmax agreement on a shared prefix was 16/16 through the flip point).
* Bugs found and fixed by that check, in order: step records must describe the *prior* context
  (`kStepNKv/NBid/Width` from `pos0`, only `kStepPos` is the node's); PLE history copy grid must
  cover all 92,160 floats; intra-tree K/V must go through FP16 pool rounding; commit-time KV
  appends must use per-layer snapshots, not the reused scratch.

So: lossless in exact arithmetic (verification decides every branch by the target's own
per-node argmax), with a documented fp32 summation-order deviation in the attention merge.
Bitwise-identical-to-linear would require replicating the daily chunk kernel's reduction order
for mixed prior+ancestor chunks — possible future work, not attempted here.

## Benchmarks (same binary, REAP UD-Q4_K_M + DF2P pack, greedy, 1843-token prompt, 256 decoded)

Deterministic arm (`--expert-cache 1200 --adapt-every 0 --pcie-frac 0`), whole numbers are
means of noisy desktop-box runs (±10–20%):

| arm | tok/s | tokens/round | drafts offered |
|---|---:|---:|---:|
| baseline (T=1) | 46.4 | 1.00 | 0 |
| DF2 linear `--draft-conf 0.7` | 49.3 | 1.63 | 111 |
| DF2 linear `--draft-conf 0` | 37.8 | 2.51 | 707 |
| tree 12 nodes w3 | 25.5–27.2 | 3.17 | 880 |
| tree 16 nodes w3 | 22.6 | 3.28 | 1170 |
| tree 12 w3 + `--mass-skip 0.10` | 21.8 | 3.88 | 715 |

Acceptance length rises as theorized (1.3–1.9× over linear at equal width, 3.17 vs 1.63 at the
conf-0.7 operating point) — but on this 8 GB / CPU-pool-bound arm a 12-node whole window costs
~3× a linear window's round (23.8 distinct CPU experts/layer vs ~11; pool `run` 43 ms vs
13.7 ms; plus 432 extra GDN launches/round from per-node replay and no split-halves overlap),
so end-to-end tree verification is currently *slower* here. It should pay where experts are
VRAM-resident (the round then costs GPU time only, and 3.2 tokens/forward is ~free) or once
split-halves/tree-aware CPU scheduling lands.

## Update: BFS-batched GDN + split-halves (second commit on this branch)

The two costs named above were attacked directly:

* **One GDN step launch per layer** (was one per node = 432/round): each head-block walks the
  group's nodes in row order keeping the recurrent state in registers — a node whose parent was
  the previous row continues from it, any other reloads the untouched state and replays its
  ancestor chain (`gdn_step_tree_all`). Conv is one batched launch per layer
  (`gdn_conv_tree_all`, node = blockIdx.y). Arithmetic per token is unchanged (the 1-node
  bitwise check still passes with the identical first-diff point and magnitude).
* **Split-halves tree windows**: capture per (nodes × whole|split); groups are contiguous DFS
  ranges, and the replay-from-root design (plus per-node PLE histories and window-wide scratch
  K/V) makes group B's mixer independent of group A's experts, so the existing
  pre/post interleaving overlaps CPU pool work exactly as linear split windows do.
  `tree_attn` takes a node base: parent walks and K/V indexing are global, q/attn/ml local.

Interleaved A/B (same binary, greedy, REAP, 256 tok, medians of 2):

| arm | tok/s | tokens/round | pool run ms/round |
|---|---:|---:|---:|
| DF2 linear conf 0.7 | 46.6 | 1.63 | 15.1 |
| tree N=6 w2 split | **46.9** | 2.93 | 37.8 |
| tree N=6 w2 whole | 44.8 | 2.93 | 29.0 |
| tree N=8 w2 split | 38.0 | 2.77 | 45.2 |
| tree N=8 w2 whole | 35.7 | 2.77 | 33.2 |
| tree N=8 w2 split + mass-skip 0.08 (lossy) | 49.3 | 3.42 | 42.2 |
| tree N=6 w2 split + mass-skip 0.08 (lossy) | 44.1–47.6 | 2.76 | ~35 |

GPU wait per round collapsed (56.6 ms at 12 nodes pre-fix → 11–16 ms); the remaining wall is
the CPU pool: 24.7 distinct experts/layer at N=6 (vs 9.0 linear) at a throughput-bound
~52 GB/s, plus ~5 ms/round of commit gather/append launches (vs 0.84 linear). Lossless tree
at N=6 now matches linear end-to-end at 1.8× the acceptance length; mass-skip composition is
noise-level at τ=0.08 on this arm (6.5% of picks, 3.5% of mass) and changes the trajectory,
so its tok/round is not directly comparable. First divergence vs linear remains token 16
(split-softmax drift, unchanged).

## Next steps if this is promoted

1. CPU-pool scheduling for trees: prioritize the root path's experts (they gate the accept
   walk's early layers), and prune low-cumulative-probability branches below a threshold so
   their experts are never fetched.
2. Cheaper tree commit (5.0 vs 0.84 ms/round): fuse the per-layer prefix gathers + KV appends
   into one captured kernel sequence.
3. Bitwise attention: mixed-chunk replication of the daily kernel's reduction order.
4. Serve/repl loops + sampled acceptance (per-node Philox counters).

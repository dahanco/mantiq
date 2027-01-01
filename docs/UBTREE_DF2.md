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

## Next steps if this is promoted

1. Split-halves tree windows (ancestor dependencies across groups are the hard part) or a
   CPU-pool schedule that prioritizes the root path's experts.
2. BFS-level batched GDN step (one launch per level, per-node state snapshots in scratch)
   instead of per-node replay launches.
3. Bitwise attention: mixed-chunk replication of the daily kernel's reduction order.
4. Serve/repl loops + sampled acceptance (per-node Philox counters).

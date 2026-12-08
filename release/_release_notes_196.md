## Mantiq 1.9.6 — Qwen4 MTP everywhere, faster setup, fixes

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (canonical, sm_75/80/86/89) + `build-q4lite/mntq.exe` (Qwen4) | NVIDIA, compute capability 7.5+ |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` (native qwen4exp, MTP drafting) | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |

## What changed since 1.9.5

- **Qwen4 decode is faster** (after the `qwen4-opt` sm_86 work): the native router now covers Qwen4's
  256×8 shape — top-k taken directly on the logits with the softmax over the selected experts only, one warp
  per token — in decode, verify windows and both MTP paths (was the generic kernel every layer), plus
  unrolled 2048/2560-wide BF16 projection loads. Measured on an RTX 3070 (IQ1_S): 68.6 → ~74 tok/s plain.
- **MTP drafting for Qwen4-35B-A3B on both lanes.**
  - CUDA: the drafter pack builds automatically for this model (`tools/mtp_from_gguf.py` reads its own
    q4_lite geometry and splits the combined hyper-connection tensors). **With MTP: ~83 tok/s** (66%
    acceptance) vs ~73 without, on the bench prompt.
  - CPU: the native engine now implements the NextN block — it reads blk.40 straight from the GGUF (no
    folder needed to draft), including the window rollback the block needs (GDN state, PLE conv history,
    token history). Tokens verified identical to plain decode; 96/108 drafts accepted on a 128-token run
    (29.5 vs 18.1 tok/s). The `mtp\` folder is still built during setup on both lanes, so the pack is
    complete either way.
- **First-time setup is faster**: the pack builder's BF16 conversion is a single vectorized pass
  (11 s → 7 s, byte-identical output) and the MTP expert requantization searches scales in cache-sized
  chunks with an expanded error (140 s → 47 s). A fresh add into `models_cfg` now takes ~56 s end to end.
- **Add-model popup shows progress**: the setup window and the pack card show the MTP drafter's real
  progress (experts converted of total) and say the work happens once — re-adding a model skips it.
- **Fixes**: CPU first-setup now builds the full pack (`index.txt`, `dense.bin`, `native_experts.txt`,
  `compat-bf16.json`, expert profile) like the CUDA lane, and heals existing CPU packs/configs on re-add;
  a fresh portable add no longer stops on the not-yet-created `models_cfg\packs` folder; the engine settings
  page saves on CPU configs (no GPU pick required) and offers drafting off; MTP drafts per round now
  default to **1** (page and engine), changeable 1–8; a long-prompt overflow in the CPU lane's hidden
  carry (crash on the first chat request) is fixed.

`VERSION` is 1.9.6 in the main tree and both portable packages; the `MNTQ-BUILD.json` version fields are
synced. Both portable binaries were rebuilt from this tree and embed 1.9.6; `release\_zip_verify.py`
confirmed it.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `861E7787D8B170A9438FCABC4E5604CEAFCDCAA1E8DA91F1895C8B29A049B62C` |
| `Mantiq-Portable-CUDA.zip` | `AB936964F678AEBC0A383146941324A970850A834C776574CD5C82335ADBCB96` |

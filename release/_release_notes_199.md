## Mantiq 1.9.9 - UD-Q6_K embedding fix, one CUDA engine for Qwen4 + qwen35moe

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (q4_lite: Qwen4-35B-A3B and qwen35moe/Qwopus, sm_75/86/90 SASS + PTX for Blackwell) | NVIDIA, compute capability 7.5+ |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` (native qwen4exp, MTP drafting) + `llama/llama-server.exe` lane | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |

## What changed since 1.9.8

- **Q6_K embedding tables dequantize on CUDA.** `token_embd.weight` in Q6_K (`UD-Q6_K` files) had no GPU
  dequantizer in the native embedding path, so those models exited at startup
  (`token_embd.weight ... no GPU dequantizer`). `dq_dispatch` gained a Q6_K case (ggml's
  `dequantize_row_q6_K`: `d * scale * (q - 32)`), type 14 is accepted by `iq_dequant_supported`, and
  `iq_dequant_f16` takes the same predicate (prefill feeds it Q6_K `ffn_down_exps`). Verified against the
  scalar reference and end to end on an RTX 3070 with `Qwen4-35B-A3B-UD-Q6_K`: session up, coherent reply,
  MTP drafts accepted.
- **One CUDA engine for Qwen4 and qwen35moe.** qwen35moe shares every dimension the q4_lite build bakes in
  (2048 wide, 512 FF, 256 experts, top-8, 40 layers); what differs (no hyper-connections, no indexer, no PLE)
  was already selected at run time from the file's geometry. `mntq.py` now picks the q4_lite engine for
  qwen35moe models too, and an existing qwen35moe config migrates to it on re-add. Measured on
  Qwopus3.6-35B-A3B-Q4_K_M against the canonical engine: prefill 128.8 vs 128.7 tok/s (4423 tokens),
  decode within noise - no speed loss. The canonical-geometry engine (GLM / canonical Flash-Next) is no
  longer in the CUDA package; it remains buildable from source (`build-mntq.bat`).
- **`build/` is the q4_lite build folder.** Renamed from `build-q4lite*`: the q4lite bats configure into
  `build/`, `q4lite_exe()` resolves `build/mntq.exe` (stamp geometry `q4_lite`), and the engine refresh /
  setup build steps skip it so a canonical recompile can never overwrite its geometry. The portable
  packager ships the single `build/` engine. Also fixed: an explicit `--backend` now prefers a previous
  qwen config of that lane when seeding a fresh add (a CPU-lane config otherwise forced ggml flags onto
  a CUDA config).
- **Degenerate-answer loop guard raised** in the server (threshold 25).

`VERSION` is 1.9.9 in the main tree and both portable packages; the `MNTQ-BUILD.json` version fields
are synced. Both portable binaries were rebuilt from this tree and embed 1.9.9; `release\_zip_verify.py`
confirmed it. The portable packages ship no `models_cfg` - no model configs or expert packs included;
models are added on first start.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `0773E7C8E36EF1A2E744049B5D3DA979BCD9B6491D049AF4D495C1A7AEF0E44A` |
| `Mantiq-Portable-CUDA.zip` | `ACE31D8BD64877BA9967BC497A3407A13F69EC29F43F627B0D21A546AB42C4CB` |

## Mantiq 1.9.8 - BF16 n-gram models, portable CUDA size/speed, version-header rebuild

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (canonical, sm_75/86/90 SASS + PTX for Blackwell) + `build-q4lite/mntq.exe` (Qwen4) | NVIDIA, compute capability 7.5+ |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` (native qwen4exp, MTP drafting) | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |

## What changed since 1.9.7

- **BF16 embedding and n-gram/PLE tables (CUDA).** The Swift-Qwen4-35B-A3B-GSQ-RCO IQ2_S (and its
  tier siblings) store `token_embd.weight` and the 41 GB `per_layer_token_embd.weight` as BF16.
  The CUDA engine used to exit at startup (`token_embd.weight ... no GPU dequantizer`, then
  `per_layer_token_embd.weight is BF16, not IQ4_NL or Q8_0`). Both paths now widen BF16 exactly,
  so the model's bundled n-gram table is loaded and used (`PLE on, table 160003584 rows ...`),
  preserving the quantized model's KLD and reasoning behavior. Verified end to end on an RTX 3070:
  session up, a prompt answered, MTP drafts accepted, ~77 tok/s.
- **PLE table borrowed from a sibling GGUF.** Both the CUDA and CPU/ggml loaders accept a
  layout-validated sibling's `per_layer_token_embd.weight` when a model's own shards have none
  (REAP-pruned quants). The CUDA path checks the head-offset/vocab arrays element by element before
  borrowing; the CPU path does the same and otherwise runs without PLE with a printed note.
- **NVFP4 (ModelOpt) scale sidecars (CPU).** The CPU/ggml lane folds `.scale` sidecars into NVFP4
  routed experts at load, with a new AVX2 kernel, so ModelOpt-converted Qwen4 GGUFs need no
  pre-conversion step.
- **Portable CUDA binary size and build time.** Default architectures are now explicit SASS for
  sm_75 / sm_86 / sm_90 plus one PTX target (100-virtual) that JITs on Blackwell and later cards;
  duplicate PTX generation is gone. Device fatbins are compressed (`-Xfatbin=-compress-all`),
  Release strips dead code and debug symbols (`/Gw /Gy`, `/OPT:REF /OPT:ICF /DEBUG:NONE` on MSVC;
  `-ffunction-sections -fdata-sections` + `-Wl,--gc-sections,-s` on GCC/Clang), and nvcc uses
  `--threads 0` with `cmake --build --parallel`. Measured on the portable CUDA build: `mntq.exe`
  367.5 MB -> 76.7 MB, `mntq-ds4.exe` 135.8 MB -> 33.7 MB, `mntq-mm3.exe` 70.7 MB -> 23.7 MB.
  `-DSTRATA_CUDA_NATIVE=ON` builds for the host GPUs only; explicit `-DCMAKE_CUDA_ARCHITECTURES`
  (including `mntq.py`'s per-GPU list) still wins over the default.
- **Version header.** `STRATA_VERSION` moved from a global compile definition to a generated header
  included by the three TUs that report it. A version bump recompiles those TUs and relinks,
  instead of the whole tree.

`VERSION` is 1.9.8 in the main tree and both portable packages; the `MNTQ-BUILD.json` version fields
are synced. Both portable binaries were rebuilt from this tree and embed 1.9.8; `release\\_zip_verify.py`
confirmed it. The portable packages ship no `models_cfg` - no model configs or expert packs included;
models are added on first start.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `0C4BAC7CED7E54A1285F49674DBDBC93A50CAA6702B3BBD8DC9237AD49727CC8` |
| `Mantiq-Portable-CUDA.zip` | `249EED09C721BA7D92A37029C07B0868AA495030D7C42D7E461FC63AF40CE2BA` |

## Mantiq 1.9.0 — native Qwen4-35B-A3B support

Mantiq now runs **Qwen4-35B-A3B**, the most powerful open-weights local LLM, natively on your own hardware — fast,
private, and completely offline.

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe`, plus the static `llama/llama-server.exe` lane for Qwen4 | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (canonical) + `build-q4lite/mntq.exe` (Qwen4) | NVIDIA, compute capability 7.5+ |

Get the model: **[⬇️ Download Qwen4-35B-A3B (UD-Q4_K_M)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_M)**

## What changed since 1.8.5

- **Native Qwen4-35B-A3B support.** The 35B-A3B MoE path gains a dedicated `q4_lite` compile-time geometry (the same
  engine, tuned for Qwen4's `qwen4exp` shape). The single CUDA download now carries **two** engines — the canonical
  `build/mntq.exe` for every other model, and `build-q4lite/mntq.exe` for Qwen4 — and `mntq.py` picks the right one
  automatically when a Qwen4 model is added.
- **Qwen4 on CPU.** The CPU package ships a static `llama-server.exe` lane (`llama/`), so Qwen4-35B-A3B runs on any
  AVX2 PC with no GPU — `mntq-cpu` itself does not implement `qwen4exp`, so this lane serves it.
- **New Qwen4 kernels and tooling.** `src/core/qwen_rows.cpp` (with `include/strata/core/qwen_rows.hpp` and
  `rows_group.hpp`) adds the Qwen4 expert/row paths, and `tools/qwen4_split_gguf.py` splits the upstream GGUF for
  the local pack.
- **Packaging.** `release/pack-portable-qwen4.ps1` and `release/_repack_qwen4.ps1` build and zip the combined CUDA
  tree; `release/pack-portable-cpu.ps1` gained the Qwen4 CPU lane. `release/pack-portable-cuda.ps1` is superseded by
  the combined tree and kept for reference.
- **README.** Reworked around Qwen4: a hero callout and download CTA, a key-feature section, the model table, and a
  one-command quick-start. The same README is embedded in both portable packages.
- **Engine work landed since 1.8.5** across the CUDA (grouped-expert, PLE, fused) kernels, prefill, the native dense
  path, the Metal GLM path, the n-gram/PLE reader, and the serve layer.

`VERSION` is 1.9.0 in the main tree and both portable packages; the `MNTQ-BUILD.json` version fields are synced.
Both portable binaries were rebuilt from this tree and embed 1.9.0; `release\_zip_verify.py` confirmed it.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `A187790E4FBD06569B80030801668F4734364FFB47A8FEB0F1868711C839EFBA` |
| `Mantiq-Portable-CUDA.zip` | `2C39BCB71DB6608D63710EBC751CB7E91131B8B4B8D2254781D15C1B1D6520B7` |

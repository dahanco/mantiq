## Mantiq 1.9.5 — faster, cleaner prompt path; Qwen4 runs its published GGUF as-is

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` (native qwen4exp now, plus the static `llama/llama-server.exe` lane) | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (canonical) + `build-q4lite/mntq.exe` (Qwen4) | NVIDIA, compute capability 7.5+ |

Get the model: **[⬇️ Download Qwen4-35B-A3B (UD-Q4_K_M)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_M)**
— and add it as-is: no converted trunk files are written any more (see below).

## What changed since 1.9.0

- **Prefill dispatch unified on the chunked method** (after RustingStrata's): prompts read in batched chunks
  everywhere — native serve Qwen4 by default (was opt-in; 943 vs 146 tok/s on a 4K prompt in serve), the MTP
  drafter primed during the chunk, artifact serve short reads at the same 32-token threshold, and DS4 prompts
  take the chunked pass by default instead of a per-prompt timing pick.
- **Serve corruption fixed.** Chunked reads over borrowed expert-cache slots degenerated (`N N N` loops) on
  second and later reads; serve now uses the prompt path's own buffers, the grouped activations are zeroed
  per run, and the QSA block counter is reset with the sequence state.
- **CPU lane prefills Qwen4 in slices** (per-row PLE conv): 2000 tokens in 21.8 s vs 109 s token-by-token,
  output identical.
- **Published Qwen4 GGUFs run as-is.** The loaders and packer split the fused tensors as views over the
  original shards — the `-trunk40` / `-trunk40-ple` copies are no longer written (existing configs pointing
  at them keep working).
- **Thread defaults sized from the machine.** Decode pool stays on performance cores (measured fastest:
  70.8 vs 54.1 tok/s all-cores on a 12700K); staging pools now scale with physical cores instead of a cap of
  4-5, and the setup tiers no longer pin `--pool-workers 4/6`.

`VERSION` is 1.9.5 in the main tree and both portable packages; the `MNTQ-BUILD.json` version fields are synced.
Both portable binaries were rebuilt from this tree and embed 1.9.5; `release\_zip_verify.py` confirmed it.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `BB0B819E6D6C87CBD42405DF5F2D1979DBB277FD294518BCBA9054B71028B2CE` |
| `Mantiq-Portable-CUDA.zip` | `0FAB3AB096383919DB253441CE86426DDA27C487A5AECFA59F1CC0FF56B28639` |

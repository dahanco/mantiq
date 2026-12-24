## Mantiq 2.4.4 - measured decode/prefill speed fixes

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (q4_lite: Qwen4-35B-A3B and qwen35moe/Qwopus, sm_75/86/90/120 SASS - native Blackwell code, no PTX fallback) + shipped `build-vision/mntq-vision.exe` image encoder + bundled trimmed `llama-server.exe` (b13171) | NVIDIA, compute capability 7.5+ (Blackwell consumer cards sm_120) |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` (native qwen4exp, MTP drafting, pictures through the CPU image encoder `mntq-vision`) + `llama/llama-server.exe` lane | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |

## What changed since 2.4.3

- **Verify windows no longer wait on a PCIe share that does not exist.** When the measured link is slow the pool plans zero PCIe experts (`pcie_frac 0`), but every captured graph still launched a flag-B wait kernel and an empty PCIe-grouped kernel per layer (~0.35 ms/token at 40 layers). The graph now captures those nodes only when a share is planned (`Verifier::set_pcie_active`, wired at the CLI, serve, layer-split and concurrent-rows init sites; a per-request `--pcie-frac` raise against an inactive capture clamps back to the CPU share). Measured +2.4% steady-state decode on RTX 3070 / IQ1_S, output bit-identical.
- **Auto prefill chunk picks the fastest size.** The 85% lend cap rejected the 8192-token chunk on 8 GB cards (it needs 90.8% of a 5077-slot cache) and auto fell back to 6144, which measured slower than both neighbours. The cap is 92% now (`STRATA_PREFILL_LEND_PCT` overrides) and 6144 left the auto lists: measured +11.2% prefill on 8K prompts (2,065 vs 1,858 tok/s), short prompts unchanged.

Everything else is 2.4.3 unchanged. Several further candidates (speculation pause gate, in-graph L2 prefetch, merged pool phases, PLE compact default) were prototyped, measured and reverted this cycle for not clearing the bar; the generic Prefill MMQ path's +22-27% over the FP16 fallback was verified already active.

`VERSION` is 2.4.4 in the main tree and both portable packages; the `MNTQ-BUILD.json` version fields are synced (src a71582607a13a239). Both portable binaries were rebuilt from this tree and embed 2.4.4; `release\_zip_verify.py` confirmed the embedded version, the package structure and the hashes below. The vision encoder is unchanged since 2.3.0 and re-shipped as-is. The portable packages ship no `models_cfg` - no model configs or expert packs included; models are added on first start.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `A721F8907BB735C9ABDEFD597ED714F7512FC41AB483274E6855CC09B6F2E7BE` |
| `Mantiq-Portable-CUDA.zip` | `509BA673548D28B7451ED7DCCBF1250A7F2E51E9E23DD9DC62A71F95D8782B3C` |

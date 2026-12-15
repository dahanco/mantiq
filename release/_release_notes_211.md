## Mantiq 2.1.1 - qwen35moe prefill at full speed in serve

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (q4_lite: Qwen4-35B-A3B and qwen35moe/Qwopus, sm_75/86/90 SASS + PTX for Blackwell) + bundled trimmed `llama-server.exe` (b13171) | NVIDIA, compute capability 7.5+ |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` (native qwen4exp, MTP drafting) + `llama/llama-server.exe` lane | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |

## What changed since 2.0.1

- **qwen35moe prompt processing now runs in serve, not around it.** The batched chunk path was
  silently skipped in the serve loop on tight VRAM: the startup sizing fit the chunk against the
  pre-shrink expert-cache estimate, the repl's recheck against the written cache then failed the
  borrow fit, and prompts fell through to verify windows at decode speed (~140 tok/s on a long
  prompt). The repl now halves the chunk until the borrowed arena fits beside a real decode cache.
- **Routed experts in prefill are tensor-core GEMMs.** The qwen35moe chunk path multiplied its
  experts with a decode-shaped grouped kernel that re-dequantizes every weight for every token.
  It now dequantizes each expert once to FP16 and runs cuBLAS FP16 GEMMs per expert in tiles (the
  generic Prefill's arithmetic), keeping the ping-pong PCIe staging and resident-slot reads.
  Expert compute measures ~4.8x faster at the qwen35moe shapes; `MNTQ_QM_PREFILL_GEMM=0` restores
  the grouped kernel for A/B. Long-prompt prefill in serve goes from ~140 to ~580 tok/s on an
  RTX 3070 (8 GB), and one-shot reads measure ~640 tok/s at a 2048 chunk.
- **MTP draft prefill no longer faults across serve prompt segments.** The device-input graph
  path dies on the second segment of a long prompt (after the borrowed arena is refilled between
  segments); the plain-architecture drafter now takes the per-group-sync loop there, at the same
  speed (~70 ms over 8k tokens). One-shot runs keep the graph path.

`VERSION` is 2.1.1 in the main tree and both portable packages; the `MNTQ-BUILD.json` version fields are synced.
Both portable binaries were rebuilt from this tree and embed 2.1.1; `release\_zip_verify.py` confirmed it. The
portable packages ship no `models_cfg` - no model configs or expert packs included; models are added on first
start.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `60A1EA1141A2ADC96DCA0A95E0080F0B6B0006596B8D971C391731CB025AA9D4` |
| `Mantiq-Portable-CUDA.zip` | `4BA3DBB2A0C33751331681FB902457C16E9BB605B7C741E52B76D4B5ECA9A5E1` |

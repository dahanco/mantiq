## Mantiq 2.2.1 - Faster prefill and decode: cuBLAS prompt attention, split GDN norm, timing-chosen verify window

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (q4_lite: Qwen4-35B-A3B and qwen35moe/Qwopus, sm_75/86/90 SASS + PTX for Blackwell) + bundled trimmed `llama-server.exe` (b13171) | NVIDIA, compute capability 7.5+ |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` (native qwen4exp, MTP drafting) + `llama/llama-server.exe` lane | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |

## What changed since 2.2.0

- **Prompt processing (Qwen3.5/3.6-35B-A3B packs) is faster, most at long prompts.** The batched full-attention half
  now runs the whole chunk's queries together: K/V rows from the paged FP16 pool in 1,024-row blocks, scores as
  FP16-in/FP32-out cuBLAS GEMMs (one per KV head, 256-token query tiles), online softmax with rescaling between blocks
  and P.V as a second GEMM. The GDN output norm runs in its own launch over 32-wide column blocks instead of inside
  the recurrence (same arithmetic in the same order - bit-identical). Measured on RTX 3070 8 GB, Qwopus3.6 35B-A3B
  Q4_K_M: 4K prompt 704 -> 782 tok/s (+11%), 16K prompt 610 -> 745 tok/s (+22%; attention alone). Old kernels stay
  behind `MNTQ_QSA_PREFILL_TC=0`, `MNTQ_QSA_PREFILL_PV=0` and `MNTQ_GDN_SPLIT=0`.
- **Decode with MTP windows is faster: whole vs split-halves verify window chosen by timing.** A verify window can run
  its tokens as one call ("whole": the card and the CPU pool take turns at every layer; the layer's weights are read
  once) or in two token halves ("halves": the card works on one half's layer while the CPU computes the other's
  experts; the layer is read twice). Which is faster depends on the card, the CPU and how much of a token is left to
  the CPU, so the engine now times both per window width - three windows each, takes the faster and re-times the other
  every 32nd window. Measured with MTP drafting (temperature 0.7, seed fixed, all arms token-identical):
  Qwopus3.6 35B-A3B Q4_K_M on the RTX 3070 8 GB box 70.9-72.6 -> **81.2-82.1 tok/s (+13-15%)**;
  Qwen4-35B-A3B UD-IQ1_S 52.7-53.9 -> **65.0-65.1 tok/s (+21-24%)**. `--spec-split` forces halves (the old fixed
  arm), `--no-spec-split` forces whole; `STRATA_WINDOW_SPLIT_DEBUG=1` logs the choices and the CLI prints a
  `window split` summary line. Greedy decode (single-token windows) is unchanged.
- **Qwen4 prefill is unchanged** (it already had its tensor-core sparse prompt attention and split-column GDN
  recurrence); its decode gains from the verify-window timing above. Both changes are written up in
  `docs/UPSTREAM_PORTS.md`.
- **Fixes:** the new kernels interpret FP16 bit patterns with `__ushort_as_half` / integer half-word stores rather
  than numeric `uint16_t` conversions, and the per-width graphs for both window modes are kept side by side so
  switching modes between windows costs nothing.

`VERSION` is 2.2.1 in the main tree and both portable packages; the `MNTQ-BUILD.json` version fields are synced.
Both portable binaries were rebuilt from this tree and embed 2.2.1; `release\_zip_verify.py` confirmed it. The
portable packages ship no `models_cfg` - no model configs or expert packs included; models are added on first
start.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `9D425F186B3083C388B592769FD87D557EF2E8CDFC6548A958E384256D38EE38` |
| `Mantiq-Portable-CUDA.zip` | `00E88051959C307FD04EA3EFDCDA30788D5EFFA70C6753A79702E309A1BAF673` |

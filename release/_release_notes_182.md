## Mantiq 1.8.2 — local sync build

Version bump plus the engine work landed since 1.8.0.

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` | NVIDIA, compute capability 7.5+ |

## What changed since 1.8.0

- **Interleaved multi-column MMVQ** (`MNTQ_MMVQ_IL`, default on). The verify window's Q8_1 activations are
  copied once into an interleaved layout, so a K-quant / IQ4_XS weight block is decoded once for 2-8 columns
  instead of once per column. `mmvq_il_parity` reports 0 bits different for the Q8_1 copy and for every width
  2-8 of Q2_K..Q6_K and IQ4_XS. Measured B-A-B on RTX 3070 / Qwopus 35B A3B: decode **+3.2% / +6.8%**,
  prefill **+1.0% / +2.8%**, identical output. `MNTQ_MMVQ_IL=0` restores the old kernels and arena size.
- **B6 MMVQ rows** (`MNTQ_B6_MMVQ_ROWS`, opt-in, default off). Each column's activation is reused across
  output rows; bit-exact. Within noise on this model (2-token verify windows), kept as a knob for denser
  cards / wider draft windows.
- **Fast Mode** (`MNTQ_SHADOW`, opt-in, **lossy**). `tools/shadow_pack.py` builds a Q2_K sidecar of the routed
  experts; the engine reads those blobs through the normal pinned-RAM + VRAM tiering. Measured **+38.5% /
  +32.7%** decode on the shadow bytes with token-identical greedy output on the test prompt. Expert weight error
  is real (cosine 0.952, rel. RMSE 0.319), so it stays opt-in.
- **Prefill memory knobs**: `MNTQ_QM_PREFILL_HEADROOM_MIB` and `MNTQ_QM_PREFILL_MIN_SLOTS`. On 8 GB they unlock
  a 4096-token chunk: 25.32 s / **209.76 tok/s** vs 32.81 s / 161.87 tok/s at chunk 256, identical output.
- **Dense-model lane**: `mntq.py --add-dense-model <gguf>` adds a dense GGUF as a separate llama-server lane
  (with MTP speculation when `mtp-*.gguf` sits beside it) without touching any MoE config, pack or profile.
- **Small-GPU setup tiers**: adding a model on a pre-Volta (<compute 7.0) or <6 GB card now writes conservative
  cache/context/prefill settings automatically (M5000 sm_52 and 4 GB cards included).
- **Maxwell (sm_50) CUDA fallbacks**: `__dp4a` and half2 helpers for compute capability < 6.0, and the CMake
  arch floor accepts 5.0. Not benchmarked on Maxwell hardware; 7.5+ builds are unchanged.

Quality: the interleaved and B6 paths are bit-exact against the existing multi-column kernels; the 1.8.2 A/B
runs above produced identical output hashes. Fast Mode is the only lossy option and remains opt-in.

`VERSION` is 1.8.2 in the main tree and both portable packages; the `MNTQ-BUILD.json` version fields are synced.
Both portable binaries were rebuilt from this tree and embed 1.8.2; `release\_zip_verify.py` confirmed it.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `F096A15CE2B3937F7E9CF167205C2A4708FA2AB856EB7831218A2C14B3DCFCEF` |
| `Mantiq-Portable-CUDA.zip` | `8EDA853133969646B1FFA2DA03036009B604C6CB0BF007CA288CBCEC986F5E5A` |

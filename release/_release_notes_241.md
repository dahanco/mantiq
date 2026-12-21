## Mantiq 2.4.1 - sm_86 engine tuning ported from upstream Strata

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (q4_lite: Qwen4-35B-A3B and qwen35moe/Qwopus, sm_75/86/90 SASS + PTX for Blackwell) + shipped `build-vision/mntq-vision.exe` image encoder + bundled trimmed `llama-server.exe` (b13171) | NVIDIA, compute capability 7.5+ |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` (native qwen4exp, MTP drafting, pictures through the CPU image encoder `mntq-vision`) + `llama/llama-server.exe` lane | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |

## What changed since 2.4.0

- **Faster prompt reads on 8 GB cards (opt-in).** With `STRATA_RTX30_Q4=1`, a `--prefill 4096` request reads as
  one 4608-token chunk at a narrower streamed-expert ring instead of two 2048 chunks: measured +12-15% prefill
  on an RTX 3070, decode unchanged, output identical at a fixed expert cache.
- **Bit-exact sm_86 defaults.** Upstream Strata's per-architecture bitwise switch set is now on by default on
  sm_86 cards: the Daily decode-attention pair (pre75 chunk + merge v2) and register-resident QSA block scores
  (both measured output-identical; prefill +5%), plus the exact one-token CPU rows on the contiguous-expert
  path for IQ3 types. `STRATA_SM86_PERF=0` turns the set off; each switch also keeps its own `=0`.
- **EV-sized speculation (opt-in).** `STRATA_RTX30_EV=1` (with `STRATA_RTX30_Q4=1`) sizes MTP verify windows
  by calibrated expected tokens per millisecond instead of offering every draft: measured +30% decode on an
  RTX 3070 MTP bench (420 offered drafts and 115 accepted became 114 offered and 112 accepted; output
  identical). DFlash2 stays on `--draft-conf` - the selector measured slower than the tuned cut there.
- **Opt-in extras, off by default:** sm_86 interleaved-MMVQ row tables (`STRATA_RTX30_Q4=1`, bit-exact,
  ~noise on a 3070), `STRATA_ADAPT_LAG=2` deterministic adaptive-tier commits, and the cuBLASLt INT8-TC dense
  prefill (`STRATA_RTX30_Q4_PF_EXP=1`, reduced precision - measured <=2% prefill here, so it is not defaulted).

`VERSION` is 2.4.1 in the main tree and both portable packages; the `MNTQ-BUILD.json` version fields are synced.
Both portable binaries were rebuilt from this tree and embed 2.4.1; `release\_zip_verify.py` confirmed the embedded
version, the package structure and the hashes below. The portable packages ship no `models_cfg` - no model configs
or expert packs included; models are added on first start.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `B5CC1471D0CD44EC40932ACE8DD0CE9AB6BFA74A0BC245BF9AE2F133120D6E90` |
| `Mantiq-Portable-CUDA.zip` | `1307E23CBB5E492E6C2D7D0014E7F8E2792A2E66BE55877474BE526DBFB044A2` |

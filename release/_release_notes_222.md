## Mantiq 2.2.2 - Hardening: untrusted-input bounds, crash and leak fixes across the engine and server

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (q4_lite: Qwen4-35B-A3B and qwen35moe/Qwopus, sm_75/86/90 SASS + PTX for Blackwell) + bundled trimmed `llama-server.exe` (b13171) | NVIDIA, compute capability 7.5+ |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` (native qwen4exp, MTP drafting) + `llama/llama-server.exe` lane | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |

## What changed since 2.2.1

No arithmetic changed: 2.2.2 is a robustness release. The engine's and server's handling of untrusted files,
requests and child processes is tightened, and a set of crash, leak and lifetime bugs found in an audit are fixed.
Measured decode and prefill are unchanged.

- **Untrusted GGUF packs cannot read out of bounds.** The pack reader validates tensor offsets and byte ranges
  against the file they claim to come from, caps the declared metadata/tensor counts to what the file can hold,
  bounds every string and array read to the file, and rejects oversized dimensions - a truncated or hostile pack
  now fails with a message instead of reading past its mapping. The DS4 loader additionally reconciles `engram.bin`'s
  layer count with the layer ids `ds4.txt` lists, and requires every engram header field to be positive.
- **Server request handling.** The vision encoder's start is bounded (a hung encoder no longer blocks the worker
  forever), the image fetch refuses non-public addresses (SSRF) including across redirects, a failed response write
  no longer drops the connection silently, and a stalled download no longer deadlocks on a full stderr pipe.
- **Lifetime and leak fixes.** The expert-pool dispatch no longer overflows a fixed stack array on a wide top-k
  batch; the native-embed, captured-graph, MM3 scratch/cuBLAS and GLM-pos paths release what they hold on their
  error branches; and the sampling/vision paths bound their geometry against integer overflow.
- **The Metal sampler and GLM path** (`src/metal/`) carry the matching fixes; the portable packages are Windows
  CUDA and CPU, so this only affects the macOS Metal build.

`VERSION` is 2.2.2 in the main tree and both portable packages; the `MNTQ-BUILD.json` version fields are synced.
Both portable binaries are rebuilt from this tree and embed 2.2.2; `release\_zip_verify.py` confirms it. The
portable packages ship no `models_cfg` - no model configs or expert packs included; models are added on first
start.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `FA79E3E0BA99C5E22D43F370A9203F9BCE11E757CA5B585AE67C65E36EEDCA7D` |
| `Mantiq-Portable-CUDA.zip` | `E6F6AB4955E3190A11CFE028F144E39B792941B2907DDA69E5D4A8C900F0EA0A` |

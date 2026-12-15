## Mantiq 2.1.2 - skip thinking, proper maths, RTL answers in the dashboard

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (q4_lite: Qwen4-35B-A3B and qwen35moe/Qwopus, sm_75/86/90 SASS + PTX for Blackwell) + bundled trimmed `llama-server.exe` (b13171) | NVIDIA, compute capability 7.5+ |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` (native qwen4exp, MTP drafting) + `llama/llama-server.exe` lane | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |

## What changed since 2.1.1

- **Skip thinking, from the dashboard.** While the model is thinking, a *Skip thinking* button on the
  live thinking block (Esc does the same) closes the thinking at its next sentence or line end and the
  answer follows in the same stream (`POST /v1/strata/escape-thinking`) - everything thought so far
  stays in context. Esc again, or once the answer has started, still stops the answer.
- **Maths typesets properly.** Answers now render `$…$` / `$$…$$` with vendored KaTeX (fractions,
  roots, `\boxed`, matrices, super/subscripts), instead of printing raw LaTeX. A small built-in subset
  renderer remains as fallback and covers a still-streaming, unclosed display equation without
  flashing KaTeX's error colour; prices like "$5 and $10" and code spans are left alone.
- **RTL answers read right-to-left.** Arabic, Hebrew and other RTL text is detected per block
  (`dir="auto"`) and aligned right - paragraphs, headings, lists, quotes and table cells - while code
  and maths stay left-to-right, even mixed within one answer.
- **MTP drafter experts sized from the pack's own router**, not the canonical geometry, so pruned or
  resized packs draft with the expert table they actually carry.

`VERSION` is 2.1.2 in the main tree and both portable packages; the `MNTQ-BUILD.json` version fields are synced.
Both portable binaries were rebuilt from this tree and embed 2.1.2; `release\_zip_verify.py` confirmed it. The
portable packages ship no `models_cfg` - no model configs or expert packs included; models are added on first
start.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `BE873BBA298CAE2E3C8A07F11CE8C4B75FA1D13E24BB0762B1CE47F10744ADAA` |
| `Mantiq-Portable-CUDA.zip` | `8D7BD85B2CFFFD865E06F00AD0B95680BA668849E53D204069BB28F92A681E41` |

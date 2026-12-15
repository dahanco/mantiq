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
  resized packs draft with the expert table they actually carry. On the plain qwen35moe path the loader
  also reads `experts.txt` as the `n_embd`/`n_ff` its packer writes (it previously took the embedding
  width for the expert count, so every qwen35moe/Qwopus pack failed to start).

`VERSION` is 2.1.2 in the main tree and both portable packages; the `MNTQ-BUILD.json` version fields are synced.
Both portable binaries were rebuilt from this tree and embed 2.1.2; `release\_zip_verify.py` confirmed it. The
portable packages ship no `models_cfg` - no model configs or expert packs included; models are added on first
start.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `9E6C747CFFEBB17BE7FB9E96113616DDCC7F5ACD708AF7BA44BE6C1C2903EBD7` |
| `Mantiq-Portable-CUDA.zip` | `92FBE1AF20C304A004AAF6187AEB9C88B5CE97DE5B0975D3D9499F6FC32C1877` |

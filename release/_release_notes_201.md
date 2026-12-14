## Mantiq 2.0.1 - `--no-ple` GGUF handling, and dashboard chats kept between starts

Two self-contained builds. Extract, then run `START-MNTQ.bat`.

| Build | Engine | Runs on |
| --- | --- | --- |
| `Mantiq-Portable-CUDA.zip` | `build/mntq.exe` (q4_lite: Qwen4-35B-A3B and qwen35moe/Qwopus, sm_75/86/90 SASS + PTX for Blackwell) + bundled trimmed `llama-server.exe` (b13171) | NVIDIA, compute capability 7.5+ |
| `Mantiq-Portable-CPU.zip` | `build-cpu/mntq-cpu.exe` (native qwen4exp, MTP drafting) + `llama/llama-server.exe` lane | any x86-64 PC with AVX2 (BMI2 disabled), static CRT |

## What changed since 2.0.0

- **`--no-ple` / `--no-nextn` GGUFs are handled end to end** (the Yanyun233 v4/v4.2 mixed-precision
  releases: a 40-block trunk with no `per_layer_token_embd.weight` and no in-file NextN block). Adding such
  a model now:
  - borrows the PLE table from a sibling GGUF whose table the lane's engine can actually read - the native
    CUDA/HIP engine only reads IQ4_NL/Q8_0/BF16 rows, so a sibling model's Q5_0/Q4_0 table (previously
    borrowed blindly, then refused at start) is skipped; the ggml lanes keep accepting any quantized type.
    A candidate must also fit the model's PLE geometry (head dim, row count, head offsets/vocab sizes), a
    dedicated `*PLE*.gguf` sidecar outranks unrelated models, and when no usable table exists beside the
    model the add fails with the download instruction instead of writing a config that crashes later.
    The engine's own donor search learned the same rules and now also triggers when `--ple-gguf` points
    at a table in an unreadable encoding.
  - builds the MTP drafter from the standalone `mtp-*.gguf` sidecar beside the model (validated by
    architecture, embedding length, expert count and the draft block's own tensors; a whole model file
    with MTP merely in its name is not mistaken for it), on every lane.
  - heals configs written by earlier versions on re-add: a `--ple-gguf` pointing at an unreadable donor
    is repointed, and a missing MTP drafter folder is built from the in-file block or the sidecar.
- **The dashboard keeps its chats between starts.** The browser window now runs on Mantiq's own stable
  profile (`%LOCALAPPDATA%\Mantiq\dashboard-profiles\<chrome|edge>` on Windows; `MNTQ_DASHBOARD_PROFILE`
  overrides it) instead of a fresh throwaway temp profile every start, whose IndexedDB took the chat list
  with it. The page is still served `no-store` and its scripts/styles `no-cache`, so every start reads
  them fresh from the server. On the first start with the stable profile, the chats are carried over from
  the newest throwaway profile automatically. `MNTQ_FRESH_BROWSER=1` restores the old throwaway profile
  for one start. Chats remain per origin (per port), as before.

`VERSION` is 2.0.1 in the main tree and both portable packages; the `MNTQ-BUILD.json` version fields are synced.
Both portable binaries were rebuilt from this tree and embed 2.0.1; `release\_zip_verify.py` confirmed it. The
portable packages ship no `models_cfg` - no model configs or expert packs included; models are added on first
start.

| File | SHA-256 |
| --- | --- |
| `Mantiq-Portable-CPU.zip` | `8A1220126E966D75F10213736CBF90A9FCFEC9EF19AF823B1F180BCE0D2381AC` |
| `Mantiq-Portable-CUDA.zip` | `50C820F4F3686F687EFB9CD8BABBE06636173B71E802B3B22A00366CA94718FF` |

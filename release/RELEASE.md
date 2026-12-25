# Mantiq release checklist

The scripts in this directory are the exact ones used to build the 1.8.2 portable packages. They are kept in git so
the release is reviewable. They currently assume the checkout is `C:\tmp3\project-mantiq`, the portable Python runtime
is `C:\tmp3\portable-runtime\python`, and the output tree is `C:\tmp3\dist`; change those three paths at the top of the
scripts if the checkout moves.

## Steps

1. Set `VERSION` and commit it. Both `CMakeLists.txt` and the build stamps read that file.
2. `release\build_release_230.bat` (or the matching version script) - configures and builds the q4_lite CUDA
   engine into `build\mntq.exe` (the one CUDA engine: Qwen4 and qwen35moe alike) and
   `build-cpu-portable\Release\mntq-cpu.exe`, both with `STRATA_PORTABLE=ON` (`/MT`).
2b. `set STRATA_PORTABLE=1 && python mntq.py --build-vision --rebuild --yes --no-start` - builds the CUDA
   vision encoder `build-vision\bin\mntq-vision.exe` (llama.cpp's mtmd + glm5next) with the same `/MT`, no-OpenMP
   settings as the engine, so `pack-portable-qwen4.ps1` can ship it: a download with no llama.cpp source must not
   compile or fetch the encoder.  Without `STRATA_PORTABLE` the encoder links the VC++ runtime and OpenMP, which a
   target PC may not have.
3. `powershell -File release\pack-portable-cpu.ps1` and `...\pack-portable-qwen4.ps1` - copy sources, engines, and
   the portable Python into `C:\tmp3\dist\Mantiq-Portable-CPU` and `...\Mantiq-Portable-CUDA` and write the
   `MNTQ-BUILD.json` stamps.  `pack-portable-qwen4.ps1` builds the one CUDA tree: `build\mntq.exe` (q4_lite), plus
   the prebuilt vision encoder `build-vision\bin\mntq-vision.exe` and its stamp (step 2b).
4. `powershell -File release\_repack.ps1` (CPU) and `...\_repack_qwen4.ps1` (CUDA) - zip both trees and write
   LF-terminated `.sha256` sidecars.
5. `python release\_zip_verify.py` - check structure, VERSION, embedded engine version, and hash.
6. Re-run `decode_mntq.ps1 -Exe ...\build-cuda\Release\mntq.exe` and the 5-turn prompt-cache harness against the
   shipping binary. Confirm the output hash `02039B7067E348731EC4A6B9A29B10D0CC3EBC725693DC80A93DE29AA1D9BB49`,
   chunk 4096, arena 1936 MiB, and that each turn after the first reuses the cached prefix.
7. Fill the hashes in `release\_release_notes_230.md`, tag `v2.3.0`, push, and create the GitHub release with both
   zips and both sidecars.

## Notes

- The CUDA zip contains sm_75/86/90/120 SASS (plus sm_100 PTX, JIT-compiled on datacenter Blackwell); it does not run on compute capability 7.0/7.2 cards.
- The CPU zip is AVX2-only; BMI2 is disabled for the portable build because ggml has no runtime dispatch for it.
- No Vulkan package is produced by these scripts. The published Vulkan zip is an older 1.6.2 experiment.

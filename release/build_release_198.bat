@echo off
rem Rebuild all three portable release binaries for Mantiq 1.9.8 (CUDA canonical + q4lite + CPU).
rem STRATA_PORTABLE=ON for all: the packages ship a statically linked MSVC runtime (/MT).
rem VERSION comes from the VERSION file (1.9.8); each configure below re-reads it.
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 ( echo vcvars64 failed & exit /b 1 )
set "CMAKE=C:\Program Files\CMake\bin\cmake.exe"
set "SRC=C:\tmp3\project-mantiq"
set "LLAMA=%SRC%\third_party\llama.cpp"

echo === [1/4] CUDA canonical configure (portable /MT, archs 75/86/90-real + 100-virtual) ===
"%CMAKE%" -S "%SRC%" -B "%SRC%\build-cuda" -G "Visual Studio 17 2022" -A x64 ^
  "-DCMAKE_CUDA_ARCHITECTURES=75-real;86-real;90-real;100-virtual" ^
  -DCMAKE_CUDA_COMPILER="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\nvcc.exe" ^
  -DCUDAToolkit_ROOT="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4" ^
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_GGML_DIR="%LLAMA%"
if errorlevel 1 ( echo CUDA configure failed & exit /b 1 )

echo === [2/4] CUDA canonical build (target mntq, Release) ===
"%CMAKE%" --build "%SRC%\build-cuda" --target mntq --config Release --parallel 8
if errorlevel 1 ( echo CUDA build failed & exit /b 1 )

echo === [3/4] Qwen4 q4lite portable (build-q4lite-portable.bat: configure + build) ===
call "%SRC%\build-q4lite-portable.bat"
if errorlevel 1 ( echo q4lite build failed & exit /b 1 )

echo === [4/4] CPU portable (build-cpu.bat: configure + build) ===
call "%SRC%\build-cpu.bat"
if errorlevel 1 ( echo CPU build failed & exit /b 1 )

echo === DONE ===

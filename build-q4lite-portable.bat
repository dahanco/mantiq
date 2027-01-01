@echo off
rem Portable q4_lite engine (Qwen4-35B-A3B and qwen35moe): 3 SASS + 1 PTX CUDA archs (compressed fatbin), /MT, for the portable package.
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 ( echo vcvars64 failed & exit /b 1 )

"C:\Program Files\CMake\bin\cmake.EXE" -G Ninja -DCMAKE_MAKE_PROGRAM="C:\Users\doko\AppData\Local\Programs\Python\Python312\Scripts\ninja.exe" -S C:\tmp4\mantiq -B C:\tmp4\mantiq\build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=75-real;86-real;90-real;120-real;100-virtual" -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PORTABLE=ON "-DCMAKE_CUDA_COMPILER=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\nvcc.EXE" "-DCUDAToolkit_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5" -DSTRATA_GGML_DIR=C:\tmp4\mantiq\third_party\llama.cpp "-DCMAKE_CXX_FLAGS=/DMNTQ_GEOM_Q4_LITE=1" "-DCMAKE_CUDA_FLAGS=-DMNTQ_GEOM_Q4_LITE=1" || exit /b 3

"C:\Program Files\CMake\bin\cmake.EXE" --build C:\tmp4\mantiq\build --target mntq --parallel 7 || exit /b 4

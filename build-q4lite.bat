@echo off
rem q4_lite build (Qwen4-35B-A3B and qwen35moe, which share its baked dimensions): the q4_lite geometry.
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 ( echo vcvars64 failed & exit /b 1 )

"C:\Program Files\CMake\bin\cmake.EXE" -G Ninja -DCMAKE_MAKE_PROGRAM=C:\tmp3\project-mantiq\.venv\Scripts\ninja.exe -S C:\tmp3\project-mantiq -B C:\tmp3\project-mantiq\build-q4lite -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF "-DCMAKE_CUDA_COMPILER=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\nvcc.EXE" "-DCUDAToolkit_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4" -DSTRATA_GGML_DIR=C:\tmp3\project-mantiq\third_party\llama.cpp "-DCMAKE_CXX_FLAGS=/DMNTQ_GEOM_Q4_LITE=1" "-DCMAKE_CUDA_FLAGS=-DMNTQ_GEOM_Q4_LITE=1" || exit /b 3

"C:\Program Files\CMake\bin\cmake.EXE" --build C:\tmp3\project-mantiq\build-q4lite --target mntq --parallel 7 && exit /b 0

echo   (the build stopped - trying once more)
"C:\Program Files\CMake\bin\cmake.EXE" --build C:\tmp3\project-mantiq\build-q4lite --target mntq --parallel 7 || exit /b 4

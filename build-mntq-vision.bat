@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
"C:\Program Files\CMake\bin\cmake.exe" -G Ninja -DCMAKE_MAKE_PROGRAM="C:\Users\doko\AppData\Local\Programs\Python\Python312\Scripts\ninja.exe" -S C:\tmp4\mantiq\tools\vision -B C:\tmp4\mantiq\build-vision -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=C:\tmp4\mantiq\third_party\llama.cpp -DSTRATA_PORTABLE=ON -DSTRATA_VISION_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=75;86;90;100;120" "-DCMAKE_CUDA_COMPILER=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\nvcc.exe" "-DCUDAToolkit_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5" || exit /b 3
"C:\Program Files\CMake\bin\cmake.exe" --build C:\tmp4\mantiq\build-vision --target mntq-vision --parallel 7 && exit /b 0
echo   (the build stopped - trying it once more: it continues where it stopped)
"C:\Program Files\CMake\bin\cmake.exe" --build C:\tmp4\mantiq\build-vision --target mntq-vision --parallel 7 || exit /b 4

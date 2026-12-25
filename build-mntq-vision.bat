@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
C:\tmp3\project-mantiq\.venv\Scripts\cmake.exe -G Ninja -DCMAKE_MAKE_PROGRAM=C:\tmp3\project-mantiq\.venv\Scripts\ninja.exe -S C:\tmp3\project-mantiq\tools\vision -B C:\tmp3\project-mantiq\build-vision -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=C:\tmp3\project-mantiq\third_party\llama.cpp -DSTRATA_PORTABLE=ON -DSTRATA_VISION_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=75;86;90;100;120" "-DCMAKE_CUDA_COMPILER=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\nvcc.exe" "-DCUDAToolkit_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4" || exit /b 3
C:\tmp3\project-mantiq\.venv\Scripts\cmake.exe --build C:\tmp3\project-mantiq\build-vision --target mntq-vision --parallel 7 && exit /b 0
echo   (the build stopped - trying it once more: it continues where it stopped)
C:\tmp3\project-mantiq\.venv\Scripts\cmake.exe --build C:\tmp3\project-mantiq\build-vision --target mntq-vision --parallel 7 || exit /b 4

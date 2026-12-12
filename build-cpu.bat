@echo off
rem CPU engine (portable /MT), VERSION from the VERSION file.
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 ( echo vcvars64 failed & exit /b 1 )
set "SRC=C:\tmp3\project-mantiq"
"C:\Program Files\CMake\bin\cmake.EXE" -S "%SRC%" -B "%SRC%\build-cpu-portable" -G "Visual Studio 17 2022" -A x64 -DMNTQ_ENABLE_CPU=ON -DMNTQ_CPU_PORTABLE=ON -DSTRATA_PORTABLE=ON -DMNTQ_GGML_DIR="%SRC%\third_party\llama.cpp" || exit /b 3
"C:\Program Files\CMake\bin\cmake.EXE" --build "%SRC%\build-cpu-portable" --target mntq-cpu --config Release --parallel 16 || exit /b 4

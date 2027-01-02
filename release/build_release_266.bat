@echo off
rem Rebuild both portable release binaries for Mantiq 2.6.6 (CUDA q4lite single exe + CPU).
rem STRATA_PORTABLE=ON for both: the packages ship a statically linked MSVC runtime (/MT).
rem VERSION comes from the VERSION file (2.6.6); each configure below re-reads it.
rem build/ is the q4_lite build folder: the one CUDA engine serves Qwen4 and qwen35moe alike.
rem The CUDA fatbin carries sm_75/86/90/120 SASS (native Blackwell included) + sm_100 PTX
rem (build-q4lite-portable.bat); the vision encoder likewise (build-mntq-vision.bat, archs
rem 75/86/90/100/120). pack-portable-qwen4.ps1 places mntq-vision.exe beside mntq.exe in
rem build\ (the unified layout: one CUDA 13.5 DLL set serves both) plus the vision stub.
rem The main sm_86 build (build-mntq.bat) is rebuilt LAST, after packing, since it
rem reconfigures build\.
setlocal
set "SRC=C:\tmp4\mantiq"
rem each sub-bat gets its own cmd process: repeated vcvars64 calls in one environment double PATH/INCLUDE/LIB
rem until Windows refuses the next command line ("The input line is too long")

echo === [1/3] CUDA q4lite portable (build-q4lite-portable.bat: configure + build into build\) ===
cmd /c "%SRC%\build-q4lite-portable.bat"
if errorlevel 1 ( echo q4lite build failed & exit /b 1 )

echo === [2/3] Vision encoder fatbin (build-mntq-vision.bat: build-vision\bin\mntq-vision.exe) ===
cmd /c "%SRC%\build-mntq-vision.bat"
if errorlevel 1 ( echo vision build failed & exit /b 1 )

echo === [3/3] CPU portable (build-cpu.bat: configure + build) ===
cmd /c "%SRC%\build-cpu.bat"
if errorlevel 1 ( echo CPU build failed & exit /b 1 )

echo === DONE ===

@echo off
rem Rebuild both portable release binaries for Mantiq 2.4.2 (CUDA q4lite single exe + CPU).
rem STRATA_PORTABLE=ON for both: the packages ship a statically linked MSVC runtime (/MT).
rem VERSION comes from the VERSION file (2.4.2); each configure below re-reads it.
rem build/ is the q4_lite build folder: the one CUDA engine serves Qwen4 and qwen35moe alike.
rem The main sm_86 build (build-mntq.bat) is rebuilt LAST, after packing, since it reconfigures build\.
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 ( echo vcvars64 failed & exit /b 1 )
set "SRC=C:\tmp3\project-mantiq"

echo === [1/2] CUDA q4lite portable (build-q4lite-portable.bat: configure + build into build\) ===
call "%SRC%\build-q4lite-portable.bat"
if errorlevel 1 ( echo q4lite build failed & exit /b 1 )

echo === [2/2] CPU portable (build-cpu.bat: configure + build) ===
call "%SRC%\build-cpu.bat"
if errorlevel 1 ( echo CPU build failed & exit /b 1 )

echo === DONE ===

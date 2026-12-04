@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set PATH=;%PATH%
cd /d C:\strata\src
if not exist ..\bld-vision\build.ninja cmake -S terminal\tools\vision -B ..\bld-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF || exit /b 1
cmake --build ..\bld-vision --target strata-vision -j 8

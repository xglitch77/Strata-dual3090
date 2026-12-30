@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
rem ninja must be on PATH (winget install Ninja-build.Ninja, or pip install ninja)
if not defined STRATA_ROOT set STRATA_ROOT=C:\strata
cd /d %STRATA_ROOT%\src
if not exist ..\bld-vision-cuda\build.ninja cmake -S terminal\tools\vision -B ..\bld-vision-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_PORTABLE=OFF -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3/bin/nvcc.exe" || exit /b 1
cmake --build ..\bld-vision-cuda --target strata-vision -j 8

@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
rem ninja must be on PATH (winget install Ninja-build.Ninja, or pip install ninja)
if not defined STRATA_ROOT set STRATA_ROOT=C:\strata
cd /d %STRATA_ROOT%\src
if not exist ..\bld-split\build.ninja cmake -S engine -B ..\bld-split -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_BUILD_SPLIT=ON -DSTRATA_SPLIT_Q4=ON -DSTRATA_SPLIT_DF2=OFF -DSTRATA_SPLIT_ARCH=86 -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3/bin/nvcc.exe" || exit /b 1
cmake --build ..\bld-split --target strata-split-2 -j 8 -- -k 0

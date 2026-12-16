@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
rem ninja must be on PATH (winget install Ninja-build.Ninja, or pip install ninja)
if not defined STRATA_ROOT set STRATA_ROOT=C:\strata
cd /d %STRATA_ROOT%\src
cmake -S engine -B ..\bld-main -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3/bin/nvcc.exe" || exit /b 1
cmake --build ..\bld-main --target strata -j 10

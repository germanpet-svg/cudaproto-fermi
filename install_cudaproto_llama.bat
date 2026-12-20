@echo off
REM CUDAPROTO
REM Copyright 2026 German Peña (germanpet)
REM SPDX-License-Identifier: Apache-2.0

setlocal
cd /d "%~dp0"

for /f "delims=" %%i in ('where llama-cli.exe 2^>nul') do set "LLAMA_CLI=%%i"
if not defined LLAMA_CLI (
    echo ERROR: llama-cli.exe not found in PATH.
    exit /b 1
)
for %%D in ("%LLAMA_CLI%") do set "LLAMA_DIR=%%~dpD"

if not exist build\mycuda.dll (
    echo ERROR: build\mycuda.dll not found. Run build_mingw.bat norun first.
    exit /b 1
)

cmake -S llama.cpp -B llama.cpp\build-cudaproto-dl -G Ninja ^
    -DGGML_CUDAPROTO=ON ^
    -DGGML_CPU=OFF ^
    -DGGML_CUDA=OFF ^
    -DGGML_VULKAN=OFF ^
    -DGGML_OPENCL=OFF ^
    -DGGML_BACKEND_DL=ON ^
    -DBUILD_SHARED_LIBS=ON ^
    -DGGML_NATIVE=OFF ^
    -DLLAMA_CURL=OFF ^
    -DGGML_BUILD_TESTS=OFF ^
    -DGGML_BUILD_EXAMPLES=OFF ^
    -DCMAKE_CXX_FLAGS="-static-libstdc++ -static-libgcc" ^
    -DCMAKE_C_FLAGS="-static-libgcc" || exit /b 1

cmake --build llama.cpp\build-cudaproto-dl --target ggml-cudaproto -j 4 || exit /b 1

copy /y llama.cpp\build-cudaproto-dl\bin\ggml-cudaproto.dll "%LLAMA_DIR%\ggml-cuda.dll" >nul || exit /b 1
copy /y build\mycuda.dll "%LLAMA_DIR%\mycuda.dll" >nul || exit /b 1

echo.
echo Installed CUDAPROTO backend as ggml-cuda.dll next to llama-cli.exe.
echo CUDAPROTO is opt-in. Enable it only for explicit CUDA runs:
echo   set GGML_CUDAPROTO_ENABLE=1
echo Use the CPU fallback for SmolLM2:
echo   llama-cli.exe -m SmolLM2-135M-Instruct-Q4_0.gguf -dev CUDAPROTO -ngl 0 -ot "token_embd.weight=CPU" -nkvo -p "Hello" -n 20 --temp 0

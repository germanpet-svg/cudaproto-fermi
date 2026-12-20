@echo off
REM CUDAPROTO
REM Copyright 2026 German Peña (germanpet)
REM SPDX-License-Identifier: Apache-2.0

setlocal
cd /d "%~dp0"

if not exist build\mycuda.dll (
    echo ERROR: build\mycuda.dll not found. Run build_mingw.bat norun first.
    exit /b 1
)

cmake -S llama.cpp -B llama.cpp\build-cudaproto -G Ninja ^
    -DGGML_CUDAPROTO=ON ^
    -DGGML_CUDA=OFF ^
    -DGGML_VULKAN=OFF ^
    -DGGML_OPENCL=OFF ^
    -DGGML_BACKEND_DL=OFF ^
    -DBUILD_SHARED_LIBS=OFF ^
    -DGGML_NATIVE=OFF ^
    -DLLAMA_CURL=OFF ^
    -DGGML_BUILD_TESTS=OFF ^
    -DGGML_BUILD_EXAMPLES=OFF || exit /b 1

cmake --build llama.cpp\build-cudaproto --target llama-cli -j 4 || exit /b 1
copy /y build\mycuda.dll llama.cpp\build-cudaproto\bin\mycuda.dll >nul || exit /b 1

echo.
echo Built llama.cpp\build-cudaproto\bin\llama-cli.exe with CUDAPROTO.
echo Run:
echo   llama.cpp\build-cudaproto\bin\llama-cli.exe --list-devices
echo   set GGML_CUDAPROTO_ENABLE=1
echo   llama.cpp\build-cudaproto\bin\llama-cli.exe -m SmolLM2-135M-Instruct-Q4_0.gguf -dev CUDAPROTO -ngl 0 -ot "token_embd.weight=CPU" -nkvo -p "Hello" -n 20 --temp 0

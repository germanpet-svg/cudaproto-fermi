@echo off
REM CUDAPROTO
REM Copyright 2026 German Peña (germanpet)
REM SPDX-License-Identifier: Apache-2.0

REM MinGW build, same layout as before: build\mycuda.dll + import library build\libmycuda.a,
REM then smoke_test.exe and bench.exe linked against it, then runs bench.
REM -ffp-contract=off keeps the CPU reference math bit-compatible with the GPU kernels.
setlocal
cd /d "%~dp0"
if not exist build mkdir build
set CF=-O2 -Wall -ffp-contract=off -Iinclude
if exist build\libmycuda.a del build\libmycuda.a
if exist build\mycuda.o del build\mycuda.o
gcc %CF% -shared src\mycuda.c -o build\mycuda.dll -Wl,--out-implib,build\libmycuda.a || exit /b 1
gcc %CF% src\smoke_test.c build\libmycuda.a -o build\smoke_test.exe || exit /b 1
gcc %CF% src\bench.c build\libmycuda.a -o build\bench.exe || exit /b 1
gcc %CF% src\resident_bench.c build\libmycuda.a -o build\resident_bench.exe || exit /b 1
gcc %CF% src\gemv_bench.c build\libmycuda.a -o build\gemv_bench.exe || exit /b 1
gcc %CF% src\q4_bench.c build\libmycuda.a -o build\q4_bench.exe || exit /b 1
gcc %CF% src\qtype_test.c build\libmycuda.a -o build\qtype_test.exe || exit /b 1
gcc -O2 -Wall src\gguf_dump.c -o build\gguf_dump.exe || exit /b 1
gcc %CF% src\engine.c build\libmycuda.a -o build\engine.exe -lm || exit /b 1
echo.
echo Built build\mycuda.dll, build\smoke_test.exe, build\bench.exe,
echo build\resident_bench.exe, build\q4_bench.exe, build\qtype_test.exe,
echo build\gguf_dump.exe and build\engine.exe
if /I "%~1"=="norun" exit /b 0
build\bench.exe %2 %3

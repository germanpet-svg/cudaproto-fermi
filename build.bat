@echo off
REM CUDAPROTO
REM Copyright 2026 German Peña (germanpet)
REM SPDX-License-Identifier: Apache-2.0

setlocal EnableExtensions
REM Builds smoke_test.exe with MSVC. No CUDA toolkit needed (nvcuda.dll is loaded at run time).
REM Works from a normal cmd window: it locates Visual Studio and sets up the environment itself.

set "ARCH=x64"
if /I not "%PROCESSOR_ARCHITECTURE%"=="AMD64" if /I not "%PROCESSOR_ARCHITEW6432%"=="AMD64" set "ARCH=x86"

REM Already inside a Native Tools prompt with the Windows SDK? Then just build.
if defined UCRTVersion if defined VCINSTALLDIR goto :build

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto :novs
set "VSDIR="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR goto :novs
echo Using Visual Studio at: %VSDIR%  (%ARCH%)
call "%VSDIR%\VC\Auxiliary\Build\vcvarsall.bat" %ARCH% >nul
if errorlevel 1 goto :novs

:build
if not defined UCRTVersion goto :nosdk
cl /nologo /W3 /O2 /fp:strict /Iinclude src\mycuda.c src\smoke_test.c /Fe:smoke_test.exe
if errorlevel 1 exit /b 1
cl /nologo /W3 /O2 /fp:strict /Iinclude src\mycuda.c src\bench.c /Fe:bench.exe
if errorlevel 1 exit /b 1
echo.
echo Built smoke_test.exe and bench.exe - run bench.exe
exit /b 0

:novs
echo ERROR: Visual Studio C++ tools not found.
echo   Install "Build Tools for Visual Studio" and tick "Desktop development with C++",
echo   or use MinGW: gcc -O2 -Iinclude src\mycuda.c src\smoke_test.c -o smoke_test.exe
exit /b 1

:nosdk
echo ERROR: Windows SDK not found (this is why stdio.h is missing).
echo   Open "Visual Studio Installer" ^> Modify ^> Individual components, tick
echo   "Windows 10 SDK" (or Windows 11 SDK) and "MSVC ... build tools", then run this again.
echo   Alternative: MinGW: gcc -O2 -Iinclude src\mycuda.c src\smoke_test.c -o smoke_test.exe
exit /b 1

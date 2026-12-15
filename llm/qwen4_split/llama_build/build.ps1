# Builds split.dll and the patched llama.dll into $Out (about 2 minutes, at low priority). Windows only.
# Needs: Visual Studio Build Tools 2022 (C++, its cmake), git, and the official llama.cpp b13077 Vulkan release
# unpacked in $Release - its ggml DLLs are used as they are, so no Vulkan SDK is needed.
#
#   powershell -ExecutionPolicy Bypass -File llm\qwen4_split\llama_build\build.ps1 -Release C:\llama-b13077
#
# Copy $Out to the other PC too. Cutting the model in two: docs/SPLIT-QWEN4.md.
param([Parameter(Mandatory)][string]$Release, [string]$Source = "$env:LOCALAPPDATA\vh-qwen4-split\src", [string]$Out = "$env:LOCALAPPDATA\vh-qwen4-split\bin")
$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
if (-not (Test-Path $Source)) {
    git clone -q --depth 1 --branch b13077 https://github.com/ggml-org/llama.cpp $Source
    git -C $Source apply (Join-Path $here "qwen4-split.patch")
    if ($LASTEXITCODE) { throw "the patch does not fit" }
}
New-Item -ItemType Directory -Force $Out | Out-Null
$vs = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
$bat = Join-Path $env:TEMP "vh_qwen4_split_build.bat"
@"
@echo off
call "$vs\VC\Auxiliary\Build\vcvars64.bat" >nul
set PATH=$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%PATH%
cd /d "$Source"
if not exist build\build.ninja cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU=OFF -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_COMMON=OFF || exit /b 1
start /low /b /wait cmake --build build --target llama -j 8
if errorlevel 1 exit /b 1
cd /d "$here"
cl /nologo /O2 /EHsc /std:c++17 /LD /MD split.cpp /I "$Source\include" /I "$Source\ggml\include" /Fo:"$Out/" /Fe:"$Out\split.dll" /link /LIBPATH:"$Source\build\src" /LIBPATH:"$Source\build\ggml\src" llama.lib ggml.lib ggml-base.lib || exit /b 1
"@ | Set-Content $bat -Encoding ascii
cmd /c $bat
if ($LASTEXITCODE) { throw "the build failed" }
Copy-Item "$Source\build\bin\llama.dll", "$Release\ggml*.dll", "$Release\libomp.dll" $Out -Force
Copy-Item (Join-Path $here "LICENSE-llama.cpp") $Out -Force
"built in $Out"

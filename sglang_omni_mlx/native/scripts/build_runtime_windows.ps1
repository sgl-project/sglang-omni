# Builds the native Qwen3-ASR runtime for Windows x64 (MLX's CUDA backend) into a
# self-contained directory: the servers, MLX, and the CUDA libraries, headers and
# MSVC runtime they load, so that it runs with only an NVIDIA driver installed.
# Note (Jiaxin Deng): MLX is the commit and scripts/mlx-patches build_runtime.sh pins,
# plus scripts/mlx-patches-windows. cuDNN is needed to build MLX but is not shipped.
#
#   build_runtime_windows.ps1 -Output <dir> [-Work <dir>] [-CudnnDir <dir>]
#                             [-CudaArchitectures "75-real;86-real;89-real;120a-real;75-virtual"]
#
# Note (Jiaxin Deng): SASS for the GeForce generations; compute_75 PTX lets a driver for
# this toolkit's CUDA or newer compile the rest (sm_80, sm_90, later GPUs) on first run.
# Needs Visual Studio 2022 or later (C++), the CUDA Toolkit 13 ($env:CUDA_PATH), CMake,
# Ninja and Git on PATH. Without -CudnnDir the cuDNN archive is downloaded.
param(
  [Parameter(Mandatory = $true)][string]$Output,
  [string]$Work = "",
  [string]$CudnnDir = "",
  [string]$CudaArchitectures = "75-real;86-real;89-real;120a-real;75-virtual"
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true

$native = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $Work) { $Work = Join-Path $Output '.build' }
New-Item -ItemType Directory -Force $Output, $Work | Out-Null
$Output = (Resolve-Path $Output).Path
$Work = (Resolve-Path $Work).Path

function Invoke-Native {
  & $args[0] @($args[1..($args.Count - 1)])
  if ($LASTEXITCODE -ne 0) { throw "$($args[0]) failed with exit code $LASTEXITCODE" }
}

# The MSVC x64 environment, as vcvars64.bat sets it.
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -version '[17.0,19.0)' -products * -latest -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'Visual Studio 2022 or later with the C++ tools is required' }
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && set" | ForEach-Object {
  if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($Matches[1])" $Matches[2] }
}
if (-not $env:CUDA_PATH) {
  $env:CUDA_PATH = @(Get-ChildItem "$env:ProgramFiles\NVIDIA GPU Computing Toolkit\CUDA\v13.*" -Directory -ErrorAction SilentlyContinue | Sort-Object Name)[-1].FullName
}
if (-not $env:CUDA_PATH -or -not (Test-Path "$env:CUDA_PATH\bin\nvcc.exe")) { throw 'CUDA_PATH must name a CUDA Toolkit 13' }
$cudaBin = Join-Path $env:CUDA_PATH 'bin\x64'
$env:PATH = "$env:CUDA_PATH\bin;$cudaBin;$env:PATH"

$cudnnVersion = '9.23.2.1'
if (-not $CudnnDir) {
  $name = "cudnn-windows-x86_64-$cudnnVersion`_cuda13-archive"
  $CudnnDir = Join-Path $Work $name
  if (-not (Test-Path "$CudnnDir\include\cudnn.h") -or -not (Test-Path "$CudnnDir\bin")) {
    $zip = Join-Path $Work "$name.zip"
    Invoke-WebRequest "https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/windows-x86_64/$name.zip" -OutFile $zip
    $sum = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($sum -ne '8060f6c7f63f03fe86c050c8989ded93df79662445988199abc1460c27ca9c3e') { throw "cuDNN archive SHA-256 mismatch: $sum" }
    # bin too: MLX's CMake lists its DLLs to delay-load them, so that mlx.dll starts without cuDNN.
    Invoke-Native "$env:SystemRoot\System32\tar.exe" -xf $zip -C $Work "$name/include" "$name/lib" "$name/bin"
    Remove-Item $zip
  }
}

# Use the same reviewed revision as Metal. Read only a literal SHA, never
# evaluate the shell script. A moved pin changes this build's cache key.
$mlxPins = @(Select-String -LiteralPath (Join-Path $native 'scripts/build_runtime.sh') -Pattern '^mlx_commit=([0-9a-f]{40})$' -CaseSensitive)
if ($mlxPins.Count -ne 1) { throw 'Expected one full mlx_commit in scripts/build_runtime.sh' }
$mlxCommit = $mlxPins[0].Matches[0].Groups[1].Value
$patches = @(Get-ChildItem "$native\scripts\mlx-patches\*.patch", "$native\scripts\mlx-patches-windows\*.patch" | Sort-Object { $_.Directory.Name }, Name)
$hasher = [Security.Cryptography.SHA256]::Create()
$patchBytes = [byte[]]@($patches | ForEach-Object { [IO.File]::ReadAllBytes($_.FullName) } | ForEach-Object { $_ })
$patchSet = -join ($hasher.ComputeHash($patchBytes)[0..5] | ForEach-Object { $_.ToString('x2') })
$archTag = $CudaArchitectures -replace '[^0-9a-z]+', '_'
if (-not ((& nvcc --version) -join ' ' -match 'V(\d+\.\d+\.\d+)')) { throw 'nvcc --version names no version' }
$cudaVersion = $Matches[1]
$cudnnHeader = Get-Content "$CudnnDir\include\cudnn_version.h" -Raw
$cudnnBuilt = (('MAJOR', 'MINOR', 'PATCHLEVEL') | ForEach-Object { if ($cudnnHeader -match "#define CUDNN_$_\s+(\d+)") { $Matches[1] } }) -join '.'
$mlxPrefix = Join-Path $Work "mlx\$($mlxCommit.Substring(0, 12))-$patchSet-cuda$cudaVersion-cudnn$cudnnBuilt-$archTag"

if (-not (Test-Path "$mlxPrefix\share\cmake\MLX\MLXConfig.cmake")) {
  $src = Join-Path $Work 'mlx-source'
  if (-not (Test-Path "$src\.git")) { Invoke-Native git init -q $src }
  Invoke-Native git -C $src config core.autocrlf false # the patches are LF
  Invoke-Native git -C $src fetch -q --depth 1 https://github.com/ml-explore/mlx.git $mlxCommit
  Invoke-Native git -C $src checkout -q -f --detach FETCH_HEAD
  Invoke-Native git -C $src clean -q -f -d
  foreach ($p in $patches) { Invoke-Native git -C $src apply $p.FullName }
  $build = Join-Path $Work 'mlx-build'
  if (Test-Path $build) { Remove-Item -Recurse -Force $build }
  # MLX_CUDA_BIN_DIR and MLX_CUDNN_BIN_DIR "." : MLX delay-loads the CUDA DLLs from beside mlx.dll.
  Invoke-Native cmake -S $src -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release `
    -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl `
    -DBUILD_SHARED_LIBS=ON -DMLX_BUILD_TESTS=OFF -DMLX_BUILD_EXAMPLES=OFF `
    -DMLX_BUILD_BENCHMARKS=OFF -DMLX_BUILD_PYTHON_BINDINGS=OFF `
    -DMLX_BUILD_CUDA=ON "-DMLX_CUDA_ARCHITECTURES=$CudaArchitectures" `
    "-DMLX_CUDA_BIN_DIR=." "-DMLX_CUDNN_BIN_DIR=." `
    "-DCUDNN_INCLUDE_PATH=$CudnnDir/include" "-DCUDNN_LIBRARY_PATH=$CudnnDir/lib/x64" `
    "-DCMAKE_INSTALL_PREFIX=$mlxPrefix"
  Invoke-Native cmake --build $build
  Invoke-Native cmake --install $build
}

$cmakeDir = Join-Path $Work 'cmake'
Invoke-Native cmake -S $native -B $cmakeDir -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl `
  "-DMLX_DIR=$mlxPrefix/share/cmake/MLX" "-DCMAKE_INSTALL_PREFIX=$Output" `
  "-DCUDNN_INCLUDE_PATH=$CudnnDir/include" "-DCUDNN_LIBRARY_PATH=$CudnnDir/lib/x64"
Invoke-Native cmake --build $cmakeDir
Invoke-Native cmake --install $cmakeDir

# What the servers load beyond the NVIDIA driver: cuBLASLt and NVRTC (MLX's matmuls
# and JIT kernels), cuFFT (MLX's FFTs: Whisper's and Parakeet's features), the CUDA
# headers NVRTC compiles against, and the MSVC runtime. mlx.dll delay-loads the CUDA
# libraries, so a missing one fails only when a model first calls it.
$bin = Join-Path $Output 'bin'
Remove-Item (Join-Path $bin 'cublasLt64_*.dll'), (Join-Path $bin 'nvrtc*.dll'), (Join-Path $bin 'cufft64_*.dll') -ErrorAction SilentlyContinue
foreach ($pattern in 'cublasLt64_*.dll', 'nvrtc64_*.dll', 'nvrtc-builtins64_*.dll', 'cufft64_*.dll') {
  $found = @(Get-ChildItem (Join-Path $cudaBin $pattern))
  if ($found.Count -ne 1) { throw "expected one $pattern in $cudaBin, found $($found.Count)" }
  Copy-Item $found[0].FullName $bin -Force
}
$cudaInclude = Join-Path $Output 'nvidia\cu13\include'
if (Test-Path $cudaInclude) { Remove-Item -Recurse -Force $cudaInclude }
New-Item -ItemType Directory -Force (Split-Path $cudaInclude) | Out-Null
Copy-Item "$env:CUDA_PATH\include" $cudaInclude -Recurse
Remove-Item -Recurse -Force (Join-Path $cudaInclude 'cccl') # MLX ships its own, in bin\include
$crt = @(Get-ChildItem "$env:VCToolsRedistDir\x64\Microsoft.VC*.CRT" -Directory)[0]
foreach ($dll in 'msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll') {
  Copy-Item (Join-Path $crt.FullName $dll) $bin -Force
}

# It loads (its libraries resolve) when it gets as far as refusing a kind.
$ErrorActionPreference = 'Continue' # Windows PowerShell turns a native stderr line into an error
$probe = (& "$bin\qwen3_asr_server.exe" --model-kind none 2>&1 | ForEach-Object { "$_" }) -join " "
$ErrorActionPreference = 'Stop'
if ($probe -notmatch '--model-kind must be') { throw "the built qwen3_asr_server does not start: $probe" }
"VOXT_OMNI_RUNTIME=$bin\qwen3_asr_server.exe"
$global:LASTEXITCODE = 0 # the probe's refusal is not the script's

# Builds the ExecuTorch speech servers (../executorch) for Windows x64 into a
# self-contained directory: the servers, the ExecuTorch libraries of PyTorch's
# package, the CUDA runtime and the MSVC runtime, so that they run with only an
# NVIDIA driver installed.
#
#   build_executorch_windows.ps1 -Output <dir> [-Work <dir>]
#
# Needs Visual Studio 2022 or later (C++), the CUDA Toolkit 13 ($env:CUDA_PATH; only its
# compiler, headers, cudart_static.lib and cudart64_13.dll), CMake, Ninja and Git on PATH.
param(
  [Parameter(Mandatory = $true)][string]$Output,
  [string]$Work = ""
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$ProgressPreference = 'SilentlyContinue' # Invoke-WebRequest is many times slower with it

$source = (Resolve-Path (Join-Path $PSScriptRoot '..\executorch')).Path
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
if (-not $env:CUDA_PATH -or -not (Test-Path "$env:CUDA_PATH\bin\nvcc.exe")) { throw 'CUDA_PATH must name a CUDA Toolkit 13 with nvcc' }

# A wheel is a zip archive; its version must be the one the programs were exported with.
$wheel = 'executorch-1.7.0%2Bcu132-cp312-cp312-win_amd64.whl'
$package = Join-Path $Work 'executorch-1.7.0-cu132'
if (-not (Test-Path "$package\executorch\share\cmake\executorch-config.cmake")) {
  $zip = Join-Path $Work 'executorch.zip'
  Invoke-WebRequest "https://download.pytorch.org/whl/cu132/$wheel" -OutFile $zip
  $sum = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($sum -ne '2754cd139f506433a635a5a7994760df2acfa8146fcaf2643a9924c929036594') { throw "ExecuTorch package SHA-256 mismatch: $sum" }
  New-Item -ItemType Directory -Force $package | Out-Null
  Invoke-Native "$env:SystemRoot\System32\tar.exe" -xf $zip -C $package
  Remove-Item $zip
}

$cmakeDir = Join-Path $Work 'cmake'
Invoke-Native cmake -S $source -B $cmakeDir -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl "-DCMAKE_CUDA_COMPILER=$env:CUDA_PATH/bin/nvcc.exe" `
  "-Dexecutorch_DIR=$package/executorch/share/cmake" "-DCMAKE_INSTALL_PREFIX=$Output"
Invoke-Native cmake --build $cmakeDir
Invoke-Native cmake --install $cmakeDir

# The exported programs import it; the servers have it linked in, so no probe below misses it.
$cudart = @(Get-ChildItem "$env:CUDA_PATH\bin" -Recurse -Filter 'cudart64_13.dll')[0]
if (-not $cudart) { throw "no cudart64_13.dll under $env:CUDA_PATH\bin" }
Copy-Item $cudart.FullName $Output -Force

$crt = @(Get-ChildItem "$env:VCToolsRedistDir\x64\Microsoft.VC*.CRT" -Directory)[0]
foreach ($dll in 'msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll', 'vcruntime140_threads.dll') {
  Copy-Item (Join-Path $crt.FullName $dll) $Output -Force
}

# They load (their libraries resolve) when they get as far as refusing a kind.
$ErrorActionPreference = 'Continue' # Windows PowerShell turns a native stderr line into an error
foreach ($server in Get-ChildItem "$Output\*_server.exe") {
  $probe = (& $server.FullName --model-kind none 2>&1 | ForEach-Object { "$_" }) -join " "
  if ($probe -notmatch '--model-kind') { throw "the built $($server.Name) does not start: $probe" }
}
$ErrorActionPreference = 'Stop'
$global:LASTEXITCODE = 0 # the probes' refusals are not the script's

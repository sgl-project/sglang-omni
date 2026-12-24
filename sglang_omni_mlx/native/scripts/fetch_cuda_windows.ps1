# Unpacks the parts of the CUDA Toolkit that build_runtime_windows.ps1 needs into one
# directory, from NVIDIA's redistributable archives (each checked against the SHA-256
# of NVIDIA's manifest), for a machine without the toolkit installed (CI).
#
#   fetch_cuda_windows.ps1 -Destination <dir> [-Version 13.5.1]
#   $env:CUDA_PATH = <dir>
param(
  [Parameter(Mandatory = $true)][string]$Destination,
  [string]$Version = '13.5.1'
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue' # Invoke-WebRequest is many times slower with it

$base = 'https://developer.download.nvidia.com/compute/cuda/redist'
$components = 'cuda_nvcc', 'cuda_crt', 'cuda_cudart', 'cuda_nvrtc', 'cuda_nvtx', 'cccl', 'libnvvm',
  'libcublas', 'libcufft', 'libcusolver', 'libcusparse', 'libnvjitlink'
New-Item -ItemType Directory -Force $Destination | Out-Null
$Destination = (Resolve-Path $Destination).Path
$manifest = Invoke-RestMethod "$base/redistrib_$Version.json"
$download = Join-Path $Destination '.download'
New-Item -ItemType Directory -Force $download | Out-Null
foreach ($name in $components) {
  $entry = $manifest.$name.'windows-x86_64'
  if (-not $entry) { throw "CUDA $Version has no Windows $name" }
  $zip = Join-Path $download (Split-Path $entry.relative_path -Leaf)
  Invoke-WebRequest "$base/$($entry.relative_path)" -OutFile $zip
  $sum = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($sum -ne $entry.sha256) { throw "$name SHA-256 mismatch: $sum" }
  & "$env:SystemRoot\System32\tar.exe" -xf $zip -C $download
  if ($LASTEXITCODE -ne 0) { throw "unpacking $name failed" }
  $unpacked = Join-Path $download ([IO.Path]::GetFileNameWithoutExtension($zip))
  # Each archive holds bin/, include/, lib/... of the toolkit's tree.
  Get-ChildItem $unpacked -Directory | ForEach-Object {
    & robocopy $_.FullName (Join-Path $Destination $_.Name) /E /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "merging $name failed" }
  }
  Remove-Item -Recurse -Force $unpacked, $zip
  "fetched $name $($manifest.$name.version)"
}
Remove-Item -Recurse -Force $download
if (-not (Test-Path "$Destination\bin\nvcc.exe")) { throw 'no nvcc.exe after unpacking' }
$global:LASTEXITCODE = 0 # robocopy's 1 means copied

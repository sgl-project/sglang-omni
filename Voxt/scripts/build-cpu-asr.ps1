[CmdletBinding()]
param(
  [string]$SherpaRoot = $env:SHERPA_ONNX_ROOT,
  [string]$OutDir = "",
  [string]$SherpaVersion = "v2.0.4",
  [string]$SileroVadPath = $env:SILERO_VAD_ONNX,
  [switch]$SkipTests,
  [switch]$SkipVad
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

function Invoke-Native {
  & $args[0] @($args[1..($args.Count - 1)])
  if ($LASTEXITCODE -ne 0) {
    throw "$($args[0]) failed with exit code $LASTEXITCODE"
  }
}

$VoxtDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$SrcDir = Join-Path $VoxtDir "cpu-asr"
$BuildDir = Join-Path $VoxtDir "build\cpu-asr"
if ([string]::IsNullOrWhiteSpace($OutDir)) {
  $OutDir = Join-Path $VoxtDir "resources\windows-amd64\omni"
}
$BinDir = Join-Path $OutDir "bin"

if ([string]::IsNullOrWhiteSpace($SherpaRoot)) {
  $CacheDir = Join-Path $VoxtDir "build\deps\sherpa-onnx-$SherpaVersion-win-x64"
  $Capi = Get-ChildItem -Path $CacheDir -Recurse -Filter "c-api.h" -ErrorAction SilentlyContinue | Select-Object -First 1
  if (-not $Capi) {
    $ArchiveName = "sherpa-onnx-$SherpaVersion-win-x64-shared-MD-Release-no-tts.tar.bz2"
    $Url = "https://github.com/k2-fsa/sherpa-onnx/releases/download/$SherpaVersion/$ArchiveName"
    $DlDir = Join-Path $VoxtDir "build\deps"
    New-Item -ItemType Directory -Force -Path $DlDir, $CacheDir | Out-Null
    $ArchivePath = Join-Path $DlDir $ArchiveName
    if (-not (Test-Path $ArchivePath)) {
      Write-Host "Downloading $Url"
      Invoke-Native curl.exe -fsSL -L -o $ArchivePath $Url
    }
    if ($SherpaVersion -eq "v2.0.4") {
      $WantArchiveSha = "1499cb2ef70798fec2cd9061ef7d632b4cd437bb6505d253d19f8fa4156bba24"
      $GotArchiveSha = (Get-FileHash -LiteralPath $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
      if ($GotArchiveSha -ne $WantArchiveSha) {
        Remove-Item -Force -LiteralPath $ArchivePath
        throw "SHA-256 mismatch for ${ArchivePath}: got $GotArchiveSha, want $WantArchiveSha"
      }
    }
    $TarExe = Join-Path $env:SystemRoot "System32\tar.exe"
    if (-not (Test-Path $TarExe)) {
      $TarExe = "tar"
    }
    Invoke-Native $TarExe -xf $ArchivePath -C $CacheDir
    $Capi = Get-ChildItem -Path $CacheDir -Recurse -Filter "c-api.h" | Select-Object -First 1
  }
  if (-not $Capi) {
    throw "c-api.h not found after unpacking sherpa-onnx into $CacheDir"
  }
  $SherpaRoot = $Capi.Directory.Parent.Parent.Parent.FullName
}

Invoke-Native cmake -S $SrcDir -B $BuildDir -DSHERPA_ONNX_ROOT="$SherpaRoot"
Invoke-Native cmake --build $BuildDir --config Release

if (-not $SkipTests) {
  Invoke-Native ctest --test-dir $BuildDir -C Release --output-on-failure
}

New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
$ServerExe = Get-ChildItem -Path $BuildDir -Recurse -Filter "cpu_asr_server.exe" | Select-Object -First 1
if (-not $ServerExe) {
  throw "cpu_asr_server.exe not found under $BuildDir"
}
Copy-Item $ServerExe.FullName (Join-Path $BinDir "cpu_asr_server.exe") -Force
Get-ChildItem -Path $SherpaRoot -Recurse -Filter "*.dll" | ForEach-Object {
  Copy-Item $_.FullName $BinDir -Force
}

if (-not $SkipVad) {
  if ([string]::IsNullOrWhiteSpace($SileroVadPath)) {
    $DlDir = Join-Path $VoxtDir "build\deps"
    New-Item -ItemType Directory -Force -Path $DlDir | Out-Null
    $SileroVadPath = Join-Path $DlDir "silero_vad_v5.onnx"
    if (-not (Test-Path $SileroVadPath)) {
      $VadUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad_v5.onnx"
      Write-Host "Downloading $VadUrl"
      Invoke-Native curl.exe -fsSL -L -o $SileroVadPath $VadUrl
    }
    $WantVadSha = "6b99cbfd39246b6706f98ec13c7c50c6b299181f2474fa05cbc8046acc274396"
    $GotVadSha = (Get-FileHash -LiteralPath $SileroVadPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($GotVadSha -ne $WantVadSha) {
      Remove-Item -Force -LiteralPath $SileroVadPath
      throw "SHA-256 mismatch for ${SileroVadPath}: got $GotVadSha, want $WantVadSha"
    }
  }
  Copy-Item $SileroVadPath (Join-Path $BinDir "silero_vad_v5.onnx") -Force
}

Write-Host "Staged pure-CPU runtime in $BinDir"

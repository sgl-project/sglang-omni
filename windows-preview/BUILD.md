# Build Voxt Preview 2.2.1-preview.725.1 for Windows x64

Use a disposable checkout of the preview branch or [release tag](https://github.com/fcranzhou/sglang-omni/releases/tag/voxt-windows-v2.2.1-preview.725.1). The upstream beta alone lacks the community changes. The packaged build reused verified dependencies. A clean download and rebuild has yet to be tested. File hashes can vary with build time and tool versions.

## Source and dependencies

- The packaged source was `ac4ed7841fed373919548bbdc30cba1e328b3378`, tree `8a1a14d54ffd54adfeb2d57939c0d38296eb8eea`. The preview adds documentation, ignore rules and a compression patch. Its upstream base is `8bf6f287d85fccdf312c771477f5d1c118388fcd`, including `voxt-v2.2.1-beta.20261229.725` and PR #7032.
- MLX 0.32.5 at `fc344c986c4169d99f76b5d95ae6b4a58a359a63` uses seven patches across the [shared](../sglang_omni_mlx/native/scripts/mlx-patches) and [Windows](../sglang_omni_mlx/native/scripts/mlx-patches-windows) directories. The latter includes `wddm-retain-budget.patch` for [MLX #4867](https://github.com/ml-explore/mlx/pull/4867). The packaged `mlx.dll` has SHA-256 `f9d605411589acdea1a34e815e00d0874dca9fce6c64cf4aaf89fb4b3ee4eabd` and contains compiler source paths.
- The build used Windows x64, an RTX 4060, Visual Studio 2022, MSVC 14.44.35211.0, CUDA 13.5.1 (nvcc 13.5.79), cuDNN 9.23.2.1 at build time and ONNX Runtime 1.28.2.
- Install Git Bash, CMake, Ninja, Go 1.27.1, Python 3, MyGo v0.5.5 and NSIS 3.13.
- SGLive uses CPython 3.12.16+20261215 with [pinned dependencies](../Voxt/scripts/sglive/requirements-windows.txt). Verify SQLite against the [plugin manifest](../Voxt/third_party/mygo/plugins/sqlite/mygo-plugin.json).

## Prepare the runtimes

Open Git Bash at the checkout root. Set `CUDNN_DIR` to the extracted cuDNN folder. The scripts replace their outputs, so use fresh directories. Set `VP_TMP` to a short writable parent path if needed. The temporary script below selects the tested `89-real` architecture instead of building for several GPUs.

```bash
set -euo pipefail
cd Voxt
test -d "$CUDNN_DIR"
export CUDNN_DIR
export GOTOOLCHAIN=local
OUT="$(mktemp -d "${VP_TMP:-${TMPDIR:-/tmp}}/vp725.XXXXXX")"
export OMNI_WORK="$OUT/obj"
runner="$(mktemp scripts/preview-sm89.XXXXXX)"
sed '/^powershell\.exe -NoProfile .*build_runtime_windows\.ps1/i args+=(-CudaArchitectures "89-real")' scripts/build-omni-windows.sh > "$runner"
test "$(grep -cF 'args+=(-CudaArchitectures "89-real")' "$runner")" = 1
bash -n "$runner"
bash "$runner" --out "$OUT/omni"
bash scripts/build-sglive-windows.sh --out "$OUT/sglive"
cygpath -w "$OUT"
```

Check for `bin`, `nvidia` and `voxt-runtime.json` under Omni and `python.exe`, `Lib` and `DLLs` under SGLive. The packaging step takes Python and text sources from `examples/sglive/gateway` and discards stale bytecode.

## Package the preview

From the checkout root in PowerShell, apply the [quick compression patch](quick-compression.patch) once. It switches the [NSIS script](../Voxt/scripts/preview-installer/windows.nsi) from solid LZMA to zlib for this preview. Compression changes the installer size and checksum.

~~~powershell
git apply --check windows-preview/quick-compression.patch
if ($LASTEXITCODE) { throw "Patch check failed" }
git apply windows-preview/quick-compression.patch
if ($LASTEXITCODE) { throw "Could not apply patch" }
~~~

Open PowerShell in `Voxt` in the same copy. Set `$env:VP_OUT` to the path printed by Git Bash and `$env:MYGO_SQLITE_LIBRARY` to the verified SQLite file. Make NSIS, Go and Python available on PATH. Use an isolated user profile and build cache without personal settings, accounts or private keys.

```powershell
$ErrorActionPreference = 'Stop'
$env:GOTOOLCHAIN = 'local'
$env:MYGO_NO_UPDATE_CHECK = '1'
$env:PYTHONUTF8 = '1'
$base = (Resolve-Path -LiteralPath $env:VP_OUT).Path
$nsis = (Get-Command makensis.exe -CommandType Application).Source
if ((Get-FileHash -LiteralPath $nsis).Hash -ne '65343c225ec88393cc4453b0963caf63f763f42f48cb55736d51893ff2e29d4a') { throw 'NSIS mismatch' }
if ((Get-FileHash -LiteralPath $env:MYGO_SQLITE_LIBRARY).Hash -ne 'a9fa4b1eae82d8f9826d6b3cac20e337ebb29b5e859eab3d2852d65b323224f4') { throw 'SQLite mismatch' }
go mod verify
if ($LASTEXITCODE) { throw 'Go module verification failed' }
python -B scripts/package-preview.py --version 2.2.1-preview.725.1 --omni "$base\omni" --sglive "$base\sglive" --nsis $nsis --work "$base\b" --out "$base\result"
if ($LASTEXITCODE) { throw 'Preview build failed' }
Get-FileHash -Algorithm SHA256 -LiteralPath "$base\result\Voxt-2.2.1-preview.725.1-windows-amd64-setup.exe"
```

Only distribute the installer created by [package-preview.py](../Voxt/scripts/package-preview.py) in `result`. It checks the manifest and uses Preview's separate identity. Discard the intermediate MyGo installer. The released build is unsigned and uses no additional chime library. It includes Silero for voice activity detection. Download recognition weights separately.

## Check the result

Run `go test -count=3 ./scripts/preview-installer` from `Voxt`. For an isolated rehearsal, use `/S /SANDBOX` with `/D=` and the absolute temporary destination as the last argument. Its final directory must be `Voxt Preview`. Check each manifest hash, the Preview markers on the app and helper, and the gateway files. In that same test installation, run `app\Uninstall.exe /S /SANDBOX` and wait for the child process to exit. Use these switches only in a temporary directory.

[Verification record](VERIFICATION.md) · [Tester guide](README.md)

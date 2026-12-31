# Build Voxt Preview for Windows x64

Use the full 40-character build commit from the intended Preview release or the reviewed PR head for a new candidate. Set `VP_COMMIT` in PowerShell. Keep the checkout clean and stage tools and runtimes outside it. For the historical December 31 build without a counter, follow the [archived instructions](https://github.com/sgl-project/sglang-omni/blob/030f60fef95585b85a528fd3936a64d4921f8514/windows-preview/BUILD.md).

Use a disposable checkout with LF endings. This build reuses the previous beta’s verified runtime dependencies, originally staged for 725.3. A rebuild of those dependencies from scratch remains untested. Toolchains, timestamps and paths can affect binary hashes.

```powershell
$revision = $env:VP_COMMIT
if ($revision -cnotmatch '^[0-9a-f]{40}$') { throw 'Set VP_COMMIT to the reviewed Git commit' }
if (Test-Path -LiteralPath voxt-preview-beta) { throw 'Use a new checkout directory' }
git init -q voxt-preview-beta
if ($LASTEXITCODE) { throw 'Could not initialize the checkout' }
Set-Location -LiteralPath voxt-preview-beta -ErrorAction Stop
git config core.autocrlf false
git fetch --no-tags --depth 1 https://github.com/fcranzhou/sglang-omni.git $revision
if ($LASTEXITCODE) { throw 'Could not fetch the build commit' }
git checkout --detach FETCH_HEAD
if ($LASTEXITCODE -or (git rev-parse HEAD) -cne $revision) { throw 'Wrong build commit' }
```

## Release names

Use `voxt-win-preview-vX.Y.Z-beta.YYYYMMDD[.N]`. The first release of a UTC day has no counter. A new installer gets the highest occupied counter plus one. The first two revisions end in `.1` and `.2`. Never add zero padding. The old `2.2.1-beta.20261231` already occupies the first slot. Ordinary Windows releases use a separate tag prefix and update channel.

Run `python -B scripts/package-preview.py --next-tag` in `Voxt` with GitHub CLI authenticated to GitHub.com as a maintainer who can see draft releases. It reads tags and releases, including drafts, and uses the next patch after the version in `mygo.json`. For an offline reproduction pass the original Preview tag with `--tag`. Git or CI tags must agree. Packaging never creates a remote tag.

Setup, About, the helper, the installer receipt, Windows version strings and `DisplayVersion` use the tag without `voxt-win-preview-v`. The four numeric fields remain `X.Y.Z.0` for MyGo compatibility. Compare the full version numerically. The release title equals its tag. The two public assets are `<tag>.exe` and `<tag>.exe.sha256`. The checksum contains the lowercase digest, two spaces, the exact filename and one LF.

## Source and dependencies

- The Preview app ID, library, credential namespace and URL scheme remain separate from regular Voxt.
- MLX 0.32.5 at `fc344c986c4169d99f76b5d95ae6b4a58a359a63` uses seven patches across the [shared](../sglang_omni_mlx/native/scripts/mlx-patches) and [Windows](../sglang_omni_mlx/native/scripts/mlx-patches-windows) directories. The latter includes `wddm-retain-budget.patch` for [MLX #4867](https://github.com/ml-explore/mlx/pull/4867). The packaged `mlx.dll` has SHA-256 `f9d605411589acdea1a34e815e00d0874dca9fce6c64cf4aaf89fb4b3ee4eabd` and contains compiler source paths.
- The reused native runtime was built on Windows x64 using Visual Studio 2022, MSVC 14.44.35211.0, CUDA 13.5.1 (nvcc 13.5.79), cuDNN 9.23.2.1 at build time and ONNX Runtime 1.28.2.
- Install Git Bash, CMake, Ninja, Go 1.27.5, Python 3, MyGo v0.5.5 and NSIS 3.13.
- SGLive uses CPython 3.12.16+20261215 with [pinned dependencies](../Voxt/scripts/sglive/requirements-windows.txt). Verify SQLite against the [plugin manifest](../Voxt/third_party/mygo/plugins/sqlite/mygo-plugin.json).

### CUDA architecture

The packaged CUDA runtime was built with the `89-real` architecture target (`sm_89`). This target matters only when you use CUDA acceleration. Compatibility with other GPU architectures requires separate validation. For speech recognition, you can also use a local CPU model or a remote speech service.

## Prepare the runtimes

Open Git Bash at the checkout root. Set `CUDNN_DIR` to the extracted cuDNN folder. The scripts replace their outputs, so use fresh directories. Set `VP_TMP` to a short writable parent path if needed. The temporary script below selects the `89-real` target used for this release.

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

Check for `bin`, `nvidia` and `voxt-runtime.json` under Omni and `python.exe`, `Lib` and `DLLs` under SGLive. The Windows preflight constructs a hidden Tk input field and checks that the COM package still contains only its empty initializer after loading UI Automation. The packaging script discards generated COM wrappers from reused inputs. Run it in a Windows desktop session. The packaging step takes Python and text sources from `examples/sglive/gateway` and discards stale bytecode.

## Match the release staging layout

The first beta reused the verified Omni and SGLive dependencies from [725.3](https://github.com/fcranzhou/sglang-omni/releases/tag/voxt-windows-v2.2.1-preview.725.3). The same staging rules apply to a fresh runtime. Keep `python312.zip` intact, including the compressed Anthropic package. Omit loose bytecode caches. Use runtime copies in an empty staging directory and leave the installed files alone.

From the checkout root, set `VP_RUNTIME` to the verified directory containing `omni` and `sglive` (the path printed by Git Bash for a fresh build). Set `VP_OUT` to a new, short path. The following PowerShell example prepares a clean copy and runs the preflight with the packaged Python.

```powershell
$ErrorActionPreference = 'Stop'
if (-not $env:VP_OUT -or -not $env:VP_RUNTIME) { throw 'Set VP_OUT and VP_RUNTIME first' }
if (Test-Path -LiteralPath $env:VP_OUT) { throw 'Use an unused VP_OUT directory' }
$stage = New-Item -ItemType Directory -Path $env:VP_OUT
$live = Join-Path $stage.FullName 'sglive'
Copy-Item -LiteralPath (Join-Path $env:VP_RUNTIME 'omni') -Destination (Join-Path $stage.FullName 'omni') -Recurse
$packages = Join-Path $live 'Lib\site-packages'
$gateway = Join-Path $packages 'gateway'
$gen = Join-Path $packages 'comtypes\gen'
$inputLive = Join-Path $env:VP_RUNTIME 'sglive'
$inputPackages = Join-Path $inputLive 'Lib\site-packages'
robocopy $inputLive $live /E /XJ /R:1 /W:1 /XD __pycache__ "$inputPackages\gateway" "$inputPackages\comtypes\gen" /XF *.pyc *.pyo
if ($LASTEXITCODE -ge 8) { throw 'Runtime staging failed' }
robocopy .\examples\sglive\gateway $gateway *.py *.txt /S /XJ /R:1 /W:1 /XD __pycache__
if ($LASTEXITCODE -ge 8) { throw 'Gateway staging failed' }
New-Item -ItemType Directory -Path $gen -Force | Out-Null
New-Item -ItemType File -Path (Join-Path $gen '__init__.py') | Out-Null
& "$live\python.exe" -I -B .\Voxt\scripts\sglive\check_windows.py
if ($LASTEXITCODE) { throw 'Gateway preflight failed' }
```

## Package the preview

The Preview installer uses zlib directly in its tracked NSIS script. Do not apply an external patch.

Open PowerShell in `Voxt` in the same copy. Keep `$env:VP_OUT` set to the staged directory and set `$env:MYGO_SQLITE_LIBRARY` to the absolute path of the verified SQLite file. Make NSIS, Go and Python available on PATH. Use an isolated user profile and build cache without personal settings, accounts or private keys. The [MyGo build tool](../Voxt/third_party/mygo/cmd/mygo/natives.go) looks inside its own cache even when the runtime variable is set. The steps below populate that cache using your verified DLL.

```powershell
$ErrorActionPreference = 'Stop'
$env:GOTOOLCHAIN = 'local'
$env:MYGO_NO_UPDATE_CHECK = '1'
$env:PYTHONUTF8 = '1'
$base = (Resolve-Path -LiteralPath $env:VP_OUT).Path
$nsis = (Get-Command makensis.exe -CommandType Application).Source
if ((Get-FileHash -LiteralPath $nsis).Hash -ne '65343c225ec88393cc4453b0963caf63f763f42f48cb55736d51893ff2e29d4a') { throw 'NSIS mismatch' }
if ((Get-FileHash -LiteralPath $env:MYGO_SQLITE_LIBRARY).Hash -ne 'a9fa4b1eae82d8f9826d6b3cac20e337ebb29b5e859eab3d2852d65b323224f4') { throw 'SQLite mismatch' }
$sqliteHash = (Get-FileHash -LiteralPath $env:MYGO_SQLITE_LIBRARY).Hash.ToLowerInvariant()
$cache = Join-Path $env:LOCALAPPDATA "mygo\natives\$sqliteHash"
New-Item -ItemType Directory -Path $cache -Force | Out-Null
$cachedDll = Join-Path $cache 'mygo-sqlite3.dll'
if (-not (Test-Path -LiteralPath $cachedDll)) {
    [IO.File]::Copy($env:MYGO_SQLITE_LIBRARY, $cachedDll, $false)
}
if ((Get-FileHash -LiteralPath $cachedDll).Hash -ne $sqliteHash) { throw 'Cached SQLite mismatch' }
go mod verify
if ($LASTEXITCODE) { throw 'Go module verification failed' }
$tag = python -B scripts/package-preview.py --next-tag
if ($LASTEXITCODE -or !$tag) { throw 'Could not determine the next tag' }
python -B scripts/package-preview.py --tag $tag --omni "$base\omni" --sglive "$base\sglive" --nsis $nsis --work "$base\b" --out "$base\result"
if ($LASTEXITCODE) { throw 'Preview build failed' }
Get-FileHash -Algorithm SHA256 -LiteralPath "$base\result\$tag.exe"
```

Distribute only the installer and matching checksum created by [package-preview.py](../Voxt/scripts/package-preview.py) in `result`. It checks the manifest and uses Preview's separate identity. Discard the intermediate MyGo installer. The released build is unsigned and uses no additional chime library. It includes Silero for voice activity detection. Download recognition weights separately.

## Publication checks

After Windows testing, run `python -B scripts/package-preview.py --verify-candidate --tag $tag --out "$base\result"`. Stop on failure. This rechecks the Git checkout, local `<tag>.build.json`, installer size and digest, exact checksum bytes and available number. Keep the build record private. Only the two checked files go into the release.

1. Create a new tag at the exact tested commit in `sgl-project/sglang-omni` using a create-only operation. Stop on collisions. Check the remote tag resolves to the build commit.
2. Prepare a draft prerelease with the tag as its title, without marking it latest. Include the full build SHA, test scope, limitations and digest. Upload the tested files once, verify both server digests and publish. Never rebuild between testing and upload.
3. Download both files anonymously from the published links. Check sizes, filenames and SHA-256 against the tested files. Repeat for the previous release. Update [PR #7052](https://github.com/sgl-project/sglang-omni/pull/7052) and [feedback #7231](https://github.com/sgl-project/sglang-omni/issues/7231) only after both versions pass.
4. Never move a public tag or replace a public binary. Use a new number for any changed installer. For a faulty release, keep the previous verified links in the PR and feedback thread and describe the problem in the affected release notes.

## Check the result

Run `python -B scripts/test_package_preview.py`, `go vet ./scripts/preview-installer`, `go test -tags voxt_preview -count=3 -run 'TestDictionaryOpensWithOneClick|TestSmoke|TestSettings(Search|Find|GlobalSearch|ReopenSelectedSection|NavKeyboard|BackReturnsToTheDirectory)|TestGlobalResult|TestProfileNamespacesMatch|TestOtherEditionLinksRejected|TestReleaseAbout|TestParseVersion|TestPreviewBuildInformation|TestWindowsReleaseChannel' ./app` and `go test -count=5 ./scripts/preview-installer` from `Voxt`. For an isolated rehearsal, use `/S /SANDBOX` with `/D=` and the absolute temporary destination as the last argument. Its final directory must be `Voxt Preview`. Check the Version field in the receipt, each manifest hash, the Preview markers on the app and helper, and the gateway files. In that same test installation, run `app\Uninstall.exe /S /SANDBOX` and wait for the child process to exit. Use these switches only in a temporary directory.

### Verify launch behavior

Use a disposable Windows user account for the ordinary installer. Quit Preview before each run. With no switches, the last page should have **Launch Voxt Preview after installation** checked. Verify that selecting **Finish** launches one copy from the installed app directory. Repeat with the box cleared and verify that Preview stays closed. Confirm the Start shortcut still opens the correct executable.

Use a separate temporary location for `/SANDBOX`. Check that the visible wizard hides the launch option, that **Finish** leaves Preview closed and that `/S /SANDBOX` also leaves it closed. Sandbox setup must leave the per-user registration and Start entry alone.

### Reproduce the 725.1 upgrade

Use an empty test directory for each case. Verify the [725.1 installer](https://github.com/fcranzhou/sglang-omni/releases/tag/voxt-windows-v2.2.1-preview.725.1) against SHA-256 `af5c0bf461deb3d8aa23c61b57e1ae0448a8e25f1746f5f3b7013dc95d5bbd07`. Install it with the sandbox arguments above. Set `$preview` to that temporary `Voxt Preview` directory. Generate the five old files with the installed interpreter.

```powershell
& "$preview\app\sglive\python.exe" -I -B -c "import gateway.desktop.uia"
if ($LASTEXITCODE) { throw 'UI Automation import failed' }
$gen = Join-Path $preview 'app\sglive\Lib\site-packages\comtypes\gen'
$old = Get-ChildItem -LiteralPath $gen -Force
if ($old.Count -ne 5) { throw 'Expected the original five generated modules' }
$old | Get-FileHash -Algorithm SHA256 | Format-Table Hash, Path -AutoSize
```

Record the names and hashes before upgrading. Run the new installer against the same sandbox without moving any files. Expect exit 0, a matching receipt and one adjacent backup containing all five originals. Repeat the import and reinstall. The new package marker stays empty and the backup stays unchanged. A separate case with an extra test file must stop with code 21 and preserve that file. Use disposable test data throughout.

[Verification record](VERIFICATION.md) · [Tester guide](README.md)

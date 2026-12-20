# Windows packaging and updates

## NSIS packaging

MyGo's Windows packager is in `third_party/mygo/cmd/mygo/{build,nsis}.go`; no Voxt-specific NSIS script or extra `mygo.json` section is needed. Build the helper into `resources/windows-amd64/voxtnew-helper.exe`, then run `go tool mygo build -platform windows/amd64` from `Voxt/`. MyGo compiles `Voxt.exe`, copies the contents of that platform resource directory beside it, and packages every staged file into `build/windows-amd64/Voxt Setup <version> amd64.exe`. This also includes the common `LICENSE`, `NOTICE`, and `LICENSES` resources listed in `mygo.json`.

The installer layout is therefore flat: `Voxt.exe` and `voxtnew-helper.exe` are side by side in the installation directory, which is what `internal/helper.Find` already supports. Arbitrary per-application files and directories can be included through `resources/windows-amd64/`; no special helper-executable option exists or is needed.

The generated NSIS installer installs for the current user, defaulting to `%LOCALAPPDATA%\Programs\Voxt`, and needs no administrator rights. It creates a Start Menu shortcut, registers the `voxtnew://` URL scheme, writes `Uninstall.exe`, and registers both interactive and silent uninstall commands under the current user's Windows uninstall registry key. The finish page can create a desktop shortcut and launch Voxt. `/S` selects a silent installation and `/D=<absolute-path>` overrides the installation directory. The uninstaller removes the application directory, shortcuts, URL registration, and uninstall registry entry.

On Windows, MyGo finds an installed `makensis` or downloads the pinned NSIS 3.13 release into the user's MyGo cache and verifies its SHA-256. The vendored `internal/nsis` package implements that download; it is not an application configuration package.

An unsigned installer and unsigned executables have no publisher identity that Windows SmartScreen can recognize. SmartScreen may show a warning or block the first launch; a user testing such a build must explicitly choose to run it. Production signing still needs a Windows code-signing certificate and should sign the app, helper, installer, and uninstaller; MyGo's `windows.certificate` or `windows.signCommand` configuration supports that later step.

## Update manifest and feed

MyGo does not update from the NSIS installer. With `updates` configured and the matching private key available, `mygo build` creates a signed archive named `voxt-<version>-windows-amd64.tar.gz` containing the same flat application directory, plus `update-windows-amd64.json`. The manifest contains `version`, Markdown `notes`, an RFC 3339 `date`, and the archive's `url`, byte `size`, and Ed25519 `signature`; it can also contain signed `deltas` and `previous` archives. The installed app checks the manifest, compares versions, downloads the archive, verifies its size and signature, and replaces the writable per-user installation directory.

GitHub Releases is the initial feed host because release CI already creates a draft there, so no separate update service or storage bucket is needed. For that hosting, the build configuration is `updates: {publicKey: <base64-key>, github: "sgl-project/sglang-omni", tagPrefix: "voxt-v"}`. The matching private key is supplied only through the `MYGO_UPDATER_PRIVATE_KEY` secret. The embedded feed uses the newest published, non-prerelease GitHub Release whose tag starts with `voxt-v`, which keeps it apart from other products' releases in this repository; the archive URL points at that version's own tag. The workflow must attach both the archive and manifest to the same draft release. A draft cannot serve as a live feed: end-to-end update verification becomes possible only after that release is published and an older installed build has the same public key.

Voxt 2.0 has no MyGo update feed: `release/mygo.release.json` is `{}`, and release builds instead only check GitHub's release list and offer a download. Windows packaging must preserve that default. The Windows update feed can be enabled when its channel and dedicated update key pair are provisioned; until then, CI produces the unsigned NSIS installer without embedding an update endpoint or publishing an unusable manifest.

## Local build and installation check

Run `scripts/build-windows.sh` from `Voxt/` in Git Bash on Windows. It compiles the helper as a Windows GUI executable with CGO disabled, stages it under `resources/windows-amd64/`, and invokes MyGo's Windows packager. Extra arguments are passed to `go tool mygo build`.

For a scratch installation, run `"build/windows-amd64/Voxt Setup 2.0.3 amd64.exe" /S "/D=C:\absolute\scratch\Voxt"` from a Windows command prompt, substituting the current version and an empty directory. In Git Bash, prefix the command with `MSYS2_ARG_CONV_EXCL='*'` so it does not rewrite the NSIS flags. `/D` must be the last argument. Use Task Scheduler's `/IT` option for GUI verification; an isolated `APPDATA`, `LOCALAPPDATA`, `TEMP`, and `TMP` also keeps its data and single-instance socket apart from a running development copy.

Verified on the Windows amd64 development host: the script built `Voxt Setup 2.0.3 amd64.exe`; a silent scratch install contained `Voxt.exe`, `voxtnew-helper.exe`, and `Uninstall.exe`; the Start Menu shortcut and uninstall registry values pointed into that directory. A scheduled interactive launch of the installed executable opened Diagnostics, where the self-check reported `Ready (dev)` and the running helper's path was the installed side-by-side executable. The app exited with status 0, its helper exited too, and silent uninstall removed the directory, shortcuts, URL registration, and uninstall registration.

A separate local build with a disposable Ed25519 key pair produced `voxt-2.0.3-windows-amd64.tar.gz` and `update-windows-amd64.json`. The archive contained both executables, and the standard-library checker in `internal/tools/windowsrelease` verified the manifest's version, release URL, archive size, and signature. The disposable keys and update artifacts were removed, and the final local build was repeated without an update feed. No release was created or published during this verification.

## Release workflow and remaining manual steps

Windows packaging lives in its own standalone workflow, `.github/workflows/voxt-windows-release.yaml`, decoupled from macOS releases and `main`-branch pushes (it has no `push: branches: [main]`, `pull_request`, or `pull_request_target` trigger, and `.github/workflows/voxt-beta.yaml` excludes `voxt-windows-*.yaml` so Windows workflow edits never trigger a macOS beta):

- **Manual beta / smoke build (`workflow_dispatch`)**: runs `package` on `windows-latest` (`permissions: contents: read`, `persist-credentials: false`, Go cache disabled), builds `Voxt-<version>-windows-amd64-setup.exe` (`X.Y.(Z+1)-beta.YYYYMMDD.N`) with `scripts/build-windows.sh`, verifies silent NSIS install and uninstall, writes its `.sha256`, and uploads the `Voxt-<version>-windows-amd64-unsigned` artifact for 7 days. Passing `publish=true` on `sgl-project/sglang-omni` `main` additionally runs `publish` on `ubuntu-latest` (`permissions: contents: write`, no repository checkout) to verify the version and SHA-256 and publish prerelease `voxt-win-v<version>` (`--prerelease --latest=false`), keeping the 5 newest Windows beta prereleases.
- **Tagged release (`push: tags: ["voxt-win-v*"]`)**: requires `voxt-win-vX.Y.Z` to be strictly newer than existing `voxt-win-vX.Y.Z` tags, builds and smoke-tests the installer, and creates a draft release `voxt-win-vX.Y.Z` (`--draft --verify-tag --latest=false`) on `sgl-project/sglang-omni` without touching macOS `voxt-v*` releases or `Latest`.

The workflow intentionally does not attach to the `voxt-release` environment so Windows builds never receive macOS Developer ID signing, Apple notarization, or macOS updater secrets. `release/mygo.release.json` stays `{}` for unsigned Windows builds, and Windows builds skip the macOS `voxt-v*` GitHub release check (`updates_github.go`).

Enabling a live Windows self-update channel requires these manual steps, none of which has been performed:

1. On a secure release machine, run `go tool mygo keygen -o <secure-directory>` to create a dedicated Windows Ed25519 key pair. Back up the private key securely; losing it strands feed-enabled installs, and exposing it lets an attacker sign accepted updates. Do not reuse the macOS update key or commit either generated file.
2. Create a dedicated Windows release environment (separate from macOS's `voxt-release`), store the public key as a variable and the private key as an environment secret through GitHub's UI, and wire `voxt-win-v*` manifest generation and signing into `.github/workflows/voxt-windows-release.yaml`.
3. Run a tagged `voxt-win-vX.Y.Z` release and inspect its draft. A feed-enabled draft must contain the installer and its `.sha256`, `voxt-<version>-windows-amd64.tar.gz` and its `.sha256`, and `update-windows-amd64.json`. Publish that release to make the feed visible; draft assets are not a working feed. This first feed-enabled release is the baseline that testers install manually.
4. Create and publish the next higher `voxt-win-v*` release with the same key pair, then verify Check for Updates in the manually installed baseline. Installations without a feed cannot self-update into the baseline.

Windows Authenticode signing is also still manual setup. Provision a code-signing identity and configure MyGo's `windows.certificate` or `windows.signCommand` so the app, helper, installer, and uninstaller are signed. Until then, expect SmartScreen to warn about the unsigned installer; update-package signing with Ed25519 does not remove that Windows warning.

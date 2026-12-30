# Verification record for Windows x64 preview 725.1

The [unsigned installer](https://github.com/fcranzhou/sglang-omni/releases/download/voxt-windows-v2.2.1-preview.725.1/Voxt-2.2.1-preview.725.1-windows-amd64-setup.exe) and [checksum](https://github.com/fcranzhou/sglang-omni/releases/download/voxt-windows-v2.2.1-preview.725.1/Voxt-2.2.1-preview.725.1-windows-amd64-setup.exe.sha256) belong to [PR #7052](https://github.com/sgl-project/sglang-omni/pull/7052). The installer was built on 29 December 2026 at 22:19 UTC. These results apply to the preview package only.

## What passed

| Check | Evidence and limits |
| --- | --- |
| Identity | The installer and main executable both identify as Voxt Preview 2.2.1-preview.725.1 for Windows x64. |
| Isolated upgrade | Preview 723.1 upgraded to 725.1 in a folder with Chinese characters using `/S /SANDBOX`. The process exited successfully after 29.4 seconds. The test omitted normal user registration and shortcuts. |
| Payload | Checked 6,803 bundled files and one uninstaller, plus the installation receipt. All 80 SGLive files matched source. |
| Library | Copied the installed executable and SQLite into an empty temporary directory. Export, import and two reopens with synthetic data exited cleanly. Files remained unchanged. The checks left the helper and speech services inactive. |
| Floating cards | Two rounds passed 62 top-level cases and 228 subtests combined. Tests covered English and Chinese, positioning, drag behavior, hit testing, bounds and 90%, 100%, 110% and 125% scaling. Multi-display and 125% Windows conditions were simulated. |
| Source | Checked 10,392 source files before packaging. Seven MLX patches matched the manifest. The runtime lists 12 recognition configurations and one voice activity detector. Recognition weights require a separate download. |

## Open checks

A full regression run remains outstanding. The tests did not cover the interactive wizard, everyday profile, resident interface, live microphone, dictation, meetings, physical playback, real clipboard, pen input, online services, physical multi-monitor use, other GPUs or installation on a clean machine. The three passing path-policy tests use simulated paths. They do not establish how a real desktop session behaves.

The source checks identified formatting changes in 13 files across isort, Black and clang-format, plus the missing executable bit on `Voxt/scripts/check-speakers.py`. Two MLX patches retain four required blank-line context markers.

## Reference values

| Item | Value |
| --- | --- |
| Installer size | 660,865,010 bytes |
| Installer SHA-256 | `af5c0bf461deb3d8aa23c61b57e1ae0448a8e25f1746f5f3b7013dc95d5bbd07` |
| Payload archive SHA-256 | `20974eabcd456d5d1a65d0130909e24435ae23f6db7a67601e85df0c576070d3` |
| App SHA-256 | `531735848d62b657a50adc4b907771633fda515f022f9affa98fdd76d79a7496` |
| Tested source | `ac4ed7841fed373919548bbdc30cba1e328b3378` |
| Source tree | `8a1a14d54ffd54adfeb2d57939c0d38296eb8eea` |

The published installer uses quick compression. See the [build steps](BUILD.md) for the compression patch.

[Tester guide and feedback form](README.md) · [Changes](CHANGELOG.md)

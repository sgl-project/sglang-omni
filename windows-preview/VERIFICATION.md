# Windows verification for Voxt Preview 2.2.1-beta.20261231

[Installer](https://github.com/sgl-project/sglang-omni/releases/download/voxt-win-v2.2.1-beta.20261231/voxt-win-v2.2.1-beta.20261231.exe) · [SHA-256 file](https://github.com/sgl-project/sglang-omni/releases/download/voxt-win-v2.2.1-beta.20261231/voxt-win-v2.2.1-beta.20261231.exe.sha256) · [Build commit](https://github.com/fcranzhou/sglang-omni/commit/aa7c4f829165d96059d89941dc3f1c07288c340b) · [Previous 725.3 tests](https://github.com/fcranzhou/sglang-omni/blob/cbf6c72702c987fe620513f3342031d966450b8c/windows-preview/VERIFICATION.md)

The replacement was tested on one Windows x64 machine, build 26300. All 15 installation directories were disposable and separate from the installed user copy. The original [Git tag](https://github.com/sgl-project/sglang-omni/releases/tag/voxt-win-v2.2.1-beta.20261231) remains at `cbf6c72702c987fe620513f3342031d966450b8c`. GitHub’s automatic source archives still contain that revision. Build the replacement from `aa7c4f829165d96059d89941dc3f1c07288c340b` using the [exact tag argument](BUILD.md#release-names).

## Installation and data checks

| Independent starting point | Visible wizard | Silent | Result |
| --- | ---: | ---: | --- |
| Clean installation | 1 | 3 | All four passed. No legacy backup appeared. |
| 725.1 with five real generated files | 1 | 3 | All four upgraded directly. Each saved five originals. |
| 725.1 with the five files and an unrelated test note | 0 | 1 | Code 21 preserved the entire installation, note and library. Removing only the test note let the upgrade complete. |
| 725.2 | 0 | 3 | All three upgraded directly without backups. |
| 725.3 | 0 | 3 | All three upgraded directly without backups. One also returned to the previous installer and upgraded again. |

The 13 silent cases passed a same-version reinstall. None made a duplicate backup. The release installer matched all 5,388 file hashes in every case. The receipt carried the new version and Preview ID. No staging directory remained. Loading Windows UI Automation with the bundled Python left only the empty package marker. The packaged gateway preflight passed.

Each upgrade began with a synthetic library exported and imported through the older application. Five files per installation matched byte for byte before the first reopen, including the saved export and the library kept before import. All 11 libraries reopened with the expected dictionary entry and dark theme. The additional rollback in one 725.3 case also preserved the synthetic files in both directions.

Five installations of 725.1 generated their own modules by importing Windows UI Automation. All 25 original modules in their adjacent backups matched by name and SHA-256. No generated file was carried into the replacement app.

## Visible Windows checks

Both wizards ran with a sandbox destination. The welcome, progress and completion pages all displayed `2.2.1-beta.20261231`. Settings > Diagnostics & About displayed `Voxt 2.2.1-beta.20261231` in both the clean and the upgraded app. The latter displayed the test term and dark theme when opened with a copy of the upgraded synthetic library. Both test windows exited normally.

The installer, app and uninstaller showed the full version in FileVersion and ProductVersion. Their fixed numeric fields were `2.2.1.0`. The helper carried the new internal version and has no separate Windows version resource.

Sandbox setup skips registration. A separate NSIS check ran the same 13 shortcut and registration instructions against a temporary HKCU branch and a private shortcut directory. DisplayVersion, name, location, icon, both uninstall commands, URL protocol and shortcut target all matched. The test removed its registry branch. The user's existing 725.3 executable, registration and Start shortcut remained unchanged.

## Build checks

- Three packaging tests covered the Windows tag, optional two-digit hour, invalid dates, conflicts, missing tags and the separate Preview identity.
- Six installer tests ran five times each. The 25 focused app tests ran three times each with `voxt_preview`. All 105 top-level executions passed without skips. The installer also passed Go vet.
- The first local pre-commit run failed because child processes lost empty Git configuration values. The offline rerun omitted the injected command-line overrides for that process only. Applicable checks passed.
- Windows PowerShell 5.1 and PowerShell 7 both verified the exact installer filename, digest and checksum record.

## Untested

The replacement did not register itself in the real Start menu or overwrite the user's existing installation. The temporary registration check cannot prove normal Start menu discovery or launching from Start. No personal library, microphone, live service, speech model, other computer, forced power loss or full regression suite was used. These results cover installation and version consistency.

## Reference values

| Item | Value |
| --- | --- |
| Installer | 652,044,524 bytes |
| Installer SHA-256 | `bf0e761b80d29200236c71f1d0a4584765c7243148343d000ef1f69c5a8c7a14` |
| Checksum file | 100 bytes |
| Checksum file SHA-256 | `11d4bae559ed49d140425b4ad1cef3efc1b2e8e1cd521da220e70fe42a3ad683` |
| Previous installer SHA-256 | `e8b79fb5937fd3dfa2f8adc807230d4b47de2f56641a0b4cbf940127fe99e8ba` |
| Application SHA-256 | `d76212acc91ff23c3131d9d2b70fbe5d1fe3bc01a225e789d4a9112adde17bfa` |
| Helper SHA-256 | `56d0b4a33065770933bbdc5a1992b88e84dbd3bf3c2a9e61e1be2f49cb730f97` |
| Sandbox receipt SHA-256 | `9bebcf118fdccf73811599ab963edc31bad305b37756c772e3adf2847963187a` |
| Source tree before compression | `cf691bd1ee1447a1de1829337f514e23b5ed3fc5` |
| Compression patch SHA-256 | `cbbc5cef5d3691977560d6f2020a6d701a168175218e19debf128193f16203be` |

[Tester guide](README.md) · [Changes](CHANGELOG.md) · [Build instructions](BUILD.md)

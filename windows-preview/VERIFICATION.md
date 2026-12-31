# Verification record for Windows x64 preview 725.3

[Unsigned installer](https://github.com/fcranzhou/sglang-omni/releases/download/voxt-windows-v2.2.1-preview.725.3/Voxt-2.2.1-preview.725.3-windows-amd64-setup.exe) · [Checksum](https://github.com/fcranzhou/sglang-omni/releases/download/voxt-windows-v2.2.1-preview.725.3/Voxt-2.2.1-preview.725.3-windows-amd64-setup.exe.sha256) · [Tester guide](README.md) · [Build instructions](BUILD.md)

The tests used isolated installations and synthetic data on one Windows x64 machine on 31 December 2026. The [725.2 record](https://github.com/fcranzhou/sglang-omni/blob/a413c8b7af4cf6c7806b3f87f0833ae07edc10a8/windows-preview/VERIFICATION.md) covers the earlier UI, speech and SGLive checks. This release focuses on upgrades.

## Reproducing code 21

Two installations of the published 725.1 package each matched all 6,804 receipt entries. One path contained spaces and Chinese characters. Loading `gateway.desktop.uia` through each bundled interpreter generated exactly five files in `app\sglive\Lib\site-packages\comtypes\gen`.

- `__init__.py`
- `stdole.py`
- `UIAutomationClient.py`
- `_00020430_0000_0000_C000_000000000046_0_2_0.py`
- `_944DE083_8FB8_45CF_BCB7_C477ACB2F897_0_1_0.py`

The 725.2 installer returned **21 in both cases**. The old app, all five modules and the test data remained intact. The library reopened in each case. Four module hashes varied even across imports at the same path. The generated output includes unordered symbol lists and timestamps from Windows type libraries.

## What the installer checks

The [installer](../Voxt/scripts/preview-installer/legacy.go) accepts this exception only during an upgrade. It validates the install mode, then compares the complete receipt with the published 725.1 sandbox receipt after normalizing only the mode field. Its SHA-256 is `8bf5b95ccac55280c3fe03ebda2b3525dd8249a9cfe0a123e2bb566ec6771ac4`. It independently verifies the listed files. It checks the exact location and five names, regular file type, link count, size and generated text markers.

Setup stages the new package and moves the legacy directory into a fresh sibling backup. The generated files never enter the new runtime or the list of files to remove. Setup checks them again after moving them. The old application must still pass the original receipt checks before removal. [Reproduction steps](BUILD.md#reproduce-the-7251-upgrade) and [recovery guidance](README.md#update-or-remove) are available separately.

## Results for the final installer

| Starting point | Observed behavior |
| --- | --- |
| Two affected 725.1 installs previously rejected by 725.2 | The 725.3 installer returned 0 on both unchanged installations. |
| Two more independent 725.1 installs with freshly generated bindings | Both upgrades returned 0. Across the four cases, two paths included Chinese characters and spaces. |
| A fifth affected 725.1 install with an extra private test file | Setup returned 21 and preserved the files. Removing only the injected file allowed the same installer to finish in 29.922 seconds. All five generated modules remained in place until setup backed them up. |
| Clean 725.1 and 725.2 installs | Both upgrades passed, in 29.031 and 27.079 seconds respectively. Neither created a backup. |
| Fresh 725.3 install | Setup finished in 17.047 seconds without creating a backup. |

The four direct upgrades took 32.750, 33.000, 31.890 and 31.969 seconds on the test machine. No generated files were moved by hand. The five affected installations preserved all 25 modules byte for byte. Each backup held exactly the original five names and file contents. The 5,388 installed files, including the uninstaller, matched the receipt. Reinstallation produced no second backup.

All eight cases passed reinstall and uninstall. Across those cases, 32 complete manifest checks verified 5,388 files each. Sixteen imports of the UI Automation adapter left no new modules on disk. There were no leftover `.incoming` or `.previous` directories. Uninstalling preserved each backup.

## Test data and recovery

- Each case used a source database, an export, a second database that received the import, a pre-import backup and a marker file. The fresh install received its data after setup. All 24 before-and-after comparisons across setup, refusal and removal matched byte for byte for all five files.
- The application itself wrote to the receiving database during each of 16 library reopens. Each subsequent installer check used the post-open snapshot. The expected dictionary entry was present, the replaced entry was absent, and the dark theme and pre-import backup were intact.
- After uninstall, another clean 725.3 installation imported a copy of each retained export into a new profile. All eight libraries reopened with the expected entry and theme. The eight original data sets remained unchanged. The extra installation was then removed.

## Automated checks

- On Windows, `go test -count=5 ./scripts/preview-installer` passed all six top-level tests in each round. `go vet ./scripts/preview-installer` passed. The [focused app checks](BUILD.md#check-the-result) passed three rounds of 21 tests with no skips.
- The guard returned 21 for an extra private file, a missing module, a lookalike module, a directory junction and a hard link. A changed tracked file returned 22 and a locked module returned 23. Removing each injected fault let validation proceed. A deliberately invalid payload checksum returned 24 without replacing the app.
- The staged SGLive directory contained 3,078 files. All 80 gateway files matched source. The package contained 5,387 files before the uninstaller. The installer and checksum passed the [verification command](README.md#verify-and-install) in Windows PowerShell 5.1 and PowerShell 7.6.9.

On macOS the installer package passed ten runs and five shuffled runs with the race detector. `go vet` passed for macOS and Windows amd64, and the Windows test binary cross-compiled. In separate temporary copies, disabling recognition made `TestLegacyUpgrade` fail, removing restoration made `TestLegacyRollback` fail and omitting the hard-link check made `TestLegacyRefusesUnrelatedFiles/hard_link` fail. Applicable pre-commit hooks passed for the revised files.

## Untested

The Windows installer ran in silent sandbox mode. Automated tests exercise both receipt modes. The interactive installer, Start menu, registry changes, a real personal profile, forced power loss, other Windows machines and a full regression of speech and desktop features remain untested for this build. The earlier branch-wide formatting and file mode findings remain open in the [draft checklist](https://github.com/sgl-project/sglang-omni/pull/7052#contributor-checklist).

## Reference values

| Item | Value |
| --- | --- |
| Installer size | 652,044,542 bytes |
| Installer SHA-256 | `e8b79fb5937fd3dfa2f8adc807230d4b47de2f56641a0b4cbf940127fe99e8ba` |
| Checksum file SHA-256 | `1c72fb99ce2b45706794cb28261e90713956cda3a8eb1a4f699a8c6e4ffcc1ab` |
| App SHA-256 | `0e5fd2ac66054a90b32f2cd954dd1ac1d5db341051d46fc0a197c57b37fdb7dc` |
| Helper SHA-256 | `309c208584a23dac59cfc25771ff2ef54122c25969aeb5d00557c3780164cf23` |
| Sandbox receipt SHA-256 | `ad6e00995bc9faff606c33b5c266cd384e2329ae38effa1fec26993389062eec` |
| Tested [source](https://github.com/fcranzhou/sglang-omni/commit/48cd00bd74d890b5452e4eb9ff5682163f0e80e5) | `48cd00bd74d890b5452e4eb9ff5682163f0e80e5` |
| Source tree before the packaging patch | `2811be4a9ec5d1418ce1b98493828b7beb272319` |
| Compression patch SHA-256 | `cbbc5cef5d3691977560d6f2020a6d701a168175218e19debf128193f16203be` |

[Tester guide](README.md) · [Changes](CHANGELOG.md) · [Build instructions](BUILD.md)

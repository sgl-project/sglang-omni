# Windows verification for Voxt Preview 2.2.1-beta.20261231.1

[Installer](https://github.com/sgl-project/sglang-omni/releases/download/voxt-win-preview-v2.2.1-beta.20261231.1/voxt-win-preview-v2.2.1-beta.20261231.1.exe) · [Optional SHA-256](https://github.com/sgl-project/sglang-omni/releases/download/voxt-win-preview-v2.2.1-beta.20261231.1/voxt-win-preview-v2.2.1-beta.20261231.1.exe.sha256) · [Release](https://github.com/sgl-project/sglang-omni/releases/tag/voxt-win-preview-v2.2.1-beta.20261231.1) · [Feedback](https://github.com/sgl-project/sglang-omni/issues/7231)

- Build commit [2dda7f317b93c22ea394b73ffba3ee50a78bd4d4](https://github.com/sgl-project/sglang-omni/commit/2dda7f317b93c22ea394b73ffba3ee50a78bd4d4)
- Tag `voxt-win-preview-v2.2.1-beta.20261231.1`
- Installer size 652,047,764 bytes
- SHA-256 `351d6608bcb73790daf018d8cd5414cc1e7c6942dc8a0149c82c7e2dedee186b`

## Installation and upgrade results

| Windows x64 check | Result |
| --- | --- |
| Clean setup | 3/3 clean installs passed, plus a separate visible wizard run. |
| Direct upgrades | 3/3 each from 725.1, 725.2, 725.3 and both December 31 builds without a counter. |
| 725.1 recovery | Each upgrade kept all five recognized files in a separate backup. An unrelated file blocked setup with code 21 and stayed intact. |
| Same-day ordering | 3/3 upgrades to a private next-counter fixture passed. Only the first revision is being published. |
| Installed contents | All 5,388 files matched the receipt in each checked installation. |
| Data preservation | All 44 test databases passed integrity checks. All 76 profile files compared across 19 upgrades were byte-for-byte identical. |
| About | The English and Simplified Chinese windows showed the expected version, build date and source revision. |
| Build actions | Three isolated runs per language checked the copied text and both link targets. |

We tested each path from 725.1, 725.2, 725.3 and the two December 31 builds in three separate directories, including names with spaces and Chinese characters. The same-day test used a private `.2` package. Only the `.1` installer is intended for distribution. The 21 planned runs cover three clean installs, 15 upgrades from older installers and three same-day upgrades. A separate recovery case brought the total to 22.

## User data and recovery

The 19 upgrades include the extra recovery case. Four installations of 725.1 generated the original five UI Automation files with their bundled interpreter. All 20 backups matched their originals. When an unrelated test file was added, setup stopped with code 21 and preserved the original installation. Retrying after removing only that injected test file succeeded. A separate sandbox uninstall removed its program directory and left all six synthetic data files unchanged.

We reopened test terms and settings in isolated profiles. These checks cover the test fixtures on this PC. Keep a separate backup of your own library before updating.

## Wizard and About

The visible Simplified Chinese wizard displayed `2.2.1-beta.20261231.1` through completion. Sandbox mode hid the launch option and left the app closed. The regular installer offers to launch Preview on Finish.

On the clean English installation and the upgraded Simplified Chinese installation, About displayed `2.2.1-beta.20261231.1` and `2dda7f317`. Each window showed all three controls. Automated UI tests captured the copy action in memory and verified both destinations without writing to the system clipboard.

## Build checks

Five packaging tests, 30 installer checks, 111 app test executions in each build mode, 19 localization checks and 13 architecture checks passed. The changed Go files, MyGo vet, Windows vet and applicable pre-commit hooks passed. The full format script stops at an existing gofmt difference in `internal/sglive/state.go`. The remaining checks ran separately. Two same-version reinstalls passed. For each of `.1` and `.2`, 13 registration commands were exercised against temporary entries. The version, icon, install path, uninstall commands, URI handler and shortcut were checked and the temporary entries removed. Windows also checked tag availability and verified the candidate’s build record, installer size, SHA-256 and checksum filename before publication.

## Limits

One Windows x64 PC, isolated installations and synthetic profiles. The visible wizard ran in sandbox mode. Registration checks used temporary keys and shortcuts. The normal per-user installation and real profiles were left in place. Other PCs, power interruption and full speech and GPU regression tests remain unverified for this build.

## Previous builds

See the [archived Windows verification record](https://github.com/sgl-project/sglang-omni/blob/030f60fef95585b85a528fd3936a64d4921f8514/windows-preview/VERIFICATION.md) for the two installers without a counter, the original per-user wizard runs and previous hardware coverage. These results predate this build.

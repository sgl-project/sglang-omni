# Test Voxt Preview 2.2.1-beta.20261231.1 on Windows x64

[Download the installer (621.84 MiB)](https://github.com/sgl-project/sglang-omni/releases/download/voxt-win-preview-v2.2.1-beta.20261231.1/voxt-win-preview-v2.2.1-beta.20261231.1.exe) · [Release notes](CHANGELOG.md) · [Test results](VERIFICATION.md) · [Build from source](BUILD.md)

**Only the `.exe` is needed.** Setup checks its bundled files automatically. No PowerShell commands or separate checksum download are required.

This community preview belongs to [PR #7052](https://github.com/sgl-project/sglang-omni/pull/7052). It installs beside Voxt with separate settings, credentials and history. If you are testing [PR #7110](https://github.com/sgl-project/sglang-omni/pull/7110), use a build of that PR and report its commit separately.

**Identify this build.** Use **Copy build information** in **Settings > About** to share the version, platform, UTC build date and commit. It includes no account, library or recording data. Expect `2.2.1-beta.20261231.1` and [`2dda7f317`](https://github.com/sgl-project/sglang-omni/commit/2dda7f317b93c22ea394b73ffba3ee50a78bd4d4). Open **Release notes** for this version or **Report an issue** to share feedback in #7231. The [previous Windows beta](https://github.com/sgl-project/sglang-omni/releases/tag/voxt-win-v2.2.1-beta.20261231) is still available.

**Upgrading from 725.1, 725.2, 725.3 or either December 31 build without a counter?** Back up your Preview library and quit Preview and its local model services. Install directly into the default folder. Leave the old installation and any generated files in place. [How the backup works](#update-or-remove)

<a name="verify-and-install"></a>

## Install or upgrade

This build is **unsigned**. Windows may show “Unknown publisher”. Only run it if you trust the source. Setup checks the bundled files for damage. That check does not verify the publisher.

1. Save your work and exit Voxt Preview and its model services before upgrading.
2. Run `voxt-win-preview-v2.2.1-beta.20261231.1.exe` for your account and keep the default installation folder.
3. Leave **Launch Voxt Preview after installation** checked and select **Finish** to open the app. Clear the box to start it later from **Start > Voxt Preview**.
4. Check **About** for `2.2.1-beta.20261231.1`. To switch to English, choose **Settings > Languages > Voxt’s language > English**.
5. In Settings, choose a speech model and download its weights, or configure your own service. The package includes the runtime and Silero voice activity detector. It does not copy credentials from your regular installation.

<details>
<summary>Optional advanced check — verify the downloaded installer with SHA-256</summary>

To compare your download with the published checksum, save the installer and the [SHA-256 file](https://github.com/sgl-project/sglang-omni/releases/download/voxt-win-preview-v2.2.1-beta.20261231.1/voxt-win-preview-v2.2.1-beta.20261231.1.exe.sha256) with their original names in the same empty folder. Run this in PowerShell in that folder before opening the installer.

```powershell
$file = 'voxt-win-preview-v2.2.1-beta.20261231.1.exe'
$expected = '351d6608bcb73790daf018d8cd5414cc1e7c6942dc8a0149c82c7e2dedee186b'
$record = Get-Content -LiteralPath "$file.sha256" -Raw -ErrorAction Stop
$actual = (Get-FileHash -LiteralPath $file -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant()
if ($record -cne "$expected  $file`n" -or $actual -cne $expected) { throw 'SHA-256 mismatch' }
'OK'
```

If the check fails, stop and download a fresh copy.

</details>

### Hardware compatibility

Voxt Preview is available for Windows x64. You can install the app, explore its interface and test settings without a dedicated graphics card or a speech model.

For speech recognition, choose a local CPU model, a compatible GPU-accelerated model or a remote speech service.

- **CPU.** X-ASR Zipformer supports local recognition in English and Chinese.
- **GPU.** CUDA acceleration requires compatible NVIDIA hardware and drivers. See [which CUDA architecture this build targets](BUILD.md#cuda-architecture).
- **Remote service.** Configure a compatible speech service in Settings.

Local speech models require a separate download. Model availability and performance depend on your system. The first CUDA model load may take several minutes while the runtime compiles and caches kernels. If startup fails, record the time, model and exact error before retrying.

If you encounter a compatibility issue, please [share your results in #7231](https://github.com/sgl-project/sglang-omni/issues/7231).

Online services receive the audio or text you submit. Before using SGLive screen access, close private windows and confirm what you are willing to share with the selected provider.

## What to try

Pick one row and use disposable content. A single reproducible problem is useful. Mark unavailable hardware or services as **skipped**.

| Area | Steps | Expected result |
| --- | --- | --- |
| Finish page | Run the normal wizard. Confirm the launch box is checked. Select **Finish**. On a second run after quitting Preview, clear the box. | The checked option opens Preview once. Clearing it leaves Preview closed. |
| Dictionary | With the window active and menus closed, click **Dictionary** once from Home, History or Settings. | Dictionary appears on the first click. If a menu is open, click outside to dismiss it first. |
| Upgrade | Run this installer directly over 725.1, 725.2, 725.3 or the previous beta. Open a saved test item and check a setting you changed. | About shows `2.2.1-beta.20261231.1` and the item and setting are intact. Only affected 725.1 installations get a [backup](#update-or-remove). |
| Floating cards | Try 90%, 100%, 110% and 125% scaling. Open a card, drag it, then change the scale. | The initial card is centered. The moved card stays reachable, with clickable controls. |
| Settings | In English, open **Settings > Languages**. Type `m` in **Find in settings**. Note the total and choose **Speech models**. | The selected heading and first model row appear together without scrolling. The total stays the same for an unchanged query and model list. |
| Repeat navigation | Select **Back to Settings** and click the highlighted **Languages** row again. Repeat with the query cleared. | Languages reopens on the first click. Arrow keys can still move to another row. |
| Local speech | With a downloaded model, transcribe a short disposable WAV. Repeat with the same file and model. | Both runs complete. Record the cold and warm times separately. |
| Dictation | Dictate a short phrase into a blank Notepad document. Repeat and switch fields before the result arrives. | The first phrase reaches its field. The second should never go into an unrelated field. |
| Clipboard | Copy a disposable sentence before dictating. Then try changing the clipboard during insertion. | The old data returns after a normal paste. A newer clipboard entry survives. |
| SGLive | With the feature configured, pause and resume after confirming text. Try composing a word with an input method. | Confirmed text and unsent drafts survive. Stale prompts clear. Composition alone does not submit. |
| Document tasks | Use a temporary task folder. Ask a configured task service to create a small PNG there. | The result shows a preview. A damaged or unsupported file still has a file entry. |
| Meetings | With permission, record a short test meeting, save it and reopen it. | Report whether audio and transcript reopen together. |

For Cohere, select a language explicitly when testing non-English speech. Some tasks require a separately installed tool such as DeepSeek Harness.

## Send feedback

[Post feedback in #7231](https://github.com/sgl-project/sglang-omni/issues/7231#how-to-report-a-bug). Copy the fields that apply to your test. Remove names, file paths, tokens, private text and recordings. Include screenshots only after redaction.

```text
Release                  voxt-win-preview-v2.2.1-beta.20261231.1
Version and build commit from About
Windows version and build
Fresh installation or upgrade
Previous version, if applicable

Feature being tested
Steps to reproduce
Expected result
Actual result
Error message or code, if any
Frequency                __ out of __ attempts

Optional details
Device type
CPU and RAM
GPU and driver version, if relevant
Display resolution and scaling, if relevant
Speech model or service, if applicable
Recognition backend, if known
Application used for dictation, if relevant

Additional observations
```

## Update or remove

**If 725.2 stopped with code 21**, quit Preview and run this installer over the existing installation. Keep your usual library backup. You do not need to uninstall Preview, edit the receipt or move any files to handle the five generated modules.

The published 725.1 build could write five Python files when SGLive first loaded Windows UI Automation. The new installer checks the original receipt, all listed file hashes, and the names and structure of those five modules. It prepares the replacement before moving the whole generated folder into a new backup.

```text
%LOCALAPPDATA%\Programs\Voxt Preview 725.1 backup-<random>\gen
```

This folder contains the original generated files only. It is separate from your Preview library. The new runtime uses an empty package marker and generates bindings in memory. Reinstalling or removing Preview leaves the backup alone.

- **No backup appeared.** This is expected on a fresh install, an unaffected 725.1 install or an upgrade from 725.2 or 725.3.
- **Unexpected or changed files.** If setup still stops with code 21 or 22, leave the directory intact. A partial set, an unrelated file, a link or a modified program needs separate investigation. [Report the previous version and error](#send-feedback) without sharing your files or personal paths.
- **Files in use.** For code 23, quit Preview and its model services, then retry.

To remove the preview, choose **Voxt Preview** under **Settings > Apps > Installed apps** in Windows. Check the app name before uninstalling. The [725.2 release](https://github.com/fcranzhou/sglang-omni/releases/tag/voxt-windows-v2.2.1-preview.725.2) remains available for reference.

[Third-party notices](../Voxt/NOTICE) · [Licenses](../Voxt/LICENSES)

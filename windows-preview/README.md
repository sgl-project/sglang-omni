# Test Voxt Preview 2.2.1-preview.725.2 on Windows x64

[Download the installer (621.61 MiB)](https://github.com/fcranzhou/sglang-omni/releases/download/voxt-windows-v2.2.1-preview.725.2/Voxt-2.2.1-preview.725.2-windows-amd64-setup.exe) · [Checksum](https://github.com/fcranzhou/sglang-omni/releases/download/voxt-windows-v2.2.1-preview.725.2/Voxt-2.2.1-preview.725.2-windows-amd64-setup.exe.sha256) · [Release notes](CHANGELOG.md) · [Test results](VERIFICATION.md) · [Build from source](BUILD.md)

This community preview belongs to [PR #7052](https://github.com/sgl-project/sglang-omni/pull/7052). It installs beside Voxt with separate settings, credentials and history. If you are testing [PR #7110](https://github.com/sgl-project/sglang-omni/pull/7110), use a build of that PR and report its commit separately.

**Upgrading from 725.1?** Back up your preview library, quit Preview and install 725.2 in the same Preview folder. Your regular Voxt profile stays separate. The [previous download](https://github.com/fcranzhou/sglang-omni/releases/tag/voxt-windows-v2.2.1-preview.725.1) remains available.

## Verify and install

The installer is **unsigned**. Windows may show “Unknown publisher”. Check the source before running it. A matching checksum confirms file integrity only.

Save both files in one folder. Open PowerShell there and run the following check. Stop if it fails.

```powershell
$file = 'Voxt-2.2.1-preview.725.2-windows-amd64-setup.exe'
$expected = 'b56532c440cbe13f5a757da9d9346df88ff56bc09278af00b62cc54bbb31b4e2'
$record = (Get-Content -LiteralPath "$file.sha256" -Raw -ErrorAction Stop).Trim()
$actual = (Get-FileHash -LiteralPath $file -Algorithm SHA256 -ErrorAction Stop).Hash
if ($record -ne "$expected  $file" -or $actual -ne $expected) { throw 'SHA-256 mismatch' }
'OK'
```

1. Save your work and quit all running versions of Voxt to avoid shortcut conflicts.
2. Run the installer. Keep the default folder `%LOCALAPPDATA%\Programs\Voxt Preview`. Open **Voxt Preview** from Start and check **About** for `2.2.1-preview.725.2`.
3. To switch to English, choose **Settings > Languages > Voxt’s language > English**.
4. In Settings, choose a speech model and download its weights, or configure your own service. The package includes the runtime and Silero voice activity detector. It does not copy credentials from your regular installation.

The first local CUDA session may spend several minutes compiling kernels. A later run can use the cache. If startup fails, record the time, model and exact error before retrying. A longer self-check does not make the model faster.

The CUDA build targets `sm_89`. The test machine had an RTX 4060. Other GPUs remain unverified. Try a CPU option if needed. Online services receive the audio or text you submit. Before using SGLive screen access, close private windows and confirm what you are willing to share with the selected provider.

## What to try

Pick one row and use disposable content. A single reproducible problem is useful. Mark unavailable hardware or services as **skipped**.

| Area | Steps | Expected result |
| --- | --- | --- |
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

[Leave a comment on PR #7052](https://github.com/sgl-project/sglang-omni/pull/7052#issuecomment-new). Copy the template below. Remove names, file paths, tokens, private text and recordings. Include screenshots only after redaction.

```text
Build                 2.2.1-preview.725.2
Windows version
GPU, driver and display scale
Speech model and backend (CPU, CUDA or service)
Feature and setup (fresh install or upgrade)
Window size or cold / warm time, if relevant
Steps to reproduce
Expected result
Actual result
Frequency             __ out of __ attempts
```

## Update or remove

Quit Preview and its model services before updating. Back up your preview data first. If the installer reports unexpected files, inspect them before proceeding.

**Code 21 on an upgrade from 725.1.** In testing, a clean 725.1 installation upgraded normally. A 725.1 installation that had already loaded Windows UI Automation retained five unlisted Python files under `app\sglive\Lib\site-packages\comtypes\gen`. Code 21 can have other causes. Keep the installer checks enabled and leave the installation directory intact.

1. Close Preview, back up the library and compare the folder with the original 725.1 installation receipt.
2. Only if you have verified that the entire folder is the old, unlisted generated cache, move it to a backup location outside Preview and try again.
3. If anything else is present or you are unsure, leave all files in place and [report the error](#send-feedback).

In 725.2 the empty `__init__.py` belongs to the installation. Leave it in place.

To remove the preview, choose **Voxt Preview** in Windows Settings under Apps > Installed apps. Check the app name before uninstalling.

[Third-party notices](../Voxt/NOTICE) · [Licenses](../Voxt/LICENSES)

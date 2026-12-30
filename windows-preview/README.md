# Test Voxt Preview 2.2.1-preview.725.1 on Windows x64

[Download the installer (630.25 MiB)](https://github.com/fcranzhou/sglang-omni/releases/download/voxt-windows-v2.2.1-preview.725.1/Voxt-2.2.1-preview.725.1-windows-amd64-setup.exe) · [Checksum](https://github.com/fcranzhou/sglang-omni/releases/download/voxt-windows-v2.2.1-preview.725.1/Voxt-2.2.1-preview.725.1-windows-amd64-setup.exe.sha256) · [Release notes](CHANGELOG.md) · [Test results](VERIFICATION.md) · [Build from source](BUILD.md)

This community preview belongs to [PR #7052](https://github.com/sgl-project/sglang-omni/pull/7052). It installs beside Voxt with separate settings, credentials and history. If you are testing [PR #7110](https://github.com/sgl-project/sglang-omni/pull/7110), use a build of that PR and report its commit separately.

## Verify and install

The installer is **unsigned**. Windows may show “Unknown publisher”. Check the source before running it. A matching checksum confirms file integrity only.

Save both files in one folder. Open PowerShell there and run the following check. Stop if it fails.

```powershell
$file = 'Voxt-2.2.1-preview.725.1-windows-amd64-setup.exe'
$expected = 'af5c0bf461deb3d8aa23c61b57e1ae0448a8e25f1746f5f3b7013dc95d5bbd07'
$record = (Get-Content -LiteralPath "$file.sha256" -Raw -ErrorAction Stop).Trim()
$actual = (Get-FileHash -LiteralPath $file -Algorithm SHA256 -ErrorAction Stop).Hash
if ($record -ne "$expected  $file" -or $actual -ne $expected) { throw 'SHA-256 mismatch' }
'OK'
```

1. Save your work and quit all running versions of Voxt to avoid shortcut conflicts.
2. Run the installer. Keep the default folder `%LOCALAPPDATA%\Programs\Voxt Preview`. Open **Voxt Preview** from Start and check **About** for `2.2.1-preview.725.1`.
3. In Settings, choose a speech model and download its weights, or configure your own service. The package includes the runtime and Silero voice activity detector. It does not copy credentials from your regular installation.

The CUDA build targets `sm_89`. The test machine had an RTX 4060. Other GPUs remain unverified. Try a CPU option if needed. Online services receive the audio or text you submit. Before using SGLive screen access, close private windows and confirm what you are willing to share with the selected provider.

## What to try

Pick one row and use disposable content. A single reproducible problem is useful. Mark unavailable hardware or services as **skipped**.

| Area | Steps | Expected result |
| --- | --- | --- |
| Floating cards | Try 90%, 100%, 110% and 125% scaling. Open a card, drag it, then change the scale. | The initial card is centered. The moved card stays reachable, with clickable controls. |
| Settings | Search for a term with multiple matches. Choose the second result. | The matching control comes into view. |
| Dictation | Dictate a short phrase into a blank Notepad document. Repeat and switch fields before the result arrives. | The first phrase reaches its field. The second should never go into an unrelated field. |
| Clipboard | Copy a disposable sentence before dictating. Then try changing the clipboard during insertion. | The old data returns after a normal paste. A newer clipboard entry survives. |
| SGLive | With the feature configured, pause and resume after confirming text. Try composing a word with an input method. | Confirmed text and unsent drafts survive. Stale prompts clear. Composition alone does not submit. |
| Document tasks | Use a temporary task folder. Ask a configured task service to create a small PNG there. | The result shows a preview. A damaged or unsupported file still has a file entry. |
| Meetings | With permission, record a short test meeting, save it and reopen it. | Report whether audio and transcript reopen together. |

For Cohere, select a language explicitly when testing non-English speech. Some tasks require a separately installed tool such as DeepSeek Harness.

## Send feedback

[Leave a comment on PR #7052](https://github.com/sgl-project/sglang-omni/pull/7052#issuecomment-new). Copy the template below. Remove names, file paths, tokens, private text and recordings. Include screenshots only after redaction.

```text
Build                 2.2.1-preview.725.1
Windows version
GPU, driver and display scale
Speech model and backend (CPU, CUDA or service)
Feature and setup (fresh install or upgrade)
Steps to reproduce
Expected result
Actual result
Frequency             __ out of __ attempts
```

## Update or remove

Quit Preview and its model services before updating. Back up your preview data first. If the installer reports unexpected files, inspect them before proceeding. To remove the preview, choose **Voxt Preview** in Windows Settings under Apps > Installed apps. Check the app name before uninstalling.

[Third-party notices](../Voxt/NOTICE) · [Licenses](../Voxt/LICENSES)

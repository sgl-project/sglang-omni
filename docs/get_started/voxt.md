# Voxt for macOS

Dictate, translate, and rewrite text by voice in any Mac app.

[![Download Voxt for Mac][download-shield]][download]
[![Download Voxt Beta][beta-download-shield]][beta-download]

Apple silicon · macOS 15+

## Install

1. Open the DMG, drag **Voxt** to **Applications**, and open it.
2. Follow the setup guide to grant microphone and Accessibility permissions and download the recommended speech model.
3. Tap **Right Option** in any app, speak, and tap it again to finish.

To install the latest Beta, click **Download Voxt Beta** above to download `Voxt-beta-arm64.dmg`, open it, and drag **Voxt** to **Applications**. No GitHub sign-in or ZIP unzipping is needed, and installed Betas update themselves via **Check for Updates…** in the Voxt menu. To inspect release notes or pick a recent build, open [GitHub Releases][beta-releases] (`voxt-v*-beta.*`). Alternatively, open the latest successful `main` run in [Actions → Voxt Beta][beta-workflow] (requires GitHub sign-in; artifacts are kept for 14 days).

## Features

- **Dictation (Right Option)**. Type what you say at the cursor.
- **Translate (Shift + Right Option)**. Translate speech or selected text.
- **Rewrite (Control + Right Option)**. Select text and say how you want it rewritten.
- **Notes (Right Command)**. Speak to save a note in Voxt.
- **Meetings**. Start one from the menu bar menu. Voxt shows live captions of you and the other side, then corrects the transcript and writes a summary.

Set up a language model in Voxt to use Translate and Rewrite. Voxt also has a custom dictionary, history retry and export, and app-specific prompts.

[Upgrade from Voxt 1.x](https://github.com/sgl-project/sglang-omni/blob/main/Voxt/docs/voxt-migration.md) · [Full feature list](https://github.com/sgl-project/sglang-omni/tree/main/Voxt#what-voxt-does) · [Changelog](https://github.com/sgl-project/sglang-omni/blob/main/Voxt/CHANGELOG.md)

## Step-by-step tutorials

Short tutorials with a step animation for each step, one link per task: [English](voxt-tutorials/en/index.md) · [中文](voxt-tutorials/index.md)

```{toctree}
:hidden:

voxt-tutorials/en/index
voxt-tutorials/index
```

[download]: https://github.com/sgl-project/sglang-omni/releases/download/voxt-v2.2.0/Voxt-2.2.0-arm64.dmg
[beta-download]: https://github.com/sgl-project/sglang-omni/releases/download/voxt-beta-latest/Voxt-beta-arm64.dmg
[beta-releases]: https://github.com/sgl-project/sglang-omni/releases
[beta-workflow]: https://github.com/sgl-project/sglang-omni/actions/workflows/voxt-beta.yaml
[download-shield]: https://img.shields.io/badge/Download-Voxt%20for%20Mac-000000?style=for-the-badge&logo=apple&logoColor=white
[beta-download-shield]: https://img.shields.io/badge/Download-Voxt%20Beta-1f6feb?style=for-the-badge&logo=github&logoColor=white

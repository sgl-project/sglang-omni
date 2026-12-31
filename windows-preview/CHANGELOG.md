# What changed in Voxt Preview 2.2.1-beta.20261231

## Launch from setup

- Leave **Launch Voxt Preview after installation** checked and select **Finish** to open the app. Clear the box to start it later from **Start > Voxt Preview**.
- Silent and sandbox installations leave the app closed. Setup shows an error with a Start menu fallback if Windows cannot launch the app.
- This rebuild keeps the same release name, download URLs and version. [Run the installer directly](README.md#install-or-upgrade). Setup checks the bundled files. A separate SHA-256 download is optional.
- Added a regression test for single-click Dictionary navigation in both sidebar layouts and two languages. [Read the Windows results](VERIFICATION.md#dictionary-navigation).

The [build commit `372402b07`](https://github.com/fcranzhou/sglang-omni/commit/372402b07a821ad965c8594d68f1d812274831ce) contains the changes. The existing Git tag and GitHub’s automatic source archives still refer to the original revision. See [build instructions](BUILD.md) for the exact checkout and release argument.

## Earlier changes in this beta

- The wizard, About, Windows installed-app entry and installation receipt now use `2.2.1-beta.20261231`. The original download displayed `2.2.1-preview.725.3`.
- New builds take the version and asset names from the release tag. A second release on the same day can include a two-digit hour, including a leading zero. The packager stops on invalid or conflicting tags.
- App identity, library location, credentials, model runtime and file protections are unchanged. Older receipts without a version still work.

[Test the current build](README.md) or [report an issue](https://github.com/sgl-project/sglang-omni/issues/7231).

## Earlier changes in 725.3

- **Direct upgrade from 725.1.** SGLive could leave five generated Python modules outside the installation receipt. After checking the original installation and the complete set of modules, 725.3 saves the folder in a unique [backup beside Preview](README.md#update-or-remove). You can run setup again after code 21 without moving those files yourself.
- **Recovery.** Setup stages the new files first. If it cannot activate the replacement after moving the modules, it attempts to restore the generated folder and the previous app. It still stops for unrelated files, changed program bytes and incomplete sets.
- **Scope.** This revision changes the Windows installer, its tests and these guides. The app source and bundled MLX runtime are unchanged from 725.2.

## Included from 725.2

- **Settings search.** Selecting a matching group now reveals its first controls. The current page and global results use the same matching field. Opening a result no longer adds extra hits from headings or expanded rows. A query may have a different total from 725.1.
- **Returning to Settings.** After **Back to Settings**, clicking the highlighted section opens it again. The selection stays in place for keyboard navigation.
- **Local speech self-check.** The Windows `--smoke` command now gives the model its full ten-minute startup budget plus one minute for a response. It reports progress every 30 seconds. A separate twelve-minute limit covers an unresponsive provider. Model weights, recognition algorithms and CUDA binaries are unchanged.
- **SGLive verification.** Input tests now share one hidden Tk interpreter with a fresh field per case. The packaging check opens a hidden field and reads back a sample. The bar launch test checks both normal and isolated Python flags. The intermittent failure in 725.1 was observed during test setup.
- **Upgrades after SGLive.** Windows UI Automation bindings now stay in memory. The installation includes an empty package marker, so opening the gateway leaves the tracked installation unchanged. The installer still refuses unexpected files. Version 725.3 also handles the five files left by 725.1.

## Features carried forward from 725.1

- **Floating cards.** Default placement and margins now follow the visible size after scaling. Dragged cards retain their position. Task and rewrite cards try to stay inside the usable display area when reopened on smaller screens.
- **SGLive.** Resuming clears stale pause messages and canceled interim dictation while preserving confirmed text. Overlong input keeps the draft. Composing text with an input method no longer submits it early.
- **Automatic paste.** Voxt stops when it cannot verify the target field, preserve clipboard contents or confirm that it still owns the clipboard.
- **Speech models.** The Cohere model details explain the English default when no language is selected. About separates the bundled MLX version, backend and supported configurations from upstream news. The configuration count can differ from the number of downloaded models.
- **Settings and document tasks.** Jump directly to a search result. Preview recent PNG and JPEG outputs or the first frame of a GIF in the selected folder. Oversized, unsupported or damaged files retain their file entry.

[Install and send feedback](README.md) · [What was tested](VERIFICATION.md)

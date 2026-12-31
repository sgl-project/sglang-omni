# What changed in Voxt Preview 2.2.1-beta.20261231.1

## Identify the installed build

- Open **Settings > About** to see the Windows Preview build, its UTC build date and commit. Use **Copy build information** when reporting a problem.
- Open the release for this exact build or go to [feedback #7231](https://github.com/sgl-project/sglang-omni/issues/7231) directly from About.
- Install directly over either of the first two December 31 builds or an older 725.x preview. The app keeps its existing identity, library and backup behavior.
- Each new installer gets a unique version, tag, file name, URL and checksum. The first release of a UTC day uses the date, followed by `.1`, `.2` and so on for updates. The tag now identifies the actual [build commit](https://github.com/sgl-project/sglang-omni/commit/2dda7f317b93c22ea394b73ffba3ee50a78bd4d4).

[Installation guide](README.md) · [Build and release rules](BUILD.md) · [Test record](VERIFICATION.md)

## Earlier December 31 installers

- Added the **Launch Voxt Preview after installation** option to the standard wizard and retained silent installation for isolated testing.
- Added a Dictionary navigation regression test. [See the previous test results](https://github.com/sgl-project/sglang-omni/blob/030f60fef95585b85a528fd3936a64d4921f8514/windows-preview/VERIFICATION.md#dictionary-navigation).
- Both historical installers under the [previous Windows beta](https://github.com/sgl-project/sglang-omni/releases/tag/voxt-win-v2.2.1-beta.20261231) shared the same version. Its tag still points to the earlier source. Use the [historical build instructions](https://github.com/sgl-project/sglang-omni/blob/030f60fef95585b85a528fd3936a64d4921f8514/windows-preview/BUILD.md) to reproduce the replacement.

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

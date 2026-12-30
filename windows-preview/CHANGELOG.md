# What changed in Voxt Preview 2.2.1-preview.725.2

## Changes since 725.1

- **Settings search.** Selecting a matching group now reveals its first controls. The current page and global results use the same matching field. Opening a result no longer adds extra hits from headings or expanded rows. A query may have a different total from 725.1.
- **Returning to Settings.** After **Back to Settings**, clicking the highlighted section opens it again. The selection stays in place for keyboard navigation.
- **Local speech self-check.** The Windows `--smoke` command now gives the model its full ten-minute startup budget plus one minute for a response. It reports progress every 30 seconds. A separate twelve-minute limit covers an unresponsive provider. Model weights, recognition algorithms and CUDA binaries are unchanged.
- **SGLive verification.** Input tests now share one hidden Tk interpreter with a fresh field per case. The packaging check opens a hidden field and reads back a sample. The bar launch test checks both normal and isolated Python flags. The intermittent failure in 725.1 was observed during test setup.
- **Upgrades after SGLive.** Windows UI Automation bindings now stay in memory. The installation includes an empty package marker, so opening the gateway leaves the tracked installation unchanged. The installer still refuses unexpected files. See [upgrade help](README.md#update-or-remove) if an earlier preview already created local files.

## Features carried forward from 725.1

- **Floating cards.** Default placement and margins now follow the visible size after scaling. Dragged cards retain their position. Task and rewrite cards try to stay inside the usable display area when reopened on smaller screens.
- **SGLive.** Resuming clears stale pause messages and canceled interim dictation while preserving confirmed text. Overlong input keeps the draft. Composing text with an input method no longer submits it early.
- **Automatic paste.** Voxt stops when it cannot verify the target field, preserve clipboard contents or confirm that it still owns the clipboard.
- **Speech models.** The Cohere model details explain the English default when no language is selected. About separates the bundled MLX version, backend and supported configurations from upstream news. The configuration count can differ from the number of downloaded models.
- **Settings and document tasks.** Jump directly to a search result. Preview recent PNG and JPEG outputs or the first frame of a GIF in the selected folder. Oversized, unsupported or damaged files retain their file entry.

[Install and send feedback](README.md) · [What was tested](VERIFICATION.md)

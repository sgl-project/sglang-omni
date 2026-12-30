# What changed in Voxt Preview 2.2.1-preview.725.1

This Windows x64 community preview builds on 2.2.1-preview.723.1.

- **Floating cards.** Default placement and margins now follow the visible size after scaling. Dragged cards retain their position. Task and rewrite cards try to stay inside the usable display area when reopened on smaller screens.
- **SGLive.** Resuming clears stale pause messages and canceled interim dictation while preserving confirmed text. Overlong input keeps the draft. Composing text with an input method no longer submits it early.
- **Automatic paste.** Voxt stops when it cannot verify the target field, preserve clipboard contents or confirm that it still owns the clipboard.
- **Speech models.** The Cohere model details explain the English default when no language is selected. About separates the bundled MLX version, backend and supported configurations from upstream news. The configuration count can differ from the number of downloaded models.
- **Settings and document tasks.** Jump directly to a search result. Preview recent PNG and JPEG outputs or the first frame of a GIF in the selected folder. Oversized, unsupported or damaged files retain their file entry.

[Install and send feedback](README.md) · [What was tested](VERIFICATION.md)

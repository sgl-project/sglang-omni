# Voxt's settings, for people and agents who edit them directly

Every setting on Voxt's pages is stored as data on this Mac. This page lists every one of them, where it is stored, which values and types it takes, and how to change one without breaking the app, so that an agent can change Voxt's configuration for you. The settings pages remain the safer way.

## Where things are

| What | Where |
|---|---|
| The settings (everything in the tables below) | One JSON document in the database: table `documents`, row `key = 'settings:app'`, column `doc` |
| App enhancement groups | The same table, row `key = 'appctx:rules'` (not covered here) |
| Dictionary terms | The table `dictionary_terms`, one set per profile in `dictionary_profiles` (use the Dictionary page's Import and Export) |
| API keys and the ChatGPT sign-in | The login Keychain, service `VoxtNew`, accounts `llm.<id>` and `asr.<id>` (`llm.codex` is the ChatGPT sign-in). Never in the settings |
| Interface language, download proxy and Hub endpoints, model folder, while Voxt follows the values it shares with other apps | `~/Library/Application Support/ActNow/settings.json` (or `$ACTNOW_FAMILY_DIR/settings.json`), see [Shared with other apps](#shared-with-other-apps) |

The database is `voxtnew.db` in the data folder, by default `~/Library/Application Support/VoxtNew/`. If the data folder was moved in Settings → Storage, `location.json` in that default folder names the folder in use in its `"dir"` field.

## Compare a saved Rewrite prompt

`export-rewrite` and `preview-rewrite` read the library named by `--db` without starting the app, migrating the library or applying changes. They use the last saved prompt. The export contains only that prompt and format metadata. Check for private text first.

In a Bash shell, set `source_db` and `target_db` to the respective library paths. Run the first command on the source Mac and the second on the receiving Mac. Move only the encrypted file between machines and share the password separately.

```bash
read -r -s -p 'New transfer password: ' password
printf '%s\n' "$password" | Voxt settings export-rewrite --db "$source_db" --password-stdin rewrite.voxtsettings
unset password

read -r -s -p 'Transfer password: ' password
printf '%s\n' "$password" | Voxt settings preview-rewrite --db "$target_db" --password-stdin rewrite.voxtsettings
unset password
```

Use a strong single-line password of 8 to 1,024 bytes. Export requires a new file. The preview accepts only an encrypted file with one Rewrite prompt. It prints both prompts as JSON to standard output, so keep terminal logs private. A full library backup contains unencrypted history.

## Apply or undo a Rewrite prompt

Quit Voxt and back up the target library. Writes require an existing library and settings saved by the current version. Start with a review. Check both prompts before copying the token from the output of that command.

```bash
read -r -s -p 'Transfer password: ' password
printf '%s\n' "$password" | Voxt settings apply-rewrite --db "$target_db" --password-stdin rewrite.voxtsettings
read -r -p 'Reviewed token: ' token
printf '%s\n' "$password" | Voxt settings apply-rewrite --db "$target_db" --password-stdin --expect "$token" rewrite.voxtsettings
unset password token
```

Stop after the review to cancel. A changed source file or destination invalidates the review. The library keeps one encrypted previous Rewrite prompt in a separate document and updates it in the same transaction. A new change replaces the previous undo record when `replacesUndo` is true. Repeating the same value leaves the record intact.

To undo, use `undo-rewrite` in both commands and omit the filename. Use the password for the last applied file and a new token from the undo review. Undo keeps all other settings and refuses to overwrite a prompt edited since import. A successful undo consumes its record. Keep the password until you no longer need to undo.

## Changing a setting

Voxt reads the document once when it starts, keeps it in memory, and writes the whole document back on every change it makes. A change made while Voxt runs is therefore not seen, and the next change from the app overwrites it. So:

1. **Quit Voxt** (menu bar icon → Quit Voxt, or ⌘Q). Closing the window is not enough while "Keep running when the window closes" is on.
2. **Find the database and check it is there.** `sqlite3` creates an empty database at a path that does not exist, so check first:

   ```sh
   cat "$HOME/Library/Application Support/VoxtNew/location.json" 2>/dev/null   # a "dir" here is the data folder in use
   DB="$HOME/Library/Application Support/VoxtNew/voxtnew.db"                   # or "<dir>/voxtnew.db"
   test -f "$DB" && echo found || echo "no database at $DB"
   ```

   If the database is not found, stop here. Do not run the following commands until `DB` points to the existing database.

3. **Back up the database**: copy `voxtnew.db`, with `voxtnew.db-wal` and `voxtnew.db-shm` if they exist.
4. **Change one field at a time** with SQLite's JSON functions, instead of replacing the document, and check each step:

   ```sh
   sqlite3 "$DB" "SELECT count(*) FROM documents WHERE key = 'settings:app';"          # must print 1
   sqlite3 "$DB" "UPDATE documents SET doc = json_set(doc, '$.overlay.position', 'top'), updated_at = CAST(strftime('%s','now') AS INTEGER) * 1000 WHERE key = 'settings:app'; SELECT changes();"   # must print 1
   sqlite3 "$DB" "SELECT json_valid(doc), json_type(doc, '$.overlay.position'), json_extract(doc, '$.overlay.position') FROM documents WHERE key = 'settings:app';"   # must print 1|text|top
   ```

   Write each value with the type its table gives: a string as a SQL string (`'top'`), a boolean as `json('true')`, an integer as `json('30')`, a number as `json('0.9')`, an array or object as `json('[...]')` or `json('{...}')`. `json_type` then reports `text`, `true`/`false`, `integer`, `real` (or `integer` for a whole number), `array` or `object`. `json_set` adds a field that is missing.
5. **Start Voxt** and check the page the setting is on.

### What Voxt does with what it reads

- **Valid JSON is not enough: every value must also have its expected type.** A known field with the wrong type, such as `"true"` (a string) for a boolean, `1.5` for an integer, or an object for a field that holds JSON as a string, causes Voxt to load the defaults for all settings; the next settings update persists those defaults, losing every setting, the language model setups and the finished setup guide. A document that is not valid JSON is treated the same way. Check `json_valid` and `json_type` before you start Voxt.
- A field it does not know is dropped at the next save.
- Write names exactly as in the tables (`keepHistory`). `json_set` with `keephistory` adds a second field beside `keepHistory`, and which of the two Voxt then reads is not something to rely on.
- A missing field takes its default.
- Values the tables mark as clamped, snapped or "else …" are put back in range at start.
- Most other values are not checked. A shortcut Voxt cannot parse, or the id of a service you did not set up, leaves that feature without a working shortcut or model until you fix it on its page.

### Rolling back

- Quit Voxt and copy the backup files back (delete `-wal` and `-shm` if the backup had none).
- Without a backup: Settings → Storage → Reset all settings. If Voxt does not start, quit it and delete the row (`DELETE FROM documents WHERE key = 'settings:app';`); the setup guide then runs again. Either way the language model setups are forgotten (their keys stay in the Keychain).

## Shared with other apps

Voxt shares four values with the other apps on this Mac that use its model library, in the `settings.json` listed above. `family.follow` says, per key, whether Voxt uses the shared value (a key that is missing follows). While it follows, the shared value wins and the field below is not used. Editing the shared file changes every app that follows it; this page does not cover its format.

| Shared key | Voxt's own field |
|---|---|
| `general.language` | `general.language` |
| `network.proxy` | `network.proxy` |
| `network.hfEndpoints` | `network.hfEndpoints` |
| `models.root` | none (the model folder) |

To make Voxt use its own value, set `family.follow."<key>"` to `false` as well, for example `json_set(doc, '$.family.follow."general.language"', json('false'), '$.general.language', 'zh-Hans')`.

## The settings

Paths are JSON paths in the document; "Default" is a fresh install's value. Types: `string`, `bool`, `integer` (a whole number; `1.5` is a type error), `number` (may have a fraction), arrays and objects as shown. "absent" means the field is left out of the document.

### Values that several fields use

- **Shortcut**: an object `{"keys": "...", "trigger": "..."}`, never a bare string. `keys` is modifiers and at most one key joined with `+`, for example `RightOption`, `RightOption+Shift`, `Control+RightOption`, `Control+Option+V`, `Fn+Shift`, `Mouse3`. Modifiers: `Control`, `Option`, `Shift`, `Command`, each optionally `Left…` or `Right…`, and `Fn` (no side). Keys: letters, digits, `F1`–`F20`, `Space`, `Return`, `Tab`, `Escape`, `Delete`, arrows, punctuation, `Mouse3`–`Mouse32`. `trigger` is `tap` (the default; anything else becomes `tap`), `double` or `long`. Changing keys here does not check them against other apps' shortcuts; the Shortcuts page does.
- **Language**: a language code such as `en`, `zh`, `zh-Hans`, `zh-Hant`, `ja`.
- **Speech model** (`asr`): a model id from the Speech models page, or the id of a speech service you set up; `""` uses the recommended installed model.
- **Language model** (`llm`): the `id` of an entry of `providers.llm` (`openai`, `codex`, `ollama`, `omlx`, `deepseek`, …); `""` is Automatic, the first one set up. `features.translate.fallback` takes the same ids, but there `""` means no fallback.

### General (Settings → General)

| Path | Type | Default | Allowed values | On the page |
|---|---|---|---|---|
| `general.language` | string | `""` | `""` (follow the system), `en`, `zh-Hans` | App language |
| `general.mainLanguage` | string | `""` | a language code; `""` = from the app language | Main language |
| `general.otherLanguages` | array of strings | `[]` | language codes | Other languages |
| `general.copyResult` | bool | `false` | | Also copy the result to the clipboard |
| `general.menuBar` | bool | `true` | | Show in the menu bar |
| `general.hideDock` | bool | `false` | `true` hides Voxt from the Dock | Show in the Dock (inverted) |
| `general.closeToTray` | bool | `true` | | Keep running when the window closes |
| `general.launchAtLogin` | bool | `false` | | Open at login |
| `features.hidden` | array of strings | `[]` | `translate`, `rewrite`, `app-enhancement`, `notes`, `meetings` | Shown features (inverted). A hidden feature's shortcuts are off |

### Appearance (Settings → Appearance)

| Path | Type | Default | Allowed values | On the page |
|---|---|---|---|---|
| `appearance.theme` | string | `system` | `system`, `light`, `dark`, `transparent` (else `system`) | Theme |
| `appearance.palette` | string | `#0d9384` | `#rrggbb` (else the default) | Theme |
| `appearance.windowTransparency` | integer | `8` | 5–15 percent (clamped), used by `transparent` | Theme |
| `appearance.scale` | number | `1` | `0.9`, `1`, `1.1`, `1.25` (snapped to the nearest) | Interface size |
| `appearance.font` | string | `""` | `""` (`default`/`sans`, system font), `serif` (`Charter, Songti SC`), `mono` (`monospace`) (else `""`); applies to reading surfaces (live text, answer cards, history details, notes, meeting captions and transcripts) | Font |
| `appearance.reduceMotion` | bool | `false` | | Reduce motion |
| `appearance.opening` | bool | `true` | | Play the opening at start (shown off and resting while Reduce motion is on, which skips the opening; the saved choice comes back when it is off) |
| `appearance.openingMillis` | integer | `2000` | 3000, 2000, 1000 | Opening speed: a slider of three stops from the turtle (the opening in 3 s) to the rabbit (1 s), along the same timeline; the row shows only while Play the opening at start is on and Reduce motion is off |
| `appearance.rail` | bool | `false` | `true` shows the sidebar as icons only | Sidebar |
| `appearance.railChosen` | bool | `false` | the user chose names and icons | Sidebar |
| `appearance.sidebarWidth` | number | `0` | 0 (default) or 170–320 (clamped) | Dragging the sidebar's edge |
| `appearance.historyDetailWidth` | number | `0` | 0 (default) or 290–350 (clamped) | Dragging the edge of History's detail panel |
| `appearance.closedSections` | array of strings | `[]` | sidebar sections the user closed | The sidebar's section headers |
| `appearance.lookingBackClosed` | bool | `false` | `true` folds Looking back to its title row | Home's Looking back title |

### Privacy (Settings → Privacy)

| Path | Type | Default | Allowed values | On the page |
|---|---|---|---|---|
| `privacy.keepHistory` | bool | `true` | | Keep a history |
| `privacy.keepAudio` | bool | `false` | | Keep recordings in History. Long dictations can use a private temporary file during capture regardless of this setting. With History on, failed or cancelled recordings are still kept for seven days for Retry. |
| `privacy.logText` | bool | `false` | | Write text to the log |
| `privacy.sendWindow` | bool | `false` | a screenshot of the window you speak into goes with the text to a language model that reads images; needs Screen Recording; a model that takes no images gets the text alone | Send a screenshot |
| `privacy.sendClipboardImage` | bool | `false` | Rewrite sends the image you copied (⌘C) with what you said; copied text and copied files that are not images are not sent; with text selected only the text goes, unless `sendClipboardImageWithSelection` is on | Send a copied image |
| `privacy.sendClipboardImageWithSelection` | bool | `false` | off so an image you copied earlier cannot take over a text rewrite | Text and a copied image together |
| `privacy.historyAccess` | bool | `false` | | Let programs on this Mac read the history ([history-access.md](history-access.md)) |
| `privacy.historySelection` | bool | `false` | | Also include the text you selected |

### History (History → History settings)

| Path | Type | Default | Allowed values | On the page |
|---|---|---|---|---|
| `history.cleanupOff` | bool | `false` | `true` keeps every entry | Clean up automatically (inverted) |
| `history.keepDays` | integer | `0` (= 90) | `365`, `180`, `90`, `30`, `7`; any other = 90 | Keep entries for |
| `history.keepCount` | integer | `0` (no limit) | `0`, `50`, `100`, `300`, `500`, `1000`; any other = no limit | Keep at most |
| `history.audioDir` | string | `""` | a folder; `""` = `audio/` in the data folder | Storage location |

### Audio (Settings → Audio)

| Path | Type | Default | Allowed values | On the page |
|---|---|---|---|---|
| `audio.devices` | array of strings | `[]` | capture device ids, preferred first; `[]` = the system's input | Microphone list (also the menu bar) |
| `audio.deviceNames` | object, string → string | `{}` | device id → name, for `audio.devices` only | (kept by Voxt) |
| `audio.muteOutput` | bool or absent | absent (= on) | | Mute system audio while recording |
| `audio.sounds` | bool | `true` | | Sounds |
| `audio.startSound`, `audio.stopSound` | string | `""` | `""` (default), `none`, `system:<macOS sound name>`, a built-in sound's id | Sounds |
| `audio.soundVolume` | integer | `0` (= 70) | 1–100 percent; negative = muted | Sounds |
| `audio.liveResult` | bool | `false` | `true` keeps the live text instead of recognising the recording again | Recognise the whole recording again (inverted) |
| `audio.vad.off` | bool | `false` | | Skip silence (inverted) |
| `audio.clean.off` | bool | `false` | | Optimise sound (inverted) |
| `audio.uploadMB` | integer | `0` | MB per upload to a speech service that takes whole files (OpenAI, Doubao): a longer recording goes in pieces of at most this size; 0 = the service's limit (25 MB for OpenAI, 100 MB for Doubao) | Upload size limit |
| `audio.maxSeconds` | integer | `0` | seconds; 0 = no limit | Recording length limit (shown in minutes) |

**Silence detection and sound clean-up, for troubleshooting only.** These fields have no UI and are absent from a fresh install's document. Leave them absent: Voxt then uses the effective default in the table. It also uses the effective default for `0` or a value outside the range; a few values are capped instead, as noted.

| Path | Type | Effective default | Range | Meaning |
|---|---|---|---|---|
| `audio.vad.onsetDB` | number | `10` | over 0; above 60 becomes 60 | dB above the noise floor where speech starts |
| `audio.vad.offsetDB` | number | `6` | over 0; above `onsetDB` becomes `onsetDB` | dB above the noise floor where speech continues |
| `audio.vad.minLevelDB` | number | `-60` | under 0; below -120 becomes -120 | dBFS under which a frame is never speech |
| `audio.vad.hangoverMS` | integer | `300` | over 0 | ms of quiet before speech ends |
| `audio.vad.leadMS` | integer | `300` | over 0 | ms kept before the first speech |
| `audio.vad.tailMS` | integer | `300` | over 0 | ms kept after the last speech |
| `audio.vad.longGapMS` | integer | `1000` | over 0 | a pause longer than this many ms is shortened… |
| `audio.vad.gapKeepMS` | integer | `400` | over 0; above `longGapMS` becomes `longGapMS` | …to this many ms |
| `audio.vad.preRollMS` | integer | `300` | over 0 | ms sent to a streaming speech model from before the speech starts |
| `audio.vad.maxHoldMS` | integer | `5000` | over 0 | a stream starts anyway after this many ms without speech |
| `audio.clean.highPassOff` | bool | `false` | | turns the low-cut filter off |
| `audio.clean.levelOff` | bool | `false` | | turns the level stage off |
| `audio.clean.highPassHz` | number | `80` | over 0, at most 1000 | the low-cut filter's corner, Hz |
| `audio.clean.targetDB` | number | `-23` | -120 to under 0 | dBFS a quiet voice is raised to… |
| `audio.clean.maxGainDB` | number | `12` | over 0, at most 40 | …by at most this many dB |
| `audio.clean.loudDB` | number | `-12` | -120 to under 0; below `targetDB` becomes `targetDB` | dBFS above which a loud voice is lowered… |
| `audio.clean.maxCutDB` | number | `6` | over 0, at most 40 | …by at most this many dB |
| `audio.clean.noiseCeilDB` | number | `-50` | -120 to under 0 | dBFS the noise floor is never raised above |
| `audio.clean.ceilingDB` | number | `-1` | -120 to under 0 | dBFS no sample exceeds |

### Overlay (Settings → Appearance → Overlay style; its own section until wall 181)

| Path | Type | Default | Allowed values | On the page |
|---|---|---|---|---|
| `overlay.position` | string | `bottom` | `bottom`, `top` (else `bottom`) | Position |
| `overlay.margin` | number | `96` | 0–400 points (clamped) | Distance from the edge |
| `overlay.opacity` | number | `0.8` | 0.5–1 (clamped) | Opacity |
| `overlay.radius` | number | `24` | 0–40 points (clamped) | Corner radius |
| `overlay.showTime` | bool | `false` | | Show recording time |
| `overlay.hideLiveText` | bool | `false` | | Show live text (inverted) |
| `overlay.liveLines` | bool | `true` | `false` = one line that scrolls | Live text layout |
| `overlay.face` | string | `""` | `""` = as Appearance: the dark face with a dark theme, or with a system or transparent theme while the system is dark, else the light face; `"light"` = the light face: white, Voxt's blue for the icon, the waveforms and what you said; `"dark"` = the dark face. An earlier `overlay.dark: true` loads as `"dark"` | Colours |
| `overlay.dark` | bool | absent | read only: an earlier Voxt's dark face; `true` loads as `overlay.face: "dark"`, and Voxt no longer writes it | — |
| `overlay.align` | string | `""` | `""` = the pill's top row centred; `"left"` = it starts at the left, with the live text. The live text always starts at the left. Any other value loads as `""` | Alignment |

### Shortcuts (each feature's page)

| Path | Type | Default | On the page |
|---|---|---|---|
| `features.transcribe.hotkeys` | array of shortcuts | `[{"keys": "RightOption", "trigger": "tap"}]` | Transcribe → Shortcut |
| `features.translate.hotkeys` | array of shortcuts | `[{"keys": "RightOption+Shift", "trigger": "tap"}]` | Translate → Shortcut |
| `features.rewrite.hotkeys` | array of shortcuts | `[{"keys": "Control+RightOption", "trigger": "tap"}]` | Rewrite → Shortcut |
| `features.meeting.hotkeys` | array of shortcuts | absent (none) | Meetings |
| `features.pasteLast` | shortcut | `{"keys": "Control+Option+V", "trigger": "tap"}` | Transcribe → Paste the last result |
| `features.cancel` | shortcut | `{"keys": "Escape", "trigger": "tap"}` (tap only; `"keys": ""` = off) | Transcribe → Cancel recording |
| `features.note` | shortcut | `{"keys": "RightCommand", "trigger": "tap"}` (tap only; `"keys": ""` = off) | Notes |
| `features.taskCapsule` | bool | absent (`false`) | Settings → Tasks → Show floating task capsule. When off, an unseen reply or failure appears briefly in the top right. Click a result to open its task, drag to move the group, hover to pause dismissal, or click × at the upper right to dismiss. The task shortcut and approval prompts stay available. |
| `features.task` | shortcut | absent (off) | Settings → Tasks → Shortcut. Choose Tap (default), Double tap, or Long press (hold to record, release to stop). Double tap and Long press require Accessibility access. Choose a preset, select Custom… to press or type a shortcut, or select Off. |
| `features.taskModel.provider` | string | absent (official DeepSeek) | Choose a saved model in Tasks. “Add another model…” opens Settings → Language models. Save the model, close Settings and select it in Tasks. The model must support streaming and tool calls through the OpenAI Chat Completions API. Voxt reads only that service’s key from the Keychain. |
| `features.taskModel.baseURL` | string | absent (official endpoint) | The selected API root. Use HTTPS or a loopback HTTP server. If the service is removed or its address changes, select a model again before sending. |
| `features.taskModel.model` | string | absent (shown as `deepseek-flash`) | The model ID selected for tasks. The built-in and configured official Flash choices share one menu entry. Follow-ups require the same service, address and model as the original task. |
| `features.taskDir` | string | absent (`~/Voxt Tasks`) | Settings → Tasks → Task folder |
| `features.taskBackup` | bool | absent (`false`) | Settings → Tasks → Back up the task folder. Before each turn, save the existing files except .trash to a local ZIP in `harness/Backups`. Voxt stores symbolic links as links without following them. Special files such as named pipes cause the backup to fail. A failed backup prevents the request. Before each backup Voxt removes unlocked partial ZIPs older than 24 hours. Limits are 10,000 entries, 256 MiB per turn and 1 GiB of archives. Move old archives out manually. Files outside the task folder are excluded. |
| `features.taskComputer` | bool | absent (`false`) | Tasks → Task settings → Control Mac apps and browsers. When opening a page, Voxt checks /Applications for Google Chrome first and then Microsoft Edge. If neither is available and Safari is installed, Voxt asks for confirmation before using `open -g` to request that macOS open the URL in Safari without activating it. This can use existing sign-ins and does not grant page access. The Chrome download option opens the official download page and declines the original request. Retry after installing a browser. An open Safari window can be controlled separately through the Mac app tool with explicit permission. Chrome and Edge use a muted, isolated browser with its own temporary profile for opening pages, reading visible text, filling fields and clicking labeled buttons. It does not attach to personal tabs. In Computer permissions, Check and set up checks Accessibility and Screen Recording for the signed DSH Computer Use helper. It reveals the helper in Finder and opens the first missing permission. Enable the helper in System Settings and return to Check again. Background browsing needs neither permission. Only grant Screen Recording if you need DSH screenshots. The separate Mac app tool supports reading accessibility controls, filling a field or activating a control in a running Mac app. The main task can open an exact HTTPS link in a direct request such as “Open https://example.org/” in the isolated browser without prompting again. Other URLs, page reads, clicks, fills and Mac app actions still ask first, independently of file approvals. The separate Harness Computer Use process starts on demand and requests session access to the app. Voxt never selects a permanent grant. Turning this off closes idle task processes and leaves system permissions unchanged. Change it after running tasks finish. This does not connect a mail or calendar account. |
| `features.taskMailProfile` | bool | absent (`false`) | Tasks → Task settings → Keep mailbox sign-ins. After you approve a Gmail or Outlook sign-in window, Chrome or Edge stores site data in a local Voxt profile per browser and provider, outside the task library. Subsequent tasks still ask to open the mailbox. The provider may ask you to sign in again. Switch off to use temporary windows, then choose Remove mailbox data to clear all saved Voxt mailbox profiles on this Mac. Personal profiles are unaffected. |
| `features.taskAsk` | bool | `true` | Settings → Tasks → Ask before changing other files: dsh requests approval to write or edit a file outside the task folder (except temporary folders). For an outside move, rename or deletion, review the exact command before approving it. A shell approval covers the entire command. This setting does not block reading or network access. Off, it asks for nothing: it can change or delete anything the account can |
| `features.taskToldAll` | bool | absent (`false`) | Set by Got it on the Tasks page: the user read what a task may do, and which model receives what it reads. Changing the task model resets this acknowledgement. No task is sent before acknowledgement. |
| `features.taskToldSGLive` | bool | absent (`false`) | Set with `features.taskToldAll`: `true` if the notice was about an SGLive gateway (`VOXTNEW_SGLIVE`), which sends pictures of the screen, and `false` if it was about DeepSeek Harness. If Voxt starts with the other one, it clears `features.taskToldAll` and shows the notice again. |
| `features.strictShortcuts` | bool | `false` | Settings → Shortcuts → Strict shortcuts: only the starting feature's shortcut stops a recording |
| `features.returnFinishes` | bool | `true` | Settings → Shortcuts → Return finishes a recording: Return stops a Transcribe, Translate, Rewrite or Tasks recording (not a note's). A task waits for you to check the transcript and press Return again to send; off, Return reaches the app. Until 2.1.3 it was `features.transcribe.returnFinishes`, Transcribe's alone, which a document without this field still keeps |

With task folder backups on, **Undo file changes…** lets you select one file from the latest turn on a task card. Review the path before confirming. The folder comparison can include changes from other apps. Voxt keeps the displaced file in `.trash` and refuses to overwrite later edits. After restarting Voxt, use the ZIP archives to recover files manually.

Voxt saves previous versions for built-in edits and writes in the backed-up folder. It also saves an existing file before an individually approved edit or write outside that folder, even when folder backups are off. A failed copy blocks that edit. Shell commands do not create individual versions.

**Run file** is available for executable UTF-8 scripts up to 256 KiB with a shebang. Review the first six lines (up to 400 characters) and inspect the full script in Finder before confirming. Voxt runs a temporary copy with your account permissions and the original working directory. Scripts that locate files relative to their own path may behave differently. Use **Stop program** to cancel. Voxt stops the process group after five minutes, on the next turn, on task deletion or on quit. A process that deliberately detaches may survive. Binary executables can only be revealed in Finder.

Use **Show previous versions** on the task card to find copies in `harness/home/Versions/<session>`. Copy a version to a new name to keep later edits. Versions survive task deletion. Find them in **Settings → Tasks → Show backups → File versions**. Each file is limited to 256 MiB and all versions together to 1 GiB, separate from the ZIP limit. Move older copies out to free space.

Settings → Shortcuts → presets set the four main shortcuts at once; no field stores the preset, Voxt recognises it from the keys.

### Experimental (Settings → Experimental)

| Path | Type | Default | On the page |
|---|---|---|---|
| `features.tasksOn` | boolean | `false` until enabled under Settings → General → Shown features → Tasks or Settings → Experimental → Tasks with DeepSeek Harness. Finish or cancel installation and stop any active tasks and background services first. Turning it off closes idle task processes and hides Tasks without deleting history or preferences. If the installed DeepSeek Harness is newer than the supported release, choose Install for Voxt to install a separate signed copy under the Voxt data directory in `harness/desktop/<version>`. This leaves the shared app unchanged. |
| `features.sessionsOn` | boolean | `false`: no session row on the cards, no session list in the menu bar menu, and the session shortcuts do nothing (sessions are an experiment). While on with `privacy.keepHistory` on, the session list is kept over a restart in the database's `sessions` document; with history off it is not saved | Settings → Experimental → Sessions (experimental) |
| `features.sessions` | array of 4 shortcuts: Go to session 1, 2, 3 (go to that session when it exists; set only in the settings file, the page lists Next session alone), then Next session (the next one in the list, around) | `[{"keys": ""}, {"keys": ""}, {"keys": ""}, {"keys": "Option+Tab", "trigger": "tap"}]` (tap only; `"keys": ""` = that shortcut off) | Settings → Experimental → Sessions |
| `tuning.asr.piecesAfterSec`, `tuning.asr.pieceMinSec`, `tuning.asr.pieceMaxSec`, `tuning.asr.earlyPiecesAfterSec`, `tuning.asr.earlyPieceMinSec`, `tuning.asr.earlyPieceMaxSec`, `tuning.asr.pauseMinMS` | integers | absent or `0`: the speech model's own (60, 20, 45 s; early 20, 10, 25 s; 300 ms). Below zero is `0`; a shortest piece not below the longest keeps the model's range | Settings → Experimental → Speech pieces |
| `tuning.clean.partWords`, `tuning.clean.partsTogether`, `tuning.clean.earlyCleanAfterSec`, `tuning.clean.liveBlockChars`, `tuning.clean.liveContextChars`, `tuning.clean.headPauseMS`, `tuning.clean.headAsks`, `tuning.clean.headKeep`, `tuning.clean.liveMaxTerms` | integers | absent or `0`: Voxt's own (300 words, 4, 45 s, 300, 300, 500 ms, 20, 3, 30 terms) | Settings → Experimental → Dictation clean-up |
| `tuning.clean.separateParts`, `tuning.clean.carrySentence`, `tuning.clean.liveOnLocalLLM` | bools | `false` | Clean up each piece on its own; Carry an unfinished sentence to the next piece; Clean up as you speak with a model on this Mac |
| `tuning.meeting.summaryWindowWords` | integer | absent or `0`: 3,000 words | Settings → Experimental → Meetings. The summary chunk size, used only when the model cannot take the whole meeting. The correction's parts, turns and requests at once are the dictation clean-up's: `tuning.clean.partWords`, `tuning.clean.separateParts`, `tuning.clean.partsTogether` |
| `tuning.meeting.correctThinking` | string | `""`: `low`; `none`, `medium`, `high` | Thinking for the correction |
| `tuning.meeting.overlapOnLocalLLM` | bool | `false` | Correct during the last pass with a model on this Mac |
| `tuning.meeting.afterStop` | bool | `false` | Work only after the meeting ends: no correction or summary while it records |
| `tuning.meeting.summaryChars` | integer | absent or `0`: 1,200 characters per 20 minutes of meeting, 1,200 to 3,600 | Summary length: the summary text's limit |
| `tuning.meeting.summaryInWindows` | bool | `false` | Summarise in chunks of `summaryWindowWords`, then join, even when the model takes the whole meeting |
| `tuning.meeting.summaryLive` | string | `""`: nothing while it records; `warm`, `notes`, `append` | Summary while recording: `warm` sends the meeting so far for one token every part, `notes` summarises each part as a turn and writes the whole summary in one more turn after the end, `append` summarises each part as a turn, only the last after the end, and joins the parts |
| `tuning.meeting.summaryLiveMinutes` | integer | absent or `0`: 10 | Minutes per part while recording |

### Transcribe, Translate and Rewrite (their pages in the sidebar)

Each of `features.transcribe`, `features.translate` and `features.rewrite` has:

| Field | Type | Default | Meaning |
|---|---|---|---|
| `asr` | string | `""` | Speech model (see above) |
| `llm` | string | `""` | Language model (see above) |
| `prompt` | string | `""` | Your rules: added to the built-in prompt |
| `showCard` | bool | `false`; Rewrite `true` | Show the result in a card instead of inserting it |

And their own fields:

| Path | Type | Default | Allowed values | On the page |
|---|---|---|---|---|
| `features.transcribe.enhance` | bool | `true` | | Clean up with a language model |
| `features.transcribe.cleanup` | bool | `true` | | Basic clean-up |
| `features.transcribe.structure` | bool | `false` | | Structure |
| `features.transcribe.cleanAfterStop` | bool | `false` | | When to clean up → After you stop: `true` sends nothing to the language model until Stop. With it `false`, a dictation costs more requests and input tokens (a block goes again each time it gains a sentence); a language model on this Mac, or a clean-up that sends a picture, waits for Stop all the same |
| `features.transcribe.cleanByTurn` | bool | `false` | | When to clean up → Balanced: clean up finished sentences: with `cleanAfterStop` off, `true` sends no head start request for the whole text at pauses, only the sentences one by one; `false` sends both (the default, Fastest: clean up at each pause). `cleanAfterStop` wins over it |
| `features.transcribe.recleanSentences` | integer | `2` | `0` or more: how many sentences of the text cleaned while you speak go back to the language model with the text left at Stop | none (settings file only) |
| `features.endWord` | string | `""` | a word that ends the recording; `""` = off (streaming speech models only) | Transcribe → End with a word |
| `features.translate.target` | string | `""` | a language code; `""` = English, or Chinese when the main language is English | Target language |
| `features.translate.cleanup` | bool | `true` | | Basic clean-up |
| `features.translate.fallback` | string | `""` | a language model id; `""` = none | Language models → Translate asks first (on the Translate page until the tuning change) |
| `features.rewrite.cleanup` | bool | `true` | | Clean up the instruction |
| `features.rewrite.polishInstruction` | bool | `true` | | Polish the instruction like Transcribe |
| `features.cardSizes` | object, string → integer | `{}` | `transcribe`/`translate`/`rewrite` → `0` small, `1` medium, `2` large, `3` fill (the available work-area width) | The feature page's card size |
| `features.cardFrames` | object, string → `{w, h}` | `{}` | `transcribe`/`translate`/`rewrite` → the answer card's width and height in points, as its edges were dragged; picking a size on the feature's page clears it | Dragging the answer card's edges or corners |

### Meetings (Meetings → settings)

`features.meeting` has `hotkeys`, `asr`, `llm` and `prompt` as above. The meeting `prompt` is the summary template; besides `{{USER_MAIN_LANGUAGE}}` and `{{TRANSCRIPT_RECORD}}` it takes `{{SUMMARY_CHARS}}`, the summary’s length limit: 1200 characters per 20 minutes of meeting, from 1200 to 3600 (a window’s summary, when the meeting goes window by window, 1200). The table lists the rest:

| Path | Type | Default | Allowed values | On the page |
|---|---|---|---|---|
| `features.meeting.mode` | string | `""` | `""` (meeting: microphone and system audio), `translate` (a meeting with each line translated), `captions` (Subtitles: captions with their translation, microphone and system audio), `recording` (microphone only, the audio kept). `subtitles` (system audio only) is a choice saved by an earlier version; it is kept until you pick another | Capture mode |
| `features.meeting.lang` | string | `""` | a language code; `""` = the main language | Spoken language |
| `features.meeting.correctionStyle` | string | `""` | correction rules for the language model; `""` = the built-in rules | Transcript correction |
| `features.meeting.nextContext` | string | `""` | free text for the next meeting (topic, names, terms); the meeting that starts takes it as its own context and this is cleared | Meetings → Context for the next meeting |
| `features.meeting.noDetect` | bool | `false` | | Detect meetings (the switch is on while this is `false`). The detected-meeting card’s “Don't remind me again” saves `true`; enable this switch again to restore detection |
| `features.meeting.autoStart` | bool | `false` | | Start recording automatically (shown while Detect meetings is on; also set by the card's menu). Feishu/Lark, DingTalk, WeCom, Slack and Discord always require confirmation after two minutes of microphone use because they can also record voice messages |
| `features.meeting.hideFromSharing` | bool | `false` | | Hide from screen sharing |
| `features.meeting.powerSaving` | bool | `false` | `true` recognises meetings on the Neural Engine with Cohere Transcribe 2 instead of the speech model, with Nemotron 3 telling speakers apart. It can be set only once the chosen model and Nemotron 3 are downloaded and loaded, not during a meeting, and turns off when that model is deleted | Settings → Experimental → Power-saving meeting mode |
| `features.meeting.powerSavingModel` | string | `""` | `ane.cohere-2b`, `ane.cohere-nano`; `""` = 2B. Locked while Power-saving meeting mode is on | Settings → Experimental → Power-saving meeting mode → Model |
| `features.meeting.powerSavingLiveOnly` | bool | `false` | `true` keeps a power-saving meeting's live transcript when it ends, with no final pass (Reprocess transcript still runs one) | Settings → Experimental → Power-saving meeting mode → Keep the live transcript |
| `features.meeting.collapsed` | bool | `false` | | The overlay's compact layout |
| `features.meeting.translateTarget` | string | `""` | a language code or `""` for Automatic | Live translation target |
| `features.meeting.presentationSeconds` | integer | `0` (3) | `3`, `5`, or `8` (`0` is 3): the phrase length after which a caption ends at its last punctuation; without punctuation it ends at twice this length, at most 8 seconds. Only Subtitles reads it. The meeting language model edits and translates each phrase before it appears in the overlay. | Presentation captions |
| `features.meeting.liveSpeakers` | bool | `false` | `true` uses a local model to number remote voices while recording a meeting. This works independently of the MOSS setting below. | Live speaker labels |
| `features.meeting.speakers` | bool | `false` | `true` numbers remote speakers after the meeting with MOSS-Transcribe-Diarize, independently of live labels; a document from before version 8 gets `true` | Speaker labels |
| `features.meeting.noFinalPass` | bool | `false` | `true` skips re-recognising the meeting afterwards | (no settings row) |
| `features.meeting.noAutoSummary` | bool | `false` | `true` skips the summary when a meeting ends | (no settings row) |

**Match voiceprints after meetings** is off each time Voxt starts. Voxt never
imports this permission from settings. Without it, the usual speaker labels,
overlap matching and manual names still work.

Voiceprints may count as biometric data. Check local requirements and get
permission from participants before each meeting and before reprocessing a
recording. For Chinese or English meetings, turn on MOSS speaker labels and
the final pass. In Meeting settings, turn on voiceprint matching, confirm
permission and select the local [3D-Speaker CAM++ ONNX model](https://huggingface.co/csukuangfj/speaker-embedding-models/blob/0743f301363dec56491a490f6d6cbc9d67f9a3bf/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx).
Voxt checks the file and does not download it for you.

Voxt compares remote voices on this Mac across sections of one recording.
It skips transcripts with saved names and preserves confirmed live labels
when a meeting ends. It does not save or upload voiceprints. The transcript
keeps the resulting numbers, which can be wrong. Turning off matching or
quitting Voxt stops matching without undoing saved labels. The recording's
retention settings are separate.

When retranscription combines a named turn with an unlabeled one, Voxt may
leave the new line anonymous. For example, if Pat spoke for four seconds
and the next second had no label, Voxt won't attribute the full five seconds
to Pat. The saved name stays in the meeting.

### Dictionary (Dictionary page)

| Path | Type | Default | Meaning |
|---|---|---|---|
| `dictionary.enabled` | bool | `true` | Use the dictionary at all |
| `dictionary.asrHints` | bool | `true` | Send the terms to the speech model as hints |
| `dictionary.glossary` | bool | `true` | Glossary for the language model |
| `dictionary.speechContext` | string | `""` | Free text about the speech (who speaks, about what) for the speech model |
| `dictionary.notes` | string | `""` | The personal dictionary: Markdown sent to the language model of the three features |
| `dictionary.notesOff` | bool | `false` | Keep the personal dictionary out of the prompt |
| `dictionary.learn` | bool | `true` (off when kept from before settings version 7) | Learn from my corrections (suggest terms) |
| `dictionary.autoAdd` | bool | `false` | Auto-add close spelling corrections to mixed-case names such as WeChat when learning is on. Save the original spelling as an alias. Delete the learned term to undo and keep future matches for review in this profile. |

### App enhancement (App enhancement page)

| Path | Type | Default | Meaning |
|---|---|---|---|
| `appEnhancement.enabled` | bool | `true` | Use App enhancement |
| `appEnhancement.browsers` | array of `{"bundleID": string, "name": string}` | `[]` | Browsers added to the built-in ones, whose tab address Voxt reads |

### Speech models and language models

| Path | Type | Default | Allowed values | On the page |
|---|---|---|---|---|
| `models.keepLoaded` | string | `""` | `""` (Automatic), `5m`, `15m`, `30m`, `1h`, `quit` | Speech models → Keep models loaded |
| `models.hidden` | array of strings | `[]` | speech model ids | Speech models → Hide |
| `models.faster` | object, string → bool | `{}` | speech model id → on; absent = on while the draft is installed, except the 6bit (its draft came with the 8bit's download, so it stays off until switched on) | Speech models → Speed-up model |
| `models.llmWait` | string | `""` | `""` (Automatic: 20 s to a minute, longer for long text), `1m`, `2m`, `5m`, `10m`, `30m`, `60m`, `none` (no limit); another `<n>m` for 1–60 also works; after it the recognised text is inserted | Language models → Wait for the language model |
| `models.llmSwitch` | bool | `false` | | Language models → Switch models when one fails |
| `models.llmOrder` | array of strings | `[]` | language model ids; models not in it follow in the page's order | Language models → order list under Switch models when one fails |
| `providers.llm` | array of providers | `[]` | one entry per language model service | Language models (one card per service set up) |
| `providers.asr` | array of providers | `[]` | one entry per speech service | Speech models → online services |

A provider is an object. Set the key on the page; an entry without one fails its connection test.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `id` | string | required | The service (`openai`, `codex`, `ollama`, `omlx`, `doubao`, …), one entry per `id`. More custom servers beside `custom` are `custom-2`, `custom-3`, …, each with its own address, model and key (Keychain account `llm.custom-2`, …) |
| `endpoint` | string | the service's | API root (`https://…/v1`, or `http://localhost:…` for a server on this Mac); for a speech service its URL |
| `model` | string | the service's | Model name |
| `apiFormat` | string | `""` | `""` chat completions, `responses` the Responses API (OpenAI and custom only), `messages` the Messages API (Anthropic only) |
| `appID` | string | `""` | Doubao's App ID (speech, older console) |
| `recognitionPrompt` | string | `""` | A speech service's recognition hint, with `{{USER_MAIN_LANGUAGE}}`, `{{USER_OTHER_LANGUAGES}}`, `{{DICTIONARY_TERMS}}` |
| `generation` | object | absent | A language model's request settings, below |

In `generation`, an absent field leaves Voxt's or the service's default. A field marked "or absent" distinguishes absent from `0`: `0` is sent as `0`. Voxt does not check the numbers: it sends them as they are, the service decides which values it accepts, and a value it rejects can make requests fail. `jsonSchema` and `extraBodyJSON` that are not a JSON object are left out of the request without an error (the page checks them only when you save there).

| Field | Type | Meaning |
|---|---|---|
| `maxOutputTokens` | integer or absent | Most tokens in an answer |
| `temperature` | number or absent | Sampling temperature |
| `topP` | number or absent | Top P |
| `topK` | integer or absent | Top K |
| `minP` | number or absent | Min P |
| `seed` | integer or absent | Random seed |
| `stop` | array of strings | Stop sequences |
| `presencePenalty` | number or absent | Presence penalty |
| `frequencyPenalty` | number or absent | Frequency penalty |
| `repetitionPenalty` | number or absent | Repetition penalty |
| `logprobs` | bool | Ask for log probabilities |
| `topLogprobs` | integer or absent | How many top log probabilities |
| `responseFormat` | string | `""` plain text, `json`, `jsonSchema` (with `jsonSchema`) |
| `jsonSchema` | string | The schema **as a string of JSON**, not a nested object |
| `thinking` | string | `""` Voxt's default, `off`, `on`, `effort` (with `thinkingEffort`), `budget` (with `thinkingBudget`) |
| `thinkingEffort` | string | `minimal`, `low`, `medium`, `high` |
| `thinkingBudget` | integer | Thinking tokens |
| `thinkingOffUnder` | integer | Inputs shorter than this many characters use Voxt's default thinking; `0` never |
| `verbosity` | string | OpenAI only: `""`, `low`, `medium`, `high` |
| `keepAlive` | string | Ollama only: how long it keeps the model loaded, such as `5m` |
| `includeUsage` | bool or absent | oMLX only: usage in stream events; absent = on |
| `promptCache` | bool | Anthropic's Messages API only: the system prompt goes to its prompt cache; absent = off |
| `warmUp` | bool | The other APIs: at record start, Transcribe's clean-up or Translate's prompt is sent for one output token (16 on the Responses API) so that it is in the service's prompt cache; absent = off |
| `outputCapRatio` | number | Output limit, times the input: the most output tokens are this times the last user message's estimated tokens, at least 16; a smaller `maxOutputTokens` wins; Transcribe's clean-up and Translate only, and not while the model thinks; absent, `0` or below zero = no cap |
| `extraBodyJSON` | string | Request parameters: a JSON object **as a string**, merged into the request last (JSON merge patch: its keys win, `null` removes a field) |

### Updates and network (Settings → About, Speech models → Network)

| Path | Type | Default | Allowed values | On the page |
|---|---|---|---|---|
| `updates.beta` | bool or absent | absent (= on while running a beta) | | Beta updates |
| `updates.noAutoCheck` | bool | `false` | | Check for updates automatically (inverted) |
| `network.proxy` | string | `""` | `""` (automatic), `direct`, a proxy URL | Speech models → Network… |
| `network.hfEndpoints` | string | `""` | `""`/`auto`, `official`, `mirror`, or URLs | Speech models → Network… |

### Kept by Voxt

Voxt writes these itself. Do not edit them; they are listed so that every field of the document is known.

| Path | Type | Meaning |
|---|---|---|
| `version` | integer | The document's schema version; Voxt rewrites it |
| `setup.done` | bool | The setup guide is finished |
| `setup.tried` | bool | Legacy flag for Home's removed Try area; old settings still load, and new behavior ignores it |
| `setup.rewriteBoxOpens` | integer | Successful Rewrite input-box opens, capped at three for the first-use tip |
| `setup.rewriteBoxTipDismissed` | bool | Got it dismissed the Rewrite input-box tip for good |
| `setup.sessionSwitchTotal` | integer | Every session switch the user makes (a shortcut, a session on the card, or a new session); stays on this Mac |
| `setup.sessionReturns` | integer | Session switches that came back to a session with a card; stays on this Mac |
| `setup.systemAudio` | string | System Audio Recording as Voxt last found it, as no call reads it: `""` before Voxt asked, `"granted"` or `"denied"` from the helper's self-test, `"asked"` when the test could not tell |
| `updates.lastCheck` | string (RFC 3339 time) or absent | When the last update check succeeded |
| `updates.available` | string | Newest GitHub release found by a check-only build, kept across restarts until installed or cleared |
| `updates.dismissed` | string | Legacy version whose sidebar "is available" card was dismissed |
| `network.proxyUser` | string | A custom proxy's user name (its password is in the Keychain) |
| `network.proxyAuthHost` | string | The proxy host that user name is for |
| `family.follow` | object, string → bool | Which shared values Voxt follows ([Shared with other apps](#shared-with-other-apps)); the one field here you may change |
| `family.migrated` | bool | The first start with the shared settings is done |
| `family.conflicts` | array of strings | Shared keys whose value differed at that start |
| `family.prompted` | array of strings | Shortcut conflicts already shown |
| `family.keysSince` | object, string → `{"keys": string, "since": RFC 3339 string}` | When each shared shortcut got its keys |
| `audio.soundPreset` | string | An old sound choice, turned into `startSound` and `stopSound` at start |

### Task drafts and handoff

- When a selected task card has keyboard focus, use the task or dictation shortcut to add another instruction, even while the task is working. Each recording ends separately. Review the draft and press Return to send. Dictation in another app stays in that app.
- With an empty task input and no selection or attachments, use the card microphone or a shortcut on the focused card. Say “task status” to see progress without sending a message to the model. Say “next task”, “switch to task 2”, “show tasks”, “stop this task” or “resume this task”. These commands act locally on the recognized words. Numbering follows the open task tabs. If the order changes during recognition, choose again.
- Stopping ends the current turn and can interrupt running commands. Resuming starts a new turn in the conversation. Check the outcome of uncertain writes and submissions before giving new instructions. A voice command cannot approve a pending action.

- Select text in another app and use the task shortcut to give instructions. Review the selection in the draft or remove it before sending.
- Drag up to four files together onto the task input. Voxt reads TXT, Markdown, CSV, PDF, PNG and JPEG locally. Only the file names and extracted text accompany your instructions when you send. macOS Vision reads text in images and up to eight scanned pages per PDF. Check OCR results before relying on them. Limits are 32 MB per file, 1 MB for plain text and 32,000 characters total. Remove the group to replace it.
- On a completed result, **Add to Notes…** opens the macOS Notes sheet. Choose where to save or cancel. To change an email, edit its draft and open it in your mail app to review and send. Edits stay in memory, including if the next turn fails. They do not update a pending browser approval.
- On macOS, new task processes use the system’s manual HTTP and HTTPS proxies when no proxy is set in the environment. Task processes pass proxy exceptions to the runtime through `NO_PROXY`. Support for address ranges and wildcard patterns depends on the runtime. PAC and automatic discovery are outside this setting.
- Public YouTube pages, search results and video links open in the temporary task browser without a saved sign-in. A busy sign-in window does not block those links. YouTube may still restrict particular videos. For your subscriptions and other account pages, use the site profile below.
- In Task settings, choose Sign in beside YouTube, GitHub, X or LinkedIn. Sign in manually, then quit the dedicated browser with ⌘Q. Each site has a separate local profile for Chrome or Edge. The selected browser must stay the same to reuse a profile. Background tasks ask before opening a link with this profile and again before reading or interacting. Remove clears only that site’s local Voxt data for both browsers. A site may require another sign-in or decline automated access.
- For a request to just open a site, the task can offer **Open in Chrome** after showing the HTTPS URL. This uses the personal Chrome profile chosen by Chrome. macOS is asked to keep the foreground app active. Chrome may select the new tab. The task receives no access to the personal page.
- When asked to sign in to Gmail or Outlook, approve the separate browser window and finish sign-in and verification there. Never paste codes or passwords into Tasks. Return to the inbox within five minutes. Once Voxt recognizes the inbox, the window minimizes and the task continues. Reading or sending requires separate approval. Other sign-in pages may require manual completion outside Tasks.
- After restoring connectivity or access, resume from the task card. If a retry would omit a file or selected text, Voxt asks you to add it again and repeat your request. The task history records that a source was used without storing a separate copy of its contents. If an action may have already submitted something, check its result first and give new instructions instead of repeating it.

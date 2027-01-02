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

The database is `voxtnew.db` in the data folder, by default `~/Library/Application Support/VoxtNew/`. If the data folder was moved in Settings → History and storage, `location.json` in that default folder names the folder in use in its `"dir"` field.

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
- Without a backup: Settings → History and storage → Reset all settings. If Voxt does not start, quit it and delete the row (`DELETE FROM documents WHERE key = 'settings:app';`); the setup guide then runs again. Either way the language model setups are forgotten (their keys stay in the Keychain).

## Shared with other apps

Voxt shares four values with the other apps on this Mac that use its model library, in the `settings.json` listed above. `family.follow` says, per key, whether Voxt uses the shared value (a key that is missing follows). While it follows, the shared value wins and the field below is not used. Editing the shared file changes every app that follows it; this page does not cover its format.

| Shared key | Voxt's own field |
|---|---|
| `general.language` | Languages → Voxt’s language |
| `network.proxy` | History and storage → Proxy |
| `network.hfEndpoints` | History and storage → Download models from |
| `models.root` | none (the model folder) |

To make Voxt use its own value, set `family.follow."<key>"` to `false` as well, for example `json_set(doc, '$.family.follow."general.language"', json('false'), '$.general.language', 'zh-Hans')`.

## The settings

Paths are JSON paths in the document; "Default" is a fresh install's value. Types: `string`, `bool`, `integer` (a whole number; `1.5` is a type error), `number` (may have a fraction), arrays and objects as shown. "absent" means the field is left out of the document.

### Values that several fields use

- **Shortcut**: an object `{"keys": "...", "trigger": "..."}`, never a bare string. `keys` is modifiers and at most one key joined with `+`, for example `RightOption`, `RightOption+Shift`, `Control+RightOption`, `Control+Option+V`, `Fn+Shift`, `Mouse3`. Modifiers: `Control`, `Option`, `Shift`, `Command`, each optionally `Left…` or `Right…`, and `Fn` (no side). Keys: letters, digits, `F1`–`F20`, `Space`, `Return`, `Tab`, `Escape`, `Delete`, arrows, punctuation, `Mouse3`–`Mouse32`. `trigger` is `tap` (the default; anything else becomes `tap`), `double` or `long`. Changing keys here does not check them against other apps' shortcuts; the Shortcuts page does.
- **Language**: a language code such as `en`, `zh`, `zh-Hans`, `zh-Hant`, `ja`.
- **Speech model** (`asr`): a model id from the Speech models page, or the id of a speech service you set up; `""` uses the recommended installed model.
- **Language model** (`llm`): the `id` of an entry of `providers.llm` (`openai`, `codex`, `ollama`, `omlx`, `deepseek`, …); `""` is Automatic, the first one set up. `features.translate.fallback` takes the same ids, but there `""` means no fallback.

### General (Settings → General and Languages)

| Path | Type | Default | Allowed values | On the page |
|---|---|---|---|---|
| `general.language` | string | `""` | `""` (follow the system), `en`, `zh-Hans` | Languages → Voxt’s language |
| `general.mainLanguage` | string | `""` | a language code; `""` = from the app language. For Chinese and Cantonese a script tag (`zh-Hans`, `zh-Hant`, `yue-Hant`) picks the characters speech is written in; without one Voxt follows the system's languages | You mostly speak; Write Chinese in |
| `general.otherLanguages` | array of strings | `[]` | language codes | Languages → You also speak |
| `general.copyResult` | bool | `false` | In this file only: Settings → How it works lists it once changed, and puts it back |
| `general.menuBar` | bool | `true` | General → Show Voxt in |
| `general.hideDock` | bool | `false` | `true` hides Voxt from the Dock | General → Show Voxt in (inverted) |
| `general.keepOnTop` | bool | `false` | `true` keeps the main window above other apps | Menu bar → Window → Keep on Top |
| `general.closeToTray` | bool | `true` | In this file only: Settings → How it works lists it once changed, and puts it back |
| `general.launchAtLogin` | bool | `false` | General → Open Voxt at login |
| `general.scaleKeys.increase` | string | absent | Keyboard chord, `off` to clear, empty for ⌘+ and ⌘= | Main window shortcut, if available |
| `general.scaleKeys.decrease` | string | absent | Keyboard chord, `off` to clear, empty for ⌘− | Main window shortcut, if available |
| `general.scaleKeys.reset` | string | absent | Keyboard chord, `off` to clear, empty for ⌘0 | Main window shortcut, if available |
| `features.hidden` | array of strings | `[]` | `notes`, `meetings`; the ids of features that had a page of the sidebar until 12-2026 (`translate`, `rewrite`, `app-enhancement`) are ignored | Legacy disabled features also lose their shortcuts. Turning their links back on in Appearance restores them |

### Appearance (Settings → Appearance)

| Path | Type | Default | Allowed values | On the page |
|---|---|---|---|---|
| `appearance.theme` | string | `system` | `system`, `light`, `dark`, `black`, `transparent` (else `system`); `black` is the neutral dark main-window palette | Theme |
| `appearance.cardTint` | string | absent | Optional `#rrggbb` tint for floating recording, transcript, translation, rewrite and task cards | Card tint |
| `appearance.palette` | string | `#0d9384` | `#rrggbb` (else the default) | Accent colour |
| `appearance.windowTransparency` | integer | `8` | 5–15 percent (clamped), used by `transparent` | In this file only; Theme → Translucent keeps it |
| `appearance.scale` | number | `1` | `0.9` to `1.25` in steps of `0.05` (snapped to the nearest) | Interface size |
| `appearance.font` | string | `serif` | `""` (`default`/`sans`, system font), `serif` (`Charter, Songti SC`), `mono` (`monospace`) (else `""`); applies to the main window and reading surfaces (live text, answer cards, history details, notes, meeting captions and transcripts). Existing documents with an empty value keep sans | Reading font |
| `appearance.reduceMotion` | bool | `false` | | Reduce motion |
| `appearance.opening` | bool | `true` | In this file only: Settings → How it works lists it once changed, and puts it back. The opening plays at the first start and at the first start of each major version, never while Reduce motion is on |
| `appearance.openingMillis` | integer | `2000` | 3000, 2000, 1000 | In this file only: Settings → How it works lists it once changed, and puts it back |
| `appearance.rail` | bool | `false` | `true` shows the sidebar as icons only | The sidebar’s own button |
| `appearance.railChosen` | bool | `false` | the user chose names and icons | The sidebar’s own button |
| `appearance.sidebarHidden` | array of strings | absent | Sidebar links hidden by Settings → Appearance → Features in the sidebar (`notes`, `transcribe`, `translate`, `rewrite`, `meetings`, `tasks`, `sglive`, `dictionary`, `snippets`). Hiding a link preserves shortcuts and saved data. Use Enable or disable features in the picker to switch off a feature. Pending approvals and an open SGLive bar temporarily restore their links. |
| `appearance.sidebarWidth` | number | `0` | 0 (default) or 170–320 (clamped) | Dragging the sidebar's edge |
| `appearance.historyDetailWidth` | number | `0` | 0 (default) or 290–350 (clamped) | Dragging the edge of History's detail panel |
| `appearance.homeStatsRange` | string | absent (last 30 days) | Period for the second usage total beside the activity calendar. | Home → Activity → period menu |
| `appearance.homeHidden` | array of strings | absent | Suggestions closed on Home, for example `"meetings"` | Home: the × of a suggestion |

### Privacy (Settings → Privacy)

| Path | Type | Default | Allowed values | On the page |
|---|---|---|---|---|
| `privacy.keepHistory` | bool | `true` | History and storage → Keep a history |
| `privacy.keepAudio` | bool | `false` | | Keep recordings in History. Long dictations can use a private temporary file during capture regardless of this setting. With History on, failed or cancelled recordings are still kept for seven days for Retry. |
| `privacy.logText` | bool | `false` | About → Include what you said in the logs |
| `privacy.sendWindow` | bool | `false` | Deprecated and ignored. No feature captures or attaches a window screenshot automatically; only a composer paste or drop attaches an image | No effect; kept for older settings documents |
| `privacy.sendClipboardImage` | bool | `false` | Deprecated and ignored. The Rewrite card always takes the clipboard's text, picture or files as it opens, and its cross takes it out | No effect; kept for older settings documents |
| `privacy.sendClipboardImageWithSelection` | bool | `false` | Deprecated and ignored. A selection's image is not attached to a Rewrite automatically | No effect; kept for older settings documents |
| `privacy.historyAccess` | bool | `false` | | Let programs on this Mac read the history ([history-access.md](history-access.md)) |
| `privacy.historySelection` | bool | `false` | In this file only: Settings → How it works lists it once changed, and puts it back. It also includes the text you selected |

### History (Settings → History and storage)

| Path | Type | Default | Allowed values | On the page |
|---|---|---|---|---|
| `history.cleanupOff` | bool | `false` | `true` keeps every entry | History and storage → Keep for → Forever |
| `history.keepDays` | integer | `0` (= 90) | `365`, `180`, `90`, `30`, `7`; any other = 90 | History and storage → Keep for |
| `history.keepCount` | integer | `0` (no limit) | `0`, `50`, `100`, `300`, `500`, `1000`; any other = no limit | In this file only: Settings → How it works lists it once changed, and puts it back |
| `history.audioDir` | string | `""` | a folder; `""` = `audio/` in the data folder | Storage location |

### Audio (Settings → Microphone and sound)

| Path | Type | Default | Allowed values | On the page |
|---|---|---|---|---|
| `audio.devices` | array of strings | `[]` | capture device ids, preferred first; `[]` = the system's input | Order of preference (also the menu bar) |
| `audio.deviceNames` | object, string → string | `{}` | device id → name, for `audio.devices` only | (kept by Voxt) |
| `audio.muteOutput` | bool or absent | absent (= off) | true or false | Mute other audio while recording (except during Voxt meetings) |
| `audio.sounds` | bool | `true` | Start and stop sounds, of a recording and of SGLive's microphone |
| `audio.startSound`, `audio.stopSound` | string | `""` | `""` (default), `none`, `system:<macOS sound name>`, a built-in sound's id | Sound: a pair of built-in sounds. macOS sounds are in this file only |
| `audio.soundVolume` | integer | `0` (= 70) | 1–100 percent; negative = muted | Volume: Quiet, Medium or Loud; a value between them is in this file only |
| `audio.liveResult` | bool | `false` | `true` keeps the live text instead of recognising the recording again | In this file only: Settings → How it works lists it once changed, and puts it back |
| `audio.vad.off` | bool | `false` | In this file only: Settings → How it works lists it once changed, and puts it back |
| `audio.clean.off` | bool | `false` | In this file only: Settings → How it works lists it once changed, and puts it back |
| `audio.uploadMB` | integer | `0` | MB per upload to a speech service. Voxt splits longer recordings into pieces of at most this size. At 0 it uses the service's limit (25 MB for OpenAI, 100 MB for Doubao, 10 minutes for Muse Voice). | In this file only: Settings → How it works lists it once changed, and puts it back |
| `audio.maxSeconds` | integer | `0` | seconds; 0 = no limit | Longest recording |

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

### Overlay (Settings → Appearance → Recording bar)

| Path | Type | Default | Allowed values | On the page |
|---|---|---|---|---|
| `overlay.position` | string | `bottom` | `bottom`, `top` (else `bottom`) | Position |
| `overlay.margin` | number | `96` | 0–400 points (clamped) | Distance from the edge. A document with the default of a while, `top` and `152`, loads as `bottom` and `96` |
| `panel.places` | object, string → `{x, y}` | absent | a screen’s name → where the recording bar, the notices, the result card and Rewrite are on it: the middle of the top edge, in parts of the work area, 0 to 1 | Drag any of them. Reset position (right-click, or More on a card) and a change of Position or Distance clear it |
| `panel.last` | string | absent | the screen dragged on last; a screen without a place of its own takes this one’s | As above |
| `overlay.opacity` | number | `0.8` | 0.5–1 (clamped) | Opacity |
| `overlay.radius` | number | `16` | 0–40 points (clamped) | In this file only: Settings → How it works lists it once changed, and puts it back |
| `overlay.showTime` | bool | `false` | | None. Kept, but no longer read: the recording bar has no time |
| `overlay.hideLiveText` | bool | `false` | Words as you speak → Off |
| `overlay.liveLines` | bool | `true` | `false` = one line that scrolls | In this file only: Settings → How it works lists it once changed. Turning on Words as you speak sets `true` |
| `overlay.face` | string | `""` | `""` = as Appearance: the dark face with a dark theme, or with a system or transparent theme while the system is dark, else the light face; `"light"` = the light face: white, Voxt's blue for the icon, the waveforms and what you said; `"dark"` = the dark face. An earlier `overlay.dark: true` loads as `"dark"` | In this file only: Settings → How it works lists it once changed, and puts it back |
| `overlay.dark` | bool | absent | read only: an earlier Voxt's dark face; `true` loads as `overlay.face: "dark"`, and Voxt no longer writes it | — |
| `overlay.align` | string | `""` | `""` or `"left"`; any other value loads as `""` | None. Kept, but the recording bar no longer reads it: its row and its text always start at the left |

### Shortcuts (Settings → Shortcuts)

| Path | Type | Default | On the page |
|---|---|---|---|
| `features.transcribe.hotkeys` | array of shortcuts | `[{"keys": "RightOption", "trigger": "tap"}]` | Transcribe |
| `features.translate.hotkeys` | array of shortcuts | `[{"keys": "RightOption+Shift", "trigger": "tap"}]` | Translate |
| `features.rewrite.hotkeys` | array of shortcuts | `[{"keys": "Control+RightOption", "trigger": "tap"}]` | Rewrite |
| `features.meeting.hotkeys` | array of shortcuts | absent (none) | Meetings: press once to start, again to end |
| `features.pasteLast` | shortcut | `{"keys": "Control+Option+V", "trigger": "tap"}` | Paste the last result |
| `features.cancel` | shortcut | `{"keys": "Escape", "trigger": "tap"}` (tap only; `"keys": ""` = off) | Cancel |
| `features.note` | shortcut | `{"keys": "RightCommand", "trigger": "tap"}` (tap only; `"keys": ""` = off) | Notes |
| `features.taskCapsule` | bool | absent (`false`) | Settings → Tasks → Show floating task capsule. When off, an unseen reply or failure appears briefly in the top right. Click a result to open its task, drag to move the group, hover to pause dismissal, or click × at the upper right to dismiss. The task shortcut and approval prompts stay available. |
| `features.task` | shortcut | `{"keys": "Control+Option+C", "trigger": "tap"}` | Press once to record a Vocode task and again to review the draft. Existing installs keep their shortcut, including no shortcut. Double tap and long press require Accessibility access |
| `features.taskModel.provider` | string | absent (official DeepSeek) | General → Model for tasks (shown while Tasks is on). It lists the services saved in Models. The model must support streaming and tool calls through the OpenAI Chat Completions API. Voxt reads only that service’s key from the Keychain. |
| `features.taskModel.baseURL` | string | absent (official endpoint) | The selected API root. Use HTTPS or a loopback HTTP server. If the service is removed or its address changes, select a model again before sending. |
| `features.taskModel.model` | string | absent (shown as `deepseek-flash`) | The model ID selected for tasks. The built-in and configured official Flash choices share one menu entry. Follow-ups require the same service, address and model as the original task. |
| `features.taskDir` | string | absent (`~/Voxt Tasks`) | Settings → Tasks → Task folder |
| `features.taskBackup` | bool | absent (`false`) | Settings → Tasks → Back up the folder before each turn. Before each turn, save the existing files except .trash to a local ZIP in `harness/Backups`. Voxt stores symbolic links as links without following them. Special files such as named pipes cause the backup to fail. A failed backup prevents the request. Before each backup Voxt removes unlocked partial ZIPs older than 24 hours. Limits are 10,000 entries, 256 MiB per turn and 1 GiB of archives. Move old archives out manually. Files outside the task folder are excluded. |
| `features.taskAccount` | string | absent (`voxt`) | `voxt` or `chrome`. Settings → Tasks → When a site needs my account, shown while Control Mac apps and browsers is on. `voxt`: a separate Chrome window in which you sign in, see `features.taskRememberMail`. `chrome`: your own Chrome, through the [Voxt extension](chrome-extension.md), for developers. The words “my Chrome” (我的 Chrome) in a request choose your own Chrome for that task whatever is set here. If it is not connected, the task says so and uses no other browser. `true` in the older `features.taskExtension` counts as `chrome`. |
| `features.taskRememberMail` | bool | absent (`false`) | Remember sign-ins. Only a sign-in that you approved can open the saved Chrome profile for that host under `~/Library/Application Support/Voxt/TaskBrowser`. Other pages use temporary storage. Turning this off stops reuse but keeps the profile. Sign out on the site to end the session. |
| `features.taskComputer` | bool | absent (`false`) | Tasks → Task settings → Control Mac apps and browsers. Offers a muted, isolated background Chrome browser with its own temporary profile for opening pages, reading visible text, filling fields, choosing from lists and clicking labeled controls. It does not attach to personal tabs. In Computer permissions, Check and set up checks Accessibility and Screen Recording for the signed DSH Computer Use helper. It reveals the helper in Finder and opens the first missing permission. Enable the helper in System Settings and return to Check again. Background browsing needs neither permission. Only grant Screen Recording if you need DSH screenshots. For a signed-in page, bring it forward and start the request with “Use Safari” or “Use Firefox” (用 Safari or 用 Firefox). That turn limits Mac control to the named app. Local search, reading, writing, editing and clarification remain available under the existing permissions. Approve the app separately. Declining either a browser or Mac action stops both channels for that turn. A new request can ask again. The separate Mac app tool supports reading accessibility controls, filling a field or activating a control in a running Mac app. The main task can open an exact HTTPS link in a direct request such as “Open https://example.org/” in isolated Chrome without prompting again. Other URLs ask first unless you allowed their site for the task. Clicks and fills ask, except ordinary ones on a site you allowed for this task. Page and Apple Mail reads have their own approvals below. The separate Harness Computer Use process starts on demand and requests session access to the app. Voxt never selects a permanent grant. Turning this off closes idle task processes and leaves system permissions unchanged. Change it after running tasks finish. This does not connect a mail or calendar account. |
| `features.taskPermission` | string | `automatic` | Settings → Tasks → Task permissions. Missing, unknown and legacy `taskAsk` values all start in **Ask before changes**. The preset is local and applies to new turns, including follow-ups. |
| `features.taskToldAll` | bool | absent (`false`) | Set by Got it on the Tasks page: the user read what a task may do, and which model receives what it reads. Changing the task model resets this acknowledgement. No task is sent before acknowledgement. |
| `features.taskToldSGLive` | bool | absent (`false`) | Set with `features.taskToldAll`: `true` if the notice was about an SGLive gateway (`VOXTNEW_SGLIVE`), which sends pictures of the screen, and `false` if it was about DeepSeek Harness. If Voxt starts with the other one, it clears `features.taskToldAll` and shows the notice again. |
| `features.sglive.on` | bool | absent (`false`) | Settings → SGLive. The section shows only if this Voxt contains SGLive. Turning it on opens nothing and leaves the microphone off. |
| `features.sglive.shortcut` | shortcut | absent (off) | Settings → SGLive → Shortcut (tap only). It opens the SGLive bar with the microphone on. After that it stops a running task, or else turns the microphone on or off. Esc also stops a task. |
| `features.sglive.largeBar` | bool | absent (`false`) | Settings → SGLive → Larger floating bar. The next time SGLive opens, the Mac bar uses larger text, buttons and captions. |
| `features.sglive.approveAll` | bool | absent (`false`) | Settings → SGLive → Ask only about money and permanent deletion. If it is off, SGLive also asks when it is not sure. Voxt starts the gateway with `--approve-all`. A change closes SGLive. |
| `features.sglive.maxSteps` | integer | absent (50) | Settings → SGLive → Most steps in one task: 10, 25, 50, 100 or 300. Any other number counts as absent. A step is one look at the screen and what SGLive does then. At the limit the task stops unfinished. A change closes SGLive. |
| `features.sglive.polish` | bool | absent (`false`) | Settings → SGLive → Polish what you say to SGLive. What you say goes through the clean-up of Transcribe, also if AI polish is off there, and SGLive shows and uses the result. The model for text clean-up gets the words. Voxt starts the gateway with `--polish-requests`. A change closes SGLive. |
| `features.sglive.model.provider` | string | absent (none chosen) | Settings → SGLive → Model. The menu has every preset model of each service that is ready, except ChatGPT sign-in, services that use the Responses or Messages format, and a plain http address of another computer. Voxt first sends the service one small test picture, and uses the model only if it names the two colours. It sends the picture again each time SGLive opens. The choice does not change the model for text clean-up. |
| `features.sglive.model.baseURL` | string | absent | The address of that service. Use HTTPS or a server on this Mac. If the address of the service changes, choose the model again. |
| `features.sglive.model.model` | string | absent | The model ID |
| `features.sglive.toldModel.provider` | string | absent | Set by Allow under What SGLive sends to the model. SGLive does not open while this field and the next two differ from `features.sglive.model`. |
| `features.sglive.toldModel.baseURL` | string | absent | The address that the user allowed |
| `features.sglive.toldModel.model` | string | absent | The model that the user allowed |
| `features.sglive.toldRecognizer` | string | absent | Set by Allow under What SGLive sends to the speech service, which shows only if the speech model of Transcribe is an online service. Another service or address asks again. |
| `features.sglive.toldRecognizerAddress` | string | absent | The address of that speech service |
| `features.strictShortcuts` | bool | `false` | In this file only: Settings → How it works lists it once changed, and puts it back. Only the starting feature's shortcut stops a recording |
| `features.returnFinishes` | bool | `true` | In this file only: Settings → How it works lists it once changed, and puts it back. While Voxt records, Return ends the recording and is not typed into your app: it stops a Transcribe, Translate, Rewrite or Tasks recording (not a note's). A task waits for you to check the transcript and press Return again to send; off, Return reaches the app. Until 2.1.3 it was `features.transcribe.returnFinishes`, Transcribe's alone, which a document without this field still keeps |

### Task permissions

Harness keeps its workspace sandbox and limited environment in every mode. It can read files in the task folder, use the network and change files in the task and temporary folders without asking. On Mac, the built-in read tool needs separate one-time permission for an ordinary file outside the task folder. Protected locations such as standard Chrome profiles, browser caches and Keychains are blocked in every preset. The preset controls additional file requests from the main task. It does not answer questions or approve screen actions, commands, patches, plugins or requests from subagents. On Mac, command reads of other user folders, temporary folders and external volumes are restricted even after approval. Commands use the task folder for temporary files and skip personal Git configuration. On Mac, the main task can ask to run a tool directly once from `~/bin`, `~/.local/bin`, `~/.cargo/bin`, `~/go/bin`, `~/.nvm/versions/node/vX.Y.Z/bin` or `~/.pyenv/versions/X.Y.Z/bin` (numeric versions only). Use its full absolute path and simple arguments. The tool must be an executable file you own, without links, setuid or setgid flags, or group or public write access. Approval gives no access to neighboring files. Tools that depend on other files in your home folder may still fail.

- **Ask before changes** asks for each change outside those folders. **Allow once** covers a single call. **This file for this turn** allows the same operation on this exact document until the turn ends. **This folder for this turn** also covers other eligible text documents directly in that folder, including overwrites. This choice is unavailable at the root of your home folder. It never covers subfolders or commands.
- **Ask before overwrites** also permits creating eligible documents. Overwrites and edits still need approval.
- **Allow document changes** also permits overwriting and editing eligible documents. Existing files still go through the version backup check.

Eligible documents are ordinary .txt, .md, .csv, .tsv and .rtf files under the home folder. Links, executables, hidden paths, Library, app bundles, startup locations and ambiguous requests require review. Voxt checks each request again. A refusal prevents automatic approval for that path this turn. An explicit new turn grant can restore it. Grants are never saved. Stopping or finishing the turn clears those for files. Changing the preset or choosing **Revoke access** clears automatic approvals for all tasks immediately, also the sites that you allowed for a task. Already approved calls are unaffected. Choose **Ask before changes** to turn off broader permissions for future turns.

**Apple Mail reads**: For a task using Mac app control, **Allow reads for this turn** lets the model read Apple Mail accessibility text and controls again, including messages you open during the turn. App access still needs separate consent. The grant expires on revocation or turn end. It never approves typing, clicking, AppleScript or shell commands.

**Sending mail.** In the isolated browser, check the sender, recipients and message before approving a send. If Voxt cannot verify a single visible sender or the draft changes before the click, send it manually. Once Voxt tries the approved click, it blocks another reviewed send for that turn. A click does not confirm delivery. Check Sent before retrying.

**Browser steps** are independent of the document preset. In the isolated browser each step is decided by what it does and where. The first step at a site asks. **Allow once** covers that step. For an open that includes the page’s text and controls, which go to your task model. **Allow this site for this task** covers opening and reading its pages, typing into ordinary fields and clicks that only find, show, sort or open something. It holds for that exact site next to others you allowed, also when you write more to the same task. It ends when you close the task, choose **Revoke access**, change the task settings or quit Voxt, and it is never saved. A new task asks again. A site you name with an HTTPS address without a query opens and reads without a question. An address that the task made up itself still asks, also on a site you allowed: opened pages, links on pages it read and addresses in your words do not count as made up, nor does the front page of the site. Text typed into a page asks too if the task read a selection, a Mac app or a page you signed in to elsewhere, or goes on after its process ended, unless your words contain it. Voxt does not follow what a task learns from files and commands. A page that may ask to sign in, or that Voxt cannot check, asks at each read. So does every step on a page whose address looks like one for signing in, paying or the safety of an account, such as `/payment` or `/security`, also at a site that you named or allowed. Where you are signed in, the task model first says whether a link that a page listed could change something, and Voxt asks if it could. A text there that the page can save as it is typed, such as a note, a document or the draft of a message, asks once more for that page: **Allow typing on this page for this task**. A form with a button that sends it, and a search, do not. Sending, submitting, buying, saving, deleting, signing in, card and ID numbers, and anything unclear always ask, each time, on every site. In a window you signed in to, a control must also show what it does: a row, a tab, a link within the page, something that expands, a search, or a button that says only something like **Next page** or **Load more**. Any other button asks each time, and so does a checkbox or list that may save at once. This is against mistakes: a site can still make a row or a tab do something else. The choice ends with that sign-in. Sites without HTTPS or on your own network always ask. If you refuse a step, the task gets the reason and may go on with others. The same step is refused without a question until you say more or the turn ends. If the card offered the whole site, your no covers the site: until you say more, only signing in there asks. The third step you refuse ends the turn.

When a page redirects, the task learns only its new address, and reading it is a new decision that shows that address, unless you allowed that site. The model receives a long page in parts, up to 100,000 characters, all taken when you allowed the read. Link addresses are included. When a page needs your account, on any site, the task can ask you to sign in. You do that yourself in a separate Chrome window and then return control. The model never gets the sign-in page. It then reads the page to see whether it worked. If the page still asks, the window stays and you can try twice more. While you have that window open later, the task waits up to a minute for you to minimize it. Sign-in, returning control and sending require separate decisions. No answer about a site is saved.

**Your own Chrome.** With Settings → Tasks → **When a site needs my account** on **Use my Chrome**, or with “my Chrome” in a request, a site that needs your account opens in your own Chrome instead, through the [Voxt extension](chrome-extension.md). The card names the site and says so. A task opens a background tab there for each site you allow or name, without switching you to it, and all other pages still open in the isolated browser. The same rules decide each step, and a site that you allowed holds for the task. So a site you name with an HTTPS address without a query opens and reads there without a question, with your sign-ins. The first click or text there asks for the site. Voxt cannot tell an address that you typed from one in a text that you pasted into the request. A task in your Chrome acts as whoever is signed in there, and Voxt cannot tell which account that is. Allowing a site covers what the task opens, reads and presses there, not requests or redirects that the page makes itself. A redirect to another site is not read. A frame on the page says that Voxt is using it. You can watch. Click or type in the page to take over: the task waits until you choose **Continue** there or go to another tab, and then reads the page again. Close the tab, or choose Stop in the extension or in Voxt, to end it.

**After an interruption.** If a browser or Mac action may already have run, check the result and give new instructions. Voxt also stops if it loses confirmation that a running task received your follow-up. It will not automatically submit those words again.

With task folder backups off, Voxt keeps the originals of a task's changes itself. Before a command or an edit it holds a copy of the files in the task folder, and puts the original of each file that the task changed or deleted in `.trash/<date and time>/`. Files that only moved are not copied. It does this for up to 5,000 files a turn. If a file cannot be kept, the task is told to copy it before changing it. `.git`, `node_modules`, `.venv`, `venv` and `__pycache__` are not kept. Until a turn ends the copies are in `harness/home/originals` of the data folder, and a later task finishes the work if DeepSeek Harness was killed.

With task folder backups on, **Undo file changes…** lets you select one file from the latest turn on a task card. Review the path before confirming. The folder comparison can include changes from other apps. Voxt keeps the displaced file in `.trash` and refuses to overwrite later edits. After restarting Voxt, use the ZIP archives to recover files manually.

Voxt saves previous versions for built-in edits and writes in the backed-up folder. It also saves an existing file before an individually approved edit or write outside that folder, even when folder backups are off. A failed copy blocks that edit. Shell commands do not create individual versions.

**Task results** show the answer and changed files before the execution details. If a task stops without a final reply, its last step and last update remain separate from the answer, even after reopening Voxt. Use **Resume task** to continue a stopped task, or type new instructions.

**Task usage** in Details shows the current turn and the conversation total reported by DeepSeek Harness. Subagent tokens are already included. Voxt does not stop a task based on its token count. Long tasks may cost more. If 25 responses in one turn lack usage data, Voxt pauses the task. You can resume with a new turn. Resume task rechecks the original browser choice and keeps the same app restriction.

Model providers bill input that repeats the start of the last request at a lower price, so Voxt leaves what it already sent unchanged as long as it can. When the file, page and app reads of the running turn pass a step of 256 KB, Voxt shortens the older ones: a result identical to a later one from the same source becomes a reference, and an older page keeps its text and control labels. When the reads and successful command output of past turns pass 256 KB together, they share a 48 KiB target: newer results stay first and omissions are marked. Short results stay intact when an omission marker would cost more. The allowance does not remove earlier model replies. During follow-ups, Voxt omits verified host instructions from earlier turns that differ from the current ones, such as superseded browser choices, from the model request. This does not rewrite the saved conversation. A very long conversation may still reach the model's limit on its first tool call. Start a new task with just the relevant context if that happens.

After you decline a browser or Mac app request, Voxt removes both tools from subsequent model requests for that turn. Two more failed attempts to use them stop the turn, even if the model changes the URL or app.

Voxt also stops a turn after three identical browser or Mac reads with unchanged results, or three repeats of a cycle of two to eight steps that contains an unchanged read. Browser read comparisons ignore fragments and query strings when the returned content is identical. Three consecutive failed cordis_inspect calls by the same agent also stop the turn, even when the arguments change.

The changed files list offers **Show in Finder** for executables, .command scripts and links. Voxt does not launch these files from the list.

Use **Show previous versions** on the task card to find copies in `harness/home/Versions/<session>`. Copy a version to a new name to keep later edits. Versions survive task deletion. Find them in **Settings → Tasks → Show backups → File versions**. Each file is limited to 256 MiB and all versions together to 1 GiB, separate from the ZIP limit. Move older copies out to free space.

A key belongs to one shortcut, however it is pressed. When two have the same keys, the first keeps them and the later one is cleared, in this order: Transcribe, Translate, Rewrite, Notes, Meetings, Vocode, Paste the last result, Cancel recording, the session shortcuts, SGLive.

Settings → Shortcuts → presets set the four main shortcuts at once; no field stores the preset, Voxt recognises it from the keys.

### Experiments (Settings → Experiments)

| Path | Type | Default | On the page |
|---|---|---|---|
| `features.tasksOn` | boolean | `true`; Settings → Appearance → Features in the sidebar → Enable or disable features → Vocode. `false` disables Vocode without deleting history or preferences. Voxt uses a signed DeepSeek Harness 0.3.0-rc.5 or later directly. If its version is unrecognized, choose Install for Voxt to install a separate signed copy under the Voxt data directory in `harness/desktop/<version>`. This leaves the shared app unchanged. |
| `features.sessionsOn` | boolean | `false`: no session row on the cards, no session list in the menu bar menu, and the session shortcuts do nothing (sessions are an experiment). While on with `privacy.keepHistory` on, the session list is kept over a restart in the database's `sessions` document; with history off it is not saved | Settings → Experiments → Sessions |
| `features.sessions` | array of 4 shortcuts: Go to session 1, 2, 3 (go to that session when it exists; set only in the settings file, the page lists Next session alone), then Next session (the next one in the list, around) | `[{"keys": ""}, {"keys": ""}, {"keys": ""}, {"keys": "Option+Tab", "trigger": "tap"}]` (tap only; `"keys": ""` = that shortcut off) | In this file only |
| `tuning.asr.piecesAfterSec`, `tuning.asr.pieceMinSec`, `tuning.asr.pieceMaxSec`, `tuning.asr.earlyPiecesAfterSec`, `tuning.asr.earlyPieceMinSec`, `tuning.asr.earlyPieceMaxSec`, `tuning.asr.pauseMinMS` | integers | absent or `0`: the speech model's own (60, 20, 45 s; early 20, 10, 25 s; 300 ms). Below zero is `0`; a shortest piece not below the longest keeps the model's range | In this file only: Settings → How it works lists it once changed, and puts it back |
| `tuning.clean.partWords`, `tuning.clean.partsTogether`, `tuning.clean.earlyCleanAfterSec`, `tuning.clean.liveBlockChars`, `tuning.clean.liveContextChars`, `tuning.clean.headPauseMS`, `tuning.clean.headAsks`, `tuning.clean.headKeep`, `tuning.clean.liveMaxTerms` | integers | absent or `0`: Voxt's own (300 words, 4, 45 s, 300, 300, 500 ms, 20, 3, 30 terms) | In this file only: Settings → How it works lists it once changed, and puts it back |
| `tuning.clean.separateParts`, `tuning.clean.carrySentence`, `tuning.clean.liveOnLocalLLM` | bools | `false` | Clean up each piece on its own; Carry an unfinished sentence to the next piece; Clean up as you speak with a model on this Mac |
| `tuning.meeting.summaryWindowWords` | integer | absent or `0`: 3,000 words | In this file only, as every `tuning` field: Settings → How it works lists it once changed, and puts it back. The summary chunk size, used only when the model cannot take the whole meeting. The correction's parts, turns and requests at once are the dictation clean-up's: `tuning.clean.partWords`, `tuning.clean.separateParts`, `tuning.clean.partsTogether` |
| `tuning.meeting.correctThinking` | string | `""`: `low`; `none`, `medium`, `high` | Thinking for the correction |
| `tuning.meeting.overlapOnLocalLLM` | bool | `false` | Correct during the last pass with a model on this Mac |
| `tuning.meeting.afterStop` | bool | `false` | Work only after the meeting ends: no correction or summary while it records |
| `tuning.meeting.summaryChars` | integer | absent or `0`: 1,200 characters per 20 minutes of meeting, 1,200 to 3,600 | In this file only: the summary text's limit |
| `tuning.meeting.summaryInWindows` | bool | `false` | Summarise in chunks of `summaryWindowWords`, then join, even when the model takes the whole meeting |
| `tuning.meeting.summaryLive` | string | `""`: nothing while it records; `warm`, `notes`, `append` | Summary while recording: `warm` sends the meeting so far for one token every part, `notes` summarises each part as a turn and writes the whole summary in one more turn after the end, `append` summarises each part as a turn, only the last after the end, and joins the parts |
| `tuning.meeting.summaryLiveMinutes` | integer | absent or `0`: 10 | Minutes per part while recording |

### Transcribe, Translate and Rewrite (Settings → each feature)

The models are on Settings → Models, the prompts, Structure and the clean-up's timing in each feature's section of Settings.

Each of `features.transcribe`, `features.translate` and `features.rewrite` has:

| Field | Type | Default | Meaning |
|---|---|---|---|
| `asr` | string | `""` | Speech model (see above) |
| `llm` | string | `""` | Language model (see above) |
| `prompt` | string | `""` | Your rules: added to the built-in prompt |
| `showCard` | bool | `false`; Rewrite `true` | Settings → Transcribe, Translate or Rewrite → Show the result in a card. Without it the result is inserted at the cursor or over the selection, and shown in a card when there is no place for it. |

And their own fields:

| Path | Type | Default | Allowed values | On the page |
|---|---|---|---|---|
| `features.transcribe.enhance` | bool | `true` | AI polish |
| `features.transcribe.cleanup` | bool | `true` | | Settings → Transcribe → Instructions → Voxt’s clean-up rules |
| `features.transcribe.structure` | bool | `false` | Settings → Transcribe → Instructions → Paragraphs and lists |
| `features.transcribe.cleanAfterStop` | bool | `false` | | Settings → Transcribe → When it polishes → After you stop: `true` sends nothing to the language model until Stop. With it `false`, a dictation costs more requests and input tokens (a block goes again each time it gains a sentence); a language model on this Mac, or a clean-up that sends a picture, waits for Stop all the same |
| `features.transcribe.cleanByTurn` | bool | `false` | | Settings → Transcribe → When it polishes → Balanced: clean up finished sentences: with `cleanAfterStop` off, `true` sends no head start request for the whole text at pauses, only the sentences one by one; `false` sends both (the default, Fastest: clean up at each pause). `cleanAfterStop` wins over it |
| `features.transcribe.cleanAskOnPunctuation` | bool | `false` | | Settings → Transcribe → Ask again when punctuation changes (shown with Fastest): fewer wrong commas and full stops. The answer asked at a pause is not taken when the final text has its words with other punctuation within; the final text is sent again, so the result comes later. A comma where the other text has a space, and the mark at the end, do not count |
| `features.transcribe.recleanSentences` | integer | `2` | `0` or more: how many sentences of the text cleaned while you speak go back to the language model with the text left at Stop | none (settings file only) |
| `features.transcribe.omitTrailingPeriod` | bool | `false` | | Formatting → Omit trailing period (strips one isolated trailing declarative period; preserves ellipses, questions, exclamations, abbreviations, and protected spans) |
| `features.transcribe.chineseSpacing` | string | `""` (`"latin"`) | `"off"`, `"latin"`, `"latin_and_digits"` | Formatting → Auto-space English & numbers (empty resolves to `"latin"`; skips Japanese Kana and non-Han scripts) |
| `features.endWord` | string | `""` | a word that ends the recording; `""` = off (streaming speech models only) | Settings → Transcribe → Say a word to stop |
| `features.translate.target` | string | `""` | a language code; `""` = the first of `general.otherLanguages`, else English, or Chinese when the main language is English | Translate into |
| `features.translate.cleanup` | bool | `true` | In this file only: Settings → How it works lists it once changed, and puts it back |
| `features.translate.fallback` | string | `""` | a language model id; `""` = none | In this file only: Settings → How it works lists it once changed, and puts it back |
| `features.rewrite.cleanup` | bool | `true` | In this file only: Settings → How it works lists it once changed, and puts it back |
| `features.rewrite.polishInstruction` | bool | `true` | In this file only: Settings → How it works lists it once changed, and puts it back |
| `features.cardSizes` | object, string → integer | `{}` | `transcribe`/`translate`/`rewrite` → `0` small, `1` medium, `2` large, `3` fill (the available work-area width) | In this file only: the size a card opens at until its edges are dragged |
| `features.cardFrames` | object, string → `{w, h}` | `{}` | `transcribe`/`translate`/`rewrite` and `recording` → the card's or the recording bar's width and height in points, as its edges were dragged; the four have one width, the first of `transcribe`, `recording`, `translate`, `rewrite`; one with a size in `features.cardSizes` keeps its own | Dragging the answer card's edges or corners |

### Meetings (Settings → Meetings)

`features.meeting` has `hotkeys`, `asr`, `llm` and `prompt` as above. The meeting `prompt` is the summary template; besides `{{USER_MAIN_LANGUAGE}}` and `{{TRANSCRIPT_RECORD}}` it takes `{{SUMMARY_CHARS}}`, the summary’s length limit: 1200 characters per 20 minutes of meeting, from 1200 to 3600 (a window’s summary, when the meeting goes window by window, 1200). The table lists the rest:

| Path | Type | Default | Allowed values | On the page |
|---|---|---|---|---|
| `features.meeting.mode` | string | `""` | the mode last picked on the meeting card, for a meeting started by hand: `meeting` (microphone and system audio), `captions` (Subtitles: captions with their translation, microphone and system audio), `recording` (Voice memo: microphone only, the audio kept); `""` = `meeting`. From earlier versions: `translate` (a meeting with each line translated) and `subtitles` (system audio only), kept until you pick another | The meeting card’s mode. A detected call always starts as a meeting, and captions Voxt offers as Subtitles, without saving it |
| `features.meeting.translateLines` | bool | `false` | `true` translates each line of a meeting | Translate each line, on the meeting card |
| `features.meeting.captionsTop` | bool | `false` | `true` has Subtitles at the top of the screen | Move to the top, in the captions’ ⋯ menu |
| `features.meeting.onlyTranslation` | bool | `false` | `true` leaves the original out of Subtitles while they are translated | Only show the translation, in the captions’ menu |
| `features.meeting.noCaptionOffer` | bool | `false` | | Offer live captions (on while this is `false`). “Don’t offer captions again” on the card saves `true` |
| `features.meeting.lang` | string | `""` | a language code; `""` = the main language | Spoken language |
| `features.meeting.correctionStyle` | string | `""` | correction rules for the language model; `""` = the built-in rules | Settings → Meetings → Correction rules |
| `features.meeting.nextContext` | string | `""` | free text for the next meeting (topic, names, terms); the meeting that starts takes it as its own context and this is cleared | Meetings → Context for the next meeting |
| `features.meeting.noDetect` | bool | `false` | | Offer to record (on while this is `false`). The detected-meeting card’s “Don’t ask again” saves `true`; enable this switch again to restore detection |
| `features.meeting.autoStart` | bool | `false` | | Start without asking (shown while Offer to record is on; also set by the card's menu). Feishu/Lark, DingTalk, WeCom, Slack and Discord always require confirmation after two minutes of microphone use because they can also record voice messages |
| `features.meeting.hideFromSharing` | bool | `false` | | Hide from screen sharing. Captions still show while you present |
| `features.meeting.powerSaving` | bool | `false` | `true` recognises meetings on the Neural Engine with Cohere Transcribe 2 instead of the speech model, with Nemotron 3 telling speakers apart. It can be set only once the chosen model and Nemotron 3 are downloaded and loaded, not during a meeting, and turns off when that model is deleted | Speech model → the one that uses less power |
| `features.meeting.powerSavingModel` | string | `""` | `ane.cohere-2b`, `ane.cohere-nano`; `""` = 2B. Locked while Power-saving meeting mode is on | In this file only |
| `features.meeting.powerSavingLiveOnly` | bool | `false` | `true` keeps a power-saving meeting's live transcript when it ends, with no final pass (Reprocess transcript still runs one) | In this file only |
| `features.meeting.collapsed` | bool | `false` | | Fold into a pill, in the meeting card’s ⋯ menu |
| `features.meeting.cardAt.x`, `features.meeting.cardAt.y` | integer | absent (the bottom right of the screen) | the meeting card’s bottom right corner on the screen, in points from the main display’s top left | Drag the meeting card |
| `features.meeting.stripAt.x`, `features.meeting.stripAt.y` | integer | absent (the edge set by `captionsTop`) | Subtitles’ own bottom right corner on the screen, in points from the main display’s top left | Drag Subtitles by their top row; Move to the top/bottom clears it |
| `features.meeting.translateTarget` | string | `""` | a language code; `""` = Translate’s until you pick one | Translate each line, on the meeting card |
| `features.meeting.presentationSeconds` | integer | `0` (3) | `3`, `5`, or `8` (`0` is 3): the phrase length after which a caption ends at its last punctuation; without punctuation it ends at twice this length, at most 8 seconds. Only Subtitles reads it. The meeting language model edits and translates each phrase before it appears in the overlay. | In this file only: Settings → How it works lists it once changed, and puts it back |
| `features.meeting.liveSpeakers` | bool | `false` | `true` uses a local model to number remote voices while recording a meeting. This works independently of the MOSS setting below. | Tell speakers apart → As they speak |
| `features.meeting.speakers` | bool | `false` | `true` numbers remote speakers after the meeting with MOSS-Transcribe-Diarize, independently of live labels; a document from before version 8 gets `true` | Tell speakers apart → After |
| `features.meeting.noFinalPass` | bool | `false` | `true` skips re-recognising the meeting afterwards | (no settings row) |
| `features.meeting.excludeVoiceInputs` | bool | `false` | Skip microphone lines labeled Me during dictation, voice tasks and spoken rewrite or translation input. Live lines must fall entirely inside one interval. Final lines need at least 90% overlap with one interval and may extend at most 250 ms on either side. System audio and other speakers stay in the summary input. Meetings store start and stop times for personal input even with this option off, so you can regenerate minutes either way. Turn this off and regenerate to include all lines. This setting does not redact transcripts sent for correction or follow-up questions. The recording and transcript stay intact. | Skip personal voice input in summaries |
| `features.meeting.noAutoSummary` | bool | `false` | `true` skips the summary when a meeting ends | In this file only: Settings → How it works lists it once changed |

**Only transcribe my voice** in Settings → Privacy also starts off and requires
separate permission. Select the local CAM++ model and a 3–12 second
WAV or M4A recording of yourself speaking alone. Voxt checks short microphone
clips on this device before sending accepted audio to the speech model for
Transcribe and voice tasks. This adds a few seconds of delay. If the check
fails, Voxt stops that input. The reference stays in memory until you turn
the switch off or quit. Voxt keeps the original file where you selected it.

Short utterances may be missed. A matching clip can contain someone else's
speech, especially when people talk over one another. Do not rely on this
filter to keep a conversation private. A configured remote speech service
can receive everything in an accepted clip. Meetings record independently.
The summary setting uses timing and microphone labels, independently of
voiceprint matching. It can skip a remark you intended to include.


Voiceprint matching (CAM++) has no control in the app and is always off.

For Chinese meetings, choose **Independent segments…** in the permission dialog to transcribe each segment without the preceding transcript. This can change the wording. Voxt aims for two-minute segments. If there is no quiet pause in the preceding ten seconds, it allows up to fifteen more seconds for the speaker to finish. If speech continues, it keeps a one-second overlap. A final segment of up to two minutes and fifteen seconds stays together unless the model runs out of output space. Voxt uses overlapping speech and local voice matching to connect speaker numbers across segments. If matching fails, later speakers without a confirmed connection to the first segment are left blank. Other languages use standard mode. Select **Choose local model…** to keep the preceding transcript as context. Both options require permission and a local model.

For a finished meeting with a saved recording, open **More → Fill missing speaker labels…**.
This action needs voiceprint matching, at least two suitable remote lines with
the same number, a blank remote line of 0.8–12 seconds and no saved names.
For lines shorter than two seconds, Voxt requires another numbered voice
for comparison and skips known overlaps. Review short suggestions in pages of up to eight. The default skips the page.
Choose **Include page** or **Review individually** to select lines for final
review. The matching time limit does not include review time.
These suggestions never become examples for other lines.
Confirm permission for this recording, then review the times and proposed
numbers. Only the final **Apply labels** writes changes. Cancel on any page
to discard all suggestions. Voxt leaves uncertain matches blank and keeps
the existing transcript, timestamps, translations, labels and summary.
**Reprocess transcript** still runs speech recognition again.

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
| `dictionary.learn` | bool | `true` (off when kept from before settings version 7) | Learn from my fixes. Close spelling corrections to mixed-case names such as WeChat become terms, with the original spelling as an alias. Delete the learned term to undo and keep future matches for review in this profile. Other corrections wait as suggestions |

### App enhancement (App enhancement page)

| Path | Type | Default | Meaning |
|---|---|---|---|
| `appEnhancement.enabled` | bool | `true` | Use App enhancement |
| `appEnhancement.browsers` | array of `{"bundleID": string, "name": string}` | `[]` | Browsers added to the built-in ones, whose tab address Voxt reads |

### Speech models and LLM services (Settings → Models)

| Path | Type | Default | Allowed values | On the page |
|---|---|---|---|---|
| `models.keepLoaded` | string | `""` | `""` (Automatic), `5m`, `15m`, `30m`, `1h`, `quit` | Models → Keep speech models loaded |
| `models.keepResident` | bool | `false` | `true` keeps a loaded Qwen3-ASR in memory while idle, so macOS does not swap it out when memory is short; other apps have that much less. Macs with Apple silicon only; a change applies the next time the model loads | Models → Stay fast when memory is short |
| `models.hidden` | array of strings | `[]` | speech model ids | In this file only: Settings → How it works lists it once changed, and puts it back. The features’ menus leave these out; the model list does not |
| `models.faster` | object, string → bool | `{}` | speech model id → on; absent = on while the draft is installed, `false` leaves it unused | In this file only: Settings → How it works lists it once changed, and puts it back |
| `models.llmWait` | string | `""` | `""` (Automatic: 20 s to a minute, longer for long text), `1m`, `2m`, `5m`, `10m`, `30m`, `60m`, `none` (no limit); another `<n>m` for 1–60 also works; after it the recognised text is inserted | In this file only: Settings → How it works lists it once changed, and puts it back |
| `models.llmSwitch` | bool | `false` | Models → If one fails: on while more than one is in the list |
| `models.llmSkip` | array of strings | absent | language model ids never switched to | Models → If one fails: the ones not in the list |
| `models.llmOrder` | array of strings | `[]` | language model ids; models not in it follow in the page's order | Models → If one fails |
| `providers.llm` | array of providers | `[]` | one entry per language model service | Models → LLM services |
| `providers.asr` | array of providers | `[]` | one entry per speech service | Models → Online speech services |

For [Meta Muse Voice](https://dev.meta.ai/docs/speech-to-text), open **Settings → Speech models → Meta Muse Voice**, enter a Meta Model API key and keep the default address and model (`muse-voice-transcribe-1.0`). Click **Test connection**, then **Save**. Voxt streams live dictation and uploads saved recordings as WAV files. If dictionary hints are enabled, Voxt sends those terms to Meta with the audio. Muse ignores free-text recognition prompts.

A provider is an object. Set the key on the page. Services that require a key fail their connection test without one.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `id` | string | required | The service (`openai`, `codex`, `ollama`, `omlx`, `doubao`, …), one entry per `id`. More custom servers beside `custom` are `custom-2`, `custom-3`, …, each with its own address, model and key (Keychain account `llm.custom-2`, …) |
| `endpoint` | string | the service's | API root (`https://…/v1`, or `http://localhost:…` for a server on this Mac); for a speech service its URL |
| `model` | string | the service's | Model name |
| `apiFormat` | string | `""` | `""` chat completions, `responses` the Responses API (OpenAI and custom only), `messages` the Messages API (Anthropic only) |
| `appID` | string | `""` | Doubao's App ID (speech, older console) |
| `recognitionPrompt` | string | `""` | A speech service's recognition hint, with `{{USER_MAIN_LANGUAGE}}`, `{{USER_OTHER_LANGUAGES}}`, `{{DICTIONARY_TERMS}}` |
| `stream` | bool or absent | absent: the service's default | Speech services only: `true` streams, `false` uploads the finished recording; language models do not use it |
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

### Updates and network (Settings → About, History and storage)

| Path | Type | Default | Allowed values | On the page |
|---|---|---|---|---|
| `updates.beta` | bool or absent | absent (= on while running a beta) | Get beta versions |
| `updates.noAutoCheck` | bool | `false` | Check for updates every day (inverted) |
| `network.proxy` | string | `""` | `""` (automatic), `direct`, a proxy URL | History and storage → Proxy |
| `network.hfEndpoints` | string | `""` | `""`/`auto`, `official`, `mirror`, or URLs | History and storage → Download models from |

### Kept by Voxt

Voxt writes these itself. Do not edit them; they are listed so that every field of the document is known.

| Path | Type | Meaning |
|---|---|---|
| `version` | integer | The document's schema version; Voxt rewrites it |
| `setup.done` | bool | The setup guide is finished |
| `setup.openingSeen` | string | The major version whose opening has played |
| `setup.tried` | bool | Legacy flag for Home's removed Try area; old settings still load, and new behavior ignores it |
| `setup.sessionSwitchTotal` | integer | Every session switch the user makes (a shortcut, a session on the card, or a new session); stays on this Mac |
| `setup.sessionReturns` | integer | Session switches that came back to a session with a card; stays on this Mac |
| `setup.picksHoldOnce` | bool | `features.translate.target` no longer holds a language an older version saved from a card or the bar |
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

## Settings without a control

These are only in the settings file: every setting taken out of the window is here, and Voxt still follows it. The first column is the path to change ([Changing a setting](#changing-a-setting)); the tables above say more. Once one of the first table differs from Voxt's own value, **Settings → How it works** lists it and can put it back.

| Setting | What it is | Values, Voxt's own first |
|---|---|---|
| `general.copyResult` | Also copy the result to the clipboard | `false` |
| `general.closeToTray` | Keep running when the window closes | `true` |
| `privacy.historySelection` | Programs that read the history also get the text you selected | `false` |
| `history.keepCount` | Most entries kept for each feature | `0` (no limit); `50`, `100`, `300`, `500`, `1000` |
| `models.llmWait` | Longest wait for the LLM service | `""` (Automatic); `<n>m` for 1–60 minutes, `none` |
| `models.hidden` | Speech models left out of the menus | `[]`; speech model ids |
| `models.faster` | Speed-up models switched by hand | `{}`; speech model id → `true` or `false` |
| `audio.vad` | Skip silence | object: `off` (`false`) and the numbers above |
| `audio.clean` | Optimise sound | object: `off` (`false`) and the numbers above |
| `audio.liveResult` | Use the live text as the result | `false` |
| `audio.uploadMB` | Upload size limit | `0` (the service’s limit); MB |
| `overlay.face` | Recording bar colours | `""` (as Appearance); `light`, `dark` |
| `overlay.radius` | Corner radius | `16`; 0–40 |
| `appearance.opening` | Play the opening at start | `true` |
| `appearance.openingMillis` | Opening speed | `2000`; `3000`, `1000` |
| `overlay.liveLines` | Live text on several lines | `true`; `false` is one line |
| `features.returnFinishes` | Return finishes recording | `true` |
| `features.strictShortcuts` | Strict shortcuts | `false` |
| `features.translate.cleanup` | Basic clean-up for Translate | `true` |
| `features.rewrite.cleanup` | Clean up what you say to Rewrite | `true` |
| `features.rewrite.polishInstruction` | Polish what you say to Rewrite | `true` |
| `features.meeting.presentationSeconds` | Longest caption in Subtitles | `0` (3); `3`, `5`, `8` |
| `features.translate.fallback` | Translate asks first | `""` (none); a language model id |
| `features.tasksOn` | Vocode | `true`; `false` disables Vocode |
| `features.cardSizes` | Size a card opens at | `{}`; `transcribe`, `translate`, `rewrite` → `0` small to `3` fill |
| `features.sessions` | Shortcuts of sessions 1 to 3 | four shortcuts; the first three are only here |
| `features.meeting.powerSavingModel` | Model of power-saving meetings | `""` (`ane.cohere-2b`); `ane.cohere-nano` |
| `features.meeting.powerSavingLiveOnly` | Power-saving meetings keep the live transcript | `false` |
| `appearance.windowTransparency` | Window transparency | `8`; 5–15 |
| `tuning.asr.piecesAfterSec` | Split recordings longer than | `0` or absent: Voxt’s own |
| `tuning.asr.pieceMinSec` | Shortest piece | `0` or absent: Voxt’s own |
| `tuning.asr.pieceMaxSec` | Longest piece | `0` or absent: Voxt’s own |
| `tuning.asr.pauseMinMS` | Shortest pause to cut at | `0` or absent: Voxt’s own |
| `tuning.asr.earlyPiecesAfterSec` | Split recordings longer than (Fastest) | `0` or absent: Voxt’s own |
| `tuning.asr.earlyPieceMinSec` | Shortest piece (Fastest) | `0` or absent: Voxt’s own |
| `tuning.asr.earlyPieceMaxSec` | Longest piece (Fastest) | `0` or absent: Voxt’s own |
| `tuning.clean.partWords` | Part size for a long text | `0` or absent: Voxt’s own |
| `tuning.clean.partsTogether` | Parts sent at once | `0` or absent: Voxt’s own |
| `tuning.clean.earlyCleanAfterSec` | Clean up piece by piece past (Fastest) | `0` or absent: Voxt’s own |
| `tuning.clean.separateParts` | Clean up each piece on its own | `false` |
| `tuning.clean.carrySentence` | Move a cut sentence to the next piece | `false` |
| `tuning.clean.liveBlockChars` | Block size (Balanced) | `0` or absent: Voxt’s own |
| `tuning.clean.liveContextChars` | Earlier text sent with a block (Balanced) | `0` or absent: Voxt’s own |
| `tuning.clean.headPauseMS` | Pause before sending (Fastest) | `0` or absent: Voxt’s own |
| `tuning.clean.headAsks` | Most sends per recording (Fastest) | `0` or absent: Voxt’s own |
| `tuning.clean.headKeep` | Requests kept running (Fastest) | `0` or absent: Voxt’s own |
| `tuning.clean.liveMaxTerms` | Largest dictionary for cleaning up while you speak | `0` or absent: Voxt’s own |
| `tuning.clean.liveOnLocalLLM` | Clean up while you speak with a model on this Mac | `false` |
| `tuning.meeting.correctThinking` | Thinking for the correction | `""` (`low`); `none`, `medium`, `high` |
| `features.meeting.noAutoSummary` | Leave the meeting summary to you | `false` |
| `tuning.meeting.summaryChars` | Summary length | absent or `0`: 1,200 characters per 20 minutes of meeting, 1,200 to 3,600 |
| `tuning.meeting.summaryWindowWords` | Summary chunk size | absent or `0`: 3,000 words |
| `tuning.meeting.summaryInWindows` | Summarise in chunks | `false` |
| `tuning.meeting.summaryLive` | Summary while recording | `""`: nothing while it records; `warm`, `notes`, `append` |
| `tuning.meeting.summaryLiveMinutes` | Minutes per part while recording | absent or `0`: 10 |
| `tuning.meeting.afterStop` | Work only after the meeting ends | `false` |
| `tuning.meeting.overlapOnLocalLLM` | Correct during the final pass with a model on this Mac | `false` |

How it works does not list these:

| Setting | What it is | Values, Voxt's own first |
|---|---|---|
| `audio.startSound`, `audio.stopSound` | A macOS sound instead of a built-in one | `system:<macOS sound name>` |
| `audio.soundVolume` | A volume between Quiet, Medium and Loud | `0` (70); 1–100, negative is muted |
| `features.meeting.noFinalPass` | Meetings keep the live transcript, without the last pass | `false` |
| `providers.llm[…].apiFormat` | How a language model service is called | `""` chat completions; `responses`, `messages` |
| `providers.llm[…].generation` | Request settings but thinking and extra parameters, which its dialog has: `maxOutputTokens`, `temperature`, `promptCache`, `warmUp` and the others above | absent |
| `providers.asr[…].recognitionPrompt` | A speech service's recognition hint | `""` |

# Updating App enhancement rules from the command line

`Voxt app-enhancement rules` reads and updates your App enhancement groups (`appctx:rules`) while Voxt runs, so a script or a coding agent can add or adjust per-app and per-website rules without restarting Voxt.

## The command

The executable is the app itself. Voxt must be running:

```sh
VOXT=/Applications/Voxt.app/Contents/MacOS/Voxt
$VOXT app-enhancement rules > rules.json
$VOXT app-enhancement rules set rules.json
$VOXT app-enhancement rules set --merge patch.json
```

- `rules` prints the current App enhancement rules as formatted JSON.
- `rules set FILE` validates `FILE` and replaces all App enhancement groups with it.
- `rules set --merge FILE` validates `FILE`, replaces any existing group with a matching `id` as a whole (in place, preserving group order), appends groups with new `id`s, and keeps all other existing groups untouched. Matching groups are replaced as whole objects, not patched field-by-field: include every field you want to keep on each group in `FILE`.

The saved rules take effect immediately: the next dictation reads the updated in-memory rule book, the document is persisted to the library before the command returns, and an open App enhancement page refreshes immediately. Voxt does not restart.

When the App enhancement page holds an unsaved edit, an uncommitted website/bundle/custom-key draft, or an open Delete group dialog, `rules set` is refused with exit code 4 and changes nothing. Finish the edit in Voxt, then run the command again.

## JSON format

The file must be UTF-8 JSON of at most 1 MB matching the `appctx:rules` schema:

```json
{
  "version": 1,
  "groups": [
    {
      "id": "g-wechat",
      "name": "WeChat",
      "enabled": true,
      "prompt": "Keep it short and casual. No greetings or sign-offs.",
      "apps": [
        { "bundleId": "com.tencent.xinWeChat", "name": "WeChat" }
      ],
      "autoKey": "Return",
      "features": {
        "transcribe": true,
        "translate": false,
        "rewrite": true
      }
    },
    {
      "id": "g-safari-slack",
      "name": "Slack in Safari",
      "enabled": true,
      "prompt": "Team chat tone; wrap code identifiers in backticks.",
      "urls": ["app.slack.com"],
      "features": {
        "transcribe": true,
        "translate": false,
        "rewrite": true
      },
      "transcribeCleanup": "on"
    }
  ]
}
```

Field rules checked on every `set`:

- `version`: optional (defaults to `1` when omitted); any explicit value other than `1` (including `null`) is refused.
- `groups`: required array (use `[]` to clear all groups with `rules set`). The resulting formatted document must stay within the 1 MB limit (including after `--merge`).
- `id`: required, unique, non-empty string of at most 250 bytes, with no leading or trailing whitespace, not `.` or `..`, and containing no `/`, `\`, NUL, or CR/LF.
- `name`: display name (trimmed; empty shows as Untitled).
- `enabled`: required boolean; whether the group is active.
- `prompt`: scene prompt layered on top of each feature's own rules (may use composer variables such as `{{APP_NAME}}`).
- `apps`: array of `{"bundleId": "...", "name": "..."}`; each `bundleId` must be non-empty and contain no spaces or `/`.
- `urls`: website rules such as `github.com`, `*.notion.so`, or `mail.google.com/mail/*` (validated the same way as the App enhancement page).
- `autoKey`: optional key pressed after inserting, such as `Return` or `Command+Return` (validated and canonicalised; modifier-only, `Fn`, and mouse buttons are refused).
- `features`: required object `{"transcribe": bool, "translate": bool, "rewrite": bool}`.
- `transcribeCleanup`: optional override for Transcribe clean-up: `""` (follow global setting), `"on"`, or `"off"`.
- Unknown JSON fields and trailing data are refused so typos such as `bundle_id` or `auto_key` fail fast instead of being silently dropped.

## Updating rules from an agent

You can ask a coding agent to add or tweak per-app rules while Voxt keeps running:

1. Read the current groups first so the agent reuses existing group IDs and order:
   ```sh
   $VOXT app-enhancement rules > /tmp/voxt-rules.json
   ```
2. To add or update one or a few groups safely without risking other groups, write a small JSON file containing the complete group objects (including `enabled`, `features`, and any existing `name`, `apps`, `urls`, or `autoKey` you want to keep, since `--merge` replaces matching `id`s whole) and run:
   ```sh
   $VOXT app-enhancement rules set --merge /tmp/voxt-patch.json
   ```
3. To reorder or remove groups, edit the full document from step 1 and run:
   ```sh
   $VOXT app-enhancement rules set /tmp/voxt-rules.json
   ```

Do not edit `voxtnew.db` directly while Voxt runs: the running app reads from its in-memory rule book and can overwrite external database changes on the next UI save.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Done. |
| 2 | Wrong arguments. |
| 3 | Voxt is not running. |
| 4 | The command stopped: invalid UTF-8, invalid JSON or rule fields, file over 1 MB, an unsaved edit in the App enhancement page, a store error, or stdout failed. stderr says which. |
| 5 | The file does not exist or cannot be read. |

## Privacy

The command reads `FILE` itself and talks to the running Voxt through `app-enhancement.sock` in the default data folder (`~/Library/Application Support/VoxtNew`, mode 0600 Unix socket on macOS; authenticated loopback endpoint on Windows). Voxt reads none of your folders. The app log records only group counts and byte size, never prompts, group names, apps, or website rules.

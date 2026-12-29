# Importing dictionary terms from the command line

`Voxt dictionary import` adds terms to your dictionary from a file, the same way Dictionary → Import… does. Use it from a script: to keep a list of names and terms in a file you edit and import it again, or to add the corrections you find when you review your transcripts.

## The command

The executable is the app itself. Voxt must be running:

```sh
VOXT=/Applications/Voxt.app/Contents/MacOS/Voxt
$VOXT dictionary import terms.csv
$VOXT dictionary import --dry-run terms.csv
$VOXT dictionary import terms.txt --json
```

- `FILE` is read as Dictionary → Import… reads it, by its extension:
  - CSV (any other extension): the columns `term`, `aliases`, `note`, `enabled`, by a header that names them (also `词条`, `别名`, `备注`, `启用`) or in that order. Aliases are separated by commas or semicolons.
  - Text (`.txt`): a term per line, `Term = alias, alias` for aliases, `#` for a comment.
  - A Voxt 1.x dictionary export (`.json`).
- `--dry-run` says how many terms the import would add and update, and saves nothing.
- `--json` prints the result as one JSON object (`added`, `updated`, `skipped`, `dry_run`) instead of a sentence.

The import merges as Dictionary → Import… does. A spelling you do not have yet (ignoring case) is added with the file's aliases, note and switch. A spelling you have gets the aliases it lacked, and the file's note only when it had none. Nothing is removed or turned off. Rows without a term are skipped and counted. Importing the same file again changes nothing.

When the import saves terms, Voxt refreshes the Dictionary page and shows the same toast as Import…. The next dictation uses the new terms: sessions read the dictionary when they start.

## The personal dictionary

The Personal dictionary view holds Markdown that goes into the language model's prompt. Two commands read and replace it while Voxt runs:

```sh
$VOXT dictionary notes > notes.md
$VOXT dictionary notes set notes.md
```

- `notes` prints the Markdown as it is saved.
- `notes set FILE` replaces all of it with the file, which must be UTF-8 text of at most 1 MB. To add a row, print the Markdown, edit the file and set it again.

The next dictation's prompt has the new text, and an open Dictionary page shows it. Voxt does not restart. Do not edit the settings file instead: the running app does not read it again and writes over it.

When the Personal dictionary view holds an edit that is not saved yet, `notes set` is refused with exit code 4 and changes nothing. Finish the edit in Voxt, then run the command again.

## Updating the dictionary from an agent

You can hand a wrong transcript to a coding agent and let it fix the dictionary while Voxt keeps running. Give the agent this page, then tell it what you said and what Voxt wrote:

```text
Update my Voxt dictionary.
I said:      繁齐
Voxt wrote:  凡奇
```

The agent keeps one text file of terms, for example `~/voxt-terms.txt`, adds a line with the right spelling first and the wrong one after `=`, and imports the file:

```text
繁齐 = 凡奇
```

```sh
$VOXT dictionary import ~/voxt-terms.txt
```

The next dictation uses the term. Importing the whole file again is safe: terms you already have are not added twice.

Use a term for a name or a word with one right spelling. Use the personal dictionary for a rule that needs a condition, such as "write `pre` for `pray` when the talk is about a presentation": the agent prints the Markdown with `notes`, adds a row and saves it with `notes set`.

Two limits:

- The commands add and replace; they do not remove a term or an alias. Remove one on the Dictionary page.
- Do not let the agent edit Voxt's database or settings file. The running app does not read them again, so the change needs a restart and can be lost.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Done (or counted, with `--dry-run`). |
| 2 | Wrong arguments. |
| 3 | Voxt is not running. |
| 4 | The import stopped, or its JSON result could not be written: the file is not a CSV or text list of terms or a Voxt 1.x export, the dictionary could not be saved, or stdout failed. For `notes`: the file is not UTF-8 text or is over 1 MB, or the Personal dictionary view holds an unsaved edit. stderr says which. |
| 5 | The file does not exist or cannot be read. |

## Privacy

The command reads the file itself and sends its name and bytes to the running Voxt over the same local transport as `Voxt transcribe`. On macOS, `dictionary.sock` is a mode-0600 Unix socket in `~/Library/Application Support/VoxtNew`. On Windows, the file in the app data folder holds a loopback address and a random access token for the running instance. Voxt reads none of your folders. A successful answer contains only the counts; a failed answer returns the file name and detailed error to the command so it can explain what went wrong. The app log contains only the counts and a generic failure, never the file name, terms, or detailed error. Files over 8 MB are refused both by Dictionary → Import… and by the command.

`notes` returns the personal dictionary's Markdown through the same local endpoint. The settings file in that folder holds the same text and is readable by the same account, so the command opens nothing new. The app log has only the size of a saved personal dictionary, never its text.

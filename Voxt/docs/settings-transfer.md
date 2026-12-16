# Move settings between desktops

Open **Settings → Storage → Manage sync…**. Use **Import settings…** to bring over a prompt or dictionary while keeping the receiving computer's history, meetings, recordings and credentials. Automatic sync starts off.

| Goal | File | What happens on the receiving computer |
| --- | --- | --- |
| Copy selected settings once | `.voxtsettings` | Review the differences, resolve conflicts and apply the selected changes. |
| Recover settings from a library | `.voxtlibrary` via **Import settings…** | Voxt reads a private copy and previews just the selected settings. |
| Restore the whole library | `.voxtlibrary` via **Full library backup and restore** | Voxt replaces history, meetings, dictionaries and shared settings on restart. It keeps local device, privacy and provider preferences and stops sync. |
| Keep selected categories in sync | One encrypted `.voxtsync` snapshot per sending device | Voxt checks a folder that you share between devices. It merges independent edits and asks you to resolve conflicts. |

## Copy settings once

1. On the source device, select the categories you want. The defaults include prompts and speech context, language and cleanup preferences, dictionaries, app and website rules, and snippets. You can also select interface preferences, services without keys, model choices and shortcuts.
2. Check the contents of the selected categories, especially free text. A prompt or snippet may contain personal information. Enter a strong transfer password and choose **Export settings…**. A blank password creates a **readable JSON file**. A full library backup is **always unencrypted** and contains private history.
3. Move the file to the receiving device. Send the password separately. Open **Manage sync…**, select the categories to bring in, enter the password if needed and choose **Import settings…**.
4. Compare each conflict and choose **Keep local** or **Use incoming**. Check the skipped items and mappings. If the file or the destination data changed during review, preview it again. **Cancel** leaves the library unchanged.
5. Choose **Apply settings**. Review the result before continuing on another computer. To undo a change, open **Version history**, choose **Review restore** and check what will change. A restore can replace later edits to portable fields. Up to ten local restore points are kept.

![Category selection and file transfer](screenshots/settings-transfer.png)

Provider addresses need separate approval. Voxt skips a change if it cannot confirm the account has no saved credential. API keys, sign-in tokens, microphones, privacy settings and model files stay on the device. Select installed models and apps locally. On a device with a single dictionary, choose which source dictionary to use.

![Choosing between two Rewrite prompts in Simplified Chinese](screenshots/settings-transfer-conflict-zh.png)

## Set up folder sync

Use a new folder outside the Voxt data directory. Keep the live SQLite database, its side files, backups and the local `.voxt-sync` directory out of that folder. Your folder provider transports the files. Voxt does not sign in to a cloud account.

1. Start with **Send only** on one computer and **Receive only** on the other. Select the same categories and enter the same password on each. A password is required for folder sync.
2. Use **Review sync** for a single exchange. For ongoing changes choose **Set up automatic sync**, inspect the preview and confirm. The desktop app saves the sync password in the system credential store. It checks for changes after three quiet seconds while running. Folder propagation can take longer.
3. Verify a test edit in the receiving app before enabling **Two-way sync**. Independent changes can merge. For a conflict, review the local and incoming versions, select a value and confirm. A conflicting file copy or an older revision can stop the exchange. Keep both copies while checking the folder.
4. **Turn off sync** on each device to stop automatic updates. Ignoring a device here only filters its file on this computer. To remove access, change the folder permissions and set up a new folder with a new password.

A local recovery key lives alongside the private recovery data. Protect that directory as you would the rest of the library. Anyone with access to both the shared files and their password can read and write snapshots. Keep a separate backup before upgrading an older database. A client that upgrades a database can make it unreadable to older clients.

## Command line and verification

From `Voxt/`, build the standalone tool with `go build -o ./build/voxt-sync ./cmd/voxt-sync`. Use the MyGo SQLite library for your platform as described in [Development](development.md). The Windows CLI builds separately from the desktop client. It does not install a Windows GUI or speech runtime. The CLI skips provider address changes on systems where it cannot verify credential absence.

Run `./build/voxt-sync --help` for all options. Quit Voxt before using the CLI to write a database. Use `--db` to point at a disposable copy for testing. Omit `--db` only when you intend to use the configured library. To supply a password via standard input, pass `--password-file -`. Preview output can contain private text.

```sh
./build/voxt-sync selftest
python3 scripts/verify-settings.py --cli ./build/voxt-sync
python3 scripts/verify-watch.py --cli ./build/voxt-sync
python3 scripts/verify-replicas.py --cli ./build/voxt-sync
```

These checks use synthetic libraries and temporary folders. Before a release, test with two physical machines and the intended folder provider. Verify an edit in each direction, concurrent changes, restart, reconnect, wrong password, cancel, restore and disabling sync. Confirm that each computer retains its own history and credentials.

For UI checks, run `go test -count=1 -run '^TestSettingsTransfer' ./app`. With `VOXTNEW_SNAPSHOTS` set to an empty directory, the tester saves English and Chinese screenshots. For a manual exchange between builds, set `VOXT_SYNC_UI_SAMPLE` to an absolute scratch folder and run `TestSettingsTransferClientExchange` with `VOXT_SYNC_UI_ROLE` set in turn to `mac-send`, `win-return` and `mac-verify`. Transfer only the generated fixture files. The optional macOS keychain test uses `VOXT_SYNC_TEST_CREDENTIALS=1` and a temporary keychain. The optional speech test needs `VOXTNEW_OMNI_RUNTIME`, a disposable model copy in `VOXT_SYNC_TEST_MODEL_CLONE` and a local WAV in `VOXT_SYNC_TEST_SAMPLE`. Set `VOXT_SYNC_TEST_REFERENCE` for an exact transcript check.

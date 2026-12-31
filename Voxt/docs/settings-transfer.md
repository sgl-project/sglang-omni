# Move settings between desktops

For the command line, start with [the CLI instructions](#command-line-and-verification). The following controls are available in desktop builds that include both the settings controller and the Storage panel. Open **Settings → History and storage → Settings for another computer**. Use **Import settings…** to bring over a prompt or dictionary while keeping the receiving computer's history, meetings, recordings and credentials. Automatic sync starts off.

| Goal | File | What happens on the receiving computer |
| --- | --- | --- |
| Copy selected settings once | `.voxtsettings` | Review the differences, resolve conflicts and apply the selected changes. |
| Recover settings from a library | `.voxtlibrary` via **Import unencrypted…** | Voxt reads a private copy and previews just the selected settings. |
| Restore the whole library | `.voxtlibrary` via **Full library backup and restore** | Voxt replaces history, meetings, dictionaries and shared settings on restart. It keeps local device, privacy and provider preferences and stops sync. |
| Keep selected categories in sync | One encrypted `.voxtsync` snapshot per sending device | Voxt checks a folder that you share between devices. It merges independent edits and asks you to resolve conflicts. |

## Copy settings once

1. On the source device, select the categories you want. The defaults include prompts and speech context, language and cleanup preferences, dictionaries, app and website rules, and snippets. You can also select interface preferences, services without keys, model choices and shortcuts.
2. Check prompts and snippets for private text. Enter a strong, unique transfer password and choose **Export settings…**. All new settings exports require encryption. A full library backup is **unencrypted** and contains private history. Keep it in protected storage.
3. Move the file to the receiving device and send the password separately. Open **Settings for another computer**, select categories, enter the password and choose **Import settings…**. To recover from a trusted older JSON file or a library backup, leave the password empty and choose **Import unencrypted…** instead. Review the unencrypted file warning.
4. Compare each conflict and choose **Keep local** or **Use incoming**. Check the skipped items and mappings. If the file or the destination data changed during review, preview it again. **Cancel** leaves the library unchanged.
5. Choose **Apply settings**. To reverse an import or a received change, select the categories, open **Version history** and choose **Review undo**. Review any deletions and skipped items before choosing **Undo selected changes**. An undo only reverses values that still match what the operation wrote. Later edits and unrelated additions stay on this device. A send alone creates no undo entry. Voxt keeps up to ten local restore points. Older snapshots without a record of the applied values cannot be undone safely.

Provider addresses need separate approval. Voxt skips a change if it cannot confirm the account has no saved credential. API keys, sign-in tokens, microphones, privacy settings and model files stay on the device. Select installed models and apps locally. On a device with a single dictionary, choose which source dictionary to use.

## Set up folder sync

Use a new folder outside the Voxt data directory. Keep the live SQLite database, its side files, backups and the local `.voxt-sync` directory out of that folder. Your folder provider transports the files. Voxt does not sign in to a cloud account.

1. Start with **Send only** on one computer and **Receive only** on the other. Select the same categories and enter the same password on each. A password is required for folder sync.
2. Use **Review sync** for a single exchange. For ongoing changes choose **Set up automatic sync**, inspect the preview and confirm. The desktop app saves the sync password in the system credential store. It checks for changes after three quiet seconds while running. Folder propagation can take longer.
3. Verify a test edit in the receiving app before enabling **Two-way sync**. Independent changes can merge. For a conflict, review the local and incoming versions, select a value and confirm. A conflicting file copy or an older revision can stop the exchange. Keep both copies while checking the folder.
4. **Turn off sync** on each device to stop automatic updates. If saving preferences or removing the password fails, keep Voxt open, unlock the credential store and choose **Retry turning off sync**. Do this before restarting. A device that could neither save the change nor revoke its password may resume syncing.
5. Ignoring a device here only filters its file on this computer. To remove access, change the folder permissions and set up a new folder with a new password.

Voxt stores each local recovery key separately under `VoxtRecovery` in the user's configuration directory. On macOS and Linux the directory and key files are restricted to their owner. On Windows the key is protected with the current user's DPAPI credentials. The library contains only a random reference. Keep the recovery directory out of shared storage. A process with access to your account can still read your data.

The first use migrates an older `device.key` and checks the saved copy before removing the original. Keep a protected backup before upgrading. If a key goes missing, restore it from a trusted backup. Voxt will not generate a replacement over existing history. Anyone with both the shared files and the sync password can read and write snapshots.

## Check a transfer without a cloud account

From `Voxt/`, run the following checks with disposable libraries. `TestSettingsTransferClientExchange` exercises the outbound transfer, the return trip and a final comparison. `TestSettingsTransferPeerCycle` covers two peers and conflict review. These tests use controller actions, so a native file picker and a live folder provider are unnecessary.

```sh
go test -count=1 -run '^TestSettingsTransfer(ClientExchange|PeerCycle|Review)$' ./app
```

For a full backup, the companion command uses the SQLite online backup API to capture committed data, including changes in the write-ahead log. Keep the resulting unencrypted file private. The settings importer reads a private snapshot of the selected fields and leaves the original backup intact. A full restart and library replacement is a separate operation in Storage.

## Command line and verification

From `Voxt/`, build the standalone tool with `go build -o ./build/voxt-sync ./cmd/voxt-sync`. Use the MyGo SQLite library for your platform as described in [Development](development.md). The Windows CLI builds separately from the desktop client. It does not install a Windows GUI or speech runtime. The CLI skips provider address changes on systems where it cannot verify credential absence.

Run `./build/voxt-sync --help` for all options. Quit Voxt before using the CLI to write a database. Use `--db` to point at a disposable copy for testing. Omit `--db` only when you intend to use the configured library. To supply a password via standard input, pass `--password-file -`. Preview output can contain private text.

The main Voxt application also has a [single Rewrite prompt workflow](settings.md). Its own undo slot is separate from the ten restore points kept by `voxt-sync`. Use the same tool for export and import.

For example, with two disposable databases and a terminal that supports a hidden password prompt, run these commands from `Voxt/`. Use a new, nonblank password of 8 to 1024 bytes. Keep the file out of the data folder.

```sh
./build/voxt-sync export --db /path/to/source.db --out move.voxtsettings --sections prompts,dictionary --password-file -
./build/voxt-sync preview --db /path/to/target.db --in move.voxtsettings --sections prompts,dictionary --password-file -
```

For each conflict, add `--choose KEY=local` or `--choose KEY=remote` and run preview again. Review the choices, ignored items and destination. Use the same arguments with `import` in place of `preview` and append `--expect TOKEN` with the token from the final preview. The tool refuses to apply a stale review. Run `history --db /path/to/target.db` to find the restore ID, then `restore --db /path/to/target.db --id ID` to preview an undo. Repeat that command with `--expect TOKEN` only after reviewing the proposed undo.

Use `sync --db /path/to/source.db --folder /path/to/shared --mode send --password-file - --preview` before publishing and `--mode receive --password-file - --preview` on the other device. Remove `--preview` for a real exchange. Check the result before using `--watch` or `--mode both`. A continuous watch cannot approve new service addresses or resolve conflicts for you.

For an older readable file or a library backup, specify `--read-unencrypted` on preview and import. To convert a trusted readable file, use `export --in old.voxtsettings --read-unencrypted --out new.voxtsettings --password-file -`. The password protects the new file. The original remains readable.

```sh
./build/voxt-sync selftest
python3 scripts/verify-settings.py --cli ./build/voxt-sync
python3 scripts/verify-watch.py --cli ./build/voxt-sync
python3 scripts/verify-replicas.py --cli ./build/voxt-sync
```

These checks use synthetic libraries and temporary folders. Before a release, test with two physical machines and the intended folder provider. Verify an edit in each direction, concurrent changes, restart, reconnect, wrong password, cancel, restore and disabling sync. Confirm that each computer retains its own history and credentials.

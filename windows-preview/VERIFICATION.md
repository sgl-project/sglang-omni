# Windows verification for Voxt Preview 2.2.1-beta.20261231

[Installer](https://github.com/sgl-project/sglang-omni/releases/download/voxt-win-v2.2.1-beta.20261231/voxt-win-v2.2.1-beta.20261231.exe) · [SHA-256 file](https://github.com/sgl-project/sglang-omni/releases/download/voxt-win-v2.2.1-beta.20261231/voxt-win-v2.2.1-beta.20261231.exe.sha256) · [Build commit](https://github.com/fcranzhou/sglang-omni/commit/372402b07a821ad965c8594d68f1d812274831ce) · [Previous 725.3 tests](https://github.com/fcranzhou/sglang-omni/blob/cbf6c72702c987fe620513f3342031d966450b8c/windows-preview/VERIFICATION.md)

The release name and version have stayed the same. The SHA-256 below identifies the installer with the launch checkbox. The [public tag](https://github.com/sgl-project/sglang-omni/releases/tag/voxt-win-v2.2.1-beta.20261231) still points to `cbf6c72702c987fe620513f3342031d966450b8c`. GitHub’s automatic source archives contain that older source. For this installer use `372402b07a821ad965c8594d68f1d812274831ce` and the [documented compression patch](BUILD.md#package-the-preview).

## Installer with the launch option

**This installer.** A clean install and direct upgrades from 725.1, 725.3 and the first beta passed on Windows x64. The visible sandbox hid the launch box and closed without starting Preview. The 725.1 upgrade saved all five generated files. A separate unknown file triggered code 21 and was left intact.

The new beta installed in a visible sandbox and in separate silent sandboxes. The visible wizard exited cleanly without starting a process or creating a user profile. All 5,388 installed files matched the manifest. Only the installed uninstaller differed from the previous beta. The app and helper matched byte for byte.

- We installed from scratch and ran direct upgrades from 725.1, 725.3 and the previous beta. Each silent case included a reinstall. The synthetic word and dark theme survived two opens. Uninstall retained the data.
- We checked 6,804 files in 725.1 and used its bundled interpreter to generate five legacy modules. With an extra unrelated file present, setup returned code 21 and left the files intact. After removing only that test file, the upgrade saved five originals in one backup. All five names and hashes matched. Reinstalling produced no duplicate backup. Uninstall left the backup intact. The four synthetic profile files matched byte for byte before first launch.
- An early export attempt used the wrong extension. The app rejected it, then exported and imported the test library with the required `.voxtlibrary` extension. During the first 725.3 upgrade another test opened its own copy of Preview. We excluded that process check and repeated the upgrade from a new 725.3 installation on its own. The repeat passed without an automatic launch.

A separate NSIS test wizard used the same finish page code with a marker program. The Chinese page showed the checked option and **Finish** recorded exactly one launch. Clearing it on the English page recorded none. The visible sandbox hid the option. Silent runs with and without `/SANDBOX` recorded no launches. The marker test used a disposable directory and made no changes to the installed app.

## Public download and ordinary installation

**Public download and upgrade.** We downloaded the installer and its checksum from this release in Chrome. Both filenames and hashes matched. The optional PowerShell check returned `Verified` on the first try. The tester handled a Windows security prompt. We ran the downloaded file without switches and upgraded 725.3 in the default per-user location. The Chinese launch option was checked and fully visible. After clearing it and selecting **Finish**, 49 process checks over 10 seconds found no launch. All 5,388 files matched. The profile, window state, Start entry, registration and five earlier module backups were intact.

**Installer alone.** We reinstalled from the same downloaded `.exe` with the `.sha256` file in a different folder. The default checked option launched exactly one responsive Preview window on **Finish**. **Diagnostics & About** showed `2.2.1-beta.20261231`. A single click opened Dictionary from Home, About and the Settings directory in all three attempts. All 5,388 files, the profile and the five legacy backups passed the second check. This repeat used a previously opened file. A first download may still trigger a Windows security prompt.

See the [live release notes](https://github.com/sgl-project/sglang-omni/releases/tag/voxt-win-v2.2.1-beta.20261231#verification-on-windows) for any subsequent download and installation results.

## Dictionary navigation

In four rounds on the earlier beta, all 22 independent attempts with the menu closed opened Dictionary on the first click. Thirteen used visible positions and nine targeted controls. In English and Simplified Chinese, clicking outside the open language chooser dismissed the menu. A second click at the same position then opened Dictionary. Home behaved the same way. The two follow-up clicks are excluded from the 22. We could not reproduce a Dictionary-specific defect, so this change adds coverage and leaves navigation behavior unchanged.

The Windows automation activates the window before clicking. It cannot establish how Windows routes the first physical click to an inactive window. A separate local UI test tried 320 transitions immediately after rendering the source page, half after simulated focus loss and return. All passed. These simulated clicks do not measure operating system timing.

A new regression test sends one click from eight starting pages, including Settings over a previously selected Dictionary. It checks the active route and rendered content in English and Simplified Chinese, with expanded and collapsed navigation at 100% and 125% scale. Each run covers 64 transitions.

## Earlier interactive installs

On the same Windows PC we also used the normal, non-elevated wizard and default location for two earlier tests. These used the published 725.1 and 725.3 installers, before the launch checkbox was added.

- **725.1 to 725.3.** The clean 725.1 install matched all 6,804 files. We added a synthetic word, selected a dark theme, restarted, then generated five legacy modules with the bundled interpreter. The 725.3 wizard upgraded in place without code 21. All 5,388 installed files matched. Four profile files were byte-identical before first launch. The adjacent backup contained all five original modules with matching names and hashes. The word and theme survived restart. We removed the test word and restored the theme.
- **Clean 725.3.** After a manual uninstall we verified removal of the installed program, Start shortcut, uninstall entry and URL registration. Profile data and the backup survived. We set the synthetic profile aside and installed 725.3 through the visible wizard. All 5,388 installed files matched. The welcome screen and empty database appeared as expected. Tray restore and a full exit and restart worked.
- **Windows integration.** Both paths produced one Start entry with the correct shortcut target. We checked the per-user uninstall name, version, location, icon, regular and silent uninstall commands, and the `voxtpreview` protocol. Launch used the app registered with Windows. We did not click through the Start menu list.

## Earlier isolated beta tests

The [first beta test record](https://github.com/fcranzhou/sglang-omni/blob/d086a35a8693f15f2235a94ea62c0f153aa2e1b0/windows-preview/VERIFICATION.md) covers 15 isolated installation scenarios, 13 same-version reinstalls, 55 synthetic file comparisons, 25 legacy module comparisons, an unexpected file that triggered code 21 and a rollback to 725.3. Those counts apply to the earlier binary.

## Build checks

- The pre-compression source tree on Windows matched the source commit. Go 1.27.5 verified the modules. The three packaging tests and installer vet passed.
- Windows ran six installer tests five times, the new Dictionary regression five times and 25 focused Preview app tests three times. All 110 top-level executions passed with no skips.
- A separate macOS run of the 26 focused Preview app tests passed three times. The local test environment initially blocked temporary Unix sockets and loopback listeners. The affected tests passed when rerun with local listeners available. Go vet passed for the native and Windows installer targets.
- Windows PowerShell and PowerShell 7 verified the installer and the 100-byte checksum record.

Tests used one Windows x64 PC. Other PCs, forced power loss and a full speech, model and desktop regression run remain untested for this installer.

## Reference values

| Item | Value |
| --- | --- |
| Installer | 652,044,899 bytes |
| Installer SHA-256 | `83c2a5daf69fb280bc77b0b6788b77987b128fcc186e0e1c54e0c8058d25e6c7` |
| Checksum file | 100 bytes |
| Checksum file SHA-256 | `9f78f6e78808d78250923aa99c13277f2088a7c3d28cafdb69f90bee5e994236` |
| Previous beta installer SHA-256 | `bf0e761b80d29200236c71f1d0a4584765c7243148343d000ef1f69c5a8c7a14` |
| Application SHA-256 | `d76212acc91ff23c3131d9d2b70fbe5d1fe3bc01a225e789d4a9112adde17bfa` |
| Helper SHA-256 | `56d0b4a33065770933bbdc5a1992b88e84dbd3bf3c2a9e61e1be2f49cb730f97` |
| Source tree before compression | `603523ccb83b1680d67f418f65a580df08089a7f` |
| Compression patch SHA-256 | `cbbc5cef5d3691977560d6f2020a6d701a168175218e19debf128193f16203be` |

[Tester guide](README.md) · [Changes](CHANGELOG.md) · [Build instructions](BUILD.md)

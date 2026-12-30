# Verification record for Windows x64 preview 725.2

[Unsigned installer](https://github.com/fcranzhou/sglang-omni/releases/download/voxt-windows-v2.2.1-preview.725.2/Voxt-2.2.1-preview.725.2-windows-amd64-setup.exe) · [Checksum](https://github.com/fcranzhou/sglang-omni/releases/download/voxt-windows-v2.2.1-preview.725.2/Voxt-2.2.1-preview.725.2-windows-amd64-setup.exe.sha256) · [Draft PR #7052](https://github.com/sgl-project/sglang-omni/pull/7052) · [Previous package](https://github.com/fcranzhou/sglang-omni/releases/tag/voxt-windows-v2.2.1-preview.725.1)

These checks used an isolated Windows x64 setup with an RTX 4060 on 30 December 2026. The settings and speech observations below identify the build and test method. The 725.1 numbers are baselines only.

## Three findings from 725.1

### Settings navigation

In 725.1, the English query `m` changed from **96 matches** on Languages to **2 of 108** after opening **Speech models**. At 1107 × 735 the first row was below the viewport. Both attempts reproduced it.

The final 725.2 installer passed all three interactive Windows checks in English. Each time, **87 matches** became **2 of 87**. The heading, first model row and action controls were visible without scrolling. This held at the default size, maximized and with the sidebar collapsed. The highlighted **Languages** section reopened directly after Back, after a search and after clearing the query. Reopening **General** also passed.

The first 725.2 candidate exposed a separate problem. Returning to the directory kept the previous row selected, so clicking it again did not fire a change event. The final build handles the second click directly while preserving keyboard selection. Before the fix, `TestSettingsReopenSelectedSection` reproduced all three cases, directly after returning, after search and after clearing the query.

Repeat in **Settings > Languages > Find in settings**. Compare the total before and after opening the result. Look for the heading and first model row without scrolling. The total depends on settings, locale and available models.

### Local speech startup

The earlier self-check canceled after three minutes despite a ten-minute CUDA startup budget. The previous package also recorded a 106-second cold run followed by a 2.5-second warm run. Preview 725.2 allows an eleven-minute probe with a separate twelve-minute outer limit. It prints progress at 30-second intervals. These limits apply to the `--smoke` diagnostic.

Two runs started with independent empty MLX and CUDA cache directories. Each was followed by a run reusing the same caches. These are model response times reported by the installed diagnostic for `asr.accurate`. They exclude app launch and shutdown.

| Cache pair | Cold | Warm | Progress during cold load |
| --- | --- | --- | --- |
| A | 112.143 s | 3.200 s | 30 s, 60 s, 90 s |
| B | 117.478 s | 3.107 s | 30 s, 60 s, 90 s |

All four checks exited normally. Neither physical cold start reached the former three-minute limit. A virtual-clock test covers a response after ten minutes and verifies that UI callbacks and progress messages continue. Separate deadline tests cover cancellation and a provider that ignores it.

Separate local file checks used short synthetic English and Chinese WAV files twice each. All four transcripts matched the sample text without recording a microphone. These samples are too small for an accuracy comparison.

### SGLive input

Three of four earlier Python runs encountered a Tcl setup error, while 30 standalone field creations succeeded. A Windows control experiment reproduced the issue outside SGLive when the test harness redirected file handles. The fixtures now share one hidden interpreter and destroy each test field. The new preflight creates the actual hidden field and verifies the text.

The first extra isolated run exposed an outdated launch assertion. It expected the normal command even when the parent ran with `-I -B`. The test now checks the flags in each mode. The runtime launch command did not change.

- Ran `test_bar_input.py`, `test_bar_dialogue.py`, `test_status_bar.py` and `test_windows_bar.py` in ten separate Python processes. Normal and isolated Python each ran three times on the first candidate, once after the navigation fix and once on the final gateway source. The runs covered short and longer paths. Every run passed 175 checks and skipped only the four Mac cases. A dependency deprecation warning remained.
- The Windows gateway preflight passed three times before packaging. Thirty standalone field checks passed. The fresh installation passed the same three preflights and another 30 field checks.
- These checks cover launch, lifecycle and input behavior with offline stand-ins. They do not exercise a live provider or screen-sharing workflow.

## Upgrade safety after desktop initialization

In the first candidate, importing the UI Automation adapter generated five unlisted Python files. The installer correctly refused to overwrite the changed directory with code 21. The final build includes the empty `comtypes/gen/__init__.py` marker in the manifest. It generates the Windows-specific interfaces in memory and drops any generated wrappers left in a reused build folder. Three packaging simulations covered a fresh dependency, an empty marker and stale generated wrappers.

Before packaging, each of three independent processes loaded the native IUIAutomation interface and checked the expected control type. Across 3,078 files and 262 folders in the gateway runtime, the inventories showed no additions, removals or changed content. The same check passed three times after a fresh installation. The installed tree had no new, missing or changed paths. After the three imports, three gateway preflights and 30 field checks, reinstalling the same build succeeded without manual cleanup. The installer returned success in 20.016 seconds. All 5,388 files still matched.

**Older installations.** A clean 725.1 installation upgraded successfully. In another isolated 725.1 install, loading UI Automation first generated five unlisted files. A direct upgrade then returned code 21 and preserved all five files. The guard remains intentional. [Read the upgrade guidance](README.md#update-or-remove) before retrying. The new build prevents further generation on a clean installation.

## Installer and source checks

- The final installer carried 5,387 files. The fresh sandbox installation matched all 5,388 files including the uninstaller. All 80 gateway files matched the source. The app and helper both had the Preview identity.
- Relative to 725.1, the package omits 1,417 loose Python bytecode cache files. Each had a corresponding source file with matching contents across the builds. One empty initializer was added. The bundled `python312.zip` remained unchanged. The installed interpreter imported `anthropic` 2.25.0 from the archive, and all 32 pinned packages passed version and location checks.
- A separate install in a path containing spaces and Chinese characters started with 6,804 verified 725.1 files. The sandbox upgrade to 725.2 succeeded. Of the files present in both packages, 5,383 were identical. The four changed files were the app, helper, uninstaller and UI Automation adapter. The gateway and input checks also ran on the upgraded copy.
- The installer refused to overwrite an unexpected test file with exit 21. The upgraded sandbox uninstalled cleanly. Two test library files were unchanged, and the other installation reopened the test data. These `/S /SANDBOX` checks omit normal registration and Start menu integration.

The native runtime and pinned Python environment were reused after verifying the 725.1 installer and file manifest. Packaging reads the current gateway sources from the checkout. The first offline build attempt found an empty MyGo native library cache. The [build instructions](BUILD.md) describe how to populate it with the verified SQLite file.

- Windows ran the focused Go app and installer tests three times, with 63 and 9 top-level passes respectively across the three runs. The settings checks span 10 queries across 7 sections and two window sizes. Virtual clocks exercise a response later than ten minutes, cancellation and a stuck provider.
- On macOS, a full run of the Go app tests first hit a missing offline module cache in a subprocess. With the verified cache specified explicitly, the affected test passed three times and all four app test groups passed. The 1,963 top-level tests comprised 1,910 passes and 53 skips. Architecture, Omni, internationalization, session and SGLive package tests also passed. These are source tests with test doubles.
- The pre-commit hooks applicable to the revision passed. The UI Automation file retains its existing CRLF endings. Use `git -c core.whitespace=cr-at-eol diff --check` for that file.

## Open checks

A 725.1 install with unlisted files can block an upgrade with code 21. Preserve those files and [check the upgrade guidance](https://github.com/fcranzhou/sglang-omni/blob/voxt-windows-v2.2.1-preview.725.2/windows-preview/README.md#update-or-remove). The interactive installer and Start menu registration on a clean PC, live microphone and meeting audio, full provider-backed SGLive sessions, end-to-end insertion of a live transcript, physical multi-monitor setups, other GPUs and the full Windows regression suite still need testing.

The wider draft still has the formatting and file mode findings from the earlier branch-wide check. See the [PR checklist](https://github.com/sgl-project/sglang-omni/pull/7052#contributor-checklist).

## Reference values

| Item | Value |
| --- | --- |
| Installer size | 651,807,766 bytes |
| Installer SHA-256 | `b56532c440cbe13f5a757da9d9346df88ff56bc09278af00b62cc54bbb31b4e2` |
| App SHA-256 | `875fd189e55af41e78e761357c0b95d087d7e761695e08a2064b13af7360e328` |
| Helper SHA-256 | `3d6170e3dac49ecf39e30b9a54583484a670fa8c94b4a8d2b3d3e09787e013a0` |
| Tested [source](https://github.com/fcranzhou/sglang-omni/commit/7102bfc45cf944abeb2cce14e36ec4e7eb6bbe71) | `7102bfc45cf944abeb2cce14e36ec4e7eb6bbe71` |
| Source tree before the packaging patch | `b00cd7d795a293a2b662c0d3021361782c2282d7` |
| Compression patch SHA-256 | `cbbc5cef5d3691977560d6f2020a6d701a168175218e19debf128193f16203be` |

[Tester guide](README.md) · [Changes](CHANGELOG.md) · [Build instructions](BUILD.md)

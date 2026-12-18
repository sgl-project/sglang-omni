# Root Go file migration plan

The root package now lives in `app/` (still `package main`): "root" below means `app/`, and a path such as `history*` means `app/history*`.

Base: `b81dfd84a82a9b983fa237b84ebe2a71337862af` (2026-12-05). At this commit, after the moves listed under "Done", `Voxt/` has 647 root Go files: 372 production files and 275 test files. Every file declares `package main`.

## Package boundaries

Go packages are directory-scoped, and the root executable cannot import another `main` package. A file that leaves the root must join or start an importable package, and every name that crosses the new boundary must be exported. Moving a file is therefore never only an import change.

Three facts set what can move:

- Methods stay with their type. 138 production files hold the 1105 methods of `app`, and Go does not allow methods on a type from another package, so these methods stay in root until a page reaches the app through a `Host` interface instead.
- Only `icons` may import MyGo's UI, and only `uitext` may import `i18n` (`internal/archtest/imports_test.go`). About 125 production files import MyGo's UI, so views stay in root under today's rules.
- Root files depend on each other more than their names suggest. Copied alone into a package, the 15 `overlay_*` files, which hold no `app` method, still use 43 names defined only in root, such as `tok`, `cardLabel` and `sessionCardViewState`.

Pure feature logic can move to `internal/pages/<feature>`. A page package reaches another page through its `Host`, which root `app` implements; `internal/archtest` rejects direct imports between page packages. Keep MyGo and `i18n` out of these page packages. Add every new internal import to `internal/archtest/imports.txt`, and list a new package that imports nothing internal in the archtest's `leaves`.

In the table, `main` means the root package, `pages/x` means `internal/pages/x`, and `providers` means `internal/providers`. `main + pages/x` means that pure declarations move while views and app-facing adapters stay in root. Split mixed files instead of moving app state or view code into a domain package.

Patterns match root basenames. `meeting*` covers both `meeting_*.go` and `meetings_*.go`. Rewrite and Translate have no separate production files: their workflows live in `session*`, their pages live in `feature*`, and their integration tests live in `session_e2e_*_test.go` and `write_pages_test.go`.

## Done

| Root files | Now in | PR |
|---|---|---|
| `legacy_openai.go` | `internal/providers` | #4298 |
| `legacy_hotkey.go` and its test | `internal/hotkey` | #4524 |
| `cleanup_latency_config.go` and its unit test | `internal/session` (`CleanupLatencyFromEnv`); the app's test stays in root as `session_cleanup_latency_env_test.go` | #5024 |
| `overlay_stream.go` and `TestRevealRunes` | `internal/overlay/reveal` (`Frame`, `Runes`) | #5024 |
| `home_mascot_outfits.go` and `TestOutfitOn` | `internal/pages/home` (`OutfitOn`); `TestMascotPieces` stays in root | #5024 |
| The strokes, eraser, hat box and brushes of `share_studio_state.go` | `internal/pages/home` (`Stroke`, `Erase`, `HatBox`); the studio's view state stays in root | #5024 |

## Target map and current blockers

The blocking PR column lists the open PRs updated since 2026-11-21 whose file lists touch a row's files, read on 2026-12-05. Older open PRs do not block; their authors rebase onto the move. Before each move, refresh the lists. A group can move only when its files and every required caller edit are clear of the blocking PRs.

| Phase | Root files | Target | Files | Blocking PRs |
|---|---|---|---:|---|
| With consumers | `ui_*`, `find_marks*`, `floating*`, `helpers.go` | `main` | 16 | 4380, 4424, 4885 |
| 2 | `history*` | `main + pages/history` | 30 | 3861 |
| 2 | `meeting*`, `settings_meeting*`, except `meeting_demo*`, `meeting_fixture*` | `main + pages/meeting` | 50 | 4098, 4162, 4423, 4424, 4431, 4656, 4687, 4714, 4759, 4917, 4969 |
| 2 | `appenhance*`, `appicons*` | `main + pages/appenhance` | 19 | 3861, 4424 |
| 2 | `dictionary*`, `notes*`, `learn*` | `main + pages/dictionary` | 38 | 3861, 4424, 4598, 4913 |
| 2 | `models*`, `settings_about_models*`, `speech_page_order_test.go` | `main + pages/models` | 34 | 4424, 4687, 4711, 4714, 4759 |
| 2 | `snippets*` | `main + pages/snippets` | 10 | None |
| 3 | `updates*`, `update_check*`, `release_appcast_test.go`, `upgrade_script_test.go`, `download_links_test.go`, `build_*` | `main + pages/updates`; release checks and build-tag hooks stay in `main` | 17 | 3861, 4347, 4424, 4444, 4863 |
| 3 | `remote*`, `llm*` | `main + pages/remote` | 30 | 4122, 4424, 4568, 4691, 4861, 4885 |
| 3 | `transcribe_*` | `main + pages/filetranscribe`; CLI dispatch stays in `main` | 3 | 4098 |
| 4 | `session*`, `rewrite*`, `mute*`, `stop_answer_e2e_test.go`, `copy_result_test.go`, except `session_overlay_*` | `main + pages/session` | 70 | 4380, 4424, 4447, 4594, 4598, 4656, 4676, 4689, 4691, 4749, 4833, 4870, 4913, 4936, 4969, 5017 |
| 5 | `overlay*`, `card*`, `session_overlay_*`, `native_overlay_check.go`, `transcript_*` | `main + pages/session/overlay` | 55 | 4380, 4594, 4689, 4813, 4936, 4969 |
| 5 | `feature*`, `try*`, `write_pages_test.go` | `main + pages/feature` | 26 | 3861, 4424, 4656, 4669, 4711 |
| 6 | `home*`, `insights*`, `share*` | `main + pages/home` | 37 | 3861, 4424, 4752 |
| 6 | `onboarding*`, `opening*` | `main + pages/onboarding`; keep embedded assets with their view | 21 | 4688, 4711, 4885 |
| 6 | `settings*`, `shell_settings*`, `permissions*`, `key_recorder*`, `shortcuts_snapshot_test.go`, `sounds_*`, `sync_sounds_test.go`, `dock_test.go`, except `settings_meeting*`, `settings_about_models*`, `settings_demo_host.go`, `settings_fixture_build_test.go` | `main + pages/settings` | 80 | 4424, 4594, 4669, 4759, 4885, 4969 |
| 7 | `shell*`, `announcements*`, `tray*`, `pages.go`, `window_close_test.go`, except `shell_settings*`, `shell_demo_host.go` | `main + pages/shell` | 36 | 4098, 4162, 4423, 4424, 4431, 4669, 4885, 4969 |
| 7 | `legacy*` | `main + pages/legacy` | 12 | 4122 |
| 7 | `meeting_demo*`, `meeting_fixture*`, `settings_demo_host.go`, `shell_demo_host.go`, `settings_fixture_build_test.go` | `main` | 15 | 4098, 4162, 4423, 4424, 4431, 4759, 4917, 4969 |
| 7 | `app.go`, `main.go`, `library.go`, `events.go`, `helperlink.go`, `family.go`, `family_runtime.go`, `logs_check.go`, `smoke*`, `sysinfo.go` | `main` | 11 | 4347 |
| With its feature | `eval_*`, `mac_e2e_*`, `access_reach_test.go`, `button_heights_test.go`, `dialogs_*`, `family_runtime_test.go`, `family_ui_test.go`, `live_text_test.go`, `local_fakes_test.go`, `name_test.go`, `render_bench_test.go`, `resource_bench_test.go`, `snapshot_*`, `testutil_test.go`, `text_fit_test.go`, `behaviours_test.go`, `box_shots_test.go`, `changelog_test.go`, `check_script_test.go`, `docs_env_test.go`, `docs_test.go`, `long_tmpdir_test.go`, `mac_ci_test.go`, `network_privacy_test.go`, `release_preflight_test.go` | `main` | 38 | 3861, 4162, 4423, 4424, 4431, 4657, 4692, 4749, 4759, 4812, 4863, 4969 |

A set-partition check over these include and exclude patterns assigned all 647 files to exactly one row, with no unmatched or duplicate paths. Recheck coverage whenever a PR adds, removes, or renames a root file.

## Move order

Each move is one commit, small enough to review as a move. While little else changes in `Voxt/`, one PR carries several moves, so that fewer open PRs conflict with them.

1. Move leaf files first. A leaf file holds no `app` method, imports no MyGo UI package, has no build constraint or `go:embed`, and compiles alone in a package, or with a few names that move with it. Find them by copying each root prefix's such files into a scratch package and counting the undefined names. Move a leaf into the internal package that owns its types (`cleanup_latency_config.go` went to `session`, which defines `CleanupLatencyPolicy`), or into a small new package when none does (`internal/overlay/reveal`). A view file imports no domain package (`TestViewFiles`), so when views use a moved type or constant, a non-view root file keeps an alias under the old name (`type shareStroke = home.Stroke` in `share_studio_state.go`) and the views keep that name. A row of `testdata/behaviours.tsv` names a root test, so a moved test leaves it pointing at a root test that still covers the behaviour. On 2026-12-05 the leaf files left are views' action structs (`*_actions.go`), one-line helpers, demos, files that import MyGo outside the archtest's list (`legacy_import_meetings.go`, `settings_sounds_native.go`), and files that active PRs touch (`legacy_settings.go`, `history_cli.go`, `rewrite_box_share.go`); after them, a move splits a file.
2. Extract leaf logic from History, Snippets, App enhancement, Dictionary, and Models after their blockers clear. Keep each feature's views and app adapters in root. Use one package per commit.
3. Move Updates, Remote, and file transcription next. Leave release checks, startup hooks, and CLI dispatch in root.
4. Split Session workflows. Rewrite, Transcribe, and Translate stay in the Session and Feature packages rather than starting duplicate packages around the same workflow.
5. Move the Session overlay and Feature pages after the Session interfaces stabilize.
6. Move Home, Onboarding, and Settings after their Session and Feature dependencies have stable interfaces.
7. Finish Shell, the remaining legacy import code, shared demos, and app composition last. Keep integration tests in root and move a test only with the package that owns its API.

Views move only after a PR of their own widens the archtest's UI rule. That PR would let packages under `internal/ui/` import MyGo's UI and `i18n`, and move the shared UI kit (`ui_*`, `find_marks*`, `floating*`, `helpers.go`) there first, because every view uses it. Until then, the "With consumers" row stays in root.

Use `git mv` for whole-file moves and export only declarations that external callers need. Do not add forwarding wrappers to bypass a blocked caller. For a same-package move, compare `declhash` output exactly. For a package extraction, `declhash` changes only for the moved declarations and for callers whose bodies now name the new package; check those callers' diffs change nothing but the package qualifier. Run the Go tests, `go tool mygo vet ./app`, `internal/archtest`, `TestKeyParity`, and `pre-commit` after every package.

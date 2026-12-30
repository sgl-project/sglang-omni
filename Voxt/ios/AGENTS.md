# Voxt iOS Development, Principles & Release Gate

## Vision, Mission, Core Experience & Discipline

- **Vision — *Everything vocal. You only speak.*** Everything around voice evolves from Voxt to enable and unblock productivity everywhere: from instant dictation and meetings/summaries to open connectors (Notion, Linear, GitHub, Slack, Feishu/Lark, Jira, Custom MCP) and future user-owned, user-trained voice models.
- **Mission — *Open Context Tool* (*Speak as you think. Your context follows everywhere.*)** Capture thought and speech openly across surfaces, let context flow freely to any tool or agent via open protocols and portable libraries, and keep models and data owned by the user with zero account lock-in.
- **Core Experience**:
  - **Calm Trust**: zero-anxiety reliability across capture, backgrounding, routes, and errors.
  - **Native Restraint**: never leave users bewildered, confused, or overwhelmed.
  - **Seamless Flow**: context follows naturally across devices, tools, and workflows.
- **Ongoing Discipline (not Mission) — *Contain Complexity***: Absorb acoustic, network, model, and protocol complexity inside the system so growing capability always feels effortless. Never mistake minimalism for the Mission or amputate core context capabilities.

## Product-Need Chain (言之有物铁律)

Every UI element, interaction change, or code addition MUST trace through an unbroken four-link chain:

1. **Action** — What concrete change are we making?
2. **Specific Problem** — What observable user pain or failure does it fix?
3. **Real User Need** — Why do users actually need this solved (not just a symptom or workaround)?
4. **Voxt Vision & Mission** — How does it advance *Everything vocal* and Voxt as an *Open Context Tool* while preserving Calm Trust, Native Restraint, and Seamless Flow?

If any link is missing, **do not build it** and **do not leave legacy UI behind**.

## Merge Governance (合并审批红线)

- Never merge an external PR, teammate branch, or upstream refactor merely because it has no git conflicts or introduces no new bugs.
- Before merging any external change, independently evaluate every UI, interaction, and architecture change against this document, our evals, our design methodology, and our values — classify each item as **Adopt**, **Rewrite**, or **Reject**.
- **All merges require explicit discussion and approval from the repo owner** before merging into the release branch.

## Non-Negotiable iOS Product & Architecture Invariants

1. **Provider-First peer model**: `Apple Speech`, `On-Device ANE`, and cloud providers are symmetric peer providers. `On-Device ANE` stays hidden for cloud/Apple-only users until explicitly added or installed. Official Hugging Face is the default download source; never auto-failover to a mirror.
2. **Single-responsibility screens & disk-backed single source of truth**:
   - `VoiceView` is strictly for recording/dictation — never render model download, setup, or reload cards there.
   - Speech and Language pickers only show **installed** models with clean 1-line subtitles (no marketing tag pills, no download sizes, no un-downloaded models).
   - Model installation checks come strictly from disk state, never stale settings flags or RAM residency.
   - Downloads, compilation status (`Compiled` vs `Not compiled`), and memory residency (`In RAM` vs `Not in RAM`) are scoped strictly per model with explicit `Compile & load` / `Load` / `Unload` controls in `Settings → Providers → On-Device ANE → Manage models`.
   - Long-running operations (retry, install, compile, load) must display their live stage — never a vague spinner.
3. **No dead disabled controls**: Unavailable toggles or actions stay tappable and open a clear alert/modal explaining the concrete reason and offering the direct action to resolve it (e.g. switching speech model).
4. **Single text formatting pipeline**: All spacing, punctuation, dictionary, and snippet transformations belong in `TranscribeTextFormatter` / Go `textfmt` state machines with explicit user controls. Never hardcode silent text mutation (like unconditional space injection) inside the keyboard insertion layer or UI views.
5. **Monochrome restraint & localization parity**: Strictly monochrome `VoxtDesign` chrome, zero decorative status dots (`•` / `VoxtStatusDot` outside live recording), zero gratuitous middots (`·`), zero leaked engineering telemetry on primary screens, and full 10-locale parity (zero missing or unused keys).
6. **Public-repo privacy**: Never commit personal paths, emails, usernames, Apple Team/App IDs, signing keys, API tokens, private branch names, or internal-only notes into docs, code, tests, hooks, or CI.
7. **Local runtime truth & extension invariants**:
   - Local model RAM/compile residency must come strictly from `LocalReadiness` loaded model identity (`loadedASR` / `loadedCleanup`), never guessed from user `settings`.
   - Keyboard extension views must never pause animations on `@Environment(\.scenePhase) == .background` (extensions report `.background` while actively visible).
   - Every `StreamingSpeechSession` must implement `setPartialHandler` for preview-only live transcripts without replacing `finish()`.
   - Uncompiled local models must guide users directly to foreground compilation (picker prompt and keyboard deep link) instead of stalling in background compilation.
8. **Imported / external engine parity & single-owner governance**:
   - Every imported or external speech/LLM engine (`VoxtLocal`, `SpeechEngine`, `StreamingSpeechEngine`) must be audited across the full core-pipeline matrix before shipping: Go adaptive DSP front-end + `latestAudioReport`, `setPartialHandler` preview streaming, full `terms` + `prompt` context forwarding (never hardcoded `context: nil`), and honest UI timing labels.
   - Every diagnostic/telemetry writer (`DiagnosticsLog`, `TakeLog`) must obey the single `DiagnosticsConfig.enabled` master switch and purge all local files/tables together on disable or clear.
   - Every feature and destructive/export action must have exactly one canonical UI entry point (never duplicate telemetry links, export ZIP buttons, or clear actions across Settings pages).
   - Any MDM policy that locks one or more scopes automatically locks and disables personal iCloud sync (`.iCloudSync`) and settings import/export (`.importExport`) unless explicitly exempted by the administrator.
9. **Whole-system & sibling-surface completeness (no patch-by-push)**:
   - Never patch only the single screenshot symptom when fixing a class of bug. Before writing code, sweep every sibling provider and surface across the same contract: both Language (LLM) and Speech (ASR) providers, both Main App and Keyboard extension, and Onboarding alongside Settings.
   - Any live remote metadata fetch must account for mobile network failure modes from day one: persistent local SWR cache (never wiped by empty/failed responses), short request timeout (≤ 8s), non-blocking hydration/refresh, and offline fallback.
   - Every user-facing error formatter must handle all sibling backend error formats (`llm.*` and `asr.*`) without dumping raw JSON or internal parameter dumps to the UI.
10. **Single source of truth & unidirectional state flow**:
   - Derived UI state (installed models, valid recent/pinned models, active local speech target, local cleanup vs `transcribe.cleanup`, History filter tabs) must be computed from one canonical source of truth — never stored as competing enum fields or unpruned shadow caches.
   - Upstream deletes, disables, or mode changes must atomically prune downstream references so stale entries can never reappear.
11. **No lazy user-choice offloading**:
   - Never add a user-facing button, toggle, mode switch, or extra prompt to dodge a product or engineering decision.
   - Exposing a choice is justified ONLY when (a) it is inherently user-owned intent, or (b) all automatic engineering paths are exhausted for a critical capability.
   - On high-frequency surfaces like the keyboard, prefer direct manipulation or automatic handling over adding extra buttons.
12. **No silent fallback on abnormal errors (fail loud with actionable fix)**:
   - Never silently switch a user's chosen model, speech engine, provider, or mode when an abnormal error occurs (deprecated/404 model, unsupported model, network/EOF failure, missing permission, uncompiled model).
   - Unless the UI explicitly shows the switch (or the user explicitly triggers/confirms it), fail loudly with (a) what went wrong (exact model/service and cause) and (b) the concrete action to fix it (e.g., which model to switch to and where).
   - Silent fallback is only acceptable for transparent transport recovery of the *exact same* user-chosen model (e.g., live stream drop -> batch retry of the same recording/model) or one-time migration of prior-build data corruption.
13. **Design Constitution & Zero-Jump Spatial Continuity Gate**: Every UI proposal and preview must pass a 100% pre-check against `Voxt/PRODUCT.md` and this document before being shown or coded: zero nested cards inside the `248 pt` keyboard; single persistent primary control identity (`Δx = 0, Δy = 0, Δdiameter = 0` across `Idle -> Recording -> Processing -> Done`); top-leading natural reading with overflow-only top fade; honest capability separation between realtime and non-realtime (batch/MOSS) models with zero 0.3 s preview flashes; zero-latency visual softness (settled prefix stays razor-sharp, only newly arrived tail ink-settles); unclobberable `>= 44 pt` Undo after every verified insertion; strict monochrome with one filled primary `ink` action and Liquid Glass only on floating controls.
14. **Mandatory Real iOS Simulator UI/UX Enforcement Gate**: Every UI/UX change (including new `*View.swift` files, new `UILabKeyboardRecordingUX` or `UILabKeyboardGlassStyle` cases, layout edits, gestures, and visual styling) MUST pass the FULL real iOS Simulator XCUITest suite (`test0KeyboardInteractiveStateMachine` + `test0KeyboardVisualAndGeometryAudit` with the `58 pt` system Globe-bar bottom-seam pixel audit + exported screenshots) via `./Voxt/ios/scripts/ios-gate.sh --full-ui` on the exact tree before committing (`pre-commit`), pushing (`pre-push`), archiving TestFlight, or reporting done. String-grep unit tests alone (`source.contains(...)`) NEVER satisfy UI/UX verification.

## Mandatory 4-Step Feature Workflow

For any new feature, threshold, DSP/audio logic, ASR parameter, or UX behavior change, follow these four steps in order without skipping:

1. **Hypothesis**: State the problem, the proposed mechanism, quantitative success criteria (e.g. FP/TP rate, error rate, latency), and what result falsifies it.
2. **Dataset Validation**: Before writing production code, test the hypothesis against real diagnostic clips, eval datasets (`Voxt/testdata/eval/`, `~/.cache/voxt-eval-noise/`), or real logs. If the data refutes it, revise or drop the hypothesis first.
3. **Red TDD**: Encode the validated criteria and edge cases as failing tests and observe them fail for the right reason.
4. **Implementation + Mechanical Gate**: Implement the minimal fix until tests pass, then run the full verification gate below.

## Mandatory Verification & Release Gate

Git hooks (`pre-commit`, `pre-push`, `post-merge`) are committed under `Voxt/ios/scripts/githooks/` and **auto-installed** whenever `test-kit.sh`, `build-core.sh`, `ios-gate.sh`, or Xcode builds run (`Voxt/ios/scripts/install-hooks.sh --quiet`).

- **`pre-commit`**: Privacy scan + `audit-gate-integrity.py` + fast guard tests (`LocalizationTests`, `ScreenQualityEvalTests`, `ModelRegistryConsistencyEvalTests`, `ProductPrinciplesEvalTests`).
- **`pre-push`**: Requires a fresh `voxt-ios-gate.stamp` matching exact `HEAD^{tree}` and `worktree_fp`.
- **`post-merge`**: Invalidates any stale `voxt-ios-gate.stamp` and runs `audit-gate-integrity.py` so merged code cannot bypass review or full re-verification.

Before reporting any iOS / ASR / DSP fix as complete, pushing changes, or archiving a TestFlight build, **always run the full dual-mode mechanical verification gate**:

```sh
./Voxt/ios/scripts/ios-gate.sh
```

Use `--full` when changing ASR providers, language hints, DSP/GTCRN parameters, or streaming framing (runs all 29 live remote ASR eval clips in addition to the Apple Speech DSP E2E gate and all Go + Swift regression suites).

Rules:
- Never ship a TestFlight build or report work complete based only on unit tests when audio, DSP, or ASR code changed — `ios-gate.sh` runs `VOXT_EVAL_SPEECH=1` (pure-noise FP=0/22, code-switching 9/9, 5-min endurance) and `TestEvalRemoteASR` automatically.
- Never archive or upload an IPA unless `ios-gate.sh` exited `0` on the exact tree being archived.
- Never bypass hooks with `--no-verify`.
- Never push local release or TestFlight branches directly to upstream without maintainer approval.

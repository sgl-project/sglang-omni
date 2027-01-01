# Cross-Platform Multi-Device Sync Protocol Proposal

This proposal defines five minimal, orthogonal primitives layered onto `Voxt/internal/transfer` (#5305) so **macOS, Windows, and iOS** can sync all shared Voxt settings and evolve new features independently—without breaking older clients, overwriting device-specific state, or bumping SQLite `PRAGMA user_version` (`13`).

## 1. Motivation

Voxt now spans macOS, Windows (#3861), and iOS, and already has a strong transfer foundation in `Voxt/internal/transfer` (#5305), SQLite online backup (#5303, #5308), and opt-in key export (#5313). As multiple platforms and feature teams ship on independent release cadences, syncing **all shared user state** (prompts, preferences, dictionaries, rules, snippets, multi-account providers, credentials, and future feature domains) hits five concrete structural gaps on `main`:

1. **Fail-closed validation blocks mixed-version and mobile peers (`Voxt/internal/transfer/format.go:133-193`).** `Document.validate()` rejects `SourcePlatform == "ios"`, `DatabaseVersion > 13`, `SettingsVersion > 8`, and any unknown section, item kind, option ID, or JSON field. Whenever one platform ships a new setting or feature domain, older desktop or mobile builds reject the entire sync payload.
2. **No general boundary between portable config and device-local state (`Voxt/internal/transfer/plan.go:401-403`).** Today `builder.option()` handles cross-OS differences with an ad-hoc Windows `if` branch (`platform == "windows" && ns == "asr" && mapped != "asr.accurate"`). Encoding platform differences (local runtimes, OS-specific shortcuts, hardware flags, microphones) as hardcoded branches couples every platform team to `transfer`.
3. **Loopback addresses leak into continuous cross-device sync (`Voxt/internal/transfer/validate.go:171-176`).** `safeEndpoint()` permits loopback hosts (`localhost`, `127.0.0.1`, `::1`). Keeping loopback is useful for one-shot same-machine `.voxtsettings`/`.voxtlibrary` backup and restore (already guarded across machines by `confirm-endpoint`), but continuous `.voxtsync` snapshots should not emit machine-local loopback providers across devices.
4. **Dictionary `updated_at` is lost during transfer (`Voxt/internal/transfer/export.go:16-21`).** `word` omits `updated_at`, so imports stamp arrival time instead of edit time—breaking consistent `updated_at DESC` ordering across devices (`#5388` Finding #10).
5. **Multi-account providers and OAuth sign-in lack an explicit credential policy.** `settings.Provider` (`Voxt/internal/settings/providers.go`) carries no account `label`, `capabilities`, or `credential_ref`, while rotating OAuth sessions (`internal/codexauth`, `Preset.SignIn == true`) must stay device-local even when static API keys opt in via `#5313` (`keys:portable`).

**Goal:** Establish one transport-agnostic contract on top of `Voxt/internal/transfer` that works identically across desktop file/folder sync (`voxt-sync`, `.voxtsettings`, `.voxtsync`), `.voxtlibrary` (selective import on `main`; portable handoff in open PR `#5252`), and mobile transports (**CloudKit** or an **iCloud Drive app container `.voxtsync` file** via `Voxt/ios/voxtcore`, reserving iCloud KVS strictly for small flags because KVS is capped at 1 MB total while `transfer` allows up to 2 MB per item / 32 MB per document). Domain packages (`internal/settings`, `internal/store`, `internal/providers`, `internal/dict`, `internal/snippet`, `internal/appctx`) stay completely zero-sync.

## 2. Options Considered and Rationale

| Option | Approach | Pros | Why Rejected / Chosen |
|---|---|---|---|
| **A. Ad-hoc per-platform patches** | Allow `"ios"` in `format.go`, keep adding per-OS `if` branches in `plan.go`, and write separate portable helpers per platform | Small initial diff | **Rejected.** Every new feature domain or OS capability forces lockstep releases across Mac, Windows, and iOS; older builds still fail closed on unknown fields. |
| **B. Parallel sync stack + SQLite v14** | Build a separate sync package with new SQLite tables (`PRAGMA user_version = 14`) | Clean-slate schema | **Rejected.** Duplicates `#5305`'s encryption, positive-list validation, undo points, and anti-hijack guards; `sqlitestore/library_schema.go` strictly validates `sqlite_schema` and bumping `user_version` breaks older `.voxtlibrary` imports. |
| **C. Five orthogonal primitives on `Voxt/internal/transfer` (Chosen)** | Additive, backward-compatible extensions to `transfer` (`Document`, `Item`, planning/validation), exposed to iOS via `Voxt/ios/voxtcore` with zero SQLite `user_version` bump | Preserves `#5305` undo, encryption, and anti-hijack invariants; decouples transports from data semantics; lets any platform add features or sync across mixed versions without collisions. | **Chosen.** Small, incremental PRs on top of `Voxt/internal/transfer` (and optional zero-SQLite subpackage `Voxt/internal/transfer/proto` recorded in `Voxt/internal/archtest/imports.txt`). |

## 3. Protocol Specification (Five Minimal Primitives)

### 3.1 Primitive 1 — Domain-Isolated Envelope & Causality

Keep `#5305`'s fine-grained `Item` model (independent records per option, term, rule, snippet, and provider rather than one monolithic JSON blob) and add three additive capabilities:

- **Namespace isolation (`ns` / `section`):** Shared domains (`prompts`, `preferences`, `dictionary`, `rules`, `snippets`, `services`, `models`, and future shared domains) sit alongside optional platform-scoped namespaces (`platform.macos.*`, `platform.windows.*`, `platform.ios.*`) so OS-specific features (global hotkeys, window rules, iOS keyboard settings) sync cleanly among same-OS devices without colliding on other platforms.
- **Per-record vector clocks for v1:** Keep `#5305`'s per-record vector clocks (`clock map[string]uint64` in `transfer/sync_types.go`), explicit `Deleted` tombstones, 3-way `mergeWord` for concurrent dictionary edits, and interactive `Conflict` review for high-stakes prose/provider edits. Per-field clocks (`field_clocks`) are explicitly deferred from v1 and will only be added if real conflict reports justify the extra complexity.
- **Preserve dictionary edit timestamps (`#5388` Finding #10) without sync ping-pong:** Carry optional `updated_at` (Unix ms, `>= 0`) on `word` in `Voxt/internal/transfer/export.go:16-21`, with three strict invariants:
  1. **Excluded from `content()` hashing (`sync_merge.go`):** `updated_at` does not participate in local-edit change detection, so importing a term never triggers a false local edit or ping-pong loop.
  2. **Preserved verbatim on import (`records.go`):** When incoming `updated_at > 0`, import writes the received timestamp unchanged (including when only `updated_at` differs); legacy peers omitting `updated_at` (`<= 0`) fall back to local arrival time.
  3. **Commutative merge in `mergeWord()`:** Concurrent edits to the same term keep `max(a.updated_at, b.updated_at)` so both peers derive identical merged payloads under `joinClock` and never hit `ErrFork`.
- **Transport metadata stays out of the envelope:** Sync cursors, folder file hashes, `.voxt-sync` undo points, HTTP ETags, and CloudKit `systemFields` live strictly in local adapter state (`.voxt-sync/` or app-local storage), never inside `Document` or SQLite schema migrations.

### 3.2 Primitive 2 — Three-Tier Ownership Boundary

Every piece of state in Voxt belongs to exactly one tier:

| Tier | Sync Scope | Examples | Invariant |
|---|---|---|---|
| **Tier A: Portable Domain** | Synced across all platforms | Prompts, writing/cleanup preferences, dictionary terms + `updated_at`, snippets, rules, remote provider accounts (`label`, `endpoint`, `model`, multi-slot `custom-N`), future portable feature configs | Zero plaintext secrets, zero filesystem paths. **Loopback scope:** loopback hosts (`localhost`, `*.localhost`, `127.0.0.1`, `::1`, or any loopback IP across `http`/`https`/`ws`/`wss`) are excluded from continuous `.voxtsync` snapshots (`doc.DeviceID != ""`), while remaining allowed in one-shot `.voxtsettings`/`.voxtlibrary` backup/restore files (where cross-machine endpoint changes are already guarded by `confirm-endpoint` + `Vacant()`). |
| **Tier B: Device-Local Binding** | Never synced; never overwrites a peer | Per-machine active-model override, local model files/weights (e.g., macOS MLX, Windows MLX CUDA `#5470`, iOS Apple Speech / ANE), local loopback servers during `.voxtsync`, microphone UID, hardware acceleration flags | Overrides Tier A locally at runtime without mutating synced records. |
| **Tier C: Secret Vault Ref** | Pointer synced; secret governed by policy | `CredentialRef { cred_id, kind, sync_policy }` | **Hard rule:** All current and future secret-bearing fields MUST use `CredentialRef` (Tier C) only—never stored inline in `provider` or any Tier A JSON payload. |

**Secret `sync_policy` rules:**

- **`synced_vault`** (static API keys): Maps directly to `#5313`'s opt-in `keys:portable` for `.voxtlibrary`, OS credential stores (macOS/iOS Keychain, Windows Credential Manager `Voxt/internal/secrets/secrets_windows.go`), or a future explicit E2EE vault—and stays excluded by default from `.voxtsettings` and `.voxtsync`. Preserves `#5305`'s anti-hijack guard in `transfer/records.go:264-285` (`Options.Approved[id] == dest` and `Options.Vacant(id)` before accepting an endpoint change).
- **`device_local`** (rotating OAuth / sign-in sessions, e.g. `internal/codexauth` where `Preset.SignIn == true`): **Never synced across devices** (consistent with `transfer/validate.go:154` and `#5313`). A peer receiving non-secret account metadata keeps its own local session or prompts sign-in locally, preventing refresh-token revocation races.

### 3.3 Primitive 3 — Soft `EntityRef` & Four-State Resolution *(Phase 2 Direction — Non-Blocking for PR 1)*

Cross-entity dependencies (e.g., a feature pointing to a provider account, which points to a `CredentialRef`) use soft references (`{ "kind", "id" }`) rather than hard foreign keys so out-of-order or partial-section sync never fails. Every reference resolves locally into one of four deterministic states:

1. **`resolved`:** Target exists, required capabilities are supported on this host, and required credentials are ready.
2. **`pending`:** Referenced ID has not arrived yet (e.g., partial section sync).
3. **`tombstoned`:** Referenced entity was explicitly deleted on a peer (`Deleted`).
4. **`unavailable(reason)`:** Target exists but cannot execute on this host (`unsupported_capability`, `missing_local_secret`, `newer_schema_version`).

**Non-destructive peer invariant:** When a device resolves `unavailable(reason)`, it falls back locally or shows a non-blocking status cue—it **never** mutates or deletes the peer's synced reference.

### 3.4 Primitive 4 — Open Capability Tags & Deterministic Fallback Chain *(Phase 2 Direction — Non-Blocking for PR 1)*

Once multiple platforms add local runtime rules beyond the single Windows branch in `transfer/plan.go:401-403`, replace hardcoded OS model checks with open capability tags on providers and execution targets (e.g., `["speech", "runtime.cloud.http"]`, `["language", "runtime.cloud.oauth"]`, or host-specific tags like `runtime.macos.mlx`, `runtime.windows.cuda`, `runtime.ios.ane`).

Each feature (`transcribe`, `translate`, `rewrite`) resolves its active target locally in fixed order:

1. **Tier B local binding** (if the user pinned a device-specific target on this machine).
2. **Tier A `primary_ref`** (if `resolved` and all required capabilities are supported locally).
3. **Tier A `fallback_refs[]`** in order (first `resolved` portable remote target).
4. **`needs_attention(reason)`** surfaced to UI without overwriting Tier A.

Result: macOS, Windows, and iOS can share one portable configuration and sync bidirectionally indefinitely with zero ping-pong overwrites, regardless of which local runtimes or capabilities each device has.

### 3.5 Primitive 5 — Safe Unknown Passthrough & Schema Ceiling

Relax `Document.validate()` (`Voxt/internal/transfer/format.go:133-193`) from fail-closed on unfamiliar non-secret additions while strictly preserving `#5305`'s positive-list security guarantee for providers and credentials:

- **Accept `"ios"`** alongside `"macos"`, `"windows"`, `"linux"`, and `"library"` in `SourcePlatform`.
- **Whole-record passthrough for non-secret namespaces only:** Clients that do not recognize an incoming section or `Item.Kind` in a sender-marked non-secret namespace preserve the whole raw record opaquely in `.voxt-sync/` local sidecar state only (never in SQLite `documents`) and re-emit it intact on subsequent exports instead of rejecting the document or stripping the peer's data.
- **Strict positive-list preserved on `provider` (no unchecked unknown-field passthrough):** `provider` records keep `RejectUnknownMembers(true)` + `portableProvider()` validation so an older client never relays an uninspected field that could carry a secret (such as a future `headers` field).
- **Schema ceiling (`item_schema_ver`):** Adding optional fields to non-secret records keeps `item_schema_ver` unchanged. Only breaking changes—or additive fields on strictly validated records like `provider`—bump `item_schema_ver`:
  - For non-secret records with `item_schema_ver > maxSupported`, older clients treat the single record as read-only opaque passthrough in `.voxt-sync/`.
  - For `provider` records with `item_schema_ver > maxSupported` (or unknown fields), older clients **skip that single record with a user-visible notice** (neither failing the whole sync nor blindly relaying uninspected fields).

## 4. Compatibility Matrix & Verification Plan

### 4.1 Concrete `main` Gaps Closed by Follow-Up Implementation PRs

PR 1 is intentionally independent of Primitives 3 & 4 so iOS/mixed-version sync unblocks immediately without waiting for cross-platform capability tags.

| Area | Current State on `main` (`d1a6d36b7`) | Proposed Change | Follow-Up PR Scope |
|---|---|---|---|
| Platform & safe passthrough | `transfer/format.go:137,146` rejects `"ios"`, `DatabaseVersion > 13`, `SettingsVersion > 8`, unknown sections/kinds | Accept `"ios"`; allow whole-record opaque passthrough in `.voxt-sync/` for non-secret namespaces; keep `provider` strictly positive-list (skip higher `item_schema_ver` with notice) | PR 1 (`Voxt/internal/transfer`) |
| Loopback filter on `.voxtsync` | `transfer/validate.go:171-176` permits loopback in all exports | Keep loopback in one-shot `.voxtsettings`/`.voxtlibrary` (`confirm-endpoint` guarded); exclude all-scheme loopback hosts in continuous `.voxtsync` (`doc.DeviceID != ""`) | PR 1 (`Voxt/internal/transfer`) |
| Dictionary `updated_at` | `transfer/export.go:16-21` omits `updated_at`; import stamps current time | Serialize optional `updated_at` in `word`, exclude from `content()` hash, preserve verbatim on import when `> 0`, take `max()` in `mergeWord()` (`#5388` Finding #10) | PR 1 (`Voxt/internal/transfer`) |
| Capability-based resolution *(Phase 2)* | `transfer/plan.go:401-403` hardcodes Windows `asr.accurate` check | Capability-tag matching + deterministic Tier B → `primary_ref` → `fallback_refs[]` resolution (lands when iOS/Windows add second platform rule) | PR 2 (`Voxt/internal/transfer` + `settings`) |
| Multi-account & `CredentialRef` *(Phase 2)* | `settings.Provider` lacks `label`, `capabilities`, `credential_ref` | Additive optional fields on `settings.Provider` (with `item_schema_ver`); explicit `synced_vault` vs `device_local` policy | PR 2 (`Voxt/internal/settings` + `transfer`) |
| iOS C-ABI bridge | `Voxt/ios/voxtcore/` has no `transfer` export/plan/apply bridge | Expose `transfer` Export / Plan / Apply through `Voxt/ios/voxtcore` (coordinate with open PR `#5252`) | PR 3 (`Voxt/ios/voxtcore`) |

### 4.2 Required Verification Gates (Implementation PRs)

No SQLite `PRAGMA user_version` bump (`user_version` stays `13`; `sqlitestore/library_schema.go` remains unchanged). Implementation PRs will be gated by automated Go tests in `Voxt/internal/transfer` covering:

1. **Cross-platform round-trip matrix (macOS ↔ Windows ↔ iOS):** Portable config merges cleanly (prompts, preferences, dictionary, snippets, rules, multi-slot `custom-N`), device-local bindings stay isolated, `unavailable` references fall back locally without mutating synced state, and repeated two-way syncs produce zero ping-pong diffs.
2. **Mixed-version passthrough & provider positive-list:** Newer client emits an unknown non-secret namespace record and a higher `item_schema_ver` `provider` record; older-capability decoder round-trips the unknown non-secret record losslessly via `.voxt-sync/` while skipping (never relaying) the unrecognized `provider` record without failing the rest of the sync.
3. **Dictionary `updated_at` parity & zero-diff sync:** `ORDER BY updated_at DESC, id DESC` produces identical top-20 hotword slices before export and after import across platforms; a subsequent two-way sync after an import produces zero changes; concurrent edits converge via `max(updated_at)` without `ErrFork`.
4. **Security invariants:** All-scheme loopback endpoints blocked in `.voxtsync` (`doc.DeviceID != ""`) while preserved in one-shot `.voxtsettings`/`.voxtlibrary` with `confirm-endpoint`; `device_local` (`SignIn == true`) credentials never exported; `#5305` `Approved` + `Vacant()` anti-hijack tests remain green.

## 5. Decisions Settled During Review

1. **Per-record clocks for v1:** Keep `#5305`'s per-record vector clocks (`map[string]uint64`) + 3-way `mergeWord` for v1; defer `field_clocks` until real conflict reports justify it.
2. **Opaque passthrough storage:** Keep unknown non-secret records strictly in `.voxt-sync/` local sidecar state only (zero touch to SQLite `documents` or `.voxtlibrary`).
3. **Loopback exemption scope:** Keep loopback allowed in one-shot `.voxtsettings` and `.voxtlibrary` files (guarded across machines by `confirm-endpoint`); drop all-scheme loopback hosts only from continuous `.voxtsync` sync snapshots.
4. **Key export unification:** Map `CredentialRef.sync_policy == "synced_vault"` directly onto `#5313`'s opt-in `keys:portable` for `.voxtlibrary` and keep keys excluded by default from `.voxtsettings` and `.voxtsync` until an explicit E2EE vault transport exists.

# Cross-Platform Multi-Device Sync Protocol Proposal

This proposal defines five minimal, orthogonal primitives layered onto `Voxt/internal/transfer` (#5305) so **macOS, Windows, and iOS** can sync all shared Voxt settings and evolve new features independently—without breaking older clients, overwriting device-specific state, or bumping SQLite `PRAGMA user_version` (`13`).

## 1. Motivation

Voxt now spans macOS, Windows (#3861), and iOS, and already has a strong transfer foundation in `Voxt/internal/transfer` (#5305), SQLite online backup (#5303, #5308), and opt-in key export (#5313). As multiple platforms and feature teams ship on independent release cadences, syncing **all shared user state** (prompts, preferences, dictionaries, rules, snippets, multi-account providers, credentials, and future feature domains) hits five concrete structural gaps on `main`:

1. **Fail-closed validation blocks mixed-version and mobile peers (`Voxt/internal/transfer/format.go:133-193`).** `Document.validate()` rejects `SourcePlatform == "ios"`, `DatabaseVersion > 13`, `SettingsVersion > 8`, and any unknown section, item kind, option ID, or JSON field. Whenever one platform ships a new setting or feature domain, older desktop or mobile builds reject the entire sync payload.
2. **No general boundary between portable config and device-local state (`Voxt/internal/transfer/plan.go:401-403`).** Today `builder.option()` handles cross-OS differences with an ad-hoc Windows `if` branch (`platform == "windows" && ns == "asr" && mapped != "asr.accurate"`). Encoding platform differences (local runtimes, OS-specific shortcuts, hardware flags, microphones) as hardcoded branches couples every platform team to `transfer`.
3. **Loopback addresses leak into portable exports (`Voxt/internal/transfer/validate.go:171-176`).** `safeEndpoint()` still permits `http`/`ws` on `localhost`, `127.0.0.1`, and `::1` during cross-device provider export, allowing one machine's local address to pollute another device.
4. **Dictionary `updated_at` is lost during transfer (`Voxt/internal/transfer/export.go:16-21`).** `word` omits `updated_at`, so imports stamp arrival time instead of edit time—breaking consistent `updated_at DESC` ordering across devices (`#5388` Finding #10).
5. **Multi-account providers and OAuth sign-in lack an explicit credential policy.** `settings.Provider` (`Voxt/internal/settings/providers.go`) carries no account `label`, `capabilities`, or `credential_ref`, while rotating OAuth sessions (`internal/codexauth`, `Preset.SignIn == true`) must stay device-local even when static API keys opt in via `#5313` (`keys:portable`).

**Goal:** Establish one transport-agnostic contract on top of `Voxt/internal/transfer` that works identically across desktop file/folder sync (`voxt-sync`, `.voxtsettings`, `.voxtsync`), `.voxtlibrary` (#5252), and mobile transports (iOS iCloud KVS / CloudKit via `Voxt/ios/voxtcore`), while keeping domain packages (`internal/settings`, `internal/store`, `internal/providers`, `internal/dict`, `internal/snippet`, `internal/appctx`) completely zero-sync.

## 2. Options Considered and Rationale

| Option | Approach | Pros | Why Rejected / Chosen |
|---|---|---|---|
| **A. Ad-hoc per-platform patches** | Allow `"ios"` in `format.go`, keep adding per-OS `if` branches in `plan.go`, and write separate portable helpers per platform | Small initial diff | **Rejected.** Every new feature domain or OS capability forces lockstep releases across Mac, Windows, and iOS; older builds still fail closed on unknown fields. |
| **B. Parallel sync stack + SQLite v14** | Build a separate sync package with new SQLite tables (`PRAGMA user_version = 14`) | Clean-slate schema | **Rejected.** Duplicates `#5305`'s encryption, positive-list validation, undo points, and anti-hijack guards; `sqlitestore/library_schema.go` strictly validates `sqlite_schema` and bumping `user_version` breaks older `.voxtlibrary` imports. |
| **C. Five orthogonal primitives on `Voxt/internal/transfer` (Chosen)** | Additive, backward-compatible extensions to `transfer` (`Document`, `Item`, planning/validation), exposed to iOS via `Voxt/ios/voxtcore` with zero SQLite `user_version` bump | Preserves `#5305` undo, encryption, and anti-hijack invariants; decouples transports from data semantics; lets any platform add features or sync across mixed versions without collisions. | **Chosen.** Small, incremental PRs on top of `Voxt/internal/transfer` (and optional zero-SQLite subpackage `Voxt/internal/transfer/proto` recorded in `Voxt/internal/archtest/imports.txt`). |

## 3. Protocol Specification (Five Minimal Primitives)

### 3.1 Primitive 1 — Domain-Isolated Envelope & Field-Level Causality

Keep `#5305`'s fine-grained `Item` model (independent records per option, term, rule, snippet, and provider rather than one monolithic JSON blob) and add three additive capabilities:

- **Namespace isolation (`ns` / `section`):** Shared domains (`prompts`, `preferences`, `dictionary`, `rules`, `snippets`, `services`, `models`, and future shared domains) sit alongside optional platform-scoped namespaces (`platform.macos.*`, `platform.windows.*`, `platform.ios.*`) so OS-specific features (global hotkeys, window rules, iOS keyboard settings) sync cleanly among same-OS devices without colliding on other platforms.
- **Per-field causality on structured records:** Preserve `#5305`'s per-record vector clocks (`clock map[string]uint64` in `transfer/sync_types.go`), explicit `Deleted` tombstones, and interactive `Conflict` review for high-stakes prose fields (prompts, app rules). Allow optional per-field causal metadata (`field_clocks`) on structured records so independent edits to different fields of the same entity (e.g., iOS renames a provider `label` while desktop updates its `model`) merge without spurious conflicts.
- **Preserve dictionary edit timestamps (`#5388` Finding #10):** Add optional `updated_at` (Unix ms) to `word` in `Voxt/internal/transfer/export.go:16-21` and preserve it on import so `ORDER BY updated_at DESC, id DESC` stays identical across devices.
- **Transport metadata stays out of the envelope:** Sync cursors, folder file hashes, `.voxt-sync` undo points, HTTP ETags, and CloudKit `systemFields` live strictly in local adapter state (`.voxt-sync/` or app-local storage), never inside `Document` or SQLite schema migrations.

### 3.2 Primitive 2 — Three-Tier Ownership Boundary

Every piece of state in Voxt belongs to exactly one tier:

| Tier | Sync Scope | Examples | Invariant |
|---|---|---|---|
| **Tier A: Portable Domain** | Synced across all platforms | Prompts, writing/cleanup preferences, dictionary terms + `updated_at`, snippets, rules, remote provider accounts (`label`, `endpoint`, `model`, multi-slot `custom-N`), future portable feature configs | Zero plaintext secrets, zero filesystem paths, zero loopback URLs (`localhost`, `127.0.0.1`, `::1` rejected by `portableProvider()`). |
| **Tier B: Device-Local Binding** | Never synced; never overwrites a peer | Per-machine active-model override, local model files/weights (e.g., macOS MLX, Windows MLX CUDA `#5470`, iOS Apple Speech / ANE), microphone UID, hardware acceleration flags | Overrides Tier A locally at runtime without mutating synced records. |
| **Tier C: Secret Vault Ref** | Pointer synced; secret governed by policy | `CredentialRef { cred_id, kind, sync_policy }` | Never stored inline in Tier A JSON. |

**Secret `sync_policy` rules:**

- **`synced_vault`** (static API keys): Synced only via an explicitly opted-in secret channel—`#5313` `keys:portable` for `.voxtlibrary`, OS credential stores (macOS/iOS Keychain, Windows Credential Manager `Voxt/internal/secrets/secrets_windows.go`), or a future E2EE vault. Preserves `#5305`'s anti-hijack guard in `transfer/records.go:264-285` (`Options.Approved[id] == dest` and `Options.Vacant(id)` before accepting an endpoint change).
- **`device_local`** (rotating OAuth / sign-in sessions, e.g. `internal/codexauth` where `Preset.SignIn == true`): **Never synced across devices** (consistent with `transfer/validate.go:154` and `#5313`). A peer receiving the account metadata keeps its own local session or prompts sign-in locally, preventing refresh-token revocation races.

### 3.3 Primitive 3 — Soft `EntityRef` & Four-State Resolution

Cross-entity dependencies (e.g., a feature pointing to a provider account, which points to a `CredentialRef`) use soft references (`{ "kind", "id" }`) rather than hard foreign keys so out-of-order or partial-section sync never fails. Every reference resolves locally into one of four deterministic states:

1. **`resolved`:** Target exists, required capabilities are supported on this host, and required credentials are ready.
2. **`pending`:** Referenced ID has not arrived yet (e.g., partial section sync).
3. **`tombstoned`:** Referenced entity was explicitly deleted on a peer (`Deleted`).
4. **`unavailable(reason)`:** Target exists but cannot execute on this host (`unsupported_capability`, `missing_local_secret`, `newer_schema_version`).

**Non-destructive peer invariant:** When a device resolves `unavailable(reason)`, it falls back locally or shows a non-blocking status cue—it **never** mutates or deletes the peer's synced reference.

### 3.4 Primitive 4 — Open Capability Tags & Deterministic Fallback Chain

Replace hardcoded OS model checks (`transfer/plan.go:401-403`) with open capability tags on providers and execution targets (e.g., `["speech", "runtime.cloud.http"]`, `["language", "runtime.cloud.oauth"]`, or host-specific tags like `runtime.macos.mlx`, `runtime.windows.cuda`, `runtime.ios.ane`).

Each feature (`transcribe`, `translate`, `rewrite`) resolves its active target locally in fixed order:

1. **Tier B local binding** (if the user pinned a device-specific target on this machine).
2. **Tier A `primary_ref`** (if `resolved` and all required capabilities are supported locally).
3. **Tier A `fallback_refs[]`** in order (first `resolved` portable remote target).
4. **`needs_attention(reason)`** surfaced to UI without overwriting Tier A.

Result: macOS, Windows, and iOS can share one portable configuration and sync bidirectionally indefinitely with zero ping-pong overwrites, regardless of which local runtimes or capabilities each device has.

### 3.5 Primitive 5 — Unknown Passthrough & Schema Ceiling

Relax `Document.validate()` (`Voxt/internal/transfer/format.go:133-193`) from fail-closed on unfamiliar additions to safe passthrough:

- **Accept `"ios"`** alongside `"macos"`, `"windows"`, `"linux"`, and `"library"` in `SourcePlatform`.
- **Unknown namespaces & item kinds:** Clients that do not recognize an incoming section or `Item.Kind` (such as a future feature domain or another platform's namespace) preserve the raw record opaquely in local sync state (`.voxt-sync/`) and re-emit it intact on subsequent exports instead of rejecting the document or stripping the peer's data.
- **Unknown JSON fields:** Structured payloads preserve unrecognized optional keys on round-trip (while continuing to reject malformed types, oversized records, and secret-bearing paths).
- **Schema ceiling (`item_schema_ver`):** Adding optional fields keeps `item_schema_ver` unchanged. Only breaking structural changes bump `item_schema_ver`; older clients encountering `item_schema_ver > maxSupported` treat that single record as read-only opaque passthrough rather than failing the whole sync.

## 4. Compatibility Matrix & Verification Plan

### 4.1 Concrete `main` Gaps Closed by Follow-Up Implementation PRs

| Area | Current State on `main` (`d1a6d36b7`) | Proposed Change | Follow-Up PR Scope |
|---|---|---|---|
| Platform & version validation | `transfer/format.go:137,146` rejects `"ios"`, `DatabaseVersion > 13`, `SettingsVersion > 8`, unknown sections/fields | Accept `"ios"`; allow opaque passthrough for unknown sections/kinds/fields and per-item `item_schema_ver` | PR 1 (`Voxt/internal/transfer`) |
| Loopback export guard | `transfer/validate.go:171-176` permits `localhost`/`127.0.0.1`/`::1` | Reject loopback hosts in cross-device `portableProvider()` (keep loopback allowed only for local same-host validation) | PR 1 (`Voxt/internal/transfer`) |
| Dictionary `updated_at` | `transfer/export.go:16-21` omits `updated_at`; import stamps current time | Serialize optional `updated_at` in `word` and preserve on import (`#5388` Finding #10) | PR 1 (`Voxt/internal/transfer`) |
| Capability-based resolution | `transfer/plan.go:401-403` hardcodes Windows `asr.accurate` check | Capability-tag matching + deterministic Tier B → `primary_ref` → `fallback_refs[]` resolution | PR 2 (`Voxt/internal/transfer` + `settings`) |
| Multi-account & `CredentialRef` | `settings.Provider` lacks `label`, `capabilities`, `credential_ref` | Additive optional fields on `settings.Provider`; explicit `synced_vault` vs `device_local` policy | PR 2 (`Voxt/internal/settings` + `transfer`) |
| iOS C-ABI bridge | `Voxt/ios/voxtcore/` has no `transfer` export/plan/apply bridge | Expose `transfer` Export / Plan / Apply through `Voxt/ios/voxtcore` (coordinate with `#5252`) | PR 3 (`Voxt/ios/voxtcore`) |

### 4.2 Required Verification Gates (Implementation PRs)

No SQLite `PRAGMA user_version` bump (`user_version` stays `13`; `sqlitestore/library_schema.go` remains unchanged). Implementation PRs will be gated by automated Go tests in `Voxt/internal/transfer` covering:

1. **Cross-platform round-trip matrix (macOS ↔ Windows ↔ iOS):** Portable config merges cleanly (prompts, preferences, dictionary, snippets, rules, multi-slot `custom-N`), device-local bindings stay isolated, `unavailable` references fall back locally without mutating synced state, and repeated two-way syncs produce zero ping-pong diffs.
2. **Mixed-version passthrough:** Newer client emits an unknown namespace, unknown optional JSON field, and higher `item_schema_ver`; older-capability decoder round-trips all three losslessly while editing known fields.
3. **Dictionary `updated_at` parity:** `ORDER BY updated_at DESC, id DESC` produces identical top-20 hotword slices before export and after import across platforms.
4. **Security invariants:** Loopback endpoints blocked from portable export; `device_local` (`SignIn == true`) credentials never exported; `#5305` `Approved` + `Vacant()` anti-hijack tests remain green.

## 5. Open Decisions (Reviewer Focus)

1. **Per-field causality vs. per-record vector clocks (`@fcranzhou`, `@cosekii`):** Keep `#5305`'s per-record vector clocks (`map[string]uint64`) as the baseline and add optional `field_clocks` only for structured records (`provider`, `term`) so concurrent non-overlapping field edits auto-merge while prompt/rule conflicts stay interactive—or keep per-record clocks everywhere for v1?
2. **Where opaque unknown-passthrough records live (`@fcranzhou`, `@cosekii`):** Keep opaque unknown records strictly in `.voxt-sync/` local sidecar state (zero touch to SQLite `documents` and `.voxtlibrary`), or also allow an optional `documents` key for single-file `.voxtlibrary` handoffs (#5252)?
3. **Loopback exemption scope (`@0xtoward`, `@fcranzhou`):** Should `safeEndpoint()` block `localhost`/`127.0.0.1`/`::1` unconditionally in `portableProvider()` (recommended, since local servers are Tier B), or keep an opt-in flag for same-machine backup/restore?
4. **Key export unification (`@ruiling-smartbear`, `@fcranzhou`):** Confirm `CredentialRef.sync_policy == "synced_vault"` maps directly onto `#5313`'s opt-in `keys:portable` for `.voxtlibrary` and stays excluded by default from `.voxtsettings`/`.voxtsync` until an explicit E2EE vault transport exists.

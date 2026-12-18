# Universal ASR Hotword and Cross-Device Sync Protocol Proposal

This proposal defines a model-agnostic ASR request/response contract and a Mac/iOS configuration sync boundary for Voxt and `sglang-omni`, without introducing a custom DSL or per-model client patches.

## 1. Motivation

Two structural gaps block cross-platform consistency across Voxt Desktop (macOS/MLX), Voxt iOS, and `sglang-omni` (CUDA/MLX):

1. **Fragmented hotword and diarization wire formats force per-model client patches.**
   - Hosted MOSS (`api.mosi.cn`) accepts hotwords via `keyterms` (JSON string array) and diarization via `response_format=diarized_json`, while ignoring `prompt` and rejecting `verbose_json` (HTTP 400).
   - Self-hosted `sglang-omni` (CUDA and MLX C++) currently ignores `keyterms`, treats any non-empty `prompt` as a full instruction override (`sglang_omni/models/moss_transcribe_diarize/request_builders.py:251-278`, `sglang_omni_mlx/native/src/moss/moss_transcribe_diarize_server.cpp:35`), and diverges on `segments[].speaker` output shape.
   - While Voxt Desktop today preserves MTD accuracy by manually assembling `mossDiarizePrompt + " Hotwords: "` in `prompt` (`Voxt/internal/omni/asr.go:259-266`), every client and backend ends up owning divergent per-model suffix rules (for example, desktop ` Hotwords: ` vs. cookbook #5368 `热词提示：`), and generic OpenAI-compatible callers that pass bare terms in `prompt` overwrite the base instruction.
2. **Mac-to-iOS and iOS-to-Mac configuration transfers lack a single Portable vs. Device-Local contract.**
   - Moving configurations between macOS (local MLX `asr.moss`, loopback endpoints) and iOS (Apple Speech / ANE, multi-slot `custom-N` profiles) breaks when local models or `127.0.0.1` URLs overwrite the receiving device's active engine, or when dictionary ordering diverges across the hosted 20-term cap.

**Goal:** Give the server single ownership of per-model hotword suffix assembly across hosted and self-hosted backends, and converge Mac/iOS configuration sync onto `Voxt/internal/transfer` (#5305) with a strict Portable vs. Device-Local boundary.

## 2. Options Considered and Rationale

| Option | Approach | Pros | Why Rejected / Chosen |
|---|---|---|---|
| **A. Overload OpenAI `prompt`** | Keep all hints in `prompt`; clients assemble per-model instruction + hotword strings (extending #4418 / #5368) | Zero server changes | **Rejected.** `api.mosi.cn` silently ignores `prompt`; clients must hardcode per-model base instructions and suffixes (`Hotwords:` vs. `热词提示：`); any generic caller passing bare hotwords wipes MTD's base instruction (dropping hit rate from **100%** to **35.7-42.9%**). |
| **B. New custom ASR DSL + SQLite v14 sync schema** | Introduce bespoke fields (`instruction`, `context`, capability discovery endpoint) and bump `.voxtlibrary` `PRAGMA user_version` to 14 | Expressive in theory | **Rejected (ecosystem and migration cost).** Breaks drop-in compatibility with OpenAI SDK, vLLM, and LiteLLM callers; bumping SQLite `user_version` causes older builds to reject newer `.voxtlibrary` files outright. |
| **C. Industry standards + minimal extension (Chosen)** | Reuse OpenAI `/v1/audio/transcriptions` + industry-converged `keyterms` + OpenAI `response_format=diarized_json`; implement Portable vs. Device-Local directly in `Voxt/internal/transfer` (#5305) | **Zero new DSL.** Aligns with OpenAI SDK (`extra_body`), MOSS Cloud (`keyterms`, `diarized_json`), ElevenLabs Scribe (`keyterms`), Deepgram Nova-3 (`keyterm`), AssemblyAI (`keyterms_prompt`), and Pipecat. One place owns per-model suffix assembly; backward-compatible fallback for older self-hosted servers. | **Chosen.** Small server additions on CUDA and MLX (`keyterms` parsing, `applied_keyterms` response field, `diarized_json` output). |

## 3. Protocol Specification

### 3.1 ASR Wire and Adapter Contract

```bash
curl -X POST <endpoint>/v1/audio/transcriptions \
  -F model=<model> \
  -F file=@audio.m4a \
  -F response_format=diarized_json \
  -F 'keyterms=["RadixArk","SGLang","KV Cache","VoxtNew"]'
```

- **`keyterms` (vocabulary biasing) and uniform cap:**
  - Ordered JSON string array. OpenAI Python SDK callers pass `extra_body={"keyterms": [...]}`.
  - **Uniform limit across hosted and self-hosted backends: max 20 items, max 30 characters per item** (matching `api.mosi.cn` and backed by M4 MLX scaling tests in H7 showing recall dropping from **92.9%** at 20-50 terms to **64.3%** at 100-200 terms with +40% latency and higher silence-echo rates).
  - **Overflow and validation rule:** Clients slice to the first 20 items (truncating or dropping items over 30 chars) before sending; servers reject malformed JSON or over-cap input (`>20` items or `>30` chars) with **HTTP 400**, matching `api.mosi.cn`.
- **`prompt` + `keyterms` composition rule:**
  - `prompt` keeps its standard OpenAI meaning (optional caller hint or full instruction override when non-empty).
  - When both `prompt` and `keyterms` are present, the server builds **`<non-empty prompt, else model default instruction> + <model hotword suffix>`**.
  - **Canonical MTD suffix rule:** If the base instruction contains Han characters (CJK default or CJK caller `prompt`, as in cookbook #5368), append `热词提示：<comma-joined terms>`; otherwise (default English `mossDiarizePrompt` or non-CJK `prompt`), append ` Hotwords: <comma-joined terms>`. Both score **14/14 (100%)** on M4 MLX.
  - Dictionary `notes` are LLM-cleanup-only and are never sent to ASR.
- **Backward compatibility with older unpatched self-hosted servers:**
  - Patched CUDA and MLX servers include `"applied_keyterms": <int>` in the JSON response (for both `json` and `diarized_json`).
  - When a client sends `keyterms` to a self-hosted endpoint and `"applied_keyterms"` is absent from the response, the client marks that endpoint as legacy for the session and falls back to sending the existing `mossDiarizePrompt + " Hotwords: "` suffix in `prompt`, preventing silent dictionary regressions when a server lags the app.
- **`response_format` and backward compatibility:**
  - `diarized_json`: OpenAI-standard diarized output `{"text": "...", "duration": ..., "applied_keyterms": ..., "segments": [{"id": "seg_001", "start": 0.0, "end": 3.2, "speaker": "S01", "text": "..."}]}` with clean tag-free `text` and segment text.
  - `json`: Preserves existing server behavior so callers that currently parse inline `[t][S01]` markup from `json` (`Voxt/internal/omni/final.go:81`, `policy.go:242`) do not break during rollout; callers migrating to structured/clean output switch to `diarized_json` (or strip markup at the adapter edge). Self-hosted servers keep `verbose_json` for backward compatibility.
- **Adaptation boundary (both self-hosted and direct cloud APIs):**
  - **Owned inference runtimes** (self-hosted `sglang-omni` CUDA, local Mac MLX binaries, iOS on-device ANE): map `keyterms`, `prompt`, and `diarized_json` internally per model (MTD appends the canonical suffix above; Qwen3-ASR routes to system context; Fun-ASR formats its hotword list).
  - **Direct third-party cloud APIs (no self-hosted server):** Voxt's shared Go Core (`Voxt/internal/asr`, compiled into both Mac and iOS) translates once at the vendor adapter edge (`api.mosi.cn` and self-hosted CUDA/MLX share one generic OpenAI + `keyterms` + `diarized_json` client; Soniox `context.terms`, Doubao `hotwords`, and OpenAI `prompt` map inside their vendor adapters).
- **Transport security:** Keep HTTPS mandatory for all non-loopback self-hosted endpoints (matching existing `asr.CheckEndpoint` in `Voxt/internal/asr/endpoint.go:31-43` and iOS ATS; Tailscale Serve provides HTTPS for LAN/remote Macs).

### 3.2 Mac and iOS Configuration Sync Boundary (`Voxt/internal/transfer`)

Build directly on the merged **`Voxt/internal/transfer`** package (#5305, `voxt-settings` format + `datadir.ReadLibraryConfiguration`) and expose it to iOS through `Voxt/ios/voxtcore` — no duplicate `datadir` export/import functions and no SQLite `user_version` bump. Coordinate optional API-key export with #5313 so keys travel through one agreed path.

- **Portable (synced losslessly both ways):** Non-loopback remote services (including `label`, `recognitionPrompt`, and multi-slot `custom-N`), dictionary terms, `speechContext`, `notes`, feature prompts, and snippets.
- **Dictionary ordering change (explicit new behavior):** `Voxt/internal/store/sqlitestore/dictionary.go:95` currently lists terms alphabetically (`ORDER BY term COLLATE NOCASE, id`). Hotword selection for the 20-term cap switches to **most-recently-edited first (`updated_at DESC, id DESC`)** so newly added domain terms survive the 20-item limit identically on Mac and iOS.
- **Device-Local (never synced, never overwrites the peer):** Local on-device models (Mac MLX `asr.*`, iOS Apple Speech / ANE), loopback URLs (`127.0.0.1` / `localhost`, skipped on cross-device import), and hardware acceleration flags (DFlash speculative decoding, Metal/GPU cache limits).
- **Import resolution rule:** Always merge Portable entries. If the exported active ASR is Device-Local, keep the receiving device's active speech engine unchanged instead of switching it to an unrelated saved remote service.

### 3.3 Out of Scope (Tracked Separately)

- **Client-side pre-send silence / VAD gating:** Any model that accepts hotwords can echo terms on pure silence or broadband noise (see H4). Desktop local MLX already guards against this with Silero VAD (`Voxt/internal/omni/live_final.go:108-112`); iOS / remote client-side silence gating is orthogonal to this wire and sync contract and will be proposed and evaluated separately.

## 4. Assumptions and Empirical Verification

Benchmarks were run (2026-12-18 to 2026-12-19) across **Colab NVIDIA L4 (CUDA 13.0, BF16)**, **Apple M4 (24 GB, native MLX C++ `moss_transcribe_diarize_server` Plain and DFlash)**, **Hosted MOSS (`api.mosi.cn`)**, and **iOS-branch sync matrix tests** using `Voxt/testdata/speech/sample-zh-en.wav` (10.5 s), two synthetic technical clips (13 domain terms, 14 terms total), 5 s silence/noise clips, and 5 anonymous local complex clips (aggregate metrics only, no user transcripts).

| Initial Assumption | Experiment | Measured Result | Protocol Impact |
|---|---|---|---|
| **H1:** `verbose_json` can serve as the shared diarization format | Probed `response_format` on `api.mosi.cn` | `verbose_json` returned **HTTP 400**; `diarized_json` returned **HTTP 200** with OpenAI `segments[].speaker`; `json` had **0** inline tags across all 11 clips | **Disproved.** Standardized diarization on **`diarized_json`**. |
| **H2:** `prompt` alone is sufficient vs. `keyterms` | Tested 4 prompt modes across L4 CUDA, M4 MLX, and `api.mosi.cn` (14 target terms) | **No hotwords:** `3/14 (21.4%)`. **Desktop `mossDiarizePrompt + " Hotwords: "` (`asr.go:259-266`):** `14/14 (100%, 2.42 s)` on M4 MLX. **Cookbook `CN_DEFAULT + "热词提示："` (#5368):** `14/14 (100%, 2.12 s)` on M4 MLX. **Bare hotwords in `prompt`:** drops to `6/14 (42.9%)` L4 / `5/14 (35.7%)` M4 MLX. **`api.mosi.cn`:** ignores `prompt`; current M4 MLX ignores `keyterms` (`0/1`). | **Refined.** Desktop's full-instruction `prompt` works today, so the case for `keyterms` is **single-place server ownership of per-model suffix assembly + wire parity with hosted MOSS**, plus `"applied_keyterms"` legacy fallback for unpatched servers. |
| **H3:** One `keyterms` primitive generalizes across model families, and `mossPlain` avoids tag stripping | Ran identical 14-term set on L4 CUDA (MTD vs. Qwen3-ASR-1.7B), M4 MLX (Plain vs. DFlash), and Hosted MOSS | **Hotwords:** MTD jumped **21.4% -> 100% (14/14)** across L4 (1.88 GB VRAM), M4 MLX, and Hosted Pro/Flash; Qwen3-ASR-1.7B jumped **35.7% -> 78.6% (11/14)** on L4 (4.70 GB VRAM). **Tag leak:** On real long speech in M4 MLX, `mossPlain` still leaked **18-51** inline tags and ran slower than native diarize prompt on 80 s speech (**3.16 s** vs. **2.72 s**). | **Verified + refined.** `keyterms` generalizes across architectures; structured tag-free output belongs in `diarized_json` rather than `mossPlain`, while `json` stays backward-compatible for existing callers. |
| **H4:** MTD never echoes hotwords on noise or silence | Tested 5 s silence, 5 s broadband noise, and 5 complex clips with 20 distractor keyterms | Hosted `api.mosi.cn` had **0/100** echoes on complex clips; **raw M4 MLX without VAD** echoed **2** keyterms (Plain) and **9** keyterms (DFlash) on 5 s noise, and 5 s digital silence hallucinated 134-267 chars across all MTD backends (0 chars on Qwen3-ASR). | **Refined.** Confirms why Desktop keeps Silero VAD (`live_final.go:108`); client-side iOS/remote silence gating will be proposed separately. |
| **H5:** M4 MLX + DFlash delivers practical speedup and fits 16-24 GB Macs | Benchmarked compiled `moss_transcribe_diarize_server` Plain vs. DFlash on Apple M4 (24 GB) | **Speedup:** **1.49x-1.76x** on 64-80 s speech (80 s in **2.72 s**, 64 s in **2.19 s**, **RTF 0.034** = 29x real-time; 14 s noisy speech **1.50x**). **Memory:** Peak RSS **1.24 GB** (Plain) / **1.50 GB** (DFlash). **Greedy parity:** **15/15 (100%)** on synthetic clips; minor 1-2 char/timestamp jitter on real `diar` clips. | **Verified.** Confirms DFlash belongs in Device-Local hardware settings, not portable sync. |
| **H6:** Existing Mac/iOS library sync handles local and remote providers cleanly | Ran 6-scenario matrix against the iOS branch's current library transfer path (HTTPS CUDA -> iOS, local MLX -> iOS, `127.0.0.1` -> iOS, iOS -> Mac local MLX, `custom-2`, 25-term ordering) | **1/6 PASS, 5/6 FAIL** on the unaligned iOS branch; will be committed as a failing regression test against `Voxt/internal/transfer` in the first sync implementation PR so the baseline is visible in CI on `main`. | **Disproved.** Establishes the 6-case CI regression gate for the `internal/transfer` implementation PR. |
| **H7:** Self-hosted MTD can safely support a 200-term cap | Scaled M4 MLX MTD hotword list across **20 / 50 / 100 / 200** terms (target terms placed last; measured 14-term recall, total speech latency, and 5 s silence/noise echoes) | **20 terms** (466 ch): **13/14 (92.9%)**, `2.27 s`, sil echoes `1`. **50 terms** (752 ch): **13/14 (92.9%)**, `2.97 s`, sil echoes `1`. **100 terms** (1212 ch): **9/14 (64.3%)**, `2.49 s`, sil echoes `9`. **200 terms** (2111 ch): **9/14 (64.3%)**, `3.17 s` (+40%), sil echoes `3`. | **Disproved 200 cap.** Recall cliffs above 50 terms and latency rises +40% at 200. Standardized on **`20 x 30` everywhere** for uniform cross-device behavior. |

## 5. Agreed Decisions and Next Implementation PRs

All four open questions from initial review are now settled:

1. **Server wire contract (CUDA and MLX):** Add `keyterms` (JSON string array, `20 x 30` cap, HTTP 400 on malformed/over-cap), `<prompt or default> + <canonical suffix>` composition, `"applied_keyterms"` response field for legacy-server fallback, and `response_format=diarized_json` (keeping `json` and `verbose_json` backward-compatible).
2. **Uniform `20 x 30` cap:** Same cap on hosted, CUDA, and MLX (clients slice to `20 x 30`, servers reject overflow with HTTP 400), backed by H7 scaling data.
3. **Sync rollout on `Voxt/internal/transfer`:** Implement the Portable vs. Device-Local boundary, recency-ordered dictionary hotword selection, and 6-case CI test directly in `internal/transfer` (#5305) exposed via `voxtcore`, coordinated with #5313 for optional API-key export.
4. **Transport security:** Keep HTTPS mandatory for non-loopback self-hosted endpoints (`asr.CheckEndpoint`).

# Universal ASR Hotword and Cross-Device Sync Protocol Proposal

This proposal defines a model-agnostic ASR request/response contract and a Mac/iOS configuration sync boundary for Voxt and `sglang-omni`, without introducing a custom DSL or per-model client patches.

## 1. Motivation

Two structural gaps block cross-platform consistency across Voxt Desktop (macOS/MLX), Voxt iOS, and `sglang-omni` (CUDA/MLX):

1. **Fragmented hotword and diarization wire formats force per-model client patches.**
   - Hosted MOSS (`api.mosi.cn`) accepts hotwords via `keyterms` (JSON string array) and diarization via `response_format=diarized_json`, while ignoring `prompt` and rejecting `verbose_json` (HTTP 400).
   - Self-hosted `sglang-omni` (CUDA and MLX C++) currently ignores `keyterms`, treats any non-empty `prompt` as a full instruction override (see #5368), and diverges on `segments[].speaker` output shape.
   - As a result, clients carry model-name branches across Go, Swift, and keyboard pipelines, and pointing a generic OpenAI-compatible client at self-hosted MOSS-Transcribe-Diarize (MTD) with dictionary hints overwrites the built-in transcription instruction.
2. **Mac-to-iOS and iOS-to-Mac configuration transfers fail on common setups.**
   - Running a 6-scenario matrix against current `Voxt/ios/voxtcore` and `Voxt/internal/datadir` passes only **1 of 6** real transfer cases: Mac local MLX (`asr.moss`) hijacks iOS onto a saved remote provider; `127.0.0.1` loopback URLs leak into iOS; iOS on-device exports overwrite Mac local MLX; `custom-2` multi-slot ASR profiles are dropped; and dictionary term order reverses relative to Mac's recency-first priority, causing hosted 20-term caps to diverge across devices.

**Goal:** Converge on one model-agnostic protocol so business logic in Mac/iOS clients needs zero per-model patches, while exported configurations import cleanly across devices.

## 2. Options Considered and Rationale

| Option | Approach | Pros | Why Rejected / Chosen |
|---|---|---|---|
| **A. Overload OpenAI `prompt`** | Keep all hints in `prompt`; clients assemble per-model instruction + hotword strings (extending #4418 / #5368) | Zero server changes | **Rejected (empirically broken).** `api.mosi.cn` silently ignores `prompt`; on `sglang-omni` MTD, passing bare hotwords in `prompt` wipes the base instruction (L4/M4 benchmarks show hotword hit rate dropping from **100%** to **35.7-42.9%** with dropped words); forces every client to maintain model-specific prompt templates. |
| **B. New custom ASR DSL + SQLite v14 sync schema** | Introduce bespoke fields (`instruction`, `context`, capability discovery endpoint) and bump `.voxtlibrary` `PRAGMA user_version` to 14 | Expressive in theory | **Rejected (ecosystem and migration cost).** Breaks drop-in compatibility with OpenAI SDK, vLLM, and LiteLLM callers; bumping SQLite `user_version` causes older Mac/iOS builds to reject newer `.voxtlibrary` files outright. |
| **C. Industry standards + minimal extension (Chosen)** | Reuse OpenAI `/v1/audio/transcriptions` + industry-converged `keyterms` + OpenAI `response_format=diarized_json`; keep `.voxtlibrary` at SQLite `user_version=13` with a strict Portable vs. Device-Local boundary | **Zero new DSL.** Aligns with OpenAI SDK (`extra_body`), MOSS Cloud (`keyterms`, `diarized_json`), ElevenLabs Scribe (`keyterms`), Deepgram Nova-3 (`keyterm`), AssemblyAI (`keyterms_prompt`), and Pipecat. Works with self-hosted backends and direct cloud APIs; backward compatible with existing files. | **Chosen.** Requires small server additions on CUDA and MLX (`keyterms` parsing and `diarized_json` output); older unpatched self-hosted servers ignore `keyterms` (document minimum server version). |

## 3. Protocol Specification

### 3.1 ASR Wire and Adapter Contract

```bash
curl -X POST <endpoint>/v1/audio/transcriptions \
  -F model=<model> \
  -F file=@audio.m4a \
  -F response_format=json \
  -F 'keyterms=["RadixArk","SGLang","KV Cache","VoxtNew"]'
```

- **`keyterms` (vocabulary biasing):** Ordered JSON string array prioritized most-recently-edited first. OpenAI Python SDK callers pass `extra_body={"keyterms": [...]}`. Backends with limits slice the first `N` items (`api.mosi.cn`: max 20 items, max 30 chars, HTTP 400 if exceeded; self-hosted CUDA/MLX: default cap 200 items, HTTP 400/422 on invalid JSON).
- **`prompt` (standard OpenAI semantics):** Optional free-form background hint or explicit power-user instruction override. Never populated with bare hotwords on instruction-override backends. Dictionary `notes` are LLM-cleanup-only and never sent to ASR.
- **`response_format`:**
  - `json`: clean plain-text `{"text": "..."}` with speaker/timestamp markup stripped before returning to callers.
  - `diarized_json`: OpenAI-standard diarized output `{"text": "...", "duration": ..., "segments": [{"id": "seg_001", "start": 0.0, "end": 3.2, "speaker": "S01", "text": "..."}]}`. Self-hosted servers keep `verbose_json` for backward compatibility.
- **Adaptation boundary (both self-hosted and direct cloud APIs):**
  - **Owned inference runtimes** (self-hosted `sglang-omni` CUDA, local Mac MLX binaries, iOS on-device ANE): map `keyterms`, `prompt`, and `json`/`diarized_json` internally per model (for example, MTD appends `Hotwords:`/`热词提示：`, Qwen3-ASR routes to system context, Fun-ASR formats its hotword list) and strip inline tags on `json`. Adding or swapping models requires zero client changes.
  - **Direct third-party cloud APIs (no self-hosted server):** Voxt's shared Go Core (`Voxt/internal/asr`, compiled into both Mac and iOS) performs one-time edge translation. Services speaking OpenAI + `keyterms` + `diarized_json` (`api.mosi.cn`, self-hosted CUDA/MLX) share one generic client; non-OpenAI SaaS APIs (Soniox `context.terms`, Doubao `hotwords`, OpenAI `prompt`) map once inside their vendor adapter without leaking model branches into UI or keyboard code.
- **Model-agnostic pre-send silence gate (fail-open):** Hard-drop only pure digital silence / dead-mic buffers (zero false drops on whispers or noisy speech). For long pauses or steady background noise, apply post-denoise neural VAD (such as Mac's existing Silero VAD) strictly **fail-open** when uncertain so noisy speech is never clipped.

### 3.2 Mac and iOS Configuration Sync Boundary

Keep the existing `.voxtlibrary` SQLite schema frozen at `PRAGMA user_version = 13` (all new provider fields are optional JSON properties inside `settings:app`, converging later with #5305 `voxt-settings` encrypted transfers):

- **Portable (synced losslessly both ways):** Non-loopback remote services (including `label`, `recognitionPrompt`, and multi-slot `custom-N`), recency-ordered dictionary terms (ensuring identical top-`N` truncation across devices), `speechContext`, `notes`, feature prompts, and snippets.
- **Device-Local (never synced, never overwrites the peer):** Local on-device models (Mac MLX `asr.*`, iOS Apple Speech / ANE), loopback URLs (`127.0.0.1` / `localhost`, skipped on cross-device import), and hardware acceleration flags (DFlash speculative decoding, Metal/GPU cache limits).
- **Import resolution rule:** Always merge Portable entries. If the exported active ASR is Device-Local, keep the receiving device's active speech engine unchanged instead of switching it to an unrelated saved remote service.

## 4. Assumptions and Empirical Verification

All protocol decisions were verified empirically across four live test beds (2026-12-18): **Colab NVIDIA L4 (CUDA 13.0, BF16)**, **Apple M4 (24 GB, native MLX C++ `moss_transcribe_diarize_server` Plain and DFlash)**, **Hosted MOSS (`api.mosi.cn`)**, and **Go `Voxt/ios/voxtcore` sync tests**. Benchmarks used `Voxt/testdata/speech/sample-zh-en.wav` (10.5 s), two synthetic technical clips (13 domain terms, 14 terms total), 5 s silence/noise clips, and 5 anonymous local complex clips (aggregate metrics only, no user transcripts).

| Initial Assumption | Experiment | Measured Result | Protocol Impact |
|---|---|---|---|
| **H1:** `verbose_json` can serve as the shared diarization format | Probed `response_format` on `api.mosi.cn` | `verbose_json` returned **HTTP 400**; `diarized_json` returned **HTTP 200** with OpenAI `segments[].speaker`; `json` had **0** inline tags across all 11 clips | **Disproved.** Standardized diarization on **`diarized_json`**. |
| **H2:** Passing hotwords via `prompt` works across backends | Sent bare hotwords in `prompt` on L4 CUDA, M4 MLX, and `api.mosi.cn` | Hit rate fell from **100%** to **42.9% (6/14)** on L4 and **35.7% (5/14)** on M4 MLX with dropped words; `api.mosi.cn` ignored `prompt`; current M4 MLX ignored `keyterms` (**0/1**) | **Disproved.** Confirmed `keyterms` must be separate from `prompt` and parsed server-side on CUDA/MLX. |
| **H3:** One `keyterms` primitive generalizes across model families, and `mossPlain` avoids tag stripping | Ran identical 14-term set on L4 CUDA (MTD vs. Qwen3-ASR-1.7B), M4 MLX (Plain vs. DFlash), and Hosted MOSS | **Hotwords:** MTD jumped **21.4% -> 100% (14/14)** across L4 (1.88 GB VRAM), M4 MLX, and Hosted Pro/Flash; Qwen3-ASR-1.7B jumped **35.7% -> 78.6% (11/14)** on L4 (4.70 GB VRAM). **Tag leak:** On real long speech in M4 MLX, `mossPlain` still leaked **18-51** inline tags and ran slower than native diarize prompt on 80 s speech (**3.16 s** vs. **2.72 s**) | **Verified + refined.** `keyterms` generalizes across architectures; `response_format=json` must run server-side CJK-safe tag stripping rather than relying on `mossPlain`. |
| **H4:** MTD never echoes hotwords on noise; only silence hallucinates | Tested 5 s silence, 5 s broadband noise, and 5 complex clips with 20 distractor keyterms | Hosted `api.mosi.cn` had **0/100** echoes on complex clips; however, **raw M4 MLX without VAD** echoed **2** keyterms (Plain) and **9** keyterms (DFlash) on 5 s noise, and hallucinated 494 chars on subway noise under `mossPlain`; 5 s digital silence hallucinated 134-267 chars across all MTD backends (0 chars on Qwen3-ASR) | **Refined.** Proves hosted MOSS applies server-side gating; local/self-hosted pipelines require pre-decode denoise + fail-open VAD plus a hard digital-silence gate. |
| **H5:** M4 MLX + DFlash delivers practical speedup and fits 16-24 GB Macs | Benchmarked compiled `moss_transcribe_diarize_server` Plain vs. DFlash on Apple M4 (24 GB) | **Speedup:** **1.49x-1.76x** on 64-80 s speech (80 s in **2.72 s**, 64 s in **2.19 s**, **RTF 0.034** = 29x real-time; 14 s noisy speech **1.50x**). **Memory:** Peak RSS **1.24 GB** (Plain) / **1.50 GB** (DFlash). **Greedy parity:** **15/15 (100%)** exact on synthetic clips; on real audio, `plain` **4/5** exact and `diar` **0/5** (minor 1-2 char/timestamp jitter) | **Verified.** Confirms DFlash is practical on consumer Macs and belongs in Device-Local hardware settings, not portable sync. |
| **H6:** Existing Mac/iOS `.voxtlibrary` sync handles local and remote providers | Ran 6-scenario matrix against `Voxt/ios/voxtcore` (`ReadLibrary` / `WriteLibrary`) | **1/6 PASS, 5/6 FAIL** (only HTTPS CUDA -> iOS passed; local MLX -> iOS, `127.0.0.1` -> iOS, iOS -> Mac local MLX, `custom-2`, and 25-term recency ordering all failed) | **Disproved.** Establishes the exact 6-case automated regression gate for sync PRs. |

## 5. Reviewer Focus

Please review and confirm the following **4 decisions** so implementation can proceed in parallel across CUDA, MLX, Go Core/Desktop, and iOS PRs:

1. **Server wire contract (CUDA and MLX):** Agree on adding `keyterms` (JSON string array; OpenAI SDK `extra_body`) and `response_format=diarized_json` (OpenAI `segments[].speaker`, keeping `verbose_json` for compatibility) to `/v1/audio/transcriptions`?
2. **Self-hosted `keyterms` cap and validation:** Hosted `api.mosi.cn` enforces 20 items x 30 chars (HTTP 400 on overflow). Is a **200-item** default cap with **HTTP 400/422** on malformed JSON acceptable for self-hosted CUDA and MLX?
3. **Desktop-iOS sync rollout:** Wire `datadir.ReadPortable`/`WritePortable` into macOS `Settings -> Storage` first for immediate `.voxtlibrary` merge sync (Phase 1) and converge on #5305 `voxt-settings` in `voxtcore` (Phase 2), or integrate directly with #5305 in one step?
4. **Self-hosted LAN/Tailscale transport security:** Go `asr.CheckEndpoint` and iOS ATS currently permit plain `http://` only on loopback (`127.0.0.1`) and require `https://` elsewhere (e.g., Tailscale Serve / reverse proxy). Should we keep HTTPS mandatory for non-loopback self-hosted servers?

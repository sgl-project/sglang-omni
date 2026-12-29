# Cookbook reference cases

## Qwen3-TTS

Lead with the supported CustomVoice path from installation and readiness to speech. The shared cURL request runs against that checkpoint, so the model page can link straight to it and name the resulting file. Keep the choices that change the request in the model page. Base needs reference inputs or an embedding, CustomVoice uses built-in speakers, and VoiceDesign uses a voice description. A sourced two-track model figure makes those choices easier to explain. Put tuning, platform setup, parameters, and benchmarks behind links when they make the first-use path hard to scan. Keep the published `#quick-start` and `#generate-speech` fragments working when the page headings change. [Shared speech guide](https://github.com/sgl-project/sglang-omni/pull/3674) · [Model boundary](https://github.com/sgl-project/sglang-omni/pull/3675) · [First-use order](https://github.com/sgl-project/sglang-omni/pull/3737) · [Architecture](https://github.com/sgl-project/sglang-omni/pull/3974) · [Shared first request](https://github.com/sgl-project/sglang-omni/pull/3920)

The Qwen3-TTS review found that removing a checked-in `--config` changed concurrency, the GPU memory fraction, and vocoder execution. A missing shell continuation also turned `--port` into a separate command. Compare commands during prose edits and verify the effective setup when a command changes. [Command review](https://github.com/sgl-project/sglang-omni/pull/3031#issuecomment-6385566650)

Qwen3-TTS links its tuning, reference, platform deployment, and benchmark subpages from **Advanced Guides**. The subpages use `orphan: true` and explicit toctree exemptions, so the model page is the only Qwen3-TTS item in the Cookbook sidebar. [Advanced Guides layout](https://github.com/sgl-project/sglang-omni/pull/3737)

## Fish Audio Drama 3

The first merged D8/D11 refactor of a non-Qwen page, and the model for a TTS page whose original was long. The main page keeps the introduction with a key-facts list, Prerequisites, Server Configuration with the readiness check, the first synthesis request, the checkpoint choice, the voice modes, streaming, a **Common options** table and bold-led **Known limitations**. Tuning, reference limits, platform deployment, and benchmarks moved to four subpages under `docs/cookbook/fishaudio_drama3/`, linked from **Advanced Guides**. Every heading that left the main page kept a `<span id>` on the main page, so published fragment links still land. [Drama 3 refactor](https://github.com/sgl-project/sglang-omni/pull/4309)

Three open PRs edited the same page while the refactor was in review. Each paragraph they touched stayed byte-identical and the merge was checked against their heads, so all of them still applied after the refactor landed. Run that check before the final push, because a reorder earlier in the page does not show up in a local diff of your own change.

The refactor split one fenced block, `hf download` followed by `sgl-omni serve`, into a download block under Prerequisites and a launch block under Server Configuration. The reviewer accepted the split because every line survived, once and in its original order. The checker reports such a split as a warning rather than a changed command; state it in the PR description. A split that also adds, drops or reorders a line is a changed command.

## Qwen3-ASR

Lead with the default server and a choice between file upload, streamed output, and live audio input. Share the multipart request, common response formats, and SSE client with ASR Model Usage. Keep the model's vocabulary bias, language hints, long-audio limits, realtime session details, and DFlash behavior with the model. Consolidate related Ascend NPU setup in one platform section and link to the platform installation guide. When adapting this pattern to another ASR model, verify translation, timestamps, and realtime support per backend before sending readers to a shared example. [Shared ASR guide](https://github.com/sgl-project/sglang-omni/pull/3700) · [Cookbook order](https://github.com/sgl-project/sglang-omni/pull/3980)

## ASR workflow

**The first request.** Start the default server, wait for `/health`, and send one `curl` upload of a repository test clip to `/v1/audio/transcriptions`. Keep the page's existing `curl` and its `response_format`: most ASR pages use `json`, and switching a kept command to another format is a changed command that the checker fails. Use `verbose_json` in a new example only when that model's segments, timestamps or language are worth showing. When the page shows `verbose_json`, derive the response from the adapter and the response types rather than from a run. For a model without its own transcription adapter, the default adapter returns `task`, `duration`, `text`, `segments` and `usage` with `seconds` rounded up: one whole-file segment for an upload short enough to stay one request, one segment per chunk when the shared splitter cuts it, and an empty `segments` list for an empty transcript. The server drops null fields from the response, so `language` is absent when neither the request nor the model sets it, and `usage` is absent when the server cannot measure the upload's duration. Never show a field the response would not hold. The shared Python client needs only the `model` value changed. The shared `curl` SSE example also sends `-F language=en`, so check the model's `language` rules before pointing readers to it: a model may need its own locale tags, or ignore or reject the field.

**What belongs in ASR Model Usage.** The multipart request and its common fields `file`, `model` and `stream`; the `json`, `text` and `verbose_json` shapes; the SSE delta stream and the Python client; long-audio chunking for the pipelines that share the splitter; and the benchmark command. The `/v1/audio/translations` route, its support matrix and its response formats live in [Audio Translations](../../../../docs/basic_usage/audio_translations.md), which ASR Model Usage links to. The cookbook links each of these by section anchor and does not repeat them.

**What stays with the model.** Everything whose meaning, default or limit differs per checkpoint, which the Qwen3-ASR guide PR documented as the reason for the split:

- What `language` accepts and whether it selects, detects or is ignored.
- What `prompt` means, from vocabulary biasing to a rejected field.
- How `max_new_tokens` is bounded, and whether `temperature` does anything.
- Which timestamps `verbose_json` carries: model-derived segments, one segment per chunk when the shared splitter cuts long audio (Qwen3-ASR, for example), or one whole-file segment.
- Which optional features the model supports. `/v1/audio/translations`, `keyterms` (the adapter's `supports_keyterms`), a `beam_width` above 1, and `srt` or `vtt` output on a model without segment timestamps return HTTP 400; `return_word_timestamps` returns HTTP 400 unless `beam_width` is above 1 and the format is `json` or `verbose_json`. `return_no_speech_prob` and `return_language_probability` never fail: each adds its value under `sglext` only when the model reports it, and `return_language_probability` also adds `sglext.language` when a language is known.
- Which realtime features exist, among `intent=transcription`, VAD, manual commit, `instructions` and conversation generation.
- The stage options and their defaults, read from the config dataclass.
- Which devices capture encoder graphs.

**Three input paths that readers confuse.** A complete upload returns one response. `stream=true` on the same endpoint streams the response to a complete upload over SSE and accepts only `json` and `text`; it never selects live audio. Live PCM goes to `/v1/realtime`, either `?intent=transcription` with VAD and commit on the pipelines that implement it, or `?model=` on the native path with the model's own rules. Say which of the three the model supports and link the matching section of ASR Model Usage or the Full-Duplex Guide for the protocol.

## Whisper ASR

The first page of the ASR batch, still open at the time of writing, and the reference for a long page kept on one URL. Startup, readiness and the first transcription and translation requests moved before the tuning sections, and the shared client and streaming text became links to ASR Model Usage. Whisper-specific material stayed: the encoder and decode graph settings, speculative decoding, beam search with its N-best example, the long-audio defaults, the MPS replica profiles and the benchmark tables. The PR description listed the request contracts as a scenario table and named the open PR that edited the same Known Limitations paragraph, with the rule that whichever lands second aligns both sections. [Whisper refactor](https://github.com/sgl-project/sglang-omni/pull/4308)

## Nemotron 3.5 ASR

A 318-line single page in the Whisper shape: introduction linking ASR Model Usage, Prerequisites with the XPU recipe link, Server Configuration with the launch command and `/health`, Transcribe Audio with the unchanged `curl` and a `verbose_json` example derived from the default transcription adapter, a Request Parameters table of five model-specific rows with `file`, `model` and `stream` linked to the shared guide, Native Streaming with the unchanged WebSocket client and the session rules, Tuning with the twelve `--asr.factory.*` options and their defaults read from the stage config, and Known Limitations. All four original code blocks stayed byte-identical. The closing paragraph of Server Configuration stayed byte-identical because an open NPU PR inserted its Ascend subsection after it; that PR merged first and the refactor still applied cleanly. The review request linked the side-by-side rendered diff of the page, built by the docs preview workflow on a fork before it landed upstream. The reviewer read the highlighted blocks instead of the whole page. [Nemotron 3.5 ASR refactor](https://github.com/sgl-project/sglang-omni/pull/4808) · [Review request with the rendered diff](https://github.com/sgl-project/sglang-omni/pull/4808#issuecomment-7579748261)

The review approved the page and raised two nits that are now rules in this skill: `language` in `verbose_json` is the detected locale, or the requested language when the model tagged none and the request was not `auto`, so read the fallback from the locale resolver before describing a field; and the readiness check uses `curl -fS`, which fails until the server answers 200. [Review](https://github.com/sgl-project/sglang-omni/pull/4808#pullrequestreview-6110644488)

## Qwen3-Omni

Treat a buffered multimodal request, SSE output, and a persistent realtime session as three reader paths. Put shared request formats and modality examples in Omni Model Usage. Keep the supported modality matrix, Thinker-only and speech deployment choices, placement, and model-specific constraints in the Cookbook. Qualify readiness, warmup, and realtime event schemas by pipeline. The shared guide can point readers to the protocol for their deployment. When moving shared memory or readiness guidance, verify that the model's selector and compatibility matrix still describe the same combinations. [Shared Omni guide](https://github.com/sgl-project/sglang-omni/pull/3669) · [Protocol outline](https://github.com/sgl-project/sglang-omni/pull/3669#issuecomment-6725917645) · [Memory and readiness follow-up](https://github.com/sgl-project/sglang-omni/pull/4214)

For the speech tuning split, keep the model page as the sidebar entry and the three direct links from the speech chunking, Code2Wav execution, and speech stage placement summaries to their sections in the tuning guide. Preserve the original section fragments on the model page. [Sidebar review](https://github.com/sgl-project/sglang-omni/pull/4214#issuecomment-7078224734)

## Omni workflow

The Omni batch of the tracker covers MiniCPM-o, Ming-Omni, Ming-3.0-audio-flash, LLaDA2.0-Uni and Cosmos3 Nano. Qwen3-Omni is the reference page. This section is drawn from Omni Model Usage, the Qwen3-Omni refactors and the current pages, not from a merged refactor of another Omni page; update it after the first one lands.

**Map the routes first.** An omni page often serves more than one route. MiniCPM-o serves chat, `/v1/audio/speech` and `/v1/realtime`. Ming-3.0-audio-flash adds `/v1/audio/transcriptions`, and LLaDA2.0-Uni and Cosmos3 Nano add image, video or action generation. List every route the page documents with the guide that owns its protocol:

- `/v1/chat/completions`: [Omni Model Usage](../../../../docs/basic_usage/omni.md).
- `/v1/audio/speech`: [TTS Model Usage](../../../../docs/basic_usage/tts.md).
- `/v1/audio/transcriptions`: [ASR Model Usage](../../../../docs/basic_usage/asr.md).
- The native image, video and action routes: [Native Media Routes](../../../../docs/basic_usage/native_media_routes.md).
- `/v1/realtime`: the Realtime Interaction section of Omni Model Usage, or the [Full-Duplex Guide](../../../../docs/developer_reference/full_duplex_guide.md) for a native full-duplex model.

A route with no owning guide keeps its examples on the model page. Put the map in the introduction as a table of mode, endpoint and use, as MiniCPM-o does.

**The first request.** Start the default server and wait for `curl -fS http://localhost:8000/health` to return HTTP 200. Send one `/v1/chat/completions` request with `"modalities": ["text"]` and a repository test asset, such as `tests/data/cars.jpg` in `images`. When the default launch starts the speech stages, add one request with `"modalities": ["text", "audio"]` and `"audio": {"format": "wav"}`. Decode `choices[0].message.audio.data` to `reply.wav`, so the speech result is observable. Say which launch command serves speech. On a text-only server, a speech request returns HTTP 200 with no audio and no error. Name the substitutions the shared examples need: they use `qwen3-omni` as the model and port 8008, while most model pages launch on port 8000.

**What belongs in Omni Model Usage.** The chat request shape with `messages`, `modalities` and the top-level `images`, `audios` and `videos` lists. The text, image, audio and video input examples, and speech output as base64 `message.audio.data`. The SSE format and client, including error events and the closing `data: [DONE]`. The realtime concepts: turn-based, streaming cascade, native full duplex, and barge-in. The global and per-stage memory flags, the `/health` and warmup rules, the common request parameters, and the shared error codes. The cookbook links each of these by section anchor and does not repeat them.

**What stays with the model.** Everything that depends on the checkpoint or its pipeline:

- the supported inputs and outputs, and which launch serves them. Ming-Omni has text, speech and streaming-speech variants, each with its own entry point;
- the stage names, placement, tensor parallelism and memory defaults, read from the pipeline config. `stage_sampling`, per-stage flags and `max_running_requests` use those names;
- the voices, whether `audio.ref_audio` and `audio.transcript` are supported, and the output sample rate, such as 44.1 kHz for Ming-Omni;
- whether SSE streams audio in chunks or sends it once after generation, which depends on the pipeline having streaming stages;
- the video defaults and `use_audio_in_video` behavior, and the warmup request shape;
- which realtime protocol and events the deployment implements;
- the speculative decoding rules, including the fields a draft rejects with HTTP 400, and the platform sections.

**Three output paths that readers confuse.** A buffered chat request returns the text and the whole audio in one response. `stream: true` on the same endpoint returns SSE deltas for that one request. Each audio chunk is a complete container, and the client cannot send more input. `/v1/realtime` keeps a WebSocket session open for continuous input and output. Its events depend on the deployment: the Qwen3-Omni speech pipeline is turn-based with server-side turn detection, the Qwen3-Omni session profile keeps KV state, and MiniCPM-o is native full duplex. Say which of the three the model supports and link the matching section.

**Checks particular to omni pages.** Qwen3-Omni and Ming-Omni generate launch commands with a `{raw} html` selector. The checker compares that block like any fenced block, so keep it byte-identical unless the change is the point of the PR. Verify that the commands the selector generates still match the compatibility matrix and the pipeline variants the page describes. Ming-Omni repeats the shared input examples for text, image and text, audio and image, video, and streaming speech. Keep one first request on the page and link the rest with their substitutions. Keep the Ming-specific voice, tokenizer fallback and `talker/` asset notes on the page.

## Zonos3

Use a compact page when it already explains the model well. Zonos3 keeps a launch command and text-only request on the page. It links to shared cloning, streaming, and SDK examples while stating the fields to adapt. It keeps the optional reference audio, transcript handling, 44.1 kHz PCM output, and model-specific limitations together with the recipe. This is a practical pattern for a model with one main serving path. [Cookbook at release](https://github.com/sgl-project/sglang-omni/blob/65f23ccc1/docs/cookbook/zonos3.md) · [Zonos3 release PR](https://github.com/sgl-project/sglang-omni/pull/3738)

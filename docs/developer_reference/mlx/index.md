# MLX Path

```{toctree}
:hidden:

long_audio
```

Rules for Apple Silicon work. They write down what the native runtime PRs under
[#2537](https://github.com/sgl-project/sglang-omni/issues/2537) already do.

## Layout

| Path | Contents |
| --- | --- |
| `sglang_omni_mlx/native/` | C++ runtime on MLX: one server binary per model, a parity CLI per model in `tools/`. Each model's code is in `src/<model>/`; code shared across models (`audio`, `campplus`, `form`, `layers`, `npz`, `reference_audio`, `tokenizer`, built as the `common` library, plus `swift_port` and `http`) is in `src/common/`. Transcription models that decode long audio in batches of chunks use its `chunk_decoder`. The shared server code is there too: `asr_service`, `worker`, `previewed_realtime` (the preview and final scheduling of MOSS and Cohere Transcribe 2 realtime sessions), and `speech_service`, the `/v1/audio/speech` API the TTS servers share. Only Qwen3-ASR's `realtime` is in `src/qwen3_asr/`. `ming3_audio_server` serves `/v1/chat/completions` from its own service in `src/ming3_audio/`. |
| `sglang_omni_mlx/native/ci/` | Model pins, the 392-clip corpus, golden outputs, server API tests and the [long-recording benchmark](long_audio.md). |
| `sglang_omni_mlx/<model>/` | Python MLX servers, e.g. the Qwen3-ASR reference server. |
| `Voxt/` | Voxt, the macOS app that runs the native servers. See [`Voxt/README.md`](https://github.com/sgl-project/sglang-omni/blob/main/Voxt/README.md). |

## Rule 1: MLX is a separate path

MLX code is not abstracted together with the CUDA path in `sglang_omni`.

- New MLX models, kernels and servers go under `sglang_omni_mlx/`.
- Do not add MLX branches, workers or platform hooks to `sglang_omni/`.
- No shared backend interface, base class or registry across the two paths.
  Share code freely inside the MLX path, not across paths.
- The paths meet only at the OpenAI-style HTTP API (`/v1/audio/transcriptions`,
  `/v1/audio/speech`, `/v1/chat/completions`, `/v1/realtime`, `/health`).

Why:

- **Runtimes differ.** `sglang_omni` is a multi-process CUDA pipeline on
  PyTorch; the MLX path is one process per model on unified memory, shipped as
  C++ binaries. An interface over both hides what makes each fast.
- **Dependencies differ.** SGLang's wheel pulls CUDA. Keeping MLX out lets Voxt
  run without CUDA, PyTorch or Python.
- **CI differs.** Mac CI only runs on `sglang_omni_mlx/**` and the app's Swift packages, and
  GPU CI never runs on a Mac. A shared layer would break one side without CI
  noticing.

The legacy MLX code in `sglang_omni` (`mlx_model_worker.py`,
`MlxTpModelWorker`, the per-model `mlx/` packages) is removed in
[#2725](https://github.com/sgl-project/sglang-omni/pull/2725); do not add it
back. If a change really needs a cross-path abstraction, open an issue and
agree on it with a maintainer first.

## Speculative decoding

`qwen3_asr_server` and `qwen3_asr_transcribe` take `--draft-model-path DIR` (and `--draft-bits 4|6|8` to quantize the draft at load). The Qwen3-ASR target then verifies a DFlash draft's block of proposals each step and keeps its own greedy transcript; the parity tool reports `verify_rounds` per clip. The draft is a Speculators-layout DFlash checkpoint (`aux_hidden_state_layer_ids`, `block_size`, `mask_token_id`, `transformer_layer_config`; weights `fc`, `hidden_norm`, `layers.*`, `norm`, `lm_head`, `d2t`) checked against the target at load: hidden size, the layers it reads (in order), the `fc`, `lm_head` and `d2t` shapes, `d2t` landing inside the target's vocabulary, and a causal block; one that does not fit is refused at load. The target applies `repetition_penalty` to every token it verifies, prompt guesses included: tokens already in the output count, prompt tokens and rejected proposals do not. A request that sets it is not batched with others.

| Target | Draft | Golden |
| --- | --- | --- |
| `mlx-community/Qwen3-ASR-0.6B-4bit` | `wilsonzheng0327/Qwen3-ASR-0.6B-dflash` | `ci/golden/qwen3-asr-0.6b-4bit-dflash.json` |
| `mlx-community/Qwen3-ASR-1.7B-{6bit,8bit}` | `wilsonzheng0327/Qwen3-ASR-1.7B-dflash` | `ci/golden/qwen3-asr-1.7b-8bit-dflash.json` |
| `OpenMOSS-Team/MOSS-Transcribe-Diarize` | `wilsonzheng0327/MOSS-Transcribe-Diarize-dflash` | `ci/model_golden/moss-transcribe-diarize-dflash.json` |
| `Edge0/ARK-ASR-3B` | `wilsonzheng0327/ARK-ASR-3B-dflash` | `ci/model_golden/arkasr-3b-dflash.json` |
| `FunAudioLLM/Fun-ASR-Nano-2512-hf` | `wilsonzheng0327/Fun-ASR-Nano-dflash` | `ci/model_golden/fun-asr-nano-2512-dflash.json` |
| `mlx-community/Fun-CosyVoice3-0.5B-2512-fp16` | `wilsonzheng0327/Fun-CosyVoice3-0.5B-2512-dspark` | `ci/model_golden/fun-cosyvoice3-0.5b-2512-dspark.json` |

The Qwen3-ASR drafts are pinned in `ci/models.json`; the MOSS-TD, ARK-ASR, Fun-ASR-Nano and Fun-CosyVoice3 drafts are pinned in `ci/model_pins.json`. A draft for another target is one pin and one golden whose request names it under `draft_model_path`. Verifying a block moves the target's low-precision logits slightly, so a few percent of clips differ from plain decoding in punctuation or a near-tie word; the goldens hold each chip's draft outputs like any other.

`moss_transcribe_diarize_server` and `moss_transcribe` take the same draft flags; the CLI's `verify_rounds` sums over audio chunks.

`arkasr_server` and `arkasr_transcribe` take the same draft flags as MOSS-TD. Each 30 s window decodes with the draft under the request's one token budget, so stop rules, budget and window joining are plain decoding's; the draft counts and the CLI's `verify_rounds` sum over windows. ARK-ASR decodes greedily only, so every request uses the draft.

`funasr_server` and `funasr_transcribe` take the same draft flags. Each 30 s window decodes with the draft under the request's one token budget, and the draft counts and the CLI's `verify_rounds` sum over windows. `repetition_penalty` applies to every verified token and starts afresh in each window.

`cosyvoice3_server` and `cosyvoice3_synthesize` take the same draft flags for a DSpark draft: the same draft network with a first-order (`vanilla`) Markov head over the speech tokens. Its checkpoint indexes a unified text-and-speech vocabulary, which is remapped onto the LLM's 6,761 speech and control ids at load, after its type, Markov head, mask id and table shapes are checked. The LLM samples, so each round it verifies the draft's block on the GPU by rejection sampling against its own sampler's distribution (stop suppression, repetition penalty, top-k, top-p and the repetition-aware redraw), and the speech tokens are distributed as plain sampling's; a greedy request keeps the LLM's argmax. It drafts fixed unless given `--draft-policy adaptive`, and the CLI reports `verify_rounds`, `proposed_draft_token_count` and `accepted_draft_token_count`.

Qwen3-ASR uses adaptive backoff by default: after warmup and two four-round windows, a five-token plain probe measures cost per committed token. If both windows are over 5% slower, the request continues with plain decoding and the existing target KV cache. Otherwise speculation resumes. A winning plain measurement expires after 64 post-warmup draft rounds; an observed slowdown can trigger an earlier recheck.

The probe and fallback batch single-row affine projections to avoid MLX 0.32.3's scalar/batched rounding discontinuity on M5. Only matrix rows are padded: each step still advances the target KV cache by one real token. Standalone plain decoding is unchanged.

`--draft-policy fixed` preserves always-draft behavior; the exact golden checker uses it because adaptive switching can change low-precision near-ties. MOSS-TD, ARK-ASR and Fun-ASR-Nano draft fixed unless given `--draft-policy adaptive`: on Apple M5, adaptive gave ARK-ASR and Fun-ASR-Nano the same corpus outputs as fixed and was slower overall and on every long recording.

`whisper_server` and `whisper_transcribe` take `--draft-model-path DIR` and `--draft-steps N` (proposals per round, 7 by default). The draft is a distil Whisper decoder: each round it proposes N tokens and the target verifies them in one pass, so a greedy request keeps the target's transcript; a request with a positive `temperature` samples without the draft. The draft decodes the target's encoder states, so only its decoder is loaded, in the target's dtype, after its width, vocabulary and text positions are checked against the target. For `mlx-community/whisper-large-v3-mlx`, convert `wilsonzheng0327/Whisper-large-v3-distil-draft` (pinned in `ci/model_pins.json`) with `python ci/convert_whisper_draft.py HF_DIRECTORY NATIVE_DIRECTORY`. The CLI reports `verify_rounds`, `proposed_draft_token_count` and `accepted_draft_token_count` per file.

A drafted request that sets `include_generation_metadata` also gets `verify_round_count`, `proposed_draft_token_count` and `accepted_draft_token_count` in its done event's `generation_metadata`, for every server above but `cosyvoice3_server`; the target's own token each round counts in neither token count.
Under adaptive drafting, the draft counts cover speculative rounds only; plain probes and fallback tokens do not contribute.

## Qwen3-ASR language evaluation

The frozen corpus contains 147 English clips, 173 Chinese clips, 64 Chinese-English mixed clips and 8 silence/noise controls. Evaluate fixed English and automatic language identification separately with the same checkpoint, audio layout and decoding limits. English WER, Chinese CER and mixed MER use the same normalization and edit distance in both runs.

The existing golden keeps its fixed-English request and regression outputs. Passing `--automatic-language` reuses its model and decoding settings, omits the language hint and scores against the same corpus reference texts. This accuracy evaluation reports its own error rates; the historical fixed-English outputs are only used by the default regression check.

From the repository root, set `NATIVE_RUNTIME_BIN` to the installed runtime's `bin` directory and `NATIVE_DATA_ROOT` to the directory prepared by `ci/provision.py`, then run:

```bash
omni_native=sglang_omni_mlx/native
omni_outputs=$(mktemp -d)
python "$omni_native/ci/check_golden.py" \
  --runtime-bin "$NATIVE_RUNTIME_BIN" --data-root "$NATIVE_DATA_ROOT" \
  --golden "$omni_native/ci/golden/qwen3-asr-0.6b-4bit.json" \
  --outputs "$omni_outputs/fixed-english"
python "$omni_native/ci/check_golden.py" \
  --runtime-bin "$NATIVE_RUNTIME_BIN" --data-root "$NATIVE_DATA_ROOT" \
  --golden "$omni_native/ci/golden/qwen3-asr-0.6b-4bit.json" \
  --automatic-language \
  --outputs "$omni_outputs/automatic"
```

Each command runs all 392 clips. With `--outputs`, the default check exports `qwen3-asr-0.6b-4bit.json` and automatic evaluation exports `qwen3-asr-0.6b-4bit-auto.json`; these generated files stay outside the committed goldens. Exports include the effective request, and importing outputs recorded with another request is rejected. Automatic evaluation rejects `--write` and `--import`, preserving the source golden. Other Qwen3-ASR checkpoints use the same flag with their existing golden.

Measured on Apple M5 with 24 GB unified memory, macOS 26.4.1 and MLX 0.32.3, using the 0.6B 4-bit checkpoint pinned in `ci/models.json` at revision `313d850181767edf09f00a9c289becca70e58cd0`:

| Metric | Fixed English | Automatic |
| --- | --- | --- |
| English WER (147 clips) | 2.985% (171/5729) | 3.020% (173/5729) |
| Chinese CER (173 clips) | 7.078% (571/8067) | 6.161% (497/8067) |
| Mixed MER (64 clips) | 15.767% (184/1167) | 11.225% (131/1167) |

Both runs include the 8 silence/noise controls and finish all 392 clips with `stop`. Automatic identification changes 92 transcripts; `0308_mixed` keeps the Chinese-English speech instead of producing an English translation. Its normalized edit errors fall from 17 to 0. The fixed-English run matches 344/392 of the existing Apple M5 golden outputs; the unmodified evaluation script at `55d672a13d75fd57479649d94784a303ab1bda0e` produces identical outputs on all 392 clips. The fixed-English golden is unchanged.

## Rule 2: Contribution requirements

**Placement and reuse**

- A native model adds `src/<model>/` with `<model>_model`, `<model>_transcriber`
  and a server on the shared `asr_service` (a speech model's on
  `speech_service`), a CLI in `tools/`, and CMake
  targets: a library for the model's own sources that links what it reuses
  (`common`, `swift_port`, `silero_vad`, `sortformer`, `fish_dac`). Shared code goes in
  `src/common/`, not in another model's directory or library. Include project
  headers by their path under `src/`, e.g. `#include "common/layers.h"`.
- Shared audio, checkpoint/layer, tokenizer and multipart APIs use the `omni_common` namespace and the `common` library. HTTP helpers use `omni_server` and the `common_http` library; neither library depends on a model. Whisper-style log-mel extraction is `omni_common::LogMel` in `common/audio.h`; the Kaldi fbank pieces (Kaldi's mel filters, the symmetric Hamming window, the fbank on MLX and its low frame rate stacking) that CAM++, SenseVoice and Fun-ASR-Nano share are in `common/kaldi_fbank.h`, and the SAN-M encoder SenseVoice and Fun-ASR-Nano share (under SenseVoice's weight names) is `common/sanm_encoder.h`; Qwen3-ASR audio layouts and encoder token counts belong to `qwen3_asr/qwen3_audio.h`. Shared decoder and ASR serving types still live under `qwen3_asr/`; their extraction is separate from the common primitive APIs.
- Reuse `layers`, `swift_port`, the Sortformer front end, the Silero VAD
  port and the Fish DAC. If your code duplicates something on `main`, move it into the shared
  file in the same PR.

**Parity**

- Name the reference (mlx-audio-swift at a pinned commit,
  or a Python MLX reference) and use the same weights and MLX version.
- Keep the reference's behavior. Behavior changes go in a separate PR.
- Report English WER, Chinese CER and mixed MER on the 392-clip corpus,
  reference vs native, plus the count of identical clips. Explain where
  differing clips diverge. Report silence and noise separately: for each, count
  clips whose rendered transcript contains a letter or number. On an unrecorded
  chip neither count may exceed the reference chip's count. Recorded chips
  still require exact matches.

**Golden and pins**

- Pin every checkpoint file by revision and SHA-256 in `ci/model_pins.json`.
- Add a golden under `ci/model_golden/`: record a chip's outputs with
  `check_model_golden.py --outputs` and add them with `--import`. Mac CI does
  not run it, so give its result on your Mac in the PR. A speech model's
  golden holds seeded requests' codes (`ci/speech_golden.py`).
- Add a second golden for paths the corpus misses (long-audio chunking, VAD).

**Tests**

- Real-model server tests in `ci/test_model_servers.py`, or in the model's
  own `ci/test_<model>_api.py` once that file would pass ~400 lines, run by
  hand: JSON, SSE and realtime success paths; every invalid input returns 400;
  session-state errors and cancel on disconnect.
- Assert structure, not one chip's exact text; exact text lives in the golden.
- Mac CI runs `tests/` with no checkpoint. List a new server and its model
  kinds in `tests/test_runtime_binaries.py`, with a row for each flag its
  startup rejects. A change to the shared protocol (`common/service.cpp`,
  `common/asr_service.cpp`, `common/speech_service.cpp`, `qwen3_asr/realtime.cpp`) gets a
  case against `tests/stub_server.cpp`.

**Robustness**

- Check the checkpoint config at load, so bad checkpoints fail at load, not
  mid-request.
- Validate requests before they reach the worker.
- Streaming sessions use bounded memory: trim consumed audio, cap session
  length, clear the MLX cache.

**Performance**

- Mac CI checks neither outputs nor speed. Report total time, realtime
  factor, peak memory and load time against the reference, with the device
  stated.

**CI and style**

- Target `main` (stacked PRs get no Mac CI), non-draft, with the `run-mac-ci` label. Both Mac CI jobs must pass on a real run.
- Run pre-commit and follow
  [coding-style.md](https://github.com/sgl-project/sglang-omni/blob/main/.claude/skills/code-review/coding-style.md).
- Follow the PR format of
  [#2676](https://github.com/sgl-project/sglang-omni/pull/2676) or

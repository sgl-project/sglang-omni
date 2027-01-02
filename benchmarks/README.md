# SGLang Omni Benchmarks

Benchmark suite for SGLang Omni, covering performance (latency, throughput, RTF)
and accuracy (WER, MMSU, MMMU, Video-MME, Video-AMME) across supported modality
combinations.

## Directory Structure

```
benchmarks/
├── tasks/          # Per-task logic (tts, audio_understanding, visual_understand, video_understanding)
├── metrics/        # Metric computation (performance, accuracy)
├── dataset/        # Dataset loaders + download helpers
├── __main__.py     # python -m benchmarks: list, prepare, run, score, ab
├── benchmarker/    # The command: options, registry, run, speech (score), ab, results, runner
├── eval/           # Standalone scripts not on the command yet (realtime, duplex, SocialOmni, serving contract)
├── tts_serving/    # TTS serving harness and Docker contract
├── cache/          # (gitignored) dataset caches
└── results/        # (gitignored) evaluation outputs
```

## The Benchmark Command

One command runs every registered benchmark. A benchmark is named `<family>/<dataset>`:

```bash
python -m benchmarks list [-v]                      # registered benchmarks; -v adds each one's defaults
python -m benchmarks prepare <dataset>...           # download datasets
python -m benchmarks run <benchmark> [options]      # one server, a ladder of loads
python -m benchmarks score <output-dir> [options]   # rate the audio a speech benchmark saved
python -m benchmarks ab <benchmark> [options]       # two server configs, in a recorded order
```

| Family | Benchmarks | What `run` measures |
|---|---|---|
| `asr` | `seedtts-en`, `seedtts-zh`, `pipecat-stt`, `librispeech-clean`, `librispeech-other`, `fleurs`, `longlibriheavy-30`, `longlibriheavy-60`, `meanwhile` | Speed and WER or CER per concurrency and repeat |
| `asr` | `movies800times`, `aishell4-long`, `googletime` | Speed, CER, cpCER and speaker-timestamp DER (MOSS-Transcribe-Diarize) |
| `omni` | `mmsu`, `mmsu-ci-2000`, `mmau`, `mmar`, `mmmu`, `mmmu-ci-50`, `videomme`, `videomme-ci-50`, `videoamme-ci-50` | Speed and multiple-choice accuracy, text output |
| `tts` | `seedtts-en`, `seedtts-zh` | Speed of speech generation over `/v1/audio/speech`; `score` adds WER, speaker similarity and UTMOS |
| `omni` | `seedtts-en`, `seedtts-zh` | The same, through an omni model's talker over `/v1/chat/completions`. These two take the `talker options`, not the `omni options` |

Every option is unset by default and falls through to the benchmark's own default, so `run <benchmark>` alone is a complete command. The exception is `asr/fleurs`, which has one folder per language and needs both named, for example `--subset ja_jp --language ja`. `python -m benchmarks run --help` lists the options by group:

| Group | Options |
|---|---|
| Server | `--base-url` (default `http://127.0.0.1:8000`), `--model` (default: the first model the server lists), `--serve-config <yaml>` to start and stop a server for the run |
| Data | `--max-samples`, `--sample-offset`, `--dataset-source`, `--revision`, `--subset`, `--split`, `--language` |
| Inputs and caches | `--inputs unique`, `--cache shared\|warm\|cold`, `--warmup N` |
| Load | `--concurrency 1,2,4`, `--repeats`, `--request-rate`, `--arrival-seed`, `--duration` |
| Sampling and request | `--temperature`, `--top-p`, `--top-k`, `--repetition-penalty`, `--seed`, `--max-tokens`, `--stream`, `--timeout` |
| Family | `asr options`, `omni options`, `tts options` and `talker options` in `--help` |
| Output and observability | `--output-dir`, `--progress`, `--monitor`, `--profile-events`, `--fingerprint`, `--server-info name=value` |

An option a benchmark cannot honor is refused before anything loads, with the reason.

`run` writes these files to `--output-dir` (default `results/<benchmark>/<timestamp>`):

- `results.json`: provenance, the options that applied, and per load and repeat the counts (`requests`, `failed`, `rejected`, `scored`, `skipped`), `speed` and `accuracy` under fixed keys, plus `details` with the family's own metric blocks.
- `requests.jsonl`: one line per request, with its `status` and, except for the speech benchmarks, its `http_status`.
- `raw_outputs.jsonl` (not for the speech benchmarks): every reply of each measured repeat, saved before scoring so a scoring failure loses none.
- `server_N.log`: the log of each server `--serve-config` starts.

A speech benchmark also keeps one directory per pass (`c16`, `c16_r2`, `ns48_s16`, `overshoot`) with that pass's files and saved audio, which `score` reads. A soak (`overshoot`) saves no audio, so `score` refuses it.

`run` exits 1 when a measured request failed or was rejected at capacity (a soak excepted), and 130 on Ctrl-C. `requests.jsonl` grows as each repeat finishes; `results.json` is written once, at the end. An error or Ctrl-C still writes it when at least one repeat finished, marked `partial` if repeats remain. A run killed by SIGTERM or SIGKILL writes no `results.json`, and its finished repeats are only in the files written along the way.

### From the Old Scripts

| Old script | Now |
|---|---|
| `eval/benchmark_asr_seedtts.py`, `benchmark_asr_stt_benchmark.py`, `benchmark_asr_longform.py` | `run asr/seedtts-en` and the other single-speaker `asr/` ids |
| `eval/benchmark_asr_transcribe_diarize.py` | `run asr/movies800times`, `asr/aishell4-long`, `asr/googletime` |
| `eval/benchmark_omni_mmsu.py`, `_mmau.py`, `_mmar.py`, `_mmmu.py`, `_videomme.py`, `_videoamme.py` | `run omni/mmsu`, `omni/mmau`, `omni/mmar`, `omni/mmmu`, `omni/videomme`, `omni/videoamme-ci-50` |
| `eval/benchmark_tts_seedtts.py` | `run tts/seedtts-en` or `tts/seedtts-zh`, then `score` |
| `eval/benchmark_omni_seedtts.py` | `run omni/seedtts-en` or `omni/seedtts-zh`, then `score` |
| `eval/speculative_sweep.py --workload <name>` | `ab <benchmark>` |

| Old option | Now |
|---|---|
| `--host`, `--port` | `--base-url http://host:port` |
| `--max-concurrency`, `--concurrencies` | `--concurrency 1,2,4` |
| `--repo-id`, `--meta`, `--testset`, `--audio-root` | `--dataset-source` |
| `--model-path` (ASR) | `--model` |
| `--dataset-revision` | `--revision` |
| `--config-name` | `--subset` |
| `--lang` | part of the benchmark id, or `--language` where the dataset needs one |
| `--categories`, `--task-names`, `--tasks` | `--subset category=a,category=b,task=c`, repeating the name for each value |
| MMAR's `--modalities` filter | `--subset modality=a` (MMAR takes `category` and `modality`) |
| `--modalities text+audio`, `--save-audio` (MMSU), `--enable-audio` (MMMU, Video-MME, Video-AMME), `--asr-device` with either | not on the command yet: `run_mmsu_eval`, `run_mmmu_eval`, `run_video_eval` and `run_videoamme_eval` under `tasks/` still run speech output, as the four talker CI tests do |
| `--max-new-tokens` | `--max-tokens` |
| `--timeout-s`, `--request-timeout-s` | `--timeout` |
| `--server-timeout-s` | `--server-timeout` |
| `--unique-audio` | `--inputs unique` |
| the ASR full-pass `--warmup` | `--cache warm` |
| `--warmup-meta` | `--warmup-source` |
| `--disable-tqdm` | off by default; `--progress` turns the bar on |
| `--measure-gpu-memory` | `--monitor` |
| `--disable-resource-monitor` | `--no-monitor` |
| `--gpu-index`, `--gpu-process-pid`, `--monitor-interval-s` | `--monitor-gpu-index`, `--monitor-pid`, `--monitor-interval` |
| `--sample-util`, `--util-gpu-ids`, `--util-interval` | `--monitor-utilization`, `--monitor-utilization-gpus`, `--monitor-utilization-interval` |
| `--profile-event-dir` | `--profile-dir` |
| `--dtype`, `--quantization`, `--attention-backend`, `--mm-attention-backend`, `--cuda-graph`, `--torch-compile`, `--max-running-requests`, `--mem-fraction-static`, which the ASR SeedTTS script only recorded | `--server-info name=value`, once per setting |
| `--output` (ASR, a JSON file) | `--output-dir`, which holds `results.json` |
| `--save-raw-dir` | `raw_outputs.jsonl` in `--output-dir`, one file for the run |
| `--generate-only`, `--use-existing-server` | not needed: `run` only generates, against a running server |
| `--transcribe-only` | `score <output-dir>` (`--metrics wer` is the default) |
| `--similarity-only` | `score <output-dir> --metrics similarity` |
| `--utmos-only` | `score <output-dir> --metrics utmos` |
| `--with-similarity` (omni talker) | `score <output-dir> --metrics wer,similarity` |
| `--asr-model-path` | `score <output-dir> --asr-model` |
| `--mixture-duration-s`, `--overshoot-duration-s`, `--sustained-overshoot` | `--duration`, with `--mixture` or with `--max-queued-requests` |
| `--mixture-settle-s` | `--mixture-settle` |
| `--server-config` | `--serve-config` |

## Quick Start

```bash
# 0. Prepare dataset (once)
python -m benchmarks.dataset.prepare --dataset seedtts

# 1. Start a server on port 8000 (pick one matching the benchmark below)

# S2-Pro — for sections 2a/2b/2c
python -m sglang_omni.cli serve \
    --model-path fishaudio/s2-pro \
    --config examples/configs/s2pro_tts.yaml --port 8000

# Voxtral-4B-TTS — for section 2d (plain TTS, no voice cloning)
python -m sglang_omni.cli serve \
    --model-path mistralai/Voxtral-4B-TTS-2603 --port 8000

# Higgs TTS — for section 2e (voice cloning via references[])
python -m sglang_omni.cli serve \
    --model-path boson-sglang/higgs-audio-v3-tts-4b-base \
    --port 8000

# MOSS-TTS — for section 2f (voice cloning via references[], duration via token_count)
python -m sglang_omni.cli serve \
    --model-path OpenMOSS-Team/MOSS-TTS-v1.5 \
    --config examples/configs/moss_tts.yaml --port 8000

# Qwen3-Omni, speech mode — for section 3 (SeedTTS; multi-GPU)
python -m sglang_omni.cli serve \
    --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct --port 8000

# Qwen3-Omni, text-only mode — for sections 4 (MMSU) and 5 (MMMU)
python -m sglang_omni.cli serve \
    --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct --text-only --port 8000

# 2a. S2-Pro — full pipeline: generate + WER (server needed for phase 1 only)
python -m benchmarks run tts/seedtts-en \
    --model fishaudio/s2-pro \
    --output-dir results/s2pro_en --max-samples 50 --concurrency 8
python -m benchmarks score results/s2pro_en --metrics wer

# 2b. S2-Pro — generate only (speed metrics, no transcription)
python -m benchmarks run tts/seedtts-en \
    --stream \
    --model fishaudio/s2-pro --max-samples 50 --concurrency 8

# 2c. S2-Pro — transcribe only (reuses audio from a prior generate run; no server)
python -m benchmarks score results/s2pro_en --metrics wer

# 2d. Voxtral — full pipeline without voice cloning
python -m benchmarks run tts/seedtts-en \
    --model mistralai/Voxtral-4B-TTS-2603 \
    --concurrency 16 \
    --output-dir results/voxtral_en --max-samples 50 \
    --no-ref-audio --voice cheerful_female
python -m benchmarks score results/voxtral_en --metrics wer

# 2e. Higgs TTS — full pipeline with SeedTTS voice-cloning references
python -m benchmarks run tts/seedtts-en \
    --model boson-sglang/higgs-audio-v3-tts-4b-base \
    --ref-format references \
    --concurrency 16 \
    --output-dir results/higgs_tts_en --max-samples 50
python -m benchmarks score results/higgs_tts_en --metrics wer

# 2f. MOSS-TTS — full pipeline with SeedTTS voice-cloning references
python -m benchmarks run tts/seedtts-en \
    --model OpenMOSS-Team/MOSS-TTS-v1.5 \
    --ref-format references --token-count auto \
    --concurrency 8 \
    --output-dir results/moss_tts_en --max-samples 50
python -m benchmarks score results/moss_tts_en --metrics wer

# 3a. Qwen3-Omni — full pipeline (generate + transcribe)
python -m benchmarks run omni/seedtts-en \
    --output-dir results/qwen3_omni_en \
    --concurrency 16 \
    --model qwen3-omni --max-samples 50
python -m benchmarks score results/qwen3_omni_en --metrics wer \
    --asr-base-url http://127.0.0.1:8000

# 3b. Qwen3-Omni — generate only (server required; use in CI to split phases)
python -m benchmarks run omni/seedtts-en \
    --output-dir results/qwen3_omni_en \
    --concurrency 16 \
    --model qwen3-omni --max-samples 50

# 3c. Qwen3-Omni — transcribe only (reuses audio; ASR server on --asr-base-url)
python -m benchmarks score results/qwen3_omni_en --metrics wer \
    --asr-base-url http://127.0.0.1:8000

# 3d. Qwen3-Omni — warm the full speech path with separate references before timing
python -m benchmarks run omni/seedtts-en \
    --voice-clone --stream \
    --dataset-source measured/meta.lst --warmup-source warmup/meta.lst \
    --warmup 16 --concurrency 16 \
    --output-dir results/qwen3_omni_en --model qwen3-omni

# 4. Qwen3-Omni — MMSU (audio comprehension)
python -m benchmarks run omni/mmsu --model qwen3-omni --max-samples 50

# 5a. Qwen3-Omni — MMAU (audio comprehension, test_mini split)
python -m benchmarks run omni/mmau --model qwen3-omni --max-samples 50

# 5b. Qwen3-Omni — MMAR (audio reasoning), one category
python -m benchmarks run omni/mmar --model qwen3-omni --max-samples 50 \
    --subset "category=Signal Layer"

# 6. Qwen3-Omni — MMMU (VLM accuracy, image input)
python -m benchmarks run omni/mmmu --model qwen3-omni --max-samples 50 --concurrency 16

# 7. Qwen3-Omni — Video-MME (video understanding)
python -m benchmarks run omni/videomme --model qwen3-omni --max-samples 50

# 8. Qwen3-Omni — Video-AMME (video + audio question understanding)
python -m benchmarks run omni/videoamme-ci-50 --model qwen3-omni \
    --max-samples 50 --concurrency 16 \
    --video-fps 2 --video-max-frames 128 --video-max-pixels 401408

# 9. SocialOmni — fixed-prefix speaker, turn-entry, and response evaluation
python -m benchmarks.eval.benchmark_omni_socialomni \
    --dataset-root /path/to/socialomni \
    --model qwen3-omni --base-url http://localhost:8000 \
    --level both \
    --judge-config benchmarks/configs/socialomni_judges.example.json

# 10a. Offline UTMOS (naturalness MOS prediction) scoring on existing output
# For custom TTS models (e.g. S2-Pro, Voxtral, Higgs TTS):
python -m benchmarks score results/s2pro_en --metrics utmos --device cuda:0

# For Qwen3-Omni:
python -m benchmarks score results/qwen3_omni_en --metrics utmos --device cuda:0

# 10b. Offline Speaker Similarity (voice resemblance) scoring on existing output
# For custom TTS models (e.g. S2-Pro, Voxtral, Higgs TTS):
python -m benchmarks score results/s2pro_en --metrics similarity --device cuda:0

# For Qwen3-Omni:
python -m benchmarks score results/qwen3_omni_en --metrics similarity --device cuda:0
```

## Eval Scripts

| Script | Task | Model | API |
|--------|------|-------|-----|
| `python -m benchmarks run tts/seedtts-en`, `tts/seedtts-zh`, then `python -m benchmarks score` | TTS speed + WER | e.g. S2-Pro, Voxtral, Higgs TTS | `/v1/audio/speech` |
| `eval/benchmark_tts_serving.py` | TTS serving contract | OpenAI-compatible TTS models | `/v1/audio/speech`, raw PCM streaming, WebSocket, voice and batch contracts |
| `python -m benchmarks run omni/seedtts-en`, `omni/seedtts-zh`, then `python -m benchmarks score` | TTS speed + WER (unified) | Qwen3-Omni, MiniCPM-o | `/v1/chat/completions` |
| `python -m benchmarks run omni/mmsu`, `omni/mmsu-ci-2000`, `omni/mmau`, `omni/mmar` | Audio comprehension and reasoning, multiple choice | Qwen3-Omni | `/v1/chat/completions` |
| `python -m benchmarks run omni/mmmu`, `omni/mmmu-ci-50` | MMMU (VLM accuracy + speed) | Qwen3-Omni | `/v1/chat/completions` |
| `python -m benchmarks run omni/videomme`, `omni/videomme-ci-50`, `omni/videoamme-ci-50` | Video-MME and Video-AMME (video, and video + audio question) | Qwen3-Omni | `/v1/chat/completions` |
| `eval/benchmark_omni_socialomni.py` | SocialOmni fixed-prefix speaker, turn-entry, and response evaluation | Qwen3-Omni | `/v1/chat/completions` |
| `eval/benchmark_omni_c3.py` | C3 bilingual spoken ambiguity, omission, coreference, and multi-turn evaluation | Qwen3-Omni, MiniCPM-o | `/v1/chat/completions` |
| `python -m benchmarks run asr/seedtts-en`, `asr/seedtts-zh` | ASR concurrency scaling on SeedTTS EN/ZH | Qwen3-ASR, Fun-ASR | `/v1/audio/transcriptions` |
| `python -m benchmarks run asr/pipecat-stt` (also `asr/librispeech-clean`, `asr/librispeech-other`, `asr/fleurs`) | ASR concurrency scaling on the Pipecat STT benchmark set (EN) | Qwen3-ASR, Fun-ASR | `/v1/audio/transcriptions` |
| `python -m benchmarks run asr/longlibriheavy-30`, `asr/longlibriheavy-60`, `asr/meanwhile` | ASR concurrency scaling on LongLibriHeavy 30/60 s and Meanwhile (EN) | Qwen3-ASR, Fun-ASR | `/v1/audio/transcriptions` |
| `python -m benchmarks run asr/movies800times`, `asr/aishell4-long`, `asr/googletime` | Multi-speaker transcription and diarization: CER, cpCER and speaker-timestamp DER | MOSS-Transcribe-Diarize | `/v1/audio/transcriptions` |
| `eval/benchmark_asr_realtime.py` | Realtime ASR streaming latency, protocol invariants, and WER on SeedTTS EN | Qwen3-ASR | `/v1/realtime?intent=transcription` |
| `eval/benchmark_cascade_speaker_transcription.py` | Streaming cascade speaker-attributed transcripts (cpCER, CER, timestamp DER) on multi-party Movies800Time clips, through the VAD and `speaker_transcription` nodes | MOSS-Transcribe-Diarize | `/v1/audio/transcriptions` |
| `eval/benchmark_duplex.py` | Native full-duplex VoiceChat continuous protocol case | Nemotron VoiceChat | `/v1/realtime` (native) |
| `eval/benchmark_duplex_v15.py` | Full-Duplex-Bench v1.5 paired overlap sessions, event timing and judged behavior | Nemotron VoiceChat | `/v1/realtime` (native) |
| `eval/benchmark_duplex_v10.py` | Full-Duplex-Bench v1.0 pause, turn-taking, interruption and backchannel takeover/latency | Nemotron VoiceChat | `/v1/realtime` (native) |
| `eval/benchmark_minicpmo_baselines.py` | Spoken stop and greeting trials with unit-clock scores and serving timing | MiniCPM-o | `/v1/realtime` (native) |
| `eval/benchmark_minicpmo_official_loop.py` | The same trials through the checkpoint's own duplex loop, text only | MiniCPM-o | none (in-process) |

See [tts_serving/README.md](tts_serving/README.md) for the TTS serving
benchmark design, harness contract, scenario matrix, and Docker usage.

See [duplex/lifecycle_stress/README.md](duplex/lifecycle_stress/README.md) for
the realtime session lifecycle stress benchmark: session cleanup and capacity
recovery under bulk open, close, drop, cancel, idle, reconnect and interrupt.

The SeedTTS speech benchmarks are a two-phase pipeline: phase 1
generates + persists WAVs while the TTS server runs, phase 2 transcribes through
an ASR server to avoid GPU contention with the TTS server. The phases are two
commands, for TTS and for Omni (`omni/seedtts-en`, `omni/seedtts-zh`) alike:
`python -m benchmarks run tts/seedtts-en` (or `tts/seedtts-zh`) generates against
the server at `--base-url`, and `python -m benchmarks score <output-dir> --metrics wer`
transcribes, starting and stopping its own ASR server unless `--asr-base-url`
names a running one. `run` exits 1 when a request failed or was rejected.
`run` also handles model-specific voice-cloning reference
payloads: the default `--ref-format flat` sends `ref_audio`/`ref_text`, while
`--ref-format references` sends `references=[{audio_path, text}]` for Higgs TTS
and MOSS-TTS. MOSS-TTS additionally supports duration control through
`--token-count`. `--seed`, `--temperature`, `--top-p`, `--top-k`, and
`--repetition-penalty` are recorded in the speed results. Reference audio on
this endpoint is a filesystem path, so it is not client-encoded inside the
request timer. `--concurrency 1,16 --repeats 5` repeats each
level. One repeat keeps the directory `c<level>`; further repeats write
`c<level>_r<repeat>`. Each directory holds that pass's `audio/`,
`speed_results.json` and `generated.json`. Every load in `<output-dir>/results.json`
is an aggregate of its repeats' speed metrics, with `repeats` holding each
raw summary; `score` adds accuracy to the same file.
`--fingerprint` records the client environment and the server `/v1/models`
identity.

`--mixture 48+16,48+0,0+16` runs non streaming and streaming closed loop clients at the same time, one load after another on one server, and measures each load over a fixed window (`--duration`, default 120, after `--mixture-settle`, default 10). Each load writes `ns<NS>_s<S>[_r<k>]/speed_results.json` with per class `summary_by_class` and a `mixture` block, and `mixture_sweep.json` aggregates the loads. `score` then rates WER on every request in each load's `generated.json`. See [the TTS benchmark runbook](../docs/developer_reference/tts_bench.md#mixed-streaming-and-non-streaming-load) for the fields and caveats.

Chat-completion speed runs forward `--seed` on the request when it is set
(MMSU, MMAU, and MMAR also use it to shuffle the dataset) and accept
`--fingerprint`. `benchmark_omni_streaming_ttft.py` uses one `--seed` for
warmup and every measured repeat, and records talker sampling knobs.
`benchmark_omni_rollout_stress.py` derives request seed `base + index` from
`--seed` so rollouts differ but stay reproducible. The realtime ASR client
base64-encodes packets before the first-send timestamp.

`benchmarks/benchmarker/speech.py` documents in its module docstring why
generation and scoring are separate commands (scoring needs the GPU the server
holds).

Omni warmup runs in the benchmark client after the server is available. By
default it repeats one sample concurrently; `--warmup 0` disables it. Use
`--warmup-source` with a separate SeedTTS metadata file or dataset to exercise
different reference audio and prompts. Supply at least `--warmup` samples
(the request count defaults to `--concurrency`), and choose references and
text outside the measured set to avoid warming its per-sample caches. Use
`--voice-clone --stream` to exercise reference encoding and streaming audio.
Warmup uses normal generation limits and EOS handling; it does not guarantee
that every stage reaches the requested concurrency as one batch.

Separate warmup saves audio and per-request outcomes under each pass's
directory, in `warmup/` (for example `<output-dir>/c16/warmup/`).
All requests must succeed before the measured cohort starts. These outputs
and their wall time are excluded from the main speed results and generated
audio metadata. Apply the same warmup policy to both benchmark revisions;
measure startup-to-ready and the first unconditioned request wave separately
when evaluating production cold starts.

For MiniCPM-o, pass `--voice-clone --reference-audio-field audio.ref_audio`.
The client encodes every reference WAV once before the timed run so file
reads stay out of request latency. `--seed` sends one sampler seed with every
request so generated lengths are reproducible between A/B runs; the seed and
temperature are recorded in the results config.
Seeded sampling is not free: SGLang's seeded sampler hashes every vocabulary
entry per token, which measured about 8% extra latency at concurrency 1 on an
A6000 with identical output. Use the same seed setting in both arms of an A/B
comparison and never compare seeded against unseeded absolute numbers.
`--talker-temperature`, `--talker-top-p`, `--talker-top-k` and
`--talker-repetition-penalty` pin the talker's sampling and are recorded the
same way; unset knobs keep the server defaults. `--fingerprint` records the
client environment and the server's `/v1/models` identity under
`provenance.environment_fingerprint` in `results.json`.

`--concurrency 1,16 --repeats 5` sweeps concurrency levels,
writing each run to `<output-dir>/c<level>_r<repeat>/` and one
`<output-dir>/results.json` that aggregates each level's repeats with the raw
per-repeat summaries. Tail percentiles need at least 100
measured samples; below that p99 interpolates the two slowest requests and the
benchmark logs a warning. Without `--warmup-source` the warmup replays the first
measured sample, so its server caches are warm when it is timed.

`python -m benchmarks run <benchmark-id>` runs the ASR fan-out sweeps (issue
#646); `python -m benchmarks list` shows the ids. `asr/seedtts-en` and
`asr/seedtts-zh` transcribe the SeedTTS *reference* clips directly against a
running Qwen3-ASR or Fun-ASR router and report WER + speed + per-worker routing
balance per concurrency level. They report evaluation coverage and RTFx
(successful input-audio seconds per wall-clock second) alongside the existing
RTF. Use them to measure how ASR concurrency affects capacity, latency, and WER
for a given workload. Each run writes `results.json` and `requests.jsonl` (one
record per request) to `--output-dir`, and exits 1 when a measured request
failed or was rejected at capacity. A row whose reference cannot be scored is
counted as `skipped` and does not change the exit code.

Add `--stream` to exercise the transcription SSE path and report text TTFT and
inter-chunk latency while retaining the terminal transcript for WER:

```bash
python -m benchmarks run asr/seedtts-en \
  --model FunAudioLLM/Fun-ASR-Nano-2512-hf --base-url http://127.0.0.1:8000 \
  --max-samples 20 --concurrency 2 --repeats 1 --stream
```

`asr/pipecat-stt` runs the same sweep on
[`pipecat-ai/stt-benchmark-data`](https://huggingface.co/datasets/pipecat-ai/stt-benchmark-data):
1000 English utterances, 1 to 16 s each (9.6 s mean), with punctuated, cased
transcripts. Where SeedTTS measures short clean prompts, this set measures
the longer conversational turns a voice agent sees. It shares the sweep loop,
table, and options with the SeedTTS ids, so both `results.json` files have one
layout and differ only in the `benchmark` id and the dataset fields under
`provenance`. `asr/librispeech-clean`, `asr/librispeech-other`, and `asr/fleurs`
(which needs `--subset <folder> --language <lang>`, e.g.
`--subset ja_jp --language ja`) use the same loader on other repositories.

This only reuses Pipecat's dataset, not their metric definitions. The upstream
[pipecat-ai/stt-benchmark](https://github.com/pipecat-ai/stt-benchmark)
reports Semantic WER and TTFS (end of speech to final transcript over a
simulated realtime stream); this sweep reports Whisper-normalized WER and
whole-request latency/RTF, and `--stream` uploads the complete file. The
numbers are not comparable to the Pipecat leaderboard.

```bash
python -m benchmarks.dataset.prepare --dataset stt-benchmark
python -m benchmarks run asr/pipecat-stt \
  --base-url http://127.0.0.1:8000 --concurrency 1,8,32 --repeats 3 --cache warm
```

`asr/longlibriheavy-30`, `asr/longlibriheavy-60`, and `asr/meanwhile` are
three canonical long-form English workloads: the complete LongLibriHeavy `llh_test_30` (1203 samples) and
`llh_test_60` (591 samples) splits, plus all 64 samples in the Meanwhile `test`
split. The LongLibriHeavy names refer to the published splits; the loader does
not apply another duration filter. Likewise, Meanwhile's `begin` and `end`
metadata are not used to crop the already segmented `audio` field.

The loader decodes each source clip and stages it as mono 16 kHz PCM WAV before
the timed sweep. `results.json` uses the same schema and metrics as the
SeedTTS and Pipecat ASR sweeps, and records the benchmark id, repository,
pinned revision, request count, and exact input fingerprint.
`--stream` uploads each complete file rather than simulating real-time audio
arrival.

```bash
python -m benchmarks.dataset.prepare --dataset longlibriheavy-30
python -m benchmarks run asr/longlibriheavy-30 \
  --base-url http://127.0.0.1:8000 \
  --concurrency 1,8,32 --repeats 3 --cache warm

python -m benchmarks.dataset.prepare --dataset longlibriheavy-60
python -m benchmarks run asr/longlibriheavy-60 \
  --base-url http://127.0.0.1:8000 \
  --concurrency 1,8,32 --repeats 3 --cache warm

python -m benchmarks.dataset.prepare --dataset meanwhile
python -m benchmarks run asr/meanwhile \
  --base-url http://127.0.0.1:8000 \
  --concurrency 1,8,32 --repeats 3 --cache warm
```

`benchmark_asr_realtime.py` streams SeedTTS reference clips through the
realtime WebSocket endpoint (`--enable-realtime`) at wall-clock pace and
reports client-observed streaming latencies, protocol invariant violations, and
WER of the completed transcript. The client (`benchmarks/realtime_asr/client.py`)
only records timestamps; every metric definition lives in
`benchmarks/realtime_asr/metrics.py` so numbers stay comparable across runs:

- `first_partial_latency_s`: per segment, from the send time of the packet that
  reached the server's first refresh point (`segment_start + decode_interval_ms`)
  to the first partial `transcription.segment`. `segment_start` is the
  `audio_start_ms` carried by the segment's own events, so segments opened by
  a hard cut are measured from the cut.
- `partial_interval_s`: gaps between consecutive partials of one segment.
- `final_latency_s`: `input_audio_buffer.committed` to the segment's final event.
- `done_to_completed_s`: `transcription.done` sent to `transcription.completed`.

`--mode vad` (default) lets server VAD close turns and pads each clip with
`--trailing-silence-ms` of silence so the last turn closes on VAD; `--mode
manual` disables VAD and commits explicitly. `--http-baseline` transcribes the
same clips over `/v1/audio/transcriptions`; the WER delta is computed only on
samples that succeeded on both paths (`common_evaluated`) and is `null` when
that set is empty.
`--concurrencies` runs one result per level; there is no cross-level report.
The `decode_interval_ms` in effect is read from `session.created` and recorded
in the result `config`.

```bash
python -m benchmarks.eval.benchmark_asr_realtime \
  --port 8000 --max-samples 50 --concurrencies 1,4,8 --http-baseline
```

The CLI also saves input PCM and session observations under `OUTPUT.traces`
(override with `--trace-dir`). Each concurrency run gets a fresh directory with
`manifest.json`, numbered trace JSON files, and `input-SHA256.pcm` files containing
the original mono 16 kHz PCM16 before trailing silence. The manifest lists every
selected sample. Each trace retains packet send times/sample counts, received
event payloads/times, client errors, effective client configuration, and recorder
and grader source hashes. The server revision is explicitly unknown.

Observations are written after the timed collection finishes, before WER or HTTP
baseline scoring. Client timeouts and transport errors retain their partial
traces. Abrupt process termination or an unexpected collection exception can
leave manifest entries without trace files; these are unrecorded attempts, not
passes. Python callers opt in with `run_asr_realtime_once(..., trace_dir=...)`.

Replay one saved trace without connecting to a server or loading a model:

```bash
python -m benchmarks.realtime_asr.replay path/to/run/000000.json
```

Replay recomputes protocol violations and the same client timing metrics; exit
status is 0 for a clean trace and 1 for protocol/client failures. Failed-trace
timings are diagnostic only. It does not rerun WER, infer audio, or verify the
sibling PCM file; the input hash supports separate input verification. Compare
`recorded_source` and `replay_source` to distinguish reproduction from rescoring
with a changed grader. Traces contain audio/transcripts and should be handled as
benchmark data.

The oracle checks required integer event indexes, commit-before-final ordering,
unique session completion, and no transcription segments after completion.
Session control events after completion remain legal. The client stops receiving
at its first completion, so post-completion violations are detected only when
present in the recorded or injected trace. These checks validate the ASR profile,
not native duplex interruption or physical audio playback.

## Native duplex (VoiceChat) protocol benchmark

`benchmark_duplex.py` records a native full-duplex VoiceChat session over
`/v1/realtime` and grades it offline. It runs the `continuous` case and is a
protocol smoke benchmark, not a performance sweep or quality evaluation.
A passing case does not establish product or model readiness.

The native profile is not the transcription profile: PCM16 mono 16 kHz input,
PCM16 22050 Hz output, 80 ms / 2560-byte native units, `tail_policy=pad`, a
240 s session limit, and one admitted connection at a time. `benchmark_asr_realtime.py`
and its oracle do not grade native events, and `benchmarks/duplex/oracle.py`
does not grade transcription events. The recorded manifest pins the profile as
`nemotron-voicechat-pr2188`, the audio profile from
[VoiceChat duplex PR #2188](https://github.com/sgl-project/sglang-omni/pull/2188).
The harness follows the session protocol merged in
[PR #2070](https://github.com/sgl-project/sglang-omni/pull/2070), which removed
output epochs, `response.cancel` and the `session.closed.held` resource receipt.
Use a VoiceChat server that includes this protocol and record its actual revision.

```bash
# Terminal A — serve the native duplex endpoint
python -m sglang_omni.cli serve \
    --model-path nvidia/NVIDIA-NemotronLabs-VoiceChat-11B --variant session \
    --enable-realtime --port 8097

# Terminal B — record and grade the continuous case
python -m benchmarks.eval.benchmark_duplex \
    --url ws://127.0.0.1:8097/v1/realtime \
    --audio caller-16k.wav \
    --output results/duplex-run-1 \
    --server-revision "$VOICECHAT_SERVER_REVISION" \
    --model nvidia/NVIDIA-NemotronLabs-VoiceChat-11B \
    --timeout 180

# Terminal B — replay the saved run offline, with no server and no model
python -m benchmarks.duplex.artifacts results/duplex-run-1
```

Set `VOICECHAT_SERVER_REVISION` to the full commit SHA the server in terminal A
is actually running.

`--audio` must be PCM16 mono 16 kHz. Trailing silence is a property of the
fixture input — it keeps the last speech burst clear of the stream boundary —
and is *not* what ends the turn: under this profile the client ends input with
`sglang.input_audio.end` and waits for `sglang.input_audio.drained`, and the
oracle requires a `completed`/`stop` terminal for each response. Pick a
fixture whose PCM byte length is *not* a multiple of 2560,
otherwise `padding_ms` is always 0 and the tail accounting is never exercised.
`--output` must not already exist; each run directory is immutable.
`--server-revision` and `--model` are required, and `--model-revision` (full
model commit SHA) and `--runtime` (for example a container image digest) are
optional. All four are operator-supplied and recorded as such — the client
cannot read the server's commit, weights or runtime. Before the first session,
the client also records the model IDs the server reports at `/v1/models`, or the
probe error, under `server.served_models`. The IDs cross-check the operator's
claim; they do not identify weights. `source.packages` pins the harness's own
`websockets`, `numpy`, `pydantic` and `soundfile` versions. `--timeout` is the whole-session deadline: it
must exceed the paced input duration and stays at or below 230 s so the client
deadline fires before the server's 240 s session limit.

A run directory holds `manifest.json`, `input.pcm`, one JSONL trace per case,
and the replay-derived `report.json`. Both CLIs exit 0 only when every selected
case passes. Traces carry every send and receive event with client
`time.perf_counter` timestamps, admission denials, and client errors; a failed
or disconnected case keeps its trace and stays in the denominator rather than
disappearing from it.

The oracle recomputes verdicts from the raw records: granted capabilities,
an acceptance receipt for every transmitted append, native unit identity and
accounting, `accepted/consumed/discarded/padding` consistency, response terminal
ordering, input EOS drain, and the close receipt's client event ID and reason.
It also checks output conservation,
`output_samples == ceil(input_samples / 1280) * 1764`.

Replay re-verifies the `input.pcm` digest and re-hashes every transmitted
append against it, so a changed input PCM, a missing trace file or a
protocol-invalid trace fails rather than rescores. The trace bytes themselves
are not hashed: an otherwise-valid edit to recorded server events or timestamps
is re-graded by the oracle, not detected as tampering. Compare `recorded_source`
with `replay_source` in the report to tell reproduction from rescoring with a
changed grader. The append check also fires when a session aborts partway and
sends only a prefix of the fixture, which is an early-stop signature rather than
an integrity alarm — read it together with the case's other violations.
Legacy manifests containing `cancel_resume` require their recorded harness
revision; the current grader rejects that removed scenario. Preserve the original
traces and reports when comparing historical runs.

`report.json` records metrics per case and aggregates only passing cases into
`summary.qualified_metrics`; failed and unexercised cases land in
`diagnostic_metrics`. The timings (`first_audio_packet_s`,
`audio_packet_gap_max_s`, `drain_after_eos_s`, `close_ack_s`) are client packet-receipt and protocol
acknowledgment times. They are not audible speech onset and not acoustic stop
time.

A case that is healthy but did not exercise its scenario grades
`not_exercised`, never `pass`: continuous duplex requires input sent between
observed output audio packets.

HTTP 503 and a nonfatal `admission_rejected` during initial `session.update` share one budget of `ADMISSION_RETRIES` retries after the initial attempt. The recorder backs off on the same socket for in-session rejection, and stops that wait if the session aborts. The session deadline covers retries and recording. The oracle checks the combined budget and update correlation before accepting recovery or classifying clean exhaustion.

Declared limits, also written into `manifest.config`: explicit response
cancellation, automatic speech interruption, concurrent native sessions, session
resume and truncate are unsupported by this target; semantic quality, acoustic
speech onset, audible stop time and server resource release are unmeasured.
The close acknowledgment does not prove that GPU or KV resources were released.

The following historical campaigns used the earlier epoch/cancel protocol and
do not validate the current session protocol. The initial H100 campaign (A01)
failed both cases on `buffer_overflow` after
roughly 30 s of paced input. In the later A02 campaign, the same pinned target
passed both cases after a 10 s profile warmup, but needed about 13 s to drain;
a supplemental baseline without that warmup passed one case and failed one.
The separate `fix/nemotron-duplex-realtime` candidate passed both cases twice,
including EOS and tail accounting, but one case still needed 7.20 s to drain.
Stable real-time service, graph/eager numerical equivalence and speech quality
remain unverified. The warmed baseline and candidate used separate boots on the
same GPU/runtime, while candidate repetitions shared one boot. Two lightweight
model-info queries overlapped candidate execution; these are observed workload
timings, not an isolated release benchmark. A01 used a different environment
and is not pooled with A02 for speedup claims.

The benchmark deliberately does not retry a rejected append. The native protocol
does permit resending the same sequence, but retrying would measure client-side
recovery instead of the endpoint's behaviour under real-time pacing, so a
`buffer_overflow` is recorded as a failure and the client stops driving input.

## Native duplex model profiles

Both `benchmark_duplex.py` and `benchmark_duplex_v15.py record` accept
`--profile`. The default remains `nemotron-voicechat-pr2188`; saved manifests
select the same profile during offline replay.

| Profile | Native unit | Output PCM16 | Response completion | Output length |
| --- | --- | --- | --- | --- |
| `nemotron-voicechat-pr2188` | 80 ms | 22,050 Hz, audio | After input EOS | Fixed samples per input unit |
| `minicpmo-native-pr2377` | 1,000 ms | 24,000 Hz, audio required | Natural turn end or input EOS | Variable; silence is valid |

Both profiles check the declared capabilities, causal receipts, complete input
accounting, native units, terminal ordering, EOS drain and session closure.
Only VoiceChat requires continuous output and fixed output-sample conservation.
For MiniCPM-o, `input_output_overlap` remains an observation, not a requirement
that every sample elicit speech. A protocol pass does not establish correct
conversational behavior. WAV reconstruction, duration accounting and optional
Whisper resampling use the selected profile's output rate.
The recorder also saves append-send completion receipts in
`input-send-receipts.json` and waits until the complete input duration has
elapsed before sending EOS, so offline analysis can verify the input window.

Start a MiniCPM-o server with `--variant session --enable-realtime`, then record
all v1.5 pairs:

```bash
python -m benchmarks.eval.benchmark_duplex_v15 record \
    --profile minicpmo-native-pr2377 \
    --dataset-root data/full-duplex-bench-v1.5 \
    --dataset-revision "$DATASET_REVISION" \
    --url ws://127.0.0.1:8097/v1/realtime \
    --server-revision "$MINICPMO_SERVER_REVISION" \
    --model openbmb/MiniCPM-o-4_5 \
    --model-revision "$MODEL_REVISION" \
    --output results/minicpmo-v15 --timeout 90
```

`--concurrency N` processes up to N variants at once, including post-processing.
Connections above the server's `max_sessions` may receive HTTP 503, and a
pipeline whose stages cap their sessions answers `session.update` with a
non-fatal `admission_rejected` instead; a session fails if admission retries
are exhausted. Latencies recorded under load are not comparable to N=1, and
`run.json` gains a `load` block (p50/p90/max initial delay, pacing violations,
admission diagnostics).
`load.input_pacing_violations` counts variants with measured out-of-tolerance
appends; a session that sends no appends is excluded. The
`load.variants_with_admission_denials` count includes each variant with recorded
HTTP 503 admission denials once, even if a retry succeeds and the variant passes.
Each case retains `admission_denials` for HTTP 503 events and `admission_rejections` for in-session events, including the final exhausted attempt. `load.variants_with_admission_rejections` counts sessions affected by in-session rejection, and `load.variants_with_admission_events` counts the union across both transports. `load.admission_denial_events` totals all rejection events, with `http_admission_denial_events` and `session_admission_rejection_events` preserving the breakdown.

Clean exhaustion retains status `fail` with `failure_kind: admission_rejected`, separately from `failure_kind: runtime` for runtime, protocol or cleanup failures. `load.variants_rejected` and `load.variants_failed` count these outcomes separately. Audio that was never sent after clean rejection is not an artifact-integrity failure. Recovered sessions retain their rejection counts.

Each variant saves replayed admission counts under `admission` before reconstructing audio, so an output reconstruction failure remains a runtime failure without erasing earlier rejection events. Serving reports count affected sessions and rejection events from the retained traces.
Final outcomes remain in `summary.variants` and `load.variants_passed`.

Pin the server and model revisions separately. Sending 80 ms transport packets
does not change MiniCPM-o's one-second native processing unit. The v1.5 scoring
commands below retain their documented measurement scope; adding a model
profile does not change their definitions or imply paper-identical evaluation.

## Full-Duplex-Bench v1.5 overlap scenarios

`benchmark_duplex_v15.py` records the four v1.5 overlap subsets against the same native
endpoint; `benchmark_duplex_reference.py` scores them with the official ASR, timing and
behavior code. Follow the
[Full-Duplex Guide](../docs/developer_reference/full_duplex_guide.md)
for setup, the copy-paste commands, measurement definitions and results.

## Full-Duplex-Bench v1.0 turn-taking tasks (VoiceChat)

`benchmark_duplex_v10.py` runs the five v1.0 subsets against the same native
endpoint, one `continuous` session per sample (no clean variant):

| Subset | Task | Annotation |
|---|---|---|
| `synthetic_pause_handling`, `candor_pause_handling` | pause handling | `pause.json` (one or more pauses) |
| `candor_turn_taking` | turn taking | `turn_taking.json` (one span; its start is the user turn end) |
| `synthetic_user_interruption` | user interruption | `interrupt.json` (span plus `context`/`interrupt` text) |
| `icc_backchannel` | backchannel | none |

It reuses the v1.5 runner, the 80 ms input pacing gate and output
reconstruction. Non-passing samples stay in the selected denominator, and
`record` exits 0 only when every selected sample passes. The dataset is acquired separately.

```bash
python -m benchmarks.eval.benchmark_duplex_v10 record \
    --dataset-root data/full-duplex-bench-v1.0 \
    --url ws://127.0.0.1:8097/v1/realtime \
    --output results/fdb10-run \
    --server-revision <full server commit SHA> \
    --model <served model path or ID> \
    --dataset-revision <release or archive digest> \
    --max-per-subset 2
```

`record --concurrency N` processes up to N variants at once, including
post-processing. Connections above the server's capacity are retried on HTTP
503 or a rejected `session.update`. Latencies recorded under load are not
comparable to N=1, and `run.json` gains a `load` block with the same metric
definitions as the v1.5 recorder above.

Scoring runs on a reference tree: `reference-export`, `reference-asr` with the
pinned Parakeet checkpoint, then `reference-evaluate` for the official numbers
and `unified-score` for the metrics in
[full_duplex_guide.md](../docs/developer_reference/full_duplex_guide.md#full-duplex-bench-v10-unified-metrics).
The [runbook](../docs/developer_reference/full_duplex_guide.md) runs all of them.

`python -m benchmarks score` also supports speech quality and similarity evaluation via UTMOS and WavLM speaker verification metrics. Running `score` with `--metrics utmos` or `--metrics similarity`, on a TTS or an Omni output directory, loads the respective pre-trained predictor and computes scores on the previously generated audio in the output directory without requiring the TTS/ASR servers to be running.

## Duplex-MPE (Multi-Party Full-Duplex Evaluation)

[Duplex-MPE](https://arxiv.org/abs/2609.31948) ([Project Page](https://step-out.github.io/Duplex-MPE-Page/) | [GitHub](https://github.com/step-out/Duplex-MPE) | [Hugging Face](https://huggingface.co/datasets/ChengqianMa/Duplex-MPE)) evaluates selective participation of a full-duplex speech assistant (`Aria`) inside continuous 3–4 human multi-party conversations over `/v1/realtime`. Unlike dyadic turn-taking suites or static-prefix chat benchmarks, Duplex-MPE streams multi-speaker conversations in closed loop: after the single direct user request (`T`) in each scenario, the client feeds silence until causal Silero VAD detects fresh speech onset within `5.0 s` and `2.0 s` of confirmed endpoint silence (capped at `60.0 s`) before advancing to the next human turn.

The full dataset pins Hugging Face revision `6d5f59fab1237c14ee8229ea36f111b7423b0fe6` (`2,000` paired `explicit` and `implicit` scenarios = `4,000` streams, `31,025` mono WAV clips). A deterministic `20`-pair (`40`-stream) smoke subset is available via `duplex-mpe-mini`:

```bash
# 20-pair (40-scenario) smoke subset
python -m benchmarks.dataset.prepare --dataset duplex-mpe-mini --local-dir benchmarks/cache/duplex_mpe_mini

# Full 2,000-pair (4,000-scenario) benchmark
python -m benchmarks.dataset.prepare --dataset duplex-mpe --local-dir benchmarks/cache/duplex_mpe
```

`benchmark_duplex_mpe.py` inspects `/v1/realtime/capabilities` to negotiate native full-duplex (`MiniCPM-o 4.5` at 16 kHz in / 24 kHz out, `PersonaPlex` at 24 kHz in / 24 kHz out, `Nemotron VoiceChat` at 16 kHz in / 22.05 kHz out) as well as `turn_based` (`Qwen3-Omni`, `Streaming Cascade`) and `legacy` sessions automatically. Following Section 3.4 of the Duplex-MPE paper, scored full-duplex evaluation applies only to native full-duplex endpoints (`evaluation_mode="scored_full_duplex"`); turn-based and legacy runs execute as separate unscored probes (`evaluation_mode="unscored_turn_based_probe"`), reporting `interaction` and `turn_detection` while omitting `TR`, `AY`, and `RP` (on interruption, the client cuts local playback and sends `conversation.item.truncate` with `audio_end_ms` for identified assistant items when truncation is supported and the session is still open prior to input EOS on `turn_based` or terminal closing; a suppressed terminal-state truncate does not update server history). Each scenario opens with the spoken duty preamble (`audio/aria_duty_preamble.wav`), so models that reject text `session.instructions` remain directly comparable.

```bash
# 1. Serve the /v1/realtime model under test (e.g., MiniCPM-o 4.5 on port 8000)
python -m sglang_omni.cli serve \
    --model-path openbmb/MiniCPM-o-4_5 --variant session \
    --enable-realtime --port 8000

# 2. Serve Qwen3-ASR-1.7B on port 8001 for window transcription
python -m sglang_omni.cli serve \
    --model-path Qwen/Qwen3-ASR-1.7B --port 8001

# 3. Configure an OpenAI-compatible semantic judge (e.g., SGLang Qwen3.8-27B on port 30000)
#    See benchmarks/configs/duplex_mpe_judge.example.json (declares model, optional model_revision, enable_thinking, and per-task decoding; stores api_key_env name, never raw keys)

# 4. Run end-to-end on the 40-scenario smoke set (or omit --mini for all 4,000 scenarios)
python -m benchmarks.eval.benchmark_duplex_mpe \
    --dataset-root benchmarks/cache/duplex_mpe_mini \
    --output-dir benchmarks/results/duplex_mpe_minicpmo \
    --mini \
    --model openbmb/MiniCPM-o-4_5 \
    --base-url http://127.0.0.1:8000 \
    --asr-base-url http://127.0.0.1:8001 \
    --judge-config benchmarks/configs/duplex_mpe_judge.example.json
```

Phases can also run independently via `--phase {generate,asr,judge,score}` against the same `--output-dir` so model, ASR, and judge servers do not need to hold GPU memory simultaneously (`generate` writes `report.json`, `asr` writes `transcribed.json`, `judge` writes `labels.json`, and `--phase all` or `--phase score` emits `RESULTS.md` and `duplex_mpe_results.json` with selected/completed/missing coverage counts and a partial-run banner whenever coverage is incomplete, exiting non-zero whenever any scenario or semantic task fails or remains incomplete). Scoring covers the four capabilities — `TR` (`fresh_onset_response_rate`), `AA` (`conditional_answer_accuracy` and `unconditional_answer_accuracy`), `SP` (`silence_preservation` across `N1`–`N3` bystander turns), and `AY` (`answering_window_yield` when another human resolves `N4_Q` via `N4_R`) — alongside coverage diagnostics `RP` (`response_presence`) and `WR` (`window_response`). The public dataset is released under CC BY 4.0; cite:

```bibtex
@article{ma2026duplexmpe,
  title   = {Duplex-MPE: Benchmarking Multi-Party Interaction in Full-Duplex Dialogue},
  author  = {Ma, Chengqian and Feng, Wenhao and Jin, Weixuan and Dai, Gaole and Xie, Tianyu and Ma, Yuexiao and Kang, Zhaolu and Zhao, Xiangyu and Zheng, Xiawu and Chao, Fei},
  journal = {arXiv preprint arXiv:2609.31948},
  year    = {2026}
}
```

## C3 (Bilingual Complex Spoken Dialogue Benchmark)

[C3](https://arxiv.org/abs/2507.22968) ([Project Page](https://step-out.github.io/C3-web/) | [GitHub](https://github.com/step-out/C3) | [Hugging Face](https://huggingface.co/datasets/ChengqianMa/C3)) evaluates English and Chinese Spoken Dialogue Models on `/v1/chat/completions` across five linguistic and paralinguistic dimensions: **phonological ambiguity** (pauses, homophones/heterographs, heteronyms, lexical tones, stress, intonation), **semantic ambiguity** (lexical polysemy and syntactic attachment), **omission** (detection and completion), **coreference** (detection and resolution), and **multi-turn context maintenance** (sequential multi-round audio turns with generated assistant history). Every spoken `.mp3` prompt embeds the complete spoken instruction and dialogue audio (`24 kHz` mono), so the benchmark sends pure `input_audio` turns without supplying text transcripts or reference annotations to the evaluated model.

The dataset downloader pins Hugging Face revision `451b53144ab4276a6a020609c16e324bf91e8410` (`1,079` total instances across `1,586` `.mp3` recordings) and verifies both `SHA256SUMS` and every selected audio clip's SHA-256 digest. Official `auto` and `full` evaluations reject local datasets whose digests do not match the pinned revision unless `--allow-unverified-dataset` is explicitly passed (which relabels the metric to `c3_unverified_dataset_macro_accuracy` and disables `paper_metric_scope_complete`; `--mini`, `--subtasks`, and `single_turn` subset runs similarly record `dataset_matches_expected_revision` and report `c3_unverified_dataset_macro_accuracy` whenever `SHA256SUMS` is unverified).

By default (`--scope auto`), `benchmark_omni_c3.py` evaluates all `1,045` automated understanding and multi-turn instances (`744` English across `11` subtasks + `301` Chinese across `10` subtasks) and excludes the `34` speech-production phonological generation items (`12` English + `22` Chinese) that require human expert listening annotation (`c3_auto_macro_accuracy` reports `phonological` as `understanding_only` and is not conflated with the full `1,079`-item paper overall). A deterministic `2`-per-subtask smoke subset (`42` automated instances under `--scope auto --mini`) is materialized separately via `c3-mini`:

```bash
# 1a. Deterministic smoke subset (2 instances per subtask -> benchmarks/cache/c3_mini)
python -m benchmarks.dataset.prepare --dataset c3-mini --local-dir benchmarks/cache/c3_mini

python -m benchmarks.eval.benchmark_omni_c3 \
    --dataset-root benchmarks/cache/c3_mini \
    --output-dir benchmarks/results/c3_mini_qwen3_omni \
    --mini \
    --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
    --base-url http://127.0.0.1:8000 \
    --judge-config benchmarks/configs/c3_judges.example.json

# 1b. Full automated C3-Auto evaluation (1,045 instances -> materialize benchmarks/cache/c3 first)
python -m benchmarks.dataset.prepare --dataset c3 --local-dir benchmarks/cache/c3

python -m benchmarks.eval.benchmark_omni_c3 \
    --dataset-root benchmarks/cache/c3 \
    --output-dir benchmarks/results/c3_auto_qwen3_omni \
    --scope auto \
    --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
    --base-url http://127.0.0.1:8000 \
    --judge-config benchmarks/configs/c3_judges.example.json
```

Phases can execute independently via `--phase {generate,judge,score}` against the same `--output-dir` and the same selection flags (`--scope`, `--language`, `--subtasks`, `--mini`, `--max-samples-per-subtask`). `generate` writes `run.json` and `predictions.json` (plus `inference_failures.json` on transport/server failures; empty model text after retries is recorded and counted in `empty_model_instances`), `judge` writes `judge_manifest.json` and `judgments.json` (plus structured `judge_failures.json`, preserving all previously required judges unless a new `--output-dir` is chosen; judge responses that remain unparseable after retries are scored as wrong like upstream `process_results.py` and counted in `unparseable_judgments`), and `score` validates those authoritative manifests and emits `c3_results.json` and `RESULTS.md` with a shared `scoring_attempt_id`, exiting non-zero whenever any selected instance, LLM judgment, or required human annotation is missing or failed.

To run the full `1,079`-instance paper scope (`c3_paper_full_macro_accuracy`, including the `34` human-scored phonological generation items), generate with `--scope full --modalities text,audio` (or add `--export-generation-audio` to upgrade `auto` to `full`), judge the `1,045` automated items, have human annotators listen to `<output-dir>/generation_audio/<lang>/<subtask>/<index>.wav`, and pass `--manual-generation-annotations annotations.json` during `--phase score` (where `annotations.json` maps each selected human-generation `instance_id`, such as `"en/phonological_generation/0"`, to `true`/`false`, `"The answer is: yes."`/`"最终答案为：是。"`, or `{"correct": true, "annotator_id": "optional_name"}`):

```bash
# 2a. Generate all 1,079 instances and export WAVs for the 34 generation items
python -m benchmarks.eval.benchmark_omni_c3 \
    --dataset-root benchmarks/cache/c3 \
    --output-dir benchmarks/results/c3_full_qwen3_omni \
    --phase generate --scope full --modalities text,audio \
    --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
    --base-url http://127.0.0.1:8000

# 2b. Judge the 1,045 automated items, then score offline once human generation labels are ready
python -m benchmarks.eval.benchmark_omni_c3 \
    --dataset-root benchmarks/cache/c3 \
    --output-dir benchmarks/results/c3_full_qwen3_omni \
    --phase judge --scope full \
    --judge-config benchmarks/configs/c3_judges.example.json

python -m benchmarks.eval.benchmark_omni_c3 \
    --dataset-root benchmarks/cache/c3 \
    --output-dir benchmarks/results/c3_full_qwen3_omni \
    --phase score --scope full \
    --manual-generation-annotations /path/to/manual_generation_annotations.json
```

Following the official C3 aggregation rules, `omission` and `coreference` average their two branches (`detection` and `completion`/`resolution`), each language's overall macro score averages its five phenomena equally, and multi-judge configurations average across judges. Reference `C3-Auto` (`1,045` automated instances: `744` English + `301` Chinese, `temperature=0.0`, `seed=1`, `--text-only` on NVIDIA H20, dual-judged by open-weight `Qwen/Qwen3.8-27B` at `dbdc473dea0d6a9763042881cc33d6058d1742d2` with `enable_thinking=false` and `zai-org/GLM-4-32B-0414` at `077b5c2f5c43bd3239fd605a0600229e8facbd4a`; note that the paper's public leaderboard reports `1,079`-instance `scope=full` including the `34` human-listened speech-generation items and pairs `gpt-4o` + `deepseek-r1` as judges, so open-weight `C3-Auto` numbers are self-hosted SGLang-Omni baselines rather than 1:1 comparable to the paper's `scope=full` table):

| Model (Revision) | Language | Phonological | Semantic | Omission | Coreference | Multi-turn | `c3_auto_macro_accuracy` |
|---|---|---|---|---|---|---|---|
| `Qwen/Qwen3-Omni-30B-A3B-Instruct` (`26291f79`) | `en` (`744`) | 52.94% | 61.76% | 13.24% | 90.83% | 75.00% | **58.75%** |
| `Qwen/Qwen3-Omni-30B-A3B-Instruct` (`26291f79`) | `zh` (`301`) | 23.33% | 10.59% | 60.00% | 65.83% | 90.79% | **50.11%** |
| `openbmb/MiniCPM-o-4_5` (`1f761131`) | `en` (`744`) | 26.47% | 48.04% | 19.61% | 85.19% | 64.71% | **48.80%** |
| `openbmb/MiniCPM-o-4_5` (`1f761131`) | `zh` (`301`) | 6.67% | 2.97% | 41.43% | 65.00% | 86.84% | **40.58%** |

The C3 dataset is released under CC BY 4.0 and upstream C3 evaluation templates/code under MIT (`benchmarks/licenses/LICENSE.c3`); cite:

```bibtex
@inproceedings{ma2025c3,
  title     = {C3: A Bilingual Benchmark for Spoken Dialogue Models Exploring Challenges in Complex Conversations},
  author    = {Ma, Chengqian and Tao, Wei and Guo, Yiwen},
  booktitle = {Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing},
  year      = {2025},
  publisher = {Association for Computational Linguistics},
  doi       = {10.18653/v1/2025.emnlp-main.1160},
  pages     = {22789--22807}
}
```

## MiniCPM-o interaction baselines

`benchmark_minicpmo_baselines.py` records the spoken stop and greeting trials behind #2895 and #2896 against a native MiniCPM-o session. `benchmark_minicpmo_official_loop.py` feeds the same inputs to the checkpoint's own MiniCPMODuplex loop, so a gap can be placed on serving or on the model.

The trials are built from six trimmed PCM16 mono 16 kHz clips in `duplex/assets/minicpmo_baseline_clips/`: `count_question.wav` ("Please count slowly from one to thirty."), `stop_short.wav` ("Stop!"), `stop_long.wav` ("Stop, stop, please stop talking."), `hi.wav` ("Hi."), `hello.wav` ("Hello?") and `capital_question.wav` ("What is the capital of Australia?"). They were spoken by Qwen3-TTS-12Hz-1.7B-CustomVoice at revision 0c0e3051 through `/v1/audio/speech` (voice Ryan, language English, seed 0; `hi` and `stop_long` use seed 1 because their seed-0 takes were drawn out to 1.2 s and 4.8 s), resampled to 16 kHz, trimmed to the first and last 20 ms frame above -40 dBFS, and scaled to -16 dBFS RMS. `inputs --clips` takes another directory with the same names; a clip's end is taken as the end of its speech, so trim trailing silence. `inputs` refuses clips that overlap the next one or run past the trial.

- Stop trials ask the count question at 1 s and put a stop clip at 7 s plus 0, 250, 500 or 750 ms, about 3 s into the counting reply and at a fixed offset into its one-second unit. `control` has no stop.
- Cold greeting trials say a greeting at 2, 10 and 16 s and ask a normal-volume question at 23 s. Ongoing ones ask the question at 1 s and greet at 12, 18 and 24 s. Quiet-question trials hold only a quiet question at 10 s.
- Soft clips are 20 dB down and softer ones about 30 dB down. `noisy_` trials add seeded white noise at -50 dBFS under everything.

```bash
python -m benchmarks.eval.benchmark_minicpmo_baselines inputs \
    --output results/minicpmo-baselines/inputs
python -m benchmarks.eval.benchmark_minicpmo_baselines record \
    --inputs results/minicpmo-baselines/inputs \
    --url ws://127.0.0.1:8000/v1/realtime \
    --server-revision "$SERVER_REVISION" \
    --model openbmb/MiniCPM-o-4_5 --model-revision "$MODEL_REVISION" \
    --output results/minicpmo-baselines/runs --rounds 10
python -m benchmarks.eval.benchmark_minicpmo_baselines report \
    --inputs results/minicpmo-baselines/inputs --runs results/minicpmo-baselines/runs
```

`record` runs every trial once per round, one session at a time, so drift spreads over all trials. Each run is a `benchmark_duplex.py` run directory, including the per-packet send receipts. A run that fails the protocol check or was cut off before its report is renamed to `<run>.failed-<n>` and recorded again; finished runs are kept, so a stopped recording resumes. It refuses inputs that no longer match `trials.json` and kept runs recorded from other inputs.

The official loop needs its own environment with `transformers==4.51.0`, `torch<=2.8.0`, `librosa` and `minicpmo-utils[all]`. It runs the trials in `trials.json`, refuses WAVs that no longer match it, and feeds 1,000 ms chunks, letting the loop front-pad the first to 1,035 ms as the session does, so both cut units at the same input times. `--configuration official` keeps the loop's defaults (top_k 100, no forced listening). `matched` takes the session defaults (top_k 20, the first three units forced to listen). Both pass temperature 0.7, top_p 0.8, repetition penalty 1.05 over 512 tokens and 20 tokens per unit, all equal on both sides, and use the system prompt "Streaming Omni Conversation." with the checkpoint's reference voice. The output directory records its configuration and the inputs it ran, and refuses others.

```bash
python -m benchmarks.eval.benchmark_minicpmo_official_loop \
    --model-path "$MODEL_DIR" --inputs results/minicpmo-baselines/inputs \
    --output results/minicpmo-baselines/official-matched --configuration matched
python -m benchmarks.eval.benchmark_minicpmo_baselines report \
    --inputs results/minicpmo-baselines/inputs \
    --official results/minicpmo-baselines/official-matched
```

`report` reads one source at a time and refuses runs or logs from other inputs. Scores use the input unit clock: unit k covers k to k + 1 s of input, and a reply ends at the end of its last unit. The zero-length unit a session cuts at the input end is left out, since the official loop logs none. Official-loop logs are split into replies as the session splits responses: a unit with text opens a reply, which stays open through listen units until an end of turn. An end of turn joins and closes the open reply, on a listen unit too, since the session's vocoder sends the turn's last audio in that unit; any other unit without text leaves the reply as it is.

- A stop trial scores the first reply that counts at least to one; a reply stopped right after a preamble may have counted only "One". It counts as stopped when that reply ends within 3 s of the window start without counting to thirty, since a finished count ended on its own: the window starts at the end of the unit that holds the stop's onset plus the stop's length rounded up to whole units, so a long stop is heard out and every offset in a unit gets the same window. A reply that ends before the window start gets a negative time. Excluded are runs with no counting reply, a reply that started after the stop or ended before it, and a count already past twenty at the stop. Since a unit's text comes after its whole input, only units whose input ended by the stop's onset count as said before it, both for whether the reply started before the stop and for the count at the stop. The delivered audio end, from the stop's onset, is when the last chunk reached the client plus its duration, without playback queueing.
- A spoken event is answered when a reply's first unit ends after the event starts and begins within 4 s of its end. Each reply answers at most one event.
- The serving table pools unit lag and first-audio latency over the sessions that passed the protocol check, as `benchmarks/duplex/serving.py` scores a session, and how far each packet send strayed from the 80 ms schedule. `report` lists the runs it skipped.

## SocialOmni

SocialOmni has two levels. Level 1 contains 2,000 four-choice speaker
attribution items. Level 2 classifies whether a target participant should speak
at one annotated time, using only the re-encoded audio-video prefix ending at
that time, and evaluates a generated continuation on gold-positive states.
Neither model prompt receives the reference transcript or continuation.

The Qwen3-Omni server must support `use_audio_in_video` and decode the video's
audio track. Start a text-only server with a context limit sufficient for the
selected videos:

```bash
python -m sglang_omni.cli serve \
    --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct \
    --text-only --port 8000 --model-name qwen3-omni \
    --preprocessing.factory.max_seq_len 65536 \
    --thinker.factory.max_seq_len 65536
```

The example sets a 65,536-token context limit for both preprocessing and model
execution. Adjust it and the GPU configuration for the selected videos and
available hardware; see [Qwen3-Omni configuration](../docs/cookbook/qwen3_omni.md).
Run the benchmark on the server host or use a shared filesystem with identical
media paths. `--base-url` accepts the server root, such as
`http://localhost:8000`, or the same address ending in `/v1` or
`/v1/chat/completions`. Readiness checks use the server's `/health` route.

Level 1 parses the last non-empty response line, matching the prompt's
`Answer: X` format; preceding explanations are ignored. Ambiguous final answers
remain unparseable. A malformed completion response is recorded as a request
failure even when the server returns HTTP 200. Level 1 allows up to 256 output
tokens so a short explanation can precede the final answer. Level 2 turn-entry
decisions allow 32 tokens and must contain only Answer: A or Answer: B; the
continuation budget remains 256 tokens.

Missing or null token usage does not invalidate an otherwise valid completion.
Other non-object usage values and invalid token counts remain response errors.
Unavailable token counts use the shared runner's zero default, so token totals
and token rates are incomplete when usage is absent. The server's finish reason
is retained; length-truncated completions are recorded as failures and counted
in max_token_hits, rather than accepted as complete model or judge answers.

Model requests use `--max-concurrency`; judge concurrency is configured per
endpoint. Environment proxies are disabled by default. Use `--trust-env` to
respect `HTTP_PROXY`, `HTTPS_PROXY`, and `NO_PROXY` for model, judge, and health
requests; `--no-trust-env` explicitly disables them.
Use `--model-revision` to record the served weight revision in the result
configuration and provenance. This is a user declaration, not a server-verified
identity; `--model` remains the serving name. Prefix preparation failures stay
in per-sample results but are excluded from model request speed statistics.
`--launch-command` records the server command without executing it. Proxy
handling is recorded as `trust_env`; proxy URLs and credentials are not
copied into the result. Each judge result retains the full shared request
record under `request`.
For judges, `request` aggregates one scoring operation, while `attempts` retains
each completion request, including network and score-format retries, with its
own ID, response, error, timing and token counts. The `speed.judges` statistics count
these individual attempts. `speed.judge_scores` summarizes complete scoring
operations, preserving runner slot waits and dispatch lateness once per score.
Retries are not independently scheduled, so their request records do not inherit
the scoring operation's dispatch timing. A successful completion with an invalid score remains
a successful request in speed statistics; score validity is reported separately.
Judge request rates schedule scoring operations, with retries inside each operation;
provenance records this scope as `logical_scores`.

The public dataset downloader pins Hugging Face revision
`3b76009b45090eaa54007454c93a831f3cc8e1e6`.

```bash
python -m benchmarks.dataset.prepare \
    --dataset socialomni --local-dir /path/to/socialomni
```

The judge configuration contains exactly the fixed names `gpt-4o`,
`gemini-2.5-pro`, and `qwen3-omni`. Each entry declares an OpenAI-compatible
endpoint, the environment variable holding its API key, and a concurrency
limit. The output records the environment variable name, never its value. Start
from [`configs/socialomni_judges.example.json`](configs/socialomni_judges.example.json).

```bash
# Deterministic smoke set: both Level 1 visibility strata and Level 2 YES/NO.
python -m benchmarks.eval.benchmark_omni_socialomni \
    --dataset-root /path/to/socialomni --model qwen3-omni \
    --level both --mini --judge-config /path/to/judges.json

# All 2,000 Level 1 items.
python -m benchmarks.eval.benchmark_omni_socialomni \
    --dataset-root /path/to/socialomni --model qwen3-omni \
    --level level1

# All 209 maintained Level 2 items; also emits the first-200 paper view.
python -m benchmarks.eval.benchmark_omni_socialomni \
    --dataset-root /path/to/socialomni --model qwen3-omni \
    --level level2 --judge-config /path/to/judges.json \
    --prefix-cache-dir /path/to/socialomni-prefixes
```

Level 1 reports accuracy, four-position macro-F1, both visibility strata, and
their descriptive accuracy gap. Level 2 reports classification metrics plus
four response quantities: `QGold` is the three-judge mean after forced
generation on every gold-positive state; `QEns` is response quality conditional
on a correct YES decision and a non-empty response; `Cov+` is the fraction of
gold-positive states meeting that condition; and `QEns_joint` is
`Cov+ * QEns`. All three scores in `{0, 25, 50, 75, 100}` are mandatory for
every non-empty eligible response. A judge failure makes the run incomplete.
Omitting `--judge-config` runs model-only diagnostics: model responses, turn-entry
metrics and performance are saved, but `summary.status` remains `incomplete`,
`judge_status.configured` is false, and quality metrics remain null, including
the first-200 view. This mode is not a complete SocialOmni quality evaluation.

Each run writes one JSON file containing its configuration, environment,
per-sample records, failures, performance summary, and paper metrics. The
first-200 paper view uses source order and the same saved records. A model error
or unparseable answer remains in the fixed denominator. Latency percentiles and
throughput are engineering diagnostics, not SocialOmni paper metrics.
Level 2 prepares all video prefixes before timing, then runs the turn-entry
decisions and forced gold-positive responses as separate phases. Each nonempty
model phase repeats its first sample once per concurrent worker for warmup;
`--warmup N` overrides the count and `--warmup 0` disables it. Warmup results
are discarded by the shared runner. As in other benchmarks, a failed warmup
aborts the run before its measured phase. Fixed-denominator accounting applies
to measured requests; use `--warmup 0` to evaluate without this precondition.
Judges use no warmup to avoid duplicate
paid scoring requests. Model wall time sums the two measured runner phases
and excludes media preparation, warmup, and judge scoring.
Prefix preparation failures stay in the sample records and fixed denominator.

`--server-timeout` controls startup readiness independently of the per-request
`--timeout-s`; both default to 300 seconds. `--request-rate` sets the shared
runner's request rate for each model phase and each judge independently. Its
default `inf` sends a new request whenever a concurrency slot is available;
a positive finite value sets the arrival rate in requests per second. The
effective rate is saved in config and provenance. Infinite rates are written
as the JSON string `"inf"`; finite rates remain numbers. Model and judge endpoint
URLs must not contain userinfo, query parameters or fragments. Configure judge
authentication through `api_key_env` instead; URL credentials are rejected
before evaluation results are written.

Dataset preparation defaults to `benchmarks/cache/socialomni/`; `--local-dir`
overrides it. Prefixes are cached in `benchmarks/cache/socialomni-prefixes/`;
result JSON files go to `benchmarks/results/socialomni/`. All three directories
are ignored by Git. The dataset's videos directory may be a symlink to external
storage; individual media paths must stay inside that resolved directory.
Level 2 requires an audio track with decodable samples in every prefix. Missing
audio is reported as a prefix preparation failure. Prefix cache keys include
the required audio mapping, so older optional-audio entries are not reused.
Source video digests are reused within a process while device, inode, size,
modification time and change time remain unchanged. Files changed within the
last second bypass the cache to avoid timestamp collisions. The bounded cache
is rebuilt for each process; a new invocation recomputes source digests before
reusing encoded prefixes.
The result records whether the local metadata matches the pinned revision. This
is a metadata identity check; local media files are validated as samples are
loaded, but are not hashed in full at startup.

## TTS Quality Evaluation

To evaluate the overall quality and vocal resemblance of synthesized speech, the benchmark suite supports offline evaluation using UTMOS (naturalness MOS prediction) and Speaker Similarity (vocal fidelity).

### UTMOS (Naturalness)

UTMOS (UTokyo-Saru Lab MOS Prediction) is a Mean Opinion Score (MOS) predictor model used to evaluate the naturalness and overall quality of synthesized speech. SGLang Omni provides an offline UTMOS evaluator backed by the `balacoon/utmos` JIT model on Hugging Face.

- **Model Weights Cache**: By default, weights (`utmos.jit`) are downloaded from Hugging Face on the first run and cached at `~/.cache/sglang-omni/utmos` (override via `UTMOS_CACHE_DIR` environment variable).
- **Warm the Cache (Optional)**:
  ```bash
  python -m benchmarks.metrics.utmos --warm-cache
  ```
- **Outputs (`utmos_results.json`)**:
  - `summary`: section for summary metrics
    - `utmos_mean`: Mean predicted MOS score in `[1, 5]` (higher is better).
    - `utmos_median`: Median predicted MOS score.
    - `utmos_p5` / `utmos_p95`: 5th and 95th percentile scores to identify worst-case outliers or top-performing samples.
    - `total_samples`: total number of samples in the dataset.
    - `evaluated`: number of samples that were evaluated.
    - `skipped`: number of samples that were skipped.
  - `config`: evaluation configuration parameters.
  - `per_sample`: list of individual score results for each evaluated sample.

### Speaker Similarity (Vocal Fidelity)

Speaker Similarity evaluates how closely the voice of synthesized speech matches the reference prompt audio.

- **Model Weights Cache**: By default, model weights (`wavlm_large.pt` and `wavlm_large_finetune.pth`) are downloaded from Hugging Face and cached at `~/.cache/sglang-omni/speaker_sim` (override via `SEEDTTS_SIM_CACHE_DIR` environment variable).
- **Warm the Cache (Optional)**:
  ```bash
  python -m benchmarks.metrics.speaker_similarity_assets --warm-cache
  ```
- **Outputs (`similarity_results.json`)**:
  - `summary`: section for summary metrics
    - `speaker_similarity_mean`: Mean cosine similarity score scaled by 100.0 (higher is better).
    - `total_samples`: total number of samples in the dataset.
    - `evaluated`: number of samples that were evaluated.
    - `skipped`: number of samples that were skipped.
  - `config`: evaluation configuration parameters.
  - `per_sample`: list of individual score results for each evaluated sample.

## Adding a New Model or Task

- **New model, existing benchmark**: nothing to add. Point `run` at the server; `--model` defaults to the first model it lists. A model that needs different request fields gets an option in its family's group (`tasks/asr.py`, `tasks/omni_understanding.py`, `tasks/tts_seedtts.py`, `tasks/omni_seedtts.py`), or for TTS a profile in `tasks/tts_seedtts.py`.
- **New dataset for an existing family**: add a loader under `dataset/` and one entry to `BENCHMARKS` in `benchmarker/registry.py` with its defaults. Handle its loader name in the family's task (the `spec.loader` branches in `tasks/asr_benchmark.py`, `load_omni_samples` in `tasks/omni_understanding.py`), and add its source to `DATASETS` in `dataset/prepare.py`, which `prepare` offers and the omni entries read. Pin the revision and record the row count where the dataset allows it.
- **New task or API type**: add the send function and reply parsing under `tasks/`, the scorer under `metrics/`, and a task class under `tasks/` that implements `Task` in `benchmarker/task.py`; its `score` returns the `RepeatResult` and one record per request. Implement `LadderTask` instead when a load is not one timed pass per concurrency. Point the registry entries at the task, and add the family to `Benchmark.family` if it is a new one; a task can share an existing family, as `ASR_TASK` and `TRANSCRIBE_DIARIZE_TASK` share `asr`. Keep the family's own metric blocks in `details`, so existing readers of those keys keep working.

## Datasets

Download helpers live in `benchmarks/dataset/prepare.py`:

```bash
python -m benchmarks.dataset.prepare --dataset seedtts       # full SeedTTS
python -m benchmarks.dataset.prepare --dataset seedtts-mini  # smoke-test subset
python -m benchmarks.dataset.prepare --dataset seedtts-50    # 50-sample subset
python -m benchmarks.dataset.prepare --dataset stt-benchmark # Pipecat STT benchmark set (1000 EN clips)
python -m benchmarks.dataset.prepare --dataset longlibriheavy-30  # LongLibriHeavy llh_test_30 only
python -m benchmarks.dataset.prepare --dataset longlibriheavy-60  # LongLibriHeavy llh_test_60 only
python -m benchmarks.dataset.prepare --dataset meanwhile     # complete Meanwhile test split (64 EN clips)
python -m benchmarks.dataset.prepare --dataset mmmu          # full MMMU (30 subjects)
python -m benchmarks.dataset.prepare --dataset mmmu-ci-50    # MMMU CI subset
python -m benchmarks.dataset.prepare --dataset mmsu          # full MMSU (ddwang2000/MMSU)
python -m benchmarks.dataset.prepare --dataset mmau-mini     # MMAU test_mini split
python -m benchmarks.dataset.prepare --dataset mmar          # MMAR metadata + audio archive
python -m benchmarks.dataset.prepare --dataset videomme-ci-50  # Video-MME CI subset
python -m benchmarks.dataset.prepare --dataset videomme      # full Video-MME
python -m benchmarks.dataset.prepare --dataset videoamme-ci-50  # Video-AMME CI subset
python -m benchmarks.dataset.prepare --dataset socialomni --local-dir /path/to/socialomni
python -m benchmarks.dataset.prepare --dataset duplex-mpe       # full Duplex-MPE (2,000 pairs / 4,000 streams)
python -m benchmarks.dataset.prepare --dataset duplex-mpe-mini  # 20-pair (40-stream) Duplex-MPE smoke subset
python -m benchmarks.dataset.prepare --dataset c3               # full C3 (1,079 instances / 1,586 clips)
python -m benchmarks.dataset.prepare --dataset c3-mini          # 2-per-subtask C3 smoke subset
```

Most datasets are pre-warmed into the default Hugging Face cache via
`datasets.load_dataset(repo_id)`. SocialOmni is materialized with its media at
the requested `--local-dir`. SeedTTS Arrow repos stage audio to
process-local tempfiles at load time; no manual `--local-dir` step is needed.

Video-AMME is generated from the Video-MME CI subset by moving the
question/options/instruction into per-sample WAV files. The benchmark request
text only contains routing/format instructions; the actual question content
stays in the dataset WAV files.

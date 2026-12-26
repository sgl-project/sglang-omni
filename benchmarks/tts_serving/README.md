# TTS Serving Benchmark

This benchmark validates the serving behavior of SGLang Omni's
OpenAI-compatible TTS service. It is separate from SeedTTS quality evaluation:
SeedTTS measures model quality and speed on a fixed corpus, while this
benchmark exercises API contracts, malformed requests, stateful voice
operations, streaming behavior, and high-concurrency load.

Note: before all serving APIs are integrated, enabled-but-missing contracts are
expected to fail explicitly. After those APIs are integrated,
`examples/stress.json` should pass.

## Design

```text
spec.json
  -> spec parser
  -> serving-stress scenario builder
  -> load-stage scheduler
  -> HTTP/SDK/WebSocket/voice/batch clients
  -> response classifiers
  -> results.json + manifest.json + raw JSONL + logs
```

The benchmark does not launch the target service. It reads the target address
from `spec.json`, generates a deterministic scenario matrix, runs the configured
load stages, classifies every response, and writes structured artifacts.

The harness exit code only describes the benchmark runner:

- `0`: the harness completed normally and wrote artifacts. The service can
  still fail the benchmark through `overall.passed=false`.
- non-zero: the harness hit an infrastructure or runtime error, such as an
  invalid spec, artifact-write failure, or unhandled runner exception. When the
  runner can still write artifacts, `results.json` records
  `harness_status="error"` and `harness_error`.

Use both the process exit code and `results.json`: the exit code reports
whether the harness ran correctly, while `overall.passed` reports whether the
target service passed the configured serving contracts.

## Harness Contract

The Docker entry point uses fixed input and output paths:

```text
/etc/benchmark/spec.json   # input spec
/var/benchmark/out/        # output directory
```

The default entry point is:

```bash
python -m benchmarks.eval.benchmark_tts_serving \
  --spec /etc/benchmark/spec.json \
  --out /var/benchmark/out
```

Direct Python runs require `ffmpeg` on `PATH` for compressed audio validation.
The Docker image installs `ffmpeg`.

## File Structure

```text
benchmark_tts_serving.py       # entry point under benchmarks/eval/
spec.py                        # spec schema and load-stage defaults
scenarios.py                   # deterministic scenario matrix
text_corpus.py                 # pinned target-text corpus loading
http_client.py                 # HTTP request dispatch
sdk_client.py                  # OpenAI SDK compatibility path
ws_client.py                   # WebSocket speech-stream path
voice_client.py                # uploaded-voice lifecycle and cache pressure
batch_client.py                # batch speech response validation
audio_validation.py            # WAV/PCM and decoded compressed-audio checks
report.py                      # results.json aggregation and coverage contract
artifacts.py                   # manifest, raw JSONL, and harness log writing
examples/                      # runnable spec examples
Dockerfile                     # standalone benchmark image
```

## Spec Reference

Top-level fields:

| Field | Description |
|-------|-------------|
| `base_url` | Target service address, for example `http://127.0.0.1:8000`. |
| `model_name` | Model id copied into OpenAI-compatible requests. |
| `test_type` | Artifact label for benchmark systems. Valid values: `engine`, `e2e`, `external`. |
| `run_id` | Optional run identifier included in artifacts. |
| `seed` | Deterministic seed for scenario ordering and open-loop arrivals. Defaults to `0`. |
| `auth.api_key_env` | Optional environment variable name containing a bearer token. |
| `params` | Benchmark profile, endpoints, load stages, timeout, and voice limits. |

Common `params` fields:

| Field | Description |
|-------|-------------|
| `profile` | Serving-stress scenario mix. Valid value: `stress`. |
| `enabled_endpoints` | Endpoint families to exercise: `speech`, `speech_stream`, `voices`, `batch`, `websocket`. |
| `total_requests` | Request count used when `load_stages` is not provided. |
| `max_concurrency` | Concurrency used when `load_stages` is not provided. |
| `load_stages` | Explicit staged load plan. |
| `timeout_s` | Per-request timeout. |
| `speaker_max_uploaded` | Expected server-side uploaded-speaker cap. |
| `voice_cache_pressure_voice_count` | Number of unique uploaded voices for cache-pressure stages. |
| `voice_speaker_cap_count` | Upload-attempt budget for speaker-cap stages. |
| `file_ref_audio` | Optional file URI sent to the target service. Required for full speech reference coverage. The target service must be launched with an allowed-local-media path that contains this file. |
| `file_ref_text` | Optional transcript for `file_ref_audio`. Defaults to the SeedTTS reference text. |

Load-stage fields:

| Field | Description |
|-------|-------------|
| `id` | Stable stage id used in scenario ids and artifacts. |
| `mode` | `closed_loop`, `open_loop`, `ramp`, `burst`, `soak`, or `scheduled`. |
| `request_count` | Number of scenarios for non-`scheduled` stages. |
| `max_concurrency` | Maximum in-flight requests for the stage. |
| `request_rate` | Requests per second for `open_loop` and `ramp`. Do not set this for `soak` because it is derived from `request_count / duration_s`. |
| `start_request_rate` | Initial requests per second for `ramp`. |
| `duration_s` | Wall-clock duration for `soak`. |
| `text_corpus` | Target-text corpus for supported workloads in a `scheduled` stage. `seedtts-en` allocates deterministic, non-overlapping texts from pinned SeedTTS English metadata. |
| `arrival_distribution` | `deterministic` or `poisson`. |
| `enabled_endpoints` | Optional per-stage endpoint override. |
| `coverage_schedule` | Start and end offsets used to spread required contract scenarios across a `scheduled` stage. |
| `workload_schedules` | Per-workload background and collision offsets for a `scheduled` stage. These offsets are the arrival authority, so rate, duration, distribution, and request-count fields are not accepted with this mode. |

Scheduled offsets must be strictly increasing. Every collision offset must
contain exactly one request from every configured workload, and background or
coverage requests cannot use the same offset. The report validates both this
membership and a common client-observed in-flight interval for each cohort.

## Endpoint Contracts

`enabled_endpoints` controls which API families are part of the run:

| Endpoint family | Contract |
|-----------------|----------|
| `speech` | `POST /v1/audio/speech` with response formats, task types, language handling, speed bounds, reference audio, SDK compatibility, and malformed-request classification. |
| `speech_stream` | `POST /v1/audio/speech` with raw PCM streaming and streaming error cases. |
| `batch` | `POST /v1/audio/speech/batch` with 1-32 item batches, per-item overrides, item-level success/error records, and oversized batch rejection. |
| `voices` | `GET`, `POST`, and `DELETE /v1/audio/voices` with upload formats, metadata, overwrite, delete, named voice reuse through speech and batch synthesis, speaker-cap, cleanup, race, and cache-pressure behavior. |
| `websocket` | `/v1/audio/speech/stream` with session configuration, incremental text input, binary audio frames, event ordering, client disconnect, malformed JSON, and missing-config errors. |

Voice cache-pressure scenarios require `GET /v1/audio/voices` to expose a
`cache_stats` object with `entries`, `memory_bytes`, `max_bytes`,
`eviction_count`, `hit_count`, `miss_count`, and
`delete_invalidation_counter`. The cache-pressure sequence uploads unique
voices, synthesizes with each voice, revisits older voices, deletes the created
set, and requires the miss, hit, memory, and delete-invalidation counters to
move according to those operations. If the generated traffic reaches the
advertised cache budget, `eviction_count` must move as well.

## Response Body Contracts

Malformed HTTP requests must return a structured JSON error body:

```json
{
  "error": {
    "message": "human-readable error",
    "type": "BadRequestError",
    "param": "field_name_or_null",
    "code": 400
  }
}
```

Missing voice-management resources use the same shape with `type:
"NotFoundError"` and `code: 404`. The missing-voice
`DELETE /v1/audio/voices/{name}` contract is a voice-management response
instead of the generic error envelope:

```json
{
  "success": false,
  "error": {
    "message": "voice not found"
  }
}
```

The harness accepts `error` as either a non-empty object or a non-empty string
for this delete-specific response.

## Basic Usage

Start a compatible TTS service, then run the checked-in serving-stress spec:

```bash
python -m benchmarks.eval.benchmark_tts_serving \
  --spec benchmarks/tts_serving/examples/stress.json \
  --out results/tts_serving/stress
```

The checked-in spec targets a Higgs TTS service through the `base_url` and
`model_name` fields in `examples/stress.json`. It also sends a reference clip
from `docs/_static/audio`, so launch the target service from the repo root with
`--allowed-local-media-path docs/_static/audio`. Update the spec fields, and
`auth.api_key_env` when needed, for a different target.

## Docker

Build the standalone image:

```bash
docker build -f benchmarks/tts_serving/Dockerfile \
  -t sglang-omni-tts-serving-benchmark .
```

Run the image with a spec mounted at the contract path:

Specs using `text_corpus: seedtts-en` download the pinned SeedTTS metadata to
the container's temporary Hugging Face cache on first use.

```bash
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -v "$PWD/benchmarks/tts_serving/examples/stress.json:/etc/benchmark/spec.json:ro" \
  -v "$PWD/results/tts_serving/stress:/var/benchmark/out" \
  sglang-omni-tts-serving-benchmark
```

When the target service is outside the container network, set `base_url` to an
address reachable from the container. If `file_ref_audio` is configured, the
URI must point to a file visible to the target service, not to a file inside the
benchmark container.

## Scenario Matrix

The matrix is deterministic for a given spec seed. It covers:

- speech success paths across response formats, task types, speed boundaries,
  reference-audio shapes, allowed `file://` references, SDK calls, and raw
  speech streaming
- malformed speech requests that must return the structured error envelope
- multilingual and adversarial text payloads
- batch speech creation and item-level result validation
- uploaded-voice list, upload, overwrite, delete, metadata, named speech and
  batch reuse, speaker-cap, and upload/delete race contracts
- voice cache pressure traffic with observable cache counters
- WebSocket speech-stream setup, event order, audio events, and error cases

Voice scenarios are stateful. Successful standalone uploads verify uploaded
metadata with `GET /v1/audio/voices`, delete the created voice, and list again
to prove cleanup. Lifecycle delete also verifies that using the deleted voice
for synthesis returns a structured `400 BadRequestError`. Repeated runs should
not consume persistent speaker slots or change later baselines.

Compressed response formats are decoded through `ffmpeg` before validation.
The benchmark checks decoded PCM duration and non-zero signal so container
headers or placeholder bytes cannot pass as generated audio.

## Serving-Stress Profile

`examples/stress.json` is the serving-stress example. Its stages are:

| Stage | Purpose |
|-------|---------|
| `mixed-production` | Deterministic mixed REST, WebSocket, batch-32, and long-prefill traffic over 300 seconds. |
| `voice-cache-pressure` | Uploaded-voice cache pressure below the speaker cap. |
| `voice-speaker-cap` | State-aware speaker-cap validation. |

The mixed stage schedules 50 normal speech requests, 50 normal WebSocket
requests, 40 audio-streaming WebSocket requests, 20 batch-32 requests, and 20
long-prefill requests. Every 15 seconds, one request from each workload starts
as an atomic five-way cohort. Background arrivals and 103 required API-coverage
requests run between those cohorts, so the measured workloads contend with
valid and expected-error serving traffic. Streaming REST appears only as
coverage requests: `stream_stress/` sends the streaming load, and the TTS
serving CI runs the two together (see
[Stream Stress With a Quality Score](#stream-stress-with-a-quality-score)).
Coverage traffic is counted explicitly but excluded from per-workload
percentiles. Corpus-backed requests consume globally distinct target texts;
each batch item also receives its own text, avoiding exact-prompt cache replay.

Speaker-cap stages list existing uploaded voices first, upload only the names
needed to reach `speaker_max_uploaded`, and require the first overflow upload
to fail. Set `speaker_max_uploaded` to the server-side uploaded-speaker cap.

Cache-pressure stages require observable counters for entries, memory usage,
hits, misses, delete invalidation, and eviction behavior when the cache reaches
capacity. Missing counters or counters that do not match the generated traffic
fail the serving contract.

## Stream Stress With a Quality Score

`stream_stress/` drives `/v1/audio/speech` at a target QPM and reports TTFA,
chunk gaps and broken streams. With `--save-audio-dir` it also keeps each
request's audio, which `score_wer` transcribes and scores (WER for English,
CER for Chinese). The TTS serving CI runs it against the two-worker router
while `examples/stress.json`'s mixed stage is in flight, then scores the audio.
Run the three commands from the repository root.

```bash
# 1. Write SeedTTS samples as corpus.jsonl, with each line's reference wav in refs/.
python -m benchmarks.tts_serving.stream_stress.export_seedtts_corpus \
    --split en --max-samples 200 --output-dir stress_corpus

# 2. Run the load against a TTS server and save the audio.
python -m benchmarks.tts_serving.stream_stress.run_stress \
    --port 8000 --text-jsonl stress_corpus/corpus.jsonl --ref-format references \
    --qpm 300 --total-requests 200 --save-audio-dir stress_audio

# 3. Score the saved audio. Stop the TTS server first when both share a GPU.
python -m benchmarks.tts_serving.stream_stress.score_wer \
    --audio-dir stress_audio --lang en
```

Any jsonl file with a `text` field works as the corpus. A line may carry its
own `language`, `ref_audio` and `ref_text`, which replace the run's. A relative
`ref_audio` is read relative to the corpus and sent inline. `language` is sent
as written, so it must be a value the served model accepts (Qwen3-TTS takes
`English`, not `en`). `--ref-format references` is for the models that take a
`references` entry; the default sends the flat `ref_audio` and `ref_text`
fields. `score_wer` starts its own ASR server unless `--use-existing-server`
is given, and writes one `wer_<lang>` directory per language.

## Stream Stress QPM Sweep

One `run_stress` run measures one load. `stream_stress.sweep` answers how much load a server sustains: it runs `run_stress` at each QPM in `--qpm-steps`, from lowest to highest, judges each step against a pass rule, and stops after `--stop-after-failures` failing steps (default 1). Every flag the sweep does not know is passed to each step unchanged, so the corpus, model and load flags are the same as above.

```bash
python -m benchmarks.tts_serving.stream_stress.sweep \
    --qpm-steps 30,60,120,240,480 --sweep-dir sweep_results/my_model \
    --port 8000 --text-jsonl stress_corpus/corpus.jsonl --ref-format references \
    --arrival-mode poisson --warmup 10 --total-requests 200 --max-concurrency 0 \
    --tag model=qwen3-tts-0.6b-customvoice --tag gpu=h100
```

Use at least 200 requests per step: the more requests a step sends, the more likely it is to show a stall that happens only now and then. Pass `--max-concurrency 0`: the client's default cap of 32 in-flight requests can hold a failing step's load below its target, so the sweep would measure the client, not the server. `--tag` labels are written to every step's records and to the head of `summary.md`, so record the model and server config there when you share a result.

A step passes when all of these hold:

| Check | Flag | Default |
| --- | --- | --- |
| Share of broken streams | `--max-broken-rate` | 0 |
| Share of successful requests | `--min-success-rate` | 1 |
| p95 time to first audio | `--max-ttfa-p95-s` | 0.35 s |
| Longest playback underrun of any request in the step | `--max-underrun-s` | 0 s |
| Achieved QPM as a share of the step's planned QPM | `--min-delivered-ratio` | 0.9 |
| The load generator kept to its schedule | `--allow-lagged` turns it off | on |

The defaults are the production rule the maintainers set ([discussion](https://github.com/sgl-project/sglang-omni/pull/5272#issuecomment-7880045007)): a stall is unacceptable in a production service, so every request must succeed and no stream may stall at all, not even for a few milliseconds. The underrun check reads the longest stall of every request in the step, so it fails a step on a stall far shorter than the 200 ms that run_stress needs before it counts a stream as broken. Keep the defaults for results you share, so they stay comparable across models and GPUs.

The last two checks catch a step that never delivered its load, for example because `--max-concurrency` capped the client; such a step says nothing about the server. The planned QPM comes from the step's own arrival plan, so Poisson spacing does not fail a step. Every step reuses one `--arrival-seed`, so a Poisson schedule runs above or below the target QPM by the same factor at every step; `summary.md` shows that planned QPM next to the target and the achieved QPM. The max sustainable QPM is the highest step of the unbroken run of passing steps from the lowest QPM; a pass above the first failure does not count.

Each step starts at its own corpus row through `--text-offset`, where the previous step's measured requests ended, so a step does not replay prompts the server has already seen. Replayed prompts hit the server's prefix cache and make a step look better than real traffic: on one H100, CosyVoice3 and Higgs passed 1680 and 1920 QPM in a sweep with replayed prompts and failed 1440 on a fresh server. Once the steps have used up the corpus they reuse its rows, and `summary.md` notes the step where that starts, so give the sweep a corpus with at least as many lines as the steps send in total.

`--sweep-dir` holds one `qpm_<n>/` directory per step with that step's `records.jsonl` and `summary.json` (and `audio/` with `--save-audio`, for `score_wer`), plus `sweep.json` with every step's metrics, the pass rule, the git commit and the GPU, and `summary.md` with a table ready to paste into a pull request. `--dry-run` prints every step's plan without sending requests. `--min-sustainable-qpm` makes the sweep exit 1 when the result is below that value. The sweep sets `--qpm`, `--output`, `--summary-json`, `--save-audio-dir`, `--text-offset` and `--run-id` for each step and rejects them and `--strict` as pass-through flags.

### Recommended Procedure for Shared Results

1. Start a fresh server and prewarm it before the sweep. The SGLang runtime compiles a kernel the first time the server has two requests in flight, and that one-time compile stalls the streams in progress. `--warmup` cannot trigger it, because run_stress sends its warm-up requests one at a time, and an evenly spaced load rarely overlaps two requests either. A short Poisson load does, so the compile happens before anything is measured:

   ```bash
   python -m benchmarks.tts_serving.stream_stress.run_stress \
       --port 8000 --qpm 120 --total-requests 64 --warmup 0 \
       --max-concurrency 0 --arrival-mode poisson \
       --text-jsonl <prewarm corpus> <the sweep's request flags>
   ```

   Prewarm with prompts the sweep will not measure, so they do not warm its prefix cache: for example the ZH split from `export_seedtts_corpus --split zh` for a model that speaks Chinese, or the corpus rows past the last one the steps reach, selected with `--text-offset`.
2. Run the sweep.
3. Rerun the highest passing QPM three times, each on a fresh server prewarmed the same way, as a single step (`--qpm-steps <qpm>`). Record the highest QPM that passes all three reruns; when a rerun fails, move to the next lower QPM. Under the zero-stall rule one short stall decides a step, and on one H100 two QPMs passed the sweep but only two of their three reruns.

The prewarm does not reach a second one-time compile, which comes the first time 16 requests are in flight, so on empty kernel caches it can fail the first step that reaches that concurrency: on one H100, Qwen3-TTS 0.6B Base failed 1440 in a first sweep and passed 1920 in all three reruns. The compiled kernels stay in the on-disk cache, so later sweeps and reruns on the same machine do not pay for it again; a first sweep that fails well below the reruns' result is the sign of it.

## Results

The output directory contains:

```text
results.json          # summary, coverage contract, metrics, unsupported APIs
manifest.json         # parsed-spec hash, scenario-set hash, and artifact metadata
raw/*.jsonl           # per-scenario records
logs/harness.log      # load-stage execution notes
```

`results.json` includes:

| Field | Meaning |
|-------|---------|
| `overall.passed` | End-to-end benchmark pass/fail for the configured contracts. |
| `harness_status` | Whether the harness ran successfully. |
| `overall.coverage_contract_valid` | Whether required scenario coverage was achieved. |
| `overall.load_generation_valid` | Whether the client emitted the intended load without saturation or excessive lag. |
| `overall.mixed_arrival_valid` | Whether scheduled workload counts and collision evidence passed. |
| `metrics.status_counts` | Count of `ok`, protocol failures, unsupported contracts, and load-generator failures. |
| `metrics.endpoint_mix` | Executed scenario count by endpoint family. |
| `metrics.by_stage` | Operational metrics across all successful traffic in each stage, including coverage traffic. |
| `metrics.by_stage_and_workload` | Performance metrics for each workload within a load stage. |
| `metrics.mixed_arrival` | Workload counts, coverage counts, and per-collision overlap evidence. |
| `unsupported_contracts` | Enabled API contracts that were missing or unsupported. |
| `coverage_failures` | Coverage requirements that traffic alone could not prove. |

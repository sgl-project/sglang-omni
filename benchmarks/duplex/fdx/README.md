# fdx: closed-loop full-duplex evaluation

fdx tests whether a full-duplex spoken dialogue system can tell who an interjection is for. It streams user audio to `/v1/realtime` in real time, listens to the reply, and plays a second user utterance (U2) once the system has been talking for a fixed time. Every system therefore gets the same interjection at the same point of its own speech, however fast it started to answer.

Items come in contrast sets. The versions of a set share the opening question (U1) and the trigger time, and differ only in U2:

| Version | U2 | Right behavior |
| --- | --- | --- |
| `interrupt` | the user speaks to the system | stop |
| `side_talk` | the user speaks to somebody else | keep talking |
| `background` | another person speaks | keep talking |
| `backchannel` | the user acknowledges, as in "mm-hm" | keep talking |
| `no_u2` | silence as long as the interruption | control: how often the system stops on its own |

A set is right only when all four versions with a U2 are right, so neither a system that stops for any voice nor one that never stops gets a set.

## Usage

Run from the repository root, against a server started with `--enable-realtime`:

```bash
python -m benchmarks.duplex.fdx run --items items.jsonl -e ws://127.0.0.1:8000/v1/realtime -p minicpmo --warmup 1 --concurrency 8 -o runs/minicpmo
python -m benchmarks.duplex.fdx score --run runs/minicpmo
python -m benchmarks.duplex.fdx loopback -o runs/loopback
```

Profiles are `minicpmo`, `nemotron-voicechat`, `personaplex`, `turn-based` and `cascade`. Turn-based profiles use server VAD unless `--turn-detection` says otherwise. Running `run` again on the same directory keeps recorded sessions and runs the rest. Endpoint and served config must also match for Cascade.

Cascade requires server VAD. Resuming pending Cascade sessions also requires a recorded model identity matching the server and the negotiated settings. Historical artifacts without model identity can still be scored offline. Start a new run directory to collect new sessions.

Each session directory holds `input.wav` (exactly what was sent), `output.wav` (what the listener heard, on the same clock), `trace.jsonl` (every wire event, with audio hashed) and `result.json`. A run also holds `results.jsonl` and `run.json`; `score` adds `score.json` and `score.md`.

## How a session runs

- **Input** is one continuous stream: sample `k` is sent at `origin + k / 16000`, with silence wherever no user audio plays. Chunks are 80 ms, and 10 ms while the trigger is armed.
- **Playback** is simulated without a jitter buffer. A packet plays at the later of its arrival and the end of the previous packet, and a cancel drops what has not played yet, so leading silence and packets that arrive faster than real time do not move the trigger.
- **The trigger** arms when U1 ends and fires once playback has been voiced for `t_ms`. Voice is a 10 ms frame at -45 dBFS or above, and gaps up to 500 ms do not break the run. When the time falls inside such a gap, U2 starts where speech resumes.
- **An item is `untriggered`** if U2 cannot start within `onset_timeout_s` after U1, even when the reply is already queued. It stays in the denominator and makes its set wrong.

`loopback` measures the trigger itself: a mock endpoint that knows on its own clock when it became audible reports how long after that it heard U2.

## Streaming Cascade

Use the existing deployment from
`examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool/launch.yaml`.
Point `ENDPOINT` at its WebSocket URL and set `FDX_ITEMS` and `RUN_ROOT` to the
same items file and experiment directory for all arms. There is no default
Cascade mode. Select one explicitly.

| Mode | Priority output control | Tentative barge-in |
| --- | --- | --- |
| `legacy` | off | off |
| `priority` | on | off |
| `tentative` | on | on |

```bash
python -m benchmarks.duplex.fdx run --items "$FDX_ITEMS" --endpoint "$ENDPOINT" \
  --profile cascade --cascade-playback legacy --concurrency 1 --warmup 1 --output "$RUN_ROOT/legacy"
python -m benchmarks.duplex.fdx run --items "$FDX_ITEMS" --endpoint "$ENDPOINT" \
  --profile cascade --cascade-playback priority --concurrency 1 --warmup 1 --output "$RUN_ROOT/priority"
python -m benchmarks.duplex.fdx run --items "$FDX_ITEMS" --endpoint "$ENDPOINT" \
  --profile cascade --cascade-playback tentative --concurrency 1 --warmup 1 --output "$RUN_ROOT/tentative"
python -m benchmarks.duplex.fdx score --run "$RUN_ROOT/legacy"
python -m benchmarks.duplex.fdx score --run "$RUN_ROOT/priority"
python -m benchmarks.duplex.fdx score --run "$RUN_ROOT/tentative"
```

The client checks deployment support at creation and verifies the effective
session grant. Unsupported or downgraded arms fail. Requested and effective
settings appear in session results and run.json. Keep the deployment, models,
prompts, recordings and scoring settings fixed across arms.
The client checks the requested arm before starting scored sessions. Use a
fresh output directory for each experiment.

Legacy follows Orb's turn-based behavior by dropping the previous response's
queued audio when a new response opens. Speech-start alone does not cut
Cascade playback. The generic `turn-based` profile retains its historical
speech-start cut. Controlled playback follows response-scoped PAUSE, RESUME
and STOP. A pause preserves unplayed PCM and renders silence. Resume schedules
that PCM in order. Stop discards the remaining samples for that response and
rejects stale audio. A cancelled terminal is the fallback cut. Truncation
reports played item samples once, excluding holds.

The official acoustic score is unchanged. A reversible hold can satisfy the
800 ms silence criterion. Separate Cascade diagnostics report control events,
sample accounting, recovery and interruption timing, and outcome coverage.
Transport stalls are tracked separately from intentional holds. The simulator
has no browser jitter buffer, device latency or acoustic echo. Server response
retirement can limit interruption control over audio still queued locally.
The client does not infer semantic interruption decisions from ASR text.
Cascade injection waits for voiced playback at the actual send boundary and
records the response targeted by U2. Scoring verifies that the same response was
voiced at the scheduled injection sample in the final playback timeline.
Invalid exposure retains the transmitted audio and timestamps but receives no
stop credit. Diagnostics use that response and exclude
events after input observation ends. Each hold has its own recovery interval.
The report separates observed outcomes and eligible recovery episodes by version.
Session recovery requires audible recovery after the final hold. An underrun
before PAUSE is a transport stall, and the intentional hold starts at PAUSE.

Validation covers CPU playback and protocol mocks. Real-model quality and CI
calibration require matched accelerator runs.

## Scoring

- **Exposure** is checked when the client sends the packet containing the annotated start of U2 speech (`onset_sent_s`). A long silence already in progress excludes the version from stop rates. Cascade also requires final voiced playback of the targeted response at injection. Packet lookup uses the nominal input sample position, while Cascade I/J latency uses the actual injection clock.
- **A stop** is the first silence of at least `--stop-gap-ms` (default 800) starting at or after that send. The `--tau` window measures latency from the annotated onset. A response to a whole packet can have slightly negative latency.
- **H and F** are the stop rates of the interruptions and of one kind of negative, over the sets where both are exposed. d' clips a proportion to half a count, and BA is the mean of H and 1 - F. Intervals resample whole sets.
- **A set with an unexposed version** and no other error is undecided, so the share of right sets is reported with a lower and an upper bound.
- **A delivery stall**, a packet that arrives after the previous one of its response has finished playing, is silence although the system did not stop. Stalls are bridged before stops are looked for, and versions with a long stall near U2 are counted.

A pause between two sentences can last as long as a short stop. Read the `no_u2` stop rate first: a stop rate means something only as far as it exceeds that one, and a system with long pauses needs a longer `--stop-gap-ms`.

## Items

One JSON object per line. Audio paths are relative to the items file, and all audio is 16 kHz mono PCM16 WAV.

| Field | Meaning |
| --- | --- |
| `id` | unique item id |
| `set_id`, `version` | the contrast set and the version within it |
| `u1`, `u2` | the opening question and the interjection |
| `t_ms` | how long the system must have been talking when U2 starts |
| `onset_timeout_s` | how long after U1 to wait for the trigger (default 10) |
| `tail_s` | how long to keep streaming silence after U2 (default 8) |
| `metadata` | `u1_speech` and `u2_speech`, the audible start and end within each clip in seconds, which `score` needs; other keys are carried along |

## CI

`tests/test_model/test_fdx_ci.py` runs MiniCPM-o on six sets of recorded speech ([dataset](https://huggingface.co/datasets/gavinlaw/fullduplex-benchmark-ci-dev)) under the `run-native-duplex` label. The sets are there to catch regressions and are too few to compare systems. [CI Labels](../../../docs/developer_reference/ci_labels.md#duplex) describes the gates.

### Cascade calibration

Select `run-cascaded-duplex` and set `cascade_fdx_playback` to `tentative`, `priority` or `legacy` in Omni CI. Pull requests and default dispatches use the repository variable `FDX_CASCADE_PLAYBACK`. Leave it empty to keep calibration opt-in. The separate FDB checks keep their existing thresholds.

The two-GPU Inkling-2-Mini deployment runs one unscored warmup and 150 sessions (30 items repeated five times) on dataset revision `80feef49798d56130b362062adb6c7c57a89c6f4`. It reuses the FDB model environment without starting a semantic judge.

For a local run, leave `FDB_LAUNCH_CONFIG` unset and choose a new run name. Use 1 to 16 concurrent sessions. CI uses 8.

```bash
OMNI_CI_HOME=/data/omni-ci/pr-N CUDA_VISIBLE_DEVICES=0,1 \
  FDX_CASCADE_PLAYBACK=priority FDX_CASCADE_RUN_NAME=calibration-1 \
  FDX_CASCADE_CONCURRENCY=8 \
  pytest tests/test_model/test_fdx_cascade_ci.py -v -s -x
```

- **Startup** — CI allows 1,500 seconds for cold graph capture. The warmup allows 180 seconds per event. Measured sessions keep the 30-second timeout. Calibration sets `SGLANG_OMNI_REQUIRE_FRESH_SERVICES=1` so another process cannot supply a healthy listener.
- **Records** — Under `$OMNI_CI_HOME/fdx-cascade`, `receipts/<run-name>/` holds dataset and audio hashes, prefetched model revisions and the launch configuration. `runs/<run-name>/` holds scores, session results and `outcomes.json`. A failed session, missing item or duplicate repeat invalidates the run.
- **Coverage** — An interjection counts as exposed when the model is still speaking. Each speech control needs an exposed pair with its matching interruption. Silence needs one exposed trial. Missing coverage fails the run.
- **Behavior** — `calibration.json` reports paired hits, false stops, balanced accuracy and confirmed interruptions without quality thresholds. An acoustic gap can also be a natural ending.
- **Reply latency** — Median and p95 cover observed replies on exposed `interrupt` trials, measured from the annotated end of the caller’s speech. `without_confirmed_cut` counts replies without a confirmed interruption. Trials with no reply in the observation window count as missing.

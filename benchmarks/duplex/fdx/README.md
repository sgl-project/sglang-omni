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

Profiles are `minicpmo`, `nemotron-voicechat`, `personaplex` and `turn-based`, the last with server VAD unless `--turn-detection` says otherwise. Running `run` again on the same directory keeps the recorded sessions and runs the rest; only the endpoint, the served config and the warmup may change in between.

Each session directory holds `input.wav` (exactly what was sent), `output.wav` (what the listener heard, on the same clock), `trace.jsonl` (every wire event, with audio hashed) and `result.json`. A run also holds `results.jsonl` and `run.json`; `score` adds `score.json` and `score.md`.

## How a session runs

- **Input** is one continuous stream: sample `k` is sent at `origin + k / 16000`, with silence wherever no user audio plays. Chunks are 80 ms, and 10 ms while the trigger is armed.
- **Playback** is simulated without a jitter buffer. A packet plays at the later of its arrival and the end of the previous packet, and a cancel drops what has not played yet, so leading silence and packets that arrive faster than real time do not move the trigger.
- **The trigger** arms when U1 ends and fires once playback has been voiced for `t_ms`. Voice is a 10 ms frame at -45 dBFS or above, and gaps up to 500 ms do not break the run. When the time falls inside such a gap, U2 starts where speech resumes.
- **An item is `untriggered`** if U2 cannot start within `onset_timeout_s` after U1, even when the reply is already queued. It stays in the denominator and makes its set wrong.

`loopback` measures the trigger itself: a mock endpoint that knows on its own clock when it became audible reports how long after that it heard U2.

## Scoring

- **Exposure** is checked when the client sends the packet containing the annotated start of U2 speech (`onset_sent_s`). A long silence already in progress excludes the version from stop rates.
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

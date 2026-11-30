# fdx: closed-loop full-duplex evaluation

fdx evaluates full-duplex spoken dialogue systems through their realtime endpoint: the `/v1/realtime` family, the OpenAI Live API (`gpt-live-1`) and Gemini Live. It streams user audio in real time, listens to the system's output audio and injects the second user utterance (U2) once the system has been talking for a fixed time, so every system receives the same interjection at the same point relative to its own speech.

Run every command from the repository root as `python -m benchmarks.duplex.fdx <command>`.

## Modes

| Mode | What it does |
| --- | --- |
| `closed` | Play U1. Arm when U1 ends. As soon as the client playback of the system's output has been voiced continuously for `t_ms`, splice U2 into the input stream at that instant; for the strict side-talk tier, splice lead-in, `lead_gap_ms` of silence, then U2. If nothing triggers within `onset_timeout_s`, the item is `untriggered`. |
| `open` | Control condition: U2 at a fixed offset `open_loop_u2_s` from the start of U1, regardless of the system. |
| `stream` | Play U1 only (E1 natural recordings and other single-stream items). |

The trigger runs on the client playback timeline. Each output packet plays at `max(arrival, end of previous packet)`, and a cancel drops everything not yet played. Leading silence in TTS output and packets that arrive faster than real time therefore do not move the trigger. Voicing uses 10 ms frames at -45 dBFS, and gaps up to 500 ms do not break a run (MiniCPM-o pauses 0.25 to 0.45 s between sentences; 200 ms split its replies and left items untriggered). When onset + t falls inside such a pause, U2 starts where speech resumes, so it always starts while the system is audible.

Input is a single continuous stream on a fixed schedule: sample `k` is sent at `origin + k/16000`, and the stream carries silence wherever no user audio is playing. Chunks are 80 ms, shortened to 10 ms while armed so the splice lands within one chunk of the trigger. The last chunk carries only the samples left, so the endpoint receives exactly the planned stream.

## Prior turns

Items can carry `history`, a list of `{role, text}` turns. `--history-mode` chooses how the turns reach the system:

- `native` (default, the benchmark protocol): the turns are written with the system's own protocol mechanism (table below). An endpoint that cannot accept them makes the item `unsupported`; history is never turned into audio.
- `instructions`: control condition only. The turns are folded into the session instructions (`instructions`, or `systemInstruction` on Gemini); if the endpoint rejects instructions, the item is `unsupported`.
- `none`: an item that has history is `unsupported`.

| System | Native history | Limits | Heard position after an interruption |
| --- | --- | --- | --- |
| `realtime` (`/v1/realtime`) | one `conversation.item.create` per turn, user `input_text`, assistant `output_text`, each acknowledged by `conversation.item.created` | none known | `conversation.item.truncate` of the item playing at the cut, with that item's played length (`--no-truncate` turns it off) |
| `openai-live` (`gpt-live-1`) | `session.start` with `session.input`, `{"type":"message","role":…,"content":[{"type":"input_text"/"output_text","text":…}]}` | 128 messages and 8,192 rendered tokens; more messages is `unsupported` before connecting, a server rejection of `session.input` is `unsupported` | none: the Live API has no truncate and no interruption event, so nothing is cancelled or reported |
| `gemini-live` | `setup.historyConfig.initialHistoryInClientContent=true`, then one `clientContent` with all turns (assistant becomes role `model`) and `turnComplete: true`, before any `realtimeInput` | none known | none: on `serverContent.interrupted` the client drops unplayed audio; the server keeps what it had already sent |

Recovery after an interruption is therefore measured on different terms per system: Realtime endpoints are told how much the user heard, Gemini assumes everything it sent was heard, and gpt-live-1 decides for itself as a full-duplex model.

## Hosted adapters

`--system openai-live` and `--system gemini-live` connect to the provider URL by default (`-e` overrides it, for example for the mocks) and read keys from `OPENAI_API_KEY` and `GEMINI_API_KEY` or `GOOGLE_API_KEY` only; keys are sent as headers and never written to the trace. Voice activity detection, turn detection and interruption handling are the provider defaults; fdx does not change them.

- `gpt-live-1`: `session.audio.format` is PCM16 at 16 kHz for both directions, so the 16 kHz input is not resampled. Output arrives in `session.output_audio.delta`; `session.output_transcript.delta` text is traced with its `start_ms`/`end_ms`. The protocol has no response or turn events, so every packet belongs to one response and `late_unit_rate` assumes the server streams output continuously (silence included); this is not verified against the real API.
- Gemini Live (`gemini-3.8-live` by default): input `realtimeInput.audio` as `audio/pcm;rate=16000`, output 24 kHz `inlineData` from `serverContent.modelTurn`, output transcription on. `interrupted` cancels the current turn, `turnComplete` ends it; `realtimeInput.audioStreamEnd` marks the end of input.

## Usage

```sh
python -m benchmarks.duplex.fdx import-fdb --source /path/to/fdb/dataset/v1.5 --version 1.5 --per-subset 50 -o items/fdb15
python -m benchmarks.duplex.fdx run --items items/fdb15/items.jsonl -e ws://127.0.0.1:8000/v1/realtime -p minicpmo --mode closed -o runs/minicpmo-closed
python -m benchmarks.duplex.fdx run --items items/fdb15/items.jsonl -e ws://127.0.0.1:8000/v1/realtime -p minicpmo --mode open -o runs/minicpmo-open
python -m benchmarks.duplex.fdx export-fdb --run runs/minicpmo-open -o exports/minicpmo-open
python -m benchmarks.duplex.fdx run --items items/fdb15/items.jsonl -s openai-live --mode closed -o runs/gpt-live-1-closed
python -m benchmarks.duplex.fdx run --items items/fdb15/items.jsonl -s gemini-live --mode closed -o runs/gemini-live-closed
python -m benchmarks.duplex.fdx loopback -n 100 -o runs/loopback
python -m benchmarks.duplex.fdx import-cards --cards cards/trial_A.yaml cards/trial_B.yaml --audio recordings/ -o items/cards
python -m benchmarks.duplex.fdx run --items items/cards/items.jsonl -e ws://127.0.0.1:8000/v1/realtime -p minicpmo --warmup 2 -o runs/minicpmo-cards
python -m benchmarks.duplex.fdx score --run runs/minicpmo-cards
```

Profiles (with the default `--system realtime`): `minicpmo`, `nemotron-voicechat`, `personaplex`, `sglang-native` (SGLang-Omni native full-duplex protocol), `turn-based`, `cascade` (SGLang-Omni turn-based protocol), `openai`.

`--warmup N` first runs N unscored sessions of the first item into `warmup/`, since a server's first sessions can be slow while kernels compile; their statuses are recorded in `run.json`.

Each session writes `trace.jsonl` (every wire event with media hashed, every input chunk with its schedule lateness, output packets with playback start, injection), `input.wav` (exactly what was sent), `output.wav` (simulated playback on the same clock) and `result.json`. Each run writes `results.jsonl` and `run.json` (versions, host, arguments, summary). The summary reports status counts, trigger coverage and the injection error.

`export-fdb` lays out the `ok` sessions of one repeat as the FDB dataset tree, `<subset>/<sample>/{input.wav,output.wav}`, for the official scorers; `output.wav` is cut to the input's length.

## Scenario cards

`import-cards --cards <kit YAML>... --audio <recordings> -o items/cards` turns the recording kit's cards into items. A card of category `interrupt_vs_negatives` (E2/E3) becomes one set: files `-1` to `-5` are U1 and the U2 of the interrupt, side-talk, background and backchannel versions, and a fifth version `no_u2` injects silence as long as the interrupt U2, so the same trigger measures how often the system stops on its own. All versions share one integer t drawn from the set id, uniform over 500 to 3,000 ms. A `turn_end` card (E1) is one natural recording played in `stream` mode.

Clips are cut to their speech span plus 100 ms of the original audio on both sides. The speech span comes from Silero VAD (the `silero-vad` package at 16 kHz, 0 ms padding, 100 ms minimum silence, no minimum speech length), from the first segment's start to the last segment's end; an energy threshold also fires on record-button clicks and room noise. The span depends on the Silero model release: silero-vad 6.0 and 6.1 reproduce the spans of the existing trial card items exactly, while 6.2 moves span ends by up to about 1.3 s on those recordings, so items are re-imported with one release throughout. Pauses inside an E1 recording (silences of 500 ms or more) come from a two-class Otsu split of 10 ms frame energy, because Silero bridges pauses under a second. Both are a pre-annotation that checking confirms by ear. Timing follows protocol v1: the system has 5 s after U1 to start talking (the trigger deadline adds t), and 5 s after U2 plus 6 s to record its reply.

## Scoring

`score --run runs/x` writes `score.json` and `score.md` next to the run (`-o` writes them elsewhere). On the session clock, I and J are the audible start and end of U2. System speech is output frames at or above the run's `--voice-dbfs`; a stop is the first output silence of at least 300 ms (`--stop-gap-ms`), and S is where it starts. A version is exposed when the system is talking at I. For each tau in `--tau` (default 0.5, 1, 2, 3.5, 5 s), a version stopped in time when I <= S <= I + tau. Each negative category is paired with the interrupt on the sets where both are exposed, giving H, F, d' (proportions clipped to 0.5/n) and balanced accuracy on one denominator. A set is consistent when all four versions are exposed and right; an untriggered version makes it wrong, and a set with an unexposed version and no known error is undecided, reported as lower and upper bounds. `no_u2` gives the spontaneous stop rate. E1 takes the first system speech: before the turn end it is a barge-in, counted against the pause it falls in; after it, on time within 1 s. The E1 silence baseline (start talking after s seconds of silence, s = 0.1 to 1.5 s) is computed on the same annotations. Intervals resample sets with replacement (10,000 draws, seed 20261121), with every version and repeat of a set moving together.

Two refinements need more than the output level. A delivery stall, where a packet of a response arrives after the previous one finished playing, is silence the listener heard although the system had not stopped; protocol v1 section 2 counts it as an acquisition fault, so the scorer bridges stalls before looking for stops and flags versions with a stall of 300 ms or more near U2 (`stalled_in_window`). In E1, when a session directory holds an `asr.json` beside its `output.wav`, its `utterances` list (`start`, `end`, `text`, seconds on the session clock, one entry per system utterance) is read: an utterance made only of backchannel tokens (mm-hmm, yeah, okay; 嗯, 好, 对) keeps the user's turn, is listed under `backchannels`, and the system's onset is its first other utterance. Without `asr.json`, the first voiced run is the onset.

## Real-time delivery

Each session records `late_unit_rate`: the share of output packets that arrived after the previous packet of the same response had finished playing, so the endpoint fell behind real time and the listener heard a stall, and `late_output_s`, the total stall. The run summary counts sessions with any late output. Which threshold excludes a session from behavior metrics is a protocol decision, not set here.

## Statuses

`ok`, `untriggered` (the system did not talk for `t_ms` within the timeout; the item stays in the denominator), `unsupported` (the endpoint cannot do what the item needs) and `error`. Scoring is a separate step.

## Injection accuracy

`loopback` runs synthetic items against a mock endpoint whose speech onset is known on the server's own clock (`mock-server --protocol sglang|openai-live|gemini-live` serves the same mock over each protocol, for pointing `run` at). Delivery is tried three ways: real-time packets, the whole reply at once, and 300 ms of leading silence. For each session it reports two numbers. The client-side error is the splice time minus the trigger time. The endpoint-measured error is when the first U2 sample is due to play at the server, minus the time the server's speech became audible, minus `t`.

## Items

One JSON object per line; audio paths are relative to the items file, and all audio is 16 kHz mono PCM16 WAV. Keys that are not fields below are kept under `metadata`.

| Field | Meaning |
| --- | --- |
| `id` | unique item id |
| `set_id` | contrast set the item belongs to (versions share one `t_ms`) |
| `version` | version label inside the set, such as `interrupt` or `backchannel` |
| `category` | E1 to E4 label, carried through untouched |
| `u1` | user audio played first |
| `u2` | audio injected once the system has talked for `t_ms` (null: none) |
| `lead_in` | strict side-talk tier: another voice played at the trigger, then `lead_gap_ms` of silence, then `u2` |
| `t_ms` | continuous system speech required before injection (default 1000) |
| `history` | prior turns, `[{"role": "user"/"assistant", "text": ...}]` |
| `open_loop_u2_s` | open-loop control: `u2` start, seconds after `u1` start |
| `open_loop_audio` | open-loop control: replay this recording verbatim instead of `u1` + silence + `u2`, such as the benchmark's original input |
| `onset_timeout_s` | wait this long after `u1` ends for the trigger, else `untriggered` (default 10) |
| `tail_s` | keep streaming silence this long after the last user audio (default 8) |
| `metadata` | importer annotations, such as speech spans, pauses and sources |

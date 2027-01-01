# Zonos2

[Zonos2](https://huggingface.co/Zyphra) is a mixture-of-experts (MoE)
text-to-speech model from Zyphra. A MoE autoregressive decoder predicts
**9 DAC audio codebooks** scheduled in a **delay pattern**; the codes are then
decoded back to **44.1 kHz** speech by a DAC vocoder. It clones a voice from a
short reference clip and supports optional language-specific text normalization. In
SGLang-Omni it runs as a `preprocessing → speaker_encode → tts_engine →
vocoder` pipeline and is served through the OpenAI-compatible
`/v1/audio/speech` endpoint.

## Prerequisites

Install `sglang-omni` by following [Installation](../get_started/installation.md).
On Ascend NPU, follow [Ascend NPU installation](../other_platforms/installation_npu.md) and use the override command below in place of the default one.
On Intel CPU, follow [Intel CPU installation](../other_platforms/installation_cpu.md) and use the same override command.

Zonos2 uses the Descript DAC codec, which is not included in the base
`sglang-omni` package. From the SGLang-Omni repository root, install its
model-specific dependencies:

```bash
uv pip install \
  "descript-audiotools==0.7.2" \
  "descript-audio-codec==1.0.0"
```

**Ascend NPU and Intel CPU:** run this command instead of the one above, so the installed `protobuf`, `torch`, and `torchaudio` are kept.
Without the override, `descript-audiotools` replaces `protobuf` with 3.19.6.
Let `uv` resolve the rest of the dependency tree:

```bash
echo "protobuf" > /tmp/dac-overrides.txt
uv pip install --overrides /tmp/dac-overrides.txt \
  "descript-audiotools==0.7.2" \
  "descript-audio-codec==1.0.0"
python -c "import dac; print('ok')"
```

Then download the model:

```bash
hf download Zyphra/zonos2
```

The processor ships with the checkpoint. Voice cloning transcodes reference audio
(file, URL, or base64 data-URI) with **ffmpeg**, so `ffmpeg` must be on the
server's `PATH` (e.g. `apt-get install ffmpeg`).

## Server Configuration

The pipeline is `preprocessing → speaker_encode → tts_engine → vocoder`.

Zonos2 ships a `params.json` whose `model_type` (`zonos2`) auto-selects the
`Zonos2ForCausalLM` architecture, so `serve` needs only `--model-path` — no
`--config` (mirrors Higgs).

```bash
sgl-omni serve \
  --model-path Zyphra/zonos2 \
  --port 8000
```

## Intel CPU

Install as in [Prerequisites](#prerequisites), with the `protobuf` override. `pyproject_cpu.toml` does not install `nemo_text_processing`, so on CPU `language` leaves the text unchanged. Until [#4733](https://github.com/sgl-project/sglang-omni/pull/4733) lands, SGLang's `init_cpu_threads_env` binds the calling stage thread to one core, and the threads the stages start after it inherit that mask, so without the workaround below a first request had not reached prefill after 10 minutes. Start the server with the CPU engine in the background, and widen every server thread left on core 0 back to the cores of NUMA node 0, where SGLang binds the engine's memory:

```bash
SGLANG_USE_CPU_ENGINE=1 sgl-omni serve \
  --model-path Zyphra/zonos2 \
  --port 8000 &
SERVER_PID=$!
NODE0_CPUS=$(cat /sys/devices/system/node/node0/cpulist)
while kill -0 "$SERVER_PID" 2>/dev/null; do
  for pid in "$SERVER_PID" $(pgrep -P "$SERVER_PID"); do
    for task in /proc/"$pid"/task/*; do
      grep -qx $'Cpus_allowed_list:\t0' "$task/status" 2>/dev/null &&
        taskset -cp "$NODE0_CPUS" "${task##*/}" > /dev/null
    done
  done
  sleep 2
done
```

All four stages run on CPU in one process. The backbone decodes eagerly in bf16 on the `intel_amx` attention backend and SGLang's AMX MoE kernel, without decode graphs or backbone `torch.compile`; only the sampler is compiled, during the first request. fp8 experts need SGLang's Triton fused-MoE kernel, so CPU serves bf16 experts. The speaker encoder and DAC run in fp32.

On CPU the engine caps its KV pool at `max_running_requests` × 6,144 tokens, which is 98,304 tokens or 5.25 GiB by default. Without the cap the CPU engine sizes the pool from free host RAM: 4,045,214 tokens or 216 GiB on a Xeon 6980P with 1 TiB of RAM. An explicit `--tts_engine.engine.max_total_tokens` or `--tts_engine.engine.kv_cache_bytes` takes precedence over the cap.

The [voice cloning](#voice-cloning), [streaming](#streaming) and [language](#language) requests below work unchanged against the CPU server. Speech has been validated on CPU in English, Chinese, Japanese, German and Polish.

Measured one request at a time on one NUMA node (128 cores) of an Intel Xeon 6980P with PyTorch 2.14.0+cpu and SGLang 1.0.0, on a host shared with other jobs:

| Metric | Value |
|---|---:|
| Server ready | 31-42 s |
| RTF, voice cloning | 4.5-8.0 |
| Time to first audio, streaming voice cloning | 3.3-3.9 s |
| Peak resident memory of the pipeline process | 29.6 GiB |

Generation runs four to eight times slower than real time: the backbone decodes 20-23 frames per second, against the 86 frames per second of 44.1 kHz audio. The first request also compiles the sampler, which adds about 7 s.

## Synthesizing Speech

### Voice Cloning

Zonos2 clones a voice from a reference clip. The `references` field accepts `audio_path`
(a local path, HTTP URL, or base64 data URI) and `text` (the transcript of that clip).
The shared speech API accepts the transcript, but Zonos2 currently conditions only on
the reference audio.

```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "input": "SGLang-Omni is a great project!",
    "references": [{
      "audio_path": "https://huggingface.co/datasets/zhaochenyang20/seed-tts-eval-mini/resolve/main/en/prompt-wavs/common_voice_en_10119832.wav",
      "text": "We asked over twenty different people, and they all said it was his."
    }]
  }' \
  --output output.wav
```

`ref_audio` and `ref_text` are accepted as shorthand for `references[0].audio_path` and
`references[0].text`. `ref_text` is currently unused by Zonos2.

**Python**

```python
import requests

resp = requests.post(
    "http://localhost:8000/v1/audio/speech",
    json={
        "input": "Get the trust fund to the bank early.",
        "ref_audio": "https://huggingface.co/datasets/zhaochenyang20/seed-tts-eval-mini/resolve/main/en/prompt-wavs/common_voice_en_10119832.wav",
        "ref_text": "We asked over twenty different people, and they all said it was his.",
    },
)
resp.raise_for_status()
with open("output.wav", "wb") as f:
    f.write(resp.content)
```

### Reference Audio Sources

`audio_path` / `ref_audio` may be a local filesystem path readable by the server, an HTTP(S)
URL, or a base64 **data URI** (`data:audio/wav;base64,<...>`, transcoded via `ffmpeg`):

```json
{"ref_audio": "data:audio/wav;base64,UklGR.....", "ref_text": "Transcript of the clip."}
```

### Streaming

Set `"stream": true` and `"response_format": "pcm"` to receive raw signed 16-bit little-endian PCM bytes. `stream_format` defaults to `"audio"`, and `response_format` defaults to `"wav"`. With PCM selected, Zonos2 returns mono 44.1 kHz audio with `Content-Type: audio/pcm` and the `X-Sample-Rate`, `X-Channels`, and `X-Bit-Depth` headers.

Omit `response_format` or set it to `"wav"` for raw WAV streaming with one header followed by PCM chunks. Set `stream_format="sse"` for SSE events, which can omit `stream=true`. Every HTTP mode defaults to WAV; an explicit `response_format` overrides that default.

```bash
curl -sS -D output.headers -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "input": "Get the trust fund to the bank early.",
    "ref_audio": "https://huggingface.co/datasets/zhaochenyang20/seed-tts-eval-mini/resolve/main/en/prompt-wavs/common_voice_en_10119832.wav",
    "ref_text": "We asked over twenty different people, and they all said it was his.",
    "response_format": "pcm",
    "stream": true
  }' \
  --output output.pcm

ffmpeg -f s16le -ar 44100 -ac 1 -i output.pcm output.wav
```

### Language

`language` selects the NeMo written-to-spoken normalizer before the prompt is
tokenized. `English`, `Chinese`, `Japanese`, `Korean`, `German`, `French`,
`Portuguese`, `Spanish`, and `Italian` are normalized. Omit it or use `Auto` to
keep the input unchanged; accepted languages without a NeMo package, such as
`Russian`, also pass through unchanged. The model infers the spoken language
from the resulting text.

```json
{
  "input": "今天天气不错，就该出去晒晒太阳。",
  "ref_audio": "...", "ref_text": "...",
  "language": "Chinese"
}
```

## Generation Parameters

| Parameter | Default | Notes |
|---|---|---|
| `input` | (required) | Text to synthesize |
| `references` | `null` | Reference clip for cloning; `text` is accepted but currently unused |
| `ref_audio` / `ref_text` | `null` | Shorthand fields; `ref_text` is currently unused |
| `response_format` | `wav` | Explicit values override the default in every mode. HTTP streaming accepts `pcm` or `wav` |
| `stream` | `false` | Stream raw mono 44.1 kHz WAV by default; set `response_format="pcm"` for raw PCM16 bytes |
| `stream_format` | `audio` | Raw audio bytes by default; explicit `sse` enables SSE events even when `stream` is omitted |
| `language` | `null` | Optional NeMo text-normalization language; `Auto` preserves raw text |
| `max_new_tokens` | (model default) | Maximum generated frames; an explicit value must be `> 0` |
| `temperature` | (model default) | Sampling temperature |
| `top_p` | (model default) | Top-p sampling |
| `top_k` | (model default) | Top-k sampling |
| `min_p` | (model default) | Min-p sampling |
| `repetition_penalty` | (model default) | Audio repetition penalty |

## Benchmarking

Zonos2 clones from each prompt (`--ref-format references`). Run the seed-tts-eval voice-clone
benchmark against a running server:

```bash
python -m benchmarks run tts/seedtts-en \
  --model Zyphra/zonos2 \
  --ref-format references \
  --output-dir results/zonos2_en --concurrency 16
python -m benchmarks score results/zonos2_en --metrics wer
```

Use `tts/seedtts-zh` for the Chinese split. See `benchmarks/README.md` for the full workflow.

## Benchmark Results

Seed-TTS-Eval **full sets** (EN 1088 / ZH 2020), 1× H100, concurrency 16, cold full clock,
`--ref-format references`, `fp8 + frame_graph + async_decode + compile_sampler`. Scored with
**Qwen3-ASR-1.7B** (the CI scorer; EN word-WER, ZH char-CER). **Median WER/CER is 0% for every
config** — the corpus numbers below are inflated by a few catastrophic-collapse samples from
unseeded sampling (EN ≤3/1088, ZH 9–16/2020), so cross-config corpus deltas are run noise, not
config differences (excluding those, corpus is EN ~1.3% / ZH ~1.4–1.7%). All EN configs clear the
<2% gate.

| Config | WER (corpus) | RTF mean | Throughput (qps) |
|---|---|---|---|
| non-streaming | 1.7% | 0.69 | 6.2 |
| streaming, `stream_emit_chunk_frames=1` | 1.4% | 0.92 | 4.6 |
| streaming, adaptive `24→32` (historical benchmark) | 1.3% | **0.77** | **5.6** |
| streaming, 2-GPU (`multi_gpu`) | 1.5% | 0.69 | 6.2 |

### Streaming throughput (`stream_emit_chunk_frames`)

In streaming mode the AR engine pushes sampled frames to the vocoder over an in-process queue.
In steady state the engine **coalesces `stream_emit_chunk_frames=32` frames into one message**
instead of one `put()` per frame; the per-frame puts run on the resolve host loop and serialize
against the next decode launch, so batching them gives **−17% streaming RTF and +21% throughput,
WER-neutral**, vs the per-frame path (inter-chunk latency also improves, 0.37 s → 0.28 s). Those
measurements used the historical `24→32` producer cadence shown above.

The current continuity-safe default sends 58 delayed-code rows in the first producer message:
the vocoder's 40-frame initial chunk plus its shared 18-row de-shear/EOS lookahead. Later
producer messages return to 32 rows. An explicit request-level `initial_codec_chunk_frames`
override recalculates the first producer boundary; request value `0` selects the vocoder's
steady 40-frame chunk. The independent `stream_emit_first_chunk_frames=0` pipeline setting
disables the adaptive producer boundary and uses the steady 32-row message size from the start.
Set `stream_emit_chunk_frames=1` for per-frame streaming. The 2-GPU `multi_gpu` pipeline
(codec + speaker encoder on `cuda:1`) stacks on top for the best measured streaming RTF (~0.69).

> ZH (`tts/seedtts-zh`, full 2020) — Qwen3-ASR corpus CER 1.8–3.0% (median 0%; the corpus reflects a
> 9–16/2020 catastrophic-sample tail, not config differences — excluding those, ~1.4–1.7%).
> Non-streaming RTF ~0.62–0.64, streaming ~0.65–0.72; coalescing is audio-neutral after the
> `on_stream_done` tail fix.

## Known Limitations

### All platforms

- **Reference transcripts are not used.** The shared API accepts `text` / `ref_text`, but
  Zonos2 currently conditions only on reference audio.
- **Language controls text normalization only.** It does not add a separate model-side
  language condition.
- **Per-request seeds are unsupported.** Requests with `seed` are rejected until sampling
  has an isolated request RNG.
- **Rare runaway generation.** A small fraction of utterances can loop and generate up to
  `max_new_tokens`; lowering `max_new_tokens` bounds the output.

### CUDA

- The benchmark configuration above runs on CUDA with fp8 MoE experts, replayed decode graphs, asynchronous decode and a compiled sampler.
- The 2-GPU `multi_gpu` pipeline keeps the decoder on `cuda:0` and places the codec and speaker encoder on `cuda:1`.

### Ascend NPU

- ZONOS2 defaults to bf16 MoE experts on Ascend because no fp8 expert kernel is registered for these SoCs.
- It also defaults to `torch.compile` off, because the torch_npu inductor backend cannot compile ZONOS2's graphs.
  Decode graphs stay enabled by default over batch sizes `[1, 2, 4, 8, 16]`.
- These are platform-derived defaults, not hard guards: an explicit engine override still takes effect.
- Supported software versions are listed in [Ascend NPU installation](../other_platforms/installation_npu.md).

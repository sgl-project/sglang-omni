# Zonos3

Zyphra's Zonos3 models generate **44.1 kHz** speech through the OpenAI-compatible `/v1/audio/speech` API, with a default voice or a voice cloned from reference audio.

| Model | Serves | GPUs |
|---|---|---|
| [ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini) | Speech synthesis and voice cloning | One GPU |
| [ZONOS3-Small](https://huggingface.co/Zyphra/ZONOS3-Small) | Speech and sound generation, transcription, translation and audio chat | Two H100s or one H200 for BF16 inference |

The quick start below uses Mini. For Small, see [ZONOS3-Small](#zonos3-small).

Both models also serve speech on Intel Xeon CPUs without a GPU; see [Intel CPU](#intel-cpu).

## Quick start for ZONOS3-Mini

<a id="installation"></a>

### Installation requirements

Follow the [CUDA installation guide](../get_started/installation.md), using a checkout that includes Zonos3 support. No additional model-specific dependencies are required. Make sure the server can download the model and authenticate with Hugging Face if needed.

<a id="launch-the-server"></a>

### Start the server and check readiness

```bash
sgl-omni serve \
  --model-path Zyphra/ZONOS3-Mini \
  --port 8000
```

In another terminal, check readiness after the weights load:

```bash
curl -fS http://localhost:8000/health
```

Continue when this returns HTTP 200 with `"status": "healthy"`. During startup it may return HTTP 503 or refuse the connection; check the server logs and retry once initialization finishes.

<a id="synthesizing-speech"></a>

### Generate output.wav with the default voice

No reference audio is required. Send text to the running server:

```bash
curl -fS -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "input": "SGLang-Omni is a great project!"
  }' \
  --output output.wav
```

The response is a complete WAV file containing 44.1 kHz mono speech. Open `output.wav` in an audio player.

## Voice cloning

Add `references` to the same request to use a reference voice. **No transcript is needed.** ZONOS3-Mini accepts at most one reference clip, at least **0.5 seconds** long. By default, clips longer than **60 seconds** are truncated to their first 60 seconds.

```json
{
  "input": "SGLang-Omni is a great project!",
  "references": [{
    "audio_path": "https://huggingface.co/datasets/zhaochenyang20/seed-tts-eval-mini/resolve/main/en/prompt-wavs/common_voice_en_10119832.wav"
  }]
}
```

For reference formats and the `ref_audio` shorthand, see [Voice Cloning](../basic_usage/tts.md#voice-cloning); for server-visible local paths and remote URL access, see [media access rules](../basic_usage/tts.md#start-a-tts-server).

## Streaming

Add `"stream": true` and `"response_format": "pcm"` to either request above to receive audio while generation is still running.

Use the shared [streaming examples](../basic_usage/tts.md#raw-wav-and-pcm) or [Python streaming client](../basic_usage/tts.md#python-streaming-client) with the request fields above. Zonos3 outputs **44.1 kHz, signed 16-bit little-endian mono PCM**. The Python client reads the sample rate from the response headers and supports this format.

Streaming PCM can differ from non-streaming WAV even with the same seed. On Mini the first chunk targets 0.8 s of playback. Time to first audio depends on the server load.

<a id="generation-parameters"></a>

## ZONOS3-Mini options

Add these fields to the JSON request as needed:

| Parameter | Default | Usage |
|---|---|---|
| `max_new_tokens` | `2048` | Positive generation budget in **delay-pattern rows**, not text tokens or seconds. |
| `temperature` | `0.75` | Nonnegative; `0` selects greedy decoding. |
| `top_k` | `80` | Top-k sampling; integer from `1` to `4098`. |
| `top_p` | `0.69` | Applied after top-k; must be in `(0, 1]`. |
| `seed` | unset | Integer sampling seed; omitted requests draw a random seed. |
| `repetition_penalty` | `2.4` | Must be at least `1.0`; `1.0` disables the penalty. |

Text, reference audio, and the generation budget must fit the server's default 8192-row context window. The generation budget is an upper limit, not a requested audio duration. Shared fields are documented in [Request Parameters](../basic_usage/tts.md#request-parameters).

## ZONOS3-Small

```bash
CUDA_VISIBLE_DEVICES=0,1 sgl-omni serve --model-path Zyphra/ZONOS3-Small --port 8000
```

The released checkpoint stores expert weights in NVFP4. SGLang-Omni expands them to BF16 during loading. Allow about 114 GiB for the weights alone, plus memory for the encoders, vocoder, CUDA graphs and runtime state. The command above exposes two GPUs. Check the [health endpoint](#start-the-server-and-check-readiness) before sending requests.

The server picks the GPU layout from the visible devices:

- **Two H100s:** the engine runs with tensor parallelism (TP=2) across both GPUs. Preprocessing runs on GPU 0 and the vocoder on GPU 1; pass `--preprocessing.gpu 1 --vocoder.gpu 0` to swap them.
- **One H200:** all three stages share GPU 0 (TP=1).
- To run on a single GPU with enough memory, expose only that device before starting the server. If you override tensor parallelism, set the engine device list and process placement together.

The [released Small checkpoint](https://huggingface.co/Zyphra/ZONOS3-Small/tree/42c2fedc4a5e3905054f16fa429c058b45470124) includes its own `autoencoder/`. For a local copy, point `--model-path` at the directory containing `lm/`, `autoencoder/` and `registries/`. Keep `wave_encoder.safetensors` beside `params.json` in `lm/zonos3/`. Older exports with a `serving/` directory and no bundled autoencoder also need access to the Mini autoencoder.

### Audio inputs

Send audio for voice cloning, transcription, translation, captioning and audio chat. Small uses the wave encoder named in `params.json` to encode each clip at its original amplitude. It produces 15 frames per second. Supplying `vq_codes` for these inputs returns a request error.

| Input | How Small uses the audio |
|---|---|
| Voice reference | Two wave encoder frames per prompt row (`refcomp_x_tts`) |
| Transcription, translation, captioning or audio chat | Four wave encoder frames per prompt row (`refcomp_x_asr`) |
| Earlier speech in `history` or a clip for `continue_audio` | Codec audio tokens. These spans also accept `vq_codes` |

### Speech synthesis

`/v1/audio/speech` works as for Mini, and `instructions` describes the voice or delivery. Small accepts several references. References that share a `speaker` number are clips of one voice, and a reference without `speaker` is speaker `k` for the `k`-th reference. Each clip counts up to 60 seconds and all references together up to 240 seconds.

Small defaults to audio temperature `1.2`, `top_k` `240` and `top_p` `0.8`. Keep these defaults when starting out. Greedy audio decoding (`temperature=0`) or a lower `top_p` can keep selecting silence until the budget runs out, especially without a reference voice.

Without `max_new_tokens`, the server estimates a budget from the text: 4 seconds plus 1 second per 5 characters (wide characters count as 3 and spaces as 0.5), 2 seconds per bracket tag and each pause up to 5 seconds, up to the server limit of 2048 rows. Set `max_new_tokens` for a longer budget.

`reference_cfg`, `instruction_cfg` and `tag_cfg` apply classifier-free guidance toward the voice references, the descriptions and instructions, and the expressive bracket tags. Each takes a scale in `[1, 5]`, where `1`, the default, is off. Each active scale uses one more engine slot. If the server cannot start a guidance pass in the same prefill as its request, the request continues without that guidance and the server logs it.

### Transcription, translation and audio chat

Text tasks return text through `/v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/chat/completions` and `/generate`. The shared [ASR](../basic_usage/asr.md), [audio translation](../basic_usage/audio_translations.md) and [omni](../basic_usage/omni.md) guides show the request formats.

```bash
curl -fS -X POST http://localhost:8000/v1/audio/transcriptions \
  -F model=Zyphra/ZONOS3-Small \
  -F file=@tests/data/query_to_cars.wav
```

If you launch from a local directory, use the model ID reported by `GET /v1/models` in place of `Zyphra/ZONOS3-Small`.

`/v1/audio/translations` translates into English. For another language, send the clip to `/v1/chat/completions` with `"stage_params": {"preprocessing": {"task": "translate", "target_language": "French"}}`.

`/v1/chat/completions` serves every task and defaults to `chat`. For audio chat, put the clip in an `input_audio` content part of the user message. For a task other than `chat` or `caption`, the last message carries the input text and its first `input_audio` part is the clip. Voice references go in `stage_params.preprocessing.references` as `{"data": <base64>, "media_type": "audio/wav", "text": <optional transcript>}`.

For an audio description, set `"stage_params": {"preprocessing": {"task": "caption"}}` and add a text part such as `{"type": "text", "text": "Describe the sounds and speech in this recording."}` after the audio part. With audio alone, the model can answer a question in the recording instead of describing what it hears.

With `"stream": true` and `"modalities": ["text", "audio"]`, text arrives as `delta.content` and audio as `delta.audio.data` chunks in the requested `audio.format` (`pcm` is 16-bit 44.1 kHz mono):

```bash
curl -N http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "stream": true, "modalities": ["text", "audio"], "audio": {"format": "pcm"},
  "messages": [{"role": "user", "content": "The council will reconvene at dawn."}],
  "stage_params": {"preprocessing": {"task": "tts", "descriptions": ["Deep, slow and authoritative"]}}
}'
```

Multi-speaker text marks each turn with `[speaker:k]`, and reference `k` is the voice of speaker `k`.

### Request options

Small-specific options go in `stage_params.preprocessing`:

| Option | Effect |
|---|---|
| `task` | `tts`, `generate` (sound from a description in `input`), `continue_audio` (continue `audio`, or generate unprompted), `asr`, `translate`, `chat`, `caption`, `continue_text`. Defaults to `tts` for text input and to `chat` for a list of chat messages |
| `descriptions` | Voice or style descriptions; `"Create a voice: ..."` designs a voice |
| `chunks` | Text arriving in pieces, each voiced as its own span; a chunk object may carry `ahead`, a preview of the words that follow |
| `turns` | One exchange per speaker turn: `[{"speaker": 1, "text": "..."}, ...]`, with one reference per speaker |
| `history`, `speaker` | Earlier turns (`speaker`, `text`, and optionally the turn's audio) and the target's speaker number |
| `pauses` | Read `[pause:<seconds>]` in the text as a pause (synthesis), or mark pauses in the transcript (transcription) |
| `audio`, `audio_chunks`, `transcripts`, `is_final` | The clip to transcribe, translate or continue; or audio arriving in pieces with the transcripts already produced |
| `instructions`, `speaker_labels`, `target_language` | Transcription instructions used as written, `[speaker:k]` labels, and the translation target |
| `messages` | Chat turns: user text and audio, and the assistant's earlier answers; text and clips keep their order |
| `top_logprobs` | `N` in `[1, 100]`: each text token of a non-streamed `/v1/chat/completions` response reports its log-probability and the `N` likeliest tokens at temperature 1, in `choices[0].logprobs.content` |
| `min_seconds` | `continue_audio` and `generate`: the audio cannot end before this length |
| `reference_cfg`, `instruction_cfg`, `tag_cfg` | `tts` guidance scales in `[1, 5]`; see [Speech synthesis](#speech-synthesis) |

### Text-only serving with a DFlash draft

A DFlash2 draft supports greedy text generation. The server downloads the pinned draft when you opt in:

```bash
sgl-omni serve --model-path Zyphra/ZONOS3-Small --port 8000 \
    --tts_engine.engine.speculative_algorithm DFLASH \
    --tts_engine.engine.speculative_draft_model_path wilsonzheng0327/ZONOS3-Small-dflash2
```

Speculative decoding is **off by default** because a drafted server serves only greedy text:

- **Supported:** `asr`, `translate`, `chat`, `caption` and `continue_text`, with audio input. Text tasks default to temperature 0.
- **Rejected with HTTP 400:** speech, sound, scripted text, guidance above 1, `top_logprobs` above 0 and text temperature above 0. There is no per-request fallback, so serve these from a separate server without a draft. A chat stream that has already sent its headers reports the error as an SSE event with `error.code` 400, followed by `[DONE]`.
- **Concurrency:** a drafted engine runs at most 4 requests at once on one H200, 12 on two H100s and 32 on two H200s. Further requests wait in the queue.
- **Answers:** greedy answers can differ slightly between ordinary and speculative decoding, as they already do across batch sizes.

On one H200, the default limit makes chat slower than no draft at 16 clients. On a dedicated H200, append both flags below to run up to 12 requests at once. This uses more GPU memory:

```bash
--tts_engine.gpu_memory_fraction 0.91 --tts_engine.engine.max_running_requests 12
```

See [ZONOS3-Small with a DFlash draft](#zonos3-small-with-a-dflash-draft) for throughput.

## Intel CPU

ZONOS3-Mini and ZONOS3-Small serve speech on an AMX-capable Intel Xeon CPU, using a checkout that includes Zonos3 Intel CPU support. CPUs without AMX have not been tested.

### Start the CPU server

Follow the [Intel CPU installation guide](../other_platforms/installation_cpu.md), including its [tcmalloc and Intel OpenMP preload](../other_platforms/installation_cpu.md#preload). Zonos3 needs no model-specific dependencies. Then start the server with the CPU engine:

```bash
SGLANG_USE_CPU_ENGINE=1 sgl-omni serve \
  --model-path Zyphra/ZONOS3-Mini \
  --port 8000
```

Check [readiness](#start-the-server-and-check-readiness) and send the same requests as on GPU: the [default voice](#generate-outputwav-with-the-default-voice), [voice cloning](#voice-cloning), [streaming](#streaming) and the [Mini options](#zonos3-mini-options) work unchanged. The response is a 44.1 kHz mono 16-bit WAV file, or PCM when streaming.

To download a checkpoint ahead of time, keep it outside the repository and pass the directory as `--model-path`:

```bash
hf download Zyphra/ZONOS3-Mini --local-dir /path/to/ZONOS3-Mini
```

Mini reads about 14 GiB of that checkpoint and Small about 49 GiB. The CPU runs below loaded both from local directories.

All three stages run in one process on one NUMA node, with at most 32 OpenMP threads per team. The backbone decodes eagerly in BF16 on SGLang's `intel_amx` attention backend and AMX linear-attention and MoE kernels, without decode graphs. The code sampler, the expert selection and the attention-residual mixes run in PyTorch in place of the GPU Triton kernels; for the same logits and seed the sampler draws the codes the Triton kernel draws.

### Checkpoints on CPU

| Checkpoint | CPU status | Notes |
|---|---|---|
| [ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini) | Validated | Speech synthesis, voice cloning and streaming |
| [ZONOS3-Small](https://huggingface.co/Zyphra/ZONOS3-Small) | Validated for speech | Needs about 157 GiB of RAM; slower than real time |
| [ZONOS3-Small-dflash2](https://huggingface.co/wilsonzheng0327/ZONOS3-Small-dflash2) | Not supported | SGLang 1.0.0 rejects DFlash on CPU, and the draft serves greedy text only |

For Small, replace the model path in the command above; the GPU layout rules in [ZONOS3-Small](#zonos3-small) do not apply. The NVFP4 experts are expanded to BF16 while loading, as on GPU. On CPU, Small was validated with the default voice, one and two reference clips, `instructions`, `reference_cfg`, streaming and two requests at once, plus one `/v1/audio/transcriptions` request. The other Small tasks have not been run on CPU.

A server started with the [DFlash draft](#text-only-serving-with-a-dflash-draft) flags exits during startup on CPU with `DFLASH speculative decoding is not supported by CpuSRTPlatform on device 'cpu'`.

### Measured on CPU

Measured on one NUMA node (128 cores) of a two-socket Intel Xeon 6980P with 1 TiB of RAM, PyTorch 2.14.0+cpu, SGLang 1.0.0 and the preload above. The host was shared with other jobs, so treat these as indicative. RTF is request latency divided by audio duration.

| Metric | ZONOS3-Mini | ZONOS3-Small |
|---|---:|---:|
| Server ready | 25-46 s | 65-75 s |
| RTF, 3-5 s clip, default voice | 0.52-0.60 | 1.7-2.1 |
| RTF, 24 s clip, default voice | 0.38-0.41 | 1.5-1.8 |
| RTF, voice cloning | 0.51-0.67 | 1.9-2.1 |
| Time to first audio, streaming | 0.9-1.0 s | 2.5-2.8 s |
| Peak resident memory of the pipeline process | 13.1 GiB | 157 GiB |

Mini generates faster than real time: four requests sent at once returned 14.4 s of audio in 3.2 s, and eight returned 26.7 s in 4.8 s. Small decodes about 10 rows per second against the 15 rows per second of its audio, so it runs slower than real time on this host.

Speech was checked by transcribing the output with Whisper-large-v3: English, Chinese, German, Spanish and Japanese on Mini, and English, Chinese and German on Small. On Mini, 24 seeded requests over eight short English sentences came back with 2 word errors in 252 words, both in one two-word clip.

A request with a `seed` returns byte-identical audio when repeated, also after a server restart. The same seed can give different audio at a different OpenMP thread count or when the request shares a batch with other requests.

### CPU troubleshooting

- **Slow generation:** check that `LD_PRELOAD` holds tcmalloc and `libiomp5.so`. Without the preload, a 3 s Mini clip took 1.9 s instead of 1.55 s.
- **Slow streaming or slow concurrent requests:** keep the default thread count. With `OMP_NUM_THREADS=128`, one team per stage on a 128-core node, a streamed Mini request took 16 s instead of 2.8 s, and without the preload a 4 s clip took 22 s.
- **`0 active drivers` on the first request:** the checkout does not include Zonos3 CPU support.
- **Not enough memory for Small:** the BF16 weights alone take about 114 GiB. Use Mini on smaller hosts.
- **A short phrase comes out unclear:** Mini can garble a very short input, such as a two-word phrase, for some seeds. Retry with another `seed`.

## Next steps

Use the shared [Python requests](../basic_usage/tts.md#python), [OpenAI Python SDK](../basic_usage/tts.md#openai-python-sdk), and [Python streaming client](../basic_usage/tts.md#python-streaming-client) examples with the ID of the model you launched. Remove the Qwen-specific `language` field; omit `voice` in HTTP requests or use `voice="default"` in the SDK.

## Benchmark results

### ZONOS3-Mini

SeedTTS EN voice cloning (1088 samples), one H100 per server, concurrency 16, default server and sampling settings, no request seed, scored with Qwen3-ASR-1.7B. Values are means of 30 passes: six per warm server on five GPUs. SIM is WavLM-large speaker similarity to the reference, in percentage points.

| Mode | WER (corpus) | WER, samples ≤50% | Samples above 50% WER | SIM | RTF mean | Throughput (qps) | First audio (s) |
|---|---|---|---|---|---|---|---|
| Non-streaming | 3.03% | 1.26% | 21.1 | 50.8 | 0.060 | 55.67 | - |
| Streaming | 3.13% | 1.25% | 22.2 | 50.8 | 0.070 | 48.03 | 0.14 |

Corpus WER includes all scored samples. The filtered WER excludes individual samples above 50% WER and is diagnostic only; `21.1` and `22.2` are mean counts across passes. First audio measures the wait for the first audio payload, not its playback duration. See the [TTS benchmark guide](../developer_reference/tts_bench.md) for RTF, throughput, and other metric definitions.

Throughput by concurrency on the same H100 setup: one pass per level, except concurrency 16, which repeats the 30-pass means above.

| Concurrency | 1 | 4 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| Non-streaming (qps) | 9.05 | 25.61 | 55.67 | 70.32 | 74.35 |
| Streaming (qps) | 8.54 | 23.22 | 48.03 | 57.97 | 61.66 |
| Streaming first audio (s) | 0.057 | 0.078 | 0.140 | 0.221 | 0.264 |

The original runs did not record an immutable checkpoint revision. Treat these figures as historical measurements for Mini.

### ZONOS3-Small with a DFlash draft

The Apache-2.0 DFlash2 draft [wilsonzheng0327/ZONOS3-Small-dflash2](https://huggingface.co/wilsonzheng0327/ZONOS3-Small-dflash2) is trained on the released checkpoint. Measured on one H200 with sglang-omni `c3b49b0b5`, `Zyphra/ZONOS3-Small` at revision `39209811e793187767dc8cd633aee2314c5b44ae`, CUDA graphs and `max_tokens` 512. Chat answers 100 UltraChat prompts and ASR transcribes 200 LibriSpeech clips, none of them used in training, after one warm pass. Column headers are the number of closed-loop clients, not running requests: above the engine's limit, extra requests wait in the queue. Each cell is output tokens per second with the draft, averaged over one run on each of two GPUs, and in parentheses the speedup over a server without a draft at its default settings:

| Workload | Draft setting | 1 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Chat | 4 requests (default) | 254 (1.71x) | 605 (1.50x) | 612 (0.99x) | 616 (0.69x) |
| Chat | 12 requests | 254 (1.70x) | 610 (1.51x) | 842 (1.36x) | 1105 (1.24x) |
| ASR | 4 requests (default) | 353 (2.70x) | 663 (2.11x) | 714 (1.59x) | 713 (1.17x) |
| ASR | 12 requests | 356 (2.72x) | 673 (2.14x) | 899 (2.00x) | 1134 (1.85x) |

With the 12-request setting, GSM8K accuracy over all 1,319 test questions is 85.7% with the draft and 85.2% without, and WER on the 200 clips is 1.2-1.3% with and without the draft. The draft has not been measured on two GPUs or on H100.

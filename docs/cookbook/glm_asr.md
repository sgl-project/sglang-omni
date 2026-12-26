# GLM-ASR-Nano-2512

[GLM-ASR-Nano-2512](https://modelscope.cn/models/ZhipuAI/GLM-ASR-Nano-2512) transcribes uploaded audio through `POST /v1/audio/transcriptions`. The pipeline runs the GLM audio encoder, multimodal projector and Llama decoder in one SGLang stage on one GPU.

## Start the server

Follow the [installation guide](../get_started/installation.md). To download the checkpoint through ModelScope and serve it from disk, run these commands from the repository root.

```bash
python -m pip install modelscope-hub
export MODEL_PATH="$HOME/models/GLM-ASR-Nano-2512"
modelscope download ZhipuAI/GLM-ASR-Nano-2512 --local-dir "$MODEL_PATH"

sgl-omni serve \
  --model-path "$MODEL_PATH" \
  --model-name glm-asr \
  --port 8000
```

## Transcribe a recording

Send a WAV file from the repository in a second shell.

```bash
curl --fail-with-body http://localhost:8000/v1/audio/transcriptions \
  -F model=glm-asr \
  -F file=@benchmarks/duplex/assets/minicpmo_baseline_clips/capital_question.wav \
  -F response_format=json
```

The JSON response contains the transcript in `text`. Add `-N -F stream=true` to receive server-sent events after the whole file uploads. See [ASR model usage](../basic_usage/asr.md) for the event format.

## Request limits

- The pipeline resamples audio to 16 kHz. By default it splits non-streaming uploads of up to one hour into clips of at most 30 seconds and joins the transcripts in order. Use `stream=false` for recordings longer than 30 seconds.
- A nonempty `prompt` replaces the checkpoint's transcription instruction. Use plain text. Model control tokens such as `<|pad|>` cause HTTP 400. GLM-ASR ignores `language` and omits the language label from its response.
- The default generation limit is 512 tokens per clip. Set `max_new_tokens` on the request to change it. The scheduler reserves one position in the 8192-token context, leaving 8191 for the prompt, audio tokens and generation budget combined. A truncated JSON response includes `"finish_reason": "length"`.
- Decoding defaults to greedy sampling. Set `temperature` to a positive value for sampling or adjust `repetition_penalty` within `(0, 2]` (default 1). Beam search is unavailable.
- Use `json`, `text` or non-streaming `verbose_json`. Segment times in `verbose_json` reflect clip boundaries. This pipeline does not provide word alignment, subtitle timestamps, translation or live microphone input.

## Configure concurrency

`--asr.engine.max_running_requests` defaults to 16. The default long-audio policy admits one long upload at a time with up to eight chunks in flight. The admission limit follows the engine capacity unless you set `--audio_chunking.max_concurrent_long_audio_requests` explicitly.

Audio decoding and feature extraction use one worker by default. To test parallel preprocessing, append `--asr.factory.request_build_max_workers 4 --asr.factory.request_build_max_pending 8` to the serve command. Measure latency and throughput on your own workload before choosing a worker count.

## Verify a local checkpoint

On a CUDA machine, stop the server first. The test starts its own server, checks a rejected prompt, and compares the streamed transcript with the complete response.

```bash
GLM_ASR_PATH="$MODEL_PATH" pytest -q tests/test_model/test_glm_asr.py
```

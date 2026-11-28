# MiniCPM-o

[MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5) is a Gemini 2.5 Flash level model for vision, speech, and full-duplex live streaming. SGLang-Omni serves it in two ways:

| Mode | Endpoint | Use it for |
|---|---|---|
| Chat | `/v1/chat/completions` | One request, one reply, in text or speech |
| Full duplex | `/v1/realtime` (WebSocket) | A live voice or video call where the model listens and speaks at the same time |

## Prerequisites

Follow [Installation](../get_started/installation.md), then run from the repository root.

For Intel GPUs, follow the [MiniCPM-o XPU recipe](../other_platforms/installation_xpu.md#minicpm-o-45-omni-chat-and-speech-single-xpu).

Chat with speech output:

```bash
python -m sglang_omni.cli serve --model-path openbmb/MiniCPM-o-4_5 --port 8000
```

Chat with text output only:

```bash
python -m sglang_omni.cli serve --model-path openbmb/MiniCPM-o-4_5 --text-only --port 8000
```

## Ascend NPU

See [Installation — NPU](../other_platforms/installation_npu.md#minicpm-o)
for the NPU launch command, configuration, and validated versions.

## Normal Usage


```python
import base64
from pathlib import Path

from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
reference = base64.b64encode(Path("docs/_static/audio/male-voice.wav").read_bytes()).decode("ascii")
response = client.chat.completions.create(
    model="MiniCPM-o-4_5",
    messages=[{"role": "user", "content": "Please say hello."}],
    modalities=["text", "audio"],
    audio={
        "format": "wav",
        "ref_audio": f"data:audio/wav;base64,{reference}",
    },
)
message = response.choices[0].message
Path("reply.wav").write_bytes(base64.b64decode(message.audio.data))
print(message.audio.transcript or message.content)
```

## Video Chat Inputs

Chat accepts inline video_url content and top-level video or videos fields.
Top-level requests without use_audio_in_video retain the existing shared video
sampling and resizing policy. They place explicit images, video frames, and
independent audio before the final user message's text, in that order.
Predecoded video tensors remain supported, including mixed file/tensor inputs.

Top-level videos without use_audio_in_video decode on parallel decoders. Each of the four preprocessing workers gets min(16, the stage's CPUs divided by four) FFmpeg threads, split evenly among a request's videos. Set `--preprocessing.factory.video_decode_threads N` to choose that count. A value at or below the video reader's own threads (`TORCHCODEC_NUM_THREADS`, 8 by default) decodes each video on the reader alone.

Inline videos and top-level requests with use_audio_in_video use MiniCPM timed
video sampling. Set use_audio on an inline video, or use_audio_in_video on a
top-level request, to include interleaved audio from file or URL sources.
Top-level interleaved videos follow explicit images and independent audio.

Timed video frames retain native resolution by default; the MiniCPM image processor
performs the final resize. video_max_frames limits the sampled frame count,
while video_max_pixels and video_total_pixels resize frames after decoding.
Those pixel options do not bound the initial native-resolution allocation.

## Native Full-Duplex Ability

MiniCPM-o 4.5 also serves live full-duplex voice and video calls on `/v1/realtime`. Launching, settings, the browser demo, the protocol and benchmarking are in [Full-Duplex Guide](../developer_reference/full_duplex_guide.md#native-full-duplex-minicpm-o).

## Realtime-Venus

[Realtime-Venus](https://huggingface.co/inclusionAI/Realtime-Venus) is a pair of MiniCPM-o 4.5 fine-tunes from inclusionAI: Realtime-Venus-Omni for audio-visual full-duplex calls and Realtime-Venus-Audio for audio-only chat and calls. Both keep the MiniCPM-o weight layout and serve with the commands on this page.

The two checkpoints are subdirectories of one repository, and each config.json points at the repository's config.yaml, so download them with the repository's script, which keeps config.yaml beside the model directories:

```bash
hf download inclusionAI/Realtime-Venus download_models.py --local-dir .
python download_models.py --model omni --local-dir Realtime-Venus
```

Pass the model directory, not the repository id, and serve a full-duplex call with the session variant:

```bash
python -m sglang_omni.cli serve --model-path Realtime-Venus/Realtime-Venus-Omni --variant session --enable-realtime --port 8000
```

`--model audio` downloads Realtime-Venus-Audio instead; it serves chat, speech and full-duplex calls with the MiniCPM-o 4.5 commands.

### Delegated tasks

Realtime-Venus hands off what it cannot answer by itself, such as today's weather, as a task: it says a short holding line, keeps listening, and speaks the result once it arrives. Each task leaves the model as a `delegate` function call.

By default the client runs the task. The session sends `response.function_call_arguments.done` with the name `delegate` and the arguments `{"task": "..."}`, and the client answers with the result:

```json
{"type": "conversation.item.create", "item": {"type": "function_call_output", "call_id": "<call_id>", "output": "It is sunny and 15 degrees in Shanghai."}}
```

The output must not be blank and holds at most 3000 characters. The model reads it once it is idle, so a reply it is speaking goes on, then speaks it.

To run the tasks on the server instead, add a `delegate` block to the config: an OpenAI-compatible chat endpoint and the tools it may call. The client then gets no function calls and only streams audio. The server completes each task with the chat model and its tools, and hands the model a few spoken sentences to say. [venus_delegate.yaml](../../examples/minicpm_o/venus_delegate.yaml) serves Realtime-Venus-Omni on GPU 0 and Qwen3.8-27B on GPU 1, with weather, Wikipedia and time tools that need no key. Run it from the repository root, where the tools in examples/minicpm_o/tools.py import:

```bash
PYTHONPATH=. sgl-omni serve --config examples/minicpm_o/venus_delegate.yaml --model-path Realtime-Venus/Realtime-Venus-Omni --enable-realtime --port 8000
```

The chat service starts before the pipeline, and one already answering on its port is reused.

- Each entry under `delegate.tools` is an OpenAI function definition and the dotted path of a Python function, sync or async, that takes the arguments and returns a JSON-serializable result. An exception reaches the chat model as an error.
- Any OpenAI-compatible endpoint works: set `base_url` and `model`, and `api_key_env` to the environment variable that holds its key.
- `chat_template_kwargs` goes to the chat template of the rounds that may call tools. With thinking off, as in the example, Qwen3.8-27B picked the right tool, or none, on all 8 test tasks on an H100, and a weather task took 3 to 5 s; thinking took 2 to 3 s longer per task for the same answers.
- `max_tool_rounds` (4) bounds the rounds of tool calls, and `request_timeout_s` (60) each request. A task the endpoint fails or leaves unanswered is answered with a short apology in the task's language.

## Text to speech

`/v1/audio/speech` reads the given text aloud. MiniCPM-o prefills the text in one Thinker pass and conditions the Talker on each of its tokens, instead of generating the same words one token at a time. Set `language` to `Chinese` for Chinese text, and pass a base64 audio data URI as `ref_audio` to clone a voice.

```python
audio = client.audio.speech.create(
    model="MiniCPM-o-4_5",
    voice="default",
    input="Hello!",
    extra_body={"language": "English"},
)
```

The speech output is non-streaming. The sampling fields you set, such as `temperature`, `top_p` and `max_new_tokens`, apply to the Talker, which generates the speech; the rest keep the Talker's defaults.


### HiFT CUDA graphs

Set the Code2Wav factory's `hift_cuda_graph_capture_shapes` to `[batch_size, mel_frames]` buckets, for example `[[1, 64], [2, 64], [1, 128]]`, to capture HiFT's decode body at startup on CUDA. The default empty list disables capture. Inputs use the smallest bucket by batch-times-frames that fits both dimensions; inputs outside all buckets use the original decode body. Non-CUDA devices skip capture.

The graph pads inputs and masks intermediate convolutions at the real frame length, preventing the padded tail from feeding back into valid audio. STFT still sees the unpadded excitation, and spectra are cropped before inverse STFT to preserve the original window envelope. Code2Wav still groups rows by their real length; buckets reuse graphs across these groups rather than combining mixed-length rows. Wider buckets save captures but increase padded computation, so choose nearby lengths for frequent inputs.

Padding can select different convolution algorithms, including different TF32 rounding, so bucketed output is not guaranteed to meet the benchmark's strict pointwise tolerance against an unpadded decode. The benchmark accepts `--capture-shapes` independently of input `--shapes`; use `--deterministic --disable-tf32 --emulate-precision-casts` to reduce convolution and compiler rounding differences when investigating boundaries, and evaluate speech quality under the precision settings used for serving. These diagnostic flags do not guarantee a passing comparison for every batch size and do not change the serving precision settings.

This captures the convolution, upsampling and activation body, including its compiled form when `enable_hift_torch_compile` is enabled. F0 prediction, random excitation, STFT and inverse STFT remain outside the graphs. Graph inputs and outputs consume additional device memory, so select shapes from your workload. Invalid shapes or capture failures fail startup. This setting applies to the chat speech Code2Wav stage, not the separate full-duplex vocoder.


## Speculative Decoding

The Thinker can verify tokens proposed by a DSpark draft trained on its own answers to text, audio, image and video prompts, [`Qun1023/MiniCPM-o-4_5-thinker-DSpark-mm`](https://huggingface.co/Qun1023/MiniCPM-o-4_5-thinker-DSpark-mm):

```bash
python -m sglang_omni.cli serve --model-path openbmb/MiniCPM-o-4_5 --port 8000 \
  --thinker.engine.speculative_algorithm DSPARK \
  --thinker.engine.speculative_draft_model_path Qun1023/MiniCPM-o-4_5-thinker-DSpark-mm
```

An EAGLE3 draft for Qwen3-8B, such as [`Tengyunw/qwen3_8b_eagle3`](https://huggingface.co/Tengyunw/qwen3_8b_eagle3), runs with `--thinker.engine.speculative_algorithm EAGLE3`, `speculative_num_steps 3`, `speculative_eagle_topk 1` and `speculative_num_draft_tokens 4`.

- **Acceptance length.** Send `return_spec_tokens_details: true` with a chat request to get its `sglext.spec_tokens_details`: `spec_accept_length` (output tokens per verify, including the token sampled at prefill, so it can read higher than the scheduler log's `accept len`, which counts only verified tokens), `spec_accept_rate`, the draft counts and the per-verify histogram. A streamed response sends it in a chunk with empty `choices` before `[DONE]`. `spec_accept_rate` and `spec_num_proposed_drafts` are left out when no drafts were proposed or the draft width is adaptive. Only the Thinker draft is reported for now, including on speech responses; a per-stage field can follow once the Talker has a draft too.
- **Speech output.** The Talker reads one Thinker hidden row per text token, and the draft's layer capture keeps the row of every verified token, so a speech server accepts drafts that verify one linear block per request: a chain EAGLE3 draft (`speculative_eagle_topk 1`), DFlash or DSpark. Qwen3-8B DFlash drafts mask with token 151669, which is `<image>` in MiniCPM-o, so they accept almost no tokens here.
- **Supported settings.** DSpark uses static verification by default. `SGLANG_RAGGED_VERIFY_MODE=compact` with `--thinker.engine.speculative_dspark_sps_table_path` verifies fewer rows per request as the batch grows; it has been slower than static so far (MT-Bench 301 against 359 tok/s at one request and 1,992 against 3,169 at 16, H200), and it rejects requests with `length_penalty` or `repetition_penalty`, because its verify graph copies the logits before either would apply. DFlash and DSpark reject a request seed for sampled verification; greedy and prefill-only requests still accept a seed. Speech verification supports at most 8,192 hidden rows per batch, including graph padding. Prefill storage follows the configured token ceiling; text-only serving does not allocate speech hidden buffers.
- **Sampling.** `length_penalty` applies to every verified token. On CUDA, `repetition_penalty` does too under DFlash and DSpark, exactly as without the draft. A greedy request keeps `min_p`, which never drops the most likely token. Requests with `frequency_penalty`, `presence_penalty`, logprobs or a sampled `min_p` are rejected, and so is `repetition_penalty` under EAGLE3, because the draft workers cannot reproduce them. A prefill-only request keeps them, since the runner's own sampler draws its single token on the target prefill and never reaches a verify.
- **Scheduling.** Speculative decoding runs with async decode overlap enabled, while the stage's own mixed-chunk default is turned off. An explicit `enable_mixed_chunk` is refused rather than silently turned off.
- **Startup.** The thinker serves EAGLE3, DFlash and DSpark only, and `speculative_algorithm` and `speculative_draft_model_path` are given together. `max_seq_len` stays within the draft's own `max_position_embeddings`, so raising it for long video prompts needs a draft whose context reaches that far.

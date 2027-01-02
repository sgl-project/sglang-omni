# Installation — Intel XPU

Install SGLang-Omni on Intel GPUs (XPU). For the upstream runtime, see the
[SGLang Intel XPU guide](https://docs.sglang.io/docs/hardware-platforms/xpu).
For NVIDIA GPUs, use the [CUDA installation](../get_started/installation.md).

## Prerequisites

- Python 3.11 or 3.12, and an Intel GPU driver (`/dev/dri/renderD*` present).
- `setuptools` ≥ 77.0.0 in the target environment for manual installation.
- The **PyTorch XPU stack** and an **XPU SGLang build** — reuse an existing working
  `torch+xpu` env if you have one. See [Runtime environment](#runtime-environment-important)
  for the oneAPI caveat.

<a id="option-a-docker"></a>

## Docker

```bash
docker build -f docker/xpu.Dockerfile -t sglang-omni:xpu .
docker run -it --device /dev/dri --shm-size 32g --ipc host --network host sglang-omni:xpu
```

Built on Intel Deep Learning Essentials with the `+xpu` torch wheels. It deliberately does **not**
source oneAPI — see [Runtime environment](#runtime-environment-important).

<a id="option-b-install-into-an-existing-xpu-env-recommended-here"></a>

## Install into an existing XPU environment

<a id="why-a-separate-pyproject"></a>

```{note}
A plain editable install reads the CUDA [`pyproject.toml`](https://github.com/sgl-project/sglang-omni/blob/main/pyproject.toml)
and can replace your `torch+xpu` stack. The helper uses [`pyproject_xpu.toml`](https://github.com/sgl-project/sglang-omni/blob/main/pyproject_xpu.toml)
and passes `--no-build-isolation`. Install `setuptools>=77.0.0` in the target
environment so it can read the project's license metadata.
```

The helper swaps in `pyproject_xpu.toml`, installs with the XPU index, then restores the CUDA one:

```bash
git clone git@github.com:sgl-project/sglang-omni.git
cd sglang-omni

# dry-run first — shows the commands, installs nothing
PYTHON=$(which python) scripts/xpu/install_xpu.sh --check

# editable install against the PyTorch XPU index
PYTHON=$(which python) scripts/xpu/install_xpu.sh
```

Pick extras with `--extras` (comma-separated). `[eval]` adds SeedTTS/WER tools and tests; `[all]` is an alias. See [Fun-CosyVoice3](#fun-cosyvoice3-text-to-speech-single-xpu), [Zonos2](#zonos2-moe-tts-single-xpu), and [Audar-TTS](#audar-tts-v1-turbo-arabic-tts-with-voice-cloning-single-xpu) for their optional dependencies, and [Fish Audio S2-Pro](#fish-audio-s2-pro-text-to-speech-single-xpu) and [Fish Audio Drama 3](#fish-audio-drama-3-moe-tts-multi-xpu-tensor-parallel) for packages that install outside the manifest.

```bash
scripts/xpu/install_xpu.sh --extras eval           # core + SeedTTS/WER eval + tests
scripts/xpu/install_xpu.sh --extras all            # alias for eval
```

Or do it manually (the same steps the script automates):

```bash
cp pyproject.toml .pyproject.cuda.bak
cp pyproject_xpu.toml pyproject.toml
pip install -e . --no-build-isolation --extra-index-url https://download.pytorch.org/whl/xpu
# torch+xpu provides triton-xpu; do not let openai-whisper replace it with CUDA Triton.
pip install --no-deps openai-whisper==20250625
cp -f .pyproject.cuda.bak pyproject.toml && rm .pyproject.cuda.bak   # restore CUDA pyproject
```

### SGLang (installed separately)

`sglang` is intentionally **not** pinned, so the install above leaves an existing XPU build alone.
It cannot be pinned even as a range: every published wheel requires `flashinfer_python[cu13]` and the
`nvidia-*` runtime, so **any** specifier pulls the CUDA stack over `torch+xpu`. Build from source:

```bash
git clone https://github.com/sgl-project/sglang && cd sglang
git checkout v1.0.1   # the pinned release
cd python && cp pyproject_xpu.toml pyproject.toml
pip install -e . --no-build-isolation --extra-index-url https://download.pytorch.org/whl/xpu --extra-index-url https://docs.sglang.io/whl/xpu/
pip install --no-deps xgrammar==0.1.33
pip install apache-tvm-ffi==0.1.11
```

Use that commit: the XPU port targets this SGLang revision's APIs and does not carry
version-compatibility shims. A VCS requirement (`pip install "sglang @ git+…"`) does **not** work:
pip reads the checkout's `python/pyproject.toml`, which pins CUDA torch; only the swap above
selects `+xpu`.

<a id="verify"></a>

## Verify the installation

```bash
# import works from anywhere now (package installed, not just cwd-on-path)
python -c "import sglang_omni, torch; print(sglang_omni.__file__, torch.__version__)"
which sgl-omni

# device-layer unit tests (CPU, no GPU) — needs pytest, which ships in the
# `[eval]` extra (install with `.[eval]`, or `pip install pytest` first)
pytest tests/unit_test/xpu/test_device_layer.py -v
```

<a id="serve"></a>

## Serve a model

### Runtime environment (important)

Run in the **PyTorch-XPU environment as-is** — do **not** `source /opt/intel/oneapi/setvars.sh`.
The `+xpu` wheels ship their own oneCCL/SYCL/Level-Zero; a system oneAPI puts a different oneCCL/UCX
on the library path, conflicting with the bundled `libccl` and crashing multi-XPU `xccl` collectives.

No extra environment variables are needed — the XPU backend is auto-detected. If a Triton JIT
build reports `fatal error: sycl/sycl.hpp: No such file or directory`, point the compiler at the
`intel-sycl-rt` wheel's headers, which it installs under the environment's `include/` directory:
```bash
export CPATH="$(python -c 'import sys; print(sys.prefix)')/include"
```

### Qwen3-ASR (speech-to-text, single XPU)

**Launch**

```bash
sgl-omni serve --model-path /path/to/Qwen3-ASR-1.7B --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/transcriptions \
  -F "file=@sample.wav" -F "model=/path/to/Qwen3-ASR-1.7B"
```

**Expected result:** The JSON response contains the transcription in `text`.

### Whisper ASR (speech-to-text, single XPU)

**Launch**

```bash
sgl-omni serve --model-path openai/whisper-large-v3 --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/transcriptions \
  -F "file=@sample.wav" -F "model=openai/whisper-large-v3"
```

See the [Whisper cookbook](../cookbook/whisper_asr.md) for request parameters.

**Expected result:** The JSON response contains the transcription in `text`.

### Fun-ASR-Nano (speech-to-text, single XPU)

Same endpoint as Qwen3-ASR, one uploaded clip of 30 s or less per request. See
[docs/cookbook/fun_asr.md](../cookbook/fun_asr.md) for the request parameters.

**Launch**

```bash
sgl-omni serve --model-path /path/to/Fun-ASR-Nano-2512-hf --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/transcriptions \
  -F "file=@sample.wav" -F "model=/path/to/Fun-ASR-Nano-2512-hf" -F "language=en"
```

The audio encoder captures a graph per (batch, length) bucket the first time it
sees one, on XPU as on CUDA. Buckets that fail to capture log a warning and run
eager, so a transcript is never at stake.

**Expected result:** The JSON response contains the transcription in `text`.

### Nemotron 3.5 ASR (speech-to-text, single XPU)

Run from the repository root after the XPU installation above, selecting the device with `ZE_AFFINITY_MASK`:

**Launch**

```bash
ZE_AFFINITY_MASK=0 sgl-omni serve \
  --model-path nvidia/nemotron-3.5-asr-streaming-0.6b \
  --host 0.0.0.0 --port 8000
```

In another terminal, upload the cookbook's reference recording:

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/transcriptions \
  -F "file=@tests/data/query_to_cars.wav" \
  -F "model=nvidia/nemotron-3.5-asr-streaming-0.6b" \
  -F "language=auto" \
  -F "response_format=verbose_json"
```

Add `--enable-realtime` to accept native 16 kHz mono PCM16 over `/v1/realtime`.

The streaming encoder captures its subsequent-window batch sizes at startup on XPU as on CUDA, which roughly halves the steady-state streaming window; pass `--asr.factory.enable_encoder_cuda_graph false` to run entirely eager. See the [Nemotron cookbook](../cookbook/nemotron3_5_asr.md) for request parameters.

**Expected result:** The JSON response contains the transcription and segment timestamps.

### Ming-3.0-ASR-Tiny (speech-to-text, single XPU)

Serves on the stock defaults. The Whisper audio encoder and the Ling V3 mixture-of-experts language model share one card and hold about 22 GB of a 24 GB card, so give the model an otherwise-idle GPU.

**Launch**

```bash
ZE_AFFINITY_MASK=0 sgl-omni serve \
  --model-path inclusionAI/Ming-3.0-asr-tiny \
  --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/transcriptions \
  -F "file=@tests/data/query_to_cars.wav" \
  -F "model=inclusionAI/Ming-3.0-asr-tiny" \
  -F "response_format=json"
```

Keep the default `triton` attention backend. `intel_xpu` cannot capture this model's decode graph, and on a clip near the 30-second limit it answers with a few unrelated characters instead of the transcript unless `language` is set.

The backbone mixes linear-attention and full-attention layers whose Triton kernels are compiled and tuned on first use, so the first request of each new audio length or encoder batch size costs seconds to minutes while later ones do not. The tuning cache is on disk, so a restart reuses it.

See the [Ming-3.0-ASR cookbook](../cookbook/ming3_asr.md) for request parameters.

**Expected result:** The JSON response contains `how many cars are there in the picture` under `text`.

**DSpark draft (opt-in)**

The DSpark draft that CUDA serves by default is opt-in on XPU, because it is faster than plain decoding only at low concurrency; see [speculative decoding on XPU](#speculative-decoding-dflash-and-dspark-drafts). At the stage's stock settings it stops the server at startup with no memory left for the KV cache, so serve it through the B60 config:

```bash
sgl-omni serve \
  --config examples/configs/ming3_asr_dspark_xpu_b60.yaml \
  --host 0.0.0.0 --port 8000
```

Each of the config's three engine settings is what a 24 GB card needs beside the model:

- `enable_linear_replayssm_spec: true` replaces the recurrent verify's per-draft Kimi delta attention state snapshots with a per-slot ring of the draft tokens' raw inputs. The ring's default length of 16 already holds DSpark's 9-token verify window, so `linear_replayssm_cache_len` stays untouched.
- `max_running_requests: 32` halves the request slots the verify reserves that recurrent state for. At 32 slots the KV pool is 24,357 tokens, against 170,496 for plain decoding; at the stock 64 slots even ReplaySSM starts with only the 1,708-token floor. The decode graph buckets follow this cap on their own, so `cuda_graph_max_bs` stays untouched too.
- `max_prefill_tokens: 4096` keeps a burst of 64 concurrent 30-second clips, the longest this stage receives, inside the card: three such rounds each completed 64 of 64 and peaked at 22.76 GiB of the card's 23.91 GiB, and the highest peak measured on the card was 23.10 GiB, on a server that was also paying the first-time Triton tuning above. The stock 16,384 is reported to fill the card under that burst at these 32 slots; this change did not re-run it.

First start takes about 3.5 minutes on B60, most of it the target and draft verify graph captures, and the first request of each new audio length still pays the Triton tuning cost above; both caches are on disk, so a restart captures in seconds. Sampling and `repetition_penalty` are served under this draft, as on CUDA.

### ARK-ASR-3B (speech-to-text, single XPU)

Serves on the stock defaults. The audio encoder captures its graphs at startup on XPU as on CUDA; pass `--asr.factory.enable_encoder_cuda_graph false` to run it eager.

**Launch**

```bash
sgl-omni serve \
  --model-path AutoArk-AI/ARK-ASR-3B \
  --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/transcriptions \
  -F "file=@tests/data/query_to_cars.wav" \
  -F "model=AutoArk-AI/ARK-ASR-3B" \
  -F "language=en" -F "response_format=json"
```

See the [ARK-ASR cookbook](../cookbook/arkasr.md) for request parameters.

**Expected result:** The JSON response contains the transcription in `text`.

### Cohere Transcribe 2 Nano (speech-to-text, single XPU)

Serves on the stock defaults and holds about 12.5 GB of a 24 GB card. The decoder uses the `torch_native` attention backend on XPU, so SGLang's decoder prefill and decode graphs are off; the encoder still captures one graph per batch size and audio-length bucket the first time it sees that shape, as on CUDA. Resampling and log-mel features run on the request build threads.

Download the checkpoint as in the [cookbook](../cookbook/cohere_asr_v2.md#prerequisites), then:

**Launch**

```bash
sgl-omni serve \
  --model-path "${MODEL_PATH}" \
  --model-name CohereLabs/cohere-transcribe-2.0-nano \
  --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/transcriptions \
  -F "file=@tests/data/query_to_cars.wav" \
  -F "model=CohereLabs/cohere-transcribe-2.0-nano" \
  -F "language=en" -F "response_format=json"
```

See the [Cohere Transcribe 2 Nano cookbook](../cookbook/cohere_asr_v2.md) for request parameters.

**Expected result:** The JSON response contains `How many cars are there in the picture?` under `text`.

### Hy-SimulMT (speech translation, multi-XPU tensor parallel)

The 57 GiB of bf16 weights do not fit one 24 GB card, so the single-card configuration in the [cookbook](../cookbook/hy_simulmt.md) needs tensor parallelism here. Four cards are the minimum: each rank then holds 14.37 GiB of weights and `--mem-fraction-static 0.75` leaves room for a 3.56 GiB KV cache (155321 tokens), measured on Arc Pro B60.

**Launch**

```bash
sgl-omni serve \
  --model-path /path/to/Hy-SimulMT-30B-A3B \
  --asr.tp_size 4 --asr.gpu "[0, 1, 2, 3]" \
  --mem-fraction-static 0.75 \
  --enable-realtime \
  --host 0.0.0.0 --port 8000
```

**Request**

```bash
# Chinese speech to English text:
curl -s -X POST http://localhost:8000/v1/audio/translations \
  -F "file=@chinese.wav" -F "language=zh" -F "response_format=json"
# English speech to Chinese text, over the shared transcription route:
curl -s -X POST http://localhost:8000/v1/audio/transcriptions \
  -F "file=@english.wav" -F "language=en" -F "response_format=json"
```

Decode graphs capture on XPU for this model and stay on by default, as on CUDA. The oneCCL 2022.1.1 which `torch==2.14.0+xpu` pins drops the tensor-parallel all-reduce from that capture, which a decode graph then replays as a no-op, so install oneCCL 2022.1.2 as in the [Nemotron Transcribe section](#nemotron-transcribe-speech-to-text-multi-xpu-tensor-parallel) below, or pass `--asr.engine.disable_cuda_graph true`. On 2022.1.2 the four-rank all-reduce is recorded, checked by replaying a captured all-reduce against its eager result on every rank.

**Expected result:** The JSON response contains the translated text in `text`.

### Index-Translate Omni (text, image and speech translation, single XPU)

`Index-Translate-omni-2B` serves on the [cookbook](../cookbook/index_translate.md#text-image-and-audio) defaults and holds about 12 GiB of a 24 GB card with the default 131,072-token KV pool, measured on Arc Pro B60. The translation engine captures its breakable prefill graphs (up to 2048 tokens) and decode graphs (1 to 16 requests) as on CUDA, while the gated delta network layers run eagerly between prefill graph segments. The audio tower attends over each recording with PyTorch SDPA, because the packed attention and audio layer graphs are CUDA-only. The image encoder runs in FP32, because its BF16 autocast is CUDA-only, so image requests log a `Disabling autocast` warning.

**Launch**

```bash
sgl-omni serve \
  --model-path IndexTeam/Index-Translate-omni-2B \
  --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Translate into Chinese. The last train leaves at 8 pm."}],"temperature":0}'
curl -s http://localhost:8000/v1/audio/translations \
  -F file=@Voxt/testdata/eval/en-4.wav -F language=en
```

**Expected result:** The chat reply reads `最后一班火车在晚上8点出发。`, and the audio response contains `季度营收同比增长了12%，这比我们预期的要好。` under `text`. Image requests work as in the cookbook. Only the 2B package has been run on XPU.

### Index-Echo S2TT (bilingual subtitles, single XPU)

`Index-Echo-S2TT-2B` serves on the [cookbook](../cookbook/index_translate.md#bilingual-subtitles) defaults and holds about 9.6 GiB of a 24 GB card with the default 131,072-token KV pool, measured on Arc Pro B60. The translation engine captures its breakable prefill graphs (up to 2048 tokens) and decode graphs (1 to 16 requests) as on CUDA, while the gated delta network layers run eagerly between prefill graph segments. The audio tower attends over each recording with PyTorch SDPA, because the packed attention and audio layer graphs are CUDA-only. Silero VAD needs `silero-vad>=6.2.3`, which the XPU install requires.

**Launch**

```bash
sgl-omni serve \
  --model-path IndexTeam/Index-Echo-S2TT-2B \
  --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s http://localhost:8000/v1/audio/translations \
  -F file=@Voxt/testdata/eval/zh-plain-1.wav -F language=zh -F response_format=srt
```

**Expected result:** Two SRT cues. The Chinese lines read `今天的天气很好，我们下午去公园散步，` and `晚上一起吃饭吧。`, and the English lines translate them as a walk in the park this afternoon and dinner together tonight.

`Index-Echo-S2TT-9B` loads 16.7 GB of weights, which leaves no KV pool under the automatic memory fraction on a 24 GB card. Add `--translate.engine.mem_fraction_static 0.85` to serve it on one card with a 50,371-token KV pool.

### Nemotron Transcribe (speech-to-text, multi-XPU tensor parallel)

The 62.9 GiB bf16 checkpoint does not fit one 24 GB card, so the single-GPU configuration in the [cookbook](../cookbook/nemotron_transcribe.md) needs tensor parallelism here. Four cards are the minimum: each rank then holds 16.11 GiB of weights, which includes its own copy of the audio perception encoder, and `--mem-fraction-static 0.75` leaves room for the 0.74 GiB mamba cache and a 1.08 GiB KV cache (378101 tokens), measured on Arc Pro B60. Without that fraction the stage refuses to start with "Loaded weights leave no GPU memory for the KV cache".

Install oneCCL 2022.1.2 first:

```bash
pip install --no-deps oneccl==2022.1.2 oneccl-devel==2022.1.2
```

Outside a conda environment, as in the Docker image's `/opt/venv`, also point oneCCL at the environment. Without these two lines the first collective dies with SIGFPE after oneCCL logs "Could not load any plugin", or, where a system oneAPI is on the library path as in that image, the all-reduce is still dropped:

```bash
export CCL_ROOT="$(python -c 'import sys; print(sys.prefix)')"
export LD_LIBRARY_PATH="$CCL_ROOT/lib:$LD_LIBRARY_PATH"
```

`torch==2.14.0+xpu` pins oneCCL 2022.1.1, which drops the tensor-parallel all-reduce from a decode graph and only logs `[onecclAllReduce] caught std::exception: ext_oneapi_get_graph() can only be called on recording queues`. Every graph decode step then runs without its all-reduce, and the launch below answers with one correct token from the eager prefill followed by `<unk>` tokens. To stay on the pinned 2022.1.1, add `--asr.engine.disable_cuda_graph true`. Transcripts are then correct, but decoding is eager: 0.79-0.81 requests/s at 1 concurrent request, against 3.28-3.32 with graphs on 2022.1.2.

**Launch**

```bash
sgl-omni serve \
  --model-path /path/to/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B \
  --asr.tp_size 4 --asr.gpu "[0, 1, 2, 3]" \
  --mem-fraction-static 0.75 \
  --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/transcriptions \
  -F "file=@tests/data/query_to_cars.wav" \
  -F "model=/path/to/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B" \
  -F "response_format=json"
```

Decode graphs capture on XPU for this model and stay on by default, as on CUDA; the four ranks capture batch sizes 1 to 64 in 14 seconds. They are correct only with oneCCL 2022.1.2, as above. The pre-LM audio encoder stays off above one rank, because admission waits on each rank's own encode and the ranks would otherwise admit a request in different steps; each rank encodes inside the forward instead, so a four-rank server encodes the same waveform four times. The audio embedding cache then holds 512 MiB per rank, enough for the longest accepted upload, because the forward would otherwise re-encode the whole upload on every prefill chunk; `--asr.factory.mm_embedding_cache_size_bytes` sets another budget and 0 turns the cache off.

Triton compiles and tunes the decoder's mamba kernels on the first requests, which costs 108 to 232 seconds on an idle host and is not a hang. Those results live in `~/.cache/sglang/triton`, so once it is populated a server reaches its steady-state latency within a few requests. Exclude the first requests of a fresh cache from any measurement.

**Expected result:** The JSON response contains `How many cars are there in the picture?` under `text`.

**MTP draft (opt-in)**

The checkpoint's own MTP layer serves as a NEXTN draft on the same four cards; see [MTP decoding](../cookbook/nemotron_transcribe.md#mtp-decoding) for what it is. CUDA adds it by default only on a GPU with at least 128 GiB, so on XPU it is served on request, by the Hugging Face id at the revision the draft registry pins:

```bash
sgl-omni serve \
  --model-path nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B \
  --asr.tp_size 4 --asr.gpu "[0, 1, 2, 3]" \
  --mem-fraction-static 0.78 \
  --asr.engine.max_running_requests 16 \
  --asr.engine.revision c17667641642c4265ff2b7037dd101b7d4567634 \
  --asr.engine.speculative_algorithm NEXTN \
  --host 0.0.0.0 --port 8000
```

Two of those settings are what a 24 GB card needs beside its rank's weights:

- `--asr.engine.max_running_requests 16` bounds the verify state. To roll the Mamba layers back after a verify, SGLang keeps an fp32 SSM state per draft token for every request slot: 0.76 GB per rank at 16 slots, beside the 0.19 GB mamba cache and the draft's 0.95 GB of weights. At the stock 64 slots and the 0.75 above, the launch stops with "Loaded weights leave no GPU memory for the KV cache".
- `--mem-fraction-static 0.78` pays for that state. At 0.75 the 16-slot launch stops with the same message; at 0.78 the KV pool is 185,540 tokens, 11,596 per slot against 5,908 per slot for the launch above.

With 16 slots the draft still serves more requests per second than the 64-slot launch above at every load from 1 to 64 concurrent requests, where the requests beyond 16 wait for a slot; see [speculative decoding on XPU](#speculative-decoding-dflash-and-dspark-drafts). A burst of 64 concurrent 25-second clips peaked at 23.01 GiB of the fullest card's 23.91 GiB, against 23.03 GiB for the launch above. The server starts in 77 to 79 seconds with warm kernel caches, against 75 to 76 without the draft; the verify graphs capture batch sizes 1 to 16 in 9 to 12 seconds.

The draft needs oneCCL 2022.1.2 for the same reason as the launch above. On the pinned 2022.1.1 its verify graph loses the all-reduce too: every draft token is rejected, and a 5-second clip was still decoding after 280 seconds. With `--asr.engine.disable_cuda_graph true` on 2022.1.1 the draft is correct and 2.4x eager plain decoding at 1 concurrent request (1.88-1.90 requests/s against 0.79-0.81), 2.2x at 16 and 1.07x at 64.

The draft verifies greedily on XPU, so a request that samples more than one token returns HTTP 400.

### Nemotron 3 Diarization (speaker diarization, single XPU)

The Sortformer model serves on the stock defaults, in FP32 as on CUDA.

**Launch**

```bash
sgl-omni serve \
  --model-path nvidia/Nemotron-3-Diarization \
  --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s http://localhost:8000/v1/audio/diarizations -F "file=@conversation.wav"
```

See the [Nemotron 3 Diarization cookbook](../cookbook/nemotron_diarization.md) for the inference profiles and the live WebSocket route.

**Expected result:** The JSON response contains `duration` and the speaker intervals in `segments`.

### Qwen3-TTS (text-to-speech, single XPU)

Qwen3-TTS automatically selects the `intel_xpu` attention backend when the platform and the engine stage device are both XPU. Setting any of `attention_backend`, `prefill_attention_backend`, or `decode_attention_backend` in `server_args_overrides` takes precedence over this default. CPU stages on an XPU host are unaffected.

Qwen3-TTS needs the upstream `qwen-tts` package. The Docker image includes it; in an existing XPU environment,
install it here, because `pyproject_xpu.toml` deliberately does not pin it.
`--no-deps` is required on both lines: `qwen-tts` pins Transformers 4.57.3, which
would replace this project's 5.19.0, and resolving `sox` lifts `numpy` past the
`numba==0.65.1` ceiling. See
[docs/cookbook/qwen3_tts.md](../cookbook/qwen3_tts.md).

```bash
apt-get update && apt-get install -y sox   # the Python sox package shells out to it
pip install --no-deps sox
pip install --no-deps qwen-tts==0.1.1
```

**Base**

**Launch**

```bash
sgl-omni serve --model-path /path/to/Qwen3-TTS-12Hz-1.7B-Base --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"/path/to/Qwen3-TTS-12Hz-1.7B-Base","input":"Hello from Intel XPU.",
       "voice":"default","ref_audio":"/path/to/ref.wav","ref_text":"reference transcript",
       "response_format":"wav"}' -o out.wav
```

**CustomVoice**

`CustomVoice` checkpoints synthesize speech with built-in speakers and need no reference audio. Use the matching config and select a speaker in the request:

**Launch**

```bash
sgl-omni serve \
  --model-path Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --config examples/configs/qwen3_tts_1_7b_customvoice.yaml \
  --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice","input":"Hello from Intel XPU.",
       "voice":"Ryan","task_type":"CustomVoice","language":"English",
       "instructions":"Speak clearly and calmly.","response_format":"wav"}' -o out.wav
```

**VoiceDesign**

The `VoiceDesign` checkpoint synthesizes speech from text and a voice description, so it needs no reference audio. Serve it with its config:

**Launch**

```bash
sgl-omni serve \
  --model-path Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign \
  --config examples/configs/qwen3_tts_1_7b_voicedesign.yaml \
  --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign","input":"Hello, how are you?",
       "voice":"default","task_type":"VoiceDesign",
       "instructions":"A warm, natural young adult voice.","response_format":"wav"}' -o out.wav
```

**Expected result:** Play `out.wav` to hear the input text in the selected voice.

**Codec decoding on XPU**

The stateful incremental codec decoder runs, but the pipeline starts it with
`async_decode: false`, and the vocoder captures its decode graphs during the
asynchronous decode warmup, so none are captured. Capturing the shape set the CUDA
defaults imply has not been shown to pay here yet: on one Arc Pro B60 it ran past
the 600 s stage startup budget, and the engine then ran out of memory on a 24 GB
card once the graphs were resident.

The speaker encoder graphs do capture, on the default bucket ladder, for about 2 s of
extra startup. The reference encoder stays eager whatever the ladder says: its
transformers Mimi encoder reads a mask tensor on the host mid-forward, which a capture
cannot record, so the platform declines that one capability and the batcher logs
`qwen3_tts_reference_encoder_graph resolved=eager`.

To try the fast path, turn the asynchronous path back on; `incremental_codec_compile`
is worth dropping with it, since compiling the codec kernels is what dominated that
startup:

```yaml
stages:
  vocoder:
    factory:
      async_decode: true
      incremental_codec_compile: false
```

An explicit stage value wins over the pipeline default. See the platform-neutral
defaults in [docs/cookbook/qwen3_tts.md](../cookbook/qwen3_tts.md).

### Higgs Audio v3 (text-to-speech, single XPU)

Serves on the stock defaults. The codec decodes eagerly on XPU, where graph replay barely beats eager decode.

**Launch**

```bash
sgl-omni serve \
  --model-path bosonai/higgs-audio-v3-tts-4b \
  --allowed-local-media-path docs/_static/audio \
  --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"bosonai/higgs-audio-v3-tts-4b","voice":"default","input":"Hello from Intel XPU."}' \
  -o out.wav
```

See the [Higgs cookbook](../cookbook/higgs_tts.md) for voice cloning, streaming and inline control tokens.

**Expected result:** Play `out.wav` to hear the input.

### Ming-3.0-TTS (text-to-speech, single XPU)

Both checkpoints serve on the stock defaults, one card each. Replace the model path with `inclusionAI/Ming-3.0-tts-0.5B` for the dense checkpoint.

**Launch**

```bash
sgl-omni serve \
  --model-path inclusionAI/Ming-3.0-tts-tiny \
  --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"inclusionAI/Ming-3.0-tts-tiny","input":"Get the trust fund to the bank early.",
       "response_format":"wav","seed":123}' -o out.wav
```

See the [Ming-3.0-TTS cookbook](../cookbook/ming3_tts.md) for voice cloning and streaming.

**Expected result:** Play `out.wav` to hear the input.

### AuK (speech generation and editing, single XPU)

Run one checkpoint at a time:

**Launch**

```bash
ZE_AFFINITY_MASK=0 sgl-omni serve \
  --model-path tencent/AuK \
  --host 0.0.0.0 --port 8000
```

**Launch**

```bash
ZE_AFFINITY_MASK=0 sgl-omni serve \
  --model-path tencent/AuK-Flash \
  --host 0.0.0.0 --port 8000
```

With either server, generate a 24 kHz WAV from text and voice instructions. Without reference audio, `stage_params.auk_engine.gen_seconds` is required:

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"Welcome home.","instructions":"A warm, relaxed voice.",
       "stage_params":{"auk_engine":{"gen_seconds":3}},
       "seed":1234,"response_format":"wav"}' -o out.wav
```

AuK uses 32 sampling steps by default; AuK-Flash uses its fixed four-step recipe. See the [AuK cookbook](../cookbook/auk.md) for voice cloning and speech editing through `/generate`.

**Expected result:** Play `out.wav` to hear a 24 kHz recording of the input text.

**Serial offload**

`--stage-offload-components conditioning,dit,vae` keeps one AuK component on the card at a time. It needs `torch_memory_saver` built for XPU, as described for MiniMax Music 3 below:

```bash
ZE_AFFINITY_MASK=0 sgl-omni serve --model-path tencent/AuK --port 8000 \
  --stage-offload-components conditioning,dit,vae \
  --conditioning.factory.serial_offload_cache_dir /path/on/local/disk
```

On an Arc Pro B60, peak device memory falls from about 21 GiB to 16 GiB, and the DiT and VAE phases use under 5 GiB. Each request spends about 2.2 s bringing components back (1.4 s for the 13.9 GiB text encoder), so a 3-second clip takes about 3.4 s instead of 1.1 s. The audio is byte-identical to the resident server. The DiT step graph stays off under offload on XPU, for the same driver reason as MiniMax Music 3's AR graph.

### Fun-CosyVoice3 (text-to-speech, single XPU)

Fun-CosyVoice3 needs the `[fun-cosyvoice3]` extra and the CosyVoice sources. Install the
extra through the helper above, not with `pip install -e ".[fun-cosyvoice3]"`, which would
resolve the CUDA project file. Then clone CosyVoice with its Matcha-TTS submodule as in
[docs/cookbook/fun_cosyvoice3.md](../cookbook/fun_cosyvoice3.md#prerequisites) and add both to
`PYTHONPATH`; `sox` is not needed.

```bash
scripts/xpu/install_xpu.sh --extras fun-cosyvoice3
export PYTHONPATH="${COSYVOICE_PATH}:${COSYVOICE_PATH}/third_party/Matcha-TTS:$PYTHONPATH"
```

**Launch**

```bash
sgl-omni serve --model-path FunAudioLLM/Fun-CosyVoice3-0.5B-2512 --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"FunAudioLLM/Fun-CosyVoice3-0.5B-2512","input":"Hello from Intel XPU.",
       "ref_audio":"/path/to/ref.wav","ref_text":"reference transcript"}' -o out.wav
```

**Expected result:** Play `out.wav` to hear the input in the reference voice.

### Index-Echo S2ST (speech-to-speech translation, single XPU)

Index-Echo S2ST needs the `[fun-cosyvoice3]` and `[index-echo-s2st]` extras and the CosyVoice sources from the Fun-CosyVoice3 section above. `pyopenjtalk==0.4.1` has no wheel, so pip builds it with CMake and a C++ compiler. The helper builds without isolation, so install Cython first. `Index-Echo-S2ST-2B` serves on the [cookbook](../cookbook/index_translate.md#dubbing) defaults with all four stages on one card, which holds 6.8 GiB idle and 13.2 GiB under eight concurrent dubs, measured on Arc Pro B60. The translator and the speech generator capture their decode graphs as on CUDA, the speech generator prefills eagerly, and the audio tower attends over each recording with PyTorch SDPA. The speech generator serves without the Fun-CosyVoice3 draft, and the vocoder without the Flow prefix cache, because both are NVIDIA-only defaults.

```bash
pip install cython
scripts/xpu/install_xpu.sh --extras fun-cosyvoice3,index-echo-s2st
export PYTHONPATH="${COSYVOICE_PATH}:${COSYVOICE_PATH}/third_party/Matcha-TTS:$PYTHONPATH"
```

**Launch**

```bash
sgl-omni serve --model-path IndexTeam/Index-Echo-S2ST-2B --host 0.0.0.0 --port 8000
```

**Request**

```python
import base64, json, urllib.request

audio = base64.b64encode(open("Voxt/testdata/eval/zh-plain-1.wav", "rb").read()).decode()
body = {
    "model": "IndexTeam/Index-Echo-S2ST-2B",
    "modalities": ["text", "audio"],
    "audio": {"format": "wav"},
    "stage_params": {"translate": {"target_language": "en"}},
    "messages": [{"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"format": "wav", "data": audio}}]}],
}
request = urllib.request.Request("http://localhost:8000/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
message = json.load(urllib.request.urlopen(request))["choices"][0]["message"]
print(message["content"])
open("dub.wav", "wb").write(base64.b64decode(message["audio"]["data"]))
```

**Expected result:** The script prints `The weather is great today. Let's go for a walk in the park this afternoon, and have dinner together in the evening.`, and `dub.wav` is a 24 kHz mono WAV of about 7 seconds that speaks it.

### dots.tts (text-to-speech, single XPU)

The XPU installation includes `dots.tts==0.2.1`.
All three checkpoints were validated on one 24 GB Intel Arc Pro B60 with bf16,
`mem_fraction_static=0.20`, and `max_generate_length=500`:

| Checkpoint | Config | `num_steps` | `max_running_requests` tested |
|---|---|---|---|
| `dots-studio/dots.tts-mf` | `examples/configs/dots_tts.yaml` | 4 | 4 |
| `dots-studio/dots.tts-soar` | `examples/configs/dots_tts_soar.yaml` | 10 | 1 |
| `dots-studio/dots.tts-base` | `examples/configs/dots_tts_soar.yaml` | 10 | 1 |

For MF on B60, lower the config's default 16 request slots to the 4 slots used in validation. Keep the checkpoint revision pinned by the config:

**Launch**

```bash
ZE_AFFINITY_MASK=0 sgl-omni serve \
  --config examples/configs/dots_tts.yaml \
  --latent_engine.engine.max_running_requests 4 \
  --latent_engine.engine.cuda_graph_max_bs 4 \
  --allowed-local-media-path docs/_static/audio \
  --host 0.0.0.0 --port 8000
```

SOAR and base support continuous batching and their config defaults to 8 request slots. On the 24 GB B60 used for validation, reduce the config to the tested single request:

**Launch**

```bash
ZE_AFFINITY_MASK=0 sgl-omni serve \
  --model-path dots-studio/dots.tts-soar \
  --config examples/configs/dots_tts_soar.yaml \
  --latent_engine.engine.max_running_requests 1 \
  --latent_engine.engine.cuda_graph_max_bs 1 \
  --allowed-local-media-path docs/_static/audio \
  --host 0.0.0.0 --port 8000
```

For base, use the same command with `--model-path dots-studio/dots.tts-base`. At the default 8 slots and 500 generation patches, the SOAR acoustic pools require 28.34 GiB, plus 15% admission headroom; use a larger device or lower the slot count or generation length.

The `disable_cuda_graph` and `cuda_graph_max_bs` config names also control
SGLang backbone decode graphs on XPU. The configs enable them; use
`--latent_engine.engine.disable_cuda_graph true` for eager backbone decode.
On XPU the batched acoustic tail uses the Triton cached attention and captures
graphs for one request; batches of two or more run eager, because XPU tail
graphs at batch 2 and 4 hung the card under four concurrent MF requests. The
vocoder's incremental AudioVAE likewise captures graphs for one stream. Against
the eager path, MF served 200 Seed-TTS EN requests at 4 concurrent at 0.273
requests/s and 2.75% WER (eager: 0.255 and 2.56%), and SOAR 100 at 1 concurrent
at 0.107 requests/s and 1.09% WER (eager: 0.105 and 1.09%). The tail's memory
admission precheck queries free XPU memory and rejects oversized pools before
allocation.
Lower `max_running_requests` and/or
`max_generate_length` explicitly; `mem_fraction_static` only budgets
the backbone KV cache.

Each request needs one reference clip and its matching transcript:

**Request**

```bash
curl -sS -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "dots-studio/dots.tts-mf",
    "input": "Have a nice day and enjoy south california sunshine.",
    "references": [{
      "audio_path": "docs/_static/audio/male-voice.wav",
      "text": "Hey, Adam here. Let'\''s create something that feels real, sounds human, and connects every time."
    }],
    "seed": 42
  }' \
  --output output.wav
```

Set `model` to the checkpoint being served. The validation runs produced
48 kHz mono audio and passed ASR checks against the requested text.
See the [dots.tts cookbook](../cookbook/dots_tts.md) for streaming and
solver parameters.

**Expected result:** Play `output.wav` to hear the generated 48 kHz mono audio.

### Zonos2 (MoE TTS, single XPU)

Zonos2 needs the Descript DAC codec. `--no-deps` is required:
`descript-audiotools==0.7.2` pins `protobuf<3.20`, which would downgrade this
environment's `protobuf` to 3.19.6. The other packages on the line are the codec's
own dependencies.

```bash
pip install --no-deps "descript-audiotools==0.7.2" "descript-audio-codec==1.0.0" \
  argbind julius pyloudnorm pystoi torch-stoi flatten-dict randomname \
  ffmpy fire markdown2 importlib_resources \
  tensorboard tensorboard-data-server absl-py Markdown Werkzeug
python -c "import dac; print('ok')"
```

Voice cloning transcodes the reference clip with **ffmpeg**, so `ffmpeg` must be on
`PATH`. Then serve — `params.json` auto-selects the architecture, so `--model-path`
is all that is needed:

**Launch**

```bash
sgl-omni serve --model-path Zyphra/zonos2 --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"Hello from Intel XPU.",
       "references":[{"audio_path":"/path/to/ref.wav","text":"reference transcript"}]}' \
  -o out.wav
```

On XPU, Zonos2 keeps its MoE experts in bf16 and leaves `torch.compile` off; decode
graphs stay on by default. All three are applied automatically.

**Expected result:** Play `out.wav` to hear the input in the reference voice.

### Zonos3 (text-to-speech, single XPU)

Zonos3 needs no model-specific dependencies. `params.json` auto-selects the
architecture, so `--model-path` is all that is needed.

**Launch**

```bash
sgl-omni serve --model-path Zyphra/ZONOS3-Mini --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"Hello from Intel XPU."}' \
  -o out.wav
```

Reference audio is optional and needs no transcript; add `references` as in
[Zonos2](#zonos2-moe-tts-single-xpu) to clone a voice. The codec's trunk graphs
are captured before serving, which adds about 20 s to startup on one Arc Pro B60
and is applied automatically.

**Expected result:** Play `out.wav` to hear the generated 44.1 kHz mono audio.

### Voxtral TTS (text-to-speech, single XPU)

Voxtral TTS needs no extra install; `mistral_common[audio]` is in the XPU manifest.
On XPU the generation stage runs eager, with CUDA graphs and `torch.compile` off,
and Async Decode stays on. The default memory settings fit one 24 GB Arc Pro B60.

**Launch**

```bash
sgl-omni serve \
  --model-path mistralai/Voxtral-4B-TTS-2603 \
  --config examples/configs/voxtral_tts.yaml \
  --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"mistralai/Voxtral-4B-TTS-2603","voice":"casual_male","input":"Hello from Intel XPU."}' \
  -o out.wav
```

Preset voices, streaming and the other request fields follow the
[Voxtral TTS cookbook](../cookbook/voxtral_tts.md).

**Expected result:** Play `out.wav` to hear the generated 24 kHz mono audio.

### Haru (full-duplex speech-to-speech, single XPU)

Haru needs no extra packages beyond the core install from the helper above. Only Haru-4B is
validated on XPU; Haru-122B-A10B-Preview needs about 247 GB of weights. On XPU the stage pins
`mem_fraction_static` to 0.85, because a 24 GB card cannot hold SGLang's automatic activation
reserve. Leave `--codec_backend` at `auto`, which picks the torch codec here: `triton` replays
CUDA graphs, so off CUDA the stage fails at startup. A long character card is bounded by the
session-open deadline rather than by memory — an 8k-character card prefills in about 6 s, while
a 28k-character card overruns the fixed 30 s session-open deadline, which no flag raises, and
the session closes with `session_open_timeout`.

**Launch**

```bash
sgl-omni serve \
  --model-path higurashi-ai/Haru-4B \
  --enable-realtime \
  --host 0.0.0.0 --port 8000
```

**Request**

Haru serves `/v1/realtime` only, so check readiness and then drive the session over the
WebSocket as in the [Haru cookbook](../cookbook/haru.md#connect-over-v1realtime).

```bash
curl -fS http://localhost:8000/v1/realtime/capabilities
curl -fS http://localhost:8000/health
```

**Expected result:** `capabilities` reports `"native_full_duplex":true`, and `/health` turns
`healthy` once warmup finishes. A session then answers each 3,200-sample 24 kHz PCM16 caller
frame with one frame of its own, about 60 ms per frame on one Arc Pro B60 against the 133 ms
budget. Two concurrent sessions fit on one Arc Pro B60 when launched with `--max_sessions 2`; a third is then refused with HTTP 503. The default limit is one session.

### Fish Audio S2-Pro (text-to-speech, single XPU)

Install the Descript packages with `--no-deps` to avoid the outdated `protobuf<3.20` constraint, then install their runtime dependencies separately.

```bash
pip install --no-deps descript-audio-codec==1.0.0 descript-audiotools==0.7.2
pip install argbind einops ffmpy flatten-dict hydra-core importlib-resources \
  julius markdown2 pyloudnorm pystoi randomname rich tensorboard torch-stoi
hf download fishaudio/s2-pro
```

The S2-Pro engine defaults to `mem_fraction_static=0.85`. On a 24 GB Intel Arc Pro B60, this allocated 12.6 GiB to the KV cache and left 3.7 GiB for the reference encoder and vocoder. An 8-second utterance ran out of memory.

The launch command below uses `0.55`, which left 10.8 GiB available and kept a 39,843-token KV cache on the same card. Adjust this value for other cards. Fast-AR uses PyTorch SDPA on XPU with CUDA graphs and `torch.compile` disabled by default.

**Launch**

```bash
sgl-omni serve \
  --model-path fishaudio/s2-pro \
  --config examples/configs/s2pro_tts.yaml \
  --tts_engine.engine.mem_fraction_static 0.55 \
  --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"fishaudio/s2-pro","voice":"default","input":"Hello, how are you?"}' \
  -o out.wav
```

Voice cloning through `references` and streaming with `"stream": true` and `"response_format": "pcm"` both work as documented in the [cookbook](../cookbook/fishaudio_s2_pro.md).

**Expected result:** `out.wav` holds 44.1 kHz mono speech of the requested text.

### Fish Audio Drama 3 (MoE TTS, multi-XPU tensor parallel)

The codec loader needs the Descript packages and Hydra, which are not part of the XPU manifest: `descript-audiotools` caps `protobuf<3.20`, and the manifest's `onnx` needs `protobuf>=4.25.1`, so naming them as an extra would leave the whole XPU install unresolvable. That cap is stale — the only protobuf use in `descript-audiotools` is a function-local import inside its optional ViSQOL metric, and the `tensorboard` it depends on itself requires `protobuf>=6.31.1` — so install the two packages without their dependency metadata and name their real runtime dependencies instead:

```bash
pip install --no-deps descript-audio-codec==1.0.0 descript-audiotools==0.7.2
pip install argbind einops ffmpy flatten-dict hydra-core importlib-resources \
  julius markdown2 pyloudnorm pystoi randomname rich tensorboard torch-stoi
hf download fishaudio/drama-3
```

The second command covers what the codec loader imports and lets pip keep the protobuf the rest of the XPU stack already uses. `descript-audiotools` also declares `ipython` and `matplotlib`, which only its notebook and plotting helpers import, so they are left out.

The 37.0 GiB of engine weights do not fit one 24 GB card, so the single-GPU configuration in the cookbook needs tensor parallelism here. Four ranks hold 9.69 GiB of weights each, measured on Arc Pro B60, which leaves room for the KV cache at the stock `tts_engine` memory fraction. The vocoder needs a larger share than its 0.15 default: 0.15 of a 24 GB card is 3.59 GiB, and after 2.90 GiB of weights and graphs that leaves 371 padded frames per decode, fewer than one `max_new_tokens=2048` request, so the stage refuses to start. The `drama-3-int4` checkpoint does not run on XPU, because its int4 weights have no XPU kernel; it runs on CUDA and on [Intel CPU](../cookbook/fishaudio_drama3/platforms.md#intel-cpu).

**Launch**

```bash
sgl-omni serve \
  --model-path fishaudio/drama-3 \
  --tts_engine.tp_size 4 --tts_engine.gpu "[0, 1, 2, 3]" \
  --preprocessing.gpu 4 \
  --vocoder.gpu 5 \
  --vocoder.gpu_memory_fraction 0.45 \
  --host 0.0.0.0 --port 8000
```

A tensor-parallel stage needs an explicit card list, so `--tts_engine.gpu` is required alongside `tp_size`.

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"Hello, how are you?"}' \
  -o out.wav
```

Voice cloning through `references` and streaming with `"stream": true` and `"response_format": "pcm"` both work as documented in the cookbook. The GDN prefill graphs stay off on XPU: Level Zero loses the device in the captured extend's `chunk_gated_delta_rule_fwd_h` kernel at the 512-token bucket, and the startup log reports that they are off. Prefill, first-frame and vocoder window graphs all capture normally. The codebook samplers, the fused tower layers and the codec transformer run their PyTorch paths, as on any non-CUDA platform, and each logs that at startup.

**Expected result:** `out.wav` holds 44.1 kHz mono speech of the requested text.

### Fish Audio Realtime1-Mini (turn-based voice agent, six XPUs)

Install the [S2-Pro packages](#fish-audio-s2-pro-text-to-speech-single-xpu) and `aiohttp`, then download the three checkpoints as the [cookbook](../cookbook/fishaudio_realtime1_mini.md#install-and-download-checkpoints) shows and run the commands below from the repository root.

The three services need six 24 GB cards. The BF16 Thinker does not fit one card, so its native SGLang engine runs tensor parallel over four: `--thinker.runtime_gpu_ids` lists the cards and `--thinker.gpu` names the first. `--thinker.tp_size` does not apply, because the stage starts the engine ranks itself. On Arc Pro B60 the stock memory fraction left 1.05 GiB free on the first card, which also holds the audio encoder, and 5.7 GiB on each of the other three. S2-Pro takes one card at the memory fraction from its own section. The ATD engine in the checkpoint loads in FP32 on any device other than CUDA, 18.2 GiB on Arc Pro B60, so the session takes its own card instead of sharing S2-Pro's.

**Launch**

```bash
# Thinker on cards 0-3
HF_HUB_OFFLINE=1 sgl-omni serve \
  --config examples/fish_realtime/thinker.yaml \
  --thinker.factory.trust_checkpoint_code true \
  --thinker.gpu 0 --thinker.runtime_gpu_ids "[0, 1, 2, 3]" \
  --model-name fishaudio/realtime1-mini-thinker --host 127.0.0.1 --port 8003

# S2-Pro on card 4
sgl-omni serve --config examples/configs/s2pro_tts.yaml \
  --model-path checkpoints/s2-pro --model-name fishaudio/s2-pro \
  --tts_engine.engine.mem_fraction_static 0.55 \
  --preprocessing.gpu 4 --tts_engine.gpu 4 --vocoder.gpu 4 \
  --host 127.0.0.1 --port 8005

# Session with ATD on card 5
HF_HUB_OFFLINE=1 sgl-omni serve \
  --config examples/fish_realtime/session.yaml \
  --model-path "$PWD/checkpoints/realtime1-mini-thinker" \
  --fish_atd.factory.checkpoint_dir "$PWD/checkpoints/realtime1-mini-atd" \
  --fish_atd.factory.trust_checkpoint_code true --fish_atd.gpu 5 \
  --enable-realtime --host 127.0.0.1 --port 8000
```

Talk to the session as the cookbook describes; `semantic_vad`, `server_vad` and manual commits all work.

**Expected result:** `curl -fsS http://127.0.0.1:8000/v1/realtime/capabilities` reports `"interaction":"turn_based"`. On Arc Pro B60 a warm session played its first reply audio 4.2-5.5 s after the last speech sample: ATD ended the turn after 1.1-1.5 s, and the first audio followed 3.0-4.3 s later, about 1.1 s of it for the Thinker's reply and the rest for S2-Pro, whose graphs are off on XPU. The reply then streamed in 40 ms deltas. Each 320 ms ATD step took about 140 ms. The first Thinker request took about two minutes while Triton compiled its kernels, and about 25 s after a restart with the kernel cache warm.

### Streaming Cascade (turn-based voice agent, three XPUs)

The profile `qwen3-asr-qwen3-tts-base-clone-xpu` is [`qwen3-asr-qwen3-tts-base-clone`](../developer_reference/full_duplex_guide.md#streaming-cascade) with each service on a 24 GB card of its own: `chat` (Qwen3-4B-Instruct-2507) on the first card, `asr` (Qwen3-ASR-1.7B) on the second and `tts` (Qwen3-TTS-12Hz-1.7B-Base) on the third, each with `--mem-fraction-static 0.60`, the placement the [ELLSA 2 section](#ellsa-2-body-and-face-motion-stage-single-xpu) measured. The source profile's 0.30 would leave Qwen3-4B 7.2 GiB of a 23.91 GiB Arc Pro B60, under its 7.5 GiB of weights. Download the checkpoints and build the aligner venv as the [Streaming Cascade steps](../developer_reference/full_duplex_guide.md#streaming-cascade) show; the recognizer serves with its DFlash draft on XPU as on CUDA, so also download `wilsonzheng0327/Qwen3-ASR-1.7B-dflash` at the revision `sglang_omni/speculative/draft_registry.py` pins.

The profile pins a service with `env: {ZE_AFFINITY_MASK: ...}`, where CUDA profiles use `CUDA_VISIBLE_DEVICES`. Each index counts among the cards the caller's `ZE_AFFINITY_MASK` lists, in ascending order, since Level Zero lists the cards of a mask in ascending order whatever order the mask names them in. With no caller mask, an index reaches the service as written, with no bounds check. An empty or malformed value, which Level Zero would read as every card or crash on, and an index past the cards the caller's mask lists stop the launch before that service starts. The services start in the profile's order: the `gpu_aware` startup policy places services by `CUDA_VISIBLE_DEVICES` only.

**Launch**

```bash
PYTHONPATH=. aligner-venv/bin/python examples/streaming_cascade/alignment_worker.py \
  --model Qwen/Qwen3-ForcedAligner-0.6B --device cpu --language English --port 8010

sgl-omni serve --config examples/streaming_cascade/profiles/qwen3-asr-qwen3-tts-base-clone-xpu/launch.yaml \
  --enable-realtime --port 8765
```

The forced-alignment worker has no XPU path of its own and runs on the CPU.

### SGLive (voice computer use, six XPUs)

The three model services of [SGLive](../cookbook/sglive.md) run on XPU without XPU-specific code. The gateway runs on the CPU of the machine whose screen it operates. Download `Qwen/Qwen3.8-27B`, `Qwen/Qwen3-ASR-1.7B` and `openbmb/MiniCPM-o-4_5`, then run the commands below from the repository root.

The services need six 24 GB cards. Qwen3.8-27B takes 55.6 GB in BF16, so it runs tensor parallel over four. The MiniCPM-o front takes a fifth card for its thinker and shares the sixth with Qwen3-ASR. `SGLIVE_DEVICE=xpu WORK_DIR=/path/to/work bash examples/sglive/scripts/serve_models.sh` runs the same three commands; `LLM_BASE_GPU`, `FRONT_GPU`, `SHARED_GPU` and `ASR_GPU` move them to other cards. With a seventh card, `ASR_GPU=6` keeps Qwen3-ASR from competing with the front's voice.

**Launch**

```bash
# Qwen3.8-27B on cards 0-3
python -m sglang.launch_server \
  --model-path /path/to/Qwen3.8-27B --served-model-name Qwen/Qwen3.8-27B \
  --tp 4 --mem-fraction-static 0.85 --cuda-graph-backend-decode full \
  --attention-backend intel_xpu --disable-radix-cache --enable-priority-scheduling \
  --host 127.0.0.1 --port 28903

# MiniCPM-o front: thinker on card 4, the other stages on card 5
sgl-omni serve --model-path /path/to/MiniCPM-o-4_5 \
  --variant session --max_sessions 1 \
  --thinker.gpu 4 --perception.gpu 5 --talker.gpu 5 --speech.gpu 5 \
  --thinker.engine.attention_backend intel_xpu --talker.engine.attention_backend intel_xpu \
  --enable-realtime --host 127.0.0.1 --port 28900

# Qwen3-ASR on card 5
sgl-omni serve \
  --model-path /path/to/Qwen3-ASR-1.7B --model-name Qwen/Qwen3-ASR-1.7B \
  --asr.gpu 5 --mem-fraction-static 0.25 --asr.engine.disable_speculative_decoding true \
  --host 127.0.0.1 --port 28902
```

- Decode graphs are opt-in on XPU. On four Arc Pro B60s they cut the 27B's decode from 87-127 ms to 48 ms per token, and the `intel_xpu` attention backend cut it to 37 ms, both with identical greedy output. Across ranks the graphs are correct only with oneCCL 2022.1.2, as the [Nemotron Transcribe section](#nemotron-transcribe-speech-to-text-multi-xpu-tensor-parallel) explains; on 2022.1.1 leave out `--cuda-graph-backend-decode full`.
- On SGLang 1.0.0 the `intel_xpu` backend needs `--disable-radix-cache` for this model: with the prefix cache on, the server stops with `MambaComponent requires page_size=1 when mamba_extra_buffer is disabled, got 128`. With it off, leave the gateway's `LISTEN_PREFILL` unset, because a prefilled screen is not reused.
- SGLang 1.0.1 has the prefix cache and `intel_xpu` together. Install it in an environment of its own, because SGLang-Omni stays on 1.0.0, and pass its Python as `LLM_PYTHON` to `serve_models.sh`, which then also turns on the 27B's MTP drafting. On four Arc Pro B60s the time from the end of speech to the first action fell from 5.4-6.0 s to 2.4-2.5 s with the prefix cache, and to 1.9 s with drafting as well.
- Qwen3-ASR loads its DFlash draft by default when it is served by its Hub ID or from a Hugging Face cache snapshot. The command turns it off to keep the memory measured here. The cookbook's `--mem-fraction-static 0.06` is a share of an H200 and refuses to start on a 24 GB card.

**Gateway**

Install the gateway packages as the [cookbook](../cookbook/sglive.md#start-the-gateway) shows, then enable the front with `--front-ws`:

```bash
cd examples/sglive
python -m gateway --front-ws ws://127.0.0.1:28900/v1/realtime
```

When the XPU host is remote, add `-L 28900:127.0.0.1:28900` to the cookbook's `ssh` tunnel, which forwards only 28902 and 28903. The [SGLive README](https://github.com/sgl-project/sglang-omni/tree/main/examples/sglive#intel-xpu) has the setup step by step and the choice of the front's voice. With the gateway running, `http://127.0.0.1:8900/xpu` is the Intel XPU client, where you can open any website, operate it by mouse, keyboard or voice, and see the device that the 27B's server reports.

**Expected result:** Spoken into the gateway as recorded 16 kHz speech, "Please fill in the form. The name is Ada Lovelace, the email is ada at example dot com. Choose the Agents track, tick the vegetarian lunch box, then submit it." makes `examples/sglive/testpage/form.html` show `SUBMITTED {"name":"Ada Lovelace","email":"ada@example.com","track":"Agents","lunch":true}`, while the front answers by voice. Over eight spoken requests on Arc Pro B60 the first action came 5.1-7.4 s after the end of speech, most of it the prefill of the 1,400-2,400-token router and screenshot prompts, and "等等" stopped a running task within 0.4-0.7 s. Only the browser mode was validated, on the Linux XPU host.

### PersonaPlex (speech-to-speech, single XPU)

Follow the [PersonaPlex prerequisites](../cookbook/personaplex.md#prerequisites)
to accept the checkpoint license and download the model. PersonaPlex was
validated on one 24 GB Intel Arc Pro B60 with
`--lm.engine.mem_fraction_static 0.70`. Pick the XPU with `ZE_AFFINITY_MASK`:

**Launch and request**

```bash
ZE_AFFINITY_MASK=0 python examples/run_personaplex.py \
  --model-path nvidia/personaplex-7b-v1 \
  --audio /path/to/caller.wav \
  --voice NATF2 \
  --text-prompt "You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way." \
  --out reply.wav \
  --lm.engine.mem_fraction_static 0.70
```

**Expected result:** Play `reply.wav` to hear the model’s spoken reply.

The backbone's decode step and the Depformer replay XPU graphs, captured in about 4 s at startup. With the `kyutai/moshiko-pytorch-bf16` backbone a 10 s recording took 5.9 to 6.1 s, against 8.8 to 10.6 s with `--lm.engine.disable_cuda_graph true`, and a seeded reply transcribed the same either way.

### Moshi (full-duplex speech-to-speech, single XPU)

Follow the [Moshi prerequisites](../cookbook/moshi.md#prerequisites) to download `kyutai/moshiko-pytorch-bf16`; it needs no license or login. One 24 GB Intel Arc Pro B60 holds one live conversation.

**Launch**

```bash
sgl-omni serve \
  --model-path kyutai/moshiko-pytorch-bf16 \
  --variant session \
  --enable-realtime \
  --port 8000 \
  --lm.engine.mem_fraction_static 0.80
```

The default `mem_fraction_static` of 0.3 is below the model's weights on a 24 GB card. At 0.80 the KV cache covers the whole 8192-position context, about 10.9 minutes of conversation, and the three stages hold 21.3 GiB of the card. At 0.70 it holds 4437 positions, about 5.9 minutes.

**Request**

```bash
curl -fS http://127.0.0.1:8000/v1/realtime/capabilities
```

**Expected result:** The response contains `"native_full_duplex":true` and `"native_unit_ms":80`. Talk to the model through the [realtime playground](../cookbook/moshi.md#live-full-duplex-serving), which works unchanged.

Every stage of a live frame replays an XPU graph: Mimi encode, the backbone, the Depformer and Mimi decode. On one B60, with a microphone streaming 80 ms frames in real time, each reply frame arrived a median 75 ms after its input frame, and conversations stayed live until they filled the context. A throwaway conversation warms every stage up before the server reports ready, which adds 1.5 to 5 s to the startup; without it the first conversation opens 0.8 to 1 s behind. With `--lm.engine.disable_cuda_graph true` a frame takes about 95 ms and the conversation falls behind the clock.

When input waits, a frame takes 57 to 59 ms, so a conversation that fell behind recovers about 3.5 s per 10 s. `--lm.engine.quantization fp8` stores the backbone's weights in FP8 and takes 53 ms; its answers were compared on 20 questions only. See [Realtime capacity on Intel XPU](../cookbook/moshi.md#realtime-capacity-on-intel-xpu) for the measurements, CPU placement and what happens under overload.

Two conversations on one card do not keep up, with any stage placement, so leave `--max_sessions` at 1 and run one server per card; a second caller gets HTTP 503.

Offline requests take the same `--lm.engine.mem_fraction_static` flag with the [cookbook's commands](../cookbook/moshi.md#offline-and-http-serving). A 45 s recording took 26 s.

### MIBURI (speech-to-speech with body motion, single XPU)

Follow the [MIBURI prerequisites](../cookbook/miburi.md#prerequisites) to accept the checkpoint licenses and download `m-hamza-mughal/miburi-release-checkpoints` and the `kyutai/moshiko-pytorch-bf16` speech backbone. MIBURI needs no XPU-specific configuration beyond the speech stage's memory budget, and its gesture frame captures an XPU graph on the stock defaults. Speech and gesture share one card, as on CUDA.

The speech backbone's weights took 14.57 GiB of a 23.91 GiB Arc Pro B60, so the budget the stage shares with a PersonaPlex session, `mem_fraction_static` 0.3, leaves nothing for the KV cache and the stage refuses to start with "Loaded weights leave no GPU memory for the KV cache ... Raise --mem-fraction-static above 0.610". Raise it on the command line, as the PersonaPlex launch above does; 0.70 is the value this card was validated with, not an XPU-wide default, and a card of another size needs its own.

**Launch**

```bash
python -m sglang_omni.cli serve \
  --model-path m-hamza-mughal/miburi-release-checkpoints \
  --enable-realtime --port 8000 \
  --lm.engine.mem_fraction_static 0.70
```

The option is a stage path, so it is spelled with dots and underscores. The dash form `--lm.engine.mem-fraction-static` becomes a free-form `mem-fraction-static` engine key, rides into the stage's `server_args_overrides`, and SGLang's `ServerArgs` refuses it with `TypeError: Unexpected keyword argument 'mem-fraction-static'` before any weights load.

**Request**

```bash
curl -fS http://127.0.0.1:8000/v1/realtime/capabilities
```

**Expected result:** The response contains `"plugin_output_ports":[{"modality":"motion","format":"smplx_motion","params":{"fps":25}}]`, and the realtime playground in the [cookbook](../cookbook/miburi.md#talk-to-miburi) draws the body. At 0.70 the card held the 14.57 GiB of weights and a 4437-token KV cache (K and V 1.08 GB each), and the gesture stage added 0.86 GiB of weights, 0.91 GiB reserved once its frame graph is captured; the server was ready 37 to 45 s after launch over three starts.

Streaming a 10 s recording through `benchmarks/eval/miburi_gesture_session.py` returned a motion chunk on every one of its 126 reply frames and 252 SMPL-X frames of 271 features against 10.08 s of reply audio, exactly 25 fps, on each of three starts. In that layout the conversation does not keep up with its 80 ms frame clock: Mimi encode, the speech LM and gesture run as three processes that time-slice the card, and reply frames arrived a median of more than 300 ms apart. For live conversation, run Mimi encode and gesture in the speech LM's process:

```bash
python -m sglang_omni.cli serve \
  --model-path m-hamza-mughal/miburi-release-checkpoints \
  --enable-realtime --port 8000 \
  --lm.engine.mem_fraction_static 0.70 \
  --mimi_encode.process lm --gesture.process lm
```

Reply frames then arrived a median 75 to 78 ms apart (p95 81 to 88 ms) over two sessions, each with its motion chunk, and none of the client's units were refused. That is only just inside the frame clock, so keep other work off the card.

### ELLSA 2 (body and face motion stage, single XPU)

Follow the [ELLSA 2 prerequisites](../cookbook/ellsa2.md#prerequisites) to download `tsinghua-ee/ELLSA2` and the style clip from `tsinghua-ee/ELLSA2_data`. The `ellsa2_motion` stage needs no XPU-specific configuration: the generator loads in bfloat16 and runs under bfloat16 autocast as on CUDA, the motion tokenizers stay in float32, and the filterbank and the conversion of decoded rotations to SMPL-H pose run on the CPU as on CUDA. `--ellsa2_motion.gpu` selects the stage's card.

The bundled profile `qwen3-asr-qwen3-tts-base-clone-motion` puts every model on one H100, and its own commands start the three services on one card with `--mem-fraction-static` 0.30, 0.15 and 0.15. A fraction is a share of one card, so on a 23.91 GiB Arc Pro B60 the profile's 0.30 leaves the chat service 7.2 GiB, under Qwen3-4B's 7.5 GiB of weights, and it refuses to start with `Loaded weights leave no GPU memory for the KV cache under --mem-fraction-static=0.3. Raise --mem-fraction-static above 0.321`. Give each service a card of its own instead, with the launcher's own placement flag and 0.60 of that card, and start all four on the profile's ports before the cascade, which reuses a service already answering on its port. `--model-name` and `--served-model-name` keep the Hub names the profile's nodes ask for while the weights come from a local copy.

```bash
python -m sglang.launch_server \
  --model-path /path/to/Qwen3-4B-Instruct-2507 \
  --served-model-name Qwen/Qwen3-4B-Instruct-2507 \
  --base-gpu-id 4 --mem-fraction-static 0.60 --port 8000

sgl-omni serve \
  --model-path /path/to/Qwen3-ASR-1.7B --model-name Qwen/Qwen3-ASR-1.7B \
  --asr.gpu 5 --mem-fraction-static 0.60 --port 8002

sgl-omni serve \
  --model-path /path/to/Qwen3-TTS-12Hz-1.7B-Base --model-name Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --config examples/configs/qwen3_tts_1_7b.yaml \
  --tts_engine.gpu 6 --vocoder.gpu 6 --mem-fraction-static 0.60 --port 8005

PYTHONPATH=. aligner-venv/bin/python examples/streaming_cascade/alignment_worker.py \
  --model /path/to/Qwen3-ForcedAligner-0.6B --device cpu --language English --port 8010
```

At 0.60 the three services held 17.2, 15.7 and 16.7 GiB of their cards. The forced-alignment worker has no XPU path of its own and ran on the CPU, from the venv the [cookbook](../cookbook/ellsa2.md#prerequisites) creates for it.

**Launch**

```bash
export ONEDNN_PRIMITIVE_CACHE_CAPACITY=4096
python -m sglang_omni.cli serve \
  --config examples/streaming_cascade/profiles/qwen3-asr-qwen3-tts-base-clone-motion/launch.yaml \
  --enable-realtime --port 8765 \
  --ellsa2_motion.factory.model_path /path/to/ELLSA2 \
  --ellsa2_motion.factory.data_path /path/to/ELLSA2_data \
  --ellsa2_motion.factory.max_open_sessions 3 \
  --ellsa2_motion.gpu 2
```

The motion decoders are convolutions whose input grows over a Session's first 13 blocks, and oneDNN keeps 1024 compiled primitives by default, fewer than those shapes need. Left at the default, one Session's blocks took 806 to 1160 ms at p95 right after the stage started, against 302 to 330 ms with 4096.

**Request**

```bash
curl -fS http://127.0.0.1:8765/v1/realtime/capabilities
```

**Expected result:** The response contains `"plugin_output_ports":[{"modality":"motion","format":"smplh_flame_motion","params":{"fps":30,"follows_replies":true,"reply_media_wait_ms":1000}}]`. With the services already answering, the server was ready 60 s after launch, 12 s of it the stage's warm-up, and the stage held 2.74 GiB of weights, 3.49 GiB reserved.

On one Arc Pro B60 with the stage alone, `benchmarks/eval/ellsa2_streaming.py --device xpu:0` took 216 to 237 ms per block at p50 and 302 to 330 ms at p95 for one Session, and three Sessions kept every block inside its 0.8 s (p95 585 to 659 ms) while four fell behind by 1.2 to 1.6 s, so the launch above sets `max_open_sessions` to 3; the profile's 6 was measured on an H100. A block spends 57 percent of its time in the backbone, which runs the whole sequence once per generated step, and 21 percent in the audio encoder, which re-reads the whole history; both follow the reference and are not XPU-specific. Generating a block under inference mode rather than no-grad took those p50s from 231 and 227 ms to 212 and 208 ms in interleaved pairs, about 9 percent, with the codes and rows unchanged bit for bit. With those four services and the launch above, `benchmarks/eval/ellsa2_motion_e2e.py` passed 5 of 8 spoken questions and 3 of 3 barge-ins over `/v1/realtime`, and one question over `/v1/session`. Every block carried 24 frames with contiguous stamps, no run reported an error, a reply's first motion trailed its audio by 619 to 787 ms at the median, inside the port's 1000 ms, and the closing motion came 0.64 to 0.65 s after a barge-in. The three questions that failed failed only the benchmark's reply-coverage check, because motion is published for every 0.8 s block a reply touches and so ran 0.88 to 1.60 s past replies of 4.6 to 4.8 s; whether a reply crosses that one-block tolerance depends on where its length falls against the block boundaries.

Precision, measured over 12 of the 138 test clips covering every duplex and semantic category, 25 blocks each. Given the same code history, XPU float32 reproduces the CPU's logits to 7e-4 and picks the same code at every one of the 32400 decisions, and XPU bfloat16 picks the same code at 94.5 percent of them. All 1778 disagreements sit where the reference's own top-1 to top-2 margin, 0.042 at the median and 0.79 at its largest, is smaller than the largest logit difference bfloat16 produced, 1.03; where the two agree that margin is 0.484 at the median. Because each block conditions on the codes before it, those flips compound: letting each configuration feed back its own choices leaves bfloat16 agreeing with float32 on about 6 percent of codes and with itself across processes on about 24 percent, while two bfloat16 runs given the same reference history still agree on 98.7 percent.

What that divergence costs in motion is not settled by these measurements. Over those clips the decoded rows keep the root and legs at rest and stay finite, and bfloat16's mean pose amplitude (35.9 degrees against 34.5 in float32), median joint velocity, 99th-percentile acceleration, block-boundary velocity step and expression scale all fall inside the spread of the float32 runs, as does the median rotation distance to the clip's recorded motion (10.9 degrees at the upper body against 11.9). Pairwise, though, a bfloat16 run sits further from float32 than two bfloat16 runs sit from each other: pooled over every frame and moving joint, p50 11.4 to 11.8 degrees against 8.2 to 9.2, p90 34.0 to 35.1 against 29.6 to 33.4, p95 46.8 to 47.2 against 41.3 to 46.0, and that ordering holds on 10 of the 12 clips, while two float32 runs are bit-identical on 10 of 12. So bfloat16's distance from float32 is the same order as its own run-to-run spread but consistently larger, and float32's is not. No one has watched these clips rendered, and nothing here was compared against the reference implementation's own outputs, so treat the distribution figures as evidence that bfloat16 does not degrade these statistics, not as evidence that the difference is imperceptible.

Neither precision is bit-reproducible on this card by default: oneDNN picks GEMM reduction orders that vary run to run once the sequence passes about five blocks. Across fresh processes, float32 free-running reproduced its own codes on 10 of the 12 clips and bfloat16 on none, at 24 percent code agreement. `torch.use_deterministic_algorithms(True, warn_only=True)` made bfloat16 reproduce bit for bit on all 12 clips across fresh processes, at 358 ms per block at p50 instead of 234, so reach for it when a run must be repeatable rather than leaving it on in serving.

One difference is not a precision choice. The style clip is encoded at load by the motion tokenizers, in float32 on either device, and each code is the argmin of a distance the codebook computes as the sum of two squared norms and a matrix product; the encoder's convolutions differ between CPU and XPU by up to 1.2e-3, which flips 15 of the 32400 style codes those 12 clips carry, on 4 of the 12, all of them in the FLAME codebooks and none in the body or hands. Those codes head every block's history, so a flip changes the whole conversation: holding device, precision and audio fixed and swapping only the style codes left generated codes agreeing on 12 to 82 percent, with the pose tracking for a while and then diverging (rotation distance p95 10.9 to 53.4 degrees). It accounts for 4 of the 5 clips where free-running float32 differs between CPU and XPU; the fifth is a clip float32 does not reproduce against itself. `benchmarks/eval/ellsa2_parity.py --style-codes reference` holds the style fixed, but it reads a `<group_id>_style.npy` the harness only writes by running the reference implementation on `cuda:0`, and every mode compares against that run's `<group_id>.npz`, so it takes a CUDA run's outputs and will not run on this card alone.

Every figure above is from one Arc Pro B60 and torch 2.14.0+xpu; there was no CUDA card here to measure against.

### FlashHead (avatar rendering stage, single XPU)

The `flashhead` stage animates a talking head from one portrait and the agent's reply audio, publishing one 512x512 JPEG per frame at 25 fps on the `jpeg_frame` port. It needs `Soul-AILab/SoulX-FlashHead-1_3B` at revision `74d81686a7bd750b276ec1ade295bc4077c5868a`, of which only `Model_Lite/` (5.7 GiB) and `VAE_LTX/` (1.6 GiB) are read, and `facebook/wav2vec2-base-960h` at revision `22aad52d435eb6dbaf354bdad9b0da84ce7d6156`; they download on first start. See [docs/cookbook/flashhead.md](../cookbook/flashhead.md).

The stage needs no XPU-specific configuration. `--flashhead.gpu` selects its card, the transformer and the LTX-Video VAE load in bfloat16 and the wav2vec2 encoder in float32 as on CUDA, the rotary tables are float64 on the device, and the portrait is decoded, scaled and cropped on the CPU by Pillow. Two things differ from CUDA. The chunk's frames are encoded to JPEG on the host, because torchvision encodes on the device through nvjpeg alone; before that the stage raised `encode_jpeg ... Input tensor should be on CPU` and published nothing. And `torch.compile(mode="reduce-overhead")` compiles, but Inductor declines to record the graph (`skipping cudagraphs due to multiple devices: device(type='xpu', index=N)`), so the compiled kernels carry the speed-up on their own. Over two interleaved rounds of the three, a chunk took p50 547 and 684 ms under `reduce-overhead`, 575 and 651 ms under `mode="default"`, and 900 and 948 ms eager, so compiling is worth about 1.6x and the two compile modes do not separate.

Measured on one Arc Pro B60 23.91 GiB with torch 2.14.0+xpu and the stage alone on the card, driving `create_scheduler` and its Session hooks directly. The stage was ready 24.5 s after start with a warm Inductor cache, 12.0 s of it the two warm-up chunks, and 197 s cold, 143 s of it the warm-up. It held 3.99 GiB allocated and 10.93 GiB reserved, peaking at 9.67 GiB allocated while a chunk renders, and reserved memory did not move over 8 further chunks. A 960 ms chunk of 24 frames took p50 561 to 571 ms and p95 569 to 592 ms over three runs of 20 chunks, so RTF 0.58 to 0.60, and a reply's first chunk costs the same as the rest because nothing is captured. Two of the bundled profile's stage options need overriding here. Its `render_lead_ms: 350` is below that p50, so a reply's first chunk misses its lead; pass `--flashhead.factory.render_lead_ms 960`, the stage's own default. Its `max_open_sessions: 2` cannot keep time either, because one thread renders every Session: two overlapping replies need about 1.12 s of rendering per 960 ms chunk, so pass `--flashhead.factory.max_open_sessions 1` on this card. A 5.4 s reply published 145 frames carrying its turn, every one a 512x512 JPEG, 40.0 ms apart, the first at the reply's start plus the render lead; an interrupt mid-reply published one further frame of that turn and then held the picture; and a second Session rendered 73 frames of its own reply while the first kept serving, with no error in either.

A chunk re-rendered from the same state and the same speech is not bit-identical on this card. The transformer, the VAE and the whole of `generate` reproduce bit for bit given the same audio; the wav2vec2 encoder does not, because the feature projection and each encoder layer vary by about 5e-7 in float32 run to run, and the four diffusion steps carry that into the pixels: over three renders of one chunk, the published frames differed by 1.4/255 on average and at most 36/255, on 65 percent of pixels. The frames stay valid and the drift is invisible at that scale, but do not expect a repeated render to match byte for byte.

**Verified**

```bash
pytest tests/unit_test/flashhead/test_flashhead_model.py -v
```

**Unverified on XPU.** The cookbook's bundled profile was not run here: Inkling-2-Mini holds 64.4 GB on its own card in that profile, against 23.91 GiB on a B60, so only the stage was validated. Qwen3-ASR and Qwen3-TTS have XPU sections of their own above; the profile's forced-alignment worker has no XPU path and runs on the CPU, as the ELLSA 2 section notes. Nothing here was compared against a CUDA card, because this host has none.

### SoulX-LiveAct (avatar rendering stage, two XPUs)

The `liveact` stage animates a portrait from the agent's reply audio with an audio-driven Wan2.1 I2V 14B transformer and publishes one JPEG per frame at 20 fps on the `jpeg_frame` port, in chunks of 1.6 s. It needs `Soul-AILab/LiveAct` at revision `1bcdef1d8941edf2a9a6e1d21f5657f0a69fcd37` (54.5 GB without `assets/`) and `TencentGameMate/chinese-wav2vec2-base` at revision `3991242c806928916fff4a8c0e4f76acf661b743`. See [docs/cookbook/liveact.md](../cookbook/liveact.md).

On 24 GB cards the stage fits only on two cards and at a small frame size. Its transformer is 37.8 GB in bf16, and each of the two cards holds all of it while they split the attention heads, so on XPU the transformer blocks keep their linear weights in FP8, about 19 GB, and multiply in bf16: the FP8 GEMM the H100 path runs measured 23x slower than bf16 on a B60. The checkpoint loads on the host and each block is quantized on the card. The KV cache takes 2.46 MB per cache token over the three denoising steps, halved on each of the two cards, so the default 416x720 would need 20 GB per card beside the weights. On two Arc Pro B60 cards the stage is stable at 96x160 with CLIP offloaded; 128x224 ran out of device memory in some runs. For stage-only validation on a host exposing two XPUs, configure `gpu: 0`, `runtime_gpu_ids: [0, 1]` and `allow_child_processes: true`, and pass `--liveact.factory.width 96 --liveact.factory.height 160 --liveact.factory.clip_offload true`. The bundled profile's `gpu: 2` and `runtime_gpu_ids: [2, 3]` reserve the third and fourth visible cards for LiveAct; that cascade deployment is unverified on XPU.

Measured on two Arc Pro B60 23.91 GiB with torch 2.14.0+xpu, driving `create_scheduler` and its Session hooks directly. The stage was ready 173 s after start with a warm Inductor cache and 886 s cold. A chunk took p50 883 to 892 ms, so RTF 0.56, and the first card peaked at 21.35 GiB allocated with 23.04 and 23.6 GiB in use on the two cards. A 5.36 s reply published 128 frames, every one a 96x160 JPEG, 50 ms apart; an interrupt stopped a reply after one chunk; and a second Session rendered its own picture, prompt and seed. Rendered on one B60 and on the CPU with the same FP8 numerics and noise, two chunks differed by 3.3/255 and 6.3/255 on average, less than FP8 itself moves the CPU's output from bf16 (5.7/255 and 15.7/255).

**Unverified on XPU.** The cookbook's bundled profile was not run here: Inkling-2-Mini needs 64.4 GB on its own card. Nothing was compared against a CUDA card.

### Sophon-Realtime (speech-to-speech, single XPU)

Follow the [Sophon-Realtime prerequisites](../cookbook/sophon_realtime.md#prerequisites) to download the model. Its talker is Qwen3-TTS, so it needs the `qwen-tts` package from the [Qwen3-TTS section](#qwen3-tts-text-to-speech-single-xpu). The cookbook's memory fractions are shares of an 80 GB H100; a fraction is a share of one card, so a 24 GB Arc Pro B60 needs the shares below. The 12.1 GiB of weights and both KV pools then take 20.2 GiB at idle and 21.6 GiB under load.

**Launch**

```bash
sgl-omni serve --model-path /path/to/Sophon-Realtime-4B-Flash --host 0.0.0.0 --port 8000 \
  --thinker.gpu_memory_fraction 0.50 --thinker.engine.mem_fraction_static 0.46 \
  --tts_engine.gpu_memory_fraction 0.30 --tts_engine.engine.mem_fraction_static 0.26 \
  --vocoder.gpu_memory_fraction 0.12
```

**Request**

Send the [cookbook's chat request](../cookbook/sophon_realtime.md#serving-over-http); the server accepts the Hub model name when it was launched from a local path.

**Expected result:** The reply comes back as text and 24 kHz audio. With `"stream": true` the first audio chunk arrives about 0.4 s after the request, and a reply is generated in about half its playing time.

The thinker and the talker are separate processes, and two processes on one XPU run their kernels in turn: a talker step that overlaps a thinker step takes 310 to 400 ms on Arc Pro B60 against 23 ms alone, so speech stalls until the reply is written. When both stages share a card, the thinker therefore waits 40 ms between the decode steps of a spoken reply, which is when the talker runs its step. The pause is per decode batch: a batch with no spoken reply is not paused, while a text-only request or a turn question decoding in the same batch as a spoken reply waits with it. `--thinker.factory.spoken_decode_pause_ms 0` turns the pause off.

With a second free XPU, `--tts_engine.gpu 1 --vocoder.gpu 1` gives the talker and the vocoder a card of their own (12.5 GiB and 8.8 GiB in use), and the thinker does not pause. Measured on Arc Pro B60 with streamed replies, medians of 3 to 5 requests; a stall is time a player that starts at the first chunk waits for the next one:

| Layout | First audio | Generation time / audio time | Stalls in a 63 s reply | Stalls with 4 concurrent 9 s replies |
|---|---|---|---|---|
| One card, pause off | 0.66 s | 0.60 | 15.2 s | 5.8 s |
| One card (default) | 0.40 s | 0.48 | 0.6 s | 4.4 s |
| Two cards | 0.25 s | 0.32 | 0 s | 0.05 s |

One card serves one conversation at a time in real time; the remaining 0.6 s falls in the first second of a reply, while the first three chunks arrive. For concurrent conversations use two cards. The vocoder decodes eagerly, as for Qwen3-TTS on XPU: with `--vocoder.factory.async_decode true` its graphs capture, but the first reply never completes.

Sophon-Realtime v2 (29B) needs five cards; its launch and measurements are in the [v2 cookbook](../cookbook/sophon_realtime_v2.md#intel-xpu).

### Nemotron VoiceChat (speech-to-speech, two XPUs)

Follow the [Nemotron VoiceChat prerequisites](../cookbook/nemotron_voicechat.md#prerequisites)
to download the model. Its weights take about 22.6 GB, so on 24 GB Intel Arc Pro B60 cards the
thinker runs on its own card while perception, the talker and the codec share the other. It
needs two free XPUs:

**Launch and request**

```bash
python examples/run_nemotron_voicechat.py \
  --model-path /path/to/NVIDIA-NemotronLabs-VoiceChat-11B \
  --audio /path/to/NVIDIA-NemotronLabs-VoiceChat-11B/turn_taking.wav \
  --out reply.wav \
  --thinker.process thinker --thinker.gpu 1 \
  --thinker.engine.mem_fraction_static 0.90 \
  --talker.engine.mem_fraction_static 0.50
```

**Expected result:** Play `reply.wav` to hear the model’s spoken reply.

**Full-duplex sessions over `/v1/realtime`**

The `session` variant of the [Full-Duplex Guide](../developer_reference/full_duplex_guide.md#native-full-duplex-nemotron-voicechat) uses the same two cards. Run perception and the codec in the talker's process, so the three stages sharing the first card do not time-slice it between processes:

```bash
python -m sglang_omni.cli serve \
  --model-path /path/to/NVIDIA-NemotronLabs-VoiceChat-11B --variant session \
  --enable-realtime --port 8000 \
  --thinker.gpu 1 --thinker.engine.mem_fraction_static 0.90 \
  --perception.process talker --code2wav.process talker
```

**Expected result:** `curl --fail http://localhost:8000/v1/realtime/capabilities` returns `"native_full_duplex":true`. The thinker and talker decode steps, the talker's code sampler, the codec and perception's encoder replay XPU graphs; perception's STFT runs eagerly before its graph, because XPU graphs cannot hold that FFT. On two Arc Pro B60 cards each 80 ms unit took about 125 ms against about 200 ms with the graphs off, so a conversation runs at about 0.64x real time: replies are complete, but they fall further behind the caller, about 4 s early in a 45 s call and 21 s by its end. A unit passes all four stages before the next one starts, and the thinker's step alone takes about 43 ms of it. With `--max_sessions 2`, two conversations each took about 112 ms per unit. That needs the two co-location flags above: with default processes the two conversations took about 290 ms per unit, slower than the 248 ms with the graphs off.

### AmphionLive-1.0 (native full-duplex speech-to-speech, two XPUs)

Export a serving bundle as in the [AmphionLive cookbook](../cookbook/amphionlive.md#installation-and-model-bundle-export), with `--voices-dir` for the packaged voices. The XPU installation includes the `dots.tts` and Silero VAD packages it needs. Only the 1.7B checkpoint is validated, on two 24 GB Intel Arc Pro B60 cards. Perception and the Thinker share the first card and one process, and the Talker and vocoder use the second:

**Launch**

```bash
sgl-omni serve \
  --config examples/configs/amphionlive_1_7b.yaml \
  --model-path /path/to/exported-amphionlive-1.7b \
  --enable-realtime --host 127.0.0.1 --port 8080 \
  --perception.process thinker --perception.gpu 0 --thinker.gpu 0 \
  --talker.gpu 1 --vocoder.gpu 1 \
  --dit_patch_capacity 500
```

**Request**

Check readiness and stream audio over `/v1/realtime` as in the [cookbook](../cookbook/amphionlive.md#connect-over-v1realtime).

**Expected result:** `/v1/realtime/capabilities` reports `"native_full_duplex":true` and 48 kHz output. Asked "What is the capital of Australia?", the model answers "The capital of Australia is Canberra." in streamed speech.

The `benchmark_duplex_serving sweep` with Full-Duplex-Bench v1.5, profile `amphionlive-v1`, four pairs per subset (32 sessions, 5,176 units) and one session gave the following means over two fresh servers:

| Unit miss | Unit lag p50 / p90 / p99 (ms) | First audio p50 / p90 (ms) | Buffer needed p50 / p90 (ms) | Startup (s) | Peak memory, card 0 / card 1 (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.53% | 55 / 64 / 76 | 410 / 496 | 155 / 178 | 54 | 9.5 / 14.2 |

The unit miss rate was 0.66% and 0.41% on the two servers, under the 1% target. A player that buffers 200 ms of each reply played all 88 replies without a gap. Replies take longer to start than on an A100, where first audio is about 50 ms.

`--dit_patch_capacity 500` caches the Talker's DiT history for the longest reply. At the default of 128 patches, a reply longer than about 13 seconds recomputes the history at every step, which takes 520 to 590 ms per patch on Arc Pro B60, and its speech falls behind playback. The larger cache adds 4.7 GiB to the peak memory of the second card.

On one card, the server answers correctly, but units lag 2.2 to 2.7 s at the median. Perception, the Thinker and the Talker run in separate processes, and processes that share an XPU run their kernels in turn.

### Audar-TTS-V1 Turbo (Arabic TTS with voice cloning, single XPU)

The `audar-tts` extra builds `llama-cpp-python` for the CPU and pins `torchao==0.13.0`
rather than an `+xpu` build. Build a SYCL wheel of the same version instead, with
oneAPI sourced in the build shell only. `GGML_OPENMP=OFF` avoids a `libiomp5.so` the
environment does not ship, and `GGML_SYCL_DNN=OFF` avoids a second SYCL runtime. Then
install it, NeuCodec, and the XPU build of `torchao` whose `nf4tensor` module
NeuCodec's `torchtune` imports, all with `--no-deps`:

```bash
(
  source /opt/intel/oneapi/setvars.sh --force
  CMAKE_ARGS="-DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
    -DGGML_SYCL_DNN=OFF -DGGML_OPENMP=OFF -DLLAVA_BUILD=OFF" \
    pip wheel --no-deps --no-binary llama-cpp-python llama-cpp-python==0.3.34 -w wheels/
)
pip install --no-deps wheels/llama_cpp_python-0.3.34-*.whl
pip install --no-deps --extra-index-url https://download.pytorch.org/whl/xpu \
  torchao==0.17.0+xpu neucodec==0.0.6 torchtune==0.6.1 torchdata==0.11.0 \
  vector-quantize-pytorch==1.17.8 local-attention==1.11.2 \
  hyper-connections==0.4.11 torch-einops-utils==0.1.31
```

`neuphonic/neucodec` is gated on Hugging Face, so accept its terms and export
`HF_TOKEN` before the first start. Reference clips must be 5-15 seconds long.

**Launch**

```bash
sgl-omni serve --config examples/configs/audar_tts_turbo.yaml \
  --allowed-local-media-path /path/to/references --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"مرحبا، أهلا وسهلا بكم.","response_format":"wav",
       "ref_audio":"file:///path/to/references/voice.wav","ref_text":"reference transcript"}' \
  -o out.wav
```

**Expected result:** Play `out.wav` to hear the synthesized Arabic speech.

### FireRedTTS3 (continuous-latent TTS with voice cloning, single XPU)

FireRedTTS3 needs no extra packages on XPU. The Base checkpoint's talker holds 4.72 GB of bf16 weights, so the `mem_fraction_static: 0.20` in [`examples/configs/firered_tts3_base.yaml`](../../examples/configs/firered_tts3_base.yaml) leaves nothing for the KV cache on a 24 GB card and the stage refuses to start with "Loaded weights leave no GPU memory for the KV cache". `--talker.engine.mem_fraction_static 0.45` gives a 51843-token KV cache and still leaves 11.96 GB for the RedAE decoder, CAM++ and the flow graphs, measured on Arc Pro B60.

**Launch**

```bash
sgl-omni serve \
  --model-path FireRedTeam/FireRedTTS3-Base-HF \
  --model-name FireRedTTS3-Base \
  --config examples/configs/firered_tts3_base.yaml \
  --talker.engine.mem_fraction_static 0.45 \
  --allowed-local-media-path docs/_static/audio \
  --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"FireRedTTS3-Base",
       "input":"欢迎使用点点语音合成系统，这是一段零样本音色克隆测试。",
       "language":"Chinese",
       "references":[{"audio_path":"docs/_static/audio/ref_voice.wav",
                      "text":"It was the night before my birthday. Hooray! It’s almost here! It may not be a holiday, but it’s the best day of the year."}],
       "seed":42}' \
  -o out.wav
```

The Euler flow loop is captured through the XPU graph backend, which is what makes the model usable here: without it the DiT runs eager and one fixed request measures RTF 1.49-1.77, against 0.36-0.38 with the graphs. Startup captures the five batch buckets in 33-43 s on a warm torch-inductor cache and 96 s on a cold one. The two compiled-flow caches behind `FIRERED_TTS3_PRECOMPUTE_TIME` and `FIREREDTTS3_CONV_LAYOUT` are CUDA-specific and stay off here, so their environment variables have no effect on XPU.

Unlike the CUDA path, a fixed `seed` is not bit-exact on XPU. The fp32 GEMMs whose K or N is 3072 — the DiT's feed-forward shapes — are not bit-reproducible run to run on this stack (up to 3.8e-5), and the stop head amplifies that into a different patch count, so two identical requests produce different audio of slightly different length. Only the Base checkpoint has been served here; the Instruct and Speaker variants are untested on XPU.

**Expected result:** Play `out.wav` to hear the input text in the reference voice.

### GPT-SoVITS (voice-cloning TTS, single XPU)

GPT-SoVITS needs the `[gpt-sovits]` extra. Install it through the helper above, not with
`pip install -e ".[gpt-sovits]"`, which would resolve the CUDA project file. Every
[published entry](../cookbook/gpt_sovits.md#serve) runs its three stages on one card. On XPU the
engine pins `mem_fraction_static` to 0.60, because SGLang's automatic fraction reserves
activations for the whole unchunked prefill budget and resolves negative on a 24 GB card.

```bash
scripts/xpu/install_xpu.sh --extras gpt-sovits
```

**Launch**

```bash
sgl-omni serve --model-path XXXXRT/GPT-SoVITS-v2ProPlus --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -fS -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"今天天气很好, we are going to the park.",
       "ref_audio":"/path/to/reference.wav","ref_text":"这是参考音频的文字内容。"}' \
  -o out.wav
```

The CUDA-only fast paths stay off: the frontend, prefill, sampler and waveform graphs, the
channels-last generator with its 16-frame buckets, first-sentence streaming, cross-request
vocoder batching and the startup warmup request. SGLang still captures the AR decode graphs.
Without the frame buckets, every output length the SoVITS generator has not seen yet builds new
oneDNN convolution primitives, about 4 s on Arc Pro B60 against about 50 ms for a repeated
length. The engine serves in float16 or bfloat16, but `--tts_engine.factory.dtype float32`
fails at startup because the XPU `store_cache` kernel accepts only float16, bfloat16 and
uint8 KV. A float32 vocoder works.

**Expected result:** Play `out.wav` to hear the input in the reference voice, at 32 kHz for
v2Pro and v2ProPlus and 48 kHz for v5dev and v5turbo.

### MOSS-TTS (text-to-speech, single XPU)

On a 24 GB card, use the [24 GB configuration](../../examples/configs/moss_tts_24gb.yaml) with one codec streaming slot; the default 32 slots preallocate about 5 GB and the first streaming request runs out of device memory.

**Launch**

```bash
sgl-omni serve \
  --model-path OpenMOSS-Team/MOSS-TTS-v1.5 \
  --config examples/configs/moss_tts_24gb.yaml \
  --vocoder.factory.stream_slots 1 \
  --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"OpenMOSS-Team/MOSS-TTS-v1.5","voice":"default",
       "input":"SGLang-Omni is a great project!","seed":42}' -o out.wav
```

See the [MOSS-TTS cookbook](../cookbook/moss_tts.md) for voice cloning and streaming.

**Expected result:** Play `out.wav` to hear the input.

### Qwen3-Omni (30B-A3B MoE, multi-XPU tensor parallel)

The 30B MoE does not fit one 24 GB card; shard the thinker across GPUs with tensor parallelism.
`--text-only` serves the thinker (chat) without the talker/speech stages. The text-only config normally puts every stage in the `pipeline` process, so give the TP thinker an otherwise-unused process name before enabling TP:

**Launch**

```bash
# thinker across 8 cards (TP=8). Large shards over shared storage load slowly, so give
# startup more headroom than the default 600 s.
export SGLANG_OMNI_STARTUP_TIMEOUT=1800
sgl-omni serve --model-path /path/to/Qwen3-Omni-30B-A3B-Instruct \
  --text-only --thinker.process thinker \
  --thinker.tp_size 8 --thinker.gpu "[0, 1, 2, 3, 4, 5, 6, 7]" \
  --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"/path/to/Qwen3-Omni-30B-A3B-Instruct",
       "messages":[{"role":"user","content":"What is Intel XPU?"}],"max_tokens":64}'
```

**Expected result:** Check `choices[0].message.content` for a text reply.

**DFlash draft (opt-in)**

The thinker serves the Apache-2.0 DFlash draft [`wilsonzheng0327/Qwen3-Omni-30B-A3B-Instruct-thinker-dflash`](https://huggingface.co/wilsonzheng0327/Qwen3-Omni-30B-A3B-Instruct-thinker-dflash) on four cards; see [speculative decoding](../cookbook/qwen3_omni.md#speculative-decoding) for what it is. As on CUDA, it is served only on request.

Decode graphs stay on, as on CUDA. The oneCCL 2022.1.1 which `torch==2.14.0+xpu` pins drops the tensor-parallel all-reduce from that capture, so first install oneCCL 2022.1.2 and its environment exports as in the [Nemotron Transcribe section](#nemotron-transcribe-speech-to-text-multi-xpu-tensor-parallel), or pass `--thinker.engine.disable_cuda_graph true` to stay on 2022.1.1:

```bash
export SGLANG_OMNI_STARTUP_TIMEOUT=1800
sgl-omni serve --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --text-only --thinker.process thinker \
  --thinker.tp_size 4 --thinker.gpu "[0, 1, 2, 3]" \
  --thinker.engine.mem_fraction_static 0.68 \
  --image_encoder.process image_encoder --image_encoder.gpu 1 \
  --audio_encoder.process audio_encoder --audio_encoder.gpu 2 \
  --thinker.engine.speculative_algorithm DFLASH \
  --thinker.engine.speculative_draft_model_path wilsonzheng0327/Qwen3-Omni-30B-A3B-Instruct-thinker-dflash \
  --thinker.engine.speculative_draft_model_revision 50fb6430c038def7429123838971978ce05aa544 \
  --thinker.engine.speculative_num_draft_tokens 8 \
  --host 0.0.0.0 --port 8000
```

Two of those settings are what four 24 GB cards need beside the thinker's weights:

- `--thinker.engine.mem_fraction_static 0.68` makes room for the KV cache. Each rank holds 14.30 GB of weights, which leaves the automatic fraction no KV cache, so without the flag the stage stops with "Loaded weights leave no GPU memory for the KV cache". At 0.68 the KV pool is 57,578 tokens beside the draft's 0.28 GB of weights and 0.22 GB of KV cache, and 79,818 tokens without the draft.
- The two encoder settings move the image encoder to card 1 and the audio encoder to card 2, each in its own process because a process holds stages on one card only. Without them the text-only launch puts both encoders on card 0 beside the first rank. At 4 concurrent MMMU requests card 0 then needed 24.75 GiB of its 23.91 GiB and one request ran past the benchmark's 300 s limit; at fraction 0.80, 37 of 64 requests failed. With the encoders moved, no card used more than 22.9 GiB and the slowest of 48 requests at 4 concurrent took 76 s.

Against the same launch without the draft, the draft served MMMU (answers of a few hundred tokens) 1.67-1.76x the requests per second at 4 concurrent requests and 1.05-1.23x at 16, and MMSU (one-token answers) 1.11-1.30x at 1 and 0.77-0.92x at 4 to 16; see [speculative decoding on XPU](#speculative-decoding-dflash-and-dspark-drafts). At 1 concurrent MMMU request it served 2.6-2.8x in an earlier run that kept both encoders on card 0, with plain decoding at fraction 0.80 and the draft at 0.80 and 0.68. The draft verifies greedily on XPU. The thinker's requests are greedy by default (`temperature` 0), so they are served; a request with `temperature` above 0 and `top_k` other than 1 that asks for more than one token returns HTTP 400.

### MiniCPM-o 4.5 (omni chat and speech, single XPU)

On a 24 GB card the defaults need three changes. The thinker's weights take about 15 GB and
its default memory fraction leaves the KV cache no room, so raise it. The talker reserves
KV for 131072 tokens (7.5 GB) unless capped. And Code2Wav's `torch.compile` is validated on
CUDA only and refuses to start on XPU:

**Launch**

```bash
ZE_AFFINITY_MASK=0 sgl-omni serve --model-path openbmb/MiniCPM-o-4_5 \
  --thinker.engine.mem_fraction_static 0.80 \
  --talker.engine.max_total_tokens 8192 \
  --code2wav.factory.enable_dit_torch_compile false \
  --code2wav.factory.enable_hift_torch_compile false \
  --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"openbmb/MiniCPM-o-4_5","input":"Hello from Intel XPU.","voice":"default","language":"English"}' \
  -o out.wav
```

Keep the thinker at 0.80 when the talker and Code2Wav share its card: at 0.88 an image request
ran the card out of memory. For text output only, serve with `--text-only` and
`--thinker.engine.mem_fraction_static 0.85` instead.

The talker's sampling graph does not capture on XPU: startup logs
`MiniCPM-o talker sampling graph capture failed; sampling eagerly` with a
`UR_RESULT_ERROR_UNSUPPORTED_FEATURE` traceback, and the talker then samples eagerly. See
the [MiniCPM-o 4.5 cookbook](../cookbook/minicpm_o_4_5.md) for chat with speech output, image and
audio input, and voice cloning.

**Expected result:** Play `out.wav` to hear the input text.

### MiniMax Music 3 (text-to-music, two XPUs)
**Launch**

```bash
sgl-omni serve --model-path MiniMaxAI/MiniMax-Music3 --port 8000 --mem-fraction-static 0.7
```

**Request**

```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "MiniMaxAI/MiniMax-Music3",
    "input": "[Chorus]\nWe are the fire that never dies\nBurning bright against the sky",
    "instructions": "An energetic arena rock anthem with distorted electric guitars, punchy live drums and a soaring male vocal at 130 BPM, wide stereo image, lightly compressed",
    "seed": 7,
    "max_new_tokens": 750
  }' \
  --output rock_1.wav
```

**Expected result:** Play `rock_1.wav` to hear the generated music.

**One XPU with serial offload**

The AR backbone (17.2 GiB) and DIT/DAV (9.4 GiB) do not fit on one 24 GB card together. `--stage-offload-components ar,dit` keeps one of them on the card and swaps the other through host memory. It needs `torch_memory_saver` built for XPU; the Docker image ships it, and an existing environment builds it with `icpx` on `PATH`:

```bash
TMS_PLATFORM=xpu pip install --no-build-isolation --no-deps \
  git+https://github.com/fzyzcjy/torch_memory_saver.git@v0.0.10
ZE_AFFINITY_MASK=0 sgl-omni serve --model-path MiniMaxAI/MiniMax-Music3 --port 8000 \
  --stage-offload-components ar,dit \
  --minimax_music3_ar.engine.kv_cache_bytes 1073741824 \
  --minimax_music3_ar.factory.serial_offload_cache_dir /path/on/local/disk
```

- Keep the KV budget at 1 GiB. A 750-frame request needs about 200 MB, and a 4 GiB budget leaves no device memory for the driver once AR is back, so requests fail with `UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY`.
- The first launch writes a 27 GB runtime weight cache to the cache directory; later launches reuse it.
- AR decodes eagerly under offload on XPU: the Level Zero driver faults replaying a graph whose weights were swapped out and back.
- Each request brings DIT/DAV back in about 1.5 s and AR in about 2.7 s on an Arc Pro B60.
- With deterministic inference on (the default), DIT/DAV shares the AR's process and SGLang's batch-invariant matmuls, which run about 7x slower on XPU. A 100-frame request takes about 128 s on one card against about 90 s on two. With `--minimax_music3_ar.engine.enable_deterministic_inference false` it takes about 20 s on one card against about 17 s on two, at the cost of batch invariance.

### YuE2 (text-to-music, single XPU)

The AR stage runs the bf16 transformer on the SGLang engine with decode graphs, which capture on XPU and stay on by default, as on CUDA. Cross-process weight sharing reduces a tensor to an IPC handle only on CUDA, so here the acoustic stage loads its own copy of the AR weights instead: both stages together hold about 21 GB of a 24 GB card, so give the model an otherwise-idle card, move the acoustic stage to a second one with `--yue2_acoustic.gpu 1`, or shrink the 65,536-token KV cache with `--yue2_ar.engine.max_total_tokens`. The acoustic stage's `fused_kernels` option needs sgl-kernel's CUDA kernels and stays off; `fuse_projections` works.

**Launch**

```bash
sgl-omni serve --model-path m-a-p/YuE2-3B --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "m-a-p/YuE2-3B",
    "input": "[Verse]\nMorning light is shining through\nEvery road leads back to you",
    "instructions": "Gentle acoustic pop, warm female vocals, piano and guitar",
    "seed": 42,
    "max_new_tokens": 1500
  }' \
  --output song.wav
```

**Expected result:** Play `song.wav` to hear the generated song.

A seed repeats a take byte for byte on one server here, over 12 repeats at the regression suite's parameters and 14 at a 256-token budget, where one repeat returned a different take of the same length and did not reproduce in 13 further attempts across three cards ([#4576](https://github.com/sgl-project/sglang-omni/issues/4576)).

### Magenta RealTime 3 (live music accompaniment, single XPU)

Both pipelines run on one card as on CUDA: the language model in bfloat16 replays its frame graph, which captures on XPU, and the SpectroStream codec and MusicCoCa run in float32. The codec steps stay eager, because an XPU graph cannot capture its FFT. On XPU the stages turn on oneDNN's deterministic mode, as they pin cuDNN on CUDA; without it a float32 matmul in the codec decoder gives a different result each run, which moved decoded samples by up to 3e-5, so a replayed, concurrent or mono session no longer matched its reference byte for byte. The mode is process-wide, so in the generate stage it also covers the language model's bfloat16 matmuls. Serving reads 10.0 GiB of `google/magenta-realtime-3`. See [docs/cookbook/magenta_rt3.md](../cookbook/magenta_rt3.md).

**Launch**

```bash
sgl-omni serve --model-path google/magenta-realtime-3 --variant session --enable-realtime --port 8000
```

Drop `--variant session --enable-realtime` for the offline file-to-file server. Send the cookbook's realtime example or offline `curl` request unchanged.

**Real-time limit.** One card does not keep up with the 25 Hz frame rate. The model step takes about 43 ms against the 40 ms frame: 29 ms for the language-model graph, 17 ms of it the matmuls that read its 4.3 GiB of weights, and 12 ms for the eager codec. A live session also spends about 12 ms in its stage between steps, so a live frame costs about 56 ms and the output falls 16 ms further behind its input with every frame: over a 30 s session on a quiet host the unit round trip reached p50 6.1 s and p99 12.0 s, though every frame arrived and matched the offline output. Offline steps run back to back at 43 ms, so a 10 s recording takes 10.8 s; requests queued while a batch runs step together as the next batch, so four sent at once finished in 21.6 s, the first alone and the other three as one batch.

Measured on one Arc Pro B60 23.91 GiB with torch 2.14.0+xpu and SGLang 1.0.0: the server was ready about 26 s after start, and the generate stage peaked at 4.80 GiB with the default four sessions.

**Verified**

```bash
MAGENTA_RT3_MODEL_PATH=<local copy> pytest tests/test_model/test_magenta_rt3_serving.py tests/test_model/test_magenta_rt3_offline.py -v
```

### Ming-Omni (omni chat and speech, one or two XPUs)

Ming-flash-omni-2.0's thinker holds 194 GiB of bf16 weights, so on 24 GB cards it runs TP=1 with
`cpu_offload_gb 190`. Offload re-uploads weights inside a captured region and outside the KV budget,
so disable the decode graph and keep `--mem-fraction-static` at 0.30. Staging the offloaded weights
can take longer than the default 600 s startup timeout.
**Launch**

```bash
export SGLANG_OMNI_STARTUP_TIMEOUT=1800
# omni chat (text, image, audio and video in, text out) on one card
ZE_AFFINITY_MASK=0 sgl-omni serve --model-path inclusionAI/Ming-flash-omni-2.0 \
  --model-name ming-omni --text-only \
  --thinker.tp_size 1 --thinker.gpu 0 --audio_encoder.gpu 0 --image_encoder.gpu 0 \
  --mem-fraction-static 0.30 --thinker.engine.cpu_offload_gb 190 \
  --thinker.engine.cuda_graph_backend_decode disabled --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"ming-omni","messages":[{"role":"user","content":"What is Intel XPU?"}],"max_tokens":64}'
```
**Expected result:** Check `choices[0].message.content` for a text reply to the chat request.

The published checkpoint ships no `talker/data`, so speech uses SGLang-Omni's bundled `DB30` preset by default. To use your own voice instead, register a short
reference recording and its transcript in the downloaded checkpoint, then select it with
`--talker.factory.voice`; the talker takes a second card:
**Launch**

```bash
MING=/path/to/Ming-flash-omni-2.0
mkdir -p "$MING/talker/data" && cp /path/to/reference.wav "$MING/talker/data/en_ref.wav"
cat > "$MING/talker/data/voice_name.json" <<'EOF'
{"EN_REF": {"prompt_text": "Transcript of reference.wav.", "prompt_wav_path": "data/en_ref.wav"}}
EOF
ZE_AFFINITY_MASK=0,1 sgl-omni serve --model-path "$MING" \
  --model-name ming-omni --talker.factory.voice EN_REF \
  --thinker.tp_size 1 --thinker.gpu 0 --audio_encoder.gpu 0 --image_encoder.gpu 0 --talker.gpu 1 \
  --mem-fraction-static 0.30 --thinker.engine.cpu_offload_gb 190 \
  --thinker.engine.cuda_graph_backend_decode disabled --host 0.0.0.0 --port 8000
```
Each decode step streams the offloaded weights to the card (about 7 s per token on an Arc Pro B60),
so concurrent requests raise throughput almost linearly.

### Ming-Omni-TTS (16.8B-A3B MoE, two XPUs)

The bf16 AR backbone does not fit one 24 GB card, so `tts_engine` runs with TP=2. Its joint
RoPE is sgl-kernel's SYCL JIT kernel, which needs `icpx` on `PATH`; add the compiler directory
alone rather than sourcing `setvars.sh`. Its fp32 MoE routing needs the `sglang-kernel-xpu`
wheel that SGLang v1.0.1 pins (0.8.0); sgl-kernel builds older than 0.3.0 fail with
`"fused_topk_softmax_kernel" not implemented for 'Float'`.
**Launch**

```bash
export PATH="/opt/intel/oneapi/compiler/latest/bin:$PATH" SGLANG_OMNI_STARTUP_TIMEOUT=1800
sgl-omni serve --model-path /path/to/Ming-omni-tts-16.8B-A3B \
  --config examples/configs/ming_omni_tts.yaml \
  --tts_engine.tp_size 2 --tts_engine.gpu "[0, 1]" \
  --reference_encode.gpu 0 --audio_decode.gpu 0 \
  --tts_engine.gpu_memory_fraction 0.78 --tts_engine.engine.mem_fraction_static 0.78 \
  --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"ming-omni-tts","input":"Hello from Intel XPU.","voice":"default","response_format":"wav"}' \
  -o out.wav
```
The config's AudioVAE streaming graph runs eager on XPU, since oneMKL's FFT cannot be recorded
in a graph.

**Expected result:** Play `out.wav` to hear the synthesized sentence.

### Ming-3.0-audio-tiny (transcription, audio chat and speech, two XPUs)

The two-device layout of the [Ming-3.0-audio cookbook](../cookbook/ming3_audio.md) resolves unchanged: audio encoder on GPU 0, thinker tensor-parallel across both cards, speech decoder on GPU 1. Lower the thinker's memory fraction to 0.80, because at the default the first request runs out of device memory on a 24 GB card.

Ming-3.0-audio-flash is untested on XPU: its 238.8 GiB thinker needs more device memory than the cards this was measured on hold.

Download the checkpoint into a local directory first, and serve from the same working directory, because the stages read the model path as a directory:

```bash
hf download inclusionAI/Ming-3.0-audio-tiny --local-dir inclusionAI/Ming-3.0-audio-tiny
```

**Launch**

```bash
sgl-omni serve \
  --model-path inclusionAI/Ming-3.0-audio-tiny \
  --thinker.tp_size 2 \
  --thinker.engine.mem_fraction_static 0.80 \
  --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/transcriptions \
  -F "file=@tests/data/query_to_cars.wav" \
  -F "model=inclusionAI/Ming-3.0-audio-tiny"
```

**Expected result:** The JSON response contains the transcription in `text`.

### LLaDA2.0-Uni (text, image understanding, image generation and editing, three XPUs)

The thinker holds 30.4 GB of bf16 weights, so on 24 GB Intel Arc Pro B60 cards it runs tensor-parallel across two cards, and the image encoder and image decoder share a third. On XPU the thinker masks classifier-free guidance padding with Triton instead of FlashInfer.

**Launch**

```bash
sgl-omni serve --model-path inclusionAI/LLaDA2.0-Uni --port 8000 \
  --thinker.engine.enable_torch_compile false \
  --thinker.process thinker --thinker.tp_size 2 --thinker.gpu '[0, 1]' \
  --image_encoder.gpu 2 --image_decode.gpu 2
```

The `interleaved` variant has no image encoder, so launch it with `--variant interleaved` and without `--image_encoder.gpu 2`.

**Request**

```bash
curl -s http://localhost:8000/v1/images/generations -H "Content-Type: application/json" \
  -d '{"model":"inclusionAI/LLaDA2.0-Uni","prompt":"A sailboat on a calm lake.","size":"1024x1024","response_format":"b64_json","decode_mode":"decoder-turbo","num_inference_steps":8,"dllm_steps":32,"guidance_scale":4.0,"seed":42}' \
  | python3 -c "import base64, json, sys; open('generated.png', 'wb').write(base64.b64decode(json.load(sys.stdin)['data'][0]['b64_json']))"
```

**Expected result:** Open `generated.png` to see a 1024x1024 sailboat on a lake. Text, image understanding, editing and thinking requests from the [LLaDA2.0-Uni cookbook](../cookbook/llada2_uni.md) work unchanged. The thinker stays eager on XPU, because its Triton padding mask does not run in graph replay. Serial stage offload and the `sglang` image decoder backend are CUDA-only.

Health check for any of the above: `curl http://localhost:8000/v1/models`.

> **Expected on XPU:** `Failed to import mooncake` / `Failed to import nixl` warnings are harmless
> — those CUDA-only transfer backends are omitted; tensors move through the `shm` relay instead.

> Support status: **Qwen3-ASR, Whisper ASR, Fun-ASR-Nano, Nemotron 3.5 ASR, MOSS-Transcribe-Diarize, ARK-ASR-3B, Nemotron Transcribe, Ming-3.0-ASR-Tiny, Cohere Transcribe 2 Nano, Nemotron 3 Diarization (Sortformer), Hy-SimulMT, Index-Echo S2TT, Index-Echo S2ST 2B, Index-Translate Omni 2B, Qwen3-TTS, Fun-CosyVoice3, Zonos2, Zonos3, Voxtral TTS,
> Audar-TTS, Higgs Audio v3, Ming-3.0-TTS, FireRedTTS3, GPT-SoVITS, MOSS-TTS, Fish Audio S2-Pro, VoxCPM2, Qwen3-Omni, MiniMax Music 3, YuE2, MiniCPM-o, Ming-Omni, Ming-Omni-TTS, Ming-3.0-audio-tiny, Nemotron VoiceChat, PersonaPlex, Moshi, Sophon-Realtime, AuK/AuK-Flash, dots.tts, Cosmos3 Nano and LLaDA2.0-Uni all serve end-to-end on Intel XPU**
> (Qwen3-ASR, Whisper ASR, Fun-ASR-Nano, Nemotron 3.5 ASR, MOSS-Transcribe-Diarize, ARK-ASR-3B, Ming-3.0-ASR-Tiny, Cohere Transcribe 2 Nano, Nemotron 3 Diarization, Index-Echo S2TT, Index-Echo S2ST 2B, Index-Translate Omni 2B, Qwen3-TTS, Fun-CosyVoice3, Audar-TTS, Higgs Audio v3, Ming-3.0-TTS, FireRedTTS3, GPT-SoVITS, MOSS-TTS, Fish Audio S2-Pro, VoxCPM2, MiniCPM-o, PersonaPlex, Moshi, Sophon-Realtime, AuK/AuK-Flash, dots.tts, Voxtral TTS and YuE2 single-card;
> Zonos2 and Zonos3 single-card with decode graphs; MiniMax Music 3, Ming-Omni-TTS, Ming-3.0-audio-tiny and Nemotron VoiceChat need two cards;
> Cosmos3 Nano one card per stage, per its [cookbook](../cookbook/cosmos3_nano.md#intel-xpu);
> LLaDA2.0-Uni across 3 cards, with the thinker tensor-parallel on two;
> Ming-Omni chat single-card and speech two-card, with the thinker offloaded to host memory;
> Hy-SimulMT and Nemotron Transcribe across 4 cards and the Qwen3-Omni thinker across 8 cards with tensor parallelism).

### Speculative decoding (DFlash and DSpark drafts)

On Intel XPU, `sgl-omni serve` adds a model's published draft by default only where the draft was faster than plain decoding on Arc Pro B60 at low concurrency and never more than 4% slower up to the stage's default concurrency cap (64 for Qwen3-ASR-1.7B, 32 for Fun-CosyVoice3): Qwen3-ASR-1.7B (DFlash) and Fun-CosyVoice3 (DSpark). The default applies when the model is served by its Hugging Face id, such as `Qwen/Qwen3-ASR-1.7B`, or a Hugging Face cache snapshot of it. A checkpoint in a local directory, as in the Qwen3-ASR launch above, serves plain decoding unless the draft is named, as in the opt-in example below. To serve either model without its draft, add `--asr.engine.disable_speculative_decoding true` or `--tts_engine.engine.disable_speculative_decoding true`. On a 24 GB card the Qwen3-ASR-1.7B draft takes 21% of the KV pool (79,997 tokens against 101,272) plus a 1.5 GB draft pool; Fun-CosyVoice3 sizes its pool by its 32-request cap, so its draft costs no KV capacity.

| Model | Draft | On XPU | Draft over plain decoding, Arc Pro B60 |
|---|---|---|---|
| Qwen3-ASR-1.7B | DFlash | default | 1.45-1.53x requests/s at 1 concurrent, 1.14-1.33x at 8, 1.01-1.08x at 32, 0.97x at 64; WER unchanged |
| Fun-CosyVoice3 | DSpark | default | 13-21% lower latency at 1 concurrent, 0.98-1.13x requests/s at 8, 1.09-1.12x at 16, 1.03-1.04x at 32; WER unchanged |
| Qwen3-ASR-0.6B | DFlash | opt-in | 0.89-1.02x requests/s at 1 concurrent, 0.97-1.00x at 8, 0.65-0.75x at 32 and 64 |
| Fun-ASR-Nano | DFlash | opt-in | 1.34-1.36x requests/s at 1 concurrent, 0.99-1.05x at 8, 0.65-0.80x at 32 and 64 |
| MOSS-Transcribe-Diarize | DFlash | opt-in | 1.49-1.51x requests/s at 1 concurrent, 0.74-0.75x at 8, 0.43-0.51x at 32 and 64 |
| MOSS-Transcribe-Diarize, `-dflash2` draft | DFlash | opt-in | 1.39-1.50x requests/s at 1 concurrent, 0.76-0.77x at 8, 0.53-0.55x at 32; WER unchanged |
| ARK-ASR-3B | DFlash | opt-in | 1.96-1.99x requests/s at 1 concurrent, 1.23-1.26x at 8, 0.92-0.94x at 32, 0.84-0.89x at 64; WER unchanged |
| Ming-3.0-ASR-Tiny | DSpark | opt-in, [B60 config](#ming-30-asr-tiny-speech-to-text-single-xpu) | 1.30-1.32x requests/s at 1 concurrent, 1.13-1.16x at 8, 0.91-0.95x at 32, 0.93x at 64; WER unchanged |
| MiniCPM-o 4.5 thinker | DSpark | opt-in | 1.60-1.67x tokens/s at 1 concurrent, 1.08x at 4, 0.45-0.47x at 16 |
| Qwen3-Omni thinker, four cards | DFlash | opt-in, [four-card launch](#qwen3-omni-30b-a3b-moe-multi-xpu-tensor-parallel) | MMMU: 2.6-2.8x requests/s at 1 concurrent with the encoders on card 0, 1.67-1.76x at 4, 1.48-1.67x at 8, 1.05-1.23x at 16; MMSU: 1.11-1.30x at 1, 0.77-0.92x at 4 to 16; MMMU accuracy at 4–16 concurrent: 58.0% against 58.7%; at 1 concurrent: 62.5% against 70.8% (48 requests per arm across two launches); MMSU accuracy: 74.0% against 74.3% |
| Nemotron Transcribe, four cards | NEXTN (bundled MTP layer) | opt-in, [16-slot launch](#nemotron-transcribe-speech-to-text-multi-xpu-tensor-parallel) | 1.29-1.40x requests/s at 1 concurrent, 1.57-1.62x at 8, 1.83-1.89x at 16, 1.51x at 32, 1.16-1.20x at 64, against plain decoding at its stock 64 slots, both on oneCCL 2022.1.2; WER unchanged |

Except for Nemotron Transcribe's and the Qwen3-Omni thinker's on long answers, the opt-in drafts lose under load because the B60 becomes compute-bound: every request verifies a whole block, and the rejected tokens cost more than plain decoding's one token. Opt in when a stage serves few concurrent requests, for example:

```bash
sgl-omni serve --model-path FunAudioLLM/Fun-ASR-Nano-2512-hf \
  --asr.engine.speculative_algorithm DFLASH \
  --asr.engine.speculative_draft_model_path wilsonzheng0327/Fun-ASR-Nano-dflash \
  --host 0.0.0.0 --port 8000
```

Under a draft on XPU:

- Every draft stage decodes synchronously. The server logs a line only when it overrides a stage that asked for async decode. Speculative overlap, the default on CUDA, served Qwen3-ASR-1.7B 12% slower at 32 concurrent requests on B60.
- DFlash drafts without a candidate selector, and EAGLE-family (Nemotron Transcribe's NEXTN draft among them), STANDALONE and NGRAM drafts, verify greedily on XPU. A request that samples (`temperature` above 0 with `top_k` other than 1) and asks for more than one token, so its tokens go through a draft verify, returns HTTP 400 naming `temperature` and Intel XPU rather than decoding greedily. A one-token request samples its token in the target prefill and is served. Serve without the draft to sample longer outputs. DSpark drafts, and DFlash drafts with a candidate selector such as MOSS-Transcribe-Diarize's `-dflash2`, sample as on CUDA.
- For Qwen3-ASR, Fun-ASR-Nano, MOSS-Transcribe-Diarize and the Qwen3-Omni thinker, `repetition_penalty` is applied in the DFlash verify, as on CUDA, and the Qwen3-Omni thinker applies `presence_penalty` there too. The MiniCPM-o thinker's DSpark draft refuses it on XPU with HTTP 400.

The table lists every draft run on XPU. One draft is refused there: Whisper's STANDALONE draft. The other registered drafts have not been run on XPU: the Qwen3-Omni thinker's SpeechSpec DFlash and EAGLE3 drafts, the MiniCPM-o talker's DSpark draft, Ming-3.0-audio-flash's DFlash draft, the older `yuekai/cosyvoice3_llm_dspark` Fun-CosyVoice3 draft, and the NEXTN drafts of Ming-3.0-asr-tiny and Ming-3.0-audio-flash.

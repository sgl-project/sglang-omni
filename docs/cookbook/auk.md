# AuK

[AuK](https://huggingface.co/tencent/AuK) and [AuK-Flash](https://huggingface.co/tencent/AuK-Flash) generate 24 kHz speech from a voice description, clone a voice from one clip, or edit speech from an instruction. Both return the complete audio after decoding. AuK uses 32 sampling steps by default. The DMD-distilled AuK-Flash uses a fixed four-step schedule.

## Prerequisites

Follow [Installation](../get_started/installation.md) for CUDA. For [Apple Silicon](#apple-silicon), [Intel XPU](../other_platforms/installation_xpu.md#auk-speech-generation-and-editing-single-xpu), or [Intel CPU](#intel-cpu), use the platform-specific launch command, then return to [Speech Generation](#speech-generation).

Both checkpoints use Qwen2.5-Omni-3B weights under the [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-Omni-3B/blob/f75b40e3da2003cdd6e1829b1f420ca70797c34e/LICENSE) for research and evaluation only. Commercial use requires a separate license. The source-code licenses do not grant commercial rights to those weights. Built with Qwen.

### Start the server on CUDA

From the repository root, start one server on port 8000. For the four-step model, replace `tencent/AuK` with `tencent/AuK-Flash`.

```bash
python -m sglang_omni.cli serve --model-path tencent/AuK --port 8000
```

## Speech Generation

In another terminal, check readiness. Wait for HTTP 200 with `"status": "healthy"` before sending a request.

```bash
curl -fsS http://localhost:8000/health
```

Without reference audio, set a positive duration in `stage_params.auk_engine.gen_seconds`. Use `instructions` to describe the voice or omit it for the default, `A clear, natural voice.`

```bash
curl -fsS http://localhost:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "input": "Welcome home.",
    "instructions": "warm, relaxed female voice",
    "stage_params": {"auk_engine": {"gen_seconds": 3}},
    "seed": 1234,
    "response_format": "wav"
  }' --output speech.wav
```

Play `speech.wav` to check the three-second result. To use the [Python client](../basic_usage/tts.md#python), send the same JSON body as above and save the response to `speech.wav` instead of `output.wav` so the cloning and editing examples below can read it. See [TTS request parameters](../basic_usage/tts.md#request-parameters) for shared fields.

### Voice cloning

Use `speech.wav` from the first request to say a new sentence in the same voice. Both servers accept a base64 WAV data URL in `ref_audio`. Set `ref_text` to the words in the clip. AuK ignores `instructions` when cloning.

```bash
curl -fsS http://localhost:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  --output cloned.wav --data-binary @- <<EOF
{
  "input": "Hello again.",
  "ref_audio": "data:audio/wav;base64,$(base64 < speech.wav | tr -d '\r\n')",
  "ref_text": "Welcome home.",
  "seed": 1234,
  "response_format": "wav"
}
EOF
```

Use only one reference clip. On Torch, see [Voice Cloning](../basic_usage/tts.md#voice-cloning) for the equivalent `references` format and [media access rules](../basic_usage/tts.md#start-a-tts-server) for local paths and URLs. On native MLX, the clip must be at least 30 ms long and fit within `--max-seconds`. MLX does not fetch remote audio or accept structured `references`.

If you omit `gen_seconds`, supply the transcript in `ref_text` (or `references[0].text` on Torch). AuK estimates the duration from the UTF-8 byte lengths of the two texts.

```text
target_seconds = reference_seconds × UTF8_bytes(input) / UTF8_bytes(ref_text)
```

An explicit `gen_seconds` takes priority. AuK rounds the target up to a 20 ms frame and caps it at 30 seconds by default. To change the cap on Torch, set both `--preprocessing.factory.max_seconds` and `--auk_engine.factory.max_seconds`. On native MLX, use `--max-seconds` up to 30 seconds.

## Speech Editing

Send the editing instruction in `prompt` to `/generate` and the clip in `metadata.tts_params.ref_audio`. This example uses Python with `requests` and works with either server. Start with `speech.wav` from [Speech Generation](#speech-generation) or substitute a noisy WAV file.

```python
import base64
from pathlib import Path

import requests

reference = base64.b64encode(Path("speech.wav").read_bytes()).decode("ascii")
response = requests.post(
    "http://localhost:8000/generate",
    json={
        "prompt": "Remove the background noise.",
        "metadata": {"tts_params": {"ref_audio": f"data:audio/wav;base64,{reference}"}},
        "output_modalities": ["audio"],
        "return_logprob": False,
    },
    timeout=600,
)
response.raise_for_status()
Path("edited.wav").write_bytes(base64.b64decode(response.json()["audio"]["data"]))
```

The response contains a base64 WAV in `audio.data`. AuK does not produce token log probabilities. By default, editing uses the source clip's complete 20 ms frames up to the duration cap. Set `stage_params.auk_engine.gen_seconds` to override the duration. A raw instruction without a clip or duration defaults to five seconds.

## Apple Silicon

Build the standalone native MLX server from the repository root. The first build requires `uv`, Xcode, and the Metal compiler; if the Metal toolchain is missing, run `xcodebuild -downloadComponent MetalToolchain`. Replace the paths below with local copies of `tencent/AuK-Flash` (or `tencent/AuK`) and `Qwen/Qwen2.5-Omni-3B`.

```bash
sglang_omni_mlx/native/scripts/build_runtime.sh build/auk
MLX_ENABLE_TF32=0 build/auk/bin/auk_server \
  --model-path /models/AuK-Flash \
  --text-encoder-path /models/Qwen2.5-Omni-3B --port 8000
```

Continue with the [readiness check and first request](#speech-generation). The server reads `config.yaml`, `auk_flash.safetensors` or `auk_base.safetensors`, and `vae.safetensors` from the AuK checkpoint. It reads the Thinker text and audio tensors and tokenizer from Qwen2.5-Omni-3B. Serving requires no conversion step or Python.

### Native server limits

The native server returns WAV or PCM for `/v1/audio/speech` and JSON for `/generate`. It averages the channels of reference WAVs (8 to 32-bit PCM or 32 or 64-bit float). It keeps the model loaded until shutdown. It does not support quantized weights or integrate with Voxt.

| Option | Behavior |
|---|---|
| `--max-queued-requests` | One request runs at a time. Two more may wait by default. Further requests receive HTTP 503. |
| `--request-timeout-s` | Unfinished requests receive HTTP 504 after 600 seconds by default. |
| `--model-name` | When set, a different request `model` receives HTTP 404. |
| `--cache-limit-gb` | Limits the reusable MLX buffer cache during loading and synthesis to 1 GiB by default. Set to 0 to disable caching. The server clears the cache when idle. This limit excludes model memory. |

Keep both directions of the connection open until the response finishes. A disconnect or TCP half-close cancels synthesis at the next computation boundary.

### Precision and comparison with Torch MPS

Matrix operations use BF16 by default. Set `--dtype float32` for FP32. Text residuals, hidden-state fusion, rotary positions, VAE computation and Euler integration stay in FP32. Use `MLX_ENABLE_TF32=0` for FP32 comparisons. Sampling follows each checkpoint's released recipe.

For a local Torch MPS comparison, use the ordinary Omni server with each batched stage's `max_batch_size` set to 1 and DiT CUDA graphs, compilation, and fused Q/K normalization disabled. Run the two servers separately. For each run, set `SERVER_PID` to the running server's process ID and use a separate output directory.

```bash
python -m benchmarks run tts/seedtts-en \
  --model tencent/AuK-Flash \
  --inline-ref-audio --server-pid "$SERVER_PID" \
  --output-dir results/native-flash
```

The AuK profile sends one request at a time after one warmup request, with `seed=1234`. `--inline-ref-audio` sends each reference WAV as a data URI, which the native server requires. `--server-pid` writes `memory.json`, the physical footprint of the server's whole process tree sampled every 250 ms. Start a fresh server for each independent trial. The two backends use their own random generators, so equal seeds do not imply equal noise or waveforms.

Native AuK model checks run locally, outside Mac CI. Use the shared [TTS evaluation tools](../developer_reference/tts_bench.md) for ASR scoring of generated audio.

## Intel CPU

Install the CPU environment from [Installation — Intel CPU](../other_platforms/installation_cpu.md), including the [tcmalloc and Intel OpenMP preload](../other_platforms/installation_cpu.md#preload) for a manual install. The first start downloads the AuK checkpoint and Qwen2.5-Omni-3B from Hugging Face; to fetch them beforehand:

```bash
hf download tencent/AuK
hf download Qwen/Qwen2.5-Omni-3B
```

Start one server per checkpoint:

```bash
SGLANG_USE_CPU_ENGINE=1 sgl-omni serve --model-path tencent/AuK --port 8000
```

```bash
SGLANG_USE_CPU_ENGINE=1 sgl-omni serve --model-path tencent/AuK-Flash --port 8000
```

The requests in [Speech Generation](#speech-generation) and [Speech Editing](#speech-editing) work unchanged.

The Qwen conditioner and the DiT compute in BF16 and the VAE in FP32, as on GPUs. For FP32 throughout, add `--conditioning.factory.dtype float32 --auk_engine.factory.dtype float32 --auk_engine.factory.weight_dtype float32`. BF16 is fast on CPUs with AMX or AVX512-BF16 and falls back to slower kernels without them.

The DiT blocks are compiled at startup, which needs a C++ compiler; the CPU Docker image has one. Without it, add `--auk_engine.factory.enable_dit_torch_compile false`. CUDA graphs and the fused Q/K kernel do not apply on CPU, and `--stage-offload-components` is refused.

The server process uses 64 OpenMP threads, or the usable CPU count when that is smaller. Export `OMP_NUM_THREADS` to change it. The process is bound to [one NUMA node](../other_platforms/installation_cpu.md#numa); keep other jobs off that node.

Measured on one socket of a Xeon 6980P with PyTorch 2.14.0+cpu and SGLang 1.0.0, one request at a time:

| Request | Audio | AuK | AuK-Flash |
| --- | ---: | ---: | ---: |
| Voice description | 3 s | 4.0 s | 1.1 s |
| Voice description | 10 s | 7.2 s | 1.7 s |
| Voice cloning, 3.9 s reference | 3 s | 7.4 s | 1.3 s |
| Voice cloning, 3.9 s reference | 10 s | 9.8 s | 2.1 s |
| Four 3 s voice descriptions at once | 12 s | 11.4 s | 2.1 s |

AuK-Flash is faster than real time in every row. AuK is slower than real time for 3 s clips. The server is ready in about 40 s with cached weights and peaks at 28 GiB resident memory. The first request at a new audio length takes up to 1 s longer.

With FP32 throughout, both checkpoints reproduce the [upstream](#upstream-parity) conditioning exactly and its latents to within 1e-4 on the parity requests. In the default BF16, 30 SeedTTS English cloning samples gave 1.2% WER for each checkpoint, scored with Whisper-large-v3. No listening test was run on CPU.

As on other devices, `stream: true` returns the audio in one piece after decoding.

## Sampling

The pipeline preprocesses the request, conditions on text and optional audio, samples latents with the DiT, then decodes them with the VAE.

| Component | Configuration |
|---|---|
| Conditioner | Frozen Qwen2.5-Omni-3B Thinker, text and audio only |
| DiT | Flux-style MMDiT with 10 double-stream blocks, 20 single-stream blocks, dimension 1536 and 24 heads |
| VAE | Shared reference encoder and audio decoder with 50 Hz, 64-channel latents |

### Torch sampling settings

Base AuK uses Euler integration with factory defaults `nfe=32`, `cfg_strength=2.0`, and `sway_sampling_coef=-1.0`. Override them with `--auk_engine.factory.*` flags. Flash locks to the released four-step grid with CFG disabled, so those flags have no effect on `tencent/AuK-Flash`. Request overrides of these settings and `max_seconds` are rejected. Qwen uses BF16 autocast; the VAE runs in FP32.

The DiT stores its weights in BF16 and runs without autocast by default (`--auk_engine.factory.weight_dtype bfloat16`), which removes the per-step FP32-to-BF16 weight casts. Set `--auk_engine.factory.weight_dtype float32` to keep FP32 weights with BF16 autocast instead; that is the upstream-exact recipe the parity test compares against, at roughly 1.3x the sampling time. The ODE state is integrated in FP32 in both modes.

Two further sampling-speed options are on by default. `--auk_engine.factory.enable_dit_torch_compile` compiles each transformer block once for all blocks of its kind, folding the modulation, gating, and normalization chain into the matmul stream. `--auk_engine.factory.enable_dit_cuda_graph` captures one whole Euler step as a CUDA graph and replays it for every NFE step: only the noised latent and the timestep change between steps, so one capture serves a whole trajectory, and every later request whose shape it covers. Set either to `false` to fall back. The graph removes op-issue time and nothing else, so what it is worth depends on whether issuing a step costs more than running it; benchmark it on your own card before assuming it does. On Intel XPU the graph defaults to `false`, since replaying a padded step there measures slower than compiled eager.

Graph capture requires padding, so a batch pads up to a declared capture shape -- a `(batch, frames, reference frames, text tokens)` tuple -- and only to one that covers it on every axis. The default list is the cross product of five frame rungs (192 to 768 frames, roughly 4s to 15s of audio), two conditioning profiles (an instruction alone, and a cloned voice carrying its reference's own tokens), and batch sizes 1 and 2; set your own with `--auk_engine.factory.dit_cuda_graph_capture_shapes`. A batch no declared shape covers -- a long reference, a wide batch -- runs the step eagerly and unpadded, since padding only pays for itself when it buys a replay.

Padded rows are computed and discarded, not blended in: the attention bias sends masked keys to `-inf`, the convolutional position embedding masks its own input, and rope positions come from the real lengths, so a padded batch produces what the unpadded one does. `enable_dit_cuda_graph` is refused on a checkpoint whose config disables `attn_mask_enabled`, since that bias is what makes padding neutral. Block compilation and every declared capture are paid at startup rather than under the first request that needs each shape, because entering a capture synchronizes the whole device and empties the allocator cache while the conditioning and decode stages are running in the same process. A shape left without enough free device memory to capture logs a warning and runs eagerly; trim the list if startup time or graph memory matters. Sampling stays reproducible for a fixed input shape, but a different padded width is a different numerical path.

### Batching and reproducibility

`seed` initializes separate request-local generators for target noise and reference VAE posterior sampling, without changing the process RNG. Sampling is reproducible for fixed inputs. Different batch shapes or compute backends can still produce numerical differences.

Conditioning and DiT sampling use dynamic batching, with default maximum batch sizes of 8 and 16. VAE decoding groups equal-length latents (up to 4 requests) to preserve boundary behavior. The stages can overlap on separate CUDA streams and share VAE weights within the same process/device. Conditioning loads the Qwen encoder, the VAE and the two hidden-state fusion parameters; only the sampling stage loads the DiT. Set `--conditioning.factory.max_batch_size`, `--auk_engine.factory.max_batch_size`, or `--decode.factory.max_batch_size` to tune them. Audio is returned after decoding completes; incremental audio streaming is not implemented.

## Stage Offload

AuK and AuK-Flash support serial weight offload on one CUDA GPU in a single process:

```bash
CUDA_VISIBLE_DEVICES=0 sgl-omni serve --model-path tencent/AuK \
  --stage-offload-components conditioning,dit,vae
```

Requests run one at a time with batch size 1, one process replica and `tp_size=1`. Compilation and CUDA Graph settings are retained; custom capture shapes must use batch size 1. The VAE stays resident after decoding.

Weights use `mmap` by default. Set `--conditioning.factory.serial_offload_cache_dir` to a writable, non-tmpfs directory, or use `--conditioning.factory.serial_offload_source ram` to keep weights in host memory.

## DiT Q/K fusion

On CUDA, the DiT uses a Triton kernel that fuses per-head RMSNorm with
interleaved rotary embedding. Disable it to use the native PyTorch path:

```bash
python -m sglang_omni.cli serve --model-path tencent/AuK \
  --auk_engine.factory.enable_dit_fused_qk_norm_rope false
```

The kernel derives the head dimension and output dtype from the model. It
leaves the conditioner, VAE, and sampling recipe unchanged. Non-CUDA devices
and AuK-Flash use the native path. The first request may include Triton JIT
compilation; the 32-step AuK checkpoint has been validated on H100 with FP32
weights under BF16 autocast and with native BF16 weights.

## SeedTTS Evaluation

The standard benchmark detects `tencent/AuK` and `tencent/AuK-Flash`. It defaults to the full English dataset, concurrency 1, one warmup, and seed 1234. It estimates duration from the reference audio and transcript. Start the TTS server, generate against it, stop it, then score; `score` starts and stops its own ASR server:

```bash
CUDA_VISIBLE_DEVICES=0 sgl-omni serve --model-path tencent/AuK --port 8000

# In another terminal, once the server is ready:
python -m benchmarks run tts/seedtts-en \
  --model tencent/AuK --output-dir results/auk_en
CUDA_VISIBLE_DEVICES=0 python -m benchmarks score results/auk_en --metrics wer
```

Add `--concurrency 16` to evaluate with 16 in-flight requests. Use `--max-samples` and `--sample-offset` for a subset. `run` only generates and `score` only rates the saved audio; add `--asr-base-url http://127.0.0.1:<port>` to `score` to use a running ASR server. Explicit CLI options override the AuK defaults.

`results/auk_en/c1/wer_results.json` includes full sample mean WER, `wer_below_50_per_sample_mean` (excluding samples strictly above 50%), and `n_above_50_pct_wer`. Corpus WER is reported separately and is word-weighted.

## Upstream Parity

The checkpoint test compares reference latents, fused Qwen conditioning, generated latents, and waveforms with upstream, with and without reference audio. It aligns the upstream process RNG with the request seed to compare the same random inputs. Install `torchdiffeq`, `qwen-omni-utils`, and `audioread` in addition to the serving dependencies, and use a GPU with memory for both implementations:

```bash
pip install torchdiffeq qwen-omni-utils audioread
git clone https://github.com/Tencent-Hunyuan/AuK.git /tmp/AuK
git -C /tmp/AuK checkout d9f30ffe4231dbc90b48cc83a35d310fece0b060
AUK_UPSTREAM_SOURCE=/tmp/AuK \
AUK_PARITY_CHECKPOINT=tencent/AuK \
python -m pytest tests/test_model/test_auk_parity.py -v
```

```bash
AUK_UPSTREAM_SOURCE=/tmp/AuK \
AUK_PARITY_CHECKPOINT=tencent/AuK-Flash \
python -m pytest tests/test_model/test_auk_parity.py -v
```

`AUK_QWEN_CHECKPOINT` optionally selects a local encoder. The test skips unless both `AUK_UPSTREAM_SOURCE` and `AUK_PARITY_CHECKPOINT` are set.

## Attribution

The implementation derives from [Tencent-Hunyuan/AuK](https://github.com/Tencent-Hunyuan/AuK) at the revision above. Its MIT notice is preserved in `sglang_omni/models/auk/LICENSE`. The VAE source also retains NVIDIA and alias-free-torch attribution.

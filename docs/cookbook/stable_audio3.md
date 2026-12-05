# Stable Audio 3

[Stable Audio 3 Medium](https://huggingface.co/stabilityai/stable-audio-3-medium) generates up to 380 seconds of 44.1 kHz stereo music or sound effects from a text prompt. A T5Gemma encoder reads the prompt, a 1.4B diffusion transformer denoises audio latents in 8 ping-pong steps, and the SAME autoencoder decodes them to audio.

The weights are under the [Stability AI Community License](https://huggingface.co/stabilityai/stable-audio-3-medium/blob/main/LICENSE.md). The repository is gated: accept its terms on Hugging Face and set `HF_TOKEN` before the first launch.

## Start the server

Install SGLang-Omni following [Installation](../get_started/installation.md), then start one CUDA worker:

```bash
CUDA_VISIBLE_DEVICES=0 sgl-omni serve \
  --model-path stabilityai/stable-audio-3-medium \
  --port 8000
```

One GPU stage runs the prompt encoder, the diffusion transformer and the decoder. Like the official inference, the transformer and decoder run in fp16 and the prompt encoder in bf16. Requests that arrive together are generated as one batch of up to `--generation.factory.max_batch_size` requests (default 8). Each request keeps its own duration and seed, so on GPUs with FA3 (Hopper) batching does not change a single bit of its audio; on other GPUs attention runs on SDPA, where padding shifts the rounding, so a batched request can differ slightly from the same request alone. A batch runs in groups of similar length, so a short request is not padded to a long one.

At startup the transformer and decoder blocks are compiled and CUDA graphs are recorded for the prompt encoder and the short-clip diffusion steps, which takes about 25 seconds the first time; requests only replay them. `--generation.factory.enable_torch_compile false` and `--generation.factory.enable_cuda_graph false` turn them off.

## Generate audio

```bash
curl http://localhost:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "stabilityai/stable-audio-3-medium",
    "input": "House music that encapsulates the feeling of being at a festival in the sunny weather 124 BPM",
    "seed": 42,
    "stage_params": {"generation": {"duration_seconds": 30}},
    "response_format": "wav"
  }' \
  --output house.wav
```

`input` is the prompt; genre, instruments, mood and tempo all help. `stage_params.generation.duration_seconds` sets the length, from 0.1 to 380 seconds; the default is 120 seconds, as in the official library. `seed` (0 to 2⁶³ − 1) makes a request reproducible; without it every request draws a new random seed. Voices, streaming, sampling fields and other generation settings are rejected with a 400 error. The model serves only the speech endpoints; `/generate` and chat requests are refused with a 400 error. Prompts longer than 8192 characters are refused too, since the model reads at most 256 tokens. For Python or the OpenAI SDK, the [TTS client examples](../basic_usage/tts.md#python) work with these fields.

## Limitations

- Only Stable Audio 3 Medium is supported. Small Music and Small SFX use a different autoencoder.
- Only NVIDIA GPUs are tested: Hopper GPUs run attention on FA3, other NVIDIA GPUs on SDPA. Other accelerators start but run untested paths.
- Only text-to-audio is supported. The official library's audio-to-audio editing, inpainting and LoRA loading are not.
- The checkpoint is distilled for 8 sampling steps without classifier-free guidance, so steps and guidance are fixed.

## Validation

```bash
pytest tests/unit_test/stable_audio3 -q
```

The CPU tests cover request validation, the official latent lengths and noise schedule, and that batching and length groups leave every request's audio unchanged. On a GPU, one more case checks the compiled blocks and CUDA graphs against eager runs.

```bash
STABLE_AUDIO3_MODEL_PATH=stabilityai/stable-audio-3-medium pytest tests/test_model/test_stable_audio3.py -q
```

These tests start a server on the real checkpoint and check the returned lengths, that concurrent requests of mixed lengths return the audio of one request at a time, seeded reproducibility and invalid requests. They are skipped unless `STABLE_AUDIO3_MODEL_PATH` is set.

## Reproduce performance measurements

Run from a clean checkout with the repository dependencies installed. Download a fixed revision with `hf download stabilityai/stable-audio-3-medium --revision MODEL_REVISION` and use its returned snapshot directory as `MODEL_SNAPSHOT`. Keep `RESULTS_DIR` outside the checkout.

```bash
SOURCE_SHA="$(git rev-parse HEAD)"
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.eval.benchmark_music_generation \
  --model-path "$MODEL_SNAPSHOT" --model-revision "$MODEL_REVISION" \
  --expected-sha "$SOURCE_SHA" \
  --plan benchmarks/dataset/stable_audio3_http.json \
  --output-dir "$RESULTS_DIR" --port 18528 \
  --server-args --model-name stabilityai/stable-audio-3-medium
```

The plan records seven measured requests after two warmups for each 10, 30, 120 and 380 second duration, then compares 32 mixed-duration requests served sequentially and at concurrency 32. Exact returned sample counts and seeded sample hashes are checked. Batch invariance requires the Hopper FA3 backend; this plan is not a claim of byte equality for the SDPA path described above.

Run the same command with a different output directory and append `--generation.factory.enable_torch_compile false --generation.factory.enable_cuda_graph false` to measure eager execution on the same source and checkpoint. Compare the two `summary.json` files; warmup records are excluded from latency percentiles and throughput uses actual generated audio duration.

Each output directory contains `manifest.json` (source SHA, package and GPU identity, checkpoint revision and exact server command), the executed `plan.json`, `warmup.jsonl`, per-request `requests.jsonl`, `summary.json` and `server.log`. The runner requires the expected clean head and exits unsuccessfully on request, audio or parity failures. Preserve raw artifacts with each published table, and identify results from older heads as historical measurements.

Latency and request-round throughput stop at response receipt, before sample validation, hashing and amplitude statistics. Those checks run after all requests in the round finish.

# ACE-Music-V1-Flash

ACE-Music-V1-Flash generates a complete song from lyrics and a style caption. The Omni pipeline runs the looped Qwen3.5 language model in an SGLang generation stage, then passes its plan and music tokens through the FlowText2Music DiT and the 48 kHz stereo decoder. The public endpoint is `/v1/audio/speech`.

The integration supports the official BF16 checkpoint on one CUDA device with tensor parallel size 1. The checkpoint is distributed under the [ACE Music V1 Flash community license](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash).

## Checkpoint layout

Download the model repository and pass its root directory to Omni. The root manifest identifies the pipeline. The language model is loaded from `lm/`, and the acoustic components are loaded from `dit/` and `decoder/`.

```text
ACE-Music-V1-Flash/
├── config.json
├── lm/
│   ├── config.json
│   ├── model.safetensors
│   └── loop/
│       ├── config.json
│       └── weights.safetensors
├── dit/
└── decoder/
```

The supported BF16 component directories and their required files are published in the [official model repository](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/tree/main). Quantized language-model variants are not covered by this integration.

## Start the server

The example config can be used directly. `--model-path` overrides the example path.

```bash
sgl-omni serve \
  --model-path /path/to/ACE-Music-V1-Flash \
  --config examples/configs/ace_music_flash.yaml \
  --port 8000
```

The acoustic Qwen3.5 towers use `flash-linear-attention` for GDN and `causal-conv1d` for causal convolution when those optional packages are installed. The regular runtime provides Transformers and PyTorch fallbacks. DiT CUDA Graph capture is enabled by default. It can be disabled with `stages.ace_music_acoustic.factory.use_cudagraph: false`.

## Generate audio

Send lyrics through `input` and the style caption through `instructions`.

```bash
curl -fS -X POST http://localhost:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "ace-music-v1-flash",
    "input": "[Verse]\nLight comes over the hill\nWe follow the morning road",
    "instructions": "Warm folk-pop, acoustic guitar, steady drums, bright lead vocal",
    "response_format": "wav",
    "stage_params": {
      "ace_music_ar": {
        "duration_seconds": 12,
        "use_abc": false
      }
    },
    "seed": 7
  }' \
  --output song.wav
```

The model first generates a bounded plan. With `use_abc: true`, it generates an ABC section after the plan and before the music tokens. The request's `duration_seconds` sets a music-token budget at 25 tokens per second, up to the model's ten-minute limit. Actual output duration depends on the number of music tokens emitted. The response is a complete 48 kHz stereo WAV file. Streaming, voice selection, speed control, quantized LM weights, and tensor parallelism are not supported by this integration.

## Adapter details

The root manifest is resolved through the normal Omni model-path registry. The language-model stage uses SGLang's Qwen3.5 implementation and model registry. The loop metadata declares 24 physical layers and a depth from one to three. The adapter writes expanded logical layer counts and layer types into a temporary config overlay that links the checkpoint files, maps checkpoint tensors to each physical layer's first logical occurrence, and shares parameters across repeated logical visits. Cache slots remain separate per logical visit. The learned recurrent boundary injection and initial-state tensors are loaded from `lm/loop/weights.safetensors`.

The request builder validates the speech request and constructs the ACE prompt. A SGLang custom logits processor enforces plan, optional ABC, and music-token boundaries, stage limits, sampling settings, and repetition penalties. The stage adapter serializes the condition and generated music tokens into the typed pipeline payload.

The acoustic stage loads the DiT and decoder from the checkpoint root. It encodes caption and lyrics, advances the FlowText2Music ODE sampler, captures compatible DiT shapes in CUDA Graphs, and decodes the resulting latent windows. The timeline blends overlap regions and trims codec tail samples before the scheduler returns WAV audio.

## Tests

Run the local unit tests with the repository environment:

```bash
pytest -q tests/unit_test/ace_music_flash \
  tests/unit_test/models/test_model_capabilities.py
pytest -q tests/unit_test/test_stage_device_contract.py -k ace_music_flash
```

The unit cases cover loop depths 1, 2, and 3; loop config overlays; plan, ABC, and music-token constraints; per-request batching; request validation; stage configuration; typed payload loop behavior; and overlap-add timeline output across a 300-token audio sequence.

For an end-to-end check, point the test at a downloaded BF16 repository. It starts Omni with standard autoregressive decoding, requests a 12-second song without ABC and a 2-second song with ABC, then checks WAV decoding, sample rate, stereo channels, duration, finite values, and non-silent output.

```bash
ACE_MUSIC_MODEL_PATH=/path/to/ACE-Music-V1-Flash pytest -q \
  tests/test_model/test_ace_music_flash.py
```

The end-to-end test needs one CUDA device and the official BF16 checkpoint. It skips when `ACE_MUSIC_MODEL_PATH` is unset. Speculative decoding is reserved for a follow-up after SGLang exposes candidate-prefix state to custom logits processors during verification.

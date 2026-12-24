# Chatterbox

Chatterbox Multilingual speaks 23 languages with zero-shot voice cloning: one reference clip (or the packaged default voice) conditions a 520M Llama-shaped autoregressive backbone that emits speech tokens at 25 tokens per second, and an S3Gen vocoder decodes them to 24 kHz audio through `/v1/audio/speech`. The pipeline has three stages on one GPU: `preprocessing` normalizes the text per language, tokenizes it with the multilingual grapheme tokenizer, and encodes the reference clip into a speaker embedding, prompt speech tokens and the S3Gen reference features; `tts_engine` generates speech tokens on SGLang with classifier-free guidance; `vocoder` runs the S3Gen flow-matching solver and HiFi-GAN and applies the Perth watermark.

## Install

Chatterbox reuses the upstream ResembleAI package's tokenizer, VoiceEncoder and S3Gen modules. Install them in the serving environment before launching:

```bash
pip install --no-deps chatterbox-tts conformer resemble-perth \
    pykakasi==2.3.0 jaconv deprecated spacy-pkuseg srsly s3tokenizer onnx2torch onnx 'setuptools<81'
```

`--no-deps` keeps the repository's own `transformers` pin: the upstream package declares `transformers==5.2.0`, which the serving stack does not use. `setuptools<81` is needed because `resemble-perth` imports `pkg_resources`, which setuptools 81 removed; without it the Perth watermarker silently falls back to `None`. `jaconv`, `deprecated` and `srsly` are the transitive dependencies of `pykakasi` and `spacy-pkuseg` that `--no-deps` skips. Japanese, Chinese and Hebrew text additionally lean on `pykakasi`, `spacy-pkuseg` and `dicta-onnx`; a missing library only degrades that language's normalization, exactly like upstream.

## Convert a release

Serving reads one directory of safetensors and JSON. Convert the [ResembleAI/chatterbox](https://huggingface.co/ResembleAI/chatterbox) download once:

```bash
python -m sglang_omni.models.chatterbox.convert \
  --input /path/to/chatterbox \
  --output /path/to/chatterbox-mtl
```

The converter renames the backbone keys, drops the placeholder embedding and the training-only text head, writes the serving `config.json`, and copies `s3gen.pt`, `ve.pt`, `mtl_tokenizer.json`, `grapheme_mtl_merged_expanded_v1.json`, `Cangjie5_TC.json` and `conds.pt` next to the weights. `conds.pt` carries the packaged default voice, which serves requests without a reference clip.

## Serve

```bash
sgl-omni serve \
  --model-path /path/to/chatterbox-mtl \
  --config examples/configs/chatterbox.yaml \
  --port 8000
```

## Synthesize

Without a reference clip the packaged default voice speaks:

```bash
curl http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "chatterbox",
    "input": "Hello, how are you doing today?",
    "voice": "default"
  }' \
  --output speech.wav
```

Clone a voice from one clip by uploading a reference:

```bash
curl http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "chatterbox",
    "input": "¡Hola! Esta voz está clonada a partir de una sola grabación.",
    "language": "Spanish",
    "references": [{"audio_path": "/path/to/reference.wav"}]
  }' \
  --output speech.wav
```

`language` follows the shared speech API enum (`Auto`, `Chinese`, `English`, `French`, `German`, `Italian`, `Japanese`, `Korean`, `Portuguese`, `Russian`, `Spanish`); the frontend maps each name to the matching Chatterbox language code. Omitting it (or passing `Auto`) lets the tokenizer handle the text without a language tag. Internal `stage_params` callers can also pass one of the 23 two-letter codes (`ar`, `da`, `de`, `el`, `en`, `es`, `fi`, `fr`, `he`, `hi`, `it`, `ja`, `ko`, `ms`, `nl`, `no`, `pl`, `pt`, `ru`, `sv`, `sw`, `tr`, `zh`).

## Parameters

The sampling defaults follow the upstream `ChatterboxMultilingualTTS.generate` signature: `temperature` 0.8, `top_p` 1.0, `repetition_penalty` 2.0, and up to 1000 speech tokens (about 40 seconds of audio). `temperature`, `top_p`, `repetition_penalty`, `seed` and `max_new_tokens` are protocol fields. The model-specific knobs ride in `stage_params`:

| Parameter | Where | Default | Meaning |
|---|---|---|---|
| `cfg_weight` | `stage_params.engine.cfg_weight` | 0.5 | Classifier-free guidance strength; 0 disables the unconditional row |
| `exaggeration` | `stage_params.engine.exaggeration` | 0.5 | Prosody intensity in [0, 1] |
| `min_p` | `stage_params.engine.min_p` | 0.05 | min-p sampling floor |
| `watermark` | `stage_params.vocoder.watermark` | true | Perth inaudible watermark on the output waveform |

`speed` is not supported: the model paces its own audio, and the response always plays at 24 kHz.

## Licenses

| Part | Files | Source | License |
| --- | --- | --- | --- |
| T3 backbone, VoiceEncoder, S3Gen, tokenizer tables, default voice | `model.safetensors`, `s3gen.pt`, `ve.pt`, `mtl_tokenizer.json`, `grapheme_mtl_merged_expanded_v1.json`, `Cangjie5_TC.json`, `conds.pt` | [ResembleAI/chatterbox](https://huggingface.co/ResembleAI/chatterbox) | MIT |
| Chatterbox conditioning, sampling and vocoding logic | `sglang_omni/models/chatterbox/` | [resemble-ai/chatterbox](https://github.com/resemble-ai/chatterbox) | MIT |

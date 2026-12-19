# Irodori-TTS v4.1

Irodori-TTS v4.1 Small synthesizes mono Japanese speech at 48 kHz. Supply spoken text, optionally with inline emoji, a style caption in `instructions`, reference audio, or both a caption and references. The pipeline returns a complete utterance per request.

## Install and serve

Install the audio dependencies and the pinned DACVAE implementation from a root CUDA source checkout in your SGLang-Omni environment.

```sh
uv pip install --prerelease=allow -e '.[irodori-tts]' \
  'dacvae @ git+https://github.com/facebookresearch/dacvae.git@414c20785fc3a28373073ea8ef7a1316eeeaca6e'
sgl-omni serve --config examples/configs/irodori_tts.yaml
```

The example selects the pinned rectified-flow snapshot. For an offline launch, pass `--model-path /path/to/irodori` and `--generation.factory.codec_path /path/to/codec`. The model directory must contain `model.safetensors` and its bundled `tokenizer/` directory. The codec directory must contain `weights.pth` from `Aratako/Semantic-DACVAE-Japanese-32dim`. Set `--generation.factory.min_seconds` and `--generation.factory.max_seconds` to change the deployment duration window. The separate `Aratako/Irodori-TTS-v4.1-Small-MF` export selects MeanFlow from its checkpoint metadata.

## Generate speech

Set `SERVER_URL` to the server's base URL. This request returns a 2.137-second WAV with 102,576 samples.

```sh
curl --fail-with-body "$SERVER_URL/v1/audio/speech" \
  -H 'Content-Type: application/json' \
  -d '{"input":"おはようございます😊！","instructions":"明るい声で。","seed":0,"stage_params":{"generation":{"seconds":2.137,"trim_tail":false}}}' \
  -o greeting.wav
```

Use the default voice, even if the shared voices endpoint lists uploaded voices. Supply `ref_audio` for one reference or `references` for ordered clips. For example, use `{"references":[{"audio":"data:audio/wav;base64,..."}]}` with the clip's actual base64 data. If you supply both fields, the speech API appends `ref_audio` after `references`.

Reference audio inputs are capped by `--generation.factory.max_reference_seconds` (120 seconds cumulative across all clips by default); requests that exceed this admission limit return HTTP 400 before resampling or codec encoding. Within that limit, the codec downmixes, resamples, normalizes and encodes each contributing clip in full, concatenates the resulting latents in order, stops encoding further clips once the checkpoint's frame budget is met and trims the combined latents to that budget (120 seconds for v4.1 Small).

The text tokenizer reserves one of its 256 positions for the beginning-of-sequence token. The caption has its own 512-position budget. Exceeding either checkpoint limit returns HTTP 400.

| Generation option | Behavior |
| --- | --- |
| `seconds` | Manual target duration, clamped to the configured `min_seconds`–`max_seconds` window (0.5–30 seconds by default). Omit to predict duration from the text and available conditions. |
| `duration_scale` | Positive multiplier for the predicted number of codec frames. Defaults to 1. |
| `trim_tail` | Defaults to true. The v4.1 algorithm pads the latents with 20 zero frames and cuts at the start of the first near-zero, flat 20-frame window, even during an interior pause. A match at frame zero or no match keeps the full requested length. Set false for exact manual sample counts at native speed and sample rate. |
| `num_steps` | Positive number of Euler steps. Defaults to 40 for rectified flow and 4 for MeanFlow, capped by `--generation.factory.max_num_steps` (200 by default). Explicit values above the configured limit return HTTP 400 before dispatch. |
| `cfg_scale_text`, `cfg_scale_speaker`, `cfg_scale_caption` | Independent classifier-free guidance scales for rectified flow, defaulting to 3, 5 and 3. A nonpositive scale disables its branch. MeanFlow uses distilled guidance. |

Pass these options under `stage_params.generation`. The top-level `seed` accepts integers from 0 through 2⁶⁴−1. Omitting it draws a fresh seed. Use `response_format: "pcm"` for little-endian PCM16, or `"wav"` for a WAV container. The shared speech encoder applies the requested output sample rate and playback speed after synthesis.

On `/v1/audio/speech/batch`, each item's `stage_params` replaces the shared `stage_params` when provided. The server validates the merged requests independently. A valid batch can return HTTP 200 with successful audio and an item-level 400 for an excessive step count.

The decoder bypasses DACVAE's internal watermark. The pipeline also omits SilentCipher postprocessing. For waveform comparisons, use the v4.1 output before SilentCipher watermarking at native sample rate and speed.

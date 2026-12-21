# VoxCPM speech synthesis

VoxCPM 1.0, 1.5 and 2 support text-to-speech and voice continuation on one GPU. VoxCPM2 also supports voice cloning without a transcript.

The model output sample rates are 16,000 Hz for VoxCPM 1.0, 44,100 Hz for VoxCPM 1.5 and 48,000 Hz for VoxCPM2. Reference input is decoded and resampled according to the checkpoint generation's official preprocessing; it need not already match the output rate.

## Single-GPU launch

Choose one command below for VoxCPM-0.5B (1.0), VoxCPM1.5 or VoxCPM2, respectively. Use `CUDA_VISIBLE_DEVICES` to select a single GPU.

```bash
sgl-omni serve --config examples/configs/voxcpm1.yaml --host 127.0.0.1 --port 8000
sgl-omni serve --config examples/configs/voxcpm.yaml --host 127.0.0.1 --port 8000
sgl-omni serve --config examples/configs/voxcpm2.yaml --host 127.0.0.1 --port 8000
```

Run one server at a time. To pin a checkpoint, set model_path in a copy of the configuration to the local snapshot directory. Full prefill CUDA Graph and torch.compile are not supported. Custom CFM step counts use eager execution when they differ from the captured default.

## Speech requests

All modes use /v1/audio/speech. A non-streaming WAV request is:

```bash
curl http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello, this is a speech test.","response_format":"wav","seed":7,"inference_timesteps":10,"cfg_value":2.0}' \
  --output speech.wav
```

For reference-conditioned synthesis, supply ref_audio as a supported audio data URI or an authorized audio URL, and include `ref_text` for continuation. VoxCPM 1.x always uses continuation, treating a missing transcript as empty. For VoxCPM2 reference-only mode, omit `ref_text` or set it to `null`. An explicit string, including `""` or whitespace, selects continuation and is prepended verbatim to the target text. A local file path requires the server's explicit --allowed-local-media-path configuration; do not expose arbitrary filesystem access.

```json
{
  "input": "The newly generated sentence.",
  "ref_audio": "data:audio/wav;base64,<encoded-reference-audio>",
  "ref_text": "The exact transcript of the reference recording.",
  "response_format": "wav",
  "seed": 7
}
```

For VoxCPM2 dual conditioning, add `"reference_mode": "ref_continuation"` to the JSON above. This uses the same recording twice: as an isolated voice reference and as a continuation with its transcript. Omitting the field preserves the default continuation mode. See [#4006](https://github.com/sgl-project/sglang-omni/issues/4006#issuecomment-7901391637) for the offline cloning comparison.

`streaming_prefix_len` controls decoder history, not playback buffering. A value of 1 disables reference history in the decoder. VoxCPM2 always starts streaming without decoder history. The reference still conditions generation.

Non-streaming requests decode all generated latents at completion. For long requests on memory-constrained servers, set `SGLANG_VOXCPM_WHOLE_UTTERANCE=0` before startup to decode incrementally. This can change the waveform. For short references, the 1.x offline decoder may trim more than the actual reference length, removing the start of generated speech.

For streaming, request raw PCM and consume chunks in arrival order. The concatenated body is signed 16-bit little-endian mono audio at the model's output sample rate, not a WAV file with a container header.

```bash
curl --no-buffer http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello, this is a speech test.","stream":true,"response_format":"pcm","seed":7}' \
  --output speech.pcm
```

## Generation and reproducibility

`inference_timesteps` selects the number of CFM solver steps. `cfg_value` controls classifier-free guidance and accepts zero. `max_new_tokens` defaults to 4,096 acoustic patches for all versions, not text tokens or milliseconds. The effective cap is the smaller of the requested patch count and `6 * target_token_count + 10`. `min_len` uses a zero-based stop index, not a duration. For one- or two-patch previews, omit `min_len` so the default fits the requested budget. An explicit `min_len` must be below `max_new_tokens`.

The batch speech endpoint accepts `cfg_value`, `inference_timesteps`, `min_len` and `streaming_prefix_len` as shared defaults or per-item overrides. The speech WebSocket accepts the same controls in `session.config` and applies them to each sentence. Send numeric values, not booleans. Use integers for seeds, step counts and patch counts.

Pass `seed` to repeat the noise sequence for a request. If omitted, the engine chooses a random seed. The same seed does not guarantee identical audio across attention backends, batches or hardware.

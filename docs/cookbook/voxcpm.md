# VoxCPM speech synthesis

VoxCPM 1.0, 1.5 and 2 support text-to-speech and voice continuation on one GPU. VoxCPM2 also supports voice cloning without a transcript.

The model output sample rates are 16,000 Hz for VoxCPM 1.0, 44,100 Hz for VoxCPM 1.5 and 48,000 Hz for VoxCPM2. Reference input is decoded and resampled according to the checkpoint generation's official preprocessing; it need not already match the output rate.

## Single-GPU launch

Install the target repository dependencies and download the checkpoint at the revision used for validation. Select one allocated GPU using CUDA_VISIBLE_DEVICES; inside that process the selected card is logical device zero. The following commands bind the HTTP service to loopback.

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

For reference-conditioned synthesis, supply ref_audio as a supported audio data URI or an authorized audio URL, and include ref_text for both 1.x versions and continuation mode in VoxCPM2. For VoxCPM2 reference-only mode, omit `ref_text` or set it to `null`. An explicit string, including `""` or whitespace, selects continuation and is prepended verbatim to the target text. A local file path requires the server's explicit --allowed-local-media-path configuration; do not expose arbitrary filesystem access.

```json
{
  "input": "The newly generated sentence.",
  "ref_audio": "data:audio/wav;base64,<encoded-reference-audio>",
  "ref_text": "The exact transcript of the reference recording.",
  "response_format": "wav",
  "seed": 7
}
```

For continuation with `streaming_prefix_len=1`, the decoder receives no reference history. Reference audio still conditions generation. This deliberately differs from the upstream low-level offline path that slices from `-context_len` even when the context length is zero: that slice selects the whole sequence and can prepend prompt audio. The service does not reproduce this behavior. Default prefix lengths are unaffected.

The runner emits the first decoded audio patch immediately. `streaming_prefix_len` controls decoder history, not how many decoded patches are held before playback. VoxCPM2 starts the streaming decoder without reference history even on the default path. Continuation audio still conditions the LM and CFM, and whole-utterance decoding still uses its reference prefix. With `SGLANG_VOXCPM_VAE_DECODE_EVERY` greater than one, each decode group is emitted when ready, including a shorter final group. HTTP transport may split or combine these chunks.

By default, non-streaming requests retain the generated latents and run the VAE once at completion, matching the offline decoder convention. Peak GPU memory increases with utterance length. For long requests on memory-constrained servers, set `SGLANG_VOXCPM_WHOLE_UTTERANCE=0` before startup to concatenate incrementally decoded chunks instead. This can change the waveform. Streaming requests always decode incrementally, including in mixed batches.

For short continuation references, the V1 and V1.5 offline decoders trim the configured history window even when it contains fewer reference patches, which can remove the start of generated speech. If that would erase the entire preview, the service trims only the actual reference history instead. V2 always trims the actual history.

For streaming, request raw PCM and consume chunks in arrival order. The concatenated body is signed 16-bit little-endian mono audio at the model's output sample rate, not a WAV file with a container header.

```bash
curl --no-buffer http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello, this is a speech test.","stream":true,"response_format":"pcm","seed":7}' \
  --output speech.pcm
```

## Generation and reproducibility

`inference_timesteps` selects the number of CFM solver steps. `cfg_value` controls classifier-free guidance and accepts zero. The runner keeps guidance and temperature in FP32 until multiplication, then rounds the products to the solver dtype. `max_new_tokens` defaults to 4,096 acoustic patches for all versions, not text tokens or milliseconds. The effective cap is the smaller of the requested patch count and `6 * target_token_count + 10`. `min_len` uses a zero-based stop index, not a duration. For one- or two-patch previews, omit `min_len` so the default fits the requested budget. An explicit `min_len` must be below `max_new_tokens`. `streaming_prefix_len` controls decoder history, not emission buffering.

The batch speech endpoint accepts `cfg_value`, `inference_timesteps`, `min_len` and `streaming_prefix_len` as shared defaults or per-item overrides. The speech WebSocket accepts the same controls in `session.config` and applies them to each sentence. Send numeric values, not booleans. Use integers for seeds, step counts and patch counts.

To match a single HTTP prompt over WebSocket, set `"split_granularity": "commit"` in `session.config`. Send the target in one or more `input.text` messages followed by `input.commit` or `input.done`. This preserves a leading separator after the reference transcript and keeps punctuation such as the decimal point in `3.14` within one generation. Unlike the default sentence mode, synthesis waits for an explicit boundary.

Each request uses an independent continuous noise generator. If `seed` is omitted, the engine draws a random 32-bit seed once for that request. The direct engine result includes the effective seed in `generation_kwargs["seed"]`; pass that value explicitly to replay the request. The HTTP audio response does not include this metadata. The direct engine accepts PyTorch seeds from −2⁶³ to 2⁶⁴−1 inclusive; the HTTP speech API requires nonnegative seeds. A seed alone does not guarantee bitwise equality across different attention backends, batch organizations or hardware.

## Seed-TTS-Eval offline cloning

Use the full English (1,088) or Chinese (2,020) split, including index zero. The benchmark flag selects continuation for V1.0 and V1.5. For V2 it uses the same recording twice: a right-padded isolated prefix and a left-padded continuation with transcript. This opt-in recipe does not change ordinary speech requests. Use seed 7, CFG 2, ten solver steps, temperature 1, minimum length 2 and a 4,096-patch cap with the text-relative bound. Generate once without retries or output selection.

```bash
python -m scripts.voxcpm_generate --seedtts-eval --version v2 --mode continuation \
  --checkpoint "$MODEL" --dataset "$ZH_PARQUET" --language zh --end-index 2020 \
  --output-directory "$OUTPUT"
python -m scripts.voxcpm_seedtts_score --generation "$OUTPUT" --dataset "$ZH_PARQUET" \
  --metric asr --checkpoint "$PARAFORMER_ZH" --output "$OUTPUT/asr.jsonl"
python -m scripts.voxcpm_seedtts_score --generation "$OUTPUT" --dataset "$ZH_PARQUET" \
  --metric sim --checkpoint "$WAVLM_FINETUNE" --wavlm-base "$WAVLM_BASE" --output "$OUTPUT/sim.jsonl"
```

Run scoring separately from synthesis. For English, use the English Parquet file, `--language en --end-index 1088` and the Whisper-large-v3 directory for ASR. The ASR environment used FunASR 1.4.30 (ModelScope paraformer-zh), zhconv 1.4.3, Transformers 4.46.3 and jiwer 3.0.5. Use the [Seed-TTS-Eval](https://github.com/BytedanceSpeech/seed-tts-eval/tree/752f4297f090c46bb1a55a1f7439e5944ddefe8d) speaker verification checkpoint and the WavLM-large base model. The scorer converts Chinese hypotheses to Simplified Chinese, preserves apostrophes and averages per-utterance rates. These offline cloning metrics do not measure streaming quality.

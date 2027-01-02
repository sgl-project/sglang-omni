# VibeVoice ASR

[Microsoft VibeVoice-ASR-HF](https://huggingface.co/microsoft/VibeVoice-ASR-HF) transcribes speech and identifies speakers and turn boundaries. Use the Transformers checkpoint with the `-HF` suffix. The original training checkpoint uses a different architecture and weight layout.

## Serve on one GPU

```bash
sgl-omni serve --model-path microsoft/VibeVoice-ASR-HF --port 8000
```

## Transcribe audio

```bash
curl http://localhost:8000/v1/audio/transcriptions \
  -F file=@meeting.wav \
  -F model=microsoft/VibeVoice-ASR-HF \
  -F response_format=verbose_json
```

Use `json` or `text` for plain text. The `verbose_json` response includes segments with speaker labels such as `[S00]` and timestamps in seconds. Use `srt` or `vtt` for subtitles. When generation stops in the middle of a turn, only complete turns appear in the response.

Audio is resampled to 24 kHz. For domain-specific terms, supply a short `prompt`. The acoustic and semantic encoders process the audio before the SGLang decoder generates the transcript. Long recordings require enough GPU memory for the encoders even with chunked prefill enabled.

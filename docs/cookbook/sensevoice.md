# SenseVoiceSmall

Use the Python server to transcribe uploaded recordings with
[SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall).
The model recognizes Mandarin, Cantonese, English, Japanese and Korean.
It predicts a language, emotion and acoustic event alongside the words.

## Launch the server

After [installation](../get_started/installation.md), start one GPU worker.
The server loads the original PyTorch checkpoint directly. It does not run
Python code from the model repository or require FunASR.

```bash
sgl-omni serve --model-path FunAudioLLM/SenseVoiceSmall --port 8000
```

For offline use, fetch the four runtime files and pass the directory as
`--model-path`.

```bash
hf download FunAudioLLM/SenseVoiceSmall model.pt config.yaml am.mvn \
  chn_jpn_yue_eng_ko_spectok.bpe.model \
  --revision e8033a3ec0ea17f96bff0a25158cd6853014c70e --local-dir sensevoice
sgl-omni serve --model-path ./sensevoice --port 8000
```

## Transcribe audio

Omit `language` for automatic recognition, or pass `zh`, `yue`, `en`, `ja` or
`ko` as a hint. The default response contains plain text. Use
`response_format=verbose_json` to include the duration and, for a single clip,
the detected language.

```bash
curl http://localhost:8000/v1/audio/transcriptions \
  -F model=FunAudioLLM/SenseVoiceSmall \
  -F file=@speech.wav -F language=en -F response_format=verbose_json
```

The server resamples audio to 16 kHz and requires at least 25 ms of signal.
For a single clip, a sample rate that requires an oversized resampling
filter returns HTTP 400. Resample such recordings to 16 kHz before uploading.
An all-zero clip returns empty text without running the encoder. For files
longer than 30 seconds the shared transcription handler splits the recording,
skips low-volume chunks and reports the supplied language hint when present.
Use `stream=false` for these files. For shorter files `stream=true`
returns the completed transcript as one event. The model decodes a whole
clip at once and does not provide live partial transcripts, word timestamps,
translation, prompts or beam search.

## Configure recognition

Add these options to the launch command as needed.

| Option | Default | Behavior |
|---|---|---|
| `--asr.factory.include_tags` | `false` | Set to `true` to keep the original language, emotion, event and text normalization tags. |
| `--asr.factory.use_itn` | `true` | Set to `false` to request text without inverse text normalization. |
| `--asr.factory.dither` | `0` | Set to `1.0` for the random waveform dither used by FunASR 1.5.0. The server disables this noise by default for repeatability. Changing dither can change the transcript. |
| `--asr.factory.max_batch_size` | `8` | Limit the number of clips in one encoder pass. Use `1` for serial processing. |
| `--asr.factory.max_batch_wait_ms` | `2` | Wait up to this long for more queued work after finding a second clip. A lone request starts immediately. |

## Model license

SenseVoiceSmall by FunAudioLLM / FunASR, Alibaba Group.
[Original model](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) ·
[FunASR Model License v1.1 and SenseVoiceSmall clarification](https://github.com/QwenAudio/SenseVoice/blob/main/MODEL_LICENSE.md)

# Kokoro-82M

[hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) synthesizes mono speech at 24 kHz. Use a preset American English, British English or Mandarin voice without uploading a recording. One worker runs the speech model and shares it across the language frontends.

## Install and serve

From a [working installation](../get_started/installation.md), install the optional synthesis package and its English text model before starting the server.

```bash
python -m pip install kokoro==0.9.4 'misaki[en,zh]==0.9.4' 'spacy>=3.8.5,<3.9'
python -m spacy download en_core_web_sm
sgl-omni serve --config examples/configs/kokoro.yaml --port 8000
```

For offline serving, download the checkpoint first and pass its directory with `--model-path`. Keep the config flag because the checkpoint has no architecture identifier. The directory must contain `config.json`, `kokoro-v1_0.pth` and `voices/af_heart.pt`. Include the other English or Mandarin voice files you plan to use. Restart the worker after adding voices.

## Synthesize speech

```bash
curl -fsS http://localhost:8000/v1/audio/voices
curl -fsS http://localhost:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"The train leaves early tomorrow morning.","voice":"bf_emma","speed":1.25,"response_format":"wav"}' \
  --output speech.wav
```

The default voice is `af_heart`. The voice name selects the language and accent. Names beginning with `af_` or `am_` use American English. Names beginning with `bf_` or `bm_` use British English. Use a `zf_` or `zm_` voice for Mandarin. Use one language per request. The text frontends accept integers up to 306 digits in English and 16 in Mandarin. Kokoro applies `speed` to phoneme durations during synthesis. The endpoint can independently convert the output sample rate with `sample_rate`. Voice cloning, instructions and sampling parameters are unsupported.

## Stream audio

```bash
curl -fsSN http://localhost:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"Welcome aboard.\nThe next stop is Central Station.","voice":"af_heart","stream":true,"response_format":"pcm"}' \
  --output speech.pcm
ffplay -f s16le -ar 24000 -ch_layout mono speech.pcm
```

Separate spoken lines with a newline to receive the first line while later lines are still being synthesized. Kokoro also divides long passages at phoneme boundaries. A short, single line typically yields one audio block. The worker processes one request at a time and checks for cancellation between blocks.

The server checks each non-empty line before it starts streaming. Each line needs text in the selected voice's language or digits. Blank lines are ignored. For example, send an English announcement and its Mandarin translation in separate requests with the corresponding voices.

## Check the output

With a local checkpoint containing `af_heart` and `zf_xiaobei`, compare the streamed English and Mandarin audio against the Python package on CPU. The test fixes the vocoder noise for each comparison.

```bash
KOKORO_MODEL_PATH=/path/to/Kokoro-82M python -m pytest -q tests/test_model/test_kokoro.py
```

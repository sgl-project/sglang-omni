# MOSS-Speech

MOSS-Speech answers English and Chinese text or spoken questions through `/v1/chat/completions`. Select one output modality per request. Speech replies require a voice reference and return a complete 24 kHz waveform.

The model answers questions in its own words. It does not support verbatim text-to-speech requests through `/v1/audio/speech`.

## Install codec dependencies

From the source checkout with your virtual environment activated, install the MOSS-Speech extra and prepare the external codec sources. The extra installs Python dependencies. The codec also requires the MOSS-Speech and Matcha-TTS source trees because MOSS-Speech does not provide an installable Python package. These revisions match MOSS-Speech-Codec revision `eeec733e4e1dea7da444d332d8e1621ef257414c`.

```bash
uv pip install --prerelease=allow -e '.[moss-speech]'

moss_speech_sources="${VIRTUAL_ENV:?Activate your virtual environment first}/src/moss-speech-codec"
mkdir -p "$moss_speech_sources"
git clone https://github.com/OpenMOSS/MOSS-Speech.git "$moss_speech_sources/MOSS-Speech"
git -C "$moss_speech_sources/MOSS-Speech" checkout 1ea408a10d07b9fdc7a27bce19d1211b62067784
git clone https://github.com/shivammehta25/Matcha-TTS.git "$moss_speech_sources/Matcha-TTS"
git -C "$moss_speech_sources/Matcha-TTS" checkout bd4d90d93214b37f7a159cf205ae85762c2c10aa

export PYTHONPATH="$moss_speech_sources:$moss_speech_sources/MOSS-Speech:$moss_speech_sources/Matcha-TTS${PYTHONPATH:+:$PYTHONPATH}"
```

Start `sgl-omni serve` from this shell so its workers inherit `PYTHONPATH`. When starting from a new shell or service, set `moss_speech_sources` and `PYTHONPATH` again. Keep all three source paths because the codec configuration imports `Matcha-TTS.matcha` and its Python modules import `matcha` and `cosyvoice`.

## Launch

Run these commands from the same checkout and shell.

```bash
hf download OpenMOSS-Team/MOSS-Speech --revision cff025bb41d8459d59abac0b5e44aba7f659ec9e --local-dir ./weights/MOSS-Speech
sgl-omni serve --config examples/configs/moss_speech.yaml --model-name moss-speech --port 8008
```

The example uses one CUDA GPU with BF16 autoregressive weights, FlashInfer attention, and decode CUDA Graphs. It sets `ar_engine.engine.max_running_requests` to 16 (C16). The model config defaults to four concurrent AR requests. The KV cache uses the memory left in the `ar_engine` budget, so long replies do not wait for each other. Preprocessing encodes spoken questions and voice references, and the vocoder generates audio one reply at a time. Text replies skip the vocoder. Both codec stages download `OpenMOSS-Team/MOSS-Speech-Codec` at the revision above. To use another copy, set `preprocessing.factory.codec_path` and `audio_vocoder.factory.codec_path` to a local directory or to `<repo_id>@<40-character commit>`. Set `--ar_engine.engine.disable_cuda_graph true` for eager execution.

## Send text and spoken questions

For each speech reply, send `audio.ref_audio` as a data URI, an HTTP(S) URL or a server-side file path allowed by the server's media policy. Use a voice clip of at most 30 seconds. The server averages stereo questions and voice clips to mono. URLs for spoken questions and voice references must resolve to public addresses, and each download is limited to 10 MiB. Send longer questions as `input_audio` data.

The offline decoder's fixed noise buffer holds 15,000 mel frames, enough for 3,750 audio tokens across the reference and the reply. The server reserves space for the reference tokens and caps speech generation at the remaining capacity. A 30-second reference uses 375 tokens, leaving up to 3,375 generation steps. Replies that reach the cap return `finish_reason="length"`. Text replies keep the model's context limit.

Save a spoken question as `question.wav` and a voice reference as `voice.wav` in your client directory. This example requests text and speech replies for each input. It prints text replies and saves speech replies as WAV files.

```python
import base64
from pathlib import Path

import requests


def encode_wav(path: str) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


spoken_question = [
    {
        "type": "input_audio",
        "input_audio": {"format": "wav", "data": encode_wav("question.wav")},
    }
]
voice_reference = "data:audio/wav;base64," + encode_wav("voice.wav")
for source, content in [("text", "What is the capital of France?"), ("speech", spoken_question)]:
    for modality in ("text", "audio"):
        body = {
            "model": "moss-speech",
            "messages": [{"role": "user", "content": content}],
            "modalities": [modality],
            "stream": False,
            "max_tokens": 512,
        }
        if modality == "audio":
            body["audio"] = {"format": "wav", "ref_audio": voice_reference}
        response = requests.post("http://localhost:8008/v1/chat/completions", json=body, timeout=300)
        response.raise_for_status()
        message = response.json()["choices"][0]["message"]
        if modality == "audio":
            Path(f"{source}-reply.wav").write_bytes(base64.b64decode(message["audio"]["data"]))
        else:
            print(message["content"])
```

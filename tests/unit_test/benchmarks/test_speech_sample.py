import base64
import json
import wave

import httpx
import pytest

from benchmarks.tts_serving.speech_sample import RATE, sample


@pytest.mark.parametrize("case", ["ok", "silent", "wrong-rate", "partial", "error"])
def test_streamed_listening_sample(tmp_path, case):
    pcm = b"\x00\x20\x00\xe0" * 2400
    reference = tmp_path / "ref.wav"
    with wave.open(str(reference), "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)

    def respond(request):
        body = json.loads(request.content)
        assert "language" not in body
        assert body["input"] == "Hello"
        assert base64.b64decode(body["references"][0]["data"]) == reference.read_bytes()
        assert body["references"][0]["text"] == "Reference"
        assert body["sample_rate"] == RATE and body["stream"]
        return httpx.Response(
            422 if case == "error" else 200,
            headers={
                "Content-Type": "audio/pcm",
                "X-Sample-Rate": "44100" if case == "wrong-rate" else str(RATE),
            },
            content={"silent": bytes(len(pcm)), "partial": pcm[:-1]}.get(case, pcm),
        )

    output = tmp_path / "sample.wav"
    args = (
        "http://speech.test/v1/audio/speech",
        "tts",
        "Hello",
        reference,
        "Reference",
        output,
    )
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        if case != "ok":
            with pytest.raises((ValueError, httpx.HTTPStatusError)):
                sample(client, *args)
            assert not output.exists()
        else:
            result = sample(client, *args)
            assert result["duration_s"] == pytest.approx(0.2)
            with wave.open(str(output)) as wav:
                assert wav.getparams()[:3] == (1, 2, RATE)
                assert wav.readframes(wav.getnframes()) == pcm

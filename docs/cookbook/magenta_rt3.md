# Magenta RealTime 3

[Magenta RealTime 3](https://huggingface.co/google/magenta-realtime-3) (`google/magenta-realtime-3`) is a live audio-to-audio music accompaniment model from Google DeepMind that listens to a 48 kHz input track and generates a 48 kHz stereo accompaniment in 40 ms (25 Hz) frames, steered by style prompts, an instrument role, and three guidance scales that can change mid-stream. SGLang-Omni serves it in two modes on a single GPU: live sessions over `/v1/realtime` (`--variant session --enable-realtime`) and offline file-to-file accompaniment over `/v1/chat/completions` (the default pipeline).

## Prerequisites

Follow [Installation](../get_started/installation.md), then launch from the repository root.

For Intel GPUs, follow the [Magenta RealTime 3 XPU recipe](../other_platforms/installation_xpu.md#magenta-realtime-3-live-music-accompaniment-single-xpu).

Start the realtime session server:

```bash
python -m sglang_omni.cli serve \
  --model-path google/magenta-realtime-3 \
  --variant session \
  --enable-realtime \
  --port 8000
```

Add `--max_sessions N` (default `4`) to change how many concurrent realtime sessions the server admits.

The generate stage waits up to `gather_window_ms` (default `10`) for the other streaming sessions whose next frame is due within that time, so that it runs in the same model step; a session that has sent no audio yet, has ended or stopped streaming, or runs out of phase by more than the window is not waited for. `--mrt3.factory.gather_window_ms 0` steps whatever is ready.

Start the offline file-to-file server:

```bash
python -m sglang_omni.cli serve \
  --model-path google/magenta-realtime-3 \
  --port 8000
```

Add `--generate.factory.max_batch_size N` (default `4`) to change how many concurrent offline requests are stepped together. The realtime server is ready when it logs `the server is ready`, the offline server when it logs `Uvicorn running on`; a few `Coordinator aborted` lines during realtime warm-up are expected. The weights download without a Hugging Face token. `--model-path` accepts either `google/magenta-realtime-3` (downloading `checkpoints/mrt3_base.safetensors`, `resources/spectrostream/`, and `resources/musiccoca/`) or a local directory with the same layout.

## Realtime Sessions

Connect to `ws://127.0.0.1:8000/v1/realtime`, wait for `session.created`, and send `session.update` with `type: "realtime"`, `output_modalities: ["audio"]`, and `audio.input.format` and `audio.output.format` set to `{"type": "audio/pcm", "rate": 48000, "channels": 2}` (other sample rates are rejected). Stream 48 kHz interleaved stereo signed 16-bit little-endian PCM in 40 ms frames (`1920` samples per channel, `7680` bytes) via `input_audio_buffer.append`, each carrying `"sglang": {"seq": N}` with `N` counting frames from 0. Without `channels`, a session is mono: its input is duplicated to both channels and its output is the mono downmix.

Set style through `instructions` (a text prompt), `sglang.sampling.magenta_rt3.style_prompts` (1 to 6 weighted text prompts), `sglang.reference_audio` (`{"media_type": "audio/wav", "data": "<base64 PCM16 WAV>"}`, fixed when the session opens), or `sglang.sampling.magenta_rt3.style_tokens` (12 raw codes, mutually exclusive with text and audio prompts). Set `role`, guidance scales, and sampling options under `sglang.sampling` and `sglang.sampling.magenta_rt3`. Send another `session.update` at any time during the session to update `instructions` or `sglang.sampling`; after `session.updated`, the new controls apply starting on the next 40 ms frame.

The accompaniment arrives on `response.output_audio.delta` in the negotiated format: interleaved stereo (`7680` bytes per frame) for a stereo session, the mono downmix (`3840` bytes) otherwise. Send `sglang.input_audio.end`, wait for `sglang.input_audio.drained`, and then send `session.close`. The first emitted frame is silence while the streaming encoder primes (one-frame stream lag); delaying live playback by 6 additional frames (240 ms) aligns its musical content with the input track.

Run the example client against a running session server (pass `--url ws://127.0.0.1:<port>/v1/realtime` if the server is not on port 8000); it streams a 48 kHz mono or stereo WAV paced like live input and writes the stereo accompaniment. Its options follow the official command line (`--prompt`, `--role`, `--temperature`, `--top-k`, `--cfg-musiccoca`, `--cfg-audio`, `--cfg-role`, plus `--seed` and `--url`):

```bash
python examples/run_magenta_rt3.py song.wav bass.wav --prompt "flute" --role bass
```

To jam live from a sound card instead, install `sounddevice` (`uv pip install sounddevice`; it needs the PortAudio library, e.g. `apt-get install libportaudio2`) and run the live client; it streams the input device in 40 ms blocks and plays the accompaniment on the output device (`--input-device`, `--input-gain-db` default `15`):

```bash
python examples/run_magenta_rt3_live.py --prompt bass --role bass
```

To change controls mid-stream, send another `session.update` from your own client; for example, switch to drums driven by a weighted mix of two prompts:

```json
{
  "type": "session.update",
  "event_id": "update-1",
  "session": {
    "instructions": "",
    "sglang": {
      "sampling": {
        "magenta_rt3": {
          "role": "drums",
          "style_prompts": [
            {"text": "funky slap bass", "weight": 2.0},
            {"text": "lo-fi hip hop", "weight": 1.0}
          ],
          "role_guidance_scale": 3.0
        }
      }
    }
  }
}
```

## Offline File-to-File

With the default (offline) server running, send `POST /v1/chat/completions` with `"modalities": ["audio"]` and a single recording in `"audios"` (local path, HTTP(S) URL, or `data:` URI; any sample rate is resampled to 48 kHz, mono is duplicated to stereo, and inputs with more than two channels are rejected). Put a text style prompt in `messages` (or an empty string for no text prompt), `temperature`, `top_k`, and `seed` at the top level (or under `stage_params.preprocessing`), and Magenta RealTime 3 controls under `stage_params.preprocessing`. Local paths and `file://` URLs are read as given; start the server with `--allowed-local-media-path /abs/media-dir` to confine them to that directory.

A recording shorter than one 40 ms frame is rejected with HTTP 400.

By default, `output_alignment` is `"content"`, which delays the output by 6 frames (240 ms; with the priming frame it starts with 7 silent frames) so its musical content aligns with the input track. Set `"output_alignment": "stream"` to return the unshifted stream output. The response returns base64-encoded 48 kHz stereo PCM16 WAV in `choices[0].message.audio.data`:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "google/magenta-realtime-3",
    "messages": [{"role": "user", "content": "warm jazz piano trio"}],
    "audios": ["/path/to/song.wav"],
    "modalities": ["audio"],
    "temperature": 1.0,
    "top_k": 30,
    "seed": 42,
    "stage_params": {
      "preprocessing": {
        "role": "bass",
        "style_guidance_scale": 1.4,
        "audio_guidance_scale": 0.6,
        "role_guidance_scale": 3.6,
        "output_alignment": "content"
      }
    }
  }' | python -c 'import base64, json, sys; open("accompaniment.wav", "wb").write(base64.b64decode(json.load(sys.stdin)["choices"][0]["message"]["audio"]["data"]))'
```

## Parameters

In realtime sessions, place `temperature`, `top_k`, and `seed` under `session.sglang.sampling`, Magenta RealTime 3 controls under `session.sglang.sampling.magenta_rt3`, text style in `session.instructions`, and audio style in `session.sglang.reference_audio`. In offline requests, place `temperature`, `top_k`, and `seed` at the top level or under `stage_params.preprocessing`, text style in `messages`, and all other controls below under `stage_params.preprocessing`.

| Parameter | Default | Range / values | Meaning |
|---|---|---|---|
| `instructions` (realtime) / `messages` text (offline) | None (masked) | Non-empty string | Text style prompt encoded by MusicCoCa; mixed with weight `1.0` alongside any `style_prompts` or audio style prompt. |
| `style_prompts` | None | 1 to 6 `{"text": str, "weight": float > 0}` items (`weight` defaults to `1.0`) | Weighted text style prompts averaged in MusicCoCa embedding space before quantization; cannot be combined with `style_tokens`. |
| `reference_audio` (realtime, open only) / `style_audio` (offline) | None | Realtime: `{"media_type": "audio/wav", "data": "<base64>"}` (PCM16 WAV, 8–48 kHz, mono/stereo, up to 30 s and 1 MiB); Offline: path, URL, or `data:` URI | Audio style clip resampled to 16 kHz mono and mixed with weight `1.0` alongside any text prompts; cannot be combined with `style_tokens`. |
| `style_tokens` | All `-1` (masked) | 12 integers in `[-1, 1023]` | Raw MusicCoCa style tokens (`-1` masks a level); cannot be combined with text or audio style prompts. |
| `style_rvq_levels` | `6` | Integer in `[0, 12]` | Number of style RVQ levels kept; levels at or above this count are masked to `-1`. |
| `role` | `null` (masked) | `"bass"`, `"drums"`, `"other"`, `"bass+drums"`, `"bass+other"`, `"drums+other"`, `"bass+drums+other"`, or `null` | Target accompaniment role. |
| `style_guidance_scale` | `1.4` | Float; clamped to `[-1.0, 4.0]` and rounded to `0.2` bins | Strength of style conditioning. |
| `audio_guidance_scale` | `0.6` | Float; clamped to `[0.0, 2.0]` and rounded to `0.1` bins | Strength of input-audio conditioning. |
| `role_guidance_scale` | `3.6` | Float; clamped to `[-1.0, 4.0]` and rounded to `0.2` bins | Strength of role conditioning (negative values steer away from the role). |
| `temperature` | `1.0` | Float in `[0, 2]` (realtime) or `>= 0` (offline) | Sampling temperature; `0` selects greedy argmax. |
| `top_k` | `30` | `-1` or integer in `[1, 1024]` | Top-k codebook filtering (`-1` uses all 1024 entries). |
| `seed` | `42` | Integer in `[0, 2**63)` | Per-stream deterministic sampling seed. |
| `distance_alpha` | `0.9` | Float in `(0, 1]` | Decay factor for temporal self-attention over past generated frames (`1.0` keeps full history; lower values rely more on the input track). |
| `forced_silence` | `false` | Boolean | Forces silent output tokens while advancing stream state; can be toggled mid-stream. |
| `forced_silence_s` | `0.0` | Float `>= 0` | Forces silent output tokens for the initial duration in seconds (rounded to 25 Hz frames). |
| `output_alignment` (offline only) | `"content"` | `"content"` or `"stream"` | `"content"` delays output by 6 frames (240 ms) to align musical content with the input; `"stream"` returns unshifted stream output. |

## Verify

With the realtime session server running, run the example client on a 48 kHz WAV:

```bash
python examples/run_magenta_rt3.py song.wav bass.wav --prompt "flute" --role bass
```

It prints the output length; `bass.wav` is 48 kHz stereo and as long as the input rounded up to whole 40 ms frames. Listen to it delayed by 240 ms against `song.wav` to hear the accompaniment aligned with the input. For the offline route, `accompaniment.wav` from the `curl` request above has the same format and length.

## License and citation

The SGLang-Omni integration and upstream Magenta RealTime code are licensed under Apache-2.0. The Magenta RealTime 3 model weights are licensed by Google DeepMind under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/legalcode) and are subject to the [Google Magenta RealTime 3 model card](https://huggingface.co/google/magenta-realtime-3) and its [Terms of Use](https://huggingface.co/google/magenta-realtime-3#terms-of-use). Users must not generate content that infringes the rights of others.

If you use Magenta RealTime 3, cite the [Live Music Models](https://arxiv.org/abs/2508.04651) technical report:

```bibtex
@inproceedings{gdmlyria2025live,
    title={Live Music Models},
    author={Caillon, Antoine and McWilliams, Brian and Tarakajian, Cassie and Simon, Ian and Manco, Ilaria and Engel, Jesse and Constant, Noah and Li, Pen and Denk, Timo I. and Lalama, Alberto and Agostinelli, Andrea and Huang, Anna and Manilow, Ethan and Brower, George and Erdogan, Hakan and Lei, Heidi and Rolnick, Itai and Grishchenko, Ivan and Orsini, Manu and Kastelic, Matej and Zuluaga, Mauricio and Verzetti, Mauro and Dooley, Michael and Skopek, Ondrej and Ferrer, Rafael and Borsos, Zal{\'a}n and van den Oord, {\"A}aron and Eck, Douglas and Collins, Eli and Baldridge, Jason and Hume, Tom and Donahue, Chris and Han, Kehang and Roberts, Adam},
    booktitle={NeurIPS Creative AI},
    year={2025}
}
```

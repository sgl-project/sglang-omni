# Fish Audio Realtime1-Mini

Realtime1-Mini answers spoken questions over the `/v1/realtime` WebSocket. By default, its audio turn detector (ATD) decides when the caller has finished speaking. The Thinker takes the audio directly and [S2-Pro](fishaudio_s2_pro.md) streams the spoken reply.

## Install and download checkpoints

On Linux, [install SGLang-Omni from source](../get_started/installation.md#from-source) using a checkout that contains `examples/fish_realtime/session.yaml`. Activate the same environment in each terminal and run the commands from the repository root. You need access to all three Hugging Face repositories.

```bash
uv pip install "descript-audiotools==0.7.2" "descript-audio-codec==1.0.0" aiohttp
hf download fishaudio/realtime1-mini-atd --revision fee6a6865cf7e67ce69be070df2f5f5c3444e647 --local-dir checkpoints/realtime1-mini-atd
hf download fishaudio/realtime1-mini-thinker --revision a7149256b4280cd635a27247e3a4d7706090442a --local-dir checkpoints/realtime1-mini-thinker
hf download fishaudio/s2-pro --revision 1de9996b6be38b745688de084d87a5633f714e4e --local-dir checkpoints/s2-pro
```

Review the checkpoint code before enabling `trust_checkpoint_code`. Both ATD and the Thinker execute Python from the local ATD directory.

## Start the three services

The following setup uses two H200 GPUs. Run each service in its own terminal. Keep the original Thinker weights for the audio encoder and allow another 70 GB for the text export.

### Thinker on GPU 0

Export the text weights once, then start the native SGLang engine. The voice profile skips extended reasoning so the caller can hear a reply before the next turn. To enable reasoning, add `--thinker.factory.enable_thinking true`.

```bash
python -m sglang_omni.models.fish_realtime.export_text \
  --model-path checkpoints/realtime1-mini-thinker \
  --output checkpoints/realtime1-mini-thinker-srt

CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 sgl-omni serve \
  --config examples/fish_realtime/thinker.yaml \
  --thinker.factory.trust_checkpoint_code true \
  --model-name fishaudio/realtime1-mini-thinker --host 127.0.0.1 --port 8003
```

### S2-Pro on GPU 1

The session sends each sentence to S2-Pro separately. To keep the same voice across sentences and turns, every request includes the path to the bundled synthetic Vivian recording and its transcript. Start S2-Pro from the repository root so it can read `examples/streaming_cascade/voices/vivian.wav`.

To change the voice, set `reference_audio_path` and `reference_text` under `session_nodes.tts` in `examples/fish_realtime/session.yaml`. Use a recording you have permission to use and its exact transcript. Without a reference, `voice: default` can sound like a different speaker from one sentence to the next.

```bash
CUDA_VISIBLE_DEVICES=1 sgl-omni serve --config examples/configs/s2pro_tts.yaml \
  --model-path checkpoints/s2-pro --model-name fishaudio/s2-pro --host 127.0.0.1 --port 8005
```

### Session with ATD on GPU 0

Wait for both model lists to return HTTP 200. S2-Pro can take several minutes to compile on its first start.

```bash
curl -fsS http://127.0.0.1:8003/v1/models
curl -fsS http://127.0.0.1:8005/v1/models

CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 sgl-omni serve \
  --config examples/fish_realtime/session.yaml \
  --model-path "$PWD/checkpoints/realtime1-mini-thinker" \
  --fish_atd.factory.checkpoint_dir "$PWD/checkpoints/realtime1-mini-atd" \
  --fish_atd.factory.trust_checkpoint_code true --enable-realtime --host 127.0.0.1 --port 8000
```

## Talk to the server

```bash
curl -fsS http://127.0.0.1:8000/v1/realtime/capabilities
```

Expect `"interaction":"turn_based"` and `"turn_control":["semantic_vad","server_vad",null]`. Send 16 kHz mono PCM16 and play the 24 kHz reply.

Set `session.audio.input.turn_detection` to `{"type":"semantic_vad"}` for ATD (default) or `{"type":"server_vad"}` for Silero. Neither accepts overrides. Manual turns are available through the API only. Set the field to `null` and send `input_audio_buffer.commit` after each utterance.

To talk to the server in a browser, start the realtime playground at `http://localhost:8080`.

```bash
python playground/realtime/app.py --api-base http://127.0.0.1:8000 --port 8080
```

## Latency and limitations

An earlier run on two H200s used ATD, native reasoning and `max_tokens=512`. The local client received the first audio a median of 1.72 s after sending the last voiced input packet (range 1.54–1.98 s, 16 answered turns). Five additional turns timed out.

- ATD missed the same synthetic restaurant reservation question after earlier turns in five sessions. The checkpoint reproduced the miss offline. If ATD misses speech, select **Silence ends the turn (server VAD)** under **Turn detection** before starting a call.
- Silero ends a turn after 800 ms of silence. A long pause can split a question. A brief acknowledgment or speaker echo can interrupt a reply. Use headphones to reduce echo.
- The dialog requests up to 2,048 tokens. With reasoning enabled, the Thinker can use the entire budget before producing any speech.
- The example admits one session, commits at 60 seconds of speech and retains four exchanges. Each Thinker request includes the retained audio. Long histories can exceed the engine context.
- Interruptions cancel replies. The session cannot track exactly which words the listener heard. See the [full-duplex guide](../developer_reference/full_duplex_guide.md#turn-based-fish-realtime1-mini) for turn handling and the reference Thinker.

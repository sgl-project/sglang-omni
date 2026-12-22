# Fish Audio Realtime1-Mini

Realtime1-Mini answers spoken questions over the `/v1/realtime` WebSocket. By default, its audio turn detector (ATD) decides when the caller has finished speaking. The Thinker takes the audio directly and [S2-Pro](fishaudio_s2_pro.md) streams the spoken reply.

## Install and download checkpoints

On Linux, [install SGLang-Omni from source](../get_started/installation.md#from-source) using a checkout that contains `examples/fish_realtime/session.yaml`. Activate the same environment in each terminal and run the commands from the repository root. You need access to all three Hugging Face repositories.

```bash
uv pip install "descript-audiotools==0.7.2" "descript-audio-codec==1.0.0" aiohttp
hf download fishaudio/realtime1-mini-atd --revision 86d58f08907d3c9f304eff936109f586516fb2d2 --local-dir checkpoints/realtime1-mini-atd
hf download fishaudio/realtime1-mini-thinker --revision ef956067ef3ec89fc59d9391719b5472854d8a59 --local-dir checkpoints/realtime1-mini-thinker
hf download fishaudio/s2-pro --revision 1de9996b6be38b745688de084d87a5633f714e4e --local-dir checkpoints/s2-pro
```

Review the checkpoint code before enabling `trust_checkpoint_code`. Both ATD and the Thinker execute Python from the local ATD directory.

## Start the three services

The Thinker loads its BF16 text backbone from the original checkpoint in memory. There is no export step and nothing is written to disk; keep the original Thinker checkpoint because the audio encoder and ATD read from it directly. The voice profile skips extended reasoning so the caller can hear a reply before the next turn. To enable reasoning, add `--thinker.factory.enable_thinking true`.

In BF16 the services need roughly: Thinker ~70 GB, S2-Pro ~27 GB (its smallest KV pool) and the ATD session ~10 GB, about 107 GB together. Two layouts fit this budget. `mem_fraction_static` is a fraction of each card's total memory; if the engine reports that the weights leave no room for the KV cache, raise it, and if a co-located service cannot start, lower it.

For Intel GPUs, follow the [Realtime1-Mini XPU recipe](../other_platforms/installation_xpu.md#fish-audio-realtime1-mini-turn-based-voice-agent-six-xpus): 24 GB cards need six of them.

The session sends each sentence to S2-Pro separately. To keep the same voice across sentences and turns, every request includes the bundled synthetic Vivian recording and its transcript. Start S2-Pro from the repository root so it can read `examples/streaming_cascade/voices/vivian.wav`. To change the voice, set `reference_audio_path` and `reference_text` under `session_nodes.tts` in `examples/fish_realtime/session.yaml`; use a recording you have permission to use and its exact transcript. Without a reference, `voice: default` can drift between speakers.

Run each service in its own terminal. Wait for both model lists to return HTTP 200 before starting the session; S2-Pro can take a minute to load on its first start.

```bash
curl -fsS http://127.0.0.1:8003/v1/models
curl -fsS http://127.0.0.1:8005/v1/models
```

### Option A — single H200 (141 GB)

All three services share GPU 0. The ~107 GB total leaves about 30 GB of headroom.

```bash
# Thinker
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 sgl-omni serve \
  --config examples/fish_realtime/thinker.yaml \
  --thinker.factory.trust_checkpoint_code true \
  --thinker.engine.mem_fraction_static 0.55 \
  --model-name fishaudio/realtime1-mini-thinker --host 127.0.0.1 --port 8003

# S2-Pro
CUDA_VISIBLE_DEVICES=0 sgl-omni serve --config examples/configs/s2pro_tts.yaml \
  --model-path checkpoints/s2-pro --model-name fishaudio/s2-pro \
  --tts_engine.engine.mem_fraction_static 0.20 --host 127.0.0.1 --port 8005

# Session with ATD
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 sgl-omni serve \
  --config examples/fish_realtime/session.yaml \
  --model-path "$PWD/checkpoints/realtime1-mini-thinker" \
  --fish_atd.factory.checkpoint_dir "$PWD/checkpoints/realtime1-mini-atd" \
  --fish_atd.factory.trust_checkpoint_code true --enable-realtime --host 127.0.0.1 --port 8000
```

### Option B — two H100 (80 GB each), BF16

The Thinker (~70 GB) takes GPU 0. S2-Pro and the ATD session share GPU 1 (~37 GB together).

```bash
# Thinker on GPU 0
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 sgl-omni serve \
  --config examples/fish_realtime/thinker.yaml \
  --thinker.factory.trust_checkpoint_code true \
  --thinker.engine.mem_fraction_static 0.90 \
  --model-name fishaudio/realtime1-mini-thinker --host 127.0.0.1 --port 8003

# S2-Pro on GPU 1
CUDA_VISIBLE_DEVICES=1 sgl-omni serve --config examples/configs/s2pro_tts.yaml \
  --model-path checkpoints/s2-pro --model-name fishaudio/s2-pro \
  --tts_engine.engine.mem_fraction_static 0.35 --host 127.0.0.1 --port 8005

# Session with ATD on GPU 1
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 sgl-omni serve \
  --config examples/fish_realtime/session.yaml \
  --model-path "$PWD/checkpoints/realtime1-mini-thinker" \
  --fish_atd.factory.checkpoint_dir "$PWD/checkpoints/realtime1-mini-atd" \
  --fish_atd.factory.trust_checkpoint_code true --enable-realtime --host 127.0.0.1 --port 8000
```

### Option C — two Ascend NPUs (64 GiB each)

Follow the [NPU installation guide](../other_platforms/installation_npu.md) and install
this checkout with `pyproject_npu.toml` so SGLang workers can discover the Fish
backbone. Install the audio dependencies above and `hydra-core`. Expose only the
two selected devices as logical IDs 0 and 1 in all three terminals.

Start the Thinker **first** with both NPUs free. SGLang checks the free memory
balance across tensor-parallel ranks at startup. Loading S2-Pro first can trip
that check. The Thinker splits its BF16 backbone across both devices and keeps
the audio encoder on device 0. On CANN 9.1.0, leave `PER_STREAM_QUEUE` unset for
Thinker graph capture and use BF16 recurrent state to match the state update
kernel. This changes the state precision from the FP32 default.

```bash
# Terminal 1. Wait for /v1/models on port 8003 to return HTTP 200.
env -u PER_STREAM_QUEUE OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 sgl-omni serve \
  --config examples/fish_realtime/thinker.yaml \
  --thinker.factory.trust_checkpoint_code true \
  --thinker.gpu 0 --thinker.runtime_gpu_ids '[0,1]' \
  --thinker.engine.dtype bfloat16 --thinker.engine.mamba_ssm_dtype bfloat16 \
  --thinker.engine.mem_fraction_static 0.92 \
  --thinker.engine.log_level info --thinker.engine.decode_log_interval 5 \
  --model-name fishaudio/realtime1-mini-thinker --host 127.0.0.1 --port 8003

# Terminal 2. Wait for /v1/models on port 8005 to return HTTP 200.
PER_STREAM_QUEUE=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 sgl-omni serve \
  --config examples/configs/s2pro_tts.yaml \
  --model-path "$PWD/checkpoints/s2-pro" --model-name fishaudio/s2-pro \
  --preprocessing.gpu 1 --tts_engine.gpu 1 --vocoder.gpu 1 \
  --tts_engine.engine.mem_fraction_static 0.60 --tts_engine.engine.max_total_tokens 8192 \
  --host 127.0.0.1 --port 8005

# Terminal 3. Session with ATD on device 0.
PER_STREAM_QUEUE=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 sgl-omni serve \
  --config examples/fish_realtime/session.yaml \
  --model-path "$PWD/checkpoints/realtime1-mini-thinker" \
  --fish_atd.factory.checkpoint_dir "$PWD/checkpoints/realtime1-mini-atd" \
  --fish_atd.factory.trust_checkpoint_code true --fish_atd.gpu 0 \
  --enable-realtime --host 127.0.0.1 --port 8000
```

## Talk to the server

```bash
curl -fsS http://127.0.0.1:8000/v1/realtime/capabilities
```

Expect `"interaction":"turn_based"` and `"turn_control":["semantic_vad","server_vad",null]`. Send 16 kHz mono PCM16 and play the 24 kHz reply.

Set `session.audio.input.turn_detection` to `{"type":"semantic_vad"}` for ATD (default) or `{"type":"server_vad"}` for Silero. `server_vad` also takes `threshold`, `silence_duration_ms` (800 ms by default) and `min_speech_duration_ms`, and ignores `prefix_padding_ms` because Fish always keeps the 960 ms before speech; `semantic_vad` has no tuning fields: it ignores the `server_vad` fields and rejects others such as `eagerness`. Manual turns are available through the API only. Set the field to `null` and send `input_audio_buffer.commit` after each utterance.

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
- Interruptions cancel replies. The session cannot track exactly which words the listener heard. See the [full-duplex guide](../developer_reference/full_duplex_guide.md#turn-based-fish-realtime1-mini) for turn handling.

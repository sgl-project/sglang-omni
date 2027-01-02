# Fish Audio Realtime1-Mini-ATD (Standalone)

[Fish Audio Realtime1-Mini-ATD](https://huggingface.co/fishaudio/realtime1-mini-atd) is a 4.86 B parameter automatic turn detection (ATD) model. It reads the user's raw 16 kHz microphone stream and emits one turn decision every 320 ms, so a voice agent can detect barge-ins, ignore backchannels, cancel a resumed turn or commit an ended turn. SGLang-Omni serves it as an independent model over `/v1/realtime`, without the Thinker, dialog or TTS services of [Realtime1-Mini](fishaudio_realtime1_mini.md).

## Install and download the checkpoint

On Linux, [install SGLang-Omni from source](../get_started/installation.md) using a checkout that contains `examples/configs/fish_atd.yaml`. The checkpoint ships the model definition and streaming engine as Python files, so install its runtime dependencies into the same environment:

```bash
pip install "torch>=2.6.0" "torchaudio>=2.6.0" "transformers>=5.14.0,<5.20.0" \
  "safetensors>=0.8.0" "numpy>=1.26.0" "soundfile>=0.12.1" "scipy>=1.11.1"
hf download fishaudio/realtime1-mini-atd --local-dir checkpoints/realtime1-mini-atd
```

The checkpoint needs a BF16-capable CUDA GPU with about 9.3 GiB of free memory. PyTorch SDPA is the default attention backend; `flash-attn`, `flash-linear-attention` and `causal-conv1d` are optional.

Review the checkpoint code before enabling `trust_checkpoint_code`: the stage loads `streaming_engine.py` and `modeling_fish_atd.py` from the local checkpoint directory.

## Start the server

`--enable-realtime` is required because this model serves only `/v1/realtime`. The architecture is resolved from `config.json::architectures[0]` (`FishAtdForConditionalGeneration`), so `--model-path` alone selects the standalone pipeline:

```bash
HF_HUB_OFFLINE=1 sgl-omni serve \
  --model-path "$PWD/checkpoints/realtime1-mini-atd" \
  --fish_atd.factory.trust_checkpoint_code true \
  --enable-realtime --host 127.0.0.1 --port 8000
```

To start from the shipped config instead, pass `--config examples/configs/fish_atd.yaml` and add `--model-path` when the checkpoint is local. The config sets `unit_ms: 40`, `attn_implementation: sdpa` and `preroll_chunks: 4` (1.28 s of leading silence); `--fish_atd.factory.preroll_chunks` and `--fish_atd.factory.attn_implementation` override them. When the checkpoint lives somewhere other than `model_path`, use `--fish_atd.factory.checkpoint_dir`.

## Read turn decisions

```bash
curl -fsS http://127.0.0.1:8000/v1/realtime/capabilities
```

Expect `"interaction":"turn_based"`, `"turn_control":["semantic_vad","server_vad",null]`, `"native_unit_ms":40` and one `plugin_output_ports` entry whose `format` is `fish_atd_decision`. Open a `/v1/realtime` WebSocket, send 16 kHz mono PCM16 microphone audio and read the decision stream. Each 320 ms chunk becomes one `sglang.output_chunk` server event:

```json
{
  "type": "sglang.output_chunk",
  "response_id": null,
  "modality": "control",
  "format": "fish_atd_decision",
  "t_start_ms": 320.0,
  "duration_ms": 0,
  "payload": {"token": "<|user_turn_end|>", "t_ms": 320.0, "playing": false}
}
```

`token` is one of the eight labels in `config.json::turn_detection.turn_token_names`, also listed in the capability port's `tokens` parameter. `t_ms` is the end of the chunk on the Session clock and `playing` reports the assistant-state flag the engine used. The model publishes no reply audio: the input PCM pass-through and graph-internal controls of the full voice agent are not part of this pipeline.

Set `session.audio.input.turn_detection` to `{"type":"semantic_vad"}` for ATD (default) or `{"type":"server_vad"}` for Silero VAD. `server_vad` also takes `threshold`, `silence_duration_ms`, `prefix_padding_ms` and `min_speech_duration_ms`; `semantic_vad` has no tuning fields and rejects them. Set the field to `null` and send `input_audio_buffer.commit` for manual turns.

## Limitations

- One preloaded engine admits one session (`max_sessions: 1`); a second connection is refused.
- The caller cannot send the `fish.playback` control that the full Realtime1-Mini dialog provides, so the engine sees `<|asst_idle|>` for every chunk. Events such as `<|user_backchannel|>` therefore describe the idle case.
- The default decode chain of the checkpoint applies, including its soft (906 chunks) and hard (2000 chunks) context resets. `preroll_chunks` changes the leading silence, not the 320 ms chunk cadence.

For the full voice agent that feeds these decisions to a Thinker and S2-Pro, see the [Realtime1-Mini cookbook](fishaudio_realtime1_mini.md) and the [full-duplex guide](../developer_reference/full_duplex_guide.md#turn-based-fish-realtime1-mini). To replay the reference labels from the checkpoint with a GPU, set `FISH_ATD_TRUST_CHECKPOINT_CODE=1` and `FISH_ATD_CHECKPOINT_DIR` and run `tests/test_model/test_fish_realtime_atd_golden.py`.

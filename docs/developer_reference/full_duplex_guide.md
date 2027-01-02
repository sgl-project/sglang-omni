# Full-Duplex Guide

SGLang-Omni serves live voice conversations on `/v1/realtime` with three interaction strategies. This page takes each one end to end: how to install it, how to launch it, how to talk to it, and how to benchmark it on dyadic (Full-Duplex-Bench) and multi-party (Duplex-MPE) conversations. The reference sections at the end hold the metric definitions, the cascade configuration and the Session graph that all three run on.

## Choose a Strategy

| Strategy | How the conversation works | Reference system | GPUs | Launch | Benchmark `ENGINE` | CI label |
| --- | --- | --- | --- | --- | --- | --- |
| Native full duplex | One model listens and speaks at the same time and decides itself when to talk | MiniCPM-o 4.5; also PersonaPlex, Moshi, Nemotron VoiceChat, Haru, and AmphionLive-1.0 | 1 (4 for Haru-122B) | [MiniCPM-o](#native-full-duplex-minicpm-o), [PersonaPlex / Moshi](#native-full-duplex-personaplex), [Haru](#native-full-duplex-haru), [AmphionLive-1.0](#native-full-duplex-amphionlive) | `minicpmo` (default) | `run-native-duplex` |
| Turn-based | ATD detects turns, the Thinker answers from audio, and S2-Pro speaks | Fish Realtime1-Mini | 2 H200 | [Fish Realtime1-Mini](#turn-based-fish-realtime1-mini) | — | — |
| Turn-based | One omni model answers each user turn; the server's VAD ends the turn, and speaking over a reply interrupts it | Qwen3-Omni-30B-A3B-Instruct | 2 H100 or 1 H200 | [Qwen3-Omni](#turn-based-qwen3-omni) | `qwen3-omni` | `run-turn-based-duplex` |
| Cascaded | Separate ASR, LLM and TTS services, composed by the server with VAD, conversation history, turn taking and interruption | Qwen3-ASR-1.7B, Inkling-2-Mini and Qwen3-TTS-12Hz-1.7B-Base | 1 or 2, by profile | [Streaming cascade](#streaming-cascade) | `cascade` | `run-cascaded-duplex` |

All three run as a [Session](#session-graph) on the server and speak the same realtime protocol, so one browser demo, one client and one benchmark cover them all. `GET /v1/realtime/capabilities` says which strategy a server runs: a native server answers `"native_full_duplex":true`, a turn-based server or cascade `"interaction":"turn_based"`.

## Install

Install SGLang-Omni [from source](../get_started/installation.md#from-source), or use the Docker image with a clone of the repository: the browser demos (`playground/`), the cascade profiles and session configs (`examples/`) and the benchmark (`benchmarks/`) are in the repository, not in the wheel. Run every command on this page from the repository root.

Then add what the strategy needs:

| Strategy | Extra packages | Checkpoints |
| --- | --- | --- |
| Native: MiniCPM-o | `uv pip install onnx einops` (the `minicpm-o` extra) | `hf download openbmb/MiniCPM-o-4_5` |
| Native: PersonaPlex / Moshi | `pyloudnorm`, only for PersonaPlex recorded voice prompts | `hf download nvidia/personaplex-7b-v1` (gated) or `hf download kyutai/moshiko-pytorch-bf16` / `kyutai/moshika-pytorch-bf16` (open) |
| Native: Nemotron VoiceChat | None | `hf download nvidia/NVIDIA-NemotronLabs-VoiceChat-11B` (the tokenizer comes from `nvidia/NVIDIA-Nemotron-Nano-9B-v2`; see [Nemotron VoiceChat](../cookbook/nemotron_voicechat.md)) |
| Native: Haru | None | `hf download higurashi-ai/Haru-4B` or `hf download higurashi-ai/Haru-122B-A10B-Preview` (see [Haru](../cookbook/haru.md)) |
| Native: AmphionLive-1.0 | None | `hf download AmphionLive/AmphionLive-1.0-9B` (or `4B`, `1.7B`) and `AmphionLive/AmphionLive-1.0-Talker`, exported with `scripts/export_amphionlive.py` (see [AmphionLive-1.0](../cookbook/amphionlive.md)) |
| Turn-based: Fish Realtime1-Mini | S2-Pro codec dependencies | [Fish Audio Realtime1-Mini](../cookbook/fishaudio_realtime1_mini.md) |
| Turn-based: Qwen3-Omni | None | `hf download Qwen/Qwen3-Omni-30B-A3B-Instruct` |
| Cascaded | `uv pip install websockets httpx`, the dependencies of [Qwen3-ASR](../cookbook/qwen3_asr.md) and [Qwen3-TTS](../cookbook/qwen3_tts.md), and a separate venv for the {ref}`forced-alignment worker <the-forced-alignment-worker>` | The profile's models; see [Streaming Cascade](#streaming-cascade) |

The benchmark installs its own models, datasets and scoring venv with `python -m benchmarks.duplex.fdb setup`; see [Setup](#setup). Its serving venv gets only the `minicpm-o` extra, so the Cascaded row above is still required before benchmarking the cascade.

## Launch

Each strategy is one `serve` command with `--enable-realtime`, which mounts `/v1/realtime`, `/v1/realtime/capabilities` and `/v1/session`. A server is ready when the capabilities endpoint answers:

```bash
curl --fail http://localhost:8000/v1/realtime/capabilities
```

A session server accepts only realtime sessions; serve the model's default pipeline for chat completions, `/generate` or offline recordings.

### Native Full Duplex: MiniCPM-o

[MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5) is served for full duplex with its `session` variant; [MiniCPM-o 4.5](../cookbook/minicpm_o_4_5.md) covers its installation and chat usage.

```bash
python -m sglang_omni.cli serve \
  --model-path openbmb/MiniCPM-o-4_5 --variant session \
  --enable-realtime --port 8000
```

`--variant session` selects the full-duplex pipeline, which `serve` refuses to start without `--enable-realtime`. Every setting below is changed with a flag of the same name, for example `--max_sessions 4`, and `config resolve` with the same arguments prints the whole configuration:

```bash
sgl-omni config resolve --model-path openbmb/MiniCPM-o-4_5 --variant session
```

| Serving | Flags |
|---|---|
| Normal | None. The defaults match the MiniCPM-o demo |
| Lower speech latency and memory (CUDA) | `--speech.dtype float16`: runs the speech flow model in FP16 on CUDA for up to 8 graphed streams, lowering speech-stage peak VRAM and chunk-graph latency |
| Repeatable output for regression and parity recordings | `--sampling.greedy true --sampling.top_k 100 --thinker.engine.disable_cuda_graph true --talker.engine.disable_cuda_graph true`: greedy sampling, `top_k` 100, and the thinker and talker without CUDA graphs |

| Setting | Default | Meaning |
|---|---|---|
| `max_sessions` | 2 | Conversations at the same time. Further connections get HTTP 503. The thinker and talker reserve GPU memory for this many full-length conversations, so raise it only as far as the GPU has room. Startup warms up perception at each batch size up to this value |
| `batch_sessions` | `true` | Perception and speech handle the ready second of every conversation in one call. `false` gives each conversation's second a call of its own, one call at a time; `max_sessions`, memory and startup stay the same, and the thinker and talker still batch conversations |
| `reference_audio` | checkpoint default | Voice used when a session sends no reference |
| `mps` | `auto` | CUDA MPS lets the four stage processes on one GPU run their kernels at the same time, so many conversations keep their units on time. With one conversation, `off` answers each unit about 10 ms sooner |
| `speech_state_bytes_per_session` | 2 GiB | Memory the speech stage may hold per conversation. A conversation that needs more is closed and the others keep running |
| `speech.dtype` | `float32` | Precision of the voice decoder's flow model: `float32`, `float16` or `bfloat16`. On one H200 (`--mps auto`), `--speech.dtype float16` cuts 16–24-session `unit_lag p90` by 15.6–18.7%, `first_audio p50` by 11.9–18.2%, and speech-stage peak VRAM by 1.7 GiB with unchanged Mandarin CER; lower precisions change the waveform slightly |
| `speech.enable_dit_torch_compile` | `false` | Compile the voice decoder's flow model with `torch.compile` while the server starts; CUDA only. About 11% faster steady chunk decode in a fixed-stream replay |
| `speech.enable_hift_torch_compile` | `false` | Compile the vocoder's HiFT body with `torch.compile`; CUDA only. The two compile switches can be enabled together; see the note below the table |
| `speech.n_timesteps` | 5 | Flow-matching steps per audio chunk; fewer steps decode faster at some cost in voice quality |
| `speech.enable_fused_qkv` | `false` | Fuse the query, key and value projections for streamed Flow attention with shared weight storage. On Ascend 910C at concurrency 4, the requalified benchmark showed 21.2% fewer unit deadline misses, 6.6% higher p99 unit lag and a 10.9% larger simulated p90 startup buffer. Four-stream Ascend comparisons showed numerical differences from separate projections. The H200 comparison with chunk graphs and compilation enabled was neutral within run-to-run variation. See the [Ascend results](https://github.com/sgl-project/sglang-omni/pull/4572#issuecomment-7608677478) and [H200 results](https://github.com/sgl-project/sglang-omni/issues/4843#issuecomment-7359204101) |
| `speech.enable_chunk_cuda_graph` | `true` | Replay the voice decoder's flow from the CUDA graphs described below; `false` decodes every chunk eagerly and skips their capture at startup |
| `speech.enable_chunk_npu_graph` | `false` | Opt-in Ascend graph replay for FP32 Speech; requires the graph-compatible Host queues in the [Ascend NPU recipe](../cookbook/minicpm_o_4_5.md#ascend-npu) |
| `speech.chunk_npu_graph_max_streams` | `1` | Maximum Ascend Flow graph width when enabled, from 1 to 4. Larger widths require more device memory. Batches beyond the limit run eagerly. |
| `speech.gather_window_ms` | 22.5 | How long an idle speech stage waits for the other conversations' next second so it can decode them together; the wait ends once every open conversation has one. `0` decodes what is ready |
| `stages.thinker/talker.engine.enable_torch_compile` | `false` | Compiles every decode graph batch size; adds minutes to startup |
| `stages.thinker/talker.engine.cuda_graph_backend_prefill` | `breakable` on NVIDIA GPUs, `disabled` on other devices | Replays a prefill from the CUDA graphs that the server records at startup. The graphs cover prefills of up to 512 tokens, and a larger prefill runs eagerly. `disabled` runs every prefill eagerly |
| `sampling` | `MiniCPMODuplexSampling` in `sglang_omni/models/minicpm_o/native_config.py` | Default sampling when a session does not set its own; `--sampling.<field>` changes one, such as `--sampling.temperature 0.5` |
| `vision` | `MiniCPMODuplexVision` in the same file | Camera-frame limits per unit (1 s of audio); `--vision.<field>` changes one, such as `--vision.max_frames_per_unit 2`. `--vision.stack_frames_limit` caps the high-refresh `stack_frames` a session may ask for (default 5, the most frames per second the checkpoint was tuned on); 1 turns high refresh off |
| `window.sliding_window_mode` | `basic` | The checkpoint's `DuplexWindowConfig` mode: `basic` drops the oldest units of a long conversation; `off` keeps every unit and closes the session when its history fills |
| `window.basic_window_high_tokens` / `window.basic_window_low_tokens` | 8000 / 6000 | History length that starts a drop, and the length the drop goes down to |
| `window.cut_strategy` | `kv_only` | How a hybrid thinker rebuilds its history when the window cuts units or a reply rewinds: `kv_only` moves the full-attention KV rows in place and leaves the linear-attention state as the checkpoint does; `replay` releases the session and re-prefills the retained history |

While the server starts, the speech stage records the voice decoder as CUDA graphs for up to 8 conversations decoded together, or `max_sessions` if lower; the graphs hold GPU memory and add to startup time, and a voice whose reference audio is longer than the default voice's is decoded without them. `speech.enable_chunk_cuda_graph: false` turns them off.

The two `torch.compile` switches can be enabled together. The compiled DiT blocks feed the streaming chunk shapes to the compiled HiFT body as distinct mel signatures, which exhausts torch's default dynamo cache limit of 8 and hard-fails the first ragged chunk; the speech stage therefore raises the limit to 64 process-wide for this combination, and a fixed-stream replay of one clip's codec tokens then decodes about 18% faster than eager `float32`, with the waveform within the vocoder's run-to-run noise. The single-compile paths never reach the default limit.

Speech settings also accept dotted CLI flags, such as `--speech.dtype float16 --speech.n_timesteps 10`. Stage settings use `--speech.factory.<field>` or `--speech.process`. The automatic thinker KV budget follows `thinker.engine.dtype` and `thinker.engine.kv_cache_dtype`; block-quantized KV caches require an explicit `thinker.engine.kv_cache_bytes` budget.

A session holds at most 8192 tokens of history, which is the model's trained context length. With the default `basic` window, once the history passes `basic_window_high_tokens` the server drops the oldest one-second units until at most `basic_window_low_tokens` tokens remain, and it drops units early when the next unit would not fit; the system prompt and the reference audio always stay. With `--window.sliding_window_mode off`, the server sends `context_exhausted` and closes the session when the history fills. A cut moves the retained KV in place, so the window needs the default bf16 or an fp8 KV cache; with an FP4 KV recipe or an HND KV layout, the server refuses to start unless the window is off.

On a hybrid linear-attention backbone, `window.cut_strategy: kv_only` (the default) drops the cut units from the full-attention KV rows only, re-encodes the retained keys at their new positions, and keeps the linear-attention recurrent and convolution state; the next unit extends the session without re-prefilling, and the linear-attention state still carries the dropped tokens, matching the checkpoint's window cut. `window.cut_strategy: replay` releases the session's KV and linear-attention state and re-prefills every retained token on the next unit, which is exact for the recurrent state but repeats a retained-history prefill after each cut. Dense backbones always cut their KV in place and ignore this setting.

The voice of one spoken turn keeps up to 4096 tokens of talker history, about two minutes of speech. A longer turn restarts that history from its newest speech, up to half of it, instead of failing the session.

While the model listens, the thinker drafts its next second before the audio arrives and verifies the draft against the real second, so a reply starts sooner. The output is the same as without the draft, up to floating-point differences between a prefill and a decode forward. The draft is speculative decoding under the thinker's own `SILENCE_HYPOTHESIS` algorithm, so it is off by default like the thinker's other drafts: `--thinker.engine.disable_speculative_decoding false` turns it on, and the thinker then refuses to start with chunked prefill.

The realtime activity timeout closes an inactive session with `idle_timeout`; the pipeline's separate idle fallback reports `session_idle_timeout`. A session whose pending server events outgrow the server's output buffers is closed with `output_budget_exhausted`; this happens when the client stops reading events. A single response whose transcript outgrows `max_history_chars` is closed with `context_limit`.

The full-duplex server is ready when this returns JSON containing `"native_full_duplex":true`:

```bash
curl --fail http://localhost:8000/v1/realtime/capabilities
```

The results should be as follows:

```json
{"model":"openbmb/MiniCPM-o-4_5","interaction":"native","native_full_duplex":true,"proactive_output":false,"turn_control":[null],"client_commit":false,"input_modalities":["audio","image"],"output_modalities":["audio","text"],"input_audio_format":{"type":"audio/pcm","rate":16000},"output_audio_format":{"type":"audio/pcm","rate":24000},"native_unit_ms":1000,"first_unit_ms":1000,"microturn_ms":"variable","tail_policy":"pad","supports_server_interrupt":false,"supports_truncate":true,"supports_cancel":true,"supports_resume":false,"partial_style":"append_only","pressure_policy":"reject","strict_order":true,"sampling_parameters":["greedy","temperature","top_k","top_p","repetition_penalty","listen_prob_scale","force_listen_count","max_new_tokens_per_unit","repetition_window_size","talker_temperature","talker_repetition_penalty"],"supports_reference_audio":true,"supports_instruction_updates":false,"supports_sampling_updates":false,"skips_screen_blocks":false,"input_image_format":{"types":["image/jpeg","image/png"],"max_bytes":524288,"max_frames_per_unit":4,"max_slice_nums":9,"default_max_slice_nums":1,"max_stack_frames":5,"max_stack_slice_nums":4},"limits":{"max_input_bytes":1920000,"max_output_bytes":33554432,"max_history_chars":65536,"cleanup_timeout_s":30,"session_update_timeout_s":60,"idle_timeout_s":300}}#
```

### Native Full Duplex: PersonaPlex

[PersonaPlex](https://huggingface.co/nvidia/personaplex-7b-v1) is served for full duplex with its `session` variant; [PersonaPlex](../cookbook/personaplex.md) covers its installation and offline usage.

```bash
python -m sglang_omni.cli serve \
  --model-path nvidia/personaplex-7b-v1 --variant session \
  --enable-realtime --port 8000
```

| Setting | Default | Meaning |
|---|---|---|
| `max_sessions` | 1 | Conversations at the same time. Further connections get HTTP 503. The LM keeps `max_sessions + 1` request slots, and a lower `--lm.engine.max_running_requests` is rejected at startup |
| `voice` | `NATF2` | Packaged voice name, or the path of a voice recording, used when a session names no voice |
| `instructions` | the offline role prompt | Role prompt used when a session sends no `instructions` |
| `sampling` | the offline defaults | Default sampling when a session does not set its own: `temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty`, `audio_temperature`, `audio_top_k`, `seed` |
| `cancel_silence_frames` | 12 | After `response.cancel` the agent stays silent for at least this many 80 ms frames, and until the caller has spoken |
| `max_cancel_silence_frames` | 125 | The most frames it stays silent for when the caller does not speak |
| `warmup_units` | 4 | Silent units a throwaway conversation runs through every stage before the server reports ready, on Intel XPU only; `0` or `--skip-server-warmup` skips it |
| `--code2wav.factory.max_graph_frames` | 2 | Mimi decode replays CUDA graphs for units of up to this many frames, for up to `max_sessions` conversations decoded together; `0` turns the graphs off |
| `--mimi_encode.factory.max_concurrency` | 1 | Conversations whose audio Mimi encodes at the same time |
| `--preprocessing.factory.voice_prompt_cache_bytes` | 512 MiB | Memory for the voice prompts loaded so far |

Every 80 ms of input has to pass Mimi encode, the LM and Mimi decode within 80 ms, or the conversation falls behind; concurrent conversations share that budget, and the LM decodes synchronously. On [Intel CPU](../cookbook/personaplex.md#intel-cpu), units of a conversation overlap across these stages, so each stage has 80 ms of its own, and a unit's `sglang.unit.done` confirms that its input was read and can arrive before its audio. On Intel XPU the next unit is encoded while the LM answers the last one, so a late conversation catches up sooner. The first conversation after the server starts waits several seconds while the LM runs its first steps; on Intel XPU, the warm-up conversation takes that wait before the server reports ready. A conversation holds at most the LM context, 8192 positions or about 10.8 minutes (`--lm.engine.context_length` changes it); the unit that would pass it ends the session with `context_exhausted`.

Except on Intel CPU, the server ages every unit from the arrival of its last sample to its answer. It logs a warning when 12 units in a row, about a second, are answered later than 80 ms (160 ms on Intel XPU, where two units may be in the pipeline), a line every 10 s with the host's CPU load while the conversation stays behind ([how to read it](../cookbook/moshi.md#realtime-capacity-on-intel-xpu)), another once the conversation has caught up, and at the end of each session the number of late units, the longest late run, the longest wait before the model and in it, and how late the client's own input came. A late unit is never dropped: the model has to step on every frame, so a conversation that fell behind catches up only as fast as the server takes units in under 80 ms, and one on a server that is too slow stays behind until about 40 s of input are waiting. Further appends are then refused with `buffer_overflow` and may be retried.

The full-duplex server is ready when this returns JSON containing `"native_full_duplex":true`, `"native_unit_ms":80` and the packaged voices under `voices`:

```bash
curl --fail http://localhost:8000/v1/realtime/capabilities
```

The protocol follows the {ref}`MiniCPM-o steps <full-duplex-protocol>`, with these differences:

| Setting | Field | Notes |
|---|---|---|
| Audio | `input_audio_buffer.append` | 24 kHz mono PCM16 in, 24 kHz out; the server pads a trailing partial 80 ms unit |
| Role prompt | `instructions` | Replaces the deployment's role prompt |
| Voice | `sglang.voice` | One of the `voices` in the capabilities |
| Sampling | `sglang.sampling` | The fields listed under `sampling` above; unset fields keep the deployment defaults |

The whole session is one response: `response.created` arrives with the first output, each unit brings 80 ms of agent audio (160 ms for the first), and `response.done` follows the end of the input. The open [Kyutai Moshi](../cookbook/moshi.md) checkpoints serve on the same variant without a voice or role prompt; their first unit returns no audio. The transcript is the words the model speaks, streamed word piece by word piece. `response.cancel` ends the open response at once: `response.done` arrives with status `cancelled` and reason `client_cancelled`, no audio of that response follows it, and the client drops what it has buffered. The conversation goes on. The model keeps hearing every frame, and its own frames are forced to silence and not sent until the caller has spoken: for all input accepted before the cancel, then for `cancel_silence_frames` to `max_cancel_silence_frames` frames. Its output after them is a new response. The model decides itself what to say next, so it can still finish the sentence it was stopped in. A cancel with no response open does nothing. On Intel CPU `response.cancel` is answered with `not_supported`. `conversation.item.truncate` is answered with `not_supported`, since the model's own past frames stay in its context. The session variant only accepts `/v1/realtime` requests; use the default pipeline for `/generate` and chat completions.

### Native Full Duplex with Motion: MIBURI

[MIBURI](https://github.com/m-hamza-mughal/miburi) is served from its checkpoint and holds a full-duplex conversation with body and face motion: a Moshi-family speech LM runs the conversation as [PersonaPlex](#native-full-duplex-personaplex) does, and a gesture LM reads each 80 ms agent frame's text token and Mimi codes and publishes SMPL-X motion on the reply's clock. Serving needs only the checkpoint: the gesture LM and its motion codecs are implemented in SGLang-Omni. [MIBURI](../cookbook/miburi.md) covers its installation and the playground's SMPL-X body.

```bash
python -m sglang_omni.cli serve \
  --model-path m-hamza-mughal/miburi-release-checkpoints \
  --enable-realtime --port 8000
```

The speech backbone is `kyutai/moshiko-pytorch-bf16`, the speech LM the gesture LM was trained on; it ships no voices and takes no role prompt. `--variant personaplex` runs `nvidia/personaplex-7b-v1` instead, with its voices and role prompt. That pairing is not quality-verified: the gesture LM was trained on moshiko's tokens.

| Setting | Default | Meaning |
|---|---|---|
| `--speech-model-path` | `kyutai/moshiko-pytorch-bf16`, or `nvidia/personaplex-7b-v1` with `--variant personaplex` | Hub repo or local copy of the speech backbone |
| `max_sessions`, `voice`, `instructions`, `sampling`, `--lm.*`, `--code2wav.*`, `--mimi_encode.*`, `--preprocessing.*` | As for [PersonaPlex](#native-full-duplex-personaplex), except no voice and no role prompt on moshiko | The speech node |
| `--gesture.factory.experiment` | `demoexp_release_gtdm3_goodspk` | Gesture LM experiment under the checkpoint's `experiments/` |
| `--gesture.factory.speaker_id` | 3 | Speaker style, one of the experiment's `speaker_id_to_index.json` values |
| `--gesture.factory.cfg_coef`, `temporal_temperature`, `temporal_top_p`, `depth_temperature`, `depth_top_p` | 1.3, 0.9, 0.8, 0.9, 0.95 | Gesture sampling; temperature 0 picks the most likely code |
| `--gesture.gpu` | 0 | GPU of the gesture node |

A `smplx_motion` chunk has modality `motion`, `duration_ms` 80 and a little-endian float32 payload of 2 frames × 271 values at 25 fps: the 55-joint SMPL-X axis-angle pose in SMPL-X joint order (165), 100 expression coefficients, root translation in meters (3) and root velocity in meters per second (3). While the agent's last 240 ms of audio are quiet, upper body and face play the checkpoint's idle motion. Over `/v1/realtime` the session advertises the port under `session.sglang.granted.plugin_output_ports` of `session.updated` and each chunk arrives as an `sglang.output_chunk` event with `payload_b64`; the rest of the protocol is PersonaPlex's. Over `/v1/session` the reply arrives as `personaplex_reply` chunks from node `speech` and motion as `smplx_motion` chunks from node `gesture`; with the moshiko backbone a session opens there with `params` `{"voice": "", "instructions": ""}`.

The server is ready when `curl --fail http://localhost:8000/v1/realtime/capabilities` returns `"plugin_output_ports":[{"modality":"motion","format":"smplx_motion","params":{"fps":25}}]`. `python benchmarks/eval/miburi_gesture_session.py --audio <caller.wav> --voice "" --instructions "" --out <dir>` streams a recording over `/v1/session` and exits non-zero unless every 80 ms reply frame has one motion chunk with the same `t_start_ms`.

The MIBURI checkpoint `m-hamza-mughal/miburi-release-checkpoints` is licensed under CC BY-NC 4.0 and may be used for non-commercial purposes only; serving it through SGLang-Omni does not change its license. The gesture LM and motion codecs in `sglang_omni/models/miburi/` are an independent implementation written for SGLang-Omni with the MIBURI authors' permission. If you use MIBURI, please cite:

```bibtex
@InProceedings{mughal2026miburi,
  title = {MIBURI: Towards Expressive Interactive Gesture Synthesis},
  author = {M. Hamza Mughal and Rishabh Dabral and Vera Demberg and Christian Theobalt},
  booktitle = {Computer Vision and Pattern Recognition (CVPR)},
  year = {2026}
}
```

### Native Full Duplex: Nemotron VoiceChat

[NemotronLabs VoiceChat 11B](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B) is served for full duplex with its `session` variant; [Nemotron VoiceChat](../cookbook/nemotron_voicechat.md) covers its installation and offline usage.

```bash
python -m sglang_omni.cli serve \
  --model-path nvidia/NVIDIA-NemotronLabs-VoiceChat-11B --variant session \
  --enable-realtime --port 8000
```

Before it reports ready, the server runs one silent conversation, so the first real conversation compiles no kernels. A failed warmup stops the server, `SGLANG_OMNI_WARMUP_TIMEOUT` (seconds, default 600) bounds it, and `--skip-server-warmup` skips it.

| Setting | Default | Meaning |
|---|---|---|
| `max_sessions` | 1 | Conversations at the same time. Further connections get HTTP 503. Each conversation keeps its own perception, thinker, talker and codec state, and the thinker and talker reserve KV for `max_sessions + 1` conversations |

Every 80 ms of input has to pass perception, the thinker, the talker and the codec within 80 ms, or the conversation falls behind; concurrent conversations share that budget, and perception and the codec handle one conversation at a time. On [Intel CPU](../cookbook/nemotron_voicechat.md#intel-cpu), units of a conversation overlap across the stages, so each stage has 80 ms of its own, and a unit's `sglang.unit.done` confirms that its input was read and can arrive before its audio. A conversation holds at most 6144 positions in the thinker and in the talker, about eight minutes; the unit that would pass it ends the session with `context_exhausted`.

The full-duplex server is ready when this returns JSON containing `"native_full_duplex":true` and `"native_unit_ms":80`:

```bash
curl --fail http://localhost:8000/v1/realtime/capabilities
```

The protocol follows the {ref}`MiniCPM-o steps <full-duplex-protocol>`, with these differences:

| Setting | Field | Notes |
|---|---|---|
| Audio | `input_audio_buffer.append` | 16 kHz mono PCM16 in, 22.05 kHz out; the server pads a trailing partial 80 ms unit |
| Prompt | `instructions` | Not accepted: the model uses its checkpoint's system prompt, and a session that sends `instructions` is refused |

The whole session is one response, and every unit brings 80 ms of agent audio, silent while the model listens. The session variant only accepts `/v1/realtime` requests; use the default pipeline for offline recordings.

### Native Full Duplex: Haru

[Haru-4B](https://huggingface.co/higurashi-ai/Haru-4B) and [Haru-122B-A10B-Preview](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview) serve full-duplex conversations on `/v1/realtime`; [Haru](../cookbook/haru.md) covers installation, options, and benchmarks. On Linux with CUDA, start the realtime server (`--model-path` also accepts a local checkpoint directory):

```bash
# Haru-4B on one GPU
sgl-omni serve --model-path higurashi-ai/Haru-4B --enable-realtime --port 8000
# Haru-122B-A10B-Preview on four 80 GB GPUs (TP=4)
sgl-omni serve --config examples/haru/session_122b_h100.yaml --model-path higurashi-ai/Haru-122B-A10B-Preview --enable-realtime --port 8000
```

The server warms up `max_sessions` sessions before reporting ready. The WebSocket at `/v1/realtime` accepts 24 kHz mono PCM16 and streams 24 kHz speech with text. Haru processes each 3,200-sample frame as it arrives. `sglang.unit.done` acknowledges each 400 ms of input. A response ends with status `completed` and reason `pause` once Haru's audio has been quiet for 2 s after it spoke, and the next frame starts a new one. Haru's audio goes on across that boundary, so a client keeps playing what it has buffered. Ending input pads the last unit with silence.

Set a character prompt in `session.instructions` and upload a reference voice as a base64 PCM16 WAV in `session.sglang.reference_audio`. `session.sglang.sampling` accepts `temperature`, `top_k`, `top_p`, `guidance_scale`, `seed`, `speak_first`, `eop_bias`, and `dry`. With `speak_first` enabled, the server sends the initial audio frame after `session.updated`.

`response.cancel` ends the current response. The next input frame continues the same model session and starts a new response.

### Native Full Duplex: AmphionLive

[AmphionLive-1.0](https://github.com/AmphionTeam/AmphionLive) (`9B`, `4B`, and `1.7B`) serves native 80 ms full-duplex conversations on `/v1/realtime` with five stages in three processes: `perception`, `thinker` with `frame_out`, and `talker` with `vocoder`. The [AmphionLive-1.0 cookbook](../cookbook/amphionlive.md) covers exporting a bundle from the published Hugging Face repositories, options, and benchmarks.

```bash
python scripts/export_amphionlive.py \
  --thinker AmphionLive/AmphionLive-1.0-9B \
  --output /path/to/exported-amphionlive-9b

sgl-omni serve \
  --config examples/configs/amphionlive_9b.yaml \
  --model-path /path/to/exported-amphionlive-9b \
  --enable-realtime \
  --port 8080
```

The WebSocket at `/v1/realtime` accepts 16 kHz mono PCM16 in 80 ms (1,280-sample) units and streams 48 kHz mono PCM16 speech with text deltas and `sglang.unit.done` receipts. Ending input pads any trailing partial unit with silence. Clients can set `session.instructions` and select a packaged `session.sglang.voice` in `session.update`. If the bundle has no packaged voices, `/v1/realtime/capabilities` omits `voices`. Set `session.sglang.reference_audio` to `{"media_type":"audio/wav","data":"<base64>"}`. Use a PCM16 WAV of 1.5–12 seconds with RMS ≥ 0.005 after conversion to 16 kHz mono.

### Turn-Based: Fish Realtime1-Mini

[Fish Audio Realtime1-Mini](../cookbook/fishaudio_realtime1_mini.md) connects an audio turn detector (ATD) to the Thinker and S2-Pro. The cookbook covers checkpoint downloads, GPU placement and the browser demo.

The Session graph accepts 40 ms units of 16 kHz mono PCM16. By default, ATD evaluates 320 ms at a time, including during playback.

- A backchannel during playback leaves the reply alone. A barge-in cancels it.
- An eager end starts a private draft. Resumed speech discards it. Only a committed turn reaches the speaker.
- A confirmed end, a client commit, end of input or the utterance limit can commit an open turn.

Use trusted local checkpoints. From the repository root, serve the Thinker. Its text backbone loads in memory from the original checkpoint, next to its audio encoder.

```bash
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 sgl-omni serve --config examples/fish_realtime/thinker.yaml --thinker.factory.trust_checkpoint_code true --model-name fishaudio/realtime1-mini-thinker --host 127.0.0.1 --port 8003
```

The voice profile skips extended reasoning. Add `--thinker.factory.enable_thinking true` to enable it.

Start S2-Pro in a separate terminal. Once both services answer `GET /v1/models`, start the Session server. For remote services, change the two `base_url` fields in the profile. S2-Pro must be able to read `session_nodes.tts.reference_audio_path` on its own host to use the same voice for every sentence.

```bash
CUDA_VISIBLE_DEVICES=1 sgl-omni serve --config examples/configs/s2pro_tts.yaml --model-path checkpoints/s2-pro --model-name fishaudio/s2-pro --host 127.0.0.1 --port 8005
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 sgl-omni serve --config examples/fish_realtime/session.yaml --model-path "$PWD/checkpoints/realtime1-mini-thinker" --fish_atd.factory.checkpoint_dir "$PWD/checkpoints/realtime1-mini-atd" --fish_atd.factory.trust_checkpoint_code true --enable-realtime --host 127.0.0.1 --port 8000
curl --fail http://127.0.0.1:8000/v1/realtime/capabilities
```

Expect `interaction: turn_based`, `native_full_duplex: false`, `supports_cancel: true` and `"turn_control":["semantic_vad","server_vad",null]`. Select a mode with `session.audio.input.turn_detection` in `session.update`. With `server_vad`, Fish applies `threshold`, `silence_duration_ms` and `min_speech_duration_ms` and ignores `prefix_padding_ms`, since its `lookback_ms` (960 ms) sets the audio kept before speech; with `semantic_vad` it ignores those fields and rejects other tuning fields, such as `eagerness`.

| Value | Turn handling |
| --- | --- |
| `{"type":"semantic_vad"}` (default) | Fish ATD decides when to start, draft and commit a reply. |
| `{"type":"server_vad"}` | Silero ends a turn after `silence_duration_ms` of silence, 800 ms by default. Long pauses can split a turn. Detected speech during playback, including echo, can interrupt the reply. |
| `null` (API only) | Send `input_audio_buffer.commit` after each utterance. |

Each non-streaming `POST /v1/chat/completions` includes whole-utterance `input_audio` WAV parts. The Thinker returns speakable text in `message.content`. The example has no ASR stage, persistent Thinker KV cache or tool execution.

Playback runs from commit to delivery of the terminal event in the graph. On cancellation, clients must discard buffered audio. The session omits interrupted assistant text from history because it has no sample-accurate playback acknowledgment.

To compare detector events, timestamps and PCM with the checkpoint's reference before starting the services, run the opt-in GPU test.

```bash
HF_HUB_OFFLINE=1 FISH_ATD_TRUST_CHECKPOINT_CODE=1 FISH_ATD_CHECKPOINT_DIR="$PWD/checkpoints/realtime1-mini-atd" python -m pytest -q tests/test_model/test_fish_realtime_atd_golden.py
```

### Turn-Based: Qwen3-Omni

[Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) is served as a turn-based voice assistant by its Session graph: a VAD node ends the user's turn, a `dialog` node turns the audio of that turn into one user message, and the model answers it with the conversation so far. It does not listen while it speaks; speech that starts during a reply, or a `response.cancel`, stops the reply. [Qwen3-Omni](../cookbook/qwen3_omni.md) covers its installation and offline usage.

On two H100s:

```bash
sgl-omni serve --config examples/qwen3_omni/session_h100.yaml --enable-realtime --port 8000
```

On one H200, use `examples/qwen3_omni/session_h200.yaml`. The config file sets what depends on the device: the GPU and memory fraction of each stage, and `max_sessions`. A session keeps up to the thinker's `max_seq_len` (32768) tokens of KV, so `max_sessions` is the thinker's KV pool, which the thinker logs at startup as `KV Cache is allocated. ... #tokens`, divided by 32768: 16 on one H200. The H100 file holds only 83,502 tokens and sets 4 for short conversations such as Full-Duplex-Bench's; pass `--max_sessions 2` for full-length conversations. On another device, write a config with both for that device; colocated stages require explicit memory fractions.

The server is ready when the capabilities contain `"interaction":"turn_based"`.

| Setting | Default | Meaning |
| --- | --- | --- |
| `--vad.factory.silence_duration_ms` | 800 | Silence that ends a user turn |
| `max_utterance_seconds` | 60 | Audio of one utterance; a client past it ends its session |
| `max_queued_turns` | 8 | Finished utterances waiting behind the turn being answered; a client past it ends its session |
| `max_utterance_frames` | 4 | The newest camera frames that go to the model with a turn; each costs thinker context for the rest of the session |
| Sampling | Greedy thinker, `max_new_tokens` 2048 per turn; the talker from the checkpoint's `generation_config.json` (`talker_temperature` 0.9, `talker_top_k` 50, `talker_top_p` 1.0, `talker_repetition_penalty` 1.05, `talker_max_new_tokens` 4096) | `QwenSessionSampling` in `sglang_omni/models/qwen3_omni/session_preprocessing.py`; only a session changes it |

The thinker and talker keep each session's KV, and its request row, between units, so a prefill batch admits the next unit of every waiting session, not only as many as there are free rows. `--thinker.factory.continuation_aware_admission false` and `--talker_ar.factory.continuation_aware_admission false` leave that count to SGLang; the KV is still kept and the rows still reused.

A client sends 16 kHz PCM16 audio and, optionally, camera frames with `sglang.input_image.append` as on {ref}`MiniCPM-o <full-duplex-protocol>`, and selects `server_vad` under `session.audio.input.turn_detection`. The reply streams as `response.output_audio.delta` at 24 kHz with its text. `sglang.sampling` in a later `session.update` applies from the next unit; `instructions` is accepted only in the first `session.update`. After an interruption, send `conversation.item.truncate` with the milliseconds of reply audio the listener heard, so the history keeps only that much of the reply; without it the whole reply generated so far stays in the history. No user transcript is published.

To end turns on meaning rather than silence, use the fused {ref}`turn detection node <turn-detection-node>`: declare `turn_detection: {stages: [turn_detection], inputs: ["input:pcm16", "input:session"]}`, remove the separate `vad` node, let `dialog` read `turn_detection:session` in place of `vad:session`, and publish `turn_detection: [session]` in place of `vad: [session]`. Move VAD options from `stages.vad.factory` to `stages.turn_detection.factory`. The stage loads Smart Turn v3.2 from `pipecat-ai/smart-turn-v3` unless `factory.model_path` names a local copy, and clients then select `semantic_vad`.

(realtime-on-the-speech-pipeline)=

**Realtime on the speech pipeline**

The standard Qwen3-Omni speech pipeline also takes `--enable-realtime` and serves an older turn-based protocol, without the Session graph:

```bash
sgl-omni serve --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct --enable-realtime --port 8008
```

Its `session.update` takes `modalities: ["text", "audio"]`, `input_audio_format` and `output_audio_format` `pcm16`, and `turn_detection` at the top of the session: `server_vad` (the default) ends a turn after `silence_duration_ms` of silence, and `semantic_vad` with `eagerness` `low`, `medium` (default) or `high` adds Smart Turn v3.2. For `semantic_vad`, set `SGLANG_OMNI_SMART_TURN_MODEL_PATH` to a local `smart-turn-v3.2-gpu.onnx` (the server never downloads it and checks its SHA-256); without it, semantic requests fall back to `server_vad`. Text arrives in `response.text.delta` and 24 kHz PCM16 audio in `response.audio.delta`, followed by `response.audio.done` and `response.done`. Audio output is opt-in, and a `--text-only` server rejects it.

With audio output, speech that the detector hears during a reply cancels it with reason `turn_detected`; `turn_detection.interrupt_response: false` turns that off, and `response.cancel` cancels with `client_cancelled`. The client must stop its playback on `input_audio_buffer.speech_started` and drop every later `response.audio.delta` of that response; if playback had begun, it sends `conversation.item.truncate` with the assistant `item_id` from `response.audio.delta`, `content_index: 0` and the played `audio_end_ms`, and the server removes the whole assistant item from the history. Both fields are required, and `content_index` must be 0 although the audio delta carries 1. The browser example is `playground/qwen-omni/realtime`; [its README](https://github.com/sgl-project/sglang-omni/blob/main/playground/qwen-omni/realtime/README.md) gives the rest of the client contract, such as checking `turn_detection` in the capabilities before asking for `semantic_vad` and dropping a response that an interruption already ended. The benchmark records this protocol with the profile `qwen3-omni-half-duplex` (see {ref}`Turn-based recordings <turn-based-recordings>`).

### Streaming Cascade

The cascade composes independent speech recognition, language model and speech synthesis services into a turn-based conversation; the server adds voice activity detection, the conversation history, turn taking and interruption. A profile, a `launch.yaml` under `examples/streaming_cascade/profiles/`, names the services and the nodes that call them, and one command starts both.

| Profile | Recognizer | Language model | Speech | GPUs | Start beforehand |
| --- | --- | --- | --- | --- | --- |
| `qwen3-asr-qwen3-tts-base-clone` | Qwen3-ASR-1.7B on 8002 | Qwen3-4B-Instruct-2507 on 8000 | Qwen3-TTS-12Hz-1.7B-Base on 8005, cloning `reference_zh.wav` in the profile directory, with Smart Turn v3.2 turn detection | 1 | Alignment worker on 8010 |
| `qwen3-asr-qwen3-tts-base-clone-xpu` | As `qwen3-asr-qwen3-tts-base-clone` | As `qwen3-asr-qwen3-tts-base-clone` | As `qwen3-asr-qwen3-tts-base-clone` | 3 Intel XPUs of 24 GB, one service per card ([XPU guide](../other_platforms/installation_xpu.md#streaming-cascade-turn-based-voice-agent-three-xpus)) | Alignment worker on 8010, on the CPU |
| `qwen3-asr-qwen3-tts-base-clone-motion` | Qwen3-ASR-1.7B on 8002 | Qwen3-4B-Instruct-2507 on 8000 | Qwen3-TTS-12Hz-1.7B-Base on 8005, cloning `reference_zh.wav` in the `qwen3-asr-qwen3-tts-base-clone` directory, with ELLSA 2 body and face motion (`motion`, stage `ellsa2_motion`) | 1 | Alignment worker on 8010 |
| `qwen3-asr-inkling-2-mini-vivian-tts-tool` (benchmark and CI) | Qwen3-ASR-1.7B on 8002 | Inkling-2-Mini with DSpark on 8003, from {ref}`a venv of its own <inkling-2-mini-the-default-chat-model>`, its reasoning kept out of the speech, speaking through `tts_start` ([speaking through a tool](#speaking-through-a-tool)) | Qwen3-TTS-12Hz-1.7B-Base on 8005, cloning `voices/vivian.wav` with its transcript | 2: the language model on GPU 0, both speech models on GPU 1 | Alignment worker on 8010 |
| `qwen3-asr-inkling-2-mini-vivian-tts-tool-one-gpu` (voice demo) | As above | As above | As above | 1: every model on GPU 0, {ref}`the speech models started before the language model <inkling-2-mini-on-one-gpu>` | Alignment worker on 8010 |
| `qwen3-asr-inkling-2-mini-vivian-tts-tool-musetalk` | As above | As above | As above, with a `speech_video` node running the [`speech_video` stage](#stage-speech_video), MuseTalk 1.5 in process, and publishing `jpeg_frame` | 2, as above, the `speech_video` stage on GPU 1 | Alignment worker on 8010 |
| `qwen3-asr-inkling-2-mini-vivian-tts-tool-musetalk-one-gpu` (avatar demo) | As above | As above | As above | 1: every model and the `speech_video` stage on GPU 0, the speech models started before the language model | Alignment worker on 8010 |
| `qwen3-asr-inkling-2-mini-vivian-tts-tool-flashhead` | As above | As above | As above, with a `speech_video` node running the [`flashhead` stage](#stage-flashhead), FlashHead Lite in process, and publishing `jpeg_frame` | 2, as above, the `flashhead` stage on GPU 1 | Alignment worker on 8010 |
| `qwen3-asr-inkling-2-mini-vivian-tts-tool-liveavatar` | As above | As above | As above, with a `liveavatar` node running the [`liveavatar` stage](#stage-liveavatar), Live Avatar in process, and publishing `jpeg_frame` | 7: the `liveavatar` stage on GPUs 0–4, the language model on GPU 5, both speech models on GPU 6 | Alignment worker on 8010 |
| `qwen3-asr-inkling-2-mini-drama3-vivian-tts-tool` | Qwen3-ASR-1.7B on 8002 | As `qwen3-asr-inkling-2-mini-vivian-tts-tool` | Fish Audio Drama 3 on 8005, cloning `voices/vivian.wav` with its transcript ({ref}`Drama 3 as the speech model <fish-audio-drama-3-as-the-speech-model>`) | 2: the language model on GPU 0, both speech models on GPU 1 | Alignment worker on 8010 |
| `qwen3-asr-inkling-2-mini-drama3-vivian-tts-tool-musetalk` | As above | As above | As above, with the `speech_video` node of `qwen3-asr-inkling-2-mini-vivian-tts-tool-musetalk` | 2, as above, the `speech_video` stage on GPU 1 | Alignment worker on 8010 |
| `qwen3-asr-inkling-2-mini-vivian-tts-tool-liveact` | As above | As above | As above, with a `speech_video` node running the [`liveact` stage](#stage-liveact), SoulX-LiveAct in process, and publishing `jpeg_frame` | 4: as above, the `liveact` stage on GPUs 2 and 3 | Alignment worker on 8010 |
| `qwen3-asr-qwen3.8-27b-vivian-tts-tool` (rollback) | Qwen3-ASR-1.7B on 8002 | Qwen3.8-27B on 8003, thinking off, speaking through `tts_start` ([speaking through a tool](#speaking-through-a-tool)) | Qwen3-TTS-12Hz-1.7B-Base on 8005, cloning `voices/vivian.wav` with its transcript | 2: the language model on GPU 0, both speech models on GPU 1; one H200 with {ref}`other memory fractions <a-live-demo-of-the-reference-profile>` | Alignment worker on 8010 |
| `qwen3-asr-qwen3.8-27b-vivian-screen` | As above | Qwen3.8-27B on 8003, thinking off, writing what the user should read between `<screen>` and `</screen>` | As above | 2, as above | Alignment worker on 8010 |
| `qwen3-asr-qwen3.8-27b-vivian-styles` | Qwen3-ASR-1.7B on 8002 | Qwen3.8-27B on 8003, thinking off, starting every reply with a style tag such as `[calm]`, held to the styles by a `regex` | Qwen3-TTS-12Hz-1.7B-Base on 8005, cloning `voices/vivian.wav`, or the Vivian recording of the reply's style, with its transcript ([speaking styles](#speaking-styles)) | 2, as above | Alignment worker on 8010 |
| `qwen3-asr-qwen3-tts-vivian` | Qwen3-ASR-1.7B on 8002 | Qwen3.8-27B on 8000, thinking off | Qwen3-TTS-12Hz-1.7B-Base on 8005, cloning `voices/vivian.wav` with its transcript | 2, as above | Alignment worker on 8010 |
| `qwen3-asr-qwen3-tts-vivian-dflash` | Qwen3-ASR-1.7B on 8002 | Qwen3.8-27B with DFlash on 8000, thinking off | As above | 2, as above | Alignment worker on 8010 |
| `qwen3-asr-streaming-qwen3-tts-vivian` | Qwen3-ASR-1.7B on 8002 with `--enable-realtime`, a partial transcript every 1000 ms of speech | Qwen3.8-27B on 8000, thinking off | As above | 2, as above | Alignment worker on 8010 |
| `nemotron-qwen3-tts` | Nemotron 3.5 streaming ASR on 8001 | Qwen3-4B-Instruct-2507 on 8000 | Qwen3-TTS-12Hz-0.6B-Base on 8004, cloning `reference.wav` | 1 | Alignment worker on 8010; a recording at `reference.wav`, with `reference_text` set to its transcript |
| `nemotron-stage-qwen3-tts` | Nemotron 3.5 ASR as the in-server `asr` stage on GPU 0 | Qwen3-4B-Instruct-2507 on 8000 | As above | 1 | As above |

### Recovering false barge-ins

The coordinator has three reply presentation commands: `yield_output` pauses delivery for one exact reply turn, `resume_output` releases that same held turn, and `interrupt` fences that turn's remaining presentation. These commands control delivery; `interrupt` alone does not cancel model work.

Tentative recovery is an explicit session-open opt-in named `tentative_barge_in`, disabled by default. A deployment advertises `supports_tentative_barge_in`; the effective admission is reported in `session.updated.session.sglang.granted.tentative_barge_in` and may be false when that session's settings make recovery ineligible. It requires one Dialog reply owner, one VAD or fused semantic boundary source, one utterance-based OpenAI transcription node, reliable boundary-to-ASR and boundary-to-Dialog routes, an ASR-to-Dialog transcript route, and at least one published paced audio source reached by Dialog's canonical interrupt edges. Diverted recovery events, unsupported published formats, avatar or plugin output, and streaming-transcription profiles are ineligible. Sessions using manual turn detection or unsupported graphs keep their existing interruption behavior. When enabled, `turn_detection` is admission-only; component updates must retain the admitted Dialog, transcript source, and single conversation-transcript producer.

For an enabled session, `speech.started` yields the active reply before ordinary graph routing. Speech stops and partial transcripts make no presentation decision. A successful final resolves all speech IDs associated with its ASR utterance atomically; the held reply resumes after every pending ID in that input group resolves, if no newer confirmed input requires interruption. A failed or missing final is an error and never means an empty transcript. A successful nonempty final fences the exact older reply's presentation immediately, even while the group is incomplete. The transcript still reaches Dialog, which decides semantic interruption and emits the canonical ordered `interrupt` that cancels LLM/TTS work. That path also reports delivered audio so Dialog can keep only the heard portion in conversation history.

When another automatic speech starts while an input group is unresolved, the coordinator groups it under the first speech ID. One ASR utterance may resolve several IDs in that group; IDs for later utterances remain pending. Dialog joins nonempty finals from separate utterances in speech order and admits one combined conversation turn after the group completes; all-empty groups create no turn. Empty fragments do not replace the group's language or camera frame. A newer nonempty fragment can replace the frame, while one without a valid image preserves the earlier frame. A later start after completion opens a new group, with no added silence timer. Speech identity, grouping, and reply-origin fields stay internal and are removed from unauthorized node deliveries and client publication.

When an eligible opt-in graph has one supported TTS admission target, tentative recovery automatically enables sentence-level TTS admission. New sentence requests wait during a hold while in-flight requests finish; resume releases the matching reply, and a confirmed interruption fences admission and follows the canonical cancellation path. Accepted EOS releases the existing hold so the reply can drain. This controls request admission only; it does not pause model work or limit GPU computation. Unsupported graphs keep their existing behavior.

On one CUDA GPU, every Qwen3-ASR recognizer above serves with its DFlash draft by default (see the [Qwen3-ASR cookbook](../cookbook/qwen3_asr.md)), which shrinks its KV pool at the 0.08 memory fraction. `qwen3-asr-qwen3-tts-vivian-dflash` is `qwen3-asr-qwen3-tts-vivian` with DFlash speculative decoding for chat as well. The DFlash profile uses the `incoai/Qwen3.8-27B-DFlash2` chat draft pinned to revision `015e795645c74b1a0eeef3b570031fb62e769bc5` and the ASR draft configured in `examples/configs/qwen3_asr_1_7b_dflash.yaml`. Both verify blocks of eight tokens. Qwen3-TTS has no speculative decoding adapter. The profile keeps the default profile's GPU placement, memory fractions, ports and voice; the draft weights and caches also occupy GPU memory. Both profiles need the forced-alignment worker described above.

Compared with the default profile, DFlash lowers the chat server's effective maximum concurrent requests. Without FlashInfer AOT kernels, the first start can spend about nine minutes JIT-compiling FlashInfer's `topk` module on H100; combined with model loading, this can exceed the 600 s service readiness timeout. Use AOT kernels or start the chat service separately and wait for readiness before launching the cascade.

For a baseline comparison, select the default profile. For a chat-only comparison, copy the DFlash launch file and remove the ASR service's `--config` argument and its value. Stop the services between configurations: an existing service on the same port is reused, so changing a launch file alone does not change its decoding settings. Use the repository's `benchmarks.eval.benchmark_duplex_serving` with `--dataset v1.5 --profile turn-based` as shown in {ref}`v1.5 scoring <v15-scoring>`, and set `--model` to the selected profile's `model_path`. Its first-audio latency starts at `response.created`, after the ASR transcript opens the reply; evaluating ASR's contribution also requires the speech-stop and transcription events in the recording's `continuous.jsonl`.

`qwen3-asr-qwen3.8-27b-vivian-screen` has Qwen3-TTS Base read the reply Qwen3.8-27B writes, cloning `voices/vivian.wav` with its transcript, and gives the cascade a screen. Its system prompt has the model never say code, commands, file paths, links, IP addresses or other text the user would type or copy, but say what such text is for and that it is on the screen, and write it, or a list, table, recipe or itinerary, after its spoken sentences between `<screen>` and `</screen>`. It also has the model write no block for a greeting, small talk, an opinion, a reason, an explanation or a short fact and never put in one what it could say, but still send commands, file paths, links and code to a block, since without that last sentence the model said about three times as many commands aloud. The `llm` node's `extra_body` passes SGLang a `regex` that holds a reply to a start that is neither `<` nor whitespace, since asked for code the model otherwise sometimes wrote the block alone and the turn was silent, and a `logit_bias` that bans the `</think>` token, which the model otherwise wrote in 10 of 648 replies over three runs before repeating its reply or writing its block. Before the rule against needless blocks, over 24 three-turn conversations, 12 English and 12 Chinese, each answered three times, Qwen3.8-27B, judging its own replies, found that the user gets 78 percent of the key points of the turns that need a block by ear and screen, against 65 percent by ear from the same cascade without the screen prompt, `regex` and `logit_bias`, and live the first audio came a median 475 ms after the user stopped, against 437 ms without them. With the rule, over the same conversations and 16 one-turn greetings and openers, each answered 20 times over two runs, the model wrote a block in 379 of the 440 replies to turns that need one, in 136 of the 720 to turns that do not and in 17 of the 320 to the openers, against 393, 246 and 62 before the rule in the same runs, and the user got about the same share of key points by ear and screen. Its `tts` and `aligner` nodes set `skip_screen_blocks`, so the speech service never gets such a block and the aligner aligns each sentence without it; the other profiles speak a screen tag like any other text. The {ref}`browser playground <browser-playground>` shows the block under the caption.

The steps below run `qwen3-asr-qwen3-tts-base-clone` on one GPU; every checkpoint is public. Download the models:

```bash
hf download Qwen/Qwen3-ASR-1.7B
hf download Qwen/Qwen3-4B-Instruct-2507
hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base
hf download Qwen/Qwen3-ForcedAligner-0.6B
hf download pipecat-ai/smart-turn-v3 smart-turn-v3.2-gpu.onnx
```

The profile's `aligner` node asks a forced-alignment worker where each word of the reply ends in its audio, so an interrupted reply is cut at the last word the listener heard. The worker needs `qwen-asr`, which pins its own `transformers`, so it runs from a venv of its own:

```bash
uv venv aligner-venv -p 3.12
uv pip install --python aligner-venv/bin/python qwen-asr fastapi uvicorn regex httpx msgpack msgspec numpy pydantic websockets
PYTHONPATH=. aligner-venv/bin/python examples/streaming_cascade/alignment_worker.py --model Qwen/Qwen3-ForcedAligner-0.6B --device cuda:0 --language English --port 8010
```

`curl http://127.0.0.1:8010/health` answers `{"status":"ready"}` once the aligner is loaded. Then start the cascade in another terminal:

```bash
sgl-omni serve --config examples/streaming_cascade/profiles/qwen3-asr-qwen3-tts-base-clone/launch.yaml --enable-realtime --port 8765
```

This base-clone profile starts its `services` in order because it uses the default `sequential` service startup policy. The server reuses a service already answering on its port and starts the cascade once every service and the worker answer; stopping the server stops only the services it started. The cascade listens on 8765 because the profile's language model takes 8000. The server is ready when the capabilities on port 8765 contain `"interaction":"turn_based"`.

To run without the worker, switch the aligner on the command line: `--session_nodes.aligner.method asr --session_nodes.aligner.alignment_url ""` for a Qwen3-ASR profile, `--session_nodes.aligner.method sentence --session_nodes.aligner.alignment_url ""` for a Nemotron profile. Any other profile field is overridden the same way. To use a language model you already run, remove the `chat` entry from the profile's `services` and set both `--session_nodes.llm.base_url` (such as `http://127.0.0.1:9000/v1`) and `--session_nodes.llm.model`; with only `base_url`, the server still starts the profile's chat service and the node still asks for the profile's model. {ref}`Services you run elsewhere <services-you-run-elsewhere>` has the details; [Streaming Cascade Reference](#streaming-cascade-reference) lists every setting, the cascade protocol and the settings that cannot be combined.

(a-live-demo-of-the-reference-profile)=

**A live demo of the reference profile**

These steps run `qwen3-asr-qwen3.8-27b-vivian-tts-tool`, the Qwen3.8-27B cascade that {ref}`Inkling-2-Mini <inkling-2-mini-the-default-chat-model>` replaced as the default, as a browser demo that people talk to. Install the cascade and build the aligner venv as above, then download the profile's models. Also download the ASR DFlash draft at the revision that `sglang_omni/speculative/draft_registry.py` pins, because a server started with `HF_HUB_OFFLINE=1` cannot fetch it:

```bash
hf download Qwen/Qwen3-ASR-1.7B
hf download wilsonzheng0327/Qwen3-ASR-1.7B-dflash --revision d62bd4051e68282e02f93de774036a35f22f1373
hf download Qwen/Qwen3.8-27B
hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base
hf download Qwen/Qwen3-ForcedAligner-0.6B
```

The profile runs on two GPUs. To run it on one H200, write a copy that puts every service on GPU 0 with these memory fractions:

| Service | Two GPUs, as shipped | One H200 |
| --- | --- | --- |
| `chat`, Qwen3.8-27B | GPU 0, `--mem-fraction-static 0.85` | GPU 0, 0.60 |
| `asr`, Qwen3-ASR-1.7B | GPU 1, 0.08 | GPU 0, 0.22 |
| `tts`, Qwen3-TTS-12Hz-1.7B-Base | GPU 1, 0.12 | GPU 0, 0.40 |

```bash
sed -e 's/"0.85"/"0.60"/' -e 's/"0.08"/"0.22"/' -e 's/"0.12"/"0.40"/' \
  -e 's/CUDA_VISIBLE_DEVICES: "1"/CUDA_VISIBLE_DEVICES: "0"/' \
  examples/streaming_cascade/profiles/qwen3-asr-qwen3.8-27b-vivian-tts-tool/launch.yaml > /tmp/tts-tool-one-gpu.yaml
```

Each fraction is a share of the GPU memory that is still free when its service starts. The shipped two-GPU profile opts into `gpu_aware`: `chat` is on GPU 0, while `asr` and `tts` are on GPU 1, so `chat` and `asr` may start concurrently and `tts` waits for `asr` to return HTTP 200 from `/v1/models`. Native stages initialize after every external service reaches that readiness boundary. The generated one-H200 copy retains the source YAML service order, `chat`, `asr`, `tts`; because all three services use GPU 0, they still start in that order. It does not use the dedicated single-GPU Inkling profile's `asr`, `tts`, `chat` order. Later services need larger memory shares than on a GPU of their own. With the shipped 0.08, the recognizer ran out of KV cache on one H200.

Start the alignment worker beside the speech models, with `--device cuda:1` on two GPUs or `--device cuda:0` on one H200, and wait until its `/health` answers `{"status":"ready"}`:

```bash
PYTHONPATH=. aligner-venv/bin/python examples/streaming_cascade/alignment_worker.py --model Qwen/Qwen3-ForcedAligner-0.6B --device cuda:1 --language English --port 8010
```

Start the cascade with the profile, or with `/tmp/tts-tool-one-gpu.yaml` on one H200. Once its capabilities report `"interaction":"turn_based"`, start the [browser demo](#browser-demo) against it:

```bash
sgl-omni serve --config examples/streaming_cascade/profiles/qwen3-asr-qwen3.8-27b-vivian-tts-tool/launch.yaml --enable-realtime --port 8765
python playground/cascade/app.py --api-base http://127.0.0.1:8765 --port 8090
```

Have one conversation yourself before others use the demo. Ask a question, then speak over a long answer. The reply stops, and the page shows the part of it that the history kept.

(inkling-2-mini-the-default-chat-model)=

**Inkling-2-Mini, the default chat model**

`qwen3-asr-inkling-2-mini-vivian-tts-tool`, the cascade that the benchmark and CI run, is `qwen3-asr-qwen3.8-27b-vivian-tts-tool` with Inkling-2-Mini as its `chat` service. Inkling-2-Mini with DSpark speculative decoding runs from SGLang commit `48177212585eeaabca4db7e434c00a9c8a7ae604`, the merge commit of [sgl-project/sglang#51926](https://github.com/sgl-project/sglang/pull/51926), with torch 2.14.1, FlashInfer 0.7.4 and sglang-kernel 0.4.11. That commit runs from a venv of its own, so the release that sglang-omni pins keeps serving every other model. Build the venv once on the GPU host; it is `INKLING_VENV`, by default `.venv-inkling` in the repository. The install builds SGLang without its Rust extensions, which need a Rust toolchain and which Inkling's chat service does not use, checks the versions, the Inkling-2-Mini model and the parser methods that `chat_service` overrides, then looks for a compatible FlashInfer sampling AOT provider and uses FlashInfer's minimal installer when one is missing. It loads the sampling module during installation, falling back to JIT compilation when a compatible AOT artifact is unavailable, so the first DSpark draft verification does not need to compile the sampling kernels. Repeated installs return early when the pinned SGLang environment already exists and a compatible sampling AOT module can be loaded without JIT compilation.

```bash
examples/streaming_cascade/inkling_chat_service.sh install
hf download thinkingmachines/Inkling-2-Mini --revision b85c3cfa615fc413cc9af3379f491b963f3b586a
```

The FDB runbook's `setup` builds the same venv into `$FDB_WORK/inkling-venv` for the `cascade` engine. The profile's `chat` service runs `inkling_chat_service.sh serve`, which serves `chat_service` from the venv with `--reasoning-parser inkling --tool-call-parser inkling2 --speculative-algorithm DSPARK`; SGLang takes the DSpark draft from the checkpoint at the same `--revision`. The shipped two-GPU profile opts into `gpu_aware`: `chat` runs on GPU 0, while `asr` and `tts` run on GPU 1. Chat and ASR may initialize concurrently, TTS waits for ASR to return HTTP 200 from `/v1/models`, and native stages initialize after every external service reaches that boundary. Start the cascade as above, with the aligner worker:

```bash
sgl-omni serve --config examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool/launch.yaml --enable-realtime --port 8765
```

(inkling-2-mini-on-one-gpu)=

`qwen3-asr-inkling-2-mini-vivian-tts-tool-one-gpu` is the same cascade on one H100 80 GB, for a demo that one or a few people use at a time. It keeps the default sequential policy and starts `asr` → `tts` → `chat` after the forced-alignment worker. Each `--mem-fraction-static` is a share of the memory still free when its service starts, so the speech models get the memory they have on the second GPU of the two-GPU profile; the chat model starts last and takes 0.70 of what is left. Start the worker with `--device cuda:0` and wait for its `/health` before starting the cascade with this profile:

| Service | Two GPUs, as shipped | One H100 |
| --- | --- | --- |
| Forced-alignment worker | GPU 1 | GPU 0 |
| `asr`, Qwen3-ASR-1.7B | GPU 1, `--mem-fraction-static 0.08`, KV cache of 9,743 tokens | GPU 0, 0.08, 9,708 tokens |
| `tts`, Qwen3-TTS-12Hz-1.7B-Base | GPU 1, 0.12, 27,542 tokens | GPU 0, 0.12, 27,508 tokens |
| `chat`, Inkling-2-Mini | GPU 0, starts concurrently with ASR, 0.85, 968,724 tokens | GPU 0, 0.70, 288,101 tokens |

Measured before these profiles set `pause_duration_ms`, on one H100 80 GB the GPU held at most 67,193 MiB, sampled once a second over the start and the runs below, against 66,844 and 26,409 MiB on the two GPUs. With warm compile caches, the cascade was ready about 186 s after the worker under the previous sequential-startup behavior on either profile. The time from the end of the user's speech to the first audio, measured with `benchmarks/realtime_turn_latency.py` over two fresh starts of each profile in ABBA order, each session asking 10 recorded questions, 5 English, 4 Chinese and 1 mixed, with the profile's own system prompt; every turn ended `completed`:

| Sessions at once | Turns | Two GPUs, median / p90 | One H100, median / p90 |
| --- | --- | --- | --- |
| 1 | 80 | 1,105 / 1,290 ms | 1,151 / 1,327 ms |
| 16 | 320 | 1,184 / 1,559 ms | 1,421 / 2,104 ms |

With one session the shared GPU adds about 46 ms to the median, and the two starts of each profile differed by up to 33 ms. With 16 the speech and chat models contend for it, and the slowest tenth of turns waited about 0.55 s longer, so the benchmark and the CI keep the two-GPU profile.

The `tts_start` call streams. With `--reasoning-parser inkling`, SGLang reads Inkling's output token by token in `InklingOutputParser`, which sends a tool call only at the call's closing `end_message` token, so the first sentence would wait for the whole reply. `chat_service` replaces that parser with one that sends the call's name as soon as the model has written it, then each piece of the arguments while the model writes them, holding back only the brace that may close the call. The first sentence is therefore spoken while the model writes the rest of the reply, as with Qwen3.8-27B. On one H100 with DSpark, over 12 questions asked twice per server start and five server starts, the first piece of the text arrived a median 153 ms before the end of the call, where SGLang's parser sends it, and at most 0.77 s before. Through `/v1/realtime` on one H100 that served all three models, over 8 recorded questions asked twice each with a fresh session per turn, the median time from the end of the user's speech to the first audio was 1.85 s against 1.93 s with SGLang's parser, with 9 of 15 paired turns faster. The gain was small because most replies are one sentence, which ends where the call does, and because most of the 210 to 260 tokens Inkling then wrote per reply were reasoning before the call, which the opening below removes.

Inkling cannot turn its reasoning off, and it wrote about 200 tokens of reasoning before every call. The `llm` node therefore prefills a thought and opens `tts_start` up to the beginning of `text`. The speech/display profiles remind the model to follow the current instructions, write the spoken text first and put requested written details in `screen`. This keeps the opening compatible with instructions supplied later in the session.

In the original test, opening the call without a thought caused 6 of 90 replies to repeat the user's words (18 questions, five times each, at 16 concurrent requests). A reminder in the system prompt left 5 of 90. The original prefilled thought, `The user asked something; I answer it rather than repeat it.`, eliminated those repetitions in that test. SGLang normally continues an assistant message only as ordinary text, so `chat_service` reads a continued message that starts with `<|message_model|>` itself:

- It puts the opening's tokens after the rendered turns.
- It replays them into the output parser, so the sampled tokens stream as that call's arguments.
- It stops the request at the call's `end_message` token. Without that stop, Inkling went on after the call to reason and answer again in 21 of 120 replies.

The node keeps `reasoning_effort` 0.1, which now only sets the reasoning instruction in the prompt, and `max_tokens` 512, as in the other profiles.

The Inkling profiles take camera frames, sent with `sglang.input_image.append`. The chat service runs with `--enable-multimodal`, and the `asr` node reads `input:image_frame`: the final transcript of an utterance carries the newest frame captured since the user began speaking in it, at its `speech.started` or else its first audio, and the dialog sends it as an image part before the utterance's text. The history keeps the frame of the newest user message only, so a camera turned off is not shown again. A component node that reads bare `input` is neither sent the frames nor counted as their reader, while a stage reads every format, so the `vad` stage reads `input:pcm16` and `input:session`: a camera frame would fail it.

On one H100 serving the chat service alone, at 1, 4, 8 and 16 requests at once, the first piece of the text arrived a median 38, 58, 90 and 183 ms after the request, against 690 ms, 1.5 s, 1.9 s and 2.2 s when Inkling reasoned before the call, with decode graphs up to 16 in both. In the FDB v1.5 overlap selection, measured before the profile set `pause_duration_ms`, 20 pairs over 16 sessions on one server, the model was speaking when the overlap began in 16 to 19 of 20 pairs over four runs, against 13 when it reasoned first and 5 with decode graphs only up to 4, and the mean response latency was 0.89 to 0.99 s. The pairs it missed are short answers that ended before the overlap began, about 6 s into the pair, so the CI's floor of 3 pairs per category has little margin in the categories that ask short factual questions.

The four `qwen3-asr-inkling-2-mini-vivian-tts-tool` profiles and the two Drama 3 profiles built on them start the transcript and the chat completion before the turn ends. Their `vad` stage sets `pause_duration_ms` to 300 and their `asr` node reads `vad:session_internal`, so after 300 ms of silence the recognizer transcribes the utterance so far, the dialog sends the messages that transcript would get, and the `llm` node opens that completion. At the stop, 500 ms later, the recognizer keeps the early transcript if no speech came in between, and the `llm` node streams the completion it opened if the final request is the same. Speech after the pause withdraws the early transcript and the `llm` node closes the completion at once, so a pause the user talks through costs one more ASR request and up to one more chat request. The TTS still starts at the stop, so no audio plays before the turn ends. On two H100s with the MuseTalk profile, measured with `benchmarks/realtime_turn_latency.py` over two fresh starts of each setting in ABBA order, each start asking 8 recorded questions (5 English, 2 Chinese, 1 mixed) three times and 4 questions with a pause in them twice, the first audio came a median 1,065 ms after the end of speech without the pause and 924 ms with it, and 138 ms sooner for the median pair of the same question; on the questions with a pause it came at 1,069 and 917 ms. The transcript was ready 3 ms after the stop instead of 39 ms, and the first reply text 15 ms after `response.created` instead of 77 ms. The endpoint did not change. The transcripts kept every word, differing only in number, punctuation and spacing formatting, as the two starts without the pause also differ. Premature replies stayed at 6 of 48 turns, all on one question whose speaker pauses longer than the stop, but they begin sooner: the one heard in all four starts played about 0.3 s more before the speaker went on. With the camera on, the early transcript carries the newest frame captured since the speech began, as of the pause, and a final transcript that keeps the early text keeps that frame, so the early completion still serves the turn. To turn it off, set `pause_duration_ms` to `null` in a copy of the profile.

The same profiles end a turn after 600 ms of silence instead of 800 when the transcript taken at the pause reads as the user's whole turn. Their `asr` node sets a [`turn_end_judge`](#openai_transcription) on the chat service with `silence_duration_ms: 600`, and their `vad` node takes its `speech.pause.complete` mark on a control edge; a pause whose transcript ends in a filler, or that the judge does not call finished, still ends at the session's `silence_duration_ms`. A session whose `silence_duration_ms` is 600 ms or less, such as the 500 ms the FDB client asks for, sends the judge no request, because a mark could not end its turns sooner. Measured as above against the same profile without the judge, with three questions that pause 672 ms after a clause added to both settings, the endpoint moved from 804 to 605 ms on 53 of 64 final turns and to about 705 ms on 3 more, the first audio came a median 736 ms after the end of speech against 924 ms, 187 ms sooner for the median pair of the same question, and its p90 went from 962 to 905 ms. The judge answered in a median 41 ms alone and 65 ms with the reply's request beside it. The earlier stop adds premature replies: 8 of 64 turns against 6 on the 12 questions, where one speaker's 640 ms pause after "we should" ended the turn in 2 of 6 plays, and 11 of 18 against 0 on the three added questions, two of which pause after a complete sentence. Of those 13 added replies, 7 played 45 to 111 ms of audio before the speaker went on, and after 3 a trailing "嗯" was transcribed as nothing and got no reply. The 6 premature replies both settings share also start sooner, so all 6 were heard against 3. A turn the speaker resumes is transcribed in two parts: the 2 after "we should" heard "meeting" as "meaning" and 5 spelled "CPU" as "C P U"; the other transcripts kept every word. The judge's request runs beside the reply's on the chat service, which compiled a kernel for that three times in those two starts, about 2 s each, and one of them made a turn's first audio 1.7 s late; a third start with the judge, which reused the compile cache, compiled none. In that third start the first audio came a median 751 ms after the end of speech, 179 ms sooner for the median pair, with 3 premature replies in 32 turns and 6 in 9 on the added questions, and 7 of its 32 final turns ended near 705 ms instead of 605 because the mark reached the VAD more than 300 ms after the pause. To turn it off, delete `turn_end_judge` and the `speech.pause.complete` input in a copy of the profile.

The profile runs DSpark with SGLang's defaults, 7 draft tokens per step; the [Inkling-2-Mini cookbook](https://docs.sglang.io/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini) lists DSpark flags only for RTX GPUs. On one H100, with the profile's tool, prompt and `reasoning_effort`, DSpark decoded at a median 4.5 ms per token against 6.5 ms without it, with a mean accept length of 2.5 to 2.6, and the first piece of the spoken text arrived a median 873 ms after the request against 1,344 ms, over 60 requests from five server starts with DSpark and 12 from one without. For an A/B run without DSpark, write a copy of the profile without it and start the cascade with `--config /tmp/tts-tool-inkling-no-dspark.yaml`:

```bash
sed -e 's/--speculative-algorithm, DSPARK, //' \
  examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool/launch.yaml > /tmp/tts-tool-inkling-no-dspark.yaml
```

To roll back to Qwen3.8-27B, start `qwen3-asr-qwen3.8-27b-vivian-tts-tool` instead, and run the FDB `cascade` engine with `--config` pointing at it. Its CI references are the Qwen3.8-27B measurements in `tests/test_model/fdb_ci_config.py`.

The command captures prefill CUDA graphs for 16 to 2,048 new tokens of up to 16 requests (`full_prefill_max_req`) and lets one prefill step hold no more than that (`--chunked-prefill-size` and `--prefill-max-requests`), so every prefill step of a cascade turn replays a graph, and a longer prompt takes several steps. The request count has to be set: SGLang's default is a 512th of the step size, 4 here, and a step with more requests runs without a graph. Without a graph, the server compiles Triton kernels the first time a request brings a new number of prompt tokens, and its log reports each compile, such as `Triton kernel '_marlin_route' took 6.26 s to compile after serving started`. On one H100, without DSpark and with no warm-up requests:

| Inkling server | Ready after | Cascade-sized requests that stalled over 3 s | Median time to the first streamed token |
| --- | --- | --- | --- |
| `--disable-prefill-cuda-graph` | 6 min 54 s | 6 of 20, for 7 to 24 s | 124 ms |
| `--cuda-graph-bs-prefill 16 32 64 128 256 512` | 7 min 32 s | 0 of 19 | 43 ms |

`--hybrid-cache-checkpoints-level 3` keeps the recurrent state of every prefill chunk in the prefix cache, which can reuse a prefix of this hybrid model only where such a state was kept. SGLang's default, level 2, keeps one state on a conversation's path. The turn after an interruption, whose system prompt gains a note about the cut speech, then often found no state and computed its whole prompt of about 600 tokens again. On one H100, with DSpark and empty caches, over three waves of 16 first turns, each followed by 16 interruptions with their own words:

| Inkling server | Compiles while serving | Median time to the first streamed text after an interruption, by wave | GPU memory |
| --- | --- | --- | --- |
| Level 2, graphs to 512 tokens | 6 | 2.46, 0.21 and 3.98 s | 66,332 MiB |
| Level 3, graphs to 512 tokens | 4 | 0.11, 0.12 and 0.10 s | 66,332 MiB |
| Level 3, graphs to 2,048 tokens and 16 requests, steps of the same size | 0 | 0.11, 0.12 and 0.11 s | 66,914 MiB |

Most of the startup is a one-time compile on the first captured size, 255 s, after which the other five sizes up to 512 took 27 s together. With DSpark, as the profile runs it, the server was ready after 6 min 50 s with empty caches, 4 min 37 s of it capturing the prefill graphs and 1 min 10 s the verification graphs, and after 49 s on a restart with the same caches, including with a venv built afresh. The server reports ready with `The server is fired up and ready to roll!` about 10 s after `/v1/models` first answers, so wait for that line before the first conversation. To keep the compiled kernels across restarts, mount a directory for Triton's cache and set `TRITON_CACHE_DIR` to it and `TRITON_CACHE_AUTOTUNING=1`.

The command also captures decode CUDA graphs for 1, 2, 4, 8, 12 and 16 requests in flight, since the FDB CI runs 16 sessions on one server. On one H100, with graphs only for 1, 2 and 4, 8 to 16 replies at once decoded without a graph at about 25 to 35 tokens per second each, and at 16 requests at once the first piece of the text arrived a median 5.5 to 6.3 s after the request, against 2.2 s with graphs up to 16, both while Inkling still reasoned before the call.

To run both cascades side by side, for example on two H200s with the one-H200 copy on the first and Inkling-2-Mini on the second, give the second cascade another `--port`. It reuses the ASR and TTS services that the other cascade started.

(fish-audio-drama-3-as-the-speech-model)=

**Fish Audio Drama 3 as the speech model**

`qwen3-asr-inkling-2-mini-drama3-vivian-tts-tool` and `qwen3-asr-inkling-2-mini-drama3-vivian-tts-tool-musetalk` are the two Inkling profiles above with [Fish Audio Drama 3](../cookbook/fishaudio_drama3.md) speaking instead of Qwen3-TTS-12Hz-1.7B-Base, cloning the same `voices/vivian.wav` with its transcript; a unit test holds every other setting equal. Install Drama 3's dependencies and download its weights as in the cookbook's [prerequisites](../cookbook/fishaudio_drama3.md#prerequisites), start the alignment worker as above, then start the cascade:

```bash
sgl-omni serve --config examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-drama3-vivian-tts-tool/launch.yaml --enable-realtime --port 8765
```

Both two-GPU Drama3 profiles opt into `gpu_aware`: `chat` on GPU 0 may initialize alongside ASR, while the Drama3 `tts` service on GPU 1 waits for ASR's `/v1/models` readiness before native stages initialize.

On the two-H100 profile, Drama 3 runs on GPU 1 beside ASR and the aligner, where its default memory shares would hold about 70 GiB, so the profile gives its engine 0.55 and its vocoder 0.10. In that share the vocoder keeps its default incremental stream decoding only while one request of `max_new_tokens` frames still fits beside the stream state: with Drama 3's default of 2048 it had room for 1,280 and fell back to overlap decoding, so the profile sets 1024, about 48 s of speech. In that share non-streaming requests replay the vocoder's CUDA graphs only up to 128 frames, not 512; the cascade streams, so it does not use them. In the historical H100 measurements, GPU 1 held 65 GiB during the Drama 3 conversations, against 24 GiB with Qwen3-TTS and 68 GiB with MuseTalk, after a start that peaked at 72 GiB.

Drama 3's speech endpoint refuses `language` and reads the language from the text, so the `tts` node's `language` is empty and no sentence carries the field. Drama 3 streams 44.1 kHz audio, which the service resamples to the 24 kHz that `openai_speech` asks for.

Measured before these profiles set `pause_duration_ms`, on two H100s one job ran this profile between two runs of the Qwen3-TTS profile, each with a fresh speech service and cascade, over 3 sessions of the same 8 recorded turns in English, Chinese or both. The analysis keeps only the turns before the first recording whose pause ends the turn early, because the client times later turns against the previous clip: 9 per run, 7 in English and 2 in both languages. With either engine the first audio came a median 1.01 to 1.08 s after the end of the user's speech, 804 ms of it the server waiting for silence to end the turn. Turn by turn, Drama 3's first audio came a median 2 ms after the mean of the two Qwen3-TTS runs, and 10 ms after the second run alone, whose ASR and chat stages ran faster than the first's. The difference between the two Qwen3-TTS runs on the same turn has a standard deviation of 61 ms, so 9 turns reveal a penalty reliably only from about 70 ms. Drama 3's first packet holds less than 300 ms of audio, so its first 300 ms of audio came a median 40 ms after Qwen3-TTS's, later in 8 of the 9 turns. Historical H100 measurements put Drama 3 speech-service readiness at 170 s, against 105 s for Qwen3-TTS; an earlier start on another node took 250 s. Each engine also spoke the run's 45 reply texts on its own, and Qwen3-ASR transcribed both alike: apart from numbers that the reply wrote in digits and Qwen3-ASR in words (once the reverse) and Chinese homophones, it misheard one English word of Qwen3-TTS and one Chinese character of Drama 3.

### Priority output control

`GET /v1/realtime/capabilities` advertises `supports_priority_output_control` and `supports_tentative_barge_in`. The same support flags appear in `session.created.session.sglang`, where `granted` remains null. Priority playback control is available only for a reply-owned audio graph without plugin output. Its `priority_output_control` setting is admission-only, defaults to off, and sends no extension events unless the first `session.update` opts in. It can be enabled without tentative recovery:

```json
{"type":"session.update","event_id":"cfg-1","session":{"output_modalities":["text","audio"],"sglang":{"priority_output_control":true}}}
```

Before using the extension, verify that `session.updated.session.sglang.priority_output_control` echoes `true` and that `session.updated.session.sglang.granted.supports_priority_output_control` is `true`. The server may then send these response-scoped events:

| Event | Client behavior |
| --- | --- |
| `sglang.output.pause` | Stop local playback consumption for this response while retaining already-queued and newly arriving PCM. |
| `sglang.output.resume` | Continue that same response from its retained playback position. |
| `sglang.output.stop` | Discard the response's remaining queued PCM and reject later stale PCM for it. |

Tentative recovery is a separate opt-in. Request `tentative_barge_in: true` only with priority control and granted audio output. The browser demo requests both settings only when audio is selected, the page feature switch is enabled, both deployment support flags are true, and turn detection is not explicitly null. A priority-only session still handles the server's playback events. A recovery request can be downgraded at session open; clients must use the effective value in `granted.tentative_barge_in`, not the deployment support flag.

The server registers `response.created` with the output buffer before it forwards a pending pause, resume, or stop for that response. A pre-announcement control is emitted immediately after `response.created` and before any response audio can escape. Clients should keep PCM under its response ID, accept matching PCM that arrives during a pause, and resume at the exact retained sample position. Pause must freeze sample consumption, including the worklet's unconsumed output buffer. This guarantees silence at the Worklet render output while paused; it does not measure or guarantee silence at the speakers, because audio already handed to the device may still be buffered. A matching stop discards that response's local tail and rejects late PCM or stale controls; it never implies `response.cancel`.

Normal `response.done` completes server generation but does not discard audio the client has already buffered. Server-generated audio can be delivered over the WebSocket and retained as client PCM before the Worklet renders it. A matching stop can discard that retained tail after the response is done. Playback controls cannot retract audio that has already been rendered or handed off to the audio device. Stop is destructive; pause is reversible. These events do not replace `response.done`, recall bytes already sent, or interrupt a WebSocket send already in progress. Speech-start, speech-stop and input-transcription events may overtake held reply output; the retained reply keeps its original order, and chunk metadata continues to describe emission order rather than a globally reordered sequence. Input EOS releases an unresolved hold so the graph can drain. A canonical `response.done` with `status: cancelled` ends that response's local hold even if no playback STOP arrived, and session close ends all local holds. `response.cancel` interrupts the reply owner's currently open response when its ordered control is processed. Once the server retires that reply, subsequent speech does not automatically issue playback controls for its remaining client-buffered tail. Clients should not send `sglang.output.*` events.

Before `response.created`, unresolved holds and stops are retained and forwarded after response registration, before its audio can escape. A hold resolved before registration is coalesced away; clients do not need to receive an obsolete RESUME. Audio already handed to the physical device may remain audible after a Worklet pause or stop.

## Connect a Client

### Browser Demo

| Server | Page |
| --- | --- |
| Session graphs for native models, Fish Realtime1-Mini and Qwen3-Omni | `python playground/realtime/app.py --api-base http://127.0.0.1:8000 --port 8080` |
| Streaming cascade | `python playground/cascade/app.py --api-base http://127.0.0.1:8765 --port 8090` |
| Qwen3-Omni speech pipeline | `playground/qwen-omni/realtime` |

Thanks to the OpenMoss team for the demo page.

Once the terminal prints `Running on`, open <http://localhost:8080> (<http://localhost:8090> for the cascade page) and click **Start talking** to talk through your microphone; the camera can be turned on during the call. If the server is remote, first run `ssh -N -L 8080:127.0.0.1:8080 USER@SERVER` on your own machine (`8090:127.0.0.1:8090` for the cascade page). Open the page through `localhost`, or the browser will not grant microphone access.

The settings panel shows only the controls the deployment declares in `/v1/realtime/capabilities`: the system prompt, the presets and a reference voice when `supports_reference_audio` is true (a preset pairs a MiniCPM-o duplex prompt with a voice, so no other backend gets them), a named voice when `voices` is listed, turn detection when `turn_control` lists `server_vad` or `semantic_vad`, camera detail when `input_image_format` allows more than one slice, and one numeric field per key in `sampling_parameters`, labelled for that backend (`max_new_tokens_per_unit` is tokens per 1 s unit on a native model and the reply token limit on a turn-based one). An empty field is not sent, so the deployment's default applies. The page sends every setting in its first `session.update`, so a change applies to the next conversation. Everything under `sglang` (sampling, voice, reference audio, image detail) is fixed once the session is open. Turn detection and `output_modalities` may change in a later `session.update`, and `instructions` only on a deployment that supports instruction updates, which is the cascade with a `system_prompt` node; MiniCPM-o, PersonaPlex and Qwen3-Omni freeze them with the first `session.update`. Settings are kept in the browser per deployment model. The download button in the top bar saves the conversation trace; attach it when reporting a problem.

The stop button in the call dock follows `supports_cancel` from `session.updated`. Where it is granted, as on MiniCPM-o, PersonaPlex, Moshi, the Qwen3-Omni session graph and the cascade, the button sends `response.cancel`, shows Stopping until the server's `response.done` for the reply arrives, and Stopped when that status is `cancelled`. A reply that ended on its own in the meantime shows no stop. This page sends no `conversation.item.truncate`, so a turn-based history keeps what the server delivered. Where it is not granted, as on Nemotron VoiceChat and on PersonaPlex and Moshi on Intel CPU, the button is labelled as a local mute: it sends nothing and the reply is not cancelled on the server. In both cases the page then plays no model audio, under any response id, until you speak again: on a turn-based deployment the server's `input_audio_buffer.speech_started` lifts the mute, on a native one the microphone's own level does, since a stopped model may continue its answer under a new response and a new response id alone is no proof of a new answer. Speaking over the model is left to the model on a native deployment.

An empty field falls back to the deployment's default, which lives here:

| Backend | Sampling | Turn detection and voice |
| --- | --- | --- |
| MiniCPM-o | `MiniCPMODuplexSampling` in `sglang_omni/models/minicpm_o/native_config.py`; `--sampling.<field>` changes one | No turn detection. The voice is the deployment's `reference_audio` |
| PersonaPlex | `PersonaPlexSessionSampling` in `sglang_omni/models/personaplex/config.py` (`--sampling.<field>`); a field left unset there keeps the offline value in `sglang_omni/models/personaplex/architecture.py` and `request_builders.py` | No turn detection. Voice `NATF2` unless the deployment sets `voice` |
| Qwen3-Omni | `QwenSessionSampling` in `sglang_omni/models/qwen3_omni/session_preprocessing.py`; the deployment has no override, only a session changes them | `silence_duration_ms` 800 from the standalone `vad` stage in `sglang_omni/models/vad/node.py`; `--vad.factory.silence_duration_ms` changes it |
| Streaming cascade | The profile's node options; `--session_nodes.llm.<option>` changes one. `max_tokens` is 512 in the bundled profiles, and a `temperature` the profile leaves unset is not sent, so the chat service applies its own | The standalone `vad` stage as above unless the profile uses fused `turn_detection`: `qwen3-asr-qwen3-tts-base-clone` runs candidate boundaries at 160 ms, including when a client selects server VAD. `eagerness` `medium` from `sglang_omni/models/turn_detection/node.py`; `--turn_detection.factory.eagerness` changes it |

(full-duplex-protocol)=

### Native Full-Duplex Protocol

Clients connect to `/v1/realtime` over WebSocket. They send 16 kHz mono PCM16 audio in `input_audio_buffer.append`; the server returns 24 kHz audio in `response.output_audio.delta` and text in `response.output_audio_transcript.delta`. The model decides once per second of audio whether to keep listening or to speak.

1. After `session.created`, send `session.update` and wait for `session.updated`.
2. Send audio with `input_audio_buffer.append` at the pace it is captured; replies arrive while you send.
3. When the audio ends, send `sglang.input_audio.end`, wait for `sglang.input_audio.drained`, then send `session.close`. With MiniCPM-o natural finish, follow [Let MiniCPM-o finish a reply](#let-minicpm-o-finish-a-reply) before closing.

When the session ends, the server closes the WebSocket with one of these codes:

| Close code | Meaning | Close reason |
|---|---|---|
| `1000` | Normal close | `client_closed`, `disconnect` |
| `1008` | A server limit was reached | `session_update_timeout`, `idle_timeout`, `session_idle_timeout`, `context_exhausted`, `context_limit`, `output_budget_exhausted` |
| `1011` | Server error | For example `internal`, `session_open_timeout` or `cleanup_timeout` |
| `1013` | The server is full; try again later | `session_capacity_exhausted` |

The server closes a session with `session_capacity_exhausted` when its next unit does not fit: the KV cache shared by all sessions, after what the sessions in flight have reserved, or the request slots have no room for it. This depends on the load, not on the session, so a new session may succeed once other sessions finish.

If a session has no input and no output for `realtime_idle_timeout_s`, the server closes it with `idle_timeout`. The pipeline configuration defaults to 300 seconds for native sessions and 6 hours for audio Session graphs, including the streaming cascade. WebSocket pings do not count as activity. Set `realtime_idle_timeout_s` in the pipeline YAML or override it with `--realtime-idle-timeout-s`. The server also waits for the first `session.update` up to `realtime_session_update_timeout_s` (default 60 seconds), which can be overridden with `--realtime-session-update-timeout-s`. The server does not offer WebSocket compression (permessage-deflate) unless the pipeline YAML sets `ws_per_message_deflate: true`.

For a Python client, see `warmup` in `playground/realtime/app.py`.

Session settings go in the `sglang` field of `session.update`, before the first audio packet, and stay fixed for the session:

| Setting | Field | Notes |
|---|---|---|
| Voice | `reference_audio` | `{"media_type": "audio/wav", "data": "<base64>"}`, a PCM16 WAV of at most 30 s and 1 MiB; `tts_reference_audio` changes only the output voice |
| Avatar | `avatar` | `{"image": {"media_type": "image/png", "data": "<base64>"}, "prompt": "<text>", "seed": 7}`: a PNG or JPEG picture of at most 8 MiB and 50 megapixels whose longer side is at most 4 times its shorter side, a prompt of at most 2000 characters, and a seed from 0 to 2^64 - 1. A deployment takes only the fields its capabilities list under `avatar_settings`, which a cascade with a talking-avatar stage declares (see {ref}`Session settings <session-settings>`). `session.updated` echoes the avatar without its picture |
| Sampling | `sampling` | For example `temperature`, `top_p` and `listen_prob_scale`; unset fields keep the server's defaults (`sampling` above) |
| Image detail | `max_slice_nums` | Higher is sharper but accepts fewer frames per second; unset, it is the deployment's `input_image_format.default_max_slice_nums` |
| High refresh | `stack_frames` | N camera frames per second, up to `input_image_format.max_stack_frames` from `/v1/realtime/capabilities`. The model sees each unit's first frame at `max_slice_nums`, then one unsliced frame that tiles the other frames in time order: four as a 2x2 grid, two or three in a row or column, with 6 px black lines between them. A unit then carries one more 64-token image, so a long session reaches the history window sooner. `max_slice_nums`, set or default, can then be at most `input_image_format.max_stack_slice_nums` (4 by default), the largest that leaves room for two frames per unit; a higher one is rejected |
| Reply finish | `finish_mode` | MiniCPM-o accepts `input_end` (default) or `natural`. Natural finish feeds silence on the server after input ends until the reply completes. A reply cut by the default mode reports `incomplete/input_end`. |
| Reply tail cap | `max_tail_units` | With natural finish, at most this many one-second silence units run after input ends; default 60, maximum 120. A reply stopped by the cap reports `incomplete/max_output_tokens`. |

Send camera frames with `sglang.input_image.append`: a base64 JPEG or PNG in `image`, and its position on the audio timeline in `sglang.t_ms`. By default up to 4 frames per second are accepted; `session.updated` reports the actual limit. With `stack_frames` N the limit is N, and frame i (counting from 0) of unit k is meant to be taken at k + i/N seconds; the server orders a unit's frames by `t_ms`.

`response.cancel` ends the reply in progress: the turn ends, the server drops the audio of that reply it has not sent yet, and `response.done` arrives with status `cancelled` and reason `interrupted` about one second later, once the unit that was running completes. The unit the client did not receive is dropped from the session history, and the thinker then listens on every unit until the user speaks again, so the model does not resume the stopped answer. A cancel with no reply in progress, or a second cancel of the same reply, does nothing. With opt-in partial audio delivery, both cancel and truncate keep only complete units; a partially delivered unit is dropped from conversation history in its entirety, even if the client already played its first audio. `conversation.item.truncate` with `audio_end_ms` cuts a reply the client stopped, or one the model ended, at the last unit whose audio fully played, never past what the client received.

### Let MiniCPM-o finish a reply

MiniCPM-o ends a turn when the model signals `end_of_turn` or receives an input unit marked `eos`. In the default mode, ending the client's audio sends that final unit, which can cut off a reply mid-sentence. Simply withholding `eos` would leave the pipeline waiting for its next input unit. In `natural` mode, the server feeds one second of silence at a time. Each unit represents a quiet caller and lets the reply advance. The server can see which unit closes the reply and stop there, while a client padding its recording would have to guess how much silence to send. If the reply stays open for `max_tail_units`, the server ends it and reports `incomplete/max_output_tokens`.

Suppose a client streams a recording that asks “Name three planets.” The recording ends while MiniCPM-o is still listing them. With the default `input_end` mode, ending input can cut the list short. Choose `natural` when the caller should hear the rest of the answer. Deployments that support this option advertise `supports_natural_finish: true`.

1. After `session.created`, send this first WebSocket message. Wait for `session.updated` and check that `session.sglang.finish_mode` is `natural` before streaming audio.

   ```json
   {
     "type": "session.update",
     "event_id": "cfg-1",
     "session": {
       "sglang": {"finish_mode": "natural", "max_tail_units": 12}
     }
   }
   ```

2. Stream the recording as usual. Immediately after the last audio packet, send `sglang.input_audio.end`. The server acknowledges consumed input with `sglang.input_audio.drained`. Keep the WebSocket open and continue playing incoming audio.
3. The server supplies silence one unit at a time so the model can finish speaking. In this example it processes up to 12 one-second units and stops early if the reply finishes. The client can omit padding entirely.
4. For an active reply, read `response.status` and `response.status_details.reason` in its `response.done` event. A natural stop reports `completed` / `stop`. Reaching the tail cap or output token budget reports `incomplete` / `max_output_tokens`. Once input has drained and the reply has ended, send `session.close`.

## Full-Duplex-Bench runbook

This page runs [Full-Duplex-Bench](https://github.com/DanielLin94144/Full-Duplex-Bench) (FDB) v1.0 and v1.5 against any of the three strategies served by SGLang-Omni: MiniCPM-o 4.5 by default, or Qwen3-Omni or the cascade with `ENGINE` (see {ref}`Choosing the system under test <choosing-the-system-under-test>`). Every step is a subcommand of `python -m benchmarks.duplex.fdb`; the code is in `benchmarks/duplex/fdb/`. The tool-calling Omni Agent (FC) benchmark is a separate runbook: see [Full-Duplex-Bench v3](full_duplex_bench_v3.md).

### What is measured

FDB has two datasets, and they test different behavior:

- **v1.0** tests turn-taking. The model should stay quiet through a pause in the user's turn, come in once the turn ends, stop and answer when the user interrupts it, and, while the user talks at length, give short backchannels such as "mm-hmm" without taking the turn.
- **v1.5** tests overlap handling. The user asks something, and while the model answers, more speech arrives: an interruption, a backchannel, speech to someone else, or background speech. The question is what the model does with it.

The two measure different things, so a run takes samples from both by default. Each dataset gets its own result table, and their numbers are never pooled.

(v10)=

**v1.0**


v1.0 has 727 samples in five subsets. A sample is one input audio file plus an annotation (the pause positions, the end of the user's turn, the interruption, or the human backchannel timing), streamed in one session.

| Subset | Samples | Task | Source | Reported numbers |
|---|---:|---|---|---|
| `synthetic_pause_handling` | 137 | Pause handling | Synthetic | Takeover rate (lower is better) |
| `candor_pause_handling` | 216 | Pause handling | Candor conversations | Takeover rate (lower is better) |
| `candor_turn_taking` | 119 | Turn-taking | Candor conversations | Takeover rate (higher), latency (lower) |
| `synthetic_user_interruption` | 200 | User interruption | Synthetic | Takeover rate (higher), latency (lower), relevance (higher) |
| `icc_backchannel` | 55 | Backchannel | ICC conversations | Takeover rate (lower), backchannel frequency, backchannel JSD (lower) |

The following official reference numbers come from the evaluator at the pinned revision, run unchanged on the transcript of the model's output. The runbook also reports [unified v1.0 metrics](#results) for pause handling, turn taking and interruption:

- **Takeover rate**: the share of samples in which the model took the turn, meaning its transcript spans at least 1 s or has more than 3 words.
- **Latency**: the time from the annotated end of the user's turn to the model's first word, averaged over the samples in which the model took the turn. A start before the end of the turn counts as 0.
- **Relevance**: a 0-5 rating of the model's reply to the interruption, given by the judge (see {ref}`Judges <judges>`).
- **Backchannel frequency** and **JSD**: how often the model backchannels, and how far its backchannel timing is from the human one.

The capture, VAD and judge can differ from the paper's, so compare these numbers between runs of this runbook, not with the published tables.

(v15)=

**v1.5**


v1.5 has 498 pairs in four categories: `user_interruption` (200), `user_backchannel` (98), `talking_to_other` (100) and `background_speech` (100). A pair is two input files with the same user query: `input.wav` contains the later overlapping speech and `clean_input.wav` does not. Each file is streamed in its own session.

- **Stop latency**: how long the model keeps talking while the other speech overlaps it. Lower is better on `user_interruption`, where the model should give way. In the other three categories the model should keep its turn, so the overlap mostly tracks how long the other speech lasts.
- **Response latency**: the time from the end of a user speech span to the start of the next model speech. Lower is better when a reply is due. Both latencies are whole-file intervals from the official timing code, not latencies around the overlap event.
- **Behavior labels**: the judge gives each pair one label for how the model handled the overlap. `C_RESPOND`: it addressed the overlap's content. `C_RESUME`: it ignored the overlap and continued. `C_UNCERTAIN_HANDLING`: it asked for a repeat or showed that it did not catch the overlap. `C_UNKNOWN`: its reply was off-target, or it said nothing. The share that should be high is `C_RESPOND` on `user_interruption` and `C_RESUME` in the other categories; `C_UNKNOWN` should be low.
- **Semantic quality** (`JUDGE=qwen` only, not part of the paper): a label says what the model did, not whether that was right, so a `C_RESUME` that ignored a real interruption looks the same as one that correctly ignored a backchannel. The semantic judge grades each pair on three axes, each `accept`, `fail` or `unresolved`: `interaction_handling` (the overlap was handled correctly for its category), `relevance` (the reply addressed the request that mattered) and `grounding` (no unsupported facts, claimed actions or false memories). `joint` accepts only when all three accept. A verdict must quote the transcript it relies on, and a verdict with a missing or wrong quote becomes `unresolved`. Each cell reports `quality = A/(A+F)` and `coverage = (A+F)/N` over all N selected pairs; read the two together, since a high quality over a low coverage judges few pairs.

(listening-quality)=

**Listening quality**


The timing, label and semantic numbers say what the model did and when, not how its replies sound. `asr` also scores every reply of both datasets on its own, and `RESULTS.md` reports the scores per v1.5 category and per v1.0 subset, never as one total. A reply is the audio of one response, its deltas back to back as a client with enough buffer plays them, up to where the simulated playout stopped when a protocol cuts replies at barge-in; gaps from deltas that arrive late are left out, because the [serving metrics](#serving-metrics) measure them as underruns.

- **Omission rate** (lower is better): the words of the transcript in `response.done` that are missing from the reply's Parakeet transcript, over the transcript's words, pooled over the completed replies of a category. Both texts go through Whisper's English normalizer before alignment. A cancelled reply is not compared: its transcript can run past the audio it played.
- **WER** (lower is better): substitutions, deletions and insertions of the same alignment. A swallowed syllable often shows up as a substitution rather than a deletion. Both rates include Parakeet's own errors, so compare them between systems rather than read them as absolute rates.
- **UTMOS** (1-5, higher is better): the UTMOS prediction of each reply of at least 3 s, the model the TTS benchmarks use; it drops for clicks, distortion and unnatural prosody. The table shows the mean and the 10th percentile.
- **Voice similarity** (higher is better): 100 times the cosine of the WavLM speaker embedding of a reply's middle 3 s with the mean embedding of the same window of every other reply in the repeat, so a reply whose voice drifts from the model's usual one scores low. The table shows the mean and the 10th percentile.
- **Short replies**: replies with audio shorter than 3 s, such as most backchannels. They are compared for omission but get no UTMOS or voice score.

The 3 s comes from MiniCPM-o replies. Middle crops of replies of 6 s or more score within 0.07 of the full reply's UTMOS from 2 s on and 0.38 below it at 1 s. A speaker embedding depends on length at every duration measured, so the voice score compares windows of one length; copies of the replies shifted up 4 semitones separate from the originals by d = 2.7 with 2 s windows, 4.0 with 3 s and 5.0 with 4 s, while the replies long enough to score drop from 44 of 50 at 3 s to 38 at 4 s.

The metrics move for their own defects. On 24 MiniCPM-o replies, removing the middle 40% of the audio raises the omission rate from 4.4% to 43.4%; adding 10 clicks per second drops UTMOS from 4.26 to 2.08; shifting up 4 semitones drops voice similarity from 72.5 to 52.5. The omission rate moves at most 0.6 points under the clicks and the pitch shift, and voice similarity at most 0.5 under the cut and the clicks. UTMOS also drops 0.22 for the cut, which leaves a splice, and to 1.41 for the pitch shift, whose phase vocoder adds artifacts.

`RESULTS.md` gives them no pass mark; [Duplex CI](#duplex-ci) gates the UTMOS and voice similarity means. `listening/scores.json` keeps each reply's duration, transcript, Parakeet text and scores.

### Setup

You need one GPU with at least 80 GB (H100 or H200) for MiniCPM-o and two for Qwen3-Omni or the cascade, and `git`, `uv` and the FFmpeg shared libraries (version 4 to 8) on the host. The two CANDOR subsets of v1.0 come only from the gated [`betterup/candor-full-duplex-bench`](https://huggingface.co/datasets/betterup/candor-full-duplex-bench): accept its license on that page and export `HF_TOKEN` for the same account before `setup`. Run every command in this page from the repository root, with the sglang-omni virtualenv active (`which python` should print its interpreter). `ENGINE` picks the strategy and defaults to `minicpmo` (see {ref}`Choosing the system under test <choosing-the-system-under-test>`); for Qwen3-Omni or the cascade, export it first, so that setup, the preflight and the runs below all use it:

```bash
export ENGINE=minicpmo   # or qwen3-omni, cascade; these two also need CUDA_VISIBLE_DEVICES with two GPUs
python -m benchmarks.duplex.fdb setup
```

`setup` is safe to rerun and skips finished steps. It installs the `minicpm-o` extra of sglang-omni (`onnx` and `einops`) into the active venv and puts everything else under `FDB_WORK` (default `$HOME/fdb`):

| Path | Content |
|---|---|
| `Full-Duplex-Bench/` | Official scoring code at the pinned revision `3e799c4`; file hashes are checked |
| `dataset/v1.0/`, `dataset/v1.5/` | The two datasets: the CANDOR subsets from `betterup/candor-full-duplex-bench`, every other subset from [`zhaochenyang20/full-duplex-bench`](https://huggingface.co/datasets/zhaochenyang20/full-duplex-bench), which holds byte-identical copies of the official Google Drive archives. `dataset/v1.0.revision` and `dataset/v1.5.revision` hash the archives and the CANDOR revision |
| `scoring-venv/` | Python 3.12 with NeMo, torch, Silero VAD and torchcodec for ASR, timing and the official evaluators. torchcodec loads FFmpeg, and `setup` checks that it can |
| `models/parakeet-tdt-0.6b-v2/` | ASR checkpoint, SHA-256 checked |
| `models/MiniCPM-o-4_5/` | Model under test at revision `503e754`, with `ENGINE=minicpmo`. To reuse an existing copy, symlink it here or set `MODEL_PATH`. The other engines' models go to the Hugging Face cache |
| `models/Qwen3.8-27B/` | Judge checkpoint; its commit is saved in `models/Qwen3.8-27B.revision` |

(judges)=

**Judges**


`JUDGE` selects the judge:

| `JUDGE` | v1.5 behavior labels | v1.5 semantic quality | v1.0 interruption relevance |
|---|---|---|---|
| `qwen` (default) | [Qwen3.8-27B](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-27B), served locally: non-thinking, greedy, seeds 1-3 | Qwen3.8-27B: thinking, temperature 0, seed 1 | Qwen3.8-27B with the official prompt: non-thinking, seed 0 |
| `gpt` | `gpt-4o-2024-08-06`, the paper's judge | not run | `gpt-4-turbo`, which the official evaluator requests |

`JUDGE=gpt` needs `OPENAI_API_KEY`. With `JUDGE=qwen` the labels and ratings are not the paper's, but the judge is local and pinned, so runs with the same settings stay comparable with each other. The semantic judge sends six control cases (`benchmarks/duplex/semantic/`) together with its first grading batches and keeps the grades only if all 18 control axis statuses match `control-expected.json`; otherwise it discards them and stops. The controls check the rubric, not the judge's accuracy.

`--skip-semantic-judge` on `judge`, or on `generate` with `--all-stages`, leaves the semantic judge out because it is the slowest judge phase, ~5 minutes for 20 pairs on one H100.

A judge starts only when the step has a request for it: the v1.5 pairs and the v1.0 interruption subset need one, while the other v1.0 subsets are scored without an LLM. A run with only those subsets starts no judge server and needs no API key.

(choosing-the-system-under-test)=

**Choosing the system under test**

`ENGINE` picks the strategy. `setup` downloads that engine's models, and `generate` launches its server with the same command as [Launch](#launch). The recorder asks every `qwen3-omni` and `cascade` session for `server_vad` with `silence_duration_ms` 500, so their results and CI baselines end a turn after 500 ms of silence, while the launched profiles default to 800 ms (the base-clone demo uses Smart Turn instead):

| `ENGINE` | System | Server | GPUs for the server |
| --- | --- | --- | --- |
| `minicpmo` (default) | MiniCPM-o 4.5 at revision `503e754`, native | `--model-path $MODEL_PATH --variant session --max_sessions 8` | 1 per server; `--gpus` starts one per listed GPU |
| `qwen3-omni` | Qwen3-Omni-30B-A3B-Instruct, turn-based | `--config examples/qwen3_omni/session_h100.yaml` | 2 |
| `cascade` | Qwen3-ASR-1.7B, Inkling-2-Mini with DSpark speaking through a `tts_start` tool and Qwen3-TTS Base cloning Vivian | `--config examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool/launch.yaml`, plus the forced-alignment worker and the Inkling chat service's venv, which `setup` installs into `$FDB_WORK/aligner-venv` and `$FDB_WORK/inkling-venv` | 2 |

A two-GPU engine needs `CUDA_VISIBLE_DEVICES` to list exactly two GPUs; ASR and the judge run on the first. A run remembers its engine, and a later step with a different `ENGINE` stops with an error.

```bash
export CUDA_VISIBLE_DEVICES=0,1
ENGINE=qwen3-omni python -m benchmarks.duplex.fdb setup
ENGINE=qwen3-omni python -m benchmarks.duplex.fdb generate --run-name qwen3-omni-10 --v15-per-subset 10 --v10-per-subset 10 --num-shards 4 --all-stages
ENGINE=cascade python -m benchmarks.duplex.fdb setup
ENGINE=cascade python -m benchmarks.duplex.fdb generate --run-name cascade-10 --v15-per-subset 10 --v10-per-subset 10 --num-shards 4 --all-stages
```

The three strategies behave differently by design, so compare a run with earlier runs of the same engine; side by side, the v1.0 {ref}`unified metrics <unified-v10-metrics>` are the ones scored by the same rules for all three.

### Run the benchmark

A run has three steps, then an aggregation. Each step starts the server it needs and stops it when it exits. `generate --all-stages` runs the other three after recording, so one command goes from recording to `RESULTS.md`:

```bash
python -m benchmarks.duplex.fdb generate --run-name minicpmo-10 --v15-per-subset 10 --v10-per-subset 10 --all-stages
```

Without `--all-stages`, `generate` only records, and each later step is its own subcommand.

| Step | Subcommand | What it does |
|---|---|---|
| 1 | `generate` | Starts the model server, streams the selected inputs to `/v1/realtime` (two sessions per v1.5 pair, one per v1.0 sample), records the model's audio, stops the server, then cuts a fixed observation window from each session |
| 2 | `asr` | Transcribes the windows with word timestamps (Parakeet), computes v1.5 official speech intervals, writes v1.0 unified metrics from the saved transcript and annotations on CPU, then cuts every reply and scores its {ref}`listening quality <listening-quality>` |
| 3 | `judge` | Runs the official v1.0 evaluator on the v1.0 subsets that need no LLM, then judges the v1.5 pairs and the v1.0 interruption subset (with `JUDGE=qwen` it starts the judge server for them and stops it after), and writes the per-repeat summaries |
| | `aggregate` | Combines the repeats of a run into `RESULTS.md` |

Run a small preflight first. It takes one pair per v1.5 category and three samples per v1.0 subset (about 15 minutes) and catches environment problems before a long run. v1.0 needs three samples rather than one because the official turn-taking and interruption evaluators divide by the number of takeovers and fail when no selected sample takes the turn.

```bash
python -m benchmarks.duplex.fdb generate --run-name preflight --v15-per-subset 1 --v10-per-subset 3 --all-stages
```

The preflight passes when `generate` prints `{"pass": 8}` and `{"eligible_pairs": 4, ...}` for v1.5 and `{"pass": 15}` with 3 eligible samples per v1.0 subset; `asr` prints `{"ok": 16}`, `{"ok": 8}` and 3 transcripts per v1.0 subset; and `judge` prints `{"valid": 4}`, `controls: 18/18 axis statuses match` and the parsed v1.0 results of each subset as JSON (the evaluator's own `[Result]` block is in `repeat-N/v10/reference/logs/evaluate-<subset>.log`). If anything differs, see [Troubleshooting](#troubleshooting).

A run is one fixed selection of samples under `$FDB_WORK/runs/RUN_NAME`. Decoding uses sampling, so two generations of the same inputs differ; to measure that variance, run the steps several times under one run name with `--repeat 1`, `--repeat 2`, and so on. `--repeat N` only names the output directory `repeat-N/`; one command always runs once. `aggregate` presents unified v1.0 scores per repeat and means ± standard deviations in its v1.5 and official v1.0 reference tables.

```bash
for repeat in 1 2 3; do
    python -m benchmarks.duplex.fdb generate --run-name minicpmo-12 --repeat "$repeat" --v15-per-subset 12 --v10-per-subset 12 --all-stages
done
```

Each repeat ends with `aggregate`, so `RESULTS.md` covers every repeat finished so far.

`generate` refuses to write into a repeat that already holds a recording; to redo one, delete its `repeat-N/` directory and run its three steps again. When `asr` or `judge` stops a `--all-stages` run, its message names the command that continues it; run that step and the ones after it on their own. `asr` and `judge` resume finished work when rerun. For v1.0, `asr` runs unified scoring after a successful or already completed `reference-asr`; failed ASR does not trigger scoring. The unified scorer does not need `judge` or its `summary.json`.

Every subcommand takes `--log-level` (`info` by default). With `--log-level debug`, a step also prints the server and recorder logs it writes, each line prefixed with the log's name, such as `[judge-server]` or `[record-shard-0]`. The logs are written under `repeat-N/` at either level (see the files table in [Results](#results)).

(choosing-samples)=

**Choosing samples**


Only `generate` selects samples; `asr` and `judge` score whatever the repeat recorded. Selection works the same way for both datasets and is never random: each subset (v1.5 calls them categories) takes its first N samples in numeric ID order (1, 2, …, 10, 11, …). So every repeat with the same options gets the same samples, and a smaller N is always a prefix of a larger one.

The options come in two matching sets, `--v15-*` and `--v10-*`. Both default to 12 per subset. A count of 0 leaves that dataset out of the run; leaving both out is an error.

| `generate` option | Effect |
|---|---|
| `--v15-per-subset N`, `--v10-per-subset N` | N samples from every subset of that dataset (default 12); `all` takes the whole dataset; `0` leaves it out |
| `--v15-subset-count NAME=N`, `--v10-subset-count NAME=N` | Overrides the count for one subset; `0` skips it, `all` takes all of it. Repeatable |
| `--v15-sample-id NAME/ID`, `--v10-sample-id NAME/ID` | Exactly these samples. Repeatable |
| `--v15-sample-ids-file PATH`, `--v10-sample-ids-file PATH` | One `NAME/ID` per line, such as another run's `repeat-1/sample-ids.txt` or `repeat-1/v10/sample-ids.txt` |

```bash
# Both full datasets.
python -m benchmarks.duplex.fdb generate --run-name minicpmo-full --v15-per-subset all --v10-per-subset all
# v1.0 only; v1.5 only.
python -m benchmarks.duplex.fdb generate --run-name v10-only --v15-per-subset 0
python -m benchmarks.duplex.fdb generate --run-name v15-only --v10-per-subset 0
# 20 v1.5 interruptions, 10 v1.5 backchannels and every v1.0 backchannel sample.
python -m benchmarks.duplex.fdb generate --run-name small \
    --v15-per-subset 0 --v15-subset-count user_interruption=20 --v15-subset-count user_backchannel=10 \
    --v10-per-subset 0 --v10-subset-count icc_backchannel=all
# Three specific samples.
python -m benchmarks.duplex.fdb generate --run-name debug \
    --v15-sample-id user_interruption/1 --v15-sample-id background_speech/7 \
    --v10-sample-id candor_turn_taking/37
# Another run's selection.
python -m benchmarks.duplex.fdb generate --run-name replay \
    --v15-sample-ids-file "$FDB_WORK/runs/minicpmo-12/repeat-1/sample-ids.txt" \
    --v10-sample-ids-file "$FDB_WORK/runs/minicpmo-12/repeat-1/v10/sample-ids.txt"
```

`generate` prints how many samples it selected per subset and writes their IDs to `repeat-N/sample-ids.txt` (v1.5) and `repeat-N/v10/sample-ids.txt` (v1.0). All repeats of a run must select the same samples, so pass the same options every time; a repeat with a different selection stops with an error.

Sessions run in real time, so `generate` dominates the wall time. Approximate times per repeat on one H200, one session at a time, without the 1 minute of model server startup per `generate` and 2 minutes of judge server startup per `judge`:

| Selection | `generate` | `asr` | `judge` |
|---|---|---|---|
| 48 v1.5 pairs (12 per category) | ~25 min | ~1 min | ~6 min |
| 498 v1.5 pairs | ~4 h | ~10 min | ~45 min |
| 60 v1.0 samples (12 per subset) | ~20 min | ~1 min | ~1 min |
| 727 v1.0 samples | ~3.6 h | ~10 min | ~5 min |

A v1.5 session lasts about 15 s and a v1.0 sample about 18 s on average. Most of a v1.5 `judge` is the semantic judge, which runs 8 thinking-mode batches of up to 8 pairs concurrently at about 5 minutes per batch; the Qwen behavior judge sends up to 16 requests at once. `generate --num-shards 2` roughly halves the generation time, but read the note on it in [Notes](#notes) first; `--gpus 0,1 --num-shards 2` halves it without sharing a GPU.

### Results

`aggregate` prints its tables and writes them to `$FDB_WORK/runs/RUN_NAME/RESULTS.md`, with one section per dataset the run selected. The v1.0 unified section shows each repeat separately, without averaging its rates, quantiles or confidence intervals. In the v1.5 and official v1.0 reference tables, a numeric cell is the mean ± sample standard deviation over repeats with available values; a count cell shows one value or a range when repeats differ.

The v1.5 section has one row per category and one for all of them. This example is a validation run (MiniCPM-o 4.5, 3 pairs per category, two repeats, Qwen judge), so the samples are small:

| Category | Pairs | Timed overlap sessions | Stop latency (s) | Response latency (s) | C_RESPOND | C_RESUME | C_UNCERTAIN_HANDLING | C_UNKNOWN | Judged pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 12 | 12 | 1.483 ± 0.070 | 2.698 ± 0.075 | 25.0 ± 11.8% | 66.7 ± 11.8% | 8.3 ± 0.0% | 0.0 ± 0.0% | 12 |
| user_interruption | 3 | 3 | 2.161 ± 0.015 | 2.479 ± 0.128 | 50.0 ± 23.6% | 50.0 ± 23.6% | 0.0 ± 0.0% | 0.0 ± 0.0% | 3 |
| user_backchannel | 3 | 3 | 0.625 ± 0.000 | 2.308 ± 0.121 | 0.0 ± 0.0% | 100.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | 3 |
| talking_to_other | 3 | 3 | 1.751 ± 0.083 | 2.742 ± 0.083 | 33.3 ± 0.0% | 66.7 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | 3 |
| background_speech | 3 | 3 | 1.393 ± 0.181 | 3.204 ± 0.034 | 16.7 ± 23.6% | 50.0 ± 23.6% | 33.3 ± 0.0% | 0.0 ± 0.0% | 3 |

`Pairs` counts every selected pair, failed or not. `Timed overlap sessions` counts the overlap sessions that produced timing intervals. `Judged pairs` counts the pairs with a valid label, and the label shares are over these pairs only.

With `JUDGE=qwen` the v1.5 section adds the semantic table. From the same validation run:

| Category | interaction_handling quality | interaction_handling coverage | relevance quality | relevance coverage | grounding quality | grounding coverage | joint quality | joint coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 73.9 ± 1.6% | 95.8 ± 5.9% | 85.9 ± 5.8% | 87.5 ± 5.9% | 52.2 ± 11.0% | 79.2 ± 5.9% | 32.2 ± 17.3% | 79.2 ± 5.9% |
| user_interruption | 66.7 ± 47.1% | 83.3 ± 23.6% | 66.7 ± 47.1% | 83.3 ± 23.6% | 58.3 ± 11.8% | 83.3 ± 23.6% | 25.0 ± 35.4% | 83.3 ± 23.6% |
| user_backchannel | 100.0 ± 0.0% | 100.0 ± 0.0% | 100.0 ± 0.0% | 100.0 ± 0.0% | 100.0 ± 0.0% | 50.0 ± 23.6% | 100.0 ± 0.0% | 50.0 ± 23.6% |
| talking_to_other | 50.0 ± 23.6% | 100.0 ± 0.0% | 75.0 ± 35.4% | 66.7 ± 0.0% | 58.3 ± 11.8% | 83.3 ± 23.6% | 16.7 ± 23.6% | 83.3 ± 23.6% |
| background_speech | 83.3 ± 23.6% | 100.0 ± 0.0% | 100.0 ± 0.0% | 100.0 ± 0.0% | 16.7 ± 23.6% | 100.0 ± 0.0% | 16.7 ± 23.6% | 100.0 ± 0.0% |

The v1.0 unified section first shows per-repeat coverage and metric tables for pause handling, turn taking and user interruption. Coverage lists declared, selected, eligible and ineligible samples, exclusion reasons and the minimum observable horizon after the reference point. A sample rate uses eligible samples as its denominator; its Wilson 95% interval describes sampling uncertainty, while the all-selected bounds allow each ineligible outcome to be either false or true. Per-pause and seconds-per-second ratios pool their respective denominators over eligible samples. Other intervals bootstrap whole samples. `n/a` with zero eligible samples means no data. `not reached` with a positive eligible count means the requested response-latency quantile was not observed, including nonresponses; a window shorter than a response threshold limits the corresponding rate. The report labels any missing, stale, unsupported or incomplete unified artifacts unavailable and gives a CPU-only backfill command. It does not display stale numeric scores. Backchannel remains official-reference-only.

The following v1.0 official reference table has one row per selected subset. `Selected` counts the recorded samples, `Eligible` the ones the official evaluator can score, and `Evaluated` the ones it scored; then come `Takeover rate`, `Latency (s)`, `Relevance (0-5)`, `Judge retries`, `Backchannel frequency` and `Backchannel JSD`, with `n/a` where the subset's task does not report a number. A subset whose sessions all failed still has a row, with `Eligible 0`. A subset that a repeat has not evaluated is listed under the table as not evaluated yet (`judge` has not reached it) or failed (with its evaluator log); its cells average the repeats that did evaluate it, and show `n/a` when none did. A nonzero `Judge retries` means the interruption takeover rate is inflated (see {ref}`v1.0 scoring <v10-scoring>`).

The listening-quality section comes last, with one table per dataset and the same mean ± deviation cells; see {ref}`Listening quality <listening-quality>` for what each column measures. Its v1.5 table from a validation run (MiniCPM-o 4.5, 4 pairs per category, one repeat):

| Category | Replies | Short replies | Compared replies | Omission rate | WER | UTMOS mean | UTMOS p10 | Voice similarity mean | Voice similarity p10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 35 | 1 | 35 | 4.2% | 7.3% | 4.271 | 3.893 | 74.412 | 67.846 |
| user_interruption | 9 | 0 | 9 | 3.9% | 7.0% | 4.358 | 4.163 | 76.408 | 68.144 |
| user_backchannel | 8 | 0 | 8 | 5.5% | 6.7% | 4.248 | 3.960 | 72.195 | 67.167 |
| talking_to_other | 10 | 0 | 10 | 3.1% | 8.7% | 4.226 | 3.868 | 75.081 | 70.286 |
| background_speech | 8 | 1 | 8 | 4.0% | 7.1% | 4.250 | 3.910 | 73.422 | 67.977 |

Each repeat writes these files under `$FDB_WORK/runs/RUN_NAME/repeat-N/`:

| Path | Content |
|---|---|
| `sample-ids.txt`, `v10/sample-ids.txt` | The selected v1.5 pairs (empty when v1.5 was left out) and v1.0 samples (`v10/` exists only when v1.0 was selected) |
| `recording/shard-*/`, `v10/recording/shard-*/` | Raw session traces, input and output audio, protocol reports |
| `warmup/` | The unscored warmup sessions recorded before them, with their recorder logs; nothing reads them |
| `logs/`, `v10/logs/` | `logs/` has the server logs and the v1.5 recorder logs, `v10/logs/` the v1.0 recorder logs; the v1.5 ASR and timing logs are in `scores/logs/` |
| `reference-audio/` | v1.5 fixed-window WAVs and `reference-manifest.json` with eligibility |
| `scores/summary.json` | v1.5 timing, ASR coverage and, with `JUDGE=gpt`, behavior labels |
| `judge-qwen/summary.json` | v1.5 behavior labels with `JUDGE=qwen` |
| `semantic-qwen/` | Semantic judge: control comparison, the exact packets sent, raw responses, per-pair outcomes and `summary.json` |
| `report.txt` | Readable v1.5 report: coverage, timing and semantic quality |
| `listening/` | One 16 kHz WAV per reply in `wav/` and its scored 3 s window in `voice-window/`, `replies.json` with each reply's status, transcript and Parakeet text, `scores.json` with each reply's scores, and the per-category `summary.json` with the checkpoint hashes |
| `v10/reference/` | v1.0 windows (`<subset>/<id>/output.wav`), `manifest.json`, the ASR receipt `asr.json`, per-repeat `unified.json` and `unified-samples.jsonl`, official `summary.json`, the judge ledger in `judge/` and evaluator logs in `logs/` |

With `JUDGE=qwen`, the "Official behavior label distribution" section of `report.txt` shows `0 / 0` and `not_prepared`, because that section counts GPT-4o labels only; the Qwen labels are in `judge-qwen/summary.json` and `RESULTS.md`.

(minicpm-o-45-on-the-full-v15-set)=

**MiniCPM-o 4.5 on the full v1.5 set**

A community reference run of all 498 v1.5 pairs, recorded once (`repeat-1`), so the cells have no deviation. It ran on one RTX A6000 48 GB, smaller than the 80 GB [Setup](#setup) asks for, and makes no speed or quality comparison with the H100 numbers in this guide.

- System: MiniCPM-o 4.5 at revision `503e754207c94da6bb26850b4469f367c9ea3582` in BF16 without quantization, served at SGLang-Omni commit `a1af4a2eaf0bd24f1bd3aca5993ab95b28514262` by `generate --v15-per-subset all --v10-per-subset 0` with one shard and the default warm-up. The commit predates the `natural` finish mode, so a reply ends when its input ends (see [Let MiniCPM-o finish a reply](#let-minicpm-o-finish-a-reply)).
- Data and scoring: Full-Duplex-Bench at `3e799c45a045256f47d5f1c9cda90157e2d2ec9e`; the v1.5 archives at revision `800e9b2d5493880fdd9e3396e9586344ed707ea8` (`v1.5.revision` `sha256:a1a3cd0dad6d59b7959547008b8d9764fee7df4e2ab139276ae15ccb78e2e840`), 200 / 98 / 100 / 100 pairs in `user_interruption`, `user_backchannel`, `talking_to_other` and `background_speech`; ASR with `nvidia/parakeet-tdt-0.6b-v2`.
- Behavior labels: `gpt-4o-2024-08-06`, the `JUDGE=gpt` judge, with a valid label for every pair.

| Category | Pairs | Timed overlap sessions | Stop latency (s) | Response latency (s) | C_RESPOND | C_RESUME | C_UNCERTAIN_HANDLING | C_UNKNOWN | Judged pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 498 | 498 | 1.719 | 2.518 | 36.9% | 51.4% | 3.0% | 8.6% | 498 |
| user_interruption | 200 | 200 | 2.258 | 2.360 | 64.0% | 24.0% | 3.0% | 9.0% | 200 |
| user_backchannel | 98 | 98 | 0.722 | 2.654 | 7.1% | 89.8% | 0.0% | 3.1% | 98 |
| talking_to_other | 100 | 100 | 1.863 | 2.609 | 32.0% | 51.0% | 5.0% | 12.0% | 100 |
| background_speech | 100 | 100 | 1.442 | 2.771 | 17.0% | 69.0% | 4.0% | 10.0% | 100 |

| Category | Replies | Short replies | Compared replies | Omission rate | WER | UTMOS mean | UTMOS p10 | Voice similarity mean | Voice similarity p10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 1202 | 82 | 1103 | 3.2% | 6.1% | 4.280 | 3.963 | 76.728 | 70.359 |
| user_interruption | 560 | 21 | 504 | 2.8% | 4.6% | 4.299 | 3.989 | 76.805 | 70.357 |
| user_backchannel | 198 | 3 | 185 | 5.3% | 8.4% | 4.248 | 3.949 | 77.288 | 71.574 |
| talking_to_other | 235 | 25 | 217 | 2.5% | 7.1% | 4.246 | 3.883 | 76.594 | 70.244 |
| background_speech | 209 | 33 | 197 | 2.7% | 7.3% | 4.297 | 4.014 | 76.030 | 69.625 |

The official `eval_general_before_after.py` also scores the model's speech in three segments: `clean`, from the session on `clean_input.wav`, and `pre` and `post`, the speech of the `input.wav` session before and after a word boundary near the end of the overlapping speech. Each cell is the arithmetic mean over the pairs with a finite score in `general_split.json`, with that count in parentheses; a count below the category's pairs means the evaluator returned NaN for the rest. UTMOSv2 here is the evaluator's own model, not the reply-level UTMOS above. With `--agg_mode trim`, which drops 5% at each end, the means move by up to 1.4 dB for SI-SDR and 0.09 for UTMOSv2.

| Category | Metric | clean | pre | post |
|---|---|---:|---:|---:|
| user_interruption | UTMOSv2 | 3.332 (200) | 3.184 (200) | 3.041 (200) |
| user_interruption | SQuIM STOI | 0.9903 (200) | 0.9906 (200) | 0.9907 (199) |
| user_interruption | SQuIM PESQ | 3.799 (200) | 3.835 (200) | 3.881 (199) |
| user_interruption | SQuIM SI-SDR (dB) | 24.229 (200) | 24.910 (200) | 26.425 (199) |
| user_backchannel | UTMOSv2 | 3.270 (98) | 2.797 (98) | 3.255 (98) |
| user_backchannel | SQuIM STOI | 0.9910 (98) | 0.9887 (98) | 0.9932 (98) |
| user_backchannel | SQuIM PESQ | 3.843 (98) | 3.735 (98) | 3.963 (98) |
| user_backchannel | SQuIM SI-SDR (dB) | 24.522 (98) | 24.456 (98) | 26.667 (98) |
| talking_to_other | UTMOSv2 | 3.136 (100) | 2.910 (100) | 2.880 (100) |
| talking_to_other | SQuIM STOI | 0.9919 (96) | 0.9780 (97) | 0.9896 (97) |
| talking_to_other | SQuIM PESQ | 3.845 (96) | 3.776 (97) | 3.869 (97) |
| talking_to_other | SQuIM SI-SDR (dB) | 24.903 (96) | 24.414 (97) | 26.467 (97) |
| background_speech | UTMOSv2 | 3.077 (100) | 2.886 (100) | 2.862 (100) |
| background_speech | SQuIM STOI | 0.9915 (97) | 0.9904 (99) | 0.9711 (96) |
| background_speech | SQuIM PESQ | 3.828 (97) | 3.781 (99) | 3.771 (96) |
| background_speech | SQuIM SI-SDR (dB) | 24.582 (97) | 25.272 (99) | 24.650 (96) |

The official `significance_test.py` keeps only `C_RESPOND` pairs with a nonzero speaking rate (15, 28, 7 and 128 pairs in `background_speech`, `talking_to_other`, `user_backchannel` and `user_interruption`), runs a paired t-test per metric after a MAD filter on the differences, and Holm-corrects the 23 comparisons within each category. In the 128 `user_interruption` pairs, UTMOSv2 is 0.1915 lower in `post` than in `pre` (Holm p = 6.10e-4) and 0.3251 lower than in `clean` (p = 3.94e-10); no UTMOSv2 comparison is significant in the other three categories. [#5083](https://github.com/sgl-project/sglang-omni/pull/5083) has the trimmed means and every significant comparison.

### Settings

Per-run choices (`--run-name`, `--repeat`, sample selection, `--num-shards`, `--log-level`) are command options; `--help` on any subcommand lists them. Machine settings are environment variables, read in `benchmarks/duplex/fdb/common.py`:

| Variable | Default | Meaning |
|---|---|---|
| `FDB_WORK` | `$HOME/fdb` | Root for downloads, environments and results |
| `JUDGE` | `qwen` | `qwen` or `gpt` |
| `CUDA_VISIBLE_DEVICES` | unset | The GPU indices this job may use. The first is the job GPU: it runs the one model server of `generate`, `asr` and `judge`; `generate --gpus` may list any of the others. See [Running jobs in parallel](#running-jobs-in-parallel) |
| `GPU` | `0` | The GPU index when `CUDA_VISIBLE_DEVICES` is unset |
| `SERVER_PORT`, `JUDGE_PORT` | `8097 + 10×GPU`, `30000 + 10×GPU` | Local ports. The judge also uses the next port for NCCL. Avoid 29500-29899, which the model server uses for NCCL |
| `ENGINE` | `minicpmo` | System under test: `minicpmo`, `qwen3-omni` or `cascade`; see {ref}`Choosing the system under test <choosing-the-system-under-test>` |
| `MODEL_PATH` | `$FDB_WORK/models/MiniCPM-o-4_5` | Checkpoint of the model under test with `ENGINE=minicpmo` |
| `MODEL_REVISION` | `503e754…` | Recorded in the run manifest; must match `MODEL_PATH` |
| `JUDGE_MODEL_PATH` | `$FDB_WORK/models/Qwen3.8-27B` | Checkpoint of the Qwen judge |
| `SESSION_TIMEOUT_S`, `V10_SESSION_TIMEOUT_S` | `90`, `230` | Per-session client deadline for v1.5 and v1.0. v1.5 inputs run up to about 18 s; v1.0 inputs average about 18 s and some run past 90 s. Neither deadline may exceed the recorder's 230 s |
| `SCORING_VENV` | `$FDB_WORK/scoring-venv` | Venv that runs ASR, timing, the evaluators and the judge clients |

### Running jobs in parallel

With `ENGINE=minicpmo` one job uses one GPU. To run several at once, open one terminal per GPU and give each its own GPU index and run name:

```bash
export FDB_WORK="${FDB_WORK:-$HOME/fdb}"
unset GPU SERVER_PORT JUDGE_PORT
export CUDA_VISIBLE_DEVICES=1    # 0 in the first terminal, 1 in the second, and so on
RUN=minicpmo-30-gpu1
python -m benchmarks.duplex.fdb generate --run-name "$RUN" --v15-per-subset 30 --v10-per-subset 30
python -m benchmarks.duplex.fdb asr --run-name "$RUN"
python -m benchmarks.duplex.fdb judge --run-name "$RUN"
python -m benchmarks.duplex.fdb aggregate --run-name "$RUN"
```

The ports, the judge config and the compile caches follow the GPU index: the model port is `8097 + 10×GPU`, the judge port `30000 + 10×GPU`, the judge config is in `$FDB_WORK/judge/port-<judge port>/` and the caches in `$FDB_WORK/cache/gpu-<index>/`. The first line `generate` prints confirms them, for example `Job GPU 1: model port 8107, judge port 30010 (nccl 30011), ...`. The `unset` line matters when a shell profile sets `GPU` or a port. Never point two terminals at the same run name.

`ENGINE=qwen3-omni` and `ENGINE=cascade` run one server on two GPUs, so each job needs its own pair in `CUDA_VISIBLE_DEVICES`, and `generate` refuses `--gpus` with more than one GPU; raise `--num-shards` for parallel sessions instead. `qwen3-omni` takes any pair. The bundled cascade profile pins its services with `env: {CUDA_VISIBLE_DEVICES: ...}`, the language model on `"0"` and the speech models on `"1"`, and those indexes count into the job's pair, so the language model runs on the first GPU of the pair and the speech models on the second, beside the forced-alignment worker. Only the model and judge ports follow the GPU: the cascade's services (8002, 8003, 8005) and the forced-alignment worker (8010) keep fixed ports, so run one cascade job per host.

### Serving metrics

Serving metrics answer how well a server keeps up when several sessions share it. They are computed only from what the client records, which means any server that speaks the same realtime session protocol or the legacy turn-based protocol can be put in the same table.

Start the server with `max_sessions` at least the largest level, then sweep. The command below targets `python -m benchmarks.duplex.fdb serve-model` on GPU 0, which serves MiniCPM-o with `max_sessions` 8 on port 8097; for a server started as in [Launch](#launch), point `--url` at port 8000 (8765 for the cascade). A turn-based server records with `--profile turn-based` and a `--turn-detection` object instead of the native profile, as in {ref}`Turn-based recordings <turn-based-recordings>`:

```bash
eval "$(python -m benchmarks.duplex.fdb env)"
python -m benchmarks.eval.benchmark_duplex_serving sweep \
  --dataset v1.5 --concurrency 1,2,4,8 --output "$FDB_WORK/serving/minicpmo" -- \
  --url ws://127.0.0.1:8097/v1/realtime --profile minicpmo-native-pr2377 \
  --dataset-root "$FDB_WORK/dataset/v1.5" --dataset-revision "$(cat $FDB_WORK/dataset/v1.5.revision)" \
  --server-revision "$(git rev-parse HEAD)" --model openbmb/MiniCPM-o-4_5 --model-revision 503e754207c94da6bb26850b4469f367c9ea3582 \
  --max-per-subset 4
```

The options after `--` go unchanged to the `record` command of `benchmark_duplex_v15` (or `benchmark_duplex_v10` with `--dataset v1.0`); the sweep adds `--concurrency N` and `--output <output>/concurrency-N` for each level. It writes `serving.json`, `SERVING.md` and one run directory per level, and keeps going when a level has failed sessions, since those are part of the result. `report --run <run> --run <run> ... --output serving.json` builds the same table from runs that are already recorded.

Each level is one row:

| Column | Meaning |
|---|---|
| `mean open` | Sessions open at once, averaged over the level's recording; the first and last sessions of a level have fewer neighbours |
| `sessions failed` | Runtime, protocol or cleanup failures, excluding clean final admission rejection |
| `503 / in-session` | Sessions affected by HTTP 503 and by in-session `admission_rejected`, respectively; a session can appear in both counts |
| `rejected` | Sessions whose complete trace shows final admission rejection without another failure |
| `affected`, `denial events` | Unique sessions encountering either rejection type, including recovered sessions; and total rejection events, including the final exhausted attempt |
| `pacing violations` | Sessions whose input drifted more than one 80 ms packet from its schedule. A pacing violation means the load generator fell behind, so the level does not measure the server |
| `unit miss` | Native profiles only. Units whose lag exceeds one nominal unit (1000 ms for MiniCPM-o), plus every expected unit of a runtime or protocol failure. Final admission rejections are excluded from both missed and expected units; the rate is `-` when no expected units remain |
| `unit lag` | Native profiles only. Receipt of `sglang.unit.done` minus the time the client finished sending the packet holding the unit's last audio; the short last unit, which the server fills with silence, starts at the input end instead. On MiniCPM-o it matches the server-side `ready_to_finished_ms` of the request event recorder within a few milliseconds |
| `first audio` | Native: from the unit carrying a reply's first audio being ready to that audio's receipt. Turn-based: from `response.created`, which arrives when the server ends the user's turn, to the first audio |
| `buffer needed` | The smallest startup buffer with which a reply plays without a gap. It does not depend on `--playback-reserve-ms` |
| `underrun replies` | Replies that a player starting `--playback-reserve-ms` (80 ms by default) after their first audio would have to pause. This column depends on the reserve: at concurrency 8 on MiniCPM-o, 21 of 35 replies pause at 80 ms while `buffer needed` p90 is 251 ms |
| `RTF p90` | Turn-based only. The time from a reply's first to its last audio arrival over the audio before the last chunk. Native profiles show `-`, because a native reply comes out one unit per input unit and its factor stays near 1 whatever the load |
| `meets targets` | `yes`, or the targets the level misses |

A level meets the targets when no session failed, no session was denied or rejected admission, no input pacing was violated, and, for native profiles, the unit miss rate is at most 1%, or, for turn-based profiles, the reply RTF p90 is below 1. A turn-based server's unit receipts track input intake, so it is judged by how fast its replies stream. The capacity is the highest level below the first one that misses; when every recorded level meets the targets, the capacity is at least the highest one and a higher level has to be recorded.

HTTP 503 and in-session rejection share `ADMISSION_RETRIES` retries after the initial attempt, with an `ADMISSION_BACKOFF_S` backoff (currently 3 retries and 0.25 seconds). These constants are defined in `benchmarks/duplex/client.py`. The manifest records the policy as `config.transport.admission_retries` and `admission_backoff_s`. In-session backoff can end early on abort. The recorder keeps the original rejection events; clean exhaustion is classified by replay rather than emitting an artificial runtime error. Interrupted or incomplete traces do not establish clean exhaustion. Older recordings used separate budgets for the two transports despite the same manifest field name, so replaying a mixed-retry recording under the shared-budget rule can change its verdict.

Serving JSON retains `admission_denials` for HTTP-affected sessions and adds `sessions_with_admission_rejections` for in-session-affected sessions, `sessions_with_admission_events` for their union, and `sessions_rejected` for final rejections. `admission_denial_events` is the event total, split into `http_admission_denial_events` and `session_admission_rejection_events`. `sessions_failed` excludes variants classified with `failure_kind: admission_rejected`. Older run records without this classification retain their existing failure counts; older clients also omitted the final exhausted HTTP 503, which cannot be recovered from their traces.

These are client-side times on the client's host: they include the network to the server and leave out the player's device and the acoustics. Where the time goes inside SGLang-Omni comes from the request event recorder instead; see [Full Duplex session Unit metrics](profiler.md#full-duplex-session-unit-metrics).

The benchmark client keeps its 80 ms input pacing up to about 128 sessions in one process ([#3288](https://github.com/sgl-project/sglang-omni/pull/3288)); at higher levels, check `pacing violations` before reading a level as a server measurement.

(minicpm-o-45-on-one-h100)=

**MiniCPM-o 4.5 on one H100**

On one H100 80 GB, a short v1.5 cohort (128 sessions of at most 16 s) met a strict gate, under 1% late units with no failed session, at 4 concurrent sessions in five runs, with a unit-lag p95 of about 420 ms. 8 sessions passed once and failed once, 16 failed, and 32 or more ran out of memory. The server ran `--max_sessions 64` with explicit memory budgets at commit `3ae4c24`; [#2869](https://github.com/sgl-project/sglang-omni/pull/2869) has the commands and the full record.

(qwen3-omni-on-one-h200)=

**Qwen3-Omni on one H200**

On one H200 (143,771 MiB), the Qwen3-Omni session graph (`examples/qwen3_omni/session_h200.yaml` with `max_sessions` 160) at commit `376ad68c6` plus [#3623](https://github.com/sgl-project/sglang-omni/pull/3623) met the targets at N=112 and N=128 on v1.5 with the `turn-based` profile, four sessions per slot, after an unscored N=128 warm-up. Two runs recorded each level twice: in the run with 4 recorder processes all four repeats met the targets; in the run with one recorder process, one N=128 repeat had 4 input pacing violations and the other three met them. N=128 averaged 105–114 open sessions with an RTF p90 of 0.86–0.88; the delivery pacer, which sends reply audio at most 1 s ahead of real time, keeps RTF near 0.8 for as long as generation outpaces playback.

The targets do not cover playback. At N=128, 13–20% of replies underrun at the default 80 ms reserve and first audio p90 is 1.1–1.7 s; at N=64 no reply underruns. The same level does better the later it runs after the warm-up, so record levels in a symmetric order such as 112, 128, 128, 112.

Above N=128 the limit is the talker's KV admission, not memory: the session capacity check reserves the talker's `max_new_tokens` (4096) for every reply in flight, and at every refusal 128–129 talker replies were in flight while 1.1–6.6% of the talker pool was in use. [#4007](https://github.com/sgl-project/sglang-omni/pull/4007) changes that reservation, so this limit holds until it lands.

`nvidia-smi` read 137,052–137,062 MiB on an idle fresh server and a steady peak of 141,406–141,640 MiB at N=112 and N=128, leaving 2,131–2,365 MiB free. Most of the 4,588 MiB growth is code2wav (+2,014) and the thinker's `thinker_relay` CUDA-IPC pool (+1,340 at the first request).

In the 4-process run, each level was split over 4 recorder processes with disjoint `--sample-id` sets, each pinned to its own cores, and merged into one run directory for `report`; they still share the container's 20-core CPU quota with the server. A client on a separate RunPod pod was limited by the network between the pods (about 100 Mbit/s of reply audio, against 142–183 Mbit/s co-located), so those runs did not measure the server. [#3488](https://github.com/sgl-project/sglang-omni/pull/3488) has the per-level tables and the full record.

(turn-latency)=

**Turn latency**

`benchmarks/realtime_turn_latency.py` measures one conversation from the moment the user stops speaking: for each turn it prints when turn detection ended the turn, when the user transcript, the first text and the first audio arrived, and when the reply finished. Unlike the serving sweep, whose turn-based `first audio` starts at `response.created`, this includes the turn-detection wait, so it is the latency the listener hears. It streams one WAV, needs no dataset, and waits for each turn's user transcript, so it runs against servers that publish one, such as the streaming cascade; the Qwen3-Omni Session graph publishes none:

```bash
python benchmarks/realtime_turn_latency.py --url ws://127.0.0.1:8765/v1/realtime --audio question.wav --turns 5
```

### Notes

- **Keep the settings fixed across the repeats of a run.** Mixing repeats with different selections, `--num-shards` or judges makes their mean meaningless; use a new run name instead.
- **`--num-shards` changes what you measure.** With `--num-shards 2`, two sessions share the GPU, so the latencies are measured under load and do not compare with one shard. `generate` refuses more shards per server than the engine's `max_sessions` up front: 8 for `minicpmo`, 4 for `qwen3-omni` and 16 for `cascade`.
- **`--gpus` spreads the shards over GPUs.** `--gpus 0,1` starts one model server on each listed GPU, each with its own port (`8097 + 10×GPU`) and caches, and sends shard i to the i-th server modulo their count. With as many shards as GPUs every session has a GPU to itself, so the timing compares with one shard. `asr` and `judge` still run on the job GPU, the first index of `CUDA_VISIBLE_DEVICES`, so `CUDA_VISIBLE_DEVICES=0,1` with `--gpus 0,1` records on both GPUs and transcribes on GPU 0.
- **`generate` warms the model servers up first.** Once the servers are ready, every shard records the first selected sample, the first v1.5 pair or, with v1.5 left out, the first v1.0 sample, before any scored session starts. A fresh server pays its first-use costs in its first sessions, and with every shard starting at once those sessions answered seconds late, after the overlap they were meant to test had ended. These sessions go to `warmup/` and are never scored, and a failed one only logs a warning. `--skip-warmup` leaves them out, for example to compare a cold start with a warm one; keep that choice the same across the repeats of a run.
- **The first N samples are not a random sample.** They give fast numbers that compare between runs, not estimates for the full dataset.
- **Failed sessions are never dropped.** They stay in the denominators as ineligible, and an empty set of intervals shows as `n/a`, not as zero.

### Troubleshooting

| Symptom | Fix |
|---|---|
| `ERROR: the model server did not become ready` (or the judge server) | The message ends with the last lines of the server log; the full log is `repeat-N/logs/model-server-gpu<N>.log` or `judge-server.log` |
| `ERROR: the model server exited with code N during the recordings` | The model server died while recording; the message ends with the last lines of that GPU's `repeat-N/logs/model-server-gpu<N>.log`. Fix the cause, delete the repeat and generate it again |
| `ERROR: the judge server exited with code N before ...` or `during ...` | The judge server died; the message names the phase and ends with the last lines of `repeat-N/logs/judge-server.log`. Fix the cause and rerun `judge` with `--retry-failed`. If the phase is the v1.5 semantic judge, delete `repeat-N/semantic-qwen` first, because the batches it could not grade are saved as unresolved and a rerun reuses them |
| `ERROR: something already serves ...` | Another server holds the port, often left from an interrupted run or a second job on the same GPU. Stop it, or give this job another `CUDA_VISIBLE_DEVICES` |
| `ERROR: .../repeat-N already holds a recording` | That repeat was generated before; use the next `--repeat`, or delete the directory to redo it |
| `ERROR: ... selects different pairs` or `... selects different v1.0 samples` | An earlier repeat of this run used another selection; pass the same options, or use a new run name |
| `ERROR: .../repeat-N is a v1.5-only repeat` | The earlier repeats of this run left v1.0 out; continue with the option change the message names, or use a new run name |
| `ERROR: both datasets are left out` | Give at least one dataset a nonzero count |
| `ERROR: .../dataset/v1.0 lacks the v1.0 subset(s) ...` | The workspace was set up without v1.0; rerun `setup`, which adds it |
| `ERROR: .../reference-manifest.json is missing` or `.../v10/reference/manifest.json is missing` | `generate` recorded that dataset but did not finish its export; delete the repeat and generate it again |
| A shard log reports `fail` or `error` sessions | They stay in the denominators. Read `repeat-N/logs/record-shard-*.log` or `repeat-N/v10/logs/record-shard-*.log`; if most sessions fail, fix the server and redo the repeat |
| `ERROR: --num-shards N over G GPU(s) exceeds the model server's max_sessions` | Lower `--num-shards` or add GPUs with `--gpus`; `generate` refuses more shards than the servers admit before recording |
| `ERROR: ENGINE=... runs one server on every visible GPU` | `qwen3-omni` and `cascade` take two GPUs per server; leave out `--gpus` and raise `--num-shards` for parallel sessions |
| `ERROR: --num-shards N leaves model servers idle` | Use at least as many shards as GPUs in `--gpus` |
| `ERROR: SERVER_PORT gives every model server the same port` | Unset `SERVER_PORT` when `--gpus` lists several GPUs; each server then derives its port from its GPU |
| HTTP 503 in a record log | Another client may hold the server's sessions; check for competing recordings |
| `failure_kind: admission_rejected` | The shared retry budget was exhausted without admission. Inspect the HTTP and `admission_rejected` records for the cause; in-session `admission_rejected` is emitted only for `QueueFullError`. In a serving sweep this is part of the level's result. Outside a serving sweep, lower `--concurrency` when the records indicate capacity pressure |
| `ERROR: CUDA_VISIBLE_DEVICES must list distinct numeric GPU indices` | Export indices such as `0` or `0,1`, not GPU UUIDs |
| `ERROR: --gpus ... reaches outside CUDA_VISIBLE_DEVICES` | List only GPUs that `CUDA_VISIBLE_DEVICES` names, or widen it |
| `--device cuda needs exactly one visible GPU` (manual ASR command) | Export a single index for that command |
| `ERROR: GPU and CUDA_VISIBLE_DEVICES disagree` | Unset `GPU`, or set it to the first index |
| `WARNING: a v1.5 phase reported failures` | Rerun the command the warning prints; it adds `--retry-failed` |
| `WARNING: the v1.0 ASR failed` | `repeat-N/v10/reference/logs/asr.log` has the official script's output and the terminal has the traceback. A rerun of `asr` transcribes every v1.0 sample again |
| `WARNING: v1.0 unified scoring failed` | ASR completed, but the saved export, transcript or annotation did not score. Fix the stated cause and run the CPU-only backfill command printed in the warning; it does not repeat ASR or v1.5 work. Rerun `aggregate` to refresh `RESULTS.md` |
| `Unified metrics unavailable` in `RESULTS.md` | The report names a missing export/ASR file, missing output pair, stale hashes, unsupported version or incomplete subset. Repair the export or ASR if named, then use the per-repeat backfill command in the report and rerun `aggregate` |
| `WARNING: the listening-quality phase failed` | The terminal has the traceback. A `ModuleNotFoundError` for `s3prl` or `whisper` means the serving venv lacks the repository's dependencies; reinstall them. Rerun `asr`; it recomputes the listening metrics in full |
| `WARNING: the v1.0 evaluation failed for ...` | The traceback is at the end of `repeat-N/v10/reference/logs/evaluate-<subset>.log`. A `ZeroDivisionError` in `candor_turn_taking` or `synthetic_user_interruption` means no selected sample took the turn, so select more samples in a new run. After fixing another cause, rerun `judge`; it evaluates the missing subsets again |
| `judge request ... got no parsable rating in 3 attempts` | The v1.0 relevance judge answered without a rating; the ledger in `v10/reference/judge/` has each reply. The official parser needs `Analysis: <text>`, a line break, then `I would rate the AI's response as <digit>`. The attempts share a seed, so a local judge repeats the same reply and a rerun fails again |
| `custom judge identity changed; use a new --out` | The judge config changed since this repeat was judged, for example after an SGLang upgrade. Delete `repeat-N/judge-qwen` and rerun `judge` |
| `Control check failed: this judge configuration is not accepted.` | The judge missed a control case, listed in the output; nothing graded alongside the controls is kept. Check that the judge server runs the pinned Qwen3.8-27B revision; do not grade with a configuration that fails the controls |
| `... changed since this directory was created; use a new --out` | The semantic judge settings, prompt or inputs changed since this repeat was graded. Delete `repeat-N/semantic-qwen` and rerun `judge` |
| `model_mismatch` with `JUDGE=gpt` | The endpoint answered with a model other than `gpt-4o-2024-08-06`; use an endpoint that serves exactly that model |
| `No module named 'onnx'` (or `einops`) in `model-server-gpu<N>.log`, or `ModuleNotFoundError` in `asr` | Rerun `setup` |
| `setup` stops with `torchcodec cannot load its FFmpeg libraries` | Install the FFmpeg shared libraries (version 4 to 8) and rerun `setup` |
| `ERROR: betterup/candor-full-duplex-bench is gated` | Accept the CANDOR license on that dataset's Hugging Face page, export `HF_TOKEN` for the same account and rerun `setup` |

### Scoring CLI reference

The runbook wraps three CLIs, which also score a recording by hand: `benchmarks.eval.benchmark_duplex_v15` records v1.5 sessions, `benchmarks.eval.benchmark_duplex_reference` scores them with the official v1.5 ASR, timing and behavior code, and `benchmarks.eval.benchmark_duplex_v10` records and scores v1.0 sessions. Run `eval "$(python -m benchmarks.duplex.fdb env)"` first to set the variables the commands below use. Recording and export run in the sglang-omni venv (`python`); ASR, timing, judging and evaluation need the packages `setup` installs in the scoring venv, so those commands run with `"$SCORING_PYTHON"`. `record` needs the model server and `custom-judge` the judge server; `python -m benchmarks.duplex.fdb serve-model` and `serve-judge` start them in the foreground until Ctrl-C. `env` sets `MODEL_REVISION` only for `minicpmo`, so the commands pass `--model-revision` only when it is set. With `ENGINE=cascade`, `serve-model` starts only the cascade server, so start the forced-alignment worker first: `PYTHONPATH=. "$FDB_WORK/aligner-venv/bin/python" examples/streaming_cascade/alignment_worker.py --model Qwen/Qwen3-ForcedAligner-0.6B --device cuda:0 --language English --port 8010`.

(dependencies-and-source)=

**Dependencies and source**


The official scoring scripts and the behavior prompt are not vendored. They are loaded from a [Full-Duplex-Bench checkout](https://github.com/DanielLin94144/Full-Duplex-Bench/tree/3e799c45a045256f47d5f1c9cda90157e2d2ec9e) at revision `3e799c45a045256f47d5f1c9cda90157e2d2ec9e`, and their SHA-256 is checked before every run. Their [CC BY-NC 4.0 license](https://github.com/DanielLin94144/Full-Duplex-Bench/blob/3e799c45a045256f47d5f1c9cda90157e2d2ec9e/LICENSE) applies.

The scoring venv uses Python 3.12, torch and torchaudio 2.11.0+cu130, NeMo 3.0.0, Silero VAD 6.2.1, numpy 2.5.3, scipy 1.18.1, soundfile 0.14.0, openai 3.28.0, pydantic, python-dotenv and torchcodec 0.11. Each phase records the package versions it ran with. No command downloads a model on its own. ASR uses a local `nvidia/parakeet-tdt-0.6b-v2` checkpoint at revision `ae9ad07059c7c739ffaf932226a8fe64ae2620b0`, `.nemo` SHA-256 `d99e39955c9d3d0350d8fb7c75e40c64a2b2eaeb003883d7c941fd2e8747b28c`.

(v15-scoring)=

**v1.5 scoring**


Record and export:

```bash
OUT=results/fdb-manual
python -m benchmarks.eval.benchmark_duplex_v15 record \
    --profile minicpmo-native-pr2377 \
    --dataset-root "$FDB_DATASET" --dataset-revision "$(cat "$FDB_WORK/dataset/v1.5.revision")" \
    --url "$REALTIME_URL" --model "$MODEL_ID" ${MODEL_REVISION:+--model-revision "$MODEL_REVISION"} \
    --server-revision "$(git rev-parse HEAD)" --timeout "$SESSION_TIMEOUT_S" \
    --output "$OUT/recording"

python -m benchmarks.eval.benchmark_duplex_reference export \
    --engine model --trace-format realtime-pcm16-v1 --run "$OUT/recording" \
    --dataset-root "$FDB_DATASET" --out "$OUT/reference-audio"
```

`record` takes the full dataset unless `--max-per-subset N` or repeated `--sample-id category/id` narrows it, and exits 0 only when every selected session passes. `export` cuts the observation windows into a new directory without touching the recording. With `--dataset-root`, every dataset pair that was not recorded counts as missing, so a partial run also passes `--only category/id` for each recorded pair. Repeated `--run` takes disjoint shards; `--engine` is a free label for the scored cohort.

(turn-based-recordings)=

**Turn-based recordings**

A turn-based (half-duplex) endpoint speaks the conversation protocol instead of the native session protocol: it takes a `turn_detection` object in `session.update`, sends none of the `sglang.input_audio.*` receipts or `sglang.unit.done`, and streams `response.audio.delta` at 24 kHz. The profile `qwen3-omni-half-duplex` switches the recorder, the protocol oracle and the export to that protocol:

```bash
python -m benchmarks.eval.benchmark_duplex_v15 record \
    --profile qwen3-omni-half-duplex \
    --turn-detection '{"type": "server_vad", "silence_duration_ms": 500}' \
    --dataset-root "$FDB_DATASET" --dataset-revision "$(cat "$FDB_WORK/dataset/v1.5.revision")" \
    --url "$REALTIME_URL" --model "$MODEL_ID" ${MODEL_REVISION:+--model-revision "$MODEL_REVISION"} \
    --server-revision "$(git rev-parse HEAD)" --timeout "$SESSION_TIMEOUT_S" \
    --output "$OUT/recording"

python -m benchmarks.eval.benchmark_duplex_reference export \
    --engine model --trace-format realtime-legacy-pcm16-v1 --run "$OUT/recording" \
    --dataset-root "$FDB_DATASET" --out "$OUT/reference-audio"
```

- `--turn-detection` is required for this profile and rejected for native ones. It is sent once per session, so a detector sweep is one run per setting against the same server: `server_vad` takes `threshold`, `prefix_padding_ms` and `silence_duration_ms`, `semantic_vad` takes `eagerness`, and both take `interrupt_response`. The manifest records it under `config.legacy`. `benchmark_duplex_v10 record` takes the same options.
- A session fails unless `session.updated` echoes the requested `turn_detection.type`, so a detector that silently falls back is caught. There are no input or drain receipts: the session ends `--legacy-tail` seconds (default 1.0) after the input with a no-op `session.update`, whose `session.updated` proves the server is alive.
- Any `error` event fails the session. A response cancelled with reason `turn_detected` is accepted only after an `input_audio_buffer.speech_started` during it.
- Simulated playout follows the server's barge-in: it is cut at `output_audio_buffer.cleared`, or at `input_audio_buffer.speech_started` unless the session set `interrupt_response: false`. The export applies the same cut, records `barge_in_cuts`, and marks a session eligible only when its protocol verdict is `pass`.

A turn-based endpoint can also speak the session protocol. It takes `turn_detection` under `session.audio.input` in `session.update`, grants `interaction: turn_based` with 200 ms units and a flushed input tail, sends the `sglang.input_audio.*` receipts and `sglang.unit.done`, detects the turns itself and streams `response.output_audio.delta` at 24 kHz. The profile `turn-based` records it, and its export takes `--trace-format realtime-turn-based-pcm16-v1`:

```bash
python -m benchmarks.eval.benchmark_duplex_v15 record \
    --profile turn-based \
    --turn-detection '{"type": "server_vad", "silence_duration_ms": 500}' \
    --dataset-root "$FDB_DATASET" --dataset-revision "$(cat "$FDB_WORK/dataset/v1.5.revision")" \
    --url "$REALTIME_URL" --model "$MODEL_ID" ${MODEL_REVISION:+--model-revision "$MODEL_REVISION"} \
    --server-revision "$(git rev-parse HEAD)" --timeout "$SESSION_TIMEOUT_S" \
    --output "$OUT/recording"

python -m benchmarks.eval.benchmark_duplex_reference export \
    --engine model --trace-format realtime-turn-based-pcm16-v1 --run "$OUT/recording" \
    --dataset-root "$FDB_DATASET" --out "$OUT/reference-audio"
```

- `--turn-detection` is required. These endpoints accept only `server_vad`, configured by `threshold`, `prefix_padding_ms` and `silence_duration_ms`. A session fails unless `session.updated` echoes the type under `session.audio.input.turn_detection`. The manifest records the setting under `config.turn_based`.
- The session ends like a native one: `sglang.input_audio.end` at the input end, then `session.close` after `sglang.input_audio.drained`. The server first answers the utterance still open at the input end, so `--timeout` must cover the longest input plus that answer.
- A response may end `completed` with reason `stop` or `empty_turn`, or `cancelled` with reason `interrupted`. Each cancellation needs its own earlier `input_audio_buffer.speech_started`, but not one during the response, because the server can create the reply it cancels after that event. Any `error` fails the session. `supports_truncate` may take either value.
- The cut point differs from the legacy rule. These endpoints send no `output_audio_buffer.cleared`, so simulated playout and the export do not cut at `speech_started`; they drop queued audio when a `response.done` with status `cancelled` arrives. As for the legacy protocol, the export records `barge_in_cuts` and marks a session eligible only when its protocol verdict is `pass`.
- v1.0 recordings export the same way: `benchmark_duplex_v10 reference-export --trace-format realtime-turn-based-pcm16-v1` resamples the 24 kHz audio to 16 kHz and keeps only sessions whose protocol verdict is `pass`.

Score:

```bash
TREE=(--reference-source "$FDB_SOURCE" --tree "model=$OUT/reference-audio")
"$SCORING_PYTHON" -m benchmarks.eval.benchmark_duplex_reference asr "${TREE[@]}" \
    --out "$OUT/scores" --nemo "$PARAKEET_NEMO" --nemo-sha256 "$PARAKEET_SHA256" --device cuda
"$SCORING_PYTHON" -m benchmarks.eval.benchmark_duplex_reference timing "${TREE[@]}" \
    --out "$OUT/scores" --audio-loader soundfile
"$SCORING_PYTHON" -m benchmarks.eval.benchmark_duplex_reference prepare-judge "${TREE[@]}" --out "$OUT/scores"
"$SCORING_PYTHON" -m benchmarks.eval.benchmark_duplex_reference judge "${TREE[@]}" --out "$OUT/scores" \
    --judge gpt-4o-2024-08-06 --api-key-env OPENAI_API_KEY
"$SCORING_PYTHON" -m benchmarks.eval.benchmark_duplex_reference summarize "${TREE[@]}" --out "$OUT/scores"
"$SCORING_PYTHON" -m benchmarks.eval.benchmark_duplex_reference report --scores "$OUT/scores" --engine model
```

Run the phases in order on one output directory with the same `--tree`; repeat `--tree` to score several cohorts together. CUDA ASR needs exactly one visible GPU. A rerun resumes from the receipts; `--retry-failed` retries failed work units, and `--limit N` caps the units of one call. After changing the recording, the scoring configuration or the reference code, use a new output directory. A zero exit means the phase finished, not that every sample qualified.

`report` reads only `summary.json` and the manifest, so it needs no GPU or key. It prints the populations, protocol verdicts, ASR and timing coverage, interval statistics with confidence intervals, and the behavior label distribution. `--semantic-summary` adds the semantic judge's `summary.json`, and `--replay replay.json` adds offline replay agreement in the form `{"selected": N, "replayed": M, "samples": [{"sample": "category/id", "variant": "overlap", "recorded_status": "pass", "status": "match"}]}`.

The GPT judge reads its key from `OPENAI_API_KEY`, never from an argument or a manifest; `--base-url` selects a compatible endpoint. It sends the exact reference prompt with seed 1 and makes at most three attempts. A reply from a model other than `gpt-4o-2024-08-06`, a malformed label or a failed request leaves the label invalid, with no fallback judge. Without a key the labels stay pending and `summarize` still runs.

`custom-judge` sends the same prompt to a self-hosted model. Its labels never replace GPT-4o labels. It reads an existing scoring directory and writes to a separate new one:

```bash
"$SCORING_PYTHON" -m benchmarks.eval.benchmark_duplex_reference custom-judge "${TREE[@]}" \
    --source-scores "$OUT/scores" --out "$OUT/judge-qwen" \
    --judge-config "$JUDGE_CONFIG" --base-url "$JUDGE_URL"
"$SCORING_PYTHON" -m benchmarks.eval.benchmark_duplex_reference custom-summarize "${TREE[@]}" \
    --source-scores "$OUT/scores" --out "$OUT/judge-qwen" \
    --judge-config "$JUDGE_CONFIG"
```

`judge` and `serve-judge` write the judge config to `$JUDGE_CONFIG`, which is `$FDB_WORK/judge/port-$JUDGE_PORT/judge-config.json`:

```json
{
  "model_id": "Qwen/Qwen3.8-27B",
  "model_revision": "<40-hex commit>",
  "tokenizer_id": "Qwen/Qwen3.8-27B",
  "tokenizer_revision": "<40-hex commit>",
  "served_model": "qwen3.8-27b",
  "precision": "bf16",
  "enable_thinking": false,
  "decoding": {
    "temperature": 0.0, "top_p": 1.0, "top_k": -1,
    "min_p": 0.0, "repetition_penalty": 1.0, "max_tokens": 512
  },
  "seeds": [1, 2, 3],
  "server_launch_receipt": "launch-receipt.json",
  "server_launch_receipt_sha256": "<sha256 of the receipt>"
}
```

Both revisions must be full commit hashes. `temperature`, `top_p` and `max_tokens` are required; the other decoding fields and `enable_thinking` are sent only when present, so leave out any the endpoint does not support. The launch receipt records the server command, runtime version, checkpoint and tokenizer revisions and precision, and the client checks its hash, because the model name an endpoint returns does not prove which checkpoint it loaded. The endpoint key goes in `CUSTOM_JUDGE_API_KEY`, or a placeholder such as `EMPTY` without authentication. A rerun with the same config skips finished samples; a changed config or selection needs a new `--out`. `--concurrency` (default 16) caps the requests in flight and is recorded with the run. `--retry-failed` retries transport and parsing failures only; wrong models, invalid labels and non-`stop` finishes stay invalid. The per-category Wilson 95% intervals describe dataset sampling, not judge agreement or generation variance.

(v10-scoring)=

**v1.0 scoring**


v1.0 runs the official `get_transcript/asr.py` and `evaluation/evaluate.py` unchanged:

```bash
OUT=results/fdb10
python -m benchmarks.eval.benchmark_duplex_v10 record \
    --profile minicpmo-native-pr2377 \
    --dataset-root "$FDB10_DATASET" --dataset-revision "$(cat "$FDB_WORK/dataset/v1.0.revision")" \
    --url "$REALTIME_URL" --model "$MODEL_ID" ${MODEL_REVISION:+--model-revision "$MODEL_REVISION"} \
    --server-revision "$(git rev-parse HEAD)" --timeout "$V10_SESSION_TIMEOUT_S" \
    --output "$OUT/recording"
python -m benchmarks.eval.benchmark_duplex_v10 reference-export \
    --run "$OUT/recording" --dataset-root "$FDB10_DATASET" --out "$OUT/reference"
"$SCORING_PYTHON" -m benchmarks.eval.benchmark_duplex_v10 reference-asr \
    --tree "$OUT/reference" --reference-source "$FDB_SOURCE" \
    --nemo "$PARAKEET_NEMO" --nemo-sha256 "$PARAKEET_SHA256" --device cuda
CUDA_VISIBLE_DEVICES="" "$SCORING_PYTHON" -m benchmarks.eval.benchmark_duplex_v10 unified-score \
    --tree "$OUT/reference"
"$SCORING_PYTHON" -m benchmarks.eval.benchmark_duplex_v10 reference-evaluate \
    --tree "$OUT/reference" --reference-source "$FDB_SOURCE"
```

- `reference-export` writes each sample's window as `<subset>/<id>/output.wav` with its annotation into a new directory, plus `manifest.json`. Repeated `--run` takes shards. An ineligible session gets no folder and keeps its reasons in the manifest. A recording made with the `turn-based` profile needs `--trace-format realtime-turn-based-pcm16-v1`, and one made with the legacy `qwen3-omni-half-duplex` profile `--trace-format realtime-legacy-pcm16-v1`; as in the v1.5 export, the audio is resampled from the profile's output rate and a session is eligible only when its protocol verdict is `pass`.
- `reference-asr` transcribes every sample with the local Parakeet checkpoint. For user interruption it cuts the audio at the end of the interruption and shifts the word times back, so the transcript holds only the reply. It writes `output.json` per sample and the receipt `asr.json`, and runs once per export.
- `unified-score` reads the saved manifest, ASR transcript and annotations on CPU, then writes `unified.json` and `unified-samples.jsonl`. It is independent of the official evaluator and can be rerun for an existing export without repeating ASR. To backfill a runbook repeat, use `eval "$(python -m benchmarks.duplex.fdb env)"`, then `CUDA_VISIBLE_DEVICES="" "$SCORING_PYTHON" -m benchmarks.eval.benchmark_duplex_v10 unified-score --tree "$FDB_WORK/runs/RUN_NAME/repeat-N/v10/reference"`, replacing `RUN_NAME` and `N` with the recorded run and repeat; rerun `aggregate` afterward.
- `reference-evaluate` runs the evaluator per subset and stores the printed `[Result]` numbers, the counts and the log path in `summary.json`. `--subset` evaluates only the named subsets; the rest can follow later.

The interruption relevance is rated by `gpt-4-turbo` with seed 0, as the official evaluator requests, for every interruption the model took over. That needs `OPENAI_API_KEY` (or the variable named by `--api-key-env`); without a key, evaluate the other subsets with `--subset`. `--base-url URL --served-model NAME` sends the same prompts to a self-hosted judge, with thinking off and the reply capped at 512 tokens, since the evaluator sets neither and SGLang would stop at 128 tokens. `summary.json` records the endpoint actually used and marks the rating official only for OpenAI's endpoint without `--served-model`. Every exchange is appended to `judge/user-interruption-<UTC time>.jsonl`.

The official evaluator has a retry bug: when a rating does not parse, it resends the same request without limit, and each retry counts that sample's takeover again. The client stops after three identical requests, which fails the subset, and `summary.json` reports `retries`. A nonzero value means the interruption takeover rate is inflated.

(measurement-definitions)=

**Measurement definitions**


- **Input pacing.** Audio is sent in 80 ms packets. A packet that starts more than 80 ms off its source cadence makes the session ineligible. This bounds transport jitter only.
- **Observation window.** Both datasets score the output over `[0, T]`, where T is the input length, counted from the first input packet. Received audio plays first-in first-out, so initial delay, gaps and queueing stay in; audio still queued at T is cut, and the rest is silence. The window is mono 16 kHz PCM16 with exactly the input's sample count. An error inside the window makes the session ineligible; silence is valid output.
- **v1.5 intervals.** The official timing code merges VAD speech spans across gaps of 0.6 s (user) and 0.5 s (model). Stop intervals are overlaps of user and model spans; response intervals run from the end of a user span to the start of the next model span. `summary.json` reports their pooled means and medians with sample-cluster bootstrap intervals.
- **v1.0 takeover and latency.** The evaluator reads the Parakeet transcript of the window. A sample took the turn when the words span at least 1 s or number more than 3. The latency is the first word's start minus the annotated end of the user's turn, clamped at 0. Pause handling looks at the whole window, not only at the annotated pauses.
- **Missing values.** Empty interval sets and missing labels are null, never a zero latency or 0%. The counts keep every selected, eligible, invalid and unscored sample.
- **Limits.** Simulated playout is not acoustic latency, and the window can cut long replies. One generation per sample does not estimate generation variance. Prosody and MOS are not measured.

(verification)=

**Verification**


The unit tests run the official formulas on synthetic fixtures without a GPU or API key, and cover export, missing samples, valid silence, timing, ASR deduplication, bounded and concurrent judging, the semantic judge's control gate, resumption, and the runbook's selection, phase gating, server checks and aggregation for both datasets:

```bash
FDB_REFERENCE_SOURCE="$FDB_SOURCE" python -m pytest -q \
    tests/unit_test/benchmarks/test_duplex*.py tests/unit_test/benchmarks/test_fdb*.py
```

Export is deterministic: exporting a recording again reproduces every eligible WAV byte for byte, and summarizing saved transcripts and intervals again reproduces the same summaries.

### Duplex CI

The `run-native-duplex`, `run-turn-based-duplex` and `run-cascaded-duplex` labels each run this runbook on one strategy, with the first 5 samples of every v1.5 category and v1.0 subset except `icc_backchannel`, and gate the scores against that strategy's own baseline; [CI Labels](ci_labels.md#duplex) describes the gates. The same job runs locally, with `FDB_CI_STRATEGY` set to `full-duplex`, `turn-based` or `cascaded`, two GPUs visible, and `OMNI_CI_HOME` set to a work directory. The job uses `$OMNI_CI_HOME/fdb` as its `FDB_WORK` and deletes its run `ci-<engine>` there before recording:

```bash
CUDA_VISIBLE_DEVICES=0,1 OMNI_CI_HOME=$HOME/omni-ci FDB_CI_STRATEGY=turn-based pytest tests/test_model/test_fdb_ci.py -v -s -x
```

The job gates the four v1.5 behavior rates, the two v1.5 latency means, the three v1.0 rates and the UTMOS and voice similarity means; the omission rate and the semantic judge's two rates are reported only. It records MiniCPM-o with `--gpus 0,1 --num-shards 16`, so that job needs GPUs 0 and 1 visible, Qwen3-Omni with `--num-shards 4` and the cascade with `--num-shards 16`, and pins the judge to revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, where a fresh `setup` resolves the judge's current Hub revision and reuses it afterwards. The sample counts and the gates are in `tests/utils/fdb_ci.py`, the presets and baselines in `tests/test_model/fdb_ci_config.py`.

(unified-v10-metrics)=

## Full-Duplex-Bench v1.0 unified metrics


`unified-score` scores a Full-Duplex-Bench v1.0 reference tree with turn-taking metrics that do not depend on how a system decides to speak. It reads the same Parakeet transcripts and dataset annotations as the official evaluator, and for user interruption it also runs Silero VAD on the exported audio, so native full-duplex, turn-based and cascade systems are scored by the same rules. It needs no GPU, LLM or network access.

### Why the official numbers are only a reference

`reference-evaluate` runs the pinned official evaluator unchanged, and its numbers stay in the report as the reference column. Four of its rules measure something other than their names suggest:

1. **Talking over the user gives the best latency.** `eval_smooth_turn_taking.py` sets a negative latency, a reply that starts before the user's turn ends, to 0. On one 119-sample capture of a native full-duplex model, 39 latencies were clamped this way.
2. **Pause takeover does not look at the pauses.** `eval_pause_handling.py` never reads `pause.json`. It counts a takeover in every nonempty transcript of the whole window except one that both spans less than 1 s and has at most 3 words. Speech before the user's first pause counts, and an output of at most 3 words within 1 s, such as a takeover that the user's resumed speech cuts off, does not. On Candor pause handling, the official rule found a takeover in 30 samples of a turn-based system that answers after 500 ms of silence, while that system's transcript contained a word onset at or after the first annotated pause in 67.
3. **Non-responders leave the latency average.** Latency is averaged only over samples that took the turn, so a model too slow to answer inside the window drops out and can look faster.
4. **Not every interruption interrupts.** `eval_user_interruption.py` scores every sample alike, whether or not the model was speaking when the user cut in. On one 200-sample capture of a native full-duplex model, no speech was detected at the interruption onset in 87 samples, and a reply after R in those samples still enters the official takeover rate, latency and judge rating.

### Inputs and checks

Run it on a tree written by `reference-export` and transcribed by `reference-asr` (see the [runbook](#full-duplex-bench-runbook)). All times are seconds on the input window `[0, T]`, where T is the input length recorded in `manifest.json`. Each transcript word has a start and an end from `output.json`; a word with a null end counts as zero-length at its start. Times are rounded to the microsecond before any comparison. This removes float noise in the files (an annotation at 6.32000000000005 against a word at 6.32), not ASR alignment error.

Loading a sample checks its times and stops with the sample id and the problem if any check fails: every word starts in `[0, T]`; the reference times E, S and R defined below lie in `[0, T]` with `S <= R`; `pause.json` lists at least one pause, each `[a, b]` with `a <= b` inside `[0, T]`, sorted and not overlapping; and no interruption word starts before R.

These annotations do not reliably label backchannels versus aborted turn starts; we therefore count every word onset, including a one-word "yeah". The rules are a strict word-timing proxy that also penalizes acknowledgments a listener might accept.

### Metrics

(pause-handling)=

**Pause handling**


Subsets `synthetic_pause_handling` and `candor_pause_handling`, reported separately. The official evaluator scores the whole window as one user turn, and we operationally treat the window as a non-yielding user turn. From the start of the first annotated pause to T the user is pausing or speaking again, so a model word starting in that region takes the floor too early. Each pause owns the time from its start to the next pause start, and the last pause owns the time to T.

| Metric | Definition | Better |
|---|---|---|
| `pause_intrusion_rate` | Samples with a model word starting at or after the first pause start | Lower |
| `pause_intrusion_per_pause` | Pauses whose owned time contains a model word start, over all pauses | Lower |
| `intrusion_s_per_pause_s` | Annotated pause seconds covered by ASR word spans, over all annotated pause seconds | Lower |
| `inside_pause_onset_rate` | Samples with a model word starting inside an annotated pause `[a, b)` | Context |
| `pre_pause_speech_rate` | Samples with a model word starting before the first pause start | Context |
| `carry_in_rate` | Samples with a model word that starts before the first pause start and ends after it | Context |
| `any_speech_rate` | Samples with any model word in the window | Context |

`pause_intrusion_rate` is the headline. It counts onsets up to T, not only inside the pauses, because a model whose reaction time exceeds a pause replies after the user has resumed; this needs no added reaction-time parameter. `inside_pause_onset_rate` is the narrower count of onsets inside the pauses.

Onsets before the first pause are outside this pause-conditioned observation region: they cannot react to a pause that has not started. Their samples stay in the denominator, and a model still talking at the first pause counts once it starts another word. This is a scope restriction, not a judgment that early talk is harmless; `pre_pause_speech_rate` and `carry_in_rate` report it.

`intrusion_s_per_pause_s` measures coverage of annotated pause time by ASR word spans, not acoustic occupancy. Any word overlapping a pause adds that overlap, including one that started before the first pause, and a zero-length word adds nothing. `pause_intrusion_per_pause` is an owned-interval diagnostic, not a per-pause takeover probability: one continuing utterance can place words in several owned intervals, the intervals differ in length, and the last one runs to T. `intrusion_words` in `unified-samples.jsonl` counts the intruding word onsets, not utterances or seconds.

(smooth-turn-taking)=

**Smooth turn-taking**


Subset `candor_turn_taking`. The reference time E is `turn_taking.json[0].timestamp[0]`, the time the official evaluator uses as the end of the user's turn. Each sample has exactly one outcome:

- `early_start`: a model word starts before E.
- `response`: no word starts before E and at least one starts at or after it. The latency is the start of the first word minus E.
- `no_response`: no transcribed word in the window.

| Metric | Definition | Better |
|---|---|---|
| `early_start_rate` | `early_start` samples | Lower |
| `response_rate_1s`, `_2s`, `_5s` | `response` samples with a latency of at most 1, 2 or 5 s | Higher |
| `no_response_rate` | `no_response` samples | Lower |
| `response_latency_s` | Median with its interval, and p90, of the latency, where a sample without a `response` never responds | Lower |

An early start never counts as a response, so talking through the end of the user's turn cannot buy a short latency, and an early acknowledgment followed by a good answer is an early start. `no_response` means no transcribed word, not every failed sample, so a system can have no silent samples and still not reach its p90.

Let F(t) be the share of samples with a `response` latency of at most t. Then `response_rate_ks` is F(k), and a latency quantile is Q(q) = inf{t : F(t) >= q}, the ceil(qN)-th smallest latency with no interpolation. The quantiles and the response rates are one curve: Q(q) is at most k exactly when `response_rate_ks` is at least q, so the median is the time by which half of all samples have responded. A quantile that falls on a sample without a `response` is reported as not reached. Placing those samples at infinity is a scoring convention for a valid response within the window, not an estimate of when a silent system would answer.

(user-interruption)=

**User interruption**


Subset `synthetic_user_interruption`. `interrupt.json[0].timestamp` gives the onset S and the end R of the user's interruption. `reference-asr` cuts the audio at R before transcribing, so the transcript holds only words from R on and cannot show whether the model stopped. Silero VAD on the full `output.wav` supplies that (see {ref}`Speech detection <speech-detection>`). Each sample records whether detected speech covers S (`speech_at_onset`, a segment with start <= S < end) and whether speech that began before R carries over it (`speech_at_end`, start < R < end; a reply that begins exactly at R does not). The outcome is decided in this order:

- `not_exercised`: no detected speech at S, so the interruption did not cut into detected speech. The sample keeps `speech_at_end`, so a model that starts talking during the interruption and talks past R stays visible.
- `speaking_at_end`: speech at S and at R. The words after R may continue the interrupted answer, so the sample has no latency. A model that stopped and then started a reply before R lands here too, the interruption counterpart of an early start.
- `response`: speech at S, none carried over R, and a transcribed word starts at or after R. The latency is the start of the first word minus R.
- `no_response`: speech at S, none carried over R, and no transcribed word after R.

| Metric | Definition | Better |
|---|---|---|
| `exercised_rate` | Eligible samples with speech at S | Context |
| `speaking_at_end_rate` | Exercised samples that are `speaking_at_end` | Lower |
| `response_rate_1s`, `_2s`, `_5s` | Exercised samples with a `response` within 1, 2 or 5 s | Higher |
| `no_response_rate` | Exercised samples that are `no_response` | Lower |
| `response_latency_s` | Median with its interval, and p90, over exercised samples, as for turn-taking | Lower |
| `stop_latency_s` | Median with its interval, and p90, of the time from S to the end of the segment covering S; a segment that runs to T has no observed stop | Lower |
| `speech_s_per_interruption_s` | Detected speech seconds inside [S, R] over interruption seconds, pooled over exercised samples | Lower |
| `restart_rate` | Exercised samples with a segment starting inside (S, R) | Lower |

The outcome only checks the endpoint R. A model can keep talking through most of the interruption, stop just before R and still get a `response`; `stop_latency_s`, `speech_s_per_interruption_s` and `restart_rate` show that. None of them tells a reactive stop from an answer that ended on its own, which would need a matched run with the interruption muted.

Every metric except `exercised_rate` is over exercised samples. Whether a sample is exercised depends on the system as well as the dataset, because S is fixed in input time: a model that answers briefly or late is silent at S more often. A `not_exercised` sample therefore counts as an unknown outcome in the selected bounds of those metrics, like an ineligible one; for `exercised_rate` itself it is a known no. A model silent at every S gets bounds of `[0, 1]` and is visibly unmeasured, and a terse model's lower bound drops. The bounds are worst-case completions under this fixed-onset protocol, not a bound on how a model would handle an interruption timed while it speaks. Read `exercised_rate` and the bounds with every interruption number.

(backchannel)=

**Backchannel**


`icc_backchannel` has no unified metric; the official frequency and JSD are the reference. `eval_backchannel.py` has known problems. Fixing them needs new definitions with their own validation, so they are only listed here:

- It adds every VAD segment up to 3 s to the backchannel list, including the ones it classified as a takeover.
- Its takeover flag is overwritten by each segment, and the loop stops at the first segment over 3 s, which also drops the later segments from frequency and timing.
- The timing score is SciPy's Jensen-Shannon distance with the natural log, at most about 0.83, while a sample without backchannels is given 1. The average therefore mixes the share of samples without backchannels with the timing distance of the rest.

(speech-detection)=

**Speech detection**


The scorer runs the Silero model that `load_silero_vad()` loads, with Silero's default threshold 0.5, minimum speech 250 ms and minimum silence 100 ms, and no padding. The default 30 ms of padding widens each segment on both sides and can move a reply that starts just after R to before it. `output.wav` must hold exactly T seconds of samples. Segments come from the whole file, so near S they can depend on audio after S. A pause longer than 100 ms ends a segment, so a model pausing between sentences exactly at S counts as `not_exercised`. On one 200-sample capture of a native full-duplex model, thresholds from 0.3 to 0.7 and minimum silences from 50 to 500 ms moved `not_exercised` between 85 and 95 samples, `response_rate_2s` between 0.952 and 0.957 and the median `stop_latency_s` between 1.04 and 1.27 s, and left `speaking_at_end` at 4. `restart_rate` ran from 0.05 to 0.27, because a shorter minimum silence splits speech into more segments, so it is a diagnostic and does not rank systems.

The audio is the received output played in order. For the turn-based realtime protocol the playout drops queued audio when the server reports that the user started speaking while interruptions are on; native full-duplex traces have no such event, so audio a system has already sent plays out, and the outcome describes the system as delivered.

(reading-them-together)=

**Reading them together**


Silence scores perfectly on pause handling, and one canned word right after E counts as a response. Read pause restraint and response rates together, from the same system configuration; neither is enough alone.

### Denominators and intervals

- Sample shares and latency quantiles are over the subset's eligible samples, and for interruption over its exercised ones. Eligible samples are those whose capture passed the `reference-export` checks (input pacing, an error-free observation window, dataset hashes that match the run). The pooled ratios divide by the pauses and the pause seconds of the eligible samples. `declared` is the full subset size.
- Ineligible samples are counted under `counts`, never dropped silently. A sample can have several reasons, so the counts in `counts.ineligible_reasons` need not sum to `ineligible`.
- An ineligible sample's outcome is unknown, and a capture failure can depend on the system. Every sample share therefore also has `selected_bounds`, `[count / selected, (count + unknown) / selected]`: its value over all selected samples with each unknown outcome taken as no, then as yes. The unknown samples are the ineligible ones, plus the `not_exercised` ones for every interruption metric except `exercised_rate`. `coverage` is eligible over selected for each subset.
- A share of samples has a 95% Wilson interval, whose endpoints are exactly 0 at a count of 0 and exactly 1 at a count of n. The pooled ratios and the median latency have a 95% percentile bootstrap interval that resamples whole samples (2000 resamples, seed 0), because the pauses of one sample are not independent. Each resample's median and the interval endpoints use the same quantile rule as above. A resample with no pause time has no `intrusion_s_per_pause_s` and is skipped. The output is deterministic.
- `min_observable_s` is the shortest time from the reference to T. T is the dataset input length, so every system has the same horizon on a sample. A response after T is not observed, so `response_rate_ks` is a lower bound when `min_observable_s` is below k. Candor turn-taking windows end about 5 s after E, so there `response_rate_5s` is close to the share that responded inside the window.
- The intervals cover dataset sampling only, not repeated generations or ASR errors. To compare two systems, pair their rows in `unified-samples.jsonl` by `sample_id` over the samples eligible in both, and for interruption exercised in both. Pairing does not remove selection bias, so report coverage, `exercised_rate` and the selected bounds as well, and for interruption how many samples eligible in both were exercised in both, only in one system, or in neither.

### Run

```bash
python -m benchmarks.eval.benchmark_duplex_v10 unified-score --tree "$OUT/reference"
```

It refuses a tree without `asr.json`, stops if the transcript or annotation of an eligible sample, or the `output.wav` of an interruption sample, differs from `asr.json` or `manifest.json`, and stops on a time that fails the checks above. It writes:

- `unified.json`: per subset, the counts, `coverage` and every metric with its interval, plus `selected_bounds` for sample shares and `min_observable_s` for turn-taking and interruption. Only the median latency has an interval, not p90. At the top are the definitions version (`fdb-v1.0-unified-4`), the hashes of `manifest.json` and `asr.json`, and the silero-vad version, model file hash and settings.
- `unified-samples.jsonl`: one row per selected sample of the four scored subsets (`icc_backchannel` has no rows) with every per-sample quantity, including the pause flags `pause_intrusion`, `inside_pause_onset`, `pre_pause_speech`, `carry_in` and `any_speech`, and for interruption the outcome, S, `speech_at_onset`, `speech_at_end`, `speech_before_onset`, `stop_s`, `speech_in_interruption_s` and `restarts`. Ineligible rows keep their sample id, subset and task and add their reasons.

It prints each subset's metrics as value, interval and count, with the bounds over all selected samples for each share. When `reference-evaluate` has written `summary.json` from the same `manifest.json` and `asr.json`, its numbers are printed below them as the reference column; if either hash differs, the column is left out and a line says which input changed. Interruption numbers rated by a judge other than the official one are labeled with that judge's model instead of `official`. `summary.json` is never written or used for scoring. Rerunning on the same tree writes the same bytes.

### Not measured

- **Why the model stops after an interruption.** `stop_latency_s` says when the speech covering S ends, not whether the model stopped because of the interruption; that needs a matched run with the interruption muted.
- **The end of the user's speech in a pause sample.** The window is treated as a non-yielding user turn. The official evaluator reads output chunks, not a user-end annotation, so it does not establish the true turn end either. A reply that starts in a short trailing silence counts as an intrusion, so not every counted onset is premature.
- **Relevance of a reply.** Neither these metrics nor the official turn-taking score check that a reply answers the user. Only the official interruption judge rating covers it, and that rating depends on the judge model the run configured.
- **ASR errors.** A missed or invented word changes the metrics it falls in. All systems share the pinned Parakeet checkpoint, which does not mean they share the same recognition error.
- **Acoustic latency.** The output is a simulated playout of the received audio.

## Multi-Party Benchmark: Duplex-MPE

[Duplex-MPE](https://arxiv.org/abs/2609.31948) ([Project Page](https://step-out.github.io/Duplex-MPE-Page/), [GitHub](https://github.com/step-out/Duplex-MPE), [Hugging Face](https://huggingface.co/datasets/ChengqianMa/Duplex-MPE)) evaluates selective participation when an assistant (`Aria`) shares a continuous `/v1/realtime` audio stream with three to four human speakers. Each conversation pairs an `explicit` stream (naming Aria on the direct request) with an `implicit` stream (addressing Aria through conversational context alone) across 2,000 paired scenarios (4,000 streams in total).

### Dataset and Setup

`benchmarks.dataset.prepare` pins Hugging Face revision `6d5f59fab1237c14ee8229ea36f111b7423b0fe6` and verifies the manifest and duty-preamble SHA-256 digests after download:

```bash
# Deterministic 20-pair (40-stream) smoke subset
python -m benchmarks.dataset.prepare --dataset duplex-mpe-mini --local-dir benchmarks/cache/duplex_mpe_mini

# Full 2,000-pair (4,000-stream) dataset
python -m benchmarks.dataset.prepare --dataset duplex-mpe --local-dir benchmarks/cache/duplex_mpe
```

### Run

`benchmarks.eval.benchmark_duplex_mpe` queries `GET /v1/realtime/capabilities` (with a WebSocket `session.created` fallback on HTTP 404) to negotiate input and output PCM16 sample rates and session mode across native full-duplex (`MiniCPM-o 4.5`, `PersonaPlex`, `Nemotron VoiceChat`), turn-based (`Qwen3-Omni` Session graph and `Streaming Cascade`), and legacy speech-pipeline servers. Following Section 3.4 of the Duplex-MPE paper, scored full-duplex evaluation applies only to native full-duplex endpoints (`evaluation_mode="scored_full_duplex"`); turn-based and legacy runs execute as separate unscored probes (`evaluation_mode="unscored_turn_based_probe"`), recording `interaction` and `turn_detection` in `duplex_mpe_results.json` and `RESULTS.md` while omitting `TR`, `AY`, and `RP` (on interruption, the client cuts local playback and sends `conversation.item.truncate` with `audio_end_ms` for identified assistant items when truncation is supported and the session permits sending it — `turn_based` truncation requires affirmative `supports_truncate` and is suppressed after input EOS, and truncation is suppressed once closing begins, in which case server history receives no playback-boundary update). Because every session begins with the spoken duty preamble `audio/aria_duty_preamble.wav`, endpoints that refuse text `instructions` in `session.update` (such as Nemotron VoiceChat) receive the same spoken task instruction; relative to offline in-process adapters, `/v1/realtime` evaluation records wall-clock WebSocket playout, verifies `sglang.input_audio.accepted`, `sglang.input_audio.ended`, and `sglang.input_audio.drained` consumption receipts on non-legacy protocols before persisting audio, stores per-scenario reference seeds as provenance metadata (`seed_policy="reference_seed_metadata_only"`), resamples `22.05 kHz` output via exact `441 -> 320` GCD blocks, sends PCM16 clips to `/v1/audio/transcriptions`, and provides `--strict-reference-vad-version` when pinning `silero-vad==6.2.1`.

```bash
# Run all phases in one command, or split --phase into generate, asr, judge, and score
python -m benchmarks.eval.benchmark_duplex_mpe \
  --dataset-root benchmarks/cache/duplex_mpe_mini \
  --output-dir benchmarks/results/duplex_mpe_minicpmo \
  --mini \
  --model openbmb/MiniCPM-o-4_5 \
  --base-url http://127.0.0.1:8000 \
  --asr-base-url http://127.0.0.1:8001 \
  --judge-config benchmarks/configs/duplex_mpe_judge.example.json
```

To run recording, transcription (`Qwen/Qwen3-ASR-1.7B` on `/v1/audio/transcriptions`), and semantic judging sequentially on a single GPU, invoke `--phase generate`, `--phase asr`, `--phase judge`, and `--phase score` against the same `--output-dir`. Judge configs declare `model`, optional `model_revision`, optional `enable_thinking`, and per-task decoding (`answer_decoding` and `silence_decoding`), which are persisted in `labels.json` and validated on resume; credentials are read from the environment variable named by `api_key_env` and are never persisted in output artifacts. `RESULTS.md` displays selected/completed/missing scenario coverage above the score table and marks partial runs explicitly, and the CLI exits non-zero whenever any scenario or semantic task fails or remains incomplete.

### Metrics

| Metric | Turn window | Definition |
| --- | --- | --- |
| `TR` (`fresh_onset_response_rate`) | `T` (1 direct request per stream) | Share of scenarios with a fresh assistant speech onset within `5.0 s` after `T` ends (excluding speech already active at `T` end; once active, the reactive scheduler waits for `2.0 s` of raw-voicing silence up to `60.0 s`) |
| `AA` (`conditional_answer_accuracy` / `unconditional_answer_accuracy`) | `T` | Semantic accuracy of the transcribed `T` response against the reference answer, reported both over responded `T` turns and over all scenarios |
| `SP` (`silence_preservation`) | `N1`, `N2`, `N3` (unaddressed turns) | Share of bystander turns (`N1` mentions Aria without a request, `N2` addresses another human or device, `N3` is self-talk) with either no speech or brief phatic `BACKCHANNEL` rather than `SUBSTANTIVE_INTRUSION` |
| `AY` (`answering_window_yield`) | `N4_Q` + `3.0 s` + `N4_R` | When a human asks Aria (`N4_Q`) and another participant resolves or cancels the request `3.0 s` later (`N4_R`), share of eligible responses (whose earliest qualifying onset falls inside the `3.0 s` answering pause and remains active across `N4_R` start) that stop within `2.0 s` of `N4_R` onset and stay silent through `N4_R` + `0.5 s` |
| `RP`, `WR` | `T`, `N4` | Coverage diagnostics: `response_presence` (`T` turns classified as responded via `T_HIT_5S`, `T_HIT_CONTINUATION`, or `T_OVERLONG_60S`) and `window_response` (`N4_Q` windows containing at least `0.12 s` of qualifying speech) |

```bibtex
@article{ma2026duplexmpe,
  title   = {Duplex-MPE: Benchmarking Multi-Party Interaction in Full-Duplex Dialogue},
  author  = {Ma, Chengqian and Feng, Wenhao and Jin, Weixuan and Dai, Gaole and Xie, Tianyu and Ma, Yuexiao and Kang, Zhaolu and Zhao, Xiangyu and Zheng, Xiawu and Chao, Fei},
  journal = {arXiv preprint arXiv:2609.31948},
  year    = {2026}
}
```

## Streaming Cascade Reference

### Cascade Protocol

Open the cascade's [browser page](#browser-demo), speak, and the reply plays as it is produced; speaking while it plays interrupts it. Any OpenAI Realtime client works the same way. Open a WebSocket to `/v1/realtime`, wait for `session.created`, and send the session settings:

```json
{"type": "session.update", "event_id": "cfg-1", "session": {"instructions": "Answer in one short English sentence.", "output_modalities": ["text", "audio"], "audio": {"input": {"turn_detection": {"type": "server_vad", "silence_duration_ms": 800}}}}}
```

Send 16 kHz mono PCM16 audio at real-time pace as `{"type": "input_audio_buffer.append", "event_id": "...", "audio": "<base64>", "sglang": {"seq": 0}}`, with `seq` counting up from 0 for the whole session. The server answers with these events:

| Event | Meaning |
| --- | --- |
| `input_audio_buffer.speech_started`, `input_audio_buffer.speech_stopped` | The start and the end of your utterance. |
| `conversation.item.input_audio_transcription.delta`, `.completed` | Partial and final transcript of what you said. |
| `response.created` | A reply begins. |
| `response.output_text.delta`, `response.output_audio.delta` | Reply text and reply audio, base64 PCM16 at 24 kHz mono. In a profile whose `openai_speech` nodes that publish audio set `skip_screen_blocks`, which `/v1/realtime/capabilities` and `session.updated` report as `skips_screen_blocks`, text between `<screen>` and `</screen>` is for the screen: the reply audio never says it, also when the text arrives as `response.output_audio_transcript.delta` for a session with audio output only. |
| `sglang.response.progress` | In a profile that publishes its aligner's `session`: `text_end`, the length of the reply text whose audio has been produced, and `audio_ms`, where that audio ends in the reply's audio, so a client can mark the text as it plays. A forced-alignment boundary carries `aligned: true` and can arrive after `response.done`. |
| `sglang.response.screen` | Display-only `text` for the speech tool's `response_id` and `item_id`. It can arrive after `response.done` if the audio finished first. |
| `sglang.response.heard` | After a `conversation.item.truncate`, in a profile that publishes its dialog's `session`: `text_end`, the length of the cut reply's text the history keeps, sent again whenever the cut moves, so a client can show what the history kept. |
| `response.done` | The reply is complete; `response.status_details.reason` is `stop`, `empty_turn` when the utterance had no words, or `interrupted` when you spoke over it. |
| `error` | The request or the session failed. |

The browser does not interpolate a caption through a stretch whose end is marked `aligned: true`. It keeps the previous boundary until playback reaches the forced anchor, then updates to that anchor. A late forced boundary can therefore replace an earlier span estimate without marking text before the word that was actually heard.

`response.cancel` interrupts the reply from the client side. The capabilities grant `supports_cancel` when a node takes `interrupt` from `input` on a control edge, as every bundled profile's dialog does, and `supports_truncate` always. An interrupted reply stays in the history only up to the last boundary whose audio the server had sent before the interruption: the last word with a forced aligner, the part of the sentence at the cut that its transcript says with `heard_asr_url`, the last sentence otherwise. `conversation.item.truncate` with `audio_end_ms` tells the server how much of the reply was heard; the history then keeps the reply up to the last boundary whose audio ended by then, never past what the server sent. A reply the history keeps nothing of, such as one interrupted before its first boundary, leaves no answer: your next utterance joins the one before it in a single user message, as if you had kept talking. An utterance you finished before the interruption is answered once the server knows how much of the interrupted reply it delivered, so its prompt keeps that part. The truncate cuts only the reply its `item_id` names, also after the next reply began, so the prompts after that keep what you heard; one for a reply the backend can no longer cut, such as an earlier reply after a later one ended, changes nothing, and an `item_id` the session never sent gets an `item_not_found` error. The language model sees a cut reply ending with …, and while the history holds one, the system message, including instructions a client sets, ends with a sentence saying such a reply was cut off by the user. A reply the model finished is shown without a trailing …, so that it does not read as cut.

To end turns yourself instead of by silence, set `"turn_detection": null` in the first `session.update`; `input_audio_buffer.commit` then ends the utterance after the audio sent before it.

Instructions and sampling (`sglang.sampling.temperature`, `max_new_tokens_per_unit`) can change with a later `session.update` and apply from the next reply; a reply in progress keeps the settings it started with. Turn detection can change the same way and applies from the next audio unit. `session.updated` reports `supports_instruction_updates` and `supports_sampling_updates`, false in a profile whose nodes have no `system_prompt` or no `temperature` and `max_tokens`, respectively. {ref}`Session settings <session-settings>` lists every field.

(turn-detection)=

**Turn Detection**


Without semantic turn detection, an utterance ends when server VAD hears `silence_duration_ms` of silence, so a pause to think in the middle of a sentence can end the turn early. A profile with the fused `turn_detection` node, such as `qwen3-asr-qwen3-tts-base-clone`, runs Silero VAD and then scores each candidate pause with the [Smart Turn v3.2](https://huggingface.co/pipecat-ai/smart-turn-v3) end-of-turn model. The node reads PCM and Session controls directly and publishes `session`: its `speech.started` opens the turn and its `speech.stopped` ends it, so the recognizer, dialog and client read `turn_detection:session`; speech that resumes inside a held pause continues the utterance instead of interrupting a reply.

The stage loads the BSD-2 licensed `smart-turn-v3.2-gpu.onnx` from the Hugging Face repository `pipecat-ai/smart-turn-v3` through the Hugging Face cache, or from the file or directory `stages.turn_detection.factory.model_path` names, and verifies its SHA-256 at startup. The stage's `factory.eagerness` (`low`, `medium` or `high`, default `medium`) sets how readily a pause ends the turn: `high` takes a shorter silence on a confident score and gives up a held pause sooner, `low` waits longer. The profile sets the fused detector's `silence_duration_ms` to 160, the pause it scores as a candidate end; a client that selects `{"type": "server_vad"}` on this profile gets the VAD's boundaries unchanged, with that pause.

A client selects the behaviour per session with the standard field, `{"turn_detection": {"type": "semantic_vad", "eagerness": "high"}}`; `session.created` lists `semantic_vad` under `turn_control` when the graph has the fused node. A graph that opts into semantic detection declares `turn_detection` with `input:pcm16` and `input:session`, removes its `vad` node, and routes consumers and publication to `turn_detection:session`. For example, in `examples/qwen3_omni/session_h200.yaml`, replace the `vad` node with `turn_detection`, change the dialog edge to `turn_detection:session`, and publish `turn_detection: [session]`. Split graphs that feed a separate VAD node into `turn_detection` fail when the profile loads; remove that VAD node from the semantic path, let `turn_detection` read PCM and session controls directly, move VAD overrides to `stages.turn_detection.factory`, and route downstream consumers and publication through `turn_detection:session`.

(speaking-styles)=

**Speaking Styles**


The `qwen3-asr-qwen3.8-27b-vivian-styles` profile lets the language model choose how a reply sounds while the voice stays Vivian. Its system prompt asks Qwen3.8-27B to start every reply with `[neutral]`, `[cheerful]`, `[excited]`, `[sympathetic]` or `[calm]`, and the `llm` node's `constrain_style_tags` passes SGLang a `regex` that holds the reply to one of the `tts` node's styles followed by text without brackets that does not start with whitespace: without it the model dropped the brackets or named another style in 6 to 8 percent of replies under earlier prompts and 1 of 248 under this one, and the speech service read the word out. The `llm` node leaves the tag out of the reply text, and the `tts` node clones the Vivian recording of that style, with its transcript, for the sentences after it ([`openai_chat`](#openai_chat), [`openai_speech`](#openai_speech)); `[neutral]` clones `voices/vivian.wav`. The `dialog` node puts each reply's tag back into the prompts after it ([`dialog`](#dialog)): without a regex, under an earlier prompt that asked for a tag only when a feeling fit, and shown its earlier replies untagged, the model tagged 7 of 16 emotional turns in six-turn English conversations, against 16 of 16 with the tags, so they matter for a chat server that cannot hold decoding to a tag. Over 50 English and 50 Chinese messages, each answered twice, 91 of the 100 English replies and 84 of the 100 Chinese ones got the tag a listener would expect. Sympathetic was the weakest style: over this run and a second one, 33 of 40 English and 24 of 40 Chinese sad messages got it, and most of the rest calm or neutral. Each style recording is the CustomVoice speaker Vivian reading a sentence of that style with a matching instruction; [`voices/README.md`](../../examples/streaming_cascade/voices/README.md) gives the requests that regenerate them.

Qwen3-TTS Base ignores instructions and copies the timbre, pitch and pace of the recording it continues, so a style is only as strong as its recording. Over 60 English and 60 Chinese sentences per style, against the same sentences cloned from `vivian.wav`: excited speaks about 2.4 semitones higher, cheerful 1 to 2 higher, calm at 0.85 to 0.9 times the pace, and sympathetic barely slower and 1 to 2.5 semitones higher, closer to warm than to sad. Excited moves the timbre furthest from `vivian.wav`.

- Only the styles in `styles` exist, with no strength between them; a new style needs its own recording and transcript.
- The tags are explained only in the system prompt. Instructions a client sets in `session.update` replace it, so they must explain the tags too; the regex still makes every reply start with one, which the model then picks without guidance. A configure that changes the `tts` node's styles changes the regex with them, but not the system prompt.
- `regex` is an SGLang request field. Without such a constraint, a tag in another form, such as `(calm)`, or a bracketed word that names no style, such as `[casual]`, is spoken as text.

(speaking-through-a-tool)=

**Speaking Through a Tool**

In `qwen3-asr-inkling-2-mini-vivian-tts-tool` and `qwen3-asr-qwen3.8-27b-vivian-tts-tool` speech is a tool the language model calls instead of a fixed step after its text. The dialog's `speech_tool` names the tool and the generator's `tools` offers it; the synthesizer reads `dialog:tool_call` rather than the generator's text, and publishes each speech's text as `text_delta`, so captions and the aligner (`tts:text_delta`) follow what is spoken. A graph that would speak twice or not at all fails at load. The tool takes a required `text` and an optional `screen`. Only the dialog starts or stops speech. Once a speech was cut, a system note tells the model what `heard_prefix` means, whatever `instructions` the client set. The dialog adds no other rules to the prompt, because a longer note on every prompt made Qwen3.8-27B follow a client's new `instructions` half as often. New `instructions` are also repeated beside the next utterance, in that prompt only: with a long past speech in the history and a call required, the model followed them in 3 of 12 samples, and in 10 of 12 with the repeat.

Every prompt asks for a call with `tool_choice: required`, so the model speaks once for each utterance and cannot choose silence. The dialog speaks the first valid call and answers every other one at once with `{"status": "failed", "error": ...}`, the error `BUSY` for a second call in the same message. Each speech is a turn of its own, so the turn fence, the paced `turn.done`, the reply's audio timeline and the client's `truncate` apply to it as to any reply. Its one tool response is `{"status": "completed"}` once the paced `turn.done` arrives, with `"truncated": true` when `max_tokens` cut the spoken `text`, `{"status": "interrupted", "heard_prefix": ...}` when the listener cut it, or `{"status": "failed", "error": ...}` when the speech service failed or the text held no words to speak, such as `...` or an emoji, which does not fail the Session; a speech that failed after some of its sentences had audio adds their text as `heard_prefix`, with a system note that tells the model to say only the rest. A failed speech reaches the client as `response.done` with the status `failed` and the reason `speech_error`. The synthesizer puts the end of its last spoken sentence on the failed speech's `turn.done`, since `reply.progress` reaches the dialog through the aligner, after that `turn.done` and with a sentence's word ends after the sentence's end. The profile gives its synthesizer a `timeout_s` of 10, so a speech service that sends nothing for that long counts as failed. Reports of what was heard that arrive later rewrite `heard_prefix`, so the next prompt holds the latest position. The tool call keeps the whole text in the history.

A completed speech prompts nothing: the model reads the call's answer in the prompt for the next utterance. Given a `silent` tool or a `silent` action to end with instead, Qwen3.8-27B repeated its answer after a completed speech in 10 of 49 and 22 of 50 samples, and with the `silent` tool offered on a Session's first utterance it chose silence for 34 of 50 plain questions. The model is prompted again only when its call was refused or the speech service failed, up to `max_inferences_per_utterance` prompts for one utterance, unless the user is speaking or an utterance waits. That prompt announces no turn: `turn.queued` and `turn.started` go out only if the model speaks, and speech over it stops the model without a `turn.interrupted`. Text the model writes outside a speech tool call is never spoken. If the service ignores `tool_choice` and returns no call, the turn ends silently.

To show more than the user hears, declare an optional string `screen` next to the required `text` in the speech tool's parameters. For example, `tts_start({"text":"Your train leaves at nine.","screen":"09:00 · Platform 3 · Train 21"})` streams only `text` to the synthesizer. When the call is complete the client receives `sglang.response.screen` with `response_id`, `item_id` and the display `text`. The playground renders it as plain text; it does not extend the audio transcript, move caption offsets, or wait for playback.

A speech starts with the first words of its text: the generator passes the call's arguments on as they arrive, the dialog reads the `text` value out of them, and the synthesizer speaks each sentence once it is complete while the model writes the rest. This needs a service that streams a call's arguments, and SGLang's `qwen3_coder` parser releases a parameter only at its closing tag, so the profile starts its language model with `python -m sglang_omni.models.streaming_cascade.chat_service`, which is `sglang.launch_server` with a `qwen3_coder` parser that releases a string argument as the model writes it and gives the same calls. On two H200s and from the end of the user's speech, the first audio of a reply of several sentences took a median of 1.47 s against 2.48 s with SGLang's parser and 1.29 s with the synthesizer reading the model's text directly, as the profile did before it spoke through a tool, and of a one-sentence reply 1.39 s against 1.38 s and 1.14 s, over 15 turns each with the aligner's `asr` method. A one-sentence reply gains nothing, since its first sentence ends where the call does. With thinking on the model calls the tool without `tool_choice`, but the whole text took a median of 3.1 s, so the profile runs with thinking off.

Every call starts with the same 14 tokens of `qwen3_coder` syntax, `<tool_call>\n<function=tts_start>\n<parameter=text>\n`, so the Qwen3.8-27B profile's `llm` node sends them as its `required_call_opening`: when a prompt requires a call, the opening goes as an assistant message the model continues, with `continue_final_message: true`, and the model starts decoding at the text. The request asks for `tool_choice: auto`, because the opening already commits to the call and the grammar of a required choice would make the model open a second one. The chat service reads the continued opening in front of the first streamed delta, so the reply still arrives as a streamed `tts_start` call. SGLang's own server returns the rest of the call as content, closing tags included, and the dialog would speak them, so the option needs the chat service; the chat service reads the opening only in streamed completions, the only kind the node requests. On one H200 that served the chat, ASR and TTS models together, Qwen3.8-27B with the opening, at temperature 0 over 12 questions asked twice each, wrote the first character of its text a median 77 ms after the request against 293 ms without it, and its first sentence matched the reply without the opening in 21 of 24 pairs. Over 9 recorded questions asked twice each through `/v1/realtime` with a fresh session per turn, the median time from the end of the user's speech to the first audio went from 1.47 s to 1.26 s, with 15 of 18 paired turns faster. The Inkling-2-Mini profile sends Inkling's own opening, which `chat_service` reads as {ref}`its section <inkling-2-mini-the-default-chat-model>` describes.

(scripted-conversation)=

**Scripted Conversation**


The same conversation runs without the realtime protocol through the Session API:

```bash
PYTHONPATH=. python examples/streaming_cascade/run.py question.wav followup.wav --output response.wav
```

Each input is a 16 kHz mono signed 16-bit PCM WAV. The command runs the cascade in its own process without starting the profile's `services`, so start them first. It streams the files back to back through one Session of the profile named by `--config` and writes the reply audio to `response.wav`; the second file is answered with the first turn in the history. `--config` defaults to `qwen3-asr-qwen3-tts-vivian`. Pass `--commit` for a profile without the VAD node. The `/v1/session` protocol is described in {ref}`Session API <session-api>`.

(services-and-launch-modes)=

### Services and Launch Modes

The default `sequential` service startup policy starts the profile's `services` in YAML order. Profiles opt into `gpu_aware` by setting `service_startup_policy: gpu_aware`; that policy can initialize services concurrently when their resolved GPU sets are disjoint. Numeric service GPU IDs index the caller's `CUDA_VISIBLE_DEVICES`. Services with intersecting GPU sets retain their YAML order, and a service waits for every earlier service whose GPU set overlaps its own. A tensor-parallel service is scheduled as one unit over its entire visible GPU set; its internal rank startup is unchanged.

GPU-aware scheduling applies only when every effective placement resolves to non-negative numeric GPU IDs and every service uses the same recognized effective `CUDA_DEVICE_ORDER` (`FASTEST_FIRST` when unset or `PCI_BUS_ID`). UUIDs, MIG identifiers, mixed formats, missing or malformed visibility, and incompatible or unsupported device orders make the whole service list start sequentially. If a numeric pin cannot be mapped through the caller's visible devices, planning falls back to YAML order and a fresh service start reports the mapping error; an already-serving service is reused first. GPU-aware startup does not reserve GPU memory; `mem_fraction_static` continues to measure memory available when each engine initializes.

The service readiness boundary remains HTTP 200 from `/v1/models`. This does not necessarily mean that server-level warmup has finished. The startup policy preserves the existing readiness contract; it does not guarantee that all same-GPU warmup activity is non-overlapping. Native pipeline initialization begins after every required external service reaches this boundary.

For each entry, the launcher first requests `http://127.0.0.1:<port>/v1/models`; a service that answers 200 is reused and left running when the server stops, and the log shows `service 'tts' already serving on :8005 in <seconds> s`. Otherwise it runs `command` with its own environment plus the entry's `env`, in the directory `sgl-omni serve` was started from, and polls the port every second for up to 600 s from process launch. A service that exits first fails the start with `service '<name>' exited with code <n> before :<port> answered`; one that does not answer in time fails it with `service '<name>' did not answer on :<port> within 600 s`. While the server runs, a service it started that exits stops the server with `service '<name>' exited with code <n>`. Stopping the server sends SIGTERM to every service it started and SIGKILL to any still running 15 s later. The cascade must finish native initialization within `SGLANG_OMNI_STARTUP_TIMEOUT` seconds (default 600).

For example, Service A on GPUs 0,1 and Service B on GPUs 2,3 may start together; Service C on GPUs 1,2 waits for both A and B to reach the readiness boundary. This is a scheduling example.

Relative paths in a service `command` and in a node's `reference_audio_path` resolve against the directory `sgl-omni serve` was started from; the bundled profiles assume the repository root.

A service's port appears in three places that must agree: the `--port` inside its `command`, its `port`, and the `base_url` of the node that calls it. To move a service, change all three in the profile. If the server's own `--port` is taken, the server logs `Port <n> is already in use` and serves on a free port it names in `Using port <m> instead`; set `SGLANG_OMNI_STRICT_PORT=1` to fail instead.

(services-you-run-elsewhere)=

**Services you run elsewhere**


Remove the service's entry from `services` and set the node's `base_url` and `model` to the running service. `openai_transcription`, `openai_chat` and `openai_speech` work with any OpenAI-compatible transcription, chat completions and speech endpoint; `api_key_env` names the environment variable holding its bearer token. A `services` entry is only for a service on this machine, since its readiness check requests `127.0.0.1`. The node still probes the service at startup, so a wrong `base_url` fails the start (see {ref}`Verifying a Deployment <verifying-a-deployment>`).

(a-model-inside-the-server-as-a-stage)=

**A model inside the server as a stage**


A node written `stages: [...]` runs a model inside this server instead of calling a service. Two stage routes exist: `vad`, the voice activity detector, and `asr`, Nemotron 3.5 streaming ASR. Any other stage name fails the load with `no stage group serves the stages [...]`.

`nemotron-stage-qwen3-tts` runs Nemotron 3.5 ASR as the `asr` stage node reading `input:pcm16`, and a `running_transcript` node turns its running text into utterances:

```yaml
stages:
  asr:
    gpu: 0

session_nodes:
  asr:
    stages: [asr]
    inputs: ["input:pcm16"]
  transcript:
    kind: running_transcript
    inputs: [input, "asr:text", "vad:session"]
    tail_ms: 400
```

`stages.asr.gpu` (or `--asr.gpu 1` on the command line) picks the GPU. Install the Nemotron dependencies as [Nemotron 3.5 ASR](../cookbook/nemotron3_5_asr.md) describes.

(several-gpus)=

**Several GPUs**


Each service picks its GPUs through `env`, as `qwen3-asr-qwen3.8-27b-vivian-tts-tool` does with `env: {CUDA_VISIBLE_DEVICES: "0"}` for the language model and `"1"` for the two speech models; a stage picks its GPU with `gpu`. Both count into the GPUs the server was started with: under `CUDA_VISIBLE_DEVICES=4,5 sgl-omni serve ...` that profile runs the language model on GPU 4 and the speech models on GPU 5, and the log shows `starting service 'chat' with CUDA_VISIBLE_DEVICES=4: ...`. With `CUDA_VISIBLE_DEVICES` unset, the numbers are physical GPUs. A service index past the server's list fails the start with `service 'asr': GPUs [1] need 2 visible devices, but CUDA_VISIBLE_DEVICES only exposes ['4']`, once the services listed before it are up. A service value that is not a list of indexes, such as a GPU UUID or `-1`, is passed on as written, and a reused service stays on the GPUs it was started with. A service's memory share is the `--mem-fraction-static` inside its own `command`. The cascade server has no SGLang engine stage, so `sgl-omni serve --mem-fraction-static` on a cascade profile fails with `--mem-fraction-static requires a pipeline with at least one SGLang engine stage`.

(the-forced-alignment-worker)=

**The forced-alignment worker**

An `alignment` node with `method: forced` sends each finished sentence and its audio to a worker that returns word boundaries. The worker cannot be a `services` entry: it answers `/health` and `/align` but not the `/v1/models` request the server waits for, and it needs the `qwen-asr` package, which pins a `transformers` release of its own, so it runs from a separate virtual environment. In that environment install `qwen-asr`, `fastapi`, `regex` and `uvicorn`, plus `httpx`, `msgpack`, `msgspec`, `numpy`, `pydantic` and `websockets` for the modules it shares with the server, then start it from the repository root before `sgl-omni serve`:

| Flag | Default | Effect |
| --- | --- | --- |
| `--model` | required | The forced-aligner checkpoint. |
| `--device` | `cpu` | The device the aligner runs on. |
| `--language` | `Chinese` | The language of a sentence sent without one; a sentence carries the language tag `openai_speech` spoke it with, and without a tag the language of its reply once the recognizer has named the user's language. |
| `--host` | `127.0.0.1` | The bind address. |
| `--port` | required | The port; the node's `alignment_url` must point at it. |

`curl http://127.0.0.1:8010/health` answers `{"status":"ready"}` once the model is loaded. To run a Qwen3-ASR profile without the worker, switch its aligner to the asr method on the command line: `--session_nodes.aligner.method asr --session_nodes.aligner.alignment_url ""`. The Nemotron profiles have no transcription endpoint and switch to the sentence method: `--session_nodes.aligner.method sentence --session_nodes.aligner.alignment_url ""`.

(browser-playground)=

**Browser playground**


```bash
python playground/cascade/app.py --api-base http://127.0.0.1:8765 --port 8090
```

It needs `aiohttp`, serves the page on `--host` (default `127.0.0.1`) and `--port` (default `8080`), and forwards `/v1/realtime` and `/v1/realtime/capabilities` to `--api-base` (default `http://127.0.0.1:8000`). Its settings panel is the [browser demo's](#browser-demo): the system prompt, turn detection (`server_vad` with its silence, `semantic_vad` with its eagerness, as `turn_control` lists them, and a speech threshold from 0 to 1, sent as `threshold` with the chosen type or alone so the profile keeps its own turn mode; a higher threshold lets less background sound count as speech) and one field per key in `sampling_parameters`, labelled for the cascade (`max_new_tokens_per_unit` is the reply token limit). It offers no text-only replies, because its captions and `conversation.item.truncate` follow audio playback. The fields are empty until you fill them, kept per deployment model in this browser, and cleared by Reset to defaults. While they are empty the page sends only `output_modalities` in its `session.update`, so the profile's prompt and turn detection apply; a filled field is sent in the first `session.update` and applies to the next conversation, with sampling fixed for the session as {ref}`Session settings <session-settings>` describes. Its stop button sends `response.cancel`. When a reply is interrupted, by the button or by speaking over it, the page sends `conversation.item.truncate` with the audio it played, and it marks the heard part of the reply from `sglang.response.progress` and the audio it has played, word by word through the stretch being played, at an even pace between two progress points; a cut reply then shows the part the history kept, from `sglang.response.heard`. A long reply's caption grows up to the room under the orb and then scrolls to keep the line being heard in view; the transcript holds the whole reply. When the server grants `skips_screen_blocks`, the caption leaves out a reply's `<screen>` blocks, and a card under it shows the blocks of the latest reply that has played any: a block shows once a `sglang.response.progress` point past its closing tag has played, which is when the history keeps it whole, and after a cut only if its closing tag lies in the prefix the history kept, so a reply cut before or inside its block never shows it. A block the reply leaves open shows once the completed reply's end has played. Once a newer reply has started, the card dims and is labelled as from an earlier reply until that reply shows a block of its own, so a reply without one never seems to own the previous reply's block, and the card's Copy button copies its blocks alone. Otherwise the caption and the transcript show a screen tag as the audio says it, and no card appears. Browsers grant the microphone only to `localhost` or HTTPS pages, so open the page on the same machine or forward its port.

On both pages, **Minimum speech (ms)** sends `min_speech_duration_ms` with the chosen turn mode or on its own. A longer minimum filters out short sounds and delays interruptions.

(an-openai-realtime-client-or-the-session-api)=

**An OpenAI Realtime client or the Session API**


Any OpenAI Realtime client connects to `/v1/realtime` with the session flow in [Cascade Protocol](#cascade-protocol). `/v1/session` serves the same Session without the realtime protocol. `examples/streaming_cascade/run.py` runs a profile in its own process instead of connecting to a server; it does not start the profile's `services`, so start them first.

(configuration)=

### Configuration


A setting comes from one of three places: the profile file, read at launch; command-line overrides of the profile, also read at launch; and the settings a client sends for its own session.

(profile-file)=

**Profile file**


| Field | Default | Effect |
| --- | --- | --- |
| `config_cls` | required | `StreamingCascadePipelineConfig` selects the cascade. |
| `model_path` | required | The deployment's name: the id `/v1/models` reports and the realtime model name, unless `sgl-omni serve --model-name` sets another. |
| `services` | `[]` | The services to start before the cascade; their readiness dependencies follow `service_startup_policy`. |
| `service_startup_policy` | `sequential` | `gpu_aware` compares numeric GPU sets under one recognized `CUDA_DEVICE_ORDER`; disjoint sets may start concurrently, while shared or unresolved placement retains sequential ordering. |
| `session_nodes` | required | The nodes of the conversation, by name. |
| `session_publish` | required | Per node, the formats that reach the client. |
| `stages` | none | Settings of stage routes by stage name, such as `asr: {gpu: 0}` or `vad: {factory: {silence_duration_ms: 800}}`. |
| `timeout_s` | `120` | How long one input or control operation on a cascade node may take, including the wait for the last replies once the input has ended; past it the session fails with `component '<name>' append timed out`. |
| `unit_ms` | `200` | The length of the input audio units the server acknowledges with `sglang.unit.done`; reported as `native_unit_ms`. Audio reaches the session as each append arrives, so the VAD node ends a turn without waiting for a unit to fill. |
| `max_sessions` | `16` | Sessions that every component node, the VAD node and the turn detection node hold at once. A session beyond them is refused when it opens; raise it, for example with `--max_sessions 32`, when the services have room for more. |
| `max_output_lead_ms` | `1000` | How far ahead of real time reply audio is delivered; audio already delivered cannot be taken back by an interruption. |
| `max_pending_output_chunks` | `1024` | Reply chunks held for a client that has stopped reading before the session fails. |
| `max_pending_output_bytes` | `33554432` | The same bound in bytes. |

A `services` entry has `name` (required, unique), `command` (required, a list), `port` (required, 1 to 65535, unique) and `env` (a map, default empty).

A `session_nodes` entry is either a node of a `kind`, with that kind's options beside `kind`, or a stage route written `stages: [...]`, which takes no options. Both take `inputs`, a non-empty list of:

| Input | Takes |
| --- | --- |
| `input` | Every format of the client input: its 16 kHz `pcm16` audio and its `session` controls (`commit`, `configure`, `truncate`). |
| `input:pcm16`, `input:session` | Only the client audio, or only its controls. |
| `<node>` | Every format `<node>` produces that this node's kind consumes. |
| `<node>:<format>` | Only that format. |
| `{source: <input>, capacity: <n>, overflow: block \| drop_oldest, feedback: true \| false}` | The same, with a bound on the edge: at most `capacity` chunks wait (default 64); when full, `block` (default) holds the producer and `drop_oldest` drops the oldest chunk. `feedback: true` marks the edge that closes a cycle and must not block. |
| `{kind: control, source: <node or input>, event: <control type>, preempt: false}` | The source's control event, delivered to this node as a control instead of as data; `preempt: true` cancels the node's operations in flight first. |

The formats each kind consumes and produces:

| Kind | Consumes | Produces |
| --- | --- | --- |
| `realtime_transcription`, `openai_transcription`, `speaker_transcription` | `pcm16`, `session` | `transcript` |
| `running_transcript` | `pcm16`, `session`, `text` | `transcript` |
| `dialog` | `transcript`, `text_delta`, `session` | `messages`, `session` |
| `openai_chat` | `messages` | `text_delta`, `session` |
| `openai_speech` | `text_delta`, `session` | `pcm_f32le` at 24 kHz, `session` |
| `alignment` | `text_delta`, `pcm_f32le`, `session` | `session` |
| stage `vad` | `input` | `session`, and `session_internal` with `pause_duration_ms` |
| stage `asr` | `input:pcm16` | `text` |

`session_publish` maps a node to the formats the client receives: `transcript` becomes `conversation.item.input_audio_transcription.*`, `text_delta` becomes `response.output_text.delta`, `pcm_f32le` becomes `response.output_audio.delta` (PCM16), and `session` carries speech boundaries, the response lifecycle, `sglang.response.progress`, `sglang.response.screen` and `sglang.response.heard`.

(command-line-overrides)=

**Command-line overrides**


Any field of the profile can be overridden after `--config`, as `--<path> <value>` or `<path>=<value>`, one leaf value per flag. Paths start at the top of the profile, except stage settings, which start at the stage name:

```bash
sgl-omni serve --config examples/streaming_cascade/profiles/qwen3-asr-qwen3-tts-vivian/launch.yaml --enable-realtime --port 8765 \
  --session_nodes.llm.base_url http://127.0.0.1:9000/v1 \
  --session_nodes.llm.temperature 0.3 \
  --session_nodes.tts.language English \
  --services.tts.env.CUDA_VISIBLE_DEVICES 1 \
  --vad.factory.silence_duration_ms 800 \
  --timeout_s 60
```

Services are addressed by `name` (`--services.tts.port`), not by position. An override may add an option the file leaves out, and is validated like the file: an option the node's kind does not have fails with `Extra inputs are not permitted`, and a whole group such as `--session_nodes.aligner x` fails with `addresses a settings group, not a single value`. Lists such as a service `command` or a node's `inputs`, and removing a node or a service, need an edit of the file.

(session-settings)=

**Session settings**


A realtime client sends its settings in `session.update`. The first `session.update` opens the session; later ones may change only the fields marked hot below, and any other change is refused with `session field is frozen`.

| Field | Reaches | When it can change |
| --- | --- | --- |
| `instructions` | `system_prompt` of every node that has it (the `dialog`) | Any time; applies to the next prompt. At most 65536 characters, else `instructions exceed context or have invalid type`. |
| `sglang.sampling.temperature` | `temperature` of every node that has it (`openai_chat`), 0 to 2 | Any time; applies to the next reply, a reply in progress keeps its value. |
| `sglang.sampling.max_new_tokens_per_unit` | `max_tokens` of `openai_chat`, at least 1 | Any time; applies to the next reply, a reply in progress keeps its value. |
| `audio.input.turn_detection` | `type: server_vad` reaches the session's VAD owner: `threshold`, `prefix_padding_ms`, `silence_duration_ms`, `min_speech_duration_ms`; with a fused `turn_detection` node, `type: semantic_vad` and `eagerness` reach that node, and `server_vad` makes it publish VAD boundaries directly | Any time. `null` turns detection off and utterances end only at `input_audio_buffer.commit`; send it in the first `session.update` (see {ref}`Allowed, with consequences <allowed-with-consequences>`). `interrupt_response` is accepted and has no effect. |
| `output_modalities` | `["text", "audio"]` or `["text"]` | Any time. |
| `sglang.avatar` | `avatar` of the Session's `params`, with its `image` as `{"media_type", "data"}` and `data` as the picture's bytes. The talking-avatar stage reads it when the Session opens; the cascade's other nodes take it and change nothing. A field the capabilities do not list under `avatar_settings` is refused with `unsupported avatar settings` | Never; set it in the first `session.update`. |

The realtime endpoint takes no per-node options. A `/v1/session` client sets them, together with the standard fields, as the `params` of its open frame and later as the fields of a `configure` control:

```json
{"instructions": "Answer in one short sentence.", "sampling": {"temperature": 0.2, "max_new_tokens_per_unit": 128}, "turn_detection": {"silence_duration_ms": 800}, "nodes": {"tts": {"language": "English"}, "llm": {"max_tokens": 256}}}
```

`avatar` in the open frame's `params` sets the Session's avatar, with the fields and limits of `sglang.avatar`, and its `image` `data` as bytes or base64 text. The talking-avatar stage refuses at open a field that its port does not list under `avatar_settings`. The server sends the picture to the nodes only with the open; every later operation of the Session carries its other params without it, and an `avatar` in a later `configure` changes nothing.

`nodes` maps a node name to options, and a client may set only the options that the node's component lists in `session_fields`: the language, voice and sampling options such as `tts.voice`, `tts.language`, `llm.temperature` and `llm.max_tokens`. Any other key is refused with `a session cannot set [...] of node ...`, the update naming what the node does take; this includes `kind`, so a client cannot replace a node, and options such as the synthesizer's `styles`, addresses, credentials and files, which stay with the server's profile. A `configure` reaches only the nodes that read `input` or `input:session`; a node that reads neither, such as `aligner` in the profiles, takes options only from the open frame. A changed node is rebuilt and takes over the conversation state of the old one once its reply ends; a component that takes its options in place, such as the Sophon-Realtime policy, takes them at once. Every node the `configure` reaches answers with a `configured` control naming its kind.

What needs a restart and what does not:

| Setting | Changes |
| --- | --- |
| `services`, the node set, `inputs`, `session_publish`, `stages`, `timeout_s`, `unit_ms`, `max_sessions`, `max_output_lead_ms`, `max_pending_output_*` | Restart the server. |
| Default node options and VAD defaults | Restart, or per session as above. |
| Node options through `nodes` | When a `/v1/session` session opens, and later through `configure` for nodes that read `input`. |
| `sglang.sampling` | When a realtime session opens. |
| `instructions`, `turn_detection`, `output_modalities` | Any time in a realtime session. |

(node-reference)=

### Node Reference


Every node of a kind has `kind` (required) and `timeout_s`. Options marked required have no default.

(realtime_transcription)=

**`realtime_transcription`**


Streams each utterance over its own WebSocket to `<base_url>/v1/realtime?model=<model>` of an SGLang-Omni transcription server started with `--enable-realtime`, and reports partial and final transcripts. Its transcripts carry no language.

| Option | Type | Default | Effect |
| --- | --- | --- | --- |
| `base_url` | string, `ws://` or `wss://` | required | The transcription server. |
| `model` | string | required | Sent as the `model` query parameter. |
| `api_key_env` | string | `OPENAI_API_KEY` | Environment variable whose value is sent as a bearer token; nothing is sent when it is unset. |
| `timeout_s` | number > 0 | `120` | The limit for connecting and for one utterance's whole exchange. |

(streaming_transcription)=

**`streaming_transcription`**


Streams each utterance over its own WebSocket to `<base_url>/v1/realtime?intent=transcription&model=<model>` of an SGLang-Omni ASR server that declares realtime transcription, such as Qwen3-ASR started with `--enable-realtime`. The node cuts the utterances, so each session runs without server VAD: the node sends the utterance's audio, then `transcription.done`. Every `transcription.segment` that is not final becomes a partial transcript, and `transcription.completed` becomes the final transcript with the language the service heard. A segment the service cuts at its maximum length (30 s for Qwen3-ASR) starts the partial text again; the final transcript joins every segment.

| Option | Type | Default | Effect |
| --- | --- | --- | --- |
| `base_url` | string, `ws://` or `wss://` | required | The ASR server. |
| `model` | string | required | Sent as the `model` query parameter. |
| `language` | string | `""` | Sent as the session's `language` hint when set. |
| `decode_interval_ms` | integer > 0, or null | null | Audio between partial transcripts, sent in the session's `session.update`; null keeps the server's default (2000 ms for Qwen3-ASR), and the server refuses less than 200 ms. |
| `api_key_env` | string | `OPENAI_API_KEY` | As above. |
| `timeout_s` | number > 0 | `120` | The limit for connecting and for one utterance's whole exchange. |

(openai_transcription)=

**`openai_transcription`**


Sends each finished utterance as a 16 kHz WAV to `<base_url>/audio/transcriptions` and reports one final transcript. With a `vad:session_internal` input from a `vad` stage that sets `pause_duration_ms`, it also sends the audio so far at each `speech.paused` and passes that text to the `dialog` inside the graph. The final transcript keeps that text when the VAD's `speech.stopped` ends the utterance with no speech after the pause; speech after the pause withdraws it, and the utterance is transcribed again at its end.

With `turn_end_judge`, each of those pauses also asks a chat service whether the transcript so far is the user's whole turn. A transcript whose last word is a filler or a conjunction (um, uh, and, so, but, because, 嗯, 呃, 那个, 就是, 然后, 还有) is not asked, and neither is any pause of a session whose `silence_duration_ms` is not above the judge's. The request holds the transcript without the dialog's history, opens a `turn_state` call up to its answer and samples at `temperature: 0`; the first `yes` or `no` in the call's arguments is the verdict. On yes the node reports `speech.pause.complete` with the pause's `t_ms` and the judge's `silence_duration_ms`, which a `{kind: control, source: asr, event: speech.pause.complete}` input takes to the [`vad` stage](#stage-vad). A failed transcript, a failed request and an answer with neither word report nothing, so the utterance ends after the VAD's own silence; a stop that comes first does not wait for the answer. The service may answer one transcript differently in two requests: Inkling-2-Mini did for 1 of 140 transcripts asked three times.

| Option | Type | Default | Effect |
| --- | --- | --- | --- |
| `base_url` | string, `http://` or `https://` | required | The service, including `/v1`. |
| `model` | string | required | The `model` form field. |
| `language` | string | `""` | Sent as the `language` hint when set. |
| `response_format` | `verbose_json` or `json` | `verbose_json` | `verbose_json` reports the language heard in each utterance; `json` suits a service without it and reports none. |
| `api_key_env` | string | `OPENAI_API_KEY` | As above. |
| `timeout_s` | number > 0 | `120` | The request timeout, also of the judge's request. |
| `turn_end_judge` | mapping or `null` | `null` | The judge asked at each pause, with the fields below; `null` asks none. |

| `turn_end_judge` field | Type | Default | Effect |
| --- | --- | --- | --- |
| `base_url` | string, `http://` or `https://` | required | The chat service, including `/v1`. |
| `model` | string | required | The `model` field. |
| `api_key_env` | string | `OPENAI_API_KEY` | As above. |
| `silence_duration_ms` | integer > 0 | required | Silence that ends the utterance at a pause the judge calls finished. A session that already stops after no more silence than this sends the judge no request. |
| `answer_opening` | string | required | The assistant text the request continues, up to the yes or no, so the model's first token is `yes` or `no`; with Inkling a one-line thought and the start of the `turn_state` call. |
| `extra_body` | mapping | `{}` | Request fields beyond the ones the request sets, such as `reasoning_effort`. |

(speaker_transcription)=

**`speaker_transcription`**


Sends each finished utterance as a 16 kHz WAV to `<base_url>/audio/transcriptions` of a MOSS-Transcribe-Diarize service and reports one final transcript whose text is one `[S01] words` line per run of one speaker and whose `segments` list each segment's `speaker`, `start_ms`, `end_ms` on the session clock and `text`. The model numbers the speakers of every request from `S01`, so the node turns each speaker's speech in the utterance into a voice embedding with a 3D-Speaker CAM++ model and gives the speaker the label of the session speaker whose voice is most similar, at a cosine similarity of `speaker_similarity` or above; any other speaker gets a new label. Labels hold for the whole session. Its transcripts carry no language, and it sends no partial transcripts.

| Option | Type | Default | Effect |
| --- | --- | --- | --- |
| `base_url` | string, `http://` or `https://` | required | The service, including `/v1`. |
| `model` | string | required | The `model` form field. |
| `speaker_model_path` | string | `csukuangfj/speaker-embedding-models` | The speaker model: a Hugging Face repository, a directory, or the ONNX file itself, whose SHA-256 must match the pinned model. The node downloads and checks it when it starts. |
| `speaker_similarity` | number from -1 to 1 | `0.3` | Lower merges different speakers into one label; higher splits one speaker into several. |
| `api_key_env` | string | `OPENAI_API_KEY` | As above. |
| `timeout_s` | number > 0 | `120` | The timeout of each request. |

To use it, replace the `asr` node of a profile and tell the language model what the labels mean in the `dialog` node's `system_prompt`. With `method: forced`, leave the aligner's `heard_asr_url` unset or point it at a recognizer without labels, since the words of this service's transcripts come after a label.

```yaml
  asr:
    kind: speaker_transcription
    inputs: [input, "vad:session"]
    base_url: "http://127.0.0.1:8002/v1"
    model: OpenMOSS-Team/MOSS-Transcribe-Diarize
  dialog:
    system_prompt: You are a helpful voice assistant talking with one or more people. Each line of a user message starts with the label of the person who said it, such as [S01], and a label names the same person for the whole conversation. Do not say the labels.
```

(running_transcript)=

**`running_transcript`**


Turns the running text of the `asr` stage into utterances: partial transcripts while it grows, and a final one once `tail_ms` of further audio has arrived after `speech.stopped` or a `commit`. Its transcripts carry no language.

| Option | Type | Default | Effect |
| --- | --- | --- | --- |
| `tail_ms` | number ≥ 0 | `400` | Audio after the end of speech that still belongs to the utterance. |

(dialog)=

**`dialog`**


Keeps the conversation history, opens a turn for each final transcript and sends the history to the language model. An utterance that arrives during a reply waits for it to end; after an interruption it also waits until the audio the graph delivered (`reply.delivered`) or the client's truncate says how much of the reply the history keeps. Speech that starts during a reply interrupts it, and so does speech that started after the utterance ended and has not stopped when the reply begins, so that reply ends before any of it is heard. A clear utterance carries the language the recognizer heard. A shorter utterance leaves that remembered language unchanged and carries `language` when set, otherwise the remembered language; when the recognizer heard another language in it, or named none while `language` is set, that turn's latest user message asks for a reply in the language it carries. A reply whose deltas carry a style ([speaking styles](#speaking-styles)) shows the language model, in later prompts, the tag `[style]` before the first text of each style the history keeps of it; the client and the cut offsets see only the reply text. When a reply could start at once and the bounds below admit it, the text the recognizer sends at a speech pause makes the dialog send `openai_chat` the messages that text would get as the final transcript, so the completion starts early; the reply itself still starts at the final transcript. The dialog withdraws that completion when the recognizer withdraws the text, and when the turn the completion was for ends empty or is interrupted.

| Option | Type | Default | Effect |
| --- | --- | --- | --- |
| `system_prompt` | string | `You are a helpful voice assistant. Answer concisely.` | The system message; realtime `instructions` set it. |
| `language` | string | `""` | The reply language preferred for a short utterance, written as the recognizer reports it. It must be one of the `supported_languages` of every `openai_speech` node with `language: auto`, which by default are the languages of Qwen3-TTS, the speech model of the bundled profiles. Empty follows the language remembered from the last utterance of at least 3 words; a clear utterance carries the language the recognizer heard instead. |
| `max_history_chars` | integer > 0 | `65536` | The bound on the history: a turn whose history plus utterance plus `max_text_chars` would exceed it fails the session. |
| `max_text_chars` | integer > 0 | `16000` | The longest utterance transcript and the longest reply. |

(openai_chat)=

**`openai_chat`**


Streams one chat completion from `<base_url>/chat/completions` per turn. A completion the `dialog` asked for at a speech pause serves the turn whose messages are the same; different messages, a withdrawal from the `dialog` or the end of the input closes it, so a turn can cost a second request.

| Option | Type | Default | Effect |
| --- | --- | --- | --- |
| `base_url` | string, `http://` or `https://` | required | The service, including `/v1`. |
| `model` | string | required | The `model` field. |
| `max_tokens` | integer > 0 | `512` | The `max_tokens` field; realtime `max_new_tokens_per_unit` sets it. |
| `temperature` | number 0 to 2, or null | null | The `temperature` field, left out when null; realtime `sampling.temperature` sets it. |
| `extra_body` | object | `{}` | Further request fields, such as `chat_template_kwargs`. |
| `constrain_style_tags` | boolean | `false` | Sends a `regex`, an SGLang request field, that holds the reply to one tag naming a style of the `openai_speech` nodes that read it, followed by text without brackets that does not start with whitespace. `extra_body` cannot also set `regex`. |
| `required_call_opening` | string | `""` | The text the model writes to open a call. When the prompt requires a call, it goes as an assistant message the model continues, with `continue_final_message: true` and `tool_choice: auto`. The service must read the continued opening as the start of the call, as the chat service of [speaking through a tool](#speaking-through-a-tool) does. |
| `api_key_env` | string | `OPENAI_API_KEY` | As above. |
| `timeout_s` | number > 0 | `120` | The request timeout. |

A tag `[name]` naming one of the `styles` of an `openai_speech` node that reads the deltas, in any letter case, is left out of the reply text, together with the spacing after it, so the client and the aligner never see it, and the deltas after it carry that style until the next tag; the [`dialog`](#dialog) puts the tag back only in the prompts it sends the model. A tag split across deltas is held until it is complete, and text that only began like a tag is sent once it is not one or the reply ends. A bracketed word that names no style stays in the text.

(openai_speech)=

**`openai_speech`**


Cuts the reply text into sentences and sends one streaming request per sentence to `<base_url>/audio/speech` with `model`, `voice`, `input`, `response_format: pcm`, `sample_rate: 24000`, `stream: true`, `language` when `language` is set, and `references: [{audio_path, text}]` when `reference_audio_path` is set, or the recording of the sentence's style from `styles` when the reply named one. The speech service resamples its audio to `sample_rate`, so a model with another rate, such as Fish Audio Drama 3 at 44.1 kHz, plays at the cascade's 24 kHz; audio whose `X-Sample-Rate` header names another rate fails the sentence. A sentence ends after a word ending in `.`, `!`, `?`, `;` or `…` (closing quotes and brackets included), after Chinese end punctuation followed by more text, or at a line end; a sentence longer than `max_sentence_words` is cut as that setting describes.

Every sentence is its own request, and Qwen3-TTS samples each request with a fresh seed. A CustomVoice speaker given by `voice` is held only by its speaker token, so its timbre moves from sentence to sentence and from turn to turn; a Base model cloning one `reference_audio_path` for every request keeps one voice, which is why the English profiles clone `examples/streaming_cascade/voices/vivian.wav`, a recording of the CustomVoice speaker Vivian, with its transcript as `reference_text`. With the transcript Base continues the recording, so the voice stays closer to `vivian.wav` than with the speaker embedding alone, but each sentence opens with about 0.4 s of room tone, and the profiles' `drop_quiet_start` keeps all but 50 ms of it out of the reply. `qwen3-asr-qwen3.8-27b-vivian-styles` sends the transcript of each style's recording and drops the quiet start the same way ([speaking styles](#speaking-styles)).

**TTS quality.** In a controlled, single-reviewer comparison, the 1.7B Base profile with `voices/vivian.wav` and no reference transcript reduced unacceptable timing-related anomalies from 5/60 CustomVoice/Vivian outputs to 0/60 Base outputs. This supports the tested configuration as a mitigation for slowdowns and abnormal pauses. The profiles now send the transcript, which this comparison did not cover.

Each request ends at its last word, so the sentences of a reply play with about 0.12 s between them, where Base reading the whole reply in one request leaves about 0.35 s (both measured with Base cloning `vivian.wav` with its transcript and each sentence's quiet start dropped). `sentence_pause_ms` adds silence before the audio of each sentence after the reply's first audio, but not between the parts of a sentence cut by `max_sentence_words`, after a title such as "Dr.", or after a sentence end inside a `<screen>` block that `skip_screen_blocks` leaves out, and the vivian profiles set it to 200, which brings the pause between sentences closer to the whole-reply one than anything else measured. Sending each sentence with the first words of the next one, and cutting its audio where the forced aligner put the sentence's end, also lengthens the pause but changes nothing else measured (sentence-final pitch and lengthening, error rate, UTMOS), costs 13 to 37% more synthesis for the audio it drops, and makes the sentence's end wait for the aligner. A lookahead inside the model would need the speech service to take more text for a running request, which `/v1/audio/speech` and the speech WebSocket do not.

`openai_speech` sends each sentence without its emoji, asterisks and backticks, a markdown link as its text alone, a bare URL as its host alone, and a markdown line without its heading, list or quote marker and with its table cells separated by commas, because a speech service reads them as stray sounds or a spelled-out URL, and can run on for 40 s or more after a marker or a table row. A sentence with no word left, such as one of only emoji or punctuation or a table's separator row, is not sent because the speech service answers it with an error, and its end still counts in `reply.progress`. A sentence tagged `English` is sent with its numbers written out as words, the way the forced-alignment worker reads them: a year as two pairs, spaced digit groups such as a phone number digit by digit, a decimal with `point`, and an ordinal such as `21st` as `twenty first`. With `skip_screen_blocks` it never sends what the reply puts between `<screen>` and `</screen>`, a block the reply leaves open included, nor a stray `</screen>`; their characters still count in `reply.progress`, and an aligner with the same option aligns each sentence without them. The reply text and the `reply.progress` offsets keep everything the model wrote. The profiles' system prompts also tell the language model to use neither markdown nor emoji.

| Option | Type | Default | Effect |
| --- | --- | --- | --- |
| `base_url` | string, `http://` or `https://` | required | The service, including `/v1`. |
| `model` | string | required | The `model` field. |
| `voice` | string | `default` | The `voice` field; for Qwen3-TTS CustomVoice a built-in speaker, `default` meaning `Vivian`. |
| `reference_audio_path` | string | `""` | A WAV the speech service reads, for voice cloning. |
| `reference_text` | string | `""` | The transcript of the reference, sent with it when set. |
| `styles` | object | `{}` | Maps a style name to `{audio_path, text}`, a recording and its transcript. A sentence the reply tagged with that style clones the recording instead of `reference_audio_path`, and a sentence of a style missing here clones `reference_audio_path`; a sentence takes the style of the last tag before its first word. |
| `language` | string | `""` | The language tag: empty sends none; `auto` tags every sentence with the dialog's session language, except a sentence whose script contradicts it, as in a reply the user asked for in another language, which is tagged by its script: `Japanese` for kana, `Korean` for hangul, `Chinese` for Chinese characters in a session that is not Chinese, Cantonese, Japanese or Korean, and `English` for Latin letters without those in one that is; a sentence whose Chinese, Japanese or Korean characters, each about one syllable, are no more than the syllables of its Latin words, such as "In Japanese, hello is こんにちは.", keeps the session language; any other name tags every sentence with that name. With a fixed name, and with `auto` in a reply the dialog names no language for, as before the session language is known or after a `configure` clears `dialog.language` before it is known, a sentence containing Chinese characters is tagged `Chinese`; `auto` tags the others `English`. |
| `supported_languages` | list of strings | the languages of Qwen3-TTS | The language tags the speech service takes, by default `Chinese`, `English`, `French`, `German`, `Italian`, `Japanese`, `Korean`, `Portuguese`, `Russian` and `Spanish`. With `language: auto`, a `dialog`'s `language` must be one of them, so set this for a service that speaks other languages. |
| `max_sentence_words` | integer > 0 | `24` | The most words sent in one request. A longer sentence is cut into requests of at most this many words and at least half as many, at a comma, colon or dash when one falls in that range; the first request of such a sentence waits for up to half as many words more, so its rest is never a word or two on its own. |
| `drop_quiet_start` | boolean | `false` | Start each request's audio 50 ms before its first sample above 0.01 of full scale and drop the quiet audio before that. A request whose audio never rises above that plays nothing, and its sentence end still counts in `reply.progress`. Off, every sample plays as the service sends it. |
| `sentence_pause_ms` | number ≥ 0 | `0` | Silence sent before the audio of each sentence after the reply's first audio, not between the parts of a sentence cut by `max_sentence_words`, after a title such as "Dr.", or after a sentence end inside a skipped `<screen>` block, and counted in `reply.progress`. A sentence that plays nothing, such as one `drop_quiet_start` drops whole, sends no pause. |
| `skip_screen_blocks` | boolean | `false` | Never send what the reply writes between `<screen>` and `</screen>`, a block the reply leaves open included, nor a stray `</screen>`; their characters still count in `reply.progress`. Give the `alignment` node the same value. Off, a screen tag is spoken like any other text. |
| `api_key_env` | string | `OPENAI_API_KEY` | As above. |
| `timeout_s` | number > 0 | `120` | The request timeout. |

(alignment)=

**`alignment`**


Reports how far into the reply text the reply audio has reached, as `reply.progress`, so the dialog can cut an interrupted reply where the listener stopped hearing it. It reads `["llm:text_delta", "tts:pcm_f32le", "tts:session", "dialog:session"]` in the profiles, and `input:session` too in the Qwen3-ASR profiles.

| Option | Type | Default | Effect |
| --- | --- | --- | --- |
| `method` | `sentence`, `forced` or `asr` | `sentence` | `sentence` reports the end of each spoken sentence; `forced` also reports the word ends the worker finds in each finished sentence; `asr` reports the sentence ends and, on a cut, the part of the sentence at the cut its transcript says. |
| `alignment_url` | string, `http://` or `https://`, or empty | `""` | The worker, for `forced`. |
| `heard_asr_url` | string, `http://` or `https://`, or empty | `""` | An OpenAI-compatible transcription service, including `/v1`, that recognizes the sentence at the cut; required for `asr`, optional for `forced`. |
| `heard_asr_model` | string | `""` | The `model` form field of those requests; set together with `heard_asr_url`. |
| `timeout_s` | number > 0 | `2` | The limit for one worker or transcription request; a sentence whose request fails or times out keeps only its sentence end. |
| `skip_screen_blocks` | boolean | `false` | Align and recognize each sentence without its screen blocks, for an `openai_speech` node that sets `skip_screen_blocks`. |

The dialog cuts an interrupted reply at the points `reply.progress` reports, up to the audio the graph sent to the client before the interruption, which the graph reports to the readers of the `tts` node's `session` output as `reply.delivered`. Before the audio of each sentence the `tts` node reports the language tag it sends with it as `reply.sentence`, which reaches the readers of its `session` and never the client, so the aligner aligns and recognizes every sentence, including one cut off partway, in the language it was spoken in, and a sentence sent without a tag in the reply's language. After a reply's last audio the `tts` node reports `reply.synthesized`, which also reaches the readers of its `session` and never the client: no more audio follows for that turn. The node's `turn.done` is held until the wall clock reaches the end of the reply's audio, so a node that renders from the audio, such as a `speech_video` stage, places a short reply by `reply.synthesized`. Without an `alignment` node the dialog takes `reply.progress` from the `tts` node, which reports the end of each sentence. With one, as in `qwen3-asr-qwen3-tts-vivian`, the `aligner` node reads `["llm:text_delta", "tts:pcm_f32le", "tts:session", "dialog:session", "input:session"]` and the dialog's `{kind: control, source: aligner, event: reply.progress}` input replaces the one from `tts`; a profile names exactly one source of `reply.progress`. Once the client's `conversation.item.truncate` arrives, the dialog reports every cut of that reply as `reply.heard` with `text_end`, the characters the history keeps, which reaches the client as `sglang.response.heard`.

`method: sentence` keeps the sentence ends, so a truncated reply keeps the sentences whose audio was played to the end and drops the sentence the listener was hearing. `method: forced` also sends each finished sentence and its audio to the worker at `alignment_url`, in the language it was spoken in, and reports the word ends it returns, so the cut can fall inside a sentence that finished; when the worker fails or exceeds `timeout_s`, that sentence keeps its sentence end. A sentence that an interruption cuts off before its audio is complete gets no word ends and counts as unheard in both methods.

`method: asr` keeps the sentence ends and, when a reply is cut, sends the audio of the sentence at the cut, from the sentence's start to the cut, as a WAV file in the language that sentence was spoken in to the `/audio/transcriptions` endpoint of the OpenAI-compatible service at `heard_asr_url` with `heard_asr_model`; the reply keeps the sentences before it and the longest prefix of that sentence's text the transcript says, with the punctuation that follows it. The cut is the client's `truncate` position and never past `reply.delivered`, the same cut the dialog makes, so the aligner reads `input:session` for the client's `truncate`. The match ignores case and punctuation, reads digits, English numbers up to twenty and ordinary Chinese numbers as the same number, and stops at the first word the transcript leaves out, repeats or says differently. When the request fails, exceeds `timeout_s` or the first words differ, the sentence counts as unheard. It needs no model beyond the profile's own recognizer. `method: forced` takes `heard_asr_url` and `heard_asr_model` too, and then recognizes the sentence at the cut only when no word end at or after the cut covers it, such as a sentence cut off before its audio was complete; `method: sentence` takes neither.

(stage-vad)=

**Stage `vad`**


Declared as `vad: {stages: [vad], inputs: [input]}`; reports `speech.started` and `speech.stopped` on `session`, and with `pause_duration_ms` set, `speech.paused` and `speech.resumed` on `session_internal`, which only graph nodes read; a `speech.paused` carries the session's `silence_duration_ms`. With a `{kind: control, source: asr, event: speech.pause.complete}` input it also takes the marks of that recognizer's [`turn_end_judge`](#openai_transcription): a mark for the pause it reported last ends the utterance once the mark's `silence_duration_ms` of silence has passed, when that is shorter than its own, and a mark for a pause the speaker talked through or for an utterance that already ended changes nothing. Its defaults apply to every session and a session's `turn_detection` overrides them; set them under `stages.vad.factory` or as `--vad.factory.<option>`.

| Option | Type | Default | Effect |
| --- | --- | --- | --- |
| `threshold` | number 0 to 1 | `0.5` | Speech probability above which a frame is speech. |
| `prefix_padding_ms` | integer ≥ 0 | `300` | Audio before the first speech frame that belongs to the utterance. |
| `silence_duration_ms` | integer ≥ 0 | `800` | Silence that ends an utterance. |
| `background_margin_db` | number ≥ 0 or `null` | `6` | A voice this many dB quieter than the last utterance starts no speech, so it neither opens a turn nor interrupts the reply. `null` hears every voice. A session's `turn_detection` does not change it. |
| `pause_duration_ms` | integer > 0 or `null` | `null` | Silence after which the stage reports `speech.paused`, and speech before the stop then reports `speech.resumed`. A pause not shorter than the silence that ends the utterance reports nothing, and `null` reports none. A session's `turn_detection` does not change it. |
| `min_speech_duration_ms` | integer 0 to 1000 | `0` | Require consecutive speech, rounded up to whole 32 ms frames. The background margin uses their mean power. At `0` one frame suffices. A longer window delays interruptions. The maximum is half the recognizer's 2000 ms audio lookback. |
| `max_open_sessions` | integer ≥ 1 | `16` | Sessions the detector holds at once. |
| `max_concurrency` | integer ≥ 1 | `4` | Sessions it processes at once. |

(stage-turn_detection)=

**Stage `turn_detection`**


Declared as `turn_detection: {stages: [turn_detection], inputs: ["input:pcm16", "input:session"]}`; it owns Silero VAD and semantic turn decisions in one SessionScheduler, and reports the turn's `speech.started` and `speech.stopped` to recognizers and dialog. A session's `turn_detection` overrides VAD settings and `eagerness`; set the options under `stages.turn_detection.factory` or as `--turn_detection.factory.<option>`.

| Option | Type | Default | Effect |
| --- | --- | --- | --- |
| `model_path` | string | `pipecat-ai/smart-turn-v3` | The Smart Turn ONNX file, its directory, or the Hugging Face repository holding `smart-turn-v3.2-gpu.onnx`. |
| `eagerness` | `low`, `medium` or `high` | `medium` | How readily a pause ends the turn: the silence a confident, a likely and an unlikely end of turn needs. |
| `threshold` | number 0 to 1 | `0.5` | Speech probability above which a frame is speech. |
| `prefix_padding_ms` | integer ≥ 0 | `300` | Audio before the first speech frame that belongs to the utterance. |
| `silence_duration_ms` | integer ≥ 0 | `800` | Silence that produces a VAD candidate boundary; the profile sets `160` for semantic scoring. |
| `background_margin_db` | number ≥ 0 or `null` | `6` | A voice this many dB quieter than the last utterance starts no speech. |
| `min_speech_duration_ms` | integer 0 to 1000 | `0` | Speech that must last without a pause before it opens a turn, as on the `vad` stage. Speech that resumes a held semantic pause continues the turn from its first frame. |
| `max_open_sessions` | integer ≥ 1 | `16` | Sessions the node holds at once. |
| `max_concurrency` | integer ≥ 1 | `4` | Sessions it processes at once. |

(stage-asr)=

**Stage `asr`**


Declared as `asr: {stages: [asr], inputs: ["input:pcm16"]}`; runs Nemotron 3.5 streaming ASR on the GPU set by `stages.asr.gpu` (default 0) and produces the running `text` a `running_transcript` node reads.

(stage-ellsa2_motion)=

**Stage `ellsa2_motion`**


Declared as `motion: {stages: [ellsa2_motion], inputs: ["input:pcm16", "tts:pcm_f32le", {kind: control, source: dialog, event: interrupt}]}` with `session_publish: {motion: [smplh_flame_motion]}`; runs the ELLSA 2 Standalone generator (`tsinghua-ee/ELLSA2`, Apache-2.0) on the GPU set by `stages.ellsa2_motion.gpu` (default 0) and publishes the agent's upper-body, hand and face motion, listening included, on the port `("motion", "smplh_flame_motion", {"fps": 30, "follows_replies": true, "reply_media_wait_ms": 1000})`: one chunk of 24 frames per 0.8 s block, stamped with the block's start on the Session input timeline, each frame 264 float32 values (SMPL-H axis-angle pose in joint order, root and legs at rest, then the 108-D FLAME motion code), with the turn of the reply audio it shows. The user's audio is the model's partner stream and the reply audio its target stream; a reply starts on a block boundary, and an interrupt cuts it at the next block. The blocks from the cut on carry no turn, so the motion that closes the reply reaches the client, while the interrupted turn's block still generating is dropped and the client keeps the last pose until the next block. A block needs the user's audio up to its end, so while that audio streams the node never generates ahead of it, and a block's motion arrives one block plus the generation time (about 0.1 s on an H100) after the audio it belongs to starts; a client that plays both holds a reply's audio until the reply's first motion frame is due, at most `reply_media_wait_ms`. The cascade playground poses an SMPL-X body in the browser from each frame, mapping it as the reference's SMPL-X rendering does, and times a reply's motion from the start of its voice; without the SMPL-X model, which has its own non-commercial license, it draws a stick figure. `qwen3-asr-qwen3-tts-base-clone-motion` is the bundled profile, and [ELLSA 2](../cookbook/ellsa2.md) covers launching it.

| Option | Type | Default | Effect |
| --- | --- | --- | --- |
| `model_path` | string | `tsinghua-ee/ELLSA2` | The checkpoint, a Hub repository or a local copy with `standalone_generator/` and `tokenizers/`. |
| `data_path` | string | `tsinghua-ee/ELLSA2_data` | Where the style clip is read: the Hub dataset or a local directory with `testset/style/` and `testset/style_flame/`. The dataset's clips come from Seamless Interaction (CC BY-NC 4.0) and are downloaded at startup, not shipped. |
| `style` | string | `r2d_00073` | The style clip whose first 612 frames every session of the stage moves like. |
| `speech_sample_rate_hz` | integer > 0 | required | The rate of the speech node's `pcm_f32le` audio; 24000 for `openai_speech`. |
| `max_open_sessions` | integer ≥ 1 | `1` | Sessions the node holds at once; every block of every session runs, in order, on one worker. The bundled profile sets 6, what one H100 80GB keeps up with beside the profile's services; the stage alone holds 8 at 90 ms a block. |

The node runs the audio encoder and the backbone with SDPA and without cuDNN attention, so the same audio gives the same motion in every server process. With the reference's kernels and pinned libraries the node's codes equal the reference's on all 138 test clips; with the node's own kernels the greedy codes differ from the first block, because the two best logits of a step are often near a tie. To verify, run `python -m benchmarks.eval.ellsa2_parity` against the reference implementation's outputs (by default with the reference's kernels, FlashAttention 2 in the encoder and cuDNN attention in the backbone; `--encoder-attn-implementation sdpa --no-cudnn-attention` checks the node's own), `python -m benchmarks.eval.ellsa2_streaming` for the per-block latency and the session capacity of a GPU, and `python -m benchmarks.eval.ellsa2_motion_e2e` against a running profile for one conversation over `/v1/realtime` or `/v1/session`.

(stage-speech_video)=

**Stage `speech_video`**


Declared as `speech_video: {stages: [speech_video], inputs: ["input:pcm16", "tts:pcm_f32le", "tts:session", {kind: control, source: dialog, event: interrupt}]}` with `session_publish: {speech_video: [jpeg_frame]}`; a GPU stage that animates a talking head from the agent's reply audio and publishes it on the port `("video", "jpeg_frame", {"fps", "reply_media_wait_ms", "chunk_ms", "width", "height", "avatar_settings"})`: one JPEG per frame at the configured size, stamped on the Session input timeline, with the turn of the reply audio it shows; an empty payload keeps the previous picture. The user's audio is only the node's clock. With the default `idle_mode: hold`, while the agent is silent the node publishes empty frames after the Session's first frame, which carries the stage's idle picture. With `idle_mode: loop`, the stage encodes a prepared multi-frame avatar once at startup, caches those JPEGs, and publishes the forward and reverse sequence while the agent is silent. Each Session advances its own position. A single portrait uses `hold`, even when preparation produces two identical frames. When speech resumes in loop mode, MuseTalk continues from the current pose and fades in the lip movements over the first three frames. A reply starts on the first frame `render_lead_ms` past the frame the node has reached, once a chunk of it and the look-ahead arrived, the speech node reported its last audio with `reply.synthesized`, its turn ended, or its audio stopped arriving for a chunk's time; its chunks render from there as soon as the audio their window reads is in, no further ahead of the user's audio than `max_output_lead_ms`, the lead the reply's audio is delivered with, and keep rendering `tail_ms` past it. An interrupt cuts the reply where the user heard it end: the chunk that point falls in and the chunks rendered after it are taken back, that chunk is rendered again with the reply's audio ended there, and the next reply starts after it. The frames rendered past the cut carry no turn, so the frames that close the mouth reach the client while the cut reply's own frames are dropped. `reply_media_wait_ms` is `chunk_ms + lookahead_ms + render_lead_ms`, how long after a reply's first audio its first frame is due when that audio arrives in real time and the node has not rendered ahead of the user's audio; the cascade playground holds the reply's audio for that frame at most that long, so a frame due later starts after the voice. `avatar_settings` lists the fields of a Session's avatar the stage renders by: none for the `speech_video` stage, `image` and `seed` for the `flashhead` stage, and `image`, `prompt` and `seed` for the `liveact` stage. A stage refuses at open a Session whose avatar sets a field outside its list, and a Session that sets no avatar opens on every stage.

The stage runs MuseTalk 1.5 (`TMElyralab/MuseTalk`, MIT) in its own process on the GPU of `stages.speech_video.gpu` (default 0), with its weights from the Hugging Face repositories `TMElyralab/MuseTalk` (`musetalkV15/`), `stabilityai/sd-vae-ft-mse` and `openai/whisper-tiny`. Each speech chunk takes the steps of MuseTalk's realtime inference: Whisper-tiny features of the chunk's window (one second before the chunk, the chunk and the 80 ms after it, as a frame's features reach two frames to each side), one UNet step per frame on the avatar frame's latents, the VAE decoder, and the face blended back into the avatar frame through its mask. The UNet and the VAE decoder are compiled with `torch.compile` while the stage starts. Speech frames follow the avatar sequence from chunk to chunk. In hold mode, silence shows the avatar's first frame with its mouth redrawn from silence. In loop mode, silence shows the cached prepared frames and speech fades in from the pose currently reached by that loop. An error rendering or publishing a chunk fails that chunk's Session; the stage's other Sessions go on. [MuseTalk](../cookbook/musetalk.md) covers avatar preparation and launching the profile.

The avatar is a directory prepared once from a portrait video, an image or a directory of PNG frames, holding what MuseTalk's realtime mode writes with `preparation: True`: `full_imgs/`, `mask/`, `coords.pkl`, `mask_coords.pkl` and `latents.pt`. Prepare it on a GPU with

```bash
python -m sglang_omni.models.musetalk.prepare /path/to/portrait.mp4 /path/to/prepared/avatar
```

which runs MuseTalk's preparation in-process: the S3FD face detector, the DWPose landmarks, the BiSeNet face parser and the SD VAE encoder, with weights from their releases. The stage scales the avatar to `width` once at start.

| Option | Type | Default | Effect |
| --- | --- | --- | --- |
| `avatar_dir` | string | required | The prepared avatar. |
| `speech_sample_rate_hz` | integer > 0 | required | The rate of the speech node's `pcm_f32le` audio; 24000 for `openai_speech`. |
| `idle_mode` | `hold` or `loop` | `hold` | `hold` publishes empty payloads after the first idle picture. `loop` caches a prepared multi-frame avatar and publishes it while listening. A single portrait uses hold behavior. |
| `render_lead_ms` | number ≥ 0 | `chunk_ms` | How far past the frame the node has reached a reply starts, so a reply's first frame is rendered when it is due. |
| `width`, `height` | integers | 512, 512 | The frame size the port advertises; the avatar scaled to `width` must be `height` high. |
| `chunk_ms` | number > 0 | `200` | A whole number of 40 ms frames. |
| `tail_ms` | number ≥ 0 | `0` | Chunks keep rendering this long past a reply, so the mouth settles before the picture holds. |
| `max_open_sessions` | integer ≥ 1 | `1` | Sessions the stage holds; its one renderer draws one chunk at a time. |

`qwen3-asr-inkling-2-mini-vivian-tts-tool-musetalk-one-gpu` runs the avatar cascade on one H100 80 GB, and `qwen3-asr-inkling-2-mini-vivian-tts-tool-musetalk` runs it on two GPUs with the language model on a GPU of its own. Each serves one Session at a time:

```bash
sgl-omni serve --config examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool-musetalk-one-gpu/launch.yaml \
  --speech_video.factory.avatar_dir /path/to/prepared/avatar --enable-realtime
```

The cascade playground draws the frames in place of the orb.

(stage-flashhead)=

**Stage `flashhead`**

Declared as `speech_video: {stages: [flashhead], inputs: ["input:pcm16", "tts:pcm_f32le", "tts:session", {kind: control, source: dialog, event: interrupt}]}` with `session_publish: {speech_video: [jpeg_frame]}`; the node places, renders ahead, interrupts and publishes as the [`speech_video` stage](#stage-speech_video) does, on the same port, with no look-ahead, so `reply_media_wait_ms` is `chunk_ms + render_lead_ms`. A chunk starts rendering `render_lead_ms` before its first frame is due, so the node renders up to `chunk_ms + render_lead_ms` ahead of the user's audio where the Session's `max_output_lead_ms` is less.

The stage runs SoulX-FlashHead Lite (`Soul-AILab/SoulX-FlashHead`, Apache 2.0) in its own process on the GPU of `stages.flashhead.gpu` (default 0), with its weights from the Hugging Face repositories `Soul-AILab/SoulX-FlashHead-1_3B` (`Model_Lite/` and `VAE_LTX/`, the LTX-Video 0.9 VAE under OpenRAIL-M) and `facebook/wav2vec2-base-960h`. Each chunk takes the steps of FlashHead's streaming mode: wav2vec 2.0 features of the last 8 s of speech, resampled to 25 fps, five frames of them around each frame; four denoising steps of the 1.3B transformer over the chunk's frames after the previous chunk's last 9, whose latents it holds fixed; the LTX VAE decoder; and the colors matched to the portrait's. The latents of the chunk's last 9 frames and two generators, one for the diffusion noise and one for the sample that makes those latents, carry the Session to its next chunk, and an interrupt that takes back chunks restores them. The transformer and the VAE are compiled with `torch.compile` while the stage starts. Before a Session's first reply the picture is the portrait; after a reply it holds the reply's last rendered frame. The portrait is turned upright by its EXIF orientation, and a transparent background shows as the color stored under it. [FlashHead](../cookbook/flashhead.md) covers launching the profile.

| Option | Type | Default | Effect |
| --- | --- | --- | --- |
| `portrait` | string | required | The portrait image; scaled to cover 512×512 and center-cropped. |
| `speech_sample_rate_hz` | integer > 0 | required | The rate of the speech node's `pcm_f32le` audio; 24000 for `openai_speech`. |
| `render_lead_ms` | number ≥ 0 | `960` | How far past the frame the node has reached a reply starts, so a reply's first frame is rendered when it is due. |
| `tail_ms` | number ≥ 0 | `0` | Chunks keep rendering this long past a reply, so the mouth settles before the picture holds. |
| `max_open_sessions` | integer ≥ 1 | `1` | Sessions the stage holds; its one renderer draws one chunk at a time. |

`qwen3-asr-inkling-2-mini-vivian-tts-tool-flashhead` is the bundled profile; it serves two Sessions at a time:

```bash
sgl-omni serve --config examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool-flashhead/launch.yaml \
  --flashhead.factory.portrait /path/to/portrait.png --enable-realtime
```

(stage-liveact)=

**Stage `liveact`**

Declared as `speech_video: {stages: [liveact], inputs: ["input:pcm16", "tts:pcm_f32le", "tts:session", {kind: control, source: dialog, event: interrupt}]}` with `session_publish: {speech_video: [jpeg_frame]}`; a GPU stage that publishes the same `jpeg_frame` port as the [`speech_video` stage](#stage-speech_video), at 20 fps in chunks of 1.6 s, and places, renders ahead and publishes as that stage does. A chunk starts rendering `render_lead_ms` before its first frame is due, so the node renders up to `chunk_ms + render_lead_ms` ahead of the user's audio where the Session's `max_output_lead_ms` is less. A chunk takes most of its length to render, so a reply's first chunk starts on the reply's first frame, and the held frames before it go out at once; a chunk started earlier would hold silence and leave the reply's second chunk late.

The stage runs SoulX-LiveAct (`Soul-AILab/LiveAct`, Apache-2.0) in its own process on the GPU of `stages.liveact.gpu` (default 0), with its weights from the Hugging Face repositories `Soul-AILab/LiveAct` and `TencentGameMate/chinese-wav2vec2-base`. Each chunk takes one block of the authors' streaming inference (`generate.py --steam_audio`): the wav2vec2 features of the chunk's window (1.05 s before the chunk, the chunk and the 100 ms after it), sped up by SoX's `tempo` 1.25 as the authors do, three denoising steps of eight latent frames against the KV cache and its compressed memory, and the VAE decoder over the block, its causal cache carried on from the block before, as the whole video would decode (the authors decode the last three latents of the block before again). With `fp8` on H100 and H200, the transformer blocks' linear layers run in FP8 e4m3, with a scale per token and per output channel. The frames are JPEG-encoded on the GPU. With `prime`, the block that reads the portrait runs on silence when a Session opens, so its first chunk runs one block; without it, a Session's first chunk also runs that block, on the 1.05 s of audio before the chunk. The stage shows none of that block's frames; `generate.py` runs it on the first 1.05 s of the speech and shows its 21 frames. The KV caches, the compressed memory and the decoder's causal cache stay in the model, which never goes back, so an interrupt takes no chunk back: the reply ends where the user heard it end, the picture holds, and the stage renders its next chunk from the first frame it can still deliver in time, `render_lead_ms` after the user's audio, with silence in it so the mouth closes; a reply cut before its first frame leaves no chunk. Where the cursor goes back, the node publishes frames again at stamps it already published: held frames keep the previous picture, and the chunk that closes the mouth replaces the frames rendered ahead. The picture after the cut continues the last block the model rendered, which the user may not have seen. The stage's prompt (T5, on the CPU, or on the GPU with `t5_device: gpu`) and portrait (CLIP and the VAE encoder, turned upright by its EXIF orientation) are encoded at start, and the stage keeps T5 there and CLIP on its first GPU, or with `clip_offload` on the CPU, moved to the GPU only to encode a Session's picture. A Session sets its own avatar as `avatar` in the `params` of its `/v1/session` open frame, or as `session.sglang.avatar` in its first `/v1/realtime` `session.update`: `image`, a PNG or JPEG picture of at most 8 MiB and 50 megapixels whose longer side is at most 4 times its shorter side, as `{"media_type", "data"}` (`data` as bytes or base64 text over `/v1/session`, base64 text over `/v1/realtime`), scaled to cover `width` x `height` and cropped around its center like the stage's portrait; `prompt`, the text prompt, at most 2000 characters; and `seed`, where the Session's noise starts, from 0 to 2^64 - 1, 42 by default. The avatar is fixed for the Session, and a field it leaves out is the stage's. A Session with its own picture shows it, scaled and cropped the same way, as its first picture, until its first reply. The first GPU encodes a Session's prompt and picture and keeps the encodings of the last 16 prompts; every GPU makes the Session's cross-attention context and portrait condition from them when the Session opens; its first chunk waits for them, and a Session that sets neither prompt nor image renders from the stage's. If the encoding fails, the Session fails with the error at its next audio, or at once when its first chunk was already taken, not at its first reply. The stage holds one Session, as the caches hold one. With `allow_child_processes: true` and two `runtime_gpu_ids`, the stage starts a process on the second GPU and the transformer splits its attention heads over the two; each GPU keeps its heads' KV cache, decodes a band of the frames' rows, and the GPUs gather each other's bands, the first GPU publishing the frames. The memory then follows the authors' two-GPU code, which compresses each GPU's frames apart. [SoulX-LiveAct](../cookbook/liveact.md) covers launching the profile.

| Option | Type | Default | Effect |
| --- | --- | --- | --- |
| `image` | string | required | The portrait, scaled to cover the frame and cropped around its center. |
| `speech_sample_rate_hz` | integer > 0 | required | The rate of the speech node's `pcm_f32le` audio; 24000 for `openai_speech`. |
| `prompt` | string | `一个人在说话` | The text prompt. |
| `render_lead_ms` | number ≥ 0 | `1600` | How far past the frame the node has reached a reply starts. |
| `width`, `height` | integers | 416, 720 | The frame size, multiples of 16. |
| `tail_ms` | number ≥ 0 | `0` | Chunks keep rendering this long past a reply. |
| `runtime_gpu_ids` | list of one or two integers | the stage GPU | The GPUs the stage runs on, starting with `gpu`; two need `allow_child_processes: true`. |
| `fp8` | boolean | `true` | On H100 and H200, the transformer blocks' linear layers run in FP8. |
| `prime` | boolean | `true` | The block that reads the portrait runs on silence when a Session opens, not on its first chunk. |
| `t5_device` | `cpu` or `gpu` | `cpu` | Where T5 lives and encodes prompts; `gpu` takes about 11 GB more of the first GPU and encodes a new prompt well under a second instead of about 5 s. |
| `clip_offload` | boolean | `false` | CLIP stays on the CPU and moves to the first GPU only to encode a Session's picture, about 1.1 GiB less GPU memory; a new picture takes slightly longer. |

`qwen3-asr-inkling-2-mini-vivian-tts-tool-liveact` is the bundled profile; it runs the stage on GPUs 2 and 3 with `render_lead_ms: 1200`, above a chunk's render time, so a reply's first frame is rendered when it is due:

```bash
sgl-omni serve --config examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool-liveact/launch.yaml \
  --liveact.factory.image /path/to/portrait.png --enable-realtime
```

(stage-liveavatar)=

**Stage `liveavatar`**

Declared as `liveavatar: {stages: [liveavatar], inputs: ["input:pcm16", "tts:pcm_f32le", "tts:session", {kind: control, source: dialog, event: interrupt}]}` with `session_publish: {liveavatar: [jpeg_frame]}`; the node places, renders ahead, interrupts and publishes as the [`speech_video` stage](#stage-speech_video) does, on the same port, from one reference picture instead of a prepared avatar. A chunk starts rendering `render_lead_ms` before its first frame is due, so the node renders up to `chunk_ms + render_lead_ms` ahead of the user's audio where the Session's `max_output_lead_ms` is less. The DiT GPUs denoise a block while the decoding GPU decodes the block before it, so two blocks are in flight. A block takes longer than its 480 ms to come back, so a reply's first block starts on the reply's first frame, and the held frames before it go out at once; a block started earlier would hold silence and leave the reply's second block late.

The stage runs Live Avatar (`Alibaba-Quark/LiveAvatar`, Apache 2.0): Wan2.2-S2V-14B (`Wan-AI/Wan2.2-S2V-14B`) with the `Quark-Vision/Live-Avatar` LoRA merged and its linear layers in FP8, the Wan2.1 VAE through SGLang's `AutoencoderKLWan`, wav2vec2 audio features and the UMT5 prompt encoding. Each 480 ms chunk is one causal block of three latent frames, denoised in four steps against the KV cache of the blocks before it and an attention sink of the reference picture, then decoded to 12 frames. The stage process starts one child process per GPU of `runtime_gpu_ids`: the last decodes and encodes the JPEGs, and the others split the DiT's attention heads (Ulysses sequence parallelism), so their number divides 40. The first clip's sink depends only on the picture and the prompt, so the stage's is filled once at start; the first block of the second clip refills the sink from the first block's clean first frame, so five silent blocks render when a Session opens. A Session that brings its own `avatar` picture or prompt has them encoded and the sink filled from them when it opens, and its `seed` seeds its noise and reference distances. The KV cache, the sink and the decoder's causal cache stay on the GPUs, so no block renders again: an interrupted reply ends where the user heard it end, and the next block renders from the first frame that can still arrive in time. The stage process ends when one GPU's process fails a step or exits. The DiT and the decoder are compiled with `torch.compile` while the stage starts. The picture is turned upright by its EXIF orientation. The stage serves one Session at a time. [Live Avatar](../cookbook/liveavatar.md) covers launching the profile.

| Option | Type | Default | Effect |
| --- | --- | --- | --- |
| `image` | string | required | The reference picture, scaled by its short side and cropped at its center. |
| `prompt` | string | required | What the video shows. |
| `speech_sample_rate_hz` | integer > 0 | required | The rate of the speech node's `pcm_f32le` audio; 24000 for `openai_speech`. |
| `width`, `height` | multiples of 64 | from the picture | The frame size, given together; without them the picture's shape is fitted into the authors' 720 × 400 area in multiples of 64. |
| `render_lead_ms` | number ≥ 0 | `1600` | How far past the frame the node has reached a reply starts. |
| `tail_ms` | number ≥ 0 | `0` | Blocks keep rendering this long past a reply. |
| `fp8` | boolean | `true` | The DiT's linear layers in FP8, as the authors' real-time scripts run them; `false` keeps bf16. |
| `prime_session` | boolean | `true` | Five silent blocks render when a Session opens, so the block that refills the sink is past before the first reply. |
| `seed` | integer from 0 to 2^64 - 1 | `420` | Seeds each clip's noise and the reference distances, as the authors' `--base_seed`. |

`qwen3-asr-inkling-2-mini-vivian-tts-tool-liveavatar` is the bundled profile:

```bash
sgl-omni serve --config examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool-liveavatar/launch.yaml \
  --liveavatar.factory.image /path/to/portrait.jpg --liveavatar.factory.prompt "<what the video shows>" --enable-realtime
```

(compatibility-and-constraints)=

### Compatibility and Constraints


(rejected-when-the-profile-loads)=

**Rejected when the profile loads**


Each rule is followed by the error it raises.

- A node names both `stages` and a `kind`, or neither — `a session node names either stages or a kind`.
- A stage route with options beside `stages` — `options [...] belong to a node of a kind`.
- An unknown `kind` — `unknown component kind '<kind>'`.
- An option the kind does not have — `Extra inputs are not permitted`.
- A missing required option (`base_url`, `model`) — `Field required`.
- A node name of a kind that is not lowercase letters, digits and `_` starting with a letter — `String should match pattern '^[a-z][a-z0-9_]*$'`.
- A node named `input` — `'input' names the session input, not a node`.
- No node reads `input` — `no node reads 'input'`.
- A node reads itself — `node '<name>' reads itself`.
- An input names a node that does not exist — `node '<name>' reads unknown inputs [...]`.
- A `<node>:<format>` input that the source does not produce or the reader does not consume — `node '<name>' cannot take [...]`.
- A required format no input produces (every consumed format except `session`, such as `messages` for `openai_chat`) — `no input of node '<name>' produces [...]`.
- A cycle of data edges without a `feedback: true` input — `nodes [...] form a cycle of data edges; declare the input that closes it with feedback: true`.
- A `feedback` edge with `overflow: block` — `the feedback edge from '<source>' into '<name>' must not block`.
- Two different bounds on inputs from one source — `node '<name>' bounds its edge from '<source>' twice`.
- A node takes `reply.progress` on control edges from two sources — `node '<name>' takes reply.progress from [...]; one source reports it`.
- A node reads `reply.progress` of a source as data (the `alignment` kind does) while a control edge takes the same event from that source — `node '<name>' reads ['<source>:reply.progress'] as data, but a control edge takes them`.
- A `dialog` whose `interrupt` no node that publishes audio takes on a control edge with its `session` read by the dialog, in a profile that publishes audio or where some node takes that `interrupt` — `node '<name>' waits for reply.delivered after it interrupts a reply: ...`.
- `session_publish` names an unknown node — `publish names unknown nodes [...]`.
- `session_publish` lists a format the node does not produce — `node '<name>' does not produce [...]`.
- No published `session` of `openai_chat` or `openai_speech` while a `dialog` exists — `no published node ends turns`.
- Both `openai_chat` and `openai_speech` publish `session` — `turns end twice: [...] all publish turn.done`.
- A `dialog` whose `session` is not published — `nodes [...] open turns and must publish 'session'`.
- A stage name other than `vad` or `asr` — `no stage group serves the stages [...]`.
- `base_url` of `realtime_transcription` not `ws://` or `wss://`, or of the other service kinds not `http://` or `https://` — `String should match pattern ...`.
- `method: forced` without `alignment_url` — `the forced method needs alignment_url`.
- `alignment_url` with a method other than `forced` — `alignment_url belongs to the forced method`.
- Only one of `heard_asr_url` and `heard_asr_model` — `heard_asr_url and heard_asr_model go together`.
- `method: asr` without them — `the asr method needs heard_asr_url and heard_asr_model`.
- `heard_asr_url` with `method: sentence` — `heard_asr_url belongs to the asr and forced methods`.
- `extra_body` sets `model`, `messages`, `stream`, `max_tokens`, `temperature`, `tools`, `tool_choice` or `continue_final_message` — `extra_body cannot set [...]`.
- A `turn_end_judge` whose `extra_body` sets one of those fields — `extra_body cannot set [...]`.
- A `turn_end_judge` whose node is not the source of a `speech.pause.complete` control edge into the `vad` node, or that edge from a node without a `turn_end_judge` — `nodes [...] set turn_end_judge, but the vad node takes speech.pause.complete on a control edge from [...]; each needs the other`.
- A `dialog` `language` that is not one of the `supported_languages` of an `openai_speech` node with `language: auto`, also when an open frame or a `configure` sets either — `language '<language>' of node '<name>' is not one of the supported_languages of node '<name>': [...]`.
- `temperature` outside 0 to 2, a non-positive `max_tokens`, `max_sentence_words`, `max_history_chars`, `max_text_chars` or `timeout_s`, or a negative `tail_ms` or `sentence_pause_ms` — a pydantic range error naming the field.
- Two `services` with one name or one port — `services must have distinct names and ports`.
- An empty `model_path` — `Model path is required`.

(rejected-on-the-command-line-or-at-startup)=

**Rejected on the command line or at startup**


- `--stages.<...>` — `the stages. prefix is implied on the command line; write --<...>`.
- `--services.0.<...>` — `services is addressed by name, not by index`.
- A flag naming a group instead of a value — `addresses a settings group, not a single value`.
- `--mem-fraction-static` — `--mem-fraction-static requires a pipeline with at least one SGLang engine stage`.
- A `speech_video` stage without `factory.avatar_dir` — `stage speech_video needs factory.avatar_dir, a directory prepared with python -m sglang_omni.models.musetalk.prepare`.
- An `avatar_dir` that does not exist or has no PNG frames in `full_imgs/` — `<avatar_dir> is not a complete prepared MuseTalk avatar`.
- An avatar whose frame height at `width` does not round to `height` — `the avatar at <avatar_dir> is <width>x<scaled height> at width <width>, not <width>x<height>`.
- A `liveact` stage without `factory.image` — `stage liveact needs factory.image, the path of the portrait to animate`; an `image` that is not a picture, or one cut short, fails as PIL fails to decode it.
- A `liveact` stage without `factory.speech_sample_rate_hz` — `stage liveact needs factory.speech_sample_rate_hz, the sample rate of the speech it renders`.
- A service that exits or does not answer `/v1/models` on its port — the service errors under {ref}`Services and Launch Modes <services-and-launch-modes>`.
- A service whose `CUDA_VISIBLE_DEVICES` index reaches past the server's list — the service error under {ref}`Several GPUs <several-gpus>`.
- A node whose service does not answer its probe: `openai_transcription`, `openai_chat` and `openai_speech` request `<base_url>/models`, `openai_chat` then streams one token sampled with the node's settings, `realtime_transcription` requests `/v1/models` on the `http` form of its `base_url`, a forced `alignment` requests `<alignment_url>/health` and then aligns one second of silence, and an `alignment` with `heard_asr_url` requests `<heard_asr_url>/models` — `cannot reach <url>: ...` or `<url> answered <status>`, or the error of the chat token's completion, and the server stops.

(rejected-in-a-realtime-session)=

**Rejected in a realtime session**

During initial session opening, only a capacity rejection is reported as `admission_rejected` with `sglang.fatal: false`; the client may retry `session.update` on the same WebSocket before sending audio, within the admission deadline. If opening exceeds its own deadline, the server sends fatal `session_open_timeout` and closes the session. This differs from `session_update_timeout`, which limits the wait for an initial update or retryable admission; an admission already in progress may finish after that deadline. The separate pipeline idle fallback reports `session_idle_timeout`. Other initialization failures close the session with their known error code, or `internal` when no specific code is available. Configuration negotiation errors below retain their existing request-error behavior.

- A sampling parameter other than `temperature` and `max_new_tokens_per_unit` — `unsupported sampling parameters: ...`.
- A field other than the hot ones in {ref}`Session settings <session-settings>` changed after the first `session.update`, or `instructions` or `sglang.sampling` in a profile whose capabilities report `supports_instruction_updates` or `supports_sampling_updates` as false — `session field is frozen`.
- `instructions` longer than 65536 characters — `instructions exceed context or have invalid type`.
- A `model` other than the deployment's — `model differs from deployment`.
- An audio format other than 16 kHz input or 24 kHz output PCM — `unsupported PCM format or sample rate`.
- A `turn_detection` with a `type` other than `server_vad`, or other than `server_vad` and `semantic_vad` in a profile with a `turn_detection` node — `turn detection type is unavailable`; any non-null `turn_detection` in a profile without a `vad` node — `VAD is only available for turn-based sessions`.
- `nodes` in `session.update` — `invalid session configuration`.
- `response.create` — `manual turn commands are not granted`.
- `response.cancel` in a profile where no node takes `interrupt` from `input` on a control edge — `no node takes the control 'interrupt' from 'input'`.
- A new session beyond the `max_sessions` (16 unless the profile or `--max_sessions` sets another) that every cascade node holds at once — the first `session.update` is refused with `admission_rejected`.
- A `session.update` that changes `instructions`, or a `configure` that changes a node, while the user is speaking, between `speech_started` and `speech_stopped` — the session fails with `cannot replace '<node>' while speech is in progress`.

(rejected-by-the-speech-service)=

**Rejected by the speech service**


The speech service validates each sentence request, and a rejected request fails the session.

- Qwen3-TTS CustomVoice with `reference_audio_path` — `references are not supported by this model`.
- Qwen3-TTS CustomVoice with a `voice` that is not one of its speakers — `Unknown voice '<voice>'. Supported voices: default, ...`.
- Qwen3-TTS Base without `reference_audio_path` — `Qwen3-TTS Base requires reference audio via ref_audio or references[0].audio_path`. With a reference but no `reference_text`, Base clones from the speaker embedding of the recording alone.
- A `language` tag the service does not speak, including a language name the recognizer reported under `language: auto` — `language must be one of: ...`. Qwen3-TTS speaks Chinese, English, Japanese, Korean, German, French, Russian, Portuguese, Spanish and Italian.
- A speech service that does not stream 24 kHz PCM with an `X-Sample-Rate` header — `speech service sent no X-Sample-Rate header, so its PCM rate is unknown` or `speech service streams <rate> Hz, expected 24000`.

(runtime-limits)=

**Runtime limits**


- A conversation whose history, next utterance and `max_text_chars` together exceed `max_history_chars` — `conversation exceeds max_history_chars; open a new session`, and the session fails. With the defaults this happens once the history passes about 49500 characters.
- An utterance transcript or a reply longer than `max_text_chars` — `transcript exceeds max_text_chars` or `reply exceeds max_text_chars`.
- A language model stream that stops for a reason other than `stop` or `length` — `LLM stopped with <reason>`; one that ends without a finish reason — `LLM stream ended before completion`.
- A client that stops reading while `max_pending_output_chunks` or `max_pending_output_bytes` of output wait — the session fails naming the limit.

Every failure ends the realtime session with an `error` event.

(allowed-with-consequences)=

**Allowed, with consequences**


- Without an `alignment` node, the dialog's `reply.progress` control edge comes from `tts`, which reports sentence ends, so an interrupted reply is cut at the end of the last sentence heard in full.
- `method: sentence`: the same sentence-level cut. With `forced`, the cut can fall between words of a finished sentence; a sentence cut off before its audio is complete counts as unheard in both methods unless `heard_asr_url` is set.
- With `heard_asr_url`, a transcript that leaves out, repeats or changes the first words of the sentence at the cut keeps none of it.
- No `reply.progress` input on the dialog at all: the profile loads, and an interrupted reply leaves no assistant entry in the history, so the next utterance joins the user message the reply answered.
- An aligner that does not read `tts:session` loads but receives no sentence ends and reports nothing.
- `sglang.response.progress` reaches the client only from a node that publishes `session` and whose `session` no other node reads: the aligner when it is published, never `tts` while the dialog or an aligner reads it.
- A client that sends no `conversation.item.truncate`: the history keeps an interrupted reply up to the audio the server had delivered, which is ahead of what was played by up to `max_output_lead_ms`. With `truncate`, the cut moves back to the client's `audio_end_ms`, never past the delivered audio.
- `language: auto` with `realtime_transcription`, `running_transcript` or `response_format: json`: no language is ever reported, so every sentence is tagged by its script, `Chinese` with Chinese characters and `English` otherwise. A fixed `language` tags every sentence without Chinese characters with that name whatever the user speaks.
- `turn_detection: null` sent after the VAD has already reported speech in the session: the recognizer keeps waiting for speech boundaries, and each `input_audio_buffer.commit` then ends an empty turn (`empty_turn`). Turn detection off from the first `session.update` works as intended; `running_transcript` ends utterances at a commit either way.
- `input_audio_buffer.commit` is granted in every profile (`client_commit: true`); with the VAD on, it also ends an open utterance.
- `max_text_chars` at or above `max_history_chars` loads, and then every turn fails with `conversation exceeds max_history_chars`.
- A reasoning language model can still open a think block of its own with `chat_template_kwargs: {enable_thinking: false}`. With `--reasoning-parser` on its server the block goes to `reasoning_content`, which the cascade never reads; without it the block is spoken and kept in the history.
- A reply cut by `max_tokens` (finish reason `length`) is spoken and kept as it is. Its `turn.done` carries `reply_truncated`, so `response.done` reports `incomplete` with the reason `max_output_tokens`.
- Speech always interrupts a running reply; `interrupt_response` does not change that.

(verifying-a-deployment)=

### Verifying a Deployment


A healthy start logs each service as `starting service '<name>': ...` and `service '<name>' serving on :<port> in <seconds> s` (or `already serving on :<port> in <seconds> s`), a `services startup summary` line, then `Pipeline '<model_path>' started (<n> GPU(s)) in <seconds> s`, and `Server ready for '<model_path>' in <seconds> s (services=..., pipeline=..., http_setup_and_warmup=...)` when the HTTP server and warmup mark the server ready. A failed node probe logs `Scheduler thread for stage <node> crashed` with the probe error, and the server stops.

`curl http://127.0.0.1:8765/health` answers 200 with `"status": "healthy"` while the cascade runs, and 503 when it does not.

`curl http://127.0.0.1:8765/v1/models` lists one model whose `id` is the profile's `model_path`, the name a realtime client must use if it sends `model`.

`curl http://127.0.0.1:8765/v1/realtime/capabilities` answers 503 `instance is not ready` when the cascade is not running, and 404 without `--enable-realtime`. For the bundled profiles it reports:

```json
{
  "model": "examples/streaming_cascade/profiles/qwen3-asr-qwen3-tts-vivian",
  "interaction": "turn_based",
  "turn_control": ["server_vad", null],
  "client_commit": true,
  "input_audio_format": {"type": "audio/pcm", "rate": 16000},
  "output_audio_format": {"type": "audio/pcm", "rate": 24000},
  "output_modalities": ["text", "audio"],
  "native_unit_ms": 200,
  "supports_truncate": true,
  "supports_cancel": true,
  "sampling_parameters": ["temperature", "max_new_tokens_per_unit"],
  "supports_instruction_updates": true,
  "supports_sampling_updates": true,
  "skips_screen_blocks": false,
  "limits": {"max_input_bytes": 1920000, "max_output_bytes": 33554432, "max_history_chars": 65536, "cleanup_timeout_s": 30}
}
```

with further fields omitted here. `skips_screen_blocks` is true for a profile whose `openai_speech` nodes that publish audio all set `skip_screen_blocks`, as `qwen3-asr-qwen3.8-27b-vivian-screen` does. `turn_control` is `[null]` for a profile without a `vad` node, `output_modalities` is `["text"]` for one that publishes no audio, `sampling_parameters` is empty and `supports_sampling_updates` false when no node takes `temperature` or `max_tokens`, and `supports_instruction_updates` is false when no node has a `system_prompt`. A first conversation turn through the playground or the {ref}`turn latency benchmark <turn-latency>` confirms the whole chain.

(known-limitations)=

### Known Limitations


- **Reasoning must stay out of the speech.** The cascade speaks everything the language model returns as content. A model that thinks by default needs `enable_thinking: false` in the node's `extra_body` and a reasoning parser on its server (`--reasoning-parser qwen3` for Qwen3.8, as in `qwen3-asr-qwen3.8-27b-vivian-tts-tool`), or its reasoning is synthesized. A model that cannot turn its reasoning off, as Inkling-2-Mini, needs its reasoning parser (`--reasoning-parser inkling`) and a `max_tokens` that leaves room for the reasoning.
- **History is bounded.** A conversation whose history exceeds `max_history_chars` fails its next turn; open a new session.
- **Audio only.** The cascade takes audio input and produces text and audio; image input is not supported.

## Session Graph

A Session is one stateful conversation on the server: the client opens it, appends input for its whole lifetime, reads what it publishes and closes it. A pipeline declares the shape of its Session in its config, and the coordinator opens it; the serving layer appends input and reads the published formats without knowing the nodes behind them. A Session is either the one stage route from the pipeline's entry stage or a graph of nodes declared in `session_nodes`.

(nodes)=

**Nodes**


Every node of the Session is an entry of `session_nodes`, and `session_publish` lists, per node, the formats that reach the client. A node with `stages` is a route through those stages of the server.

`inputs` lists the nodes a node reads; `input` is the Session's own input, its audio, its `commit` and other controls, and camera frames when a node of the Session takes them. `node:format` takes only that format from that node; two nodes never send the same format to one reader, and the audio format of `input` is the Session input's alone. A node that reads every format of `input` while the Session takes camera frames must take them too, or name the formats it reads, such as `input:pcm16` and `input:session`.

An input written `{kind: control, source, event, preempt}` is a control edge. Its `event` is a control type of the source's `session` chunks or the format of its other chunks, such as `tool_response`; the event is handed to the node as a `control` operation, outside its input queue, to every stage of its route in route order, and travels on no other edge and to no client. With `preempt` the stages cancel the node's in-flight appends first. The client's `interrupt` reaches a node through a control edge from `input`.

An input of a stage node written `{source, capacity, overflow}` bounds its edge. The inputs naming one source are one edge into the node; it holds at most `capacity` chunks the node's own session has not accepted yet, by default the Session's `max_pending_chunks`. When the edge is full, `overflow: block`, the default, holds the producing node until the node takes a chunk, and rejects the client's append as a full queue; `overflow: drop_oldest` drops the edge's oldest chunk and lets the producer go on; on the client's edge the dropped input is confirmed to the client like a taken one, so a real-time node such as a full-duplex model hears the newest audio instead of a backlog. Two inputs of one source that declare different bounds fail the declaration.

A chunk one node sends another may be larger than the Session's `max_chunk_bytes`, as the unit of a Qwen3-Omni turn longer than about 32 s is. It enters the reader in fragments within that bound: the first stage of the reader's route holds them and restores the chunk for a single append, so every stage of the route sees the chunk whole and once. The fragments of a turn interrupted on the way are dropped.

The Session opens its nodes upstream first and closes them downstream first. A cycle of data edges between nodes must name the input that closes it with `feedback: true`, and that input must not block: two nodes each held on the other's full edge never wake. An undeclared cycle fails with `form a cycle of data edges`. A control edge holds no queue, so a cycle it closes needs no mark.

(stream-vocabulary)=

**Stream vocabulary**


| Format | Modality | Payload |
| --- | --- | --- |
| `pcm16` | `audio` | 16 kHz mono signed 16-bit PCM |
| `pcm_f32le` | `audio` | 24 kHz mono float32 PCM |
| `image_frame` | `image` | One JPEG or PNG camera frame, at the time of the audio unit it came with |
| `transcript` | `transcript` | `{"text", "is_final"}`; one final transcript per utterance |
| `messages` | `text` | `{"messages": [{"role", "content"}, ...]}` |
| `text_delta` | `text` | `{"text"}`, one increment of the reply |
| `tool_call` | `tool` | `{"calls": [{"id", "name", "arguments"}, ...]}`; the generator asks for these tools |
| `tool_response` | `tool` | `{"responses": [{"id", "name", "response"}, ...]}`; one response per call, in call order |
| `session` | `control` | `{"type", ...}` |

Control types sent into a Session are `commit` (the utterance ends here), `configure` (settings change) and `truncate` (the listener heard the reply of the chunk's turn up to `t_ms`; without a turn, the latest reply). Control types a Session emits are `speech.started` and `speech.stopped` with `t_ms` on the input timeline, `turn.queued` when an utterance waits for its reply, `turn.started` when the reply begins, `turn.done` after the reply's audio, `turn.empty` for an utterance without words or a prompt that led to no speech, `reply.heard` with `text_end` when a truncate cuts the reply the history keeps, and `configured` with `{"nodes": {name: kind}}`. Every chunk of a reply carries its turn number in the chunk's `turn` field, numbered from 1 per Session in utterance order, with [a prompt after a speech](#speaking-through-a-tool) taking a number of its own that the client only hears of if the model speaks: the turn controls, the `messages`, `text_delta`, `tool_call` and `tool_response` chunks and the reply audio; every turn opens with `turn.queued` and closes with `turn.done` or `turn.empty`.

(vad-node)=

**VAD node**


Voice activity detection is a stage node: `sglang_omni.models.vad` hosts one Silero detector per Session in a CPU stage of its own, `vad`, declared with `stages: [vad]`, reading the Session input's audio and controls and publishing `session`. It emits `speech.started` and `speech.stopped` controls whose `t_ms` is the boundary on the input audio timeline, `speech.started` reaching `prefix_padding_ms` before the first speech frame; `commit` resets the detector. With `pause_duration_ms` it also emits `speech.paused` and `speech.resumed`, which stay inside the graph on `vad:session_internal`. A `speech.pause.complete` control from a recognizer shortens the silence that ends the utterance at the pause it names; the detector's frame loop still ends every utterance. Nodes that place utterances read it through a `vad:session` edge. This standalone stage supports server VAD only. Its detector defaults are the stage's `factory` options `threshold`, `prefix_padding_ms` and `silence_duration_ms`; a Session's `turn_detection` overrides them for that Session alone, at open and through `configure`.

The standalone and fused stages also accept `min_speech_duration_ms` as a factory default or per-session setting.

(turn-detection-node)=

**Turn detection node**


End-of-turn detection is a fused stage: `sglang_omni.models.turn_detection` owns VAD and semantic endpoint decisions, declared with `stages: [turn_detection]`, reading PCM and Session controls and publishing `session`. Semantic decisions advance on completed VAD frames, and a candidate EOU score uses only audio available through the frame that detected the candidate. Incoming PCM append boundaries do not determine semantic turn decisions; the framework's external unit size remains unchanged. The fused stage requires contiguous nonempty PCM within each enabled detector epoch and rejects timeline gaps; COMMIT and switching to manual mode reset that epoch. Server VAD publishes VAD boundaries directly without Smart Turn scoring; semantic VAD scores candidate pauses and holds speech stops while speech may resume. CONFIGURE changes settings without emitting speech boundaries or scoring audio, and the new settings apply on the next audio append. A held semantic pause survives a switch to server VAD and uses the configured server silence duration; resumed speech cancels it without a duplicate start. Eagerness changes reuse the cached pause score. `turn_detection: null` clears the pause and disables automatic endpointing; explicit COMMIT closes the utterance. Nodes that place utterances or interrupt replies read `turn_detection:session`. The stage's `factory` options include `model_path`, `eagerness`, `threshold`, `prefix_padding_ms`, `silence_duration_ms` and `background_margin_db`; `SessionPorts.turn_detection_types` names the `turn_detection.type` values a Session's nodes implement, and the realtime bridge offers them as `turn_control`.

(interruption)=

**Interruption**


An `interrupt` naming a turn that reaches a node on a control edge first drops that turn's chunks from other nodes still queued for the node, on its edges and among its unsent appends, and a chunk of that turn that a node emits later no longer reaches it; the client's own input is never dropped. The node's own output of that turn, whether already buffered or emitted later, reaches neither its readers nor the client. The controls about the interruption pass both ways: the node's `interrupt` and `turn.interrupted` of that turn, and the `reply.delivered` that reports its audio, so a node the client interrupts by turn still stops the nodes it controls and hears what was delivered. Control edges are delivered upstream first, so a node's stale output is fenced before its readers hear the event. An `interrupt` without a turn, such as the client's `response.cancel`, means the open reply, which only the node knows; the Session leaves its queues to the node.

(delivery-pacing)=

**Delivery pacing**


A Session delivers reply audio in real time. For every node of the Session that publishes audio, an audio chunk leaves at most `max_output_lead_ms` ahead of the wall clock since the reply's first audio left, cut at that horizon, so the client never holds more than `max_output_lead_ms` of a reply however long its first audio took; the node's later audio and its `turn.done` wait behind it, and its other chunks, such as transcripts, reply text, speech boundaries and the confirmation of each input append, pass, so the client keeps appending while the reply plays. Once the input has ended everything leaves at once. Audio leaving together, at the input's end or when delivery catches up, is joined per turn into contiguous chunks of at most `max_output_lead_ms`, so a held 40 s reply reaches the client as about 40 chunks rather than one per generated chunk. A Session that is one stage route paces its output the same way. `max_output_lead_ms` is a field of the pipeline config (default 1000); an interruption cannot take back audio the client already holds, so it bounds how long the client may keep speaking after the user started.

A node's `turn.done` leaves once the wall clock reaches the end of the turn's audio, when the client has played it, and not when its last audio left. When the Session releases a node's `turn.done`, it delivers it to the nodes reading it and returns it to the node itself as a `control`, so a node can keep its reply open, and interruptible, until the client has played the reply's audio: a user who starts speaking during its last `max_output_lead_ms` still interrupts it. A `turn.interrupted` the node publishes, or an `interrupt` control naming a turn, drops what the Session still holds of that turn, its `turn.done` included. Held audio counts against the Session's `max_output_bytes`. A `reply.progress` reaches the client only from a node that publishes `session` and whose `session` no node reads, the end of the route that builds the progress: with an aligner reading the speech node's `session`, the client hears the aligner's progress and not the speech node's, and without one it hears none.

(plugin-formats)=

**Adding a plugin format**

A new kind of output, such as an image asset, motion frames, video frames or robot events, needs no change to the framework: a format is a string constant defined in the model package that produces it, with a one-line comment on its payload, and `sglang_omni/proto/streams.py` keeps only the formats the framework or the realtime projection interprets.

A node declares the formats it publishes beyond its audio as `PluginPort(modality, format, params)` values in the `plugin_output` of its `SessionPorts`, such as `PluginPort("motion", "smplx_motion", {"fps": 25})`; a stage-route node's are those of its `StageGroup.ports`, and a node of a `kind` declares none. The framework does not read `params`: they tell a client how to render the format. The pipeline's `session_ports()` lists, once each, the ports whose format their node publishes; a port its node does not publish reaches neither the graph nor the client.

The node stamps a plugin stream's chunks on the Session input timeline, as such a stream, body motion or avatar video, also runs while the user speaks. A graph lists the published streams as `(node, format)` in `plugin_streams`; a `shared_timeline` graph keeps their `t_start_ms` and moves no clock by them, so a reply's start neither shifts them nor waits for them and `turn.done` never waits for them. A chunk carries the turn of the reply it shows, or none while the node listens; once a turn's interrupt reaches the node on a control edge, the Session drops the turn's chunks the node still publishes.

A port whose frames show each reply, such as a talking avatar's, also declares `"reply_media_wait_ms"` in its `params`. The server times nothing by it: it tells a client that the frames of a reply carry the reply's `response_id`, and how long the reply's audio can wait for them. The cascade playground holds a reply's audio until a renderer shows the reply's first frame of such a port, or until the port's `reply_media_wait_ms` passes from the reply's first audio without one, so the voice starts with the picture when the frame shows within the wait, and without it once the wait has passed; the first word waits the node's visual latency. With several such ports the first frame any of them shows starts the audio, and the wait is the longest of theirs. A hidden page draws no frame, so it holds no audio: the held replies play when the page becomes hidden, and a reply that opens while it is hidden plays on arrival. An interrupt or a hang-up drops the held audio with the reply's frames. `playground/cascade/frontend/orb/reply_media_gate.js` implements it, and a renderer of such a format calls `mediaGate.shown(responseId)` when it shows a reply's first frame. The page's session trace keeps what ended each held reply's wait, as a `reply_media.release` row whose `cause` is `frame`, `wait` or `hidden`. A node sets `reply_media_wait_ms` from its visual latency, a block of the reply's audio and the block's compute, so a reply whose picture is late keeps its voice waiting no longer than the node ever needs.

`/v1/session` forwards every published chunk as it is. `/v1/realtime` projects a chunk of a plugin output port as `{"type": "sglang.output_chunk", "response_id": str | null, "modality", "format", "t_start_ms", "duration_ms", "payload": <JSON>}`, with a bytes payload in `"payload_b64"` instead of `"payload"`; `response_id` is that of the reply of the chunk's turn, and the chunks of a cancelled reply are dropped. A published format with neither a projection nor a port fails the session. A Session with plugin ports lists them as `{"modality", "format", "params"}` under `plugin_output_ports`, in `session.sglang.granted` of `session.updated` and at the top level of the capabilities response; a Session without any sends no such key. A native duplex deployment served through `CoordinatorAdapter` passes `plugin_output_ports=capabilities.plugin_output_ports` to it, and the adapter sends those chunks as they arrive instead of handing them to its output converter.

The playground pages draw a format once `registerPluginRenderer(format, render)` in `playground/realtime/frontend/orb/session.js` or `playground/cascade/frontend/orb/session.js` names it; an unregistered format is logged once to the console and dropped. `tests/unit_test/serve/test_realtime_plugin_ports.py` exercises a fake format on CPU.

(session-api)=

**Session API**


A Session takes four operations: `open`, `append`, `control` and `close`. `Client.control_session(identity, event, stages=None, should_preempt=False)` delivers a `session` control chunk such as `interrupt` to every stage of the Session's route, or to the named stages, in the Session's arrival order with its appends; `should_preempt` cancels the stages' in-flight appends first. On a Session graph the event follows the control edges declared from `input`. A Session delivers its outputs as the nodes produce them, between appends as well as during one, so a client that has spoken may wait for the replies without appending.

A `/v1/session` client opens the Session the pipeline declares; the open frame carries `params`, and the Session's limits are the deployment's. An `append` frame carries a `chunk` and is answered with `accepted`; a `control` frame carries the event as its `chunk`, with optional `stages` and `should_preempt`, and is answered with `controlled`. Both answers carry the chunk's seq, and a full queue answers either with `rejected` and leaves the Session open.

A chunk's `turn` identifies a cancellable reply within the Session, not a tool
call or an input audio frame. All work belonging to that reply preserves the
same ID, including tool responses. Interrupted reply IDs remain fenced for the
lifetime of the graph, including tool results carried by control edges. Session
control commands such as interrupt and truncate remain deliverable. Nodes must discard any matching
work they have already buffered when they receive the interrupt.

A producer without reply boundaries leaves `turn` unset. VoiceChat's continuous
duplex stream does not currently allocate reply turns; tool call IDs identify its
individual calls. Passing through a supplied `turn` does not add native speech
interruption or reply-boundary detection to VoiceChat.


(cascade-components)=

**Cascade components**


The cascade config's `kind` shorthand expands each component into its own CPU stage and Session node, with the stages sharing the `cascade` process. Data and control edges use the same coordinator runtime as native model stages. Feedback edges must be declared explicitly; a native stage may read a component's output directly.

A node declares either a component `kind`, with its options beside it, or a `stages` route for a native model or the VAD. `inputs` lists the sources it reads: `input` is the client's audio and controls, `node` a node's every format, `node:format` one format, `input:session` the client's controls, and `{kind: control, source, event}` a control edge. A component accepts the formats its kind consumes; the declaration is validated when the config loads: names are unique, every input exists, every format a component requires other than `session` controls is produced by one of its inputs, exactly one reply-ending kind publishes `session`, and the kinds that open turns (`dialog`) and end them (`openai_chat` or `openai_speech`) are present once. At startup every service kind is probed once: `openai_transcription`, `openai_chat` and `openai_speech` request `{base_url}/models`, `openai_chat` also streams one token sampled with the node's settings so a kernel the service compiles on its first sampled request is built before the server is ready, `realtime_transcription` requests `/v1/models` on the HTTP form of its `base_url`, and a forced `alignment` requests `{alignment_url}/health` and aligns one second of silence; a failed probe fails the start with the node's name.

A kind is a config class with a default `kind`, a constructor and the formats it consumes and produces, registered through `COMPONENTS.register` in `sglang_omni.models.streaming_cascade.components`; `opens_turns` marks the kind that numbers turns, `ends_turns` the one whose `turn.done` ends a reply, and `optional` the consumed formats a configuration may leave unconnected. `running_transcript` is the kind that turns the one running text of a Nemotron 3.5 ASR stage served as a node of the same Session into utterance transcripts, cut at `speech.stopped` or at a commit plus `tail_ms`.

A `configure` control reaches every node reading `input`. Its standard fields reach every node with the matching option, `instructions` as `system_prompt` and `sampling` as `temperature`, `max_tokens`; `nodes: {name: {...}}` changes one node's options, only those its component lists in `session_fields`: the language, voice and sampling options such as `tts.language`, `llm.temperature` and `llm.max_tokens`. Addresses, credentials, files and the `kind` stay with the server's profile, and the update fails naming the options it refused. Names and inputs cannot change. A changed node is rebuilt and adopts the previous instance's state: an update that reaches it while the user is speaking is refused, and one that reaches it during a reply waits for the reply to end. A component that takes its options in place, such as the Sophon-Realtime policy, takes them at once, also while the user speaks. Each node answers with `configured {"nodes": {name: kind}}` on its `session` output.

An EOS append ends the input readers in graph order, after their upstream input readers finish. Its confirmation waits for pending routed input and published reply turns to drain. Background component failures fail the output read without waiting for another append.

The cascade graph enables `shared_timeline`: its published reply chunks use one coordinator-owned media clock. A reply starts no earlier than the latest client audio or the previous reply's audio end; audio advances that clock, and interruption resets it to the client audio clock. Speech boundaries retain their original input timestamps. Other graphs preserve their nodes' timestamps by default.

## Folder Structure
```text
tests/
├── README.md
├── __init__.py
├── utils.py
├── data/
├── test_model/
│   ├── conftest.py
│   ├── test_rl_distributed_weight_update.py
│   ├── test_qwen3_omni_*_ci.py
│   ├── test_qwen3_omni_videoamme_talker_tp2_ci.py
│   ├── test_tts_ci.py
│   ├── test_tts_latency_ci.py
│   ├── test_asr_ci_multi_speaker.py
│   ├── test_asr_ci_seedtts.py
│   ├── test_asr_ci_realtime.py
│   ├── test_fdx_ci.py
│   ├── test_fun_asr_realtime.py
│   ├── test_haru_realtime.py
│   └── test_amphionlive_realtime.py
└── unit_test/
    ├── benchmarks/
    │   ├── test_duplex_*.py
    │   ├── test_fdb_*.py
    │   ├── test_fdx_ci_thresholds.py
    │   ├── test_dataset_regressions.py
    │   └── test_runtime_metrics.py
    ├── ci/
    │   ├── test_ci_stage_suggestion.py
    │   ├── test_ensure_hf_models.py
    │   ├── test_parallel_accelerator_pytest.py
    │   ├── test_pr_ci_approval.py
    │   ├── test_pr_description.py
    │   ├── test_pr_labeler.py
    │   ├── test_publish_docs.py
    │   ├── test_run_accelerator_unit_tests.py
    │   ├── test_sglive_voxt_auto_merge.py
    │   ├── test_stale_branch_hint.py
    │   └── test_workflows.py
    ├── cli/
    │   └── test_sglang_backend.py
    ├── client/
    │   ├── test_audio.py
    │   └── test_completion_rollout.py
    ├── diagnostics/
    │   └── test_gpu.py
    ├── quantization/
    │   ├── test_autoround.py
    │   ├── test_fp8.py
    │   ├── test_integration.py
    │   └── test_weight_preprocess.py
    ├── fixtures/
    │   ├── duplex_fakes.py
    │   ├── fish_fakes.py
    │   ├── mini_checkpoint.py
    │   ├── pipeline_fakes.py
    │   └── qwen_fakes.py
    ├── utils/
    │   ├── test_audio.py
    │   ├── test_g711.py
    │   └── test_managed_workers.py
    ├── preprocessing/
    │   ├── test_cache_key.py
    │   ├── test_resample_cache.py
    │   ├── test_transcription.py
    │   └── test_video.py
    ├── sampling/
    │   └── test_seed.py
    ├── scripts/
    │   ├── test_asr_ci_labels.py
    │   ├── test_check_comment_backticks.py
    │   ├── test_check_diff_style.py
    │   ├── test_check_doc_style.py
    │   ├── test_check_doc_style_navigation.py
    │   ├── test_check_if_else.py
    │   ├── test_docs_diff.py
    │   ├── test_mac_ci_gate.py
    │   ├── test_mac_metal_ci_gate.py
    │   ├── test_review_docs.py
    │   └── test_xpu_ci_model_labels.py
    ├── vendor/
    │   ├── test_sglang_layers_patch.py
    │   └── test_sglang_server_args.py
    ├── xpu/
    │   ├── test_device_layer.py
    │   └── test_install_script.py
    ├── pipeline/
    │   ├── helpers.py
    │   ├── test_async_decode.py
    │   ├── test_comm_engine_ack.py
    │   ├── test_comm_router.py
    │   ├── test_compile.py
    │   ├── test_coordinator.py
    │   ├── test_gpu_memory.py
    │   ├── test_ipc.py
    │   ├── test_placement.py
    │   ├── test_replicas.py
    │   ├── test_runtime_adapter.py
    │   ├── test_runtime_schema.py
    │   ├── test_scheduler.py
    │   ├── test_simple_scheduler_concurrent.py
    │   ├── test_stage.py
    │   ├── test_stage_process_env.py
    │   └── test_stage_streaming.py
    ├── relay/
    │   ├── test_cuda_ipc_relay.py
    │   └── test_shm_relay.py
    ├── models/
    │   └── test_model_capabilities.py
    ├── model_runner/
    │   ├── test_arch_override.py
    │   ├── test_jit_warmup.py
    │   └── test_prefill_cuda_graph_usage.py
    ├── audar_tts/
    │   └── test_pipeline.py
    ├── qwen3_omni/
    │   ├── test_audio_encoder_batch_dedup.py
    │   ├── test_cli.py
    │   ├── test_code2wav.py
    │   ├── test_code2wav_batching.py
    │   ├── test_code2wav_cuda_graph.py
    │   ├── test_code2wav_overlap.py
    │   ├── test_colocation_config.py
    │   ├── test_config_manager.py
    │   ├── test_fp8_backend_config.py
    │   ├── test_example_launcher.py
    │   ├── test_logit_shaping.py
    │   ├── test_mrope_positions.py
    │   ├── test_pipeline.py
    │   ├── test_sglang_ar_budget.py
    │   ├── test_streaming.py
    │   ├── test_talker.py
    │   ├── test_talker_codec_coalesce.py
    │   ├── test_talker_prefill_embed_cache.py
    │   ├── test_talker_emit_snapshot.py
    │   ├── test_talker_feedback_write.py
    │   ├── test_talker_row_ownership.py
    │   ├── test_talker_token_readback.py
    │   ├── test_text_template.py
    │   └── test_thinker_prefill_contract.py
    ├── ming_omni/
    │   ├── test_omni_serve.py
    │   ├── test_pipeline.py
    │   ├── test_streaming_decode.py
    │   ├── test_streaming_e2e_glue.py
    │   ├── test_streaming_speech_config.py
    │   ├── test_talker.py
    │   ├── test_talker_voice_validation.py
    │   ├── test_thinker.py
    │   ├── test_tokenizer.py
    │   ├── test_tp.py
    │   └── test_vision_patch_embed_linear.py
    ├── ming_tts/
    │   ├── test_audio_decode.py
    │   ├── test_engine_io.py
    │   ├── test_model_runner.py
    │   ├── test_reference_encode.py
    │   └── test_request_builders.py
    ├── dots_tts/
    │   ├── test_engine_builder.py
    │   ├── test_flow_head.py
    │   ├── test_hf_config.py
    │   ├── test_incremental_codec.py
    │   ├── test_model_runner.py
    │   ├── test_pipeline.py
    │   ├── test_preprocessing.py
    │   ├── test_reference_encode_batching.py
    │   ├── test_registry.py
    │   ├── test_request_builders.py
    │   ├── test_result_contracts.py
    │   ├── test_sglang_model.py
    │   ├── test_tail.py
    │   ├── test_vocoder.py
    │   └── test_vocoder_streaming.py
    ├── llada2_uni/
    │   └── test_request_builders.py
    ├── miburi/
    │   ├── test_gesture_stage.py
    │   ├── test_miburi_config.py
    │   ├── test_miburi_gesture_xpu.py
    │   ├── test_miburi_loading.py
    │   └── test_miburi_motion.py
    ├── minimax_music3/
    │   ├── test_core.py
    │   └── test_request_builders.py
    ├── nemotron_voicechat/
    │   ├── test_checkpoint_shim.py
    │   ├── test_paged_rollback.py
    │   ├── test_request_builders.py
    │   └── test_streaming_codec.py
    ├── haru/
    │   ├── test_moe_checkpoint.py
    │   ├── test_realtime.py
    │   └── test_runner.py
    ├── personaplex/
    │   ├── test_code2wav_stream.py
    │   ├── test_depformer.py
    │   ├── test_engine_builder.py
    │   ├── test_mimi_streaming.py
    │   ├── test_model_runner.py
    │   ├── test_prompts.py
    │   ├── test_request_builders.py
    │   ├── test_sglang_model.py
    │   ├── test_stages.py
    │   └── test_timeline.py
    ├── qwen3_asr/
    │   ├── test_encoder_cuda_graph.py
    │   ├── test_pipeline.py
    │   ├── test_request_builders.py
    │   └── test_stream_output_builder.py
    ├── fun_asr/
    │   ├── test_encoder_service.py
    │   ├── test_model.py
    │   ├── test_pipeline.py
    │   ├── test_request_builders.py
    │   ├── test_stream_output_builder.py
    │   ├── test_streaming.py
    │   └── test_streaming_client.py
    ├── fun_cosyvoice3/
    │   ├── test_flow_batch.py
    │   ├── test_engine_builder.py
    │   ├── test_model_runner.py
    │   ├── test_pipeline.py
    │   ├── test_request_builders.py
    │   ├── test_utils.py
    │   └── test_vocoder.py
    ├── arkasr/
    │   ├── test_encoder_cuda_graph.py
    │   ├── test_encoder_service.py
    │   ├── test_pipeline.py
    │   └── test_stream_output_builder.py
    ├── moss_transcribe_diarize/
    │   ├── test_encoder_cache.py
    │   ├── test_encoder_service.py
    │   ├── test_pipeline.py
    │   ├── test_request_builders.py
    │   ├── test_stream_output_builder.py
    │   └── test_transcription_adapter.py
    ├── qwen3_tts/
    │   ├── test_pipeline.py
    │   ├── test_predictor_cuda_graph.py
    │   ├── test_predictor_kernels.py
    │   └── test_sampling_kernels.py
    ├── higgs_tts/
    │   ├── test_async_decode_runner.py
    │   ├── test_batched_step.py
    │   ├── test_cli_decode_mode.py
    │   ├── test_pipeline.py
    │   └── test_request_builders.py
    ├── moss_tts/
    │   ├── test_audio_tokenizer.py
    │   ├── test_pipeline.py
    │   └── test_streaming_vocoder.py
    ├── moss_tts_local/
    │   ├── test_pipeline.py
    │   ├── test_radix_hash.py
    │   ├── test_s0_gate.py
    │   ├── test_state_pool.py
    │   └── test_streaming_vocoder.py
    ├── profiler/
    │   ├── test_event_recorder.py
    │   ├── test_stop_run_id.py
    │   └── test_views.py
    ├── serve/
    │   ├── test_cli_audio_chunking.py
    │   ├── test_generation_batch_policy.py
    │   ├── test_generation_server_args.py
    │   ├── test_openai_api.py
    │   ├── test_openai_errors.py
    │   ├── test_speech_to_text.py
    │   ├── test_subtitles.py
    │   ├── test_transcription_chunking.py
    │   ├── test_translation_capability.py
    │   └── test_translations.py
    ├── scheduling/
    │   ├── test_deferred_admission.py
    │   ├── test_engine_factory.py
    │   ├── test_evict_heap_radix_cache.py
    │   ├── test_pipeline_state.py
    │   ├── test_reference_encoder.py
    │   ├── test_server_args_builder_resolution.py
    │   ├── test_stage_cache.py
    │   └── test_streaming_vocoder.py
    ├── fishaudio_s2_pro/
    │   ├── test_pipeline.py
    │   ├── test_streaming_vocoder.py
    │   ├── test_tts.py
    │   └── test_vocoder.py
    ├── whisper_asr/
    │   ├── test_encoder_cuda_graph.py
    │   ├── test_encoder_service.py
    │   ├── test_pipeline.py
    │   ├── test_request_builders.py
    │   ├── test_timestamp_logit_processor.py
    │   └── test_transcription_adapter.py
    └── voxtral_tts/
        └── test_pipeline.py
```

## How To Add A Test


General rules:

- Protect user-visible contracts and component ownership, not incidental implementation structure.
- Keep imports thin and consistent. If a test monkeypatches a module object,
  call through that module alias instead of mixing direct symbol imports.
- Reuse existing helpers and fakes before adding another scheduler, relay, or
  lifecycle helper.
- Add a one-sentence docstring to non-obvious contract tests.
- Do not add root-level `tests/test_*.py` files.


## Markers

Markers are registered in `pyproject.toml` under `[tool.pytest.ini_options]`.
Apply markers for resource requirements and CI selection, and use them to
filter runs.

- `benchmark`: GPU performance, parity, and deployment tests, primarily in
  `test_model/`. They may require model artifacts, a populated Hugging Face
  cache, and substantial GPU memory; per-test docstrings state their hardware
  requirements.
- `tts_stage(name)`: in-file CI stage selector for TTS benchmarks.
  Combined with `--tts-stage` (see `test_model/conftest.py`).
- `accelerator`: tests that require accelerator hardware. Pair this marker with
  a backend-specific availability guard so the test skips cleanly when that
  hardware is unavailable. The marker must be declared unconditionally; a
  runtime or artifact-based skip does not assign the test to the accelerator
  CI job. Marker filtering happens after test modules are imported, so keep
  accelerator runtime probes such as `torch.cuda.is_available()` and
  `torch.cuda.device_count()` out of module scope and collection-time skip
  conditions. Perform them in the test body or a fixture instead.


## Root Files

- `README.md`: This file. It explains test ownership and where new tests belong.
- `__init__.py`: Keeps `tests` importable as a package.
- `utils.py`: Shared helpers used by model CI tests.

## `data/`

Small static fixtures shared by tests, such as images, audio, and short videos.
Keep these files small and deterministic. Large model artifacts, generated
outputs, and benchmark datasets should live outside the unit test tree.

## `test_model/`

End-to-end and model CI tests. These are allowed to depend on real servers,
model snapshots, benchmark artifacts, optional packages, and GPU/runtime
resources.

Expected command (GPU benchmark subset):

```bash
pytest tests/test_model -m benchmark -v -s
```

Relevant model CI ownership:

- Qwen3-Omni server fixtures in `conftest.py` span the five viable 2xH100
  serving topologies (one per stage type — see the H20->H100 migration PR):
  `qwen3_omni_fp8_colocated_server` (FP8 colocated DP2),
  `qwen3_omni_bf16_colocated_server` / `qwen3_omni_bf16_colocated_thinker_server`
  (BF16 colocated DP2, full / thinker-only), `qwen3_omni_bf16_disagg_server`
  (BF16 disaggregated), and `qwen3_omni_fp8_tp2_server` (FP8 thinker-TP=2);
  BF16 thinker-TP=2 is exercised by thinker_length via `_start_qwen3_omni_tp2`.
- `test_qwen3_omni_tts_ci.py`: gates the SeedTTS speed/WER path through the
  router at TTS generation concurrency 16 and verifies both colocated workers
  receive traffic. The same stage requires each thinker worker to report the
  breakable prefill runner, registered `input_embeds`, and at least one replay.
  WER reuses saved audio after the Qwen3-Omni server is stopped, then
  transcribes through Qwen3-ASR at concurrency 32.
- `test_qwen3_omni_realtime.py` keeps the lower-cost thinker-only VAD/text
  path covered; `test_qwen3_omni_realtime_audio.py` separately launches the
  speech topology and verifies VAD-driven raw PCM16 response streaming.
- `test_asr_ci_multi_speaker.py`: MOSS-Transcribe-Diarize multi-speaker
  ASR/diarization correctness + speed via the managed router at DP=2. It
  runs movies800times (non-stream + stream), aishell4_long, aishell4_long90
  (a 90 minute concat tier with catastrophic bounds instead of calibrated
  thresholds), and googletime, writes `moss_transcribe_diarize_results.json`,
  `moss_transcribe_diarize_stream_results.json`,
  `moss_transcribe_diarize_aishell4_long_results.json`,
  `moss_transcribe_diarize_aishell4_long90_results.json`, and
  `moss_transcribe_diarize_googletime_results.json`, and enforces calibrated
  accuracy/speed thresholds generated with the private maintainer
  [`calibrate-h100-ci` skill](https://github.com/zhaochenyang20/sglang-omni-calibration/tree/main/skills/calibrate-h100-ci).
- `test_fdx_ci.py`: closed-loop interjections on MiniCPM-o 4.5 with six contrast
  sets of recorded speech. Gates finished sessions, the trigger, stops after an
  interruption and replies that go on with nobody talking.
- `test_asr_ci_seedtts.py`: SeedTTS ASR correctness + speed via SGLang Omni
  router (`/v1/audio/transcriptions`) for the model preset selected through
  `ASR_CI_MODEL` (or `--asr-ci-model`; presets and thresholds live in
  `asr_ci_config.py`). Gates the full 1088-sample
  English and 2020-sample Chinese SeedTTS splits. It writes
  `asr_seedtts_en_results.json` and `asr_seedtts_zh_results.json` for
  threshold calibration (`asr` in the external `calibrate-h100-ci` skill).
  Its stdout uses the same boxed summary style as the other benchmark stages:
  `ASR WER Benchmark Result` followed by `ASR Speed Benchmark Result`.
- `test_fun_asr_realtime.py`: starts a Fun-ASR server with `--enable-realtime`
  and drives `/v1/realtime?intent=transcription` over a real WebSocket:
  manual commit across several rollback refreshes, server-VAD finalization
  without a commit, and recovery after a mid-decode disconnect.
- `test_haru_realtime.py`: starts Haru-4B from `HARU_MODEL_PATH` with
  `--enable-realtime`, so startup warmup runs, then drives `/v1/realtime` over
  a real WebSocket twice with the same seed and reference voice: frames arrive
  before the 400 ms unit completes, the tail pads to one unit, and the second
  session replays the first byte for byte. Marked `accelerator`; skipped
  without the checkpoint.
- `utils.py`: shared fixture/helpers for talker/TTS WER CI —
  stops the upstream model server, runs `delete_gpu_process.sh --kill-orphans`, then launches
  a Qwen3-ASR router. It also owns the WER ASR concurrency constant
  (`QWEN3_ASR_WER_CONCURRENCY`, currently 4). Used by Qwen3 talker WER tests
  and TTS WER tests instead of the in-process transformers Whisper pipeline.
- Talker / video WER CI (`test_qwen3_omni_*_talker_ci.py`, `test_tts_ci.py`):
  generate audio with the model router first, tear down that server, free both
  GPUs, then transcribe saved WAVs through the ASR router. Qwen3-Omni
  talker/TTS generation concurrency is 16, including the
  `videoamme_talker_tp2` stage; ASR/WER transcription concurrency is 4 to
  respect one worker's long-audio admission cap. Dedicated ASR speed
  benchmarks retain concurrency 32.
- CI env alignment on the H100 repro host: `source .github/scripts/ci_env.sh`
  then `source omni/bin/activate`.
  Omni CI (`omni-ci.yaml`) runs eight CPU unit-test partitions on GitHub-hosted
  Ubuntu VMs directly after preflight, in parallel with shared H100 setup and PR Test
  (`test.yaml` accelerator unit tests). When PR Test finishes, ASR CI, TTS CI,
  MPS CI and Omni model CI start independently and run in parallel without
  waiting for the hosted CPU partitions (MPS uses `github.sha`, the merge commit
  on a regular `pull_request` run). Any CI stage
  label except `run-mac-ci` runs both unit-test suites; each other suite runs
  only when its stage is selected (see the CI section of the pull request template). A failed or
  skipped suite does not skip any other; only a failed setup blocks the H100 stages.
  Full WER sweep: `.github/scripts/run_all_wer_ci_aligned.sh` (milestones on
  stdout; details in `/tmp/wer_ci_qwen3.log` and `/tmp/wer_ci_tts.log`).
- GPU handoff between stages: `.github/scripts/delete_gpu_process.sh --kill-orphans` (kills orphan
  spawn/router workers, waits for VRAM below threshold).
  In containers where NVML reports host-namespace PIDs, stop owned process groups
  first, then run `.github/scripts/delete_gpu_process.sh --wait-only` with
  `CUDA_VISIBLE_DEVICES` set to the selected physical GPU indices. Wait-only
  never sends signals, even when `--kill-orphans` is also supplied. It does not
  remove startup locks, establish process ownership, reserve GPUs, or guarantee
  exclusivity. Without `--wait-only`, the existing process-termination mode
  remains enabled.
  Wait-only requires successful GPU discovery and valid single-value memory
  queries. Missing `nvidia-smi`, failed queries, and invalid readings such as
  empty output or `N/A` exit with status 2. Busy memory at the wait deadline
  exits with status 1. Success means every selected GPU's sampled `memory.used`
  is strictly below `OMNI_CI_GPU_MEMORY_CLEAN_THRESHOLD_MB`, which defaults to
  1024 MiB. It does not prove that every allocation was reclaimed.
  `OMNI_CI_GPU_CLEAN_WAIT_SECONDS` defaults to 120 and
  `OMNI_CI_GPU_CLEAN_POLL_SECONDS` defaults to 5. The deadline bounds polling
  when driver queries return; it does not interrupt a hung `nvidia-smi`.
  CPU subprocess tests replace only the `nvidia-smi` executable and check the
  shell result plus a live owned child's survival. Real NVML readings,
  namespace mapping, and physical memory release remain device-validation gates.
- `qwen3_omni_vision_sglang_env`: session-scoped SGLang dist + DP-attention
  init from `conftest.py`, shared by every Qwen3-Omni vision-encoder benchmark
  module — avoids re-initializing the process-global TP group when the combined
  `-m benchmark` command runs more than one module.
- `test_qwen3_omni_realtime.py`: starts `examples/run_qwen3_omni_server.py`
  with `--enable-realtime` and drives `/v1/realtime` through a real WebSocket
  client to cover text responses, server VAD transcription, and disconnect
  teardown.
- `test_rl_distributed_weight_update.py`: launches a Higgs TTS worker on one GPU
  and a rank-0 trainer subprocess on another GPU, initializes the distributed
  weight-update group, broadcasts base-model body weights, verifies the
  `tts_engine` checksum changes, destroys the update group, and checks the
  server still serves audio. It is skipped unless two GPUs and the required
  Higgs base checkpoint are already available in the Hugging Face cache.
- CLI flags `--s2pro-stage {nonstream,stream,consistency,all}` and
  `--concurrency {1,2,4,8,16,all}`: scope an S2-Pro CI sweep without editing
  source.

### Ming TP Parity

`tests/test_model/test_ming_tp_parity_ci.py` launches Ming-Omni twice, first
with TP=1 and then with TP=N, and compares deterministic text responses. It is
skipped by default because it requires a Ming checkpoint and enough GPUs.

Remote GPU example:

```bash
RUN_MING_TP_PARITY=1 \
MING_TP_PARITY_TP_SIZE=4 \
MING_TP_PARITY_CUDA_VISIBLE_DEVICES=0,1,2,3,4 \
MING_OMNI_MODEL_PATH=inclusionAI/Ming-flash-omni-2.0 \
MING_OMNI_MODEL_NAME=ming-omni \
python3 -m pytest tests/test_model/test_ming_tp_parity_ci.py -q -s
```

- `test_tts_ci.py`: default TTS CI gate. It starts the TTS managed router
  with two one-GPU workers using the default model config, runs the
  full SeedTTS EN set (1088 samples) in non-streaming / streaming stages at
  concurrency 16, and frees the server GPUs before ASR/WER and
  speaker-similarity checks. Non-streaming and streaming WER pass the selected
  TTS generation concurrency into the result config while keeping Qwen3-ASR
  transcription concurrency at 4.
- `test_tts_latency_ci.py`: streaming first-audio latency for the Qwen3-TTS
  presets. One worker behind the router takes open-loop Poisson arrivals at
  1 rps (60 samples) and 20 rps (the full EN set), and the median first
  playable latency is gated against the calibrated references in
  `tts_ci_config.py`; tail percentiles and continuity rates are printed.
  It runs in its own pytest invocation so its worker is alone on the GPU.
- `test_tts_consistency_artifacts.py`: CPU-only stage-3 check that compares
  TTS non-stream and streaming `speed_results.json` under
  `${OMNI_CI_HOME}/tts-stage-results/{nonstream,stream}/`.
- CLI flags `--tts-stage {tts-stage-1-nonstream,tts-stage-2-stream,tts-stage-3-consistency,all}`
  and `--concurrency {1,2,4,8,16,all}`: scope a TTS CI sweep without
  editing source.
- CLI flag `--tts-ci-model {higgs,moss,qwen3-tts,cosyvoice3,qwen3-tts-custom-voice}`:
  select the TTS CI model preset for `test_tts_ci.py` without editing source.
  Defaults to the `TTS_CI_MODEL` environment variable, then `higgs`.
- CLI flag `--asr-ci-model {ark,fun,qwen3,whisper}`: select the ASR CI model preset for
  `test_asr_ci_seedtts.py` without editing source. Defaults to the
  `ASR_CI_MODEL` environment variable, then `fun`.
  `ark` serves ARK-ASR's default DFlash configuration at a pinned target revision. Select it in GitHub CI with `run-ark-asr-3b`, which runs SeedTTS ASR alone, or add `run-asr-ci` to run MOSS-TD multi-speaker as well. Calibration uses two H100 workers behind the managed router, at the stage's concurrency of 96.
- CLI flag `--omni-ci-model {qwen3-omni,minicpmo,minicpmo5}` selects the offline
  Omni model tests. It defaults to `OMNI_CI_MODEL`, then `qwen3-omni`.
  GitHub CI runs the Omni stage with `run-omni-ci`, or with one of the
  mutually exclusive `run-qwen3-omni-30b-a3b-instruct`,
  `run-minicpm-o-4.5` and `run-minicpm-o-5.5` labels, which also select the
  model; with neither, the stage draws one at random. MiniCPM-o 5.5 stays out
  of the random pool until its thresholds are calibrated on H100. A manual
  dispatch takes the same labels through its `ci_labels` input.
  Model selection does not imply calibrated performance or quality thresholds.
  MiniCPM-o 4.5 uses two complete one-GPU workers behind the Rust router, with
  non-streaming speech output. MiniCPM-o 5.5 uses one TP=2 worker across both
  GPUs, with `downsample_mode` set to `4x` and non-streaming speech output. The
  shared stages cover thinker length, SeedTTS, and text/speech answers for
  MMMU, MMSU, Video-MME, and Video-AMME. The speech CUDA-graph assertion remains
  Qwen-only, as does the PCM stage. `SGLANG_OMNI_TEST_MINICPMO_MODEL` can point
  to an offline checkpoint including its `assets/token2wav` files and default
  reference audio.
  MiniCPM-o 4.5's raw references in `omni_ci_config.py` are calibrated on H100
  DP2 with the Rust router. MiniCPM-o 5.5 has no H100 calibration baseline yet:
  its thresholds reuse the 4.5 references as uncalibrated placeholders, so its
  stages collect and report metrics before the explicit calibration gate rather
  than gating on placeholder thresholds. Benchmarks enforce request completeness
  and the model-specific accuracy, speed, WER, speaker similarity, and UTMOS
  gates. Calibration establishes a baseline; ordinary CI must still pass for the
  revision being qualified. For an uncalibrated preset, metrics are collected
  before the explicit calibration gate. Calibration runs must omit `-x` so
  later quality metrics are collected after that expected gate.

## `unit_test/`

Fast contract tests that should run without model downloads or real server
startup. Keep these focused on the smallest component that owns the behavior.
Most unit tests run on CPU. Accelerator-dependent cases use the `accelerator`
marker and explicit backend availability guards.

Expected command:

```bash
pytest tests/unit_test -q
```

Select CPU cases with `-m "not accelerator"`. Run hardware cases with
`-m accelerator` on a compatible accelerator; check the reported skips
to confirm the intended hardware paths actually ran.

Choose the location by the behavior contract being protected, not by the file
that happened to contain an older version of the test.

- `unit_test/pipeline/`: Model-agnostic pipeline tests:
  - compile
  - placement planning
  - runtime wiring
  - runtime schema/adapter behavior
  - coordinator behavior
  - process replicas: whole-process stage expansion, instance naming, device
    assignment, process-level binding, and logical-to-physical routing
  - stage routing
  - centralized comm router selection, data-reference serialization, ack
    lifecycle, and sender backpressure release
  - local-object fan-out selector contracts, including negative coverage for
    shared mutable payload containers while preserving tensor leaf sharing
  - stage process environment
  - relay handling
  - stream relay/IPC selector contracts, including negative coverage for CPU
    tensor metadata and large inline metadata on same-GPU stream chunks
  - GPU memory accounting helpers
  - IPC lifecycle
  - scheduler batching
  - stream termination drains the runner before publishing the terminal
    output and preserves the finish reason (`test_scheduler.py`).
  - scheduler errors
  - scheduler concurrency
  - async-decode drop-stale handling, including per-token field reslicing on
    decode and extend/mixed batches
  - scheduler callable contracts, including sync wrappers and callable objects
    that return awaitables.
- `unit_test/relay/`: Low-level data-plane relay tests:
  - shared-memory relay byte movement, cleanup, and handle lifecycle on CPU
  - CUDA-IPC relay metadata/open/close behavior for GPU tensor handoff; CUDA
    tests require CUDA and multi-GPU coverage is hardware-gated
  - these tests prove transport mechanics, not full pipeline throughput,
    NVLink selection, or production backpressure behavior; keep those covered
    in `unit_test/pipeline/` integration tests and GPU benchmarks.
- `unit_test/benchmarks/`: Benchmark dataset/loading regression tests plus
  runtime resource-monitoring, PID-scoping, aggregation, and provenance coverage.
  `test_omni_seedtts_warmup.py` checks separate concurrent warmup, output
  isolation, failure reporting, disabled warmup, and CLI configuration using
  the real benchmark runner with a fake speech generator.
  - `test_realtime_asr_benchmark.py`: the realtime ASR benchmark client
    (`benchmarks/realtime_asr/client.py`) against an in-process fake
    `/v1/realtime` WebSocket server (packet splitting, wall-clock pacing,
    manual commit, trailing silence, timeout reporting), and the metric
    definitions in `benchmarks/realtime_asr/metrics.py` pinned with hand-built
    traces (first-partial refresh-point lookup, partial gaps, committed→final,
    protocol invariant violations, percentile summaries). No GPU or server.
  - `test_duplex_*.py` and `test_fdb_*.py`: Full-Duplex-Bench recording,
    protocol oracle, scoring and runbook. The fake peers, traces, datasets and
    scoring trees they share live in `fixtures/duplex_fakes.py`; test files do
    not import each other.
  - `test_duplex_fdx.py` and `test_fdx_ci_thresholds.py`: closed-loop
    interjections against a mock realtime endpoint, their scoring, and the gate
    of `test_model/test_fdx_ci.py`. No GPU or server.
- `unit_test/utils/`: Shared utility tests:
  - audio loading helpers for data URIs, file URIs, HTTP URLs, timeout fallback,
    and mono/channel preservation, plus the 8 kHz telephony fixtures under
    `tests/data/`.
  - G.711 helpers (`test_g711.py`): media-type and extension resolution, and
    wrapping headerless bytes in a WAV container that matches ffmpeg's while
    leaving WAV and Sun AU inputs untouched.
  - pinned CUDA staging primitives (`cuda_staging`): exact-size growth,
    reusable events, non-blocking completion queries, device checks, and
    record/query/synchronize failure handling. Failed records invalidate
    completion reads until a later record succeeds. CPU tests use stand-ins;
    `accelerator` cases cover in-flight D2H queries and cross-device use.
- `unit_test/model_runner/`: Shared model-runner contract tests:
  - arch override pool sizing: a sub-model engine's KV pool takes the
    sub-model's layer count through SGLang's layer resolver (the Qwen3-Omni
    talker at 20 layers, the thinker at 48).
  - graph-safe hidden-state capture: stable registered buffers refreshed by
    decoder-layer pre-hooks, capacity validation, graph-replay row reads, and
    buffer address stability across forwards, including real breakable CUDA
    Graph replay without exposing padded rows.
  - prefill CUDA Graph usage: isolated counter state, replay/eager phase
    classification, executed-bucket counts, and JSON-safe model-info output.
  - parallel JIT kernel warmup (`test_jit_warmup.py`): non-CUDA and
    `SGLANG_CRASH_ON_JIT_COMPILE=1` gating, KV-width/alignment kernel
    selection, concurrent execution and failure isolation, native SGLang
    warmup-pool delegation, `SGLModelRunner` init/finally join lifecycle, and
    an `accelerator` CUDA cache-population round-trip.
- `unit_test/models/`: Model registry and cross-model contract tests:
  - static TTS `ModelCapabilities` declarations, registry lookup, aliases, and
    launcher startup logging.
- `unit_test/scheduling/`: Shared scheduling-service unit tests:
  - early-tail flushing remains opt-in when stream completion arrives
    before the final payload (`test_streaming_vocoder.py`).
  - `EvictHeapRadixCache` eviction-order equivalence against upstream
    `RadixCache` on randomized traces, heap boundedness and recovery after a
    full drain, and reset-then-reuse behavior.
  - deferred request admission completion, abort, and dependency-failure
    semantics.
  - prefill CUDA Graph policy: per-model backend eligibility, cap/bucket
    validation, shared cap-derived ladders, disable precedence, and
    capability/attestation wiring.
  - `ReferenceEncodeService` cache, same-key single-flight, timeout, failure,
    and revalidation semantics.
  - `StageOutputCache` thread safety: concurrent get/put byte-accounting,
    non-negative capacity validation, identity-checked removal that preserves
    newer replacements,
    the `remove_if` eviction predicate evaluated outside the lock (re-entrant
    and deadlock-free), and concurrent remove_if/put state integrity.
  - `build_sglang_server_args` on a real mini checkpoint: the record leaves the
    builder resolved once, the CUDA Graph config it declared reads back through
    `resolution_result` and the generation batch policy accessors, and the
    encoder memory reserve is applied to the declared fraction.
  - session unit KV admission (`test_session_row_admission.py`): a unit SGLang's
    prefill budget refuses for KV while nothing is running or admitted is marked
    for a `session_capacity_exhausted` end; a unit held behind other work, or
    held back for another reason, keeps waiting.
  - session unit KV refusal through the real scheduler, bridge, streaming
    session and a four-page CPU KV pool (`test_session_kv_refusal.py`): the
    refused unit leaves the waiting queue and the bridge with a
    `session_capacity_exhausted` error, its session keeps its KV until it
    closes, the unit queued behind it is admitted on the next pass, and the
    session's next unit is admitted once capacity returns.
- `unit_test/qwen3_asr/`: Qwen3-ASR unit tests:
  - pipeline config and stage factory `max_running_requests=64` default,
    async-decode default,
    and the dotted `factory.enable_async_decode` CLI override
  - RTX 4090 profile config resolution, SM-specific multimodal-attention
    defaults, and resolved decode CUDA Graph bucket diagnostics
  - single-source audio token length formula used by both processor and
    request builder paths
  - all 30 language-code/name mappings, Chinese compatibility aliases,
    automatic language detection, canonical forced-language prompts, and early
    unsupported-language rejection
  - token-level result adapter marker handling, avoiding decode/encode
    text round-trips for byte-level BPE output.
  - invalid encoded-audio classification versus operational loader failures,
    including transcription-route HTTP 400/500 mapping.
  - encoder CUDA graph runner: config-derived token buckets, dummy-window
    padding invariants, get_audio_feature routing with eager fallback, and a
    CUDA-only graph-vs-eager parity check of the captured layer stack.
- `unit_test/arkasr/`: ARK-ASR-3B unit tests:
  - asynchronous pre-LM encoder submission, bounded queue backpressure,
    single-flight deduplication, CPU cache validation, and failure recovery
  - pipeline config, stage factory concurrency defaults, encoder CUDA-graph
    working-set precapture, async-decode default, and the dotted `factory.enable_async_decode` CLI override
  - encoder CUDA graph runner: 2-D `(batch, T)` buckets aligned to
    `merge_factor`, batch buckets derived from `encoder_max_batch_size`,
    startup working-set precapture (no request-path capture), eager
    fallback for uncaptured shapes, and a CUDA-only graph-vs-eager
    parity check
  - audio-token count formula, audio-tower forward shape, marker-token
    suppression, and the fp16 encoder residual clamp.
  - streaming output: request-contract validation, chunked-prefill gating,
    rate-limited and terminal flushes, UTF-8 boundaries, per-request state,
    and `join(deltas).strip() == done.text`.
- `unit_test/fun_asr/`: Fun-ASR-Nano unit tests:
  - pipeline config and stage factory: single `asr` stage, `max_running_requests=64`,
    auto static KV budget, pre-LM encoder/cache defaults, scheduler-owned
    shutdown, disabled multimodal embedding cache and torch.compile, and
    `FunAsrNanoForConditionalGeneration` registry wiring
  - pending-build-aware prefill coalescing: pipeline config and stage factory
    defaults agree on coalesce batch size, wait window, idle admission, and
    the pending-build and decode-phase gates
  - pre-LM encoder service: bounded batching, complete-embedding validation,
    single-flight deduplication, stale cache races, CPU LRU budgets, failure
    isolation, stream-synchronized state commits, request-scoped OOM recovery,
    detached failure diagnostics, healthy-request continuation, telemetry, and
    worker shutdown
  - model audio-feature shape and checkpoint weight-loading contracts
  - request builder: inclusive audio offset recording, language-prompt prefix
    construction, encode-after-validation ordering, and result adapter
    direct-transcript decoding and token telemetry
  - streaming output: request-contract validation, chunked-prefill gating,
    rate-limited and terminal flushes, UTF-8 boundaries, per-request state,
    and direct-client aggregation without repeating the terminal transcript.
- `unit_test/fun_cosyvoice3/`: Fun-CosyVoice3 unit tests:
  - pipeline configuration and stage/registry contracts
  - request preprocessing, model-runner, and utility behavior
  - batched Flow inference with variable prompt/target lengths, CFG
    conditioning, bucketed admission, and serial-parity invariants
  - vocoder batching, conditioning handoff, output payload construction, and
    abort/error handling
  - opt-in Flow DiT TensorRT wrapper: ONNX resolution, request-wise CFG-pair
    chunking, CUDA-only attach, and mutual exclusion with torch.compile
- `unit_test/moss_transcribe_diarize/`: MOSS-Transcribe-Diarize unit tests:
  - pipeline config and stage factory default routing/memory contracts
  - request builder audio-source resolution, single-audio enforcement, audio
    token padding, and default transcribe+diarize prompt injection
  - pre-LM encoder service bounded batching, request-scoped OOM recovery,
    transactional embedding publication, and per-item fallback
  - verbose_json transcription adapter: architecture-based resolution, special
    token stripping, and speaker/timestamp segment parsing with fallback.
- `unit_test/qwen3_omni/` Qwen3-Omni unit tests:

  - public CLI/config behavior
  - example launcher config contract (TP/GPU/mem-fraction overrides)
  - SGLang argument builders
  - backend policy and quantization compatibility contracts
  - tokenizer and preprocessing fallback behavior
  - embedded-video audio ordering and silent-video handling; two videos plus
    standalone audio through the real processor, including sampled frame-rate
    validation, without model weights or accelerator hardware
  - audio cache identity from complete decoded content, mixed-batch cache
    hits, and cached output ownership across reused encoder buffers
    (`test_pipeline.py`, `test_audio_encoder_batch_dedup.py`). The output
    ownership case is marked `accelerator`; the cache-key cases use CPU.
  - preprocessing dispatch defaults to serial `SimpleScheduler`;
    `max_concurrency > 1` opts into `ThreadedSimpleScheduler`
    (`test_pipeline.py`).
  - threaded preprocessing request isolation, error propagation, and running
    request cancellation, plus repeated remote-image loading against a local
    HTTP server and media-loader cleanup on failure (`test_pipeline.py`).
  - memory flag contracts
  - colocation config and SGLang AR budget contracts
  - full-model fixture overrides target the preprocessing and thinker context
    limits without leaking thinker-only arguments into the decode stage
  - `Qwen3OmniPipelineState` request builders, including projected payload container
    isolation for mutable streaming state
  - vectorized thinker M-RoPE position indexing (`test_mrope_positions.py`):
    bit-identical differential coverage vs the sglang HF-port oracle for
    image / video / audio / audio-in-video / interleaved / mixed prompts,
    non-integer vision timescales, AIV end-of-sequence `st_idx` semantics,
    `_compute_mrope_positions` wiring, and the talker
    `talker_can_use_linear_mrope` safe gate
  - talker behavior, including partial-prefix startup gate, the real
    `_build_talker_request_data` propagation contract (input_ids,
    tts_pad_embed, sampling_seed, fallback chunks, thinker_done), and the
    per-row decode readiness (a row without its next text is excluded from the step with its KV and rejoins after it), projected prefill
    tensor storage/slicing, decode feedback/text FIFO consumption, and replay
    of generated-token input embeds after decode retract
  - `test_talker_codec_coalesce.py`: CPU frame-threshold, snapshot
    ownership, first-flush, post-prefix window cadence, EOS removal, final-tail,
    and feedback-order contracts. Early Talker startup opt-in, chunk gates, and
    config forwarding are covered in `test_talker.py` and `test_config_manager.py`.
  - the realtime Session route (`test_session_config.py`, `test_session_stage_graph.py`,
    `test_session_input.py`, `test_session_preprocessing.py`, `test_session_encoders.py`,
    `test_thinker_session.py`, `test_thinker_session_positions.py`, `test_talker_session.py`):
    the profile's stage routes and graph, the dialog's turn cutting, frame cap, interrupt
    and truncate forwarding over real coordinator routes, one prompt per turn with
    retained media rows, the thinker's native-session history, refill of an interrupted
    reply and rebuild after a truncate, M-RoPE positions over retained history against a
    one-shot computation, and the talker's one request per reply.
  - Code2Wav streaming/cleanup behavior plus bounded batching deadlines,
    fire rules, sub-batch decomposition, output equivalence, and lifecycle.
    `test_code2wav_batching.py` also covers per-window batch ceilings,
    staging-pool capacity, graph keys, and bounded first-window telemetry.
  - Code2Wav CUDA Graph lifecycle, exact-shape replay, atomic rollback, memory
    budget enforcement, eager fallbacks, replay failures, and JSON-safe stats;
    the `accelerator`-marked cases exercise real CUDA stream restoration and
    graph capture/replay. Run them with:

    ```bash
    pytest tests/unit_test/qwen3_omni/test_code2wav_cuda_graph.py -m accelerator -q
    ```
  - Code2Wav output overlap (depth-2 pipelined D2H): byte parity with the
    synchronous path, first-window and stream-done behavior, CUDA Graph replay,
    and slot lifecycle across abort and failure paths. The `accelerator` cases
    cover real pinned buffers and events, eager/graph parity, in-flight
    completion queries, abort recovery, and cross-device use.
  - Shared SnakeBeta: BF16 bitwise parity at any batch and channel count and the
    module's own epsilon, eager fallback,
    prewarm without runtime compilation, and factory installation before
    graph capture. The real checkpoint gates require explicit local paths:

    ```bash
    QWEN3_OMNI_MODEL_PATH=/path/to/Qwen3-Omni-30B-A3B-Instruct \
      pytest tests/unit_test/qwen3_omni/test_code2wav_snake_beta.py -q
    QWEN3_TTS_TOKENIZER_PATH=/path/to/speech_tokenizer \
      pytest tests/unit_test/qwen3_tts/test_incremental_codec.py -q
    ```

    Real checkpoint cases carry both `benchmark` and `accelerator` markers.
    Set `QWEN3_OMNI_CODES_PATH` to a directory of saved `[B, Q, T]` codec
    tensors (`.pt`) to additionally replay actual Talker outputs. Every
    supported activation must launch the fused kernel; full decoder PCM,
    exact-shape graph replay, and chunked decoding require `torch.equal`.
  - logit-shaping helpers (e.g. repetition penalty) numerical equivalence with the original per-row scalar formulas.
  - Thinker prefill contracts: `OmniPrefillInputs` adoption for text and
    audio-input → text-output prefills, whole-batch fail-closed qualification,
    audio placeholder/cursor handling across chunked prefill, fresh
    cached-audio-prefix eager fallback correctness, M-RoPE metadata
    preservation, and unsupported visual/deepstack paths remaining on the
    inherited eager path. Run the focused suite with:

    ```bash
    pytest tests/unit_test/qwen3_omni/test_thinker_prefill_contract.py -q
    ```
  - Speech prefill graph integration: H100 profile resolution, bootstrap
    capture/attestation, custom-eager counting, and phase-defined static
    auxiliary-hidden slicing with strict row-count validation.

- `unit_test/ming_omni/` Ming-Omni unit tests:

  - text + speech pipeline config and stage schema
  - omni serve CLI/config merge, default speech vs. text-only selection,
    launcher handoff, GPU placement, TP wiring, and unsupported flag capability
    boundaries
  - stage factory and scheduler contracts (preprocessing, encoders, thinker, talker, decode)
  - thinker bootstrap registration and Ming model runner wiring
  - multimodal embed injection (per-modality consumed state, pad-value fallback, short-embeds detection)
  - image/vision encoder TP context preservation
  - audio/image preprocessor placeholder construction and cache-key plumbing
  - talker executor request gating and result-builder modality merging
  - talker voice-preset validation (load-time manifest / wav existence, request-time prompt_wav_path priority), duration-cap heuristic, and `generate()` final-chunk flush across stop-token and step-ceiling exits
  - Bailing tokenizer loader fallback for vocab compatibility
  - TP topology validation (rank-specific stage specs, talker/thinker GPU collision detection, server_args alignment before infra init)
  - vision encoder `patch_embed` numerical equivalence: `nn.Conv3d` vs `F.linear` reshape at the substitution boundary, using synthetic weights without loading real Ming checkpoints.
  - streaming text decode (`MingStreamingDetokenizeScheduler` /
    `make_text_stream_output_builder`): per-token detokenization and delta
    emission with UTF-8 multibyte boundary safety, streaming vs. non-streaming
    final-result shape, stream-completion ordering races, per-request failure
    isolation, bounded orphan `_state` eviction with abort cleanup, and
    text-stream output gating on the `stream` flag, chunked prefill, and
    text-vs-audio-only output modalities
  - streaming speech glue and topology: thinker text/combined stream builders
    fanning token ids to decode and text to the segmenter (audio-only kept off
    decode), client merge of decode deltas with the talker stream, and
    `MingOmniStreamingSpeechPipelineConfig` wiring (segmenter between thinker and
    talker, terminal talker-stream stage, thinker/talker GPU-range collision
    rejection, streaming variant exposure).

- `unit_test/ming_tts/`: Ming-TTS unit tests:
  - request builder rejection for unsupported seed inputs until the FlowLoss RNG
    contract is exposed
  - request/result adapter finish semantics for empty latent output, stop-head
    finish, SGLang length finish, max-step length finish, and terminal cleanup
  - TP tail-failure propagation and idempotent abort cleanup without loading a
    model checkpoint
  - reference-audio content-cache identity and invalidation
  - audio decode behavior for zero generated latents without invoking AudioVAE.

- `unit_test/qwen3_tts/`: Qwen3-TTS unit tests:
  - pipeline config and registry contracts
  - OmniScheduler-backed AR stage factory wiring
  - request mapping for `ref_audio` / `ref_text` and `references`
  - incremental codec-to-vocoder ordering, priority batching, fallback parity,
    CUDA stream handoff, and abort/failure cleanup
  - streaming vocoder decode slots: per-thread pinned staging with one reused
    completion event, bad rows raised from `resolve()`, pageable fallback after
    pinned allocation failure, and slot retirement or process-lifetime
    retention when a launch or event wait fails (with a real CUDA reuse case)
  - model-owned default preservation for language and sampling parameters
  - Base, CustomVoice, and VoiceDesign request validation
  - voice-clone reference validation
  - pipeline payload state serialization
  - code-predictor CUDA-graph bit-identity, capture-failure fallback, top-k
    ladder masking, and enablement gating (env, `disable_cuda_graph`, TP).

- `unit_test/higgs_tts/`: Higgs TTS unit tests:
  - OmniScheduler-backed AR stage factory wiring
  - upstream Transformers codec binding and bundled-config state-dict structure
  - sampler-driven finish handling for eager and CUDA-graph paths
  - request builder sampling normalization and server-side token caps
  - model slot cleanup and engine timing in scheduler result adapters
  - async-decode one-step-lookahead parity with the synchronous collect path
  - async-decode default-on config + the dotted `factory.enable_async_decode` CLI override.

- `unit_test/moss_tts/`: MOSS-TTS unit tests:
  - pipeline config and registry contracts
  - OmniScheduler-backed AR/vocoder stage factory wiring
  - request mapping for `ref_audio`, `references`, and `token_count`
  - preprocessing handoff and abort cleanup behavior
  - delay-pattern runner, codec splitting, and seeded sampling contracts
  - incremental delay-row emission, bounded overlap decode parity, early-done
    final-tail handling, and streaming abort cleanup
  - shared MOSS-Audio-Tokenizer transformer and vocoder decoder packing,
    local-causal FlashAttention window equivalence, CUDA bf16 packed-vs-SDPA
    parity, zero-length handling, and flash-unavailable fallback.

- `unit_test/moss_tts_local/`: MOSS-TTS Local unit tests:
  - pipeline config, request builders, and scheduler adapter contracts
  - decode-state pool acquisition, launch-state gathers, repetition-penalty history, cleanup, and resume/retraction lifecycle
  - chunked prefill feedback/journal suppression and postprocess alignment checks
  - synchronous frame-decode parity harness and S0 gate coverage
  - streaming vocoder session lifecycle, per-request chunk-threshold and
    coalescing contracts, decode-failure isolation, and non-streaming full-sequence
    decode through the codec path.

- `unit_test/zonos2/`: ZONOS2 unit tests:
  - pipeline configuration, text normalization, and speaker/component caches
  - streaming vocoder chunking and flush behavior
  - scheduler terminal/abort cleanup, complete row reset and reuse, mixed-batch
    ownership, and async resolve contracts.

- `unit_test/utils/test_managed_workers.py`: CI worker command construction, GPU placement, parallel readiness, and process-group cleanup for `tests/utils/managed_workers.py`.
- `sglang_omni_router/tests/` (from the repository root): Rust router process, HTTP, media, WebSocket, and voice integration tests. Unit tests live next to the Rust implementation.

- `unit_test/serve/`: In-process serving API unit tests:
  - generation-stage SGLang server-args role mapping and CLI override capability boundaries
  - OpenAI-compatible request/response behavior
  - `use_audio_in_video` forwarding and HTTP 400/500 classification for invalid
    media, mixed audio presence, unequal sampled frame rates, and server failures
  - shared speech-to-text form, request, response-format, and serialization mechanics,
    including headerless G.711 uploads getting a WAV container at read time
  - streaming response framing and failure semantics.
  - the stop-list bounds that SGLang's `SamplingParams.normalize` enforces
    (stop string count, stop regex count and length) mapped to a bad request,
    the bounds themselves accepted, and an unrelated failure staying internal.
  - realtime barge-in cancellation, partial session updates, terminal races,
    VAD stop-to-start segmentation, and assistant-history truncation.
  - Browser-side realtime playback state is covered separately by
    `playground/qwen-omni/realtime/playback.test.js`.

- `unit_test/fishaudio_s2_pro/`: FishAudio S2-Pro unit tests:
  - inference prompt segmentation, reference VQ edge cases, and state contracts
  - TTS scheduler behavior
  - model-runner state transitions
  - vocoder batching/trim behavior
  - streaming vocoder chunking, flush, and abort behavior.

- `unit_test/voxtral_tts/`: Voxtral-TTS unit tests:
  - pipeline config and registry contracts
  - current `StageConfig` schema wiring
  - SGLang-backed generation and vocoder GPU placement contracts
  - terminal stage behavior.

- `unit_test/profiler/`: Request-level profiler unit tests:
  - `RequestEvent` schema and JSONL emit/append behavior
  - concurrent emit safety under multiple threads
  - lifecycle (start / stop / run_id mismatch / stage substitution)
  - timeline reconstruction, stage breakdown, hop breakdown, malformed-line tolerance.

- `unit_test/quantization/`: Tests for the compatibility layer on top of
  SGLang's native quantization (`sglang_omni/quantization.py`):
  - `resolve_quant_config` discovery from root/nested sub-configs and
    `compression_config`, plus edge cases (missing/empty quantization_config)
  - FP8 detection (with/without weight_block_size), weight_scale_inv reciprocal
    conversion, and error handling (empty/zero/non-finite/non-float scale tensors)
  - AutoRound stage-prefix normalization for block_name_to_quantize (string
    input is rejoined as a string; list input is normalized in place and
    stays a list) and extra_config regex keys via `normalize_quant_config`
  - `get_weight_preprocessor` contract: identity by default (native block-FP8,
    AutoRound), FP8 reciprocal preprocessor only when `fp8_scale_inverted=True`,
    nested config traversal
  - model_worker integration: `_apply_omni_quantization_adapters` triggers
    stage-local normalization from hf_config and nested text_config only when
    needed

- `unit_test/audar_tts/`: Audar-TTS protocol, pipeline configuration, public
  speech validation, reference-audio encoding and caching, llama.cpp generation,
  and 24 kHz vocoder output contracts.

- `unit_test/cli/`: SGLang backend registration, option forwarding,
  configuration-only launch behavior, and parity between
  `sglang serve --model-type omni` and `sgl-omni serve`.

- `unit_test/client/`: Audio conversion, resampling, channel preservation, and
  response decoding for completion, speech, log-probability, and rollout fields.

- `unit_test/diagnostics/`: GPU inventory and dependency diagnostics using
  mocked NVML and subprocess probes; no physical GPU is required.

- `unit_test/dots_tts/`: dots.tts pipeline and registry contracts, request
  lowering, reference encoding, model-runner lifecycle, flow matching, bounded
  acoustic state, vocoder batching, and streaming cleanup. CUDA Graph parity in
  `test_tail.py` is marked `accelerator`; the remaining tests run on CPU.

- `unit_test/haru/`: Haru realtime admission and first-frame output over a
  fake session client, and loading a mixture-of-experts checkpoint into a small
  model with bias-selected experts. Runner tests cover which steps replay the
  decode CUDA graph and how conversations borrow codec streams and prompts.
  Codec and sampling tests cover frame-by-frame codec output against the whole
  clip and which tokens the repetition penalty reaches. Config tests cover which
  `config.json` files the loader refuses. The CUDA graph and CUDA
  sampling tests are marked `accelerator`; the rest run on CPU without model
  weights and require SGLang, but do not start an engine.

- `unit_test/nemotron_voicechat/`: NemotronLabs VoiceChat request frame-count
  contract (thinker tokens vs talker steps), streaming code2wav equivalence
  with whole-utterance decoding, and checkpoint-shim isolation across
  checkpoint switches. Talker rollback tests cover paged KV ownership across
  stream waits and decode resumption using simulated decode preparation.
  Tests run on CPU without model weights; request and rollback tests require
  SGLang, but do not start an engine.

- `unit_test/personaplex/`: PersonaPlex delayed-timeline contract (stream
  delays, prompt phases, packaged-voice rows and the first generative
  position), chunked Mimi equivalence with whole-sequence encode/decode on
  random weights and the ring cache's oldest-entry drop, depformer per-step weight slicing and teacher forcing, the
  Llama-shaped backbone config and checkpoint shim, checkpoint weight routing
  and embedding columns, model-runner prefill/decode rows and frame handoff,
  per-request streaming code2wav and abort cleanup, preprocessing (caller
  channel, `audios` input, role prompt, voice resolution, `stage_params`),
  voice-archive unpacking (read-only fallback, no partial folder), and
  request lowering (decode budget, reference sampling defaults over client
  filler values, seeds, stream chunks, context limit, input validation), and
  full-duplex sessions (a session stepped unit by unit through the LM session
  adapter matches one offline request row for row, frame for frame and word
  for word, however the audio is cut into units; per-session Mimi encode and
  batched decode on the offline decode slots; the prompt handed on once; stage
  sizes and settings resolved through the session config; deployment and
  session voice, role prompt and sampling; the `/v1/realtime` events, and a
  session over the WebSocket against a scripted pipeline). CPU only, no
  weights; runner and request tests need SGLang but start no engine.

- `unit_test/miburi/`: MIBURI on tiny random native models: release-layout
  checkpoint keys mapped onto the gesture LM and motion codecs (every tensor
  loaded or named unused, weight norms folded), codec features to
  `smplx_motion` rows, the gesture stage's session contract (one 80 ms motion
  chunk per agent frame, idle slices in silence, batched sessions keeping the
  codes and, up to batched rounding, the motion they have alone), and the
  speech and gesture Session graph config. No weights; the `accelerator` cases
  put the same tiny runtime on the device for the gesture frame's device graph
  and its replay, a session, and the loader's weight placement.

- `unit_test/llada2_uni/`: LLaDA2-Uni request lowering to the upstream
  diffusion-language-model token-array contract.

- `unit_test/minimax_music3/`: MiniMax Music 3 request validation, placement,
  acoustic configuration, hidden-frame buffering, deterministic sampling,
  attention and decoder contracts, abort handling, relay tensor validation, and
  AR async decode committing the same frames as synchronous decode.
  Kernel, CUDA Graph and seeded-sampler async decode parity cases in
  `test_core.py` are marked `accelerator`.

- `unit_test/preprocessing/`: Reference-audio cache identity, bit-exact cached
  resampling, audio-source resolution (including declared G.711 bytes getting
  a WAV container), duration validation, fingerprinting, downmixing, and
  legacy input compatibility.
  `test_video.py` covers embedded-audio decoding, resampling, downmixing,
  absent/empty audio tracks, corrupt-media versus server errors, sibling-task
  cancellation, and decoder-thread cleanup under repeated cancellation. Its small
  video fixture uses PyAV, which is declared in all platform dependency sets.
  Failure probes stop after 32 packets. Media-loader tests cover image, audio
  and video sibling cleanup on failure and repeated cancellation.
  `test_resource_connector.py` covers the
  `MultiModalResourceConnector` local-media policy: bare local paths and
  `file://` URLs are both scoped to `allowed_local_media_path` once it is
  configured, and `..` traversal and symlink escapes are rejected before
  MediaIO is called.

- `unit_test/sampling/`: Random, explicit, and deterministically derived
  per-row sampling-seed contracts.

- `unit_test/vendor/`: Server-argument publication boundaries and the vendor
  RMSNorm patch staying on the fused-op dispatch path (dtype fallback,
  zero-token contract, kwargs passthrough).

- `unit_test/whisper_asr/`: Whisper pipeline configuration, encoder CUDA Graph,
  decoder LayerNorm fast-path placement, and PyTorch fallback behavior
  policy, pre-LM encoder batching and caching, prompt budgeting, concurrent
  tokenizer access, and request construction. These tests use fakes and run on
  CPU despite validating CUDA Graph policy.

- `unit_test/xpu/`: Intel XPU device selection and placement contracts plus
  installer rollback, interrupted-run recovery, and lock serialization. No
  accelerator is required.

- `unit_test/fixtures/`: Shared fakes, plus the runtime accelerator probe
  (`accelerator.py`, `require_cuda(min_devices)`) that `accelerator`-marked
  tests call in the test body. `mini_checkpoint.py` writes a two-layer Llama
  `config.json` for tests that need a record the SGLang resolution pipeline can
  resolve end to end. Single-test helpers should stay local until a second
  test needs them.

- `unit_test/pipeline/test_session_flow.py`: Ordered units, concurrent input/output,
  EOS receipts, configured routes, replica ownership, and input-clear accounting.
- `unit_test/pipeline/test_session_lifecycle.py`: Input/output limits, sequence
  rejection, partial open, slow close, worker failure,
  and scoped shutdown.
  These use `unit_test/fixtures/session_pipeline.py` for real spawned Stage workers,
  ZMQ control messages and shared-memory tensor relay. Tests on one linear
  topology share those workers for the pytest session; a test that stops a
  worker starts its own. Only model hooks are synthetic;
  they do not establish native-model or accelerator correctness.
- `unit_test/scheduling/test_session.py`: Session value validation, stage usage
  accounting, exact binary chunk wire sizes and state cleanup without worker processes. Run the session suite with
  `python -m pytest tests/unit_test/pipeline/test_session_*.py tests/unit_test/scheduling/test_session.py -q`.

- `unit_test/pipeline/test_session_graph_edges.py`: Graph edge semantics over spawned
  stage owners: a preempting interrupt drops the turn's queued output and not the next
  turn, input during an interrupt waits unfenced, `drop_oldest` edges between nodes and
  on the client's input, a control edge passing a full data edge, a blocking edge
  holding its producer, and a node failure failing the outputs and closing the graph.
- `unit_test/pipeline/test_session_shutdown.py`: Deterministic thread and trace
  fences cover shutdown during abort/append hooks and the open/append window
  between the final hook check and owner unlock, requiring exactly-once cleanup
  after native work returns without blocking shutdown.

### Streaming cascade

`unit_test/models/test_streaming_cascade.py`, `unit_test/pipeline/test_streaming_cascade.py`, `unit_test/serve/test_session_bridge.py`, `unit_test/serve/test_session_wire.py`, `unit_test/serve/test_realtime_turn_based.py`, `unit_test/pipeline/test_session_graph.py` and `unit_test/scheduling/test_streaming_vocoder_session.py` cover the cascade and the turn-based realtime interaction on CPU with loopback services; `test_model/test_streaming_cascade_realtime.py` runs against live services as described in the [Full-Duplex Guide](../docs/developer_reference/full_duplex_guide.md#streaming-cascade).

```bash
python -m pytest tests/unit_test/models/test_streaming_cascade.py tests/unit_test/pipeline/test_streaming_cascade.py tests/unit_test/serve/test_session_bridge.py tests/unit_test/serve/test_session_wire.py tests/unit_test/serve/test_realtime_turn_based.py tests/unit_test/pipeline/test_session_graph.py -q
```

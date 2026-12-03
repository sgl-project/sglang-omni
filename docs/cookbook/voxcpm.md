# VoxCPM integration validation

## Status and scope

This integration is under M0 validation and is not yet a release acceptance claim. See [the evidence and open gates](../design/voxcpm_m0_status.md). The intended single-GPU support is VoxCPM 1.0/1.5 text-only and reference audio with transcript, plus VoxCPM2 reference audio without transcript. Other accepted parameter combinations are not automatically supported modes. Multi-GPU execution and experimental optimizations are outside this milestone.

The model output sample rates are 16,000 Hz for VoxCPM 1.0, 44,100 Hz for VoxCPM 1.5 and 48,000 Hz for VoxCPM2. Reference input is decoded and resampled according to the checkpoint generation's official preprocessing; it need not already match the output rate.

## Single-GPU launch

Install the target repository dependencies and download the checkpoint at the revision used for validation. Select one allocated GPU using CUDA_VISIBLE_DEVICES; inside that process the selected card is logical device zero. The following commands bind the HTTP service to loopback.

```bash
sgl-omni serve --config examples/configs/voxcpm1.yaml --host 127.0.0.1 --port 8000
sgl-omni serve --config examples/configs/voxcpm.yaml --host 127.0.0.1 --port 8000
sgl-omni serve --config examples/configs/voxcpm2.yaml --host 127.0.0.1 --port 8000
```

These configurations select the repository's default execution policy; they do not imply that all acceptance gates have passed. For repeatable experiments, override model_path with the exact local checkpoint snapshot rather than allowing an unpinned Hub revision to change between runs. Full prefill CUDA Graph and torch.compile are not supported by this implementation. Custom CFM step counts use the required eager CFM fallback when they do not match the captured default.

## Opt-in numerical attention candidate

SGLANG_VOXCPM_ENABLE_NUMERICAL_ATTENTION=1 enables a development-only attention candidate before AR Graph capture. It remains disabled by default and does not resolve the measured end-to-end serial/mixed-batch divergence or frozen quality failures. It requires single-GPU unquantized synchronous execution, rejects speculative/async combinations and cached-prefix prefill, and uses the effective native context capacity for request admission and KV gathering. Native attention still runs to own KV writes and bookkeeping, so SDPA adds duplicate attention computation; this is not a performance optimization. Do not enable it as a release-quality workaround. Bounded Graph, replay, lifecycle and memory results and their limitations are recorded in the [numerical follow-up](../design/voxcpm_numerical_followup.md) and [status](../design/voxcpm_m0_status.md).

## Opt-in request-local numerical policy

SGLANG_VOXCPM_ENABLE_REQUEST_LOCAL_NUMERICS=1 selects the broader default-disabled candidate and implies numerical attention. It isolates AR request spans, diffusion rows and VAE streams without changing global torch precision settings or checkpoint parameters. It uses an instance-selected local scripted VAE activation, with exactly three one-second zero-audio encoder initialization passes before requests, followed by decoder/Graph setup. This fixed startup work is part of the measured policy; first real requests are not silently dropped. TorchScript executor specialization can be process-shared, so the flag does not promise independent JIT caches per instance or arbitrary dependency/device reproducibility.

The policy selects decoder semantics from loaded model properties: V1.0 uses a bounded per-request rolling latent window governed by streaming_prefix_len, V1.5 retains stateful context decoding, and V2 starts stateful VAE decoding without reference-context warmup while retaining reference conditioning in the LM/CFM. Complete and streaming service output use the same selected decoder semantics. The pinned official implementations do not use identical complete/stream decoder paths, so official complete-output quality is evaluated separately rather than inferred from streaming equivalence.

Candidate version-decoder-candidate-9370e126733b passes the frozen 448-output streaming matrix, all 22 point/interval metric gates, bounded three-version HTTP concurrent PCM checks and seven actual-GPU replay cases. Full bilingual complete-output evaluation now also passes all 22 point/interval gates with 21,644 candidate outputs and zero generation/scoring failures; final same-source performance completes twelve steady phases with valid telemetry. The scoring command's separate energy trace fails its sampling-gap requirement and is not accepted energy evidence. Final reproducible-tool delivery and review remain open; M0 is not accepted and this flag is not enabled by default. Row-local computation, repeated window decoding and native-plus-SDPA attention add overhead; no performance improvement is claimed. Prior failed candidates remain recorded in the [evaluation report](../design/voxcpm_m0_evaluation_report.md).

## Speech requests

All modes use /v1/audio/speech. A non-streaming WAV request is:

```bash
curl http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello, this is a speech test.","response_format":"wav","seed":7,"inference_timesteps":10,"cfg_value":2.0}' \
  --output speech.wav
```

For reference-conditioned synthesis, supply ref_audio as a supported audio data URI or an authorized audio URL, and include ref_text for both 1.x versions and continuation mode in VoxCPM2. Omit ref_text only for VoxCPM2's separately validated reference-only mode. A local file path requires the server's explicit --allowed-local-media-path configuration; do not expose arbitrary filesystem access.

```json
{
  "input": "The newly generated sentence.",
  "ref_audio": "data:audio/wav;base64,<encoded-reference-audio>",
  "ref_text": "The exact transcript of the reference recording.",
  "response_format": "wav",
  "seed": 7
}
```

For streaming, request raw PCM and consume chunks in arrival order. The concatenated body is signed 16-bit little-endian mono audio at the model's output sample rate, not a WAV file with a container header.

```bash
curl --no-buffer http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello, this is a speech test.","stream":true,"response_format":"pcm","seed":7}' \
  --output speech.pcm
```

## Generation and reproducibility

inference_timesteps selects CFM solver steps; cfg_value controls classifier-free guidance. max_new_tokens caps generated acoustic patches, not text tokens or milliseconds, and an official text-relative bound may lower the effective cap. min_len follows the pinned official zero-based stop-index rule; it is not a duration in seconds. streaming_prefix_len affects initial reference context and emission buffering, with version-specific defaults. Seeded requests use independent continuous generators; a seed alone does not guarantee bitwise equality across different attention backends, batch organizations or hardware.

## Validation records

Before accepting this integration, preserve the exact implementation digest, checkpoint/data/scorer revisions, effective generation settings and environment. GPU inference experiments must capture actual watts and energy, sampling coverage, power limits and competing processes, and distinguish loading/capture/warmup/steady-state/teardown. Equal configured power limits do not prove equal measured power. Development samples and their scores must remain separate from formal SeedTTS evaluation. The current implementation still has open formal quality, numerical acceptance, performance/energy and code-cleanup gates documented in the status page.

The repository artifact audit checks the frozen formal generation layout, complete index coverage, paired sample identities, audio SHA-256, mono finite samples, sample counts and version-specific output rates:

```bash
python scripts/voxcpm_artifact_audit.py \
  --generation-root .voxcpm-runs/formal \
  --artifact-base "$PWD" \
  --output .voxcpm-runs/formal-artifact-audit.json
```

Relative audio paths in records are resolved against --artifact-base, not the records directory. The default manifest requires formal indices starting at eight, with 1,080 English and 2,012 Chinese samples per supported mode and implementation. Missing, failed, duplicate, truncated, corrupted or unpaired records make the command fail. A successful artifact audit proves file-level completeness only: it does not validate scorer correctness, checkpoint parity, the current implementation's equivalence to the generation snapshot, or release acceptance. The output deliberately keeps acceptance_complete false.

The bounded local type-analysis command used during validation is:

```bash
uv tool run --from mypy==2.4.1 mypy \
  --follow-imports=skip --ignore-missing-imports \
  sglang_omni/models/voxcpm \
  sglang_omni/models/voxcpm2 \
  sglang_omni/models/voxcpm_common \
  scripts/voxcpm_artifact_audit.py
```

This isolates the analyzer from inference dependencies and checks the named local files, but skipped dependency imports limit its guarantees. It must not be described as strict dependency-aware checking.

Recompute one frozen quality cell from its original score records without invoking the ASR or speaker model:

```bash
python scripts/voxcpm_quality_report.py \
  .voxcpm-runs/streaming-scores/v15/en/continuation/asr-scores.jsonl \
  --expected-pairs 32 \
  --output .voxcpm-runs/streaming-quality-recomputed.json
```

Use --expected-pairs 1080 for English formal cells or 2012 for Chinese formal cells. The command requires exact indices starting at eight, complete unique official/Omni pairs, matching identities and ASR references, successful scoring, finite similarity values and required counts. It uses the frozen bootstrap seed and 10,000 paired resamples. ASR differences are Omni minus official in percentage points, with an upper limit of 0.5; speaker similarity uses unscaled cosine units (the scorer's percentage divided by 100, with valid values from -1 to 1) and the Omni-minus-official difference has a lower limit of -0.01. Negative individual cosine scores are retained, not clipped or excluded. The command exits nonzero if the point estimate or its interval is outside the limit. This is a conservative statistical report, not a replacement for the complete milestone acceptance decision; acceptance_complete remains false. Original scores and historical summaries are never overwritten.

For a complete quality matrix, require all 22 declared cells rather than assembling a successful subset:

```bash
python scripts/voxcpm_quality_report.py \
  --score-root .voxcpm-runs/formal \
  --output .voxcpm-runs/formal-quality-matrix.json
```

Add --streaming for the frozen 32-pair-per-cell subset and select its score root. Matrix mode checks each record's version/language/mode/metric against its expected path, reports missing/invalid cells, and returns nonzero for any incomplete cell, point-limit failure or interval crossing. It does not accept --expected-pairs or a positional score file, so the frozen matrix sizes cannot be accidentally mixed with a single-cell command. No matrix result implies M0 acceptance; acceptance_complete stays false.

## Maintained evaluation entrypoints

Run from the repository root using module invocation so benchmark imports resolve without patching sys.path. scripts.voxcpm_generate generates one candidate cell from an explicitly selected Parquet file and pinned local checkpoint, without importing the official implementation. It requires a new output directory, preserves every failed request and capped completion, and exits nonzero on failures. It deliberately refuses silent index truncation and does not overwrite or resume existing artifacts. Formal English uses [8,1088) and Chinese [8,2020); repeat text/continuation for each version and isolated only for V2.

```bash
SGLANG_VOXCPM_ENABLE_REQUEST_LOCAL_NUMERICS=1 \
CUDA_VISIBLE_DEVICES=<allocated-gpu-uuid> \
python -m scripts.voxcpm_generate \
  --checkpoint <pinned-local-checkpoint> \
  --dataset <frozen-en-parquet> \
  --version v1 --language en --mode text \
  --start-index 8 --end-index 1088 \
  --output-directory <new-generation-root>/v1/en/text/omni
```

Archive the exact source/checkpoint/dataset digests and environment before generation; the generated manifest records dataset identity and selected policy but is not a comprehensive source archive. The validated fixed policy uses seed7, CFM10, CFG2, min_len2, requested512 patches, native text-relative effective limits, max_running_requests2, memory fraction0.35 and decode Graph buckets1/2. Wrap GPU commands with scripts/voxcpm_power_capture.py; keep failed telemetry traces instead of weakening sampling gates. The historical campaign used a separately frozen local harness with resume support; the maintained CLI is a new reproducibility entrypoint, not the source of those original results.

scripts.voxcpm_score scores both implementations in a complete cell into a new score file, using explicit pinned local model paths and unchanged repository normalization. Both official and omni directories must contain all formal records; failed, missing, duplicate or truncated generation records are refused rather than filtered. It never overwrites frozen official scores or existing score files. Use a separate output path when validating scorer reproducibility against an archived score file.

```bash
CUDA_VISIBLE_DEVICES=<allocated-gpu-uuid> \
python -m scripts.voxcpm_score \
  --cell-directory <generation-root>/v1/en/text \
  --artifact-base <repository-root> --dataset <frozen-en-parquet> \
  --metric asr --asr-model <pinned-whisper-large-v3-snapshot> \
  --output <new-asr-score-file.jsonl>
```

For reference modes use --metric similarity --speaker-checkpoint <pinned-speaker-checkpoint> --wavlm-base <pinned-wavlm-snapshot>, omitting --asr-model. Speaker cosine remains divided by100 without clipping. Failed metric calls are recorded and cause nonzero exit; subsequent paired reporting refuses a successful-only subset. Run the artifact audit before scoring, then the paired quality reporter with the original complete or streaming partition size. These entrypoints do not regenerate the official baseline, archive dependencies automatically or establish release acceptance by themselves. HTTP reproduction uses the service commands above; retained bounded concurrency/disconnect harnesses remain campaign artifacts rather than a general load-test suite.

## Opt-in KV replay validation

Path-consistent KV replay is experimental and default off. Set SGLANG_VOXCPM_ENABLE_KV_REPLAY=1 explicitly to exercise it; async decode and speculative/overlap replay are not supported. The checker below performs a real scheduler pause/retract/continue after a stream chunk and compares against an unretracted request on the selected GPU:

```bash
CUDA_VISIBLE_DEVICES=<allocated-gpu-uuid> \
SGLANG_VOXCPM_ENABLE_KV_REPLAY=1 \
python scripts/voxcpm_retraction_check.py \
  --checkpoint <local-pinned-checkpoint> \
  --variant voxcpm \
  --output-directory <new-artifact-directory>
```

Use --variant voxcpm2 for VoxCPM2; add --deterministic only when evaluating that separately declared runtime policy. Wrap this command with scripts/voxcpm_power_capture.py for GPU telemetry. The output directory must be new. The checker records actual retraction count, execution policy, stopping reasons, exact waveform comparison and resource reclamation, and saves both waveforms. Output differences or missing retraction return nonzero; command success does not mean the entire M0 quality contract passed. The default long text and 64-patch cap test capped completion; use an explicitly recorded short --text and larger --max-patches for a natural-stop probe. A very short request can finish before the pause is processed, which correctly fails the required actual-retraction check rather than silently claiming coverage.

For reference continuation, add --reference-audio <local-reference.wav> and --reference-text <transcript>; VoxCPM 1.x checks require both to stay within declared modes. VoxCPM2 reference-only omits --reference-text. Use --cfm-steps 4 to verify the nondefault CFM fallback and --retractions 2 for repeated restoration. Actual retraction count must equal the requested count or the command fails. The report records these settings and input text rather than assuming the default workload. This remains a sequential single-request control, not a mixed-concurrency or injected-error test.

The existing runtime test module also contains accelerator-marked live retraction cases. Set CUDA_VISIBLE_DEVICES to the allocated GPU and VOXCPM_TEST_CHECKPOINT_V1, VOXCPM_TEST_CHECKPOINT_V15 and VOXCPM_TEST_CHECKPOINT_V2 to pinned local checkpoint directories, then run:

```bash
python -m pytest tests/unit_test/voxcpm/test_runtime.py \
  -m accelerator -k live_kv_retraction -q
```

The matrix has three text and four reference cases. Reference cases additionally require VOXCPM_TEST_REFERENCE_AUDIO; continuation cases require VOXCPM_TEST_REFERENCE_TEXT. They request two retractions and four-step CFM, while text cases request one retraction. Each case without its explicit checkpoint, reference inputs or GPU allocation is skipped with a reason, not counted as a successful GPU test. Configured cases invoke the maintained CLI and require actual retraction, exact waveforms/metadata and resource reclamation. Run sequentially on the allocated device and wrap the test command with the power-capture tool when collecting acceptance evidence.

# Omni Understanding Reference Results, May 2026

Full-set results for Qwen3-Omni on one GPU, last refreshed in April and May 2026 ([#411](https://github.com/sgl-project/sglang-omni/pull/411), [#351](https://github.com/sgl-project/sglang-omni/pull/351)). They are a record of those runs, not CI thresholds and not current numbers: CI runs subsets with its own thresholds, and current results are in the cookbooks. They moved here from the docstrings of the scripts that `python -m benchmarks run omni/...` replaced. `modalities=text+audio`, `enable_audio=True` and `thinker-talker` rows requested speech output.

## MMSU

Benchmark: MMSU     |  Dataset: MMSU full (5000 samples)
Hardware:  1 x H200 (default; non-H200 sources are tagged in Source column)
Last verified: 2026-05-04

### Accuracy (accuracy)

| Model      | Config                | overall_accuracy | parseable_samples | unparseable_samples | Source                        |
| ---------- | --------------------- | ---------------- | ----------------- | ------------------- | ----------------------------- |
| Qwen3-Omni | modalities=text       | 70.96%           | 4999/5000         | 1                   | PR #411 [H200, V1-pipeline, full-set, c=8] |
| Qwen3-Omni | modalities=text+audio | 70.70%           | 5000/5000         | 0                   | PR #411 [H200, V1-pipeline, full-set, c=8] |
| Qwen3-Omni | modalities=text       | 71.10%           | 4999/5000         | 1                   | PR #351 [H100, full-set, c=8] |
| Qwen3-Omni | modalities=text+audio | 71.14%           | 5000/5000         | 0                   | PR #351 [H100, full-set, c=8] |
| Qwen3-Omni | modalities=text       | 70.76%           | 4999/5000         | 1                   | PR #411 [H100, V1-pipeline, full-set, c=8] |
| Qwen3-Omni | modalities=text+audio | 70.82%           | 5000/5000         | 0                   | PR #411 [H100, V1-pipeline, full-set, c=8] |

### Speed (speed)

| Model      | Config                | latency_mean_s | latency_p95_s | throughput_qps | output_tok_per_req_s | Source                                          |
| ---------- | --------------------- | -------------- | ------------- | -------------- | ------------------------------ | ----------------------------------------------- |
| Qwen3-Omni | modalities=text       | 0.209          | 0.290         | 38.31          | 9.9                            | PR #411 [H200, V1-pipeline, full-set, c=8]             |
| Qwen3-Omni | modalities=text+audio | 0.207          | 0.278         | 38.59          | 10.0                           | PR #411 [H200, V1-pipeline, full-set, c=8, text-only server] |
| Qwen3-Omni | modalities=text       | 0.512          | 0.864         | 15.598         | 4.0                            | PR #351 [H100, full-set, c=8]                   |
| Qwen3-Omni | modalities=text+audio | 0.515          | 0.884         | 15.521         | 4.0                            | PR #351 [H100, full-set, c=8] (text-only server) |
| Qwen3-Omni | modalities=text       | 0.188          | 0.261         | 42.64          | 11.0                           | PR #411 [H100, V1-pipeline, full-set, c=8] |
| Qwen3-Omni | modalities=text+audio | 0.191          | 0.264         | 41.82          | 10.8                           | PR #411 [H100, V1-pipeline, full-set, c=8, text-only server] |

### Local v1 Pipeline Result (this workspace, 2026-05-01)

This local run used the stage-6 talker prompt on the full 2000-sample
`zhaochenyang20/mmsu-ci-2000` backing set, not the 5000-sample `ddwang2000/MMSU`
full set summarized above, so it is not directly apples-to-apples with the
reference rows.

### Accuracy (summary)

| Model      | Config                         | overall_accuracy | parseable_samples | unparseable_samples | Source                                                                       |
| ---------- | ------------------------------ | ---------------- | ----------------- | ------------------- | ---------------------------------------------------------------------------- |
| Qwen3-Omni | stage6 talker, mmsu-ci-2000    | 70.05%           | 1996/2000         | 4                   | local v1 run [H200, 2000-sample stage-6 backing set, speech pipeline, c=1] |

### Speed (speed)

| Model      | Config                         | latency_mean_s | latency_p95_s | throughput_qps | output_tok_per_req_s | Source                                                                       |
| ---------- | ------------------------------ | -------------- | ------------- | -------------- | ------------------------------ | ---------------------------------------------------------------------------- |
| Qwen3-Omni | stage6 talker, mmsu-ci-2000    | 22.049         | 31.935        | 0.362          | 2.7                            | local v1 run [H200, 2000-sample stage-6 backing set, speech pipeline, c=1] |

Additional local notes: `audio_returned=2000/2000`, `rtf_mean=1.2704`.

## MMMU

Benchmark: MMMU     |  Dataset: MMMU_val (900 samples, all 30 subjects)
Hardware:  1 x H200 (default; non-H200 sources are tagged in Source column)
Last verified: 2026-05-04

### Accuracy (summary)

| Model      | Config             | accuracy | correct | failed | unparseable | Source                                                 |
| ---------- | ------------------ | -------- | ------- | ------ | ----------- | ------------------------------------------------------ |
| Qwen3-Omni | enable_audio=False | 67.89%   | 611/900 | 0      | 22          | PR #411 [H200, V1-pipeline, full-set, c=8, max_tokens=2048]   |
| Qwen3-Omni | enable_audio=True  | 62.00%   | 31/50   | 0      | 3           | PR #411 [H200, V1-pipeline, 50-sample subset, c=1, max_tokens=2048] |
| Qwen3-Omni | enable_audio=False | 66.11%   | 595/900 | 0      | 28          | PR #351 [H100, full-set, c=8, max_tokens=2048, text-only server] |
| Qwen3-Omni | enable_audio=True  | 18.00%   | 9/50    | 21     | 20          | PR #351 [H100, 50-sample subset, c=1, max_tokens=64, timeout=120s] |
| Qwen3-Omni | enable_audio=False | 66.67%   | 600/900 | 0      | 28          | PR #411 [H100, V1-pipeline, full-set, c=8, max_tokens=2048] |
| Qwen3-Omni | enable_audio=True  | 68.00%   | 34/50   | 0      | 2           | PR #411 [H100, V1-pipeline, 50-sample subset, c=1, max_tokens=2048] |

Note (Xuesong): full 900 not runfor enable_audio = True — Issue #276 talker is c=1 only and ~2 min/sample (~30 h for full set). 15/50 requests failed
 in audio generation (Issue #276); on the 35 completed requests accuracy = 65.7%.

### Speed (speed)

| Model      | Config             | latency_mean_s | latency_p95_s | throughput_qps | output_tok_per_req_s | Source                                                     |
| ---------- | ------------------ | -------------- | ------------- | -------------- | ------------------------------ | ---------------------------------------------------------- |
| Qwen3-Omni | enable_audio=False | 5.987          | 21.167        | 1.313          | 85.0                           | PR #411 [H200, V1-pipeline, full-set, c=8, max_tokens=2048]       |
| Qwen3-Omni | enable_audio=True  | 20.364         | 47.493        | 0.048          | 30.1                           | PR #411 [H200, V1-pipeline, **50-sample subset**, c=1, max_tokens=2048] |
| Qwen3-Omni | enable_audio=False | 20.297         | 74.122        | 0.392          | 25.4                           | PR #351 [H100, full-set, c=8, max_tokens=2048, text-only server] |
| Qwen3-Omni | enable_audio=True  | 19.579         | 23.147        | 0.009          | 3.3                            | PR #351 [H100, 50-sample subset, c=1, max_tokens=64, timeout=120s] |
| Qwen3-Omni | enable_audio=False | 7.180          | 25.633        | 1.101          | 72.5                           | PR #411 [H100, V1-pipeline, full-set, c=8, max_tokens=2048] |
| Qwen3-Omni | enable_audio=True  | 17.124         | 43.292        | 0.057          | 32.9                           | PR #411 [H100, V1-pipeline, **50-sample subset**, c=1, max_tokens=2048] |

### Local v1 Pipeline Result (this workspace, 2026-05-01)

### Accuracy (summary)

| Model      | Config             | accuracy | correct | failed | unparseable | Source                                                       |
| ---------- | ------------------ | -------- | ------- | ------ | ----------- | ------------------------------------------------------------ |
| Qwen3-Omni | enable_audio=False | 67.11%   | 604/900 | 0      | 26          | local v1 sweep [H200, full-set, c=8, max_tokens=2048]       |

### Speed (speed)

| Model      | Config             | latency_mean_s | latency_p95_s | throughput_qps | output_tok_per_req_s | Source                                                       |
| ---------- | ------------------ | -------------- | ------------- | -------------- | ------------------------------ | ------------------------------------------------------------ |
| Qwen3-Omni | enable_audio=False | 6.542          | 21.356        | 1.202          | 76.5                           | local v1 sweep [H200, full-set, c=8, max_tokens=2048]       |

## Video-MME

Benchmark: Video-MME | Dataset: zhaochenyang20/Video_MME test split (2520 questions full)
Hardware:  1 x H200
Last verified: 2026-04-26

### Accuracy (full set)

| Model      | Config                      | accuracy | correct   | failed | unparseable | Source                                                                    |
| ---------- | --------------------------- | -------- | --------- | ------ | ----------- | ------------------------------------------------------------------------- |
| Qwen3-Omni | thinker-only, full-set, c=4 | 64.74%   | 1616/2496 | 0      | 81          | PR #411 [H200, c=4, max_tokens=256]                                 |
| Qwen3-Omni | thinker-only, full-set, c=4 | 65.06%   | 1624/2496 | 0      | 72          | PR #411 [H100, c=4, max_tokens=256]                                 |

### Speed (full set)

| Model      | Config                      | completed | failed | latency_mean_s | latency_median_s | latency_p95_s | latency_p99_s | output_tok_per_req_s | output_tokens_mean | output_tokens_total | prompt_tokens_mean | prompt_tokens_total | throughput_qps | Source                                                                    |
| ---------- | --------------------------- | --------- | ------ | -------------- | ---------------- | ------------- | ------------- | ------------------------------ | --------------- | ---------------- | ------------------ | ------------------- | -------------- | ------------------------------------------------------------------------- |
| Qwen3-Omni | thinker-only, full-set, c=4 | 2496      | 0      | 17.763         | 18.324           | 21.299        | 22.501        | 6.5                            | 115.0           | 286459           | 13769.0            | 34366523            | 0.225          | PR #411 [H200, c=4, max_tokens=256]                                 |
| Qwen3-Omni | thinker-only, full-set, c=4 | 2496      | 0      | 15.468         | 16.089           | 18.826        | 19.790        | 7.4                            | 115.0           | 287139           | 13769.0            | 34366523            | 0.258          | PR #411 [H100, c=4, max_tokens=256]                                 |

## Video-AMME

Benchmark: Video-AMME | Dataset: zhaochenyang20/Video_AMME_ci test split (50 questions)
Hardware:  1 x H200
Last verified: 2026-04-26

### Accuracy

| Model      | Config                | accuracy | correct | failed | unparseable | Source                                                              |
| ---------- | --------------------- | -------- | ------- | ------ | ----------- | ------------------------------------------------------------------- |
| Qwen3-Omni | thinker-only, ci-50, c=8 | 66.00%   | 33/50   | 0      | 0           | PR #411 [H200, c=8, max_tokens=256] |
| Qwen3-Omni | thinker-talker, ci-50, c=8 | 64.00%   | 32/50   | 0      | 0           | PR #411 [H200, c=8, max_tokens=256] |
| Qwen3-Omni | thinker-only, ci-50, c=8 | 66.00%   | 33/50   | 0      | 0           | PR #411 [H100, c=8, max_tokens=256] |
| Qwen3-Omni | thinker-talker, ci-50, c=8 | 68.00%   | 34/50   | 0      | 0           | local [H100, c=8, max_tokens=256] |

### Speed

| Model      | Config                | completed | failed | latency_mean_s | latency_median_s | latency_p95_s | latency_p99_s | output_tok_per_req_s | output_tokens_mean | output_tokens_total | prompt_tokens_mean | prompt_tokens_total | throughput_qps | Source                                                              |
| ---------- | --------------------- | --------- | ------ | -------------- | ---------------- | ------------- | ------------- | ------------------------------ | --------------- | ---------------- | ------------------ | ------------------- | -------------- | ------------------------------------------------------------------- |
| Qwen3-Omni | thinker-only, ci-50, c=8 | 50        | 0      | 44.530         | 46.846           | 52.694        | 53.180        | 0.9                            | 40.0            | 2025             | 21684.0            | 1084218             | 0.167          | PR #411 [H200, c=8, max_tokens=256] |
| Qwen3-Omni | thinker-talker, ci-50, c=8 | 50        | 0      | 40.423         | 40.063           | 63.088        | 81.046        | 1.0                            | 41.0            | 2050             | 21684.0            | 1084218             | 0.193          | PR #411 [H200, c=8, max_tokens=256] |
| Qwen3-Omni | thinker-only, ci-50, c=8 | 50        | 0      | 38.408         | 40.320           | 44.883        | 45.764        | 1.1                            | 44.0            | 2181             | 21684.0            | 1084218             | 0.194          | PR #411 [H100, c=8, max_tokens=256] |
| Qwen3-Omni | thinker-talker, ci-50, c=8 | 50        | 0      | 33.618         | 33.365           | 46.380        | 58.321        | 1.3                            | 42.0            | 2123             | 21684.0            | 1084218             | 0.230          | local [H100, c=8, max_tokens=256] |

### Talker WER

| Model      | Config                    | evaluated | skipped | wer_corpus | wer_per_sample_mean | wer_per_sample_p95 | wer_per_sample_max | n_above_50_pct_wer | rtf_mean | audio_duration_mean_s | Source                                                              |
| ---------- | ------------------------- | --------- | ------- | ---------- | ------------------- | ------------------ | ------------------ | ------------------ | -------- | --------------------- | ------------------------------------------------------------------- |
| Qwen3-Omni | thinker-talker, ci-50, c=8 | 50/50     | 0       | 2.58%      | 18.87%              | 155.00%            | 200.00%            | 6                  | 6.3183   | 11.750                | PR #411 [H200, c=8, max_tokens=256] |
| Qwen3-Omni | thinker-talker, ci-50, c=8 | 50/50     | 0       | 2.29%      | 11.94%              | 100.00%            | 200.00%            | 4                  | 6.0412   | 12.356                | local [H100, c=8, max_tokens=256] |

### Local v1 Pipeline Result (this workspace, 2026-05-01)

### Accuracy

| Model      | Config                   | accuracy | correct | failed | unparseable | Source                                               |
| ---------- | ------------------------ | -------- | ------- | ------ | ----------- | ---------------------------------------------------- |
| Qwen3-Omni | thinker-only, ci-50, c=8 | 68.00%   | 34/50   | 0      | 0           | local v1 sweep [H200, ci-50, c=8, max_tokens=256]   |

### Speed

| Model      | Config                   | completed | failed | latency_mean_s | latency_median_s | latency_p95_s | latency_p99_s | output_tok_per_req_s | output_tokens_mean | output_tokens_total | prompt_tokens_mean | prompt_tokens_total | throughput_qps | Source                                               |
| ---------- | ------------------------ | --------- | ------ | -------------- | ---------------- | ------------- | ------------- | ------------------------------ | --------------- | ---------------- | ------------------ | ------------------- | -------------- | ---------------------------------------------------- |
| Qwen3-Omni | thinker-only, ci-50, c=8 | 50        | 0      | 133.245        | 137.354          | 155.201       | 159.106       | 0.3                            | 43              | 2172             | 21684              | 1084218             | 0.058          | local v1 sweep [H200, ci-50, c=8, max_tokens=256]   |

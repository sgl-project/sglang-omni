<!-- Thank you for your contribution! We appreciate it. The following guidelines will help improve your pull request and facilitate feedback. If anything is unclear, don't hesitate to submit your pull request and ask the maintainers for assistance. Fill in `Motivation` and `Modifications` before you mark the pull request Ready for review: a PR description check reports either section while it is missing or still holds only template text. -->

## Motivation

<!-- Explain the purpose of this PR and the goals it aims to achieve. -->

## Modifications

<!-- Describe the changes made in this PR. -->

## Related Issues

<!-- Link to any related issues here. e.g. "Fixes #123" or "Closes #456" -->

## Accuracy Test

<!-- If this PR affects model-side code (e.g., kernels, model architecture), please provide accuracy test results. Ref: https://docs.sglang.io/docs/developer_guide/evaluating_new_models -->

## Benchmark & Profiling

<!-- If this PR is expected to impact performance, please provide benchmark and profiling results. Ref: https://docs.sglang.io/docs/developer_guide/benchmark_and_profiling -->

## Checklist

- [ ] Format your code according with pre-commit.
- [ ] If this PR changes docs or claims a performance difference, paste the contributor checklist from `CONTRIBUTING.md`.
- [ ] Add unit tests.
- [ ] Update documentation / docstrings / example tutorials as needed.
- [ ] Provide throughput / latency benchmark results and accuracy evaluation results as needed.
- [ ] For reviewers: If you haven't made any contributions to this PR and are only assisting with merging the main branch, please remove yourself as a co-author when merging the PR.

## CI

Fork PRs need a persistent `approved-to-run-ci` label in addition to test-selection labels for Omni CI, CPU CI, XPU CI, NPU CI, Mac CI and Mac Metal CI. An authorized maintainer runs `/approve-ci` once, or `/tag-and-rerun-ci <targets>` to grant `approved-to-run-ci` and select tests together. For example, `/tag-and-rerun-ci unit-test` adds `run-unit-test-ci-only` and re-runs Omni CI through the existing Sec-Bot gate in one step. By default (`CI_APPROVAL_MODE` unset or `pr`), this authorizes future commits until the label is removed; when `CI_APPROVAL_MODE=commit` is enabled, each new commit also runs the synchronous GitHub-hosted Sec-Bot gate (`.github/workflows/_secbot-gate.yml`) or requires a `/approve-ci <sha> --force` override. Sidebar `run-*` labels alone only select tests and never grant authorization.

Lint runs on GitHub-hosted runners for every PR, and Test Layout, Docs Check, Playground Test and Rust Router for every PR that changes more than the MLX path (`sglang_omni_mlx/`, `Voxt/` and their workflows); the NPU image build runs for PRs that change its Dockerfile, installer, pyproject files or workflows, and `lint` must pass before merging. The rest of CI runs on self-hosted runners, starts only after lint passes, and requires a maintainer to add CI labels. A PR that changes only the MLX path does not start Omni CI, but Mac CI fails without a label: `run-mac-ci` runs its Mac tests, and `run-lint-only` runs none. Once labeled, every subsequent push re-triggers CI as long as the labels remain. Draft PRs are skipped even if labeled.

- `run-lint-only` runs lint only. The self-hosted gates succeed and run no tests. Maintainers can select it in the PR sidebar without granting CI approval. It does not turn off a stage label that is also present. `/tag-and-rerun-ci lint` adds it and re-runs the Omni CI gate without granting `approved-to-run-ci` or rerunning hardware.
- A stage label runs one stage, and there is no label that runs every stage: `run-asr-ci`, `run-tts-ci`, `run-mps-ci`, `run-omni-ci`, `run-native-duplex`, `run-turn-based-duplex` and `run-cascaded-duplex` on H100, `run-intel-cpu-ci` (Intel Xeon), `run-intel-xpu-ci` (Intel GPU), `run-npu-ci` (Ascend A2), `run-mac-ci` (MLX or Voxt) and `run-mac-metal-ci` (real-model Metal tests). The hardware stages still skip a PR that touches none of their paths.
- On a ready PR that matches the Voxt CI paths, `run-mac-ci` also runs the Voxt Go checks on Linux.
- Any stage label except `run-mac-ci` and `run-mac-metal-ci`, and any model label, also runs the hosted CPU and H100 accelerator unit tests.
- `run-unit-test-ci-only` runs just the hosted CPU and H100 accelerator unit tests when no other stage labels are present. Use `/tag-and-rerun-ci unit-test` to add it and re-run completed CI.
- A model label picks the model of every selected stage that accepts it. An ASR, TTS or Omni model label alone runs only the jobs that test its model; a model label never selects MPS. Without one, a selected stage draws its model at random. Keep at most one model label per stage.
  - ASR: `run-asr-ci` runs every ASR job. A model label alone runs only the jobs for its model: `run-moss-transcribe-diarize` runs MOSS-TD multi-speaker, `run-ark-asr-3b` or `run-whisper-large-v3` runs SeedTTS ASR on that model, and `run-fun-asr-nano-2512` or `run-qwen3-asr-1.7b` runs SeedTTS ASR and Realtime ASR on that model.
  - TTS: `run-tts-ci` runs every TTS job. A model label alone runs the TTS model jobs on that model, and `run-higgs-tts-3-4b` also runs Higgs serving stress: `run-higgs-tts-3-4b`, `run-moss-tts-local-transformer-v1.5`, `run-qwen3-tts-12hz-1.7b-base`, `run-qwen3-tts-12hz-1.7b-customvoice` (label only, never drawn), `run-fun-cosyvoice3-0.5b-2512`.
  - MPS: `run-mps-ci` is the only MPS stage label. With it, `run-higgs-tts-3-4b` or `run-moss-tts-local-transformer-v1.5` pins the MPS model and adds no TTS job; with both stage labels, one model label selects that model for both.
  - Omni: `run-omni-ci` runs the Omni stage. A model label alone runs it on that model: `run-qwen3-omni-30b-a3b-instruct`, `run-minicpm-o-4.5`, `run-minicpm-o-5.5`.
  - Intel GPU: with `run-intel-xpu-ci`, `run-qwen3-asr-1.7b` also runs `tests/unit_test/qwen3_asr`, `run-ark-asr-3b` runs `tests/unit_test/arkasr` and `run-qwen3-tts-12hz-1.7b-base` or `run-qwen3-tts-12hz-1.7b-customvoice` runs `tests/unit_test/qwen3_tts` on the Intel GPU, and `run-whisper-large-v3` runs the host-side tests in `tests/unit_test/whisper_asr` inside XPU CI (Whisper's CUDA-gated device tests skip on XPU). Of the Qwen3-TTS device tests, the speaker encoder and incremental codec graph tests run on the Intel GPU, and the rest, which need CUDA or an Ascend NPU, skip. For example, use `/tag-and-rerun-ci intel-xpu qwen3-asr`, `/tag-and-rerun-ci intel-xpu ark-asr`, `/tag-and-rerun-ci intel-xpu whisper-asr` or `/tag-and-rerun-ci intel-xpu qwen3-tts`.

Use `/tag-and-rerun-ci` with short targets, for example `/tag-and-rerun-ci tts asr` or `/tag-and-rerun-ci qwen3-tts qwen3-asr`. Bare `/tag-and-rerun-ci` and full GitHub label arguments are not accepted. Existing stage selections stay enabled. Use `/rerun-failed-ci` to retry failed CI; protected workflows restart from preflight to recheck approval.

The rules live in `.github/scripts/resolve_ci_labels.py`, and [docs/developer_reference/ci_labels.md](https://github.com/sgl-project/sglang-omni/blob/main/docs/developer_reference/ci_labels.md) describes what every stage covers.

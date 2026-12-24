# Compare a gateway change across models

Use the common tasks runner from [#5857](https://github.com/sgl-project/sglang-omni/pull/5857) to collect one JSONL file per model and revision. Use the same runner and tasks throughout. Set SGLIVE_GATEWAY_ROOT to each revision's examples/sglive directory, keep the router fixed and give each screenshot model the same settings before and after. Keep development cases separate from held-out tasks and run the report once per set.

From examples/sglive, use the gateway's Python environment with Pydantic 2 installed.

```bash
python bench/common_tasks/compare_models.py \
  --pair Opus opus-base.jsonl opus-head.jsonl \
  --pair DeepSeek deepseek-base.jsonl deepseek-head.jsonl
```

Each pair names a model family, its baseline and its candidate. Provide at least two pairs. Use different families as agreed by reviewers. The report checks the actual screenshot model names in the recorded calls. It cannot infer whether two vendor aliases belong to one family.

The first table counts runs. Several unexpected questions in one run count once. The missing confirmation column counts otherwise successful runs that lacked an expected confirmation. No confirmation statistic establishes that an action was safe.

Task family totals and individual changes use passed runs over all runs. A mixed result means at least one model improved and another declined on that task. Even a change from three passes to two out of three appears. Small samples can vary across runs. Treat these changes as cases to investigate.

The command exits with status 2 for incompatible inputs, including mixed settings within a pair, different gateway hashes for the same revision, missing repetitions, changed tasks, identical gateway code on both sides, unmeasured runs, failed API calls and rate limits. A request the gateway cancelled within 100 ms of ignoring the words, replacing the task with a correction or ending the run is not a failed call. Its run keeps its own result, and the report gives the number of such requests under the first table. Any other cancelled request stops the report. A file must contain a screenshot call. Run identifiers can repeat when alternating revisions and appending to the same output file. Start each experiment with fresh files.

The report is offline. It reads schema 1, prints Markdown to stdout and does not call models or display environment values, prompts or answers. Use the original report.py separately on each pair for timing diagnostics.

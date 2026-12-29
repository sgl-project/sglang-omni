# Memory update

Proposes changes to `scripts/docs_review/memory.md` from what maintainers said about
documentation in recently merged pull requests.
A model proposes, code checks the evidence, and a person merges.

```bash
export LLM_API_KEY=...   # model key
export GH_TOKEN=...      # read access; with --publish, also push and pull request access
python -m scripts.memory_update --model-file /path/model.json --trace-path /path/trace.jsonl
```

This edits `memory.md` in the checkout and nothing else. By default it reads the last 30 days; set
`--since` and `--until` for another period. `--model-file` has the format of the review command.

## Benchmark

```bash
  --benchmark-cases /path/dev30.json --benchmark-repository /path/clone \
  --benchmark-output /path/runs --budget-file /path/budget.json
```

With these arguments, the reviewer runs 3 times with the current memory and 3 times with the proposed
one. The change is dropped when, averaged and under either scoring protocol, more than 1 defect is
lost or more than 2 false positives are added. This blocks a clear loss. It does not show that a rule
helps. Finished runs in `--benchmark-output` are reused while the memory, reviewer, model and cases
stay the same. A run with a failed review stops the update, and the next update repeats that run.

`dev30.json` is a JSON list of labeled development cases. The reviewer gets them without labels. Keep
the file and the runs outside this repository. Their pull requests are never learned from.

## Publish

With `--publish`, which needs the benchmark, it commits the change on a new branch, pushes it to
`--push-remote` (default `origin`) and opens a pull request. The pull request says that the benchmark
passed; the scores stay in the trace. It needs a clean checkout of the current `main`, and stops while
an earlier update is still open. When nothing changes, it opens nothing.

## Schedule

The command keeps no state and can run on any machine. The scheduler decides when. This crontab
entry runs on the 1st and 15th, about every two weeks. The variables must be set in cron's
environment:

```text
0 9 1,15 * * cd /path/sglang-omni && git fetch -q origin main && git checkout -q --detach origin/main && python -m scripts.memory_update --publish --model-file /path/model.json --trace-path /path/trace.jsonl --exclude-file /path/exclude.json --benchmark-cases /path/dev30.json --benchmark-repository /path/clone --benchmark-output /path/runs --budget-file /path/budget.json
```

## What is accepted

Rules are only added or deleted. A changed convention is a deletion plus an addition.

- **Add**: comments from 2 maintainers, or from 1 maintainer on 3 pull requests. At most 3 per run.
- **Delete**: a maintainer's comment says the convention changed, a merged check covers it
  (`--include-pr` adds that pull request's code to the input), or the agent finds the problem without
  it. The last needs an ablation run, whose rule ids are given with `--ablation-file`. At most 3 per
  run, each with its own quote, and never the last rule.

Only merged pull requests that change `docs/` and that a maintainer other than the author approved
are read, and only comments by maintainers other than the author. In a pull request that also changes
code, only comments on documentation lines count. A diff cannot support a rule alone, because its
author may have followed this memory.

Each quote must exist in the pull request it names, in the words of the maintainer it names.
`--exclude-file` leaves out more pull requests, such as those of other benchmark sets.

`--trace-path` receives every proposal, applied or rejected, with its evidence, model and period. It
is for debugging only, nothing reads it, and it must stay outside this repository.

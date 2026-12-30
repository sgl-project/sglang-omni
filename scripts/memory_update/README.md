# Memory update

Proposes changes to `scripts/docs_review/memory.md` from what maintainers said about documentation in recently merged pull requests. A model proposes, code checks the evidence, and a person merges.

```bash
export LLM_API_KEY=...   # model key
export GH_TOKEN=...      # read access; with --publish, also push and pull request access
python -m scripts.memory_update --model-file /path/model.json --trace-path /path/trace.jsonl
```

This edits `memory.md` in the checkout and nothing else. `--model-file` has the format of the review command.

## Periods

```text
40 days ago ------------------------ 10 days ago ------------ today
             learn rules (30 days)                validate (10 days)
```

Rules are never learned from the pull requests that validate them. `--until` moves the end of both periods, and `--since` the start of the first.

## Validation

```bash
  --validation-repository /path/clone --validation-output /path/runs --budget-file /path/budget.json
```

With these arguments, the reviewer reviews the pull requests of the last 10 days 3 times with the current memory and 3 times with the proposed one, each as it was when a maintainer commented.

Most pull requests are approved without a comment. They are reviewed too, in the merged version. They have no comment to find, so they count only for the practice check below and add findings to judge. Each costs 6 more reviews; `--practice-pull-requests` limits how many are used.

- **Blocked automatically**: on average, more than 1 maintainer comment that the current memory finds is lost, or no maintainer commented on documentation in that period. A comment counts as found when a finding covers its lines. Comments on removed lines are left out, because their line numbers belong to the old file.
- **Left to a person**: findings that at least 2 runs with the proposed memory share and no run with the current one has. A maintainer may have missed them, so they are not counted as errors.

- **Dropped automatically**: a new rule that at least 3 of these pull requests still break in their merged version, when no maintainer asked for it there. It is not a shared convention. A model matches the new findings to the rules, code counts, and the remaining rules are validated again.

This is a check of one update. The pull requests change every time, so the numbers of two updates cannot be compared. Use the benchmark in `scripts/docs_review/REPLAY_CASES.md` to measure the reviewer.

The clone's remote (`--validation-remote`, default `origin`) must be the reviewed repository. Finished runs in `--validation-output` are reused while the memory, reviewer, model and cases stay the same. A run with a failed review stops the update, and the next update repeats that run. Keep the runs outside this repository.

## Publish

With `--publish`, which needs the validation, it commits the change on a new branch, pushes it to `--push-remote` (default `origin`) and opens a pull request in `--publish-repository` (default: the reviewed repository). If a step before the push fails, the checkout returns to where it was. The pull request shows the validation and lists the new findings to judge by the added rule they apply, with unrelated ones last. It changes only `memory.md`. It needs a clean checkout of the current `main`, and stops while an earlier update is still open. When nothing changes, it opens nothing.

## Schedule

The command keeps no state and can run on any machine. The scheduler decides when. This crontab entry runs on the 1st and 15th, about every two weeks. The variables must be set in cron's environment:

```text
0 9 1,15 * * cd /path/sglang-omni && git fetch -q origin main && git checkout -q --detach origin/main && python -m scripts.memory_update --publish --model-file /path/model.json --trace-path /path/trace.jsonl --exclude-file /path/exclude.json --validation-repository /path/clone --validation-output /path/runs --budget-file /path/budget.json
```

## What is accepted

Rules are only added or deleted. A changed convention is a deletion plus an addition.

- **Add**: comments from 2 maintainers, or from 1 maintainer on 3 pull requests. At most 3 per run.
- **Delete**: a maintainer's comment says the convention changed, a merged check covers it (`--include-pr` adds that pull request's code to the input), or the agent finds the problem without it. The last needs an ablation run, whose rule ids are given with `--ablation-file`. At most 3 per run, each with its own comment or added line, and never the last rule.

Only merged pull requests that change `docs/` and that a maintainer other than the author approved are read, and only comments by maintainers other than the author. Bots do not count, nor do comments that start with `[review-bot]`, which a bot posts from a maintainer's account. In a pull request that also changes code, only comments on documentation lines count. A diff cannot support a rule alone, because its author may have followed this memory.

Each quote must exist in the pull request it names, in the words of the maintainer it names. `--exclude-file` leaves pull requests out of both periods. List the held-out pull requests of the benchmark there, or its results are no longer independent.

`--trace-path` receives every proposal with its reason, evidence, model and period, whether it was applied, rejected or blocked, also when the validation fails. It is for debugging only, nothing reads it, and it must stay outside this repository.

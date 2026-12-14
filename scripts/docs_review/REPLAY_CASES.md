# Historical replay cases for the documentation reviewer

`replay_cases/` is a labeled benchmark of documentation pull requests from
this repository, one JSON file per pull request. Each case pins the
revision a human reviewed, the materials that existed when the review was
written, and what the review found. `python -m scripts.review_docs replay`
runs the reviewer on every case and reports precision, recall, false
positives per pull request, cost and latency, in total and per split.

## Where the cases come from

`python -m scripts.review_docs mine` reads the review history of merged
pull requests through `gh`:

- A pull request qualifies when someone other than its author left inline
  review comments on a `.md`, `.rst` or `.mdx` file under `docs/`, the
  files the reviewer reads. Bot comments and replies are ignored.
- The commit those comments were attached to is the reviewed revision
  (`head_commit_sha`); its merge base with the base branch is
  `base_commit_sha`. A pull request reviewed on two commits gives two
  cases, `pr<number>-r1` and `pr<number>-r2`.
- The review cutoff is the time of the round's first comment. The pull
  request description is taken as it stood at that time, from its edit
  history, because the merged description usually describes the fixes.
  Issue comments and earlier review rounds written before the cutoff are
  the other materials. The round's own comments are labels, never
  materials.
- Each top-level comment of the round becomes a candidate defect anchored
  to the commented lines, with the comment text as its note and the
  comment URL as its source.

Two cases predate the miner: `pr4286.json` (the Fish Audio S2-Pro
cookbook, labeled from the trial comment that found the missing wheel
configuration) and `pr3920.json` (a clean Qwen3-TTS refactor).

## Adjudication

Every mined comment starts as `unadjudicated` and a person labels it:

| kind | meaning | scoring |
| --- | --- | --- |
| `defect` | the documentation was wrong, unsupported, duplicated or missing a step the recipe needs | a finding on the same file, lines and rule is a true positive; none is a false negative |
| `nit` | wording, style, ordering or formatting; the content was right | a finding there counts neither way |
| `skip` | a question, praise, a process remark or anything else | no label; a finding there is a false positive |

A defect names the `rule_id` a finding should cite, with other acceptable
rules in `accepted_rule_ids`; `null` accepts any rule on those lines. The
replay refuses a case file that still has `unadjudicated` comments.
Re-running `mine` on a pull request keeps the adjudications already made
and only adds comments it had not seen.

Labels are conservative: a comment is a defect only when its own text
asserts that something was wrong. A maintainer can audit any label from
its `source` URL.

## Splits

Pull requests merged before 2026-11-25 are the `calibration` split; those
merged on or after it are `held_out`. Quote the held-out figures. The
calibration split is the one a reviewer's prompt or skill may have been
tuned on, and the date matches the split used in #5254 so figures are
comparable.

## Running

```
python -m scripts.review_docs replay --repository . \
  --cases scripts/docs_review/replay_cases \
  --model-file model.json --budget-file budget.json --ledger replay.sqlite \
  --output-directory replay-out --precision-minimum 0.5 --recall-minimum 0.5
```

The output directory holds `replay.md` (baseline, figures by split, one
row per case with cost, seconds and model requests), `baseline.json`
(model, settings except the API key, prompt and policy versions),
`evaluation.json` (total and per split, with Wilson 95% intervals),
`cases.json` (per-case results), `dataset.json` (the scored samples in
the `evaluate` command's format) and a `report.json` and `report.md`
per case. Revisions missing from the clone are fetched from
`refs/pull/<number>/head` or by sha.

Without `--model-file` every case is incomplete, which checks the cases
and the clone without spending anything.

Several runs, for example two reviewer versions or two models on the same
cases, are set side by side with:

```
python -m scripts.review_docs compare --run replay-out-a --run replay-out-b \
  --output comparison.md
```

## Growing the dataset

```
python -m scripts.review_docs mine --repository . \
  --output scripts/docs_review/replay_cases --discover 600
```

scans the newest merged pull requests and adds every qualifying one;
`--pull-request <number>` adds a specific one. Then label the new
comments and run the unit tests, which check that every checked-in case
is pinned, adjudicated and split.

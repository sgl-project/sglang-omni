# Historical replay cases for the documentation reviewer

`replay_cases/` is a labeled benchmark of documentation pull requests from
this repository, one JSON file per pull request. Each case pins the
revision a human reviewed, the materials that existed when the review was
written, and what the review found. `python -m scripts.review_docs replay`
runs the reviewer on every case and reports precision, recall, false
positives per pull request, cost and latency, in total and per split.

The case files, their manifest and the baseline records are not in this
repository, because they hold the benchmark's answers. To run the
benchmark, put `replay_cases/` and `replay_cases.manifest.json` next to
this file. The tests that read the cases are skipped without them. Do not
commit these files here.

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

## Labeling criteria

Every mined comment starts as `unadjudicated` and a person labels it:

| kind | meaning | scoring |
| --- | --- | --- |
| `defect` | the documentation was wrong, unsupported, duplicated, missing a step the recipe needs, or broke a convention the project enforces | a finding on the same file, lines and rule is a true positive; none is a false negative |
| `nit` | wording, style, ordering or formatting; the content was right and no convention was broken | a finding there counts neither way |
| `skip` | a question, praise, a process remark, a duplicate of another comment, or anything else | no label; a finding there is a false positive |

A comment is a defect when its own text asserts one of these:

1. **Mismatch with the repository.** A name, flag, default, path, version,
   model id, command or behavior differs from the code or config at the
   reviewed commit (`DOCS_MATCH_CODE`, `API_CONTRACT`,
   `ARCHITECTURE_CONSISTENCY`).
2. **Unsupported claim.** A hardware, performance or operational claim
   with no evidence or link (`CLAIMS_HAVE_EVIDENCE`, `PERFORMANCE_EVIDENCE`).
3. **Recipe that does not work as written.** A missing step, file or
   configuration, a placeholder or author-local path a reader cannot
   copy, an example that silently mishandles an error the server sends
   (`COOKBOOK_RECIPE`, `OTHER`).
4. **Duplicated shared content.** Material that another page owns
   (installation steps, version matrices, checked-in configs) repeated
   instead of linked (`NO_DUPLICATED_SHARED_CONTENT`).
5. **Broken convention.** A rule the project enforces even though no page
   states it, shown by most recent merged pull requests of the same kind
   following it and reviewers asking for it: Hugging Face repo ids instead
   of local paths in launch commands; the installation guide holds only
   models that need extra dependencies while per-platform launch steps
   live in the model's cookbook; a cookbook references the checked-in
   config under `examples/configs/` instead of embedding YAML; a page's
   support list names every model the page documents; links resolve after
   the merge; a platform section keeps the layout of its siblings. Treat
   the violation as a defect under the rule it breaks; the convention is
   what the reviewer's skill or memory has to learn. A support list that
   says which models serve end to end does not have to name a model that
   was validated only as a stage or offline. A new page missing from every
   toctree is a nit, because the build only warns.

Everything else the reviewer asked for, such as extra rationale, another
measurement or a wording preference, is a nit or a skip. When unsure
between defect and nit, choose nit, and write the reason in `note`.

A defect names the `rule_id` a finding should cite, with other acceptable
rules in `accepted_rule_ids`; `null` accepts any rule on those lines. The
replay refuses a case file that still has `unadjudicated` comments.
Re-running `mine` on a pull request keeps the adjudications already made
and only adds comments it had not seen. A maintainer can audit any label
from its `source` URL.

Criterion 5 came out of reconciling two independent labelings of the same
comments (this dataset's and the 59-sample set built for #5254): of 31
comments both had labeled, 18 agreed and 13 differed, and 10 of the 13
were conventions that one labeling had counted as nits. Those 13 now
carry the convention-based label and both reasons in `note`.

## Clean cases

A merged pull request that changed `docs/` and drew no documentation
review comment is a `pr<number>-clean` case: its final head at the merge
time, the description and comments as of then, and no labeled defect.
Every finding on it is a false positive, so these cases measure the false
positive rate on ordinary pull requests. `mine --clean --pull-request N`
adds one; the first 24 are the clean pull requests of the #5254 set.

## AI-assisted labeling

New comments do not need to be labeled from scratch:

```
python -m scripts.review_docs draft-labels --cases scripts/docs_review/replay_cases \
  --repository . --model-file model.json --output labels.json
```

writes one row per `unadjudicated` comment with the evidence a labeler
needs: the comment, the documentation lines it anchors to at the reviewed
commit, the diff the reviewer saw, and the change the author made to that
file afterwards, which usually shows what the comment was about. With a
model file, each row also carries a proposed `kind`, `rule_id` and `note`
under the criteria above. A person sets `decision` on each row to
`accept` (take the proposal), or to `defect`, `nit` or `skip` with their
own `rule_id` and `note`, and then

```
python -m scripts.review_docs apply-labels --cases scripts/docs_review/replay_cases \
  --worksheet labels.json
```

writes the decisions into the case files. Rows left blank stay
unadjudicated. Without a model file the rows carry the evidence only.

## Unmatched findings

A finding that matches no label is a false positive by default, but a
reviewer can be right where no human commented. After a run,

```
python -m scripts.review_docs findings --cases scripts/docs_review/replay_cases \
  --run replay-out --output findings.json
```

writes every finding that no label covers, with its quote, claim and
evidence, and the judge's verdict when the run had one. A person sets
`decision` to `defect` (a real defect: it joins the case as a labeled
defect and counts as caught from then on), `nit` (counts neither way) or
`reject` (recorded as a `skip`, so the same finding is a known false
positive and is not asked again) or `duplicate` with `duplicate_of` set to
a defect of the same case (its lines become another anchor of that label),
and then

```
python -m scripts.review_docs apply-findings --cases scripts/docs_review/replay_cases \
  --worksheet findings.json --source <run link or replay.md path>
```

adds the labels and reports how often the judge agreed with the person.
Findings added this way have ids starting with `f`; mined comments start
with `c`.

## Judge

`replay --judge-model-file judge.json` asks a judge model about every
unmatched finding: is it the same defect as a labeled one (it then
counts as caught, which handles a finding on other lines or under another
rule), a real defect nobody labeled (it is held for human review and
counts neither way), or not a defect (it stays a false positive)?
`replay.md` and `evaluation.json` then carry judged figures next to the
strict ones. The strict figures stay the reference: the judge only moves
findings that the deterministic file, line and rule match could not
place, and its verdicts go to the `findings` worksheet for a person to
confirm. Calibrate a judge on 15 to 20 human decisions before relying on
its figures; `apply-findings` prints the agreement after every review.

## Splits

Pull requests merged before 2026-11-25 are the `calibration` split; those
merged on or after it are `held_out`. Quote the held-out figures. The
calibration split is the one a reviewer's prompt or skill may have been
tuned on, and the date matches the split used in #5254 so figures are
comparable. Both splits hold reviewed and clean cases.

A pull request that was used to debug or tune a reviewer is pinned to
`calibration` whatever its merge date, so the held-out figures stay
clean: #4381, #4938 and #5081 were used while developing the tool-loop
reviewer and are calibration cases. `mine` keeps the split a case already
has, so the pin survives re-mining. Move a pull request before debugging
on it:

```
python -m scripts.review_docs split --cases scripts/docs_review/replay_cases \
  --calibration 4381 4938 5081
```

The calibration split is the **dev set** for regression runs and tuning;
`held_out` is the **holdout**. Isolation is per pull request: every
revision of a pull request used in an experiment is dev, so the holdout
never saw one.

The 30 pull requests fengxiaohu ran on #5331 (commit c065619ca) are dev
and tagged `dev30`, with `dev30:<group>` for the problem each probes and
`dev30-original:dev|holdout` for the grouping of that run. Each is pinned
to the exact base and head of that run: six match an existing case, and
24 are `pr<number>-dev30` cases at that revision. A test fails if any
revision of these pull requests, or of #4381, #4938 and #5081, is in the
holdout.

## Where labels come from

The id of a label says who found it, so a figure can be traced back:

| id | source |
| --- | --- |
| `c<comment id>` | an inline review comment on the pull request, adjudicated under the criteria above; `origin` says whether a person, an automated reviewer or a reply raised it |
| `f<finding id>` | a reviewer finding no human had commented on, confirmed by a person through `apply-findings`; 12 of the 15 findings adjudicated by estellaliu233 for #5254 are defects, one a nit and two rejected |
| `p<number>` | a regression probe recorded before the #5331 run: the problem a person expected the reviewer to find, read from the code at the pinned revision |
| `k<number>` | from v1.2: a problem found while checking a candidate control case against the code |
| `g<name>` | from v1.2: a gap found by the ground-truth integrity review, such as the same defect in a row no one commented on |
| `wheel-lacks-launch-yaml` | the original trial finding on #4286 |

The `f`, `k` and `g` labels added after v1 were decided by a person after
an AI-assisted check of the code at the pinned revision. They are not
independent blind reviews. Comments by automated reviewers were held to
the same standard as human ones.

A label on another revision of the same pull request is carried to a
`-dev30` case when its lines appear there unchanged and exactly once; the
note says where it came from. Where a probe and a human comment describe
the same defect, they are one label backed by the comment, which keeps a
single finding from counting twice. Probes on #3031, #3092, #3658, #4286
and #4938 each match a human review comment on the same lines.

## Evaluation protocol

A run is reproducible from what it records:

- **Revisions.** Every case pins `base_commit_sha` and `head_commit_sha`;
  the reviewer reads the repository at the head through `git` only.
- **Inputs.** The reviewer sees the pull request title and the
  description as it stood at `review_cutoff_time`, plus comments written
  before it; a case's own labels are never inputs.
- **Model and prompt.** `baseline.json` records the model name, endpoint,
  output token limit, reasoning effort, tool rounds and every other
  setting except the API key, and the prompt and policy versions of the
  reviewer that ran.
- **Matching.** A finding catches a labeled defect when it is on the same
  file and overlapping lines. The rule it cites is not required, because
  labelers disagree on rules more often than reviewers miss defects; the
  share of caught defects reported under the labeled rule is printed as
  rule agreement, and `--require-rule` restores the strict match. One
  finding catches at most one defect, and a second finding on a caught
  defect is not counted again. A finding on a nit counts neither way;
  every other finding is a false positive until a person reviews it.
- **Duplicates.** A defect that shows in several places is one label with
  `additional_anchors`. A finding on any of them catches the defect, and
  the defect counts once. Anchors belong to one case: the same defect at
  another revision needs its own label there. A model missing from the
  supported-model lists is one defect with up to three places: the recipe
  the pull request adds, the Support status note and the README row.
- **Tolerance.** Lines must overlap; the tolerance is 0. Figures at plus or
  minus 5 lines may be reported as an aid and are never the official ones.
- **Scope (from v1.2).** What counts is whether the pull
  request caused the problem, not whether the lines are in its diff.
  Documentation that its code or configuration change made outdated is a
  defect, also in a file it did not change. A problem that was already
  there at base and whose cause the pull request did not touch is a `nit`
  whose note says it predates the pull request, also when the text was
  moved or reformatted; it counts neither way. When base and head do not
  show which of the two it is, the label is a `nit` whose note says
  pending verification. This rule was adopted for v1.2 by the benchmark
  owner; the team has not confirmed it yet. The v1 labels in this
  repository were decided before it.
- **Failures.** A case whose review failed is incomplete, is left out of
  the figures and is listed with its cause. Report how many cases
  completed next to every figure.
- **Figures.** Precision, recall and false positives per pull request
  with Wilson 95% intervals, per split and in total; cost in model
  requests, wall time and request counts per case. Quote the holdout.
- **Judge.** Judged figures, when a judge ran, are reported next to the
  strict ones and never replace them.
- **Eval gate.** Compare a change with the baseline on the same case
  files and model settings (`compare`); a change that lowers holdout
  recall or raises holdout false positives per pull request beyond the
  intervals is a regression.

## Running

```
python -m scripts.review_docs replay --repository . \
  --cases scripts/docs_review/replay_cases \
  --model-file model.json --budget-file budget.json --ledger replay-ledgers \
  --workers 6 --output-directory replay-out --precision-minimum 0.5 --recall-minimum 0.5
```

`--ledger` is a directory with one ledger per case, so every review
round of a pull request runs and unchanged reviews are served from cache
when the directory is reused. `--workers` reviews that many cases in
parallel.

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

## Versions

A version is a frozen set of cases. `replay_cases.manifest.json` records
its name, a fingerprint of the cases' content and the case ids per
split; every run records the version it scored, and a test fails if the
cases no longer match the manifest. A frozen version is never
edited in place: corrections and new cases go into the next version,
frozen with

```
python -m scripts.review_docs freeze --cases scripts/docs_review/replay_cases --version v1.2 \
  --annotation-protocol <name> --scoring-protocol <name> --previous-revision <git revision>
```

The manifest also names the annotation and scoring protocol the version
follows, and the version it replaced with the git revision that still
holds it. Only one version is active: `replay_cases/`.

**v1.2, active, frozen 2026-12-20.** 243 cases from 207 pull requests:
dev 162 cases, holdout 81 cases, 209 defects. Fingerprint
`47e635bd0f95`. It corrects v1 and takes in the candidates that were
planned as a separate v2.

**v1, archived, frozen 2026-12-19.** 193 cases from 162 pull requests:
dev 124 cases, holdout 69 cases from 63 pull requests. Fingerprint
`46debc065142`.

## Baselines

`baselines/<date>-<reviewer>-<config>/`, stored with the case files, keeps
the summary of a reference run: `baseline.json` (model, settings, prompt and policy versions,
matching, spend), `evaluation.json`, `cases.json` and `replay.md`. The
endpoint URL is redacted and no API key is ever recorded. A new run is
gated against it with

```
python -m scripts.review_docs compare --run scripts/docs_review/baselines/2026-12-19-main-20-rounds \
  --run replay-out --output comparison.md
```

**2026-12-19, main reviewer (#5254), 20 rounds, on v1.** Model
`deepseek-v4-1-flash-1017-new-eiqjko`, reasoning effort `low`, 8192
output tokens, prompt `5e5a37e5`, policy `2026-12-14.1`, matching by
file and lines. 192 of 193 cases completed; #4102 cannot be collected on
Windows (its 2159 changed paths exceed the command-line limit) and was
left out.

| split | cases | defects | precision (95% interval) | recall (95% interval) | false positives per PR |
| --- | --- | --- | --- | --- | --- |
| holdout | 69 | 39 | 0.17 (0.10 to 0.28) | 0.28 (0.17 to 0.44) | 0.78 |
| dev | 123 | 65 | 0.24 (0.16 to 0.33) | 0.35 (0.25 to 0.48) | 0.60 |

3,711 model requests; median 81 s and p90 122 s per case; 149 of 192
cases used all 20 rounds. 22 of the 34 caught defects were reported under
the labeled rule, which is why matching does not require it. The judge,
the same model as the reviewer, called 74 of the 126 unmatched findings
real unlabeled defects; its figures are not quoted until people have
reviewed those findings.

To score the same run after labels change, without calling the model:

```
python -m scripts.review_docs rescore --cases scripts/docs_review/replay_cases \
  --run replay-out --output-directory replay-rescored
```

`--latency-from` keeps the latencies of an earlier run for cases a rerun
served from the ledger cache. `coverage.json` lists the cases the run has
no output for, which a rescore cannot score.

Two more commands read results without calling a model. `export-xlsx`
writes the frozen dataset as a workbook (it needs `openpyxl`), and
`judge-agreement` compares the judge with a person's decisions, keeping
the decisions made without seeing a draft apart from the others.

## Growing the dataset

```
python -m scripts.review_docs mine --repository . \
  --output scripts/docs_review/replay_cases --discover-merged-since 2026-10-01
```

adds every qualifying pull request merged since the date, by merge date
so a pull request opened long before it merged is found too;
`--pull-request <number>` adds a specific one and `--clean` makes a clean
case of one without documentation review comments. Then label the new
comments and run the unit tests, which check that every case is
pinned, adjudicated and split.

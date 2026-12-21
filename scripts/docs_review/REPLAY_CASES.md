# Historical replay cases for the documentation reviewer

`replay_cases/` is a labeled benchmark of documentation pull requests from
this repository, one JSON file per pull request. Each case pins the
revision a human reviewed, the materials that existed when the review was
written, and what the review found. `python -m scripts.review_docs replay`
runs the reviewer on every case and reports precision, recall, false
positives per case, cost and latency, in total and per split.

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
- The title, the description and every comment are taken as they stood at
  the cutoff, from GitHub's edit history. A text that was edited later and
  whose earlier version is no longer available is left out, reported, and
  the case is tagged `omitted-edited-text`. Without this, an answer edited
  into an old comment would reach the reviewer.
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
| `defect` | the documentation was wrong, unsupported, duplicated, missing a step the recipe needs, or broke a convention the project enforces | a finding that reports this problem is a true positive; none is a false negative |
| `nit` | wording, style, ordering or formatting; the content was right and no convention was broken | a finding there counts neither way |
| `skip` | a question, praise, a process remark, a duplicate of another comment, or anything else | not a defect; a finding that raises it is a false positive |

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
counts neither way), or not a defect (it stays a false positive)? When
the request fails, or the answer has no verdict or names a label the case
does not have, the finding is `unjudged`: it keeps its strict status,
is counted separately and is left out of every agreement figure. Run the
same command again with the same `--ledger` to ask the judge again
without paying for the reviews.

The judge must be another model than the reviewer; `replay` stops when
both files name the same one. `--allow-same-judge-model` overrides this,
and `replay.md` then says that the verdicts are not independent.
`replay.md` lists every unjudged finding with its reason and says how many
of the unmatched findings the judge reached a verdict on, and
`judge-agreement` reports the same coverage. No judge has been calibrated
against independent human decisions yet.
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
reviewer and are calibration cases. `mine` keeps the split and the tags a
case already has, and a new revision takes the split of its pull request,
so a pin survives re-mining. A pull request with revisions in both splits
is an error when cases are replayed, rescored or frozen; nothing moves it
silently. Move a pull request before debugging on it:

```
python -m scripts.review_docs split --cases scripts/docs_review/replay_cases \
  --calibration 4381 4938 5081
```

The calibration split is the **dev set** for regression runs and tuning;
`held_out` is the **holdout**. Isolation is per pull request: no pull
request has revisions in both. The holdout is a fixed regression suite,
not unseen data: reviewers have been evaluated on it, and some of its
labels started as their findings. A claim about new pull requests needs
new pull requests.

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
- **Matching (`evidence-v2`).** A finding can report a label when it is on
  the same file and overlapping lines, at the label's primary location or
  any of its `additional_anchors`, and its claim shares enough wording with
  the label's note to be about the same problem. Those pairs go through a
  maximum one-to-one matching, so each defect and each finding count once
  and the order of labels or findings cannot change the result. The rule a
  finding cites is not part of the match, because labelers disagree on
  rules more often than reviewers miss defects; the share of caught defects
  reported under the labeled rule is printed as rule agreement.
- **Undecided findings.** Sharing lines is only a candidate. A finding is
  undecided when it fits several different defects, is on a label's lines but
  describes something else, or describes a missed defect on other lines. It earns no credit and counts as a
  false positive until a person decides, and `replay.md` also says what the
  figures would be if every undecided finding went the reviewer's way. See
  "Undecided matches" below.
- **Duplicates.** One underlying defect counts once per reviewed revision.
  It is one label with a primary location and `additional_anchors`; a hit
  at any of them is one true positive, and further reports of the same
  defect add neither true nor false positives. Defects that can be fixed
  independently stay separate labels even when their lines overlap. Anchors
  belong to one case: the same defect at another revision needs its own
  label there. A model missing from the supported-model lists is one defect
  with up to three places: the recipe the pull request adds, the Support
  status note and the README row.
- **Tolerance.** Lines must overlap; the tolerance is 0. Figures at plus or
  minus 5 lines may be reported as an aid and are never the official ones.
- **Scope (from v1.2).** Stale documentation counts in any file, also one
  the pull request did not touch, when the pull request made the statement
  wrong. The label sits on the stale text and its note cites the change that
  caused it. An unrelated problem that was already there at base is a `nit`
  whose note says it predates the pull request, also when the text was
  moved or reformatted; it counts neither way. When base and head do not
  show which of the two it is, the label is a `nit` whose note says
  pending verification. The maintainers confirmed this rule and the
  duplicates rule in the review of #5229.
- **Visible evidence.** The reviewer reads the repository at the pinned
  head and nothing else, so a label must be decidable there. A link that
  only breaks, or only works, because of what the target branch holds is a
  `nit` whose note says so. `check-visibility` lists the labels to look at.
- **Failures.** A case whose review failed is incomplete, is left out of
  the figures and is listed with its cause. Report how many cases
  completed next to every figure.
- **Figures.** Precision and recall with Wilson 95% intervals and false
  positives per case, per split and in total; cost in budget units, which
  are answered model requests when `call_cost_cents` is 1, and wall time.
  Quote the holdout, with the scoring protocol and the number of undecided
  findings. Figures of different protocols are not comparable.
- **Judge.** Judged figures, when a judge ran, are reported next to the
  strict ones and never replace them.
- **Comparing versions.** `gate` is experimental and decides nothing yet. It waits
  for an independently calibrated judge, an A/A estimate of run-to-run
  noise, and paired runs on the same holdout cases.

## Undecided matches

Every run writes `matches.json`, which says what became of each finding,
why, and which labels were candidates, and `undecided.json`, the questions
left for a person, each with its `ambiguity`: `several_labels`,
`lines_only`, `wording_only` or `stale_decision` (an earlier decision names
a label the case no longer scores; `stale_decision` and `stale_reason` say
which and why). Most findings are placed automatically; only these need
anyone. For each, set `decision` to the id of the label the finding
reports, or to `none`, and `decided_by` to your name, then

```
python -m scripts.review_docs rescore --cases scripts/docs_review/replay_cases \
  --run replay-out --match-decisions undecided.json --output-directory replay-decided
```

Two findings describe the same problem when fixing one fixes the other.
Decisions belong to one finding at one head commit, so a file can be kept
and passed again; rows left blank stay undecided. The file quotes the
labels, so treat it like the case files. A finding decided as `none`
then goes through the `findings` worksheet like any other unmatched one.

The wording threshold was set on the dev split only. Do not tune it on the
holdout. A label note that names the problem in concrete terms (the flag,
the value, the file) matches by itself; a vague one always needs a person.

## Eval gate (experimental)

Do not use the gate for a formal evaluation yet. It needs an A/A test on the
frozen dataset, an independently calibrated judge, and thresholds the team
has confirmed. Two of those are open: a fixed limit on the rise in false
positives, and a guard against falling precision. "Within the noise" alone
lets a real rise through too often.

The 95% intervals say how well a few dozen defects estimate a rate. They
are too wide to compare two versions, and they ignore that both versions
ran on the same cases. The gate measures the noise instead:

```
python -m scripts.review_docs gate --baseline-run a1 --baseline-run a2 \
  --candidate-run b1 --output-directory gate-out
```

- **A/A test.** The baseline runs are at least two independent runs of the
  current version, each with its own empty `--ledger`. How each pull
  request's counts move between them gives the noise. Every paired case
  contributes, so two runs already give a usable estimate, and revisions
  of one pull request are grouped because they tend to move together.
- **Paired comparison.** Only cases that every run completed are counted,
  for both versions.
- **Pass.** The mean number of caught defects rises by more than the
  noise, and the mean number of false positives does not. The noise is
  1.645 standard deviations of the difference between the means, and never
  less than one finding. A pass also needs a frozen dataset version and a
  candidate that completed every case the current version completes.
- **Needs a person.** Anything else, with each reason listed.
- **Incomplete.** Fewer cases than the configuration's
  `minimum_paired_coverage` were completed by every run. Never a pass.

`--config` takes an `eval-gate-config/1` file. Its default, and the mode
without a file, is `dry_run`: the verdict is advisory and the command exits
with 0 unless there is an error (1). `enforce` exits with 3 for anything but
a pass, and is refused until `thresholds_confirmed_by` and
`thresholds_confirmed_on` name who confirmed the thresholds, which waits for
an independently calibrated judge, an A/A test on the frozen dataset and the
team. Every fixed threshold is unset by default: `minimum_recall_gain` (recall
points), `maximum_false_positive_rise_per_case`, `minimum_paired_coverage`.
`required_scoring_protocol`, `required_dataset_version` and
`required_cases_sha256` refuse runs scored otherwise, and runs scored with
different protocols are always refused. The gate reads each run's
`cases.json`, the `legacy` view; a configuration that requires another view
is refused until the gate reads `views.json`. `gate.json` records the mode,
whether the verdict was binding, the configuration and the coverage.

The gate refuses runs scored on other labels, commits or matching rules,
repeats with other settings, and runs that are copies of each other: a
second run served from the first one's ledger would make the noise look
like zero, and then any change would pass.

`gate.md` also shows how large a gain has to be with one, two, three or
five runs of each version, which says whether repeating is worth its
cost. `--split calibration` runs the same check on dev; use it while
developing and keep the holdout for the decision.

The gate works on the strict figures, where an undecided match earns no
credit. When a pass would not hold with every undecided match credited, it
goes to a person, who decides the matches first. A change that finds real defects
nobody labeled therefore shows more false positives and goes to a person.
It says whether a change is larger than the model's randomness on these
cases, not how the reviewer does on other pull requests.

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

The limits of the budget file apply to each case by itself, because each
case has its own ledger. Size them for one case, and multiply by the number
of cases for a whole run.

The output directory holds `replay.md` (baseline, figures by split, one
row per case with cost, seconds and model requests), `baseline.json`
(model, settings except the API key, prompt and policy versions),
`evaluation.json` (total and per split, with Wilson 95% intervals),
`cases.json` (per-case results), `matches.json` and `undecided.json` (see
above), `dataset.json` (the scored samples in the `evaluate` command's
format) and a `report.json` and `report.md` per case. Revisions missing from the clone are fetched from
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

A version name cannot be frozen again with other cases.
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
set beside it with

```
python -m scripts.review_docs compare --run scripts/docs_review/baselines/2026-12-19-main-20-rounds \
  --run replay-out --output comparison.md
```

**2026-12-19, main reviewer (#5254), 20 rounds, on v1.** Model
`deepseek-v4-1-flash-1017-new-eiqjko`, reasoning effort `low`, 8192
output tokens, prompt `5e5a37e5`, policy `2026-12-14.1`, scored with
`lines-v1`. 192 of 193 cases completed; #4102 cannot be collected on
Windows (its 2159 changed paths exceed the command-line limit) and was
left out.

| split | cases | defects | precision (95% interval) | recall (95% interval) | false positives per case |
| --- | --- | --- | --- | --- | --- |
| holdout | 69 | 39 | 0.17 (0.10 to 0.28) | 0.28 (0.17 to 0.44) | 0.78 |
| dev | 123 | 65 | 0.24 (0.16 to 0.33) | 0.35 (0.25 to 0.48) | 0.60 |

3,711 answered model requests; median 81 s and p90 122 s per case; 149 of
192 cases had 20 or more. 22 of the 34 caught defects were reported under
the labeled rule, which is why matching does not require it. The judge,
the same model as the reviewer, called 74 of the 126 unmatched findings
real unlabeled defects; its figures are not quoted until people have
reviewed those findings.

**What these figures count.** A report lists the findings of the
deterministic pull request audit (`audit.py`) before the model's, with no
field that tells them apart, and the figures above score every finding in
it except `CONTRIBUTOR_CHECKLIST`, which `ignored_rule_ids` leaves out
because the labels cover documentation defects, not pull request process.
The audit's `PERFORMANCE_EVIDENCE` findings are therefore scored as the
reviewer's. An offline rescore of the same run, on the same dataset (v1,
`46debc065142`) and protocol (`lines-v1`), that counts only the model's
findings gives holdout precision 0.25 (11 of 44, 0.15 to 0.39) with 0.48
false positives per case, and dev precision 0.25 with 0.57; recall does not
change. The 21 holdout findings it leaves out are all audit
`PERFORMANCE_EVIDENCE` findings. The change comes from what is scored, not
from a better reviewer, and the published figures stay as they are. The
source of each finding was recovered from the saved reports: the audit's
findings come first and are marked `introduced`, the model's
`undetermined`. Re-running `audit.py` offline on each case's input
reproduced those leading findings, field by field, in all 192 complete
cases, so no finding was left with an unknown source. A follow-up change
scores the two sources apart.

### Scoring a saved run again

To score the same run after labels change, without calling the model:

```
python -m scripts.review_docs rescore --cases scripts/docs_review/replay_cases \
  --run replay-out --output-directory replay-rescored
```

A saved report is scored only against the input it reviewed. Every run
records a hash of what each case gives the reviewer: the commits, the
title, the text visible at the cutoff and the paths, but no label, tag or
scoring setting. `coverage.json` lists

- `fresh_replay_required`: the commits or the visible text changed, so the
  case is left out until the reviewer runs on it again;
- `unverified_inputs`: the run is from before this hash existed. Its
  commits match, but the text cannot be checked. These cases are left out
  unless `--allow-unverified-inputs` is given, and stay listed;
- `without_output`: cases the run has no report for;
- `stale_judgements`: saved judge verdicts that name a label the case no
  longer counts as a defect, because it was deleted or is now a nit or skip.
  The finding stays a false positive in the judged figures, the verdict is
  kept in `cases.json`, and the entry says what became of the label;
- `stale_match_decisions`: a person's match decisions that name a label the
  case no longer scores (deleted, or now skip). The finding is undecided
  again and is asked in `undecided.json` with the old decision; it is never
  matched to another label in its place.

The new `baseline.json` keeps the run id, the reviewer commit, the model and
the prompt of the run that called the model, and names the scorer apart, in
`scoring_protocol`, `scoring_commit_sha` and `scoring_code_sha256`.
`--latency-from` keeps the latencies of an earlier run for cases a rerun
served from the ledger cache.

`--scoring lines-v1` gives the matching used before `evidence-v2`: a finding
catches the first defect label it shares a line with. It depends on the
order of the labels and credits unrelated findings on the same lines, and
is kept, unchanged, only to reproduce the figures published with it.
`--require-rule` on `replay` belongs to it.

Two more commands read results without calling a model. `export-xlsx`
writes the frozen dataset as a workbook (it needs `openpyxl`), and
`judge-agreement` compares the judge with a person's decisions, keeping
the decisions made without seeing a draft apart from the others.

## Finding sources and evaluation views

A report lists the findings of the deterministic pull request audit
(`audit.py`) before the model's and does not say which is which. Three
kinds of source are kept apart:

- **Finding source**: who reported the finding: `model_reviewer`,
  `deterministic_audit` or `unknown`.
- **Evidence source**: what the finding rests on, such as a repository file,
  a CI run, a package manifest or the audit's output. A model finding whose
  evidence came from the audit is still the model's. Saved reports do not
  record it, and it is never filled in afterwards.
- **Label source**: where a label comes from (`origin` on the label).

```
python -m scripts.review_docs sources --cases scripts/docs_review/replay_cases \
  --run replay-out --output finding_sources.json \
  [--verify-audit --repository . [--model-file model.json]]
```

writes the source of every finding to `finding_sources.json` next to the
run; `report.json` is never rewritten, and each entry carries the hash of
the report it was made from. A finding field `finding_source` (or
`source`) is used when a report has one. Otherwise the audit's findings
are the leading findings marked `introduced` under `CONTRIBUTOR_CHECKLIST`
or `PERFORMANCE_EVIDENCE`, and the model's are marked `undetermined`;
anything else is `unknown` and is never folded into either source.
`--verify-audit` runs this checkout's `audit.py` again, offline, when its
policy version is the report's: `matched` means the audit findings and the
review input hash were reproduced, `prefix_matched` that the findings were
but the hash could not be checked, `differs` turns every finding of the case
to `unknown`.

```
python -m scripts.review_docs views --cases scripts/docs_review/replay_cases \
  --run replay-out --output-directory replay-views \
  [--sources finding_sources.json] [--duplicates groups.json] [--match-decisions undecided.json]
```

scores the run four ways on the same cases and writes `views.json` and
`views.md`:

| view | findings scored | labels |
| --- | --- | --- |
| `legacy` | every finding, as the published figures counted them; equals `rescore` | technical |
| `model_only` | the model's | technical |
| `audit_only` | the audit's | audit labels; without them, counts only |
| `e2e_technical` | the model's and those of unknown source, with a warning | technical |

The audit's findings are pull request process checks and are out of scope
in the technical views. The model's `CONTRIBUTOR_CHECKLIST` findings are
listed as pending scope and count neither way, as `ignored_rule_ids` already
treats them, until a person says whether any describes a documentation
defect. `e2e_technical` is not the whole reviewer: process compliance has
no labels yet. A metric without a denominator, and every `audit_only`
metric until audit labels exist, is `not_computable` with the reason;
false positives per case divide by the complete cases of the split, which
are the same in every view.

Duplicate groups name findings of one case that report one underlying
issue. Only a group with `status` `confirmed` and a `decided_by` merges
findings, and never in `legacy`: a credited member stands for the group,
otherwise the first one, and the others are dropped. `views.json` lists
findings of different sources on overlapping lines as
`duplicate_candidates` for a person; they merge nothing.

### Audit labels

`audit_only` needs labels of the audit's own rules, kept apart from the
technical labels in `audit_labels.json` (schema `audit-labels/1`): the
declared sample, how it was drawn, and for each sampled case and rule
(`CONTRIBUTOR_CHECKLIST`, `PERFORMANCE_EVIDENCE`) whether the rule should
fire, should not, did not apply, or is pending, under which rule version,
decided by whom. A case scores per rule: the audit fired on it or did not.
A rule that did not apply is left out of the denominators and listed when
the audit fired anyway. Until every sampled case and rule has a final label
that names who decided it, every `audit_only` metric is `not_computable`;
`--allow-partial-audit` computes the final ones and marks the result
partial. A sample drawn to cover edge cases is not the audit's overall
rate, and the output repeats how it was drawn.

Whether a rule version applies to a case follows the revision, not the
date the pull request was opened: it applies when the commit that
introduced it is in the merge base, does not apply when it is in neither
the merge base nor the head and the review cutoff precedes it, and is
transitional otherwise.

### Evidence and label sources

`provenance.py` records both. An evidence reference names its kind, what
it points at, and the commit or the time it was read; a reference read
after the case's cutoff, or pinned to a commit other than the case's base,
head or merge base, is reported as unavailable to a historical review. A
report finding may carry `evidence_refs`; a finding without them is
`not_recorded`. A label may list several sources (a review comment, a
person's adjudication, a reviewer run), and the private benchmark's
`human:`, `comment:` and `reviewer:<version>/<run id>` notation converts
both ways. A label whose only source is the evaluated run itself is named,
so that it can be kept out of that run's held-out score.

## Ablation runs

An ablation compares reviewer variants (a new tool, a memory update, all
changes together) on the same frozen cases. Each arm is a replay run plus a
manifest:

```
python -m scripts.review_docs experiment-manifest --cases scripts/docs_review/replay_cases \
  --run arm-run --experiment-id tools-2027-01 --arm inspect_ci_runs \
  --repository . --declared-change enabled_tools --output inspect_ci_runs.json
python -m scripts.review_docs ablation --cases scripts/docs_review/replay_cases \
  --baseline-run base-run --baseline-manifest base.json \
  --candidate-run arm-run --candidate-manifest inspect_ci_runs.json \
  --split held_out --output-directory ablation-out
```

The manifest records the dataset and label fingerprints, protocol, view,
reviewer commit, model settings without endpoint or key, and the skill,
memory and tool definitions hashed apart, because the prompt version hashes
them together. The arm's owner adds the memory version, the pull requests
the memory was built from and a seed when the model supports one. Arms on
different labels, protocol, view or cases are refused; any other
difference the candidate did not declare is listed as a confound, so an
arm that also changed the base prompt is not presented as a
single-variable change.

The comparison pairs the cases both arms completed and reports, per arm,
precision, recall, F1, false positives per case, completion and failure
reasons over every case of the split, latency, requests, tool calls,
tokens and cost when the run recorded them (`not_recorded` otherwise),
and the cases that gained or lost a caught defect or false positives. It
claims no significance: repeat each arm to estimate run-to-run noise. It
also reports memory built from held-out pull requests and tool evidence
read after a case's cutoff or from another revision.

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

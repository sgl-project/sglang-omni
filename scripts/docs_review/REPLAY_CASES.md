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

`replay --judge-model-file judge.json` asks a judge model about every unmatched finding: is it the same defect as a labeled one (it then counts as caught, which handles a finding on other lines or under another rule), a real defect nobody labeled (it is held for human review and counts neither way), or not a defect (it stays a false positive)? The judge is shown only the labels that are defects. When the request fails, or the answer has no verdict or names no defect of the case (a nit included), the finding is `unjudged`: it keeps its strict status, is counted separately and is left out of every agreement figure. Run the same command again with the same `--ledger` to ask the judge again without paying for the reviews.

The judge must be another model than the reviewer; `replay` stops when both files name the same one. `--allow-same-judge-model` overrides this, and `replay.md` then says that the verdicts are not independent. `replay.md` lists every unjudged finding with its reason and says how many of the unmatched findings the judge reached a verdict on, and `judge-agreement` reports the same coverage. No judge has been calibrated against independent human decisions yet. `replay.md` and `evaluation.json` then carry judged figures next to the strict ones. The strict figures stay the reference: the judge only moves findings that the deterministic file, line and rule match could not place and that no person decided (see [A person's decision and the judge's verdict](#a-persons-decision-and-the-judges-verdict)), and its verdicts go to the `findings` worksheet for a person to confirm. Calibrate a judge on 15 to 20 human decisions before relying on its figures; `apply-findings` prints the agreement after every review.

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
- **Comparing versions.** `gate` compares versions in `model_only`, on the strict figures; it is experimental and advisory until an A/A estimate of run-to-run noise, an independently calibrated judge and thresholds the team confirms exist. See "Eval gate" below.

## Undecided matches

Every run writes `matches.json`, which says what became of each finding, why, and which labels were candidates, and `undecided.json`, the questions left for a person, each with its `ambiguity`: `several_labels`, `lines_only`, `wording_only` or `stale_decision` (an earlier decision names a label the case no longer scores, because it was deleted, is now skip or was replaced by a new label; `stale_decision` and `stale_reason` say which and why, and the question also shows the labels that replaced it, if the case scores them: a replacing label that is now skip needs adjudicating again itself, so it is not offered). Most findings are placed automatically; only these need anyone. For each, set `decision` to the id of the label the finding reports, or to `none`, and `decided_by` to your name, then

```
python -m scripts.review_docs rescore --cases scripts/docs_review/replay_cases \
  --run replay-out --match-decisions undecided.json --output-directory replay-decided
```

Two findings describe the same problem when fixing one fixes the other.
Decisions belong to one finding at one head commit, so a file can be kept
and passed again; rows left blank stay undecided. The file quotes the
labels, so treat it like the case files. A finding decided as `none`
then goes through the `findings` worksheet like any other unmatched one.

`rescore` and `replay` never write over an `undecided.json` in their `--output-directory` that holds an answer (any `decision`, `decided_by` or `note` filled in, also a name or a note typed before the decision; `views` reads its question file the same way), cannot be read as questions, or is given to `rescore` with `--match-decisions`: they stop before writing anything, with an error that names the file, as `views` does for its question file, so answers given where the file was written are never lost. Move such a file out of the directory and give it from there, or give another `--output-directory`. A file nobody answered is written over with what still waits.

`views` asks the questions of `model_only`, the view the gate reads, itself: `model_only_undecided.json` beside `views.json` holds one question in this format, with its `pending_kind`, for every finding that waits for a person there (see "Finding sources and evaluation views"), and some of them are in no `undecided.json`. A decision applies to its finding in every view, and in the scoring of every finding it can take a label from another finding, so every question `rescore` asks on a case that `model_only` scores is in that file too, about any finding, the audit's included, as `rescore` asks it: where the audit's finding took a label, `rescore` asks about a model finding that `model_only` credits to that label by the rule, and an answer would decide it there as well; where `rescore` asks which label the audit's finding reports, an answer can take that label from a model finding the rule credits with it, which `rescore` then asks about in turn. A saved verdict on a label the case no longer scores (`target_invalid`) is asked there too, on whichever finding it is, with the `ambiguity` `stale_judgement`. A case with nothing waiting in `model_only` therefore has no question left in the compared runs' own question files: their `undecided.json` and `model_only_undecided.json`, on the labels they were scored on. That is all it means. A decision belongs to a finding at one head, not to a run, a file or a version of the labels, and it is an input to scoring like the labels: any decision file given is part of what the result rests on and can change it wherever it decides a finding of these runs, also one written for another run's question about the same finding, for a question asked under other labels, or for a row left blank in an earlier file, and `match_decisions_sha256` records it (see "The verdict"). For the gate, answer that file: give it to `views` with `--match-decisions` and a new `--output-directory`, since `views` never writes over or removes a question file in its output directory that it is given or that holds an answer, and give every compared run the same files.

To decide a `stale_decision` question again, keep the old file and pass the
filled-in new `undecided.json` after it, older file first:

```
python -m scripts.review_docs rescore --cases scripts/docs_review/replay_cases \
  --run replay-out --match-decisions decided-before.json \
  --match-decisions undecided.json --output-directory replay-redecided
```

A later decision replaces an earlier one only when the earlier one is stale against the current labels (its label was deleted, is now skip, or was replaced by a new label) and the later one names a label the case scores, or `none`. A label downgraded to a nit is still scored, so a decision naming it is not stale. `coverage.json` lists every replacement under `replaced_decisions`, with both decisions, who made them, the files they came from and why the old one was stale. Anything else that decides a finding twice is refused: two decisions that are both still valid, a later decision that names a label the case does not score (pass the older file first), or a case not among `--cases`. `views` and `ablation` read decision files the same way: `views.json` lists the replacements under `replaced_decisions`, and `ablation` notes each one.

The wording threshold was set on the dev split only. Do not tune it on the
holdout. A label note that names the problem in concrete terms (the flag,
the value, the file) matches by itself; a vague one always needs a person.

## When a label changes

A label may change after a run was scored, after a person decided which label a finding reports, or after the judge gave its verdicts. A finding nobody decided follows the matching rules on the current labels. What becomes of a decision or a verdict that names the changed label depends on the change:

| change | a person's decision naming the label | a judge verdict naming the label |
| --- | --- | --- |
| defect downgraded to nit, same meaning | kept: the finding counts neither way | kept: the finding counts neither way in the judged figures |
| nit upgraded to defect, same meaning | kept: the finding now catches the defect | cannot happen: the judge is shown only the defects of the case, and an answer naming anything else is saved as `unjudged` |
| changed to skip, or deleted | stale: the finding is undecided, counts as a false positive and is asked again in `undecided.json` | stale: the finding is a false positive in the judged figures, and the verdict is listed under `stale_judgements` |
| changed meaning (a new label id replaces it) | stale, as above; the reason names the new label | stale, as above; the reason names the new label |

When a defect is downgraded to a nit without changing its underlying meaning, existing valid human and judge matches are preserved and scored neutrally. Deleted or skipped labels require re-adjudication.

A change of meaning never keeps the id. Give the changed label a new id, list the old id under the new label's `replaces`, and remove the old label from the case: the old id is retired, and there is no revision of a label in place. A decision or verdict that names a retired id is stale and is asked again; its credit never passes to the new label, even when the finding lies on the new label's lines with its wording. A person decides whether the finding reports the new meaning, and the question in `undecided.json` shows the new label next to the finding, unless the new label is now skip; until then the credited counts (`matched_if_credited_count`), which say what deciding every undecided match for the reviewer could give, may give the finding that label when nothing else caught it. When a label that replaced others is replaced in turn, the newest label lists every id the old one retired as well as the old one, so after a → b → c, c `replaces` a and b, and a decision naming either names c as its replacement. A retired id is never used again: a case that keeps a label whose id another label replaces is refused, `mine` does not add a retired comment again, and the `findings` worksheet neither asks about nor adds again a finding whose own label was retired. The retirement is recorded only by the `replaces` of the labels in the case. To withdraw a label that replaced others, change it to `skip` rather than delete it: a `skip` label keeps its `replaces`, so the ids it retired stay retired. A deleted replacing label, or a newest label that does not list every id the one before it retired, leaves those ids free again: `mine` adds their comments back under the old ids, and a decision or verdict that names one then scores again with no person deciding. A record of retired ids that outlives the labels is left to a later version of the case format.

`replaces` is part of the label, so a version that uses it has it in its labels and dataset fingerprints. A label without it serializes exactly as before, so the cases of v1 and v1.2, which replace no label, keep their fingerprints.

The two paths differ in one direction. A person may name any defect or nit, so a decision made while a label was a nit scores the defect after an upgrade. The judge judges only against the labels that are defects when it answers, so no verdict can name a label that was then a nit: the judged figures count the upgraded label as missed until a person decides the finding or a new run asks the judge again. A saved verdict that names a label that is a defect now scores it, whatever the label was when the verdict was written.

## A person's decision and the judge's verdict

A person's decision outranks a judge verdict on the same finding, whatever the verdict (`same_defect`, `real_defect`, `not_a_defect` or `unjudged`) and whatever the decision: a label, `none`, or a decision that has gone stale. A finding a person decided scores in the judged figures exactly as in the strict ones. A valid decision scores as decided, and an explicit `none` keeps the finding a false positive even when the judge called it the same defect as a label or a real unlabeled defect. Once a decision is stale, the old verdict does not score again: the finding is a false positive in both figures until a person decides it again, and no rule match takes its place. The judge's verdicts apply only to the unmatched findings no person decided.

`coverage.json` lists every saved verdict that does not score under `stale_judgements`, once, with a `reason_code` and the readable `stale_reason`:

| reason_code | when | what the finding scores |
| --- | --- | --- |
| `suspended_by_decision` | a person decided the finding: a label, `none`, or a decision now stale | the person's decision; a stale one leaves it a false positive and asks again in `undecided.json` |
| `target_invalid` | no person decided the finding, and its `same_defect` verdict names a label the case no longer scores: deleted, now skip, or replaced | a false positive in the judged figures, until the judge is asked again or a person decides it; under evidence-v2 it waits for a person in `model_only`, and `model_only_undecided.json` asks about it |

When both apply, the verdict is listed once, as `suspended_by_decision`: the person's decision governs the finding, so asking the judge again would change nothing until the decision goes. A verdict on a finding the matching rules place by themselves is not listed.

Nothing is deleted. Every verdict a run saved stays in `cases.json` through every rescore, also on findings that no longer need it, so rescoring the output of a rescore gives what rescoring the run gives. A stale decision is listed under `stale_match_decisions` in `coverage.json`, `views.json` and, per arm, `comparison.json`, and in `replay.md`, with the decision and the reason, and its finding is asked again in `undecided.json`; a decision that replaced it is recorded under `replaced_decisions`. `replay.md` lists every verdict set aside by a decision apart from the stale ones, and no longer counts one as held for review.

## Eval gate (experimental)

Do not use the gate for a formal evaluation yet. It needs an A/A test on the frozen dataset, an independently calibrated judge, and thresholds the team has confirmed; none of them exists yet, and no threshold is set. One open question is a guard against falling precision: "within the noise" alone lets a real rise in false positives through too often, so the team is expected to set a fixed limit on it as well.

The 95% intervals say how well a few dozen defects estimate a rate. They are too wide to compare two versions, and they ignore that both versions ran on the same cases. The gate measures the noise instead:

```
python -m scripts.review_docs views --cases scripts/docs_review/replay_cases \
  --run a1 --output-directory a1-views [--sources ...] [--match-decisions ...] [--duplicates ...]
python -m scripts.review_docs gate --baseline-run a1-views --baseline-run a2-views \
  --candidate-run b1-views --cases scripts/docs_review/replay_cases \
  --output-directory gate-out
```

Score every run, with `views` (or `rescore` for `legacy`), on a cases folder whose manifest sits beside it as in the repository (`replay_cases.manifest.json` next to `replay_cases/`), and give the gate the same folder with `--cases`: only then does a run record the frozen version (see "Versions"). A copy of the cases without its manifest is scored as `unversioned`, with the same fingerprints, and every gate on such runs goes to a person because the cases are not a frozen version. To score an archived copy of a version, copy the version's manifest beside a copy of its cases rather than adding files to the archive.

### What each view is for

| view and figures | role |
| --- | --- |
| `model_only`, strict | the formal gate for a change of the model reviewer: its prompt, memory or tools |
| `model_only`, judged | supplementary analysis; never the gate |
| `audit_only` | the accuracy of the deterministic audit on its own labels; never the gate |
| end-to-end | the whole report, once the audit labels are final; not implemented |
| `legacy` | reproduces the published figures; gives earlier gate reports again, with the differences below |

The gate reads `model_only` by default (`--view model_only`): each run is given as the output directory of `views`, and the gate reads its `views.json`. `views.json` gives every case its identity (sample id, pull request, base and head commit, split) and labels, and, for each view, the labels the findings caught, the false positives, the undecided findings, the caught and false-positive counts if every undecided match were credited, and a hash of the findings scored, and in `model_only` what on the case still waits for a person (`pending_adjudication`, absent when nothing does); `run_configuration` records what produced the figures. A case the view excludes (a finding of unknown source) carries only its reason and no counts. A configuration's `required_view` refuses runs read in another view, and `audit_only` is never a gate view.

`--view legacy` reads a rescored run's `cases.json` instead, and counts as waiting for a person the undecided matches it records, stale decisions included: `rescore` never merges duplicates, and `cases.json` keeps every saved verdict under `judgements` without saying which are stale, which `coverage.json` lists. A `legacy` pass therefore says that no undecided match is left, not that nothing waits, and `gate.md` says so. On the same runs and configuration its `gate.json` is the one the gate gave before it read `model_only`, with the fields added since (`scenarios`, `excluded_by_view`, `fingerprints`, `pending_adjudication`; its `config` names `required_split`, `required_match_decisions_sha256` and `required_duplicate_groups_sha256` only when they are set), except in three cases. Where a run has undecided matches on the cases every run scored, the verdict is `needs_human` with the reason that they wait for a person, in place of what the earlier gate gave from the counts: a `pass`, a definite failure, or the reason that the result depends on those matches. Runs the gate now refuses before any verdict get an error instead of a report: a case listed under another pull request or split than in another run, labels fingerprints that differ or that some runs record and others do not, match decisions that differ or were given to some runs only, and runs that record different versions of the same cases (the earlier gate read the version of the first baseline run only). An `enforce` configuration is refused unless it sets every fixed threshold and pins `model_only`, the cases, the split, the scoring protocol, the match decisions and the duplicate groups (see "Dry run and what is missing"), so a `legacy` verdict never binds. Runs without undecided matches that the gate does not refuse, under a configuration it accepts, give the earlier `gate.json` exactly, apart from the added fields. `gate.md` is laid out anew in every report, with its pass sentence, the count of what waits for a person and the scenario table, so it differs from an earlier one even then.

`--view legacy` is not a mode that brings back earlier gate rules: it reads the published figures' view under the current refusals and the current rule for what waits for a person, its verdict never binds, and it is not used to choose between reviewer changes. What it keeps is the scoring: the frozen cases, their fingerprints and the figures `rescore` writes do not depend on the gate, and a run saved before the newer fields existed is scored again with `rescore` to give its figures. An earlier gate report is reproduced exactly by the code that wrote it: `git archive` (or check out) that commit and run its `gate` command on the same run directories with the same arguments. A gate report does not record the commit that wrote it, so keep the commit beside any report that is kept. Commands written before `--view` existed now read `model_only` and stop with an error on a rescored run; add `--view legacy` to read one. The first gate also exited with 3 whenever a person had to decide; a dry run now exits with 0 (see "Dry run and what is missing").

### What the runs must share

Before any verdict the gate refuses, as an error, runs that differ in any of these:

- the view they were read in;
- the dataset (`cases_sha256`, and with `--cases` the fingerprint of those cases) and every case's pull request, commits, split and labels;
- the labels (`labels_sha256`, recorded by `rescore`, `replay` and `views`); runs that record none can be compared only with runs that record none;
- the version they record for those cases: runs that name different versions of the same cases, for example one scored with the cases' manifest beside them and one without, are refused whichever run comes first. When every run records one version and it is `unversioned` or modified (`+modified`), the result goes to a person because the cases are not a frozen version;
- the scoring protocol and the matching rules;
- the match decisions: the fingerprint of every decision given (`match_decisions_sha256`), over all the cases the files cover. One decision file may hold the decisions on the findings of several runs, so what must be the same is that input, not the decisions on each run's own findings; decisions given to some runs only are refused;
- the confirmed duplicate groups (`duplicate_groups_sha256`, `views` only): the same groups input for every run, or none for any. `legacy` merges no duplicates.

The baseline runs must also be repeats of one version (same prompt, policy and model settings) and no two runs may be copies of each other: a second run served from the first one's ledger would make the noise look like zero, and then any change would pass.

### Cases and coverage

The gate counts only the cases every run scored: complete in every run and, in `model_only`, not excluded in any. A case is its sample id at one head; a run that lists a sample id at another head, pull request or split than another run is refused rather than paired. A case missing from a baseline run, or excluded there, leaves the pairing. A case the candidate did not complete, or that its own view excluded while every run of the current version scored it, makes the result go to a person, so such a case never lets the candidate pass; the scenarios and figures the gate reports are still taken without it. A case that any run of the current version did not complete or excluded leaves the pairing with no reason against the verdict, also when the candidate's run excluded it too. Leaving a case out changes which cases are compared, and that can move the measured change either way: toward the candidate when it did worse than the current version on that case, against it when it did better. The coverage minimum limits how many cases leave the pairing, not how far the change can move, since one case can hold several labeled defects. In `model_only` with `--cases`, `exclusion_sensitivity` in `gate.json` gives how many of the split's labeled defects lie on the cases the pairing left out, and the range the change in caught defects could lie in had they been counted, each such defect caught by every candidate run and no run of the current version or the reverse; a note repeats it whenever such a defect was left out. It changes no verdict, figure or denominator, and `legacy` reports do not have it. `excluded_cases` lists every case a run has that the pairing leaves out, and `excluded_by_view` and the notes give the view's reason for each case a view excluded; a case no run has counts only in the coverage. When no case that every run scored has a labeled defect, the gate gives no verdict and stops with an error, also under a configured `minimum_paired_coverage` that the coverage misses, where the result would otherwise be `incomplete`: there is no count to report, and the error exits with 1 in every mode, so it is never a pass.

The coverage is the share of the dataset's cases in the split that every run scored: cases absent from every run, incomplete or excluded still count in its denominator. It is measured against the cases given with `--cases`, which must be those the runs were scored on: every run must record the fingerprint of `--cases` and list each case at the pull request, commits and split `--cases` gives it. Without `--cases`, or with runs that record no fingerprint, it is not computable and a configured `minimum_paired_coverage` is refused.

### The verdict

- **A/A test.** The baseline runs are at least two independent runs of the current version, each with its own empty `--ledger`. How each pull request's counts move between them gives the noise. Every paired case contributes, so two runs already give a usable estimate, and revisions of one pull request are grouped because they tend to move together.
- **What waits for a person.** Every finding on the cases every run scored that a person still has to decide, in any run of either version. In `model_only` these are the findings each run's `model_only_undecided.json` asks about, which `views` also counts per case under `pending_adjudication` (see "Finding sources and evaluation views"): an undecided match, also one a confirmed group merged away, a person's decision gone stale, also one on a retired label, a saved verdict on a label the case no longer scores, a finding the rule credits that `rescore` asks about because the audit's finding took its label there, and every question `rescore` asks about a finding `model_only` leaves out, the audit's or one of the model's under a process rule, and every `target_invalid` verdict it lists on one, on a case where some compared run says that answers to them could make `rescore` ask about a finding `model_only` scores (`left_out_reaches_view`, see "Finding sources and evaluation views"), or where a finding id one run leaves out is one another run scores; under lines-v1 only conflicting duplicate credits wait. On any other case such a question stays in the question files and the gate notes it, but it does not wait: `views` found, in no compared run, a set of the answers such questions could offer that makes `rescore` ask about a finding `model_only` scores, and only through such a question could an answer move the counts. So, for the answers the questions offer and runs scored with the same `views`, a case with nothing waiting has no question in the compared runs' own question files whose answer could move the counts. A verdict it lists as `suspended_by_decision` is on a finding a person already decided and does not wait. The counts are per run: a finding that waits in several runs counts once in each, so one question about the audit's finding asked in every run counts once per run, under the current version's runs or the candidate's. A rescored run's `cases.json`, which `legacy` reads, records only the undecided matches, stale decisions included.
- **Neither a pass nor a failure while anything waits.** The verdict is then `needs_human`, with a reason that says how many findings wait in the current version's runs and how many in the candidate's, and none of the scenarios' failures is listed as a reason; reasons that no decision changes, a case the candidate did not complete or cases that are not a frozen version, are listed too. No count of the undecided matches settles the result in advance: deciding some of a side's matches for the reviewer and others against it changes how the runs of a version differ, and with it the noise, beyond every scenario below, and a decision can leave a new undecided match behind, which then waits in turn. A verdict is given only once nothing waits, and then no question in the compared runs' own question files on the cases every run scored can move the counts. That does not make it final: a match decision is an input to scoring, like the labels, and any decision given afterwards, whatever file it comes from (an answer to another run's question about the same finding, a question asked under other labels, a row left blank in an earlier file and filled in later, or one written by hand), can change the result. Every such decision changes `match_decisions_sha256`, which `gate.json` records; the gate refuses runs scored with different decisions or with decisions given to some runs only, and under `enforce` runs scored with other decisions than `required_match_decisions_sha256` pins. After a new decision, run again every gate whose runs it applies to. Answer each run's `model_only_undecided.json` (for `legacy`, the `undecided.json` of `rescore`), score every run again with the answers, with `views` (`rescore` for `legacy`), and run the gate again.
- **Pass.** Nothing waits; in the strict counts the mean number of caught defects rises by more than the noise and the mean number of false positives does not, and, when they are configured, `minimum_recall_gain` (recall points) and `maximum_false_positive_rise_per_case` hold; the dataset is a frozen version; and the candidate completed every case the current version completes. The noise is 1.645 standard deviations of the difference between the means, and never less than one finding.
- **Needs a person otherwise.** Anything else with nothing waiting, with each reason listed: the strict counts' failures of the noise test and of the limits, a case the candidate did not complete, and cases that are not a frozen version.
- **Four scenarios, shown beside the verdict.** `scenarios` in `gate.json` and the scenario table of `gate.md` give the counts four ways, each with its own noise and with the tests it would pass or fail: `strict` counts every undecided match as a false positive; `all_undecided_credited` credits every one, one to one, through each case's credited counts, in every run alike; `only_baseline_credited` credits only the current version's, the least favourable count for the candidate; and `only_candidate_credited` only the candidate's, the most favourable. They show what each bound gives and are not the verdict: the credited counts bound the caught defects that one round of answers to the questions about undecided matches gives (see "Finding sources and evaluation views"), never the noise. With nothing waiting, all four count the same.
- **Incomplete.** The coverage is below the configuration's `minimum_paired_coverage`, whatever waits for a person. Never a pass.

The gate says whether a change is larger than the model's randomness on these cases, not how the reviewer does on other pull requests. A change that finds real defects nobody labeled shows more false positives and goes to a person.

### Dry run and what is missing

`--config` takes an `eval-gate-config/1` file; a misspelled setting, or one given twice at any level of the file, is refused, every number in it must be a JSON number (not `true`, `false` or a quoted number), `thresholds_confirmed_on` is a calendar date written `YYYY-MM-DD`, and `thresholds_confirmed_by` a name with at least one letter or digit, in any mode; the noise multiplier is set in the file, not with `--noise-multiplier`. Its default, and the mode without a file, is `dry_run`: the verdict is advisory, blocks nothing, and the command exits with 0 unless there is an error (1). `enforce` exits with 3 for anything but a pass. It is refused as a configuration error unless `minimum_recall_gain`, `maximum_false_positive_rise_per_case` and `minimum_paired_coverage` are all set, `thresholds_confirmed_by` and `thresholds_confirmed_on` name who confirmed them, `required_view` is `model_only`, `required_cases_sha256` names the cases, `required_split` and `required_scoring_protocol` name the split and the scoring protocol the verdict is for, and `required_match_decisions_sha256` and `required_duplicate_groups_sha256` name the match decisions and the confirmed duplicate groups the runs were scored with: a binding verdict never rests on the noise test alone or on a coverage nobody measured, is never read in `legacy`, which counts the audit's findings as the reviewer's, never trusts the version name a manifest gives for cases nobody pinned, is never given on a split or a protocol nobody chose, such as the calibration split a reviewer may have been tuned on, and never on decisions or groups nobody chose; the coverage minimum in turn needs `--cases`. In any mode every number of the configuration must be finite and in range, since a NaN or an infinite one would switch its test off: `minimum_recall_gain` from 0 to 1, `maximum_false_positive_rise_per_case` 0 or more, `minimum_paired_coverage` above 0 and at most 1, and `noise_multiplier` above 0. A `minimum_recall_gain` of 0 adds nothing to the noise test, which already asks for a rise of more than one finding. The gate refuses only values that cannot work and caps none of the others: which values make a binding verdict mean something is the maintainer's choice, recorded with `thresholds_confirmed_by` and `thresholds_confirmed_on`, and a value so loose that its test never fails, such as a `maximum_false_positive_rise_per_case` of 1e308 or a `minimum_paired_coverage` of 1e-300, switches that test off in effect. No A/A test on the frozen dataset and no independent calibration of the judge has been run, and the team has chosen no threshold, so every fixed threshold is unset by default (`minimum_recall_gain`, `maximum_false_positive_rise_per_case`, `minimum_paired_coverage`) and a pass today is an advisory pass on the noise alone. `required_scoring_protocol`, `required_dataset_version`, `required_cases_sha256` and `required_view` refuse runs scored otherwise, and `required_split` a gate on another split, in any mode. `required_scoring_protocol` is `evidence-v2` or `lines-v1`, written exactly: a blank value, a stray space or another spelling is refused when the file is read, in any mode, since it could never match a run. A `lines-v1` pin is allowed and binds on runs scored lines-v1, the protocol of the published figures, which takes no match decisions. `required_match_decisions_sha256` and `required_duplicate_groups_sha256` are each the fingerprint the runs record (`match_decisions_sha256` and `duplicate_groups_sha256` in `gate.json`'s `fingerprints`), 64 lowercase hexadecimal digits, or `none` for runs scored without any, which record `null`; any other value is refused when the file is read, in any mode, and runs that record another fingerprint are refused before any verdict. Any decision given after a verdict, whatever file it comes from, changes the decisions fingerprint and can change the result (see "The verdict"), so under `enforce` the gate refuses to bind on it until the team pins the new fingerprint on purpose. `gate.json` records the mode, whether the verdict was binding, the configuration, the view, the fingerprints the runs share, all four scenarios, how many findings wait for a person in the current version's runs and in the candidate's (`pending_adjudication`), the coverage and the number of the dataset's cases in the split it was measured against.

What enforce needs is fixed: the three thresholds, who confirmed them and when, and the six pins (`required_view`, `required_cases_sha256`, `required_split`, `required_scoring_protocol`, `required_match_decisions_sha256` and `required_duplicate_groups_sha256`); no other setting is required, and `required_dataset_version` stays optional. Some things the pins do not bind yet, left for a later change. `required_scoring_protocol` names a protocol, not the code that implements it: neither `views.json` nor `gate.json` records the scoring code, so runs scored by different versions of it, for example with another way of merging duplicates, are compared as if they were repeats (`rescore` records `scoring_code_sha256` in `baseline.json`, which the gate does not read). Nor does a `lines-v1` pin say whether the rule had to match: the gate refuses runs scored `lines-v1` with the rule required together with runs scored without it, since their matching rules differ, but a `lines-v1` pin binds on either. The checks that would close both need no new setting: every run must record the same scoring code, and under `enforce` the runs' matching rule must be the pinned protocol's own. Until then, and until the team decides whether a `lines-v1` verdict may bind at all, `lines-v1` is not approved for a binding verdict, although the configuration accepts it. The dataset fingerprint also follows the order of each case's labels, which the labels fingerprint and the scores do not: cases written again with their labels in another order are refused under the earlier pin, and are frozen and pinned anew.

Planned, after the A/A test and the independent calibration of the judge: the verdict is to be split into five states, `pass` (the conditions for a pass hold), `fail` (they clearly do not), `inconclusive` (the results are not enough for a reliable conclusion), `needs_human` (only a person's decision can settle it) and `incomplete` (the data or the coverage do not meet the requirements, also when no case every run scored is left, where the gate now stops with an error). Until then the gate keeps its three states and their meaning: `pass`; `incomplete`; and `needs_human`, which also stands for a definite failure and for a change within the noise, each with its reason. It also keeps its conservative rule: anything on a paired case that could still move the counts leaves the result to a person, without working out whether the answers could change the verdict.

`gate.md` also shows how large a gain has to be with one, two, three or five runs of each version, which says whether repeating is worth its cost. `--split calibration` runs the same check on dev; use it while developing and keep the holdout for the decision.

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

A run names the version only when the manifest sits beside the cases folder it was given: `replay`, `rescore` and `views` look for `<folder>.manifest.json` next to `--cases` and nowhere else. Without it they record the cases as `unversioned`, with their fingerprints, even when those are the fingerprints of a frozen version.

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
- `stale_judgements`: saved judge verdicts that do not score, each once with a `reason_code`: `target_invalid` when the verdict names a label the case no longer scores, because it was deleted, is now skip or was replaced (see [When a label changes](#when-a-label-changes); a verdict on a label downgraded to a nit is kept and counts neither way), and `suspended_by_decision` when a person decided the finding, which wins when both apply (see [A person's decision and the judge's verdict](#a-persons-decision-and-the-judges-verdict)). The verdict is kept in `cases.json`, and `stale_reason` says what became of the label or the decision;
- `stale_match_decisions`: a person's match decisions that name a label the case no longer scores (deleted, now skip, or replaced). The finding is undecided again and is asked in `undecided.json` with the old decision; it is never matched to another label in its place, not even to the label that replaced it;
- `replaced_decisions`: stale decisions a later decision file replaced (see
  [Undecided matches](#undecided-matches)); present only when there are any.

The new `baseline.json` keeps the run id, the reviewer commit, the model and
the prompt of the run that called the model, and names the scorer apart, in
`scoring_protocol`, `scoring_commit_sha` and `scoring_code_sha256`. A replay
also records `reviewer_files_dirty` and `reviewer_dirty_files`: the reviewer
files (`agent.py`, `audit.py`, `collect.py`, `memory.md`, `models.py`,
`review.py`, `skill.md`, `transport.py`) that had uncommitted changes when it
called the model, since the reviewer commit alone does not say what ran
then. A rescore keeps them; runs from before they existed have neither.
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
  [--verify-audit --repository . [--model-file model.json [--input-hash-version review-input-v1]]]
```

writes the source of every finding to `finding_sources.json` next to the run; `report.json` is never rewritten, and each entry carries the hash of the report it was made from. A finding's own field `finding_source` (or `source`) is used as it is, and never overridden, even when other findings of the report lack it. A finding without one is placed by the markers: the audit's findings are the leading findings marked `introduced` under `CONTRIBUTOR_CHECKLIST` or `PERFORMANCE_EVIDENCE`, and the model's are marked `undetermined`; a native source other than the audit ends that leading run. Anything else is `unknown` and is never folded into either source. `--verify-audit` runs this checkout's `audit.py` again, offline, when its policy version is the report's, and compares it with the findings attributed to the audit: `matched` means they and the review input hash were reproduced, `prefix_matched` that the findings were but the hash could not be checked, and `differs` turns every finding the markers placed to `unknown`. A native source stays, but the audit's execution on that case is then unconfirmed.

`views` and `ablation` given no source records (`--sources`, `--baseline-sources`, `--candidate-sources`) place the findings the same way while scoring: each finding's own `finding_source` (or `source`) field as it is, and the markers for the findings without one. A report whose findings carry their source therefore scores the same with and without records; what records made with `--verify-audit` add is the re-run of the audit. `views.json` names the method under `source_records`: `marker, recovered while scoring` when no finding of the run carries its own field, `native source fields, else the marker, recovered while scoring` when one does.

Verification uses the report's stored repository identity only as data in the original hash. Git reads the local checkout at the pinned commits. The default review-input-v2 includes max_tool_result_bytes. Select review-input-v1 only for a historical reviewer whose model settings predate that field, and supply the original settings including the tool round limit. Neither version changes saved hashes. A differing rendered diff, configuration or merge base cannot establish a match. Verified source records also bind the case title and visible text to the verified input.

```
python -m scripts.review_docs views --cases scripts/docs_review/replay_cases \
  --run replay-out --output-directory replay-views \
  [--sources finding_sources.json] [--duplicates groups.json] [--match-decisions undecided.json]
```

scores the run three ways on the same cases and writes `views.json` and `views.md`, and `model_only_undecided.json` while anything waits for a person in `model_only`:

| view | findings scored | labels | for |
| --- | --- | --- | --- |
| `legacy` | every finding, as the published figures counted them; equals `rescore` | technical | reproducing the published figures |
| `model_only` | the model's, on cases whose every finding has a known source | technical | the formal view of the reviewer itself, of ablations and of the gate |
| `audit_only` | the audit's | audit labels; without them, counts only | the deterministic rules |

The audit's findings are pull request process checks and are out of scope in `model_only`. A case with any finding of unknown source leaves `model_only` as a whole: a finding that cannot be attributed may be the model's, so neither its labels nor its findings can be scored fairly. Its labels and findings count in neither the true positives, false positives and false negatives nor the denominator of false positives per case, and the case is counted as excluded with the reason `unknown source`. Its model review still counts as complete. `audit_only` treats such a case as missing its labels, as before, and only `legacy` scores unknown findings, exactly as the published figures did. The model's `CONTRIBUTOR_CHECKLIST` findings are listed as pending scope and count neither way, as `ignored_rule_ids` already treats them, until a person says whether any describes a documentation defect. A metric without a denominator, and every `audit_only` metric until audit labels exist, is `not_computable` with the reason; false positives per case divide by the view's effective cases.

There is no end-to-end view yet. One would merge the model's and the audit's findings, deduplicate across the two sources and judge the whole report on both kinds of labels, from the reader's side; it waits until the audit labels are final.

Every view reports, per split, its declared, effective and excluded cases with the reasons and the effective coverage, in `views.json` and `views.md`. The declared cases are every case of the frozen split, also those the run has no report for, so the effective coverage is over the complete split. The run-level case counts and the cases themselves (sample id and head) must be the same in every view; the effective samples may differ by the cases a view excludes, and the per-case row of `views.json` gives each excluded case its reason (`excluded`, with the ids of the unknown findings under `unknown_source`). `legacy` and `model_only` are also scored on their common effective sample, the cases scored in both, by sample id and head, with its coverage over the declared cases; compare the two views only there. With no case in common they are not computable there. `views.md` reports `audit_only` with audit labels in a section of its own, per split: the sampled cases the audit is proven to have run on, the final labels scored, and whether its metrics are computable.

Without `--scoring`, `views` uses the run's `scoring_protocol`, or, for an
older run without it, the protocol its `matching` field names (`file and
lines` and `file, lines and rule`: lines-v1; the evidence-v2 description:
evidence-v2). A run that records neither needs `--scoring`; `views` never
falls back to a default. Unknown or conflicting metadata requires explicit scoring. A recorded lines-v1 rule requirement is retained. Views and rescored baselines record explicit overrides. Rescore copies each saved `report.json` byte for byte, including native attribution and audit execution. It reuses an identical destination report and refuses a different one. Reports skipped for missing or changed inputs stay outside `cases.json`. Their original input metadata is kept under `unscored_reports` in `baseline.json` so subsequent views and rescores check eligibility again and retain exclusion reasons. Supply the same `--sources` file to both views so its report hashes are checked. Rescore keeps its evidence-v2 default for compatible records and reports when it overrides them. Paired lines-v1 runs must agree on whether the rule must match.

Duplicate groups name findings of one case that report one underlying issue. Only a group with `status` `confirmed` and a `decided_by` merges findings, and never in `legacy`: a credited member stands for the group, otherwise a member whose person's decision is stale, otherwise an undecided member, otherwise any, and among equals the one with the smallest finding id. The report order of the members never decides it, so neither the figures nor the undecided and credited counts the gate reads depend on the order in which the reviewer reported them. The other false positives and undecided findings of the group are dropped. A dropped undecided finding is still a question for a person (`model_only_undecided.json` asks it, and so does `rescore`, which never merges, in `undecided.json`), and once decided for a label it is credited and no longer dropped: the case's credited counts are therefore taken before the merge, so they keep what deciding it could give, and `model_only` counts it as waiting for a person (see below). A member whose decision is stale is never dropped: the group was confirmed against labels that have changed since, so the finding counts as a false positive and as undecided until a person decides it again. `ablation --duplicates` applies the same groups to both arms. `views.json` lists findings of different sources on overlapping lines as `duplicate_candidates` for a person; they merge nothing, and it lists every stale decision under `stale_match_decisions`, as `rescore` does, with a line in `views.md`.

When members of one confirmed group match different defects in `model_only`, the group earns no strict hit and counts as one undecided false positive. An independent finding can still catch either defect. Repeats count as evidence of a match, nits do not. The gate waits for each disputed member on paired cases under both protocols. In `model_only_undecided.json`, look for the group, the original match and its candidates, the previous decision and the saved judgement. The questions keep any existing ambiguity and otherwise say `duplicate_conflict`. An answer that creates a conflict can withdraw a hit. The credited scenarios are illustrative and do not decide the verdict.

Under evidence-v2, review the original claims and evidence and give the members one consistent label or `none` with `decided_by`. Keep prior files and supply a corrected decision set if a valid answer was wrong. Correct or reject a mistaken group instead. Use distinct group ids and disjoint confirmed groups per case. Lines-v1 accepts no match answers, so correct the grouping or adjudicate under evidence-v2. Leave ambiguous cases pending. A multi-claim finding still has at most one match. Regenerate every compared view after changing the protocol, groups or decisions.

`views` records, in `model_only`, what on each case still waits for a person, and asks about it. The case's row lists each such finding with its kind under `pending_findings` and counts them by kind under `pending_adjudication`, the `model_only` figures sum the counts per split, `views.md` gives one line, and `model_only_undecided.json` beside `views.json` holds one question per finding, in the format of `undecided.json` with its `pending_kind`: the questions and the counts are the same findings. A case or a run with nothing waiting carries no such record and gets no such file, so the output of such runs is as before, and a file of unanswered questions left in the output directory by an earlier scoring is removed. A question file in the output directory that holds an answer, or cannot be read as questions, or is given with `--match-decisions`, is never written over or removed: `views` stops with an error that names it, so answers given where the file was written are never lost; move such a file out of the directory, not copy it, and give it from there. The file is read as decision files are, so one saved with a byte order mark, as Notepad or Excel save it, counts the same as one without. Each finding counts once, under one kind: `undecided`, an undecided match the case scores; `merged_undecided`, an undecided member a confirmed group merged away; `stale_decision`, a person's decision on a label deleted or now skip; `retired_label`, a decision on a retired label, asked again with the labels that replaced it and that the case scores; `stale_judgement`, a saved judge verdict on a label the case no longer scores, on a finding no person decided (`target_invalid` under `stale_judgements`), asked with the labels that replaced the verdict's label and that the case scores; `legacy_undecided`, a finding the rule credits in `model_only` that the scoring of every finding, the audit's included, leaves undecided because the audit's finding took its label: `rescore` asks about it in `undecided.json`, an answer there decides it in `model_only` too, so it is asked here as `rescore` asks it; `audit_undecided`, a finding `model_only` leaves out, the audit's or one of the model's under a process rule, that `rescore` asks about, an undecided match or a decision gone stale, asked here as `rescore` asks it: an answer decides it in the scoring of every finding, where it can take a label from a model finding the rule credits with it, which `rescore` then asks about; `audit_stale_judgement`, a saved verdict on such a finding that names a label the case no longer scores, asked as a `stale_judgement` question. Nothing `rescore` asks on the case, and no verdict it lists as `target_invalid`, is left out, so a case with nothing waiting leaves no question in the compared runs' own question files; a decision given from any other file is a new input that can still change its counts, and `match_decisions_sha256` records it (see "The verdict"). The first, third and fourth are the case's `undecided_ids`. Apart from duplicate conflicts only evidence-v2 has anything waiting. The lines-v1 matcher has no undecided match, takes no decision, and lets a verdict move only the judged figures, which the gate never reads. Answer the file as `undecided.json` is answered, give it to `views` with `--match-decisions` and another `--output-directory`, and score every compared run with the same files. Unless a duplicate conflict arises or is resolved, the credited counts bound what one round of answers to the questions about undecided matches, the first four kinds, gives, each with no label or a label its question shows: the caught defects stay between the strict and the credited count, and the false positives never fall below the credited count. They stay at or below the strict count unless a confirmed group merged a member away: answered, that member counts again, and it may take a label another finding had by the rule. Answers to `stale_judgement` and `legacy_undecided` questions are outside the bound: one to a `stale_judgement` question can catch a label the credited count leaves out, and one to a `legacy_undecided` question can take the rule's credit away, or move it to a label the credited count leaves out. An answer to an `audit_undecided` or `audit_stale_judgement` question decides a finding `model_only` does not score, so it moves the counts only through what it leaves to be asked next. A decision can still leave a new undecided match behind, for example when it takes a label another finding had by the rule, the audit's finding included; that match then waits for a person in turn.

What `model_only` scores never depends on the audit. Its match records, counts, credited counts, merged duplicates and exclusions come from the model's findings, the technical labels, the decisions and verdicts on those findings and the confirmed groups among them: adding or removing an audit finding, deciding it or saving a verdict on it, the order of the audit's leading findings, the audit's execution record, the audit labels, and a confirmed group with an audit member, which merges only its model members, change none of them. What depends on the audit, by design, is this. A finding of unknown source, which may be the audit's, leaves its case out of `model_only` as a whole. A model finding identical to the audit's in file, lines, rule and claim has the same finding id, so it shares the audit's decisions. Decisions on the audit's findings are part of `match_decisions_sha256`, and a confirmed group with an audit member is part of `duplicate_groups_sha256`, which every compared run must share. And what waits: a decision belongs to a finding at one head and applies in every view and in every compared run that holds the finding, and the audit's findings are the same in every run, so in the scoring of every finding an answer about the audit's finding can take a label from a model finding that the rule credits in some compared run, also through another finding `model_only` leaves out, and `rescore` then asks about that model finding, whose answer moves `model_only`. Whether that can happen depends on the other runs too, not only on the run that asks. So `views` keeps every question `rescore` asks about a finding `model_only` leaves out in `model_only_undecided.json`, and says in the case's `model_only` row whether answers to such questions could reach the view: `left_out_reaches_view` is true when, with each finding the view leaves out that could take or give up a label (the audit's, or one of the model's under a process rule) either left as it is or given any answer a question about it could offer in any compared run (no label, a label it is a candidate for, or any label of the case that replaced a retired one, since a saved judge verdict belongs to one run and another run's question about the same finding may offer the labels replacing the verdict's label), some set of such answers makes `rescore` ask about a finding `model_only` scores that does not wait yet, or when a finding left out has the id of one of the model's. This implementation keeps such dependencies waiting by scoring the case once per set of answers, at most 4096 sets per case, and takes a case that would need more as reached; the bound is a choice of this implementation, and no real run needs any such set. The field is written where it is true, and as false where such a question waits and no answer reaches the view; a row without it has neither. The gate lets the `audit_undecided` and `audit_stale_judgement` questions hold the verdict back only on a paired case that some compared run marks true, or where a run's row has such a question and no field, or where a finding id that one compared run leaves out is one another run scores, read from the rows' `findings`, `out_of_scope` and `pending_scope`: the decision on that id is then the model finding's too. Every other kind always waits, `legacy_undecided` included, since it is a question about the model's own finding. Elsewhere the questions stay in the question files and the gate notes how many there are, and decides without them: `views` found, in no compared run, a set of the answers they could offer that makes `rescore` ask about a finding `model_only` scores. A `views.json` written before `left_out_reaches_view` existed says nothing on a case without such a question, and the gate reads that as no dependency, so write such files again with the current `views` before comparing them with new ones; only unpublished development versions wrote them. This is isolation where the audit cannot reach `model_only`, not full independence: a question about the audit's finding that some answers could carry to a model finding in some compared run still waits in every run, and an answer to it, once given, changes the decisions fingerprint like any other. The check covers the answers a question offers; a decision written by hand for a label no question shows is a new input (see "The verdict").

### Audit labels

`audit_only` needs labels of the audit's own rules, kept apart from the
technical labels in `audit_labels.json` (schema `audit-labels/1`): the
declared sample, how it was drawn, and for each sampled case and rule
(`CONTRIBUTOR_CHECKLIST`, `PERFORMANCE_EVIDENCE`) whether the rule should
fire, should not, did not apply, or is pending, under which rule version,
decided by whom. A case scores per rule: the audit fired on it or did not.
A rule that did not apply is left out of the denominators and listed when
the audit fired anyway. A sample drawn to cover edge cases is not the
audit's overall rate, and the output repeats how it was drawn.

`audit_only` scores the audit over the whole declared sample of the split;
a sampled case belongs to its dataset case's split, and the total counts
each case once. A label is *missing*, never a false positive or a false
negative, when it is not final, when the audit ran under another policy
version than the label is judged under, or when its case cannot be scored:
no report, a report of other commits, a changed or unverified input, a case
the dataset lacks, findings of unknown source, or no proof that the audit
ran. With any missing label every audit metric is `not_computable`;
`--allow-partial-audit` computes the rest, lists every missing label with
its reason, reports the declared, valid and missing label counts and the
coverage, and marks the result `partial` in `views.json` and `views.md`.
With no valid label it is still not computable.

A case is scored only when the run proves the audit ran on it: findings
attributed to the audit (native field, marker or re-run), or, with none, a
re-run of the audit on the same input (`sources --verify-audit
--model-file`, input hash matched) that reproduced the empty result. An
empty finding list alone proves nothing. An explicit audit_execution of failed or not_executed excludes the case, and any other recorded value leaves execution unconfirmed. Replay does not write this field yet. A generic replay failure or an unsuccessful verification leaves historical execution unconfirmed. A model failure alone does not exclude a confirmed audit. A case without a legacy cases.json input hash needs a matched audit re-run bound to the current case input, even if technical scoring permits unverified inputs. Execution coverage and final label coverage are separate.

Whether a rule version applies to a case follows the revision, not the
date the pull request was opened: it applies when the commit that
introduced it is in the merge base, does not apply when it is in neither
the merge base nor the head and the review cutoff precedes it, and is
transitional otherwise. `rule_applicability` computes this, but no scoring
command calls it yet, so `not_applicable` labels are entered by hand.

### Evidence and label sources

`provenance.py` records both. An evidence reference names its kind, what
it points at, and the commit or the time it was read; a reference read
after the case's cutoff, or pinned to a commit other than the case's base,
head or merge base, is reported as unavailable to a historical review. A
report finding may carry `evidence_refs`; a finding without them is
`not_recorded`. A label may list several sources (a review comment, a
person's adjudication, a reviewer run), and the private benchmark's
`human:`, `comment:` and `reviewer:<version>/<run id>` notation converts
both ways for those three. Any other source, such as an AI-assisted
adjudication or a multi-agent review, is refused rather than written as
`human:`, which would read it back as an independent person's decision.
A label whose only source is the evaluated run itself is named,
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
  --split held_out [--duplicates groups.json] --output-directory ablation-out
```

The manifest records the dataset and label fingerprints, protocol, view, reviewer commit, model settings without endpoint or key, and the skill, memory and tool definitions hashed apart, because the prompt version hashes them together. The arm's owner adds the memory version, the pull requests the memory was built from and a seed when the model supports one; a misspelled field is refused. Its `labels_sha256` is the manifest's own hash of the labels, not the `labels_sha256` that `replay_cases.manifest.json`, `baseline.json`, `views.json` and `gate.json` record: the two have one name but are computed differently, and the manifest's also changes when the labels of a case are listed in another order. Each is compared only with its own kind, `ablation` the manifest's and the gate the dataset's, so never copy one into the other's place. Arms on different labels, protocol, view or cases are refused, and so is a manifest whose labels or dataset are not those of `--cases`, or whose run is not the run directory given (a run scored on another dataset is rescored with these cases first). An ablation is scored in `model_only`, the default, or in `legacy`. `experiment-manifest` does not offer `audit_only`, and `ablation` refuses a manifest that names it: the audit is judged by labels of its own rules, with `views --audit-labels`. Any other difference the candidate did not declare is listed as a confound, so an arm that also changed the base prompt is not presented as a single-variable change. A component git could not read for an arm (no `--repository`, or its commit is not in the local clone) is shown as `unavailable`, never as unchanged, and so is the tool list read from it; tool names given as module constants, such as `submit_findings`, are listed. The manifest also carries the run's `reviewer_dirty_files`, and the comparison warns about an arm that ran with uncommitted reviewer files.

The comparison pairs the cases both arms completed and the view scored in both. A case the view excludes in one arm only, such as a case with a finding of unknown source in `model_only`, is left out of both arms and listed for that arm in `excluded_cases` and the notes, so both arms are scored on the same cases. That does not keep the comparison from moving: a case the candidate did worse on, left out because the view excluded it in the candidate's arm, no longer counts against the candidate, and one it did better on no longer counts for it, so read the excluded cases before the difference: the note that names such a case says what the other arm caught there, for example `b (baseline caught 1 of 1)`; each arm reports `excluded_case_count` and `excluded_by_reason`. The comparison reports, per arm, precision, recall, F1, false positives per case, completion and failure reasons over every case of the split, latency, requests, tool calls, tokens and cost when the run recorded them (`not_recorded` otherwise), and the cases that gained or lost a caught defect or false positives. `--duplicates` takes the duplicate groups `views` takes and applies them to both arms, so each arm's figures equal those `views` gives for its run on the paired cases; `merged_duplicate_count` says how many findings a confirmed group merged. `stale_match_decisions` lists, per arm, the decisions on its findings that name a label the case no longer scores, and the notes name each one: those findings count as false positives in that arm until a person decides them again, except a finding the view does not score, such as the audit's in `model_only`, which the notes name apart because it counts in none of the arm's figures. The comparison claims no significance: repeat each arm to estimate run-to-run noise. It also reports memory built from held-out pull requests and tool evidence read after a case's cutoff or from another revision as leakage, and lists apart the evidence references too incomplete to check (no commit, no capture time, no policy version). The memory check needs the arm's `memory_source_pull_requests`: when a manifest records none, the comparison says "Leakage not checked" for that arm, in `memory_leakage_check` and the notes of `comparison.json` and in `comparison.md`, never a passed check.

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

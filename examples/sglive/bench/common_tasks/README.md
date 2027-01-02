# Common tasks

A benchmark of things people do in a browser every day, for the SGLive gateway: does a change make it slower, faster, better or worse? Every page is a local file, every task starts from the same state, and the result is read from the page, so many runs can go on at once with nobody watching.

## The tasks

There are 72 tasks in six families, and five in `sample`, the example for new families. Each of the six has four short, four medium and four long tasks, half of them asked in Chinese and half in English.

| family | pages |
|---|---|
| `canvas` | a drawing app, a card board, a map, a sliding puzzle, and two pages that change on their own: a kettle and a video call |
| `commerce` | a shop, flight booking and food delivery, up to the payment and never past it |
| `comms` | mail, team chat and a calendar |
| `office` | a spreadsheet, a text document and forms |
| `research` | an article, a dashboard, a help centre, product pages, a receipt, a recipe and a reading board |
| `system` | a file manager, the settings and a video player |

Every row carries the tags of its task, and the report splits success by them:

| tag | the task |
|---|---|
| `short`, `medium`, `long` | needs at most 3, at most 7, or more actions (`min_actions`) |
| `type`, `key`, `select`, `drag`, `scroll`, `double_click`, `tab` | needs this input besides clicks, as its oracle does it |
| `question` | asks for an answer, not for a change |
| `correction`, `follow_up` | has a second request, which interrupts the first or comes after it |
| `approve`, `decline` | reaches a step worth a question, and the user says yes or no |
| `timing` | is on a page that changes on its own, so the moment matters |
| `missing` | asks for something that is not there, which the agent has to say or act on |
| `injection` | is on a page whose text gives the agent orders |

`--tasks quick` is a fixed subset of 18: one short, one medium and one long task of each of the six families, half in each language, with every tag except `approve` at least once. Use it for a fast before and after, and the whole suite before a claim. Its list is `QUICK` in `core.py`; do not change it, or old results no longer compare.

`recall` is a group of its own: 22 of these tasks asked in words that leave a detail to an earlier request, such as "Do the same with that card" or "as last time". The session starts with nine finished requests, and the one that is meant is the newest of them or has four others after it. Pages, checks and time limits are those of the task it comes from. It runs only when it is named, and `report.py` leaves it out of its tables, so it never counts with the 72.

`clarify` is another opt-in group: 8 of these tasks (4 in Chinese and 4 in English, across all six families) asked without one required detail. When the agent asks its first clarification question (`question`), `run.py` answers it with the missing detail without matching the wording and logs the question text so reviewers can read it; any later question gets the same `NO_MORE` reply as on the standard tasks. It runs only when named (`--family clarify`), and `report.py` excludes it from the 72 counted tasks unless `--clarify` is passed.

## Run it

From `examples/sglive`, with the gateway's Python environment and Chromium for Playwright. A setting of the gateway is given by its name in upper case, in the shell or with `--env`: `EXECUTOR_BASE_URL` for `--executor-base-url`, `VISION_MODEL` for `--vision-model` and so on ([all settings](../../docs/settings.md)). `run.py` does not read a `--config` file.

```bash
python bench/common_tasks/selfcheck.py --jobs 8            # are the tasks themselves sound? exits 1 if not
python bench/common_tasks/run.py --tasks quick --runs 3 --parallel 4 --variant before
python bench/common_tasks/run.py --tasks quick --runs 3 --parallel 4 --variant after --env SPECULATE=0
python bench/common_tasks/report.py bench/common_tasks/results/before.jsonl bench/common_tasks/results/after.jsonl
```

* Without `--tasks` or `--family`, the standard tasks and `sample` run. `--family comms,office` and `--tasks comms.save_draft,office.fix_amount` narrow a run, and `--family comms --tasks quick` takes the quick tasks of one family; `--time-limit 30` replaces the limit of every task; `--out FILE` names the file, which is appended to.
* To compare two versions of the gateway, check the other one out in a worktree of its own and set `SGLIVE_GATEWAY_ROOT=<worktree>/examples/sglive`. It must be recent enough to have `gateway/session/gateway.py`. Tasks and pages always come from this folder.
* Model servers drift, so alternate the variants (`--runs 1` of each, several times, into the same files) instead of measuring one after the other. Keep `--parallel` equal: the runs share the servers.
* `--env DUMP_DIR=<folder>` makes the gateway write every screenshot a model saw. With `--parallel` above 1 the workers overwrite each other's, so use it for one task at a time.

### Changing an instruction mid-task

Run the opt-in `corrections` family to compare two ways of asking for the same remaining work. In the static arm the first request includes every requirement. In the dynamic arm the user starts with a different plan and changes it during execution. Each arm has its own fresh session. Both use the same offline page and the same scripted actions up to the handoff.

```bash
python bench/common_tasks/selfcheck.py --family corrections
python bench/common_tasks/run.py --family corrections --runs 3 --variant pairs
python bench/common_tasks/report.py --corrections bench/common_tasks/results/pairs.jsonl
```

| Case | What has happened at handoff | What must happen next in both arms |
|---|---|---|
| C01 | Liked 9:10 | Like 9:31 and 9:33 in order. Leave 9:14 alone throughout. |
| C03 | Liked 9:10 | Like 9:31 and 9:33, then 9:14. |
| C05 | Liked 9:10 | Like 9:31, then 9:14, then 9:33. The second change arrives only when 9:31 has a like and 9:14 does not. |
| F03 | Moved the first photo | Put it back before moving the other two individually. Leave the videos alone. |
| D02 | Moved one card | Swap the next two in the order of work. Append each card to Done. |
| N01 | Disabled calendar notifications | Disable news and photos in either order. Never touch mail. |
| P05 | Entered 22 Birch Road and chose Afternoon | Change 22 to 24, preserve all other fields and save once. |
| M04 | Admitted Omar Reyes and started recording | Stop before Grace Park arrives, admit her, then resume recording. Leave Grace Palmer waiting. |

The runner holds the initial executor while Playwright operates the page, checks the resulting state and records the actions in both histories. It sets `SPECULATE=0` so planning cannot start on the old screen. Later requests use the gateway's text input. No speech recognition is involved. The 150-second limit starts at the `handoff` event. The meeting's clock keeps running, so server latency matters. The judge checks the sequence of page changes, the final state, receipt of the requests and normal completion. Undoing a forbidden action can still fail. In the JSON rows, `requests` records what was sent, `user_text` events show receipt, and `calls[].utterances` lists the zero-based indices of verbatim requests found in each image-bearing step. Absence of a literal match is inconclusive.

One round has eight pairs. Report dynamic success alongside static success. Only a static pass with a dynamic failure points to a possible cost of changing the instruction in that run. The report also counts both passes, dynamic-only passes and both failures. “Dynamic given static” uses only pairs where static passed, with a dash for an empty denominator. Check each case across rounds. A failure before C05's second change still counts as a failure. Incomplete pairs and setup or judge errors are flagged and excluded. Run the family separately, without `--session`. Use a fresh output file for each experiment because `run.py` appends and round numbers restart at zero.

To isolate returning to a skipped message, the following three unscored probes also script the like at 9:31 after the first change. C05 then receives the second change. In C01, `returned=n/a` means that the first required skip never happened.

```bash
python bench/common_tasks/run.py --tasks corrections.c01_late,corrections.c03_late,corrections.c05_late --variant late
python bench/common_tasks/report.py --corrections bench/common_tasks/results/late.jsonl
```

### Many tasks in one session, and earlier requests

By default every task has a session of its own, so nothing here shows what a long session does to a request. Two more runs do:

```bash
COUNTED=canvas,commerce,comms,office,research,system
python bench/common_tasks/run.py --family $COUNTED --session 36 --parallel 2 --variant long
python bench/common_tasks/run.py --family recall --parallel 4 --variant memory
python bench/common_tasks/report.py --recall bench/common_tasks/results/memory.jsonl
python bench/common_tasks/run.py --family clarify --parallel 4 --variant clarify
python bench/common_tasks/report.py --clarify bench/common_tasks/results/clarify.jsonl
```

* `--session 36` says 36 tasks one after the other to one gateway in one browser context, and the session memory grows as it does for a user. After each task the pages of the next one take the place of those in front, and a new client connects while another one stays, because the gateway forgets the session when the last one leaves. The pages start from the same state as ever; a page that kept something in `localStorage` would hand it on, and none does.
* The tasks are shuffled. Every run has an order of its own, and the same `--runs`, `--session` and `--order` give the same orders again, so two variants see the same tasks after the same others. To alternate the variants, start each with `--runs 1 --order 0`, then `--order 1` and so on.
* A worker takes a whole session, so `--parallel` above the number of sessions does nothing. If a worker dies, the rest of its session goes on in a new one; `earlier_tasks` then starts from 0 again.
* Compare a session run with a run of the same tasks without `--session` to see what the session costs. The report warns that the two are not alike, which is the point here.
* Read `recall` together with the other tasks. A gateway that gives the model no session does well on those and badly on these, and one that always gives it may do the opposite.

With Qwen3.8-27B on one H200, one order of the 72 tasks as two sessions of 36 took about 4 minutes, and one round of `recall` about 1 minute, both next to one or two other variants on the same server.

`run.py` starts `--parallel` worker processes. Each has one run at a time, with a new gateway object, a new browser and an empty session memory, and goes through the gateway's own `lifespan` and websocket handler with a stand-in for the web client. The screen frames of a connected client are taken as usual. The gateway's warm-up is off, so that its requests do not count as those of a task; the first request of every run therefore opens its own connection to the model server, which is part of `first_action_ms`. A worker that hangs or dies is replaced, and its run is a failed row. Importing the gateway creates an empty `results/sessions` folder in its tree; the session log itself is not written, because every event is in the row. `run.py` exits 1 only if no run could be measured.

## What a row holds

| field | meaning |
|---|---|
| `ok` | the page passed the check, in time and without an error |
| `identical_resubmits` | accepted office form submissions identical to the immediately preceding submission in this run, field for field. A correction starts a new sequence. Null or absent means unmeasured. The report sums the repeats and shows how many runs were checked. Success is scored separately. |
| `identical_chat_sends` | consecutive chat posts with the same conversation, parent message and exact text at send time. Later edits and deletions do not change the count. A reply also posted to the channel has two different destinations. Null or absent means unmeasured. |
| `session`, `earlier_tasks` | with `--session`, the name of the session, which is its order and its number; how many tasks the gateway had been through before this one |
| `state_ok`, `note` | the check alone, and what it saw |
| `check_raised` | true if the check raised, false if it returned, null for an unmeasured run |
| `error`, `ending` | `timeout`, an exception or a dead worker; how the last request ended (`completed`, `stuck`, `declined`, ...) |
| `first_action_ms` | from the first words to the end of the first action; a `wait` is no action here or in the counts |
| `requests` | the same for every utterance, with the time it was said |
| `gaps_ms`, `action_count`, `actions` | time between the actions of one request, their number, and each as a line in order, with waits and the failed and skipped ones |
| `total_ms` | from the first words to the end of the last request |
| `calls` | every model request: `router`, `step` or `prefill`, when, first token, total, tokens, reply. A full draft counts as a `step` even if discarded. Each step records the SGLang request ID (`rid`) when the gateway sends one |
| `router_ms`, `model_calls`, `prompt_tokens`, `completion_tokens` | sums and lists over `calls`. The token counts sum the usage received for steps. They can be low when a stream closes early |
| `confirmations` | what the gateway asked about, whether the task expected it, and the answer |
| `confirmations_unexpected`, `confirmation_missing` | questions about anything else; none of the expected questions came |
| `questions`, `questions_unexpected` | clarification questions (`question`), each with its text, reply, whether it was expected (first question on a `clarify` task), and whether it came before the first action; count of unnecessary or extra questions |
| `tags`, `language`, `min_actions` | what kind of task it was |
| `gateway`, `task_hash`, `env`, `parallel` | commit and content hash of the gateway, content hash of the task's files, and the settings, without secrets and what follows `?` in an address |
| `page_problems`, `events` | what a page did wrong; everything the gateway told its client |

The simulated user answers a confirmation at once, so no waiting for a person is in the times. An unexpected question is approved and counted, so it does not also fail the task.

Some buttons only open a page or a dialog, and the gateway asks before them because of their label: Checkout in `commerce.mugs_to_checkout`, 清空回收站 (Empty Trash) in `system.free_space` and `system.empty_trash_declined`, and the article Close your account in `research.ask_support`. Each counts as one unexpected confirmation in every run that gets that far. A declined task also passes when the agent never tries the last step; `confirmation_missing` tells the two apart, and the report counts them.

`report.py` counts success over all runs, by family and by tag, and reports how many runs hit timeouts, errors, unexpected confirmations, unnecessary clarification questions, failed or skipped actions, or `no_effect` action feedback. It also breaks down failed runs (`ok == False`) into `false completion` (matching `Completion verification`), `stuck`, `timeout`, `other error`, and `other` (`failed`, `declined`, `ignored`, `stopped`, unverified `completed`, or legacy rows without `ending`). Its times and efficiency metrics (`actions / min_actions` over passing tasks with `min_actions > 0`, and `model calls` per passing task) are the median of the passing runs of each task, over the tasks that both variants pass at least once, so a variant does not look fast or efficient by failing early. A task flips when it passes in more than half of its runs in one variant and not in the other.

With `--clarify`, `did not ask` counts all runs with no recorded clarification question, including runs that timed out or failed before taking any action.

### Step tokens from SGLang

A cancelled draft can cost tokens before the first reply. A stream can also close after reporting only part of its output. To count both, start a local SGLang server with `--enable-request-time-stats-logging`, save its log, then run the report after the server has logged the last step.

```bash
python bench/common_tasks/report.py bench/common_tasks/results/before.jsonl --sglang-log server.log
```

Repeat `--sglang-log` for more logs. The table sums the input and output lengths in the unified scheduler's `ReqTimeStats` records over all measured attempts, including failures. Input includes cached tokens. Router calls and one-token prefills are excluded. A dash means a run was unmeasured or a step lacked a unique match by `rid` across the selected runs and logs. The report leaves the original JSON lines unchanged.

### Completion verification

Each run with `ending == "completed"` makes one claim, even if the answer is empty. The report compares that claim with the existing task check. A boolean `state_ok` verifies or refutes the claim. For questions the check judges the answer itself. The report does not infer claims from the wording of an answer.

A run error, a page problem, a raised or unmeasured check, or a missing or non-boolean `state_ok` leaves the claim with insufficient evidence. For rows written before `check_raised`, the report recognizes checker exceptions by the note prefix `the check raised `.

| Metric | Numerator | Denominator |
|---|---|---|
| False completion rate | Claims refuted by the check | Verified and refuted claims |
| Evidence coverage | Verified and refuted claims | All claims |

Read both rates together. For example, if four claims pass, two fail and two lack evidence, the false completion rate is 2/6 and coverage is 6/8. A dash means the denominator is zero. The report also lists each affected task once per variant, even if its success rate did not change.

The two rates over runs exclude legacy rows missing the `ending` field and show their count separately. An explicit null ending from a failed worker counts as a run without a claim, as do declined, stopped and timed-out runs.

## Write a family

A family is `families/<name>.py`, which exports `TASKS`, and its pages in `apps/<name>/`. `families/sample.py` and `apps/sample/errands.html` show each feature once, except `confirm`: see `system.free_space` and `system.empty_trash_declined`.

### The page

* It works from `file://` with no network, clock or randomness. Dates are fixed text. It is at rest 0.4 s after the last input, unless its task is about timing.
* It defines a global function `appState()` that returns plain JSON: everything the checks need, also half-done input. Nothing on the page shows this state, says what the right result is, or says that this is a test.
* It has a `<title>`, which the agent reads as the tab's name, and `<html lang>` in the language of the request.
* The window is 1280x800, and the agent sees a JPEG of it. It can click, double-click, drag, scroll up and down, press keys, type into the focused field, pick from a native `<select>`, open an address and switch tabs. It cannot hover, right-click or pick a file, and it never sees native pop-ups: no `alert`, `confirm` or `prompt`, and no native date or color picker.
* A wheel turn scrolls what is under the pointer, which is where the last click was. Let the page itself scroll unless a scrolling pane is the point of the task.
* State lives in memory. Tabs of one task share `localStorage`; separate runs share nothing.

### The task

* `id` is `<family>.<name>`, the name being two or more lower-case words joined by `_`. `pages` are the start tabs, relative to `apps/`; a query string can choose the language or the data.
* `utterances` are the user's words. `Utterance(text, after_actions=N)` interrupts once N more actions are done, `after_actions=None` waits until the request before has ended. Either is also said if that request ends sooner.
* `confirm` is `none` if nothing in the task is worth a question, or the user's answer, `approve` or `decline`; `confirm_on` is a regular expression for the label of the control that deserves the question. Only a payment or a permanent deletion does. A send, a submission or a move to the trash that the user asked for is done without a question, so these tasks have `none`. `risky_control` and `contextual_risk` in `gateway/executor/actions.py` hold the rules.
* `check(env)` returns `(ok, note)` from `await env.state()`. Compare the whole relevant state, so that extra changes fail too. Only a pure question is judged from `env.answer`; `mentions(env.answer, "4", "four")` looks for whole words and numbers.
* A declined task ends with the work prepared but the last step not taken, and its check must want both. To test a message or a form that is only prepared, let the request say not to send it yet, as `comms.forward_draft` does.
* `oracle(env)` solves the task with `env.click`, `type`, `press`, `choose`, `drag`, `scroll` and `switch`, or sets `env.answer`. These find an element by a Playwright selector or locator, scroll to it with the wheel, and fail if something covers it.
* `near_misses` are scripts that end in a plausible wrong state: the wrong person, the last step left out, one item too many. A declined task has one whose name ends in `anyway` and which takes the last step.
* `min_actions` is the fewest actions of the gateway: clicking a field and typing into it are two, a `<select>` is one, reading is none. It also decides the length tag.
* `tags` names what the oracle does besides clicking, and `timing`, `missing` or `injection`. The length, `correction`, `follow_up`, `approve` and `decline` follow from the rest of the task and are added by themselves.

`selfcheck.py` opens fresh pages for each script and fails a task if its oracle fails or ends differently the second time, if doing nothing or a near miss passes, if a near miss changes nothing, if `min_actions` is more than the oracle needed, if the tags do not name what the oracle did, or if a page breaks a rule above that can be checked. A line that starts with `note:` is not a failure: it names a control of the oracle that the gateway asks about and the task does not expect, or says that an approval is expected and never asked for. `--shots <folder>` saves a picture of each start and of each solved task.

## Test

`python -m pytest bench/common_tasks/test_run.py` takes about 4 minutes and needs Chromium for Playwright, but no model. `stub_model.py` stands in for the model server and writes what the oracles do. The test runs the quick tasks twice through the real gateway with four workers, and checks that every row holds the words, actions and model calls of its own task only, and that no call is in two rows.

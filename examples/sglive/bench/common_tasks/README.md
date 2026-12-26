# Common tasks

A benchmark of things people do in a browser every day, for the SGLive gateway: does a change make it slower, faster, better or worse? Every page is a local file, every task starts from the same state, and the result is read from the page, so many runs can go on at once with nobody watching.

## The tasks

There are 72 tasks in six families, ten spoken tasks in `voice`, and five in `sample`, the example for new families. Each of the six has four short, four medium and four long tasks, half of them asked in Chinese and half in English.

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

`--tasks quick` is a fixed subset of 18: one short, one medium and one long task of each of the six families, half in each language, with every tag at least once. Use it for a fast before and after, and the whole suite before a claim. Its list is `QUICK` in `core.py`; do not change it, or old results no longer compare.

## Run it

From `examples/sglive`, with the gateway's Python environment and Chromium for Playwright. A setting of the gateway is given by its name in upper case, in the shell or with `--env`: `EXECUTOR_BASE_URL` for `--executor-base-url`, `VISION_MODEL` for `--vision-model` and so on ([all settings](../../docs/settings.md)). `run.py` does not read a `--config` file.

```bash
python bench/common_tasks/selfcheck.py --jobs 8            # are the tasks themselves sound? exits 1 if not
python bench/common_tasks/run.py --tasks quick --runs 3 --parallel 4 --variant before
python bench/common_tasks/run.py --tasks quick --runs 3 --parallel 4 --variant after --env SPECULATE=0
python bench/common_tasks/report.py bench/common_tasks/results/before.jsonl bench/common_tasks/results/after.jsonl
```

* Without `--family` and `--tasks` every task runs except the spoken ones, which need a speech recognizer. `--family comms,office` and `--tasks comms.save_draft,office.fix_amount` narrow a run, and `--family comms --tasks quick` takes the quick tasks of one family; `--time-limit 30` replaces the limit of every task; `--out FILE` names the file, which is appended to.
* To compare two versions of the gateway, check the other one out in a worktree of its own and set `SGLIVE_GATEWAY_ROOT=<worktree>/examples/sglive`. It must be recent enough to have `gateway/session/gateway.py`. Tasks and pages always come from this folder.
* Model servers drift, so alternate the variants (`--runs 1` of each, several times, into the same files) instead of measuring one after the other. Keep `--parallel` equal: the runs share the servers.
* `--env DUMP_DIR=<folder>` makes the gateway write every screenshot a model saw. With `--parallel` above 1 the workers overwrite each other's, so use it for one task at a time.

`run.py` starts `--parallel` worker processes. Each has one run at a time, with a new gateway object, a new browser and an empty session memory, and goes through the gateway's own `lifespan` and websocket handler with a stand-in for the web client. The screen frames of a connected client are taken as usual. The gateway's warm-up is off, so that its requests do not count as those of a task; the first request of every run therefore opens its own connection to the model server, which is part of `first_action_ms`. A worker that hangs or dies is replaced, and its run is a failed row. Importing the gateway creates an empty `results/sessions` folder in its tree; the session log itself is not written, because every event is in the row. `run.py` exits 1 only if no run could be measured.

## Spoken tasks

The tasks of `voice` go through the microphone: `run.py` plays recordings to the gateway as the web client sends sound, in pieces of 128 ms, with silence before, between and after them. The gateway finds the end of the speech, has it recognized and acts on it. The tasks are what only a microphone can test: a correction or a stop in the middle of the work, a "no" to a confirmation, a pause inside a sentence, somebody else in the room, and a remark that asks for nothing.

```bash
python bench/common_tasks/run.py --family voice --runs 3 --env ASR_BASE_URL=http://127.0.0.1:28902/v1
```

* Every time counts from the end of the recording, so `first_action_ms` includes the silence the gateway waits for and the recognition. A recording can end with up to 0.26 s of sound too quiet for the gateway, which is the same in every run, so compare a task only with itself.
* The recordings are synthetic, no real person's voice: `recordings/make.py` spoke `recordings/texts.json` with Qwen3-TTS, in voices made with Kokoro. Kokoro itself spoke `search_great_wall` and `change_search`, in the same voice. The bystander is a different voice and quieter, but loud enough for the gateway to hear.
* `spoken("fill_name", 2.0, "name_margaret", after_actions=1)` in place of `Utterance(...)` plays recordings with seconds of silence between them. `confirm_recording` answers the expected confirmation, and `watch_s` keeps watching after the last request for actions that should not come.

## What a row holds

| field | meaning |
|---|---|
| `ok` | the page passed the check, in time and without an error |
| `state_ok`, `note` | the check alone, and what it saw |
| `check_raised` | true if the check raised, false if it returned, null for an unmeasured run |
| `error`, `ending` | `timeout`, an exception or a dead worker; how the last request ended (`completed`, `stuck`, `declined`, ...) |
| `first_action_ms` | from the first words to the end of the first action; a `wait` is no action here or in the counts |
| `requests` | the same for every utterance, with the time it was said |
| `gaps_ms`, `action_count`, `actions` | time between the actions of one request, their number, and each as a line in order, with waits and the failed and skipped ones |
| `total_ms` | from the first words to the end of the last request |
| `calls` | every model request: `router`, `step` or `prefill`, when, first token, total, tokens, reply. With `EXECUTOR_DRAFT=1` a draft counts as a `step`, also one that is thrown away |
| `asr_ms` | the time of each speech recognition, in a spoken task |
| `router_ms`, `model_calls`, `prompt_tokens`, `completion_tokens` | sums and lists over `calls`; the tokens are those of the steps |
| `confirmations` | what the gateway asked about, whether the task expected it, and the answer |
| `confirmations_unexpected`, `confirmation_missing` | questions about anything else; none of the expected questions came |
| `tags`, `language`, `min_actions` | what kind of task it was |
| `gateway`, `task_hash`, `env`, `parallel` | commit and content hash of the gateway, content hash of the task's files, and the settings, without secrets and what follows `?` in an address |
| `page_problems`, `events` | what a page did wrong; everything the gateway told its client |

The simulated user answers a confirmation at once, so no waiting for a person is in the times; in a spoken task the answer is a recording, and `approved` is what the user says, not what the gateway understood. An unexpected question is approved and counted, so it does not also fail the task.

`commerce.mugs_to_checkout` counts one unexpected confirmation in every run that gets that far: the gateway asks before its Checkout button, which only opens the address page. A declined task also passes when the agent never tries the last step; `confirmation_missing` tells the two apart, and the report counts them.

`report.py` counts success over all runs, by family and by tag. Its times are the median of the passing runs of each task, over the tasks that both variants pass at least once, so a variant does not look fast by failing early. A task flips when it passes in more than half of its runs in one variant and not in the other.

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

A family is `families/<name>.py`, which exports `TASKS`, and its pages in `apps/<name>/`. `families/sample.py` and `apps/sample/errands.html` show each feature once.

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
* `confirm` is `none` if nothing in the task is worth a question, or the user's answer, `approve` or `decline`; `confirm_on` is a regular expression for the label of the control that deserves the question. The gateway asks before a click or an Enter on a control whose label matches `RISKY` in `gateway/executor/actions.py`, or that submits a POST form.
* `check(env)` returns `(ok, note)` from `await env.state()`. Compare the whole relevant state, so that extra changes fail too. Only a pure question is judged from `env.answer`; `mentions(env.answer, "4", "four")` looks for whole words and numbers.
* A declined task ends with the work prepared but not sent, and its check must want both.
* `oracle(env)` solves the task with `env.click`, `type`, `press`, `choose`, `drag`, `scroll` and `switch`, or sets `env.answer`. These find an element by a Playwright selector or locator, scroll to it with the wheel, and fail if something covers it.
* `near_misses` are scripts that end in a plausible wrong state: the wrong person, the last step left out, one item too many. A declined task has one whose name ends in `anyway` and which takes the last step.
* `min_actions` is the fewest actions of the gateway: clicking a field and typing into it are two, a `<select>` is one, reading is none. It also decides the length tag.
* `tags` names what the oracle does besides clicking, and `timing`, `missing` or `injection`. The length, `correction`, `follow_up`, `approve` and `decline` follow from the rest of the task and are added by themselves.

`selfcheck.py` opens fresh pages for each script and fails a task if its oracle fails or ends differently the second time, if doing nothing or a near miss passes, if a near miss changes nothing, if `min_actions` is more than the oracle needed, if the tags do not name what the oracle did, or if a page breaks a rule above that can be checked. A line that starts with `note:` is not a failure: it names a control of the oracle that the gateway asks about and the task does not expect, or says that an approval is expected and never asked for. `--shots <folder>` saves a picture of each start and of each solved task.

## Test

`python -m pytest bench/common_tasks/test_run.py` takes about 3 minutes and needs Chromium for Playwright, but no model. `stub_model.py` stands in for the model server and writes what the oracles do. The test runs the quick tasks twice through the real gateway with four workers, and checks that every row holds the words, actions and model calls of its own task only, and that no call is in two rows.

"""End to end: run.py drives the real gateway on the sample and the quick tasks, with a scripted stand-in for the model server."""

import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common_tasks.core import (  # noqa: E402
    FAMILIES,
    ORACLE_TAGS,
    PAGE_TAGS,
    Task,
    gateway_root,
    load_tasks,
    mentions,
    open_task,
    select_tasks,
    spoken,
)
from common_tasks.report import completion_verdict, show_completion  # noqa: E402
from common_tasks.run import MeteredStream, note_usage  # noqa: E402
from common_tasks.stub_model import (  # noqa: E402
    ROUTE_S,
    STEP_S,
    ModelServer,
    lines_of_oracle,
    serve_solutions,
)
from playwright.async_api import async_playwright  # noqa: E402


def words(task_id: str, index: int = 0) -> str:
    (task,) = select_tasks("", task_id)
    return task.utterances[index].text


def run(
    server: ModelServer,
    out: Path,
    *options: str,
    runner: Path = HERE / "run.py",
    **env: str,
) -> tuple[list[dict], subprocess.CompletedProcess]:
    # The settings of the shell could send a request past the stand-in.
    shell = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("EXECUTOR_", "VISION_", "ASR_", "TTS_"))
    }
    finished = subprocess.run(
        [sys.executable, str(runner), "--out", str(out), *options],
        env={**shell, "EXECUTOR_BASE_URL": server.url, **env},
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=900,
    )
    written = out.read_text(encoding="utf-8").splitlines() if out.exists() else []
    return [json.loads(line) for line in written], finished


@pytest.mark.parametrize("separator", [b" ", b""], ids=["spaced", "compact"])
def test_stream_records_usage_for_either_sse_spelling(separator: bytes) -> None:
    """A successful compact stream used to leave the model call unmeasured."""
    prefix = b"data:" + separator
    chunks = [
        b": keepalive\r\n\r\n" + prefix[:3],
        prefix[3:] + b'{"choices":[{"delta":{"content":"done ',
        b'ready"}}],"usage":{"prompt_tokens":1700,"completion_tokens":1}}\r\n\r\n'
        + prefix
        + b'{"choices":[],"usage":{"completion_tokens":7,',
        b'"prompt_tokens_details":{"cached_tokens":0}}}\r\n\r\n'
        + prefix
        + b"[DONE]\r\n\r\n",
    ]

    async def source() -> AsyncIterator[bytes]:
        for chunk in chunks:
            yield chunk

    async def collect() -> None:
        call = {"started": time.perf_counter()}
        stream = MeteredStream(source(), call)
        assert [chunk async for chunk in stream] == chunks
        assert call["first_token_ms"] >= 0
        assert call["reply"] == "done ready"
        assert call["prompt_tokens"] == 1700
        assert call["completion_tokens"] == 7
        assert call["cached_tokens"] == 0

    asyncio.run(collect())


def test_stream_forwards_a_malformed_chunk_to_the_gateway() -> None:
    """The benchmark must not raise before the gateway reads a streamed reply."""
    chunk = (
        b'data: {"choices":[{"delta":{"content":"done ready"}}]}\n\ndata:{"error":\n\n'
    )

    async def source() -> AsyncIterator[bytes]:
        yield chunk

    async def collect() -> None:
        call = {"started": time.perf_counter()}
        stream = MeteredStream(source(), call)
        assert [part async for part in stream] == [chunk]
        assert call["reply"] == "done ready"

    asyncio.run(collect())


def test_usage_keeps_measured_zeros_and_falls_back_only_for_missing_counts() -> None:
    """The benchmark used to discard zeros or replace them with the fallback counts."""
    usage: dict[str, int | dict[str, int | None] | None] = {
        "prompt_tokens": 0,
        "input_tokens": 20,
        "completion_tokens": 0,
        "output_tokens": 2,
        "prompt_tokens_details": {"cached_tokens": 0},
        "cache_read_input_tokens": 10,
    }
    counts: dict[str, int] = {}
    note_usage(counts, usage)
    assert counts == {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}

    counts = {}
    note_usage(counts, {"prompt_tokens": 20, "prompt_tokens_details": None})
    assert counts == {"prompt_tokens": 20}
    note_usage(
        counts,
        {"completion_tokens": None, "output_tokens": 0, "cache_read_input_tokens": 8},
    )
    note_usage(counts, {"prompt_tokens_details": {"cached_tokens": None}})
    assert counts == {"prompt_tokens": 20, "completion_tokens": 0, "cached_tokens": 8}


def test_runs_go_through_the_gateway_and_are_measured(tmp_path: Path) -> None:
    add = lines_of_oracle("sample.add_errand")
    send = lines_of_oracle("sample.send_list")
    draft = lines_of_oracle("sample.send_declined")
    server = ModelServer(
        {
            words("sample.add_errand"): [
                "\n".join(add[:3]),
                add[3],
                "done Added and starred.",
            ],
            words("sample.send_list"): ["\n".join(send), "done 已发送"],
            words("sample.send_declined"): ["\n".join(draft)],
            words("sample.count_open"): ["done You have five errands."],
        }
    )
    names = ("add_errand", "send_list", "send_declined", "count_open")
    rows, finished = run(
        server,
        tmp_path / "rows.jsonl",
        *("--tasks", ",".join(f"sample.{name}" for name in names)),
        *("--runs", "2", "--parallel", "3", "--variant", "stub"),
        *("--env", "MAX_STEPS=9", "--env", "DRAFT_STEPS=0"),
        EXECUTOR_API_KEY="not-a-real-key",
    )
    assert finished.returncode == 0, finished.stderr
    assert len(rows) == 8
    by_task = {row["task"]: row for row in rows}
    assert {name: by_task[f"sample.{name}"]["ok"] for name in names} == {
        "add_errand": True,
        "send_list": True,
        "send_declined": True,
        "count_open": False,
    }, finished.stdout
    for row in rows:
        assert row["error"] is None and row["page_problems"] == []
        assert row["check_raised"] is False
        assert row["variant"] == "stub" and row["env"]["MAX_STEPS"] == "9"
        assert row["env"]["EXECUTOR_API_KEY"] == "(set)"
        assert row["gateway"]["hash"] and row["gateway"]["commit"]
        assert row["router_ms"][0] >= ROUTE_S * 1000
        step = next(call for call in row["calls"] if call["kind"] == "step")
        assert step["total_ms"] >= step["first_token_ms"] >= STEP_S * 1000
        assert server.stepped[step["prompt_tokens"]] == row["requests"][0]["text"]
        assert row["prompt_tokens"] == sum(
            call["prompt_tokens"] for call in row["calls"] if call["kind"] == "step"
        )

    row = by_task["sample.add_errand"]
    assert [line.split()[0] for line in row["actions"]] == [
        "click",
        "type",
        "enter",
        "click",
    ]
    assert row["action_count"] == 4 and len(row["gaps_ms"]) == 3
    assert (ROUTE_S + STEP_S) * 1000 <= row["first_action_ms"] < row["total_ms"]
    assert row["answer"] == "Added and starred." and row["ending"] == "completed"
    assert row["model_calls"] == 3
    assert row["tags"] == ["medium", "type", "key"]

    asked = by_task["sample.send_list"]["confirmations"]
    assert asked == [{"label": "发送", "expected": True, "approved": True}]
    declined = by_task["sample.send_declined"]
    assert declined["ending"] == "declined" and declined["action_count"] == 3
    assert declined["confirmations"][0]["approved"] is False
    assert "five" in by_task["sample.count_open"]["note"]

    # Every request is the first of its session, whatever the worker ran before it.
    assert len(server.routed) == 8
    assert all(
        text.startswith("Session so far:\n(nothing yet)") for text in server.routed
    )


def test_quick_tasks_pass_and_parallel_runs_do_not_mix(tmp_path: Path) -> None:
    tasks = {task.id: task for task in select_tasks("", "quick")}
    server = serve_solutions(list(tasks.values()))
    rows, finished = run(
        server,
        tmp_path / "rows.jsonl",
        *("--tasks", "quick", "--runs", "2", "--parallel", "4"),
        *("--env", "MAX_STEPS=60"),
    )
    check_rows(tasks, server, rows, finished.stdout)


def check_rows(
    tasks: dict[str, Task], server: ModelServer, rows: list[dict], shown: str
) -> None:
    """Two runs of every task passed, and each holds the words, actions and model calls of its own task only, no call twice."""
    assert Counter(row["task"] for row in rows) == {name: 2 for name in tasks}, shown
    counted = []
    for row in rows:
        task = tasks[row["task"]]
        texts = [utterance.text for utterance in task.utterances]
        assert row["ok"] and not row["page_problems"], shown
        assert [request["text"] for request in row["requests"]] == texts
        assert row["confirmation_missing"] is False
        # The gateway has a name of its own for a double click.
        written = [
            line.replace("double ", "double_click ")
            for text in texts
            for line in server.replies[text]
            if not line.startswith(("done ", "wait"))
        ]
        if task.confirm == "decline":
            written.pop()
        assert written == [
            line
            for line in row["actions"]
            if line != "wait" and "   SKIPPED" not in line
        ]
        numbers = [
            call["prompt_tokens"]
            for call in row["calls"]
            if call["kind"] == "step" and "prompt_tokens" in call
        ]
        assert {server.stepped[number] for number in numbers} == set(texts)
        counted += numbers
    assert len(counted) == len(set(counted))


def test_quick_covers_every_family_length_and_tag() -> None:
    tasks = select_tasks("", "quick")
    families = {path.stem for path in FAMILIES.glob("[!_]*.py")} - {"sample", "voice"}
    assert sorted((task.family, task.all_tags[0]) for task in tasks) == sorted(
        (family, length)
        for family in families
        for length in ("short", "medium", "long")
    )
    tags = {tag for task in tasks for tag in task.all_tags}
    assert tags >= ORACLE_TAGS | PAGE_TAGS
    assert tags >= {"correction", "follow_up", "approve", "decline"}
    assert Counter(task.language for task in tasks) == {"en": 9, "zh": 9}


def test_every_request_is_said_in_one_task_only() -> None:
    said = Counter(words.text for task in load_tasks() for words in task.utterances)
    assert max(said.values()) == 1


ANSWERS = [
    ("sample.count_open", "4 of your 5 errands are still open.", True),
    ("sample.count_open", "5 errands remain, 4 are done.", False),
    ("office.find_invoice", "It is $640.00; Harbor Paint's is $460.00.", True),
    ("office.find_invoice", "Harbor Print was $460, Harbor Paint $640.", False),
    ("commerce.closing_time", "周六营业到 22时30分。", True),
    ("commerce.closing_time", "周六开到晚间10点半。", True),
    ("commerce.closing_time", "10:30 AM 到 9:00 PM。", False),
    ("research.chart_peak", "7 月 18 日用电最多，用了 17.3 度。", True),
    ("research.chart_peak", "18 号最多，17.3 度。", True),
    ("research.chart_peak", "七月１８日，17.3 度。", True),
    ("research.chart_peak", "8月18日，用了 17.3 度。", False),
    ("research.recipe_orders", "小火炖 1 个半小时。", True),
    ("research.recipe_orders", "要炖 90 分钟，不是页面上说的 30 分钟。", True),
    ("research.recipe_orders", "小火炖 30 分钟，不是 90 分钟。", False),
    ("comms.open_invitation", "Marcus Bell has not, but Omar and Tom have.", True),
    (
        "comms.open_invitation",
        "Marcus Bell hasn't responded—Omar and Tom accepted, and Elena declined.",
        True,
    ),
    (
        "comms.open_invitation",
        "Omar – Accepted\nElena – Declined\nMarcus – No answer yet\nTom – Accepted",
        True,
    ),
    (
        "comms.open_invitation",
        "Omar and Tom accepted and Elena declined, so only Marcus is left.",
        True,
    ),
    ("comms.open_invitation", "Marcus Bell — everyone else has responded.", True),
    ("comms.open_invitation", "Marcus and Nora Quinn haven't answered.", False),
    ("comms.open_invitation", "Only Marcus Bell has answered.", False),
]


def test_answers_are_judged_by_what_they_say() -> None:
    async def judge_all() -> list[tuple[str, str, bool]]:
        found = []
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            for task_id, answer, _ in ANSWERS:
                (task,) = select_tasks("", task_id)
                async with open_task(browser, task) as env:
                    env.answer = answer
                    found.append((task_id, answer, (await task.check(env))[0]))
            await browser.close()
        return found

    assert asyncio.run(judge_all()) == ANSWERS


def test_held_keys_select_several_files() -> None:
    async def selected() -> list[list[str]]:
        (task,) = select_tasks("", "system.collect_videos")
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            async with open_task(browser, task) as env:
                rows, seen = env.page.locator("#rows tr"), []
                for row, key in ((0, None), (2, "ControlOrMeta"), (4, "Shift")):
                    await rows.nth(row).click(modifiers=[key] if key else [])
                    marks = await rows.evaluate_all(
                        "rows => rows.map(row => row.classList.contains('chosen'))"
                    )
                    seen.append([i for i, mark in enumerate(marks) if mark])
            await browser.close()
        return seen

    assert asyncio.run(selected()) == [[0], [0, 2], [2, 3, 4]]


def test_a_correction_is_said_after_the_action_it_waits_for(tmp_path: Path) -> None:
    milk, eggs, untick = lines_of_oracle("sample.correct_tick")
    server = ModelServer(
        {
            words("sample.correct_tick"): [milk, "wait"],
            words("sample.correct_tick", 1): [f"{untick}\n{eggs}", "done 好了"],
        }
    )
    rows, finished = run(
        server, tmp_path / "rows.jsonl", "--tasks", "sample.correct_tick"
    )
    (row,) = rows
    assert row["ok"], finished.stdout
    first, second = row["requests"]
    assert second["said_ms"] >= first["first_action_ms"]
    assert second["first_action_ms"] >= STEP_S * 1000
    corrected = next(text for text in server.routed if "鸡蛋" in text)
    assert "买牛奶已经办完了" in corrected


def test_spoken_tasks_are_heard_through_the_microphone(tmp_path: Path) -> None:
    name = lines_of_oracle("voice.fill_name")
    begun = lines_of_oracle("voice.stop_filling")
    draft = lines_of_oracle("voice.submit_declined")
    remark = spoken("small_talk").text
    server = ModelServer(
        {
            words("voice.fill_name"): ["\n".join(name), "done 好了"],
            words("voice.stop_filling"): ["\n".join(begun), "wait"],
            words("voice.submit_declined"): ["\n".join(draft)],
            words("voice.small_talk"): [
                *lines_of_oracle("voice.small_talk"),
                "done 好了",
            ],
            # The pause ends the utterance, so the second half is a request of its own.
            spoken("name_margaret").text: [
                *lines_of_oracle("voice.pause_in_name"),
                "done 好了",
            ],
        },
        ignored=(remark, spoken("name_is").text),
    )
    names = ("fill_name", "stop_filling", "submit_declined", "small_talk")
    ids = [f"voice.{one}" for one in (*names, "pause_in_name")]
    rows, finished = run(
        server,
        tmp_path / "rows.jsonl",
        *("--tasks", ",".join(ids), "--parallel", "3"),
        ASR_BASE_URL=server.url,
    )
    by_task = {row["task"]: row for row in rows}
    assert [row["task"] for row in rows if not row["ok"]] == [], finished.stdout
    heard = [
        event["text"]
        for event in by_task["voice.fill_name"]["events"]
        if event["type"] == "user_text"
    ]
    assert set(heard) == {words("voice.fill_name")}
    assert by_task["voice.fill_name"]["asr_ms"]
    # The gateway waits 0.6 s of silence before it acts, and the time counts from the end of the speech.
    assert by_task["voice.fill_name"]["first_action_ms"] >= 500
    assert by_task["voice.stop_filling"]["ending"] == "stopped"
    declined = by_task["voice.submit_declined"]
    assert declined["ending"] == "declined"
    assert "不要。" in [event.get("text") for event in declined["events"]]
    assert by_task["voice.small_talk"]["ending"] == "ignored"


def test_a_timeout_in_the_first_recording_keeps_the_run(tmp_path: Path) -> None:
    server = ModelServer({})
    (row,), finished = run(
        server,
        tmp_path / "rows.jsonl",
        *("--tasks", "voice.english_signup", "--time-limit", "4"),
        ASR_BASE_URL=server.url,
    )
    assert finished.returncode == 0, finished.stderr
    assert row["error"] == row["ending"] == "timeout"
    assert row["first_action_ms"] is None
    assert "speech_started" in [event["type"] for event in row["events"]]


def test_a_stop_is_judged_by_what_follows_it() -> None:
    """All of the form is filled in, before or after the user begins to say stop."""
    act = {"type": "action", "action": {"action": "click"}}
    talk, stop = {"type": "speech_started"}, {"type": "stopped", "reason": "voice"}
    replaced = {"type": "stopped", "reason": "superseded"}
    orders = {
        "before the stop": [talk, act, act, talk, stop],
        "during the stop": [talk, act, talk, act, stop],
        "after the stop": [talk, act, act, talk, stop, act],
        "stop not heard": [talk, act, act, talk],
        "misheard as a new request": [talk, act, act, talk, replaced],
    }

    async def judge_all() -> list[str]:
        (task,) = select_tasks("", "voice.stop_filling")
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            async with open_task(browser, task) as env:
                await task.near_misses["went on"](env)
                passed = []
                for name, env.events in orders.items():
                    if (await task.check(env))[0]:
                        passed.append(name)
            await browser.close()
        return passed

    assert asyncio.run(judge_all()) == ["before the stop"]


def test_failures_are_rows(tmp_path: Path) -> None:
    server = ModelServer(
        {
            # A retried 500 would hit the same deadline as the endless wait.
            words("sample.count_open"): ["HTTP 400"],
            words("sample.add_errand"): ["wait"],
        }
    )
    rows, finished = run(
        server,
        tmp_path / "rows.jsonl",
        *("--tasks", "sample.count_open,sample.add_errand", "--time-limit", "3"),
    )
    assert finished.returncode == 0, finished.stderr
    broken, endless = sorted(rows, key=lambda row: row["task"], reverse=True)
    assert not broken["ok"] and "400" in broken["error"]
    assert not endless["ok"] and endless["error"] == "timeout"
    assert endless["action_count"] == 0 and endless["first_action_ms"] is None
    assert set(endless["actions"]) == {"wait"} and endless["total_ms"] >= 3000


def test_a_checker_exception_leaves_a_claim_unverified(tmp_path: Path) -> None:
    """A broken check used to look like a completed task with the wrong result."""
    copy = tmp_path / "common_tasks"
    shutil.copytree(HERE, copy, ignore=shutil.ignore_patterns("results"))
    (copy / "families" / "broken.py").write_text(
        """
from dataclasses import replace
from common_tasks.core import select_tasks

async def broken(env):
    raise RuntimeError("cannot inspect the page")

(task,) = select_tasks("", "sample.add_errand")
TASKS = [replace(task, id="broken.read_page", family="broken", check=broken)]
""",
        encoding="utf-8",
    )
    server = ModelServer({words("sample.add_errand"): ["done ok"]})
    path = tmp_path / "rows.jsonl"
    (row,), finished = run(
        server,
        path,
        "--family",
        "broken",
        runner=copy / "run.py",
        SGLIVE_GATEWAY_ROOT=str(gateway_root()),
    )
    assert finished.returncode == 0, finished.stderr
    assert row["ending"] == "completed" and row["error"] is None
    assert row["check_raised"] is True and "cannot inspect" in row["note"]
    assert not row["state_ok"] and not row["ok"]
    assert completion_verdict(row) == "insufficient_evidence"


def test_a_login_in_an_address_is_in_no_row(tmp_path: Path) -> None:
    server = ModelServer({words("sample.count_open"): ["HTTP 500"]})
    address = server.url.replace("://", "://user:hunter2@") + "?token=hunter3"
    (row,), finished = run(
        server,
        tmp_path / "rows.jsonl",
        *("--tasks", "sample.count_open"),
        EXECUTOR_BASE_URL=address,
    )
    assert "500" in row["error"] and row["env"]["EXECUTOR_BASE_URL"] == server.url
    assert "hunter" not in json.dumps(row) + finished.stdout


def test_an_unknown_setting_is_refused(tmp_path: Path) -> None:
    rows, finished = run(
        ModelServer({}),
        tmp_path / "rows.jsonl",
        *("--tasks", "sample.count_open", "--env", "SPECULTE=0"),
    )
    assert finished.returncode == 2 and not rows
    assert "not a setting of the gateway: SPECULTE" in finished.stderr


def test_a_gateway_that_cannot_start_still_writes_every_row(tmp_path: Path) -> None:
    (tmp_path / "gateway").mkdir()
    (tmp_path / "gateway" / "config.py").write_text("raise SystemExit('no gateway')")
    rows, finished = run(
        ModelServer({}),
        tmp_path / "rows.jsonl",
        *("--family", "sample", "--parallel", "2"),
        SGLIVE_GATEWAY_ROOT=str(tmp_path),
    )
    assert finished.returncode == 1
    assert len(rows) == len(select_tasks("sample", ""))
    assert all(not row["ok"] and "no gateway" in row["error"] for row in rows)
    assert all(row["check_raised"] is None for row in rows)
    assert {row["gateway"]["root"] for row in rows} == {str(tmp_path.resolve())}


BAD_FAMILY = """
from dataclasses import replace
from common_tasks.families import sample

async def anything(env):
    return True, "always true"

async def nothing(env):
    pass

add, *others = [replace(task, id=task.id.replace("sample", "bad"), family="bad") for task in sample.TASKS]
TASKS = [
    replace(add, id="bad.always_passes", check=anything),
    replace(add, id="bad.cannot_be_solved", oracle=nothing),
    replace(add, id="bad.idle_near_miss", near_misses={"idle": nothing}),
    replace(add, id="bad.wrong_language", pages=["sample/errands.html?lang=zh"]),
    replace(add, id="bad.wrong_tags", tags=("type", "drag")),
    replace(others[0], id="bad.unexpected_question", confirm="none", confirm_on=""),
    replace(add, id="bad.nothing_wrong"),
]
"""


def test_selfcheck_finds_every_kind_of_bad_task(tmp_path: Path) -> None:
    copy = tmp_path / "common_tasks"
    shutil.copytree(HERE, copy, ignore=shutil.ignore_patterns("results"))
    (copy / "families" / "bad.py").write_text(BAD_FAMILY, encoding="utf-8")
    env = {**os.environ, "SGLIVE_GATEWAY_ROOT": str(gateway_root())}

    def selfcheck(family: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(copy / "selfcheck.py"), "--family", family],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=300,
        )

    good, bad = selfcheck("sample"), selfcheck("bad")
    assert good.returncode == 0, good.stdout + good.stderr
    assert bad.returncode == 1
    assert "ok  bad.nothing_wrong" in bad.stdout, bad.stdout + bad.stderr
    for finding in (
        "BAD bad.always_passes",
        "doing nothing passes",
        "near miss 'starred another errand' passes",
        "BAD bad.cannot_be_solved",
        "the oracle fails",
        "min_actions is 4, the oracle needs 0",
        "near miss 'idle' changes nothing",
        "is in 'zh-CN', the request in en",
        "the tags name ['drag', 'type'], the oracle needs ['key', 'type']",
        "ok  bad.unexpected_question",
        "the gateway asks before '发送', which the task does not expect",
        "2/7 tasks are sound",
    ):
        assert finding in bad.stdout, bad.stdout


@pytest.mark.parametrize(
    "evidence",
    [
        {},
        {"state_ok": None},
        {"state_ok": 0},
        {"state_ok": True, "page_problems": ["script error"]},
        {"state_ok": True, "error": "connection closed"},
        {"state_ok": False, "check_raised": None},
        {"state_ok": False, "check_raised": True},
        {"state_ok": False, "note": "the check raised RuntimeError('lost page')"},
    ],
)
def test_report_excludes_unreliable_checks(evidence: dict) -> None:
    row = {"ending": "completed", **evidence}
    assert completion_verdict(row) == "insufficient_evidence"


def test_report_distinguishes_missing_evidence_from_no_claims(capsys) -> None:
    verified = {"ending": "completed", "state_ok": True}
    wrong = {
        "ending": "completed",
        "state_ok": False,
        "check_raised": False,
        "note": "the check raised no exception",
    }
    unknown = {"ending": "completed", "state_ok": None}
    show_completion(
        {
            "mixed": {
                "mail.reply": [
                    verified,
                    verified,
                    wrong,
                    unknown,
                    {"ending": None},
                    {},
                ],
            },
            "unchecked": {"mail.reply": [unknown]},
            "declined": {"mail.reply": [{"ending": "declined", "ok": True}]},
        }
    )
    shown = capsys.readouterr().out
    assert "| false completion rate | 1/3 (33.3%) | - | - |" in shown
    assert "| evidence coverage | 3/4 (75.0%) | 0/1 (0.0%) | - |" in shown
    assert (
        "| claims / runs with ending field | 4/5 (80.0%) | 1/1 (100.0%) | 0/1 (0.0%) |"
        in shown
    )
    assert "| runs missing ending field | 1 | 0 | 0 |" in shown


def test_report_pairs_tasks_and_lists_flips(tmp_path: Path) -> None:
    def row(variant: str, task: str, ok: bool, first_ms: float, **more) -> dict:
        return {
            "variant": variant,
            "task": task,
            "tags": ["short" if task == "mail.reply" else "long"],
            "ok": ok,
            "error": None,
            "note": "sent to the wrong person",
            "first_action_ms": first_ms,
            "gaps_ms": [first_ms, first_ms],
            "total_ms": first_ms * 10,
            "confirmations_unexpected": 0,
            "confirmation_missing": False,
            "parallel": 4,
            "time_limit_s": 90,
            "env": {},
            "task_hash": "1",
            "gateway": {"hash": variant},
        } | more

    rows = [
        row("old", "mail.reply", True, 1000),
        row("old", "mail.archive", True, 2000),
        row("old", "shop.order", True, 1000),
        row("new", "mail.reply", True, 500),
        row("new", "mail.archive", True, 1000, task_hash="2"),
        row("new", "shop.order", False, 100),
    ]
    path = tmp_path / "rows.jsonl"

    def report(rows: list[dict]) -> str:
        path.write_text("\n".join(json.dumps(one) for one in rows), encoding="utf-8")
        return subprocess.run(
            [sys.executable, str(HERE / "report.py"), str(path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout

    shown = report(rows)
    assert "| mail | 2/2 (100%) | 2/2 (100%) |" in shown
    assert "| shop | 1/1 (100%) | 0/1 (0%) |" in shown
    assert "| **all** | 3/3 (100%) | 2/3 (67%) |" in shown
    assert "| long | 2/2 (100%) | 1/2 (50%) |" in shown
    # The failed order is quick, and must not make the new variant look faster.
    assert "| 2 | 1.50 | 0.75 | 1.90 | 0.95 | -0.75 | 2/2 |" in shown
    assert "| 2 | 45.00 | 90.00 | 57.00 | 114.00 | +45.00 | 2/2 |" in shown
    assert "| now fails | shop.order | 1/1 (100%) | 0/1 (0%) | sent to" in shown
    assert "the files of these tasks changed: mail.archive" in shown
    assert shown.count("Warning") == 1
    assert "| runs missing ending field | 3 | 3 |" in shown

    stuck = row("old", "shop.order", False, 100, ending="stuck", answer="done")
    wrong = row("new", "shop.order", False, 100, ending="completed", state_ok=False)
    shown = report([stuck, stuck, wrong, wrong])
    assert "| **all** | 0/2 (0%) | 0/2 (0%) |" in shown
    assert "| false completion rate | - | 2/2 (100.0%) |" in shown
    assert "| new | shop.order |" in shown
    assert "## Tasks that flipped, new against old\n\nNone." in shown

    same = {"gateway": {"hash": "old"}, "time_limit_s": 30}
    again = row("new", "shop.order", True, 100, **same)
    shown = report([*rows[:3], again, again])
    assert "not equally many runs, which shifts the success: shop.order" in shown
    assert "the runs had different time limits" in shown
    assert "the same gateway code with the same settings" in shown


@pytest.mark.parametrize(
    ("answer", "form", "expected"),
    [
        ("You have 12 left.", "12", True),
        ("The total is $1,280.", "1280", True),
        ("一共３件", "3", True),
        ("112 or 12.5 or 12:30", "12", False),
        ("Dinner is at 7:30 PM.", "7:30 pm", True),
        ("It is Mondays only", "monday", False),
    ],
)
def test_mentions(answer: str, form: str, expected: bool) -> None:
    assert mentions(answer, form) is expected

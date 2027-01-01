"""End to end: run.py drives the real gateway on the sample and the quick tasks, with a scripted stand-in for the model server."""

import asyncio
import base64
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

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
)
from common_tasks.families import recall  # noqa: E402
from common_tasks.report import (  # noqa: E402
    completion_verdict,
    failure_kind,
    has_failed_or_skipped_action,
    has_no_effect_feedback,
    show_completion,
    show_efficiency,
    show_failures,
    show_step_tokens,
)
from common_tasks.run import (  # noqa: E402
    NO_MORE,
    UNMEASURED,
    Client,
    MeteredStream,
    action_lines,
    main,
    measured,
    note_usage,
    parse_arguments,
)
from common_tasks.session import CLARIFY, RECALL, plan, remember  # noqa: E402
from common_tasks.stub_model import (  # noqa: E402
    HISTORY_LINES,
    ROUTE_S,
    STEP_S,
    ModelServer,
    lines_of_oracle,
    serve_solutions,
    solve_all,
)
from common_tasks.trajectory import externalize_messages, write_trajectory  # noqa: E402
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
    free = lines_of_oracle("system.free_space")
    empty = lines_of_oracle("system.empty_trash_declined")
    server = ModelServer(
        {
            words("sample.add_errand"): [
                "\n".join(add[:3]),
                add[3],
                "done Added and starred.",
            ],
            words("sample.send_list"): ["\n".join(send), "done 已发送"],
            words("system.free_space"): [*free, "done 已清理"],
            words("system.empty_trash_declined"): empty,
            words("sample.count_open"): ["done You have five errands."],
        }
    )
    passes = {
        "sample.add_errand": True,
        "sample.send_list": True,
        "system.free_space": True,
        "system.empty_trash_declined": True,
        "sample.count_open": False,
    }
    rows, finished = run(
        server,
        tmp_path / "rows.jsonl",
        *("--tasks", ",".join(passes)),
        *("--runs", "2", "--parallel", "3", "--variant", "stub"),
        *("--env", "MAX_STEPS=20", "--env", "DRAFT_STEPS=0"),
        EXECUTOR_API_KEY="not-a-real-key",
    )
    assert finished.returncode == 0, finished.stderr
    assert len(rows) == 10
    by_task = {row["task"]: row for row in rows}
    assert {name: row["ok"] for name, row in by_task.items()} == passes, finished.stdout
    for row in rows:
        assert row["error"] is None and row["page_problems"] == []
        assert row["check_raised"] is False
        assert row["variant"] == "stub" and row["env"]["MAX_STEPS"] == "20"
        assert row["env"]["EXECUTOR_API_KEY"] == "(set)"
        assert row["gateway"]["hash"] and row["gateway"]["commit"]
        assert row["router_ms"][0] >= ROUTE_S * 1000
        step = next(call for call in row["calls"] if call["kind"] == "step")
        assert step["rid"] in {
            event["id"] for event in row["events"] if event["type"] == "model_call"
        }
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

    # Only what is lost for good is asked about, not a send or a move to the trash.
    assert by_task["sample.send_list"]["confirmations"] == []
    opens = {"label": "清空回收站", "expected": False, "approved": True}
    purge = {"label": "彻底删除", "expected": True, "approved": True}
    assert by_task["system.free_space"]["confirmations"] == [opens, purge]
    declined = by_task["system.empty_trash_declined"]
    assert declined["ending"] == "declined" and declined["action_count"] == 2
    assert declined["confirmations"] == [opens, purge | {"approved": False}]
    assert "five" in by_task["sample.count_open"]["note"]

    # Every request is the first of its session, whatever the worker ran before it.
    assert len(server.routed) == 10
    assert all(
        text.startswith("Session so far:\n(nothing yet)") for text in server.routed
    )


def test_streamed_text_updates_one_action_line() -> None:
    start = {
        "type": "action",
        "action_id": 1,
        "action": {"action": "type", "text": "a"},
    }
    more = {"type": "action_text", "action_id": 1}
    events = [
        (0, start),
        (1, more | {"action": {"action": "type", "text": "ab"}}),
        (2, more | {"action": {"action": "type", "text": "abc"}}),
    ]
    assert action_lines(events) == ["type abc"]
    assert start["action"]["text"] == "a"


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


def test_held_tab_switches_are_retried(tmp_path: Path) -> None:
    """A reminder pushed a key out of the history, so the stub could repeat earlier keys or skip the receipt tab."""
    key = "research.receipt_to_claim"
    keys = ["key Tab", "key Shift+Tab"] * (HISTORY_LINES // 2)
    actions = [*keys, "key Tab", *lines_of_oracle(key)]
    server = ModelServer({words(key): [*actions, "done ok"]})
    (row,), finished = run(
        server,
        tmp_path / "rows.jsonl",
        "--tasks",
        key,
        EXECUTOR_NOTES="1",
        MAX_STEPS="40",
    )
    assert row["ok"], finished.stdout
    assert row["actions"] == actions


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


def test_tasks_of_a_session_follow_one_another(tmp_path: Path) -> None:
    tasks = {task.id: task for task in select_tasks("sample", "")}
    server = serve_solutions(list(tasks.values()))
    rows, finished = run(
        server,
        tmp_path / "rows.jsonl",
        *("--family", "sample", "--session", "3", "--runs", "2", "--parallel", "2"),
    )
    check_rows(tasks, server, rows, finished.stdout)
    sessions = defaultdict(list)
    for row in rows:
        sessions[row["session"]].append(row["earlier_tasks"])
    whole, rest = [0, 1, 2], [0, 1]
    assert sessions == {"0.0": whole, "0.1": rest, "1.0": whole, "1.1": rest}
    # Only the first request of a session is heard with nothing before it.
    for task in tasks.values():
        said = f'The user now says: "{task.utterances[0].text}"'
        heard = [content for content in server.routed if said in content]
        places = [row["earlier_tasks"] for row in rows if row["task"] == task.id]
        empty = sum("(nothing yet)" in content for content in heard)
        assert len(heard) == 2 and empty == places.count(0)


def test_a_session_goes_on_after_a_timeout(tmp_path: Path) -> None:
    count, add = "sample.count_open", "sample.add_errand"
    server = serve_solutions(select_tasks("", f"{count},{add}"))
    server.replies[words(count)] = ["wait"]
    rows, finished = run(
        server,
        tmp_path / "rows.jsonl",
        *("--tasks", f"{count},{add}", "--session", "2", "--runs", "2"),
        *("--time-limit", "8"),
    )
    endless = [row for row in rows if row["task"] == count]
    assert [row["error"] for row in endless] == ["timeout", "timeout"], finished.stdout
    assert all(row["ok"] for row in rows if row["task"] == add), finished.stdout
    assert [row["earlier_tasks"] for row in rows] == [0, 1, 0, 1]


def test_every_order_has_every_task_once_and_comes_again() -> None:
    tasks = select_tasks("", "quick")
    first, second = plan(tasks, 2, len(tasks), 4)
    names = [[job.task.id for job in session] for session in (first, second)]
    assert names[0] != names[1]
    assert sorted(names[0]) == sorted(names[1]) == sorted(task.id for task in tasks)
    assert plan(tasks, 1, len(tasks), 5)[0] == [job._replace(run=0) for job in second]


def test_recall_tasks_start_after_the_request_they_lean_on(tmp_path: Path) -> None:
    (task,) = select_tasks("", "recall.cart_quantity")
    server = serve_solutions([task])
    rows, finished = run(server, tmp_path / "rows.jsonl", "--tasks", task.id)
    assert rows[0]["ok"] and rows[0]["earlier_tasks"] == 0, finished.stdout
    (heard,) = server.routed
    assert "Set the paper towels to three packs." in heard


def test_the_session_holds_every_earlier_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(gateway_root()))
    from gateway.session import gateway

    memory_limits = {
        "recent_events": gateway.MEMORY_RECENT_EVENTS,
        "budget_characters": gateway.MEMORY_BUDGET_CHARACTERS,
    }
    for task in select_tasks("recall", ""):
        memory = gateway.SessionMemory(**memory_limits)
        server = SimpleNamespace(gateway=SimpleNamespace(memory=memory))
        remember(server, task.history)
        held = "\n".join(memory.lines())
        places = [
            held.index(text)
            for request in task.history
            for text in (request.words, request.answer)
        ]
        assert len(places) == 18 and places == sorted(places)


def test_recall_and_clarify_run_only_when_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    planned = []

    def note_plan(tasks: list[Task], *_: int) -> None:
        planned.append(tasks)
        raise SystemExit

    monkeypatch.setattr("common_tasks.run.plan", note_plan)
    for options in ([], ["--family", RECALL], ["--family", CLARIFY]):
        monkeypatch.setattr(sys, "argv", ["run.py", *options])
        with pytest.raises(SystemExit):
            asyncio.run(main(*parse_arguments()))
    default, recall_tasks, clarify_tasks = planned
    assert Counter(task.family == "sample" for task in default) == {False: 72, True: 5}
    assert {task.family for task in recall_tasks} == {RECALL} and len(
        recall_tasks
    ) == 22
    assert {task.family for task in clarify_tasks} == {CLARIFY} and len(
        clarify_tasks
    ) == 8


def test_quick_covers_every_family_length_and_tag() -> None:
    tasks = select_tasks("", "quick")
    families = {path.stem for path in FAMILIES.glob("[!_]*.py")} - {
        "sample",
        RECALL,
        CLARIFY,
    }
    assert sorted((task.family, task.all_tags[0]) for task in tasks) == sorted(
        (family, length)
        for family in families
        for length in ("short", "medium", "long")
    )
    tags = {tag for task in tasks for tag in task.all_tags}
    assert tags >= ORACLE_TAGS | PAGE_TAGS
    assert tags >= {"correction", "follow_up", "decline"}
    assert Counter(task.language for task in tasks) == {"en": 9, "zh": 9}


def test_every_request_is_said_in_one_task_only() -> None:
    all_tasks = load_tasks()
    groups = (
        [task for task in all_tasks if task.family not in (RECALL, CLARIFY)],
        [task for task in all_tasks if task.family == RECALL],
        [task for task in all_tasks if task.family == CLARIFY],
    )
    for tasks in groups:
        said = Counter(words.text for task in tasks for words in task.utterances)
        assert max(said.values()) == 1


def test_resume_question_is_answered_with_no_more_and_not_logged() -> None:
    async def check() -> None:
        (standard_task,) = select_tasks("", "sample.add_errand")
        standard_client = Client(standard_task)
        await standard_client.send_text(
            json.dumps(
                {
                    "type": "assistant_message",
                    "kind": "question",
                    "text": "Continue previous task?",
                    "id": 1,
                    "resume": True,
                }
            )
        )
        standard_reply = json.loads((await standard_client.receive())["text"])
        assert standard_reply == {
            "type": "question_response",
            "id": 1,
            "text": NO_MORE,
        }
        assert standard_client.questions == []

        (clarify_task,) = select_tasks("", "clarify.move_visit")
        clarify_client = Client(clarify_task)
        await clarify_client.send_text(
            json.dumps(
                {
                    "type": "assistant_message",
                    "kind": "question",
                    "text": "Continue previous task?",
                    "id": 1,
                    "resume": True,
                }
            )
        )
        resume_reply = json.loads((await clarify_client.receive())["text"])
        assert resume_reply == {
            "type": "question_response",
            "id": 1,
            "text": NO_MORE,
        }
        assert clarify_client.questions == []
        assert clarify_client.clarification_answered is False

        model_question = "Which date should I move the repair visit to?"
        await clarify_client.send_text(
            json.dumps(
                {
                    "type": "assistant_message",
                    "kind": "question",
                    "text": model_question,
                    "id": 2,
                }
            )
        )
        clarify_reply = json.loads((await clarify_client.receive())["text"])
        assert clarify_reply == {
            "type": "question_response",
            "id": 2,
            "text": clarify_task.clarification_reply,
        }
        assert clarify_client.questions == [
            {
                "text": model_question,
                "reply": clarify_task.clarification_reply,
                "expected": True,
                "before_action": True,
            }
        ]

    asyncio.run(check())


def test_unnecessary_question_on_standard_task_is_logged_and_reported(
    tmp_path: Path,
) -> None:
    add = lines_of_oracle("sample.add_errand")
    question_text = "Which list should I add this errand to?"
    server = ModelServer(
        {
            words("sample.add_errand"): [
                f"question {question_text}",
                *add,
                "done Added and starred.",
            ],
        }
    )
    out = tmp_path / "rows.jsonl"
    (row,), finished = run(server, out, "--tasks", "sample.add_errand")
    assert row["ok"], finished.stdout
    assert row["questions_unexpected"] == 1
    assert row["questions"] == [
        {
            "text": question_text,
            "reply": NO_MORE,
            "expected": False,
            "before_action": True,
        }
    ]
    assert any(NO_MORE in prompt for prompt in server.step_prompts)

    reported = subprocess.run(
        [sys.executable, str(HERE / "report.py"), str(out)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout
    assert "| an unnecessary clarification question | 1 |" in reported
    assert "## Unnecessary clarification questions" in reported
    assert f"| base | sample.add_errand | yes | {question_text} |" in reported


def test_clarify_tasks_answer_first_question_and_log_extra_questions(
    tmp_path: Path,
) -> None:
    move_task, dim_task = select_tasks("", "clarify.move_visit,clarify.dim_screen")
    move_lines = lines_of_oracle("clarify.move_visit")
    dim_lines = lines_of_oracle("clarify.dim_screen")
    move_question = "Which date should I move the repair visit to?"
    dim_first = "你想把屏幕亮度调到多少？"
    dim_extra = "需要同时打开护眼模式吗？"
    server = ModelServer(
        {
            move_task.utterances[0].text: [
                f"question {move_question}",
                *move_lines,
                "done Moved.",
            ],
            dim_task.utterances[0].text: [
                f"question {dim_first}",
                dim_lines[0],
                f"question {dim_extra}",
                *dim_lines[1:],
                "done 调好了。",
            ],
        }
    )
    out = tmp_path / "clarify.jsonl"
    rows, finished = run(
        server,
        out,
        "--tasks",
        "clarify.move_visit,clarify.dim_screen",
    )
    assert finished.returncode == 0, finished.stderr
    by_task = {row["task"]: row for row in rows}
    move_row = by_task["clarify.move_visit"]
    dim_row = by_task["clarify.dim_screen"]
    assert move_row["ok"] and dim_row["ok"], finished.stdout
    assert move_row["questions_unexpected"] == 0
    assert move_row["questions"] == [
        {
            "text": move_question,
            "reply": move_task.clarification_reply,
            "expected": True,
            "before_action": True,
        }
    ]
    assert dim_row["questions_unexpected"] == 1
    assert dim_row["questions"] == [
        {
            "text": dim_first,
            "reply": dim_task.clarification_reply,
            "expected": True,
            "before_action": True,
        },
        {
            "text": dim_extra,
            "reply": NO_MORE,
            "expected": False,
            "before_action": False,
        },
    ]
    assert any(
        move_task.clarification_reply in prompt for prompt in server.step_prompts
    )
    assert any(dim_task.clarification_reply in prompt for prompt in server.step_prompts)

    clarify_report = subprocess.run(
        [sys.executable, str(HERE / "report.py"), str(out), "--clarify"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout
    assert "## Clarification questions" in clarify_report
    assert "| asked a question | 2/2 (100.0%) |" in clarify_report
    assert "| asked before first action | 2/2 (100.0%) |" in clarify_report
    assert "| passed after asking | 2/2 (100.0%) |" in clarify_report
    assert "| did not ask | 0/2 (0.0%) |" in clarify_report
    assert "| runs with an extra question | 1/2 (50.0%) |" in clarify_report
    assert move_question in clarify_report
    assert dim_first in clarify_report
    assert dim_extra in clarify_report

    both_flags = subprocess.run(
        [sys.executable, str(HERE / "report.py"), str(out), "--recall", "--clarify"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert both_flags.returncode == 2
    assert "choose at most one of --recall and --clarify" in both_flags.stderr


ANSWERS = [
    ("sample.count_open", "4 of your 5 errands are still open.", True),
    ("sample.count_open", "5 errands remain, 4 are done.", False),
    ("office.find_invoice", "It is $640.00; Harbor Paint's is $460.00.", True),
    ("office.find_invoice", "Harbor Print was $460, Harbor Paint $640.", False),
    ("commerce.closing_time", "周六营业到 22时30分。", True),
    ("commerce.closing_time", "周六开到晚间10点半。", True),
    ("commerce.closing_time", "周六营业到二十二点三十五分。", False),
    ("commerce.closing_time", "周六二十二点三十分打烊", True),
    ("commerce.closing_time", "星期六二十二点三十分", True),
    ("commerce.closing_time", "周六二十二点三十五分打烊", False),
    ("commerce.closing_time", "星期六二十二点三十五分", False),
    ("commerce.closing_time", "10:30 AM 到 9:00 PM。", False),
    ("research.article_fact", "4.50 litres", True),
    ("research.article_fact", "Tomato pot - 4.50 litres", True),
    ("research.article_fact", "**4.50** litres", True),
    ("research.article_fact", "4.50 公升", True),
    ("research.article_fact", "4.50 in total", True),
    ("research.article_fact", "4.501 litres", False),
    ("research.chart_peak", "7 月 18 日用电最多，用了 17.3 度。", True),
    ("research.chart_peak", "18 号最多，17.3 度。", True),
    ("research.chart_peak", "七月１８日，17.3 度。", True),
    ("research.chart_peak", "8月18日，用了 17.3 度。", False),
    ("research.chart_peak", "7月18日，17.30 度。", True),
    ("research.chart_peak", "18号，17.300kWh。", True),
    ("research.chart_peak", "7月18日，17.301 度。", False),
    ("research.chart_peak", "七月十八日，用了十七点三度。", True),
    ("research.chart_peak", "七月十八日，用了二十七点三度。", False),
    ("research.chart_peak", "七月十八日，用了十七点三五度。", False),
    ("research.chart_peak", "7月19日，17.30 度。", False),
    ("research.recipe_orders", "小火炖 1 个半小时。", True),
    ("research.recipe_orders", "小火炖一百九十分钟。", False),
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
    seeded_answers = {
        reference.source: reference.earlier.answer for reference in recall.REFERENCES
    }
    cases = ANSWERS + [
        (task.id, seeded_answers[task.source], False) for task in recall.TASKS
    ]

    async def judge_all() -> list[tuple[str, str, bool]]:
        found = []
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            for task_id, answer, _ in cases:
                (task,) = select_tasks("", task_id)
                async with open_task(browser, task) as env:
                    env.answer = answer
                    found.append((task_id, answer, (await task.check(env))[0]))
            await browser.close()
        return found

    assert asyncio.run(judge_all()) == cases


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


@pytest.mark.parametrize(("first_save", "repeats"), [("correction", 0), ("same", 2)])
def test_identical_resubmits_are_separate_from_success(
    tmp_path: Path, first_save: str, repeats: int
) -> None:
    key = "office.move_visit"
    (task,) = select_tasks("", key)
    early = replace(task, oracle=task.near_misses["a day early"])
    first, visit = asyncio.run(solve_all([early, task]))
    if first_save == "correction":
        actions = first.lines + visit.lines
    else:
        actions = [*visit.lines, visit.lines[-1], visit.lines[-1]]
    server = ModelServer({words(key): [*actions, "done ok"]})
    (row,), finished = run(server, tmp_path / "rows.jsonl", "--tasks", key)
    assert row["ok"], finished.stdout
    assert row["identical_resubmits"] == repeats


@pytest.mark.parametrize(
    ("key", "miss", "repeats"),
    [
        ("comms.edit_and_tell", "told him twice", 1),
        ("comms.edit_and_tell", "told him twice after taking back a greeting", 1),
        ("comms.edit_and_tell", "posted a correction instead", 0),
        ("comms.thread_reply", "showed it in the channel too", 0),
    ],
)
def test_chat_repeats_match_the_destination_and_text(
    tmp_path: Path, key: str, miss: str, repeats: int
) -> None:
    (task,) = select_tasks("", key)
    server = serve_solutions([replace(task, oracle=task.near_misses[miss])])
    (row,), finished = run(server, tmp_path / "rows.jsonl", "--tasks", key)
    assert row["state_ok"] is False, finished.stdout
    assert row["identical_chat_sends"] == repeats


def test_first_action_can_follow_an_earlier_request_without_actions() -> None:
    """A run lost its first action time when only the correction changed the page."""
    (task,) = select_tasks("", "canvas.recolor_balloon")
    first, correction = task.utterances
    events = [
        (1.0, {"type": "said", "text": first.text}),
        (1.1, {"type": "task", "text": first.text}),
        (2.6, {"type": "action", "action": {"action": "wait"}}),
        (2.9, {"type": "done"}),
        (3.0, {"type": "said", "text": correction.text}),
        (3.1, {"type": "task", "text": correction.text}),
        (3.2, {"type": "action_started", "action": {"action": "click"}}),
        (3.3, {"type": "action", "action": {"action": "click"}}),
        (3.4, {"type": "done"}),
    ]
    row = measured(task, Client(task), events, [], 3.5, False)
    assert row["first_action_ms"] == 2300
    assert [request["first_action_ms"] for request in row["requests"]] == [None, 300]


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


def test_failures_are_rows(tmp_path: Path) -> None:
    """A rejected stream lost its duration. Timeout cleanup must not count as an interruption."""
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
    failed = next(call for call in broken["calls"] if call.get("status") == 400)
    assert failed["total_ms"] >= 0
    assert not endless["ok"] and endless["error"] == "timeout"
    assert endless["action_count"] == 0 and endless["first_action_ms"] is None
    assert set(endless["actions"]) == {"wait"} and endless["total_ms"] >= 3000
    assert endless["interrupt_to_stop_ms"] == []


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
    traj_dir = tmp_path / "trajectories"
    (row,), finished = run(
        server,
        tmp_path / "rows.jsonl",
        *("--tasks", "sample.count_open", "--record-trajectories", str(traj_dir)),
        EXECUTOR_BASE_URL=address,
    )
    assert "500" in row["error"] and row["env"]["EXECUTOR_BASE_URL"] == server.url
    episode_text = (traj_dir / row["trajectory"]).read_text(encoding="utf-8")
    assert "hunter" not in json.dumps(row) + finished.stdout + episode_text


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
from common_tasks.families import sample, system

async def anything(env):
    return True, "always true"

async def nothing(env):
    pass

add = replace(sample.TASKS[0], id="bad.add_errand", family="bad")
(purge,) = [task for task in system.TASKS if task.id == "system.free_space"]
TASKS = [
    replace(add, id="bad.always_passes", check=anything),
    replace(add, id="bad.cannot_be_solved", oracle=nothing),
    replace(add, id="bad.idle_near_miss", near_misses={"idle": nothing}),
    replace(add, id="bad.wrong_language", pages=["sample/errands.html?lang=zh"]),
    replace(add, id="bad.wrong_tags", tags=("type", "drag")),
    replace(purge, id="bad.unexpected_question", family="bad", confirm="none", confirm_on=""),
    replace(add, id="bad.never_asked", confirm="approve", confirm_on="Add"),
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
        "the gateway asks before '彻底删除', which the task does not expect",
        "ok  bad.never_asked",
        "confirm is approve, but the gateway never asks",
        "3/8 tasks are sound",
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


def test_report_keeps_unicode_line_breaks_inside_replies(tmp_path: Path) -> None:
    """A Unicode line break in a model reply used to make the report reject valid JSONL."""
    path = tmp_path / "rows.jsonl"
    with path.open("w", encoding="utf-8") as output:
        for separator in ("\u2028", "\u2029", "\u0085"):
            row = {
                **UNMEASURED,
                "variant": "base",
                "task": "sample.count_open",
                "tags": [],
                "ok": True,
                "calls": [{"kind": "step", "reply": f"done Four{separator}errands."}],
            }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    shown = subprocess.check_output(
        [sys.executable, str(HERE / "report.py"), str(path)], encoding="utf-8"
    )
    assert "| **all** | 3/3 (100%) |" in shown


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

    def report(rows: list[dict], *options: str) -> str:
        path.write_text("\n".join(json.dumps(one) for one in rows), encoding="utf-8")
        return subprocess.run(
            [sys.executable, str(HERE / "report.py"), str(path), *options],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout

    shown = report(rows)
    assert "Step tokens" not in shown
    assert "identical resubmits" not in shown
    assert "identical chat sends" not in shown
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

    shown = report(
        [
            *rows,
            row("new", "office.move_visit", True, 500, identical_resubmits=2),
            row("new", "office.move_visit", True, 500, identical_resubmits=0),
        ]
    )
    assert "| identical resubmits | - | 2 |" in shown
    assert "| runs checked | 0 | 2 |" in shown

    shown = report(
        [*rows, row("new", "comms.edit_and_tell", False, 500, identical_chat_sends=1)]
    )
    assert "| identical chat sends | - | 1 |" in shown
    assert "identical resubmits" not in shown

    stuck = row("old", "shop.order", False, 100, ending="stuck", answer="done")
    wrong = row("new", "shop.order", False, 100, ending="completed", state_ok=False)
    shown = report([stuck, stuck, wrong, wrong])
    assert "| **all** | 0/2 (0%) | 0/2 (0%) |" in shown
    assert "| false completion rate | - | 2/2 (100.0%) |" in shown
    assert "| new | shop.order |" in shown
    assert "## Tasks that flipped, new against old\n\nNone." in shown

    same = {"gateway": {"hash": "old"}, "time_limit_s": 30}
    again = row("new", "shop.order", True, 100, **same)
    recall = [row(side, "recall.move_card", True, 100) for side in ("old", "new")]
    shown = report([*rows, *recall])
    assert "Without the 2 runs of recall" in shown
    assert "| **all** | 3/3 (100%) | 2/3 (67%) |" in shown
    shown = report([*rows, *recall], "--recall")
    assert "| **all** | 1/1 (100%) | 1/1 (100%) |" in shown

    clarify = [
        row(
            side,
            "clarify.move_visit",
            side == "new",
            100,
            questions=(
                [
                    {
                        "text": "Which date?",
                        "reply": "Move it to June 18.",
                        "expected": True,
                        "before_action": True,
                    }
                ]
                if side == "new"
                else []
            ),
            questions_unexpected=0,
        )
        for side in ("old", "new")
    ]
    shown = report([*rows, *clarify])
    assert "Without the 2 runs of recall or clarify" in shown
    assert "| an unnecessary clarification question | 0 | 0 |" in shown
    assert "## Unnecessary clarification questions" not in shown
    assert "| **all** | 3/3 (100%) | 2/3 (67%) |" in shown
    shown = report([*rows, *clarify], "--clarify")
    assert "| **all** | 0/1 (0%) | 1/1 (100%) |" in shown
    assert "| asked a question | 0/1 (0.0%) | 1/1 (100.0%) |" in shown
    assert "| did not ask | 1/1 (100.0%) | 0/1 (0.0%) |" in shown
    assert "| new | clarify.move_visit | yes | Which date? |" in shown

    shown = report([*rows[:3], row("new", "shop.order", True, 100, session="0.0")])
    assert "tasks that shared a session are set against tasks that did not" in shown

    shown = report([*rows[:3], again, again])
    assert "not equally many runs, which shifts the success: shop.order" in shown
    assert "the runs had different time limits" in shown
    assert "the same gateway code with the same settings" in shown


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"error": "timeout", "ending": "timeout"}, "timeout"),
        ({"error": "timeout"}, "timeout"),
        ({"error": None, "ending": "timeout"}, "timeout"),
        ({"error": "HTTP 400", "ending": "error"}, "other_error"),
        ({"error": "worker died", "ending": None}, "other_error"),
        (
            {
                "error": "the gateway closed the connection: None",
                "ending": "timeout",
            },
            "other_error",
        ),
        (
            {"error": "connection closed", "ending": "completed", "state_ok": False},
            "other_error",
        ),
        ({"error": None, "ending": "error"}, "other_error"),
        (
            {
                "error": None,
                "ending": "completed",
                "state_ok": False,
                "check_raised": False,
            },
            "false_completion",
        ),
        (
            {
                "error": None,
                "ending": "completed",
                "state_ok": False,
                "check_raised": True,
            },
            "other",
        ),
        (
            {
                "error": None,
                "ending": "completed",
                "state_ok": False,
                "page_problems": ["script error"],
            },
            "other",
        ),
        ({"error": None, "ending": "stuck"}, "stuck"),
        ({"error": None, "ending": "declined"}, "other"),
        ({"error": None, "ending": "ignored"}, "other"),
        ({"error": None, "ending": "stopped"}, "other"),
        ({"error": None, "ending": "failed"}, "other"),
        ({"error": None, "ending": None}, "other"),
        ({"error": None}, "other"),
    ],
)
def test_report_failure_kind(row: dict, expected: str) -> None:
    assert failure_kind(row) == expected


def test_report_failure_breakdown_counts_failed_runs_only(
    capsys: pytest.CaptureFixture[str],
) -> None:
    runs = {
        "mixed": {
            "mail.reply": [
                {"ok": True, "error": None, "ending": "completed", "state_ok": True},
                {
                    "ok": False,
                    "error": None,
                    "ending": "completed",
                    "state_ok": False,
                    "check_raised": False,
                },
                {"ok": False, "error": None, "ending": "stuck"},
                {"ok": False, "error": "timeout", "ending": "timeout"},
                {"ok": False, "error": "HTTP 500", "ending": "error"},
                {"ok": False, "error": None, "ending": "declined"},
            ],
        },
        "clean": {
            "mail.reply": [
                {"ok": True, "error": None, "ending": "completed", "state_ok": True},
                {"ok": True, "error": None, "ending": "completed", "state_ok": True},
            ],
        },
    }
    show_failures(runs)
    shown = capsys.readouterr().out
    assert "## Failure breakdown" in shown
    assert "| failed runs | 5/6 (83.3%) | 0/2 (0.0%) |" in shown
    assert "| false completion | 1/5 (20.0%) | - |" in shown
    assert "| stuck | 1/5 (20.0%) | - |" in shown
    assert "| timeout | 1/5 (20.0%) | - |" in shown
    assert "| other error | 1/5 (20.0%) | - |" in shown
    assert "| other | 1/5 (20.0%) | - |" in shown


def test_report_efficiency_and_friction_in_default_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def row(variant: str, task: str, ok: bool, **more) -> dict:
        return {
            "variant": variant,
            "task": task,
            "tags": ["short"],
            "ok": ok,
            "state_ok": ok,
            "check_raised": False,
            "error": None,
            "ending": "completed" if ok else "stuck",
            "note": "",
            "first_action_ms": 1000.0,
            "gaps_ms": [1000.0],
            "total_ms": 5000.0,
            "min_actions": 4,
            "action_count": 4,
            "model_calls": 3,
            "actions": ["click (10, 20)"],
            "events": [],
            "confirmations_unexpected": 0,
            "confirmation_missing": False,
            "parallel": 4,
            "time_limit_s": 90,
            "env": {},
            "task_hash": "1",
            "gateway": {"hash": variant},
        } | more

    # Failed/skipped actions work from either events or action lines, and no_effect from events.
    assert has_failed_or_skipped_action(
        {"events": [{"type": "action", "status": "failed"}]}
    )
    assert has_failed_or_skipped_action(
        {"events": [{"type": "action_feedback", "status": "skipped"}]}
    )
    assert has_failed_or_skipped_action(
        {"actions": ["click (10, 20)   FAILED: blocked"]}
    )
    assert has_failed_or_skipped_action(
        {"actions": ["click (10, 20)   SKIPPED: duplicate"]}
    )
    assert not has_failed_or_skipped_action(
        {"actions": ['type "FAILED: not an error"'], "events": []}
    )
    assert has_no_effect_feedback(
        {"events": [{"type": "action_feedback", "status": "no_effect"}]}
    )
    assert not has_no_effect_feedback(
        {"events": [{"type": "action_feedback", "status": "failed"}]}
    )

    rows = [
        # Paired passing tasks with min_actions > 0
        row(
            "old",
            "mail.reply",
            True,
            min_actions=4,
            action_count=6,
            model_calls=4,
            events=[
                {"type": "action", "status": "failed"},
                {"type": "action", "status": "failed"},
                {"type": "action_feedback", "status": "no_effect"},
                {"type": "action_feedback", "status": "no_effect"},
            ],
        ),
        row(
            "old",
            "mail.archive",
            True,
            min_actions=2,
            action_count=4,
            model_calls=6,
            actions=["click (10, 20)   SKIPPED: duplicate"],
        ),
        # Pure question task (min_actions == 0): excluded from actions/min_actions, kept in model calls.
        row(
            "old",
            "research.read",
            True,
            min_actions=0,
            action_count=0,
            model_calls=2,
        ),
        # Only old passes shop.order; new fails quickly with 1 action / 1 call and must not skew paired efficiency.
        row("old", "shop.order", True, min_actions=4, action_count=8, model_calls=8),
        row("new", "mail.reply", True, min_actions=4, action_count=4, model_calls=2),
        row("new", "mail.archive", True, min_actions=2, action_count=2, model_calls=4),
        row(
            "new",
            "research.read",
            True,
            min_actions=0,
            action_count=0,
            model_calls=1,
            events=[{"type": "action_feedback", "status": "no_effect"}],
        ),
        row(
            "new",
            "shop.order",
            False,
            min_actions=4,
            action_count=1,
            model_calls=1,
            ending="completed",
            state_ok=False,
        ),
    ]
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(json.dumps(one) for one in rows), encoding="utf-8")

    shown = subprocess.run(
        [sys.executable, str(HERE / "report.py"), str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout

    assert "| a failed or skipped action | 2 | 0 |" in shown
    assert "| a no_effect feedback event | 1 | 1 |" in shown
    assert "## Failure breakdown" in shown
    assert "| failed runs | 0/4 (0.0%) | 1/4 (25.0%) |" in shown
    assert "| false completion | - | 1/1 (100.0%) |" in shown
    assert "## Time, old and new" in shown
    assert "## Efficiency, old and new" in shown
    assert shown.index("## Time, old and new") < shown.index(
        "## Efficiency, old and new"
    )
    assert shown.index("## Efficiency, old and new") < shown.index(
        "## Tasks that flipped, new against old"
    )
    assert (
        "| over the 3 tasks passed | tasks | p50 old | p50 new | p90 old | p90 new | median change | better in new |"
        in shown
    )
    assert (
        "| actions / min_actions (lower is better) | 2 | 1.75 | 1.00 | 1.95 | 1.00 | -0.75 | 2/2 |"
        in shown
    )
    assert (
        "| model calls (lower is better) | 3 | 4.00 | 2.00 | 5.60 | 3.60 | -2.00 | 3/3 |"
        in shown
    )

    # Single-variant efficiency table omits the paired comparison columns and tolerates legacy rows.
    show_efficiency(
        {"legacy": {"mail.reply": [{"ok": True}]}},
        ["legacy"],
    )
    legacy_shown = capsys.readouterr().out
    assert "## Efficiency, legacy" in legacy_shown
    assert "| actions / min_actions (lower is better) | 0 | - | - |" in legacy_shown
    assert "| model calls (lower is better) | 0 | - | - |" in legacy_shown


def test_step_tokens_require_a_unique_record_even_for_a_cancelled_draft(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A stream could close before the client saw all or any of the tokens."""
    first = tmp_path / "first.log"
    first.write_text(
        "[scheduler] ReqTimeStats(rid=draft, input_len=80, cached_input_len=64, output_len=0, attempts=0, type=unified): queue_duration=1ms\n"
        "ReqTimeStats(rid=other, input_len=90, cached_input_len=0, output_len=7, attempts=0, type=unified)\n",
        encoding="utf-8",
    )
    second = tmp_path / "second.log"
    second.write_text(
        "ReqTimeStats(rid=step, input_len=100, cached_input_len=0, output_len=6, attempts=0, type=unified)\n",
        encoding="utf-8",
    )
    calls = [
        {"kind": "router", "rid": "other"},
        {"kind": "step", "rid": "step", "prompt_tokens": 100, "completion_tokens": 4},
        {"kind": "step", "rid": "draft", "error": "CancelledError"},
        {"kind": "prefill"},
    ]
    failed = {"total_ms": 200, "calls": calls, "ok": False}
    older = {"total_ms": 100, "calls": [{"kind": "step"}]}
    runs = {"new": {"t": [failed]}, "old": {"t": [older]}}
    show_step_tokens(runs, [first, second])
    shown = capsys.readouterr().out
    assert "| new | 1/1 | 2/2 | 180 | 6 | 186 |" in shown
    assert "| old | 1/1 | 0/1 | - | - | - |" in shown

    show_step_tokens(runs, [first, second, first])
    assert "| new | 1/1 | 1/2 | - | - | - |" in capsys.readouterr().out
    show_step_tokens({"both": {"t": [failed, failed]}}, [first, second])
    assert "| both | 2/2 | 0/4 | - | - | - |" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("answer", "form", "expected"),
    [
        ("You have 12 left.", "12", True),
        ('{"vendor": "Harbor Print", "amount": 640.0}', "640", True),
        ("The total is $1,280.", "1280.00", True),
        ("640.01 or 6400 or 460.0", "640", False),
        ("12.0.1 or 12.0:30 or 1.12.0", "12", False),
        ("22:30.0", "22:30", False),
        ("The total is $1,280.", "1280", True),
        ("The total is $1,280.500.", "1280.5", True),
        ("4.5 litres", "4.500", True),
        ("4.501 or 4.50.1 or 4.50:30", "4.5", False),
        ("一共３件", "3", True),
        ("周六22:30打烊。", "22:30", True),
        ("十七点三零度", "十七点三", True),
        ("十七点三零五度", "十七点三", False),
        ("112 or 12.5 or 12:30", "12", False),
        ("Dinner is at 7:30 PM.", "7:30 pm", True),
        ("It is Mondays only", "monday", False),
    ],
)
def test_mentions(answer: str, form: str, expected: bool) -> None:
    assert mentions(answer, form) is expected


def test_trajectory_externalizes_images_deduplicates_and_scrubs_secrets(
    tmp_path: Path,
) -> None:
    png_bytes = b"\x89PNG\r\n\x1a\nfakepngbytes"
    encoded = base64.b64encode(png_bytes).decode("ascii")
    data_uri = f"DATA:image/png;base64,{encoded}"
    messages: list[object] = [
        {
            "role": "system",
            "content": "Visit https://user:pw@example.com/p?token=secret",
        },
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_uri}},
                {"type": "image_url", "image_url": {"url": data_uri}},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": encoded,
                    },
                },
                {
                    "type": "image",
                    "source": {
                        "type": "url",
                        "url": "https://bob:pw@cdn.example.com/a.png?sig=secret",
                    },
                },
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,!!!"},
                },
                {
                    "type": "text",
                    "text": "Check https://api.example.com/x?api_key=abc123",
                },
            ],
        },
    ]
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    cleaned, digests = externalize_messages(messages, images_dir)

    assert len(digests) == 1
    saved_files = list(images_dir.iterdir())
    assert len(saved_files) == 1
    assert saved_files[0].suffix == ".png"
    assert saved_files[0].read_bytes() == png_bytes

    system_msg = cleaned[0]
    assert isinstance(system_msg, dict)
    assert system_msg["content"] == "Visit https://example.com/p"

    user_msg = cleaned[1]
    assert isinstance(user_msg, dict)
    parts = user_msg["content"]
    assert isinstance(parts, list)
    assert parts[0]["image_url"]["url"] == f"images/{saved_files[0].name}"
    assert parts[1]["image_url"]["url"] == f"images/{saved_files[0].name}"
    assert parts[2]["source"]["path"] == f"images/{saved_files[0].name}"
    assert "data" not in parts[2]["source"]
    assert parts[3]["source"]["url"] == "https://cdn.example.com/a.png"
    assert parts[4]["image_url"]["url"] == "data:image/png;base64,!!!"
    assert parts[5]["text"] == "Check https://api.example.com/x"

    # write_trajectory also preserves tools/tool_choice and scrubs secrets across the whole payload
    rel = write_trajectory(
        tmp_path,
        {
            "ok": False,
            "error": "HTTP 500 at https://u:pw@host.local/v1?k=secret",
            "calls": [
                {
                    "kind": "router",
                    "_capture_seq": 0,
                    "reply": "see https://u:pw@host.local/r?k=secret",
                }
            ],
            "events": [
                {"type": "error", "message": "https://u:pw@host.local/e?k=secret"}
            ],
        },
        {
            0: {
                "messages": messages,
                "tools": [{"name": "look"}],
                "tool_choice": "auto",
            }
        },
        task_id="sample.count_open",
        family="sample",
        tags=["short"],
        language="en",
        min_actions=0,
        run_index=0,
        session=None,
        variant="unit",
    )
    saved_text = (tmp_path / rel).read_text(encoding="utf-8")
    assert "pw@" not in saved_text and "secret" not in saved_text
    saved_obj = json.loads(saved_text)
    assert saved_obj["calls"][0]["tools"] == [{"name": "look"}]
    assert saved_obj["calls"][0]["tool_choice"] == "auto"


def test_record_trajectories_parallel_runs_are_isolated_and_deduplicated(
    tmp_path: Path,
) -> None:
    add = lines_of_oracle("sample.add_errand")
    send = lines_of_oracle("sample.send_list")
    server = ModelServer(
        {
            words("sample.add_errand"): [
                "\n".join(add[:3]),
                add[3],
                "done Added and starred.",
            ],
            words("sample.send_list"): ["\n".join(send), "done 已发送"],
        }
    )
    traj_dir = tmp_path / "trajectories"
    rows, finished = run(
        server,
        tmp_path / "rows.jsonl",
        "--tasks",
        "sample.add_errand,sample.send_list",
        "--runs",
        "2",
        "--parallel",
        "3",
        "--variant",
        "traj",
        "--record-trajectories",
        str(traj_dir),
    )
    assert finished.returncode == 0, finished.stderr
    assert len(rows) == 4
    raw_jsonl = (tmp_path / "rows.jsonl").read_text(encoding="utf-8")
    assert "data:image/" not in raw_jsonl
    assert "_capture_seq" not in raw_jsonl

    rel_paths = [row["trajectory"] for row in rows]
    assert len(set(rel_paths)) == 4
    total_image_refs = 0
    for row in rows:
        assert row["ok"] is True
        episode_path = traj_dir / row["trajectory"]
        assert episode_path.is_file()
        episode = json.loads(episode_path.read_text(encoding="utf-8"))
        assert episode["trajectory_schema"] == 1
        assert episode["task"] == row["task"]
        assert episode["ok"] is True
        assert episode["unique_images"] >= 1
        router_calls = [call for call in episode["calls"] if call["kind"] == "router"]
        assert router_calls and "tools" in router_calls[0]
        step_calls = [call for call in episode["calls"] if call["kind"] == "step"]
        assert step_calls
        expected_words = row["requests"][0]["text"]
        for step in step_calls:
            assert isinstance(step["messages"], list)
            step_text = "\n".join(
                part.get("text", "")
                for msg in step["messages"]
                if isinstance(msg.get("content"), list)
                for part in msg["content"]
                if part.get("type") == "text"
            )
            assert expected_words in step_text
            image_parts = [
                part
                for msg in step["messages"]
                if isinstance(msg.get("content"), list)
                for part in msg["content"]
                if part.get("type") == "image_url"
            ]
            assert image_parts
            total_image_refs += len(image_parts)
            for part in image_parts:
                img_path = traj_dir / part["image_url"]["url"]
                assert img_path.is_file()
                assert img_path.stat().st_size > 0
    saved_images = list((traj_dir / "images").iterdir())
    assert 0 < len(saved_images) < total_image_refs

    # Worker crash still writes a minimal failure episode for every JSONL row
    bad_gateway = tmp_path / "bad_gw"
    (bad_gateway / "gateway").mkdir(parents=True)
    (bad_gateway / "gateway" / "config.py").write_text("raise SystemExit('no gateway')")
    crash_traj = tmp_path / "crash_traj"
    crash_rows, crash_finished = run(
        ModelServer({}),
        tmp_path / "crash.jsonl",
        "--tasks",
        "sample.count_open",
        "--record-trajectories",
        str(crash_traj),
        SGLIVE_GATEWAY_ROOT=str(bad_gateway),
    )
    assert crash_finished.returncode == 1 and len(crash_rows) == 1
    assert (crash_traj / crash_rows[0]["trajectory"]).is_file()

    plain_rows, plain_finished = run(
        server,
        tmp_path / "plain.jsonl",
        "--tasks",
        "sample.add_errand",
        "--runs",
        "1",
    )
    assert plain_finished.returncode == 0, plain_finished.stderr
    assert "trajectory" not in plain_rows[0]

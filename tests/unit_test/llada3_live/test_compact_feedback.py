import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live.tasks import TaskManager

with tempfile.TemporaryDirectory() as directory:
    m = TaskManager(
        Path(directory) / "state.sqlite3",
        json.load(open("config/protocol.json"))["tools"],
    )
    call = lambda ident, goal: {
        "id": ident,
        "type": "function",
        "name": "start_task",
        "arguments": {"goal": goal},
    }
    t = m.dispatch("session", call("call_1", "保留完整结果，向前台反馈摘要"))["content"]
    job = m.claim("test_worker")
    ident = {k: job[k] for k in ["session", "task_id", "revision", "lease"]}
    try:
        m.report(**ident, foreground_summary="超" * 257)
    except ValueError as e:
        assert "256" in str(e)
    else:
        raise AssertionError("oversized foreground summary accepted")
    detail = "完整推导只存在完整结果中。" * 100
    summary = "结论与关键理由；完整推导见产物。"
    m.report(
        **ident,
        status="completed",
        result=detail,
        foreground_summary=summary,
        artifacts=["proof.md"],
    )
    saved = m.get("session", job["task_id"])
    assert saved["result"] == detail
    event = [
        e
        for e in m.events("session")
        if e["kind"] == "task_event" and e.get("status") == "completed"
    ][-1]
    assert (
        event["result"] == summary
        and event["result_is_summary"]
        and event["artifacts"] == ["proof.md"]
    )
    assert detail not in "".join(text for _, text in m.injections("session"))
    m.dispatch(
        "session",
        {
            "id": "update_1",
            "type": "function",
            "name": "update_task",
            "arguments": {"task_id": job["task_id"], "goal": "新版本"},
        },
    )
    updated = m.get("session", job["task_id"])
    assert "result" not in updated and "foreground_summary" not in updated
    m.close()
print(
    "COMPACT_FEEDBACK_PASS: full result retained; foreground summary only; bounds and revision reset"
)

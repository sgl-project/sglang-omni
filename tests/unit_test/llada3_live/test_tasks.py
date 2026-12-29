import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live.tasks import TaskManager

cfg = json.load(open("config/protocol.json"))
checks = []


def call(name, args, cid):
    return {"id": cid, "type": "function", "name": name, "arguments": args}


def raises(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected rejection")


with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "tasks.db"
    m = TaskManager(path, cfg["tools"])
    c = call("start_task", {"goal": "验证异步后台"}, "a")
    r = m.dispatch("s1", c)
    tid = r["content"]["task_id"]
    assert m.dispatch("s1", c) == r and len(m.list("s1")) == 1
    raises(lambda: m.dispatch("s1", call("start_task", {"goal": "different"}, "a")))
    checks.append("idempotency_and_conflict")
    raises(lambda: m.dispatch("s2", call("inspect_task", {"task_id": tid}, "b")))
    checks.append("session_isolation")
    t = m.claim("worker")
    base = {k: t[k] for k in ["session", "task_id", "revision", "lease"]}
    m.report(**base, message="正在计算", backend_model_used="test-fallback")
    assert m.get("s1", tid)["backend_model_used"] == "test-fallback"
    assert m.feedback(m.get("s1", tid))["backend_model_used"] == "test-fallback"
    m.dispatch("s1", call("control_task", {"task_id": tid, "action": "pause"}, "p"))
    assert m.report(**base)["desired"] == "pause"
    raises(lambda: m.report(**base, status="completed", result="too late"))
    m.report(**base, status="paused")
    assert m.get("s1", tid)["status"] == "paused"
    m.dispatch("s1", call("control_task", {"task_id": tid, "action": "resume"}, "r"))
    assert m.report(**base)["desired"] == "run"
    checks.append("pause_resume_confirmed")
    m.dispatch("s1", call("update_task", {"task_id": tid, "goal": "最新要求"}, "u"))
    raises(lambda: m.report(**base, status="completed", result="stale"))
    new = m.claim("worker")
    assert new["revision"] == 2
    checks.append("revision_rejects_stale_result")
    b2 = {k: new[k] for k in base}
    m.dispatch("s1", call("control_task", {"task_id": tid, "action": "cancel"}, "c"))
    assert m.report(**b2)["desired"] == "cancel"
    raises(lambda: m.report(**b2, status="completed", result="cancelled completion"))
    m.report(**b2, status="cancelled")
    assert m.get("s1", tid)["status"] == "cancelled"
    checks.append("cancellation_ack_and_no_result")
    r = m.dispatch("s1", call("start_task", {"goal": "心跳超时"}, "e"))
    t = m.claim("worker")
    t["lease_deadline"] = 0
    m.save(t)
    m.expire()
    assert (
        m.get("s1", t["task_id"])["status"] == "interrupted"
        and m.claim("worker") is None
    )
    checks.append("lease_timeout_no_automatic_retry")
    r = m.dispatch("s1", call("start_task", {"goal": "重启恢复"}, "restart"))
    t = m.claim("worker")
    m.close()
    m = TaskManager(path, cfg["tools"])
    assert m.get("s1", t["task_id"])["status"] == "interrupted"
    checks.append("persistent_restart_invalidates_lease")
    inj = m.injections("s1")
    assert any("<tool_response>" in p for _, p in inj) and any(
        "task_event" in p for _, p in inj
    )
    m.injected([q for q, _ in inj])
    assert not m.injections("s1")
    checks.append("training_compatible_injections_once")
    m.close()
print("PASS", checks)
# A worker awaiting a user answer releases its lease and survives restart.
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "wait.db"
    m = TaskManager(p, cfg["tools"])
    r = m.dispatch("s", call("start_task", {"goal": "需要用户资料"}, "w"))
    t = m.claim("worker")
    b = {k: t[k] for k in ["session", "task_id", "revision", "lease"]}
    m.report(**b, status="waiting_user", message="请提供文件。")
    assert m.get("s", t["task_id"])["lease"] is None
    m.close()
    m = TaskManager(p, cfg["tools"])
    assert m.get("s", t["task_id"])["status"] == "waiting_user"
    m.close()
checks.append("waiting_user_releases_lease_and_survives_restart")
print("WAITING_USER_PASS")

"""Persistent session-scoped task state and worker lease protocol."""

import hashlib
import json
import secrets
import sqlite3
import time
import uuid

import jsonschema

from .delegation import match_task

TERMINAL = {"completed", "failed", "cancelled"}


class TaskManager:
    def __init__(self, path, tools):
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(
            """
  CREATE TABLE IF NOT EXISTS tasks(session TEXT,id TEXT,body TEXT,PRIMARY KEY(session,id));
  CREATE TABLE IF NOT EXISTS calls(session TEXT,id TEXT,digest TEXT,receipt TEXT,PRIMARY KEY(session,id));
  CREATE INDEX IF NOT EXISTS task_queue ON tasks(json_extract(body,'$.status'),json_extract(body,'$.desired'));
  CREATE INDEX IF NOT EXISTS task_leases ON tasks(json_extract(body,'$.lease_deadline')) WHERE json_extract(body,'$.lease') IS NOT NULL;
  CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT,session TEXT,kind TEXT,body TEXT,injected INTEGER DEFAULT 0);
  """
        )
        self.db.execute(
            "CREATE INDEX IF NOT EXISTS events_session_seq ON events(session,seq)"
        )
        self.db.execute(
            "CREATE INDEX IF NOT EXISTS events_pending_delegation ON events(session,seq) WHERE injected=0 AND kind IN ('tool_response','task_event','delegation_receipt')"
        )
        self.db.commit()
        self.atomic = False
        self.schemas = {
            t["function"]["name"]: t["function"]["parameters"] for t in tools
        }
        for sid, raw in self.db.execute(
            "SELECT session,body FROM tasks WHERE json_extract(body,'$.status') NOT IN ('completed','failed','cancelled','waiting_backend','waiting_user','interrupted')"
        ).fetchall():
            t = json.loads(raw)
            if t["status"] != "paused" or t.get("lease"):
                t.update(
                    status="interrupted",
                    message="服务重启，原执行租约失效，需显式恢复。",
                    lease=None,
                )
                self.save(t)
                self.event(sid, "task_event", self.feedback(t))

    def save(self, t):
        t["updated_at"] = time.time()
        self.db.execute(
            "INSERT OR REPLACE INTO tasks VALUES(?,?,?)",
            (t["session"], t["task_id"], json.dumps(t, ensure_ascii=False)),
        )
        self.commit()

    def get(self, sid, tid):
        r = self.db.execute(
            "SELECT body FROM tasks WHERE session=? AND id=?", (sid, tid)
        ).fetchone()
        if not r:
            raise ValueError("任务不存在或不属于当前会话")
        return json.loads(r[0])

    def list(self, sid=None):
        rows = self.db.execute(
            "SELECT body FROM tasks" + (" WHERE session=?" if sid else ""),
            (sid,) if sid else (),
        )
        return [json.loads(r[0]) for r in rows]

    def public(self, t):
        return {k: v for k, v in t.items() if k not in {"lease", "worker"}}

    def feedback(self, t):
        body = {
            k: t[k]
            for k in ["task_id", "status", "revision", "message", "result", "artifacts"]
            if k in t
        } | {"type": "task_event"}
        if t.get("backend_model_used"):
            body["backend_model_used"] = t["backend_model_used"]
        if t.get("foreground_summary") is not None:
            body.update(result=t["foreground_summary"], result_is_summary=True)
        return body

    def event(self, sid, kind, body):
        c = self.db.execute(
            "INSERT INTO events(session,kind,body) VALUES(?,?,?)",
            (sid, kind, json.dumps(body, ensure_ascii=False)),
        )
        self.commit()
        return c.lastrowid

    def events(self, sid, after=0):
        return [
            dict(seq=q, kind=k, **json.loads(b))
            for q, k, b in self.db.execute(
                "SELECT seq,kind,body FROM events WHERE session=? AND seq>? ORDER BY seq",
                (sid, after),
            )
        ]

    def active_workers(self):
        return self.db.execute(
            "SELECT count(*) FROM tasks WHERE json_extract(body,'$.lease') IS NOT NULL"
        ).fetchone()[0]

    def injections(self, sid):
        rows = self.db.execute(
            "SELECT seq,kind,body FROM events WHERE session=? AND injected=0 AND kind IN ('tool_response','task_event','delegation_receipt') ORDER BY seq",
            (sid,),
        ).fetchall()
        # The browser still sees every progress event. The Thinker only
        # consumes the latest relevant event per task and revision per chunk.
        selected, latest, skipped = {}, {}, []
        for q, kind, raw in rows:
            if kind == "tool_response":
                selected[q] = "<tool_response>\n" + raw + "\n</tool_response>\n"
                continue
            data = json.loads(raw)
            body = data.get("content", data)
            tid = body.get("task_id")
            if (
                kind == "task_event"
                and body.get("status") == "running"
                and not body.get("summary_ready")
            ):
                skipped.append(q)
                continue
            if tid:
                task = self.get(sid, tid)
                if body.get("revision") != task["revision"] or (
                    body.get("summary_ready") and task["desired"] != "run"
                ):
                    skipped.append(q)
                    continue
                if tid in latest:
                    old = latest[tid]
                    skipped.append(old)
                    selected.pop(old)
                latest[tid] = q
                # The terminal report may arrive while the previous chunk
                # is executing. Check consumption here, after that chunk commits.
                if (
                    body.get("status") == "completed"
                    and task.get("summary_seq")
                    and self.db.execute(
                        "SELECT 1 FROM events WHERE session=? AND seq=? AND injected=1 AND json_extract(body,'$.result')=?",
                        (sid, task["summary_seq"], body.get("result")),
                    ).fetchone()
                ):
                    skipped.append(q)
                    latest.pop(tid)
                    continue
            if body.get("summary_ready"):
                # The model's spoken answer is ready. Keep the worker and UI
                # running until the full document finishes, without prompting
                # the Thinker to say "still working" instead of the answer.
                raw = json.dumps(
                    body | {"status": "completed", "message": "请直接口述结果摘要。"},
                    ensure_ascii=False,
                )
            selected[q] = raw + "\n"
        if skipped:
            self.db.executemany(
                "UPDATE events SET injected=-1 WHERE seq=?", [(q,) for q in skipped]
            )
            self.commit()
        return list(selected.items())

    def injected(self, seqs):
        self.db.executemany(
            "UPDATE events SET injected=1 WHERE seq=?", [(s,) for s in seqs]
        )
        self.commit()

    def commit(self):
        if not self.atomic:
            self.db.commit()

    def delegate(self, sid, delegation, backend_model=None, *, user_seq=-1):
        content = delegation["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("委派内容不能为空")
        call = dict(
            id=delegation["id"],
            input_seq=user_seq,
            opened_at=delegation.get("opened_at"),
            type="function",
            name="start_task",
            arguments={"goal": content},
        )
        return self.dispatch(
            sid, call, backend_model, receipt_kind="delegation_receipt"
        )

    def dispatch(self, sid, call, backend_model=None, *, receipt_kind="tool_response"):
        self.atomic = True
        try:
            self.db.execute("BEGIN")
            result = self._dispatch(sid, call, backend_model, receipt_kind)
            self.db.commit()
            return result
        except BaseException:
            self.db.rollback()
            raise
        finally:
            self.atomic = False

    def _dispatch(self, sid, call, backend_model, receipt_kind):
        cid = call.get("id")
        name = call.get("name")
        args = call.get("arguments")
        if not isinstance(cid, str) or not cid:
            raise ValueError("工具调用缺少 id")
        if call.get("type") != "function":
            raise ValueError("工具调用 type 必须为 function")
        if name not in self.schemas:
            raise ValueError("未知工具 " + str(name))
        if isinstance(args, str):
            args = json.loads(args)
        jsonschema.validate(args, self.schemas[name])
        digest = hashlib.sha256(
            json.dumps([name, args], ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()
        prev = self.db.execute(
            "SELECT digest,receipt FROM calls WHERE session=? AND id=?", (sid, cid)
        ).fetchone()
        if prev:
            if prev[0] != digest:
                raise ValueError("同一工具 id 被用于不同参数")
            return json.loads(prev[1])
        delegated = receipt_kind == "delegation_receipt"
        reuse = False
        if delegated and name == "start_task":
            action, prior = match_task(
                self.list(sid),
                args["goal"],
                backend_model,
                call.get("input_seq", -1),
                time.time(),
            )
            if action == "reuse":
                t = prior
                reuse = True
            elif action == "revise":
                name = "update_task"
                args = args | {"task_id": prior["task_id"]}
        if not reuse and name == "start_task":
            t = dict(
                delegated=delegated,
                input_seq=call.get("input_seq", -1),
                tag_opened_at=call.get("opened_at"),
                queued_at=time.time(),
                session=sid,
                task_id="task_" + uuid.uuid4().hex[:8],
                goal=args["goal"],
                revision=1,
                status="waiting_backend",
                message="任务已创建，等待后台 worker 领取。",
                artifacts=[],
                lease=None,
                desired="run",
            )
            if backend_model is not None:
                t["backend_model"] = backend_model
            self.save(t)
        elif not reuse:
            t = self.get(sid, args["task_id"])
            if name == "update_task":
                if t["status"] == "cancelled":
                    raise ValueError("已取消任务不能更新，请新建任务")
                paused = t["desired"] == "pause"
                t.update(
                    goal=args["goal"],
                    revision=t["revision"] + 1,
                    status="paused" if paused else "waiting_backend",
                    message="要求已更新，旧版本结果将被拒绝。",
                    lease=None,
                )
                t.update(input_seq=call.get("input_seq", -1), queued_at=time.time())
                for field in (
                    "summary_seq",
                    "summary_ready",
                    "claimed_at",
                    "finished_at",
                    "worker",
                    "lease_deadline",
                ):
                    t.pop(field, None)
                t["artifacts"] = []
                t.pop("result", None)
                t.pop("foreground_summary", None)
                t.pop("backend_model_used", None)
                self.save(t)
            elif name == "control_task":
                a = args["action"]
                if a == "pause":
                    if t["status"] in TERMINAL:
                        raise ValueError("已结束任务不能暂停")
                    t.update(
                        desired="pause",
                        status="pausing" if t.get("lease") else "paused",
                        message="已请求暂停。" if t.get("lease") else "任务已暂停。",
                    )
                elif a == "resume":
                    if t["desired"] != "pause" and t["status"] != "interrupted":
                        raise ValueError("只能恢复已暂停或中断的任务")
                    t.update(
                        desired="run",
                        status="resuming" if t.get("lease") else "waiting_backend",
                        message=(
                            "已请求恢复，等待 worker 确认。"
                            if t.get("lease")
                            else "任务已重新排队。"
                        ),
                    )
                else:
                    if t["status"] not in TERMINAL:
                        t.update(
                            desired="cancel",
                            status="cancelling" if t.get("lease") else "cancelled",
                            message=(
                                "已请求取消，等待 worker 确认。"
                                if t.get("lease")
                                else "任务已取消。"
                            ),
                        )
                self.save(t)
        receipt = {
            (
                "delegation_id"
                if receipt_kind == "delegation_receipt"
                else "tool_call_id"
            ): cid,
            "content": self.feedback(t) | {"goal": t["goal"]},
        }
        self.db.execute(
            "INSERT INTO calls VALUES(?,?,?,?)",
            (sid, cid, digest, json.dumps(receipt, ensure_ascii=False)),
        )
        self.commit()
        if reuse:
            self.event(
                sid,
                "delegation_reused",
                dict(task_id=t["task_id"], revision=t["revision"], status=t["status"]),
            )
        else:
            self.event(sid, receipt_kind, receipt)
        return receipt

    def expire(self):
        now = time.time()
        rows = self.db.execute(
            "SELECT body FROM tasks WHERE json_extract(body,'$.lease') IS NOT NULL AND json_extract(body,'$.lease_deadline') < ?",
            (now,),
        ).fetchall()
        for (raw,) in rows:
            t = json.loads(raw)
            if t["status"] not in TERMINAL:
                t.update(
                    status="interrupted",
                    lease=None,
                    message="后台心跳超时，执行状态未知；不会自动重试，以免重复副作用。",
                )
                self.save(t)
                self.event(t["session"], "task_event", self.feedback(t))

    def claim(self, worker):
        self.expire()
        row = self.db.execute(
            "SELECT body FROM tasks WHERE json_extract(body,'$.status')='waiting_backend' AND json_extract(body,'$.desired')='run' ORDER BY rowid LIMIT 1"
        ).fetchone()
        if not row:
            return None
        t = json.loads(row[0])
        now = time.time()
        t.update(
            lease=secrets.token_urlsafe(24),
            worker=worker,
            claimed_at=now,
            lease_deadline=now + 30,
            status="running",
            message="后台已领取任务。",
        )
        self.save(t)
        self.event(t["session"], "task_event", self.feedback(t))
        return t

    def report(
        self,
        session,
        task_id,
        revision,
        lease,
        status=None,
        message=None,
        result=None,
        artifacts=None,
        foreground_summary=None,
        backend_model_used=None,
        summary_ready=False,
    ):
        sid, tid = session, task_id
        self.expire()
        t = self.get(sid, tid)
        if (
            t["revision"] != revision
            or not t.get("lease")
            or not secrets.compare_digest(t["lease"], lease)
        ):
            raise ValueError("过期或错误的任务版本/租约")
        allowed = {
            "running",
            "paused",
            "cancelled",
            "waiting_user",
            "completed",
            "failed",
        }
        if status and status not in allowed:
            raise ValueError("无效的后台状态")
        if message is not None and (
            not isinstance(message, str) or len(message) > 16384
        ):
            raise ValueError("message 最多 16384 字符")
        if result is not None and (not isinstance(result, str) or len(result) > 16384):
            raise ValueError("result 最多 16384 字符；大型结果请使用产物引用")
        if foreground_summary is not None and (
            not isinstance(foreground_summary, str)
            or not foreground_summary.strip()
            or len(foreground_summary) > 256
        ):
            raise ValueError(
                "foreground_summary 必须为1到256字符的前台摘要；完整结果放result/产物"
            )
        if backend_model_used is not None and (
            not isinstance(backend_model_used, str)
            or not backend_model_used
            or len(backend_model_used) > 256
        ):
            raise ValueError("invalid backend model name")
        if artifacts is not None and (
            not isinstance(artifacts, list)
            or any(not isinstance(x, str) for x in artifacts)
        ):
            raise ValueError("artifacts 必须为字符串列表")
        if t["desired"] == "cancel" and status not in {None, "cancelled"}:
            raise ValueError("任务已请求取消，拒绝旧进展/结果")
        if t["desired"] == "pause" and status in {
            "running",
            "completed",
            "waiting_user",
        }:
            raise ValueError("任务已请求暂停，worker 应先确认 paused")
        if status == "paused" and t["desired"] != "pause":
            raise ValueError("没有对应的暂停请求")
        if status == "cancelled" and t["desired"] != "cancel":
            raise ValueError("没有对应的取消请求")
        if summary_ready and (
            status != "running" or not foreground_summary or t.get("summary_seq")
        ):
            raise ValueError("invalid interim summary")
        t["lease_deadline"] = time.time() + 30
        if status:
            t["status"] = status
        if message is not None:
            t["message"] = message
        if result is not None:
            t["result"] = result
        if artifacts is not None:
            t["artifacts"] = artifacts
        if foreground_summary is not None:
            t["foreground_summary"] = foreground_summary
        if backend_model_used is not None:
            t["backend_model_used"] = backend_model_used
        if status in TERMINAL | {"waiting_user"}:
            t["lease"] = None
            t["finished_at"] = time.time()
            if status in {"failed", "cancelled"}:
                t.pop("foreground_summary", None)
        self.save(t)
        if (
            status
            or message is not None
            or result is not None
            or foreground_summary is not None
        ):
            body = self.feedback(t)
            if summary_ready:
                body["summary_ready"] = True
            seq = self.event(sid, "task_event", body)
            if summary_ready:
                t["summary_seq"] = seq
                self.save(t)
        return {
            "desired": t["desired"],
            "status": t["status"],
            "revision": t["revision"],
            "lease_seconds": 30,
        }

    def close_session(self, sid):
        for t in self.list(sid):
            if t["status"] not in TERMINAL:
                t.update(
                    desired="cancel",
                    status="cancelling" if t.get("lease") else "cancelled",
                    message="会话关闭，任务取消已请求。",
                )
                self.save(t)

    def close(self):
        self.db.close()

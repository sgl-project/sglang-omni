"""Exercise model routing, repairs and exhausted failures over HTTP transport."""

import asyncio
import inspect
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live import responses_backend as backend


def response(text):
    return {
        "status": "completed",
        "output": [
            {
                "type": "message",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
    }


VALID = json.dumps(
    {"status": "completed", "result": "1591", "foreground_summary": "结果是1591。"}
)


class Context:
    def __init__(self, selected):
        self.backend_model = selected
        self.identity = {"task_id": "test", "revision": 1}
        self.messages = []

    async def checkpoint(self):
        pass

    async def progress(self, message):
        self.messages.append(message)


async def run_case(
    responder, selected=None, primary_timeout=2, extra_models=(), goal="计算37乘43"
):
    real_client = httpx.AsyncClient
    calls = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "config").mkdir()
        (root / "key").write_text("unit-test-key")
        cfg = dict(
            model="gpt-test-primary",
            fallback_models=["gpt-test-fallback"],
            allowed_models=["gpt-test-primary", "gpt-test-fallback", *extra_models],
            base_url="http://provider.test/v1/",
            key_file=str(root / "key"),
            timeout_seconds=10,
            primary_timeout_seconds=primary_timeout,
            max_completion_tokens=1024,
        )
        (root / "config/responses_backend.json").write_text(json.dumps(cfg))

        async def provider(request):
            payload = json.loads(request.content)
            calls.append(payload)
            if len(calls) == 1 and payload["model"] == "gpt-test-primary":
                assert request.extensions["timeout"]["read"] == primary_timeout
            value = responder(payload, len(calls))
            return await value if inspect.isawaitable(value) else value

        def client(**kwargs):
            return real_client(**kwargs, transport=httpx.MockTransport(provider))

        ctx = Context(selected)
        error = result = None
        with (
            patch.object(backend, "ROOT", root),
            patch.object(backend.httpx, "AsyncClient", client),
            patch.dict(
                backend.os.environ, {"DUPLEX_BACKEND_MODEL": "gpt-test-primary"}
            ),
        ):
            try:
                result = await backend.handle(goal, ctx)
            except httpx.HTTPError as exc:
                error = exc
        record = json.loads(
            (root / "results/responses_backend_jobs/test-r1/result.json").read_text()
        )
    return result, record, calls, error


async def main():
    result, record, calls, error = await run_case(
        lambda p, n: httpx.Response(200, json=response(VALID))
    )
    assert (
        not error
        and result["backend_model_used"] == "gpt-test-primary"
        and len(calls) == 1
    )
    assert not record["fallback_used"]

    def limited(payload, index):
        if index == 1:
            return httpx.Response(429, json={"error": {"code": "rate_limit_exceeded"}})
        return httpx.Response(200, json=response("37 × 43 = 1591。"))

    result, record, calls, error = await run_case(limited)
    assert not error and [p["model"] for p in calls] == [
        "gpt-test-primary",
        "gpt-test-fallback",
    ]
    assert (
        record["fallback_used"] and result["backend_model_used"] == "gpt-test-fallback"
    )
    assert (
        "plain_answer_wrapped" in record["repairs"]
        and "1591" in result["foreground_summary"]
    )
    assert record["attempts"][0]["http_status"] == 429

    for code in (400, 401, 403, 422):
        result, record, calls, error = await run_case(
            lambda p, n: httpx.Response(code, json={"error": {"code": "invalid"}})
        )
        assert error and result is None and len(calls) == 1

    def timed_out(payload, index):
        if index == 1:
            raise httpx.ReadTimeout("test timeout")
        return httpx.Response(200, json=response(VALID))

    result, record, calls, error = await run_case(timed_out)
    assert (
        not error
        and result["backend_model_used"] == "gpt-test-fallback"
        and len(calls) == 2
    )

    stopped = asyncio.Event()

    async def slow_primary(payload, index):
        if index == 1:
            try:
                await asyncio.sleep(10)
            finally:
                stopped.set()
        return httpx.Response(200, json=response(VALID))

    result, record, calls, error = await run_case(slow_primary, primary_timeout=0.01)
    assert stopped.is_set() and not error and len(calls) == 2
    assert result["backend_model_used"] == "gpt-test-fallback"

    def truncated(payload, index):
        if index < 3:
            return httpx.Response(200, json=response('{"result":"半段内容'))
        assert payload["model"] == "gpt-test-fallback" and "tools" not in payload
        assert "半段内容" in payload["input"][0]["content"]
        return httpx.Response(
            200,
            json=response(
                json.dumps(
                    {
                        "status": "completed",
                        "result": "原始结果不完整，请重试。",
                        "foreground_summary": "原始结果不完整，请重试。",
                    }
                )
            ),
        )

    result, record, calls, error = await run_case(truncated)
    assert not error and len(calls) == 3 and result["status"] == "waiting_user"
    assert "model_reformatted" in record["repairs"]
    assert "truncated_result_marked_incomplete" in record["repairs"]
    assert [a["stage"] for a in record["attempts"]] == ["answer", "answer", "reformat"]

    result, record, calls, error = await run_case(
        lambda p, n: httpx.Response(200, json=response(VALID)), "gpt-test-fallback"
    )
    assert not error and len(calls) == 1 and calls[0]["model"] == "gpt-test-fallback"

    result, record, calls, error = await run_case(
        lambda p, n: httpx.Response(503, json={"error": {"code": "unavailable"}})
    )
    assert (
        error
        and result is None
        and len(calls) == 2
        and record["outcome"] == "aborted_or_failed"
    )
    print(
        "RESPONSES_FAILOVER_PASS: primary, rate/timeout fallback, parse repair, one reformat, explicit fallback, exhausted failure"
    )


if __name__ == "__main__":
    asyncio.run(main())

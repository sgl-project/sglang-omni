"""Keep public answers link-free while retaining private provider provenance."""

import asyncio
import json

import httpx
import jsonschema

from test_responses_failover import response, run_case
from sglang_omni.models.llada3_live.duplex_live.backend_result import SCHEMA
from sglang_omni.models.llada3_live.duplex_live.no_links import public_answer, strip_links


async def main():
    for text in [
        "参考[官方资料](https://example.com/a_(b))，结论有效。",
        "访问 https://example.com/a，或 www.example.org。",
        "来源 example.gov.cn，已核实。",
        "[资料][one]\n[one]: https://example.com/a",
        '<a href="https://example.com">资料</a> <https://example.com>',
    ]:
        clean = strip_links(text)
        assert "https:" not in clean and "example." not in clean, clean
    assert (
        strip_links("金额三十七元，日期十二月二十一日。")
        == "金额三十七元，日期十二月二十一日。"
    )
    for status in ["completed", "waiting_user"]:
        clean = public_answer(
            dict(
                status=status,
                result="https://example.com",
                foreground_summary="example.com",
            )
        )
        jsonschema.validate(clean, SCHEMA)

    def provider(payload, _):
        assert "简体中文" in payload["instructions"]
        assert "当前北京时间" in payload["instructions"]
        assert payload["tools"] == [{"type": "web_search"}]
        assert "web_search_call.action.sources" in payload["include"]
        body = response(
            json.dumps(
                dict(
                    status="waiting_user",
                    result="请查看[资料](https://example.com)，并补充城市。",
                    foreground_summary="请补充城市。参考 example.com",
                ),
                ensure_ascii=False,
            )
        )
        body["output"][0]["content"][0]["annotations"] = [
            dict(type="url_citation", url="https://example.com", title="官方资料")
        ]
        return httpx.Response(200, json=body)

    result, record, calls, error = await run_case(provider)
    assert not error and len(calls) == 1
    assert result["status"] == "waiting_user" and not result["artifacts"]
    assert "example.com" not in result["result"] + result["foreground_summary"]
    assert record["sources"][0]["url"] == "https://example.com"
    print(
        "BACKEND_PUBLIC_ANSWER_PASS: public cleaning, waiting_user, private sources, Chinese search instructions"
    )


if __name__ == "__main__":
    asyncio.run(main())

# SPDX-License-Identifier: Apache-2.0
"""The Chinese text normalizer that every Talker stream shares, called from many synthesis threads."""

from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("wetext")

from sglang_omni.models.llada3_live.talker.infer_reindex import (  # noqa: E402
    get_shared_wetext_zh,
)

TEXTS = [
    "今天是2026年12月30日",
    "气温零下5度",
    "电话号码是13800138000",
    "增长了3.5%",
    "共计1234元",
    "比分为3:2",
    "下午3点45分出发",
    "第2名",
]
STREAMS = 8
ROUNDS = 50


def test_shared_normalizer_gives_each_thread_the_serial_result() -> None:
    normalizer = get_shared_wetext_zh()
    expected = [normalizer.normalize(text) for text in TEXTS]

    def stream(offset: int) -> list[str]:
        order = TEXTS[offset:] + TEXTS[:offset]
        return [normalizer.normalize(text) for _ in range(ROUNDS) for text in order]

    with ThreadPoolExecutor(STREAMS) as pool:
        results = list(pool.map(stream, range(STREAMS)))
    for offset, result in enumerate(results):
        order = expected[offset:] + expected[:offset]
        assert result == order * ROUNDS

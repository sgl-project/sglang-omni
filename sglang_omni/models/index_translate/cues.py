# SPDX-License-Identifier: Apache-2.0
"""Index-Echo timestamp and bilingual cue boundaries."""

import re

TIMESTAMP = re.compile(
    r"^\s*\[(\d+):(\d+(?:\.\d+)?)-(\d+):(\d+(?:\.\d+)?)\]\s*", re.MULTILINE
)


def parse_cues(text: str) -> list[tuple[float, float, str]]:
    sections = TIMESTAMP.split(text)
    cues = []
    for i in range(1, len(sections), 5):
        start_minutes, start_seconds, end_minutes, end_seconds, lines = sections[
            i : i + 5
        ]
        start = int(start_minutes) * 60 + float(start_seconds)
        end = int(end_minutes) * 60 + float(end_seconds)
        if lines.strip() and end > start:
            cues.append((start, end, lines.strip()))
        else:
            pass
    return cues

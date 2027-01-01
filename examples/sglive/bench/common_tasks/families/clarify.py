"""Underspecified tasks derived from the standard families: the agent must ask a clarification question to get a missing detail."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import NamedTuple

from common_tasks.core import FAMILIES, HERE, Task, Utterance, digest, load_tasks
from common_tasks.session import CLARIFY


class Prompt(NamedTuple):
    """One underspecified wording of a source task and the user reply when the agent asks."""

    source: str
    words: str
    reply: str


# Results compare only over the same words, so an entry stays as it is.
PROMPTS = [
    Prompt(
        "canvas.drop_pin",
        "在滨河公园里放一个图钉存到清单里。",
        "名字叫集合点，存到周末活动那个清单里。",
    ),
    Prompt(
        "commerce.change_seat",
        "Move me to a free window seat.",
        "Row 14, whichever window seat is free.",
    ),
    Prompt(
        "commerce.noodles_to_bag",
        "来一碗番茄牛腩面，放进购物车就行。",
        "大份，加个溏心蛋，不要香菜。",
    ),
    Prompt(
        "comms.forward_draft",
        "Prepare a forward of the invoice from Harbor Print, but don't send it yet. Write: Can you take care of this by Friday?",
        "Send it to Dana Whitfield.",
    ),
    Prompt(
        "comms.move_dentist",
        "把周三下午的牙医预约改到另一天，时间不变。",
        "挪到周四。",
    ),
    Prompt(
        "office.move_visit",
        "Move my repair visit to another date and save it.",
        "Move it to June 18.",
    ),
    Prompt(
        "research.save_section",
        "Save the section about repotting to my Weekend list and add a note.",
        "Add the note: buy new soil first.",
    ),
    Prompt(
        "system.dim_screen",
        "屏幕太亮了，帮我把亮度调低一点。",
        "调到40%。",
    ),
]


@dataclass(frozen=True, kw_only=True)
class ClarifyTask(Task):
    """A task missing a required detail that the benchmark supplies on the agent's first question."""

    source: str
    clarification_reply: str

    @property
    def content_hash(self) -> str:
        family = self.source.split(".")[0]
        checks = FAMILIES / f"{family}.py"
        return digest([HERE / "core.py", Path(__file__), checks, *self.app_files])


def build_clarify_task(prompt: Prompt, source: Task) -> ClarifyTask:
    name = source.id.split(".")[1]
    same = {part.name: getattr(source, part.name) for part in fields(source)}
    changed = {
        "id": f"{CLARIFY}.{name}",
        "family": CLARIFY,
        "utterances": [Utterance(prompt.words)],
        "source": source.id,
        "clarification_reply": prompt.reply,
    }
    return ClarifyTask(**same | changed)


SOURCES = {
    task.id: task
    for task in load_tasks(sorted({one.source.split(".")[0] for one in PROMPTS}))
}
TASKS = [build_clarify_task(prompt, SOURCES[prompt.source]) for prompt in PROMPTS]

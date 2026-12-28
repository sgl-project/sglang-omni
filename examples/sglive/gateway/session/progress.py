"""Answer progress questions from the running screen task's own events."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from gateway.bar.state import (
    PROGRESS_PARTS,
    ROW_NAME,
    describe,
    feedback_label,
    one_line,
)

MAX_REPORTED_UPDATES = 3
SENTENCE_END_CHINESE = "。！？"
SENTENCE_END_LATIN = ".!?"
TRIMMED_TRAILING_PUNCTUATION = "。；.;"


class CurrentProgress(Protocol):
    def __call__(self) -> TaskProgress | None: ...


def store_update(updates: dict[str, str], item_key: str, text: str) -> None:
    if item_key in updates:
        updates.pop(item_key)
    else:
        pass
    updates[item_key] = text
    while len(updates) > MAX_REPORTED_UPDATES:
        updates.pop(next(iter(updates)))


@dataclass
class TaskProgress:
    """Keep a short description, never the typed text, URL or error message."""

    desktop: bool = False
    settled_updates: dict[str, str] = field(default_factory=dict)
    pending_updates: dict[str, str] = field(default_factory=dict)
    has_action_after_update: bool = False
    action_id: int | None = None
    action: dict[str, str | int | float] | None = None
    step: int = -1
    status: str = ""

    def record_update(self, text: str) -> None:
        update_line = one_line(text)
        if not update_line:
            return
        else:
            pass
        match = ROW_NAME.match(update_line)
        item_key = match[1] if match else update_line
        # Note (Zihao Wang): updates reported while the latest action is still unconfirmed are retracted if feedback contradicts that action.
        target_updates = (
            self.pending_updates
            if self.action_id is not None and self.status == "succeeded"
            else self.settled_updates
        )
        store_update(target_updates, item_key, update_line)
        self.has_action_after_update = False

    def record_action(
        self,
        action: dict[str, str | int | float] | None,
        *,
        action_id: int | None,
        status: str,
        step: int = -1,
    ) -> None:
        if (
            action_id is not None
            and self.action_id is not None
            and action_id < self.action_id
        ):
            return
        elif action_id is not None and action_id == self.action_id:
            self.status = status
            if status != "succeeded":
                self.pending_updates.clear()
                self.has_action_after_update = True
            else:
                pass
        elif not action or action["action"] == "wait" or status == "no_effect":
            return
        else:
            for item_key, update_text in self.pending_updates.items():
                store_update(self.settled_updates, item_key, update_text)
            self.pending_updates.clear()
            # Note (Zihao Wang): a window change can produce only a skipped action, with no preceding click.
            # A macOS accessibility label can contain the value of a text field.
            fields = {"action", "dy", "key", "ms", "index"}
            if not self.desktop:
                fields.update(("element", "target"))
            else:
                pass
            self.action = {
                name: value for name, value in action.items() if name in fields
            }
            self.step, self.action_id = step, action_id
            self.status = status
            self.has_action_after_update = True

    def answer(self, chinese: bool) -> str:
        merged_updates: dict[str, str] = {}
        for item_key, update_text in self.settled_updates.items():
            store_update(merged_updates, item_key, update_text)
        for item_key, update_text in self.pending_updates.items():
            store_update(merged_updates, item_key, update_text)
        reported_lines = list(merged_updates.values())
        if reported_lines:
            prefix_lines = [
                line.rstrip(TRIMMED_TRAILING_PUNCTUATION) or line
                for line in reported_lines[:-1]
            ]
            reported_summary = ("；" if chinese else "; ").join(
                [*prefix_lines, reported_lines[-1]]
            )
        else:
            reported_summary = ""
        if reported_summary and (
            not self.has_action_after_update or self.action is None
        ):
            return reported_summary
        elif self.action is None:
            return (
                "还在查看屏幕，暂时没有操作结果。"
                if chinese
                else "I'm still checking the screen. No action result yet."
            )
        else:
            kind = self.action["action"]
        if kind in ("type", "type_text", "append"):
            action = "输入文字" if chinese else "enter text"
        elif kind == "goto":
            action = "打开网页" if chinese else "open a page"
        elif kind == "select":
            action = "选择选项" if chinese else "select an option"
        elif kind == "open_app":
            action = "打开应用" if chinese else "open an app"
        else:
            action = one_line(describe(dict(self.action), chinese))
        if self.step >= 0:
            step = f"第 {self.step + 1} 步" if chinese else f"Step {self.step + 1}"
        else:
            step = "上一步" if chinese else "Last step"
        if self.status == "succeeded":
            result = "还没确认结果" if chinese else "Result unconfirmed"
        else:
            result = feedback_label(self.status, chinese)
        attempt_summary = f"{step} · {action} · {result}"
        reported, attempt = PROGRESS_PARTS[0 if chinese else 1]
        if not reported_summary:
            return attempt_summary
        elif chinese:
            if reported_summary[-1] in SENTENCE_END_CHINESE:
                separator = ""
            elif reported_summary[-1] in SENTENCE_END_LATIN:
                separator = " "
            else:
                separator = "。"
            return f"{reported}{reported_summary}{separator}{attempt}{attempt_summary}"
        else:
            if reported_summary[-1] in SENTENCE_END_CHINESE + SENTENCE_END_LATIN:
                separator = " "
            else:
                separator = ". "
            return f"{reported}{reported_summary}{separator}{attempt}{attempt_summary}"

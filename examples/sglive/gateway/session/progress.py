"""Answer progress questions from the running screen task's own events."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from gateway.bar.state import describe, feedback_label, one_line


class CurrentProgress(Protocol):
    def __call__(self) -> TaskProgress | None: ...


@dataclass
class TaskProgress:
    """Keep a short description, never the typed text, URL or error message."""

    desktop: bool = False
    update: str = ""
    action_id: int | None = None
    action: dict[str, str | int | float] | None = None
    step: int = -1
    status: str = ""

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
            self.status, self.update = status, ""
        elif not action or action["action"] == "wait" or status == "no_effect":
            return
        else:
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
            self.status, self.update = status, ""

    def answer(self, chinese: bool) -> str:
        if self.update:
            return self.update
        elif not self.action:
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
        return f"{step} · {action} · {result}"

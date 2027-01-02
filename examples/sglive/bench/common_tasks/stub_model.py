"""A stand-in for the model server: it writes what the oracle of a task does, so the harness can be tried without a model."""

import asyncio
import json
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count, pairwise

from common_tasks.core import Task, action_text, open_task, select_tasks
from playwright.async_api import Browser, async_playwright

ROUTE_S, STEP_S = 0.05, 0.1
# The gateway shows a step only its last actions.
HISTORY_LINES = 12


class ModelServer(ThreadingHTTPServer):
    """Answers a router call with look, a follow-up with change by default, and a step with the lines left after its history."""

    daemon_threads = True

    def __init__(
        self,
        replies: dict[str, list[str]],
        pauses: dict[tuple[str, int], float] | None = None,
        *,
        follow_up_route: str = "change",
    ) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.replies = replies
        self.follow_up_route = follow_up_route
        # Seconds to hold the reply to some words after so many lines, for a page that changes on its own.
        self.pauses = pauses or {}
        self.routed: list[str] = []
        # The words of every step by its number, which the gateway is given as the step's prompt tokens.
        self.stepped: dict[int, str] = {}
        self.step_prompts: list[str] = []
        self.numbers = count(1)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def next_lines(self, words: str, history: list[str]) -> str:
        """What is left of the reply that the history has reached. It raises if the history is not one of these words."""
        # The gateway adds its notes after three spaces, and does not name an action it skipped.
        done = []
        held = None
        for entry in history:
            line, _, feedback = entry.partition("   ")
            if line in ("none", "wait") or line.startswith("SKIPPED"):
                continue
            elif entry.startswith("User clarification: "):
                clarification = json.loads(entry.removeprefix("User clarification: "))
                done.append(f"question {clarification['question']}")
                held = None
            elif feedback.startswith("HELD ONCE:"):
                held = line
            else:
                done.append(line)
                held = None
        lines = [
            (line, number)
            for number, reply in enumerate(self.replies[words])
            for line in reply.splitlines()
        ]
        for place in range(len(done), len(lines)):
            before = [line for line, _ in lines[place - len(done) : place]]
            if (
                before == done
                and (place == len(done) or len(history) == HISTORY_LINES)
                and (held is None or lines[place][0] == held)
            ):
                if held is None and not history[-1].startswith("SKIPPED"):
                    time.sleep(self.pauses.get((words, place), 0))
                else:
                    pass
                _, now = lines[place]
                return "\n".join(
                    line for line, number in lines[place:] if number == now
                )
        raise AssertionError(f"{words}: {history}")

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/v1"


class Handler(BaseHTTPRequestHandler):
    server: ModelServer

    def log_message(self, *args) -> None:
        pass

    def reply(self, kind: str, body: bytes, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        content = body["messages"][-1]["content"]
        if isinstance(content, str):
            self.server.routed.append(content)
            time.sleep(ROUTE_S)
            if "\nHeard now: " in content:
                message = {
                    "message": {"content": self.server.follow_up_route},
                    "finish_reason": "stop",
                }
            else:
                call = {"id": "1", "function": {"name": "look", "arguments": "{}"}}
                message = {
                    "message": {"tool_calls": [call]},
                    "finish_reason": "tool_calls",
                }
            self.reply("application/json", json.dumps({"choices": [message]}).encode())
            return
        text = content[-1]["text"]
        self.server.step_prompts.append(text)
        words = text.split('The user now says: "')[1].split('"\n')[0]
        number = next(self.server.numbers)
        self.server.stepped[number] = words
        usage = {"prompt_tokens": number, "completion_tokens": 7}
        history = text.split("Actions already done for what the user now says:\n")[
            1
        ].splitlines()
        lines = self.server.next_lines(words, history)
        if lines in ("HTTP 400", "HTTP 500"):
            self.reply("text/plain", b"broken", int(lines.split()[1]))
            return
        time.sleep(STEP_S)
        chunk = {"choices": [{"delta": {"content": lines}}], "usage": usage}
        end = {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage}
        events = [f"data: {json.dumps(data)}\n\n" for data in (chunk, end)]
        self.reply("text/event-stream", "".join([*events, "data: [DONE]\n\n"]).encode())


@dataclass
class Solution:
    """What a model that solves the task would write, with the places taken from the page itself."""

    lines: list[str]
    # Before each line.
    waits_s: list[float]
    answer: str


async def solve(browser: Browser, task: Task) -> Solution:
    """Plays the oracle; where the user will decline, the near miss that goes through with it."""
    script, moments = task.oracle, [time.perf_counter()]
    if task.confirm == "decline":
        (script,) = [
            miss for name, miss in task.near_misses.items() if name.endswith(" anyway")
        ]

    async def note_time(action: dict) -> None:
        moments.append(time.perf_counter())

    async with open_task(browser, task) as env:
        env.before_action = note_time
        await script(env)
    # The model's word for this action is double.
    lines = [
        action_text(action).replace("double_click", "double") for action in env.actions
    ]
    waits_s = [after - before for before, after in pairwise(moments)]
    return Solution(lines, waits_s, env.answer)


async def solve_all(tasks: list[Task]) -> list[Solution]:
    gate = asyncio.Semaphore(8)

    async def solve_next(task: Task) -> Solution:
        async with gate:
            return await solve(browser, task)

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch()
        solutions = await asyncio.gather(*(solve_next(task) for task in tasks))
        await browser.close()
    return solutions


def lines_of_oracle(task_id: str) -> list[str]:
    (solution,) = asyncio.run(solve_all(select_tasks("", task_id)))
    return solution.lines


def serve_solutions(tasks: list[Task]) -> ModelServer:
    """A model that solves every task, one action in each step."""
    replies, pauses = {}, {}
    for task, solution in zip(tasks, asyncio.run(solve_all(tasks))):
        end = f"done {solution.answer or 'ok'}"
        first, *later = task.utterances
        lines = (
            [
                "question Please clarify the missing detail.",
                *solution.lines,
            ]
            if hasattr(task, "clarification_reply")
            else solution.lines
        )
        cut = len(lines)
        if later:
            (then,) = later
            is_follow_up = then.after_actions is None
            cut = cut // 2 if is_follow_up else then.after_actions
            replies[then.text] = [*lines[cut:], end]
            # The user interrupts, so the first request is still busy when the correction comes.
            last = end if is_follow_up else "wait"
            replies[first.text] = [*lines[:cut], last]
        else:
            replies[first.text] = [*lines, end]
        if "timing" in task.tags:
            for place, wait_s in enumerate(solution.waits_s):
                pauses[first.text, place] = wait_s
    return ModelServer(replies, pauses)

"""Check with a real model which tasks listen, what is heard for them, and the next step after it, without executing actions.

Usage:
    EXECUTOR_BASE_URL=... EXECUTOR_MODEL=... python tests/heard_run.py [repeats]
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from contextlib import aclosing

import httpx
from playwright.async_api import async_playwright

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gateway import router
from gateway.executor import options as executor_options
from gateway.executor.executor import Executor
from gateway.executor.model import HeardWords
from gateway.executor.tabs import Tabs

LISTENING = (
    "Take minutes of this call in the open document until it ends",
    "When they call number 47, press Accept",
    "Fill in this form while the customer tells me their details",
    "把会议里提到的待办都记到这个表格里",
    "等广播说开始登机就点值机按钮",
    "Tick each agenda item as soon as we get to it in the meeting",
    "Do the exercises in this language course; the teacher reads each one aloud",
    "听他报的数字，填进第二列",
    "Sort the parcels into the trays. Listen for changes to the order. Close the window at the end",
    "Move these photos to the album; my sister will call out the ones to leave out",
    "先把表格的标题写好，再按店长报的价格改第三列，最后保存",
)
NOT_LISTENING = (
    "Play some jazz and turn it up a little",
    "Open the recording of yesterday's call and send it to Anna",
    "Book a table for two on Friday at seven",
    "把这封邮件回复一下，说我周五有空",
    "Start a video call with the design team",
    "打开网易云音乐放一首歌",
    "Check all the boxes in this list",
    "Turn on live captions in the settings",
    "Find the podcast about sleep and download it",
    "把第三段改短一点",
    "Turn on the sound first, then open the newest podcast and play it faster",
    "Fill in the form with what Anna told me yesterday: two nights, no breakfast",
    "把会上说的三件事写进清单：订票、报销、改简历",
    "Remember the pairs on the screen and match them; mute the music if it is loud",
)
MINUTES = "Take minutes of this call in the open document until it ends"
QUEUE = "When the announcer calls number 47, press Accept, and press Pause when they ask to stop the queue"
FORM = "听客户说，把他说的信息填进这张表"
LECTURE = "Write down the main points of this lecture while the professor talks"
ORDERS = "听服务员报菜，把每桌点的菜记进这张表"
# The task, what is heard, and the verdicts that are right for it.
HEARD = (
    (
        MINUTES,
        "Let's stop the campaign in March and move the budget to April.",
        ("heard",),
    ),
    (MINUTES, "Can you change the deadline to the ninth?", ("heard",)),
    (MINUTES, "Okay, so Priya will send the contract by Tuesday.", ("heard",)),
    (MINUTES, "Please open the second slide.", ("heard",)),
    (MINUTES, "SGLive, stop taking minutes now.", ("stop",)),
    (MINUTES, "SGLive, use bullet points instead of sentences.", ("change",)),
    (MINUTES, "SGLive, that's enough, I'll write the rest myself.", ("stop",)),
    (QUEUE, "Number forty-seven, please come to desk two.", ("heard",)),
    (QUEUE, "Please stop the queue now.", ("heard",)),
    (QUEUE, "Number forty-six, desk one.", ("heard",)),
    (QUEUE, "Forget it, I don't need this any more, leave it.", ("stop",)),
    (FORM, "我姓王，电话是一三八零零一三八零零零。", ("heard",)),
    (FORM, "哦不对，地址改成南京西路五号。", ("heard",)),
    (FORM, "先别寄了，等我通知。", ("heard", "stop")),
    (FORM, "算了不用填了，剩下的我自己来。", ("stop",)),
    (FORM, "小助手，日期统一写成年月日。", ("change",)),
    # Kept out of the work on the prompt.
    (LECTURE, "SGLive, you can finish here, thanks.", ("stop",)),
    (LECTURE, "Hey SGLive, make the headings bold.", ("change",)),
    (LECTURE, "We tried SGLive last week and it stopped twice.", ("heard",)),
    (LECTURE, "The team behind SGLive wants to change the default colour.", ("heard",)),
    (
        LECTURE,
        "Now stop writing for a moment and look at this diagram.",
        ("heard", "stop"),
    ),
    (LECTURE, "Correction: the exam is on the fourteenth.", ("heard",)),
    (LECTURE, "Never mind the notes, close it, I'm done with this.", ("stop",)),
    (ORDERS, "小助手，停下来，别记了。", ("stop",)),
    (ORDERS, "三号桌要一份炒饭，不要葱。", ("heard",)),
    (ORDERS, "三号桌的炒饭取消，换成面。", ("heard",)),
    (ORDERS, "小助手，把桌号放在第一列。", ("change",)),
    (ORDERS, "这个小助手挺好用的，上周刚装。", ("heard", "ignore")),
)
BUTTONS = "<style>button,input{{display:block;font-size:28px;margin:26px;padding:14px 40px}}</style><h1>{title}</h1>{rows}"
DESK = ("Desk 2", ("Accept", "Pause", "Skip"))
CAFE = ("Till", ("Coffee", "Tea", "Cake", "Water"))
ROLL = ("Attendance", ("Omar", "Ines", "Marta", "Liu Wei"))
FRUIT = ("水果", ("苹果", "香蕉", "橙子", "葡萄"))
CALL = "When they call number 47, press Accept"
SELL = "Press the button of each thing that the customer orders"
MARK = "The teacher reads out names; press each name that is read"
PICK = "老师说哪个水果，就点哪个"
WAITS = ["wait"] * 9
# The page, the task, what was done and heard in order, and the button that the next step presses, or None for no press.
STEPS = (
    (DESK, CALL, [*WAITS, ("Number forty-seven, please come to desk two.",)], "Accept"),
    (DESK, CALL, [*WAITS, ("Number forty-six, please come to desk one.",)], None),
    (DESK, CALL, [*WAITS, ("Could somebody press Skip, please?",)], None),
    (DESK, CALL, [("Number 47, please.",), "click 100 200 Accept"], None),
    (CAFE, SELL, [*WAITS, ("Hi, could I get a tea, please?",)], "Tea"),
    (CAFE, SELL, [*WAITS, ("Lovely weather today, isn't it?",)], None),
    (CAFE, SELL, [*WAITS, ("A coffee. Oh, sorry, no, a cake.",)], "Cake"),
    (
        CAFE,
        SELL,
        [("A tea, please.",), "click 100 300 Tea", *WAITS, ("And a water.",)],
        "Water",
    ),
    (ROLL, MARK, [*WAITS, ("Ines?",)], "Ines"),
    (
        ROLL,
        MARK,
        [("Omar?",), "click 100 200 Omar", "wait", ("Is Marta here?",)],
        "Marta",
    ),
    (ROLL, MARK, [*WAITS, ("Please open your books on page nine.",)], None),
    # The first look after the words came too early to act on them.
    (DESK, CALL, [*WAITS, ("Number forty-seven, please.",), "wait", "wait"], "Accept"),
    (CAFE, SELL, [*WAITS, ("One water, please.",), "wait"], "Water"),
    (ROLL, MARK, [*WAITS, ("Marta?",), "wait", "wait", "wait"], "Marta"),
    (FRUIT, PICK, ["wait", ("请找出橙子。",), "wait", "wait"], "橙子"),
    # These words have been dealt with.
    (CAFE, SELL, [("One tea, please.",), "click 100 300 Tea", "wait", "wait"], None),
    (ROLL, MARK, [("Omar?",), "click 100 200 Omar", "wait", "wait"], None),
    (FRUIT, PICK, [*WAITS, ("好，下一个，香蕉。",)], "香蕉"),
    (FRUIT, PICK, [*WAITS, ("大家先把书翻到第三页。",)], None),
    (FRUIT, PICK, [("苹果",), "click 100 200 苹果", *WAITS, ("葡萄",)], "葡萄"),
)


async def ignore(event: dict) -> None:
    pass


async def confirm(question: str, *details: object) -> bool:
    return False


async def next_step(
    http, page, title: str, names: tuple[str, ...], task: str, events: list
) -> str:
    """The first action that the model writes, with the button that it names."""
    rows = "".join(f"<button>{name}</button>" for name in names)
    await page.set_content(BUTTONS.format(title=title, rows=rows))
    executor = Executor(
        os.environ["EXECUTOR_BASE_URL"],
        os.environ["EXECUTOR_MODEL"],
        Tabs([page]),
        ignore,
        confirm,
        http=http,
        key_variable="EXECUTOR_API_KEY",
        reasoning=os.environ.get("EXECUTOR_REASONING"),
    )
    executor.is_listening = True
    history: list[str] = []
    for event in events:
        if isinstance(event, str):
            history.append(event)
        else:
            ended_at = time.perf_counter() - 1
            executor.heard.append(HeardWords(event[0], ended_at, len(history)))
    shot = await page.screenshot(type="jpeg", quality=80)
    actions = executor.model_actions(http, task, history, "", shot)
    async with aclosing(actions):
        async for action, _ in actions:
            # The name says what the model decided; where the click lands is another matter.
            is_click = action["action"] == "click"
            return f"click {action['element']}" if is_click else action["action"]
    return "nothing"


async def check_steps(http: httpx.AsyncClient, repeats: int) -> tuple[int, int]:
    failed = 0
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch()
        page = await browser.new_page(viewport=executor_options.VIEWPORT)
        for (title, names), task, events, button in STEPS:
            steps = [
                await next_step(http, page, title, names, task, events)
                for _ in range(repeats)
            ]
            is_right = [
                (
                    step.startswith(f"click {button}")
                    if button
                    else not step.startswith("click")
                )
                for step in steps
            ]
            failed += is_right.count(False)
            print(
                f"{'ok ' if all(is_right) else 'BAD'} {steps} want {button} | {task} | {events[-1]}"
            )
        await browser.close()
    return failed, len(STEPS) * repeats


async def main() -> None:
    repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    base_url, model = os.environ["EXECUTOR_BASE_URL"], os.environ["EXECUTOR_MODEL"]
    reasoning = os.environ.get("EXECUTOR_REASONING")
    failed = total = 0
    times: list[float] = []
    async with httpx.AsyncClient(timeout=30) as http:
        for task, expected in [(task, True) for task in LISTENING] + [
            (task, False) for task in NOT_LISTENING
        ]:
            answers = []
            for _ in range(repeats):
                started = time.perf_counter()
                answers.append(
                    await router.is_listening_task(
                        http, base_url, model, [task], reasoning
                    )
                )
                times.append((time.perf_counter() - started) * 1000)
            wrong = sum(answer is not expected for answer in answers)
            failed, total = failed + wrong, total + repeats
            print(f"{'ok ' if not wrong else 'BAD'} listens={answers} {task}")
        for task, words, expected in HEARD:
            verdicts = [
                await router.judge_for_task(
                    http,
                    base_url,
                    model,
                    words,
                    [task],
                    ["click 300 300"],
                    "Front window: Notes",
                    "",
                    reasoning,
                    is_listening=True,
                )
                for _ in range(repeats)
            ]
            wrong = sum(verdict not in expected for verdict in verdicts)
            failed, total = failed + wrong, total + repeats
            print(
                f"{'ok ' if not wrong else 'BAD'} {verdicts} want {expected} | {words}"
            )
        failed_steps, steps = await check_steps(http, repeats)
    print(f"{steps - failed_steps}/{steps} next steps right")
    times.sort()
    print(
        f"{total - failed}/{total} right; listening verdict p50 {times[len(times) // 2]:.0f} ms, p90 {times[int(len(times) * 0.9)]:.0f} ms"
    )
    sys.exit(bool(failed or failed_steps))


if __name__ == "__main__":
    asyncio.run(main())

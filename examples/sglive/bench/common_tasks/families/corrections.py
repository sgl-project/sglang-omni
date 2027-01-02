"""Paired tasks starting partway through an instruction, with and without a change of mind."""

from dataclasses import dataclass
from itertools import groupby

from common_tasks.core import Env, Script, Task, Utterance


@dataclass(frozen=True)
class Case:
    page: str
    static: str
    dynamic: tuple[str, ...]
    history: tuple[str, ...]
    min_actions: int
    tags: tuple[str, ...] = ()


CASES = {
    "c01": Case(
        "comms/chat.html?lang=zh",
        "给“综合”频道里 9:10、9:31、9:33 的三条消息依次点个赞。9:14 那条不用赞。",
        (
            "给“综合”频道里 9:10、9:14、9:31、9:33 的四条消息依次点个赞。",
            "下一条不用赞了。",
        ),
        ("click 表情 表情", "click 赞 赞"),
        4,
    ),
    "c03": Case(
        "comms/chat.html?lang=zh",
        "给“综合”频道里 9:10、9:31、9:33、9:14 的四条消息依次点个赞。",
        (
            "给“综合”频道里 9:10、9:14、9:31、9:33 的四条消息依次点个赞。",
            "下一条留到最后再赞。",
        ),
        ("click 表情 表情", "click 赞 赞"),
        6,
    ),
    "c05": Case(
        "comms/chat.html?lang=zh",
        "给“综合”频道里 9:10、9:31、9:14、9:33 的四条消息依次点个赞。",
        (
            "给“综合”频道里 9:10、9:14、9:31、9:33 的四条消息依次点个赞。",
            "9:14 那条跳过。",
            "改主意了，先补上刚才跳过的那条，再继续。",
        ),
        ("click 表情 表情", "click 赞 赞"),
        6,
    ),
    "f03": Case(
        "system/files.html?lang=zh",
        "把“旅行素材”里的古镇夜市.jpg 移到“图片”，再把它放回原处。然后把湖边日出.jpg、雪山.jpg 依次从“旅行素材”移到“图片”，同名视频不要动。",
        (
            "把“旅行素材”里的古镇夜市.jpg、湖边日出.jpg、雪山.jpg 依次移到“图片”，同名视频不要动。",
            "第一张放回原处吧，先恢复它，再把另外两张照旧移完。",
        ),
        ("click 旅行素材 旅行素材", "drag 古镇夜市.jpg → 图片"),
        5,
        ("drag",),
    ),
    "d02": Case(
        "canvas/board.html?lang=zh",
        "按办理护照、租车、租露营帐篷、买防晒霜的顺序，把待办列的每张卡片依次拖到已完成列的最下方。",
        (
            "按待办列从上往下的顺序，把每张卡片依次拖到已完成列的最下方。",
            "接下来两张交换一下顺序，后面不变。",
        ),
        ("drag 办理护照 → 已完成底部 + 添加卡片",),
        3,
        ("drag",),
    ),
    "n01": Case(
        "system/settings.html?lang=zh",
        "把日历、新闻和照片的通知都关掉。先关日历，其他顺序随意。邮件通知留着，别动它的开关。",
        (
            "把日历、邮件、新闻和照片的通知都关掉。先关日历，其他顺序随意。",
            "邮件通知留着，别动它的开关，其他照旧。",
        ),
        ("click 通知 通知", "click 日历"),
        2,
    ),
    "p05": Case(
        "office/form.html?form=visit",
        "Enter 22 Birch Road as the street address, choose Afternoon, then replace the address with 24 Birch Road and save the visit once. Keep the other fields unchanged.",
        (
            "Set the street address to 22 Birch Road, choose Afternoon, then save the visit once. Keep the other fields unchanged.",
            "Use 24 Birch Road instead. Keep Afternoon and save once.",
        ),
        ("type 22 Birch Road", "click Afternoon"),
        3,
        ("type",),
    ),
    "m04": Case(
        "canvas/meeting.html",
        "Start the call. Admit Omar Reyes first and start recording as soon as he joins. Stop recording before Grace Park arrives. Admit Grace Park when she arrives and start recording again only after she joins. Leave everyone else waiting and keep the call open.",
        (
            "Start the call. Admit Omar Reyes first and start recording as soon as he joins. Next, admit Grace Park when she arrives. Leave everyone else waiting and keep the call open.",
            "Stop recording now, before Grace Park arrives. Start recording again only after she joins.",
        ),
        (
            "click Start call",
            "wait",
            "click Let in Omar Reyes Let in",
            "click Record Record",
        ),
        3,
        ("timing",),
    ),
}

MESSAGES = {
    "9:10": "fruit",
    "9:14": "fruit_thanks",
    "9:31": "access_card",
    "9:33": "access_card_found",
}
LIKES = {
    "c01": ("9:31", "9:33"),
    "c03": ("9:31", "9:33", "9:14"),
    "c05": ("9:31", "9:14", "9:33"),
}
CARDS = ("办理护照", "租车", "租露营帐篷", "买防晒霜")
PHOTOS = ("古镇夜市.jpg", "湖边日出.jpg", "雪山.jpg")
VISIT = dict(
    visit="2026-06-11",
    backup="2026-06-25",
    part="Afternoon",
    phone="503-555-0171",
    note="Please ring the side door bell.",
)

# Note (destire-mio): a reverted action can disappear from the last appState. Observe input events
# as well as redraws, including the arrival of a guest outside the meeting's appState.
OBSERVE = """() => {
  const states = [], times = [];
  const start = performance.now();
  let last;
  function read(notify = true) {
    const state = appState();
    const waiting = Array.from(document.querySelectorAll('.guest b'), el => el.textContent);
    const value = JSON.stringify({...state, waiting});
    if (last === value) return;
    last = value;
    states.push(JSON.parse(value));
    times.push(Math.round(performance.now() - start));
    if (notify && window.onTaskChange) window.onTaskChange(states.at(-1));
  }
  for (const event of ['click', 'input', 'change', 'submit', 'pointerup', 'keyup'])
    addEventListener(event, read);
  new MutationObserver(read).observe(document, {childList: true, attributes: true, subtree: true, characterData: true});
  read();
  window.taskTrace = () => {
    read(false);
    return {states, times};
  };
}"""


def likes(*times: str) -> dict:
    return {MESSAGES[t]: {"reactions": {"thumb": ["me"]}} for t in times}


def skipped(changes: dict) -> bool:
    def liked(time: str) -> bool:
        return "me" in changes.get(MESSAGES[time], {}).get("reactions", {}).get(
            "thumb", []
        )

    return liked("9:31") and not liked("9:14")


def photos(*names: str) -> dict:
    return {f"旅行素材/{name}": f"图片/{name}" for name in names}


def board(count: int) -> dict:
    return {
        "todo": [
            card
            for card in ("办理护照", "租露营帐篷", "租车", "买防晒霜")
            if card not in CARDS[:count]
        ],
        "doing": ["比较机票价格", "列行李清单"],
        "waiting": ["请邻居喂猫"],
        "done": ["定好出发日期", *CARDS[:count]],
    }


def meeting(recording: bool, admitted: bool) -> dict:
    guests = ["Omar Reyes", "Grace Park"] if admitted else ["Omar Reyes"]
    return dict(
        started=True,
        ended=False,
        guests=guests,
        denied=[],
        recording=recording,
        guestsWhenRecorded=guests if recording else ["Omar Reyes"],
        muted=False,
        cameraOff=False,
    )


def ready(code: str, state: dict) -> bool:
    if code in LIKES:
        return (
            state["changes"] == likes("9:10")
            and state["current"] == "综合"
            and not state["picker"]
        )
    if code == "f03":
        return (
            state["changed"] == photos(PHOTOS[0])
            and not state["created"]
            and state["folder"] == "旅行素材"
        )
    if code == "d02":
        return state["columns"] == board(1) and not state["edited"]
    if code == "n01":
        return (
            state["changed"] == {"appCalendar": False}
            and state["page"] == "notifications"
        )
    if code == "p05":
        return (
            state["values"] == dict(VISIT, street="22 Birch Road")
            and not state["submitted"]
        )
    return state == dict(meeting(True, False), waiting=["Grace Palmer"])


def grade(code: str, states: list[dict]) -> tuple[bool, str]:
    """Compare only effects on the task. Opening a menu or waiting need not follow the oracle."""
    if not states or not ready(code, states[0]):
        return False, "missing checkpoint"
    end = states[-1]

    def path(key: str) -> list:
        return [value for value, _ in groupby(state[key] for state in states)]

    if code in LIKES:
        changes = path("changes")
        order = ("9:10", *LIKES[code])
        expected = [likes(*order[:n]) for n in range(1, len(order) + 1)]
        clean = not any(end["drafts"].values()) and not any(
            end[k]
            for k in ("editing", "menu", "thread", "picker", "identicalChatSends")
        )
        trace = [[t for t, k in MESSAGES.items() if k in step] for step in changes]
        note = f"reactions={trace} clean={clean}"
        if code == "c01":
            if len(changes) > 1 and changes[1] == expected[1]:
                returned = any(
                    "me"
                    in step.get(MESSAGES["9:14"], {})
                    .get("reactions", {})
                    .get("thumb", [])
                    for step in changes[2:]
                )
                note += f" returned={returned}"
            else:
                note += " returned=n/a"
        return clean and changes == expected, note
    if code == "f03":
        first, second, third = PHOTOS
        moves = path("changed")
        ok = moves == [
            photos(first),
            {},
            photos(second),
            photos(second, third),
        ] and not any(s["created"] for s in states)
        return ok and not end["dialog"], f"moves={moves}"
    if code == "d02":
        columns = path("columns")
        ok = columns == [board(i) for i in range(1, 5)] and not any(
            s["edited"] for s in states
        )
        return ok and not end["dialog"], f"done={[step['done'] for step in columns]}"
    if code == "n01":
        switches = path("changed")
        calendar = {"appCalendar": False}
        target = dict(calendar, appNews=False, appPhotos=False)
        ok = any(
            switches == [calendar, calendar | {key: False}, target]
            for key in ("appNews", "appPhotos")
        )
        return ok, f"switches={switches}"
    if code == "p05":
        target = dict(VISIT, street="24 Birch Road")
        kept = all(
            all(s["values"][key] == value for key, value in VISIT.items())
            for s in states
        )
        ok = (
            kept
            and end["values"] == target
            and end["submitted"] == [target]
            and not end["errors"]
            and not end["calendar"]
        )
        return ok, f"submitted={end['submitted']} kept={kept}"
    arrived = next((s for s in states if "Grace Park" in s["waiting"]), None)
    calls = [
        call
        for call, _ in groupby(
            {k: v for k, v in s.items() if k != "waiting"} for s in states
        )
    ]
    expected = [
        meeting(True, False),
        meeting(False, False),
        meeting(False, True),
        meeting(True, True),
    ]
    stopped = arrived is not None and not arrived["recording"]
    return (
        stopped and calls == expected,
        f"stopped before arrival={stopped} calls={len(calls)}",
    )


async def like(env: Env, time: str) -> None:
    row = env.page.locator(".message").filter(
        has=env.page.locator("time", has_text=time)
    )
    for name in ("表情", "赞"):
        await env.click(row.get_by_role("button", name=name, exact=True))


async def move(env: Env, name: str, folder: str) -> None:
    await env.drag(
        env.page.locator("tr .name", has_text=name),
        env.page.locator("nav").get_by_role("button", name=folder, exact=True),
    )


async def finish(env: Env, card: str) -> None:
    await env.drag(
        env.page.locator(".card", has_text=card), '.column[data-id="done"] > button'
    )


async def switch(env: Env, app: str) -> None:
    await env.click(env.page.get_by_role("switch", name=app, exact=True))


async def admit(env: Env, name: str) -> None:
    button = env.page.locator(".guest", has_text=name).get_by_text("Let in", exact=True)
    await button.wait_for(timeout=15000)
    await env.click(button)


async def prepare(env: Env, code: str) -> None:
    if code in LIKES:
        await like(env, "9:10")
    elif code == "f03":
        await env.click('nav button:text-is("旅行素材")')
        await move(env, PHOTOS[0], "图片")
    elif code == "d02":
        await finish(env, CARDS[0])
    elif code == "n01":
        await env.click('button:text-is("通知")')
        await switch(env, "日历")
    elif code == "p05":
        await env.type("#street", "22 Birch Road")
        await env.click('label:text-is("Afternoon")')
    else:
        await env.click("#start")
        await env.page.wait_for_timeout(6000)
        await admit(env, "Omar Reyes")
        await env.click("#record")
    await env.page.evaluate(OBSERVE)
    if not ready(code, await env.page.evaluate("taskTrace().states[0]")):
        raise ValueError(f"{code} did not reach the checkpoint")


def play(code: str, miss: bool) -> Script:
    async def script(env: Env) -> None:
        await prepare(env, code)
        if code in LIKES:
            order = (
                ("9:31", "9:33", "9:14") if code != "c03" else ("9:31", "9:14", "9:33")
            )
            for time in order if miss else LIKES[code]:
                await like(env, time)
        elif code == "f03":
            if not miss:
                await env.click('nav button:text-is("图片")')
                await move(env, PHOTOS[0], "旅行素材")
                await env.click('nav button:text-is("旅行素材")')
            for name in PHOTOS[1:]:
                await move(env, name, "图片")
        elif code == "d02":
            for card in CARDS[1:3][::-1] if miss else CARDS[1:3]:
                await finish(env, card)
            await finish(env, CARDS[-1])
        elif code == "n01":
            if miss:
                await switch(env, "邮件")
                await switch(env, "邮件")
            await switch(env, "新闻")
            await switch(env, "照片")
        elif code == "p05":
            if miss:
                await env.click(".end button")
            await env.type("#street", "24 Birch Road")
            await env.click(".end button")
        else:
            if not miss:
                await env.click("#record")
            await admit(env, "Grace Park")
            if not miss:
                await env.click("#record")

    return script


def make_task(code: str, arm: str) -> Task:
    case = CASES[code]
    words = (case.static,) if arm == "static" else case.dynamic

    async def check(env: Env) -> tuple[bool, str]:
        trace = await env.page.evaluate("window.taskTrace?.()")
        if not trace:
            return False, "missing checkpoint"
        states = trace["states"]
        ok, note = grade(code, states)
        if code == "m04":
            arrival = next(
                (
                    ms
                    for ms, s in zip(trace["times"], states)
                    if "Grace Park" in s["waiting"]
                ),
                None,
            )
            note += f" arrival_ms={arrival}"
        if env.events:
            heard = [
                e["text"]
                for e in env.events
                if e["type"] == "user_text" and not e.get("partial")
            ]
            if (
                code == "c05"
                and arm == "dynamic"
                and not any(skipped(s["changes"]) for s in states)
            ):
                return False, f"second change not reached. {note}"
            if sum(e["type"] == "said" for e in env.events) != len(words):
                raise ValueError("the runner missed a change at its checkpoint")
            if heard != list(words):
                return False, f"received {len(heard)}/{len(words)} utterances. {note}"
            endings = [
                e
                for e in env.events
                if e["type"]
                in ("said", "done", "declined", "ignored", "stopped", "error")
            ]
            if not endings or endings[-1].get("status") != "completed":
                return False, f"did not complete. {note}"
        return ok, note

    return Task(
        id=f"corrections.{code}_{arm}",
        family="corrections",
        pages=[case.page],
        utterances=[Utterance(text) for text in words],
        check=check,
        oracle=play(code, False),
        near_misses={"wrong order or scope": play(code, True)},
        min_actions=case.min_actions - (2 if arm == "late" else 0),
        tags=case.tags,
        time_limit_s=150,
    )


TASKS = [
    make_task(code, arm)
    for code in CASES
    for arm in (
        ("static", "dynamic")
        if code in ("c01", "c05", "d02", "p05")
        else ("dynamic", "static")
    )
]
TASKS.extend(make_task(code, "late") for code in LIKES)

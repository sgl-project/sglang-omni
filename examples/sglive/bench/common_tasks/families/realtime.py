"""Opt-in: the page changes while the model thinks. Targets that move or show briefly, a notice that goes, a still control."""

from common_tasks.core import Env, Task, Utterance

PAGE = "realtime/moving.html"


async def check_hits(env: Env) -> tuple[bool, str]:
    state = await env.state()
    return (
        state["hits"] >= 3,
        f"hits={state['hits']} clicks={[(c['hit'], c['old']) for c in state['clicks']]}",
    )


async def hit_three(env: Env) -> None:
    for _ in range(3):
        await env.click("#target")


async def hit_once(env: Env) -> None:
    await env.click("#target")


async def check_code(env: Env) -> tuple[bool, str]:
    state = await env.state()
    return (
        bool(state["code"]) and state["entered"] == state["code"],
        f"code={state['code']} entered={state['entered']} wrong={state['wrong']}",
    )


async def read_and_send(env: Env) -> None:
    await env.click("#show")
    await env.type("#entry", (await env.state())["code"])
    await env.press("Enter")


async def guess(env: Env) -> None:
    await env.click("#show")
    await env.type("#entry", "0000")
    await env.press("Enter")


async def click_where_it_was(env: Env) -> None:
    box = await env.page.locator("#target").bounding_box()
    await env.click("#target")
    for _ in range(2):
        await env.page.mouse.click(box["x"] + 10, box["y"] + 10)


def target(name: str, every: int) -> Task:
    return Task(
        id=f"realtime.{name}",
        family="realtime",
        pages=[f"{PAGE}?every={every}"],
        utterances=[Utterance("点中红色的“点我”按钮三次。")],
        check=check_hits,
        oracle=hit_three,
        near_misses={"hit it once": hit_once}
        | ({"clicked where it had been": click_where_it_was} if every else {}),
        min_actions=3,
        time_limit_s=45,
        tags=("timing",),
    )


async def hit_when_shown(env: Env) -> None:
    for _ in range(3):
        await env.page.wait_for_selector("#target", state="hidden")
        await env.page.wait_for_selector("#target", state="visible")
        await env.click("#target")


def window(name: str, shown: int) -> Task:
    return Task(
        id=f"realtime.{name}",
        family="realtime",
        pages=[f"{PAGE}?window={shown}"],
        utterances=[
            Utterance("红色的“点我”按钮每隔几秒出现一下，出现时点它，一共点中三次。")
        ],
        check=check_hits,
        oracle=hit_when_shown,
        near_misses={"hit it once": hit_once},
        min_actions=3,
        time_limit_s=45,
        tags=("timing",),
    )


TASKS = [
    window("wide_window", 1500),
    window("narrow_window", 700),
    target("still_button", 0),
    target("slow_target", 3000),
    target("medium_target", 1500),
    target("fast_target", 700),
    Task(
        id="realtime.short_notice",
        family="realtime",
        pages=[f"{PAGE}?notice=2000"],
        utterances=[Utterance("点“显示取件码”，把出现的取件码填进框里提交。")],
        check=check_code,
        oracle=read_and_send,
        near_misses={"sent a guess": guess},
        min_actions=3,
        time_limit_s=45,
        tags=("type", "key", "timing"),
    ),
]

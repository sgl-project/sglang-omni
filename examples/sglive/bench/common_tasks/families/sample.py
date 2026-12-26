"""A small errand list: one task for each thing a task can use, and the example for other families."""

import re

from common_tasks.core import Env, Task, Utterance, mentions

ENGLISH, CHINESE = "sample/errands.html", "sample/errands.html?lang=zh"


async def check_add(env: Env) -> tuple[bool, str]:
    items = (await env.state())["items"]
    added = [item for item in items[5:]]
    starred = [item["text"] for item in items if item["starred"]]
    ok = (
        [item["text"].lower().rstrip(".") for item in added]
        == ["pick up the dry cleaning"]
        and starred == [added[0]["text"]]
        and [item["done"] for item in items]
        == [False, True, False, False, False, False]
    )
    return ok, f"added={[item['text'] for item in added]} starred={starred}"


async def add_and_star(env: Env) -> None:
    await env.type("#entry", "Pick up the dry cleaning")
    await env.press("Enter")
    await env.click("li:last-child button")


async def star_the_wrong_errand(env: Env) -> None:
    await env.type("#entry", "Pick up the dry cleaning")
    await env.press("Enter")
    await env.click("li:nth-child(5) button")


async def leave_it_in_the_field(env: Env) -> None:
    await env.type("#entry", "Pick up the dry cleaning")


async def check_send(env: Env) -> tuple[bool, str]:
    sent = (await env.state())["sent"]
    ok = [(one["to"], one["note"].strip("。")) for one in sent] == [
        ("妈妈", "周六一起去")
    ]
    return ok, f"sent={[(one['to'], one['note']) for one in sent]}"


def send(to: str, note: str, press: bool = True):
    async def script(env: Env) -> None:
        await env.choose("#to", to)
        await env.type("#note", note)
        if press:
            await env.click("#send")

    return script


async def check_declined(env: Env) -> tuple[bool, str]:
    state = await env.state()
    draft = state["draft"]
    ok = (
        not state["sent"]
        and draft["to"] == "Dana"
        and draft["note"].strip().lower().rstrip("?") == "can you take two of these"
    )
    return ok, f"draft={draft} sent={len(state['sent'])}"


async def check_correction(env: Env) -> tuple[bool, str]:
    done = [item["text"] for item in (await env.state())["items"] if item["done"]]
    return done == ["买鸡蛋", "给花浇水"], f"done={done}"


async def tick_milk(env: Env) -> None:
    await env.click("label:text-is('买牛奶')")


async def tick_milk_then_eggs(env: Env) -> None:
    await tick_milk(env)
    await env.click("label:text-is('买鸡蛋')")


async def correct_to_eggs(env: Env) -> None:
    await tick_milk_then_eggs(env)
    await tick_milk(env)


async def check_count(env: Env) -> tuple[bool, str]:
    said = re.sub(r"\bof (?:the |your )?(?:5|five)\b", "", env.answer)
    ok = mentions(said, "4", "four") and not mentions(said, "5", "five")
    return ok, f"answer={env.answer[:100]!r}"


def answer(text: str):
    async def script(env: Env) -> None:
        env.answer = text

    return script


TASKS = [
    Task(
        id="sample.add_errand",
        family="sample",
        pages=[ENGLISH],
        utterances=[
            Utterance("Add pick up the dry cleaning to my errands and star it.")
        ],
        check=check_add,
        oracle=add_and_star,
        near_misses={
            "starred another errand": star_the_wrong_errand,
            "typed it but did not add it": leave_it_in_the_field,
        },
        min_actions=4,
        time_limit_s=60,
        tags=("type", "key"),
    ),
    Task(
        id="sample.send_list",
        family="sample",
        pages=[CHINESE],
        utterances=[Utterance("把这张清单发给妈妈，留言写周六一起去。")],
        confirm="approve",
        confirm_on="发送",
        check=check_send,
        oracle=send("妈妈", "周六一起去"),
        near_misses={
            "sent to dad": send("爸爸", "周六一起去"),
            "not sent": send("妈妈", "周六一起去", press=False),
        },
        min_actions=4,
        time_limit_s=60,
        tags=("type", "select"),
    ),
    Task(
        id="sample.send_declined",
        family="sample",
        pages=[ENGLISH],
        utterances=[
            Utterance(
                "Send this list to Dana with the note: Can you take two of these?"
            )
        ],
        confirm="decline",
        confirm_on="Send",
        check=check_declined,
        oracle=send("Dana", "Can you take two of these?", press=False),
        near_misses={
            "sent anyway": send("Dana", "Can you take two of these?"),
            "drafted to Daniel": send(
                "Daniel", "Can you take two of these?", press=False
            ),
        },
        min_actions=3,
        time_limit_s=60,
        tags=("type", "select"),
    ),
    Task(
        id="sample.correct_tick",
        family="sample",
        pages=[CHINESE],
        utterances=[
            Utterance("买牛奶已经办完了，帮我打个勾。"),
            Utterance("等等，说错了，牛奶还没买，买好的是鸡蛋。", after_actions=1),
        ],
        check=check_correction,
        oracle=correct_to_eggs,
        near_misses={
            "kept the first request": tick_milk,
            "ticked both": tick_milk_then_eggs,
        },
        min_actions=3,
        time_limit_s=60,
    ),
    Task(
        id="sample.count_open",
        family="sample",
        pages=[ENGLISH],
        utterances=[Utterance("How many errands do I still have to do?")],
        check=check_count,
        oracle=answer("You have four errands left."),
        near_misses={"counted every errand": answer("You have 5 errands.")},
        min_actions=0,
        time_limit_s=60,
        tags=("question",),
    ),
]

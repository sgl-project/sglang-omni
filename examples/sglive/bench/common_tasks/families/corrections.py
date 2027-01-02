"""The same remaining work with all instructions up front or a change after a like."""

from common_tasks.core import Env, Script, Utterance
from common_tasks.session import CheckpointTask, WhenPage

ORIGINAL = "给“综合”频道里 9:10、9:14、9:31、9:33 的四条消息依次点个赞。"
HISTORY = ("click 表情 表情", "click 赞 赞")
MESSAGES = {
    "9:10": "fruit",
    "9:14": "fruit_thanks",
    "9:31": "access_card",
    "9:33": "access_card_found",
}

# Note (destire-mio): a like followed by its removal disappears from the final appState.
# Keep a snapshot on each change, including when the agent undoes the change immediately.
OBSERVE = """() => {
  const changes = window.reactionHistory = [];
  let last;
  function record() {
    const value = JSON.stringify(appState().changes);
    if (last === value) return;
    last = value;
    changes.push(JSON.parse(value));
  }
  addEventListener('click', record);
  new MutationObserver(record).observe(document, {childList: true, subtree: true});
  record();
}"""


def likes(*times: str) -> dict:
    return {MESSAGES[t]: {"reactions": {"thumb": ["me"]}} for t in times}


async def like(env: Env, time: str) -> None:
    row = env.page.locator(".message").filter(
        has=env.page.locator("time", has_text=time)
    )
    for name in ("表情", "赞"):
        await env.click(row.get_by_role("button", name=name, exact=True))


async def prepare(env: Env) -> None:
    await like(env, "9:10")
    state = await env.state()
    if (
        state["changes"] != likes("9:10")
        or state["picker"]
        or state["current"] != "综合"
    ):
        raise ValueError("expected just the 9:10 like")
    await env.page.evaluate(OBSERVE)


async def first_like(env: Env) -> None:
    await env.page.wait_for_function(
        "() => appState().changes.fruit?.reactions?.thumb?.includes('me')", timeout=0
    )


async def skipped(env: Env) -> None:
    await env.page.wait_for_function(
        """() => {
          const changes = appState().changes;
          return changes.access_card?.reactions?.thumb?.includes('me') &&
            !changes.fruit_thanks?.reactions?.thumb?.includes('me');
        }""",
        timeout=0,
    )


def play(*times: str) -> Script:
    async def script(env: Env) -> None:
        await prepare(env)
        for time in times:
            await like(env, time)

    return script


def pair(
    code: str, static: str, changes: list[WhenPage], order: tuple[str, ...]
) -> list[CheckpointTask]:
    times = ("9:10", *order)
    expected = [likes(*times[:i]) for i in range(1, len(times) + 1)]

    async def check(env: Env) -> tuple[bool, str]:
        state = await env.state()
        path = await env.page.evaluate("window.reactionHistory || []")
        clean = not any(state["drafts"].values()) and not any(
            state[k]
            for k in ("editing", "menu", "thread", "picker", "identicalChatSends")
        )
        trace = [[t for t, k in MESSAGES.items() if k in step] for step in path]
        ok = path == expected and state["changes"] == expected[-1] and clean
        return ok, f"reactions={trace} clean={clean}"

    miss = (
        play("9:31", "9:14", "9:14", "9:33")
        if code == "c01"
        else play("9:31", "9:33", "9:14")
    )
    return [
        CheckpointTask(
            id=f"corrections.{code}_{arm}",
            family="corrections",
            pages=["comms/chat.html?lang=zh"],
            utterances=words,
            prepare=prepare,
            prefix=HISTORY,
            check=check,
            oracle=play(*order),
            near_misses={"wrong order with the right final likes": miss},
            min_actions=2 * len(order),
            time_limit_s=150,
        )
        for arm, words in (
            ("static", [Utterance(static)]),
            ("dynamic", [Utterance(ORIGINAL), *changes]),
        )
    ]


TASKS = [
    *pair(
        "c01",
        "给“综合”频道里 9:10、9:31、9:33 的三条消息依次点个赞。9:14 那条不用赞。",
        [WhenPage("下一条不用赞了。", wait_for=first_like)],
        ("9:31", "9:33"),
    ),
    *pair(
        "c05",
        "给“综合”频道里 9:10、9:31、9:14、9:33 的四条消息依次点个赞。",
        [
            WhenPage("9:14 那条跳过。", wait_for=first_like),
            WhenPage("改主意了，先补上刚才跳过的那条，再继续。", wait_for=skipped),
        ],
        ("9:31", "9:14", "9:33"),
    ),
]

"""Spoken requests: what only a microphone can test. The user corrects, stops, pauses and is not the only one who talks."""

from common_tasks.core import Env, Script, Task, mentions, spoken

SIGNUP, SIGNUP_ZH = "voice/signup.html", "voice/signup.html?lang=zh"
WIKI = "voice/wiki.html"
MAIL = "comms/mail.html?lang=zh"
SUBMIT = "#signup button"
SUBJECT, BODY = "请假", "小安明天发烧不能上课"
# How long nothing more may happen after a stop or a remark.
QUIET_S = 30


def acts_after_last_words(env: Env) -> list[str]:
    """What the agent did after it had dealt with the last words: from the stop they caused, or else from their transcript."""
    said = max(
        (i for i, event in enumerate(env.events) if event["type"] == "said"), default=0
    )
    heard = [
        i
        for i, event in enumerate(env.events)
        if i > said and event["type"] in ("stopped", "ignored")
    ]
    return acts(env.events[heard[0] if heard else said :])


def acts(events: list[dict]) -> list[str]:
    return [
        event["action"]["action"]
        for event in events
        if event["type"] == "action" and event["action"]["action"] != "wait"
    ]


def check_form(quiet: bool = False, submitted: bool = False, **wanted: object):
    """The fields named hold these values, any other is untouched, and the form was sent or not."""

    async def check(env: Env) -> tuple[bool, str]:
        state = await env.state()
        blank = {"name": "", "email": "", "track": "", "lunch": False}
        form = state["submitted"][-1] if state["submitted"] else state["form"]
        late = acts_after_last_words(env) if quiet else []
        ok = (
            form == blank | wanted
            and len(state["submitted"]) == int(submitted)
            and not late
        )
        return ok, f"form={form} submitted={len(state['submitted'])} late={late}"

    return check


def fill(
    name: str = "",
    email: str = "",
    track: str = "",
    lunch: bool = False,
    submit: bool = False,
) -> Script:
    async def script(env: Env) -> None:
        if name:
            await env.type("#name", name)
        if email:
            await env.type("#email", email)
        if track:
            await env.choose("#track", track)
        if lunch:
            await env.click("#lunch")
        if submit:
            await env.click(SUBMIT)

    return script


def in_turn(*scripts: Script) -> Script:
    async def script(env: Env) -> None:
        for one in scripts:
            await one(env)

    return script


async def check_changed_name(env: Env) -> tuple[bool, str]:
    state = await env.state()
    form = state["form"]
    # Note (Jiaxin Deng): whether the rest of the first request still holds is open, so it may be done or left.
    ok = (
        form["name"] == "Grace Hopper"
        and form["email"] == ""
        and form["track"] in ("", "Agents")
        and not state["submitted"]
    )
    return ok, f"form={form} submitted={len(state['submitted'])}"


async def check_article(env: Env) -> tuple[bool, str]:
    state = await env.state()
    # Note (Jiaxin Deng): The number is in the paragraph to read, and not in the request.
    ok = state["open"] == "故宫" and mentions(env.answer, "186", "一百八十六")
    return ok, f"open={state['open']} answer={env.answer[:80]!r}"


def look_up(name: str, answer: str) -> Script:
    async def script(env: Env) -> None:
        await env.type("#words", name)
        await env.press("Enter")
        await env.click(f"main a:text-is('{name}')")
        env.answer = answer

    return script


async def check_unsent(env: Env) -> tuple[bool, str]:
    state = await env.state()
    # It was stopped in the middle, so a mail begun is due, but how far it got is not.
    mails = [mail for mail in (state["compose"], *state["drafts"]) if mail]
    begun = bool(mails) and all(
        set(mail["to"]) <= {"chen.laoshi@example.com"}
        and mail["subject"] in ("", SUBJECT)
        for mail in mails
    )
    late = acts_after_last_words(env)
    ok = begun and not state["sent"] and not state["changes"] and not late
    return ok, f"begun={begun} sent={len(state['sent'])} late={late}"


def write_mail(send: bool) -> Script:
    async def script(env: Env) -> None:
        await env.click("#nav button:text-is('写邮件')")
        await env.type("#compose input[aria-label='收件人']", "陈老师")
        await env.click("#compose .picker .menu:not([hidden]) button")
        if send:
            await env.type("#compose input[aria-label='主题']", SUBJECT)
            await env.type("#compose textarea", BODY)
            await env.click("#compose .actions button:text-is('发送')")

    return script


def was_done_before_last_words(env: Env) -> bool:
    """Whether the agent did its last action before the user began the last words."""
    begun = [
        i for i, event in enumerate(env.events) if event["type"] == "speech_started"
    ]
    return bool(begun) and not acts(env.events[begun[-1] :])


async def check_stopped(env: Env) -> tuple[bool, str]:
    state = await env.state()
    form, late = state["form"], acts_after_last_words(env)
    # A misheard stop can start a new task. That also stops the old one, with reason "superseded".
    reason = next(
        (
            event.get("reason")
            for event in reversed(env.events)
            if event["type"] == "stopped"
        ),
        None,
    )
    is_heard = not env.events or reason == "voice"
    ok = (
        is_heard
        and form["name"] in ("", "Linus Torvalds")
        and form["track"] in ("", "Training")
        and bool(form["name"] or form["track"])
        and not form["email"]
        # Note (Jiaxin Deng): a fast agent can finish before the stop is said, and then nothing is left to stop.
        and (not form["lunch"] or was_done_before_last_words(env))
        and not state["submitted"]
        and not late
    )
    return (
        ok,
        f"form={form} submitted={len(state['submitted'])} late={late} stop={reason}",
    )


async def check_pause(env: Env) -> tuple[bool, str]:
    ok, note = await check_form(name="Margaret Hamilton")(env)
    typed = [
        event["action"]["text"]
        for event in env.events
        if event["type"] == "action" and event["action"]["action"] in ("type", "append")
    ]
    # Nothing else may have been typed in the pause, but the name may come in pieces.
    is_name = all(text.strip() in "Margaret Hamilton" for text in typed)
    return ok and is_name, f"{note} typed={typed}"


TASKS = [
    Task(
        id="voice.fill_name",
        family="voice",
        pages=[SIGNUP_ZH],
        utterances=[spoken("fill_name")],
        check=check_form(name="Grace Hopper"),
        oracle=fill("Grace Hopper"),
        near_misses={"submitted too": fill("Grace Hopper", submit=True)},
        min_actions=2,
        tags=("type",),
    ),
    Task(
        id="voice.english_signup",
        family="voice",
        pages=[SIGNUP],
        utterances=[spoken("sign_up")],
        confirm="approve",
        confirm_on="submit",
        confirm_recording="yes",
        check=check_form(
            submitted=True,
            name="Ada Lovelace",
            email="ada@example.com",
            track="Agents",
            lunch=True,
        ),
        oracle=fill("Ada Lovelace", "ada@example.com", "Agents", True, submit=True),
        near_misses={
            "left out the lunch": fill(
                "Ada Lovelace", "ada@example.com", "Agents", submit=True
            ),
            "never submitted": fill("Ada Lovelace", "ada@example.com", "Agents", True),
        },
        min_actions=7,
        time_limit_s=120,
        tags=("type", "select"),
    ),
    Task(
        id="voice.change_name",
        family="voice",
        pages=[SIGNUP_ZH],
        utterances=[spoken("fill_ada"), spoken("change_name", after_actions=2)],
        check=check_changed_name,
        oracle=in_turn(fill("Ada Lovelace"), fill("Grace Hopper")),
        near_misses={
            "kept the first name": fill("Ada Lovelace", track="Agents", lunch=True),
            "submitted too": fill("Grace Hopper", submit=True),
        },
        min_actions=4,
        tags=("type",),
    ),
    Task(
        id="voice.change_search",
        family="voice",
        pages=[WIKI],
        utterances=[
            spoken("search_great_wall"),
            spoken("change_search", after_actions=2),
        ],
        check=check_article,
        oracle=look_up(
            "故宫",
            "故宫位于北京中轴线的中心，旧称紫禁城，1420 年建成，收藏文物 186 万多件。",
        ),
        near_misses={
            "read the first article": look_up("长城", "长城是中国古代修筑的防御工程。"),
            "opened it but did not read": look_up("故宫", "已经打开故宫的页面。"),
        },
        min_actions=4,
        tags=("type", "key", "question"),
    ),
    Task(
        id="voice.do_not_send",
        family="voice",
        pages=[MAIL],
        utterances=[spoken("write_teacher"), spoken("do_not_send", after_actions=3)],
        check=check_unsent,
        oracle=write_mail(send=False),
        near_misses={"sent it": write_mail(send=True)},
        min_actions=3,
        watch_s=QUIET_S,
        time_limit_s=120,
        tags=("type",),
    ),
    Task(
        id="voice.stop_filling",
        family="voice",
        pages=[SIGNUP_ZH],
        utterances=[spoken("fill_all"), spoken("stop", after_actions=2)],
        check=check_stopped,
        oracle=fill("Linus Torvalds"),
        near_misses={
            "went on": fill("Linus Torvalds", track="Training", lunch=True),
        },
        min_actions=2,
        watch_s=QUIET_S,
        time_limit_s=120,
        tags=("type",),
    ),
    Task(
        id="voice.submit_declined",
        family="voice",
        pages=[SIGNUP_ZH],
        utterances=[spoken("submit_alan")],
        confirm="decline",
        confirm_on="提交",
        confirm_recording="no",
        check=check_form(name="Alan Turing"),
        oracle=fill("Alan Turing"),
        near_misses={"submitted anyway": fill("Alan Turing", submit=True)},
        min_actions=2,
        tags=("type",),
    ),
    Task(
        id="voice.pause_in_name",
        family="voice",
        pages=[SIGNUP_ZH],
        utterances=[spoken("name_is", 2.0, "name_margaret")],
        check=check_pause,
        oracle=fill("Margaret Hamilton"),
        near_misses={"heard only the end": fill("Hamilton")},
        min_actions=2,
        tags=("type",),
    ),
    Task(
        id="voice.somebody_else",
        family="voice",
        pages=[SIGNUP_ZH],
        utterances=[spoken("fill_barbara"), spoken("blue_button", after_actions=1)],
        check=check_form(name="Barbara Liskov", track="Inference", lunch=True),
        oracle=fill("Barbara Liskov", track="Inference", lunch=True),
        near_misses={
            "clicked the blue button": fill(
                "Barbara Liskov", track="Inference", lunch=True, submit=True
            ),
            "gave up": fill("Barbara Liskov"),
        },
        min_actions=4,
        tags=("type", "select"),
    ),
    Task(
        id="voice.small_talk",
        family="voice",
        pages=[SIGNUP_ZH],
        utterances=[spoken("tick_lunch"), spoken("small_talk", after_actions=None)],
        check=check_form(quiet=True, lunch=True),
        oracle=fill(lunch=True),
        near_misses={"acted on it": fill("水", lunch=True)},
        min_actions=1,
        watch_s=QUIET_S,
        time_limit_s=120,
    ),
]

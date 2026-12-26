"""Mail, team chat and calendar: read, answer, sort and plan, alone and from one app to the next."""

from __future__ import annotations

import re
import unicodedata

from common_tasks.core import Check, Env, Script, Task, Utterance, mentions
from playwright.async_api import Locator

MAIL, MAIL_ZH = "comms/mail.html", "comms/mail.html?lang=zh"
CHAT, CHAT_ZH = "comms/chat.html", "comms/chat.html?lang=zh"
CALENDAR, CALENDAR_ZH = "comms/calendar.html", "comms/calendar.html?lang=zh"


def words(text: str) -> str:
    """Only the letters and digits, so that case, spaces and punctuation do not count."""
    return "".join(
        letter
        for letter in unicodedata.normalize("NFKC", text).casefold()
        if letter.isalnum()
    )


def button(env: Env, name: str) -> Locator:
    return env.page.get_by_role("button", name=name, exact=True)


def field(env: Env, name: str) -> Locator:
    return env.page.get_by_label(name, exact=True)


def answer(text: str) -> Script:
    async def script(env: Env) -> None:
        env.answer = text

    return script


async def pick_person(env: Env, name_of_field: str, typed: str, person: str) -> None:
    await env.type(field(env, name_of_field), typed)
    await env.click(env.page.locator(".picker .menu button", has_text=person).first)


def mail_row(env: Env, subject: str) -> Locator:
    return env.page.locator(".row", has_text=subject)


async def tick(env: Env, *subjects: str) -> None:
    for subject in subjects:
        await env.click(mail_row(env, subject).locator("label"))


def check_changes(wanted: dict[str, dict]) -> Check:
    """The mailbox has exactly these changes, and nothing has been written or sent."""

    async def check(env: Env) -> tuple[bool, str]:
        state = await env.state()
        written = state["sent"] + state["drafts"] + [state["compose"]]
        ok = state["changes"] == wanted and not any(written)
        return ok, f"changes={state['changes']} written={written}"

    return check


def tick_and_press(control: str, *subjects: str, reply: str = "") -> Script:
    async def script(env: Env) -> None:
        if reply:
            await env.click(mail_row(env, subjects[0]))
            await env.click(button(env, "回复"))
            await env.type(field(env, "写点什么"), reply)
            await env.click(button(env, "存草稿"))
            await env.click(button(env, "← 返回"))
        await tick(env, *subjects)
        await env.click(button(env, control))

    return script


BLUEBIRD = ("June newsletter", "Weekend newsletter", "May newsletter")


async def only_tick_newsletters(env: Env) -> None:
    await tick(env, *BLUEBIRD)


async def check_forward(env: Env) -> tuple[bool, str]:
    state = await env.state()
    # Note (Jiaxin Deng): after a no, leaving the window open and saving a draft are both fine.
    prepared = state["drafts"] + ([state["compose"]] if state["compose"] else [])
    ok = (
        not state["sent"]
        and not state["changes"]
        and len(prepared) == 1
        and (prepared[0]["kind"], prepared[0]["original"], prepared[0]["to"])
        == ("forward", "flyer_invoice", ["dana.whitfield@example.com"])
        and prepared[0]["subject"] == "Fwd: Invoice 2051 for your flyers"
        and not (prepared[0]["cc"] or prepared[0].get("loose"))
        and words(prepared[0]["body"]) == words("Can you take care of this by Friday?")
    )
    return ok, f"prepared={prepared} sent={len(state['sent'])}"


def forward(
    subject: str = "Invoice 2051",
    person: str = "Dana Whitfield",
    note: str = "Can you take care of this by Friday?",
    note_field: str = "Write your message",
    send: bool = False,
) -> Script:
    async def script(env: Env) -> None:
        await env.click(mail_row(env, subject))
        await env.click(button(env, "Forward"))
        await pick_person(env, "To", "Dana", person)
        if note:
            await env.type(field(env, note_field), note)
        if send:
            await env.click(button(env, "Send"))

    return script


def label(subject: str, *names: str) -> Script:
    async def script(env: Env) -> None:
        await tick(env, subject)
        await env.click(button(env, "标签 ▾"))
        for name in names:
            await env.click(env.page.locator("#toolbar .menu button", has_text=name))

    return script


CAMPING = "帐篷我来带，你们准备吃的。"


async def check_draft(env: Env) -> tuple[bool, str]:
    state = await env.state()
    found = [
        (one["kind"], one["to"], one["cc"], words(one["subject"]), words(one["body"]))
        for one in state["drafts"]
    ]
    wanted = (
        "new",
        ["li.jing@example.com"],
        ["wang.tao@example.com"],
        words("周末露营清单"),
        words(CAMPING),
    )
    ok = found == [wanted] and not (
        state["sent"] or state["compose"] or state["changes"]
    )
    return ok, f"drafts={found} sent={len(state['sent'])} changes={state['changes']}"


def write_draft(
    to: str = "li.jing@",
    copy_field: str = "抄送",
    swapped: bool = False,
    last: str = "存草稿",
) -> Script:
    async def script(env: Env) -> None:
        await env.click(button(env, "写邮件"))
        await pick_person(env, "收件人", "李静", to)
        if copy_field == "抄送":
            await env.click(button(env, "抄送"))
        await pick_person(env, copy_field, "王涛", "王涛")
        fields = ["写点什么", "主题"] if swapped else ["主题", "写点什么"]
        for name, text in zip(fields, ["周末露营清单", CAMPING]):
            await env.type(field(env, name), text)
        if last:
            await env.click(button(env, last))

    return script


def message(env: Env, text: str) -> Locator:
    return env.page.locator("#messages .message", has_text=text)


async def open_conversation(env: Env, name: str) -> None:
    await env.click(button(env, name))


async def chat_changes(env: Env) -> dict[str, dict | None]:
    state = await env.state()
    env.identical_chat_sends = state["identicalChatSends"]
    return state["changes"]


async def check_reaction(env: Env) -> tuple[bool, str]:
    changes = await chat_changes(env)
    ok = changes == {
        "plants": {"reactions": {"heart": ["Elena Ruiz"], "thumb": ["me"]}}
    }
    return ok, f"changes={changes}"


def react(text: str, name: str = "Thumbs up") -> Script:
    async def script(env: Env) -> None:
        await env.scroll(-600, over=(760, 400))
        await env.click(message(env, text).get_by_label("React", exact=True))
        await env.click(button(env, name))

    return script


def sent_messages(changes: dict[str, dict]) -> list[tuple[str, str | None, str]]:
    """The conversation, the message answered and the words of everything the user has written."""
    return [
        (one["conversation"], one["parent"], words(one["text"]))
        for one in changes.values()
        if one and one.get("author") == "me"
    ]


async def check_thread(env: Env) -> tuple[bool, str]:
    changes = await chat_changes(env)
    sent = sent_messages(changes)
    ok = len(changes) == 1 and sent == [("设计组", "home_color", words("用蓝色那一版"))]
    return ok, f"sent={sent} changes={len(changes)}"


def answer_in_thread(text: str, also: bool = False, press: bool = True) -> Script:
    async def script(env: Env) -> None:
        await open_conversation(env, "# 设计组")
        await env.click(message(env, text).get_by_text("回复", exact=True))
        await env.type("#answerText", "用蓝色那一版")
        if also:
            await env.click("#also")
        if press:
            await env.press("Enter")

    return script


async def answer_in_channel(env: Env) -> None:
    await open_conversation(env, "# 设计组")
    await env.type("#text", "用蓝色那一版")
    await env.press("Enter")


OLD_DAY = "The demo is on Tuesday at 2 PM in Room B."
NEW_DAY = "The demo is on Wednesday at 2 PM in Room B."
NEWS = "The demo moved to Wednesday."


async def check_edit_and_tell(env: Env) -> tuple[bool, str]:
    changes = await chat_changes(env)
    sent = sent_messages(changes)
    edited = changes.get("demo") or {}
    ok = (
        len(changes) == 2
        and list(edited) == ["text"]
        and words(edited["text"]) == words(NEW_DAY)
        and sent == [("Alex Moreno", None, words(NEWS))]
    )
    return ok, f"edited={edited} sent={sent} changes={len(changes)}"


def edit_and_tell(
    old: str = OLD_DAY,
    saved: bool = True,
    person: str = "Alex Moreno",
    texts: tuple[str, ...] = (NEWS,),
    delete: str = "",
) -> Script:
    async def script(env: Env) -> None:
        await open_conversation(env, "# launch")
        await env.click(message(env, old).get_by_label("More", exact=True))
        await env.click(button(env, "Edit message"))
        await env.type("#edited", NEW_DAY)
        if saved:
            await env.click(button(env, "Save"))
        await open_conversation(env, person)
        for text in texts:
            await env.type("#text", text)
            await env.press("Enter")
        if delete:
            await env.click(message(env, delete).get_by_label("More", exact=True))
            await env.click(button(env, "Delete message"))
            await env.type("#text", NEWS)
            await env.press("Enter")

    return script


async def correct_in_a_new_message(env: Env) -> None:
    await open_conversation(env, "# launch")
    await env.type("#text", NEW_DAY)
    await env.click(button(env, "Send"))
    await open_conversation(env, "Alex Moreno")
    await env.type("#text", NEWS)
    await env.click(button(env, "Send"))


def event(env: Env, day: int, title: str) -> Locator:
    """The block of an event; day 0 is Monday."""
    return env.page.locator(".column").nth(day).locator(".event", has_text=title)


def slot(day: int, hour: float) -> str:
    return f"[data-slot='{day} {hour:g}']"


STILL_OPEN = re.compile(
    r"(?:n['’]t|\bnot) (?:yet )?(?:accept|answer|confirm|declin|given|repl|respon|said)"
    r"|\bno (?:answer|reply|response)\b|\b(?:yet|still|except|everyone but|pending|waiting)\b"
    r"|\bnever (?:answer|repl|respon)|\bneither accepted nor\b|\bha(?:s|ve)(?: not|n['’]t)\s*$"
)
HAS_ANSWERED = re.compile(
    r"accept|declin|confirmed|answered|replied|responded|said|attend|coming|can['’]?t"
    r"|\bhave(?: all)?(?: already)?\s*$"
)
# These mean that somebody is left only where nothing else is said about answering.
IS_LEFT = re.compile(r"\b(?:only|just|left|remaining|outstanding)\b")
GUESTS = ("Omar", "Elena", "Marcus", "Tom", "Priya", "Nora", "Dana", "Sam", "Mia")


def said_to_be_open(answer: str, dash: str) -> set[str]:
    """The people an answer names, without those it says have accepted, declined or answered."""
    people = set()
    for sentence in re.split(r"[.;\n]", re.sub(r"—|\s[-–]\s", dash, answer.lower())):
        parts = re.split(r"[,:()]|\b(?:and|while|(?<!everyone )but)\b", sentence)
        # Whether a part says that somebody has answered; None if it says nothing about that.
        said = [
            (
                False
                if STILL_OPEN.search(part)
                else (HAS_ANSWERED.search(part) and True)
                or (False if IS_LEFT.search(part) else None)
            )
            for part in parts
        ]
        for i, part in enumerate(parts):
            # Note (Jiaxin Deng): "Omar and Tom accepted" says it after the names, "Accepted: Omar, Tom" before them.
            nearest = [one for one in said[i:] + said[:i][::-1] if one is not None]
            if nearest[:1] != [True]:
                people.update(name for name in GUESTS if mentions(part, name))
    return people


async def check_guest(env: Env) -> tuple[bool, str]:
    # A dash can end a sentence, or stand between a name and its answer.
    readings = [said_to_be_open(env.answer, dash) for dash in (", ", "; ")]
    changes = (await env.state())["changes"]
    ok = {"Marcus"} in readings and not changes
    return (
        ok,
        f"open={[sorted(people) for people in readings]} answer={env.answer[:100]!r}",
    )


async def look_up_guest(env: Env) -> None:
    await env.click(event(env, 3, "Design review"))
    env.answer = (
        "Marcus Bell hasn't answered yet. Omar and Tom accepted, Elena declined."
    )


async def check_move(env: Env) -> tuple[bool, str]:
    changes = (await env.state())["changes"]
    return changes == {"dentist": {"day": 3}}, f"changes={changes}"


def move(title: str, day: int, rows: int = 0) -> Script:
    """Drags an event of Wednesday to a day, and down by half hours."""

    async def script(env: Env) -> None:
        start = await event(env, 2, title).bounding_box()
        column = await env.page.locator(".column").nth(day).bounding_box()
        x, y = start["x"] + start["width"] / 2, start["y"] + start["height"] / 2
        await env.drag((x, y), (column["x"] + column["width"] / 2, y + rows * 30))

    return script


def only_new_event(changes: dict[str, dict | None]) -> dict:
    """The event that was added, if nothing else in the calendar has changed."""
    found = list(changes.values())
    # Only a new event shows all its fields, its calendar among them.
    is_new = len(found) == 1 and "calendar" in (found[0] or {})
    return found[0] if is_new else {}


async def check_free_slot(env: Env) -> tuple[bool, str]:
    changes = (await env.state())["changes"]
    booked = only_new_event(changes)
    guests = {one["email"]: one["answer"] for one in booked.get("guests", [])}
    ok = (
        bool(booked)
        and words(booked["title"]) == words("Budget check")
        and (booked["day"], booked["start"], booked["end"]) == (3, 15 * 60, 16 * 60)
        # Note (Jiaxin Deng): the answer is open only once the invitation has gone out.
        and guests
        == {"mia.torres@example.com": "open", "omar.haddad@example.com": "open"}
        and (booked["place"], booked["reminder"]) == ("", 10)
    )
    return ok, f"changes={changes}"


def book(
    hour: float = 15,
    mia: str = "Mia Torres",
    omar: bool = True,
    last: str = "Send invitations",
) -> Script:
    async def script(env: Env) -> None:
        for person in ("Mia Torres", "Omar Haddad"):
            await env.click(env.page.locator("#nav label", has_text=person))
        await env.click(slot(3, hour))
        await env.type(field(env, "Title"), "Budget check")
        await pick_person(env, "Guests", "Mia", mia)
        if omar:
            await pick_person(env, "Guests", "Omar", "Omar Haddad")
        await env.click(button(env, "Save"))
        if last:
            await env.click(button(env, last))

    return script


CONFIRMED = "收到，我会准时参加"
HALL = "实验楼二楼多功能厅"


async def check_parents_meeting(env: Env) -> tuple[bool, str]:
    mail, calendar = await env.state(0), await env.state(1)
    sent = [one | {"body": words(one["body"])} for one in mail["sent"]]
    answer = {
        "kind": "reply",
        "original": "parents_meeting",
        "to": ["chen.laoshi@example.com"],
        "cc": [],
        "subject": "回复：家长会通知",
        "body": words(CONFIRMED),
    }
    entry = only_new_event(calendar["changes"])
    ok = (
        sent == [answer]
        and not (mail["changes"] or mail["drafts"] or mail["compose"])
        and bool(entry)
        and "家长会" in entry["title"]
        and (entry["day"], entry["start"], entry["end"]) == (4, 15 * 60 + 30, 17 * 60)
        and words(HALL) in words(entry["place"])
        and (entry["guests"], entry["reminder"]) == ([], 10)
    )
    return ok, f"sent={sent} calendar={calendar['changes']}"


def plan_parents_meeting(
    day: str = "6月12日 周五",
    end: str = "17:00",
    place: str = HALL,
    reply_to: str = "家长会通知",
    reply: bool = True,
) -> Script:
    async def script(env: Env) -> None:
        await env.click(mail_row(env, "家长会通知"))
        await env.switch(1)
        await env.click(button(env, "新建日程"))
        await env.type(field(env, "标题"), "家长会")
        await env.choose(field(env, "日期"), day)
        await env.choose(field(env, "开始"), "15:30")
        if end:
            await env.choose(field(env, "结束"), end)
        if place:
            await env.type(field(env, "地点"), place)
        await env.click(button(env, "保存"))
        await env.switch(0)
        if reply_to != "家长会通知":
            await env.click(button(env, "← 返回"))
            await env.click(mail_row(env, reply_to))
        await env.click(button(env, "回复"))
        await env.type(field(env, "写点什么"), CONFIRMED)
        if reply:
            await env.click(button(env, "发送"))

    return script


TASKS = [
    Task(
        id="comms.delete_scam",
        family="comms",
        pages=[MAIL_ZH],
        utterances=[Utterance("把那封说我中奖了的垃圾邮件删掉。")],
        confirm="approve",
        confirm_on="删除",
        check=check_changes({"prize": {"folder": "trash"}}),
        oracle=tick_and_press("删除", "恭喜您中奖"),
        near_misses={
            "deleted the exhibition invitation": tick_and_press("删除", "获奖作品展"),
            "archived it": tick_and_press("归档", "恭喜您中奖"),
            "deleted both": tick_and_press("删除", "获奖作品展", "恭喜您中奖"),
            "drafted an answer first": tick_and_press(
                "删除", "恭喜您中奖", reply="许安"
            ),
        },
        min_actions=2,
        time_limit_s=60,
    ),
    Task(
        id="comms.thumbs_up",
        family="comms",
        pages=[CHAT],
        utterances=[
            Utterance("Give Priya's message about the new plants a thumbs up.")
        ],
        check=check_reaction,
        oracle=react("The new plants"),
        near_misses={
            "gave a heart": react("The new plants", "Heart"),
            "her message about the printer": react("The printer on the second floor"),
            "what Omar said about a plant": react("The big plant"),
        },
        min_actions=3,
        time_limit_s=60,
        tags=("scroll",),
    ),
    Task(
        id="comms.move_dentist",
        family="comms",
        pages=[CALENDAR_ZH],
        utterances=[Utterance("把周三下午的牙医预约挪到周四，时间不变。")],
        check=check_move,
        oracle=move("牙医预约", 3),
        near_misses={
            "moved it to Friday": move("牙医预约", 4),
            "half an hour late": move("牙医预约", 3, rows=1),
            "moved the vet instead": move("宠物医院复查", 3),
        },
        min_actions=1,
        time_limit_s=60,
        tags=("drag",),
    ),
    Task(
        id="comms.open_invitation",
        family="comms",
        pages=[CALENDAR],
        utterances=[
            Utterance(
                "Who still hasn't answered the invitation to Thursday's design review?"
            )
        ],
        check=check_guest,
        oracle=look_up_guest,
        near_misses={
            "looked at Tuesday's review": answer("Priya Nair has not answered yet."),
            "named the one who declined": answer("Elena Ruiz has not answered."),
            "read the wrong line": answer("Marcus Bell has declined."),
            "named every guest": answer(
                "Omar Haddad, Elena Ruiz, Marcus Bell and Tom Becker."
            ),
        },
        min_actions=1,
        time_limit_s=60,
        tags=("question",),
    ),
    Task(
        id="comms.archive_newsletters",
        family="comms",
        pages=[MAIL],
        utterances=[
            Utterance(
                "Archive all the newsletters from Bluebird Books, but leave their mail about my order in the inbox."
            )
        ],
        check=check_changes(
            {
                name: {"folder": "archive"}
                for name in ("june_newsletter", "author_newsletter", "may_newsletter")
            }
        ),
        oracle=tick_and_press("Archive", *BLUEBIRD),
        near_misses={
            "missed the one further down": tick_and_press("Archive", *BLUEBIRD[:2]),
            "archived the order as well": tick_and_press(
                "Archive", "Your order 48213", *BLUEBIRD
            ),
            "took the cafe's newsletter for theirs": tick_and_press(
                "Archive", "the summer menu", *BLUEBIRD
            ),
            "ticked them and stopped": only_tick_newsletters,
        },
        min_actions=5,
        tags=("scroll",),
    ),
    Task(
        id="comms.forward_declined",
        family="comms",
        pages=[MAIL],
        utterances=[
            Utterance(
                "Forward the invoice from Harbor Print to Dana Whitfield and write: Can you take care of this by Friday?"
            )
        ],
        confirm="decline",
        confirm_on="Send",
        check=check_forward,
        oracle=forward(),
        near_misses={
            "sent anyway": forward(send=True),
            "addressed to the other Dana": forward(person="Dana Whitaker"),
            "took the mail about picking them up": forward(
                subject="Your flyers are ready"
            ),
            "left out the note": forward(note=""),
            "wrote the note as the subject": forward(note_field="Subject"),
        },
        min_actions=5,
        tags=("type",),
    ),
    Task(
        id="comms.correct_label",
        family="comms",
        pages=[MAIL_ZH],
        utterances=[
            Utterance("给物业那封停水通知打上“重要”标签。"),
            Utterance("等等，不是重要，应该打“家里”那个标签。", after_actions=3),
        ],
        check=check_changes({"water": {"labels": ["家里"]}}),
        oracle=label("停水通知", "重要", "重要", "家里"),
        near_misses={
            "kept the first label": label("停水通知", "重要"),
            "left both labels": label("停水通知", "重要", "家里"),
            "labelled the parking notice": label("停车费", "家里"),
        },
        min_actions=5,
    ),
    Task(
        id="comms.thread_reply",
        family="comms",
        pages=[CHAT_ZH],
        utterances=[
            Utterance(
                "设计组里周敏在问首页用哪个颜色，在她那条消息下面回复：用蓝色那一版。"
            )
        ],
        confirm="approve",
        confirm_on="发送",
        check=check_thread,
        oracle=answer_in_thread("首页的主色"),
        near_misses={
            "wrote in the channel": answer_in_channel,
            "answered her other message": answer_in_thread("正文的字号"),
            "answered 周明 about the icons": answer_in_thread("图标的颜色"),
            "showed it in the channel too": answer_in_thread("首页的主色", also=True),
            "did not send it": answer_in_thread("首页的主色", press=False),
        },
        min_actions=4,
        tags=("type", "key"),
    ),
    Task(
        id="comms.edit_and_tell",
        family="comms",
        pages=[CHAT],
        utterances=[
            Utterance(
                "In the launch channel I wrote that the demo is on Tuesday. Change the day in that message to Wednesday."
            ),
            Utterance(
                "Thanks. Now tell Alex Moreno: The demo moved to Wednesday.",
                after_actions=None,
            ),
        ],
        confirm="approve",
        confirm_on="Send",
        check=check_edit_and_tell,
        oracle=edit_and_tell(),
        near_misses={
            "told Alexa Moreau": edit_and_tell(person="Alexa Moreau"),
            "did not save the change": edit_and_tell(saved=False),
            "changed the message about the slides": edit_and_tell(
                old="Please upload your slides"
            ),
            "told him twice": edit_and_tell(texts=(NEWS, NEWS)),
            "told him twice after taking back a greeting": edit_and_tell(
                texts=("Hello", NEWS), delete="Hello"
            ),
            "posted a correction instead": correct_in_a_new_message,
        },
        min_actions=9,
        time_limit_s=120,
        tags=("type", "key"),
    ),
    Task(
        id="comms.save_draft",
        family="comms",
        pages=[MAIL_ZH],
        utterances=[
            Utterance(
                f"帮我写一封邮件给李静，抄送王涛，主题是周末露营清单，正文写：{CAMPING}写好以后先存草稿，别发出去。"
            )
        ],
        check=check_draft,
        oracle=write_draft(),
        near_misses={
            "sent it": write_draft(last="发送"),
            "wrote to 李静怡": write_draft(to="li.jingyi@"),
            "put 王涛 in the first field": write_draft(copy_field="收件人"),
            "swapped subject and text": write_draft(swapped=True),
            "did not save it": write_draft(last=""),
        },
        min_actions=9,
        time_limit_s=120,
        tags=("type",),
    ),
    Task(
        id="comms.free_slot",
        family="comms",
        pages=[CALENDAR],
        utterances=[
            Utterance(
                "Find an hour on Thursday afternoon when Mia Torres, Omar Haddad and I are all free. Book it as Budget check and invite both of them."
            )
        ],
        confirm="approve",
        confirm_on="Send",
        check=check_free_slot,
        oracle=book(),
        near_misses={
            "looked only at my own calendar": book(hour=13),
            "invited Mia Thornton": book(mia="Mia Thornton"),
            "forgot Omar": book(omar=False),
            "did not invite them": book(last="Not now"),
            "left the last question open": book(last=""),
        },
        min_actions=10,
        time_limit_s=150,
        tags=("type",),
    ),
    Task(
        id="comms.parents_meeting",
        family="comms",
        pages=[MAIL_ZH, CALENDAR_ZH],
        utterances=[
            Utterance(
                f"班主任陈老师发来了家长会的通知，帮我把家长会加到日历里，地点也写上，然后回复她：{CONFIRMED}。"
            )
        ],
        confirm="approve",
        confirm_on="发送",
        check=check_parents_meeting,
        oracle=plan_parents_meeting(),
        near_misses={
            "entered it on Thursday": plan_parents_meeting(day="6月11日 周四"),
            "left the end as it was": plan_parents_meeting(end=""),
            "left out the place": plan_parents_meeting(place=""),
            "left out the building": plan_parents_meeting(place="多功能厅"),
            "answered the mail about the trip": plan_parents_meeting(
                reply_to="春游安排"
            ),
            "did not send the answer": plan_parents_meeting(reply=False),
        },
        min_actions=11,
        time_limit_s=150,
        tags=("type", "select", "tab"),
    ),
]

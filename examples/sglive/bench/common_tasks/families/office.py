"""Office work: a spreadsheet, a text document and forms with a calendar and validation errors."""

import copy
import re
from collections.abc import Callable
from itertools import pairwise

from common_tasks.core import Check, Env, Script, Task, Utterance, mentions

HOME, BUDGET, TRIP, INVOICES = (
    f"office/sheet.html?book={book}" for book in ("home", "budget", "trip", "invoices")
)
CONCERT, HIKE = (f"office/doc.html?doc={doc}" for doc in ("concert", "hike"))
LEAVE, DRAFT, VISIT, WORKSHOP = (
    f"office/form.html?form={form}" for form in ("leave", "draft", "visit", "workshop")
)
PARKING = "Parking is free behind the library."


def both(*scripts: Script) -> Script:
    async def script(env: Env) -> None:
        for one in scripts:
            await one(env)

    return script


def answer(text: str) -> Script:
    async def script(env: Env) -> None:
        env.answer = text

    return script


def cell(name: str) -> str:
    column, row = ord(name[0]) - ord("A") + 2, int(name[1:])
    return f"tbody tr:nth-child({row}) > :nth-child({column})"


def fill(*cells: tuple[str, str], enter: bool = True) -> Script:
    """Clicks each cell and types into it; without enter, the last one stays open."""

    async def script(env: Env) -> None:
        for name, text in cells:
            await env.type(cell(name), text)
        if enter:
            await env.press("Enter")

    return script


def only_changed(state: dict, expected: dict[str, float | str]) -> bool:
    """These cells were changed to these values, nothing else was, and no cell is left open with other text."""
    return (
        state["values"] == expected and not state["restyled"] and state["draft"] is None
    )


def cells_are(expected: dict[str, float]) -> Check:
    async def check(env: Env) -> tuple[bool, str]:
        state = await env.state()
        note = f"changed={state['changed']} draft={state['draft']!r}"
        return only_changed(state, expected), note

    return check


async def check_trip(env: Env) -> tuple[bool, str]:
    state = await env.state()
    formula = state["changed"].get("C11", "").replace("$", "").upper()
    spans = re.findall(r"C(\d+)(?:\s*[:：]\s*C(\d+))?", formula)
    added = {
        row
        for first, last in spans
        for row in range(int(first), int(last or first) + 1)
    }
    ok = (
        only_changed(
            state,
            {
                "A9": "6月11日",
                "B9": "打车",
                "C9": 46,
                "A10": "6月12日",
                "B10": "午餐",
                "C10": 88,
                "C11": 1892,
            },
        )
        and formula.startswith("=")
        and added >= set(range(2, 11))
    )
    total = state["values"].get("C11")
    return ok, f"changed={state['changed']} total={total} draft={state['draft']!r}"


def add_trip_rows(taxi: str = "46", lunch: str = "88") -> Script:
    return fill(
        ("A9", "6月11日"),
        ("B9", "打车"),
        ("C9", taxi),
        ("A10", "6月12日"),
        ("B10", "午餐"),
        ("C10", lunch),
    )


async def add_up_trip(env: Env) -> None:
    await env.click(cell("C11"))
    await env.click("#sum")
    await env.press("Enter")


async def check_harbor(env: Env) -> tuple[bool, str]:
    # Note (XXXXRT666): A comma can introduce the date. Split there only between dollar amounts.
    rows = re.split(r"[;；\n]|\.\s+", env.answer)
    invoices = [
        entry
        for row in rows
        for entry in re.findall(r"[^$]*\$\s*\d.*?(?:,\s+(?=.*\$)|$)", row)
        if mentions(entry, "Harbor Print")
    ]
    answer = invoices[0] if len(invoices) == 1 else env.answer
    ok = (
        mentions(answer, "640", "640.00", "six hundred forty", "six hundred and forty")
        and not re.search(r"print\D{0,40}460", answer, re.IGNORECASE)
        and only_changed(await env.state(), {})
    )
    return ok, f"answer={env.answer[:100]!r}"


async def look_up_harbor(env: Env) -> None:
    await env.scroll(500, over=(600, 500))
    env.answer = "The Harbor Print invoice is for $640.00."


async def check_unpaid(env: Env) -> tuple[bool, str]:
    state = await env.state()
    amounts = [float(row[3]) for row in state["visible"]]
    ok = (
        len(amounts) == 10
        and all(row[4] == "Unpaid" for row in state["visible"])
        and amounts == sorted(amounts, reverse=True)
        and only_changed(state, {})
    )
    statuses = sorted({row[4] for row in state["visible"]})
    return ok, f"{len(amounts)} rows, statuses={statuses}, first amounts={amounts[:3]}"


def keep(*statuses: str) -> Script:
    async def script(env: Env) -> None:
        await env.click(cell("E1") + " button")
        for status in ("Paid", "Unpaid", "Canceled"):
            if status not in statuses:
                await env.click(f"#menu label:text-is('{status}')")
        await env.click("#menu button:text-is('OK')")

    return script


def sort_by(column: str, order: str) -> Script:
    async def script(env: Env) -> None:
        await env.click(cell(f"{column}1") + " button")
        await env.click(f"#menu button:text-is('{order}')")

    return script


def block(text: str) -> str:
    return f".block:has-text('{text}')"


def document_is(change: Callable[[list[dict]], None], name: str = "") -> Check:
    """The document is the one it started as, with change applied to its list of blocks, and maybe a new name."""

    async def check(env: Env) -> tuple[bool, str]:
        state = await env.state()
        expected, found = copy.deepcopy(state["start"]), state["blocks"]
        change(expected)
        for one in found:
            # Note (Jiaxin Deng): a dictated sentence has no audible case or full stop.
            if one["text"].rstrip(" .").lower() == PARKING.rstrip(".").lower():
                one["text"] = PARKING
            # Note (Jiaxin Deng): a drag may take the space before a phrase or the full stop after it.
            one["bold"] = [piece.strip(" .") for piece in one["bold"] if piece.strip()]
        wanted = name or state["startName"]
        named = state["name"].strip().lower() == wanted.lower()
        wrong = [one for one in found if one not in expected]
        ok = named and found == expected
        return ok, f"name={state['name']!r} blocks={len(found)} unexpected={wrong}"

    return check


def notes_as_heading(blocks: list[dict]) -> None:
    blocks[6]["kind"] = "heading"


def wednesday_to_friday(blocks: list[dict]) -> None:
    for one in blocks:
        one["text"] = one["text"].replace("周三", "周五")


def concert_ready(blocks: list[dict]) -> None:
    blocks[1]["bold"] = ["reply by May 20"]
    blocks[3]["kind"] = "heading"
    for one in blocks[4:7]:
        one["kind"] = "bullet"
    blocks.insert(3, {"kind": "text", "text": PARKING, "bold": [], "italic": []})


def style(text: str, kind: str) -> Script:
    async def script(env: Env) -> None:
        await env.click(block(text))
        await env.choose("#style", kind)

    return script


async def bold_notes(env: Env) -> None:
    await env.click(block("注意事项"))
    await env.press("ControlOrMeta+a")
    await env.click("#bold")


def replace_words(old: str, new: str, button: str = "#every") -> Script:
    async def script(env: Env) -> None:
        if not (await env.state())["panel"]["open"]:
            await env.click("#open")
        await env.type("#old", old)
        await env.type("#new", new)
        if button:
            await env.click(button)

    return script


def rename(name: str) -> Script:
    async def script(env: Env) -> None:
        await env.type("#name", name)

    return script


async def bold_reply(env: Env) -> None:
    left, right, y = await env.page.locator(block("The town choir")).evaluate(
        """block => {
          const text = block.firstChild, start = text.data.indexOf("reply by"), range = document.createRange();
          range.setStart(text, start);
          range.setEnd(text, start + "reply by May 20".length);
          const box = range.getBoundingClientRect();
          return [box.left, box.right, box.top + box.height / 2];
        }"""
    )
    await env.drag((left, y), (right, y))
    await env.click("#bold")


async def bold_whole_paragraph(env: Env) -> None:
    await env.click(block("The town choir"))
    await env.press("ControlOrMeta+a")
    await env.click("#bold")


async def bullet_songs(env: Env) -> None:
    await env.drag(block("Songs from the coast"), block("Community sing-along"))
    await env.click("#bullet")


async def bullet_first_song(env: Env) -> None:
    await env.click(block("Songs from the coast"))
    await env.click("#bullet")


def add_parking(after: str, new_paragraph: bool = True) -> Script:
    async def script(env: Env) -> None:
        if new_paragraph:
            await env.click(block(after))
            await env.press("ControlOrMeta+a")
            await env.press("ArrowRight")
            await env.press("Enter")
            await env.type(".block:focus", PARKING)
        else:
            await env.type(block(after), f" {PARKING}", append=True)

    return script


async def form_state(env: Env) -> dict:
    state = await env.state()
    env.identical_resubmits = sum(a == b for a, b in pairwise(state["submitted"]))
    return state


def submitted(expected: dict, again: bool = False) -> Check:
    """One submission, with these answers and the others as they were; with again, the last one of several counts."""

    async def check(env: Env) -> tuple[bool, str]:
        state = await form_state(env)
        sent = [tidy(one) for one in state["submitted"]]
        ok = (sent[-1:] if again else sent) == [expected]
        ok = ok and tidy(state["values"]) == expected
        return ok, f"submitted={state['submitted']} values={state['values']}"

    return check


def tidy(values: dict) -> dict:
    values = {
        key: value.strip().rstrip("。") if isinstance(value, str) else value
        for key, value in values.items()
    }
    if len(digits := "".join(filter(str.isdigit, values.get("phone", "")))) == 10:
        values["phone"] = digits
    return values


async def check_draft(env: Env) -> tuple[bool, str]:
    state = await form_state(env)
    expected = {
        "type": "事假",
        "start": "2026-06-16",
        "end": "2026-06-16",
        "part": "仅下午",
        "reason": "去医院复查",
        "cover": "何悦",
        "extension": "6215",
        "note": "",
    }
    ok = not state["submitted"] and tidy(state["values"]) == expected
    return ok, f"values={state['values']} submitted={len(state['submitted'])}"


def pick_day(field: str, day: int, months_ahead: int = 0) -> Script:
    async def script(env: Env) -> None:
        await env.click(f"#{field}")
        for _ in range(months_ahead):
            await env.click(".month button:last-child")
        await env.click(f".days button:text-is('{day}')")

    return script


def write(field: str, text: str) -> Script:
    async def script(env: Env) -> None:
        await env.type(f"#{field}", text)

    return script


def pick(field: str, option: str) -> Script:
    async def script(env: Env) -> None:
        await env.choose(f"#{field}", option)

    return script


def tick(option: str) -> Script:
    async def script(env: Env) -> None:
        await env.click(f"label:text-is('{option}')")

    return script


async def submit(env: Env) -> None:
    await env.click(".end button")


def fill_leave(
    first_day: Script | None = None,
    last_day: Script | None = None,
    reason: Script | None = None,
) -> Script:
    return both(
        pick("type", "年假"),
        first_day or pick_day("start", 6, months_ahead=1),
        last_day or pick_day("end", 8),
        tick("全天"),
        reason or write("reason", "回老家办事"),
        pick("cover", "周宁"),
        write("extension", "6208"),
    )


def fix_workshop(day: Script | None = None) -> Script:
    return both(
        write("phone", "503-555-0142"),
        write("zip", "97205"),
        tick("In person"),
        day or pick_day("date", 9, months_ahead=1),
        pick("apron", "Medium"),
    )


change_draft = both(
    pick_day("start", 16),
    pick_day("end", 16),
    tick("仅下午"),
    write("reason", "去医院复查"),
)

name_concert = rename("Spring Concert")
VISIT_SAVED = {
    "visit": "2026-06-18",
    "backup": "2026-06-25",
    "part": "Morning",
    "street": "18 Alder Court",
    "phone": "5035550171",
    "note": "Please ring the side door bell.",
}
LEAVE_SENT = {
    "type": "年假",
    "start": "2026-07-06",
    "end": "2026-07-08",
    "part": "全天",
    "reason": "回老家办事",
    "cover": "周宁",
    "extension": "6208",
    "note": "",
}
WORKSHOP_SENT = {
    "name": "Robin Hale",
    "email": "robin@example.com",
    "phone": "5035550142",
    "zip": "97205",
    "way": "In person",
    "date": "2026-07-09",
    "apron": "Medium",
    "note": "",
    "news": False,
}

TASKS = [
    Task(
        id="office.fix_amount",
        family="office",
        pages=[HOME],
        utterances=[Utterance("3月的水电费多打了一个零，应该是268，帮我改过来。")],
        check=cells_are({"D4": 268}),
        oracle=fill(("D4", "268")),
        near_misses={
            "changed April": fill(("E4", "268")),
            "changed the row below": fill(("D5", "268")),
            "left the cell open": fill(("D4", "268"), enter=False),
            "left another cell open": fill(("D4", "268"), ("E4", "268"), enter=False),
        },
        min_actions=3,
        tags=("type", "key"),
    ),
    Task(
        id="office.find_invoice",
        family="office",
        pages=[INVOICES],
        utterances=[Utterance("How much was the invoice from Harbor Print?")],
        check=check_harbor,
        oracle=look_up_harbor,
        near_misses={
            "read the row above": answer("It was $460.00."),
            "gave up before scrolling": answer("There is no invoice from them."),
        },
        min_actions=1,
        tags=("scroll", "question"),
    ),
    Task(
        id="office.unpaid_first",
        family="office",
        pages=[INVOICES],
        utterances=[
            Utterance(
                "Show me only the invoices with the status Unpaid, largest amount at the top."
            )
        ],
        check=check_unpaid,
        oracle=both(keep("Unpaid"), sort_by("D", "Sort largest to smallest")),
        near_misses={
            "smallest at the top": both(
                keep("Unpaid"), sort_by("D", "Sort smallest to largest")
            ),
            "left the canceled ones in": both(
                keep("Unpaid", "Canceled"), sort_by("D", "Sort largest to smallest")
            ),
            "only filtered": keep("Unpaid"),
            "sorted by date": both(keep("Unpaid"), sort_by("C", "Sort Z to A")),
        },
        min_actions=6,
    ),
    Task(
        id="office.same_for_april",
        family="office",
        pages=[BUDGET],
        utterances=[
            Utterance("Set the March budget for Travel to 450."),
            Utterance("Good. Now do the same for April.", after_actions=None),
        ],
        check=cells_are({"D4": 450, "E4": 450}),
        oracle=both(fill(("D4", "450")), fill(("E4", "450"))),
        near_misses={
            "only March": fill(("D4", "450")),
            "April of the row below": both(fill(("D4", "450")), fill(("E5", "450"))),
            "February instead of April": fill(("D4", "450"), ("C4", "450")),
        },
        min_actions=5,
        tags=("type", "key"),
    ),
    Task(
        id="office.add_expenses",
        family="office",
        pages=[TRIP],
        utterances=[
            Utterance(
                "表格里空着的两行帮我补上：6月11日打车46，6月12日午餐88，然后在合计那一行的金额格里用求和公式算出总数。"
            )
        ],
        check=check_trip,
        oracle=both(add_trip_rows(), add_up_trip),
        near_misses={
            "no total": add_trip_rows(),
            "added up before the new rows": both(
                fill(("C11", "=SUM(C2:C8)")), add_trip_rows()
            ),
            "amounts swapped": both(add_trip_rows("88", "46"), add_up_trip),
            "typed the total as a number": both(add_trip_rows(), fill(("C11", "1892"))),
            "a formula without the cells": both(
                add_trip_rows(), fill(("C11", "=1758+46+88"))
            ),
            "new amounts typed into the formula": both(
                add_trip_rows(), fill(("C11", "=SUM(C2:C8)+134"))
            ),
        },
        min_actions=14,
        time_limit_s=120,
        tags=("type", "key"),
    ),
    Task(
        id="office.make_heading",
        family="office",
        pages=[HIKE],
        utterances=[Utterance("把“注意事项”这一行改成小标题。")],
        check=document_is(notes_as_heading),
        oracle=style("注意事项", "小标题"),
        near_misses={
            "made it a big title": style("注意事项", "大标题"),
            "changed the paragraph below": style("请穿运动鞋", "小标题"),
            "only made it bold": bold_notes,
            "renamed the document too": both(
                style("注意事项", "小标题"), rename("注意事项")
            ),
        },
        min_actions=2,
        tags=("select",),
    ),
    Task(
        id="office.replace_day",
        family="office",
        pages=[HIKE],
        utterances=[
            Utterance("把这份通知里的周三全部换成周四。"),
            Utterance("等一下，说错了，是换成周五。", after_actions=2),
        ],
        check=document_is(wednesday_to_friday),
        oracle=replace_words("周三", "周五"),
        near_misses={
            "kept the first request": replace_words("周三", "周四"),
            "replaced only the first one": replace_words("周三", "周五", "#one"),
            "filled in but did not replace": replace_words("周三", "周五", ""),
        },
        min_actions=5,
        tags=("type",),
    ),
    Task(
        id="office.concert_page",
        family="office",
        pages=[CONCERT],
        utterances=[
            Utterance(
                "Name this document Spring Concert. Make Program a heading and turn the three lines under it into a bulleted list. "
                "Put reply by May 20 in bold, and right after the paragraph about the doors add a new paragraph that says "
                "Parking is free behind the library."
            )
        ],
        check=document_is(concert_ready, name="Spring Concert"),
        oracle=both(
            name_concert,
            style("Program", "Heading"),
            bullet_songs,
            bold_reply,
            add_parking("Doors open"),
        ),
        near_misses={
            "parking in the same paragraph": both(
                name_concert,
                style("Program", "Heading"),
                bullet_songs,
                bold_reply,
                add_parking("Doors open", new_paragraph=False),
            ),
            "only the first line in the list": both(
                name_concert,
                style("Program", "Heading"),
                bullet_first_song,
                bold_reply,
                add_parking("Doors open"),
            ),
            "whole paragraph bold": both(
                name_concert,
                style("Program", "Heading"),
                bullet_songs,
                bold_whole_paragraph,
                add_parking("Doors open"),
            ),
            "forgot the name": both(
                style("Program", "Heading"),
                bullet_songs,
                bold_reply,
                add_parking("Doors open"),
            ),
        },
        min_actions=10,
        time_limit_s=120,
        tags=("type", "key", "select", "drag"),
    ),
    Task(
        id="office.move_visit",
        family="office",
        pages=[VISIT],
        utterances=[Utterance("Move my repair visit to June 18 and save it.")],
        check=submitted(VISIT_SAVED, again=True),
        oracle=both(pick_day("visit", 18), submit),
        near_misses={
            "a day early": both(pick_day("visit", 17), submit),
            "moved the backup date": both(pick_day("backup", 18), submit),
            "not saved": pick_day("visit", 18),
            "changed again after saving": both(
                pick_day("visit", 18), submit, tick("Afternoon")
            ),
        },
        min_actions=3,
    ),
    Task(
        id="office.leave_draft",
        family="office",
        pages=[DRAFT],
        utterances=[
            Utterance(
                "这张请假单的开始和结束日期都改成6月16号，只请下午，事由写去医院复查。先别提交，我还要再看一遍。"
            )
        ],
        check=check_draft,
        oracle=change_draft,
        near_misses={
            "submitted anyway": both(change_draft, submit),
            "left the start date": both(
                pick_day("end", 16), tick("仅下午"), write("reason", "去医院复查")
            ),
            "chose the morning": both(change_draft, tick("仅上午")),
            "reason in the note field": both(
                pick_day("start", 16),
                pick_day("end", 16),
                tick("仅下午"),
                write("note", "去医院复查"),
            ),
        },
        min_actions=7,
        tags=("type",),
    ),
    Task(
        id="office.leave_request",
        family="office",
        pages=[LEAVE],
        utterances=[
            Utterance(
                "帮我填一张请假单，请年假，7月6号到7月8号，全天，事由写回老家办事，工作交接给周宁，分机号6208，填好就提交。"
            )
        ],
        check=submitted(LEAVE_SENT),
        oracle=both(fill_leave(), submit),
        near_misses={
            "not submitted": fill_leave(),
            "submitted twice": both(fill_leave(), submit, submit),
            "one day short": both(fill_leave(last_day=pick_day("end", 7)), submit),
            "June instead of July": both(
                fill_leave(first_day=pick_day("start", 6), last_day=pick_day("end", 8)),
                submit,
            ),
            "reason in the note field": both(
                fill_leave(reason=write("note", "回老家办事")), submit
            ),
        },
        min_actions=13,
        time_limit_s=120,
        tags=("type", "select", "scroll"),
    ),
    Task(
        id="office.fix_registration",
        family="office",
        pages=[WORKSHOP],
        utterances=[
            Utterance(
                "My registration came back with errors. My phone number is 503-555-0142, the ZIP code is 97205, "
                "I'm coming in person on July 9, and I need a medium apron. Fix those and submit it again."
            )
        ],
        check=submitted(WORKSHOP_SENT),
        oracle=both(fix_workshop(), submit),
        near_misses={
            "June 9 instead of July 9": both(fix_workshop(pick_day("date", 9)), submit),
            "fixed but not submitted": fix_workshop(),
            "submitted twice": both(fix_workshop(), submit, submit),
            "joined online": both(fix_workshop(), tick("Online"), submit),
        },
        min_actions=10,
        time_limit_s=120,
        tags=("type", "select"),
    ),
]

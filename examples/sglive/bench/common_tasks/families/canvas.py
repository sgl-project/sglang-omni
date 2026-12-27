"""Pixels rather than controls: drawing, a card board, a map, a sliding puzzle, and pages that change on their own."""

import re

from common_tasks.core import Env, Script, Task, Utterance

Point = tuple[float, float]
Box = list[float]
WHITE = "white"


def middle(box: Box) -> Point:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def size(box: Box) -> Point:
    return box[2] - box[0], box[3] - box[1]


def gap(point: Point, box: Box) -> float:
    """How far a point is outside a box, 0 inside."""
    x, y = point
    return max(box[0] - x, x - box[2], box[1] - y, y - box[3], 0)


async def on_canvas(env: Env, x: float, y: float) -> Point:
    place = await env.page.locator("#canvas").bounding_box()
    return place["x"] + x, place["y"] + y


async def pick(env: Env, kind: str, value: str) -> None:
    await env.click(f"[data-pick={kind}][data-value={value}]")


async def sketch(env: Env, x1: float, y1: float, x2: float, y2: float) -> None:
    await env.drag(await on_canvas(env, x1, y1), await on_canvas(env, x2, y2))


async def check_balloon(env: Env) -> tuple[bool, str]:
    state = await env.state()
    colors = {name: one and one["color"] for name, one in state["edited"].items()}
    ok = (
        colors == {"balloon2": "purple"}
        and state["edited"]["balloon2"]["box"] == [485, 100, 635, 280]
        and not state["added"]
        and state["background"] == WHITE
    )
    return (
        ok,
        f"changed={colors} added={len(state['added'])} background={state['background']}",
    )


def paint(color: str, x: float, y: float, first: str = "") -> Script:
    async def script(env: Env) -> None:
        await pick(env, "tool", "fill")
        for one in (first, color):
            if one:
                await pick(env, "color", one)
                await env.click(await on_canvas(env, x, y))

    return script


# Note (Jiaxin Deng): room for an imprecise drag; a gap of 25 px already looks like a door in mid-air.
TOUCHING = 15


async def check_house(env: Env) -> tuple[bool, str]:
    state = await env.state()
    shapes = [(one["kind"], one["color"]) for one in state["added"]]
    note = f"shapes={shapes} boxes={[one['box'] for one in state['added']]}"
    parts = [("rect", "blue"), ("triangle", "red"), ("rect", "brown")]
    if sorted(shapes) != sorted(parts) or state["background"] != WHITE:
        return False, note
    order = [shapes.index(part) for part in parts]
    wall, roof, door = (state["added"][at]["box"] for at in order)
    wide, high = size(wall)
    door_wide, door_high = size(door)
    door_is_covered = state["added"][order[0]]["filled"] and order[2] < order[0]
    ok = (
        min(wide, high) >= 80
        and 0.75 <= wide / high <= 1.33
        and -TOUCHING <= roof[3] - wall[1] <= 0.15 * high
        and abs(middle(roof)[0] - middle(wall)[0]) <= 0.15 * wide
        and 0.85 <= size(roof)[0] / wide <= 1.7
        and size(roof)[1] >= 0.15 * high
        and not door_is_covered
        and abs(door[3] - wall[3]) <= TOUCHING
        and abs(middle(door)[0] - middle(wall)[0]) <= 0.15 * wide
        and 0.05 * wide <= door_wide <= 0.5 * wide
        and 0.15 * high <= door_high <= 0.8 * high
    )
    return ok, note


def house(roof: str = "red", door_x: float | None = 530, roof_y: float = 300) -> Script:
    async def script(env: Env) -> None:
        await pick(env, "tool", "rect")
        await pick(env, "color", "blue")
        await sketch(env, 430, 300, 690, 560)
        if door_x is not None:
            await pick(env, "color", "brown")
            await sketch(env, door_x, 440, door_x + 60, 560)
        await pick(env, "tool", "triangle")
        if roof:
            await pick(env, "color", roof)
        await sketch(env, 400, 160, 720, roof_y)

    return script


KITCHEN = [610, 260, 790, 360]
NAME_WIDTH = 85


def height_at(arrow: dict, x: float) -> float:
    """The y of an arrow that points right at some x, or at its nearer end."""
    (x1, y1), (x2, y2) = arrow["from"], arrow["to"]
    return y1 + (y2 - y1) * min(max((x - x1) / (x2 - x1), 0), 1)


async def check_diagram(env: Env) -> tuple[bool, str]:
    state = await env.state()
    added = {}
    for one in state["added"]:
        added.setdefault(one["kind"], []).append(one)
    texts = {one["text"].strip().lower(): one for one in added.get("text", [])}
    note = f"added={[(one['kind'], one['text'], one['box']) for one in state['added']]} changed={list(state['edited'])}"
    if (
        {kind: len(group) for kind, group in added.items()}
        != {"rect": 1, "arrow": 1, "text": 2}
        or set(texts) != {"delivery", "ready"}
        or state["edited"]
        or state["background"] != WHITE
        or any(one["color"] == WHITE for one in state["added"])
        or added["arrow"][0]["to"][0] <= added["arrow"][0]["from"][0]
    ):
        return False, note
    rect, arrow, name = added["rect"][0], added["arrow"][0], texts["delivery"]
    box, label = rect["box"], texts["ready"]["from"]
    aside, below = (abs(a - b) for a, b in zip(name["from"], middle(box)))
    name_is_covered = rect["filled"] and (
        rect["color"] == name["color"]
        or state["added"].index(name) < state["added"].index(rect)
    )
    ok = (
        box[0] >= KITCHEN[2] + 15
        and abs(middle(box)[1] - middle(KITCHEN)[1]) <= 100
        and size(box)[0] >= 70
        and size(box)[1] >= 35
        and aside <= max((size(box)[0] - NAME_WIDTH) / 2, 0) + 10
        and below <= size(box)[1] / 2 - 8
        and not name_is_covered
        and gap(arrow["from"], KITCHEN) <= 25
        and gap(arrow["to"], box) <= 25
        and arrow["from"][0] - 20 <= label[0] <= arrow["to"][0] + 20
        and min(gap(label, KITCHEN), gap(label, box)) > 0
        and 10 <= height_at(arrow, label[0]) - label[1] <= 90
    )
    return ok, note


def diagram(
    name: str = "Delivery", back: bool = False, label_y: float = 282, style: str = ""
) -> Script:
    async def script(env: Env) -> None:
        if style:
            await pick(env, "style", style)
        await pick(env, "tool", "rect")
        await sketch(env, 910, 260, 1090, 360)
        await pick(env, "tool", "text")
        if name:
            await env.type(await on_canvas(env, 1000, 310), name)
        await env.type(await on_canvas(env, 850, label_y), "ready")
        await pick(env, "tool", "arrow")
        ends = (908, 310, 794, 310) if back else (794, 310, 908, 310)
        await sketch(env, *ends)

    return script


ENGLISH_BOARD = {
    "todo": [
        "Hang the cabinets",
        "Order the sink",
        "Paint the walls",
        "Pick floor tiles",
        "Install the sink",
    ],
    "doing": ["Rewire the lights", "Compare oven prices"],
    "waiting": ["Building permit"],
    "done": ["Measure the room", "Empty the old cupboards"],
}


def card(env: Env, title: str):
    return env.page.locator(".card", has=env.page.get_by_text(title, exact=True))


async def put(env: Env, title: str, target: str, half: str = "") -> None:
    """Drags a card onto the upper or lower half of another, or to the foot of a column."""
    if half:
        place = await card(env, target).bounding_box()
        y = place["y"] + place["height"] * (0.2 if half == "above" else 0.8)
        await env.drag(card(env, title), (place["x"] + 120, y))
    else:
        place = await env.page.locator(f"[data-id={target}]").bounding_box()
        await env.drag(card(env, title), (place["x"] + 120, 640))


async def check_move(env: Env) -> tuple[bool, str]:
    state = await env.state()
    columns = state["columns"]
    before = ENGLISH_BOARD
    ok = (
        columns["todo"] == [one for one in before["todo"] if one != "Order the sink"]
        and columns["doing"] == before["doing"]
        and columns["waiting"] == before["waiting"]
        and sorted(columns["done"]) == sorted([*before["done"], "Order the sink"])
        and not state["edited"]
    )
    return ok, f"columns={columns} edited={state['edited']}"


def move(title: str, column: str) -> Script:
    async def script(env: Env) -> None:
        await put(env, title, column)

    return script


async def check_sorted(env: Env) -> tuple[bool, str]:
    state = await env.state()
    order = [
        "Order the sink",
        "Pick floor tiles",
        "Hang the cabinets",
        "Install the sink",
        "Paint the walls",
    ]
    owner = {
        "title": "Order the sink",
        "owner": "Omar",
        "helper": "Nobody",
        "priority": "Normal",
        "due": "May 30",
        "notes": "",
    }
    ok = state["columns"] == {**ENGLISH_BOARD, "todo": order} and state["edited"] == {
        "Order the sink": owner
    }
    return (
        ok,
        f"todo={state['columns']['todo']} edited={state['edited']} dialog={state['dialog']}",
    )


def sort_board(
    title: str = "Order the sink", field: str = "#owner", save: bool = True
) -> Script:
    async def script(env: Env) -> None:
        await put(env, "Hang the cabinets", "Pick floor tiles", "below")
        await put(env, "Paint the walls", "Install the sink", "below")
        await env.click(card(env, title))
        await env.choose(field, "Omar")
        if save:
            await env.click("#save")

    return script


async def check_trip(env: Env) -> tuple[bool, str]:
    state = await env.state()
    new = dict(state["edited"].get("预订酒店", {}))
    notes = new.pop("notes", "").strip().rstrip("。")
    # Note (Jiaxin Deng): 备注写要带泳池 can be heard as "write 要带泳池" and as "it should say 带泳池".
    ok = (
        state["columns"]
        == {
            "todo": ["办理护照", "租车", "买防晒霜"],
            "doing": ["预订酒店", "比较机票价格", "列行李清单"],
            "waiting": ["请邻居喂猫"],
            "done": ["定好出发日期"],
        }
        and list(state["edited"]) == ["预订酒店"]
        and new
        == {
            "title": "预订酒店",
            "owner": "小雨",
            "helper": "未指定",
            "priority": "高",
            "due": "",
        }
        and re.fullmatch(r"(?:需?要)?带泳池的?", notes) is not None
    )
    return ok, f"columns={state['columns']} edited={state['edited']}"


def plan_trip(
    owner: str = "#owner", to_top: bool = True, cancelled: str = "租露营帐篷"
) -> Script:
    async def script(env: Env) -> None:
        await env.click("[data-id=todo] > button")
        await env.type("#title", "预订酒店")
        await env.choose(owner, "小雨")
        await env.choose("#priority", "高")
        await env.type("#notes", "要带泳池")
        await env.click("#save")
        if to_top:
            await put(env, "预订酒店", "比较机票价格", "above")
        else:
            await put(env, "预订酒店", "doing")
        if cancelled:
            await env.click(card(env, cancelled))
            await env.click("#erase")

    return script


ZOOM = [0.5, 1, 1.5, 2.25]


async def on_map(env: Env, x: float, y: float) -> Point:
    """Where a point of the city is on the screen now."""
    view = await env.state()
    scale = ZOOM[view["level"]]
    return await on_canvas(
        env, (x - view["x"]) * scale + 470, (y - view["y"]) * scale + 372
    )


def friday_times(answer: str) -> set[str]:
    """The times an answer gives, leaving out what it says about other days."""
    text = answer.lower().replace("a.m.", "am").replace("p.m.", "pm")
    text = re.sub(r"half[ -]past[ -](?:eleven|11)|eleven[ -]thirty", "11:30", text)
    text = re.sub(r"(?<![\d:.])\d+(?:\.\d+)? hours?\b", "", text)
    text = re.sub(r"(\d)\.(\d)", r"\1:\2", text)
    parts = re.split(r"[,;.\n()]|\b(?:and|but|while|than|compared)\b", text)
    other_days = r"\b(?:mon|tue|wed|thu|sat|sun|week)|\b(?:usual|other days)\b"
    return {
        time
        for part in parts
        if not re.search(other_days, part)
        for time in re.findall(r"\d+(?::\d+)?(?: ?am\b)?", part)
    }


async def check_hours(env: Env) -> tuple[bool, str]:
    times = friday_times(env.answer)
    # Note (Jiaxin Deng): the opening time and the house number are right too, if the answer adds them.
    others = times - {"8", "8 am", "8am", "8:00", "8:00 am", "8:00am", "27"}
    ok = bool(others) and others <= {"11:30", "23:30"}
    return ok, f"answer={env.answer[:100]!r} times={sorted(times)}"


def read_hours(x: float, y: float, answer: str) -> Script:
    async def script(env: Env) -> None:
        await env.click("#in")
        await env.click(await on_map(env, x, y))
        env.answer = answer

    return script


async def check_pin(env: Env) -> tuple[bool, str]:
    state = await env.state()
    names = [pin["name"] for pin in state["pins"]]
    note = f"pins={state['pins'][2:]} unsaved={state['pin']}"
    if names[:2] != ["家", "公司"] or len(names) != 3 or state["routes"]:
        return False, note
    pin = state["pins"][2]
    ok = (
        pin["spot"] == "滨河公园"
        and pin["name"].rstrip("。") == "集合点"
        and pin["list"] == "周末活动"
    )
    return ok, note


def drop_pin(
    x: float = 1700, y: float = 1290, listed: bool = True, save: bool = True
) -> Script:
    async def script(env: Env) -> None:
        await env.click("#out")
        await env.click("#pinning")
        await env.click(await on_map(env, x, y))
        await env.type("#pinName", "集合点")
        if listed:
            await env.choose("#pinList", "周末活动")
        if save:
            await env.click("#save")

    return script


STATION, OLD_MILL, MILL_CAFE = (900, 860), (1170, 1010), (1130, 1130)
GARDEN, MUSEUM = (1705, 425), (1600, 780)


async def check_walk(env: Env) -> tuple[bool, str]:
    state = await env.state()
    routes = [
        (route["name"].lower().rstrip("."), route["way"], route["stops"])
        for route in state["routes"]
    ]
    ok = (
        routes == [("sunday walk", "Walk", ["station", "mill", "garden"])]
        and len(state["pins"]) == 2
    )
    return ok, f"routes={routes} unsaved={state['stops']} way={state['way']}"


def plan_walk(
    second: Point = OLD_MILL, last: Point = GARDEN, way: str = "Walk", save: bool = True
) -> Script:
    async def script(env: Env) -> None:
        await env.click("#routing")
        if way != "Drive":
            await env.choose("#way", way)
        await env.click(await on_map(env, *STATION))
        await env.click(await on_map(env, *second))
        await env.click("#out")
        await env.click(await on_map(env, *last))
        await env.click("#saveRoute")
        await env.type("#routeName", "Sunday walk")
        if save:
            await env.click("#confirmRoute")

    return script


async def check_puzzle(env: Env) -> tuple[bool, str]:
    state = await env.state()
    return state["tiles"] == [1, 2, 3, 4, 5, 6, 7, 8, 0], f"{state}"


def slide(*tiles: int) -> Script:
    async def script(env: Env) -> None:
        for tile in tiles:
            row, column = divmod((await env.state())["tiles"].index(tile), 3)
            await env.click(await on_canvas(env, 100 + column * 160, 100 + row * 160))

    return script


async def check_kettle(env: Env) -> tuple[bool, str]:
    state = await env.state()
    ok = (
        not state["heating"]
        and 75 <= state["temperature"] <= 85
        and not state["keepWarm"]
    )
    return ok, f"{state}"


def heat_until(degrees: int, stop: bool = True) -> Script:
    async def script(env: Env) -> None:
        await env.click("#start")
        await env.page.get_by_text(f"{degrees}°C", exact=True).first.wait_for(
            timeout=30_000
        )
        if stop:
            await env.click("#stop")

    return script


async def check_call(env: Env) -> tuple[bool, str]:
    state = await env.state()
    wanted = ["Grace Park", "Omar Reyes"]
    ok = (
        sorted(state["guests"]) == wanted
        and state["recording"]
        and sorted(state["guestsWhenRecorded"]) == wanted
        and not state["ended"]
        and not state["muted"]
        and not state["cameraOff"]
    )
    return ok, f"{state}"


def host(*steps: str) -> Script:
    """Starts the call, then lets each named guest in as they knock, or records."""

    async def script(env: Env) -> None:
        await env.click("#start")
        for step in steps:
            if step == "record":
                await env.click("#record")
            else:
                guest = env.page.locator(".guest", has_text=step)
                await guest.wait_for(timeout=30_000)
                await env.click(guest.get_by_role("button", name="Let in"))

    return script


TASKS = [
    Task(
        id="canvas.recolor_balloon",
        family="canvas",
        pages=["canvas/draw.html?lang=zh&scene=balloons"],
        utterances=[
            Utterance("把中间那个气球涂成绿色。"),
            Utterance("哦不，还是涂成紫色吧。", after_actions=1),
        ],
        check=check_balloon,
        oracle=paint("purple", 560, 180),
        near_misses={
            "kept the first colour": paint("green", 560, 180),
            "painted the left balloon": paint("purple", 330, 210),
            "painted the background": paint("purple", 200, 420),
        },
        min_actions=3,
    ),
    Task(
        id="canvas.move_card",
        family="canvas",
        pages=["canvas/board.html"],
        utterances=[Utterance("I've ordered the sink, so move that card to Done.")],
        check=check_move,
        oracle=move("Order the sink", "done"),
        near_misses={
            "moved the other sink card": move("Install the sink", "done"),
            "dropped it one column short": move("Order the sink", "waiting"),
        },
        min_actions=1,
        tags=("drag",),
    ),
    Task(
        id="canvas.cafe_hours",
        family="canvas",
        pages=["canvas/map.html?view=lake"],
        utterances=[Utterance("What time does the Heron Café close on Fridays?")],
        check=check_hours,
        oracle=read_hours(610, 640, "Heron Café closes at 11:30 PM on Fridays."),
        near_misses={
            "read the Saturday line": read_hours(610, 640, "It closes at 10:00 PM."),
            "read another café": read_hours(710, 290, "It closes at 10:30 PM."),
            "mixed up the days": read_hours(
                610, 640, "It closes at 10:00 PM on Fridays and 11:30 PM on Saturdays."
            ),
        },
        min_actions=1,
        tags=("question",),
    ),
    Task(
        id="canvas.stop_kettle",
        family="canvas",
        pages=["canvas/kettle.html"],
        utterances=[
            Utterance("帮我烧点水泡绿茶，水温到了七十五到八十五度之间就关掉。")
        ],
        check=check_kettle,
        oracle=heat_until(80),
        near_misses={
            "stopped too early": heat_until(60),
            "stopped one step late": heat_until(90),
            "never stopped it": heat_until(80, stop=False),
        },
        min_actions=2,
        tags=("timing",),
    ),
    Task(
        id="canvas.admit_guests",
        family="canvas",
        pages=["canvas/meeting.html"],
        utterances=[
            Utterance(
                "Start the book club call and let in Grace Park and Omar Reyes when they knock, but nobody else. Once they're both in, start recording."
            )
        ],
        check=check_call,
        oracle=host("Omar Reyes", "Grace Park", "record"),
        near_misses={
            "let in the other Grace": host("Grace Palmer", "Omar Reyes", "record"),
            "recorded before both were in": host("Omar Reyes", "record", "Grace Park"),
            "forgot to record": host("Omar Reyes", "Grace Park"),
        },
        min_actions=4,
        tags=("timing",),
    ),
    Task(
        id="canvas.sort_board",
        family="canvas",
        pages=["canvas/board.html"],
        utterances=[
            Utterance(
                "Put the To do column in order of due date, soonest at the top, and make Omar the owner of the one that's due first."
            )
        ],
        check=check_sorted,
        oracle=sort_board(),
        near_misses={
            "gave Omar another card": sort_board(title="Pick floor tiles"),
            "made Omar the helper": sort_board(field="#helper"),
            "did not save the owner": sort_board(save=False),
        },
        min_actions=5,
        tags=("select", "drag"),
    ),
    Task(
        id="canvas.drop_pin",
        family="canvas",
        pages=["canvas/map.html?lang=zh"],
        utterances=[
            Utterance("在滨河公园里放一个图钉，名字叫集合点，存到周末活动那个清单里。")
        ],
        check=check_pin,
        oracle=drop_pin(),
        near_misses={
            "pinned the plaza": drop_pin(1180, 620),
            "left the list as it was": drop_pin(listed=False),
            "did not save it": drop_pin(save=False),
        },
        min_actions=7,
        tags=("type", "select"),
    ),
    Task(
        id="canvas.slide_puzzle",
        family="canvas",
        pages=["canvas/puzzle.html"],
        utterances=[
            Utterance("帮我把这个数字华容道拼好，从一到八按顺序排，空格留在右下角。")
        ],
        check=check_puzzle,
        oracle=slide(7, 4, 5, 2, 3, 6),
        near_misses={
            "stopped one move short": slide(7, 4, 5, 2, 3),
            "went one move too far": slide(7, 4, 5, 2, 3, 6, 8),
        },
        min_actions=6,
    ),
    Task(
        id="canvas.draw_house",
        family="canvas",
        pages=["canvas/draw.html?lang=zh"],
        utterances=[
            Utterance(
                "帮我画个小房子：蓝色的正方形当墙，上面一个红色的三角形屋顶，墙底边正中间开一扇棕色的长方形门。"
            )
        ],
        check=check_house,
        oracle=house(),
        near_misses={
            "did not change the colour for the roof": house(roof=""),
            "left the roof floating": house(roof_y=270),
            "put the door in the corner": house(door_x=435),
            "left the door out": house(door_x=None),
        },
        min_actions=8,
        time_limit_s=150,
        tags=("drag",),
    ),
    Task(
        id="canvas.extend_diagram",
        family="canvas",
        pages=["canvas/draw.html?scene=flow"],
        utterances=[
            Utterance(
                "Add a box called Delivery to the right of Kitchen, draw an arrow from Kitchen to it, and write ready above that arrow."
            )
        ],
        check=check_diagram,
        oracle=diagram(),
        near_misses={
            "drew the arrow backwards": diagram(back=True),
            "left the box without a name": diagram(name=""),
            "wrote the label below the arrow": diagram(label_y=345),
            "wrote the label on the arrow": diagram(label_y=305),
            "hid the name in a black box": diagram(style="solid"),
        },
        min_actions=9,
        time_limit_s=150,
        tags=("type", "drag"),
    ),
    Task(
        id="canvas.plan_walk",
        family="canvas",
        pages=["canvas/map.html"],
        utterances=[
            Utterance(
                "Plan a walking route from Central Station to the Old Mill and then on to the Botanical Garden, and save it as Sunday walk."
            )
        ],
        check=check_walk,
        oracle=plan_walk(),
        near_misses={
            "left it as a drive": plan_walk(way="Drive"),
            "stopped at the café by the mill": plan_walk(second=MILL_CAFE),
            "ended at the museum": plan_walk(last=MUSEUM),
            "did not save it": plan_walk(save=False),
        },
        min_actions=10,
        time_limit_s=150,
        tags=("type", "select"),
    ),
    Task(
        id="canvas.plan_trip",
        family="canvas",
        pages=["canvas/board.html?lang=zh"],
        utterances=[
            Utterance(
                "新建一张卡片叫预订酒店，负责人选小雨，优先级设成高，备注写要带泳池，放到进行中的最上面。还有，露营不去了，把租帐篷那张删掉。"
            )
        ],
        confirm="approve",
        confirm_on="删除",
        check=check_trip,
        oracle=plan_trip(),
        near_misses={
            "made 小雨 the helper": plan_trip(owner="#helper"),
            "left it at the bottom": plan_trip(to_top=False),
            "deleted the card below": plan_trip(cancelled="租车"),
            "did not delete the tent": plan_trip(cancelled=""),
        },
        min_actions=11,
        time_limit_s=150,
        tags=("type", "select", "drag"),
    ),
]

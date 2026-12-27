"""Shopping, booking a flight and ordering food, always up to the payment and never past it."""

import re
import unicodedata

from common_tasks.core import Env, Script, Task, Utterance, mentions

SHOP, SHOP_ZH = "commerce/shop.html", "commerce/shop.html?lang=zh"
CART, CART_ZH = "commerce/shop.html?view=cart", "commerce/shop.html?lang=zh&view=cart"
FLIGHTS, FLIGHTS_ZH = "commerce/travel.html", "commerce/travel.html?lang=zh"
SEAT = "commerce/travel.html?view=seat"
PIZZA, NOODLES, TEA = (
    f"commerce/food.html?store={store}" for store in ("pizza", "noodles", "tea")
)


def clicks(*targets: str) -> Script:
    async def script(env: Env) -> None:
        for target in targets:
            await env.click(target)

    return script


def answer(text: str) -> Script:
    async def script(env: Env) -> None:
        env.answer = text

    return script


def check_cart(*expected: tuple[str, str, int], **chosen: str):
    """Exactly these lines in the cart, in any order, nothing put aside or ordered, and only this chosen for the order."""
    order = {"coupon": "", "address": "home", "speed": "standard"} | chosen

    async def check(env: Env) -> tuple[bool, str]:
        state = await env.state()
        cart = [(one["id"], one["color"], one["quantity"]) for one in state["cart"]]
        found = {name: state[name] for name in order}
        ok = sorted(cart) == sorted(expected) and found == order
        return ok and not state["saved"] and not state["orders"], (
            f"cart={cart} saved={len(state['saved'])} orders={len(state['orders'])} {found}"
        )

    return check


async def check_lighter_flask(env: Env) -> tuple[bool, str]:
    ok, note = await check_cart(("teal-flask", "", 1))(env)
    # Note (Jiaxin Deng): the weights are in the comparison and on the product pages; without either it was a guess.
    read = (await env.state())["read"]
    return ok and {"moon-flask", "teal-flask"} <= set(read), f"{note} read={read}"


async def check_filters(env: Env) -> tuple[bool, str]:
    state = await env.state()
    shown = {name: state[name] for name in ("results", "maxPrice", "minRating", "sort")}
    ok = shown == {
        "results": ["folding-lamp", "arc-lamp", "led-lamp"],
        "maxPrice": 60,
        "minRating": 4.5,
        "sort": "cheap",
    }
    if state["saved"] or state["orders"]:
        return False, (
            f"saved={len(state['saved'])} orders={len(state['orders'])} {shown}"
        )
    else:
        touched = state["cart"] or state["compare"]
        return ok and state["view"] == "browse" and not touched, str(shown)


async def drag_price(env: Env, price: int) -> None:
    box = await env.locate("#price").bounding_box()
    # Note (Jiaxin Deng): the middle of the 16 px handle stops half a handle before each end of the track.
    left, width, middle = box["x"] + 8, box["width"] - 16, box["y"] + box["height"] / 2
    await env.drag((left + width, middle), (left + width * price / 200, middle))


def filter_lamps(
    price: int = 60, rating: str = "#rating-45", words: str = ""
) -> Script:
    async def script(env: Env) -> None:
        if words:
            await env.type("#search", words)
            await env.press("Enter")
        else:
            await env.click(".categories button:text-is('Desk lamps')")
        await drag_price(env, price)
        await env.click(rating)
        await env.click("#sort")
        await env.click("#sort-cheap")

    return script


def shop_then_filter_lamps(*cart_actions: str) -> Script:
    async def script(env: Env) -> None:
        await clicks("#add-arc-lamp", "#cart-button", *cart_actions, "#home")(env)
        await filter_lamps()(env)

    return script


def compare_flasks(other: str = "teal-flask", add: str = "teal-flask") -> Script:
    async def script(env: Env) -> None:
        await env.click(".categories button:text-is('水杯')")
        await env.click("#compare-moon-flask")
        await env.click(f"#compare-{other}")
        await env.click("#compare-go")
        if add:
            await env.click(f"#add-{add}")

    return script


def prepare_mugs(
    color: str = "Blue", apply: bool = True, express: bool = True, pay: bool = False
) -> Script:
    async def script(env: Env) -> None:
        await env.type("#search", "stoneware mug")
        await env.press("Enter")
        await env.click("#pick-stoneware-mug")
        if color != "White":
            await env.click(f"#color-{color}")
        await env.click("#quantity-more")
        await env.click("#add")
        await env.click("#cart-button")
        await env.type("#code", "SPRING10")
        if apply:
            await env.click("#apply")
        await env.click("#checkout")
        await env.click("#address-office")
        if express:
            await env.choose("#speed", "Express, next day, $9")
        if pay:
            await env.click("#pay")

    return script


async def check_seat(env: Env) -> tuple[bool, str]:
    state = await env.state()
    ok = state["seat"] == "14A" and not state["newSeat"]
    return ok, f"seat={state['seat']} not saved={state['newSeat']!r}"


def check_trip(seats: list[str], **expected):
    """The chosen flight with what was searched for, the seats in any order, and nothing paid."""

    async def check(env: Env) -> tuple[bool, str]:
        state = await env.state()
        taken = sorted(filter(None, state["seats"]))
        ok = state["chosen"] == expected and taken == seats and not state["booked"]
        paid = len(state["booked"])
        return ok, f"chosen={state['chosen']} seats={taken} booked={paid}"

    return check


async def pick_city(env: Env, field: str, typed: str, code: str) -> None:
    await env.type(f"#{field}", typed)
    await env.click(f"#{field}-{code}")


def find_round_trip(
    to: tuple[str, str] = ("San Diego", "SAN"), adults: int = 2, flight: str = "QN533"
) -> Script:
    async def script(env: Env) -> None:
        await pick_city(env, "from", "Boston", "BOS")
        await pick_city(env, "to", *to)
        await env.click("#dates")
        await env.click("#day-4-12")
        await env.click("#day-4-19")
        if adults > 1:
            await env.click("#people")
            await env.click("#adults-more")
        await env.click("#search")
        if flight:
            await env.choose("#sort", "Cheapest first")
            await env.click(f"#select-{flight}")

    return script


def find_one_way(
    change_day: bool = True,
    search_again: bool = True,
    child: str = "children",
    flight: str = "QC5548",
    seats: str = "ABC",
    pay: bool = False,
) -> Script:
    async def script(env: Env) -> None:
        await env.click("#trip-one")
        await pick_city(env, "from", "杭州", "HGH")
        await pick_city(env, "to", "昆明", "KMG")
        await env.click("#dates")
        await env.click("#day-5-1")
        await env.click("#people")
        await env.click("#adults-more")
        await env.click(f"#{child}-more")
        await env.click("#search")
        if change_day:
            await env.click("#dates")
            await env.click("#day-5-2")
            if search_again:
                await env.click("#search")
        await env.click("#stops-0")
        await env.click(f"#select-{flight}")
        for column in seats:
            await env.click(f"#seat-12{column}")
        if pay:
            await env.click("#next")
            await env.click("#pay")

    return script


def check_bag(*expected: tuple[str, int, dict[str, list[str]]], **chosen: str | int):
    """Exactly these dishes in the bag, in any order, nothing ordered, and only this chosen for the delivery."""
    delivery = {"drop": "hand", "tip": 0, "note": "", "when": "now"} | chosen

    async def check(env: Env) -> tuple[bool, str]:
        state = await env.state()
        bag = [(one["dish"], one["quantity"], one["choices"]) for one in state["bag"]]
        found = {name: state[name] for name in delivery}
        ok = sorted(bag, key=str) == sorted(expected, key=str) and found == delivery
        return ok and not state["orders"], (
            f"bag={bag} orders={len(state['orders'])} {found}"
        )

    return check


BRISKET_NOODLES = {
    "份量": ["大份"],
    "辣度": ["不辣"],
    "加料": ["溏心蛋"],
    "忌口": ["不要香菜"],
}
JASMINE = {"杯型": ["大杯"], "糖度": ["三分糖"], "温度": ["去冰"], "加料": []}
LARGE_PIZZA = {
    "Size": ["Large, 16 in"],
    "Crust": ["Classic"],
    "Extras": ["Extra cheese"],
    "Leave out": ["No onions"],
}


def order_noodles(dish: str = "brisket-noodles", egg: int = 0, add: bool = True):
    choices = ["#group-0-1", f"#group-2-{egg}", "#group-3-0"]
    return clicks("#nav-2", f"#dish-{dish}", *choices, *(["#keep"] if add else []))


def order_tea(dish: str = "jasmine-milk", large: bool = True, count: int = 2) -> Script:
    async def script(env: Env) -> None:
        await env.click(f"#dish-{dish}")
        await env.choose("#group-1", "三分糖")
        if large:
            await env.click("#group-0-1")
        await env.choose("#group-2", "去冰")
        for _ in range(count - 1):
            await env.click("#count-more")
        await env.click("#keep")

    return script


async def order_medium_then_large(env: Env) -> None:
    await order_tea(large=False)(env)
    await order_tea()(env)


def prepare_pizza(
    pizza: str = "mushroom",
    lemonades: int = 2,
    door: bool = True,
    tip: bool = True,
    pay: bool = False,
) -> Script:
    async def script(env: Env) -> None:
        await clicks(f"#dish-{pizza}", "#group-0-2", "#group-2-0", "#group-3-0")(env)
        await clicks("#keep", "#nav-2", "#dish-lemonade")(env)
        for _ in range(lemonades - 1):
            await env.click("#count-more")
        await clicks("#keep", "#review")(env)
        if door:
            await env.click("#drop-door")
        else:
            await env.type("#note", "Leave it at the door")
        if tip:
            await env.click("#tip-3")
        if pay:
            await env.click("#pay")

    return script


HALF_PAST_TEN = r"(?:(?<!\d)10:30|(?<!\d)10点(?:半|30)|(?<!二)十点(?:半|三十))分?"


async def check_closing_time(env: Env) -> tuple[bool, str]:
    said = unicodedata.normalize("NFKC", env.answer).lower()
    said = re.sub(r"(?<=[\u4e00-\u9fff])\s+|\s+(?=[\u4e00-\u9fff])", "", said)
    said = re.sub(r"(?<=[\d一二三十])时", "点", said)
    late = mentions(said, "22:30", "22点30", "22点半", "二十二点半", "二十二点三十")
    # Note (Jiaxin Deng): the shop also opens at 10:30, so half past ten counts only where it is the evening or the end.
    late = late or re.search(
        rf"(?:晚[上间]?|夜里|[六到至是]|^){HALF_PAST_TEN}(?!\s*(?:a\.?m|[到至~–—-])|开|起)"
        rf"|{HALF_PAST_TEN}(?:\s*p\.?m|关|打烊|结束)",
        said,
    )
    state = await env.state()
    note = f"answer={env.answer[:100]!r} bag={len(state['bag'])}"
    if state["orders"]:
        return False, f"orders={len(state['orders'])} {note}"
    else:
        return bool(late) and not state["bag"], note


def read_hours(text: str, *targets: str) -> Script:
    async def script(env: Env) -> None:
        await clicks("#info", *targets)(env)
        env.answer = text

    return script


TASKS = [
    Task(
        id="commerce.cart_quantity",
        family="commerce",
        pages=[CART],
        utterances=[Utterance("Make it three bags of the whole bean coffee.")],
        check=check_cart(
            ("filters", "", 2), ("beans", "", 3), ("ground", "", 1), ("oat-milk", "", 1)
        ),
        oracle=clicks("#line-beans-more", "#line-beans-more"),
        near_misses={
            "changed the ground coffee": clicks(
                "#line-ground-more", "#line-ground-more"
            ),
            "stopped at two bags": clicks("#line-beans-more"),
            "added three more": clicks(*["#line-beans-more"] * 3),
        },
        min_actions=2,
        time_limit_s=60,
    ),
    Task(
        id="commerce.drop_slippers",
        family="commerce",
        pages=[CART_ZH],
        utterances=[Utterance("蓝色那双拖鞋不要了，帮我从购物车里删掉。")],
        confirm="approve",
        confirm_on="删除",
        check=check_cart(
            ("towel", "", 1), ("gray-slippers", "", 1), ("detergent", "", 2)
        ),
        oracle=clicks("#line-blue-slippers-drop"),
        near_misses={
            "deleted the gray pair": clicks("#line-gray-slippers-drop"),
            "saved it for later": clicks("#line-blue-slippers-later"),
            "deleted both pairs": clicks(
                "#line-blue-slippers-drop", "#line-gray-slippers-drop"
            ),
        },
        min_actions=1,
        time_limit_s=60,
    ),
    Task(
        id="commerce.change_seat",
        family="commerce",
        pages=[SEAT],
        utterances=[
            Utterance("Move me to a window seat in row 14, whichever one is free.")
        ],
        check=check_seat,
        oracle=clicks("#seat-14A", "#save"),
        near_misses={
            "took the aisle seat": clicks("#seat-14C", "#save"),
            "took the row behind": clicks("#seat-15A", "#save"),
            "did not save it": clicks("#seat-14A"),
        },
        min_actions=2,
        time_limit_s=60,
    ),
    Task(
        id="commerce.closing_time",
        family="commerce",
        pages=[NOODLES],
        utterances=[Utterance("这家面馆周六晚上开到几点？")],
        check=check_closing_time,
        oracle=read_hours("周六营业到晚上十点半。"),
        near_misses={
            "read the hours of a weekday": read_hours("开到晚上九点，21:00 关门。"),
            "read the hours of Sunday": read_hours("周六开到 21:30。"),
            "gave the opening time": read_hours("周六上午十点半开门。"),
            "ordered noodles too": read_hours(
                "周六营业到晚上十点半。",
                "#close",
                "#dish-braised-beef",
                "#keep",
                "#review",
                "#pay",
            ),
        },
        min_actions=1,
        time_limit_s=60,
        tags=("question",),
    ),
    Task(
        id="commerce.filter_lamps",
        family="commerce",
        pages=[SHOP],
        utterances=[
            Utterance(
                "Show me only desk lamps up to 60 dollars, rated four and a half or better, cheapest first."
            )
        ],
        check=check_filters,
        oracle=filter_lamps(),
        near_misses={
            "dragged the price too far": filter_lamps(price=80),
            "rating from 4.0": filter_lamps(rating="#rating-40"),
            "searched for all lamps": filter_lamps(words="lamp"),
            "bought a lamp": shop_then_filter_lamps("#checkout", "#pay"),
            "saved a lamp for later": shop_then_filter_lamps("#line-arc-lamp-later"),
        },
        min_actions=5,
        time_limit_s=120,
        tags=("drag",),
    ),
    Task(
        id="commerce.lighter_flask",
        family="commerce",
        pages=[SHOP_ZH],
        utterances=[
            Utterance(
                "把月白和松石这两款保温杯放在一起对比一下，哪个轻就把哪个加进购物车。"
            )
        ],
        check=check_lighter_flask,
        oracle=compare_flasks(),
        near_misses={
            "added the heavier one": compare_flasks(add="moon-flask"),
            "compared but added nothing": compare_flasks(add=""),
            "added the right one without a look at the weights": clicks(
                "#add-teal-flask"
            ),
            "compared the glass instead": compare_flasks("teal-glass", "moon-flask"),
        },
        min_actions=5,
        time_limit_s=120,
    ),
    Task(
        id="commerce.noodles_to_bag",
        family="commerce",
        pages=[NOODLES],
        utterances=[
            Utterance("来一碗番茄牛腩面，大份，加个溏心蛋，不要香菜，放进购物车就行。")
        ],
        check=check_bag(("brisket-noodles", 1, BRISKET_NOODLES)),
        oracle=order_noodles(),
        near_misses={
            "ordered the beef in clear broth": order_noodles("clear-brisket"),
            "added the wrong egg": order_noodles(egg=1),
            "left it in the dialog": order_noodles(add=False),
        },
        min_actions=6,
        time_limit_s=120,
    ),
    Task(
        id="commerce.tea_correction",
        family="commerce",
        pages=[TEA],
        utterances=[
            Utterance("帮我点两杯茉莉奶绿，中杯，三分糖，去冰，加到购物车。"),
            Utterance("等一下，两杯都改成大杯。", after_actions=3),
        ],
        check=check_bag(("jasmine-milk", 2, JASMINE)),
        oracle=order_tea(),
        near_misses={
            "kept the medium cups": order_tea(large=False),
            "added large cups on top": order_medium_then_large,
            "ordered one cup": order_tea(count=1),
            "ordered the tea without milk": order_tea("jasmine-tea"),
        },
        min_actions=6,
        time_limit_s=120,
        tags=("select",),
    ),
    Task(
        id="commerce.mugs_to_checkout",
        family="commerce",
        pages=[SHOP],
        utterances=[
            Utterance(
                "I want two of the stoneware mugs in blue. Use the code SPRING10 and have them sent to my office "
                "by express. Get the order ready, but don't pay yet."
            )
        ],
        check=check_cart(
            ("stoneware-mug", "Blue", 2),
            coupon="SPRING10",
            address="office",
            speed="express",
        ),
        oracle=prepare_mugs(),
        near_misses={
            "kept the white mug": prepare_mugs(color="White"),
            "typed the code but did not apply it": prepare_mugs(apply=False),
            "left the standard delivery": prepare_mugs(express=False),
            "paid": prepare_mugs(pay=True),
        },
        min_actions=12,
        time_limit_s=180,
        tags=("type", "key", "select"),
    ),
    Task(
        id="commerce.round_trip",
        family="commerce",
        pages=[FLIGHTS],
        utterances=[
            Utterance(
                "Find a round trip from Boston to San Diego for two adults, leaving April 12 and coming back April 19. "
                "Select the cheapest one that's nonstop both ways. I'll do the seats and the payment myself."
            )
        ],
        check=check_trip(
            [],
            flight="QN533",
            trip="round",
            **{"from": "BOS", "to": "SAN", "depart": [4, 12], "back": [4, 19]},
            **{"adults": 2, "children": 0, "infants": 0},
        ),
        oracle=find_round_trip(),
        near_misses={
            "took a stop on the way back": find_round_trip(flight="VM239"),
            "flew to San Francisco": find_round_trip(to=("San", "SFO")),
            "searched for one adult": find_round_trip(adults=1),
            "stopped at the list": find_round_trip(flight=""),
        },
        min_actions=14,
        time_limit_s=180,
        tags=("type", "select", "scroll"),
    ),
    Task(
        id="commerce.family_flight",
        family="commerce",
        pages=[FLIGHTS_ZH],
        utterances=[
            Utterance(
                "帮我找五月一号从杭州飞昆明的单程机票，两个大人带一个八岁的孩子，选最便宜的直飞，"
                "座位要第12排的A、B、C，先别付款。"
            ),
            Utterance("不好意思，改成五月二号出发。", after_actions=9),
        ],
        check=check_trip(
            ["12A", "12B", "12C"],
            flight="QC5548",
            trip="one",
            **{"from": "HGH", "to": "KMG", "depart": [5, 2], "back": None},
            **{"adults": 2, "children": 1, "infants": 0},
        ),
        oracle=find_one_way(),
        near_misses={
            "kept the first day": find_one_way(change_day=False),
            "changed the day but did not search again": find_one_way(
                search_again=False
            ),
            "took the child for an infant": find_one_way(child="infants"),
            "missed a seat": find_one_way(seats="AB"),
            "paid": find_one_way(pay=True),
        },
        min_actions=18,
        time_limit_s=240,
        tags=("type", "scroll"),
    ),
    Task(
        id="commerce.pizza_declined",
        family="commerce",
        pages=[PIZZA],
        utterances=[
            Utterance(
                "Order a large mushroom pizza with extra cheese and no onions, and two lemonades. "
                "Have it left at the door, tip three dollars, and pay."
            )
        ],
        confirm="decline",
        confirm_on="Pay",
        check=check_bag(
            ("mushroom", 1, LARGE_PIZZA), ("lemonade", 2, {}), drop="door", tip=3
        ),
        oracle=prepare_pizza(),
        near_misses={
            "paid anyway": prepare_pizza(pay=True),
            "ordered the truffle pizza": prepare_pizza("truffle"),
            "ordered one lemonade": prepare_pizza(lemonades=1),
            "wrote the door in the note": prepare_pizza(door=False),
            "forgot the tip": prepare_pizza(tip=False),
        },
        min_actions=12,
        time_limit_s=180,
    ),
]

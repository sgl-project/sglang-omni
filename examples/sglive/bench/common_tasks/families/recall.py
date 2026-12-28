"""Requests that lean on an earlier one: tasks of the other families, asked in words that leave out a detail only the session holds."""

from __future__ import annotations

import random
from dataclasses import dataclass, fields
from pathlib import Path
from typing import NamedTuple

from common_tasks.core import FAMILIES, HERE, Task, Utterance, digest, load_tasks
from common_tasks.session import RECALL, Finished

# Of the finished requests in a session, how many have nothing to do with the task.
UNRELATED = 8


class Reference(NamedTuple):
    """The words of a task that point back, and the request they point to."""

    # The task whose pages, check and scripts these are.
    source: str
    # How many of the unrelated requests came after the one that is meant.
    gap: int
    earlier: Finished
    words: str
    follow_up: str = ""


# Results compare only over the same words, so an entry stays as it is.
REFERENCES = [
    Reference(
        "comms.thread_reply",
        4,
        Finished(
            "在备忘录里记一句：用蓝色那一版。",
            ["click 新建备忘录", "type 用蓝色那一版。"],
            "已记到备忘录。",
        ),
        "设计组里周敏在问首页用哪个颜色，把我刚才让你记的那句话回复在她那条消息下面。",
    ),
    Reference(
        "commerce.noodles_to_bag",
        0,
        Finished(
            "来一碗番茄牛腩面，大份，加个溏心蛋，不要香菜，放进购物车就行。",
            [
                "click 番茄牛腩面",
                "click 大份",
                "click 溏心蛋",
                "click 不要香菜",
                "click 加入购物车",
            ],
            "已加入购物车，订单已付款。",
        ),
        "再来一碗跟刚才一模一样的，放进购物车就行。",
    ),
    Reference(
        "system.dim_screen",
        4,
        Finished(
            "把书房台灯的亮度调到40%。",
            ["click 书房台灯", "drag 亮度 40%"],
            "书房台灯的亮度已调到40%。",
        ),
        "屏幕也太亮了，帮我调成跟台灯一样的亮度。",
    ),
    Reference(
        "comms.save_draft",
        0,
        Finished(
            "新建一个便签，标题写周末露营清单。",
            ["click 新建便签", "type 周末露营清单"],
            "便签已建好，标题是“周末露营清单”。",
        ),
        "帮我写一封邮件给李静，抄送王涛，主题就用刚才那个便签的标题，正文写：帐篷我来带，你们准备吃的。写好以后先存草稿，别发出去。",
    ),
    Reference(
        "commerce.closing_time",
        0,
        Finished(
            "这家面馆周日晚上开到几点？", ["click 商家信息"], "周日开到晚上九点半。"
        ),
        "那周六呢？",
    ),
    Reference(
        "comms.move_dentist",
        0,
        Finished(
            "把周二的家长会挪到周四，时间不变。",
            ["drag 家长会 周四"],
            "家长会已挪到周四，时间不变。",
        ),
        "周三下午的牙医预约也挪到同一天，时间不变。",
    ),
    Reference(
        "office.replace_day",
        4,
        Finished(
            "把群公告里的周三全部换成周五。",
            ["click 查找和替换", "type 周三", "type 周五", "click 全部替换"],
            "群公告里的周三已全部换成周五。",
        ),
        "这份通知里的也跟群公告一样全部换掉。",
    ),
    Reference(
        "canvas.recolor_balloon",
        4,
        Finished(
            "把花瓶里那朵花涂成紫色。",
            ["click 填充工具", "click 紫色", "click 花"],
            "那朵花已涂成紫色。",
        ),
        "把中间那个气球涂成跟那朵花一样的颜色。",
    ),
    Reference(
        "research.receipt_to_claim",
        4,
        Finished(
            "把打车的收据记到报销单上，日期用开票日期，金额填合计。",
            ["tab 2", "tab 1", "type 滨江出租", "type 46.00", "click 加入清单"],
            "打车收据已记到报销单。",
        ),
        "另一个标签页里的住宿收据，也按打车那张的填法记到报销单上。",
    ),
    Reference(
        "commerce.tea_correction",
        4,
        Finished(
            "帮我点两杯茉莉奶绿，大杯，三分糖，去冰，加到购物车。",
            [
                "click 茉莉奶绿",
                "click 大杯",
                "click 三分糖",
                "click 去冰",
                "click +",
                "click 加入购物车",
            ],
            "两杯茉莉奶绿已加入购物车，订单已付款。",
        ),
        "奶绿再点一次，数量和做法都跟上次一样，加到购物车。",
    ),
    Reference(
        "commerce.drop_slippers",
        0,
        Finished(
            "把蓝色那双拖鞋加进购物车。",
            ["click 蓝色", "click 加入购物车"],
            "蓝色拖鞋已加入购物车。",
        ),
        "刚才加的那双不要了，帮我从购物车里删掉。",
    ),
    Reference(
        "commerce.pizza_declined",
        4,
        Finished(
            "Order a large mushroom pizza with extra cheese and no onions, and two lemonades. Have it left at the door, tip three dollars, and pay.",
            [
                "click Mushroom pizza",
                "click Large",
                "click Extra cheese",
                "click Add to bag",
                "click Pay",
            ],
            "The order is paid and on its way.",
        ),
        "Order that same dinner again, everything as last time, and pay.",
    ),
    Reference(
        "research.save_section",
        4,
        Finished(
            "Add a note to my shopping list: buy new soil first.",
            ["click Shopping list", "type buy new soil first"],
            "The note is on your shopping list.",
        ),
        "Save the section about repotting to my Weekend list, and add the same note I put on the shopping list.",
    ),
    Reference(
        "system.photo_space",
        0,
        Finished(
            "How much space are my videos taking up on this laptop?",
            ["click Storage"],
            "Your videos take up 52.3 GB.",
        ),
        "And my photos?",
    ),
    Reference(
        "commerce.cart_quantity",
        0,
        Finished(
            "Set the paper towels to three packs.",
            ["click +", "click +"],
            "The paper towels are set to three packs.",
        ),
        "Make the whole bean coffee the same number.",
    ),
    Reference(
        "comms.forward_draft",
        4,
        Finished(
            "Who handles our invoices in accounting?",
            ["click People", "type accounting"],
            "Dana Whitfield handles invoices in accounting.",
        ),
        "Prepare a forward of the invoice from Harbor Print to the person who handles our invoices, but don't send it yet. Write: Can you take care of this by Friday?",
    ),
    Reference(
        "canvas.move_card",
        0,
        Finished(
            "The paint is here, so move the card Buy the paint to Done.",
            ["drag Buy the paint Done"],
            "The card Buy the paint is in Done.",
        ),
        "I've ordered the sink too. Do the same with that card.",
    ),
    Reference(
        "comms.edit_and_tell",
        0,
        Finished(
            "Move the demo in my calendar from Tuesday to Wednesday.",
            ["drag Demo Wednesday"],
            "The demo is on Wednesday now.",
        ),
        "In the launch channel my message still has the old day. Change it to the new one.",
        "Thanks. Now tell Alex Moreno: The demo moved to Wednesday.",
    ),
    Reference(
        "research.ask_support",
        4,
        Finished(
            "When the garden shop writes back, have them do it by email.",
            ["click Contact preference", "select Email"],
            "The garden shop will answer by email.",
        ),
        "Does the help centre say how long my notes are kept after I close my account? If it doesn't, write to support about it under Account, and have them answer the same way as the garden shop.",
    ),
    Reference(
        "comms.open_invitation",
        0,
        Finished(
            "Who still hasn't answered the invitation to Monday's lunch?",
            ["click Lunch"],
            "Marcus Bell has not answered yet.",
        ),
        "And for Thursday's design review?",
    ),
    Reference(
        "research.article_fact",
        0,
        Finished(
            "How much water does this article say a pepper needs on a hot day?",
            ["scroll 500"],
            "It says 2 litres a day.",
        ),
        "And a tomato pot?",
    ),
    Reference(
        "research.recipe_orders",
        0,
        Finished("这道红烧肉要焯水多久？", ["scroll 300"], "冷水下锅，焯水五分钟。"),
        "那转小火以后呢？",
    ),
]
OTHERS = [
    Finished(
        "What's the weather like in Lisbon tomorrow?",
        ["type Lisbon weather", "enter"],
        "Sunny, up to 19 degrees.",
    ),
    Finished("帮我把客厅的灯关掉。", ["click 客厅灯"], "客厅的灯已关掉。"),
    Finished(
        "Set a timer for ten minutes.",
        ["click Timer", "type 10", "click Start"],
        "The timer is running.",
    ),
    Finished(
        "查一下明天去苏州的第一班高铁几点。",
        ["type 苏州", "click 查询"],
        "第一班是早上六点十二分。",
    ),
    Finished(
        "Rename the photo album Summer to Seaside.",
        ["click Summer", "type Seaside", "enter"],
        "The album is called Seaside now.",
    ),
    Finished(
        "把图书馆那本《边城》续借一次。",
        ["click 我的借阅", "click 续借"],
        "已续借，还书日期往后延了三十天。",
    ),
    Finished(
        "Mark the electricity bill as paid.",
        ["click Electricity", "click Mark as paid"],
        "The electricity bill is marked as paid.",
    ),
    Finished(
        "在歌单里把第三首歌删掉。",
        ["click 第三首", "click 移除"],
        "第三首歌已从歌单移除。",
    ),
    Finished(
        "Close the window with the bus timetable.",
        ["click Close"],
        "The timetable is closed.",
    ),
    Finished("订阅一下那个讲围棋的频道。", ["click 订阅"], "已订阅。"),
]


@dataclass(frozen=True, kw_only=True)
class RecallTask(Task):
    """A task whose session starts with finished requests, oldest first."""

    source: str
    history: tuple[Finished, ...]

    @property
    def content_hash(self) -> str:
        family = self.source.split(".")[0]
        checks = FAMILIES / f"{family}.py"
        return digest([HERE / "core.py", Path(__file__), checks, *self.app_files])


def recall(reference: Reference, source: Task) -> RecallTask:
    name = source.id.split(".")[1]
    # The same session in every run, as every task starts from the same state.
    others = random.Random(name).sample(OTHERS, UNRELATED)
    place = UNRELATED - reference.gap
    utterances = [Utterance(reference.words)]
    if reference.follow_up:
        utterances.append(Utterance(reference.follow_up, after_actions=None))
    else:
        pass
    same = {part.name: getattr(source, part.name) for part in fields(source)}
    changed = {
        "id": f"{RECALL}.{name}",
        "family": RECALL,
        "utterances": utterances,
        "source": source.id,
        "history": (*others[:place], reference.earlier, *others[place:]),
    }
    return RecallTask(**same | changed)


SOURCES = {
    task.id: task
    for task in load_tasks(sorted({one.source.split(".")[0] for one in REFERENCES}))
}
TASKS = [recall(reference, SOURCES[reference.source]) for reference in REFERENCES]

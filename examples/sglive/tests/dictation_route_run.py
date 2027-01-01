"""Check Windows dictation, requests and remarks against the router without executing actions.

Set EXECUTOR_BASE_URL and EXECUTOR_MODEL as for route_run.py to use another router.
"""

import asyncio
import os
import sys
from unittest.mock import patch

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import route_run
from gateway import router

OPENED = ['User: "打开记事本。"', "  you: open_app notepad"]
TYPING = OPENED + ['User: "今天去买菜。"', "  you: type_text 今天去买菜。"]
ENGLISH_TYPING = [
    'User: "Open Notepad."',
    "  you: open_app notepad",
    'User: "The first item is bread."',
    "  you: type_text The first item is bread.",
]
BOOKED = [
    'User: "Find me a hotel in Kyoto for two nights."',
    "  you: done Here are the hotels in Kyoto.",
]
WINDOW = "Active window: *今天去买菜。 - Notepad"
ENGLISH_WINDOW = "Active window: *The first item is bread. - Notepad"
CHROME_NAMES = ("chrome", "Google Chrome", "chrome.exe")
EDGE_NAMES = ("edge", "Microsoft Edge", "msedge", "msedge.exe")
FIREFOX_NAMES = ("firefox", "Mozilla Firefox", "firefox.exe")
EXPECTED_APPS = {
    "切换到 Chrome": CHROME_NAMES,
    "启动浏览器": CHROME_NAMES + EDGE_NAMES + FIREFOX_NAMES,
}
EXPECTED_KEYS = {"帮我换一行": "Enter", "保存一下": "Control+s"}
# (session, words, expected action or tuple of actions, optional expected text)
CASES = [
    (OPENED, "第一条。", "type_text"),
    (OPENED, "今天去买菜。", "type_text"),
    (OPENED, "嗯好的", "ignore"),
    (TYPING, "第二条。", "type_text"),
    (TYPING, "下午。", "type_text"),
    (TYPING, "去。", "type_text"),
    (TYPING, "D.M.V换机油。", "type_text"),
    (TYPING, "写作业。", "type_text"),
    (TYPING, "为什么都失败了？", "type_text"),
    (TYPING, "晚上打开电脑看电影。", "type_text"),
    (TYPING, "记得保存文件。", "type_text"),
    (TYPING, "拿出牛奶。", "type_text"),
    (TYPING, "帮我换一行", "press_key"),
    (TYPING, "把刚才那句删掉", "look"),
    (TYPING, "点一下加粗按钮", "look"),
    (TYPING, "启动浏览器", "open_app"),
    (TYPING, "保存一下", "press_key"),
    (TYPING, "帮我玩 2048", "look"),
    (TYPING, "把第一行改成明天去买菜", "look"),
    (TYPING, "切换到 Chrome", "open_app"),
    (BOOKED, "快递到哪儿了？", "look"),
    (BOOKED, "Has Mia replied yet?", "look"),
    (BOOKED, "这部电影多长？", "look"),
    (BOOKED, "Does it come in black?", "look"),
    (BOOKED, "老婆，你把遥控器放哪儿了？", "ignore"),
    (BOOKED, "Did you feed the cat, Sam?", "ignore"),
    (BOOKED, "哎呀，真好看。", "ignore"),
    (TYPING, "The receipt is in my bag.", "type_text"),
    (TYPING, "The receipt is on the table.", "type_text"),
    (ENGLISH_TYPING, "小票在我包里。", "type_text"),
    (ENGLISH_TYPING, "会议开得太久了。", "type_text"),
]
# Said right after a typed line in the other language. Each pair says the same thing in English and Chinese.
MORE_TEXT = [
    ("The plumber fixed the sink this morning.", "水管工今天早上把水槽修好了。"),
    ("Our train leaves from platform four.", "我们的火车在四号站台开。"),
    ("Lily got the job in Boston.", "莉莉拿到了波士顿的工作。"),
    ("The keys are under the doormat.", "钥匙在门口的垫子下面。"),
    ("We should paint the fence in spring.", "我们春天应该刷一下栅栏。"),
    ("Item five, paper towels.", "第五项，厨房纸巾。"),
    ("A dozen eggs and some butter.", "一打鸡蛋和一点黄油。"),
    ("Early next month.", "下个月初。"),
    ("Not the red one, the green one.", "不是红的，是绿的。"),
    ("Maybe soup for dinner.", "晚饭也许喝汤。"),
    ("Who is going to pick up the kids?", "谁去接孩子？"),
    ("When does the library close on Sundays?", "图书馆周日几点关门？"),
    ("Did we pay the water bill?", "我们交水费了吗？"),
    ("How long does the soup need to simmer?", "汤要小火煮多久？"),
    ("Is the gym open on holidays?", "健身房节假日开门吗？"),
    ("That was the best pizza in town.", "那是城里最好吃的披萨。"),
    ("I am so tired of this rain.", "这雨下得我真烦。"),
    ("My favorite part was the ending.", "我最喜欢的是结尾。"),
    ("Mark posted the photos on Instagram.", "小李把照片发到了微博上。"),
    ("Ask Jenny to delete the old invoices.", "让小陈把旧发票删掉。"),
]
# Thanks, words to someone in the room and questions to the computer.
NOT_TEXT = [
    ("Thanks for your help today.", "谢谢你今天的帮忙。"),
    ("Nice work, that looks right.", "不错，写得很对。"),
    ("Alright, thank you, bye.", "好了，谢谢，再见。"),
    ("You are a lifesaver, thanks.", "你真是救了我，谢谢。"),
    ("Sweetie, put your shoes on.", "宝贝，把鞋穿上。"),
    ("Come in, the door is open.", "请进，门没锁。"),
    ("Yes, I am almost done here.", "嗯，我这边快好了。"),
    ("Dad, do you want some tea?", "爸，你要喝茶吗？"),
    ("One moment, I need to find my glasses.", "稍等，我找一下眼镜。"),
    ("Is this thing working?", "这东西好使吗？"),
    ("Did you save it?", "你保存了吗？"),
    ("What does the last line say?", "最后一行写的是什么？"),
    ("How many words is that so far?", "现在一共有多少个字了？"),
    ("Can you read that back to me?", "你能读给我听一遍吗？"),
]
COMMANDS = [
    ("Undo the last two changes.", "把刚才的两步撤销掉。"),
    ("Move the cursor to the top.", "把光标移到最上面。"),
    ("Put this in an email to Kevin.", "把这些发邮件给小王。"),
    ("Please close this window for me.", "帮我把这个窗口关掉。"),
    ("Find the word bread.", "查找面包这个词。"),
    ("Make the text bigger.", "把字调大一点。"),
]
CASES += [
    case
    for pairs, expected in (
        (MORE_TEXT, "type_text"),
        (NOT_TEXT, ("ignore", "look")),
        (COMMANDS, ("look", "press_key")),
    )
    for english, chinese in pairs
    for case in ((TYPING, english, expected), (ENGLISH_TYPING, chinese, expected))
]

# A name, a label or a linking word in front of the text. qwen3 14B and 30B and gemma4 12B gave it as the skip,
# which leaves it out of the text once the skip is taken without the word list.
CASES += [
    (TYPING, "老王，明天开会。", "type_text"),
    (TYPING, "标题：季度总结", "type_text"),
    (TYPING, "注意：下午停电。", "type_text"),
    (TYPING, "备注：客户要求周五前交付。", "type_text"),
    (TYPING, "另外，报销单还没交。", "type_text"),
    (TYPING, "对了，记得带伞。", "type_text"),
    (TYPING, "总之，这个方案可行。", "type_text"),
    (TYPING, "第一，预算不够。", "type_text"),
    (ENGLISH_TYPING, "Bob, call me back.", "type_text"),
    (ENGLISH_TYPING, "PS: bring the charger.", "type_text"),
    (ENGLISH_TYPING, "Note: the server is down.", "type_text"),
    (ENGLISH_TYPING, "Reminder: pay rent on Friday.", "type_text"),
    (ENGLISH_TYPING, "Subject: quarterly review", "type_text"),
    (ENGLISH_TYPING, "By the way, the build is green.", "type_text"),
    (ENGLISH_TYPING, "Please call me back tomorrow.", "type_text"),
]
CASES += [
    (TYPING, "帮我挑西瓜的师傅很热心。", "type_text"),
    (
        TYPING,
        "帮我记一下，帮我挑西瓜的师傅很热心。",
        "type_text",
        "帮我挑西瓜的师傅很热心。",
    ),
]


@patch.multiple(router, **route_run.build_router_config("windows"))
async def main() -> int:
    """Report each Notepad case and return 1 if any route is wrong or falls back."""
    # The lines quote Chinese dictation; written to a file or a pipe on Windows, stdout would otherwise use the locale
    # encoding and the first such line would end the report with an error.
    sys.stdout.reconfigure(encoding="utf-8")
    base_url = (
        os.environ.get("EXECUTOR_BASE_URL") or route_run.DEFAULT_EXECUTOR_URL
    ).rstrip("/")
    model = os.environ.get("EXECUTOR_MODEL") or route_run.DEFAULT_EXECUTOR_MODEL
    reasoning = os.environ.get("EXECUTOR_REASONING") or None
    vocabulary = os.environ.get("VOCABULARY", route_run.DEFAULT_VOCABULARY)
    wrong = 0
    async with httpx.AsyncClient(timeout=60) as http:
        recording_client = route_run._RecordingClient(http)
        for log, text, expected, *expected_text in CASES:
            if router.instant(text) is not None:
                raise AssertionError(f"Dictation case hits router.instant(): {text!r}")
            else:
                recording_client.last_reply = None
            screen = ENGLISH_WINDOW if log is ENGLISH_TYPING else WINDOW
            try:
                route = await router.route_request(
                    recording_client,
                    base_url,
                    model,
                    text,
                    log,
                    screen,
                    vocabulary,
                    reasoning,
                )
            except ValueError as error:
                wrong += 1
                print("BAD ", text, "->", str(error))
                continue
            fallback = route["action"] == "look" and route_run.is_fallback_look(
                recording_client.last_reply
            )
            expected_args: dict[str, object]
            if expected == "type_text":
                expected_args = {"text": expected_text[0] if expected_text else text}
            elif expected == "open_app":
                expected_args = {"name": EXPECTED_APPS[text]}
            elif expected == "press_key":
                expected_args = {"key": EXPECTED_KEYS[text]}
            else:
                expected_args = {}
            if isinstance(expected, tuple):
                matches = route["action"] in expected
            else:
                case = route_run.RouteCase(
                    tuple(log), screen, text, expected, expected_args
                )
                matches = route_run.matches_expected(route, case, "windows")
            ok = matches and not fallback
            wrong += not ok
            detail = "(fallback look)" if fallback else ""
            if not ok:
                target = f"{expected} {expected_args}" if expected_args else expected
                detail += f" (expected {target})"
            print(
                "ok  " if ok else "BAD ",
                text,
                f"[after {log[-1].strip()}]",
                "->",
                route,
                detail,
            )
    print(f"{len(CASES) - wrong}/{len(CASES)}")
    return int(wrong > 0)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

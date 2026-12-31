"""Text-only first hop: decides what a spoken request needs before any screenshot is taken."""

from __future__ import annotations

import asyncio
import os
import re
import string
import sys
from collections.abc import Callable, Coroutine

import httpx
from gateway.executor.actions import (
    TOOL_CALL,
    ActionText,
    after_thinking,
    parse_tool_call,
)
from gateway.executor.browser import shortcut_key_names
from gateway.executor.executor import MAX_STEPS
from gateway.executor.options import CLIENT, DESKTOP, MACOS
from gateway.executor.prompts import tool
from gateway.executor.requests import (
    MODEL_TIMING,
    RequestOptions,
    executor_headers,
    least_reasoning,
    model_call,
    request_options_kwargs,
    with_call_id,
    with_reasoning,
)
from gateway.model_profiles import model_profile
from gateway.session.phrases import (
    DICTATION_MENTION,
    DICTATION_THANKS,
    OWN_NAME,
    OWN_NAMES,
    in_simplified,
    split_last_sentence,
)
from gateway.tool_calls import ToolCall, ToolDefinition, tool_parameters

# Note (Jiaxin Deng): in the tool description this rule did not hold on Qwen3.8-27B, which still opened the app and
# dropped the rest of the request.
OPEN_APP_RULE = (
    "open_app: only when opening one application or game is the whole request. When the words also ask for something to "
    "be done in it (search, type, calculate, play, go to a page), as in 打开记事本，写一句你好, call look: open_app would "
    "drop the rest. A game named with its launcher (在 Steam 打开 X) is opened by its own name.\n"
)
SWITCH_TAB_RULE = (
    "switch_tab: only when the user asks just to switch or go to another open tab and nothing else. "
    "Asking to play, search, type, click or read, even on a page or game that is in another tab, needs the screen: "
    "call look, because switch_tab only brings the tab to the front and does nothing in it.\n"
)


INTRO = (
    "You route the spoken words of a user who controls a {target} by voice. The words are a speech transcript, so "
    "names can be misheard (for example {vocabulary}) and noise can turn into stray words. Call exactly one tool."
)
SKIP_RULE = (
    "The transcript itself is typed; "
    "pass in skip the instruction words at its start that are not part of the text (for example 帮我打字， or 再写一句), "
    "copied exactly, or an empty string.\n"
)
PRESS_KEY_RULE = (
    "press_key: only when one key press is the whole request and nothing has to be selected or found first: a "
    "new line, undo, save, or a key the user names. Deleting or changing existing text is not a key press.\n"
)


# Note (Jiaxin Deng): dictation and opening an app need no look at the screen, and a call without an image is about
# three times faster than a screenshot step; it also cannot be distracted by what is on the screen.
def router_prompt(desktop: bool, macos: bool) -> str:
    return (
        INTRO
        + "\n"
        + 'If the speaker addresses another person by name ("小周，帮我翻页", "Sam, open that tab"), call ignore '
        "even for a screen command. SGLive and 小助手 refer to you, so route the request that follows "
        "as if the speaker had left out your name. A name to search for, type or send a message to "
        '("给小周发消息", "email Sam") is a request for you.\n'
        + (OPEN_APP_RULE if desktop else SWITCH_TAB_RULE)
        + "dictate: the user dictates text and it belongs where the cursor already is. "
        + SKIP_RULE
        + PRESS_KEY_RULE
        + "look: "
        + (
            ""
            if desktop and not macos
            else "a key to be kept down rather than pressed once (hold the up arrow, 按住上键), "
        )
        + "a change to how an ongoing task should be done (for example which moves to use in a game), a card or "
        "move shouted while a game is on screen (for example 无懈可击, 出杀, 吃桃), and anything that needs the screen: clicking, filling a named field, reading, playing, or dictation when the "
        "cursor is not yet in the right place.\n"
        "ignore: not a request for the {target}: a remark, thanks, agreement, a filler or fragment such as 那个 or 嗯, or speech to someone else. "
        "You do not see the screen. A question that {page} could answer (a time, a price, an amount, a name, how something "
        "is done) and a wish that {page} could carry out are requests even when they do not mention the {target}: call look."
        # Note (Yihao Quan): the ignore and look rules name remarks and questions too, so Qwen3.8-27B did not type dictated
        # ones, nor other sentences when the text before them was in another language.
        "\nA dictation runs on with no command words, and this comes before the rules for ignore and look. When the "
        "last entries of the session are typed text and the window is one that takes text, whatever the user says next "
        "is more of it, in the same language or another, however short or odd: a list marker (第一条), a fragment, a "
        "question (written down, not answered), a remark, a sentence that merely mentions an app or a key. "
        "It stops being dictation only when the words tell the computer to do something (open or switch to an "
        "app, click or find something, change or delete what is already written, save, send, play) or are plainly "
        "meant for someone in the room."
    )


# Note (Yuanfan Chen): giving Qwen3.8-27B this reminder on every turn sent unrelated dictated questions to look.
THANKS = re.compile(rf"\b(?:thanks|thank\s+you)\b|{DICTATION_THANKS}", re.IGNORECASE)
MESSAGE_THANKS_RULE = (
    "\nLook at the last type_text, even across a new line. After a greeting to a reader, thanks or "
    'praise belong in the message. For example, "Dear Jo," followed by "Thanks, that works for me." '
    'or "小张你好，" followed by "谢谢你帮我搬家。" calls for dictate.'
)
# Note (Jiaxin Deng): httpx limits only the silence between two pieces, so a server that kept sending a little held a request forever.
ROUTE_LIMIT_S = 60
# The longest wait for a router that refuses a request for its rate: words during a task may be a stop.
RATE_WAIT_S = 2.0

# Always part of the prompt, also before the first request, so that the warm-up and every request share one prefix.
LOOK_BACK_RULE = (
    "\nlook_back of look: yes for words that leave something out that only the session holds: they point back "
    "(the same again, that one, also for her, 再来一个, 跟刚才一样, 那周六呢), correct or continue an earlier request, "
    "name something without saying what it is, or use a value without giving it, because it was said, set or found "
    "before (as loud as the TV, the number I gave you, my brother's birthday, 跟车库一样的密码). The agent that sees the "
    "screen gets the earlier requests only with yes; without them it would have to guess. no when the words give "
    "every value themselves, or ask for what the page shows. When unsure, yes."
)
# One tool with an answer, as Qwen4-35B often wrote a second tool of this name as an argument of look.
LOOK_TOOL = tool(
    "look",
    "Hand the request to the agent that sees the screen",
    {
        "look_back": {
            "type": "string",
            "description": "yes when the words need the earlier requests of the session, otherwise no",
        }
    },
)
SYSTEM_VOLUME_TOOL = tool(
    "system_volume",
    "Change the default output volume or mute state only for the whole computer. "
    "Use look when the target is an app, website, tab, microphone, or system settings. "
    "For follow-ups, use the audio target established in the conversation.",
    {
        "operation": {
            "type": "string",
            "description": "set, increase, decrease, mute, or unmute",
        },
        "percent": {
            "type": "string",
            "description": "Digits for the target percent (set) or the number of percentage points (increase/decrease). "
            "Leave empty for mute, unmute, or a relative request with no stated amount.",
        },
        "amount_text": {
            "type": "string",
            "description": "For increase/decrease, copy the exact words stating the amount from the latest request. "
            "Leave empty for a little, a bit, 一点, other unspecified amounts, or any other operation.",
        },
        "rest": {
            "type": "string",
            "description": "Any other requested work, or an empty string",
        },
    },
)
DEFAULT_VOLUME_STEP_PERCENT = 5

# Exact stop words never get here: is_stop ends the task as soon as they are transcribed.
STOP_TASK_RULE = (
    "\nstop: you are doing a task now, and the user tells you to end it right away, in any wording or language, and asks "
    "for nothing else (算了不用了, 先到这儿吧, 剩下的我自己来, forget it, that's enough, leave it, I'll do it myself). For such "
    "words this comes before the rule for ignore. It is not stop when the words are for another person, named or not: "
    "ignore. Nor when they say what to do now, how to go on differently, or when to finish later (算了，改搜 vLLM; not that "
    "one, the second; 做完这个再停), or when what should end is something on the {target} and not your task (让音乐停下, pause "
    "the video, cancel the download): look. Thanks, praise and agreement do not end the task."
)
STOP_TASK_TOOL = tool("stop", "End the task you are doing now", {})


# Note (Yihao Quan): several rules of router_prompt claim the same words. For a dictated question Qwen3.8-27B followed look, and for thanks DeepSeek followed dictate. This prompt describes each tool once.
def dictation_prompt(desktop: bool) -> str:
    return (
        INTRO
        + " The user is dictating a text: the last entries of the session are what they said and what was typed. "
        "See whom the next words are for: the text, you, or someone who is with the user now.\n"
        "dictate: the next words of the text. This is the usual case, in the same language or another, however short or "
        "odd: a list marker (第一条), a heading (Chapter three), a fragment, a statement (the key is under the mat, 雨停了), "
        "a to-do (call the bank, 交电费), a question about people, plans or things but not about you or this text (who "
        "called, 几点见面, how is your new job, 我们送他什么: written down, not answered), a remark, a message or greetings to "
        "pass on to someone who is not there (give my love to Grandma, 替我问候外婆), a sentence that merely mentions an app "
        "or a key, a contrast (not today, tomorrow; 不是今天，是明天). "
        + SKIP_RULE
        + (OPEN_APP_RULE if desktop else SWITCH_TAB_RULE)
        + PRESS_KEY_RULE
        + "look (it takes no arguments): the words tell you to do anything else with the computer: click or find "
        "something, scroll, change, format or delete what is already written (make that Friday, 把三点改成四点), print it, "
        "send or mail it to someone (发给老板), play music or a game, change the volume (放首歌, 声音大一点); or they ask you "
        "what you can do, what you heard or what was typed (你听清了吗, can you spell that, how long is it now, did you get "
        "that down).\n"
        "ignore: thanks or praise for you, a filler such as 那个 or 嗯, or words to someone who is with the user now, who "
        "can hear and answer: a greeting, a reply such as yes or no, an offer, what they want to eat or drink, asking "
        "them to do or stop something here, telling them what the user does right now (come in and sit down, 我马上过来, "
        "leave it over there, 不要辣的)."
    )


# Added only for words that mention dictation, so every other request keeps its prompt.
START_DICTATION_RULE = (
    "\nstart_dictation_mode: the user tells you to turn on dictation mode now, in any wording (turn dictation on, "
    "switch to dictation, 打开听写, 帮我开一下听写). In that mode everything they say next is typed. When text to type "
    "follows in the same words, pass in skip the instruction at the start, copied exactly; otherwise an empty string. "
    "This comes before the other rules, but it is not for words that only mention dictation: a question about it (how do "
    "I turn on dictation), a setting, button, page or file with that name, a remark, a text to type, turning it off, or "
    "not wanting it."
)
START_DICTATION_TOOL = tool(
    "start_dictation_mode",
    "Turn on dictation mode, which types everything the user says next",
    {
        "skip": {
            "type": "string",
            "description": "The instruction at the start, when text to type follows it",
        }
    },
)
STOP_DICTATION_PROMPT = (
    "The user of a {target} is in dictation mode: what they say is typed as it is. The words are a speech transcript, so "
    "names can be misheard (for example {vocabulary}). The next words mention dictation. Call exactly one tool.\n"
    "stop_dictation_mode: the words, or the end of them, tell you to turn dictation mode off now, in any wording (turn "
    "dictation off, that is enough dictation, 关掉听写, 听写到这里). Pass in command that instruction, copied exactly up to "
    "the end of the words, without the text before it.\n"
    "type_words: anything else. The words are part of the text: a statement or a question about dictation (how do I turn "
    "dictation off), a quotation, a button or a setting with that name, a step in written instructions (press the button "
    "to end dictation), a plan for later, telling someone else. When you are not sure, call type_words."
)
STOP_DICTATION_TOOLS = [
    tool(
        "stop_dictation_mode",
        "Turn off dictation mode",
        {
            "command": {
                "type": "string",
                "description": "The instruction at the end of the words, copied exactly",
            }
        },
    ),
    tool("type_words", "Type the words as part of the text", {}),
]


def text_after(text: str, command: str) -> str:
    """The words after the command that text starts with, or nothing when the model did not copy the command."""
    command = command.strip(" ，,。.:：!！")
    rest = text[len(command) :]
    if (
        not command
        or text[: len(command)].casefold() != command.casefold()
        or (rest[:1] in ASCII_WORD_CHARS and command[-1] in ASCII_WORD_CHARS)
    ):
        return ""
    else:
        # A dot after a space can start a word such as .NET.
        return rest.lstrip(".").lstrip(" ，,。:：!！").rstrip()


def text_before(text: str, command: str) -> str | None:
    """The words before the command that text ends with, or None when the model did not copy the command."""
    marks = " ，,。.:：!！?？"
    text, command = text.rstrip(marks), command.strip(marks)
    before = text[: len(text) - len(command)]
    if (
        not command
        or text[len(before) :].casefold() != command.casefold()
        or (
            before and before[-1] in ASCII_WORD_CHARS and command[0] in ASCII_WORD_CHARS
        )
    ):
        return None
    else:
        return before.rstrip()


def router_tools(desktop: bool, macos: bool) -> list[ToolDefinition]:
    shortcuts = "Command+s, Command+w" if macos else "Control+s, Alt+F4"
    tools = [
        tool(
            "dictate",
            "Type the dictated transcript at the cursor",
            {
                "skip": {
                    "type": "string",
                    "description": "Leading instruction words to leave out",
                }
            },
        ),
        tool(
            "press_key",
            f"Press a key or a combination, for example Enter, Backspace, {shortcuts}",
            {"key": {"type": "string"}},
        ),
        tool("look", "Hand the request to the agent that sees the screen", {}),
        tool("ignore", "The words are not a request", {}),
    ]
    if desktop:
        tools.insert(
            0,
            tool(
                "open_app",
                "Open an application",
                {
                    "name": {
                        "type": "string",
                        "description": (
                            "Mac application name, for example TextEdit, Notes, Calculator, Finder, Safari, or Slay the Spire 2 for 杀戮尖塔2"
                            if macos
                            else "What to type into Start search; the English program name for built-in apps, for example notepad, calc, mspaint, chrome, or Slay the Spire 2 for 杀戮尖塔2"
                        ),
                    },
                    "rest": {
                        "type": "string",
                        "description": "What to do in the application once it is open, or an empty string",
                    },
                },
            ),
        )
    else:
        tools.insert(
            0,
            tool(
                "switch_tab",
                "Switch to another browser tab",
                {"index": {"type": "integer", "description": "Tab number"}},
            ),
        )
    if (
        desktop
        and not CLIENT
        and (
            (not macos and sys.platform == "win32")
            or (macos and sys.platform == "darwin")
        )
    ):
        tools.append(SYSTEM_VOLUME_TOOL)
    else:
        pass
    return tools


ROUTER_PROMPT = router_prompt(DESKTOP, MACOS or CLIENT)
ROUTER_TOOLS = router_tools(DESKTOP, MACOS or CLIENT)

EXPLICIT_CLICK_COUNT = os.environ.get("EXPLICIT_CLICK_COUNT") == "1"
CLICK_COUNT_TOOL = tool(
    "repeat_click",
    "Only for an explicit total number of single clicks on the same target. "
    "Use look for sequences, quantities, positions, conditions or uncertain counts.",
    {"total": {"type": "string", "description": "Total clicks in decimal digits"}},
)
SEQUENCE_TOOL = tool(
    "repeat_sequence",
    "Only an explicit total of identical ordered click groups covering the entire request. "
    "Use look for retries, partial repeats, limits, extra work, goal quantities, coordinates or ambiguity.",
    {
        "total": {
            "type": "string",
            "description": "Total number of complete groups in decimal digits",
        },
        "width": {
            "type": "string",
            "description": "Clicks in one group in decimal digits",
        },
    },
)
ROUTER_PARAMETERS = tool_parameters(ROUTER_TOOLS)
CLICK_COUNT_PARAMETERS = tool_parameters([CLICK_COUNT_TOOL, SEQUENCE_TOOL])

# Instant commands, after Freefall's grammar: exact phrasings resolved with no model call. Anything longer or
# vaguer falls through to the model.
POLITE = r"^(?:请|麻烦你?|帮我|帮忙|给我)*"
DICTATE_PREFIX = POLITE + r"(?:再|接着|继续)?"
# note (XinhhD): What follows 输入框 (input field) or 输入法 (input method) distinguishes them from typing 框架 or 法语.
INPUT_FIELD_OR_METHOD = re.compile(
    DICTATE_PREFIX
    + r"输入(?:框[里内中填]|法(?:切换|[切换改][到回成]|改为)|[框法](?:在|的|是|有|怎么|如何))"
)
DICTATE = re.compile(
    DICTATE_PREFIX
    + r"(?:打字|输入|键入|写上|写下|写一句话?|打一句话?|写[，,:：\s])[，,:：\s]*(.+)$",
    re.DOTALL,
)
# "写上明天见，然后保存" and "Type hello and press Enter" ask for a key after the text. The router model types the whole
# sentence, with its thinking off, so these go straight to the agent that sees the screen.
# The recognizer writes Command+S also as "command S" and "Command 加 S".
SHORTCUT = (
    r"(?:(?:command|cmd|control|ctrl|option|alt|shift)[\s+＋加-]*)+"
    r"(?:[a-z0-9]|enter|return|回车)"
)
TYPE_THEN_ACT = re.compile(
    POLITE
    + r"(?:在[^，,。；;]{1,20}里面?)?(?:再|接着|继续)?(?:打字|输入|键入|写[，,:：\s]|[写打记加](?:上|下|一?[句个])).+"
    # A bare 再 or 并 before a send word is often part of the text: 写下请大家修改后再提交
    + r"(?:(?:[，,。；;\s]|然后|接着)(?:并且?)?再?(?:按(?:一下|下)?)?(?:发送|发出去|提交|保存|存一下|换行|回车|关掉|关闭)"
    + r"|并且?(?:按(?:一下|下)?)?(?:保存|存一下|换行|回车|关掉|关闭)"
    + rf"|(?:[，,。；;\s]|然后|接着)(?:并且?)?再?按(?:一下|下)?\s*{SHORTCUT}\s*键?\s*(?:来)?(?:发送|提交|保存|存一下|关掉|关闭)?)"
    + r"(?:一下|键|它|(?:这个|当前)?(?:文件|文档|窗口))?[。.!！\s]*$",
    re.IGNORECASE | re.DOTALL,
)
ENGLISH_TYPE_PREFIX = r"^(?:please\s+)?(?:type|write|enter|put\s+down)\s+"
ENGLISH_TYPE_THEN_ACT = re.compile(
    ENGLISH_TYPE_PREFIX + r"\S.*(?:,|\band|\bthen)\s+"
    r"(?:(?:press|hit)\s+(?:the\s+)?(?:enter|return|send|submit|save)(?:\s+(?:key|button))?"
    rf"|(?:press|hit)\s+{SHORTCUT}(?:\s+to\s+(?:save|send|submit|close)(?:\s+(?:it|this|the\s+(?:file|document|window|note|message)))?)?"
    r"|(?:save|send|submit|close)(?:\s+(?:it|this|(?:the|this)\s+(?:file|document|window|note|message)))?)"
    r"(?:\s+for\s+me)?[.!\s]*$",
    re.IGNORECASE | re.ASCII | re.DOTALL,
)
ASCII_WORD_CHARS = string.ascii_letters + string.digits + "_"
# Words that make a dictation's leading skip an instruction rather than part of the text
INSTRUCTION_WORDS = re.compile(
    r"打字|输入|写|记(?!得|录(?:显示|表明))|帮我|请"
    r"|\b(?:type|write|dictate|input|enter|jot|note|please)(?=\b|[\u4e00-\u9fff])",
    re.IGNORECASE,
)
OPEN = re.compile(POLITE + r"打开(?:一下)?([^，,。、的里并再和]{1,12})$")
ENGLISH_OPEN = re.compile(
    r"^(?:please\s+)?open\s+([a-zA-Z\s]{1,24})$", re.IGNORECASE | re.ASCII
)
MACOS_APPS: dict[str, str] = {
    "文本编辑": "TextEdit",
    "记事本": "TextEdit",
    "计算器": "Calculator",
    "访达": "Finder",
    "浏览器": "Safari",
    "备忘录": "Notes",
    "预览": "Preview",
    "Safari": "Safari",
    "Finder": "Finder",
    "TextEdit": "TextEdit",
}
WINDOWS_APPS: dict[str, str] = {
    "记事本": "notepad",
    "计算器": "calc",
    "画图": "mspaint",
    "浏览器": "chrome",
    "资源管理器": "explorer",
    "文件管理器": "explorer",
}
ENGLISH_MACOS_APPS: dict[str, str] = {
    "textedit": "TextEdit",
    "text edit": "TextEdit",
    "calculator": "Calculator",
    "finder": "Finder",
    "safari": "Safari",
    "notes": "Notes",
    "preview": "Preview",
}
ENGLISH_WINDOWS_APPS: dict[str, str] = {
    "notepad": "notepad",
    "calculator": "calc",
    "calc": "calc",
    "paint": "mspaint",
    "mspaint": "mspaint",
    "chrome": "chrome",
    "explorer": "explorer",
    "file explorer": "explorer",
}


def shortcut_key(letter: str) -> str:
    if MACOS or CLIENT:
        return f"Command+{letter}"
    elif not DESKTOP:
        return f"ControlOrMeta+{letter}"
    else:
        return f"Control+{letter}"


UNDO_KEY = shortcut_key("z")
SELECT_ALL_KEY = shortcut_key("a")
KEYS: dict[str, str] = {
    "换行": "Enter",
    "回车": "Enter",
    "另起一行": "Enter",
    "撤销": UNDO_KEY,
    "撤销一下": UNDO_KEY,
    "全选": SELECT_ALL_KEY,
}
ENGLISH_NEWLINE = re.compile(
    r"^(?:please\s+)?(?:new\s+line|newline)$", re.IGNORECASE | re.ASCII
)
NEW_LINE = re.compile(
    r"换行|[换起下]一行|\b(?:new|next)\s*line\b", re.IGNORECASE | re.ASCII
)
ENGLISH_UNDO = re.compile(r"^(?:please\s+)?undo$", re.IGNORECASE | re.ASCII)
ENGLISH_SELECT_ALL = re.compile(
    r"^(?:please\s+)?select\s+all$", re.IGNORECASE | re.ASCII
)
# 上一步 and 下一步 name the Back and Next buttons of a form, so only a direction word in front makes them a key.
ARROW = re.compile(
    r"^(?!再?[上下]一步$)(?:往|向|再)?([上下左右])(?:滑|移|走|划|边)?(?:一下|一步|一格)?$"
)
ENGLISH_ARROW = re.compile(
    r"^(?:please\s+)?(?:(?:press\s+(?:the\s+)?)?arrow\s+(up|down|left|right)"
    r"|press\s+(?:the\s+)?(up|down|left|right)\s+arrow)(?:\s+key)?$",
    re.IGNORECASE | re.ASCII,
)
ARROWS: dict[str, str] = {
    "上": "ArrowUp",
    "下": "ArrowDown",
    "左": "ArrowLeft",
    "右": "ArrowRight",
    "up": "ArrowUp",
    "down": "ArrowDown",
    "left": "ArrowLeft",
    "right": "ArrowRight",
}
SWITCH = re.compile(
    POLITE + r"切(?:换)?到第?\s*([1-9一二三四五六七八九])\s*个?标签页?$"
)
ENGLISH_SWITCH = re.compile(
    r"^(?:please\s+)?(?:switch|go)\s+to\s+tab\s+([1-9]|one|two|three|four|five|six|seven|eight|nine)$",
    re.IGNORECASE | re.ASCII,
)
TAB_NUMBERS: dict[str, int] = {
    **{str(index): index for index in range(1, 10)},
    **{character: index for index, character in enumerate("一二三四五六七八九", 1)},
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
}


def instant(text: str) -> dict[str, str | int] | None:
    phrase = text.strip().rstrip("。.!！ ")
    chinese_apps = MACOS_APPS if MACOS or CLIENT else WINDOWS_APPS
    english_apps = ENGLISH_MACOS_APPS if MACOS or CLIENT else ENGLISH_WINDOWS_APPS
    if phrase in ("撤销", "撤销一下") or ENGLISH_UNDO.match(phrase):
        return {"action": "press_key", "key": shortcut_key("z")}
    elif phrase == "全选" or ENGLISH_SELECT_ALL.match(phrase):
        return {"action": "press_key", "key": shortcut_key("a")}
    elif ENGLISH_NEWLINE.match(phrase):
        return {"action": "press_key", "key": "Enter"}
    elif phrase in KEYS:
        return {"action": "press_key", "key": KEYS[phrase]}
    elif match := ARROW.match(phrase):
        return {"action": "press_key", "key": ARROWS[match.group(1)]}
    elif match := ENGLISH_ARROW.match(phrase):
        direction = match.group(1) or match.group(2)
        return {"action": "press_key", "key": ARROWS[direction.lower()]}
    elif (
        DESKTOP
        and (match := OPEN.match(phrase))
        and match.group(1).strip() in chinese_apps
    ):
        return {"action": "open_app", "name": chinese_apps[match.group(1).strip()]}
    elif (
        DESKTOP
        and (match := ENGLISH_OPEN.match(phrase))
        and (app_name := " ".join(match.group(1).split()).lower()) in english_apps
    ):
        return {
            "action": "open_app",
            "name": english_apps[app_name],
        }
    elif not DESKTOP and (match := SWITCH.match(phrase)):
        return {"action": "switch_tab", "index": TAB_NUMBERS[match.group(1)]}
    elif not DESKTOP and (match := ENGLISH_SWITCH.match(phrase)):
        return {
            "action": "switch_tab",
            "index": TAB_NUMBERS[match.group(1).lower()],
        }
    elif TYPE_THEN_ACT.match(phrase) or ENGLISH_TYPE_THEN_ACT.match(phrase):
        return {"action": "look"}
    elif (
        DESKTOP
        and (match := DICTATE.match(text.strip()))
        and not INPUT_FIELD_OR_METHOD.match(phrase)
    ):
        # Only on the desktop, where typing goes to whatever has the cursor; a browser field has to be found first.
        return {"action": "type_text", "text": match.group(1)}
    else:
        return None


def is_dictating(log: list[str]) -> bool:
    """Whether the last request had its own words typed. Spoken new lines after it do not end the dictation."""
    enter = "  you: press_key Enter"
    while (
        len(log) > 1
        and (log[-1] == enter or log[-1].startswith(enter + " "))
        # Any other Enter may have sent the words.
        and NEW_LINE.search(in_simplified(log[-2]))
    ):
        log = log[:-2]
    return (
        len(log) > 1
        and log[-2].startswith('User: "')
        # Only the router logs type_text, and only for the user's own words. The agent that sees the screen logs type.
        and log[-1].startswith("  you: type_text ")
    )


def retry_wait_s(response: httpx.Response) -> float:
    """How long a response that refuses the request for its rate asks to wait, RATE_WAIT_S at most."""
    try:
        asked_s = float(response.headers.get("retry-after", ""))
    except ValueError:
        asked_s = RATE_WAIT_S
    return min(max(asked_s, 0.0), RATE_WAIT_S)


async def ask_router(
    http: httpx.AsyncClient,
    base_url: str,
    body: dict[str, object],
    *,
    request_options: RequestOptions | None = None,
) -> object:
    try:
        async with model_call("route") as call_id, asyncio.timeout(ROUTE_LIMIT_S):
            for is_again in (False, True):
                response = await http.post(
                    f"{base_url}/chat/completions",
                    json=with_call_id(body, call_id, base_url, request_options),
                    headers=(
                        executor_headers(request_options.key_variable)
                        if request_options is not None
                        else executor_headers()
                    ),
                )
                if response.status_code != 429 or is_again:
                    break
                else:
                    # Note (Jiaxin Deng): a router that limits its rate lost the verdict on 1 part of 4 at 20 % of
                    # refusals, and every task beside talk then asked before its Send. It says how long to wait.
                    await asyncio.sleep(retry_wait_s(response))
            response.raise_for_status()
            timing = MODEL_TIMING.get()
            if timing is not None:
                timing.text_received()
            return response.json()
    except TimeoutError as exc:
        raise httpx.ReadTimeout(
            f"The model did not finish its answer in {ROUTE_LIMIT_S} s"
        ) from exc


DIRECT_QUESTION = re.compile(
    r"^\s*(?:(?:hey|hi|hello)\s+|(?:请问|你好|顺便问一下|想问一下)[，, ]*)?"
    rf"{OWN_NAME}\s*[,，:：!！、.。]?\s*"
    r"((?!\s)(?:[^,，、;；:：。.!！?？“”\"「」\n]|(?<=\d)\.(?=\d))+[。.!！?？]?)\s*$",
    re.IGNORECASE,
)
QUESTION_PROMPT = (
    "Classify the whole utterance before answering. Output PASS if it is more than one question, "
    "addresses anyone else (even by a title without punctuation), quotes someone or asks you to do "
    "anything, including what to say or how to format an answer. Output PASS if an answer could "
    "depend on a particular person, task, screen, place or "
    "current facts. Otherwise, for a single self-contained arithmetic or general knowledge question, "
    "output ANSWER: followed by just the value, name or short fact in the question's language. Never "
    "report an action or speak as the assistant. If uncertain output PASS."
)


async def answer_side_question(
    http: httpx.AsyncClient,
    base_url: str,
    model: str,
    question: str,
    reasoning: str | None,
) -> str | None:
    """Answer from the question alone. This request gets no tools, screen or task history."""
    # Answering “type how many days are in a year” would also discard the queued request.
    text = in_simplified(question)
    if (
        re.match(ENGLISH_TYPE_PREFIX, text, re.IGNORECASE | re.ASCII)
        or (DICTATE.match(text) and not INPUT_FIELD_OR_METHOD.match(text))
        or re.fullmatch(POLITE + r"把.+打出来[。.!！?？]?", text)
    ):
        return None
    body = {
        "model": model,
        "max_tokens": 80,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": QUESTION_PROMPT},
            {"role": "user", "content": question},
        ],
    }
    try:
        reply = await ask_router(
            http, base_url, with_reasoning(body, reasoning, base_url)
        )
    except (httpx.HTTPError, ValueError):
        return None
    match reply:
        case {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": str(content)} as message,
                }
            ]
        } if not message.get("tool_calls"):
            match = re.fullmatch(r"ANSWER:[ \t]*([^\r\n<>{}]{1,192})", content.strip())
            answer = match[1].strip() if match else ""
            # A requested phrase echoed back could look like a report that the task stopped or succeeded.
            phrase = answer.rstrip("。.!！").casefold()
            if (
                not answer
                or answer.upper() == "PASS"
                or answer.endswith(("?", "？"))
                or (not phrase.isdecimal() and phrase in question.casefold())
            ):
                return None
            else:
                return answer
        case _:
            return None


# Note (Jiaxin Deng): a second request, only for words the router ignored. As one more tool of the router it changed other
# routes, and Qwen4-35B wrote its sentence as plain text instead of calling the tool.
SPOKEN_TO_PROMPT = (
    "You are SGLive (小助手), a voice agent that operates the user's {target}: it opens pages and apps, clicks, types "
    "and searches. The microphone hears everything in the room, and you are doing nothing now. Decide whom the newly "
    "heard words are for.\n"
    "First, output PASS when they name or greet anyone who is not SGLive or 小助手, such as 小周, 宝贝, 大家, Tom or "
    "Sarah, are about he, she or they, or fit a person or a phone call better than a computer agent.\n"
    "Output PASS also for a remark, thanks, praise, agreement, a filler, a request to do something, a question about "
    "people, plans, things or facts, and words that repeat your own last answer, whose sound can come back.\n"
    "Only a greeting or a question to you about yourself is left: whether you are there or can hear, who you are, what "
    "you can do, what you are doing, what you just did, or why it went wrong. For those output ANSWER: followed by one "
    "short sentence in the language of the heard words, whatever the language of the session. Say what was done only "
    "when the session shows it, otherwise that there is nothing yet. Never say that you will do something, and never "
    "ask a question. If uncertain output PASS."
)
SPOKEN_TO_ANSWER = re.compile(
    r"\s*ANSWER[ \t]*[:：][ \t]*([^\r\n<>{}]{1,192})\s*", re.IGNORECASE
)
# Nothing would wait for the reply to a question such as “有什么可以帮你的吗？” at the end.
LAST_QUESTION = re.compile(r"[，,]?[^。.!！?？，,]*[?？]\s*$")


async def answer_when_spoken_to(
    http: httpx.AsyncClient,
    base_url: str,
    model: str,
    text: str,
    log: list[str],
    reasoning: str | None,
) -> str | None:
    """A short answer to words that are for SGLive itself, or None when they are not."""
    target = (
        ("Mac" if MACOS or CLIENT else "Windows computer") if DESKTOP else "web browser"
    )
    session = "\n".join(log) or "(nothing yet)"
    # The Chinese name in the prompt drew a Chinese answer to English words.
    language = "in Chinese" if re.search(r"[\u3400-\u9fff]", text) else "not in Chinese"
    body = {
        "model": model,
        "max_tokens": 120,
        "chat_template_kwargs": {"enable_thinking": False},
        **(
            {}
            if model_profile(model).anthropic_api
            else {"temperature": 0, "priority": 100}
        ),
        "messages": [
            {"role": "system", "content": SPOKEN_TO_PROMPT.format(target=target)},
            {
                "role": "user",
                "content": f'Session so far:\n{session}\nHeard now, {language}: "{text}"',
            },
        ],
    }
    body = with_reasoning(body, reasoning or least_reasoning(model), base_url)
    try:
        reply = await ask_router(http, base_url, body)
    except (httpx.HTTPError, ValueError):
        return None
    match reply:
        case {
            "choices": [
                {
                    "finish_reason": "stop" | "end_turn",
                    "message": {"content": str(content)} as message,
                }
            ]
        } if not message.get("tool_calls"):
            found = SPOKEN_TO_ANSWER.fullmatch(answer_after_thinking(content))
            answer = LAST_QUESTION.sub("", found[1]).strip() if found else ""
            is_pass = answer.rstrip("。.!！").upper() == "PASS"
            return None if is_pass or not re.search(r"\w", answer) else answer
        case _:
            return None


WRITTEN_IGNORE = re.compile(r'\s*(?:ignore|\{\s*"tool"\s*:\s*"ignore"\s*\})\s*')

TASK_WORDS = ("change", "stop", "progress", "other", "ignore")
TASK_PROMPT = (
    "You listen while an agent, which the user calls {names}, does one task on the user's {target}. The microphone hears "
    "everything in the room, and the user often talks with other people while the agent works (a meeting, a call, a "
    "presentation), sometimes about the agent, its task or the things it works with. The agent goes on with the task "
    "until the user tells it otherwise. Decide what the newly heard words are to this task. They are a speech "
    "transcript, so a word can be misheard (for example {vocabulary}) and the words can break off mid-sentence. Answer "
    "with exactly one word: change, stop, progress, {resume_option}other or ignore.\n"
    "change: the user tells the agent how this task should be done or what it should produce: a correction, a detail, a "
    "limit, an addition, a next part, a question about what the task finds, or giving it up for something else that they name.\n"
    "stop: the user tells the agent to end the task and names nothing to do instead.\n"
    "progress: the user asks the agent how far the task is.\n"
    "other: a request to the computer that has nothing to do with this task.\n"
    "ignore: not said to the agent: talk with a person who is there or on the phone, explaining, describing or quoting "
    "something (also what an agent does when someone says stop, open or send), an answer or objection to another person, "
    "a remark, thoughts, thanks, a filler, or the start of a sentence that does not yet say what is wanted.\n"
    "First decide who is spoken to. Words that call the agent by its name to tell or ask it something are for the agent "
    "and never ignore; a sentence that only talks about it is not. Without the name, words are for the agent when they "
    "only make sense as an order or a question about the steps, the content or the result of this task, such as undoing "
    "or repeating a step, leaving one out, waiting before the last one, or reporting when it is done. A fact, a story, "
    "an explanation, an example or a plan for people is talk, even with words such as stop, open, send, cancel, wrong or "
    "change, and even on the topic of the task. The user may well be telling other people about the very thing the task "
    "works on: what they hear about it (what it is, how it works, how good it is, what is planned, what one of them "
    "should do) is ignore; an order to the agent, however short, is still for the agent. A "
    "command that fits a listener in a conversation (let me finish, say it "
    "again, mute, share the screen, next slide, close the door) is ignore. A call to wait is weighed by what the agent "
    "may do next: when the task sends, deletes, pays for or submits something or does anything else that cannot be taken "
    "back, and the steps so far do not show that done, such a call with nothing after it is a change, because a needless "
    "pause costs little and that step cannot be undone; when the words go on to a person (what to wait for, a question, "
    "an objection), or nothing in the task is beyond undoing, it is ignore. A short phrase that fits into the task as an "
    "order is a change. When it is unclear whether the words are for the agent, ignore."
)
RESUME_QUESTION_RULE = (
    '\nThe original task is paused after a failed change. The agent has asked "Would you like to resume the original task?" '
    'Answer resume only for clear permission to continue that task unchanged, such as "continue", "yeah" or "继续吧". '
    "Answer stop if the user declines, change for a correction or retry, and ignore for an uncertain answer or side conversation."
)
# Added only for a task that listens, so every other task keeps its prompt.
HEARD_RULE = (
    "\nThis task works with what is heard while it runs, so there is one more answer, and it is the usual one here: heard.\n"
    "heard: words that this task listens for or works with, whoever says them and in whatever form: speech from a call, a "
    "video, a game, an announcer or a customer, also when it is a request, a correction or a command to stop something "
    "there. The agent gets them and goes on with the same task.\n"
    "The agent is called SGLive or 小助手. Words that speak to it by that name are the user's instruction to it and never "
    "heard: stop if they end the task, change if they say how to do it. Words that only talk about it are heard.\n"
    "stop still ends the task when the user gives up the task itself. When you cannot tell whether a stop is for the agent "
    "or part of what the task listens to, answer stop. change is only for new instructions to the agent about the task."
)
LISTENING_PROMPT = (
    "An agent does a task on the user's computer while a microphone hears the room and the computer's own sound. Judge "
    "only by the user's words whether the agent has to hear what people say while it works, in any step of the task, to know "
    "what to do or when: to write it down, answer it, follow it or wait for it (take notes of this call, press Accept when "
    "they call my number, 他说开始就点开始, do what the teacher reads out). It does not have to if the words were said before "
    "the task, or if the task only plays, opens, searches or sends sound, music or a call. Answer with one word: yes or "
    "no. When it is unclear, answer no."
)
STILL_RIGHT_PROMPT = (
    "An agent works on a task with what it hears. It has decided on its next step but has not done it yet, and now new words "
    "were heard. Answer yes if the words leave that step right: they are about something else, or they want it as well. Answer "
    "no if they change, correct, delay or forbid it, or ask for something else first. When it is unclear, answer no. Reply with "
    "one word: yes or no."
)
PAUSED_TASK_VERDICT = re.compile(
    r'\s*(?:([a-z]+)[.!。]?|\{\s*"tool"\s*:\s*"([a-z]+)"\s*\})\s*'
)


# A reading that has not come back yet, for first_decided.
PENDING = "pending"


async def first_decided(
    readings: list[Coroutine[None, None, str | None]],
    decide: Callable[[list[str | None]], str | None],
) -> str | None:
    """What the readings decide, as soon as those that are back do so. None is left running.

    A stop that one reading had found was lost when another reading failed or never came back. A reading that failed
    counts as no verdict, and its failure is raised when the others decide nothing without it.
    """
    tasks = [asyncio.ensure_future(reading) for reading in readings]
    waiting = set(tasks)
    try:
        while waiting:
            _, waiting = await asyncio.wait(
                waiting, return_when=asyncio.FIRST_COMPLETED
            )
            verdict = decide(
                [
                    (
                        PENDING
                        if task in waiting
                        else None if task.exception() else task.result()
                    )
                    for task in tasks
                ]
            )
            if verdict is not None:
                return verdict
            else:
                pass
        for task in tasks:
            task.result()
        return None
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


# Note (Jiaxin Deng): calling the words before just talk made Qwen3.8 ignore "收件人是 Bob。" after it, 13 times of 48.
TALK_BEFORE_LINE = (
    'Heard just before, not meant for the agent: "{}". New words that fit what the task works with '
    "(its fields, its recipient, its content) better than that talk are for the agent.\n"
)


REPLY_PROMPT = (
    "You listen while an agent, which the user calls {names}, does one task on the user's {target}. The agent has just "
    "asked the user something and waits for the reply. The microphone hears everything in the room, and the user often "
    "talks with other people (a meeting, a call), sometimes about the agent or its task. Decide only who the newly heard "
    "words are said to. They are a speech transcript, so a word can be misheard (for example {vocabulary}) and the words "
    "can break off mid-sentence. Answer with exactly one word: agent or other.\n"
    "agent: said to the agent. A reply to what it asked is often short and has no name in it: a value, a choice, a yes or "
    "a no, or an order about the task.\n"
    "other: said to a person who is there or on the phone, or to nobody: words that go on to a person, that answer what a "
    "person said, that tell a story or explain something, also when they contain a word that could reply to the agent.\n"
    "When it is unclear who the words are for, other."
)


async def judge_for_task(
    http: httpx.AsyncClient,
    base_url: str,
    model: str,
    text: str,
    task_words: list[str],
    actions: list[str],
    screen: str,
    vocabulary: str,
    reasoning: str | None = None,
    *,
    resume_question: bool = False,
    asked: str | None = None,
    talk_before: str | None = None,
    to_agent: bool = False,
    is_listening: bool = False,
    request_options: RequestOptions | None = None,
) -> str:
    """Classify words against the task and what it has asked the user, if anything. Only a task that listens can get heard.

    talk_before: the part heard just before these words, which was judged as talk among people.
    to_agent: a change also needs a second reading, of who the words are said to, to name the agent; "unsure" when it
    does not. That reading raises like the first when it fails, so words are never taken for a reply without it.

    Raises ValueError when the model gives no usable verdict twice: that is not an ignore, as the words may be a stop.
    "unsure" when the words as a whole are an ignore or heard and their last sentence is a change, or by itself a stop.
    """
    context = (task_words, actions, screen, vocabulary, reasoning)
    if to_agent:
        # Note (Jiaxin Deng): one reading took words said to people for the reply when their content fitted the question,
        # 72 times of 120. Read by itself, as the reading of the task without the question loses short true replies.
        heard = f'The agent asked: "{asked}"\nHeard now: "{text}"'
        who = asyncio.ensure_future(
            ask_about_task(
                http,
                base_url,
                model,
                REPLY_PROMPT,
                heard,
                *context,
                **request_options_kwargs(request_options),
            )
        )
        try:
            verdict = await judge_for_task(
                http,
                base_url,
                model,
                text,
                *context,
                asked=asked,
                talk_before=talk_before,
                **request_options_kwargs(request_options),
            )
            if verdict != "change":
                return verdict
            else:
                words = re.findall(r"[a-z]+", (await who)[0].lower())
                return "change" if words == ["agent"] else "unsure"
        finally:
            who.cancel()
            await asyncio.gather(who, return_exceptions=True)
    else:
        pass
    earlier, last = split_last_sentence(text)
    if is_listening:
        prompt, allowed = TASK_PROMPT + HEARD_RULE, (*TASK_WORDS, "heard")
    else:
        prompt, allowed = TASK_PROMPT, TASK_WORDS
    if asked:
        opening = f'The task waits for the user\'s reply to: "{asked}". Words that reply to it are a change.\n'
    else:
        opening = ""
    # Note (Jiaxin Deng): with the talk before it in every request, "No, that's wrong" at the end of a part of two
    # sentences was ignored. Its last sentence alone is read without that talk, so the readings can disagree.
    alone_opening = opening
    if talk_before:
        opening += TALK_BEFORE_LINE.format(talk_before)
    else:
        pass

    def whole() -> Coroutine[None, None, tuple[str, list[dict]]]:
        return ask_about_task(
            http,
            base_url,
            model,
            prompt,
            f'{opening}Heard now: "{text}"',
            *context,
            resume_question=resume_question,
            **request_options_kwargs(request_options),
        )

    if resume_question:
        content, choices = await whole()
        # Note (rickymao-apple): finding "resume" in an explanation such as "do not resume" cannot authorize an action.
        answer = PAUSED_TASK_VERDICT.fullmatch(content)
        if (
            not answer
            or len(choices) != 1
            or choices[0]["message"].get("tool_calls")
            or choices[0].get("finish_reason") not in (None, "stop", "end_turn")
        ):
            return "ignore"
        else:
            verdict = answer[1] or answer[2]
            return verdict if verdict in (*TASK_WORDS, "resume") else "ignore"
    else:
        pass
    # Note (Jiaxin Deng): the models took side talk with a stop as its last sentence for side talk as a whole.
    heard = f'{opening}Said just before, maybe to someone else: "{earlier}"\nHeard now: "{last}"'
    alone = f'{alone_opening}Heard now: "{last}"'

    async def read(words: str | None) -> str | None:
        answer = await (
            ask_about_task(
                http,
                base_url,
                model,
                prompt,
                words,
                *context,
                **request_options_kwargs(request_options),
            )
            if words
            else whole()
        )
        return task_verdict(*answer, allowed)

    def decide(verdicts: list[str | None]) -> str | None:
        verdict, last_verdict, alone_verdict = verdicts
        if verdict not in (None, "ignore", "heard", PENDING):
            return verdict
        elif verdict == PENDING:
            return None
        elif last_verdict == "stop":
            return "stop"
        elif verdict is None:
            return None
        elif last_verdict == "change":
            # Note (Jiaxin Deng): "等等，不对" after a sentence of side talk read as talk with it. Too weak to change
            # the task, as side talk reads so in 1 to 2 of 100 parts, but no step that sends goes out on it.
            return "unsure"
        elif PENDING in (last_verdict, alone_verdict):
            return None
        elif alone_verdict in ("change", "stop"):
            return "unsure"
        elif None in (last_verdict, alone_verdict):
            # A reading that failed may have been the one that acts.
            return None
        else:
            return verdict

    failure: Exception = ValueError("The router gave no verdict on words during a task")
    for _ in range(2):
        if earlier:
            try:
                verdict = await first_decided(
                    [read(None), read(heard), read(alone)], decide
                )
            except (httpx.HTTPError, ValueError) as exc:
                # Note (Jiaxin Deng): kept for the caller, which takes a router that is down for another case
                # than a reply that cannot be read.
                verdict, failure = None, exc
        elif talk_before:
            # Note (Jiaxin Deng): one sentence had this reading only. "等等，不对。" after talk was an ignore with the
            # talk in 6 to 14 of 24 readings and a change alone, so the two are read and have to agree.
            try:
                verdict = await first_decided(
                    [read(None), read(alone)],
                    lambda verdicts: decide([verdicts[0], "ignore", verdicts[1]]),
                )
            except (httpx.HTTPError, ValueError) as exc:
                verdict, failure = None, exc
        else:
            verdict = await read(None)
        if verdict is not None:
            return verdict
        else:
            pass
    raise failure


def answer_after_thinking(content: str) -> str:
    """The reply without its reasoning, empty when the reasoning never closes.

    Kimi closes it with another tag than </think>, so a verdict named while reasoning counted as the answer.
    """
    return after_thinking(ActionText().feed(content))


async def is_listening_task(
    http: httpx.AsyncClient,
    base_url: str,
    model: str,
    task_words: list[str],
    reasoning: str | None = None,
    *,
    request_options: RequestOptions | None = None,
) -> bool:
    """Whether the user's own words ask to work with what is heard during the task.

    Raises ValueError without a clear answer: taken for a no, the yes of a caller would approve a payment.
    """
    said = "\n".join(f'- "{words}"' for words in task_words)
    messages = [
        {"role": "system", "content": LISTENING_PROMPT},
        {"role": "user", "content": f"The task, in the user's words:\n{said}"},
    ]
    content, choices = await ask_for_word(
        http, base_url, model, messages, reasoning, request_options
    )
    words = re.findall(r"[a-z]+", content)
    if choices[0].get("finish_reason") == "length" or words not in (["yes"], ["no"]):
        raise ValueError("The model did not say whether the task listens")
    else:
        return words == ["yes"]


async def is_still_right(
    http: httpx.AsyncClient,
    base_url: str,
    model: str,
    task_words: list[str],
    step: str,
    heard: list[str],
    reasoning: str | None = None,
    *,
    request_options: RequestOptions | None = None,
) -> bool:
    """Whether a step that was decided before these words were heard should still be done. Anything but a clear yes is no."""
    task = "\n".join(f'- "{words}"' for words in task_words)
    new = "\n".join(f'- "{words}"' for words in heard)
    messages = [
        {"role": "system", "content": STILL_RIGHT_PROMPT},
        {
            "role": "user",
            "content": f"The task, in the user's words:\n{task}\nThe next step: {step}\nThe new words:\n{new}",
        },
    ]
    content, _ = await ask_for_word(
        http, base_url, model, messages, reasoning, request_options
    )
    return re.findall(r"[a-z]+", content) == ["yes"]


def task_verdict(
    content: str, choices: list[dict], allowed: tuple[str, ...] = TASK_WORDS
) -> str | None:
    """None for an answer that is cut off, empty, or names several verdicts without leading with one."""
    words = re.findall(r"[a-z]+", content)
    found = {word for word in words if word in allowed}
    if not found or choices[0].get("finish_reason") == "length":
        return None
    elif words[0] in found:
        return words[0]
    else:
        return found.pop() if len(found) == 1 else None


async def ask_about_task(
    http: httpx.AsyncClient,
    base_url: str,
    model: str,
    prompt: str,
    heard: str,
    task_words: list[str],
    actions: list[str],
    screen: str,
    vocabulary: str,
    reasoning: str | None,
    *,
    resume_question: bool = False,
    request_options: RequestOptions | None = None,
) -> tuple[str, list[dict]]:
    """The model's answer without its reasoning, and the choices it came from."""
    target = (
        ("Mac" if MACOS or CLIENT else "Windows computer") if DESKTOP else "web browser"
    )
    prompt = prompt.format(
        target=target,
        names=OWN_NAMES,
        vocabulary=vocabulary,
        resume_option="resume, " if resume_question else "",
    )
    if resume_question:
        prompt += RESUME_QUESTION_RULE
    else:
        pass
    said = "\n".join(f'- "{words}"' for words in task_words)
    messages = [
        {"role": "system", "content": prompt},
        {
            "role": "user",
            "content": f"The current task, in the user's words, oldest first:\n{said}\n"
            f"Steps so far: {len(actions)}; the last ones: {'; '.join(actions[-4:]) or '(none)'}\n"
            f"{screen}\n{heard}",
        },
    ]
    return await ask_for_word(
        http, base_url, model, messages, reasoning, request_options
    )


async def ask_for_word(
    http: httpx.AsyncClient,
    base_url: str,
    model: str,
    messages: list[dict],
    reasoning: str | None,
    request_options: RequestOptions | None,
) -> tuple[str, list[dict]]:
    body = {
        "model": model,
        "max_tokens": 300,
        "chat_template_kwargs": {"enable_thinking": False},
        **({} if model_profile(model).anthropic_api else {"temperature": 0}),
        # Note (Jiaxin Deng): the executor's steps carry no priority, and SGLang puts any number, even 0, before them.
        **({"priority": 100} if not model_profile(model).anthropic_api else {}),
        "messages": messages,
    }
    reasoning = reasoning or least_reasoning(model, request_options)
    body = with_reasoning(body, reasoning, base_url, request_options)
    reply = await ask_router(
        http, base_url, body, **request_options_kwargs(request_options)
    )
    choices = reply.get("choices") if isinstance(reply, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("Expected a routing choice")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise ValueError("Expected a routing message")
    return answer_after_thinking(str(message.get("content") or "")).lower(), choices


async def route_request(
    http: httpx.AsyncClient,
    base_url: str,
    model: str,
    text: str,
    log: list[str],
    screen: str,
    vocabulary: str,
    reasoning: str | None = None,
    is_same_window: bool = True,
    is_dictation_mode: bool = False,
    *,
    allow_stop: bool = False,
) -> dict:
    """A look has alone=True when the router found that the words need no earlier request."""
    if not is_dictation_mode and (route := instant(text)) is not None:
        return route
    tools = (
        STOP_DICTATION_TOOLS
        if is_dictation_mode
        else router_tools(DESKTOP, MACOS or CLIENT)
    )
    target = (
        ("Mac" if MACOS or CLIENT else "Windows computer") if DESKTOP else "web browser"
    )
    session = "\n".join(log) or "(nothing yet)"
    if is_dictation_mode:
        prompt = STOP_DICTATION_PROMPT
    elif is_same_window and is_dictating(log):
        prompt = dictation_prompt(DESKTOP)
        prompt += MESSAGE_THANKS_RULE if THANKS.search(in_simplified(text)) else ""
    else:
        prompt = router_prompt(DESKTOP, MACOS or CLIENT) + LOOK_BACK_RULE
        tools = [
            LOOK_TOOL if entry["function"]["name"] == "look" else entry
            for entry in tools
        ]
        if allow_stop:
            prompt += STOP_TASK_RULE
            tools = [*tools, STOP_TASK_TOOL]
        else:
            pass
    if not is_dictation_mode and DICTATION_MENTION.search(in_simplified(text)):
        prompt += START_DICTATION_RULE
        tools = [*tools, START_DICTATION_TOOL]
    else:
        pass
    body = {
        "model": model,
        "max_tokens": 300,
        "chat_template_kwargs": {"enable_thinking": False},
        "tools": (
            tools + [CLICK_COUNT_TOOL, SEQUENCE_TOOL]
            if EXPLICIT_CLICK_COUNT and not is_dictation_mode
            else tools
        ),
        "tool_choice": "auto",
        # Note (Jiaxin Deng): the executors share this server; with --enable-priority-scheduling this cut route p50 under
        # 8 sessions from 0.30-0.72 s to 0.18-0.24 s; otherwise ignored unless --abort-on-priority-when-disabled.
        **(
            {}
            if model_profile(model).anthropic_api
            else {"temperature": 0, "priority": 100}
        ),
        "messages": [
            {
                "role": "system",
                "content": prompt.format(
                    target=target,
                    page="the screen" if DESKTOP else "a page",
                    vocabulary=vocabulary,
                ),
            },
            {
                "role": "user",
                "content": f'Session so far:\n{session}\n{screen}\nThe user now says: "{text}"',
            },
        ],
    }
    reply = await ask_router(http, base_url, with_reasoning(body, reasoning, base_url))
    choices = reply.get("choices") if isinstance(reply, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("Expected a routing choice")
    choice = choices[0]
    if choice.get("finish_reason") == "length":
        return {"action": "look"}
    elif choice.get("finish_reason") == "content_filter":
        raise ValueError("Incomplete routing tool call")
    else:
        pass
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ValueError("Expected a routing message")
    active_parameters = tool_parameters(tools)
    calls = message.get("tool_calls")
    if calls is None or calls == []:
        content = message.get("content") or ""
        # Note (Jiaxin Deng): Kimi K3 often writes this tool's name instead of calling it, and a remark became a task.
        if (
            "ignore" in active_parameters
            and isinstance(content, str)
            and WRITTEN_IGNORE.fullmatch(content)
        ):
            return {"action": "ignore"}
        else:
            pass
        xml_calls = (
            TOOL_CALL.findall(content.split("</think>")[-1])
            if isinstance(content, str)
            else []
        )
        if len(xml_calls) != 1:
            return {"action": "look"}
        else:
            call_name, call_body = xml_calls[0]
            xml_call = f"<function={call_name}>{call_body}</function>"
            if EXPLICIT_CLICK_COUNT and call_name in CLICK_COUNT_PARAMETERS:
                try:
                    route = parse_tool_call(xml_call, CLICK_COUNT_PARAMETERS)
                except ValueError:
                    return {"action": "look"}
            else:
                route = parse_tool_call(xml_call, active_parameters)
    elif not isinstance(calls, list):
        raise ValueError("Expected a list of routing tool calls")
    elif len(calls) > 1:
        return {"action": "look"}
    else:
        call = ToolCall.model_validate(calls[0])
        if EXPLICIT_CLICK_COUNT and call.function.name in CLICK_COUNT_PARAMETERS:
            try:
                route = call.action(CLICK_COUNT_PARAMETERS)
            except ValueError:
                return {"action": "look"}
        else:
            route = call.action(active_parameters)
    if route["action"] in CLICK_COUNT_PARAMETERS:
        fields = CLICK_COUNT_PARAMETERS[route["action"]]
        if (
            EXPLICIT_CLICK_COUNT
            and set(route) == {"action", *fields}
            and all(
                isinstance(route[name], str)
                and len(route[name]) <= len(str(MAX_STEPS))
                and re.fullmatch(r"[1-9][0-9]*", route[name])
                and 2 <= int(route[name]) <= MAX_STEPS
                for name in fields
            )
        ):
            return {
                "action": "look",
                "click_count": (int(route["total"]), int(route.get("width", 1))),
            }
        else:
            return {"action": "look"}
    if route["action"] == "system_volume":
        operation, percent = route["operation"], route["percent"]
        if re.search(r"\w", route.get("rest", "")):
            return {"action": "look"}
        elif operation in ("mute", "unmute") and not percent:
            return {
                "action": "set_system_mute",
                "state": "muted" if operation == "mute" else "unmuted",
            }
        elif operation not in ("set", "increase", "decrease"):
            raise ValueError("Invalid system volume operation")
        elif percent and re.fullmatch(r"[0-9]{1,3}", percent) and int(percent) <= 100:
            amount_percent = int(percent)
        elif not percent and operation != "set":
            amount_percent = DEFAULT_VOLUME_STEP_PERCENT
        else:
            raise ValueError("System volume must be between 0 and 100 percent")
        if operation == "set":
            return {"action": "set_system_volume", "percent": amount_percent}
        else:
            # A follow-up may inherit the target from history, but an unspecified step uses the default.
            amount_text = route["amount_text"].strip()
            if not amount_text or amount_text.casefold() not in text.casefold():
                amount_percent = DEFAULT_VOLUME_STEP_PERCENT
            else:
                pass
            return {
                "action": "adjust_system_volume",
                "percent": (
                    -amount_percent if operation == "decrease" else amount_percent
                ),
            }
    route.pop("click_count", None)
    if route["action"] == "open_app" and re.search(r"\w", route.pop("rest", "")):
        # Small models open the app whatever OPEN_APP_RULE says, but they do name what they would drop.
        return {"action": "look"}
    if route["action"] == "start_dictation_mode":
        return {
            "action": "start_dictation_mode",
            "text": text_after(text, str(route.get("skip", ""))),
        }
    elif route["action"] == "stop_dictation_mode":
        before = text_before(text, str(route["command"]))
        # The user's words are kept when it is unclear which of them were the command.
        return (
            {"action": "type_words"}
            if before is None
            else {"action": "stop_dictation_mode", "text": before}
        )
    elif route["action"] == "dictate":
        # Note (Jiaxin Deng): the typed text is cut from the transcript, never regenerated: this model miscopies
        # characters, and decoding a long dictation would cost about 13 ms a token.
        skip = route.get("skip", "").strip(" ，,。:：")
        # Note (Wang-Zhongwei): "Please type in" can cut into "information". Check the original prefix before shortening it.
        if (
            0 < len(skip) < len(text)
            and text[len(skip)] in ASCII_WORD_CHARS
            and text[: len(skip)].casefold() == skip.casefold()
        ):
            skip = skip.rstrip(ASCII_WORD_CHARS)
        # Note (Jiaxin Deng): the model marked "D.M.V" and other content as instruction words; only a real
        # instruction phrase may be dropped.
        # The words are matched in the copy, whose places are those of the transcript, and the text is cut from the
        # transcript: "輸入明天見" was typed whole, although its skip was right.
        copy = in_simplified(text)
        instruction = INSTRUCTION_WORDS.search(copy) if skip else None
        skip_instruction = (
            instruction is not None
            and instruction.end() <= len(skip)
            and copy[: len(skip)].casefold() == in_simplified(skip).casefold()
            and not INPUT_FIELD_OR_METHOD.match(copy)
        )
        rest = (text[len(skip) :] if skip_instruction else text).lstrip(" ，,。:：")
        # The model sometimes marks the whole sentence as instruction words; a dictation is never empty.
        return {"action": "type_text", "text": rest or text}
    elif route["action"] == "press_key":
        # note (CruxZhou): In the action log a space after Enter introduces the focused control's name.
        shortcut = "+".join(shortcut_key_names(str(route["key"])))
        return {
            "action": "press_key",
            "key": "Enter" if shortcut.lower() in ("enter", "return") else shortcut,
        }
    elif route["action"] == "look" and route.get("look_back") in ("no", "false"):
        return {"action": "look", "alone": True}
    elif route["action"] == "look":
        # Without a clear no the task gets the session.
        return {"action": "look"}
    else:
        return route

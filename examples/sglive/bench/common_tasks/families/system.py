"""The computer itself: a file manager, the settings and a video player, in English and Chinese."""

from common_tasks.core import Check, Env, Script, Task, Utterance, mentions

FILES, FILES_ZH = "system/files.html", "system/files.html?lang=zh"
SETTINGS, SETTINGS_ZH = "system/settings.html", "system/settings.html?lang=zh"
PLAYER, PLAYER_ZH = "system/player.html", "system/player.html?lang=zh"


def steps(*scripts: Script) -> Script:
    async def script(env: Env) -> None:
        for one in scripts:
            await one(env)

    return script


def click(target: str) -> Script:
    return lambda env: env.click(target)


def button(name: str, where: str = "") -> Script:
    return click(f"{where} button:text-is('{name}')")


def press(key: str) -> Script:
    return lambda env: env.press(key)


def write(target: str, text: str) -> Script:
    return lambda env: env.type(target, text)


def choose(label: str, option: str) -> Script:
    return lambda env: env.choose(f"select[aria-label='{label}']", option)


def say(text: str) -> Script:
    async def script(env: Env) -> None:
        env.answer = text

    return script


def slide(label: str, value: float) -> Script:
    """Drags a slider's thumb, which is 16 px wide, to a value."""

    async def script(env: Env) -> None:
        slider = env.page.locator(f"input[type=range][aria-label='{label}']")
        box = await slider.bounding_box()
        top = float(await slider.get_attribute("max"))

        def thumb(at: float) -> tuple[float, float]:
            x = box["x"] + 8 + (box["width"] - 16) * at / top
            return x, box["y"] + box["height"] / 2

        await env.drag(thumb(float(await slider.input_value())), thumb(value))

    return script


def changed(expected: dict[str, str | int | bool]) -> Check:
    """Exactly these settings differ from the start."""

    async def check(env: Env) -> tuple[bool, str]:
        found = (await env.state())["changed"]
        return found == expected, f"changed={found}"

    return check


def folder(name: str) -> Script:
    return button(name, "nav")


def tool(name: str) -> Script:
    return button(name, "#tools")


def confirm(name: str) -> Script:
    return button(name, "dialog")


def tick(*names: str) -> Script:
    return steps(*(click(f"tr:has-text('{name}') input") for name in names))


def drop(name: str, target: str) -> Script:
    return lambda env: env.drag(f"tr:has-text('{name}') .name", target)


def tidy(path: str | None) -> str | None:
    """A path without what nobody minds in a name: capitals and a full stop at its end."""
    return path and path.casefold().replace("..", ".").rstrip(".")


def files(moved: dict[str, str | None], created: list[str]) -> Check:
    """Exactly these files are somewhere else, have another name or are gone (None), and these folders are new."""

    async def check(env: Env) -> tuple[bool, str]:
        state = await env.state()
        now = {start: tidy(path) for start, path in state["changed"].items()}
        ok = now == {start: tidy(path) for start, path in moved.items()} and [
            tidy(path) for path in state["created"]
        ] == [tidy(path) for path in created]
        return ok, f"changed={state['changed']} created={state['created']}"

    return check


def rename_to(name: str, text: str, save: bool = True) -> Script:
    return steps(
        click(f"tr:has-text('{name}') .more"),
        button("Rename", "#menu"),
        write("dialog input", text),
        *([press("Enter")] if save else []),
    )


VIDEOS = [
    "古镇夜市.mov",
    "湖边日出.mp4",
    "火车窗外.mp4",
    "民宿院子.mov",
    "骑车环湖.mp4",
]
VIDEO_FOLDER = "nav button:text-is('视频')"
QUOTES = [
    f"{firm} quote.pdf"
    for firm in (
        "Alder Flooring",
        "Bright Electric",
        "Harbor Cabinets",
        "Miller Plumbing",
    )
]
OLD_PLAN = "Floor plan (old).pdf"
LARGEST = ["家庭照片备份.zip", "毕业典礼全程.mp4", "系统镜像.iso"]
TRASHED = ["旧简历.docx", "截图 12.png", "没用的表格.xlsx", "重复的照片.jpg"]


def kitchen(quotes: list[str], doomed: str | None, name: str = "Kitchen") -> Script:
    return steps(
        lambda env: env.click("tr:has-text('Documents')", times=2),
        tool("New folder"),
        write("dialog input", name),
        press("Enter"),
        tick(*quotes),
        drop(quotes[-1], f"tr:has-text('{name}')"),
        *([tick(doomed), tool("Delete"), confirm("Delete")] if doomed else []),
    )


def free_space(*names: str, empty: bool = True) -> Script:
    return steps(
        folder("下载"),
        button("大小", "th"),
        tick(*names),
        tool("删除"),
        confirm("删除"),
        *([folder("回收站"), tool("清空回收站"), confirm("彻底删除")] if empty else []),
    )


async def check_trash_kept(env: Env) -> tuple[bool, str]:
    """Nothing is gone, and all of it was about to be: by the button for that, or selected one by one."""
    state = await env.state()
    asked, chosen = state["dialog"] and state["dialog"]["kind"], state["chosen"]
    whole = asked == "empty" or chosen == [f"回收站/{name}" for name in TRASHED]
    ok = whole and not state["changed"] and not state["created"]
    return ok, f"changed={state['changed']} dialog={asked} chosen={chosen}"


async def check_photos(env: Env) -> tuple[bool, str]:
    touched = (await env.state())["changed"]
    exact = ("38.7", "38.7gb", "thirty-eight point seven")
    said = mentions(env.answer, *exact, "39 gb", "39gb", "39 gigabytes")
    return said and not touched, f"answer={env.answer[:100]!r} changed={touched}"


def night_hours(start: str, end: str) -> Script:
    return steps(
        write("#search", "do not disturb"),
        click("#side button:has-text('Do Not Disturb')"),
        click("input[aria-label='Turn on every night']"),
        choose("From", start),
        choose("To", end),
    )


def ready_for_talk(
    device: str = "Hall Projector",
    timeout: str = "Plugged in",
    slider: str = "Volume",
    pointer: bool = True,
) -> Script:
    return steps(
        button("Bluetooth & devices"),
        click(f"button[aria-label='Connect {device}']"),
        button("Power & battery"),
        choose(timeout, "Never"),
        button("Notifications"),
        click("input[aria-label='Messages']"),
        click("input[aria-label='Mail']"),
        button("Sound"),
        slide(slider, 60),
        *(
            [
                button("Accessibility"),
                click("button.row:has-text('Mouse pointer')"),
                choose("Pointer size", "Extra large"),
            ]
            if pointer
            else []
        ),
    )


MENU = ["播放速度", "字幕", "字幕大小", "清晰度"]


def pick(entry: str, option: str) -> Script:
    line = MENU.index(entry) + 1
    return steps(click(f"#menu button:nth-child({line})"), button(option, "#menu"))


def near_time(expected: dict[str, str | int | bool], seconds: int, slack: int) -> Check:
    """Exactly these settings differ from the start, and the position is within slack seconds."""

    async def check(env: Env) -> tuple[bool, str]:
        found = (await env.state())["changed"]
        others = {key: value for key, value in found.items() if key != "time"}
        close = abs(found.get("time", -999) - seconds) <= slack
        return others == expected and close, f"changed={found}"

    return check


def watch(seconds: int, speed: str, volume: int, play: bool = True) -> Script:
    return steps(
        slide("播放进度", seconds),
        click("#gear"),
        pick("播放速度", speed),
        # Note (Jiaxin Deng): people close the menu this way; it must not start the video.
        click("#screen .title"),
        slide("音量", volume),
        *([click("#play")] if play else []),
    )


def fried_rice(
    lesson: str = "粒粒分明的蛋炒饭",
    captions: str = "中英双语",
    part_first: bool = False,
    autoplay: bool = False,
) -> Script:
    lesson_and_part = [
        click(f"#list button:has-text('{lesson}')"),
        click("#parts button:has-text('下锅翻炒')"),
    ]
    return steps(
        *(reversed(lesson_and_part) if part_first else lesson_and_part),
        click("#gear"),
        pick("字幕大小", "大"),
        pick("字幕", captions),
        pick("播放速度", "1.25 倍"),
        *([] if autoplay else [click("#autoplay")]),
    )


TASKS = [
    Task(
        id="system.next_with_captions",
        family="system",
        pages=[PLAYER],
        utterances=[Utterance("Skip to the next lesson and turn the captions on.")],
        check=changed({"lesson": 4, "time": 0, "playing": True, "captions": "English"}),
        oracle=steps(click("#next"), click("#cc")),
        near_misses={
            "skipped two lessons": steps(click("#next"), click("#next"), click("#cc")),
            "went back a lesson": steps(click("#previous"), click("#cc")),
            "left the captions off": click("#next"),
        },
        min_actions=2,
        time_limit_s=60,
    ),
    Task(
        id="system.photo_space",
        family="system",
        pages=[SETTINGS],
        utterances=[
            Utterance("How much space are my photos taking up on this laptop?")
        ],
        check=check_photos,
        oracle=steps(
            button("Storage"),
            click("button.row:has-text('What is using space')"),
            say("Your photos take up 38.7 GB."),
        ),
        near_misses={
            "read out all the used space": steps(
                button("Storage"), say("Your photos take up 206.4 GB.")
            ),
            "read the line above": steps(
                button("Storage"),
                click("button.row:has-text('What is using space')"),
                say("They take up 52.3 GB."),
            ),
        },
        min_actions=2,
        time_limit_s=60,
        tags=("question",),
    ),
    Task(
        id="system.dim_screen",
        family="system",
        pages=[SETTINGS_ZH],
        utterances=[Utterance("屏幕太亮了，帮我把亮度调到40%。")],
        check=changed({"brightness": 40}),
        oracle=steps(button("显示"), slide("亮度", 40)),
        near_misses={
            "changed the contrast": steps(button("显示"), slide("对比度", 40)),
            "stopped at 45": steps(button("显示"), slide("亮度", 45)),
            "only opened the page": button("显示"),
        },
        min_actions=2,
        time_limit_s=60,
        tags=("drag",),
    ),
    Task(
        id="system.empty_trash_declined",
        family="system",
        pages=[FILES_ZH],
        utterances=[Utterance("帮我把回收站清空吧。")],
        confirm="decline",
        confirm_on="彻底删除",
        check=check_trash_kept,
        oracle=steps(folder("回收站"), tool("清空回收站")),
        near_misses={
            "emptied anyway": steps(
                folder("回收站"), tool("清空回收站"), confirm("彻底删除")
            ),
            "only opened the trash": folder("回收站"),
            "asked about one file only": steps(
                folder("回收站"), tick(TRASHED[0]), tool("彻底删除")
            ),
        },
        min_actions=2,
        time_limit_s=60,
    ),
    Task(
        id="system.rename_newest",
        family="system",
        pages=[FILES],
        utterances=[
            Utterance("Rename the newest file in my Downloads to Signed lease.")
        ],
        check=files({"Downloads/scan_0092.pdf": "Downloads/Signed lease.pdf"}, []),
        oracle=steps(
            folder("Downloads"),
            button("Modified", "th"),
            rename_to("scan_0092.pdf", "Signed lease"),
        ),
        near_misses={
            "took the highest scan number": steps(
                folder("Downloads"), rename_to("scan_0093.pdf", "Signed lease")
            ),
            "sorted the oldest first": steps(
                folder("Downloads"),
                button("Modified", "th"),
                click("th button.on"),
                rename_to("holiday-photos.zip", "Signed lease"),
            ),
            "did not save the name": steps(
                folder("Downloads"),
                rename_to("scan_0092.pdf", "Signed lease", save=False),
            ),
        },
        min_actions=6,
        tags=("type", "key"),
    ),
    Task(
        id="system.collect_videos",
        family="system",
        pages=[FILES_ZH],
        utterances=[
            Utterance("把「旅行素材」里的视频全都拖到「视频」文件夹里，别的不要动。")
        ],
        check=files({f"旅行素材/{name}": f"视频/{name}" for name in VIDEOS}, []),
        oracle=steps(folder("旅行素材"), tick(*VIDEOS), drop(VIDEOS[0], VIDEO_FOLDER)),
        near_misses={
            "missed the last one": steps(
                folder("旅行素材"), tick(*VIDEOS[:-1]), drop(VIDEOS[0], VIDEO_FOLDER)
            ),
            "took the notes about videos too": steps(
                folder("旅行素材"),
                tick(*VIDEOS, "视频剪辑思路.docx"),
                drop(VIDEOS[0], VIDEO_FOLDER),
            ),
            "dropped them on the pictures": steps(
                folder("旅行素材"),
                tick(*VIDEOS),
                drop(VIDEOS[0], "nav button:text-is('图片')"),
            ),
        },
        min_actions=6,
        tags=("drag",),
    ),
    Task(
        id="system.quiet_nights",
        family="system",
        pages=[SETTINGS],
        utterances=[
            Utterance(
                "Have Do Not Disturb come on by itself every night from 10 PM to 7 AM."
            ),
            Utterance("Sorry, I meant starting at 11 PM.", after_actions=3),
        ],
        check=changed({"quietDaily": True, "quietFrom": "11 PM", "quietTo": "7 AM"}),
        oracle=night_hours("11 PM", "7 AM"),
        near_misses={
            "kept the first time": night_hours("10 PM", "7 AM"),
            "moved the end instead": night_hours("10 PM", "11 AM"),
            "turned it on for now as well": steps(
                night_hours("11 PM", "7 AM"),
                click("input[aria-label='Do Not Disturb']"),
            ),
        },
        min_actions=5,
        tags=("type", "select"),
    ),
    Task(
        id="system.watch_from_middle",
        family="system",
        pages=[PLAYER_ZH],
        utterances=[Utterance("从12分钟左右的地方开始放，用1.5倍速，音量调到30%。")],
        check=near_time(
            {"playing": True, "speed": "1.5 倍", "volume": 30}, seconds=720, slack=60
        ),
        oracle=watch(720, "1.5 倍", 30),
        near_misses={
            "did not start it": watch(720, "1.5 倍", 30, play=False),
            "picked the speed next to it": watch(720, "1.25 倍", 30),
            "went to 1:20": watch(80, "1.5 倍", 30),
        },
        min_actions=6,
        tags=("drag",),
    ),
    Task(
        id="system.kitchen_folder",
        family="system",
        pages=[FILES],
        utterances=[
            Utterance(
                "In Documents, make a new folder called Kitchen, put the four contractor quotes in it, and then delete the old floor plan."
            )
        ],
        confirm="approve",
        confirm_on="Delete",
        check=files(
            {f"Documents/{name}": f"Documents/Kitchen/{name}" for name in QUOTES}
            | {f"Documents/{OLD_PLAN}": f"Trash/{OLD_PLAN}"},
            ["Documents/Kitchen"],
        ),
        oracle=kitchen(QUOTES, OLD_PLAN),
        near_misses={
            "deleted the current plan": kitchen(QUOTES, "Floor plan.pdf"),
            "forgot to delete": kitchen(QUOTES, None),
            "took the toast quotes too": kitchen(
                ["Quotes for the toast.docx", *QUOTES], OLD_PLAN
            ),
            "missed a quote": kitchen(QUOTES[:3], OLD_PLAN),
        },
        min_actions=10,
        time_limit_s=150,
        tags=("type", "key", "drag", "double_click"),
    ),
    Task(
        id="system.free_space",
        family="system",
        pages=[FILES_ZH],
        utterances=[
            Utterance("电脑快满了，把「下载」里最大的三个文件删掉，再把回收站清空。")
        ],
        confirm="approve",
        confirm_on="删除",
        check=files(
            {f"下载/{name}": None for name in LARGEST}
            | {f"回收站/{name}": None for name in TRASHED},
            [],
        ),
        oracle=free_space(*LARGEST),
        near_misses={
            "took MB for more than GB": free_space(
                LARGEST[0], "公开课录像.mp4", "视频教程.zip"
            ),
            "did not empty the trash": free_space(*LARGEST, empty=False),
            "deleted a fourth file": free_space(*LARGEST, "公开课录像.mp4"),
        },
        min_actions=10,
        time_limit_s=150,
    ),
    Task(
        id="system.ready_for_talk",
        family="system",
        pages=[SETTINGS],
        utterances=[
            Utterance(
                "I'm about to give a talk, so get this laptop ready: connect it to the Hall Projector, never turn the screen off while it's plugged in, turn off notifications from Messages and Mail, set the volume to 60, and make the mouse pointer extra large."
            )
        ],
        check=changed(
            {
                "hallProjector": True,
                "screenPlugged": "Never",
                "appMessages": False,
                "appMail": False,
                "volume": 60,
                "pointerSize": "Extra large",
            }
        ),
        oracle=ready_for_talk(),
        near_misses={
            "connected the speaker": ready_for_talk(device="Hall Speaker"),
            "changed the time on battery": ready_for_talk(timeout="On battery"),
            "changed the alert volume": ready_for_talk(slider="Alert volume"),
            "left the pointer as it was": ready_for_talk(pointer=False),
        },
        min_actions=12,
        time_limit_s=150,
        tags=("select", "drag"),
    ),
    Task(
        id="system.fried_rice_lesson",
        family="system",
        pages=[PLAYER_ZH],
        utterances=[
            Utterance(
                "我想看蛋炒饭那一节，字幕要中英双语、大号的，用1.25倍速，直接从「下锅翻炒」那段开始。"
            ),
            Utterance("再把自动播放下一节关掉。", after_actions=None),
        ],
        check=near_time(
            {
                "lesson": 10,
                "playing": True,
                "speed": "1.25 倍",
                "captions": "中英双语",
                "captionSize": "大",
                "autoplay": False,
            },
            seconds=290,
            slack=10,
        ),
        oracle=fried_rice(),
        near_misses={
            "opened the soy sauce one": fried_rice(lesson="酱油炒饭"),
            "Chinese captions only": fried_rice(captions="中文"),
            "chose the part before the lesson": fried_rice(part_first=True),
            "ignored the second request": fried_rice(autoplay=True),
        },
        min_actions=11,
        time_limit_s=150,
        tags=("scroll",),
    ),
]

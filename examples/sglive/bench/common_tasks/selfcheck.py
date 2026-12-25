"""Prove that every task can be solved, that doing nothing or nearly the right thing fails, and that it always ends the same way."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

# The scripts run from any folder, and never import a module by its bare name.
sys.path[0] = str(Path(__file__).resolve().parent.parent)

from common_tasks.core import (  # noqa: E402
    ORACLE_TAGS,
    Env,
    Script,
    Task,
    gateway_root,
    judge,
    open_task,
    select_tasks,
)
from playwright.async_api import Browser, async_playwright  # noqa: E402

sys.path.insert(0, str(gateway_root()))
from gateway.executor.executor import Executor  # noqa: E402
from gateway.executor.tabs import Tabs  # noqa: E402

SCENARIO_LIMIT_S = 60
CODE_RULES = {
    r"Math\.random|crypto\.getRandomValues|randomUUID": "randomness",
    r"Date\.now|new Date\(\s*\)|performance\.now": "the clock",
    r"(?<![\w.$])(?:window\.)?(?:alert|confirm|prompt)\(": "a native dialog, which the agent cannot see",
}
GIVEAWAYS = re.compile(
    r"\b(?:benchmark|oracle|near[ -]miss|ground truth|test (?:page|task|case))\b|测试页|测试任务|评测|基准",
    re.IGNORECASE,
)


async def do_nothing(env: Env) -> None:
    pass


def used_tags(env: Env) -> set[str]:
    """What a script did besides clicking, in the words of a task's tags."""
    same = {"append": "type", "enter": "key"}
    used = {same.get(action["action"], action["action"]) for action in env.actions}
    return used - {"click"} | ({"question"} if env.answer else set())


def check_files(task: Task) -> list[str]:
    return [
        f"{path.name} uses {what}"
        for path in task.app_files
        if path.suffix in (".html", ".js")
        for pattern, what in CODE_RULES.items()
        if re.search(pattern, path.read_text(encoding="utf-8"))
    ]


async def check_start(task: Task, env: Env) -> list[str]:
    """What is wrong with the pages as they first appear."""
    problems = []
    for page, name in zip(env.pages, task.pages):
        title, language, text, has_state = await page.evaluate(
            "[document.title, document.documentElement.lang, document.body.innerText, typeof appState === 'function']"
        )
        if not has_state:
            problems.append(f"{name} has no appState()")
        # Note (Jiaxin Deng): the model reads tab titles, and the gateway shows the address of a page without one.
        if not title:
            problems.append(f"{name} has no title")
        if not language.startswith(task.language):
            problems.append(
                f"{name} is in {language!r}, the request in {task.language}"
            )
        if found := GIVEAWAYS.search(f"{title}\n{text}"):
            problems.append(f"{name} shows {found[0]!r}")
    return problems


async def check_task(
    browser: Browser, task: Task, gate: asyncio.Semaphore, shots: Path | None
) -> tuple[list[str], list[str]]:
    """The violations of one task, and remarks that do not fail it."""
    problems, remarks = check_files(task), []

    async def play(name: str, script: Script, shot: str = "") -> dict | None:
        """Runs one script on fresh pages; None if it could not be run or judged."""
        asked = []

        async def before_action(action: dict) -> None:
            executor = Executor("", "", Tabs([env.page]), None, None)
            # The gateway adds the label of the control it reads from the page.
            labelled = dict(action)
            if await executor.is_risky(labelled):
                asked.append(labelled.get("target") or labelled["action"])

        async with gate:
            try:
                async with (
                    asyncio.timeout(SCENARIO_LIMIT_S),
                    open_task(browser, task) as env,
                ):
                    env.before_action = before_action
                    if script is do_nothing:
                        problems.extend(await check_start(task, env))
                    await script(env)
                    ok, note = await judge(task, env)
                    if shots and shot:
                        await env.page.screenshot(path=shots / f"{task.id}-{shot}.png")
                    problems.extend(f"{name}: {found}" for found in env.problems)
                    return {
                        "ok": ok,
                        "note": note,
                        "end": json.dumps(
                            [await env.states(), env.answer], sort_keys=True
                        ),
                        "actions": len(env.actions),
                        "asked": asked,
                        "tags": used_tags(env),
                    }
            except Exception as error:
                message = str(error).splitlines()[0] if str(error) else ""
                problems.append(f"{name}: {type(error).__name__}: {message[:300]}")
                return None

    idle, first, second, *missed = await asyncio.gather(
        play("doing nothing", do_nothing, "start"),
        play("oracle", task.oracle, "solved"),
        play("oracle, second time", task.oracle),
        *(
            play(f"near miss {name!r}", script)
            for name, script in task.near_misses.items()
        ),
    )
    if idle and idle["ok"]:
        problems.append(f"doing nothing passes: {idle['note']}")
    for run in (first, second):
        if run and not run["ok"]:
            problems.append(f"the oracle fails: {run['note']}")
    if first and second and first["end"] != second["end"]:
        problems.append(f"two oracle runs differ: {first['end']} and {second['end']}")
    if first and first["actions"] < task.min_actions:
        problems.append(
            f"min_actions is {task.min_actions}, the oracle needs {first['actions']}"
        )
    if first and first["tags"] != (claimed := ORACLE_TAGS & {*task.tags}):
        problems.append(
            f"the tags name {sorted(claimed)}, the oracle needs {sorted(first['tags'])}"
        )
    for name, run in zip(task.near_misses, missed):
        if run and run["ok"]:
            problems.append(f"near miss {name!r} passes: {run['note']}")
        if run and idle and run["end"] == idle["end"]:
            problems.append(f"near miss {name!r} changes nothing")
    if first:
        due = [
            label
            for label in first["asked"]
            if task.confirm != "none"
            and re.search(task.confirm_on, label, re.IGNORECASE)
        ]
        remarks += [
            f"the gateway asks before {label!r}, which the task does not expect"
            for label in first["asked"]
            if label not in due
        ]
        if task.confirm == "approve" and not due:
            remarks.append("confirm is approve, but the gateway never asks")
    return list(dict.fromkeys(problems)), remarks


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", default="", help="comma-separated; default all")
    parser.add_argument("--tasks", default="", help="comma-separated ids, or quick")
    parser.add_argument("--jobs", type=int, default=8, help="pages open at once")
    parser.add_argument(
        "--shots", type=Path, help="folder for a picture of each task's start and end"
    )
    args = parser.parse_args()
    tasks = select_tasks(args.family, args.tasks)
    if args.shots:
        args.shots.mkdir(parents=True, exist_ok=True)
    gate = asyncio.Semaphore(args.jobs)
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch()
        results = await asyncio.gather(
            *(check_task(browser, task, gate, args.shots) for task in tasks)
        )
        await browser.close()
    for task, (problems, remarks) in zip(tasks, results):
        print(f"{'BAD' if problems else 'ok '} {task.id}")
        for line in [*problems, *(f"note: {remark}" for remark in remarks)]:
            print(f"      {line}")
    bad = sum(bool(problems) for problems, _ in results)
    print(f"{len(tasks) - bad}/{len(tasks)} tasks are sound")
    return 1 if bad or not tasks else 0


if __name__ == "__main__":
    # A Windows console may not be able to print Chinese notes otherwise.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main()))

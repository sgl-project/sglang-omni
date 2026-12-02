"""Runs a plan of replay cells unattended on this Mac.

A cell is one system (a dictation app in one configuration) and one language
block. For each cell: quit every app under test, configure the system, launch
it, start a fresh replay-sink, play three warm-up segments that are not scored, then
measure the block with replay-driver. A driver fault ends the driver with exit code
2; the cell is resumed (finished segments are skipped) up to MAX_RESUMES times.
Finished cells are skipped, so the whole plan can be started again after an
interruption. --check validates the plan and this Mac without pressing a key;
--pilot N runs only the first cell of each system on its first N segments, to
see that every app answers the key before the full run; --summary prints what a
run directory holds.

    python3 run_cells.py --plan plan.json --check
    caffeinate -dimsu python3 run_cells.py --plan plan.json --root PILOT_DIR --pilot 5
    caffeinate -dimsu python3 run_cells.py --plan plan.json --root RUN_DIR
    python3 run_cells.py --summary --root RUN_DIR

plan.json (plan.example.json is a template):
    {"driver": ".../replay-driver", "sink_app": ".../ReplaySink.app", "manifest": ".../manifest.jsonl",
     "settle_s": 3,
     "systems": {"voxt": {"app": ".../Voxt.app", "family": "2x", "db": ".../voxtnew.db",
                          "asr": "asr.accurate", "enhance": false,
                          "key": "right_option", "trigger": "toggle", "presses": 1},
                 "other-app": {"app": "/Applications/Other.app", "family": "other",
                               "key": "right_option", "trigger": "hold"}},
     "cells": [["voxt", "en"], ["voxt", "zh"], ...]}

family: "2x" is Voxt 2.x, whose main language, speech model and LLM clean-up
(enhance) are set in its settings database; "1x" is Voxt 1.x, whose main language
and speech model are set with defaults (clean-up stays off, set by hand once);
"other" is any other dictation app, configured by hand once before the run.
A 2x system may also name "llm", the id of a language model service already set
up in Voxt ("ollama", "codex" for the ChatGPT sign-in), and "llm_model"; the cell
then points Transcribe's clean-up at that service and model. "clean_after_stop"
(Voxt 2.1.4) sets whether that clean-up waits for the stop key, and
"reclean_sentences" how many sentences before the text left at Stop it cleans again.
key, trigger, presses and the optional modifiers are passed to replay-driver. A
system may set its own "settle_s", which its cells use instead of the plan's.

Blocks: "en" holds the English segments, "zh" the Chinese and mixed ones; Voxt's
main language follows the block.

Before the first cell, the settings of every 2x and 1x system are copied into
RUN_DIR/settings-backup (the settings document of Voxt 2.x's database, `defaults
export` for 1.x); after the last cell, or when the run stops on an error or
Ctrl-C, they are put back and the copies deleted. Voxt's history is left alone. A copy left by a killed run is kept, and the
next start restores it.

Relative "wav" paths in the manifest are read against the manifest's directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import plistlib
import socket
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from app_settings import (
    configure,
    llm_providers,
    reset_settings,
    restore_settings,
    run,
    save_settings,
)
from score import mark_contamination, outcome, pick_results

BLOCKS = {"en": {"en", "none"}, "zh": {"zh", "mixed"}}
FAMILIES = {"2x", "1x", "other"}
INPUT = "BlackHole 2ch"
WARMUP_SEGMENTS = 3
MAX_RESUMES = 5
LAUNCH_WAIT_S = 20
SOCKET = str(Path.home() / ".replay-sink.sock")
# note (luojiaxuan): replay-driver's stillWritingSeconds: a settle this short or shorter would make every
# settled row a timeout.
STILL_WRITING_S = 2.0


def log(message: str) -> None:
    print(f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} {message}", flush=True)


def info(app: Path) -> dict:
    with (app / "Contents/Info.plist").open("rb") as f:
        return plistlib.load(f)


def default_input(driver: str) -> str:
    for line in run([driver, "list-devices"], check=True).stdout.splitlines():
        device = json.loads(line)
        if device["default_input"]:
            return device["name"]
    return ""


def input_uid(driver: str) -> str:
    """The device UID of INPUT, which a cell sets as the app's microphone."""
    for line in run([driver, "list-devices"], check=True).stdout.splitlines():
        device = json.loads(line)
        if device["name"] == INPUT and device["input_channels"] > 0:
            return device["uid"]
    return ""


def quit_all(plan: dict) -> None:
    for system in plan["systems"].values():
        bundle = info(Path(system["app"]))["CFBundleIdentifier"]
        run(
            [
                "osascript",
                "-e",
                f'if application id "{bundle}" is running then tell application id "{bundle}" to quit',
            ]
        )
    time.sleep(3)
    for system in plan["systems"].values():
        run(["pkill", "-f", f"{system['app']}/Contents/"])
    run(["pkill", "-f", "ReplaySink.app/Contents/MacOS"])
    time.sleep(2)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def block_rows(manifest: list[dict], block: str) -> list[dict]:
    return [r for r in manifest if r["lang"] in BLOCKS[block]]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def settle_of(plan: dict, system: dict) -> float:
    return system.get("settle_s", plan["settle_s"])


def sink_pid(sink_log: Path) -> int | None:
    """The pid of the last replay-sink that started logging to sink_log."""
    if not sink_log.exists():
        return None
    pid = None
    # note (luojiaxuan): The sink may be writing the last line; only lines it has finished are read.
    for line in sink_log.read_text(encoding="utf-8").split("\n")[:-1]:
        event = json.loads(line)
        if event["event"] == "start":
            pid = event["pid"]
    return pid


def sink_ready(sink_log: Path) -> bool:
    """Whether the replay-sink that last started logging to sink_log answers on SOCKET."""
    pid = sink_pid(sink_log)
    if pid is None:
        return False
    try:
        with socket.socket(socket.AF_UNIX) as s:
            s.settimeout(2)
            s.connect(SOCKET)
            s.sendall(b"ping\n")
            reply = s.makefile(encoding="utf-8").readline().strip()
    except OSError:
        return False
    return reply == f"ok {pid}"


def start_sink(sink_app: str, sink_log: Path) -> bool:
    """Launches a replay-sink that logs to sink_log and listens on SOCKET; true once
    it answers there."""
    run(
        [
            "open",
            "-n",
            sink_app,
            "--args",
            "--log",
            str(sink_log),
            "--socket",
            SOCKET,
        ],
        check=True,
    )
    give_up = time.monotonic() + LAUNCH_WAIT_S
    while time.monotonic() < give_up:
        if sink_ready(sink_log):
            return True
        time.sleep(0.2)
    return False


def finished_ids(results: Path) -> set[str]:
    if not results.exists():
        return set()
    rows = [json.loads(l) for l in results.read_text().splitlines() if l.strip()]
    return {r["id"] for r in rows if not r.get("driver_fault")}


def drive(
    plan: dict, system: dict, cell_dir: Path, manifest: Path, out: Path, sink_log: Path
) -> int:
    cmd = [
        plan["driver"],
        "run",
        "--manifest",
        str(manifest),
        "--out",
        str(out),
        "--sink-socket",
        SOCKET,
        "--sink-log",
        str(sink_log),
        "--key",
        system["key"],
        "--trigger",
        system["trigger"],
        "--settle-s",
        str(settle_of(plan, system)),
        "--mem-app",
        Path(system["app"]).stem,
        "--mem-out",
        str(cell_dir / "mem.jsonl"),
    ]
    if system["trigger"] == "toggle":
        cmd += ["--presses", str(system["presses"])]
    if system.get("modifiers"):
        cmd += ["--modifiers", ",".join(system["modifiers"])]
    with (cell_dir / "driver.log").open("a") as f:
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode


def drive_until_done(
    plan: dict, system: dict, cell_dir: Path, manifest: Path, out: Path, sink_log: Path
) -> bool:
    """Runs the driver on manifest, resuming after a fault up to MAX_RESUMES times;
    true once every segment has a fault-free row in out."""
    for attempt in range(MAX_RESUMES + 1):
        code = drive(plan, system, cell_dir, manifest, out, sink_log)
        if code == 0:
            return True
        log(
            f"{cell_dir.name}: driver exit {code} on {manifest.name}, resume {attempt + 1}"
        )
        # note (luojiaxuan): The fault may be a sink that crashed. A new one logs to the same file and
        # listens on the same socket; the resumed driver reads that log from its current end.
        if not sink_ready(sink_log) and not start_sink(plan["sink_app"], sink_log):
            log(f"{cell_dir.name}: replay-sink did not come back, see {sink_log}")
            return False
    return False


def reuse_problem(cell_dir: Path, rows: list[dict], system: dict, plan: dict) -> str:
    """Why the rows already in cell_dir were measured otherwise than this plan asks,
    or "" when they can be resumed."""
    saved = cell_dir / "manifest.jsonl"
    if (
        saved.exists()
        and [json.loads(l) for l in saved.read_text().splitlines() if l.strip()] != rows
    ):
        return "its manifest is not the plan's segments"
    cells = cell_dir / "cells.jsonl"
    if cells.exists():
        last = json.loads(cells.read_text().splitlines()[-1])
        settle = last.get("settle_s", plan["settle_s"])
        if last["plan"] != system or settle != settle_of(plan, system):
            return "it ran with another configuration of the system"
    return ""


def run_cell(
    plan: dict,
    root: Path,
    manifest: list[dict],
    name: str,
    block: str,
    limit: int | None,
    saved: list[tuple[str, str, Path]],
) -> tuple[bool, str]:
    """Measures one cell; returns whether every segment has a fault-free row, and a
    line for the log."""
    system = plan["systems"][name]
    cell_dir = root / f"{name}-{block}"
    cell_dir.mkdir(parents=True, exist_ok=True)
    rows = block_rows(manifest, block)[:limit]
    problem = reuse_problem(cell_dir, rows, system, plan)
    if problem:
        return (
            False,
            f"refused: {cell_dir} holds rows of another run ({problem}); use a new --root",
        )
    if finished_ids(cell_dir / "results.jsonl") == {r["id"] for r in rows}:
        return True, "done before"
    if default_input(plan["driver"]) != INPUT:
        return False, f"skipped: the system default input is not {INPUT}"
    capture_uid = input_uid(plan["driver"])

    quit_all(plan)
    # note (luojiaxuan): Each cell starts from the settings saved before the plan, so a field a cell does
    # not name keeps the user's value whatever ran before it.
    reset_settings(saved)
    settings = configure(system, block, capture_uid)
    app = Path(system["app"])
    plist = info(app)
    record = {
        "system": name,
        "block": block,
        "app": str(app),
        "bundle": plist["CFBundleIdentifier"],
        "version": plist.get("CFBundleShortVersionString"),
        "build": plist.get("CFBundleVersion"),
        "executable_sha256": sha256(
            app / "Contents/MacOS" / plist["CFBundleExecutable"]
        ),
        "default_input": default_input(plan["driver"]),
        "capture_uid": capture_uid if system["family"] != "other" else None,
        "settle_s": settle_of(plan, system),
        "plan": system,
        "settings": settings,
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    with (cell_dir / "cells.jsonl").open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    run(["open", "-g", str(app)], check=True)
    time.sleep(LAUNCH_WAIT_S)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    sink_log = cell_dir / f"sink-{stamp}.log"
    if not start_sink(plan["sink_app"], sink_log):
        return False, f"replay-sink did not answer on {SOCKET}, see {sink_log}"

    warmup = cell_dir / "warmup-manifest.jsonl"
    write_jsonl(warmup, rows[:WARMUP_SEGMENTS])
    if not drive_until_done(
        plan, system, cell_dir, warmup, cell_dir / f"warmup-{stamp}.jsonl", sink_log
    ):
        return False, "the warm-up did not finish, so no segment was measured"
    write_jsonl(cell_dir / "manifest.jsonl", rows)
    drive_until_done(
        plan,
        system,
        cell_dir,
        cell_dir / "manifest.jsonl",
        cell_dir / "results.jsonl",
        sink_log,
    )
    finished = finished_ids(cell_dir / "results.jsonl")
    return finished == {r["id"] for r in rows}, f"{len(finished)}/{len(rows)} segments"


def check(plan: dict, manifest: list[dict]) -> list[str]:
    """Everything that can be known before the first key press."""
    problems = []
    for path in ("driver", "sink_app", "manifest"):
        if not Path(plan[path]).exists():
            problems.append(f"{path}: {plan[path]} does not exist")
    for name, system in plan["systems"].items():
        app = Path(system["app"])
        if system["family"] not in FAMILIES:
            problems.append(f"{name}: family must be one of {sorted(FAMILIES)}")
            continue
        if not (app / "Contents/Info.plist").exists():
            problems.append(f"{name}: {app} is not an app")
            continue
        plist = info(app)
        print(
            f"{name}: {plist['CFBundleIdentifier']} {plist.get('CFBundleShortVersionString')} ({system['family']})"
        )
        missing = [k for k in ("key", "trigger") if k not in system]
        missing += {"2x": ["db", "asr", "enhance"], "1x": ["asr"], "other": []}[
            system["family"]
        ]
        missing += ["presses"] if system.get("trigger") == "toggle" else []
        problems += [f"{name}: no {k}" for k in missing if k not in system]
        settle = settle_of(plan, system)
        if settle < 0 or 0 < settle <= STILL_WRITING_S:
            problems.append(
                f"{name}: settle_s must be 0 or more than {STILL_WRITING_S:g} s"
            )
        if (
            system["family"] == "2x"
            and "db" in system
            and not Path(system["db"]).exists()
        ):
            problems.append(f"{name}: {system['db']} does not exist")
        elif "llm" in system and system["llm"] not in llm_providers(system["db"]):
            problems.append(
                f"{name}: set up the language model {system['llm']!r} in Voxt first"
            )
    for name, block in plan["cells"]:
        if name not in plan["systems"]:
            problems.append(f"cell {name} {block}: no such system")
        if block not in BLOCKS or not block_rows(manifest, block):
            problems.append(f"cell {name} {block}: no segments in this block")
    if Path(plan["driver"]).exists() and default_input(plan["driver"]) != INPUT:
        problems.append(
            f"the system default input is {default_input(plan['driver'])!r}, not {INPUT}"
        )
    return problems


def summary(root: Path) -> None:
    """One line per cell: segments with a fault-free row out of the block, how
    many got their text after the stop key, only before it, not at all, were
    still changing or may hold another segment's text, and the median wait."""
    print(
        f"{'cell':24s} {'done':>9s} {'text':>5s} {'early':>5s} {'empty':>5s} {'timeout':>7s} "
        f"{'contam':>6s} {'median wait s':>13s}"
    )
    for cell in sorted(d for d in root.iterdir() if (d / "manifest.jsonl").exists()):
        total = sum(
            1 for l in (cell / "manifest.jsonl").read_text().splitlines() if l.strip()
        )
        results = []
        if (cell / "results.jsonl").exists():
            results = [
                json.loads(l)
                for l in (cell / "results.jsonl").read_text().splitlines()
                if l.strip()
            ]
        rows = pick_results(mark_contamination(results))
        status = [outcome(r) for r in rows.values()]
        waits = sorted(
            (r["t_last"] - r["t_stop"]) / 1e9
            for r in rows.values()
            if outcome(r) == "complete"
        )
        median = f"{statistics.median(waits):.2f}" if waits else "-"
        print(
            f"{cell.name:24s} {len(rows):>4d}/{total:<4d} {status.count('complete'):>5d} "
            f"{status.count('early'):>5d} {status.count('empty'):>5d} {status.count('timeout'):>7d} "
            f"{status.count('contaminated'):>6d} {median:>13s}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--plan")
    parser.add_argument("--root")
    parser.add_argument(
        "--check", action="store_true", help="validate the plan and this Mac, then exit"
    )
    parser.add_argument(
        "--pilot",
        type=int,
        metavar="N",
        help="only the first cell of each system, on its first N segments",
    )
    parser.add_argument(
        "--summary", action="store_true", help="print what --root holds, then exit"
    )
    args = parser.parse_args()
    if args.summary:
        if not args.root:
            parser.error("--summary needs --root")
        summary(Path(args.root))
        return 0
    if not args.plan:
        parser.error("--plan is required")
    plan = json.loads(Path(args.plan).read_text())
    manifest = [
        json.loads(l)
        for l in Path(plan["manifest"]).read_text().splitlines()
        if l.strip()
    ]
    # note (luojiaxuan): replay-driver reads relative wav paths against the manifest it is given, and
    # every cell writes its own manifest in its directory.
    base = Path(plan["manifest"]).resolve().parent
    for row in manifest:
        row["wav"] = str(base / row["wav"])
    if args.check:
        problems = check(plan, manifest)
        print("\n".join(problems) or "plan OK")
        return 1 if problems else 0
    if not args.root:
        parser.error("--root is required to run")
    # note (luojiaxuan): replay-sink starts in / under LaunchServices, so every path it gets is absolute.
    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    saved_plan = root / "plan.json"
    if saved_plan.exists():
        old = json.loads(saved_plan.read_text())
        if {k: v for k, v in old.items() if k != "cells"} != {
            k: v for k, v in plan.items() if k != "cells"
        }:
            sys.exit(f"{saved_plan} is another plan; use a new --root")
    saved_plan.write_text(json.dumps(plan, ensure_ascii=False, indent=1))
    cells = plan["cells"]
    if args.pilot:
        first = {}
        for name, block in cells:
            first.setdefault(name, block)
        cells = list(first.items())
    saved = save_settings(plan, root)
    incomplete = []
    try:
        for name, block in cells:
            log(f"cell {name} {block}: start")
            done, message = run_cell(
                plan, root, manifest, name, block, args.pilot, saved
            )
            log(f"cell {name} {block}: {message}")
            if not done:
                incomplete.append(f"{name}-{block}")
    finally:
        quit_all(plan)
        restore_settings(saved)
        log(f"settings restored for {len(saved)} target(s)")
    summary(root)
    if incomplete:
        log(
            f"plan stopped with {len(incomplete)} incomplete cell(s): {', '.join(incomplete)}"
        )
        return 1
    log("plan finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())

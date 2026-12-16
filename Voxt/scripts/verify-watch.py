#!/usr/bin/env python3
"""Check two running CLI watchers with disposable libraries and a shared folder."""
import argparse
import contextlib
import json
import os
import runpy
import signal
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path

utils = runpy.run_path(str(Path(__file__).with_name("verify-settings.py")))
KEY = utils["KEY"]
call = utils["call"]
fixture = utils["fixture"]
records = utils["records"]
require = utils["require"]
password = utils["PACKAGE_PASSWORD"]


def edit(path, value):
    with contextlib.closing(sqlite3.connect(path)) as db, db:
        doc = json.loads(
            db.execute("SELECT doc FROM documents WHERE key=?", (KEY,)).fetchone()[0]
        )
        doc["features"]["rewrite"]["prompt"] = value
        db.execute("UPDATE documents SET doc=? WHERE key=?", (json.dumps(doc), KEY))


def prompt(path):
    return records(path)[0][KEY]["features"]["rewrite"]["prompt"]


def until(predicate, message, wait=40):
    deadline = time.monotonic() + wait
    while not predicate():
        require(time.monotonic() < deadline, message)
        time.sleep(0.15)


@contextlib.contextmanager
def watching(cli, db, options, log):
    env = os.environ.copy()
    env.update(
        HOME=str(db.parent), APPDATA=str(db.parent), XDG_CONFIG_HOME=str(db.parent)
    )
    env.pop("MYGO_SQLITE_LIBRARY", None)
    with log.open("wb") as out, log.with_suffix(".err").open("wb") as stderr:
        args = [cli, "sync", "--db", db, *options, "--password-file", "-", "--watch"]
        p = subprocess.Popen(
            args, env=env, stdin=subprocess.PIPE, stdout=out, stderr=stderr
        )
        try:
            p.stdin.write(password.encode())
            p.stdin.close()
            until(
                lambda: log.stat().st_size > 0 or p.poll() is not None,
                "watcher startup",
            )
            require(p.poll() is None, "watcher terminated")
            yield p
        finally:
            if p.poll() is None:
                if os.name == "nt":
                    p.terminate()
                else:
                    p.send_signal(signal.SIGINT)
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=10)
                    raise


def verify(cli, root):
    folder = root / "shared"
    folder.mkdir()
    sender = fixture(root, "mac-2.0.3", True)
    receiver = fixture(root, "win-2.2.0", False)
    held = records(receiver)[2]
    opts = ["--sections", "prompts", "--folder", folder, "--mode"]
    send, receive = opts + ["send"], opts + ["receive"]
    call(cli, sender, "sync", *send, password=password)
    preview = call(
        cli,
        receiver,
        "sync",
        *receive,
        "--preview",
        "--resolve",
        "remote",
        password=password,
    )
    call(
        cli,
        receiver,
        "sync",
        *receive,
        "--resolve",
        "remote",
        "--expect",
        preview["token"],
        password=password,
    )
    require(prompt(sender) == prompt(receiver), "initial pairing")
    (file,) = folder.glob("*.voxtsync")
    logs = [root / "send.log", root / "receive.log"]
    with (
        watching(cli, sender, send, logs[0]) as left,
        watching(cli, receiver, receive, logs[1]) as right,
    ):
        first = file.read_bytes()
        for revision in range(4):
            edit(sender, f"revision-{revision}")
            time.sleep(0.35)
        started = time.monotonic()
        until(lambda: file.read_bytes() != first, "no upload after edit")
        require(time.monotonic() - started >= 2.0, "debounce failed")
        until(lambda: prompt(receiver) == "revision-3", "no receipt after upload")
        second = file.read_bytes()
        offline = root / "disconnected"
        folder.rename(offline)
        edit(sender, "written offline")
        until(
            lambda: all(log.with_suffix(".err").stat().st_size for log in logs),
            "offline notice",
        )
        require(prompt(receiver) == "revision-3", "modified an offline device")
        offline.rename(folder)
        until(
            lambda: prompt(receiver) == "written offline",
            "did not resume after reconnect",
        )
        final = file.read_bytes()
        require(second != final, "lost second upload")
        edit(receiver, "local preference")
        time.sleep(5.5)
        require(
            prompt(sender) == "written offline"
            and prompt(receiver) == "local preference",
            "one-way leak",
        )
        require(
            [file] == list(folder.glob("*.voxtsync")) and file.read_bytes() == final,
            "echo",
        )
        require(left.poll() is None and right.poll() is None, "watcher died")
    require(records(receiver)[2] == held, "local metadata changed")
    data = [
        [json.loads(row) for row in log.read_text(encoding="utf-8").splitlines()]
        for log in logs
    ]
    require(
        sum(row["published"] for row in data[0]) == 2, "unexpected repeated publication"
    )
    require(sum(row["changed"] for row in data[1]) == 2, "unexpected repeated write")
    require(all(not row["published"] for row in data[1]), "receiver published")
    print(
        "PASS two watchers, rapid edits, offline recovery, local metadata and no echo"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="voxt-live-test-") as d:
        verify(args.cli.resolve(), Path(d).resolve())

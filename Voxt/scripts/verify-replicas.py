#!/usr/bin/env python3
"""Exercise independent cloud replicas without a network, user settings or cloud accounts."""
import argparse
import contextlib
import json
import runpy
import sqlite3
import tempfile
from pathlib import Path


def verify(cli, source, root):
    tools = runpy.run_path(str(source / "scripts" / "verify-settings.py"))
    require = tools["require"]
    key = tools["KEY"]
    password = tools["PACKAGE_PASSWORD"]

    class Peer:
        def __init__(self, label, version, primary=False, direction="both"):
            self.folder = root / "独立云盘副本" / label
            self.folder.mkdir(parents=True)
            self.db = tools["fixture"](root, version, primary)
            self.protected = tools["records"](self.db)[2]
            self.args = [
                "--folder",
                self.folder,
                "--sections",
                "prompts",
                "--mode",
                direction,
            ]

        def sync(self, *extra, fail=False, pw=password):
            return tools["call"](
                cli, self.db, "sync", *self.args, *extra, password=pw, fail=fail
            )

        def accept(self):
            args = ["--resolve", "remote"]
            preview = self.sync(*args, "--preview")
            return self.sync(*args, "--expect", preview["token"])

        def edit(self, name, value):
            with contextlib.closing(sqlite3.connect(self.db)) as db, db:
                doc = json.loads(
                    db.execute(
                        "SELECT doc FROM documents WHERE key=?", (key,)
                    ).fetchone()[0]
                )
                doc["features"][name]["prompt"] = value
                db.execute(
                    "UPDATE documents SET doc=? WHERE key=?", (json.dumps(doc), key)
                )

        def prompt(self, name="rewrite"):
            return tools["records"](self.db)[0][key]["features"][name]["prompt"]

        def check_local(self):
            require(
                tools["records"](self.db)[2] == self.protected,
                "private settings or local records changed",
            )

        def push(self, target):
            return self.push_bytes(target, self.packet.read_bytes())

        def push_bytes(self, target, buf):
            dest = target.folder / self.packet.name
            dest.write_bytes(buf)
            return dest

    a = Peer("甲 Mac", "mac-2.2.0", True)
    b = Peer("乙 Windows", "win-2.2.0")
    c = Peer("丙 旧版", "mac-2.0.3", direction="receive")
    a.sync()
    (a.packet,) = a.folder.glob("*.voxtsync")
    initial = a.packet.read_bytes()
    target = a.push(b)
    b.accept()
    (b.packet,) = [f for f in b.folder.glob("*.voxtsync") if f != target]
    b.push(a)
    a.sync()
    require(a.prompt() == b.prompt(), "pairing")
    print("PASS independent replica folders and encrypted pairing")

    a.edit("rewrite", "第一台 离线改写")
    b.edit("translate", "第二台 离线翻译")
    a.sync()
    b.sync()
    a.push(b)
    b.push(a)
    a.sync()
    b.sync()
    for peer in (a, b):
        require(peer.prompt() == "第一台 离线改写", "lost offline rewrite")
        require(
            peer.prompt("translate") == "第二台 离线翻译", "lost offline translation"
        )
    a.push(b)
    b.push(a)
    a.sync()
    b.sync()
    print("PASS simultaneous offline edits to different prompts")

    a.edit("rewrite", "甲版本")
    b.edit("rewrite", "乙版本")
    a.sync()
    b.sync()
    a.push(b)
    b.sync(fail=True)
    require(b.prompt() == "乙版本", "conflict overwrote local edit")
    choice = ["--resolve", "remote"]
    review = b.sync(*choice, "--preview")
    a.edit("rewrite", "甲最终版本")
    a.sync()
    a.push(b)
    b.sync(*choice, "--expect", review["token"], fail=True)
    require(b.prompt() == "乙版本", "stale review mutated local edit")
    b.accept()
    b.push(a)
    a.sync()
    require(a.prompt() == b.prompt() == "甲最终版本", "unresolved conflict")
    print(
        "PASS conflicting edits, stale preview rejection, fresh review and convergence"
    )

    a.push(c)
    b.push(c)
    c.sync(pw="wrong-password\n", fail=True)
    c.accept()
    require(c.prompt() == a.prompt(), "legacy recipient")
    a.push_bytes(c, initial)
    c.sync()
    require(c.prompt() == a.prompt(), "late old revision overwrote newer data")
    encrypted = a.packet.read_bytes()
    require(
        encrypted.startswith(b"VOXT-SEALED-1\n")
        and a.prompt().encode() not in encrypted,
        "plaintext in sync file",
    )
    for data in (encrypted[:12], encrypted[:-1] + bytes([encrypted[-1] ^ 1])):
        a.push_bytes(c, data)
        c.sync(fail=True)
        require(c.prompt() == a.prompt(), "damaged file mutated state")
    a.push(c)
    duplicate = c.folder / (a.packet.stem + " (conflicted copy).voxtsync")
    duplicate.write_bytes(encrypted)
    c.sync(fail=True)
    require(c.prompt() == a.prompt(), "conflict copy overwrote data")
    duplicate.unlink()
    c.sync()
    require(
        len(list(c.folder.glob("*.voxtsync"))) == 2,
        "receive-only peer published a packet",
    )
    print(
        "PASS old recipient, wrong password, late revision, truncation, corruption and conflict copy"
    )

    for step in range(3):
        a.push(b)
        b.push(a)
        report = [a.sync(), b.sync()]
        if step == 2:
            require(
                not any(r["changed"] or r["published"] for r in report),
                "sync feedback loop",
            )
    for peer in (a, b, c):
        peer.check_local()
    print(
        "PASS no feedback loop, device-only preferences preserved and SQLite integrity"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument(
        "--source", type=Path, default=Path(__file__).resolve().parents[1]
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="voxt-replicas-") as scratch:
        verify(args.cli.resolve(), args.source.resolve(), Path(scratch).resolve())

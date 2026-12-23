#!/usr/bin/env python3
"""Exercise the shipped CLI against disposable databases. No network or real account."""
import argparse
import contextlib
import hashlib
import json
import os
import sqlite3
import subprocess
import tempfile
from pathlib import Path

VERSIONS = {
    "mac-2.0.3": ("macos", 7, 4),
    "win-2.1.0": ("windows", 8, 4),
    "mac-2.1.4": ("macos", 13, 6),
    "mac-2.2.0": ("macos", 13, 8),
    "win-2.2.0": ("windows", 13, 8),
}
PACKAGE_PASSWORD = "synthetic-password-123\n"
KEY = "settings:app"


def require(value, message):
    if not value:
        raise AssertionError(message)


def fixture(root, name, source):
    _, schema, version = VERSIONS[name]
    path = root / (name + ("-source" if source else "-local")) / "voxtnew.db"
    path.parent.mkdir(parents=True)
    marker = "source" if source else "local"
    settings = {
        "version": version,
        "general": {"mainLanguage": "zh" if source else "en", "launchAtLogin": source},
        "privacy": {
            "sendWindow": source,
            "sendClipboardImage": source,
            "keepHistory": not source,
        },
        "audio": {"devices": ["private-mic-" + marker]},
        "models": {"runtime": "private-runtime-" + marker},
        "network": {"proxy": "private-proxy-" + marker},
        "providers": {
            "llm": [
                {
                    "id": "deepseek",
                    "model": marker,
                    "generation": {"extraBodyJSON": '{"token":"private-secret"}'},
                }
            ]
        },
        "features": {
            "rewrite": {
                "prompt": marker + " 改写",
                "asr": "asr." + marker,
                "cleanup": source,
            },
            "transcribe": {"prompt": marker + " 转录", "cleanup": source},
            "translate": {
                "target": "en" if source else "de",
                "prompt": marker + " 翻译",
            },
            "meeting": {"autoStart": source, "prompt": marker + " 会议"},
        },
        "dictionary": {
            "speechContext": marker + " 语境",
            "learn": source,
            "notes": marker,
        },
        "futureLocal": {"unknown": "private-unknown-" + marker},
    }
    if not source:
        settings["features"]["transcribe"]["structure"] = True
    if version >= 6:
        settings["features"]["meeting"]["correctionStyle"] = marker + " 校正"
    if version >= 8:
        settings["features"]["transcribe"]["cleanByTurn"] = source
        if source:
            settings["features"]["transcribe"]["selectionAction"] = "rewrite"
    group = {
        "id": "g-" + marker,
        "name": "Work",
        "enabled": True,
        "apps": [{"name": "Code", "bundleId": "private-id-" + marker}],
        "urls": ["*.example.com/*"],
        "features": {"rewrite": True},
        "prompt": marker + " 规则",
    }
    documents = {
        KEY: settings,
        "appctx:rules": {"version": 1, "groups": [group]},
        "unrelated": {"info": "private-doc-" + marker},
    }
    if schema >= 13:
        documents["snippets:list"] = {
            "snippets": [
                {
                    "id": "sn-" + marker,
                    "trigger": "short " + marker,
                    "text": marker + " 片段",
                }
            ]
        }
    with contextlib.closing(sqlite3.connect(path)) as db:
        base = (
            Path(__file__).resolve().parents[1]
            / "internal/store/sqlitestore/migrations"
        )
        for number in range(1, schema + 1):
            (file,) = base.glob(f"{number:03d}_*.sql")
            db.executescript(file.read_text(encoding="utf-8"))
        db.execute(f"PRAGMA user_version={schema}")
        db.execute("PRAGMA journal_mode=WAL")
        for key, obj in documents.items():
            db.execute(
                "INSERT INTO documents VALUES (?,?,123)",
                (key, json.dumps(obj, ensure_ascii=False)),
            )
        db.execute(
            "INSERT INTO history(id,kind,created_at,result) VALUES ('local','transcribe',1,?)",
            ("private-history-" + marker,),
        )
        db.execute(
            "INSERT INTO meetings(id,created_at,status,mode,summary) VALUES ('m',2,'done','meeting',?)",
            ("private-meeting-" + marker,),
        )
        db.execute(
            "INSERT INTO notes(id,text,created_at) VALUES ('n',?,3)",
            ("private-note-" + marker,),
        )
        db.execute(
            "INSERT INTO meeting_segments(meeting_seq,idx,source,start_ms,end_ms,text) "
            "VALUES (1,0,'mic',0,1000,?)",
            ("private-segment-" + marker,),
        )
        for identity, term in [
            ("same-id", "Voxt" if source else "Existing"),
            ("term-" + marker, "Shared"),
        ]:
            cols = "id,term,aliases,note,enabled,created_at,updated_at"
            row = (identity, term, json.dumps([marker]), marker, int(not source), 1, 1)
            if schema >= 11:
                cols += ",profile_id"
                row += ("default",)
            db.execute(
                f"INSERT INTO dictionary_terms({cols}) VALUES ({','.join('?' for _ in row)})",
                row,
            )
        db.commit()
    return path


def records(path):
    with contextlib.closing(
        sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    ) as db:
        check = db.execute("PRAGMA integrity_check").fetchall()
        require(
            check == [("ok",)]
            and not db.execute("PRAGMA foreign_key_check").fetchall(),
            "integrity",
        )
        cfg = {k: json.loads(v) for k, v in db.execute("SELECT key,doc FROM documents")}
        terms = db.execute(
            "SELECT id,term,aliases,note,enabled,created_at,updated_at FROM dictionary_terms ORDER BY id"
        ).fetchall()
        protected = [db.execute("PRAGMA user_version").fetchone(), cfg["unrelated"]]
        for table in ("history", "meetings", "meeting_segments", "notes"):
            protected.append(
                db.execute("SELECT * FROM " + table + " ORDER BY rowid").fetchall()
            )
        values = cfg[KEY]
        protected.extend(
            values[k]
            for k in (
                "version",
                "privacy",
                "providers",
                "audio",
                "network",
                "models",
                "futureLocal",
            )
        )
        protected.extend(
            [
                values["features"]["rewrite"]["asr"],
                values["features"]["meeting"]["autoStart"],
                values["general"]["launchAtLogin"],
                values["dictionary"]["learn"],
            ]
        )
        return cfg, terms, protected


def client_environment(db):
    env = os.environ.copy()
    home = str(db.parent.with_name(db.parent.name + "-home"))
    env.update(HOME=home, APPDATA=home, XDG_CONFIG_HOME=home)
    env.pop("MYGO_SQLITE_LIBRARY", None)
    return env


def call(cli, db, op, *options, password="", fail=False):
    env = client_environment(db)
    args = [cli, op, "--db", db, *options]
    if password:
        args += ["--password-file", "-"]
    p = subprocess.run(
        args, env=env, input=password.encode(), capture_output=True, timeout=120
    )
    if fail:
        require(p.returncode != 0, f"{op} should have been rejected")
        return
    require(p.returncode == 0, f"{op} failed {p.stderr.decode(errors='replace')}")
    return json.loads(p.stdout)


def verify_pair(cli, root, src, dst):
    source = fixture(root, src, True)
    target = fixture(root, dst, False)
    platform, schema, version = VERSIONS[src]
    _, out_schema, out_version = VERSIONS[dst]
    package, library = root / "配置.voxtsettings", root / "备份.voxtlibrary"
    before, old_terms, protected = records(target)
    sealed = {"password": PACKAGE_PASSWORD}
    info = call(
        cli,
        source,
        "export",
        "--source-platform",
        platform,
        "--source-version",
        src.split("-")[1],
        "--out",
        package,
        **sealed,
    )
    require(
        (info["platform"], info["databaseVersion"], info["settingsVersion"])
        == (platform, schema, version),
        "source metadata",
    )
    require(b"source" not in package.read_bytes(), "plaintext leaked")
    call(cli, source, "backup", "--out", library)
    require(
        library.read_bytes().startswith(b"SQLite format 3\x00"),
        "official SQLite header",
    )
    args = ("--in", package, "--resolve", "remote")
    call(cli, target, "import", *args, "--expect", "stale", **sealed, fail=True)
    call(cli, target, "preview", *args, password="wrong-password", fail=True)
    require(
        (before, old_terms, protected) == records(target),
        "failed import mutated destination",
    )
    plan = call(cli, target, "preview", *args, **sealed)
    from_library = call(
        cli,
        target,
        "preview",
        "--in",
        library,
        "--read-unencrypted",
        "--resolve",
        "remote",
    )
    require(plan["changes"] == from_library["changes"], "settings and library differ")
    require("private-" not in json.dumps(plan), "local settings in review")
    result = call(cli, target, "import", *args, "--expect", plan["token"], **sealed)
    after, terms, current = records(target)
    require(
        protected == current and result["changed"] and result["backup"], "unsafe update"
    )
    f = after[KEY]["features"]
    for feature in ("rewrite", "transcribe", "meeting", "translate"):
        require(f[feature]["prompt"].startswith("source"), "missing prompt " + feature)
    require(
        f["transcribe"]["cleanup"] and not f["transcribe"]["structure"],
        "omitted false was lost",
    )
    require(after[KEY]["dictionary"]["speechContext"] == "source 语境", "context")
    require(
        f["translate"]["target"] == "en"
        and after[KEY]["general"]["mainLanguage"] == "zh",
        "language",
    )
    require(
        (f["meeting"].get("correctionStyle", "").startswith("source"))
        == (min(version, out_version) >= 6),
        "v6 projection",
    )
    require(
        bool(f["transcribe"].get("cleanByTurn")) == (min(version, out_version) >= 8),
        "v8 projection",
    )
    require(
        (f["transcribe"].get("selectionAction", "") == "rewrite")
        == (min(version, out_version) >= 8),
        "selection action",
    )
    require(
        ("source 片段" in str(after.get("snippets:list")))
        == (min(schema, out_schema) >= 13),
        "snippets",
    )
    group = after["appctx:rules"]["groups"][0]
    require(
        group["prompt"] == "source 规则"
        and group["apps"][0]["bundleId"] == "private-id-local",
        "app binding",
    )
    by_name = {row[1]: row for row in terms}
    require(
        set(by_name) == {"Voxt", "Shared", "Existing"}
        and by_name["Existing"][0] == "same-id",
        "foreign ID collision",
    )
    require(
        set(json.loads(by_name["Shared"][2])) == {"source", "local"}
        and by_name["Shared"][4] == 0,
        "aliases/status",
    )
    same = call(cli, target, "preview", *args, **sealed)
    repeat = call(cli, target, "import", *args, "--expect", same["token"], **sealed)
    require(
        not repeat["changed"] and len(call(cli, target, "history")) == 1,
        "repeat created changes",
    )
    restore = call(cli, target, "restore", "--id", result["backup"])
    call(cli, target, "restore", "--id", result["backup"], "--expect", restore["token"])
    require(
        (before, old_terms, protected) == records(target),
        "restore did not reproduce the original",
    )
    print(f"PASS {src} -> {dst}", flush=True)


def pinned_reader(cli, root):
    src = fixture(root, "mac-2.2.0", True)
    out = root / "pinned.voxtlibrary"
    with (
        contextlib.closing(sqlite3.connect(src)) as reader,
        contextlib.closing(sqlite3.connect(src)) as writer,
    ):
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        reader.execute("BEGIN")
        old = reader.execute(
            "SELECT doc FROM documents WHERE key=?", (KEY,)
        ).fetchone()[0]
        data = json.loads(old)
        data["features"]["rewrite"]["prompt"] = "latest WAL commit"
        writer.execute(
            "UPDATE documents SET doc=? WHERE key=?", (json.dumps(data), KEY)
        )
        writer.commit()
        require(
            reader.execute("SELECT doc FROM documents WHERE key=?", (KEY,)).fetchone()[
                0
            ]
            == old,
            "reader not pinned",
        )
        require(
            writer.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()[1:] != (0, 0),
            "missing WAL",
        )
        main = root / "main-only.db"
        main.write_bytes(src.read_bytes())
        require(
            records(main)[0][KEY] == json.loads(old), "control copy should be stale"
        )
        digest = hashlib.sha256(src.read_bytes()).digest()
        call(cli, src, "backup", "--out", out)
        require(
            hashlib.sha256(src.read_bytes()).digest() == digest, "source main changed"
        )
        require(records(out)[0][KEY] == data, "online backup missed commit")
    print(
        "PASS WAL snapshot with concurrent reader, stale control verified", flush=True
    )


def legacy_profile(cli, root):
    modern = fixture(root, "mac-2.2.0", True)
    old = fixture(root, "win-2.1.0", False)
    cloud = root / "shared"
    cloud.mkdir()
    with contextlib.closing(sqlite3.connect(modern)) as db, db:
        db.execute("INSERT INTO dictionary_profiles VALUES ('work','Work',0)")
        db.execute(
            "INSERT INTO dictionary_terms VALUES ('work','t1','Orchid','[]','',1,0,0)"
        )

    def sync(db, *params, fail=False):
        return call(
            cli,
            db,
            "sync",
            "--folder",
            cloud,
            "--sections",
            "dictionary",
            *params,
            password=PACKAGE_PASSWORD,
            fail=fail,
        )

    def named():
        with contextlib.closing(sqlite3.connect(modern)) as db:
            return db.execute(
                "SELECT g.name,t.term FROM dictionary_terms t JOIN dictionary_profiles g "
                "ON g.id=t.profile_id ORDER BY g.name,t.term"
            ).fetchall()

    sync(modern)
    original = records(old)
    sync(old, fail=True)
    sync(old, "--profile", "Typo", fail=True)
    require(
        records(old) == original,
        "missing or invalid dictionary selection changed local data",
    )
    work = ("--profile", "Work")
    preview = sync(old, *work, "--preview")
    require(set(preview["profiles"]) == {"Work", "Default"}, "available groups")
    sync(old, *work, "--expect", preview["token"])
    sync(modern)
    require(not sync(old)["changed"], "profile choice was not remembered")
    require(
        {t[1] for t in records(old)[1]} == {"Existing", "Shared", "Orchid"},
        "wrong single-dictionary import",
    )
    require(
        named()
        == [
            ("Default", "Shared"),
            ("Default", "Voxt"),
            ("Work", "Existing"),
            ("Work", "Orchid"),
            ("Work", "Shared"),
        ],
        "wrong profile association",
    )
    files = {f.name: f.read_bytes() for f in cloud.glob("*.voxtsync")}
    sync(old, "--profile", "Typo", fail=True)
    require(
        files == {f.name: f.read_bytes() for f in cloud.glob("*.voxtsync")},
        "typo renamed a dictionary",
    )
    switch = ("--profile", "Default", "--resolve", "remote", "--mode", "receive")
    snapshot = sync(old, *switch, "--preview")
    result = sync(old, *switch, "--expect", snapshot["token"])
    require(
        result["changed"] and not result["published"], "switching the source projection"
    )
    require(records(old)[2] == original[2], "legacy data lost")
    require("Voxt" in {t[1] for t in records(old)[1]}, "selected dictionary missing")
    require(
        files == {f.name: f.read_bytes() for f in cloud.glob("*.voxtsync")},
        "receiver changed the peer",
    )
    print(
        "PASS named and single dictionary sync, remembered selection, typo, switch and no deletion",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", type=Path, required=True)
    args = parser.parse_args()
    cli = args.cli.resolve(strict=True)
    directions = [
        (m, w)
        for m in VERSIONS
        if m.startswith("mac")
        for w in VERSIONS
        if w.startswith("win")
    ]
    for a, b in directions:
        for src, dst in ((a, b), (b, a)):
            with tempfile.TemporaryDirectory(prefix="voxt-matrix-") as tmp:
                verify_pair(cli, Path(tmp).resolve(), src, dst)
    with tempfile.TemporaryDirectory(prefix="voxt-wal-") as tmp:
        pinned_reader(cli, Path(tmp).resolve())
    with tempfile.TemporaryDirectory(prefix="voxt-profile-") as tmp:
        legacy_profile(cli, Path(tmp).resolve())
    print(f"PASS {2 * len(directions)} directions, pinned WAL and legacy dictionaries")


if __name__ == "__main__":
    main()

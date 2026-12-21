import json
import os
import signal
import sqlite3
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app_settings  # noqa: E402
import run_cells  # noqa: E402

SINK_APP = Path(__file__).resolve().parent.parent / "build/ReplaySink.app"

SETTINGS = {
    "general": {"mainLanguage": "zh"},
    "features": {"transcribe": {"asr": "asr.fast", "enhance": False}},
    "providers": {"llm": [{"id": "ollama", "model": "qwen3:4b"}]},
}


def make_db(path: Path) -> None:
    con = sqlite3.connect(path)
    with con:
        con.execute("create table documents (key text primary key, doc text)")
        con.execute(
            "insert into documents values ('settings:app', ?)", [json.dumps(SETTINGS)]
        )
    con.close()


class ConfigureTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.db = Path(self.dir.name) / "voxtnew.db"
        make_db(self.db)

    def tearDown(self):
        self.dir.cleanup()

    def test_values_are_stored_as_given(self):
        system = {
            "family": "2x",
            "db": str(self.db),
            "asr": "asr.accurate",
            "enhance": True,
            "clean_after_stop": False,
            "reclean_sentences": 2,
            "llm": "ollama",
            "llm_model": "it's:4b",
        }
        doc = app_settings.configure(system, "en")
        transcribe = doc["features"]["transcribe"]
        self.assertEqual(doc["general"]["mainLanguage"], "en")
        self.assertEqual(
            (transcribe["asr"], transcribe["enhance"], transcribe["cleanup"]),
            ("asr.accurate", True, True),
        )
        self.assertIs(transcribe["cleanAfterStop"], False)
        self.assertEqual(transcribe["recleanSentences"], 2)
        self.assertEqual(doc["providers"]["llm"][0]["model"], "it's:4b")

    def test_settings_come_back_after_the_run(self):
        root = Path(self.dir.name) / "run"
        root.mkdir()
        plan = {
            "systems": {
                "a": {"family": "2x", "db": str(self.db)},
                "b": {"family": "2x", "db": str(self.db)},
                "c": {"family": "other"},
            }
        }
        saved = app_settings.save_settings(plan, root)
        self.assertEqual(len(saved), 1)
        app_settings.configure(
            {"family": "2x", "db": str(self.db), "asr": "asr.x", "enhance": True}, "en"
        )
        # note (luojiaxuan): A second start, as after a killed run, keeps the first copy.
        app_settings.save_settings(plan, root)
        con = sqlite3.connect(self.db)
        with con:
            con.execute("insert into documents values ('history:1', '{}')")
        con.close()
        app_settings.restore_settings(saved)
        self.assertEqual(app_settings.settings_doc(str(self.db)), SETTINGS)
        con = sqlite3.connect(self.db)
        self.assertEqual(
            con.execute(
                "select count(*) from documents where key='history:1'"
            ).fetchone(),
            (1,),
        )
        con.close()
        self.assertEqual(list((root / "settings-backup").iterdir()), [])

    def test_each_cell_starts_from_the_saved_settings(self):
        root = Path(self.dir.name) / "run"
        root.mkdir()
        plan = {"systems": {"a": {"family": "2x", "db": str(self.db)}}}
        saved = app_settings.save_settings(plan, root)
        first = {"family": "2x", "db": str(self.db), "asr": "asr.x", "enhance": True}
        app_settings.configure(
            {**first, "clean_after_stop": True}, "en", "BlackHole2ch_UID"
        )
        app_settings.reset_settings(saved)
        doc = app_settings.configure(first, "zh")
        self.assertNotIn("cleanAfterStop", doc["features"]["transcribe"])
        self.assertNotIn("audio", doc)
        app_settings.reset_settings(saved)
        doc = app_settings.configure(first, "zh", "BlackHole2ch_UID")
        self.assertEqual(doc["audio"]["devices"], ["BlackHole2ch_UID"])

    def test_a_partial_backup_stops_the_run(self):
        root = Path(self.dir.name) / "run"
        (root / "settings-backup").mkdir(parents=True)
        plan = {"systems": {"a": {"family": "2x", "db": str(self.db)}}}
        saved = app_settings.save_settings(plan, root)
        saved[0][2].write_text('{"general": ')
        with self.assertRaises(SystemExit):
            app_settings.save_settings(plan, root)


class ReuseTest(unittest.TestCase):
    def test_rows_of_another_run_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            cell = Path(d)
            rows = [{"id": "a", "wav": "/x/a.wav", "lang": "en"}]
            system = {"family": "other", "key": "fn", "trigger": "hold"}
            plan = {"settle_s": 3}
            self.assertEqual(run_cells.reuse_problem(cell, rows, system, plan), "")
            run_cells.write_jsonl(cell / "manifest.jsonl", rows)
            run_cells.write_jsonl(
                cell / "cells.jsonl", [{"plan": system, "settle_s": 3}]
            )
            self.assertEqual(run_cells.reuse_problem(cell, rows, system, plan), "")
            other = [{"id": "b", "wav": "/x/b.wav", "lang": "en"}]
            self.assertIn(
                "manifest", run_cells.reuse_problem(cell, other, system, plan)
            )
            self.assertIn(
                "configuration",
                run_cells.reuse_problem(
                    cell, rows, {**system, "key": "right_option"}, plan
                ),
            )
            self.assertIn(
                "configuration",
                run_cells.reuse_problem(cell, rows, system, {"settle_s": 10}),
            )
            self.assertIn(
                "configuration",
                run_cells.reuse_problem(cell, rows, {**system, "settle_s": 0}, plan),
            )


class SettleTest(unittest.TestCase):
    def test_a_system_can_override_the_plan_settle(self):
        plan = {"settle_s": 3}
        self.assertEqual(run_cells.settle_of(plan, {}), 3)
        self.assertEqual(run_cells.settle_of(plan, {"settle_s": 0}), 0)


class FaultTest(unittest.TestCase):
    """run_cell with the apps, the sink and the driver replaced by fakes; the fake
    driver writes a row per segment and exits 2 at the segment set as fault_on."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        self.calls = []
        self.fault_on = None
        self.plan = {
            "driver": "replay-driver",
            "sink_app": "ReplaySink.app",
            "settle_s": 3,
            "systems": {
                "app": {
                    "app": "/Applications/App.app",
                    "family": "other",
                    "key": "right_option",
                    "trigger": "toggle",
                    "presses": 1,
                }
            },
        }
        self.manifest = [
            {"id": f"s{i}", "wav": f"/x/s{i}.wav", "lang": "en"} for i in range(6)
        ]
        fakes = {
            "default_input": lambda driver: run_cells.INPUT,
            "input_uid": lambda driver: "BlackHole2ch_UID",
            "quit_all": lambda plan: self.calls.append("quit"),
            "reset_settings": lambda saved: None,
            "configure": lambda system, block, uid: {},
            "info": lambda app: {
                "CFBundleIdentifier": "app",
                "CFBundleExecutable": "App",
            },
            "sha256": lambda path: "0",
            "run": lambda cmd, check=False: self.calls.append("launch"),
            "start_sink": lambda sink_app, sink_log: self.calls.append("sink") or True,
            "drive": self.drive,
            "LAUNCH_WAIT_S": 0,
        }
        for name, fake in fakes.items():
            patcher = patch.object(run_cells, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def drive(self, plan, system, cell_dir, manifest, out, sink_log):
        self.calls.append(f"drive {manifest.name}")
        finished = run_cells.finished_ids(out)
        with out.open("a") as f:
            for line in manifest.read_text().splitlines():
                segment = json.loads(line)["id"]
                if segment in finished:
                    continue
                fault = segment == self.fault_on
                f.write(json.dumps({"id": segment, "driver_fault": fault}) + "\n")
                if fault:
                    self.fault_on = None
                    return 2
        return 0

    def run_cell(self):
        return run_cells.run_cell(
            self.plan, self.root, self.manifest, "app", "en", None, []
        )

    def test_a_fault_stops_the_cell_and_the_next_start_warms_up_a_fresh_app(self):
        self.fault_on = "s4"
        done, message = self.run_cell()
        self.assertFalse(done)
        self.assertEqual(message, "4/6 segments, stopped at driver exit 2")
        start = ["quit", "launch", "sink", "drive warmup-manifest.jsonl"]
        self.assertEqual(self.calls, start + ["drive manifest.jsonl"])
        self.calls.clear()
        self.assertEqual(self.run_cell(), (True, "6/6 segments"))
        self.assertEqual(self.calls, start + ["drive manifest.jsonl"])
        results = self.root / "app-en/results.jsonl"
        self.assertEqual(
            [json.loads(line)["id"] for line in results.read_text().splitlines()],
            ["s0", "s1", "s2", "s3", "s4", "s4", "s5"],
        )

    def test_a_fault_in_the_warm_up_measures_nothing(self):
        self.fault_on = "s1"
        done, message = self.run_cell()
        self.assertFalse(done)
        self.assertIn("warm-up", message)
        self.assertEqual(
            self.calls, ["quit", "launch", "sink", "drive warmup-manifest.jsonl"]
        )
        self.assertFalse((self.root / "app-en/results.jsonl").exists())


@unittest.skipUnless(SINK_APP.exists(), "run ./build.sh first")
class SinkStartTest(unittest.TestCase):
    """Launches the built ReplaySink.app the way each cell does."""

    def setUp(self):
        # note (luojiaxuan): sun_path holds at most 103 bytes, so the socket lives in a short directory.
        self.dir = tempfile.TemporaryDirectory(dir="/tmp", prefix="rs-")
        self.log = Path(self.dir.name) / "sink.log"
        patcher = patch.object(run_cells, "SOCKET", str(Path(self.dir.name) / "s.sock"))
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        pid = run_cells.sink_pid(self.log)
        if pid is not None:
            kill_and_wait(pid)
        self.dir.cleanup()

    def test_a_started_sink_answers_until_it_crashes(self):
        self.assertTrue(run_cells.start_sink(str(SINK_APP), self.log))
        self.assertTrue(run_cells.sink_ready(self.log))
        kill_and_wait(run_cells.sink_pid(self.log))
        self.assertFalse(run_cells.sink_ready(self.log))


def kill_and_wait(pid: int) -> None:
    """SIGKILL, as a crash: the sink leaves its socket file behind."""
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    raise AssertionError(f"process {pid} did not exit")


if __name__ == "__main__":
    unittest.main()

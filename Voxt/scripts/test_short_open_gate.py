#!/usr/bin/env python3
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
SCRIPT = SCRIPTS / "short_open_gate.py"

GO_STUB = """#!/usr/bin/env bash
set -euo pipefail
out="$VOXTNEW_LATENCY_OUT"
rows="$FAKE_ROWS_DIR/$(basename "$out")"
[[ -f "$rows" ]] || rows="$FAKE_ROWS_DIR/ok.jsonl"
cat "$rows" > "$out"
cat <<'LOG'
latency.go:100: MEASURE latency scenario=cold first_partial_ms=1200 n=3
latency.go:101: MEASURE latency scenario=warm first_partial_ms=1180 n=3
latency.go:102: MEASURE latency scenario=switch first_partial_ms=2400 n=3
LOG
"""


def row(scenario, **overrides):
    base = {
        "scenario": scenario,
        "text": "fixed text",
        "text_sha256": "a" * 64,
        "min_preview_samples": 20000,
        "first_partial_ms": 1200.0,
        "stop_to_final_ms": 900.0,
        "stop_to_insert_ms": 1000.0,
        "stop_to_done_ms": 1100.0,
    }
    base.update(overrides)
    return base


class ShortOpenGateRunnerTests(unittest.TestCase):
    def run_gate(self, build_rows, envs, returncode=0, rounds=3):
        with tempfile.TemporaryDirectory() as tmp:
            build = Path(tmp)
            for attempt, rows in enumerate(build_rows, 1):
                if rows is not None:
                    (build / f"latency-round-{attempt}.jsonl").write_text(
                        "\n".join(json.dumps(r) for r in rows)
                    )
                (build / f"latency-attempt-{attempt}.json").write_text(
                    json.dumps(
                        envs.get(
                            attempt,
                            {"environment_reasons": [], "peak_pressure": "normal"},
                        )
                    )
                )
            (build / "latency-returncode.txt").write_text(str(returncode))
            return subprocess.run(
                [sys.executable, str(SCRIPT), str(build), str(rounds)],
                capture_output=True,
                text=True,
            )

    def pair(self, **bad):
        return [row("cold", **bad), row("warm", **bad)]

    def test_complete_group_prints_medians(self):
        proc = self.run_gate([self.pair(), self.pair(), self.pair()], {})
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(
            json.loads(proc.stdout)["cold_first_partial_ms_median"], 1200.0
        )

    def test_transient_contender_inside_one_attempt_rejects_it(self):
        envs = {
            1: {"environment_reasons": [], "peak_pressure": "normal"},
            2: {
                "environment_reasons": ["contender: qwen3_asr_server"],
                "peak_pressure": "normal",
            },
            3: {"environment_reasons": [], "peak_pressure": "normal"},
        }
        proc = self.run_gate([self.pair(), self.pair(), self.pair()], envs)
        self.assertEqual(proc.returncode, 1)
        self.assertNotIn("median", proc.stdout)
        detail = json.loads(proc.stdout)
        self.assertEqual(detail["attempts"][1]["kept"], False)
        self.assertEqual(detail["attempts"][0]["kept"], True)

    def test_pressure_spike_rejects_its_attempt(self):
        envs = {2: {"environment_reasons": [], "peak_pressure": "warn"}}
        proc = self.run_gate([self.pair(), self.pair(), self.pair()], envs)
        self.assertEqual(proc.returncode, 1)

    def test_missing_attempt_rows_rejects(self):
        proc = self.run_gate([self.pair(), None, self.pair()], {})
        self.assertEqual(proc.returncode, 1)

    def test_failed_process_rejects(self):
        proc = self.run_gate([self.pair(), self.pair(), self.pair()], {}, returncode=1)
        self.assertEqual(proc.returncode, 1)

    def test_text_drift_between_attempts_rejects(self):
        proc = self.run_gate(
            [
                self.pair(),
                [row("cold", text_sha256="b" * 64), row("warm", text_sha256="b" * 64)],
                self.pair(),
            ],
            {},
        )
        self.assertEqual(proc.returncode, 1)

    def test_no_partial_attempt_rejects(self):
        proc = self.run_gate(
            [self.pair(first_partial_ms=None), self.pair(), self.pair()], {}
        )
        self.assertEqual(proc.returncode, 1)


@unittest.skipUnless(sys.platform == "darwin", "mac-latency.sh runs on a Mac")
class MacLatencyRunnerTests(unittest.TestCase):
    """The actual shell runner, driven by a fake go: the gate's own tests
    cannot see that mac-latency.sh must pass the group gate before any
    MEASURE line reaches stdout."""

    def run_runner(self, bad_rounds):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scripts = root / "scripts"
            scripts.mkdir()
            for name in (
                "mac-latency.sh",
                "short_open_gate.py",
                "attempt_env.py",
                "profile_loop.py",
            ):
                shutil.copy(SCRIPTS / name, scripts / name)
            rows_dir = root / "rows"
            rows_dir.mkdir()
            ok = [row("cold"), row("warm")]
            (rows_dir / "ok.jsonl").write_text(
                "\n".join(json.dumps(r) for r in ok) + "\n"
            )
            for attempt, rows in bad_rounds.items():
                (rows_dir / f"latency-round-{attempt}.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in rows) + "\n"
                )
            bin_dir = root / "bin"
            bin_dir.mkdir()
            stubs = {
                "go": GO_STUB,
                "pgrep": "#!/usr/bin/env bash\nexit 1\n",
                "pmset": "#!/usr/bin/env bash\necho \"Now drawing from 'AC Power'\"\n",
                "sysctl": "#!/usr/bin/env bash\necho 1\n",
            }
            for name, content in stubs.items():
                stub = bin_dir / name
                stub.write_text(content)
                stub.chmod(0o755)
            env = dict(os.environ)
            env["PATH"] = f"{bin_dir}:{env['PATH']}"
            env["VOXTNEW_MAIN_SHA"] = "0" * 40
            env["FAKE_ROWS_DIR"] = str(rows_dir)
            return subprocess.run(
                ["bash", str(scripts / "mac-latency.sh"), "accurate", "fast", "3"],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
            )

    def test_no_partial_round_prints_no_median(self):
        bad = [row("cold", first_partial_ms=None), row("warm", first_partial_ms=None)]
        proc = self.run_runner({2: bad})
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertNotIn("MEASURE", proc.stdout)
        self.assertIn("no median", proc.stderr)

    def test_clean_group_prints_medians_after_the_gate(self):
        proc = self.run_runner({})
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("MEASURE", proc.stdout)
        self.assertLess(
            proc.stdout.find('"complete": true'), proc.stdout.find("MEASURE")
        )


if __name__ == "__main__":
    unittest.main()

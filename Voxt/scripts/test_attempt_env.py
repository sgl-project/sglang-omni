#!/usr/bin/env python3
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "attempt_env.py"
AC = "Now drawing from 'AC Power'"


class AttemptEnvTests(unittest.TestCase):
    def run_env(
        self, before_others, before_power, before_pressure, after_others, after_pressure
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binaries = root / "bin"
            binaries.mkdir()
            marker = root / "command-ran"
            stubs = {
                "pgrep": f"""#!{sys.executable}
from pathlib import Path
import sys
text = {after_others!r} if Path({str(marker)!r}).exists() else {before_others!r}
if text:
    print(text)
    sys.exit(0)
sys.exit(1)
""",
                "pmset": f"""#!{sys.executable}
print({before_power!r})
""",
                "sysctl": f"""#!{sys.executable}
from pathlib import Path
print({after_pressure!r} if Path({str(marker)!r}).exists() else {before_pressure!r})
""",
            }
            for name, contents in stubs.items():
                stub = binaries / name
                stub.write_text(contents)
                stub.chmod(0o755)
            environment = dict(os.environ)
            environment["PATH"] = str(binaries) + os.pathsep + environment["PATH"]
            output = root / "env.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    str(output),
                    str(root / "samples.jsonl"),
                    str(root / "latency.log"),
                    sys.executable,
                    "-c",
                    "from pathlib import Path; import sys; Path(sys.argv[1]).touch()",
                    str(marker),
                ],
                capture_output=True,
                text=True,
                env=environment,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            return json.loads(output.read_text())

    def test_clean_attempt_has_no_reasons(self):
        env = self.run_env("", AC, "1", "", "1")
        self.assertEqual(env["environment_reasons"], [])
        self.assertEqual(env["peak_pressure"], "normal")

    def test_field_mapping_keeps_each_argument_in_place(self):
        env = self.run_env(
            "12345 /opt/voxt/qwen3_asr_server --port 1",
            AC,
            "1",
            "67890 /opt/voxt/silero_vad_server --vad",
            "2",
        )
        self.assertIn("qwen3_asr_server", env["samples"][0]["others"])
        self.assertIn("silero_vad_server", env["samples"][-1]["others"])
        self.assertEqual(env["samples"][0]["pressure"], "1")
        self.assertEqual(env["samples"][-1]["pressure"], "2")
        self.assertEqual(env["peak_pressure"], "warn")
        self.assertIn("contenders present before run", env["environment_reasons"])
        self.assertIn("contenders present after run", env["environment_reasons"])
        self.assertNotIn("not on AC power", env["environment_reasons"])

    def test_no_ac_reports_in_both_samples(self):
        env = self.run_env("", "Now drawing from 'Battery Power'", "1", "", "1")
        self.assertIn("not on AC power before run", env["environment_reasons"])
        self.assertIn("not on AC power after run", env["environment_reasons"])

    def test_after_contender_is_a_reason(self):
        env = self.run_env(
            "", AC, "1", "999 /opt/voxt/moss_transcribe_diarize_server --serve", "1"
        )
        self.assertIn("moss_transcribe", env["samples"][-1]["others"])
        self.assertIn("contenders present after run", env["environment_reasons"])


if __name__ == "__main__":
    unittest.main()

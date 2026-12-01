#!/usr/bin/env python3
"""Release gates for the short-open latency rows (review 138 Must 4).

Every kept group must show the native min_preview_samples it ran with
(the actual value, or null with an unavailable_reason; a numeric 0, a
missing field and a missing reason are all invalid) and the distinct
text hashes the kept decision was written against.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profile_loop as loop  # noqa: E402


def row(**overrides) -> dict[str, object]:
    base: dict[str, object] = {
        "scenario": "cold",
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


class MinPreviewGateTests(unittest.TestCase):
    def test_numeric_zero_is_invalid(self):
        self.assertFalse(loop.min_preview_samples_valid(row(min_preview_samples=0)))

    def test_missing_field_is_invalid(self):
        broken = row()
        broken.pop("min_preview_samples")
        self.assertFalse(loop.min_preview_samples_valid(broken))

    def test_null_without_reason_is_invalid(self):
        self.assertFalse(loop.min_preview_samples_valid(row(min_preview_samples=None)))
        self.assertFalse(
            loop.min_preview_samples_valid(
                row(
                    min_preview_samples=None,
                    min_preview_samples_unavailable_reason="  ",
                )
            )
        )

    def test_legal_null_passes(self):
        self.assertTrue(
            loop.min_preview_samples_valid(
                row(
                    min_preview_samples=None,
                    min_preview_samples_unavailable_reason="no native moss_preview_timing event for this model or runtime",
                )
            )
        )

    def test_actual_value_passes(self):
        self.assertTrue(loop.min_preview_samples_valid(row(min_preview_samples=1250)))


class TextHashGateTests(unittest.TestCase):
    def test_rows_gate_requires_hashes(self):
        self.assertFalse(loop.latency_rows_valid([row(text_sha256="")]))
        self.assertTrue(loop.latency_rows_valid([row()]))


class TextGateTests(unittest.TestCase):
    def test_empty_transcript_is_not_evidence(self):
        empty_hash = hashlib.sha256(b"").hexdigest()
        self.assertFalse(
            loop.latency_rows_valid([row(text="", text_sha256=empty_hash)])
        )
        self.assertFalse(loop.latency_rows_valid([row(text="   ")]))
        self.assertTrue(loop.latency_rows_valid([row()]))


class EndpointGateTests(unittest.TestCase):
    def test_zero_final_or_insert_is_not_evidence(self):
        for key in ("stop_to_final_ms", "stop_to_insert_ms"):
            for bad in (0, 0.0, None, True):
                self.assertFalse(loop.latency_rows_valid([row(**{key: bad})]))
        self.assertTrue(loop.latency_rows_valid([row()]))

    def test_null_endpoint_with_reason_is_not_evidence(self):
        rows = [
            row(
                stop_to_final_ms=None,
                stop_to_final_unavailable_reason="no ASR Final was observed after Stop",
            ),
            row(
                stop_to_insert_ms=None,
                stop_to_insert_unavailable_reason="no helper paste was observed after the ASR Final",
            ),
        ]
        for candidate in rows:
            self.assertFalse(loop.latency_rows_valid([candidate]))


class NoPartialBranchKeptTests(unittest.TestCase):
    def test_reported_no_partial_row_is_not_kept(self):
        # The report's no-partial branch wrote its wait as
        # first_partial_ms=60000 with zero Final/insert, empty text and the
        # hash of the empty string. That row is no measurement and cannot
        # be kept, even though the old gate accepted it.
        empty_hash = hashlib.sha256(b"").hexdigest()
        rows = [
            row(
                scenario="cold",
                first_partial_ms=60000.0,
                text="",
                text_sha256=empty_hash,
                stop_to_final_ms=0.0,
                stop_to_insert_ms=0.0,
            ),
            row(
                scenario="warm",
                first_partial_ms=60000.0,
                text="",
                text_sha256=empty_hash,
                stop_to_final_ms=0.0,
                stop_to_insert_ms=0.0,
            ),
        ]
        self.assertFalse(loop.short_open_attempt_kept(0, [], "normal", rows))


class TextHashValueTests(unittest.TestCase):
    def test_null_and_named_strings_are_no_hash(self):
        for bad in (None, "None", "", 0, "z" * 64):
            self.assertEqual(loop.text_hash(row(text_sha256=bad)), "")
        self.assertEqual(loop.text_hash(row()), "a" * 64)

    def test_distinct_hashes_skip_invalid(self):
        rows = [row(text_sha256=None), row(scenario="warm")]
        self.assertEqual(loop.distinct_text_hashes(rows), ["a" * 64])
        self.assertEqual(loop.distinct_text_hashes([row(text_sha256=None)]), [])


class FirstPartialGateTests(unittest.TestCase):
    def test_no_partial_is_not_kept(self):
        rows = [row(), row(scenario="warm", first_partial_ms=None)]
        self.assertFalse(loop.short_open_attempt_kept(0, [], "normal", rows))
        rows[1]["first_partial_ms"] = 60000.0
        self.assertTrue(loop.short_open_attempt_kept(0, [], "normal", rows))

    def test_zero_and_bool_are_not_partials(self):
        self.assertFalse(loop.first_partial_valid(row(first_partial_ms=0)))
        self.assertFalse(loop.first_partial_valid(row(first_partial_ms=True)))
        self.assertTrue(loop.first_partial_valid(row(first_partial_ms=0.4)))

    def test_distinct_hashes_cold_warm_pair(self):
        same = "b" * 64
        rows = [
            row(scenario="cold", text_sha256=same),
            row(scenario="warm", text_sha256=same),
        ]
        self.assertEqual(loop.distinct_text_hashes(rows), [same])
        rows[1]["text_sha256"] = "c" * 64
        self.assertEqual(loop.distinct_text_hashes(rows), sorted({same, "c" * 64}))


class ShortOpenGateTests(unittest.TestCase):
    def observation(self, kept=True, scenario_hashes=None) -> dict[str, object]:
        rows = [
            row(scenario="cold", text_sha256=(scenario_hashes or ["a" * 64])[0]),
            row(
                scenario="warm",
                text_sha256=(scenario_hashes or ["a" * 64, "a" * 64])[-1],
            ),
        ]
        return {"kept": kept, "rows": rows}

    def test_attempt_gates(self):
        rows = self.observation()["rows"]
        self.assertTrue(loop.short_open_attempt_kept(0, [], "normal", rows))
        self.assertFalse(loop.short_open_attempt_kept(1, [], "normal", rows))
        self.assertFalse(loop.short_open_attempt_kept(0, ["load"], "normal", rows))
        self.assertFalse(loop.short_open_attempt_kept(0, [], "warning", rows))
        self.assertFalse(loop.short_open_attempt_kept(0, [], "normal", rows[:1]))
        self.assertFalse(
            loop.short_open_attempt_kept(
                0, [], "normal", [row(scenario="cold"), row(scenario="cold")]
            )
        )

    def test_attempt_rejects_cold_warm_hash_change(self):
        rows = self.observation()["rows"]
        rows[1]["text_sha256"] = "c" * 64
        self.assertEqual(len(loop.distinct_text_hashes(rows)), 2)
        self.assertFalse(loop.short_open_attempt_kept(0, [], "normal", rows))

    def test_group_complete_requires_three_kept_observations(self):
        self.assertFalse(loop.short_open_group_complete([self.observation()]))
        self.assertFalse(
            loop.short_open_group_complete([self.observation() for _ in range(4)])
        )
        complete = [self.observation() for _ in range(3)]
        self.assertTrue(loop.short_open_group_complete(complete))

    def test_group_complete_requires_every_kept(self):
        observations = [self.observation() for _ in range(2)]
        observations.append(self.observation(kept=False))
        # A third invalid attempt stops the group: no medians.
        self.assertFalse(loop.short_open_group_complete(observations))
        self.assertFalse(
            loop.short_open_group_complete(
                observations[:1] + observations[2:] + [self.observation()]
            )
        )

    def test_group_complete_rejects_cold_warm_mismatch(self):
        bad = self.observation()
        bad["rows"][1]["text_sha256"] = "b" * 64
        assert not loop.short_open_attempt_kept(0, [], "normal", bad["rows"])
        assert not loop.short_open_group_complete(
            [bad, self.observation(), self.observation()]
        )

    def test_group_complete_rejects_cross_attempt_drift_and_writes_consistency(self):
        observations = []
        for letter in "abc":
            obs = self.observation(scenario_hashes=[letter * 64, letter * 64])
            self.assertTrue(loop.short_open_attempt_kept(0, [], "normal", obs["rows"]))
            observations.append(obs)
        self.assertFalse(loop.short_open_group_complete(observations))
        consistency = loop.text_consistency(observations)
        self.assertFalse(consistency["shared_text_hash"])
        self.assertEqual(
            consistency["scenarios"]["cold"], ["a" * 64, "b" * 64, "c" * 64]
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "text-consistency.json"
            loop.write_text_consistency(observations, path)
            self.assertEqual(json.loads(path.read_text()), consistency)

    def test_attempt_and_group_reject_null_and_non_string_hashes(self):
        for bad in (None, 123):
            with self.subTest(text_sha256=bad):
                bad_observation = self.observation(scenario_hashes=[bad, bad])
                self.assertFalse(
                    loop.short_open_attempt_kept(
                        0, [], "normal", bad_observation["rows"]
                    )
                )
                self.assertFalse(loop.short_open_group_complete([bad_observation] * 3))

    def test_consistency_rejects_missing_or_malformed_hash(self):
        for bad in (None, 123, "", "None", "z" * 64):
            with self.subTest(text_sha256=bad):
                observations = [
                    {
                        "rows": [
                            row(text_sha256=bad),
                            row(scenario="warm", text_sha256=bad),
                        ]
                    }
                ]
                self.assertFalse(
                    loop.text_consistency(observations)["shared_text_hash"]
                )
                observations[0]["rows"][1]["text_sha256"] = "a" * 64
                self.assertFalse(
                    loop.text_consistency(observations)["shared_text_hash"]
                )

    def test_switch_text_is_separate_from_short_open_consistency(self):
        observations = []
        for _ in range(3):
            obs = self.observation()
            obs["rows"].append(row(scenario="switch", text_sha256="f" * 64))
            observations.append(obs)
        self.assertTrue(loop.short_open_group_complete(observations))
        consistency = loop.text_consistency(observations)
        self.assertTrue(consistency["shared_text_hash"])
        self.assertEqual(consistency["scenarios"]["switch"], ["f" * 64] * 3)

    def test_group_complete_rejects_empty_hash(self):
        bad = self.observation()
        bad["rows"][1]["text_sha256"] = ""
        self.assertFalse(
            loop.short_open_group_complete(
                [bad, self.observation(), self.observation()]
            )
        )


class EnvironmentProbeTests(unittest.TestCase):
    def test_ps_eperm_degrades_rss_to_null_and_preserves_host_environment(self):
        def output(arguments, **kwargs):
            if arguments[0] == "ps":
                raise OSError(1, "Operation not permitted")
            if arguments[:2] == ["/usr/bin/pmset", "-g"]:
                return subprocess.CompletedProcess(
                    args=arguments,
                    returncode=0,
                    stdout=(
                        "Now drawing from 'AC Power'\n"
                        if arguments[2] == "batt"
                        else "No thermal warning\n"
                    ),
                    stderr="",
                )
            if arguments[:2] == ["/usr/sbin/ioreg", "-c"]:
                return subprocess.CompletedProcess(
                    args=arguments,
                    returncode=0,
                    stdout='"HIDIdleTime" = 300000000000\n',
                    stderr="",
                )
            if arguments[:2] == ["/usr/bin/pgrep", "-fl"]:
                return subprocess.CompletedProcess(
                    args=arguments, returncode=0, stdout="", stderr=""
                )
            if arguments[:2] == ["pgrep", "-x"]:
                return subprocess.CompletedProcess(
                    args=arguments, returncode=0, stdout="123\n", stderr=""
                )
            raise AssertionError(arguments)

        with mock.patch("profile_loop.subprocess.run", side_effect=output):
            self.assertIsNone(loop.process_rss_bytes("qwen3_asr_server"))
            detail = loop.process_rss_detail("qwen3_asr_server")
            environment = loop.host_environment()
        self.assertIsNone(detail["value"])
        self.assertIn("Operation not permitted", str(detail["unavailable_reason"]))
        self.assertEqual(environment["power_source"], "AC Power")
        self.assertEqual(environment["idle_seconds"], 300)
        self.assertEqual(environment["contenders"], [])

    def test_rss_detail_distinguishes_missing_process_and_nonzero_exit(self):
        def output(arguments, **kwargs):
            if arguments[:2] == ["pgrep", "-x"]:
                if arguments[2] == "qwen3_asr_server":
                    return subprocess.CompletedProcess(
                        args=arguments, returncode=1, stdout="", stderr=""
                    )
                return subprocess.CompletedProcess(
                    args=arguments, returncode=0, stdout="123\n", stderr=""
                )
            if arguments[0] == "ps":
                return subprocess.CompletedProcess(
                    args=arguments, returncode=1, stdout="", stderr="ps: illegal option"
                )
            raise AssertionError(arguments)

        with mock.patch("profile_loop.subprocess.run", side_effect=output):
            missing = loop.process_rss_detail("qwen3_asr_server")
            failed = loop.process_rss_detail("sensevoice_server")
        self.assertIsNone(missing["value"])
        self.assertIn("no process named", str(missing["unavailable_reason"]))
        self.assertIsNone(failed["value"])
        self.assertIn("ps exited 1", str(failed["unavailable_reason"]))

    def test_rss_detail_reports_value_without_reason(self):
        def output(arguments, **kwargs):
            if arguments[:2] == ["pgrep", "-x"]:
                return subprocess.CompletedProcess(
                    args=arguments, returncode=0, stdout="123\n", stderr=""
                )
            if arguments[0] == "ps":
                return subprocess.CompletedProcess(
                    args=arguments, returncode=0, stdout=" 2048 \n", stderr=""
                )
            raise AssertionError(arguments)

        with mock.patch("profile_loop.subprocess.run", side_effect=output):
            detail = loop.process_rss_detail("sensevoice_server")
        self.assertEqual(detail["value"], 2048 * 1024)
        self.assertIsNone(detail["unavailable_reason"])

    def test_rss_detail_rejects_partial_pid_failure(self):
        def output(arguments, **kwargs):
            if arguments[:2] == ["pgrep", "-x"]:
                return subprocess.CompletedProcess(
                    args=arguments, returncode=0, stdout="123\n456\n", stderr=""
                )
            if arguments == ["ps", "-o", "rss=", "-p", "123"]:
                return subprocess.CompletedProcess(
                    args=arguments, returncode=0, stdout="2048\n", stderr=""
                )
            if arguments == ["ps", "-o", "rss=", "-p", "456"]:
                raise OSError(1, "Operation not permitted")
            raise AssertionError(arguments)

        with mock.patch("profile_loop.subprocess.run", side_effect=output):
            detail = loop.process_rss_detail("sensevoice_server")
        self.assertIsNone(detail["value"])
        self.assertIn("456", str(detail["unavailable_reason"]))
        self.assertIn("Operation not permitted", str(detail["unavailable_reason"]))

    def test_rss_detail_rejects_partial_pid_timeout(self):
        def output(arguments, **kwargs):
            if arguments[:2] == ["pgrep", "-x"]:
                return subprocess.CompletedProcess(
                    args=arguments, returncode=0, stdout="123\n456\n", stderr=""
                )
            if arguments == ["ps", "-o", "rss=", "-p", "123"]:
                return subprocess.CompletedProcess(
                    args=arguments, returncode=0, stdout="2048\n", stderr=""
                )
            if arguments == ["ps", "-o", "rss=", "-p", "456"]:
                raise subprocess.TimeoutExpired(arguments, 5)
            raise AssertionError(arguments)

        with mock.patch("profile_loop.subprocess.run", side_effect=output):
            detail = loop.process_rss_detail("sensevoice_server")
        self.assertIsNone(detail["value"])
        self.assertIn("456", str(detail["unavailable_reason"]))
        self.assertIn("timed out", str(detail["unavailable_reason"]))

    def test_scoped_processes_rejects_partial_rss_failure(self):
        def output(arguments, **kwargs):
            if arguments[:2] == ["pgrep", "-x"]:
                return subprocess.CompletedProcess(
                    args=arguments, returncode=0, stdout="100\n200\n", stderr=""
                )
            if arguments[:2] == ["pgrep", "-fl"]:
                return subprocess.CompletedProcess(
                    args=arguments,
                    returncode=0,
                    stdout=(
                        "100 /omni/bin/sensevoice_server --port 0\n"
                        "200 /omni/bin/sensevoice_server --port 1\n"
                    ),
                    stderr="",
                )
            if arguments[0] == "footprint":
                return subprocess.CompletedProcess(
                    args=arguments,
                    returncode=0,
                    stdout="Footprint: 100 MB\n",
                    stderr="",
                )
            if arguments == ["ps", "-o", "rss=", "-p", "100"]:
                return subprocess.CompletedProcess(
                    args=arguments, returncode=0, stdout="2048\n", stderr=""
                )
            if arguments == ["ps", "-o", "rss=", "-p", "200"]:
                raise OSError(1, "Operation not permitted")
            raise AssertionError(arguments)

        with mock.patch("profile_loop.subprocess.run", side_effect=output):
            scoped = loop.scoped_processes("sensevoice_server", {100, 200}, 999, None)
        self.assertEqual(scoped["footprint_bytes"], 100 * 1024**2)
        self.assertIsNone(scoped["unavailable_reason"])
        self.assertIsNone(scoped["rss_bytes"])
        self.assertIn("200", str(scoped["rss_unavailable_reason"]))

    def test_scoped_processes_without_target_records_null_reasons(self):
        def output(arguments, **kwargs):
            if arguments[:2] == ["pgrep", "-x"]:
                return subprocess.CompletedProcess(
                    args=arguments, returncode=0, stdout="300\n", stderr=""
                )
            raise AssertionError(arguments)

        with mock.patch("profile_loop.subprocess.run", side_effect=output):
            scoped = loop.scoped_processes("sensevoice_server", {999}, 999, None)
        self.assertEqual(scoped["pids"], [])
        self.assertIsNone(scoped["footprint_bytes"])
        self.assertIn("no target process", str(scoped["unavailable_reason"]))
        self.assertIsNone(scoped["rss_bytes"])
        self.assertIn("no target process", str(scoped["rss_unavailable_reason"]))
        self.assertEqual(scoped["outside_count"], 1)

    def test_scoped_processes_without_scope_records_null_reasons(self):
        def output(arguments, **kwargs):
            if arguments[:2] == ["pgrep", "-x"]:
                raise OSError(1, "Operation not permitted")
            raise AssertionError(arguments)

        with mock.patch("profile_loop.subprocess.run", side_effect=output):
            scoped = loop.scoped_processes(
                "sensevoice_server", None, None, "no test process found"
            )
        self.assertEqual(scoped["pids"], [])
        self.assertEqual(scoped["argv"], [])
        self.assertIsNone(scoped["footprint_bytes"])
        self.assertIsNone(scoped["rss_bytes"])
        self.assertIn("no test process found", str(scoped["unavailable_reason"]))
        self.assertIn("no test process found", str(scoped["rss_unavailable_reason"]))
        self.assertIn("Operation not permitted", str(scoped["unavailable_reason"]))

    def test_process_discovery_failure_is_not_process_absence(self):
        def output(arguments, **kwargs):
            if arguments[:2] == ["pgrep", "-x"]:
                return subprocess.CompletedProcess(
                    args=arguments, returncode=2, stdout="", stderr="pgrep failed"
                )
            raise AssertionError(arguments)

        with mock.patch("profile_loop.subprocess.run", side_effect=output):
            detail = loop.process_rss_detail("sensevoice_server")
            scoped = loop.scoped_processes("sensevoice_server", {999}, 999, None)
        self.assertIsNone(detail["value"])
        self.assertIn("pgrep exited 2", str(detail["unavailable_reason"]))
        self.assertNotIn("no process named", str(detail["unavailable_reason"]))
        self.assertIsNone(scoped["footprint_bytes"])
        self.assertIn("pgrep exited 2", str(scoped["unavailable_reason"]))
        self.assertNotIn("no target process", str(scoped["unavailable_reason"]))

    def test_scoped_processes_preserves_memory_when_argv_probe_fails(self):
        for failure in ("eperm", "status"):
            with self.subTest(failure=failure):

                def output(arguments, **kwargs):
                    if arguments[:2] == ["pgrep", "-x"]:
                        return subprocess.CompletedProcess(
                            args=arguments, returncode=0, stdout="100\n", stderr=""
                        )
                    if arguments[:2] == ["pgrep", "-fl"]:
                        if failure == "eperm":
                            raise OSError(1, "Operation not permitted")
                        return subprocess.CompletedProcess(
                            args=arguments, returncode=2, stdout="", stderr="denied"
                        )
                    if arguments[0] == "footprint":
                        return subprocess.CompletedProcess(
                            args=arguments,
                            returncode=0,
                            stdout="Footprint: 100 MB\n",
                            stderr="",
                        )
                    if arguments[0] == "ps":
                        return subprocess.CompletedProcess(
                            args=arguments, returncode=0, stdout="2048\n", stderr=""
                        )
                    raise AssertionError(arguments)

                with mock.patch("profile_loop.subprocess.run", side_effect=output):
                    scoped = loop.scoped_processes(
                        "sensevoice_server", {100}, 999, None
                    )
                self.assertEqual(scoped["footprint_bytes"], 100 * 1024**2)
                self.assertEqual(scoped["rss_bytes"], 2048 * 1024)
                self.assertEqual(scoped["argv"], [])
                self.assertIn("argv", str(scoped["argv_unavailable_reason"]))

    def test_scoped_processes_rejects_partial_footprint_failure(self):
        def output(arguments, **kwargs):
            if arguments[:2] == ["pgrep", "-x"]:
                return subprocess.CompletedProcess(
                    args=arguments, returncode=0, stdout="100\n200\n", stderr=""
                )
            if arguments[:2] == ["pgrep", "-fl"]:
                return subprocess.CompletedProcess(
                    args=arguments, returncode=0, stdout="", stderr=""
                )
            if arguments == ["footprint", "-p", "100"]:
                return subprocess.CompletedProcess(
                    args=arguments,
                    returncode=0,
                    stdout="Footprint: 100 MB\n",
                    stderr="",
                )
            if arguments == ["footprint", "-p", "200"]:
                raise subprocess.TimeoutExpired(arguments, 20)
            if arguments[0] == "ps":
                return subprocess.CompletedProcess(
                    args=arguments, returncode=0, stdout="2048\n", stderr=""
                )
            raise AssertionError(arguments)

        with mock.patch("profile_loop.subprocess.run", side_effect=output):
            scoped = loop.scoped_processes("sensevoice_server", {100, 200}, 999, None)
        self.assertIsNone(scoped["footprint_bytes"])
        self.assertIn("200", str(scoped["unavailable_reason"]))
        self.assertEqual(scoped["rss_bytes"], 2048 * 1024)

    def test_scoped_processes_rejects_failed_footprint_reads(self):
        def output(arguments, **kwargs):
            if arguments[:2] == ["pgrep", "-x"]:
                return subprocess.CompletedProcess(
                    args=arguments, returncode=0, stdout="100\n200\n", stderr=""
                )
            if arguments[:2] == ["pgrep", "-fl"]:
                return subprocess.CompletedProcess(
                    args=arguments, returncode=0, stdout="", stderr=""
                )
            if arguments[0] == "footprint":
                return subprocess.CompletedProcess(
                    args=arguments,
                    returncode=1,
                    stdout="Footprint: 100 MB\n",
                    stderr="denied",
                )
            if arguments[0] == "ps":
                return subprocess.CompletedProcess(
                    args=arguments, returncode=0, stdout="2048\n", stderr=""
                )
            raise AssertionError(arguments)

        with mock.patch("profile_loop.subprocess.run", side_effect=output):
            scoped = loop.scoped_processes("sensevoice_server", {100, 200}, 999, None)
        self.assertIsNone(scoped["footprint_bytes"])
        self.assertIn("footprint", str(scoped["unavailable_reason"]))
        self.assertEqual(scoped["rss_bytes"], 2048 * 1024)
        self.assertIsNone(scoped["rss_unavailable_reason"])


class ShortOpenRunnerTests(unittest.TestCase):
    def run_latency_shell(
        self,
        drift=False,
        rounds=None,
        pressure_after=False,
        fail_before_rows=False,
        contender_after=False,
        contender_during=False,
        no_partial=False,
        contender_command="/tmp/qwen3_asr_server --supervised",
        self_contender_during=False,
    ):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            scripts = root / "scripts"
            scripts.mkdir()
            source = Path(__file__).resolve().parent
            for name in ("mac-latency.sh", "short_open_gate.py", "profile_loop.py"):
                shutil.copy2(source / name, scripts / name)
            optional_monitor = source / "attempt_env.py"
            if optional_monitor.exists():
                shutil.copy2(optional_monitor, scripts / optional_monitor.name)
            binaries = root / "bin"
            binaries.mkdir()

            def command(name, contents):
                path = binaries / name
                path.write_text(contents, encoding="utf-8")
                path.chmod(0o755)

            command("uname", "#!/bin/sh\nprintf 'Darwin\\n'\n")
            command("pmset", "#!/bin/sh\nprintf \"Now drawing from 'AC Power'\\n\"\n")
            command(
                "pgrep",
                """#!/usr/bin/env python3
import os
import re
import sys
from pathlib import Path

active = Path("build/fake-contender-active").exists() or (
    Path("build/latency.log").exists()
    and os.environ.get("LATENCY_FAKE_CONTENDER_AFTER") == "1"
)
contender = os.environ["LATENCY_FAKE_CONTENDER_COMMAND"]
if active and re.search(sys.argv[-1], contender):
    print(f"123 {contender}")
    Path("build/fake-contender-sampled").touch()
    sys.exit(0)
sys.exit(1)
""",
            )
            command(
                "ps",
                """#!/usr/bin/env python3
from pathlib import Path

go_pid = Path("build/fake-go.pid")
if go_pid.exists():
    print(f"123 {go_pid.read_text().strip()}")
""",
            )
            command(
                "sysctl",
                "#!/bin/sh\nif [ -f build/latency.log ] && [ \"${LATENCY_FAKE_PRESSURE_AFTER:-0}\" = 2 ]; then printf '2\\n'; else printf '1\\n'; fi\n",
            )
            command(
                "go",
                """#!/usr/bin/env python3
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("LATENCY_FAKE_FAIL_BEFORE_ROWS") == "1":
    print("panic: fake latency setup failed", file=sys.stderr)
    sys.exit(1)

rounds = int(os.environ["VOXTNEW_LATENCY_ROUNDS"])
first_attempt = int(os.environ.get("VOXTNEW_LATENCY_ATTEMPT", "1"))
rows = []
for attempt in range(first_attempt, first_attempt + rounds):
    contender_during = (
        os.environ.get("LATENCY_FAKE_CONTENDER_DURING") == "1"
        or os.environ.get("LATENCY_FAKE_SELF_CONTENDER_DURING") == "1"
    )
    if contender_during and attempt == 2:
        contender = Path("build/fake-contender-active")
        if os.environ.get("LATENCY_FAKE_SELF_CONTENDER_DURING") == "1":
            Path("build/fake-go.pid").write_text(str(os.getpid()), encoding="utf-8")
        contender.touch()
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if Path("build/fake-contender-sampled").exists():
                break
            time.sleep(0.01)
        contender.unlink()
    for scenario in ("cold", "warm", "switch"):
        text_hash = "z" * 64 if scenario == "switch" else "a" * 64
        if os.environ.get("LATENCY_FAKE_DRIFT") == "1" and attempt == 2 and scenario == "warm":
            text_hash = "b" * 64
        rows.append({
            "attempt": attempt,
            "round": attempt,
            "scenario": scenario,
            "text": "fixed text",
            "text_sha256": text_hash,
            "min_preview_samples": 20000,
            "first_partial_ms": (
                None
                if os.environ.get("LATENCY_FAKE_NO_PARTIAL") == "1" and attempt == 2
                else 1200.0
            ),
            "stop_to_final_ms": 900.0,
            "stop_to_insert_ms": 1000.0,
            "stop_to_done_ms": 1100.0,
        })
Path(os.environ["VOXTNEW_LATENCY_OUT"]).write_text(
    "".join(json.dumps(row) + "\\n" for row in rows), encoding="utf-8"
)
print("    mac_e2e_latency_test.go:257: MEASURE latency cold n=3 valid")
""",
            )
            environment = os.environ.copy()
            environment["PATH"] = str(binaries) + os.pathsep + environment["PATH"]
            environment["VOXTNEW_MAIN_SHA"] = "test-source-sha"
            environment["VOXTNEW_HUB"] = str(root / "empty-hub")
            environment["LATENCY_FAKE_DRIFT"] = "1" if drift else "0"
            environment["LATENCY_FAKE_PRESSURE_AFTER"] = "2" if pressure_after else "1"
            environment["LATENCY_FAKE_FAIL_BEFORE_ROWS"] = (
                "1" if fail_before_rows else "0"
            )
            environment["LATENCY_FAKE_CONTENDER_AFTER"] = (
                "1" if contender_after else "0"
            )
            environment["LATENCY_FAKE_CONTENDER_DURING"] = (
                "1" if contender_during else "0"
            )
            environment["LATENCY_FAKE_NO_PARTIAL"] = "1" if no_partial else "0"
            environment["LATENCY_FAKE_CONTENDER_COMMAND"] = contender_command
            environment["LATENCY_FAKE_SELF_CONTENDER_DURING"] = (
                "1" if self_contender_during else "0"
            )
            arguments = [str(scripts / "mac-latency.sh"), "accurate", "fast"]
            if rounds is not None:
                arguments.append(str(rounds))
            process = subprocess.run(
                arguments,
                cwd=root,
                env=environment,
                capture_output=True,
                text=True,
            )
            attempt_path = root / "build" / "latency-attempt-2.jsonl"
            environment_path = root / "build" / "latency-attempt-2.json"
            observations_path = root / "build" / "short-open-observations.json"
            consistency_path = root / "build" / "text-consistency.json"
            return {
                "process": process,
                "attempt": attempt_path.read_text() if attempt_path.exists() else None,
                "environment": (
                    environment_path.read_text() if environment_path.exists() else None
                ),
                "observations": (
                    observations_path.read_text()
                    if observations_path.exists()
                    else None
                ),
                "consistency": (
                    consistency_path.read_text() if consistency_path.exists() else None
                ),
            }

    def test_shell_emits_go_summary_and_attempt_evidence_for_complete_group(self):
        result = self.run_latency_shell()
        self.assertEqual(
            result["process"].returncode,
            0,
            result["process"].stdout + result["process"].stderr,
        )
        self.assertIn("MEASURE latency", result["process"].stdout)
        self.assertLess(
            result["process"].stdout.find('"complete": true'),
            result["process"].stdout.find("MEASURE latency"),
        )
        self.assertIsNotNone(result["attempt"])
        self.assertEqual(len(result["attempt"].splitlines()), 3)
        observations = json.loads(result["observations"])
        self.assertEqual(len(observations), 3)
        self.assertTrue(all(observation["kept"] for observation in observations))
        self.assertIsNotNone(result["consistency"])
        consistency = json.loads(result["consistency"])
        self.assertTrue(consistency["shared_text_hash"])
        self.assertEqual(consistency["scenarios"]["cold"], ["a" * 64] * 3)
        self.assertEqual(consistency["scenarios"]["warm"], ["a" * 64] * 3)

    def test_shell_rejects_no_partial_without_measure(self):
        result = self.run_latency_shell(no_partial=True)
        self.assertEqual(result["process"].returncode, 1)
        self.assertNotIn("MEASURE latency", result["process"].stdout)
        self.assertIn('"complete": false', result["process"].stdout)
        observations = json.loads(result["observations"])
        self.assertFalse(observations[1]["kept"])

    def test_shell_rejects_invalid_attempt_without_measure_and_keeps_evidence(self):
        result = self.run_latency_shell(drift=True)
        self.assertEqual(result["process"].returncode, 1)
        self.assertNotIn("MEASURE latency", result["process"].stdout)
        self.assertIn('"complete": false', result["process"].stdout)
        self.assertIsNotNone(result["attempt"])
        observations = json.loads(result["observations"])
        self.assertFalse(observations[1]["kept"])
        self.assertIsNotNone(result["consistency"])
        consistency = json.loads(result["consistency"])
        self.assertFalse(consistency["shared_text_hash"])
        self.assertEqual(
            consistency["scenarios"]["warm"], ["a" * 64, "b" * 64, "a" * 64]
        )

    def test_shell_rejects_pressure_that_rises_during_the_run(self):
        result = self.run_latency_shell(pressure_after=True)
        self.assertEqual(result["process"].returncode, 1)
        self.assertNotIn("MEASURE latency", result["process"].stdout)
        observations = json.loads(result["observations"])
        self.assertEqual(observations[0]["peak_memory_pressure"], "warn")

    def test_shell_rejects_contender_that_appears_during_the_run(self):
        result = self.run_latency_shell(contender_after=True)
        self.assertEqual(result["process"].returncode, 1)
        self.assertNotIn("MEASURE latency", result["process"].stdout)
        observations = json.loads(result["observations"])
        self.assertIn(
            "contenders present after run",
            observations[0]["environment_invalid_reason"],
        )

    def test_shell_rejects_contender_that_exits_before_the_after_check(self):
        result = self.run_latency_shell(contender_during=True)
        self.assertEqual(result["process"].returncode, 1)
        self.assertNotIn("MEASURE latency", result["process"].stdout)
        observations = json.loads(result["observations"])
        self.assertTrue(observations[0]["kept"])
        self.assertFalse(observations[1]["kept"])
        self.assertTrue(observations[2]["kept"])
        self.assertIn(
            "contenders present during run",
            observations[1]["environment_invalid_reason"],
        )
        environment = json.loads(result["environment"])
        self.assertEqual(
            [sample["phase"] for sample in environment["samples"][:2]],
            ["before", "during"],
        )
        self.assertEqual(environment["samples"][-1]["phase"], "after")

    def test_shell_ignores_a_model_server_descended_from_the_go_command(self):
        result = self.run_latency_shell(self_contender_during=True)
        self.assertEqual(
            result["process"].returncode,
            0,
            result["process"].stdout + result["process"].stderr,
        )
        self.assertIn("MEASURE latency", result["process"].stdout)
        observations = json.loads(result["observations"])
        self.assertTrue(all(observation["kept"] for observation in observations))
        environment = json.loads(result["environment"])
        self.assertFalse(any(sample["others"] for sample in environment["samples"]))

    def test_shell_rejects_an_external_server_from_another_supported_family(self):
        result = self.run_latency_shell(
            contender_during=True,
            contender_command="/tmp/moss_transcribe_diarize_server --supervised",
        )
        self.assertEqual(result["process"].returncode, 1)
        self.assertNotIn("MEASURE latency", result["process"].stdout)
        observations = json.loads(result["observations"])
        self.assertFalse(observations[1]["kept"])
        self.assertIn(
            "contenders present during run",
            observations[1]["environment_invalid_reason"],
        )

    def test_shell_preserves_empty_evidence_and_log_when_go_fails(self):
        result = self.run_latency_shell(fail_before_rows=True)
        output = result["process"].stdout + result["process"].stderr
        self.assertEqual(result["process"].returncode, 1)
        self.assertIn("panic: fake latency setup failed", output)
        self.assertIn('"complete": false', output)
        self.assertNotIn("Traceback", output)
        self.assertNotIn("FileNotFoundError", output)
        self.assertNotIn("MEASURE latency", output)
        self.assertEqual(result["attempt"], "")
        observations = json.loads(result["observations"])
        self.assertEqual(len(observations), 3)
        for observation in observations:
            self.assertEqual(observation["returncode"], 1)
            self.assertFalse(observation["kept"])
            self.assertEqual(observation["rows"], [])

    def test_shell_rejects_non_three_rounds(self):
        result = self.run_latency_shell(rounds=1)
        self.assertEqual(result["process"].returncode, 2)
        self.assertIn("ROUNDS must be 3", result["process"].stderr)


if __name__ == "__main__":
    unittest.main()

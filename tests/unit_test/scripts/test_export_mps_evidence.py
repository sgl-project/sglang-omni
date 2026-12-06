"""Regression coverage for the public MPS evidence boundary."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[3] / ".github/scripts/export_mps_evidence.py"
SPEC = importlib.util.spec_from_file_location("export_mps_evidence", SCRIPT)
evidence = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evidence)

UUID = "12345678-1234-1234-1234-123456789abc"


class ExportEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.source = Path(self.temp.name) / "source"
        self.output = Path(self.temp.name) / "output"
        self.source.mkdir()
        self.output.mkdir()

    def test_uuid_formats_and_legacy_mig_path(self):
        values = [UUID, "GPU-" + UUID, "MIG-" + UUID, "MIG-GPU-" + UUID + "/1/2"]
        (self.source / "metrics.json").write_text(json.dumps(values + values))
        evidence.export(self.source, self.output, ["*.json"])
        result = json.loads((self.output / "metrics.json").read_text())
        self.assertEqual(result[:4], ["device-1", "device-2", "device-3", "device-4"])
        self.assertEqual(result[:4], result[4:])
        self.assertNotIn("/1/2", str(result))

    def test_pid_and_port_fields_nested_and_plural(self):
        value = {"index": 0, "role": "worker", "pid": 12345, "pgid": 12345,
                 "live_pids": [12345, 23456], "replicas": [{"port": 18801}],
                 "occupied_ports": [18801], "ports_released": False, "latency_ms": 25}
        (self.source / "metrics.json").write_text(json.dumps(value))
        evidence.export(self.source, self.output, ["*.json"])
        result = json.loads((self.output / "metrics.json").read_text())
        self.assertEqual(result["pid"], "proc-1")
        self.assertEqual(result["pgid"], "proc-1")
        self.assertEqual(result["live_pids"], ["proc-1", "proc-2"])
        self.assertEqual(result["replicas"][0]["port"], "port-1")
        self.assertEqual(result["occupied_ports"], ["port-1"])
        self.assertEqual(result["latency_ms"], 25)
        self.assertFalse(result["ports_released"])
        self.assertEqual(result["role"], "worker")
        self.assertEqual(result["index"], 0)

    def test_jsonl_strings_and_filenames(self):
        value = {"detail": "pid=12345 port=18801 http://127.0.0.1:18801 /proc/12345"}
        (self.source / (UUID + ".jsonl")).write_text(json.dumps(value) + "\n")
        evidence.export(self.source, self.output, ["*.jsonl"])
        output = self.output / "device-1.jsonl"
        detail = json.loads(output.read_text())["detail"]
        self.assertNotIn("12345", detail)
        self.assertNotIn("18801", detail)
        self.assertIn("proc-1", detail)
        self.assertIn("port-1", detail)

    def test_junit_keeps_outcomes_without_captured_output(self):
        (self.source / "junit.xml").write_text(
            '<testsuites><testsuite tests="1" hostname="private-host">'
            '<properties><property name="pid" value="12345"/></properties>'
            '<testcase name="worker" time="1.2"><failure message="pid=12345">'
            'traceback on port 18801</failure><system-out>secret output</system-out>'
            '</testcase></testsuite></testsuites>'
        )
        evidence.export(self.source, self.output, ["junit.xml"])
        result = (self.output / "junit.xml").read_text()
        self.assertIn("<failure", result)
        self.assertIn('time="1.2"', result)
        for private in ["12345", "18801", "private-host", "secret output", "traceback"]:
            self.assertNotIn(private, result)

    def test_residual_identifiers_fail_closed(self):
        for value in ["GPU-unrecognized-format", "MIG-unrecognized-format",
                      "12345678-1234-incomplete"]:
            with self.subTest(value=value):
                (self.output / "metrics.json").write_text(json.dumps(value))
                with self.assertRaisesRegex(ValueError, "identifier remains"):
                    evidence.validate_export(self.output)

    def test_residual_identifier_in_filename_fails(self):
        (self.output / "GPU-unknown.json").write_text("{}")
        with self.assertRaises(ValueError):
            evidence.validate_export(self.output)

    def test_source_unchanged_symlinks_skipped_and_patterns_deduplicated(self):
        original = json.dumps({"device": UUID})
        (self.source / "metrics.json").write_text(original)
        (self.source / "link.json").symlink_to(self.source / "metrics.json")
        evidence.export(self.source, self.output, ["*.json", "*.json"])
        self.assertEqual((self.source / "metrics.json").read_text(), original)
        self.assertFalse((self.output / "link.json").exists())
        self.assertEqual(len(list(self.output.iterdir())), 1)

    def test_unknown_text_formats_fail_closed(self):
        (self.source / "raw.log").write_text("unlabelled process identifiers")
        with self.assertRaisesRegex(ValueError, "Unsupported evidence"):
            evidence.export(self.source, self.output, ["*.log"])


if __name__ == "__main__":
    unittest.main()

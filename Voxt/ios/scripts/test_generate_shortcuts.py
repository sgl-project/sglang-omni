#!/usr/bin/env python3
"""Behavior checks for generating Shortcuts when iCloud signing is unavailable."""

import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("generate-shortcuts.py")


class GenerateShortcutsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="voxt-shortcuts-test-")
        self.root = Path(self.tmp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        fake = self.bin / "shortcuts"
        fake.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "sys.stderr.write('In order to do this, you must be signed into iCloud.\\n')\n"
            "sys.exit(2)\n"
        )
        fake.chmod(0o755)
        self.env = dict(
            os.environ, PATH=str(self.bin) + os.pathsep + os.environ["PATH"]
        )

    def tearDown(self):
        self.tmp.cleanup()

    def run_generator(self, out, *extra):
        return subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--bundle-id",
                "dev.example.voxt",
                "--team-id",
                "TEAM123456",
                "--output-dir",
                str(out),
                *extra,
            ],
            env=self.env,
            capture_output=True,
            text=True,
            timeout=15,
        )

    def test_unsigned_fallback_when_icloud_signing_unavailable(self):
        out = self.root / "fallback"
        result = self.run_generator(out)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("signed into iCloud", result.stdout)
        expected = {
            f"{template}.{locale}.shortcut"
            for template in (
                "daily_digest",
                "morning_memory_brief",
                "weekly_mcp_rollup",
                "voice_to_custom_mcp",
                "meeting_focus_autopilot",
            )
            for locale in ("en", "zh-Hans")
        }
        self.assertEqual({p.name for p in out.glob("*.shortcut")}, expected)
        for path in out.glob("*.shortcut"):
            self.assertGreater(path.stat().st_size, 0)
            with path.open("rb") as stream:
                self.assertIsInstance(plistlib.load(stream), dict)
        self.assertTrue((out / ".stamp").is_file())

    def test_require_sign_still_fails(self):
        out = self.root / "required"
        result = self.run_generator(out, "--require-sign")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("signed into iCloud", result.stderr)
        self.assertFalse((out / ".stamp").exists())

    def test_release_configuration_fails_when_signing_is_unavailable(self):
        project = Path(__file__).parents[1] / "App/project.yml"
        text = project.read_text()
        start = text.index("      - name: Generate Apple Shortcuts templates\n")
        end = text.index("      - name: Build the Go core\n", start)
        script = textwrap.dedent(
            text[start:end]
            .split("        script: |\n", 1)[1]
            .split("        basedOnDependencyAnalysis: false", 1)[0]
        )
        app = self.root / "project/App"
        scripts = self.root / "project/scripts"
        app.mkdir(parents=True)
        scripts.mkdir()
        shutil.copy2(SCRIPT, scripts / "generate-shortcuts.py")
        env = dict(
            self.env,
            SRCROOT=str(app),
            PRODUCT_BUNDLE_IDENTIFIER="dev.example.voxt",
            DEVELOPMENT_TEAM="TEAM123456",
            CONFIGURATION="Release",
        )
        release = subprocess.run(
            ["/bin/sh", "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertNotEqual(release.returncode, 0)
        self.assertIn("signed into iCloud", release.stderr)
        env["CONFIGURATION"] = "Debug"
        debug = subprocess.run(
            ["/bin/sh", "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(debug.returncode, 0, debug.stderr)


if __name__ == "__main__":
    unittest.main()

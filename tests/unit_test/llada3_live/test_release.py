"""Offline checks for release boundaries, using temporary fixtures."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_release import check_text, files, verify_source


class ReleaseTests(unittest.TestCase):
    def test_reject_local_files(self):
        for name in (
            "config/local.env",
            "config/responses_backend.json",
            "results/example.json",
            "scripts/example.key",
            "web/call.wav",
        ):
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                path = Path(tmp) / name
                path.parent.mkdir(parents=True)
                path.write_text("test")
                with self.assertRaisesRegex(
                    ValueError, "Unexpected file|Local configuration"
                ):
                    verify_source(Path(tmp))

    def test_symbolic_link(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "link").symlink_to(root)
            with self.assertRaises(ValueError):
                list(files(root))

    def test_private_metadata(self):
        for text in (
            "/" + "home/user/checkpoint",
            "sk-" + "x" * 32,
            "unexpected\0binary",
        ):
            with self.assertRaises(ValueError):
                check_text(text, "metadata")


if __name__ == "__main__":
    unittest.main()

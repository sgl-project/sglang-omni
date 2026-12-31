"""Release names for the Windows side-by-side installer."""

import json
import runpy
import subprocess
import tempfile
import unittest
from pathlib import Path

package = runpy.run_path(str(Path(__file__).with_name("package-preview.py")))
release_tag = package["release_tag"]
TAG = "voxt-win-preview-v2.2.1-beta.20261231"


class PreviewReleaseTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.checkout = Path(temporary.name)

    def test_beta_keeps_the_preview_identity(self) -> None:
        for suffix in ("", ".1", ".2", ".10", ".23", ".24", ".100"):
            tag = TAG + suffix
            env = {"GITHUB_REF": "refs/tags/" + tag, "GITHUB_REF_NAME": tag}
            self.assertEqual(release_tag([tag], {}, self.checkout), tag)
            self.assertEqual(release_tag([], env, self.checkout), tag)
            self.assertEqual(
                release_tag([], {"CI_COMMIT_TAG": tag}, self.checkout), tag
            )
            config = package["config"](tag.removeprefix("voxt-win-preview-v"))
            self.assertEqual(config["version"], "2.2.1-beta.20261231" + suffix)
            self.assertEqual(config["identifier"], "dev.hehehai.voxtnew.localpreview")
            self.assertEqual(config["urlSchemes"], ["voxtpreview"])
            self.assertNotIn("updates", config)

    def test_missing_malformed_or_conflicting_tags_stop_the_build(self) -> None:
        for tag in (
            "",
            "voxt-win-preview-v2.2.1",
            "voxt-v2.2.1-beta.20261231",
            "voxt-win-preview-v2.2.1-preview.725.3",
            "voxt-win-preview-v65536.0.0-beta.20261231",
            "voxt-win-preview-v2.02.1-beta.20261231",
            "voxt-win-preview-v2.2.1-beta.20260229",
            "voxt-win-v2.2.1-beta.20261231.1",
            TAG + ".0",
            TAG + ".00",
            TAG + ".03",
            TAG + ".1.2",
            TAG + ".1000000000",
            TAG + ".03.exe",
            TAG + "\n",
        ):
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                release_tag([tag], {}, self.checkout)
        for environment in (
            {},
            {"GITHUB_REF": "refs/heads/" + TAG},
            {"GITHUB_REF_TYPE": "tag", "GITHUB_REF": "refs/heads/main"},
            {"GITHUB_REF": "refs/tags/" + TAG, "GITHUB_REF_NAME": TAG + ".4"},
        ):
            with self.subTest(environment=environment), self.assertRaises(ValueError):
                release_tag([], environment, self.checkout)
        with self.assertRaises(ValueError):
            release_tag([TAG], {"CI_COMMIT_TAG": TAG + ".1"}, self.checkout)

    def test_daily_sequence_counts_old_preview_and_ignores_regular_beta(self):
        next_tag = package["next_tag"]
        self.assertEqual(next_tag("2.2.1", "20261231", []), TAG + ".1")
        other = "voxt-win-v2.2.1-beta.20261231.796"
        self.assertEqual(
            next_tag("2.2.1", "20261231", [TAG + ".10", TAG + ".9", other]),
            TAG + ".11",
        )
        first = TAG.replace("20261231", "20270101")
        self.assertEqual(next_tag("2.2.1", "20270101", [TAG + ".24"]), first)
        self.assertEqual(next_tag("2.2.1", "20270101", [first]), first + ".1")
        with self.assertRaises(ValueError):
            next_tag("2.2.1", "20261231", [TAG + ".04"])

    def test_changed_installer_commit_or_checksum_stops_publication(self):
        tag = TAG + ".1"
        exe = self.checkout / f"{tag}.exe"
        exe.write_bytes(b"test")
        digest = package["sha"](exe)
        revision = "1" * 40
        receipt = dict(tag=tag, commit=revision, size=4, sha256=digest)
        (self.checkout / f"{tag}.build.json").write_text(json.dumps(receipt), "utf-8")
        checksum = self.checkout / f"{tag}.exe.sha256"
        checksum.write_bytes(f"{digest}  {exe.name}\n".encode())
        check = package["verify_candidate"]
        check(self.checkout, tag, revision)
        with self.assertRaises(ValueError):
            check(self.checkout, tag, "0" * 40)
        exe.write_bytes(b"TEST")
        with self.assertRaises(ValueError):
            check(self.checkout, tag, revision)
        exe.write_bytes(b"test")
        checksum.write_bytes(f"{digest}  old.exe\n".encode())
        with self.assertRaises(ValueError):
            check(self.checkout, tag, revision)

    def test_only_one_matching_tag_on_head(self) -> None:
        def git(*arguments: str) -> None:
            subprocess.run(
                [
                    "git",
                    "-c",
                    "user.name=Preview",
                    "-c",
                    "user.email=test@example.invalid",
                    *arguments,
                ],
                cwd=self.checkout,
                check=True,
            )

        git("init", "-q")
        git("commit", "-qm", "fixture", "--allow-empty")
        git("tag", "voxt-v2.2.1")
        git("tag", "-a", TAG, "-m", "Windows")
        git("tag", "voxt-win-v2.2.1-beta.20261231.1")
        self.assertEqual(release_tag([], {}, self.checkout), TAG)
        source = package["source_revision"]
        self.assertEqual(len(source(self.checkout, TAG, {})), 40)
        with self.assertRaises(ValueError):
            source(self.checkout, TAG, {"GITHUB_SHA": "0" * 40})
        with self.assertRaises(ValueError):
            release_tag([TAG + ".1"], {}, self.checkout)
        git("tag", TAG + ".3")
        with self.assertRaises(ValueError):
            release_tag([TAG], {}, self.checkout)
        git("commit", "-qm", "later", "--allow-empty")
        with self.assertRaises(ValueError):
            source(self.checkout, TAG, {})
        (self.checkout / "dirty").touch()
        with self.assertRaises(ValueError):
            source(self.checkout, TAG + ".4", {})
        with self.assertRaises(ValueError):
            release_tag([], {}, self.checkout)


if __name__ == "__main__":
    unittest.main()

"""Release names for the Windows side-by-side installer."""

import runpy
import subprocess
import tempfile
import unittest
from pathlib import Path

package = runpy.run_path(str(Path(__file__).with_name("package-preview.py")))
release_tag = package["release_tag"]
TAG = "voxt-win-v2.2.1-beta.20261231"


class PreviewReleaseTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.checkout = Path(temporary.name)

    def test_beta_keeps_the_preview_identity(self) -> None:
        for suffix in ("", ".00", ".03", ".23"):
            tag = TAG + suffix
            env = {"GITHUB_REF": "refs/tags/" + tag, "GITHUB_REF_NAME": tag}
            self.assertEqual(release_tag([tag], {}, self.checkout), tag)
            self.assertEqual(release_tag([], env, self.checkout), tag)
            self.assertEqual(
                release_tag([], {"CI_COMMIT_TAG": tag}, self.checkout), tag
            )
            config = package["config"](tag.removeprefix("voxt-win-v"))
            self.assertEqual(config["version"], "2.2.1-beta.20261231" + suffix)
            self.assertEqual(config["identifier"], "dev.hehehai.voxtnew.localpreview")
            self.assertEqual(config["urlSchemes"], ["voxtpreview"])
            self.assertNotIn("updates", config)

    def test_missing_malformed_or_conflicting_tags_stop_the_build(self) -> None:
        for tag in (
            "",
            "voxt-win-v2.2.1",
            "voxt-v2.2.1-beta.20261231",
            "voxt-win-v2.2.1-preview.725.3",
            "voxt-win-v65536.0.0-beta.20261231",
            "voxt-win-v2.02.1-beta.20261231",
            "voxt-win-v2.2.1-beta.20260229",
            TAG + ".3",
            TAG + ".24",
            TAG + ".03.exe",
            TAG + "\n",
        ):
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                release_tag([tag], {}, self.checkout)
        for environment in (
            {},
            {"GITHUB_REF": "refs/heads/" + TAG},
            {"GITHUB_REF_TYPE": "tag", "GITHUB_REF": "refs/heads/main"},
            {"GITHUB_REF": "refs/tags/" + TAG, "GITHUB_REF_NAME": TAG + ".04"},
        ):
            with self.subTest(environment=environment), self.assertRaises(ValueError):
                release_tag([], environment, self.checkout)
        with self.assertRaises(ValueError):
            release_tag([TAG], {"CI_COMMIT_TAG": TAG + ".01"}, self.checkout)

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
        self.assertEqual(release_tag([], {}, self.checkout), TAG)
        with self.assertRaises(ValueError):
            release_tag([TAG + ".01"], {}, self.checkout)
        git("tag", TAG + ".03")
        with self.assertRaises(ValueError):
            release_tag([TAG], {}, self.checkout)
        git("commit", "-qm", "later", "--allow-empty")
        with self.assertRaises(ValueError):
            release_tag([], {}, self.checkout)


if __name__ == "__main__":
    unittest.main()

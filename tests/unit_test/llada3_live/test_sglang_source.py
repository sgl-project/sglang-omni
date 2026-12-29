"""Offline checks for the streaming engine distribution. No GPU or download."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_sglang as source  # noqa: E402


class SourceTests(unittest.TestCase):
    def test_overlay_and_launch_modes(self):
        paths = {p.relative_to(source.OVERLAY).as_posix() for p in source.inputs()}
        for module in (
            "srt/models/llada_live",
            "srt/layers/llada_live_audio",
            "srt/multimodal/processors/llada_live",
            "srt/speculative/clover_worker",
            "srt/speculative/clover_graph",
            "kernels/ops/attention/llada_hybrid_bidir_kda",
        ):
            self.assertIn(f"python/sglang/{module}.py", paths)
        for mode in (None, "self-spec", "ar"):
            cmd = ["bash", source.OVERLAY / "examples/llada_live/serve_clover.sh"]
            if mode:
                cmd.append(mode)
            env = dict(os.environ, LLADA_LIVE_DRY_RUN="1", LLADA_LIVE_MODEL_PATH="/model")
            launch = subprocess.check_output(cmd, env=env, text=True)
            self.assertIn("sglang.launch_server", launch)
            self.assertEqual(
                "--speculative-algorithm CLOVER" in launch, mode == "self-spec"
            )

    def test_example_modes(self):
        for profile, expected in (("", "ar"), ("selfspec", "self-spec")):
            cmd = "source config/local.env.example; "
            if profile:
                cmd += "source config/selfspec.env.example; "
            cmd += (
                'echo "$DUPLEX_LLADA_LIVE_ENGINE $DUPLEX_CLOVER_MODE $DUPLEX_CLOVER_SAMPLING '
                "$DUPLEX_CLOVER_BATCH_SIZE $DUPLEX_TTS_SLOTS_PER_WORKER "
                '$DUPLEX_PLAYBACK_LEAD_MS $DUPLEX_LLADA_LIVE_DELEGATION $DUPLEX_RECORDING_MODE"; '
                'test "$DUPLEX_TALKER_PYTHON" = "$PWD/runtime/sglang/bin/python"; test "$DUPLEX_MTP_RUNTIME" = sglang; '
                'test "$DUPLEX_TALKER_SPEAKER" = llada_female'
            )
            actual = subprocess.check_output(
                ["bash", "-eu", "-c", cmd],
                cwd=source.ROOT,
                env={"PATH": os.environ["PATH"]},
                text=True,
            )
            self.assertEqual(actual.strip(), f"sglang {expected} greedy 4 8 400 0 off")

    def check_launch_profiles(self, target):
        # Use an isolated config so a developer's local.env cannot change the run.
        app = target.parent / "app"
        (app / "scripts").mkdir(parents=True)
        (app / "config").mkdir()
        (app / "runtime").mkdir()
        (app / "runtime/sglang-selfspec").symlink_to(target)
        launcher = app / "scripts/start_selfspec_engine.sh"
        shutil.copy(source.ROOT / "scripts" / launcher.name, launcher)
        (app / "scripts/prepare_sglang.py").symlink_to(
            source.ROOT / "scripts/prepare_sglang.py"
        )
        template = (source.ROOT / "config/local.env.example").read_text()
        for mode, sampling in (
            ("ar", "greedy"),
            ("self-spec", "greedy"),
            ("self-spec", "rejection"),
            ("ar", "rejection"),
        ):
            config = template.replace("MODE=ar ", f"MODE={mode} ").replace(
                "SAMPLING=greedy", f"SAMPLING={sampling}"
            )
            (app / "config/local.env").write_text(config)
            result = subprocess.run(
                ["bash", launcher],
                env={"PATH": os.environ["PATH"], "LLADA_LIVE_DRY_RUN": "1"},
                capture_output=True,
                text=True,
            )
            if mode == "ar" and sampling == "rejection":
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("requires self-spec", result.stderr)
            else:
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--max-running-requests 12", result.stdout)
                self.assertEqual(
                    "--speculative-algorithm CLOVER" in result.stdout,
                    mode == "self-spec",
                )

    def test_existing_directory_is_never_patched_in_place(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("subprocess.check_output") as git,
        ):
            target = Path(tmp)
            file = target / "keep"
            file.write_text("keep")
            with self.assertRaises(SystemExit):
                source.prepare(target)
            self.assertEqual(file.read_text(), "keep")
            git.assert_not_called()

    @unittest.skipUnless(
        os.environ.get("SGLANG_TEST_ARCHIVE"), "optional upstream archive"
    )
    def test_archive_rebuild_and_drift_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "engine"
            source.prepare(target, Path(os.environ["SGLANG_TEST_ARCHIVE"]))
            source.prepare(target, check=True)
            self.assertFalse((target / ".git").exists())
            self.check_launch_profiles(target)
            (target / "python/sglang/srt/speculative/spec_info.py").write_text("")
            with self.assertRaises(SystemExit):
                source.prepare(target, check=True)


if __name__ == "__main__":
    unittest.main()

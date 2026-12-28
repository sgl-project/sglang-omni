"""Run non-interactive SGLive qualification checks on macOS."""

import argparse
import json
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PHASES = {
    "startup": ["tests/test_warmup.py", "tests/test_supervised.py"],
    "observation": ["tests/test_observation.py", "tests/test_browser_observation.py"],
    "drafts": [
        "tests/test_step_draft.py",
        "tests/test_listen_ahead.py",
        "tests/test_listen_prefill.py",
    ],
    "desktop": [
        "tests/test_desktop.py",
        "tests/test_desktop_stop.py",
        "tests/test_native_observation.py",
    ],
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--baseline-sha")
    parser.add_argument("--candidate-sha", default="HEAD")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--mode", choices=("scripted", "real"), default="scripted")
    parser.add_argument(
        "--phase", choices=("M1", "M2", "M3", "M4", "all"), default="all"
    )
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument(
        "--scenario", action="append", help="Run only selected live scenarios"
    )
    parser.add_argument("--allow-desktop", action="store_true")
    parser.add_argument("--listen-isolation", action="store_true")
    options = parser.parse_args()
    if options.listen_isolation and (not options.live or options.phase != "M4"):
        parser.error("--listen-isolation requires --live --phase M4")
    if options.scenario and not options.live:
        parser.error("--scenario requires --live")
    if platform.system() != "Darwin":
        parser.error("qualification requires macOS")
    root = Path(__file__).resolve().parents[1]
    if options.live:
        if not options.baseline_sha or not options.allow_desktop or options.repeats < 1:
            parser.error(
                "live qualification requires --baseline-sha, --allow-desktop and positive repeats"
            )
        return live(root, options)
    results = {}
    for phase, tests in PHASES.items():
        started = time.monotonic()
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--tb=short", *tests],
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        results[phase] = {
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "exit_code": result.returncode,
            "correctness_passed": result.returncode == 0,
        }
        print(f"{phase}: exit {result.returncode}", file=sys.stderr)
        if result.returncode:
            print(result.stdout, file=sys.stderr)
    summary = {
        "macOS": platform.mac_ver()[0],
        "architecture": platform.machine(),
        "phases": results,
        "performance_comparison": None,
        "untested": [
            "Physical microphone, permissions and interruption",
            "Live model latency, quality, memory and startup A/B",
        ],
    }
    options.output.write_text(json.dumps(summary, indent=2) + "\n")
    return int(any(not result["correctness_passed"] for result in results.values()))


def live(root: Path, options) -> int:
    repo = root.parents[1]
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    phases = {
        "M1": ("immediate",),
        "M2": ("immediate", "delayed", "static"),
        "M3": ("pure_wait", "mixed_wait", "draft", "workflow"),
        "M4": ("workflow", "interrupt"),
    }
    available = {
        scenario
        for phase, scenarios in phases.items()
        if options.phase in ("all", phase)
        for scenario in scenarios
    }
    if options.scenario and not set(options.scenario) <= available:
        raise SystemExit("Selected scenarios do not belong to the requested phase")
    with tempfile.TemporaryDirectory() as temporary:
        temporary = Path(temporary)
        config = (
            options.config.resolve() if options.config else temporary / "shared.yaml"
        )
        if not options.config:
            if options.mode == "real":
                raise SystemExit("Real mode requires --config")
            config.write_text("{}\n")
        worktrees = [temporary / "baseline", temporary / "candidate"]
        added = []
        try:
            for path, revision in zip(
                worktrees, (options.baseline_sha, options.candidate_sha)
            ):
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(repo),
                        "worktree",
                        "add",
                        "--detach",
                        str(path),
                        revision,
                    ],
                    check=True,
                )
                added.append(path)
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import CoreMedia, libdispatch, ScreenCaptureKit, ApplicationServices; from gateway.desktop.permissions import read_permissions; import json; p=read_permissions(); print(json.dumps(p)); assert all(p.values()), 'Grant macOS permissions and restart the terminal'",
                ],
                cwd=worktrees[1] / "examples/sglive",
                check=True,
            )
            results = []
            for phase, scenarios in phases.items():
                if options.phase not in ("all", phase):
                    continue
                for scenario in scenarios:
                    if options.scenario and scenario not in options.scenario:
                        continue
                    report = output / f"{phase}-{scenario}.json"
                    command = [
                        sys.executable,
                        str(root / "scripts/qualify_pipeline.py"),
                        "--baseline",
                        str(worktrees[1] if options.listen_isolation else worktrees[0]),
                        "--candidate",
                        str(worktrees[1]),
                        "--config",
                        str(config),
                        "--scenario",
                        scenario,
                        "--mode",
                        options.mode,
                        "--phase",
                        phase,
                        "--repeats",
                        str(options.repeats),
                        "--allow-desktop",
                        "--output",
                        str(report),
                    ]
                    if options.listen_isolation:
                        command.append("--listen-isolation")
                    result = subprocess.run(command, check=False)
                    data = json.loads(report.read_text()) if report.exists() else {}
                    correct = result.returncode == 0 and bool(data.get("smoke_passed"))
                    passed = correct and bool(data.get("exposure_passed"))
                    results.append(
                        {
                            "phase": phase,
                            "scenario": scenario,
                            "passed": passed,
                            "report": str(report),
                        }
                    )
                    print(
                        f"{phase} {scenario}: {'PASS' if passed else 'NOT_QUALIFIED'}",
                        flush=True,
                    )
                    if not correct:
                        (output / "summary.json").write_text(
                            json.dumps(results, indent=2) + "\n"
                        )
                        return 1
            (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
            return 0 if all(result["passed"] for result in results) else 1
        finally:
            for path in reversed(added):
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(repo),
                        "worktree",
                        "remove",
                        "--force",
                        str(path),
                    ],
                    check=False,
                )


if __name__ == "__main__":
    sys.exit(main())

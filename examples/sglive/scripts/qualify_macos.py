"""Run non-interactive SGLive qualification checks on macOS."""

import argparse
import json
import platform
import subprocess
import sys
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
    "desktop": ["tests/test_desktop.py", "tests/test_desktop_stop.py"],
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if platform.system() != "Darwin":
        parser.error("qualification requires macOS")
    root = Path(__file__).resolve().parents[1]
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


if __name__ == "__main__":
    sys.exit(main())

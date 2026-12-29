# SPDX-License-Identifier: Apache-2.0
"""Check the successful GPU attempt outside the flaky-test retry loop."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def verify(directory: Path, allowed: dict[str, list[str]] | None) -> None:
    manifest = json.loads((directory / "multi.json").read_text())
    if manifest["devices"] < 2:
        raise ValueError("Multi-GPU pytest saw fewer than two CUDA devices")
    expected = dict(manifest["expected"])
    if not expected or len(expected) != len(manifest["expected"]):
        raise ValueError("Empty or duplicate accelerator manifest")
    fallback = directory.name != "attempt-1"
    lanes = ["serial_full"] if fallback else ["serial", "parallel"]
    reports = {f"{card}-{lane}": lane for card in range(2) for lane in lanes}
    reports["multi"] = "multi"
    seen: set[str] = set()
    exceptions = {}
    timings = {}
    for name, lane in reports.items():
        report = json.loads((directory / f"{name}.json").read_text())
        if report["exit"] != 0 and not (report["exit"] == 5 and not report["events"]):
            raise ValueError(f"Unsuccessful report {name}")
        phases = defaultdict(list)
        seconds = Counter()
        for node, phase, outcome, duration, worker_id, xfail, reason in report[
            "events"
        ]:
            target = expected.get(node)
            if fallback and target in ("parallel", "serial"):
                target = "serial_full"
            if node in seen or target != lane:
                raise ValueError(f"Duplicate or unexpected test in {name}: {node}")
            if outcome not in ("passed", "skipped"):
                raise ValueError(f"{node} {phase} {outcome}")
            if outcome == "skipped" or xfail:
                if node in exceptions:
                    raise ValueError(f"Multiple exceptional phases for {node}")
                exceptions[node] = [
                    phase,
                    outcome,
                    "xfail" if xfail else "normal",
                    reason,
                ]
            phases[node].append((phase, outcome))
            seconds[node.split("::", 1)[0]] += duration
        for node, results in phases.items():
            required = ["setup", "call", "teardown"]
            if results[0] == ("setup", "skipped"):
                required.remove("call")
            if [phase for phase, _ in results] != required:
                raise ValueError(
                    f"Incomplete or repeated execution of {node}: {results}"
                )
        seen.update(phases)
        timings[name] = {"elapsed": report["elapsed"], "file_worker_seconds": seconds}
    missing = expected.keys() - seen
    if missing:
        raise ValueError(
            f"Missing {len(missing)} tests including {sorted(missing)[:5]}"
        )
    for node, reason in manifest["collection_skips"]:
        if node in seen or node in exceptions:
            raise ValueError(f"Duplicate collection skip for {node}")
        exceptions[node] = ["collection", "skipped", "normal", reason]
    (directory / "timings.json").write_text(json.dumps(timings, indent=2))
    (directory / "exceptions.json").write_text(
        json.dumps(exceptions, indent=2, sort_keys=True)
    )
    print(
        f"GPU coverage {directory.name}: {len(seen)} tests, {len(exceptions)} exceptions"
    )
    if allowed is None:
        print(
            "::warning::Recording GPU skip/xfail exceptions for review. Skip policy is not enforced."
        )
    else:
        unexpected = [
            node for node, state in exceptions.items() if allowed.get(node) != state
        ]
        if unexpected:
            raise ValueError(f"Unexpected skip or xfail: {unexpected[:5]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--mode", choices=["record", "enforce"], required=True)
    arguments = parser.parse_args()
    allowed = None
    if arguments.mode == "enforce":
        policy = Path(".github/gpu_test_exceptions.json")
        allowed = json.loads(policy.read_text()) if policy.exists() else {}
        if not isinstance(allowed, dict):
            raise ValueError("Expected a JSON object for the GPU exception policy")
    attempt = (arguments.root / "completed").read_text()
    number = attempt.removeprefix("attempt-")
    if (
        number == attempt
        or not number.isascii()
        or not number.isdigit()
        or number.startswith("0")
    ):
        raise ValueError(f"Unverifiable GPU coverage attempt name {attempt!r}")
    verify(arguments.root / attempt, allowed)


if __name__ == "__main__":
    main()

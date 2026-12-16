# SPDX-License-Identifier: Apache-2.0
"""Reproduce music HTTP latency, streaming parity and batch invariance from a pinned checkout."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

import httpx

import sglang_omni
from benchmarks.benchmarker.fingerprint import collect_environment_fingerprint
from benchmarks.benchmarker.music import MusicPlan, MusicResult, run_phase, summarize
from benchmarks.benchmarker.utils import start_server_from_cmd, stop_server
from sglang_omni.utils.checkpoint import resolve_checkpoint

logger = logging.getLogger(__name__)
RESPONSE_TIMEOUT_SECONDS = 1800


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--expected-sha", required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--server-args", nargs=argparse.REMAINDER, default=[])
    options = parser.parse_args()
    output_dir = options.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    fingerprint = collect_environment_fingerprint(options.model_path)
    if fingerprint["git"]["sha"] != options.expected_sha or fingerprint["git"]["dirty"]:
        raise RuntimeError("Run from the clean checkout named by --expected-sha")
    elif not Path(sglang_omni.__file__).resolve().is_relative_to(Path.cwd().resolve()):
        raise RuntimeError(
            "The imported runtime does not belong to the current checkout"
        )
    else:
        plan_bytes = options.plan.read_bytes()
    checkpoint_dir = Path(resolve_checkpoint(options.model_path)).resolve()
    if (
        checkpoint_dir.parent.name != "snapshots"
        or checkpoint_dir.name != options.model_revision
    ):
        raise ValueError(
            "Use a cached Hugging Face snapshot whose revision matches --model-revision"
        )
    else:
        pass
    plan = MusicPlan.model_validate_json(plan_bytes)
    cases = {case.name: case for case in plan.cases}
    if len(cases) != len(plan.cases) or any(
        name not in cases for phase in plan.phases for name in phase.cases
    ):
        raise ValueError(
            "Case names must be unique and every phase must name existing cases"
        )
    else:
        pass
    command = [
        sys.executable,
        "-m",
        "sglang_omni.cli",
        "serve",
        "--model-path",
        str(checkpoint_dir),
        "--host",
        "127.0.0.1",
        "--port",
        str(options.port),
        *options.server_args,
    ]
    (output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "environment": fingerprint,
                "model_revision": options.model_revision,
                "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
                "script_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
                "checkpoint_config_sha256": {
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in checkpoint_dir.glob("*config.json")
                },
                "server_command": command,
            },
            indent=2,
        )
        + "\n"
    )
    (output_dir / "plan.json").write_bytes(plan_bytes)
    results: list[MusicResult] = []
    server = start_server_from_cmd(
        command, output_dir / "server.log", options.port, timeout=1500, strip_proxy=True
    )
    try:
        with httpx.Client(timeout=RESPONSE_TIMEOUT_SECONDS, trust_env=False) as client:
            for phase in plan.phases:
                results.extend(
                    run_phase(
                        client,
                        f"http://127.0.0.1:{options.port}",
                        phase,
                        cases,
                        output_dir,
                    )
                )
    finally:
        stop_server(server)
    summary = summarize(results, cases)
    (output_dir / "summary.json").write_text(
        json.dumps(asdict(summary), indent=2, allow_nan=False) + "\n"
    )
    logger.info(f"Benchmark passed: {summary.passed}")
    return 0 if summary.passed else 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main())
else:
    pass

"""Replay line requests on a dedicated SGLang server on this host.

Start the server with the plugin in bench/executor_profile. Each input line is a
gateway.executor.requests.line_body request with one inline JPEG. Only timings,
step numbers and token counts are printed. Keep the input private.
"""

from __future__ import annotations

import argparse
import json
import uuid
from dataclasses import asdict
from pathlib import Path

import httpx
from bench.executor_steps import Step, Timing, aggregate, read_step, summarize
from gateway.executor.requests import data_url, line_body

SERVER = "http://127.0.0.1"
TIMEOUT_S = 120


def replay(client: httpx.Client, folder: Path, step: Step) -> Timing:
    """Associate all prefill chunks and decode calls by a fresh request ID."""
    request_id = f"sglive-profile-{uuid.uuid4().hex}"
    body = line_body(
        step.model, data_url(step.screenshot), step.text, step.system, step.max_tokens
    )
    body.pop("stream_options")
    body.update(rid=request_id, stream=False)
    reply = client.post("/v1/chat/completions", json=body).raise_for_status().json()
    usage = reply["usage"]
    path = folder / f"{request_id}.jsonl"
    if not path.is_file():
        raise RuntimeError(
            "No forward timings. Check the plugin and SGLIVE_PROFILE_DIR."
        )
    else:
        with path.open(encoding="utf-8") as source:
            return aggregate(
                [json.loads(line) for line in source],
                usage["prompt_tokens"],
                usage["completion_tokens"],
                reply["choices"][0]["finish_reason"] == "length",
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steps", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--profile-dir", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()
    if args.runs < 1 or not args.profile_dir.is_dir():
        parser.error("Provide an existing profile directory and a positive run count")
    else:
        samples: list[Timing] = []
    with (
        httpx.Client(
            base_url=f"{SERVER}:{args.port}", timeout=TIMEOUT_S, trust_env=False
        ) as client,
        args.steps.open(encoding="utf-8") as source,
    ):
        for number, line in enumerate(source, 1):
            step = read_step(line)
            if number == 1:
                replay(client, args.profile_dir, step)
            else:
                pass
            for run in range(1, args.runs + 1):
                timing = replay(client, args.profile_dir, step)
                samples.append(timing)
                row = {"step": number, "run": run, **asdict(timing)}
                print(json.dumps(row), flush=True)
    print(json.dumps({"summary": summarize(samples)}))


if __name__ == "__main__":
    main()

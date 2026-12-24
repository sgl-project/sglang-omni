"""Replay line requests on a dedicated SGLang server on this host.

Start the server with the plugin in bench/executor_profile. Each input line is a
gateway.executor.requests.line_body request with one inline JPEG. Keep the input
private. The report contains no screenshots, prompts or model replies.
"""

from __future__ import annotations

import argparse
import json
import uuid
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TextIO

import httpx
from bench.executor_steps import Step, Timing, aggregate, read_step, summarize
from gateway.executor.requests import data_url, line_body

SERVER = "http://127.0.0.1"
TIMEOUT_S = 120


@dataclass(frozen=True, kw_only=True)
class Replay:
    timing: Timing
    cached_tokens: int | None
    answer: str = field(repr=False)

    def measurements(self) -> dict[str, float | None]:
        return {**asdict(self.timing), "cached_tokens": self.cached_tokens}


def replay(client: httpx.Client, folder: Path, step: Step) -> Replay:
    """Associate all prefill chunks and decode calls by a fresh request ID."""
    request_id = f"sglive-profile-{uuid.uuid4().hex}"
    body = line_body(
        step.model, data_url(step.screenshot), step.text, step.system, step.max_tokens
    )
    body.pop("stream_options")
    body.update(rid=request_id, stream=False)
    reply = client.post("/v1/chat/completions", json=body).raise_for_status().json()
    usage = reply["usage"]
    choice = reply["choices"][0]
    path = folder / f"{request_id}.jsonl"
    if not path.is_file():
        raise RuntimeError(
            "No forward timings. Check the plugin and SGLIVE_PROFILE_DIR."
        )
    else:
        with path.open(encoding="utf-8") as source:
            timing = aggregate(
                [json.loads(line) for line in source],
                usage["prompt_tokens"],
                usage["completion_tokens"],
                choice["finish_reason"] == "length",
            )
        return Replay(
            timing=timing,
            cached_tokens=(usage.get("prompt_tokens_details") or {}).get(
                "cached_tokens"
            ),
            answer=json.dumps(
                [choice["message"], choice["finish_reason"]], sort_keys=True
            ),
        )


def compare_frames(
    client: httpx.Client, folder: Path, source: TextIO, runs: int
) -> None:
    """Change only the preceding screenshot and compare the same target twice."""
    samples: dict[str, list[Timing]] = {"changed": [], "repeated": []}
    mismatches = 0
    for pair, line in enumerate(source, 1):
        previous = read_step(line)
        target_line = next(source, None)
        if target_line is None:
            raise ValueError(f"Missing target for pair {pair}")
        else:
            target = read_step(target_line)
        if (previous.model, previous.system) != (target.model, target.system):
            raise ValueError(f"Pair {pair} needs the same model and system prompt")
        elif previous.screenshot == target.screenshot or previous.text == target.text:
            raise ValueError(f"Pair {pair} needs different screenshots and user text")
        elif pair == 1:
            # Verify the local timing plugin before clearing any server state.
            replay(client, folder, previous)
        else:
            pass

        primers = {
            "changed": replace(previous, max_tokens=1),
            "repeated": replace(previous, max_tokens=1, screenshot=target.screenshot),
        }
        for run in range(1, runs + 1):
            order = list(primers)
            if (pair + run) % 2:
                order.reverse()
            else:
                pass
            answers: dict[str, str] = {}
            measurements = {}
            for arm in order:
                client.post("/flush_cache").raise_for_status()
                primer = replay(client, folder, primers[arm])
                result = replay(client, folder, target)
                samples[arm].append(result.timing)
                answers[arm] = result.answer
                measurements[arm] = {
                    "primer": primer.measurements(),
                    "target": result.measurements(),
                }
            matched = answers["changed"] == answers["repeated"]
            mismatches += int(not matched)
            row = {"pair": pair, "run": run, "matched": matched, **measurements}
            print(json.dumps(row), flush=True)

    summary = {arm: summarize(timings) for arm, timings in samples.items()}
    print(json.dumps({"summary": summary, "mismatches": mismatches}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steps", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--profile-dir", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument(
        "--frame-pairs",
        action="store_true",
        help="Read previous/target pairs and flush the dedicated server's caches before each arm.",
    )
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
        if args.frame_pairs:
            compare_frames(client, args.profile_dir, source, args.runs)
            return
        else:
            pass
        for number, line in enumerate(source, 1):
            step = read_step(line)
            if number == 1:
                replay(client, args.profile_dir, step)
            else:
                pass
            for run in range(1, args.runs + 1):
                timing = replay(client, args.profile_dir, step).timing
                samples.append(timing)
                row = {"step": number, "run": run, **asdict(timing)}
                print(json.dumps(row), flush=True)
    print(json.dumps({"summary": summarize(samples)}))


if __name__ == "__main__":
    main()

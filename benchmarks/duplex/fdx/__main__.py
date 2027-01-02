# SPDX-License-Identifier: Apache-2.0
"""fdx: closed-loop evaluation of full-duplex spoken dialogue systems over /v1/realtime.

Run from the repository root as python -m benchmarks.duplex.fdx COMMAND; the README walks through a run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from pydantic import JsonValue

from benchmarks.duplex.fdx.items import load_items, write_items
from benchmarks.duplex.fdx.realtime_endpoint import (
    PROFILES,
    EndpointSettings,
    RealtimeEndpoint,
)
from benchmarks.duplex.fdx.runner import (
    prepare_output,
    resume_run,
    run_items,
    run_loopback,
    run_manifest,
    summarize,
    synthetic_items,
    write_manifest,
)
from benchmarks.duplex.fdx.scoring import markdown, score_run
from benchmarks.duplex.fdx.session import SessionResult, SessionSettings


def recorded_argv(args: argparse.Namespace) -> dict[str, JsonValue]:
    # note (luojiaxuan): the handler is not JSON, so run.json records func as null.
    return vars(args) | {"func": None}


def session_settings_from(args: argparse.Namespace) -> SessionSettings:
    return SessionSettings(
        chunk_ms=args.chunk_ms,
        armed_chunk_ms=args.armed_chunk_ms,
        gap_tolerance_s=args.gap_tolerance_ms / 1000,
        voice_dbfs=args.voice_dbfs,
    )


async def check_cascade_resume(
    settings: EndpointSettings, recorded: list[SessionResult]
) -> dict[str, JsonValue]:
    endpoint = RealtimeEndpoint(settings)
    try:
        await endpoint.open()
        current = endpoint.describe()
        for result in recorded:
            if result["status"] in ("ok", "untriggered") and any(
                result["system"].get(name) != current[name]
                for name in (
                    "requested",
                    "effective",
                    "input_rate_hz",
                    "output_rate_hz",
                    "model",
                )
            ):
                raise ValueError("Cascade resume has different negotiated settings")
        return current
    finally:
        await endpoint.close()


def run_command(args: argparse.Namespace) -> None:
    if (args.profile == "cascade") != (args.cascade_playback is not None):
        raise SystemExit("--cascade-playback is required only with --profile cascade")
    if args.profile == "cascade" and (
        not isinstance(args.turn_detection, dict)
        or args.turn_detection.get("type") != "server_vad"
    ):
        raise SystemExit(
            "Cascade requires server-side VAD (--turn-detection type server_vad)"
        )
    if args.warmup_timeout_s is not None and (
        not math.isfinite(args.warmup_timeout_s) or args.warmup_timeout_s <= 0
    ):
        raise SystemExit("--warmup-timeout-s must be positive and finite")
    else:
        pass
    # note (luojiaxuan): audio paths are relative to the items file, and the Hub cache links that file into a directory without the audio.
    args.items = str(Path(args.items).absolute())
    items = load_items(Path(args.items))
    if args.include:
        items = [
            item for item in items if any(part in item.id for part in args.include)
        ]
    else:
        pass
    if args.profile == "cascade" and not items:
        raise SystemExit("No items matched the Cascade selection")
    endpoint_settings = EndpointSettings(
        endpoint_url=args.endpoint,
        profile_name=args.profile,
        timeout_s=args.timeout_s,
        turn_detection=args.turn_detection,
        cascade_playback=args.cascade_playback,
    )
    output_dir = Path(args.output)
    resuming = (output_dir / "run.json").exists()
    if resuming:
        manifest, recorded = resume_run(output_dir, recorded_argv(args))
    else:
        prepare_output(output_dir)
        manifest = run_manifest(
            recorded_argv(args),
            items=len(items),
            system=dict(
                endpoint=args.endpoint, profile=args.profile, served=args.served_config
            ),
        )
        recorded = []
    if args.profile == "cascade":
        manifest["system"]["requested"] = dict(
            priority_output_control=args.cascade_playback != "legacy",
            tentative_barge_in=args.cascade_playback == "tentative",
        )
        recorded_pairs = {(result["id"], result["repeat"]) for result in recorded}
        has_pending = any(
            (item.id, repeat) not in recorded_pairs
            for item in items
            for repeat in range(1, args.repeat + 1)
        )
        if has_pending:
            if resuming:
                model = manifest["system"].get("model")
                scored = [
                    result
                    for result in recorded
                    if result["status"] in ("ok", "untriggered")
                ]
                if scored and (
                    not model
                    or any(not result["system"].get("model") for result in scored)
                ):
                    raise SystemExit(
                        "Cannot resume Cascade run without recorded model identity; "
                        "score existing artifacts offline or start a new run directory"
                    )
                if model:
                    endpoint_settings = replace(endpoint_settings, expected_model=model)
            try:
                negotiated = asyncio.run(
                    check_cascade_resume(endpoint_settings, recorded)
                )
            except Exception as exc:
                manifest["system"]["preflight"] = dict(status="failed", error=str(exc))
                write_manifest(output_dir / "run.json", manifest)
                raise SystemExit(f"Cascade preflight failed: {exc}") from exc
            endpoint_settings = replace(
                endpoint_settings, expected_model=negotiated["model"]
            )
            manifest["system"]["model"] = negotiated["model"]
            manifest["system"]["preflight"] = dict(
                status="ok", effective=negotiated["effective"]
            )
    write_manifest(output_dir / "run.json", manifest)
    session_settings = session_settings_from(args)
    if args.warmup and len(recorded) < len(items) * args.repeat:
        # note (luojiaxuan): first sessions can be slow while kernels compile; they run unscored.
        warmup_dir = output_dir / "warmup"
        warmup_dir.mkdir()
        warmup_results = asyncio.run(
            run_items(
                (
                    [
                        replace(
                            items[0],
                            onset_timeout_s=max(
                                items[0].onset_timeout_s,
                                args.warmup_timeout_s or args.timeout_s,
                            ),
                        )
                    ]
                    if args.profile == "cascade"
                    else items[:1]
                ),
                replace(
                    endpoint_settings, timeout_s=args.warmup_timeout_s or args.timeout_s
                ),
                session_settings,
                args.warmup,
                args.concurrency,
                warmup_dir,
            )
        )
        manifest["warmup"] = [
            (
                dict(
                    status=result["status"],
                    error=result.get("error"),
                    onset_s=result.get("onset_s"),
                )
                if args.profile == "cascade"
                else dict(status=result["status"], error=result.get("error"))
            )
            for result in warmup_results
        ]
        write_manifest(output_dir / "run.json", manifest)
        if args.profile == "cascade" and (
            len(warmup_results) != args.warmup
            or any(
                result["status"] not in {"ok", "untriggered"}
                or result.get("onset_s") is None
                for result in warmup_results
            )
        ):
            raise ValueError(
                "Cascade warmup needs a completed session with audible output"
            )
        else:
            pass
    else:
        pass
    results = recorded + asyncio.run(
        run_items(
            items,
            endpoint_settings,
            session_settings,
            args.repeat,
            args.concurrency,
            output_dir,
            frozenset((result["id"], result["repeat"]) for result in recorded),
        )
    )
    summary = summarize(results)
    if args.profile == "cascade":
        manifest["system"]["effective"] = [
            json.loads(value)
            for value in sorted(
                {
                    json.dumps(result["system"]["effective"], sort_keys=True)
                    for result in results
                    if result["system"].get("negotiated")
                }
            )
        ]
        failed_negotiations = [
            dict(id=result["id"], repeat=result["repeat"], error=result.get("error"))
            for result in results
            if not result["system"].get("negotiated")
        ]
        manifest["system"]["failed_negotiations"] = failed_negotiations
    manifest.update(finished=datetime.now(timezone.utc).isoformat(), summary=summary)
    write_manifest(output_dir / "run.json", manifest)
    print(json.dumps(summary, indent=2))
    if args.profile == "cascade" and (
        failed_negotiations
        or (results and all(result["status"] == "error" for result in results))
    ):
        raise SystemExit("Cascade run failed; see run.json and results.jsonl")


def loopback_command(args: argparse.Namespace) -> None:
    output_dir = prepare_output(Path(args.output))
    items = synthetic_items(output_dir / "items", args.n, args.seed)
    write_items(output_dir / "items" / "items.jsonl", items)
    report = asyncio.run(
        run_loopback(
            items,
            session_settings_from(args),
            args.repeat,
            args.concurrency,
            output_dir,
        )
    )
    write_manifest(
        output_dir / "loopback.json", run_manifest(recorded_argv(args), report=report)
    )
    print(json.dumps(report, indent=2))


def score_command(args: argparse.Namespace) -> None:
    report = score_run(
        Path(args.run),
        taus=args.tau,
        stop_gap_s=args.stop_gap_ms / 1000,
        draws=args.draws,
        seed=args.seed,
        items_path=Path(args.items) if args.items else None,
    )
    score_path = Path(args.output) if args.output else Path(args.run) / "score.json"
    score_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    summary_text = markdown(report)
    score_path.with_suffix(".md").write_text(summary_text)
    print(summary_text)


def add_session_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument(
        "--concurrency", type=int, default=1, help="sessions open at the same time"
    )
    parser.add_argument("--chunk-ms", type=float, default=80)
    parser.add_argument("--armed-chunk-ms", type=float, default=10)
    parser.add_argument("--gap-tolerance-ms", type=float, default=500)
    parser.add_argument("--voice-dbfs", type=float, default=-45)
    parser.add_argument("-o", "--output", required=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.duplex.fdx",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # note (luojiaxuan): without a dest, the command name stays out of the recorded argv.
    commands = parser.add_subparsers(required=True)
    run_parser = commands.add_parser("run", help="run items against an endpoint")
    run_parser.add_argument("--items", required=True)
    run_parser.add_argument("-e", "--endpoint", required=True)
    run_parser.add_argument("-p", "--profile", choices=sorted(PROFILES), required=True)
    run_parser.add_argument(
        "--cascade-playback",
        choices=("legacy", "priority", "tentative"),
        help="required for Cascade; controls client negotiation",
    )
    run_parser.add_argument(
        "--served-config",
        help="free text or path recorded in run.json: launch command, GPU, SHA",
    )
    run_parser.add_argument("--timeout-s", type=float, default=30)
    run_parser.add_argument(
        "--turn-detection",
        type=json.loads,
        default={"type": "server_vad"},
        help="JSON for the turn-based profile",
    )
    run_parser.add_argument(
        "-i", "--include", action="append", help="substring filter on item ids"
    )
    run_parser.add_argument(
        "--warmup",
        type=int,
        default=0,
        help="unscored sessions of the first item before the run",
    )
    run_parser.add_argument(
        "--warmup-timeout-s",
        type=float,
        help="event timeout in seconds during unscored warmup only (defaults to --timeout-s)",
    )
    add_session_options(run_parser)
    run_parser.set_defaults(func=run_command)
    loopback_parser = commands.add_parser(
        "loopback", help="closed-loop injection accuracy against a mock endpoint"
    )
    loopback_parser.add_argument("-n", type=int, default=100)
    loopback_parser.add_argument("--seed", type=int, default=0)
    add_session_options(loopback_parser)
    loopback_parser.set_defaults(func=loopback_command)
    score_parser = commands.add_parser("score", help="score a run")
    score_parser.add_argument("--run", required=True)
    score_parser.add_argument(
        "--items", help="items file; default: the one recorded in run.json"
    )
    score_parser.add_argument(
        "--tau",
        type=float,
        nargs="+",
        default=[0.5, 1, 2, 3.5, 5],
        help="stop windows, seconds",
    )
    score_parser.add_argument(
        "--stop-gap-ms",
        type=float,
        default=800,
        help="a stop is the first output silence this long",
    )
    score_parser.add_argument("--draws", type=int, default=10000)
    score_parser.add_argument("--seed", type=int, default=20261121)
    score_parser.add_argument("-o", "--output", help="default: <run>/score.json")
    score_parser.set_defaults(func=score_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
else:
    pass

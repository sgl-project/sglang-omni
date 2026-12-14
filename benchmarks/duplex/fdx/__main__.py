# SPDX-License-Identifier: Apache-2.0
"""fdx: closed-loop evaluation of full-duplex spoken dialogue systems through their endpoint.

Run from the repository root as python -m benchmarks.duplex.fdx COMMAND; the README walks through a run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import get_args

from pydantic import JsonValue

from benchmarks.duplex.fdx.cards import import_cards
from benchmarks.duplex.fdx.endpoints import HistoryMode
from benchmarks.duplex.fdx.fdb_items import export_fdb, import_fdb
from benchmarks.duplex.fdx.items import load_items, write_items
from benchmarks.duplex.fdx.mock_endpoints import MockProtocol, start_mock_server
from benchmarks.duplex.fdx.mock_session import Delivery, MockOptions
from benchmarks.duplex.fdx.realtime_endpoint import PROFILES
from benchmarks.duplex.fdx.runner import (
    EndpointSettings,
    SystemName,
    prepare_output,
    run_items,
    run_loopback,
    run_manifest,
    summarize,
    synthetic_items,
    write_manifest,
)
from benchmarks.duplex.fdx.scoring import markdown, score_run
from benchmarks.duplex.fdx.session import RunMode, SessionSettings


def recorded_argv(args: argparse.Namespace) -> dict[str, JsonValue]:
    # note (luojiaxuan): the handler is not JSON, so run.json records func as null.
    return vars(args) | {"func": None}


def session_settings_from(args: argparse.Namespace) -> SessionSettings:
    return SessionSettings(
        mode=args.mode,
        history_mode=args.history_mode,
        instructions=args.instructions,
        chunk_ms=args.chunk_ms,
        armed_chunk_ms=args.armed_chunk_ms,
        gap_tolerance_s=args.gap_tolerance_ms / 1000,
        voice_dbfs=args.voice_dbfs,
    )


def run_command(args: argparse.Namespace) -> None:
    args.items = str(Path(args.items).resolve())
    items = load_items(Path(args.items))
    if args.include:
        items = [
            item for item in items if any(part in item.id for part in args.include)
        ]
    else:
        pass
    if args.limit:
        items = items[: args.limit]
    else:
        pass
    if args.system == "realtime" and not (args.endpoint and args.profile):
        raise SystemExit("--system realtime needs -e/--endpoint and -p/--profile")
    else:
        pass
    endpoint_settings = EndpointSettings(
        system=args.system,
        endpoint_url=args.endpoint,
        profile_name=args.profile,
        model=args.model,
        voice=args.voice,
        timeout_s=args.timeout_s,
        truncate_heard=not args.no_truncate,
        turn_detection=(
            json.loads(args.turn_detection)
            if args.system == "realtime" and args.turn_detection
            else None
        ),
    )
    output_dir = prepare_output(Path(args.output))
    manifest = run_manifest(
        recorded_argv(args),
        items=len(items),
        system=dict(
            system=args.system,
            endpoint=args.endpoint,
            profile=args.profile,
            model=args.model,
            served=args.served_config,
        ),
    )
    write_manifest(output_dir / "run.json", manifest)
    session_settings = session_settings_from(args)
    if args.warmup:
        # note (luojiaxuan): first sessions can be slow while kernels compile; they run unscored.
        warmup_dir = output_dir / "warmup"
        warmup_dir.mkdir()
        warmup_results = asyncio.run(
            run_items(
                items[:1], endpoint_settings, session_settings, args.warmup, warmup_dir
            )
        )
        manifest["warmup"] = [
            dict(status=result["status"], error=result.get("error"))
            for result in warmup_results
        ]
        write_manifest(output_dir / "run.json", manifest)
    else:
        pass
    results = asyncio.run(
        run_items(items, endpoint_settings, session_settings, args.repeat, output_dir)
    )
    summary = summarize(results)
    manifest.update(finished=datetime.now(timezone.utc).isoformat(), summary=summary)
    write_manifest(output_dir / "run.json", manifest)
    print(json.dumps(summary, indent=2))


def loopback_command(args: argparse.Namespace) -> None:
    output_dir = prepare_output(Path(args.output))
    items = synthetic_items(output_dir / "items", args.n, args.seed)
    write_items(output_dir / "items" / "items.jsonl", items)
    report = asyncio.run(
        run_loopback(items, session_settings_from(args), args.repeat, output_dir)
    )
    write_manifest(
        output_dir / "loopback.json", run_manifest(recorded_argv(args), report=report)
    )
    print(json.dumps(report, indent=2))


def import_fdb_command(args: argparse.Namespace) -> None:
    items = import_fdb(
        Path(args.source),
        prepare_output(Path(args.output)),
        args.version,
        per_subset=args.per_subset,
        subsets=args.subset,
    )
    print(f"{len(items)} items -> {Path(args.output) / 'items.jsonl'}")


def import_cards_command(args: argparse.Namespace) -> None:
    items = import_cards(
        [Path(card) for card in args.cards],
        Path(args.audio),
        prepare_output(Path(args.output)),
        seed=args.seed,
    )
    print(f"{len(items)} items -> {Path(args.output) / 'items.jsonl'}")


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


def export_fdb_command(args: argparse.Namespace) -> None:
    output_dir = prepare_output(Path(args.output))
    exported = export_fdb(Path(args.run), output_dir, args.repeat)
    print(f"{exported} samples -> {output_dir}")


def mock_server_command(args: argparse.Namespace) -> None:
    options = MockOptions(
        delivery=args.delivery,
        lead_silence_ms=args.lead_silence_ms,
        reply_ms=args.reply_ms,
    )

    async def serve() -> None:
        server, url = await start_mock_server(args.protocol, options, args.port)
        print(url, flush=True)
        await server.serve_forever()

    asyncio.run(serve())


def add_run_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mode", choices=get_args(RunMode), default="closed")
    parser.add_argument(
        "--history-mode",
        choices=get_args(HistoryMode),
        default="native",
        help="native: the system's own history mechanism, the protocol default; "
        "instructions: control condition only",
    )
    parser.add_argument("--instructions")
    parser.add_argument("--repeat", type=int, default=1)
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
    run_parser = commands.add_parser(
        "run", help="run items against a realtime endpoint, one session at a time"
    )
    run_parser.add_argument("--items", required=True)
    run_parser.add_argument(
        "-s",
        "--system",
        choices=sorted(get_args(SystemName)),
        default="realtime",
        help="realtime: /v1/realtime family, picked with -p; openai-live: gpt-live-1; "
        "gemini-live: Gemini Live",
    )
    run_parser.add_argument(
        "-e",
        "--endpoint",
        help="required for realtime; the hosted adapters default to the provider URL",
    )
    run_parser.add_argument(
        "-p", "--profile", choices=sorted(PROFILES), help="realtime profile"
    )
    run_parser.add_argument(
        "--model", help="hosted adapters default to gpt-live-1 / gemini-3.8-live"
    )
    run_parser.add_argument(
        "--voice", help="hosted adapters only; provider default if unset"
    )
    run_parser.add_argument(
        "--served-config",
        help="free text or path recorded in run.json: launch command, GPU, SHA",
    )
    run_parser.add_argument("--timeout-s", type=float, default=30)
    run_parser.add_argument(
        "--turn-detection",
        help='JSON for turn-based profiles, e.g. {"type":"server_vad","silence_duration_ms":500}',
    )
    run_parser.add_argument(
        "--no-truncate",
        action="store_true",
        help="do not send conversation.item.truncate on cancel",
    )
    run_parser.add_argument(
        "-i", "--include", action="append", help="substring filter on item ids"
    )
    run_parser.add_argument("-l", "--limit", type=int)
    run_parser.add_argument(
        "--warmup",
        type=int,
        default=0,
        help="unscored sessions of the first item before the run",
    )
    add_run_options(run_parser)
    run_parser.set_defaults(func=run_command)
    loopback_parser = commands.add_parser(
        "loopback", help="closed-loop injection accuracy against a mock endpoint"
    )
    loopback_parser.add_argument("-n", type=int, default=100)
    loopback_parser.add_argument("--seed", type=int, default=0)
    add_run_options(loopback_parser)
    loopback_parser.set_defaults(func=loopback_command)
    fdb_parser = commands.add_parser(
        "import-fdb", help="convert FDB overlap samples into U1/U2 items"
    )
    fdb_parser.add_argument(
        "--source", required=True, help="FDB dataset/v1.0 or dataset/v1.5 directory"
    )
    fdb_parser.add_argument("--version", choices=["1.0", "1.5"], required=True)
    fdb_parser.add_argument("--per-subset", type=int)
    fdb_parser.add_argument("--subset", action="append")
    fdb_parser.add_argument("-o", "--output", required=True)
    fdb_parser.set_defaults(func=import_fdb_command)
    cards_parser = commands.add_parser(
        "import-cards", help="convert scenario-card recordings into items"
    )
    cards_parser.add_argument(
        "--cards", nargs="+", required=True, help="recording kit card YAML files"
    )
    cards_parser.add_argument(
        "--audio",
        required=True,
        help="directory with the recordings, named as in the cards",
    )
    cards_parser.add_argument(
        "--seed", default="fdx-cards-v1", help="seed of the per-set t draw"
    )
    cards_parser.add_argument("-o", "--output", required=True)
    cards_parser.set_defaults(func=import_cards_command)
    score_parser = commands.add_parser(
        "score", help="score a run of card items (protocol v1 §2-§4)"
    )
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
        default=300,
        help="a stop is the first output silence this long",
    )
    score_parser.add_argument("--draws", type=int, default=10000)
    score_parser.add_argument("--seed", type=int, default=20261121)
    score_parser.add_argument("-o", "--output", help="default: <run>/score.json")
    score_parser.set_defaults(func=score_command)
    export_parser = commands.add_parser(
        "export-fdb",
        help="lay out a run as an FDB dataset tree for the official scorers",
    )
    export_parser.add_argument("--run", required=True)
    export_parser.add_argument("--repeat", type=int, default=1)
    export_parser.add_argument("-o", "--output", required=True)
    export_parser.set_defaults(func=export_fdb_command)
    mock_parser = commands.add_parser(
        "mock-server", help="serve the loopback mock endpoint until interrupted"
    )
    mock_parser.add_argument("--port", type=int, default=18900)
    mock_parser.add_argument(
        "--protocol", choices=sorted(get_args(MockProtocol)), default="sglang"
    )
    mock_parser.add_argument(
        "--delivery", choices=get_args(Delivery), default="realtime"
    )
    mock_parser.add_argument("--lead-silence-ms", type=float, default=0)
    mock_parser.add_argument("--reply-ms", type=float, default=4000)
    mock_parser.set_defaults(func=mock_server_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
else:
    pass

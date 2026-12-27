"""Lay the gateway's model calls next to the servers' own records of each call, turn by turn.

    python -m bench.turn_timeline results/sessions/<session>.jsonl [--events DIR] [--sglang-log FILE] [--same-clock] [--format json]

The session log holds a model_call record for every request the gateway sent: its id, turn and wall-clock send and end times. The servers record the same requests under the same ids, in wall-clock time:

- --events: the events_<stage>_<pid>.jsonl files of a sglang-omni server started with POST /start_request_profile. A call that the server split up (an id with -chunk-N or -lang after it) gets the events of every part.
- --sglang-log: the output of an SGLang server started with --log-requests --log-requests-format json --enable-metrics. Its request.finished records carry the rid the gateway sent and the times of the request. SGLang writes no request.finished for a call stopped before it ended, so such a call shows "received, no times logged": the server's work on it is unknown, not zero.

A server's clock can differ from the gateway's. Each call gives the gateway's send and end and the server's arrival and answer, so the call with the shortest round trip gives the difference, as NTP does, and each server's events are moved onto the gateway's clock. Pass --same-clock when they all run on one machine.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

# The parts of a call, in milliseconds. after_gateway_ms is how long the server went on after the gateway stopped waiting, as for an early transcript that newer speech replaced.
SPANS = (
    "to_server_ms",
    "prepare_ms",
    "queue_ms",
    "first_token_ms",
    "model_ms",
    "back_ms",
    "after_gateway_ms",
)
SGLANG_RECEIVED = '"event": "request.received"'
SGLANG_FINISHED = '"event": "request.finished"'


@dataclass(frozen=True)
class ModelCall:
    """One request the gateway sent to a model server."""

    turn: str
    call_id: str
    kind: str
    sent_ns: int
    ended_ns: int
    # returned, cancelled or raised; None in a log from before the gateway recorded it.
    outcome: str | None = None


@dataclass(frozen=True)
class ServerEvent:
    """One event a server recorded for a request."""

    request_id: str
    stage: str
    event_name: str
    timestamp_ns: int


@dataclass(frozen=True)
class ClockOffset:
    """How far a server's clock is ahead of the gateway's, from the call with the shortest round trip."""

    offset_ns: int
    round_trip_ns: int
    call_id: str


@dataclass(frozen=True)
class CallTimeline:
    """A call, the server's events of it, and how long each part took."""

    call: ModelCall
    events: list[ServerEvent]
    spans_ms: dict[str, float | None]
    logged: bool


def read_calls(session_log: Path) -> list[ModelCall]:
    calls = []
    with session_log.open(encoding="utf-8") as source:
        for line in source:
            event = json.loads(line.split(" ", 1)[1])
            if event["type"] == "model_call":
                calls.append(
                    ModelCall(
                        event["turn"],
                        event["id"],
                        event["kind"],
                        event["sent_ns"],
                        event["ended_ns"],
                        event.get("outcome"),
                    )
                )
            else:
                pass
    return calls


def read_events(event_dir: Path) -> dict[str, list[ServerEvent]]:
    by_request: dict[str, list[ServerEvent]] = defaultdict(list)
    for path in sorted(event_dir.rglob("events_*.jsonl")):
        with path.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    record = json.loads(line)
                    by_request[record["request_id"]].append(
                        ServerEvent(
                            record["request_id"],
                            record["stage"],
                            record["event_name"],
                            record["timestamp_ns"],
                        )
                    )
                else:
                    pass
    return by_request


def sglang_events(request_id: str, meta_info: dict[str, object]) -> list[ServerEvent]:
    """The times of one SGLang request, under the event names of the sglang-omni profiler.

    SGLang gives the arrival, finish and answer as wall-clock seconds, and the rest as seconds since the arrival. The queue is not given: the time to the first token is the wait before the queue, the queue, the prefill and the wait after it.
    """
    seconds = {
        name: float(value)
        for name, value in meta_info.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    received = seconds.get("request_received_ts")
    if received is None:
        # Without --enable-metrics there is no time to anchor the request to.
        return []
    else:
        pass
    times = {"request_admission": received}
    if "first_token_latency" in seconds:
        times["scheduler_first_emit"] = received + seconds["first_token_latency"]
    else:
        pass
    if {
        "before_queue",
        "after_prefill",
        "prefill_latency",
        "first_token_latency",
    } <= seconds.keys():
        times["scheduler_queue_enter"] = received + seconds["before_queue"]
        forward_entry = (
            received
            + seconds["first_token_latency"]
            - seconds["after_prefill"]
            - seconds["prefill_latency"]
        )
        times["scheduler_prefill_start"] = forward_entry
        times["model_path_start"] = forward_entry
    else:
        pass
    if "request_finished_ts" in seconds:
        times["model_path_end"] = seconds["request_finished_ts"]
    else:
        pass
    # A streamed answer is sent from its first chunk on, so the answer ends at the later of the two.
    answered = [
        seconds[name]
        for name in ("response_sent_to_client_ts", "request_finished_ts")
        if name in seconds
    ]
    if answered:
        times["terminal_response"] = max(answered)
    else:
        pass
    return [
        ServerEvent(request_id, "sglang", name, round(time_s * 1e9))
        for name, time_s in times.items()
    ]


def read_sglang_log(sglang_log: Path) -> dict[str, list[ServerEvent]]:
    by_request: dict[str, list[ServerEvent]] = defaultdict(list)
    with sglang_log.open(encoding="utf-8") as source:
        for line in source:
            if SGLANG_RECEIVED in line:
                record = json.loads(line[line.index("{") :])
                if isinstance(record.get("rid"), str):
                    # The record's time is the server's local time without a zone, so it only says the call arrived.
                    by_request.setdefault(record["rid"], [])
                else:
                    pass
            elif SGLANG_FINISHED in line:
                # The logger may put its own time in front of the record.
                record = json.loads(line[line.index("{") :])
                out = record.get("out")
                meta_info = out.get("meta_info") if isinstance(out, dict) else None
                if isinstance(record.get("rid"), str) and isinstance(meta_info, dict):
                    by_request[record["rid"]].extend(
                        sglang_events(record["rid"], meta_info)
                    )
                else:
                    pass
            else:
                pass
    return by_request


def events_of(
    call: ModelCall, by_request: dict[str, list[ServerEvent]]
) -> list[ServerEvent]:
    """The events of a call and of the parts the server split it into, in time order."""
    return sorted(
        (
            event
            for request_id, request_events in by_request.items()
            if request_id == call.call_id or request_id.startswith(f"{call.call_id}-")
            for event in request_events
        ),
        key=lambda event: event.timestamp_ns,
    )


def logged(call: ModelCall, by_request: dict[str, list[ServerEvent]]) -> bool:
    return any(
        request_id == call.call_id or request_id.startswith(f"{call.call_id}-")
        for request_id in by_request
    )


def clock_offset(
    calls: list[ModelCall], by_request: dict[str, list[ServerEvent]]
) -> ClockOffset | None:
    """The server's clock minus the gateway's, or None when no call was both received and answered."""
    best = None
    # A cancelled or failed call ended without the answer, so its end says nothing about when the answer came.
    for call in (call for call in calls if call.outcome in (None, "returned")):
        events = events_of(call, by_request)
        received = [
            event.timestamp_ns
            for event in events
            if event.event_name == "request_admission"
        ]
        answered = [
            event.timestamp_ns
            for event in events
            if event.event_name == "terminal_response"
        ]
        if received and answered:
            round_trip_ns = (call.ended_ns - call.sent_ns) - (
                answered[-1] - received[0]
            )
            # Without an outcome, a server that took longer than the gateway waited answered after the gateway gave up.
            if round_trip_ns >= 0 and (
                best is None or round_trip_ns < best.round_trip_ns
            ):
                offset_ns = round(
                    ((received[0] - call.sent_ns) + (answered[-1] - call.ended_ns)) / 2
                )
                best = ClockOffset(offset_ns, round_trip_ns, call.call_id)
            else:
                pass
        else:
            pass
    return best


def on_gateway_clock(
    by_request: dict[str, list[ServerEvent]], offset: ClockOffset | None
) -> dict[str, list[ServerEvent]]:
    if offset is None:
        return by_request
    else:
        return {
            request_id: [
                ServerEvent(
                    event.request_id,
                    event.stage,
                    event.event_name,
                    event.timestamp_ns - offset.offset_ns,
                )
                for event in events
            ]
            for request_id, events in by_request.items()
        }


def line_up(call: ModelCall, by_request: dict[str, list[ServerEvent]]) -> CallTimeline:
    events = events_of(call, by_request)
    times_ns: dict[str, list[int]] = defaultdict(list)
    for event in events:
        times_ns[event.event_name].append(event.timestamp_ns)
    admitted = times_ns["request_admission"]
    queued = times_ns["scheduler_queue_enter"]
    prefilled = [
        time_ns
        for time_ns in times_ns["scheduler_prefill_start"]
        if queued and time_ns >= queued[0]
    ]
    model_started, model_ended = (
        times_ns["model_path_start"],
        times_ns["model_path_end"],
    )
    first_tokens = [
        time_ns
        for time_ns in times_ns["scheduler_first_emit"]
        if model_started and time_ns >= model_started[0]
    ]
    answered = [
        time_ns for time_ns in times_ns["terminal_response"] if time_ns <= call.ended_ns
    ]
    last_event_ns = events[-1].timestamp_ns if events else call.ended_ns
    spans_ns = {
        "to_server_ms": admitted[0] - call.sent_ns if admitted else None,
        # Reading the request and its audio or images before the scheduler takes it.
        "prepare_ms": queued[0] - admitted[0] if admitted and queued else None,
        # The first prefill after queueing: a request can run the model again, as after an abort.
        "queue_ms": prefilled[0] - queued[0] if prefilled else None,
        "first_token_ms": first_tokens[0] - model_started[0] if first_tokens else None,
        # From the first part's start to the last part's end: the chunks of an upload run side by side.
        "model_ms": (
            max(model_ended) - min(model_started)
            if model_started and model_ended
            else None
        ),
        "back_ms": call.ended_ns - answered[-1] if answered else None,
        "after_gateway_ms": (
            last_event_ns - call.ended_ns if last_event_ns > call.ended_ns else None
        ),
    }
    spans_ms = {
        span: None if span_ns is None else round(span_ns / 1e6, 2)
        for span, span_ns in spans_ns.items()
    }
    return CallTimeline(call, events, spans_ms, logged(call, by_request))


def timelines(
    session_log: Path, by_request: dict[str, list[ServerEvent]]
) -> dict[str, list[CallTimeline]]:
    """The calls of each turn in the order they were sent."""
    by_turn: dict[str, list[CallTimeline]] = defaultdict(list)
    for call in sorted(read_calls(session_log), key=lambda call: call.sent_ns):
        by_turn[call.turn].append(line_up(call, by_request))
    return dict(by_turn)


def table(by_turn: dict[str, list[CallTimeline]]) -> str:
    columns = ("to server", "prepare", "queue", "1st token", "model", "back", "after")
    widths = (10, 8, 8, 10, 9, 8, 8)
    header = " ".join(f"{column:>{width}}" for column, width in zip(columns, widths))
    lines = []
    for turn, calls in by_turn.items():
        first_sent_ns = calls[0].call.sent_ns
        lines.append(turn)
        lines.append(f"  {'start':>9}  {'kind':<17} {'gateway':>9} {header}  id")
        for timeline in calls:
            call = timeline.call
            start_ms = (call.sent_ns - first_sent_ns) / 1e6
            gateway_ms = (call.ended_ns - call.sent_ns) / 1e6
            if timeline.events:
                parts = " ".join(
                    f"{'-' if value is None else f'{value:.1f}':>{width}}"
                    for value, width in zip(
                        (timeline.spans_ms[span] for span in SPANS), widths
                    )
                )
            else:
                note = (
                    "received, no times logged"
                    if timeline.logged
                    else "no server events"
                )
                parts = f"{note:>{sum(widths) + len(widths) - 1}}"
            kind = (
                call.kind
                if call.outcome in (None, "returned")
                else f"{call.kind} ({call.outcome})"
            )
            lines.append(
                f"  {start_ms:9.1f}  {kind:<17} {gateway_ms:9.1f} {parts}  {call.call_id}"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_log", type=Path)
    parser.add_argument(
        "--events", type=Path, help="a sglang-omni server's event directory"
    )
    parser.add_argument("--sglang-log", type=Path, help="an SGLang server's output")
    parser.add_argument(
        "--same-clock",
        action="store_true",
        help="the servers run on the gateway's machine, so their times are taken as they are",
    )
    parser.add_argument("--format", choices=("table", "json"), default="table")
    args = parser.parse_args()
    calls = read_calls(args.session_log)
    sources = {
        "sglang-omni": (args.events, read_events),
        "sglang": (args.sglang_log, read_sglang_log),
    }
    by_request: dict[str, list[ServerEvent]] = defaultdict(list)
    offsets: dict[str, ClockOffset | None] = {}
    for server, (path, read) in sources.items():
        if path is not None:
            server_events = read(path)
            offsets[server] = (
                None if args.same_clock else clock_offset(calls, server_events)
            )
            for request_id, events in on_gateway_clock(
                server_events, offsets[server]
            ).items():
                by_request[request_id].extend(events)
        else:
            pass
    by_turn = timelines(args.session_log, by_request)
    if args.format == "json":
        print(
            json.dumps(
                {
                    "clock_offsets": {
                        server: None if offset is None else asdict(offset)
                        for server, offset in offsets.items()
                    },
                    "turns": {
                        turn: [asdict(timeline) for timeline in calls]
                        for turn, calls in by_turn.items()
                    },
                },
                indent=2,
            )
        )
    else:
        for server, offset in offsets.items():
            if offset is None:
                print(f"{server} clock: taken as the gateway's")
            else:
                print(
                    f"{server} clock: {offset.offset_ns / 1e6:+.2f} ms from the gateway's,"
                    f" from {offset.call_id} (round trip {offset.round_trip_ns / 1e6:.1f} ms)"
                )
        print()
        print(table(by_turn))


if __name__ == "__main__":
    main()

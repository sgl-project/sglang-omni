"""Lay the gateway's model calls next to the servers' own records of each call, turn by turn.

    python -m bench.turn_timeline results/sessions/<session>.jsonl [--events DIR] [--sglang-log FILE] [--same-clock] [--format json]

The session log holds a model_call record for every request the gateway sent: its id, turn and wall-clock send and end times. The servers record the same requests under the same ids, in wall-clock time:

- --events: the events_<stage>_<pid>.jsonl files of a sglang-omni server started with POST /start_request_profile. A call that the server split up (an id with -chunk-N or -lang after it) gets the events of every part.
- --sglang-log: the output of an SGLang server started with --log-requests --log-requests-format json --enable-metrics. Add --enable-request-time-stats-logging to see the unified scheduler's forward duration for cancelled calls missing request.finished. The duration beyond the possible overlap with the gateway wait gives a lower bound on elapsed time after cancellation. It includes scheduling delays and cannot measure GPU time.

A server's clock can differ from the gateway's. Each call gives the gateway's send and end and the server's arrival and answer, so the call with the shortest round trip gives the difference, as NTP does, and each server's events are moved onto the gateway's clock. Pass --same-clock when they all run on one machine.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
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
# SGLang logs the duration rounded to 0.01 ms.
SCHEDULER_RESOLUTION_NS = 10_000
SCHEDULER_DURATION = re.compile(
    r"ReqTimeStats\(rid=([^,\s]+), input_len=\d+, cached_input_len=\d+, "
    r"output_len=\d+, (?:attempts=\d+, )?type=unified\): queue_duration=\d+\.\d{2}ms, "
    r"forward_duration=(\d+\.\d{2})ms,"
)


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


def read_sglang_log(
    sglang_log: Path,
    *,
    scheduler_forward_ms: dict[str, float | None] | None = None,
    received_ns: dict[str, int | None] | None = None,
) -> dict[str, list[ServerEvent]]:
    by_request: dict[str, list[ServerEvent]] = defaultdict(list)
    with sglang_log.open(encoding="utf-8") as source:
        for line in source:
            # A JSON request body can contain a pasted scheduler log.
            json_start = line.find("{")
            if (
                json_start < 0
                and scheduler_forward_ms is not None
                and (match := SCHEDULER_DURATION.search(line))
            ):
                request_id, duration_ms = match.groups()
                scheduler_forward_ms[request_id] = (
                    None if request_id in scheduler_forward_ms else float(duration_ms)
                )
                continue
            elif json_start >= 0 and (
                '"request.received"' in line or '"request.finished"' in line
            ):
                record = json.loads(line[json_start:])
            else:
                continue
            request_id = record.get("rid")
            if not isinstance(request_id, str):
                continue
            elif record.get("event") == "request.received":
                by_request.setdefault(request_id, [])
                timestamp = record.get("timestamp")
                if received_ns is None:
                    continue
                elif request_id in received_ns or not isinstance(timestamp, str):
                    received_ns[request_id] = None
                else:
                    try:
                        received_s = datetime.fromisoformat(timestamp).timestamp()
                    except (ValueError, OverflowError, OSError):
                        received_ns[request_id] = None
                    else:
                        received_ns[request_id] = round(received_s * 1e6) * 1000
            elif record.get("event") == "request.finished":
                out = record.get("out")
                meta_info = out.get("meta_info") if isinstance(out, dict) else None
                if isinstance(meta_info, dict):
                    by_request[request_id].extend(sglang_events(request_id, meta_info))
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


def line_up(
    call: ModelCall,
    by_request: dict[str, list[ServerEvent]],
    scheduler_forward_ms: float | None = None,
    received_ns: int | None = None,
) -> CallTimeline:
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
    if (
        call.outcome == "cancelled"
        and not events
        and scheduler_forward_ms is not None
        and scheduler_forward_ms > 0
        and math.isfinite(scheduler_forward_ms * 1e6)
        and call.ended_ns >= call.sent_ns
    ):
        # Requeueing can move entry_time past the first forward, so use the receipt or send time.
        forward_ns = round(scheduler_forward_ms * 1e6)
        if received_ns is not None and call.sent_ns <= received_ns <= call.ended_ns:
            # Allow one microsecond for the receipt timestamp.
            earliest_ns = max(call.sent_ns, received_ns - 1000)
        else:
            earliest_ns = call.sent_ns
        overlap_ns = call.ended_ns - earliest_ns
        minimum_ns = forward_ns - overlap_ns - SCHEDULER_RESOLUTION_NS // 2
        minimum_ns -= minimum_ns % SCHEDULER_RESOLUTION_NS
        spans_ms["scheduler_forward_ms"] = scheduler_forward_ms
        spans_ms["scheduler_after_gateway_min_ms"] = (
            minimum_ns / 1e6 if minimum_ns > 0 else None
        )
        return CallTimeline(call, events, spans_ms, True)
    else:
        return CallTimeline(call, events, spans_ms, logged(call, by_request))


def timelines(
    session_log: Path | list[ModelCall],
    by_request: dict[str, list[ServerEvent]],
    scheduler_forward_ms: dict[str, float | None] | None = None,
    received_ns: dict[str, int | None] | None = None,
) -> dict[str, list[CallTimeline]]:
    """The calls of each turn in the order they were sent."""
    by_turn: dict[str, list[CallTimeline]] = defaultdict(list)
    calls = session_log if isinstance(session_log, list) else read_calls(session_log)
    counts = Counter(call.call_id for call in calls)
    for call in sorted(calls, key=lambda call: call.sent_ns):
        forward_ms = (
            scheduler_forward_ms.get(call.call_id)
            if scheduler_forward_ms and counts[call.call_id] == 1
            else None
        )
        receipt_ns = received_ns.get(call.call_id) if received_ns else None
        by_turn[call.turn].append(line_up(call, by_request, forward_ms, receipt_ns))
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
                if forward_ms := timeline.spans_ms.get("scheduler_forward_ms"):
                    minimum_ms = timeline.spans_ms["scheduler_after_gateway_min_ms"]
                    note = f"forward {forward_ms:.2f} ms, after "
                    if minimum_ms is None:
                        note += "unknown"
                    else:
                        note += f">={minimum_ms:.2f} ms"
                elif timeline.logged:
                    note = "received, no times logged"
                else:
                    note = "no server events"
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_log", type=Path)
    parser.add_argument(
        "--events", type=Path, help="a sglang-omni server's event directory"
    )
    parser.add_argument("--sglang-log", type=Path, help="an SGLang server's output")
    parser.add_argument(
        "--same-clock",
        action="store_true",
        help="the servers share the gateway's clock. Read SGLang receipt timestamps without a zone in the server's local time zone",
    )
    parser.add_argument("--format", choices=("table", "json"), default="table")
    args = parser.parse_args(argv)
    calls = read_calls(args.session_log)
    scheduler_forward_ms: dict[str, float | None] = {}
    received_ns: dict[str, int | None] | None = {} if args.same_clock else None
    by_request: dict[str, list[ServerEvent]] = defaultdict(list)
    offsets: dict[str, ClockOffset | None] = {}
    for server, path in (("sglang-omni", args.events), ("sglang", args.sglang_log)):
        if path is None:
            continue
        elif server == "sglang":
            server_events = read_sglang_log(
                path, scheduler_forward_ms=scheduler_forward_ms, received_ns=received_ns
            )
        else:
            server_events = read_events(path)
        offset = None if args.same_clock else clock_offset(calls, server_events)
        offsets[server] = offset
        for request_id, events in on_gateway_clock(server_events, offset).items():
            by_request[request_id].extend(events)
    by_turn = timelines(calls, by_request, scheduler_forward_ms, received_ns)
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

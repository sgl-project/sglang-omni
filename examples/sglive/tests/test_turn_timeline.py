from __future__ import annotations

import json
from pathlib import Path

from bench.turn_timeline import (
    clock_offset,
    on_gateway_clock,
    read_calls,
    read_events,
    read_sglang_log,
    table,
    timelines,
)

MS = 1_000_000
SENT_NS = 1_798_243_645_000_000_000


def write_session(
    path: Path,
    calls: list[tuple[str, str, str, int, int]],
    outcomes: dict[str, str] | None = None,
) -> Path:
    """A session log with other events between the model_call records, as the gateway writes it."""
    lines = [f"{SENT_NS / 1e9:.3f} {json.dumps({'type': 'speech_started'})}"]
    for turn, call_id, kind, sent_ms, ended_ms in calls:
        record = {
            "type": "model_call",
            "turn": turn,
            "id": call_id,
            "kind": kind,
            "sent_ns": SENT_NS + sent_ms * MS,
            "ended_ns": SENT_NS + ended_ms * MS,
        }
        if outcomes is not None:
            record["outcome"] = outcomes.get(call_id, "returned")
        else:
            pass
        lines.append(f"{(SENT_NS + ended_ms * MS) / 1e9:.3f} {json.dumps(record)}")
    lines.append(
        f"{SENT_NS / 1e9:.3f} {json.dumps({'type': 'done', 'status': 'completed'})}"
    )
    path.write_text("\n".join(lines) + "\n")
    return path


def write_events(
    folder: Path, stage: str, events: list[tuple[str, str, float]]
) -> None:
    folder.mkdir(exist_ok=True)
    with (folder / f"events_{stage}_1.jsonl").open("a") as sink:
        for request_id, event_name, at_ms in events:
            record = {
                "request_id": request_id,
                "stage": stage,
                "event_name": event_name,
                "timestamp_ns": SENT_NS + int(at_ms * MS),
                "run_id": "run",
                "pid": 1,
                "metadata": {},
            }
            sink.write(json.dumps(record) + "\n")


def test_each_call_is_split_by_its_server_events(tmp_path: Path) -> None:
    """Sending, queueing, the model and the answer back are told apart, on the clock both sides share."""
    session = write_session(
        tmp_path / "session.jsonl",
        [
            ("turn-a", "turn-a-route-2", "route", 101, 400),
            ("turn-a", "turn-a-asr-1", "asr", 0, 100),
        ],
    )
    events = tmp_path / "events"
    write_events(
        events,
        "coordinator",
        [
            ("turn-a-asr-1", "request_admission", 5),
            ("turn-a-asr-1", "terminal_response", 95),
        ],
    )
    write_events(
        events,
        "asr",
        [
            ("turn-a-asr-1", "scheduler_queue_enter", 6),
            ("turn-a-asr-1", "model_path_start", 7),
            ("turn-a-asr-1", "scheduler_prefill_start", 8),
            ("turn-a-asr-1", "model_path_end", 90),
        ],
    )

    [(turn, (asr, route))] = timelines(session, read_events(events)).items()

    assert turn == "turn-a"
    assert (asr.call.kind, route.call.kind) == ("asr", "route")
    assert asr.spans_ms == {
        "to_server_ms": 5.0,
        "prepare_ms": 1.0,
        "queue_ms": 2.0,
        "first_token_ms": None,
        "model_ms": 83.0,
        "back_ms": 5.0,
        "after_gateway_ms": None,
    }
    assert route.events == [] and set(route.spans_ms.values()) == {None}
    assert "no server events" in table(timelines(session, read_events(events)))


def test_a_call_takes_the_events_of_its_parts_only(tmp_path: Path) -> None:
    """A long upload runs as id-chunk-N requests; another call whose id only starts with the same digits is not one."""
    session = write_session(
        tmp_path / "session.jsonl",
        [
            ("turn-a", "turn-a-asr-1", "asr", 0, 300),
            ("turn-b", "turn-a-asr-12", "asr", 400, 500),
        ],
    )
    events = tmp_path / "events"
    write_events(
        events,
        "asr",
        [
            ("turn-a-asr-1-lang", "model_path_start", 10),
            ("turn-a-asr-1-lang", "model_path_end", 30),
            ("turn-a-asr-1-chunk-0", "model_path_start", 40),
            ("turn-a-asr-1-chunk-0", "model_path_end", 150),
            ("turn-a-asr-1-chunk-1", "model_path_start", 60),
            ("turn-a-asr-1-chunk-1", "model_path_end", 280),
            ("turn-a-asr-12", "model_path_start", 410),
            ("turn-a-asr-12", "model_path_end", 480),
        ],
    )

    by_turn = timelines(session, read_events(events))

    [chunked] = by_turn["turn-a"]
    assert {event.request_id for event in chunked.events} == {
        "turn-a-asr-1-lang",
        "turn-a-asr-1-chunk-0",
        "turn-a-asr-1-chunk-1",
    }
    assert chunked.spans_ms["model_ms"] == 270.0
    [other] = by_turn["turn-b"]
    assert {event.request_id for event in other.events} == {"turn-a-asr-12"}


def test_a_call_the_gateway_gave_up_on_shows_the_work_after_it(tmp_path: Path) -> None:
    """An early transcript that newer speech replaced: the server answered after the gateway left and ran its model twice.

    The answer back came out negative and the queue took in the second run.
    """
    session = write_session(
        tmp_path / "session.jsonl", [("turn-a", "turn-a-asr-1", "asr", 0, 130)]
    )
    events = tmp_path / "events"
    write_events(
        events,
        "asr",
        [
            ("turn-a-asr-1", "scheduler_queue_enter", 36),
            ("turn-a-asr-1", "scheduler_prefill_start", 38),
            ("turn-a-asr-1", "model_path_start", 38),
            ("turn-a-asr-1", "model_path_end", 150),
            ("turn-a-asr-1", "scheduler_prefill_start", 160),
            ("turn-a-asr-1", "model_path_start", 160),
            ("turn-a-asr-1", "model_path_end", 171),
        ],
    )
    write_events(events, "coordinator", [("turn-a-asr-1", "terminal_response", 175)])

    [timeline] = timelines(session, read_events(events))["turn-a"]

    assert timeline.spans_ms["queue_ms"] == 2.0
    assert timeline.spans_ms["back_ms"] is None
    assert timeline.spans_ms["after_gateway_ms"] == 45.0


def test_an_sglang_call_is_split_by_its_request_log(tmp_path: Path) -> None:
    """SGLang's request.finished record gives the queue only inside the time to the first token, and a streamed answer's send from its first token."""
    session = write_session(
        tmp_path / "session.jsonl",
        [
            ("turn-a", "turn-a-route-1", "route", 0, 500),
            ("turn-a", "turn-a-step-2", "step", 600, 700),
        ],
    )
    received_s = SENT_NS / 1e9 + 0.002
    meta_info = {
        "id": "turn-a-route-1",
        "e2e_latency": 0.49,
        "request_received_ts": received_s,
        "first_token_latency": 0.060,
        "before_queue": 0.001,
        "prefill_latency": 0.050,
        "after_prefill": 0.004,
        # Streamed: the answer started going out with the first token, and ended at the finish.
        "response_sent_to_client_ts": received_s + 0.062,
        "request_finished_ts": received_s + 0.495,
    }
    records = [
        {"event": "request.received", "rid": "turn-a-route-1"},
        {
            "event": "request.finished",
            "rid": "turn-a-route-1",
            "out": {"meta_info": meta_info},
        },
        # Without --enable-metrics a record has no time to anchor it.
        {
            "event": "request.finished",
            "rid": "turn-a-step-2",
            "out": {"meta_info": {"e2e_latency": 0.09}},
        },
    ]
    sglang_log = tmp_path / "llm.log"
    sglang_log.write_text(
        "Load weight end.\n"
        + "".join(f"[2026-12-27 07:57:02] {json.dumps(record)}\n" for record in records)
    )

    [(_, (route, step))] = timelines(session, read_sglang_log(sglang_log)).items()

    assert route.spans_ms == {
        "to_server_ms": 2.0,
        "prepare_ms": 1.0,
        "queue_ms": 5.0,
        "first_token_ms": 54.0,
        "model_ms": 489.0,
        "back_ms": 3.0,
        "after_gateway_ms": None,
    }
    assert step.events == []


def test_a_server_clock_ahead_of_the_gateway_is_moved_back(tmp_path: Path) -> None:
    """The call with the shortest round trip sets the offset; a call the server answered after the gateway left cannot."""
    calls = [
        ("turn-a", "turn-a-asr-1", "asr", 0, 100),
        ("turn-a", "turn-a-asr-2", "asr", 200, 300),
        ("turn-a", "turn-a-asr-3", "asr", 400, 500),
    ]
    session = write_session(tmp_path / "session.jsonl", calls)
    ahead_ms = 50
    events = tmp_path / "events"
    write_events(
        events,
        "coordinator",
        [
            (call_id, event_name, at_ms + ahead_ms)
            for call_id, event_name, at_ms in [
                # A round trip of 10 ms, the same each way.
                ("turn-a-asr-1", "request_admission", 5),
                ("turn-a-asr-1", "terminal_response", 95),
                # A round trip of 25 ms, longer one way, which would give 52.5 ms.
                ("turn-a-asr-2", "request_admission", 215),
                ("turn-a-asr-2", "terminal_response", 290),
                # Answered 30 ms after the gateway gave up: a round trip below zero.
                ("turn-a-asr-3", "request_admission", 405),
                ("turn-a-asr-3", "terminal_response", 530),
            ]
        ],
    )
    server_events = read_events(events)

    offset = clock_offset(read_calls(session), server_events)

    assert offset is not None
    assert (offset.offset_ns, offset.round_trip_ns, offset.call_id) == (
        ahead_ms * MS,
        10 * MS,
        "turn-a-asr-1",
    )
    [(_, (first, _, gave_up))] = timelines(
        session, on_gateway_clock(server_events, offset)
    ).items()
    assert (first.spans_ms["to_server_ms"], first.spans_ms["back_ms"]) == (5.0, 5.0)
    assert gave_up.spans_ms["after_gateway_ms"] == 30.0


def test_a_cancelled_call_does_not_set_the_clock(tmp_path: Path) -> None:
    """Cancelled while the server was finishing: its round trip looks shortest, but its end came before the answer."""
    session = write_session(
        tmp_path / "session.jsonl",
        [
            ("turn-a", "turn-a-asr-1", "asr", 0, 130),
            ("turn-a", "turn-a-asr-2", "asr", 200, 335),
        ],
        outcomes={"turn-a-asr-1": "cancelled"},
    )
    events = tmp_path / "events"
    write_events(
        events,
        "coordinator",
        [
            ("turn-a-asr-1", "request_admission", 6),
            ("turn-a-asr-1", "terminal_response", 132),
            ("turn-a-asr-2", "request_admission", 206),
            ("turn-a-asr-2", "terminal_response", 333),
        ],
    )

    offset = clock_offset(read_calls(session), read_events(events))

    assert offset is not None
    assert (offset.call_id, offset.offset_ns) == ("turn-a-asr-2", 2 * MS)
    assert "asr (cancelled)" in table(timelines(session, read_events(events)))


def test_a_call_sglang_received_but_never_finished_is_told_apart(
    tmp_path: Path,
) -> None:
    """SGLang logs no finish for a call stopped before it ended: it was received, and its work after that is unknown."""
    session = write_session(
        tmp_path / "session.jsonl",
        [
            ("turn-a", "turn-a-step-1", "step", 0, 100),
            ("turn-a", "turn-a-step-2", "step", 200, 300),
        ],
        outcomes={"turn-a-step-1": "cancelled", "turn-a-step-2": "raised"},
    )
    sglang_log = tmp_path / "llm.log"
    records = [
        {"event": "request.received.openai", "obj": {"messages": []}},
        {"event": "request.received", "rid": "turn-a-step-1"},
    ]
    sglang_log.write_text(
        "".join(f"[2026-12-27 07:57:02] {json.dumps(record)}\n" for record in records)
    )

    [(_, (stopped, refused))] = timelines(session, read_sglang_log(sglang_log)).items()

    assert (stopped.logged, stopped.events, stopped.spans_ms["after_gateway_ms"]) == (
        True,
        [],
        None,
    )
    assert not refused.logged
    lines = table(timelines(session, read_sglang_log(sglang_log))).splitlines()
    assert "received, no times logged" in lines[2]
    assert "no server events" in lines[3]

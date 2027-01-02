"""Validate duplex traces using client observations and protocol receipts."""

import base64
import binascii
import math
from collections import Counter

from pydantic import JsonValue, ValidationError

from benchmarks.duplex.oracle_models import (
    AdmissionEvent,
    EndWaitEvent,
    Identifier,
    MediaTime,
    Metadata,
    Nonnegative,
    Response,
    ResponseState,
    SentCommand,
    StatusDetails,
    TraceRecord,
    WireEvent,
    is_admission_rejection,
    turn_detection_type,
)
from benchmarks.duplex.profiles import (
    DEFAULT_PROFILE,
    PROFILES,
    DuplexProfile,
    ProfileName,
)

__all__ = [
    "AdmissionEvent",
    "EndWaitEvent",
    "Identifier",
    "MediaTime",
    "Metadata",
    "Nonnegative",
    "Response",
    "ResponseState",
    "SentCommand",
    "StatusDetails",
    "TraceRecord",
    "WireEvent",
    "evaluate_trace",
    "pcm_bytes",
]

INPUT_SAMPLE_RATE = 16000
INPUT_BYTES_PER_MS = INPUT_SAMPLE_RATE * 2 / 1000
INPUT_BYTES_PER_S = INPUT_SAMPLE_RATE * 2

REQUIRED_CAPABILITIES = {
    "interaction": "native",
    "native_full_duplex": True,
    "input_audio_format": {"type": "audio/pcm", "rate": INPUT_SAMPLE_RATE},
    "tail_policy": "pad",
    "microturn_ms": None,
    "client_commit": False,
    "proactive_output": False,
    "pressure_policy": "reject",
    "strict_order": True,
    "supports_server_interrupt": False,
    "supports_resume": False,
}

TERMINAL_REASONS = {
    "stop": ("completed", "sglang.input_audio.end"),
    "client_closed": ("cancelled", "session.close"),
}
# Note (wenyao): The session.close after an end-wait expiry ends each open reply this way; such a reply is unfinished, not a failure.
CLOSE_TERMINAL = ("cancelled", "client_closed")
# Note (wenyao): The expiry is timed on the loop clock and the trace on perf_counter, whose resolutions differ.
END_WAIT_CLOCK_TOLERANCE_S = 0.001
# note (luojiaxuan): A native reply whose turn ended before its talker spoke all of its text ends incomplete, where it would end completed/stop; no client command causes it.
NATIVE_CUT_TERMINAL = ("incomplete", "max_output_tokens")
NATIVE_ENDED_TERMINALS = {("completed", "stop"), NATIVE_CUT_TERMINAL}

# note (luojiaxuan): A turn-based server takes turns by server VAD and flushes the
# partial last unit; whether it truncates a cancelled reply, accepts client
# commits or also offers client turn control depends on the deployment, so those
# grants are checked only for what the recorder uses: server_vad turns.
TURN_BASED_DEPLOYMENT_GRANTS = ("supports_truncate", "client_commit")
TURN_BASED_CAPABILITIES = {
    **{
        name: value
        for name, value in REQUIRED_CAPABILITIES.items()
        if name not in TURN_BASED_DEPLOYMENT_GRANTS
    },
    "interaction": "turn_based",
    "native_full_duplex": False,
    "tail_policy": "flush",
}
# note (luojiaxuan): A turn-based reply whose talker stopped at its token budget ends incomplete.
TURN_BASED_TERMINALS = {
    ("completed", "stop"),
    ("completed", "empty_turn"),
    ("incomplete", "max_output_tokens"),
}
TURN_BASED_INTERRUPTED_TERMINAL = ("cancelled", "interrupted")
# note (jeffro): a cascade ends a reply whose speech service failed this way and goes on with the session, so the session kept the protocol; it is counted on its own rather than as a protocol failure.
TURN_BASED_SPEECH_FAILED_TERMINAL = ("failed", "speech_error")
TURN_BASED_OBSERVATIONS = (
    "input_audio_buffer.speech_stopped",
    "conversation.item.input_audio_transcription.delta",
    "conversation.item.input_audio_transcription.completed",
)

MEDIA_DELTAS = (
    "response.output_audio.delta",
    "response.output_audio_transcript.delta",
    "response.output_text.delta",
)
# note (luojiaxuan): Legacy terminals: completed responses carry the generation
# finish reason; a turn-detected cancel is legitimate only after speech_started.
LEGACY_TERMINALS = {("completed", "stop"), ("completed", "length")}
LEGACY_INTERRUPTED_TERMINAL = ("cancelled", "turn_detected")
LEGACY_OBSERVATIONS = (
    "input_audio_buffer.speech_stopped",
    "input_audio_buffer.committed",
    "conversation.item.input_audio_transcription.delta",
    "conversation.item.input_audio_transcription.completed",
    "conversation.item.truncated",
)


def pcm_bytes(value: str | None) -> bytes:
    if value is None:
        raise ValueError("missing PCM payload")
    else:
        pcm_data = base64.b64decode(value, validate=True)
        if not pcm_data or len(pcm_data) % 2:
            raise ValueError("PCM16 payload must contain whole nonempty samples")
        else:
            return pcm_data


def admission_rejection_result(
    admission_denials: int, admission_rejections: int
) -> dict[str, JsonValue]:
    """A recording rejected before audio input, without a separate runtime failure."""
    return {
        "status": "fail",
        "failure_kind": "admission_rejected",
        "violations": ["session admission rejected before audio input"],
        "coverage": {"input_output_overlap": False},
        "metrics": {
            "input_audio_s": 0.0,
            "output_audio_s": 0.0,
            "admission_denials": admission_denials,
            "admission_rejections": admission_rejections,
        },
    }


def evaluate_trace(
    records: list[dict[str, JsonValue]],
    *,
    profile: ProfileName = DEFAULT_PROFILE,
    max_admission_attempts: int | None = None,
) -> dict[str, JsonValue]:
    """Report protocol failures separately from an unexercised duplex scenario.

    max_admission_attempts is the shared retry limit from the recording manifest;
    the initial attempt is additional. None leaves the budget unchecked.
    """
    profile_contract = PROFILES[profile]
    if profile_contract.protocol == "legacy":
        return evaluate_legacy_trace(
            records,
            profile_contract=profile_contract,
            max_admission_attempts=max_admission_attempts,
        )
    else:
        pass
    turn_based = profile_contract.protocol == "turn_based"
    terminal_reasons = TERMINAL_REASONS.copy()
    ended_terminals = NATIVE_ENDED_TERMINALS.copy()
    unit_duration_ms = profile_contract.native_unit_ms
    input_bytes_per_unit = INPUT_SAMPLE_RATE * unit_duration_ms // 1000 * 2
    required_capabilities = {
        **(TURN_BASED_CAPABILITIES if turn_based else REQUIRED_CAPABILITIES),
        "native_unit_ms": unit_duration_ms,
        "output_audio_format": {
            "type": "audio/pcm",
            "rate": profile_contract.output_sample_rate,
        },
    }
    violations: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            violations.append(message)
        else:
            pass

    counts: Counter[tuple[str, str]] = Counter()
    event_ids: dict[str, set[str]] = {"send": set(), "receive": set()}
    sent_commands: dict[str, SentCommand] = {}
    pending_update_id: str | None = None
    acknowledged: set[tuple[str, str | None]] = set()
    response_states: dict[str, ResponseState] = {}
    input_times: list[float] = []
    audio_times: list[float] = []
    units: list[tuple[int, float]] = []
    input_byte_count = output_byte_count = next_sequence = admissions = 0
    admission_rejections = speech_starts = interruptions = speech_failures = 0
    session_id = requested_type = None
    updated = ended = drained = closed = False
    previous_time = -math.inf
    drain_after_eos_s = close_ack_s = end_of_input_s = None
    end_wait: EndWaitEvent | None = None
    acknowledgments = {
        "session.updated": "session.update",
        "sglang.input_audio.accepted": "input_audio_buffer.append",
        "sglang.input_audio.ended": "sglang.input_audio.end",
        "sglang.input_audio.drained": "sglang.input_audio.end",
        "session.closed": "session.close",
    }

    for index, raw_record in enumerate(records):
        try:
            record = TraceRecord.model_validate(raw_record)
            check(record.time_s >= previous_time, f"record {index}: clock regressed")
            previous_time = record.time_s
            if record.direction == "admission":
                admission = AdmissionEvent.model_validate(record.event)
                check(
                    not event_ids["send"] and not event_ids["receive"],
                    "admission diagnostic after the session started",
                )
                check(
                    admission.attempt == admissions + 1,
                    "admission attempts are not contiguous from one",
                )
                check(
                    max_admission_attempts is None
                    or admission.attempt <= max_admission_attempts + 1,
                    f"admission attempt {admission.attempt} exceeds the recorded "
                    f"limit {max_admission_attempts}",
                )
                admissions += 1
                continue
            else:
                pass
            if record.direction == "error":
                violations.append(f"client error: {record.event.get('message')}")
                continue
            elif record.direction == "end_wait":
                expiry = EndWaitEvent.model_validate(record.event)
                check(end_wait is None, "duplicate end wait expiry")
                check(
                    end_of_input_s is not None
                    and record.time_s - end_of_input_s
                    >= expiry.end_wait_s - END_WAIT_CLOCK_TOLERANCE_S,
                    "end wait expired before end_wait_s after EOS",
                )
                check(not drained, "end wait expired after input drained")
                check(
                    not counts["send", "session.close"],
                    "end wait expired after session.close",
                )
                check(
                    expiry.open_response_ids
                    == [
                        response_id
                        for response_id, response_state in response_states.items()
                        if response_state.terminal is None
                    ],
                    "end wait open responses differ from the trace",
                )
                end_wait = expiry
                continue
            else:
                pass
            event = WireEvent.model_validate(record.event)
            direction, event_type, event_time_s = (
                record.direction,
                event.type,
                record.time_s,
            )
            check(
                event.event_id not in event_ids[direction],
                f"duplicate {direction} event_id",
            )
            event_ids[direction].add(event.event_id)
            counts[direction, event_type] += 1
            check(not closed, f"{event_type} after session.closed")
            if direction == "send":
                if event_type == "session.update":
                    check(
                        pending_update_id is None,
                        "session.update while another update is pending",
                    )
                    pending_update_id = event.event_id
                    check(
                        max_admission_attempts is None
                        or admissions + admission_rejections <= max_admission_attempts,
                        f"admission retry exceeds the recorded limit {max_admission_attempts}",
                    )
                    check(
                        session_id is not None, "session.update before session.created"
                    )
                    if turn_based:
                        requested_type = turn_detection_type(
                            event.session, "turn_based"
                        )
                        check(
                            isinstance(requested_type, str),
                            "configure update lacks audio.input.turn_detection.type",
                        )
                    else:
                        pass
                elif event_type == "input_audio_buffer.append":
                    check(updated, "audio input before session.updated")
                    check(
                        not counts["send", "sglang.input_audio.end"], "input after EOS"
                    )
                    check(
                        event.sglang.seq == next_sequence,
                        "input sequence is not contiguous",
                    )
                    check(
                        event.sglang.t_start_ms is None
                        or math.isclose(
                            event.sglang.t_start_ms,
                            input_byte_count / INPUT_BYTES_PER_MS,
                            rel_tol=0,
                            abs_tol=1e-7,
                        ),
                        "input media time is not sample-contiguous",
                    )
                    input_byte_count += len(pcm_bytes(event.audio))
                    next_sequence += 1
                    input_times.append(event_time_s)
                elif event_type == "sglang.input_audio.end":
                    check(updated, "EOS before session.updated")
                    end_of_input_s = event_time_s
                elif event_type == "session.close":
                    check(
                        drained
                        or end_wait is not None
                        or (not updated and admission_rejections > 0),
                        "session.close before input drained",
                    )
                else:
                    violations.append(
                        f"client command outside this scenario: {event_type}"
                    )
                sent_commands[event.event_id] = SentCommand(
                    event, event_time_s, input_byte_count / INPUT_BYTES_PER_MS
                )
                continue
            else:
                pass

            client_command = sent_commands.get(event.client_event_id)
            if event_type in acknowledgments:
                check(
                    client_command is not None
                    and client_command.event.type == acknowledgments[event_type],
                    f"{event_type}: missing matching prior client event",
                )
                check(
                    (event_type, event.client_event_id) not in acknowledged,
                    f"duplicate {event_type}",
                )
                acknowledged.add((event_type, event.client_event_id))
            else:
                pass
            if event_type == "session.created":
                check(session_id is None, "duplicate session.created")
                session_fields = event.session or {}
                session_id = session_fields.get("id")
                check(
                    isinstance(session_id, str) and bool(session_id),
                    "missing session ID",
                )
            elif event_type == "session.updated":
                check(
                    pending_update_id is not None
                    and event.client_event_id == pending_update_id,
                    "session.updated: missing matching pending update",
                )
                pending_update_id = None
                session_fields = event.session or {}
                check(
                    session_id is not None and session_fields.get("id") == session_id,
                    "session ID changed",
                )
                session_extension = session_fields.get("sglang")
                if (
                    profile == "minicpmo-native-pr2377"
                    and isinstance(session_extension, dict)
                    and session_extension.get("finish_mode") == "input_end"
                ):
                    terminal_reasons["input_end"] = (
                        "incomplete",
                        "sglang.input_audio.end",
                    )
                    ended_terminals.add(("incomplete", "input_end"))
                else:
                    pass
                granted_capabilities = (
                    session_extension.get("granted")
                    if isinstance(session_extension, dict)
                    else None
                )
                check(
                    isinstance(granted_capabilities, dict),
                    "missing granted capabilities",
                )
                if isinstance(granted_capabilities, dict):
                    for (
                        capability_name,
                        required_value,
                    ) in required_capabilities.items():
                        check(
                            type(granted_capabilities.get(capability_name))
                            is type(required_value)
                            and granted_capabilities.get(capability_name)
                            == required_value,
                            f"unsupported capability: {capability_name}",
                        )
                    if turn_based:
                        for capability_name in TURN_BASED_DEPLOYMENT_GRANTS:
                            check(
                                type(granted_capabilities.get(capability_name)) is bool,
                                f"unsupported capability: {capability_name}",
                            )
                        turn_control = granted_capabilities.get("turn_control")
                        check(
                            isinstance(turn_control, list)
                            and "server_vad" in turn_control,
                            "unsupported capability: turn_control",
                        )
                    else:
                        pass
                    modalities = granted_capabilities.get("output_modalities")
                    check(
                        isinstance(modalities, list)
                        and all(isinstance(item, str) for item in modalities)
                        and "audio" in modalities,
                        "unsupported capability: output_modalities",
                    )
                else:
                    pass
                if turn_based:
                    echoed_type = turn_detection_type(session_fields, "turn_based")
                    check(
                        echoed_type == requested_type,
                        f"turn_detection.type {echoed_type!r} does not echo the "
                        f"requested {requested_type!r}",
                    )
                else:
                    pass
                updated = True
            elif event_type == "sglang.input_audio.accepted":
                if client_command is not None:
                    check(
                        event.seq == client_command.event.sglang.seq,
                        "accepted input sequence mismatch",
                    )
                    check(
                        event.accepted_end_ms == client_command.input_end_ms,
                        "accepted input duration mismatch",
                    )
                else:
                    pass
            elif event_type == "sglang.input_audio.ended":
                check(
                    event.accepted_end_ms == input_byte_count / INPUT_BYTES_PER_MS,
                    "ended input duration mismatch",
                )
                check(
                    event.tail_policy == required_capabilities["tail_policy"],
                    "ended tail policy mismatch",
                )
                ended = True
            elif event_type == "sglang.input_audio.drained":
                check(ended, "input drained before ended receipt")
                expected_ms = input_byte_count / INPUT_BYTES_PER_MS
                check(
                    event.accepted_end_ms == expected_ms,
                    "drained input duration mismatch",
                )
                check(
                    event.consumed_ms == expected_ms,
                    "drained consumed duration mismatch",
                )
                check(event.discarded_ms == 0, "accepted input was discarded")
                # note (luojiaxuan): pad fills the last unit with silence; flush
                # processes it short.
                expected_padding = (
                    math.ceil(expected_ms / unit_duration_ms) * unit_duration_ms
                    - expected_ms
                    if required_capabilities["tail_policy"] == "pad"
                    else 0
                )
                check(event.padding_ms == expected_padding, "drained padding mismatch")
                drained = True
                if client_command is not None:
                    drain_after_eos_s = event_time_s - client_command.time_s
                else:
                    pass
            elif event_type == "sglang.unit.done":
                unit_prefix, _, unit_number = (event.unit_id or "").partition("_")
                media = event.sglang.media_time
                if unit_prefix != "unit" or not unit_number.isdigit():
                    violations.append(f"invalid native unit ID: {event.unit_id}")
                elif media is None:
                    violations.append("unit receipt missing media time")
                else:
                    unit_index = int(unit_number)
                    check(
                        not units or unit_index > units[-1][0],
                        "native unit receipts are not increasing",
                    )
                    check(
                        media.t_start_ms == unit_index * unit_duration_ms,
                        "native unit media time is not unit-aligned",
                    )
                    units.append((unit_index, media.duration_ms))
            elif event_type == "sglang.unit.decision":
                # note (MayDomine): The duplex head reports P(speak) at the
                # unit's decision point so a threshold can be swept offline; it
                # changes no protocol state.
                probability = getattr(event, "speak_probability", None)
                check(
                    isinstance(probability, (int, float))
                    and not isinstance(probability, bool)
                    and 0.0 <= float(probability) <= 1.0,
                    "invalid speak probability",
                )
            elif turn_based and event_type == "input_audio_buffer.speech_started":
                speech_starts += 1
            elif turn_based and event_type in TURN_BASED_OBSERVATIONS:
                pass
            elif event_type == "response.created":
                check(updated, "response before session.updated")
                if event.response is None:
                    violations.append("response.created missing response")
                else:
                    check(
                        event.response.id not in response_states,
                        "duplicate response.created",
                    )
                    check(
                        event.response.status == "in_progress",
                        "invalid created response status",
                    )
                    response_states[event.response.id] = ResponseState()
            elif turn_based and event_type in (
                "sglang.response.progress",
                "sglang.response.heard",
                "sglang.response.screen",
            ):
                # note (luojiaxuan): a server with an alignment node reports how far
                # a reply's delivered audio covers its text; it changes no state.
                # note (Haoling Pu): sglang.response.heard, sent after a truncate, changes no state either.
                check(
                    event.response_id in response_states,
                    f"{event_type}: unknown response",
                )
            elif event_type.startswith("response."):
                close_requests = counts["send", "session.close"]
                check(
                    not drained
                    or (event_type not in MEDIA_DELTAS and bool(close_requests)),
                    f"{event_type} after drain",
                )
                response_id = event.response.id if event.response else event.response_id
                response_state = response_states.get(response_id)
                check(response_state is not None, f"{event_type}: unknown response")
                if response_state is not None:
                    check(
                        response_state.terminal is None,
                        f"{event_type}: output after response terminal",
                    )
                    if event_type == "response.done":
                        status = event.response.status if event.response else None
                        details = (
                            event.response.status_details if event.response else None
                        )
                        reason = details.reason if details is not None else None
                        if (
                            turn_based
                            and (status, reason) == TURN_BASED_INTERRUPTED_TERMINAL
                        ):
                            # note (luojiaxuan): The server can put a reply on the
                            # wire after the speech_started that cancels it, so each
                            # interruption is matched to its own earlier speech_started
                            # rather than to one during the response.
                            check(
                                interruptions < speech_starts,
                                f"response {response_id} cancelled by an interruption "
                                "without a preceding speech_started",
                            )
                            interruptions += 1
                        elif (
                            turn_based
                            and (status, reason) == TURN_BASED_SPEECH_FAILED_TERMINAL
                        ):
                            speech_failures += 1
                        elif turn_based:
                            check(
                                (status, reason) in TURN_BASED_TERMINALS
                                or (
                                    (status, reason) == CLOSE_TERMINAL
                                    and end_wait is not None
                                    and bool(counts["send", "session.close"])
                                ),
                                f"unsupported response terminal {status}/{reason}",
                            )
                        else:
                            check(
                                reason in terminal_reasons
                                or (status, reason) == NATIVE_CUT_TERMINAL,
                                f"unsupported response terminal reason: {reason}",
                            )
                        if not turn_based and reason in terminal_reasons:
                            expected_status, required_command_type = terminal_reasons[
                                reason
                            ]
                            check(
                                status == expected_status,
                                f"terminal status {status} contradicts reason {reason}",
                            )
                            if reason != "stop" or profile_contract.stop_requires_eos:
                                check(
                                    bool(counts["send", required_command_type]),
                                    f"terminal reason {reason} without its client command",
                                )
                            else:
                                pass
                        else:
                            pass
                        # note (wenyao): The pump consumes EOS before enqueueing drain.
                        check(
                            (status, reason) not in ended_terminals or not drained,
                            "native completed terminal after the drain receipt",
                        )
                        check(
                            not response_state.audio_seen or response_state.audio_done,
                            "missing output_audio.done",
                        )
                        response_state.terminal, response_state.reason = status, reason
                    elif event_type == "response.output_audio.delta":
                        check(
                            not response_state.audio_done,
                            "audio after output_audio.done",
                        )
                        check(event.item_id is not None, "audio missing item ID")
                        check(
                            response_state.item_id is None
                            or response_state.item_id == event.item_id,
                            "audio item ID changed",
                        )
                        check(
                            event.content_index == 0 and event.output_index == 0,
                            "invalid audio indexes",
                        )
                        output_byte_count += len(pcm_bytes(event.delta))
                        audio_times.append(event_time_s)
                        response_state.audio_seen = True
                        response_state.item_id = event.item_id
                    elif event_type == "response.output_audio.done":
                        check(
                            not response_state.audio_done, "duplicate output_audio.done"
                        )
                        response_state.audio_done = True
                    elif event_type in (
                        "response.output_audio_transcript.delta",
                        "response.output_text.delta",
                    ):
                        check(event.delta is not None, "text delta missing content")
                    elif event_type not in (
                        "response.output_audio_transcript.done",
                        "response.output_text.done",
                    ):
                        violations.append(f"unsupported server event: {event_type}")
                    else:
                        pass
                else:
                    pass
            elif event_type == "session.closed":
                check(
                    drained
                    or end_wait is not None
                    or (not updated and admission_rejections > 0),
                    "session.closed before input drained",
                )
                check(
                    event.reason == "client_closed", "unexpected session close reason"
                )
                closed = True
                if client_command is not None:
                    close_ack_s = event_time_s - client_command.time_s
                else:
                    pass
            elif event_type == "error":
                error = event.error or {}
                rejected_command = sent_commands.get(error.get("event_id"))
                if (
                    is_admission_rejection(record.event)
                    and not updated
                    and rejected_command is not None
                    and rejected_command.event.type == "session.update"
                    and error.get("event_id") == pending_update_id
                ):
                    pending_update_id = None
                    admission_rejections += 1
                    # note (Yucheng Hu): The client re-sends a rejected update, so only the admitted one counts as the session's update and may be acknowledged.
                    counts["send", "session.update"] -= 1
                    sent_commands.pop(rejected_command.event.event_id)
                else:
                    violations.append(
                        f"server error: code={error.get('code')} "
                        f"fatal={event.sglang.fatal}: {error.get('message')}"
                    )
            else:
                violations.append(f"unsupported server event: {event_type}")
        except (ValidationError, ValueError, binascii.Error) as exc:
            violations.append(f"record {index}: {exc}")

    if (
        not updated
        and admissions + admission_rejections > 0
        and not violations
        and (
            max_admission_attempts is None
            or admissions + admission_rejections == max_admission_attempts + 1
        )
        and (closed or not event_ids["receive"])
        and counts["send", "session.update"] == 0
        and (
            not closed
            or counts["send", "session.close"]
            == counts["receive", "session.closed"]
            == 1
        )
    ):
        return admission_rejection_result(admissions, admission_rejections)
    else:
        pass

    for direction, event_type in (
        ("receive", "session.created"),
        ("send", "session.update"),
        ("receive", "session.updated"),
        ("send", "sglang.input_audio.end"),
        ("receive", "sglang.input_audio.ended"),
        ("send", "session.close"),
        ("receive", "session.closed"),
    ):
        check(
            counts[direction, event_type] == 1,
            f"expected exactly one {direction} {event_type}",
        )
    check(
        counts["receive", "sglang.input_audio.drained"] == 1
        or (end_wait is not None and not drained),
        "expected exactly one receive sglang.input_audio.drained",
    )
    check(bool(input_times), "missing audio input")
    input_ms = input_byte_count / INPUT_BYTES_PER_MS
    expected_units = math.ceil(input_byte_count / input_bytes_per_unit)
    # Note (wenyao): A session closed at its end wait can leave the last units undecided; the serving report counts them missed.
    is_cut_at_end_wait = end_wait is not None and not drained
    # note (wenyao): Only unit-aligned input produces an extra empty EOS unit.
    nonempty_unit_durations = [duration for _, duration in units if duration]
    check(
        [unit_index for unit_index, _ in units] == list(range(len(units))),
        "native unit receipts are not contiguous from zero",
    )
    check(
        len(nonempty_unit_durations) == expected_units
        or (is_cut_at_end_wait and len(nonempty_unit_durations) < expected_units),
        f"expected {expected_units} nonempty native units, "
        f"observed {len(nonempty_unit_durations)}",
    )
    check(
        len(units) == len(nonempty_unit_durations)
        or (
            len(units) == len(nonempty_unit_durations) + 1
            and not units[-1][1]
            and not input_byte_count % input_bytes_per_unit
        ),
        "an empty EOS unit requires exactly unit-aligned input",
    )
    check(
        sum(duration for _, duration in units) == input_ms
        or (is_cut_at_end_wait and sum(duration for _, duration in units) < input_ms),
        "native unit durations do not account for the accepted input",
    )
    if profile_contract.continuous_output:
        expected_output = (
            expected_units
            * profile_contract.output_sample_rate
            * unit_duration_ms
            // 1000
            * 2
        )
        check(
            output_byte_count == expected_output
            or (is_cut_at_end_wait and output_byte_count < expected_output),
            f"output audio is not conserved: {output_byte_count} of "
            f"{expected_output} bytes for {expected_units} units",
        )
    else:
        pass
    for event_id, sent_command in sent_commands.items():
        if sent_command.event.type == "input_audio_buffer.append":
            check(
                ("sglang.input_audio.accepted", event_id) in acknowledged,
                "missing input acceptance receipt",
            )
        else:
            pass
    for response_id, response_state in response_states.items():
        if turn_based:
            check(
                response_state.terminal is not None,
                f"response {response_id} has no response.done",
            )
        else:
            check(
                (response_state.terminal, response_state.reason) in ended_terminals
                or (
                    end_wait is not None
                    and (response_state.terminal, response_state.reason)
                    == CLOSE_TERMINAL
                ),
                f"response {response_id} ended {response_state.terminal}/"
                f"{response_state.reason}, expected "
                + " or ".join("/".join(pair) for pair in sorted(ended_terminals)),
            )
    coverage = {
        "input_output_overlap": bool(audio_times)
        and any(
            audio_times[0] < event_time_s < audio_times[-1]
            for event_time_s in input_times
        )
    }
    metrics = {
        "input_audio_s": input_byte_count / INPUT_BYTES_PER_S,
        "output_audio_s": output_byte_count / (profile_contract.output_sample_rate * 2),
        "admission_denials": admissions,
        "admission_rejections": admission_rejections,
        "first_audio_packet_s": (
            audio_times[0] - input_times[0] if audio_times and input_times else None
        ),
        "audio_packet_gap_max_s": max(
            (right - left for left, right in zip(audio_times, audio_times[1:])),
            default=None,
        ),
        "input_output_overlap": coverage["input_output_overlap"],
        "drain_after_eos_s": drain_after_eos_s,
        "close_ack_s": close_ack_s,
        **(
            {
                "responses_created": len(response_states),
                "responses_interrupted": interruptions,
                "responses_speech_failed": speech_failures,
            }
            if turn_based
            else {}
        ),
    }
    return {
        "failure_kind": "runtime" if violations else None,
        "status": (
            "fail"
            if violations
            else (
                "pass"
                if not profile_contract.continuous_output or all(coverage.values())
                else "not_exercised"
            )
        ),
        "violations": violations,
        "coverage": coverage,
        "metrics": metrics,
        "end_wait": (
            None
            if end_wait is None
            else end_wait.model_dump(include={"end_wait_s", "open_response_ids"})
        ),
    }


def evaluate_legacy_trace(
    records: list[dict[str, JsonValue]],
    *,
    profile_contract: DuplexProfile,
    max_admission_attempts: int | None,
) -> dict[str, JsonValue]:
    """Validate a turn-based session recorded over the legacy conversation protocol.

    The facade acknowledges session.update only, so the n-th session.updated answers
    the n-th session.update: the configure update must echo the requested
    turn_detection.type and grant audio, and the liveness probe after the input must
    be answered. Responses still open when the client closes are not violations.
    """
    violations: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            violations.append(message)
        else:
            pass

    counts: Counter[tuple[str, str]] = Counter()
    event_ids: dict[str, set[str]] = {"send": set(), "receive": set()}
    response_states: dict[str, ResponseState] = {}
    interrupted: set[str] = set()
    input_times: list[float] = []
    audio_times: list[float] = []
    input_byte_count = output_byte_count = next_sequence = admissions = 0
    updates_sent = updates_acknowledged = 0
    session_id = requested_type = None
    probe_sent_s = probe_ack_s = None
    previous_time = -math.inf

    for index, raw_record in enumerate(records):
        try:
            record = TraceRecord.model_validate(raw_record)
            check(record.time_s >= previous_time, f"record {index}: clock regressed")
            previous_time = record.time_s
            if record.direction == "admission":
                admission = AdmissionEvent.model_validate(record.event)
                check(
                    not event_ids["send"] and not event_ids["receive"],
                    "admission diagnostic after the session started",
                )
                check(
                    admission.attempt == admissions + 1,
                    "admission attempts are not contiguous from one",
                )
                check(
                    max_admission_attempts is None
                    or admission.attempt <= max_admission_attempts + 1,
                    f"admission attempt {admission.attempt} exceeds the recorded "
                    f"limit {max_admission_attempts}",
                )
                admissions += 1
                continue
            else:
                pass
            if record.direction == "error":
                violations.append(f"client error: {record.event.get('message')}")
                continue
            else:
                pass
            event = WireEvent.model_validate(record.event)
            direction, event_type, event_time_s = (
                record.direction,
                event.type,
                record.time_s,
            )
            check(
                event.event_id not in event_ids[direction],
                f"duplicate {direction} event_id",
            )
            event_ids[direction].add(event.event_id)
            counts[direction, event_type] += 1
            session_fields = event.session or {}
            if direction == "send":
                if event_type == "session.update":
                    check(
                        session_id is not None, "session.update before session.created"
                    )
                    if updates_sent == 0:
                        check(
                            max_admission_attempts is None
                            or admissions <= max_admission_attempts,
                            f"admission retry exceeds the recorded limit {max_admission_attempts}",
                        )
                        turn = session_fields.get("turn_detection")
                        requested_type = (
                            turn.get("type") if isinstance(turn, dict) else None
                        )
                        check(
                            isinstance(requested_type, str),
                            "configure update lacks turn_detection.type",
                        )
                        modalities = session_fields.get("modalities")
                        check(
                            isinstance(modalities, list) and "audio" in modalities,
                            "configure update does not request audio output",
                        )
                    else:
                        check(
                            session_fields == {},
                            "liveness probe is not a no-op session.update",
                        )
                        check(bool(input_times), "liveness probe before audio input")
                        probe_sent_s = event_time_s
                    updates_sent += 1
                elif event_type == "input_audio_buffer.append":
                    check(
                        updates_acknowledged > 0, "audio input before session.updated"
                    )
                    check(probe_sent_s is None, "input after the liveness probe")
                    check(
                        event.sglang.seq == next_sequence,
                        "input sequence is not contiguous",
                    )
                    check(
                        event.sglang.t_start_ms is None
                        or math.isclose(
                            event.sglang.t_start_ms,
                            input_byte_count / INPUT_BYTES_PER_MS,
                            rel_tol=0,
                            abs_tol=1e-7,
                        ),
                        "input media time is not sample-contiguous",
                    )
                    input_byte_count += len(pcm_bytes(event.audio))
                    next_sequence += 1
                    input_times.append(event_time_s)
                else:
                    violations.append(
                        f"client command outside this scenario: {event_type}"
                    )
                continue
            else:
                pass

            if event_type == "session.created":
                check(session_id is None, "duplicate session.created")
                session_id = session_fields.get("id")
                check(
                    isinstance(session_id, str) and bool(session_id),
                    "missing session ID",
                )
            elif event_type == "session.updated":
                check(
                    session_id is not None and session_fields.get("id") == session_id,
                    "session ID changed",
                )
                check(
                    updates_acknowledged < updates_sent,
                    "session.updated without a pending session.update",
                )
                updates_acknowledged += 1
                if updates_acknowledged == 1:
                    turn = session_fields.get("turn_detection")
                    echoed_type = turn.get("type") if isinstance(turn, dict) else None
                    check(
                        echoed_type == requested_type,
                        f"turn_detection.type {echoed_type!r} does not echo the "
                        f"requested {requested_type!r}",
                    )
                    modalities = session_fields.get("modalities")
                    check(
                        isinstance(modalities, list) and "audio" in modalities,
                        "session.updated does not grant audio output",
                    )
                elif probe_sent_s is not None:
                    probe_ack_s = event_time_s - probe_sent_s
                else:
                    pass
            elif event_type == "input_audio_buffer.speech_started":
                interrupted.update(
                    response_id
                    for response_id, response_state in response_states.items()
                    if response_state.terminal is None
                )
            elif event_type in LEGACY_OBSERVATIONS:
                pass
            elif event_type == "output_audio_buffer.cleared":
                check(
                    event.response_id in response_states,
                    "output_audio_buffer.cleared: unknown response",
                )
            elif event_type == "input_audio_buffer.cleared":
                violations.append("server discarded buffered input")
            elif event_type == "response.created":
                check(updates_acknowledged > 0, "response before session.updated")
                if event.response is None:
                    violations.append("response.created missing response")
                else:
                    check(
                        event.response.id not in response_states,
                        "duplicate response.created",
                    )
                    check(
                        event.response.status == "in_progress",
                        "invalid created response status",
                    )
                    response_states[event.response.id] = ResponseState()
            elif event_type.startswith("response."):
                response_id = event.response.id if event.response else event.response_id
                response_state = response_states.get(response_id)
                check(response_state is not None, f"{event_type}: unknown response")
                if response_state is not None:
                    check(
                        response_state.terminal is None,
                        f"{event_type}: output after response terminal",
                    )
                    if event_type == "response.done":
                        status = event.response.status if event.response else None
                        details = (
                            event.response.status_details if event.response else None
                        )
                        reason = details.reason if details is not None else None
                        if (status, reason) == LEGACY_INTERRUPTED_TERMINAL:
                            check(
                                response_id in interrupted,
                                f"response {response_id} cancelled by turn detection "
                                "without a preceding speech_started",
                            )
                        else:
                            check(
                                (status, reason) in LEGACY_TERMINALS,
                                f"unsupported response terminal {status}/{reason}",
                            )
                        check(
                            status != "completed"
                            or not response_state.audio_seen
                            or response_state.audio_done,
                            "missing audio.done",
                        )
                        response_state.terminal, response_state.reason = status, reason
                    elif event_type == "response.audio.delta":
                        check(not response_state.audio_done, "audio after audio.done")
                        check(event.item_id is not None, "audio missing item ID")
                        check(
                            response_state.item_id is None
                            or response_state.item_id == event.item_id,
                            "audio item ID changed",
                        )
                        check(
                            event.content_index == 1 and event.output_index == 0,
                            "invalid audio indexes",
                        )
                        output_byte_count += len(pcm_bytes(event.delta))
                        audio_times.append(event_time_s)
                        response_state.audio_seen = True
                        response_state.item_id = event.item_id
                    elif event_type == "response.audio.done":
                        check(not response_state.audio_done, "duplicate audio.done")
                        response_state.audio_done = True
                    elif event_type == "response.text.delta":
                        check(event.delta is not None, "text delta missing content")
                    elif event_type != "response.text.done":
                        violations.append(f"unsupported server event: {event_type}")
                    else:
                        pass
                else:
                    pass
            elif event_type == "error":
                error = event.error or {}
                violations.append(
                    f"server error: code={error.get('code')} "
                    f"fatal={event.sglang.fatal}: {error.get('message')}"
                )
            else:
                violations.append(f"unsupported server event: {event_type}")
        except (ValidationError, ValueError, binascii.Error) as exc:
            violations.append(f"record {index}: {exc}")

    if (
        admissions > 0
        and not event_ids["send"]
        and not event_ids["receive"]
        and not violations
        and (max_admission_attempts is None or admissions == max_admission_attempts + 1)
    ):
        return admission_rejection_result(admissions, 0)
    else:
        pass

    check(
        counts["receive", "session.created"] == 1,
        "expected exactly one receive session.created",
    )
    for direction, event_type in (
        ("send", "session.update"),
        ("receive", "session.updated"),
    ):
        check(
            counts[direction, event_type] == 2,
            f"expected exactly two {direction} {event_type}",
        )
    check(bool(input_times), "missing audio input")
    coverage = {
        "input_output_overlap": bool(audio_times)
        and any(
            audio_times[0] < event_time_s < audio_times[-1]
            for event_time_s in input_times
        )
    }
    metrics = {
        "input_audio_s": input_byte_count / INPUT_BYTES_PER_S,
        "output_audio_s": output_byte_count / (profile_contract.output_sample_rate * 2),
        "admission_denials": admissions,
        "first_audio_packet_s": (
            audio_times[0] - input_times[0] if audio_times and input_times else None
        ),
        "audio_packet_gap_max_s": max(
            (right - left for left, right in zip(audio_times, audio_times[1:])),
            default=None,
        ),
        "input_output_overlap": coverage["input_output_overlap"],
        "probe_ack_s": probe_ack_s,
        "admission_rejections": 0,
        "responses_created": len(response_states),
        "responses_overlapped_by_speech": len(interrupted),
        "responses_open_at_close": sum(
            response_state.terminal is None
            for response_state in response_states.values()
        ),
    }
    return {
        "failure_kind": "runtime" if violations else None,
        "status": "fail" if violations else "pass",
        "violations": violations,
        "coverage": coverage,
        "metrics": metrics,
    }

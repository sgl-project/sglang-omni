from __future__ import annotations

import logging
import string
from dataclasses import dataclass
from typing import Literal, Mapping

from sglang_omni.pipeline.control_plane import PushSocket
from sglang_omni.proto import ProfilerStartMessage, ProfilerStopMessage

logger = logging.getLogger(__name__)

ALLOWED_TRACE_PATH_PLACEHOLDERS: frozenset[str] = frozenset({"run_id", "stage"})


def format_trace_path_template(
    trace_path_template: str,
    *,
    run_id: str,
    stage: str,
) -> str:
    """Validate placeholders and format a torch trace path template."""
    formatter = string.Formatter()
    try:
        parsed_fields = list(formatter.parse(trace_path_template))
    except ValueError as exc:
        raise ValueError(
            f"Invalid trace_path_template {trace_path_template!r}: {exc}"
        ) from exc

    allowed_placeholders = ", ".join(
        f"{{{name}}}" for name in sorted(ALLOWED_TRACE_PATH_PLACEHOLDERS)
    )
    for _, field_name, format_spec, _ in parsed_fields:
        if field_name is None:
            continue
        elif field_name not in ALLOWED_TRACE_PATH_PLACEHOLDERS:
            raise ValueError(
                f"Invalid trace_path_template {trace_path_template!r}: "
                f"unsupported placeholder {{{field_name}}}; "
                f"allowed placeholders are {allowed_placeholders}"
            )
        else:
            pass
        if format_spec:
            try:
                nested_fields = list(formatter.parse(format_spec))
            except ValueError as exc:
                raise ValueError(
                    f"Invalid trace_path_template {trace_path_template!r}: {exc}"
                ) from exc
            for _, nested_field_name, _, _ in nested_fields:
                if nested_field_name is not None:
                    raise ValueError(
                        f"Invalid trace_path_template {trace_path_template!r}: "
                        f"unsupported placeholder {{{nested_field_name}}} "
                        "in format spec; "
                        f"allowed placeholders are {allowed_placeholders}"
                    )
                else:
                    pass
        else:
            pass

    try:
        return trace_path_template.format(run_id=run_id, stage=stage)
    except (AttributeError, IndexError, KeyError, ValueError) as exc:
        raise ValueError(
            f"Invalid trace_path_template {trace_path_template!r}: {exc}"
        ) from exc


@dataclass
class ProfilerControlClient:
    """Broadcast profiler control messages to stages (no coordinator object needed)."""

    stage_endpoints: dict[str, str]
    socks: dict[str, PushSocket] | None = None

    async def start(self) -> None:
        if self.socks is not None:
            return
        else:
            pass
        self.socks = {}
        for stage_name, endpoint in self.stage_endpoints.items():
            sock = PushSocket(endpoint)
            await sock.connect()
            self.socks[stage_name] = sock
        logger.info("ProfilerControlClient connected to %d stages", len(self.socks))

    async def close(self) -> None:
        if not self.socks:
            return
        else:
            pass
        for sock in self.socks.values():
            sock.close()
        self.socks = None

    async def broadcast_start(
        self,
        run_id: str,
        trace_path_template: str,
        config: Mapping[str, object] | None = None,
        stages: list[str] | None = None,
        event_dir: str | None = None,
        enable_torch: bool = True,
        event_buffer_capacity: int | None = None,
        mode: Literal["performance", "runtime"] = "performance",
        sampling_unit: Literal["request", "session"] | None = None,
        sample_rate: float | None = None,
        max_event_file_bytes: int | None = None,
    ) -> None:
        await self.start()
        assert self.socks is not None
        targets = stages or list(self.socks.keys())
        msg = ProfilerStartMessage(
            run_id=run_id,
            trace_path_template=trace_path_template,
            event_dir=event_dir,
            enable_torch=enable_torch,
            event_buffer_capacity=event_buffer_capacity,
            mode=mode,
            sampling_unit=sampling_unit,
            sample_rate=sample_rate,
            max_event_file_bytes=max_event_file_bytes,
        )
        for s in targets:
            sock = self.socks.get(s)
            if sock is None:
                continue
            else:
                pass
            await sock.send(msg)
        logger.info(
            "Broadcast profiler_start run_id=%s event_dir=%s torch=%s to stages=%s",
            run_id,
            event_dir,
            enable_torch,
            targets,
        )

    async def broadcast_stop(
        self, run_id: str | None = None, stages: list[str] | None = None
    ) -> None:
        """Broadcast stop. run_id=None is a wildcard."""
        await self.start()
        assert self.socks is not None
        targets = stages or list(self.socks.keys())
        msg = ProfilerStopMessage(run_id=run_id)
        for s in targets:
            sock = self.socks.get(s)
            if sock is None:
                continue
            else:
                pass
            await sock.send(msg)
        logger.info("Broadcast profiler_stop run_id=%s to stages=%s", run_id, targets)

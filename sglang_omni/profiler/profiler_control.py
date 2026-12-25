from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal, Mapping

from sglang_omni.pipeline.control_plane import PushSocket
from sglang_omni.proto import ProfilerStartMessage, ProfilerStopMessage

logger = logging.getLogger(__name__)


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
    ) -> list[str]:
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
        signaled_stages: list[str] = []
        for s in targets:
            sock = self.socks.get(s)
            if sock is None:
                continue
            else:
                pass
            await sock.send(msg)
            signaled_stages.append(s)
        logger.info(
            "Broadcast profiler_start run_id=%s event_dir=%s torch=%s to stages=%s",
            run_id,
            event_dir,
            enable_torch,
            signaled_stages,
        )
        return signaled_stages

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

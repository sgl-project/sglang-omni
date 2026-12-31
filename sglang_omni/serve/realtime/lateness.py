# SPDX-License-Identifier: Apache-2.0
"""How far behind its input a native session answers, unit by unit."""

from __future__ import annotations

import logging
import statistics
from collections import deque

logger = logging.getLogger(__name__)

# About one second of 80 ms units.
SUSTAINED_LATE_UNITS = 12


class UnitLatenessMonitor:
    """Ages every unit from the arrival of its last sample to its answer.

    A unit is late when its answer takes longer than max_unanswered_units units last, so input waits outside the pipeline. The monitor only reports; every accepted sample still reaches the model.
    """

    def __init__(self, session_id: str, *, unit_ms: float, sample_rate_hz: int) -> None:
        self.session_id = session_id
        self.unit_ms = unit_ms
        self.max_unanswered_units = 1
        self.sample_rate_hz = sample_rate_hz
        self.arrivals: deque[tuple[int, float]] = deque()
        self.ages_ms: list[float] = []
        self.earliest_arrival_offset_s: float | None = None
        self.max_input_delay_ms = 0.0
        self.max_wait_ms = 0.0
        self.max_run_ms = 0.0
        self.max_queued_output_bytes = 0
        # Arrival, when its input was seen, and start of each unit without an answer yet.
        self.unanswered: deque[tuple[float | None, float]] = deque()
        self.late_units = 0
        self.late_streak = 0
        self.longest_late_streak = 0
        self.is_behind = False

    def input_accepted(self, end_sample: int, now_s: float) -> None:
        """Note when the input up to end_sample arrived, and how late against the client's own pace."""
        self.arrivals.append((end_sample, now_s))
        arrival_offset_s = now_s - end_sample / self.sample_rate_hz
        if (
            self.earliest_arrival_offset_s is None
            or arrival_offset_s < self.earliest_arrival_offset_s
        ):
            self.earliest_arrival_offset_s = arrival_offset_s
        else:
            pass
        self.max_input_delay_ms = max(
            self.max_input_delay_ms,
            (arrival_offset_s - self.earliest_arrival_offset_s) * 1000,
        )

    def unit_started(self, end_sample: int, now_s: float) -> None:
        arrived_s = None
        while self.arrivals and self.arrivals[0][0] < end_sample:
            self.arrivals.popleft()
        if self.arrivals:
            arrived_s = self.arrivals[0][1]
            self.max_wait_ms = max(self.max_wait_ms, (now_s - arrived_s) * 1000)
        else:
            pass
        self.unanswered.append((arrived_s, now_s))

    def unit_answered(self, now_s: float, *, queued_output_bytes: int) -> None:
        self.max_queued_output_bytes = max(
            self.max_queued_output_bytes, queued_output_bytes
        )
        arrived_s, started_s = self.unanswered.popleft()
        if arrived_s is None:
            return
        else:
            age_ms = (now_s - arrived_s) * 1000
        self.max_run_ms = max(self.max_run_ms, (now_s - started_s) * 1000)
        self.ages_ms.append(age_ms)
        late_after_ms = self.unit_ms * self.max_unanswered_units
        if age_ms > late_after_ms:
            self.late_units += 1
            self.late_streak += 1
            self.longest_late_streak = max(self.longest_late_streak, self.late_streak)
        else:
            self.late_streak = 0
        if self.late_streak == SUSTAINED_LATE_UNITS:
            self.is_behind = True
            logger.warning(
                f"Realtime session {self.session_id} is behind real time: "
                f"{self.late_streak} units in a row late, the last by "
                f"{age_ms - late_after_ms:.0f} ms"
            )
        elif self.is_behind and self.late_streak == 0:
            self.is_behind = False
            logger.info(f"Realtime session {self.session_id} caught up with real time")
        else:
            pass

    def summary(self) -> str:
        if not self.ages_ms:
            return "no unit answered"
        else:
            return (
                f"{len(self.ages_ms)} units, {self.late_units} late, longest late run "
                f"{self.longest_late_streak}; age p50 {statistics.median(self.ages_ms):.0f} ms, "
                f"max {max(self.ages_ms):.0f} ms; max wait {self.max_wait_ms:.0f} ms, "
                f"max run {self.max_run_ms:.0f} ms, max input delay "
                f"{self.max_input_delay_ms:.0f} ms, max queued output "
                f"{self.max_queued_output_bytes} bytes"
            )


__all__ = ["SUSTAINED_LATE_UNITS", "UnitLatenessMonitor"]

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging

import pytest

from sglang_omni.serve.realtime.lateness import (
    SUSTAINED_LATE_UNITS,
    UnitLatenessMonitor,
)

UNIT_SAMPLES = 1920
UNIT_S = 0.08


def make_monitor() -> UnitLatenessMonitor:
    return UnitLatenessMonitor("call", unit_ms=80.0, sample_rate_hz=24000)


def answer_units(
    monitor: UnitLatenessMonitor,
    first: int,
    count: int,
    service_s: float,
    free_s: float,
) -> float:
    """Units arriving on the clock, answered one at a time; returns when the last was."""
    for index in range(first, first + count):
        arrived_s = (index + 1) * UNIT_S
        monitor.input_accepted((index + 1) * UNIT_SAMPLES, arrived_s)
        started_s = max(arrived_s, free_s)
        monitor.unit_started((index + 1) * UNIT_SAMPLES, started_s)
        free_s = started_s + service_s
        monitor.unit_answered(free_s, queued_output_bytes=index)
    return free_s


def test_a_unit_answered_within_its_length_is_on_time() -> None:
    monitor = make_monitor()

    answer_units(monitor, 0, 50, 0.070, 0.0)

    assert monitor.late_units == 0
    assert monitor.ages_ms == pytest.approx([70.0] * 50)
    assert monitor.max_wait_ms == pytest.approx(0.0, abs=1e-6)
    assert monitor.max_queued_output_bytes == 49


def test_slow_units_age_by_the_backlog_and_warn_once_until_caught_up(
    caplog: pytest.LogCaptureFixture,
) -> None:
    monitor = make_monitor()

    with caplog.at_level(logging.INFO):
        free_s = answer_units(monitor, 0, SUSTAINED_LATE_UNITS - 1, 0.100, 0.0)
        assert not caplog.records
        free_s = answer_units(monitor, SUSTAINED_LATE_UNITS - 1, 9, 0.100, free_s)
        assert len(caplog.records) == 1
        assert caplog.records[0].levelno == logging.WARNING
        assert monitor.is_behind
        answer_units(monitor, 20, 20, 0.040, free_s)

    assert monitor.ages_ms[:3] == pytest.approx([100.0, 120.0, 140.0])
    assert monitor.max_wait_ms == pytest.approx(400.0)
    assert monitor.max_run_ms == pytest.approx(100.0)
    assert not monitor.is_behind
    assert len(caplog.records) == 2
    assert "caught up" in caplog.records[1].getMessage()


def test_with_two_units_in_the_pipeline_each_answer_ages_the_oldest() -> None:
    monitor = make_monitor()
    monitor.max_unanswered_units = 2
    for index in range(2):
        arrived_s = (index + 1) * UNIT_S
        monitor.input_accepted((index + 1) * UNIT_SAMPLES, arrived_s)
        monitor.unit_started((index + 1) * UNIT_SAMPLES, arrived_s)

    monitor.unit_answered(0.23, queued_output_bytes=0)
    monitor.unit_answered(0.33, queued_output_bytes=0)

    assert monitor.ages_ms == pytest.approx([150.0, 170.0])
    assert monitor.late_units == 1


def test_input_that_arrives_late_is_not_charged_to_the_model() -> None:
    monitor = make_monitor()
    for index, delay_s in enumerate((0.0, 0.3, 0.0)):
        arrived_s = (index + 1) * UNIT_S + delay_s
        monitor.input_accepted((index + 1) * UNIT_SAMPLES, arrived_s)
        monitor.unit_started((index + 1) * UNIT_SAMPLES, arrived_s)
        monitor.unit_answered(arrived_s + 0.05, queued_output_bytes=0)

    assert monitor.max_input_delay_ms == pytest.approx(300.0)
    assert monitor.late_units == 0


def test_a_unit_ages_from_the_append_that_completed_it() -> None:
    monitor = make_monitor()
    for part in range(1, 5):
        monitor.input_accepted(part * UNIT_SAMPLES // 2, part * UNIT_S / 2)

    monitor.unit_started(UNIT_SAMPLES, 0.16)
    monitor.unit_answered(0.20, queued_output_bytes=0)

    assert monitor.ages_ms == pytest.approx([120.0])


def test_a_session_without_input_has_a_summary() -> None:
    assert make_monitor().summary() == "no unit answered"

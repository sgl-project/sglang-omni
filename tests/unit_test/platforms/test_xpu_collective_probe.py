# SPDX-License-Identifier: Apache-2.0
"""The XPU collective probe must reject a dropped collective and agree across every rank.

A regression here would let a TP decode graph capture with collectives that never replay, which
serves wrong tokens silently, so the replay checks and the all-rank MIN are covered directly.
The probe runs against a fake torch.xpu that records the collectives a capture issues and applies
them to CPU tensors on replay.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

import sglang_omni.platforms.xpu as xpu_platform
from sglang_omni.platforms.xpu import (
    PROBE_ROWS,
    XPUOmniPlatform,
    replayed_collectives_match,
)

WORLD_SIZE = 4


def replayed_tensors(world_size: int = WORLD_SIZE):
    """What a recorded all-reduce and all-gather leave behind, given every rank staged 10*(r+1)."""
    staged = [10.0 * (rank + 1) for rank in range(world_size)]
    reduced = torch.full((PROBE_ROWS,), sum(staged))
    gathered = torch.cat([torch.full((PROBE_ROWS,), value) for value in staged])
    return reduced, gathered


def test_a_recorded_replay_matches():
    reduced, gathered = replayed_tensors()

    assert replayed_collectives_match(reduced, gathered, WORLD_SIZE) is True


def test_a_dropped_all_reduce_is_rejected():
    reduced, gathered = replayed_tensors()
    reduced.fill_(
        10.0
    )  # this rank's staged fill, left untouched by a dropped all-reduce

    assert replayed_collectives_match(reduced, gathered, WORLD_SIZE) is False


def test_a_dropped_all_gather_is_rejected():
    reduced, gathered = replayed_tensors()
    gathered.zero_()  # the pre-replay state, left untouched by a dropped all-gather

    assert replayed_collectives_match(reduced, gathered, WORLD_SIZE) is False


class RecordingDevice:
    """torch.xpu and torch.distributed for rank 0 on CPU tensors, recording what a capture issues.

    Every other rank holds (its rank + 1) times this rank's value, as the probe stages it. A
    collective named in dropped is issued during the capture but missing from the replay.
    """

    def __init__(self, *, dropped: frozenset[str], peer_verdict: int) -> None:
        self.dropped = dropped
        self.peer_verdict = peer_verdict
        self.is_capturing = False
        self.recorded: list[Callable[[], object]] = []

    @contextmanager
    def graph(self, graph: object, stream: object) -> Iterator[None]:
        self.is_capturing = True
        yield
        self.is_capturing = False

    def replay(self) -> None:
        for run in self.recorded:
            run()

    def issue(self, name: str, run: Callable[[], object]) -> None:
        if not self.is_capturing:
            run()
        elif name not in self.dropped:
            self.recorded.append(run)
        else:
            pass

    def all_reduce(
        self, tensor: torch.Tensor, op: object = None, group: object = None
    ) -> None:
        if op is torch.distributed.ReduceOp.MIN:
            tensor.clamp_(max=self.peer_verdict)
        else:
            self.issue("all_reduce", lambda: tensor.mul_(sum(range(1, WORLD_SIZE + 1))))

    def all_gather_into_tensor(
        self, output: torch.Tensor, local: torch.Tensor, group: object = None
    ) -> None:
        self.issue(
            "all_gather",
            lambda: output.copy_(
                torch.cat([local * (rank + 1) for rank in range(WORLD_SIZE)])
            ),
        )


def probe_with(
    monkeypatch: pytest.MonkeyPatch,
    *,
    dropped: frozenset[str] = frozenset(),
    peer_verdict: int = 1,
) -> bool:
    fake = RecordingDevice(dropped=dropped, peer_verdict=peer_verdict)
    fake_torch = SimpleNamespace(
        **{
            name: getattr(torch, name)
            for name in ("full", "zeros", "arange", "tensor", "all", "equal")
        },
        device=lambda *args: torch.device("cpu"),
        xpu=SimpleNamespace(
            current_device=lambda: 0,
            synchronize=lambda: None,
            current_stream=lambda: object(),
            Stream=lambda: SimpleNamespace(wait_stream=lambda stream: None),
            XPUGraph=lambda: SimpleNamespace(replay=fake.replay),
            graph=fake.graph,
        ),
    )
    monkeypatch.setattr(xpu_platform, "torch", fake_torch)
    monkeypatch.setattr(
        xpu_platform,
        "dist",
        SimpleNamespace(
            all_reduce=fake.all_reduce,
            all_gather_into_tensor=fake.all_gather_into_tensor,
            barrier=lambda group: None,
            ReduceOp=torch.distributed.ReduceOp,
        ),
    )
    group = SimpleNamespace(
        world_size=WORLD_SIZE,
        rank_in_group=0,
        device_group=object(),
        cpu_group=object(),
    )
    return XPUOmniPlatform().graph_capture_records_collectives(group)


def test_every_rank_accepts_when_both_collectives_replayed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert probe_with(monkeypatch) is True


@pytest.mark.parametrize(
    "dropped",
    [
        frozenset({"all_reduce"}),
        frozenset({"all_gather"}),
        frozenset({"all_reduce", "all_gather"}),
    ],
)
def test_a_collective_missing_from_the_replay_rejects(
    monkeypatch: pytest.MonkeyPatch, dropped: frozenset[str]
) -> None:
    assert probe_with(monkeypatch, dropped=dropped) is False


def test_one_rank_failing_makes_every_rank_reject(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The verdict is MIN-reduced, so a peer that saw a dropped collective vetoes capture."""
    assert probe_with(monkeypatch, peer_verdict=0) is False


def test_a_single_rank_group_skips_the_probe() -> None:
    """One rank issues no collective, so there is nothing to verify and nothing to capture."""
    group = SimpleNamespace(world_size=1, rank_in_group=0)

    assert XPUOmniPlatform().graph_capture_records_collectives(group) is True

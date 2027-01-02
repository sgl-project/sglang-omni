# SPDX-License-Identifier: Apache-2.0
"""Deliver a stage's declared KV byte or fraction budget to SGLang bootstrap.

A stage's engine.kv_cache_bytes or GPU memory fraction budget must reach the
KV-cache configurator without threading new keyword arguments through every
model's factory and engine-builder signature. The stage worker scopes the
budget around the single factory invocation choke point, and
create_sglang_infrastructure consumes it at the single engine construction
choke point, so model files need no per-model plumbing and a newly added model
is covered automatically.
"""

from __future__ import annotations

import threading
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass


class FractionUnsetType:
    """Sentinel type distinguishing an omitted fraction kwarg from explicit None."""


FRACTION_UNSET = FractionUnsetType()


@dataclass
class StageKvBudget:
    stage_name: str
    kv_cache_bytes: int
    consumed: bool = False


@dataclass(frozen=True)
class StageFractionBudget:
    """Optional process-scoped GPU memory fraction budget for one stage."""

    stage_name: str
    stage_fraction: float | None = None
    process_fraction: float | None = None

    def effective_process_fraction(self) -> float | None:
        if self.process_fraction is not None:
            return self.process_fraction
        else:
            return self.stage_fraction

    def effective_stage_fraction(self) -> float | None:
        if self.stage_fraction is not None:
            return self.stage_fraction
        else:
            return self.process_fraction


_local = threading.local()


def current() -> StageKvBudget | None:
    return getattr(_local, "budget", None)


def current_stage_fraction_budget() -> StageFractionBudget | None:
    return getattr(_local, "fraction_budget", None)


def validate_optional_fraction(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    else:
        pass
    fraction = float(value)
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"{name} must be in (0, 1], got {fraction}")
    else:
        return fraction


@contextmanager
def stage_gpu_memory_fraction_budget(
    stage_name: str,
    *,
    stage_fraction: float | None = None,
    process_fraction: float | None = None,
) -> Generator[StageFractionBudget, None, None]:
    """Scope an optional GPU memory fraction budget around one stage bootstrap.

    Unlike stage_kv_cache_budget, this scope does not raise when unconsumed so
    non-KV stages or model-specific overrides can run inside it cleanly.
    """
    active = current_stage_fraction_budget()
    if active is not None:
        raise RuntimeError(
            f"stage_gpu_memory_fraction_budget for stage {stage_name!r} cannot "
            f"nest inside the active scope for stage {active.stage_name!r}"
        )
    else:
        pass
    validated_stage = validate_optional_fraction("stage_fraction", stage_fraction)
    validated_process = validate_optional_fraction("process_fraction", process_fraction)
    if validated_stage is None and validated_process is None:
        raise ValueError(
            f"stage_gpu_memory_fraction_budget for stage {stage_name!r} requires "
            "stage_fraction or process_fraction"
        )
    else:
        pass
    budget = StageFractionBudget(
        stage_name=stage_name,
        stage_fraction=validated_stage,
        process_fraction=validated_process,
    )
    _local.fraction_budget = budget
    try:
        yield budget
    finally:
        _local.fraction_budget = None


def resolve_stage_fraction_budget(
    *,
    stage_fraction: float | None | FractionUnsetType = FRACTION_UNSET,
    process_fraction: float | None | FractionUnsetType = FRACTION_UNSET,
) -> tuple[float | None, float | None]:
    """Resolve effective (stage_fraction, process_fraction) honoring caller overrides.

    Omitted arguments (FRACTION_UNSET) inherit the active StageFractionBudget.
    An explicit caller value, including None, preserves model-specific overrides.
    """
    stage_is_unset = isinstance(stage_fraction, FractionUnsetType)
    process_is_unset = isinstance(process_fraction, FractionUnsetType)
    scoped = current_stage_fraction_budget()

    if stage_is_unset and process_is_unset:
        if scoped is None:
            return None, None
        else:
            return scoped.stage_fraction, scoped.process_fraction
    elif stage_is_unset:
        if process_fraction is None:
            return None, None
        elif scoped is not None and scoped.process_fraction == process_fraction:
            return scoped.stage_fraction, process_fraction
        else:
            return None, process_fraction
    elif process_is_unset:
        if stage_fraction is None:
            return None, None
        elif scoped is not None and scoped.stage_fraction == stage_fraction:
            return stage_fraction, scoped.process_fraction
        else:
            return stage_fraction, None
    else:
        return stage_fraction, process_fraction


@contextmanager
def stage_kv_cache_budget(stage_name: str, kv_cache_bytes: int):
    """Scope a declared KV byte budget around one stage factory invocation.

    Raises on exit when the budget was never consumed: the stage declared
    engine.kv_cache_bytes but its factory did not construct an
    SGLang engine, so honoring the budget is impossible and silently ignoring
    it would fake a guarantee the deployment relies on.
    """
    active = current()
    if active is not None:
        raise RuntimeError(
            f"stage_kv_cache_budget for stage {stage_name!r} cannot nest inside "
            f"the active scope for stage {active.stage_name!r}"
        )
    else:
        pass
    budget = StageKvBudget(stage_name=stage_name, kv_cache_bytes=kv_cache_bytes)
    _local.budget = budget
    try:
        yield
    finally:
        _local.budget = None
    if not budget.consumed:
        raise RuntimeError(
            f"Stage {stage_name!r} declares engine.kv_cache_bytes but its "
            "factory did not build an SGLang engine that consumes a KV byte "
            "budget; remove the setting or place it on a stage with a KV cache"
        )
    else:
        pass


def consume_stage_kv_cache_bytes() -> int | None:
    """Return the scoped budget for engine construction, marking it consumed.

    A second consumption in the same scope raises: two engines each sized to
    the full stage budget would silently commit twice the declared bytes.
    """
    budget = current()
    if budget is None:
        return None
    else:
        pass
    if budget.consumed:
        raise RuntimeError(
            f"Stage {budget.stage_name!r} declares one "
            "engine.kv_cache_bytes budget but its factory constructed "
            "a second SGLang engine; a stage byte budget covers exactly one "
            "engine's KV pool"
        )
    else:
        pass
    budget.consumed = True
    return budget.kv_cache_bytes


def peek_stage_kv_cache_bytes() -> int | None:
    """Return the scoped budget without consuming it."""
    budget = current()
    if budget is None:
        return None
    else:
        pass
    return budget.kv_cache_bytes

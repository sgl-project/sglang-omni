"""Vendor wrapper for sglang.srt.environ.

Patches applied to EnvField:
  - While a scheduler loop runs, the value of a flag in KEPT_FLAGS is kept from its first read until a set, override or clear of any flag. Every other flag is read as before.
"""

from __future__ import annotations

import threading
from collections.abc import Generator
from contextlib import contextmanager

from sglang.srt.environ import EnvField, Envs

FlagValue = (
    bool | int | float | str | tuple[str, ...] | list[object] | dict[str, object] | None
)

KNOWN_FIELD_METHODS = frozenset({"parse", "get", "is_set", "set", "override", "clear"})

# note (ratish): the flags a scheduler thread reads on every step or request; a stage decides each of them before its loop starts.
KEPT_FLAGS = frozenset(
    {
        # checks for CI and tests
        "SGLANG_ENABLE_ASYNC_ASSERT",
        "SGLANG_ENABLE_NAN_LOGITS_CHECK",
        "SGLANG_ENABLE_RUNNING_REQS_CHECK",
        "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY",
        "SGLANG_KV_CANARY_ENABLE_TOKEN_ORACLE",
        "SGLANG_KV_CANARY_ENABLE_VERIFY_TOKEN_ASSERT",
        # trace, debug, logging and simulation switches
        "SGLANG_DSPARK_DEBUG_CONFIDENCE_METRICS",
        "SGLANG_FORCE_COARSE_WAR_BARRIER",
        "SGLANG_LOG_DECODE_GRAPH_KEY",
        "SGLANG_PROFILE_V2",
        "SGLANG_RADIX_FORCE_MISS",
        "SGLANG_SANITIZE_NAN_LOGITS",
        "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS",
        "SGLANG_SIMULATE_UNIFORM_EXPERTS",
        "SGLANG_TRACE_LOGITS_E2E",
        "SGLANG_TRACE_LOGITS_E2E_SYNC",
        "SGLANG_TRACE_SAMPLER_E2E",
        # feature switches
        "SGLANG_DISABLE_OVERLAP_AFTER_PREFILL",
        "SGLANG_DSPARK_EMBED_IN_GRAPH",
        "SGLANG_DSPARK_FOLDED_PROPOSAL",
        "SGLANG_EAGER_INPUT_NO_COPY",
        "SGLANG_ENABLE_DETERMINISTIC_INFERENCE",
        "SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION",
        "SGLANG_ENABLE_GRAPH_POOL_BORROW",
        "SGLANG_ENABLE_MLP_SYNC_METADATA_FILL",
        "SGLANG_ENABLE_OVERLAP_PLAN_STREAM",
        "SGLANG_ENABLE_PREFILL_WAR_READ_DONE",
        "SGLANG_ENABLE_WAITING_PREFIX_REFRESH",
        "SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH",
        "SGLANG_OPT_USE_GUMBEL_SAMPLE",
        "SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM",
        # settings
        "SGLANG_DECODE_PROJECTION_HEADROOM",
        "SGLANG_MAX_BATCH_REQS_PER_HTTP_REQ",
        "SGLANG_RAGGED_VERIFY_MODE",
        "SGLANG_REQ_RUNNING_TIMEOUT",
        "SGLANG_REQ_WAITING_TIMEOUT",
        "SGLANG_SWA_EVICTION_INTERVAL",
        "SGLANG_WAITING_PREFIX_REFRESH_BOOTSTRAP_MAX",
    }
)


class KeptFlagValues:
    """Flag values kept while at least one scheduler loop of the process runs."""

    def __init__(self) -> None:
        self.values: dict[str, FlagValue] = {}
        self.running_loops = 0
        self.writes = 0
        self.lock = threading.Lock()


kept = KeptFlagValues()

field_methods = {
    name
    for name, member in vars(EnvField).items()
    if callable(member) and not name.startswith("_")
}
if field_methods != KNOWN_FIELD_METHODS:
    # note (ratish): a method this module does not know could change a flag without dropping its kept value.
    raise RuntimeError(
        f"EnvField methods changed: {sorted(field_methods ^ KNOWN_FIELD_METHODS)}"
    )
else:
    pass

missing_flags = KEPT_FLAGS - vars(Envs).keys()
if missing_flags:
    raise RuntimeError(f"kept flags no longer defined: {sorted(missing_flags)}")
else:
    pass

field_get = EnvField.get
field_set = EnvField.set
field_clear = EnvField.clear
field_override = EnvField.override


def read_kept_value(self: EnvField) -> FlagValue:
    if kept.running_loops == 0 or self.name not in KEPT_FLAGS:
        return field_get(self)
    else:
        pass
    try:
        return kept.values[self.name]
    except KeyError:
        # note (ratish): a write that lands during the read leaves the value unkept, so the next read sees it.
        writes = kept.writes
        value = field_get(self)
        with kept.lock:
            if writes == kept.writes:
                kept.values[self.name] = value
            else:
                pass
        return value


def drop_kept_values() -> None:
    # note (ratish): a flag's default can read another flag, so a write to one flag drops every kept value.
    with kept.lock:
        kept.values.clear()
        kept.writes += 1


def set_and_drop(self: EnvField, value: FlagValue) -> None:
    field_set(self, value)
    drop_kept_values()


def clear_and_drop(self: EnvField) -> None:
    field_clear(self)
    drop_kept_values()


@contextmanager
def override_and_drop(self: EnvField, value: FlagValue) -> Generator[None, None, None]:
    try:
        with field_override(self, value):
            yield
    finally:
        drop_kept_values()


@contextmanager
def keep_flag_values() -> Generator[None, None, None]:
    """Keep the value of each flag in KEPT_FLAGS between reads until the last scheduler loop of the process ends."""
    with kept.lock:
        kept.running_loops += 1
    try:
        yield
    finally:
        with kept.lock:
            kept.running_loops -= 1
            if kept.running_loops == 0:
                kept.values.clear()
                kept.writes += 1
            else:
                pass


EnvField.get = read_kept_value
EnvField.set = set_and_drop
EnvField.clear = clear_and_drop
EnvField.override = override_and_drop

__all__ = ["keep_flag_values"]

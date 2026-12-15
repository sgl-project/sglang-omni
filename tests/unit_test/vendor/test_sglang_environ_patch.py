# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
from sglang.srt.environ import envs

from sglang_omni.vendor.sglang.environ import keep_flag_values


def test_a_kept_flag_follows_its_own_set_override_and_clear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SGLANG_SWA_EVICTION_INTERVAL", "3")
    flag = envs.SGLANG_SWA_EVICTION_INTERVAL

    with keep_flag_values():
        assert flag.get() == 3
        flag.set(5)
        assert flag.get() == 5
        with flag.override(7):
            assert flag.get() == 7
        assert flag.get() == 5
        flag.clear()
        assert flag.get() == flag.default


def test_a_kept_flag_with_a_computed_default_follows_the_flag_it_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A kept flag whose default reads another flag returns the new default after that flag is overridden."""
    monkeypatch.delenv("SGLANG_ENABLE_RUNNING_REQS_CHECK", raising=False)
    monkeypatch.setenv("SGLANG_IS_IN_CI", "false")
    flag = envs.SGLANG_ENABLE_RUNNING_REQS_CHECK

    with keep_flag_values():
        assert flag.get() is False
        with envs.SGLANG_IS_IN_CI.override(True):
            assert flag.get() is True
        assert flag.get() is False


def test_a_flag_is_kept_only_while_a_scheduler_loop_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SGLANG_SWA_EVICTION_INTERVAL", "3")
    flag = envs.SGLANG_SWA_EVICTION_INTERVAL

    with keep_flag_values():
        with keep_flag_values():
            assert flag.get() == 3
            monkeypatch.setenv("SGLANG_SWA_EVICTION_INTERVAL", "5")
        assert flag.get() == 3

    assert flag.get() == 5
    monkeypatch.setenv("SGLANG_SWA_EVICTION_INTERVAL", "7")
    assert flag.get() == 7


def test_a_flag_outside_the_kept_set_is_read_each_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SGLANG_DETOKENIZER_MAX_STATES", "3")
    flag = envs.SGLANG_DETOKENIZER_MAX_STATES

    with keep_flag_values():
        assert flag.get() == 3
        monkeypatch.setenv("SGLANG_DETOKENIZER_MAX_STATES", "5")
        assert flag.get() == 5

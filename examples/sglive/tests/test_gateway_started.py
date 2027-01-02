"""The supervisor says when a start is over, and the bar then says so for a moment."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from gateway.session import bar_control
from gateway.supervised import Command, SupervisedServer


def test_the_bar_says_it_when_the_supervisor_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        monkeypatch.setattr(bar_control, "STARTED_S", 0)
        gateway = bar_control.BarControl.__new__(bar_control.BarControl)
        gateway.bar = Mock()
        gateway.mic_pending = False
        server = SimpleNamespace(gateway=gateway, wanted_mic=None)
        await SupervisedServer.perform(server, Command(started=True))
        await asyncio.sleep(0.01)
        assert gateway.bar.send.call_args_list == [
            call({"type": "started", "shown": True}),
            call({"type": "started", "shown": False}),
        ]

    asyncio.run(run())

# SPDX-License-Identifier: Apache-2.0
"""A Magenta RealTime 3 checkpoint is recognised by its layout, locally or on the Hub."""

import httpx
from huggingface_hub.errors import RemoteEntryNotFoundError

from sglang_omni.utils import hf
from sglang_omni.utils.hf import (
    MAGENTA_RT3_ARCHITECTURE,
    MAGENTA_RT3_LAYOUT_MARKER,
    try_resolve_arch_from_magenta_rt3_layout,
)

NOT_FOUND = httpx.Response(404, request=httpx.Request("GET", "https://huggingface.co"))


def test_the_local_checkpoint_marks_the_layout(tmp_path):
    assert try_resolve_arch_from_magenta_rt3_layout(str(tmp_path)) is None
    marker = tmp_path / MAGENTA_RT3_LAYOUT_MARKER
    marker.parent.mkdir(parents=True)
    marker.write_bytes(b"")
    assert try_resolve_arch_from_magenta_rt3_layout(str(tmp_path)) == (
        MAGENTA_RT3_ARCHITECTURE
    )


def test_a_hub_repo_resolves_by_the_checkpoint_file(monkeypatch):
    requested: list[str] = []

    def fake_hub_download(*, repo_id: str, filename: str, revision: str | None) -> str:
        requested.append(filename)
        if repo_id == "google/magenta-realtime-3":
            return "/cache/marker"
        else:
            raise RemoteEntryNotFoundError("missing", response=NOT_FOUND)

    monkeypatch.setattr(hf, "hf_hub_download", fake_hub_download)
    assert try_resolve_arch_from_magenta_rt3_layout("google/magenta-realtime-3") == (
        MAGENTA_RT3_ARCHITECTURE
    )
    assert try_resolve_arch_from_magenta_rt3_layout("someone/other-model") is None
    assert requested == [MAGENTA_RT3_LAYOUT_MARKER] * 2

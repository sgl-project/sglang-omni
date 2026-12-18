# SPDX-License-Identifier: Apache-2.0
"""Intel XPU tests for the Index-Echo S2ST speech bridge."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from tests.unit_test.fixtures.accelerator import require_device_streams

projection = pytest.importorskip("sglang_omni.models.index_translate.projection")


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU is required")
def test_xpu_bridge_projects_like_the_host_bridge(tmp_path: Path) -> None:
    """Dubbing projects the translator's hidden states on the XPU, which must give the host projection."""
    device = require_device_streams()
    torch.manual_seed(2026)
    (tmp_path / "bridge").mkdir()
    (tmp_path / "bridge/mapper_config.json").write_text(
        json.dumps(
            {
                "langs": ["en", "zh"],
                "n_lang": 2,
                "d_h": 32,
                "max_len": 8,
                "n_head": 2,
                "d_ff": 32,
                "n_layer": 2,
            }
        )
    )
    layer = nn.TransformerEncoderLayer(16, 2, 32, batch_first=True)
    encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
    weights = {f"encoder.{name}": value for name, value in encoder.state_dict().items()}
    for name, shape in {
        "lang_emb.weight": (2, 16),
        "h_norm.weight": (32,),
        "h_norm.bias": (32,),
        "h_proj.weight": (16, 32),
        "h_proj.bias": (16,),
        "e_norm.weight": (16,),
        "e_norm.bias": (16,),
        "e_proj.weight": (16, 16),
        "e_proj.bias": (16,),
        "pos": (1, 8, 16),
        "out.weight": (16, 16),
        "out.bias": (16,),
    }.items():
        weights[name] = torch.randn(shape)
    save_file(weights, tmp_path / "bridge/mapper.safetensors")

    def word_tokens(
        text: str, add_special_tokens: bool, return_offsets_mapping: bool
    ) -> SimpleNamespace:
        spans = [match.span() for match in re.finditer(r"\S+", text)]
        return SimpleNamespace(input_ids=list(range(len(spans))), offset_mapping=spans)

    hidden = torch.randn(3, 32).to(torch.bfloat16)
    embedding = torch.randn(4, 16)
    outputs = []
    for placement in (torch.device("cpu"), device):
        bridge = object.__new__(projection.SpeechProjection)
        bridge.mapper = projection.Hidden2CV(tmp_path).to(placement).eval()
        bridge.tokenizer = word_tokens
        bridge.embedding = embedding
        outputs.append(
            bridge.project(
                "one two three four",
                "en",
                hidden.to(placement),
                [(0, 7), (8, 13), (14, 18)],
            )
        )
    assert outputs[1].device.type == "cpu"
    # note (anupa): 20 seeds on Arc Pro B60 differed by at most 1.9e-5 absolute and 3e-5 relative.
    torch.testing.assert_close(outputs[1], outputs[0], atol=1e-4, rtol=1e-4)

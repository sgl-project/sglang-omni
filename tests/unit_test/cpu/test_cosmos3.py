# SPDX-License-Identifier: Apache-2.0
"""Cosmos3 native generation on an AMX CPU."""

import json
import os
import subprocess
import sys

import pytest
from sglang.srt.utils import cpu_has_amx_support

from sglang_omni.models.cosmos3.config import Cosmos3PipelineConfig

pytestmark = pytest.mark.skipif(
    os.environ.get("SGLANG_USE_CPU_ENGINE") != "1", reason="CPU engine only"
)

NATIVE_WORKER = r"""
import json, sys, tempfile
from types import SimpleNamespace

import torch
from sglang.multimodal_gen.runtime.platforms import initialize_current_platform

initialize_current_platform()
from sglang.multimodal_gen.runtime.platforms import plugins
from sglang_omni.native_generation import cancellation

directory = tempfile.mkdtemp(dir=sys.argv[1])
with cancellation.activation_environment(directory, json.loads(sys.argv[2])):
    plugins.load_plugins()
    plugins.apply_plugin_hooks()

from sglang.multimodal_gen.runtime.layers.linear import ReplicatedLinear
from sglang.multimodal_gen.runtime.loader import fsdp_load
from sglang.multimodal_gen.runtime.models.dits.cosmos3video import (
    Cosmos3OmniTransformer,
    Cosmos3TimestepEmbedder,
)

torch.manual_seed(0)
transformer = Cosmos3OmniTransformer.__new__(Cosmos3OmniTransformer)
torch.nn.Module.__init__(transformer)
transformer.hf_config = {}
transformer.modelopt_fp8_checkpoint = False
transformer.rope_theta = 10000.0
transformer.language_model = torch.nn.Module()
transformer.language_model.rotary_emb = torch.nn.Module()
transformer.language_model.rotary_emb.head_dim = 8
transformer.language_model.embed_tokens = torch.nn.Embedding(4, 64)
transformer.time_embedder = Cosmos3TimestepEmbedder(64)
transformer.proj_in = ReplicatedLinear(32, 64)
transformer.proj_out = ReplicatedLinear(64, 32)
transformer.attention_projection = ReplicatedLinear(64, 64)
transformer.to(torch.bfloat16)
for parameter in transformer.parameters():
    parameter.data.normal_(std=0.1)
timesteps = torch.tensor([10.0, 900.0])
latents, hidden_states = torch.randn(3, 32), torch.randn(3, 64)


def outputs(dtype):
    return (
        transformer.time_embedder(timesteps),
        transformer.proj_in(latents.to(dtype))[0].float(),
        transformer.proj_out(hidden_states.to(dtype))[0].float(),
        transformer.attention_projection(hidden_states.to(dtype))[0].float(),
    )


transformer.float()
expected = outputs(torch.float32)
transformer.to(torch.bfloat16)
packed_when_quantized_only = []
for model in (transformer, torch.nn.Sequential(transformer.attention_projection)):
    fsdp_load.process_model_weights_after_loading(model, None, quantized_only=True)
    packed_when_quantized_only.append(
        getattr(transformer.attention_projection, "use_intel_amx_backend", False)
    )
fsdp_load.process_model_weights_after_loading(transformer, None)
transformer.post_load_weights()
errors = [
    float((actual - wanted).abs().max())
    for actual, wanted in zip(outputs(torch.bfloat16), expected, strict=True)
]
print(json.dumps({
    "errors": errors,
    "packed": transformer.attention_projection.use_intel_amx_backend,
    "packed_when_quantized_only": packed_when_quantized_only,
}))
"""


@pytest.mark.skipif(not cpu_has_amx_support(), reason="native packs only for AMX")
def test_timestep_and_latent_projections_survive_native_loading(tmp_path):
    worker_plugins = Cosmos3PipelineConfig(
        model_path="checkpoint"
    ).stage_factory_kwargs("generation")["worker_plugins"]
    environment = {
        name: value for name, value in os.environ.items() if name != "SGLANG_PLUGINS"
    }
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            NATIVE_WORKER,
            str(tmp_path),
            json.dumps(worker_plugins),
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    assert max(result["errors"]) < 0.02
    assert result["packed"] is True
    assert result["packed_when_quantized_only"] == [False, False]

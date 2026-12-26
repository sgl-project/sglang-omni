# SPDX-License-Identifier: Apache-2.0
"""The language model of LLaVA-OneVision-2.5: its weights, and what a step runs on and may sample."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.models import qwen3_5
from sglang.srt.runtime_context import get_context, get_parallel
from torch import nn
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from sglang_omni.model_runner.prefill_inputs import get_omni_prefill_inputs
from sglang_omni.models.llava_onevision2_5 import language_model_runner
from sglang_omni.models.llava_onevision2_5.hf_config import LlavaOnevision25Config
from sglang_omni.models.llava_onevision2_5.language_model import (
    LlavaOnevision25LanguageModel,
)
from sglang_omni.models.llava_onevision2_5.language_model_runner import (
    LlavaOnevision25ModelRunner,
)
from sglang_omni.platforms import current_platform
from sglang_omni.proto.session import TimedChunk
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.sglang_backend.request_data import (
    EmbeddingSpan,
    splice_embedding_spans,
)
from sglang_omni.scheduling.types import SchedulerRequest
from tests.unit_test.fixtures.llava_onevision_model import CONTROL_TOKEN_IDS
from tests.unit_test.fixtures.llava_onevision_session import IDENTITY, live_step


@pytest.mark.parametrize("fault", [None, "missing", "unexpected"])
def test_the_checkpoint_loads_whole_or_not_at_all(
    fault: str | None, checkpoint_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SGLang only logs a weight it does not know, and takes a fused weight for loaded when one of its parts arrived."""
    config = json.loads((checkpoint_directory / "config.json").read_text())
    text_settings = config["text_config"] | {
        "vocab_size": 64,
        "hidden_size": 64,
        "intermediate_size": 96,
        "layer_types": config["text_config"]["layer_types"][:4],
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 8,
    }
    # note (Yanchuan): the text model of transformers names its weights as the checkpoint does, but for the prefix.
    library_model = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**text_settings))
    weights = {
        name.replace("model.", "model.language_model.", 1): torch.randn(weight.shape)
        for name, weight in library_model.state_dict().items()
    }
    weights["model.visual.layernorm_pre.weight"] = torch.ones(8)
    attention = "model.language_model.layers.3.self_attn"
    parts = [weights[f"{attention}.{part}_proj.weight"] for part in "qkv"]
    if fault == "missing":
        names = ["lm_head.weight", f"{attention}.k_proj.weight"]
        for name in names:
            weights.pop(name)
    elif fault == "unexpected":
        names = ["model.language_model.layers.0.extra.weight", "mtp.norm.weight"]
        weights |= {name: torch.ones(1) for name in names}
    else:
        names = []
    # note (Yanchuan): the rotary embedding holds no weights, and a host without an accelerator has no kernel for it.
    monkeypatch.setattr(qwen3_5, "get_rope", lambda **settings: nn.Identity())
    one_rank = SimpleNamespace(
        world_size=1, rank_in_group=0, is_first_rank=True, is_last_rank=True
    )
    with (
        get_context().override_server_args(max_running_requests=2),
        get_parallel().override(
            tp_rank=0, pp_rank=0, attn_tp_rank=0, pp_group=one_rank
        ),
    ):
        model = LlavaOnevision25LanguageModel(
            LlavaOnevision25Config(text_config=text_settings)
        )

    if fault is None:
        model.load_weights(iter(weights.items()))
        assert torch.equal(model.model.layers[3].qkv_proj.weight, torch.cat(parts))
        assert torch.equal(model.lm_head.weight, weights["lm_head.weight"])
    else:
        message = re.escape(f"{fault} weights {names}")
        with pytest.raises(RuntimeError, match=message):
            model.load_weights(iter(weights.items()))


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch) -> LlavaOnevision25ModelRunner:
    monkeypatch.setattr(
        current_platform, "get_device", lambda index: torch.device("cpu")
    )
    embedding = nn.Embedding(20, 4, dtype=torch.bfloat16).requires_grad_(False)
    model = SimpleNamespace(get_input_embeddings=lambda: embedding)
    return LlavaOnevision25ModelRunner(
        SimpleNamespace(gpu_id=0, model_runner=SimpleNamespace(model=model)),
        SGLangOutputProcessor(),
    )


def test_a_prefill_takes_the_frames_in_its_window_and_looks_at_no_others(
    runner: LlavaOnevision25ModelRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A step carries the frames of its whole history, and its cached prefix can end inside one."""
    frame_count, pad = 1024, 9
    frames = torch.randn(frame_count, 3, 4)
    history = [
        EmbeddingSpan(start=4 * index + 1, end=4 * index + 4, input_embeds=frame)
        for index, frame in enumerate(frames)
    ]
    splice = Mock(wraps=splice_embedding_spans)
    monkeypatch.setattr(language_model_runner, "splice_embedding_spans", splice)
    data = SimpleNamespace(session_embedding_spans=history)
    forward_batch = SimpleNamespace(
        input_ids=torch.tensor([pad, 1, pad, pad, pad, 5]),
        extend_prefix_lens_cpu=[4 * frame_count - 5, 4 * frame_count],
        extend_seq_lens_cpu=[5, 1],
        replace_embeds=None,
    )

    runner.before_prefill(
        forward_batch,
        None,
        [SchedulerRequest(request_id=name, data=data) for name in ("step", "answer")],
    )

    tokens = runner.model.get_input_embeddings().weight.float()
    expected = [frames[-2, 2:], tokens[1:2], frames[-1], tokens[5:6]]
    rows = get_omni_prefill_inputs(forward_batch).input_embeds
    assert torch.equal(rows, torch.cat(expected).bfloat16())
    assert [len(call.args[2]) for call in splice.call_args_list] == [2, 0]


def test_a_control_step_can_sample_its_controls_only(
    runner: LlavaOnevision25ModelRunner, scheduler: OmniScheduler
) -> None:
    """Steps as the adapter builds them on both sides of an answer in one batch."""
    controls = list(CONTROL_TOKEN_IDS.values())
    adapter, chunk = scheduler.session_bridge.adapter, TimedChunk("video", 0, 0, 0, {})
    payload = live_step(scheduler, 0, "silence")
    adapter.prepare_unit(IDENTITY, chunk, payload)
    step = adapter.build(IDENTITY, chunk, payload)
    batch = [
        SchedulerRequest(request_id="request", data=data)
        for data in (step, SimpleNamespace(allowed_token_ids=()), step)
    ]
    logits = torch.randn(3, 248320)
    output = LogitsProcessorOutput(next_token_logits=logits.clone())

    runner.process_sampling_logits(output, batch)

    masked = output.next_token_logits
    for row in (0, 2):
        assert masked[row].isfinite().nonzero().flatten().tolist() == controls
        assert torch.equal(masked[row, controls], logits[row, controls])
    assert torch.equal(masked[1], logits[1])

# SPDX-License-Identifier: Apache-2.0
"""Text thinkers serve the token that their exact output scores choose."""

from __future__ import annotations

from types import ModuleType, SimpleNamespace

import pytest
import torch
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.runtime_context import get_context

from sglang_omni.models.minicpm_o import stages as minicpm_o_stages
from sglang_omni.models.qwen3_omni import stages as qwen3_omni_stages


class ServerArgsBuilt(Exception):
    pass


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("stages", [minicpm_o_stages, qwen3_omni_stages])
def test_a_thinker_serves_the_token_with_the_best_exact_score(
    monkeypatch: pytest.MonkeyPatch, stages: ModuleType
) -> None:
    """Scores above 64 rounded to bf16 would tie close tokens and serve the lower id."""
    server_args: dict[str, str | int | float | bool | None] = {}

    def record_server_args(
        model_path: str, **kwargs: str | int | float | bool | None
    ) -> None:
        server_args.update(kwargs)
        raise ServerArgsBuilt

    monkeypatch.setattr(stages, "build_sglang_server_args", record_server_args)
    with pytest.raises(ServerArgsBuilt):
        stages.create_sglang_thinker_executor_from_config("dummy")
    generator = torch.Generator("cuda").manual_seed(0)
    lm_head = torch.nn.Embedding(8192, 64, dtype=torch.bfloat16, device="cuda")
    lm_head.weight.data.normal_(generator=generator)
    hidden_states = 4 * torch.randn(
        1024, 64, dtype=torch.bfloat16, device="cuda", generator=generator
    )

    with get_context().override_server_args(
        enable_fp32_lm_head=server_args.get("enable_fp32_lm_head", False)
    ):
        logits = LogitsProcessor(
            SimpleNamespace(vocab_size=8192)
        )._compute_lm_head(  # noqa: leading-underscore  # upstream name
            hidden_states, lm_head
        )

    exact_logits = hidden_states.double() @ lm_head.weight.double().T
    assert torch.equal(logits.argmax(-1), exact_logits.argmax(-1))

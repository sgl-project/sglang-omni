# SPDX-License-Identifier: Apache-2.0
"""Thinker request assembly and terminal decode checks."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
from sglang.srt.managers.schedule_batch import Modality
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from sglang_omni.models.index_translate.omni.components.decoder import (
    IndexOmniDetokenizer,
)
from sglang_omni.models.index_translate.omni.components.preprocessor import (
    media_pad_value,
)
from sglang_omni.models.index_translate.omni.payload_types import IndexOmniPipelineState
from sglang_omni.models.index_translate.omni.request_builders import (
    IndexOmniThinkerRequestBuilder,
    IndexOmniThinkerResultAdapter,
)
from sglang_omni.proto import OmniRequest, StagePayload


def find_test_model_path() -> Path:
    override = os.environ.get("INDEX_OMNI_TEST_MODEL")
    if override:
        return Path(override)
    else:
        return (
            Path(__file__).resolve().parents[3]
            / "models"
            / "Index-Translate-omni-2B-FP8"
        )


def load_tokenizer() -> PreTrainedTokenizerBase:
    model_path = find_test_model_path()
    if not (model_path / "tokenizer.json").is_file():
        pytest.skip(f"Index-Omni tokenizer not available at {model_path}")
    else:
        pass
    return AutoTokenizer.from_pretrained(str(model_path))


def test_thinker_request_builder_attaches_precomputed_image_embeddings():
    tokenizer = load_tokenizer()
    builder = IndexOmniThinkerRequestBuilder(tokenizer=tokenizer, max_new_tokens=8)
    identity = bytes.fromhex("11" * 32)
    pad_value = media_pad_value(Modality.IMAGE, identity)
    media = {
        "identity": identity.hex(),
        "offsets": [(2, 2)],
        "num_tokens": 1,
        "token_id": 10,
        "cache_key": identity.hex(),
        "modality": "image",
    }
    state = IndexOmniPipelineState(
        prompt={
            "input_ids": torch.tensor([1, 2, pad_value, 3], dtype=torch.long),
            "prompt_text": "",
            "mrope_positions": torch.zeros(3, 4, dtype=torch.long),
            "mrope_position_delta": torch.zeros(1, 1, dtype=torch.long),
        },
        media={"image": media},
        thinker_inputs={
            "model_inputs": {"image_embeds": torch.zeros(1, 8)},
            "media": {"image": media},
        },
        generation={"max_new_tokens": 8, "temperature": 0.0},
        response={"target_language": "en", "duration_s": 0.0, "kind": "image"},
    )
    payload = StagePayload(
        request_id="image-request",
        request=OmniRequest(inputs=None, params={}),
        data=state.to_dict(),
    )
    request = builder(payload)
    # SGLang Req.check_stop expects its own tokenizer wrapper; the request
    # carries stop_token_ids in SamplingParams instead.
    assert request.req.tokenizer is None
    multimodal = request.req.multimodal_inputs
    assert multimodal is not None
    assert request.req.origin_input_ids[2] == pad_value
    assert len(multimodal.mm_items) == 1
    assert multimodal.mm_items[0].pad_value == pad_value
    assert multimodal.mm_items[0].offsets == [(2, 2)]
    assert tuple(multimodal.mm_items[0].precomputed_embeddings.shape) == (1, 8)
    assert multimodal.im_token_id == 10
    assert multimodal.num_image_tokens == 1


def test_thinker_request_builder_attaches_precomputed_audio_embeddings():
    tokenizer = load_tokenizer()
    builder = IndexOmniThinkerRequestBuilder(tokenizer=tokenizer, max_new_tokens=8)
    identity = bytes.fromhex("22" * 32)
    pad_value = media_pad_value(Modality.AUDIO, identity)
    media = {
        "identity": identity.hex(),
        "offsets": [(1, 2)],
        "num_tokens": 2,
        "token_id": 5,
        "cache_key": "audio-key",
        "modality": "audio",
    }
    state = IndexOmniPipelineState(
        prompt={
            "input_ids": torch.tensor([1, pad_value, 2], dtype=torch.long),
            "prompt_text": "",
            "mrope_positions": torch.zeros(3, 3, dtype=torch.long),
            "mrope_position_delta": torch.zeros(1, 1, dtype=torch.long),
        },
        thinker_inputs={
            "model_inputs": {"audio_embeds": torch.zeros(2, 8)},
            "media": {"audio": media},
        },
        generation={"max_new_tokens": 8, "temperature": 0.0},
        response={"target_language": "en", "duration_s": 0.0, "kind": "audio"},
    )
    payload = StagePayload(
        request_id="audio-request",
        request=OmniRequest(inputs=None, params={}),
        data=state.to_dict(),
    )
    request = builder(payload)
    multimodal = request.req.multimodal_inputs
    assert multimodal is not None
    assert request.req.origin_input_ids[1] == pad_value
    assert len(multimodal.mm_items) == 1
    assert multimodal.mm_items[0].modality == Modality.AUDIO
    assert multimodal.mm_items[0].pad_value == pad_value
    assert multimodal.audio_token_id == 5
    assert multimodal.num_image_tokens == 2


def test_detokenizer_builds_terminal_result():
    tokenizer = load_tokenizer()
    token_ids = tokenizer.encode("hello world", add_special_tokens=False)
    state = IndexOmniPipelineState(
        prompt={
            "input_ids": torch.tensor([1, 2, 3], dtype=torch.long),
            "prompt_text": "",
        },
        thinker_out={
            "output_ids": token_ids,
            "step": len(token_ids),
            "is_final": True,
            "finish_reason": "stop",
            "extra_model_outputs": {},
        },
        response={
            "target_language": "en",
            "duration_s": 4.5,
            "kind": "audio",
            "engine_time_s": 0.25,
        },
    )
    payload = StagePayload(
        request_id="decode-request",
        request=OmniRequest(inputs=None, params={}),
        data=state.to_dict(),
    )
    result = IndexOmniDetokenizer(tokenizer=tokenizer)(payload)
    assert result.data["text"] == "hello world"
    assert result.data["modality"] == "text"
    assert result.data["target_language"] == "en"
    assert result.data["duration_s"] == 4.5
    assert result.data["finish_reason"] == "stop"
    assert result.data["usage"]["prompt_tokens"] == 3
    assert result.data["usage"]["completion_tokens"] == len(token_ids)
    assert result.data["usage"]["engine_time_s"] == 0.25
    assert set(result.data["usage"]) == {
        "prompt_tokens",
        "completion_tokens",
        "engine_time_s",
    }


def test_thinker_result_adapter_returns_terminal_result():
    tokenizer = load_tokenizer()
    state = IndexOmniPipelineState(
        prompt={
            "input_ids": torch.tensor([1, 2, 3], dtype=torch.long),
            "prompt_text": "hello",
        },
        generation={"max_new_tokens": 8, "temperature": 0.0},
        response={"target_language": "en", "duration_s": 0.5, "kind": "text"},
    )
    payload = StagePayload(
        request_id="terminal-request",
        request=OmniRequest(inputs=None, params={}),
        data=state.to_dict(),
    )
    request = IndexOmniThinkerRequestBuilder(
        tokenizer=tokenizer,
        max_new_tokens=8,
    )(payload)
    request.output_ids = tokenizer.encode("hello world", add_special_tokens=False)
    request.finish_reason = "stop"
    result = IndexOmniThinkerResultAdapter(tokenizer=tokenizer)(request)
    assert result.data["text"] == "hello world"
    assert result.data["modality"] == "text"
    assert result.data["target_language"] == "en"
    assert result.data["duration_s"] == 0.5
    assert result.data["finish_reason"] == "stop"
    assert result.data["usage"]["prompt_tokens"] == 3
    assert result.data["usage"]["completion_tokens"] == len(request.output_ids)
    assert "engine_time_s" in result.data["usage"]

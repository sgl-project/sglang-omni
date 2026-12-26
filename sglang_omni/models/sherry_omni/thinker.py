# SPDX-License-Identifier: Apache-2.0
"""Qwen4 language-only configuration and positional audio overrides."""

import torch
from sglang.srt.configs.qwen4_exp import Qwen4ExpConfig
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration
from sglang.srt.multimodal.modality import Modality
from sglang.srt.sampling.sampling_params import SamplingParams

from sglang_omni.models.sherry_omni.prompt import inject_audio, prepare_prompt


def thinker_config(snapshot: dict) -> Qwen4ExpConfig:
    text = dict(snapshot["thinker_config"])
    text["ple_offload_embedding"] = True
    text["ple_offload_backend"] = "pinned"
    quantization = snapshot.get("quantization_config")
    if quantization:
        if quantization["quant_method"] not in ("fp8", "modelopt"):
            raise ValueError("Unsupported SherryOmni expert quantization")
        else:
            pass
        text["ple_embedding_dtype"] = "float8_e4m3fn"
    else:
        pass
    config = Qwen4ExpConfig(
        text_config=text,
        language_model_only=True,
        architectures=["Qwen4ExpForConditionalGeneration"],
    )
    if quantization:
        config.quantization_config = quantization.copy()
    else:
        pass
    return config


def build_request(
    request_id: str,
    tokens: list[int],
    clips: list[torch.Tensor],
    sampling: SamplingParams,
    vocab_size: int = 248320,
) -> Req:
    if any(token < 0 or token >= vocab_size for token in tokens):
        raise ValueError("Token outside SherryOmni vocabulary")
    else:
        pass
    prompt = prepare_prompt(tokens, clips, sampling.max_new_tokens)
    request = Req(
        rid=request_id,
        origin_input_text="",
        origin_input_ids=prompt.input_ids,
        sampling_params=sampling,
        vocab_size=vocab_size,
        extra_key=prompt.cache_key,
    )
    if prompt.spans:
        request.multimodal_inputs = MultimodalInputs(
            audio_token_id=248076,
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.AUDIO,
                    offsets=[(start, start + len(clip) - 1)],
                    precomputed_embeddings=clip,
                )
                for start, clip in prompt.spans
            ],
        )
    else:
        pass
    return request


class SherryThinker(Qwen4ExpForConditionalGeneration):
    """Use Qwen4's original token IDs for PLE while replacing acoustic rows."""

    @torch.no_grad()
    def forward(
        self,
        input_ids,
        positions,
        forward_batch,
        pp_proxy_tensors=None,
    ):
        if (
            not forward_batch.forward_mode.is_extend()
            or not forward_batch.contains_mm_inputs()
        ):
            return super().forward(
                input_ids, positions, forward_batch, pp_proxy_tensors=pp_proxy_tensors
            )
        else:
            pass
        input_embeds = self.model.embed_tokens(input_ids)
        cursor = 0
        for media, start, length in zip(
            forward_batch.mm_inputs,
            forward_batch.extend_prefix_lens_cpu,
            forward_batch.extend_seq_lens_cpu,
            strict=True,
        ):
            if media is not None:
                for item in media.mm_items:
                    inject_audio(
                        input_embeds[cursor : cursor + length],
                        start,
                        item.offsets[0][0],
                        item.precomputed_embeddings,
                    )
            else:
                pass
            cursor += length
        hidden = self.model(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            input_embeds=input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        return self.logits_processor(input_ids, hidden, self.lm_head, forward_batch)

# SPDX-License-Identifier: Apache-2.0
"""Stage-aware token constraints and sampling for ACE Music generation."""

from collections import Counter
from collections.abc import Sequence

import torch
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor

from sglang_omni.models.ace_music_flash.constants import (
    SAMPLING_DEFAULTS,
    STAGE_TOKEN_LIMITS,
)

AceMusicFlashProcessorValue = int | float | bool | list[int] | Req
AceMusicFlashProcessorParams = dict[str, AceMusicFlashProcessorValue]


def marker_position(token_ids: Sequence[int], marker: Sequence[int]) -> int:
    for start in range(len(token_ids) - len(marker), -1, -1):
        if all(
            token_ids[start + offset] == token for offset, token in enumerate(marker)
        ):
            return start
        else:
            pass
    return -1


def marker_prefix_length(token_ids: Sequence[int], marker: Sequence[int]) -> int:
    for length in range(min(len(token_ids), len(marker) - 1), 0, -1):
        if all(
            token_ids[len(token_ids) - length + offset] == marker[offset]
            for offset in range(length)
        ):
            return length
        else:
            pass
    return 0


class AceMusicFlashLogitsProcessor(CustomLogitProcessor):
    """Apply ACE's stage bounds, sampling defaults, and repetition penalty."""

    def __call__(
        self,
        logits: torch.Tensor,
        custom_param_list: list[AceMusicFlashProcessorParams] | None = None,
    ) -> torch.Tensor:
        if custom_param_list is None:
            raise ValueError("ACE Music logits processor requires per-request settings")
        elif logits.shape[0] != len(custom_param_list):
            raise ValueError("ACE Music logits rows do not match request settings")
        else:
            pass
        for request_logits, parameters in zip(logits, custom_param_list, strict=True):
            request = parameters["__req__"]
            if not isinstance(request, Req):
                raise TypeError("ACE Music logits processor requires an SGLang request")
            else:
                pass
            output_ids = request.output_ids
            think_end_ids = parameters["think_end_ids"]
            abc_end_ids = parameters["abc_end_ids"]
            think_end_position = marker_position(output_ids, think_end_ids)
            use_abc = bool(parameters["use_abc"])
            abc_end_position = (
                marker_position(
                    output_ids[think_end_position + len(think_end_ids) :], abc_end_ids
                )
                if think_end_position >= 0 and use_abc
                else -1
            )
            if think_end_position < 0:
                stage = "plan"
                think_start_ids = parameters["think_start_ids"]
                think_start_position = marker_position(output_ids, think_start_ids)
                stage_start = (
                    think_start_position + len(think_start_ids)
                    if think_start_position >= 0
                    else 0
                )
                stage_limit = STAGE_TOKEN_LIMITS[stage]
            elif use_abc and abc_end_position < 0:
                stage = "abc"
                stage_start = think_end_position + len(think_end_ids)
                stage_limit = STAGE_TOKEN_LIMITS[stage]
            else:
                stage = "music"
                if abc_end_position >= 0:
                    stage_start = (
                        think_end_position
                        + len(think_end_ids)
                        + abc_end_position
                        + len(abc_end_ids)
                    )
                else:
                    stage_start = think_end_position + len(think_end_ids)
                stage_limit = int(parameters["max_music_tokens"])
            if stage == "music":
                stage_count = sum(
                    int(parameters["music_token_start"])
                    <= token_id
                    <= int(parameters["music_token_end"])
                    for token_id in output_ids[stage_start:]
                )
            else:
                stage_count = len(output_ids) - stage_start
            policy = SAMPLING_DEFAULTS[stage]
            if stage == "music":
                temperature = float(parameters["music_temperature"])
                top_p = float(parameters["music_top_p"])
                top_k = int(parameters["music_top_k"])
            else:
                temperature = float(policy["temperature"])
                top_p = float(policy["top_p"])
                top_k = int(policy["top_k"])
            penalty = float(policy["penalty"])
            marker_to_finish = (
                think_end_ids
                if stage == "plan"
                else abc_end_ids if stage == "abc" else []
            )
            if marker_to_finish and stage_count >= stage_limit:
                matched_length = marker_prefix_length(output_ids, marker_to_finish)
                request_logits.fill_(float("-inf"))
                request_logits[marker_to_finish[matched_length]] = 0.0
            elif stage == "music" and stage_count >= stage_limit:
                request_logits.fill_(float("-inf"))
                request_logits[int(parameters["eos_token_id"])] = 0.0
            else:
                eos_token = int(parameters["eos_token_id"])
                music_start = int(parameters["music_token_start"])
                music_end = int(parameters["music_token_end"]) + 1
                if stage == "music":
                    request_logits[:eos_token] = float("-inf")
                    request_logits[eos_token + 1 : music_start] = float("-inf")
                    request_logits[music_end:] = float("-inf")
                    if stage_count < 2:
                        request_logits[eos_token] = float("-inf")
                    else:
                        pass
                else:
                    request_logits[music_start:music_end] = float("-inf")
                    request_logits[eos_token] = float("-inf")
                penalty_window = int(policy["window"])
                if penalty_window > 0:
                    window_start = max(stage_start, len(output_ids) - penalty_window)
                    occurrences = Counter(output_ids[window_start:])
                    if occurrences:
                        unique_ids = torch.tensor(
                            list(occurrences),
                            dtype=torch.long,
                            device=request_logits.device,
                        )
                        factors = request_logits.new_tensor(
                            [penalty**count for count in occurrences.values()],
                            dtype=torch.float32,
                        )
                        recent_logits = request_logits.index_select(
                            -1, unique_ids
                        ).float()
                        adjusted_logits = torch.where(
                            recent_logits < 0,
                            recent_logits * factors,
                            recent_logits / factors,
                        )
                        request_logits.index_copy_(
                            -1, unique_ids, adjusted_logits.to(request_logits.dtype)
                        )
                    else:
                        pass
                else:
                    pass
                top_k_values, top_k_indices = request_logits.topk(top_k, dim=-1)
                top_k_values.div_(temperature)
                if top_p < 1.0:
                    probabilities = torch.softmax(top_k_values, dim=-1)
                    remove = probabilities.cumsum(dim=-1) - probabilities > top_p
                    top_k_values.masked_fill_(remove, float("-inf"))
                else:
                    pass
                request_logits.fill_(float("-inf"))
                request_logits.scatter_(-1, top_k_indices, top_k_values)
        return logits


__all__ = [
    "AceMusicFlashLogitsProcessor",
    "AceMusicFlashProcessorParams",
    "AceMusicFlashProcessorValue",
    "marker_position",
]

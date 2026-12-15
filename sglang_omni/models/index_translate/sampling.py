# SPDX-License-Identifier: Apache-2.0
"""Sampling parameter validation shared by Index-Translate request builders."""

from __future__ import annotations

from collections.abc import Mapping

from sglang.srt.sampling.sampling_params import SamplingParams


def sampling_number(
    params: Mapping[str, object],
    parameter_name: str,
    default: float,
) -> float:
    value = params.get(parameter_name)
    if value is None:
        return default
    else:
        pass
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            "Invalid Index-Translate sampling parameter "
            f"{parameter_name}: expected a number, "
            f"got {value!r}"
        )
    else:
        return float(value)


def sampling_integer(
    params: Mapping[str, object],
    parameter_name: str,
    default: int,
) -> int:
    value = params.get(parameter_name)
    if value is None:
        return default
    else:
        pass
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            "Invalid Index-Translate sampling parameter "
            f"{parameter_name}: expected an integer, "
            f"got {value!r}"
        )
    else:
        return value


def sampling_integer_or_none(
    params: Mapping[str, object],
    parameter_name: str,
) -> int | None:
    value = params.get(parameter_name)
    if value is None:
        return None
    elif isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            "Invalid Index-Translate sampling parameter "
            f"{parameter_name}: expected an integer, "
            f"got {value!r}"
        )
    else:
        return value


def resolve_sampling_params(
    params: Mapping[str, object],
    *,
    max_new_tokens: int,
    stop_token_ids: list[int],
    vocab_size: int,
    model_name: str,
) -> SamplingParams:
    unsupported = [
        key for key in ("stop", "stop_token_ids", "stage_sampling") if params.get(key)
    ]
    if unsupported:
        raise ValueError(
            f"{model_name} request rejected: unsupported sampling option(s) "
            f"{', '.join(unsupported)}"
        )
    else:
        pass
    try:
        sampling = SamplingParams(
            max_new_tokens=max_new_tokens,
            temperature=sampling_number(params, "temperature", 0.0),
            top_p=sampling_number(params, "top_p", 1.0),
            top_k=sampling_integer(params, "top_k", -1),
            min_p=sampling_number(params, "min_p", 0.0),
            repetition_penalty=sampling_number(params, "repetition_penalty", 1.0),
            presence_penalty=sampling_number(params, "presence_penalty", 0.0),
            frequency_penalty=sampling_number(params, "frequency_penalty", 0.0),
            sampling_seed=sampling_integer_or_none(params, "seed"),
            stop_token_ids=stop_token_ids,
        )
        sampling.normalize(tokenizer=None)
        sampling.verify(vocab_size)
    except ValueError as exc:
        raise ValueError(
            f"{model_name} request rejected: invalid sampling parameters: {exc}"
        ) from exc
    return sampling


__all__ = [
    "resolve_sampling_params",
    "sampling_integer",
    "sampling_integer_or_none",
    "sampling_number",
]

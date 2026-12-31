# SPDX-License-Identifier: Apache-2.0
"""Generation-stage batch policy helpers for SGLang-backed stages."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import TYPE_CHECKING

from sglang.srt.arg_groups.cuda_graph_hook import (
    generate_prefill_cuda_graph_batch_sizes,
)
from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    resolved_view,
)
from sglang.srt.model_executor.cuda_graph_config import Backend as CudaGraphBackend
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig
from typing_extensions import TypedDict, Unpack

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs
else:
    pass

logger = logging.getLogger(__name__)

_MISSING = object()

# A prefill replay falls back to eager when the padded bucket exceeds this
# multiple of the real token count.
_PREFILL_PADDING_FACTOR = 2

# note (luojiaxuan): prefill attention backends whose graph metadata captures
# an ordinary EXTEND batch. The triton backend captures decode, target verify,
# draft extend and dLLM extend, so a full prefill graph over it fails during
# capture.
FULL_PREFILL_ATTENTION_BACKENDS = frozenset({"fa3", "fa4", "flashinfer"})


def prefill_graph_fallback(
    server_args: ServerArgs, model_name: str, *, supports_breakable: bool
) -> CudaGraphBackend | None:
    """The backend for a default full prefill graph this attention backend cannot
    capture: breakable where the model adopted that contract, else eager; None if
    it can capture it."""
    attention_backend = attention_backends_of(resolved_view(server_args))[0]
    if attention_backend in FULL_PREFILL_ATTENTION_BACKENDS:
        return None
    else:
        pass
    if supports_breakable:
        logger.info(
            f"{model_name}: prefill attention backend {attention_backend!r} cannot "
            "capture a full prefill graph; using the breakable prefill graph"
        )
        return CudaGraphBackend.BREAKABLE
    else:
        logger.info(
            f"{model_name}: prefill attention backend {attention_backend!r} cannot "
            "capture a full prefill graph, and the model has not adopted the "
            "breakable prefill graph contract; running prefill eagerly"
        )
        return CudaGraphBackend.DISABLED


def get_decode_cuda_graph_max_bs(server_args: ServerArgs) -> int | None:
    """Read the resolved SGLang decode CUDA Graph batch cap."""
    cfg = resolved_view(server_args)
    return cfg.cuda_graph_config.decode.max_bs


def get_decode_cuda_graph_bs(server_args: ServerArgs) -> list[int] | None:
    """Read the resolved SGLang decode CUDA Graph batch buckets."""
    cfg = resolved_view(server_args)
    return cfg.cuda_graph_config.decode.bs


def get_prefill_cuda_graph_backend(server_args: ServerArgs) -> str:
    """Read the resolved SGLang prefill CUDA graph backend."""
    cfg = resolved_view(server_args)
    return cfg.cuda_graph_config.prefill.backend


def refuse_breakable_prefill_cuda_graph(
    server_args: ServerArgs, model_name: str
) -> None:
    """Refuse a prefill graph that has no buffer for the embeddings a stage attaches."""
    if get_prefill_cuda_graph_backend(server_args) == CudaGraphBackend.BREAKABLE:
        raise RuntimeError(
            f"{model_name} has not adopted the breakable prefill CUDA graph; "
            "refusing cuda_graph_backend_prefill='breakable'"
        )
    else:
        pass


def build_default_cuda_graph_bs(max_bs: int) -> list[int]:
    max_bs = int(max_bs)
    if max_bs < 1:
        raise ValueError("max_bs must be >= 1")
    else:
        pass

    values = [1, 2, 4, 8, 12]
    values.extend(range(16, 257, 8))
    values.extend(range(272, 512, 16))
    values.extend(range(512, max_bs + 1, 32))
    values = [bs for bs in values if bs <= max_bs]
    if not values or values[-1] != max_bs:
        values.append(max_bs)
    else:
        pass
    return values


def build_default_prefill_cuda_graph_bs(
    max_num_tokens: int,
    *,
    extra_token_buckets: Sequence[int] = (),
) -> list[int]:
    """Build the default capped prefill token ladder with optional model-specific buckets."""
    max_num_tokens = int(max_num_tokens)
    if max_num_tokens < 1:
        raise ValueError("max_num_tokens must be >= 1")
    else:
        pass

    # note (Yuhao): a radix-cache hit can leave one token, which bucket 4 pads past the 2x replay limit.
    token_buckets = {
        1,
        max_num_tokens,
        *generate_prefill_cuda_graph_batch_sizes(max_num_tokens),
        *extra_token_buckets,
    }
    return sorted(
        token_count
        for token_count in token_buckets
        if 1 <= token_count <= max_num_tokens
    )


def resize_prefill_cuda_graph_token_buckets(
    token_buckets: Sequence[int], *, max_num_tokens: int
) -> list[int]:
    """Resize a stage ladder, preserving its buckets and extending only above its original top."""
    max_num_tokens = normalize_positive_int("max_num_tokens", max_num_tokens)
    resized_token_buckets = [
        int(token_count)
        for token_count in token_buckets
        if int(token_count) <= max_num_tokens
    ]
    current_max_tokens = max(
        (int(token_count) for token_count in token_buckets), default=0
    )
    if max_num_tokens > current_max_tokens:
        resized_token_buckets.extend(
            token_count
            for token_count in build_default_prefill_cuda_graph_bs(max_num_tokens)
            if token_count > current_max_tokens
        )
    else:
        pass
    if not resized_token_buckets or resized_token_buckets[-1] != max_num_tokens:
        resized_token_buckets.append(max_num_tokens)
    else:
        pass
    return resized_token_buckets


def explicit_prefill_cap(overrides: Mapping[str, object]) -> int | None:
    """The cap SGLang derives inside ServerArgs once its inputs are explicit."""
    declared = overrides.get("cuda_graph_max_bs_prefill")
    if declared is not None:
        return int(declared) if int(declared) > 0 else None
    else:
        pass
    chunk = overrides.get("chunked_prefill_size")
    if chunk is None or int(chunk) <= 0:
        return None
    else:
        pass
    cap = int(chunk)
    max_total_tokens = overrides.get("max_total_tokens")
    if max_total_tokens is not None:
        cap = min(cap, int(max_total_tokens))
    else:
        pass
    return cap


def nested_prefill_overrides(overrides: Mapping[str, object]) -> Mapping[str, object]:
    """Extract the prefill section of a nested cuda_graph_config override."""
    config = overrides.get("cuda_graph_config")
    if isinstance(config, CudaGraphConfig):
        config = config.to_dict()
    else:
        pass
    if not isinstance(config, Mapping):
        return {}
    else:
        pass
    prefill_config = config.get("prefill")
    return prefill_config if isinstance(prefill_config, Mapping) else {}


def operator_selected_prefill_backend(
    server_args_overrides: Mapping[str, object] | None,
) -> bool:
    """Whether the operator named the prefill CUDA graph backend in the overrides."""
    if not server_args_overrides:
        return False
    else:
        pass
    # note (ratish): a null flat selector is unset in sglang; a nested key is
    # locked at any value.
    if server_args_overrides.get("cuda_graph_backend_prefill") is not None:
        return True
    else:
        pass
    return "backend" in nested_prefill_overrides(server_args_overrides)


class GenerationStageDefaults(TypedDict, total=False):
    cuda_graph_bs_prefill: list[int]
    cuda_graph_max_bs_prefill: int
    disable_cuda_graph: bool
    disable_overlap_schedule: bool
    disable_radix_cache: bool
    enable_fp32_lm_head: bool
    enable_torch_compile: bool | None
    enable_lean_attention: bool | None
    enable_mixed_chunk: bool
    trust_remote_code: bool
    max_prefill_tokens: int
    chunked_prefill_size: int
    max_total_tokens: int
    context_length: int
    max_queued_requests: int
    prefill_decode_interval: int
    random_seed: int
    mem_fraction_static: float | None
    dtype: str
    attention_backend: str
    mm_attention_backend: str
    prefill_attention_backend: str
    quantization: str
    sampling_backend: str
    decrypted_config_file: str | None
    model_config_parser: str
    cuda_graph_backend_prefill: str
    cuda_graph_backend_decode: str


def build_generation_batch_overrides(
    *,
    max_running_requests: int,
    cuda_graph_max_bs: int | None = None,
    torch_compile_max_bs: int | None = None,
    server_args_overrides: Mapping[str, object] | None = None,
    **stage_defaults: Unpack[GenerationStageDefaults],
) -> dict[str, object]:
    incoming = dict(server_args_overrides or {})
    # note(ratish): the nested form wins in sglang; mirror its prefill
    # fields into the flat keys.
    nested_prefill = nested_prefill_overrides(incoming)
    for nested_key, flat_key in (
        ("backend", "cuda_graph_backend_prefill"),
        ("bs", "cuda_graph_bs_prefill"),
        ("max_bs", "cuda_graph_max_bs_prefill"),
    ):
        if nested_key not in nested_prefill:
            continue
        else:
            pass
        nested_value = nested_prefill[nested_key]
        if flat_key in incoming and incoming[flat_key] != nested_value:
            raise ValueError(
                f"Conflicting {flat_key} and cuda_graph_config prefill "
                f"{nested_key} values: "
                f"{incoming[flat_key]!r} != {nested_value!r}"
            )
        else:
            pass
        incoming[flat_key] = nested_value
    max_running_requests = normalize_positive_int(
        "max_running_requests",
        incoming.pop("max_running_requests", max_running_requests),
    )
    cuda_graph_max_bs = (
        max_running_requests if cuda_graph_max_bs is None else cuda_graph_max_bs
    )
    cuda_graph_max_bs = normalize_positive_int(
        "cuda_graph_max_bs",
        incoming.pop("cuda_graph_max_bs", cuda_graph_max_bs),
    )
    torch_compile_max_bs = (
        max_running_requests if torch_compile_max_bs is None else torch_compile_max_bs
    )
    torch_compile_max_bs = normalize_positive_int(
        "torch_compile_max_bs",
        incoming.pop("torch_compile_max_bs", torch_compile_max_bs),
    )
    cuda_graph_bs = incoming.pop("cuda_graph_bs", _MISSING)

    overrides = {
        **stage_defaults,
        **incoming,
        "max_running_requests": max_running_requests,
        "cuda_graph_max_bs": cuda_graph_max_bs,
        "torch_compile_max_bs": torch_compile_max_bs,
    }
    if cuda_graph_bs is _MISSING:
        overrides["cuda_graph_bs"] = build_default_cuda_graph_bs(cuda_graph_max_bs)
    else:
        overrides["cuda_graph_bs"] = cuda_graph_bs

    # sglang resolves an explicit prefill backend after the disable flags;
    # without this, a stage-default backend overrides a deployment's or the
    # stage's own disable, so an eager-by-default stage would fail validation.
    disables_prefill = bool(overrides.get("disable_cuda_graph")) or bool(
        overrides.get("disable_prefill_cuda_graph")
    )
    if disables_prefill and "cuda_graph_backend_prefill" not in incoming:
        overrides["cuda_graph_backend_prefill"] = CudaGraphBackend.DISABLED
        overrides.pop("cuda_graph_bs_prefill", None)
        overrides.pop("cuda_graph_max_bs_prefill", None)
    else:
        pass

    prefill_bs = overrides.get("cuda_graph_bs_prefill")
    prefill_max_bs = overrides.get("cuda_graph_max_bs_prefill")
    if prefill_bs is None and overrides.get("cuda_graph_backend_prefill") in (
        CudaGraphBackend.BREAKABLE,
        CudaGraphBackend.FULL,
    ):
        # note (ratish): SGLang's prefill generator omits an off-grid cap, and
        # an unset chunk is only known inside ServerArgs.
        cap = explicit_prefill_cap(overrides)
        if cap is not None:
            prefill_bs = build_default_prefill_cuda_graph_bs(cap)
            prefill_max_bs = cap
            overrides["cuda_graph_bs_prefill"] = prefill_bs
            overrides["cuda_graph_max_bs_prefill"] = cap
        else:
            pass
    else:
        pass
    # note (Akazaakane): SGLang sets the prefill max_bs from the chunk even
    # when a list is declared.
    if prefill_bs and prefill_max_bs is None:
        overrides["cuda_graph_max_bs_prefill"] = max(int(b) for b in prefill_bs)
    elif prefill_bs and int(prefill_max_bs) < max(int(b) for b in prefill_bs):
        # note (ratish): SGLang keeps a declared list as is, so an operator cap
        # bounds a stage list only here.
        cap = int(prefill_max_bs)
        if "cuda_graph_bs_prefill" in incoming:
            raise ValueError(
                f"cuda_graph_max_bs_prefill={cap} is below the declared "
                f"cuda_graph_bs_prefill top {max(int(b) for b in prefill_bs)}"
            )
        else:
            pass
        overrides["cuda_graph_bs_prefill"] = resize_prefill_cuda_graph_token_buckets(
            prefill_bs, max_num_tokens=cap
        )
    elif (
        prefill_bs
        and int(prefill_max_bs) > max(int(b) for b in prefill_bs)
        and "cuda_graph_bs_prefill" not in incoming
    ):
        # note (luojiaxuan): raising a stage cap must preserve model-specific buckets; an operator owns its explicit ladder.
        overrides["cuda_graph_bs_prefill"] = resize_prefill_cuda_graph_token_buckets(
            prefill_bs, max_num_tokens=int(prefill_max_bs)
        )
    else:
        pass

    return overrides


def validate_generation_batch_policy(
    *,
    model_name: str,
    server_args: ServerArgs,
    model_buffer_bs: int | None = None,
    allowed_prefill_backends: Sequence[str] = (CudaGraphBackend.BREAKABLE,),
) -> None:
    """Reject a generation batch policy the runtime cannot serve.

    Args:
        model_name: names the model in every error message.
        server_args: the resolved SGLang server args to validate.
        model_buffer_bs: the model's own batch capacity, when it has one, so
            the decode graph ladder is checked against what the model can hold.
        allowed_prefill_backends: prefill CUDA graph backends this model has
            adopted, on top of disabled. A stage that builds its own
            server args gets the default; an engine builder widens the set
            from the model capability.
    """
    errors: list[str] = []
    cfg = resolved_view(server_args)

    max_running_requests = validate_positive_int(
        "max_running_requests",
        cfg.max_running_requests,
        errors,
    )
    cuda_graph_enabled = not bool(cfg.disable_cuda_graph)

    cuda_graph_max_bs: int | None = None
    cuda_graph_bs: tuple[int, ...] | None = None
    if cuda_graph_enabled:
        cuda_graph_max_bs = validate_positive_int(
            "cuda_graph_max_bs",
            get_decode_cuda_graph_max_bs(server_args),
            errors,
            required=True,
        )
        cuda_graph_bs_value = get_decode_cuda_graph_bs(server_args)
        if cuda_graph_bs_value is None:
            errors.append("cuda_graph_bs must be explicit when CUDA graph is enabled")
        else:
            cuda_graph_bs = normalize_cuda_graph_bs(
                cuda_graph_bs_value, errors, field="cuda_graph_bs"
            )

        if cuda_graph_max_bs is not None and cuda_graph_bs is not None:
            if max(cuda_graph_bs) != cuda_graph_max_bs:
                errors.append(
                    "max(cuda_graph_bs) must match cuda_graph_max_bs "
                    f"({max(cuda_graph_bs)} != {cuda_graph_max_bs})"
                )
            else:
                pass
        else:
            pass

        if (
            max_running_requests is not None
            and cuda_graph_max_bs is not None
            and cuda_graph_max_bs < max_running_requests
        ):
            errors.append(
                "cuda_graph_max_bs must cover max_running_requests "
                f"({cuda_graph_max_bs} < {max_running_requests})"
            )
        else:
            pass
    else:
        pass

    validate_prefill_graph_policy(
        server_args, cuda_graph_enabled, errors, allowed_prefill_backends
    )

    torch_compile_enabled = bool(cfg.enable_torch_compile)
    validate_positive_int(
        "torch_compile_max_bs",
        cfg.torch_compile_max_bs,
        errors,
        required=torch_compile_enabled,
    )
    normalized_model_buffer_bs: int | None = None
    if model_buffer_bs is not None:
        normalized_model_buffer_bs = int(model_buffer_bs)
        if normalized_model_buffer_bs < 1:
            errors.append("model_buffer_bs must be >= 1")
        else:
            pass
        if (
            max_running_requests is not None
            and normalized_model_buffer_bs < max_running_requests
        ):
            errors.append(
                "model_buffer_bs must cover max_running_requests "
                f"({normalized_model_buffer_bs} < {max_running_requests})"
            )
        else:
            pass
    else:
        pass

    if errors:
        raise ValueError(
            f"{model_name} invalid generation batch policy: " + "; ".join(errors)
        )
    else:
        pass


def validate_prefill_graph_policy(
    server_args: ServerArgs,
    cuda_graph_enabled: bool,
    errors: list[str],
    allowed_prefill_backends: Sequence[str],
) -> None:
    """Validate the resolved prefill CUDA graph policy against the backends
    this model has adopted, with the bucket list checked against the chunked
    prefill ceiling. Stages that build their own server args get the breakable
    backend only; an engine builder widens the set from the model capability."""
    cfg = resolved_view(server_args)
    backend = cfg.cuda_graph_config.prefill.backend
    if backend == CudaGraphBackend.DISABLED:
        return
    else:
        pass

    if not cuda_graph_enabled:
        errors.append(
            "prefill CUDA graphs require CUDA graphs enabled "
            f"(backend={backend!r} with disable_cuda_graph)"
        )
        return
    else:
        pass
    if backend not in allowed_prefill_backends:
        allowed = ", ".join(
            repr(str(candidate))
            for candidate in (*allowed_prefill_backends, "disabled")
        )
        errors.append(
            f"prefill CUDA graph backend must be one of {allowed}, got {backend!r}"
        )
        return
    else:
        pass
    if backend == CudaGraphBackend.FULL:
        attention_backend = attention_backends_of(cfg)[0]
        if attention_backend not in FULL_PREFILL_ATTENTION_BACKENDS:
            supported = ", ".join(sorted(FULL_PREFILL_ATTENTION_BACKENDS))
            errors.append(
                "full prefill CUDA graphs need a prefill attention backend in "
                f"({supported}), got {attention_backend!r}; set "
                "cuda_graph_backend_prefill='breakable'"
            )
            return
        else:
            pass
    else:
        pass

    incompatibilities = (
        ("context parallel (attn_cp_size > 1)", cfg.attn_cp_size > 1),
        ("decode context parallel (dcp_size > 1)", cfg.dcp_size > 1),
        ("LoRA", bool(cfg.lora_paths) or bool(cfg.enable_lora)),
        ("MoE A2A", cfg.moe_a2a_backend != "none"),
    )
    for feature, is_active in incompatibilities:
        if is_active:
            errors.append(
                f"prefill CUDA graphs are incompatible with {feature}; "
                "set cuda_graph_backend_prefill='disabled'"
            )
        else:
            pass

    prefill_cfg = cfg.cuda_graph_config.prefill
    if not prefill_cfg.bs:
        logger.warning(
            "prefill CUDA graphs require a positive prefill graph cap: "
            f"chunked_prefill_size={cfg.chunked_prefill_size}, "
            f"cuda_graph_max_bs_prefill={prefill_cfg.max_bs}, so SGLang captures "
            "no prefill graphs"
        )
        return
    else:
        pass
    buckets = normalize_cuda_graph_bs(
        prefill_cfg.bs, errors, field="cuda_graph_bs_prefill"
    )
    if buckets is None:
        return
    else:
        pass

    # note (ratish): PrefillAdder bounds each admission by the remaining chunk,
    # so a positive chunked_prefill_size is the only per-forward ceiling.
    # max_prefill_tokens is a cumulative stop one admission can overshoot.
    chunk = cfg.chunked_prefill_size
    if chunk is not None and int(chunk) > 0 and buckets[-1] > int(chunk):
        logger.warning(
            f"cuda_graph_bs_prefill max={buckets[-1]} exceeds chunked_prefill_size="
            f"{chunk}, buckets above it are captured but cannot be scheduled"
        )
    else:
        pass

    # The largest eager-falling length under bucket nxt is
    # (nxt - 1) // factor; a valley exists only when that reaches past the
    # previous bucket.
    valleys = []
    for prev, nxt in zip(buckets, buckets[1:]):
        eager_end = (nxt - 1) // _PREFILL_PADDING_FACTOR
        if eager_end > prev:
            valleys.append((prev + 1, eager_end))
        else:
            pass
    if valleys:
        logger.warning(
            "prefill CUDA graph bucket gaps exceed the %dx padding factor; "
            "prompt lengths inside %s fall back to eager",
            _PREFILL_PADDING_FACTOR,
            valleys,
        )
    else:
        pass


def validate_positive_int(
    field: str,
    value: object,
    errors: list[str],
    *,
    required: bool = True,
) -> int | None:
    if value is None:
        if required:
            errors.append(f"{field} must be explicit")
        else:
            pass
        return None
    else:
        pass
    try:
        normalized = int(value)
    except (TypeError, ValueError):
        errors.append(f"{field} must be an integer")
        return None
    if normalized < 1:
        errors.append(f"{field} must be >= 1")
        return None
    else:
        pass
    return normalized


def normalize_positive_int(field: str, value: object) -> int:
    try:
        normalized = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an integer") from exc
    if normalized < 1:
        raise ValueError(f"{field} must be >= 1")
    else:
        pass
    return normalized


def normalize_cuda_graph_bs(
    value: object,
    errors: list[str],
    *,
    field: str,
) -> tuple[int, ...] | None:
    if isinstance(value, (str, bytes)):
        errors.append(f"{field} must be a sequence of positive integers")
        return None
    else:
        pass

    try:
        items = tuple(value)
    except TypeError:
        errors.append(f"{field} must be a sequence of positive integers")
        return None
    if any(isinstance(item, bool) or not isinstance(item, Integral) for item in items):
        errors.append(f"{field} must be a sequence of positive integers")
        return None
    else:
        pass
    normalized = tuple(int(item) for item in items)

    if not normalized:
        errors.append(f"{field} must be non-empty")
        return None
    else:
        pass
    if any(item < 1 for item in normalized):
        errors.append(f"{field} values must be >= 1")
        return None
    else:
        pass
    if tuple(sorted(set(normalized))) != normalized:
        errors.append(f"{field} must be strictly increasing")
        return None
    else:
        pass
    return normalized

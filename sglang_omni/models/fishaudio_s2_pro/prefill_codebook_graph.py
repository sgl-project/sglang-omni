# SPDX-License-Identifier: Apache-2.0
"""Opt-in prefill CUDA graphs around the S2-Pro sampler and Fast-AR decoder.

The Slow-AR transformer and decode graph backend keep their own paths.
Entries use native (graph, static_logits, static_hidden) tuples.
"""

from __future__ import annotations

import logging
import os
import time

import torch

logger = logging.getLogger(__name__)
PREFILL_FAST_GRAPH_ENV = "SGLANG_OMNI_S2PRO_PREFILL_FAST_GRAPH"
PREFILL_GRAPH_BATCH_SIZES = (1, 2, 4)


def prefill_graph_enabled() -> bool:
    value = os.environ.get(PREFILL_FAST_GRAPH_ENV, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{PREFILL_FAST_GRAPH_ENV} must be exactly 0 or 1")
    else:
        return value == "1"


@torch.no_grad()
def capture_prefill_codebooks(
    model: object,
    batch_sizes: tuple[int, ...] = PREFILL_GRAPH_BATCH_SIZES,
) -> None:
    buckets = tuple(
        size for size in batch_sizes if size <= model.vq_decode_max_batch_size
    )
    if (
        not buckets
        or any(type(size) is not int or size < 1 for size in buckets)
        or tuple(sorted(set(buckets))) != buckets
    ):
        raise ValueError("prefill graph buckets exceed model capacity or are unordered")
    else:
        pass
    weight = model.embed_tokens.weight
    if weight.device.type != "cuda":
        raise ValueError("prefill graph capture requires a CUDA model")
    else:
        pass
    if getattr(model, "prefill_codebook_graphs", None):
        raise RuntimeError("prefill graphs already captured")
    else:
        pass

    # decode_codebooks reads sampling/history state and mutates outputs,
    # Fast-AR KV caches, and (when async decode is enabled) decode state buffers.
    buffers = [model.output_codes, model.output_semantic_ids]
    if getattr(model, "async_decode_state_enabled", False):
        buffers.extend(
            (
                model.vq_codes,
                model.prev_tokens,
                model.prev_token_count,
                model.step_count,
            )
        )
    else:
        pass
    for layer in model.audio_decoder.layers:
        buffers.extend(
            (layer.attention.kv_cache.k_cache, layer.attention.kv_cache.v_cache)
        )

    with torch.cuda.device(weight.device):
        saved = [value.clone() for value in buffers]
        rng = torch.cuda.get_rng_state(weight.device)
        torch.cuda.synchronize(weight.device)
        before = torch.cuda.memory_allocated(weight.device)
        reserved = torch.cuda.memory_reserved(weight.device)
        begin = time.perf_counter()
        graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]] = {}
        try:
            for size in reversed(buckets):
                hidden = torch.zeros(
                    size, weight.shape[1], device=weight.device, dtype=weight.dtype
                )
                logits = model.project_output_logits(hidden).clone()
                stream = torch.cuda.Stream(device=weight.device)
                stream.wait_stream(torch.cuda.current_stream(weight.device))
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        model.decode_codebooks(logits, hidden)
                torch.cuda.current_stream(weight.device).wait_stream(stream)
                torch.cuda.synchronize(weight.device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    model.decode_codebooks(logits, hidden)
                graphs[size] = (graph, logits, hidden)
            torch.cuda.synchronize(weight.device)
        finally:
            for value, snapshot in zip(buffers, saved):
                value.copy_(snapshot)
            torch.cuda.set_rng_state(rng, weight.device)
        model.prefill_codebook_graphs = graphs
        model.prefill_codebook_graph_capture = {
            "buckets": list(buckets),
            "seconds": time.perf_counter() - begin,
            "allocated_increment_bytes": torch.cuda.memory_allocated(weight.device)
            - before,
            "reserved_increment_bytes": torch.cuda.memory_reserved(weight.device)
            - reserved,
        }
        logger.info(
            "Captured prefill codebook graphs: %s",
            model.prefill_codebook_graph_capture,
        )


def replay_prefill_codebooks(
    model: object, logits: torch.Tensor, hidden: torch.Tensor
) -> bool:
    graphs = getattr(model, "prefill_codebook_graphs", None)
    if not graphs:
        return False
    else:
        pass
    batch_size = logits.shape[0]
    bucket = next((size for size in sorted(graphs) if size >= batch_size), None)
    if bucket is None:
        return False
    else:
        pass
    graph, static_logits, static_hidden = graphs[bucket]
    if (
        batch_size < 1
        or hidden.shape[0] != batch_size
        or logits.shape[1:] != static_logits.shape[1:]
        or hidden.shape[1:] != static_hidden.shape[1:]
        or logits.dtype != static_logits.dtype
        or hidden.dtype != static_hidden.dtype
        or logits.device != static_logits.device
        or hidden.device != static_hidden.device
    ):
        raise ValueError("prefill graph input shape, dtype or device mismatch")
    else:
        pass
    static_logits[:batch_size].copy_(logits)
    static_hidden[:batch_size].copy_(hidden)
    static_logits[batch_size:].zero_()
    static_hidden[batch_size:].zero_()
    graph.replay()
    return True

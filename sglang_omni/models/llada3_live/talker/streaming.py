# SPDX-License-Identifier: Apache-2.0
"""Segment incoming speech, rotate retained KV keys and sample codec frames."""

from collections.abc import Iterable, Iterator

import torch


class ZhTextSegments:
    def __init__(self, units: Iterable[str], target: int = 100) -> None:
        if target < 32:
            raise ValueError("invalid segment size")
        else:
            pass
        self.units = iter(units)
        self.target = target
        self.pending: str | None = None

    def take(self) -> Iterator[str]:
        size = 0
        while self.pending is not None:
            piece = self.pending
            for end, c in enumerate(piece, 1):
                size += 1
                if (
                    (size >= self.target and c in "。！？；、\n")
                    or (size >= self.target + 96 and c in "，,、：: ")
                    or size >= self.target + 192
                ):
                    # note (SolarisAdams): Yield before blocking on the next text fragment.
                    yield piece[:end]
                    self.pending = piece[end:]
                    while self.pending is not None and not self.pending.strip():
                        self.pending = next(self.units, None)
                    return
                else:
                    pass
            yield piece
            self.pending = next(self.units, None)

    def segments(self) -> Iterator[Iterator[str]]:
        """Consume each lazy segment fully before requesting the next one."""
        self.pending = next(self.units, None)
        if self.pending is None:
            raise ValueError("No text tokens to synthesize")
        else:
            pass
        while self.pending is not None:
            yield self.take()


def rotate_delta(key: torch.Tensor, delta: torch.Tensor, layout: str) -> torch.Tensor:
    dim = key.shape[-1]
    freq = 1.0 / (
        1000000.0
        ** (torch.arange(0, dim, 2, device=key.device, dtype=torch.float32) / dim)
    )
    angles = delta.to(torch.float32).reshape(1, 1, -1, 1) * freq.reshape(1, 1, 1, -1)
    c, s = angles.cos(), angles.sin()
    x = key.float()
    if layout == "half":
        a, b = x.chunk(2, dim=-1)
        out = torch.cat((a * c - b * s, b * c + a * s), dim=-1)
    elif layout == "interleaved":
        a, b = x[..., 0::2], x[..., 1::2]
        out = torch.stack((a * c - b * s, b * c + a * s), dim=-1).flatten(-2)
    else:
        raise ValueError(f"Unknown RoPE layout: {layout}")
    return out.to(key.dtype)


def compact_kv(
    cache: list[torch.Tensor], prefix_len: int, recent_start: int, layout: str
) -> list[torch.Tensor]:
    """Keep the fixed prefix and recent KV pairs, rotating only shifted keys."""
    if recent_start <= prefix_len:
        return cache
    else:
        pass
    device = cache[0].device
    indices = torch.cat(
        (
            torch.arange(prefix_len, device=device),
            torch.arange(recent_start, cache[0].size(2), device=device),
        )
    )
    delta = torch.full_like(indices[prefix_len:], prefix_len - recent_start)
    if cache[0].is_cuda:
        # note (SolarisAdams): Gather across layers in one launch. Do not hold the temporary stack while rotating keys, or mutate the cached speaker prefix.
        slab = torch.stack(cache).index_select(3, indices)
        keys = slab[::2, :, :, prefix_len:, :]
        keys.copy_(rotate_delta(keys, delta, layout))
        return list(slab.unbind())
    else:
        pass

    # note (SolarisAdams): Separate layer buffers avoid an extra full-history copy on CPU.
    values = [x.index_select(2, indices) for x in cache]
    for key in values[::2]:
        view = key[:, :, prefix_len:]
        view.copy_(rotate_delta(view, delta, layout))
    return values


def sample_codec0_with_seg(
    logits: torch.Tensor,
    seen_mask: torch.Tensor | None,
    *,
    allow_eos: bool,
    allow_seg_eos: bool,
    vocab_size: int,
    eos_id: int,
    seg_eos_id: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    generator: torch.Generator,
) -> torch.Tensor:
    x = logits[0, 0].float()
    if repetition_penalty != 1.0 and seen_mask is not None:
        penalized = torch.where(x < 0, x * repetition_penalty, x / repetition_penalty)
        x = torch.where(seen_mask, penalized, x)
    else:
        pass

    cols = torch.arange(x.shape[-1], device=x.device)
    allowed = cols < vocab_size
    if allow_eos:
        allowed = allowed | (cols == eos_id)
    else:
        pass
    if allow_seg_eos:
        allowed = allowed | (cols == seg_eos_id)
    else:
        pass
    x = x.masked_fill(~allowed, -torch.inf)
    x = x / max(temperature, 1e-5)

    if top_k > 0 and top_k < x.shape[-1]:
        vals, idx = torch.topk(x, top_k)
    else:
        vals, idx = torch.sort(x, descending=True)

    probs = torch.softmax(vals, dim=-1)
    if 0.0 < top_p < 1.0:
        cum = torch.cumsum(probs, dim=-1)
        keep = (cum - probs) <= top_p
        keep[0] = True
        probs = torch.where(keep, probs, torch.zeros_like(probs))
        probs = probs / probs.sum()
    else:
        pass

    pick = torch.multinomial(probs, 1, generator=generator)
    return idx.gather(-1, pick).reshape(1, 1)

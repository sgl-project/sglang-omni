# SPDX-License-Identifier: Apache-2.0
"""Lockstep TP rank mirroring for SharedCacheScheduler over a local Pipe.

SharedCacheScheduler keeps per-rank prefill and decode queues and executes tensor
parallel collectives inside tick(). Rank 0 runs the real agent asyncio loop and
scheduler; rank 0 operations are streamed to rank 1 over a pipe so rank 1 replays
the exact same prefill and decode submissions and calls tick() at the exact same
batch boundaries, then acknowledges completion.

Module is stdlib-only so mirror ordering and replay are unit-testable on CPU.
"""

from __future__ import annotations

import dataclasses
import pickle
from collections.abc import Sequence
from typing import Protocol


class PipeLike(Protocol):
    def send_bytes(self, data: bytes) -> None: ...

    def recv_bytes(self) -> bytes: ...


class MirrorScheduler(Protocol):
    def create_block(self) -> object: ...

    def submit_prefill(
        self,
        token_ids: object,
        *,
        write_to: object,
        cache_view: object = None,
        return_logits: bool = False,
        pixel_values: object = None,
        image_grid_thw: object = None,
        mm_token_type_ids: object = None,
        mrope_rel: object = None,
        input_embeds: object = None,
    ) -> object: ...

    def submit_decode(
        self,
        context: object,
        input_id: int,
        *,
        forbid_ids: Sequence[int] = (),
        sampling_params: object = None,
        return_logits: bool = False,
    ) -> object: ...

    def tick(self) -> object: ...

    def free_block(self, block: object) -> None: ...

    def merge_blocks(self, left: object, right: object) -> object: ...

    def append_block(self, left: object, right: object) -> object: ...


class MirrorContextLike(Protocol):
    @property
    def cache_view(self) -> object: ...

    @property
    def output_block(self) -> object: ...


class MirrorContextFactory(Protocol):
    def __call__(self, *, cache_view: list[object], output_block: object) -> object: ...


class MirrorSamplingFactory(Protocol):
    def __call__(self, **kwargs: object) -> object: ...


def as_int(value: object) -> int:
    if isinstance(value, (int, str, bytes)):
        return int(value)
    else:
        return int(str(value))


def as_int_list(value: object) -> list[int]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [as_int(x) for x in value]
    else:
        return []


def as_sequence_list(value: object) -> list[object]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return list(value)
    else:
        return []


def as_dict_list(value: object) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for item in as_sequence_list(value):
        if isinstance(item, dict):
            out.append({str(k): v for k, v in item.items()})
        else:
            pass
    return out


def send_frame(pipe: PipeLike, payload: object) -> None:
    pipe.send_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))


def recv_frame(pipe: PipeLike) -> dict[str, object] | None:
    try:
        raw = pipe.recv_bytes()
    except (EOFError, OSError):
        return None
    decoded = pickle.loads(raw)
    if isinstance(decoded, dict):
        return {str(k): v for k, v in decoded.items()}
    else:
        return None


def close_pipe(pipe: PipeLike) -> None:
    close_fn = getattr(pipe, "close", None)
    if callable(close_fn):
        close_fn()
    else:
        pass


class TpMirrorMaster:
    """Wraps rank 0 scheduler methods so rank 1 replays identical work."""

    def __init__(self, scheduler: MirrorScheduler, pipe: PipeLike) -> None:
        self.scheduler = scheduler
        self.pipe = pipe
        self.orig_submit_prefill = scheduler.submit_prefill
        self.orig_submit_decode = scheduler.submit_decode
        self.orig_tick = scheduler.tick
        self.orig_free_block = scheduler.free_block
        self.orig_merge_blocks = scheduler.merge_blocks
        self.orig_append_block = scheduler.append_block
        self.handles: dict[int, int] = {}
        self.next_handle = 1
        self.pending_ops: list[dict[str, object]] = []

        scheduler.submit_prefill = self.submit_prefill
        scheduler.submit_decode = self.submit_decode
        scheduler.tick = self.tick
        scheduler.free_block = self.free_block
        scheduler.merge_blocks = self.merge_block
        scheduler.append_block = self.append_block

    def handle_of(self, block: object) -> int:
        key = id(block)
        if key not in self.handles:
            self.handles[key] = self.next_handle
            self.next_handle += 1
        else:
            pass
        return self.handles[key]

    def submit_prefill(
        self,
        token_ids: object,
        *,
        write_to: object,
        cache_view: object = None,
        return_logits: bool = False,
        pixel_values: object = None,
        image_grid_thw: object = None,
        mm_token_type_ids: object = None,
        mrope_rel: object = None,
        input_embeds: object = None,
    ) -> object:
        fut = self.orig_submit_prefill(
            token_ids,
            write_to=write_to,
            cache_view=cache_view,
            return_logits=return_logits,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            mrope_rel=mrope_rel,
            input_embeds=input_embeds,
        )
        view_blocks = as_sequence_list(cache_view)
        op_payload: dict[str, object] = {
            "op": "prefill",
            "ids": as_int_list(token_ids),
            "write": self.handle_of(write_to),
            "view": [self.handle_of(b) for b in view_blocks],
            "return_logits": bool(return_logits),
        }
        if pixel_values is not None and image_grid_thw is not None:
            op_payload["pixel_values"] = pixel_values
            op_payload["image_grid_thw"] = image_grid_thw
        else:
            pass
        self.pending_ops.append(op_payload)
        return fut

    def submit_decode(
        self,
        context: MirrorContextLike,
        input_id: int,
        *,
        forbid_ids: Sequence[int] = (),
        sampling_params: object = None,
        return_logits: bool = False,
    ) -> object:
        fut = self.orig_submit_decode(
            context,
            input_id,
            forbid_ids=forbid_ids,
            sampling_params=sampling_params,
            return_logits=return_logits,
        )
        view_blocks = as_sequence_list(context.cache_view)
        out_block = context.output_block
        sp_dict: dict[str, object] | None = None
        if sampling_params is not None and dataclasses.is_dataclass(sampling_params):
            sp_dict = {
                field_info.name: getattr(sampling_params, field_info.name)
                for field_info in dataclasses.fields(sampling_params)
            }
        else:
            pass
        self.pending_ops.append(
            {
                "op": "decode",
                "view": [self.handle_of(b) for b in view_blocks],
                "out": self.handle_of(out_block),
                "input_id": int(input_id),
                "forbid_ids": [int(x) for x in forbid_ids],
                "sp": sp_dict,
                "return_logits": bool(return_logits),
            }
        )
        return fut

    def tick(self) -> object:
        ops = self.pending_ops
        self.pending_ops = []
        send_frame(self.pipe, {"kind": "tick", "ops": ops})
        result = self.orig_tick()
        ack = recv_frame(self.pipe)
        if ack is None:
            raise RuntimeError("TP mirror worker closed pipe during tick")
        else:
            pass
        return result

    def free_block(self, block: object) -> None:
        handle = self.handles.pop(id(block), None)
        self.orig_free_block(block)
        if handle is not None:
            send_frame(self.pipe, {"kind": "free", "h": handle})
        else:
            pass

    def merge_block(self, left: object, right: object) -> object:
        merged = self.orig_merge_blocks(left, right)
        send_frame(
            self.pipe,
            {
                "kind": "merge",
                "hl": self.handle_of(left),
                "hr": self.handle_of(right),
                "hnew": self.handle_of(merged),
            },
        )
        return merged

    def append_block(self, left: object, right: object) -> object:
        appended = self.orig_append_block(left, right)
        send_frame(
            self.pipe,
            {
                "kind": "append",
                "hl": self.handle_of(left),
                "hr": self.handle_of(right),
            },
        )
        return appended

    def shutdown(self) -> None:
        send_frame(self.pipe, {"kind": "shutdown"})
        close_pipe(self.pipe)


class MirrorMtpEngine(Protocol):
    def mtp_prefill(
        self,
        prompt_ids: Sequence[int],
        write_to: object,
        *,
        cache_view: Sequence[object] | None = None,
        prev_hc: object = None,
    ) -> tuple[int, object]: ...

    def mtp_step(
        self,
        contexts: Sequence[object],
        cur_tokens: Sequence[int],
        cur_hc: object,
        *,
        num_draft_tokens: int | None = None,
    ) -> tuple[list[list[int]], list[int], object, dict[str, object]]: ...


class MtpMirrorMaster:
    """Lockstep TP wrapper for SharedCacheMTPEngine using TpMirrorMaster pipe."""

    def __init__(
        self,
        mtp_engine: MirrorMtpEngine,
        mirror: TpMirrorMaster | None,
        num_draft_tokens: int = 4,
    ) -> None:
        self.mtp = mtp_engine
        self.mirror = mirror
        self.num_draft_tokens = int(num_draft_tokens)
        self.hc_by_block_id: dict[int, object] = {}

    def mtp_prefill(
        self,
        prompt_ids: Sequence[int],
        write_to: object,
        *,
        cache_view: Sequence[object] | None = None,
        prev_hc_block: object = None,
    ) -> int:
        view_list = list(cache_view) if cache_view else []
        prev_hc = (
            self.hc_by_block_id.get(id(prev_hc_block))
            if prev_hc_block is not None
            else None
        )
        if self.mirror is not None:
            w_h = self.mirror.handle_of(write_to)
            v_hs = [self.mirror.handle_of(b) for b in view_list]
            p_h = (
                self.mirror.handle_of(prev_hc_block)
                if prev_hc_block is not None
                else None
            )
            send_frame(
                self.mirror.pipe,
                {
                    "kind": "mtp_prefill",
                    "ids": [int(x) for x in prompt_ids],
                    "write": w_h,
                    "view": v_hs,
                    "prev_hc": p_h,
                },
            )
        else:
            pass
        first_tok, last_hc = self.mtp.mtp_prefill(
            prompt_ids,
            write_to,
            cache_view=view_list if view_list else None,
            prev_hc=prev_hc,
        )
        if self.mirror is not None:
            ack = recv_frame(self.mirror.pipe)
            if ack is None:
                raise RuntimeError("TP mirror worker closed pipe during mtp_prefill")
            else:
                pass
        else:
            pass
        self.hc_by_block_id[id(write_to)] = last_hc
        return int(first_tok)

    def mtp_step(
        self,
        context: MirrorContextLike,
        cur_token: int,
        *,
        num_draft_tokens: int | None = None,
    ) -> tuple[list[int], int, dict[str, object]]:
        k_val = (
            self.num_draft_tokens if num_draft_tokens is None else int(num_draft_tokens)
        )
        out_blk = context.output_block
        view_blocks = as_sequence_list(context.cache_view)
        if self.mirror is not None:
            send_frame(
                self.mirror.pipe,
                {
                    "kind": "mtp_step",
                    "view": [self.mirror.handle_of(b) for b in view_blocks],
                    "out": self.mirror.handle_of(out_blk),
                    "cur_tokens": [int(cur_token)],
                    "k_draft": k_val,
                },
            )
        else:
            pass
        cur_hc = self.hc_by_block_id.get(id(out_blk))
        acc_per_w, next_tokens, next_hc, stats = self.mtp.mtp_step(
            [context], [int(cur_token)], cur_hc, num_draft_tokens=k_val
        )
        if self.mirror is not None:
            ack = recv_frame(self.mirror.pipe)
            if ack is None:
                raise RuntimeError("TP mirror worker closed pipe during mtp_step")
            else:
                pass
        else:
            pass
        self.hc_by_block_id[id(out_blk)] = next_hc
        return [int(x) for x in acc_per_w[0]], int(next_tokens[0]), dict(stats)

    def drop_hc(self, block: object) -> None:
        self.hc_by_block_id.pop(id(block), None)


def run_mirror_loop(
    scheduler: MirrorScheduler,
    pipe: PipeLike,
    context_factory: MirrorContextFactory,
    sampling_factory: MirrorSamplingFactory,
    mtp_engine: MirrorMtpEngine | None = None,
) -> int:
    """Runs on non-zero TP rank until shutdown or pipe EOF. Returns tick count."""
    blocks: dict[int, object] = {}
    hc_state: dict[int, object] = {}
    tick_count = 0

    def block_for(handle: object) -> object:
        key = as_int(handle)
        if key not in blocks:
            blocks[key] = scheduler.create_block()
        else:
            pass
        return blocks[key]

    try:
        while True:
            msg = recv_frame(pipe)
            if msg is None or msg.get("kind") == "shutdown":
                break
            else:
                pass
            kind = msg.get("kind")
            if kind == "free":
                hk = as_int(msg.get("h"))
                hc_state.pop(hk, None)
                blk = blocks.pop(hk, None)
                if blk is not None:
                    scheduler.free_block(blk)
                else:
                    pass
            elif kind == "mtp_prefill":
                if mtp_engine is None:
                    raise RuntimeError(
                        "TP mirror received mtp_prefill with no mtp_engine"
                    )
                else:
                    pass
                w_handle = as_int(msg.get("write"))
                write_blk = block_for(w_handle)
                view_handles = as_int_list(msg.get("view"))
                view_blks = (
                    [block_for(h) for h in view_handles] if view_handles else None
                )
                prev_hc_handle = msg.get("prev_hc")
                prev_hc_obj = (
                    hc_state.get(as_int(prev_hc_handle))
                    if prev_hc_handle is not None
                    else None
                )
                _, last_hc = mtp_engine.mtp_prefill(
                    as_int_list(msg.get("ids")),
                    write_blk,
                    cache_view=view_blks,
                    prev_hc=prev_hc_obj,
                )
                hc_state[w_handle] = last_hc
                send_frame(pipe, {"kind": "ack"})
            elif kind == "mtp_step":
                if mtp_engine is None:
                    raise RuntimeError("TP mirror received mtp_step with no mtp_engine")
                else:
                    pass
                out_handle = as_int(msg.get("out"))
                out_blk = block_for(out_handle)
                ctx_view = [block_for(h) for h in as_int_list(msg.get("view"))]
                ctx = context_factory(cache_view=ctx_view, output_block=out_blk)
                cur_tokens = as_int_list(msg.get("cur_tokens"))
                k_raw = msg.get("k_draft")
                k_draft = as_int(k_raw) if k_raw is not None else None
                cur_hc = hc_state.get(out_handle)
                _, _, next_hc, _ = mtp_engine.mtp_step(
                    [ctx], cur_tokens, cur_hc, num_draft_tokens=k_draft
                )
                hc_state[out_handle] = next_hc
                send_frame(pipe, {"kind": "ack"})
            elif kind == "merge":
                left = blocks[as_int(msg.get("hl"))]
                right = blocks[as_int(msg.get("hr"))]
                merged = scheduler.merge_blocks(left, right)
                blocks[as_int(msg.get("hnew"))] = merged
            elif kind == "append":
                left = blocks[as_int(msg.get("hl"))]
                right = blocks[as_int(msg.get("hr"))]
                appended = scheduler.append_block(left, right)
                blocks[as_int(msg.get("hl"))] = appended
            elif kind == "tick":
                for op in as_dict_list(msg.get("ops")):
                    op_kind = op.get("op")
                    if op_kind == "prefill":
                        write_blk = block_for(op.get("write"))
                        view_blks = [block_for(h) for h in as_int_list(op.get("view"))]
                        pv_obj = op.get("pixel_values")
                        grid_obj = op.get("image_grid_thw")
                        if pv_obj is not None and grid_obj is not None:
                            scheduler.submit_prefill(
                                as_int_list(op.get("ids")),
                                write_to=write_blk,
                                cache_view=view_blks,
                                return_logits=bool(op.get("return_logits")),
                                pixel_values=pv_obj,
                                image_grid_thw=grid_obj,
                            )
                        else:
                            scheduler.submit_prefill(
                                as_int_list(op.get("ids")),
                                write_to=write_blk,
                                cache_view=view_blks,
                                return_logits=bool(op.get("return_logits")),
                            )
                    elif op_kind == "decode":
                        out_blk = block_for(op.get("out"))
                        ctx_view = [block_for(h) for h in as_int_list(op.get("view"))]
                        ctx = context_factory(cache_view=ctx_view, output_block=out_blk)
                        sp_raw = op.get("sp")
                        sp = (
                            sampling_factory(**sp_raw)
                            if isinstance(sp_raw, dict) and sp_raw
                            else None
                        )
                        scheduler.submit_decode(
                            ctx,
                            as_int(op.get("input_id")),
                            forbid_ids=as_int_list(op.get("forbid_ids")),
                            sampling_params=sp,
                            return_logits=bool(op.get("return_logits")),
                        )
                    else:
                        raise ValueError(f"Unknown mirror op kind: {op_kind}")
                scheduler.tick()
                tick_count += 1
                send_frame(pipe, {"kind": "ack"})
            else:
                pass
    finally:
        close_pipe(pipe)
    return tick_count

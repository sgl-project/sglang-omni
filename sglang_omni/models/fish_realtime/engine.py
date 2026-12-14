# SPDX-License-Identifier: Apache-2.0
"""Fish audio understanding stage: checkpoint audio encoder + native SRT text decode."""

import asyncio
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
from pathlib import Path

from sglang.srt.managers.embed_types import PositionalEmbeds
from sglang.srt.managers.io_struct import GenerateReqInput

from sglang_omni.models.fish_realtime.thinker import (
    Completion,
    FishFrontend,
    speakable_text,
)
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.native_chat_scheduler import (
    REQUEST_ERROR,
    NativeEngineScheduler,
    native_chat_server_kwargs,
    set_sampling_fields,
)
from sglang_omni.utils.checkpoint import resolve_checkpoint
from sglang_omni.utils.device import resolve_concrete_device


def completion_for(payload: StagePayload) -> Completion:
    params = set_sampling_fields(payload.request.params)
    if "max_new_tokens" in params:
        params["max_tokens"] = params.pop("max_new_tokens")
    else:
        pass
    return Completion.model_validate({**params, "messages": payload.request.inputs})


class FishThinkerScheduler(NativeEngineScheduler):
    def __init__(self, engine, frontend: FishFrontend, gpu_id: int):
        self.frontend = frontend
        self.encoder_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="fish-encoder"
        )
        try:
            super().__init__(engine, "thinker", device=gpu_id)
        except BaseException:
            self.encoder_pool.shutdown(cancel_futures=True)
            raise

    def prepare(
        self, payload: StagePayload, cancel: threading.Event
    ) -> GenerateReqInput:
        body = completion_for(payload)
        ids, rows = self.frontend.prepare(body, cancel)
        if (
            len(ids) + body.max_tokens
            > self.engine.tokenizer_manager.model_config.context_len
        ):
            raise ValueError(
                "Fish prompt and requested output exceed the engine context"
            )
        else:
            pass
        positions = [
            i for i, token in enumerate(ids) if token == self.frontend.audio_pad_id
        ]
        if len(positions) != (0 if rows is None else rows.shape[0]):
            raise ValueError(
                "Fish audio placeholder count does not match encoder output"
            )
        else:
            pass
        overrides = (
            None
            if rows is None
            else PositionalEmbeds(rows.cpu().contiguous(), positions)
        )
        return GenerateReqInput(
            rid=payload.request_id,
            input_ids=ids,
            positional_embed_overrides=overrides,
            sampling_params={
                "max_new_tokens": body.max_tokens,
                "temperature": body.temperature,
                "stop_token_ids": [self.frontend.eos],
                "skip_special_tokens": False,
            },
            stream=False,
        )

    async def complete(self, payload: StagePayload) -> StagePayload:
        cancel = threading.Event()
        try:
            req = await asyncio.get_running_loop().run_in_executor(
                self.encoder_pool, self.prepare, payload, cancel
            )
        except ValueError as exc:
            raise ValueError(f"{REQUEST_ERROR}{exc}") from exc
        finally:
            cancel.set()
        manager = self.engine.tokenizer_manager
        try:
            async with aclosing(manager.generate_request(req, None)) as outputs:
                out = await anext(outputs)
        except BaseException:
            manager.abort_request(payload.request_id)
            raise
        meta = out["meta_info"]
        reason = meta["finish_reason"]["type"]
        if reason not in ("length", "stop"):
            raise RuntimeError(f"Fish generation did not complete: {reason}")
        else:
            pass
        tokens = out["output_ids"]
        if tokens and tokens[-1] == self.frontend.eos:
            tokens = tokens[:-1]
        else:
            pass
        generated = self.frontend.tokenizer.decode(tokens, skip_special_tokens=False)
        prompt, completion = meta["prompt_tokens"], meta["completion_tokens"]
        payload.data = {
            "text": speakable_text(
                generated, enable_thinking=self.frontend.enable_thinking
            ),
            "modality": "text",
            "finish_reason": reason,
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
            },
        }
        return payload

    def stop(self) -> None:
        try:
            super().stop()
        finally:
            self.encoder_pool.shutdown(wait=True, cancel_futures=True)


def create_scheduler(
    model_path: str,
    *,
    atd_path: str | None = None,
    text_path: str | None = None,
    trust_checkpoint_code: bool = False,
    enable_thinking: bool = True,
    device: str | None = None,
    gpu_id: int | None = None,
    runtime_gpu_ids: list[int] | None = None,
    server_args_overrides: dict[str, object] | None = None,
    total_gpu_memory_fraction: float | None = None,
) -> FishThinkerScheduler:
    from sglang import Engine

    concrete_device = resolve_concrete_device(device, gpu_id)
    if not (atd_path and trust_checkpoint_code is True):
        raise ValueError(
            "set thinker.factory.{atd_path,trust_checkpoint_code} for trusted local checkpoints"
        )
    else:
        pass
    if concrete_device.index is None:
        raise ValueError("The Fish Thinker requires an indexed accelerator")
    else:
        pass
    gpu_id = concrete_device.index
    model_path = resolve_checkpoint(model_path)
    atd_path = resolve_checkpoint(atd_path)
    path = Path(model_path)
    if text_path is not None:
        # Legacy path: a native SRT checkpoint exported ahead of time by
        # fish_realtime.export_text, matched to this encoder by index digest.
        config = json.loads((Path(text_path) / "config.json").read_text())
        source = hashlib.sha256(
            (path / "model.safetensors.index.json").read_bytes()
        ).hexdigest()
        if config.get("fish_source_index_sha256") != source:
            raise ValueError(
                "text_path is not a matching Fish export; run fish_realtime.export_text first"
            )
        else:
            pass
        engine_model_path = text_path
    else:
        # Release path: load the text backbone straight from the original Fish
        # Thinker checkpoint. The config flattening and weight-name remapping
        # happen in memory inside the native engine; nothing is written to disk.
        from sglang_omni.models.fish_realtime.srt_backbone import (
            enable_inmemory_fish_backbone,
        )

        enable_inmemory_fish_backbone()
        engine_model_path = model_path
    kwargs = native_chat_server_kwargs(
        engine_model_path,
        gpu_id,
        server_args_overrides,
        runtime_gpu_ids,
        total_gpu_memory_fraction,
    )
    # Note (wenyao): SRT sizes its KV pool from the memory left after the encoder loads.
    frontend = FishFrontend(
        path,
        atd_path,
        trust_checkpoint_code,
        device=str(concrete_device),
        enable_thinking=enable_thinking,
    )
    engine = Engine(**kwargs)
    try:
        return FishThinkerScheduler(engine, frontend, gpu_id)
    except BaseException:
        engine.shutdown()
        raise

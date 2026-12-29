# SPDX-License-Identifier: Apache-2.0
"""Build the Flash talker stage: the stock Qwen3-TTS engine, fed the thinker's text as it streams."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path

import torch
from transformers import AutoTokenizer
from typing_extensions import Unpack

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.qwen3_omni.payload_types import NO_SPEECH
from sglang_omni.models.qwen3_omni.talker_scheduler import QwenTalkerScheduler
from sglang_omni.models.qwen3_tts.engine_builder import Qwen3TtsEngineBuilder
from sglang_omni.models.qwen3_tts.request_builders import (
    make_qwen3_tts_scheduler_adapters,
)
from sglang_omni.models.sophon_realtime.spoken_text import spoken_text
from sglang_omni.models.sophon_realtime.stages import im_end_id
from sglang_omni.models.sophon_realtime.talker import (
    LEAD_TOKENS,
    SophonFlashTalkerBuilder,
    SophonFlashTalkerRequestData,
    SophonVoices,
    SpokenTokens,
    reply_token_ids,
    talker_params,
)
from sglang_omni.models.sophon_realtime.talker_runner import (
    SophonFlashTalkerModelRunner,
)
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.omni_scheduler import OmniSchedulerArguments
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData


class SophonTalkerScheduler(QwenTalkerScheduler):
    """Starts a reply once LEAD_TOKENS spoken tokens are ready; a reply with nothing to say passes on silent."""

    def __init__(
        self,
        *args: object,
        spoken: SpokenTokens,
        enable_partial_start: bool,
        im_end_token_id: int,
        **kwargs: Unpack[OmniSchedulerArguments[SGLangARRequestData]],
    ) -> None:
        super().__init__(
            *args,
            enable_partial_start=enable_partial_start,
            im_end_token_id=im_end_token_id,
            **kwargs,
        )
        self.spoken = spoken

    def spoken_count(self, payload: StagePayload, final: bool) -> int:
        direct_text = talker_params(payload).get("text")
        if isinstance(direct_text, str):
            return len(
                self.spoken.tokens_from(spoken_text(direct_text, True), 0, True)[0]
            )
        else:
            return len(
                self.spoken(
                    reply_token_ids(
                        list(payload.prefetched_chunks or []), self.spoken.im_end
                    ),
                    final,
                )
            )

    def is_request_build_ready(
        self, payload: StagePayload, *, pending_stream_done: bool
    ) -> bool:
        if pending_stream_done or is_direct_text(payload):
            return True
        else:
            return self.spoken_count(payload, final=False) >= LEAD_TOKENS

    def complete_without_generation(
        self, payload: StagePayload, session_unit: object = None
    ) -> StagePayload | None:
        if (
            not (payload.prefetched_stream_done or is_direct_text(payload))
            or self.spoken_count(payload, final=True) > 0
        ):
            return None
        else:
            return replace(payload, data={**payload.data, NO_SPEECH: True})


def is_direct_text(payload: StagePayload) -> bool:
    """A text to say, given with the request instead of streamed by the thinker."""
    return isinstance(talker_params(payload).get("text"), str)


def read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text()) if path.is_file() else {}


class SophonFlashTalkerEngineBuilder(Qwen3TtsEngineBuilder):
    model_name = "Sophon-Realtime Flash talker"
    supports_async_decode = False

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        super().pre_infra_setup(checkpoint_dir)
        checkpoint_root = Path(checkpoint_dir).resolve().parent
        config = read_json(checkpoint_root / "config.json")
        voice_dir = checkpoint_root / str(config.get("voices_subdir") or "voices")
        thinker_dir = checkpoint_root / str(config.get("thinker_subdir") or "thinker")
        thinker_tokenizer = AutoTokenizer.from_pretrained(thinker_dir)
        self.spoken = SpokenTokens(
            tokenizer=thinker_tokenizer,
            talker_tokenizer=AutoTokenizer.from_pretrained(checkpoint_dir),
            im_end=im_end_id(thinker_tokenizer),
        )
        self.sophon_builder = SophonFlashTalkerBuilder(
            voices=SophonVoices(voice_dir=str(voice_dir)),
            spoken=self.spoken,
            default_language=str(config.get("default_language") or "zh"),
            generation_defaults=read_json(
                Path(checkpoint_dir) / "generation_config.json"
            ),
        )

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> SophonFlashTalkerModelRunner:
        return SophonFlashTalkerModelRunner(
            model_worker,
            output_proc,
            leading_silence_mask_frames=self.leading_silence_mask_frames,
            silence_codec_ids=self.silence_codec_ids,
        )

    def make_adapters(self, model: torch.nn.Module) -> tuple[
        SophonFlashTalkerBuilder,
        Callable[[SophonFlashTalkerRequestData], StagePayload],
    ]:
        # The stock adapters give the codec stream to the vocoder; the requests are ours.
        _, _, self.stream_output_builder = make_qwen3_tts_scheduler_adapters(
            model=model, wrapper=self.wrapper, samples_on_device=False
        )
        return self.sophon_builder, self.sophon_builder.result

    def extra_scheduler_kwargs(self):
        return {
            **super().extra_scheduler_kwargs(),
            "stream_chunk_handler": self.sophon_builder.append_text_chunk,
            "stream_done_handler": self.sophon_builder.mark_thinker_done,
        }

    def make_scheduler(
        self,
        *,
        model_worker,
        tree_cache,
        req_to_token_pool,
        token_to_kv_pool_allocator,
        server_args,
        model_config,
        model_runner,
        request_builder,
        result_adapter,
        extra_scheduler_kwargs=None,
    ) -> SophonTalkerScheduler:
        if extra_scheduler_kwargs is None:
            extra_scheduler_kwargs = self.extra_scheduler_kwargs()
        else:
            pass
        return SophonTalkerScheduler(
            tp_worker=model_worker,
            tree_cache=tree_cache,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            server_args=server_args,
            model_config=model_config,
            model_runner=model_runner,
            request_builder=request_builder,
            result_adapter=result_adapter,
            abort_callback=self.make_abort_callback(),
            request_finished_callback=self.make_request_finished_callback(),
            spoken=self.spoken,
            enable_partial_start=True,
            im_end_token_id=self.spoken.im_end,
            **self.extra_scheduler_callbacks(),
            **extra_scheduler_kwargs,
        )


def create_sophon_flash_talker_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str = "bfloat16",
    server_args_overrides: Mapping[str, object] | None = None,
    shares_vocoder_process: bool = False,
):
    return SophonFlashTalkerEngineBuilder(
        shares_vocoder_process=shares_vocoder_process,
    ).build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype=dtype,
        server_args_overrides=server_args_overrides,
    )

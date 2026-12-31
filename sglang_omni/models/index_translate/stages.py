# SPDX-License-Identifier: Apache-2.0
"""Build a single shared SGLang decoder for translation and transcription."""

import json
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

import torch
from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    resolved_view,
)
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import Backend as CudaGraphBackend
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.index_translate import DENSE_OMNI_SCALES
from sglang_omni.models.index_translate.config import (
    is_bf16_omni_on_cuda,
    resolve_index_package,
)
from sglang_omni.models.index_translate.cues import INCOMPLETE_TIMESTAMP, TIMESTAMP
from sglang_omni.models.index_translate.frontend import IndexFrontend
from sglang_omni.models.index_translate.package import OmniPackage
from sglang_omni.models.index_translate.requests import (
    TranslationProcessor,
    TranslationRequest,
)
from sglang_omni.models.index_translate.runner import TranslationRunner
from sglang_omni.models.index_translate.sglang_model import (
    IndexTranslateDense,
    IndexTranslateMoe,
)
from sglang_omni.models.index_translate.subtitles import SubtitleWindows
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.bootstrap import InfrastructureOptions
from sglang_omni.scheduling.engine_factory import (
    AsrEngineBuilder,
    GenerationDefaults,
    SchedulerExtras,
)
from sglang_omni.scheduling.exact_text_streaming import (
    ExactTextStreamState,
    TokenTextDecoder,
)
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import RequestOutput

MAX_PREFILL_REQUESTS = 16


class ResultBuilder(Protocol):
    def __call__(self, request: TranslationRequest) -> StagePayload: ...


class TranslationEngine(AsrEngineBuilder[TranslationRequest]):
    model_name = "Index-Translate"
    supports_context_length_override = True
    supports_breakable_prefill_cuda_graph = True
    uses_draft = False
    build_on_arrival = False
    subtitle_2b = False
    use_2b_decode_defaults = False
    prefill_batch_size = MAX_PREFILL_REQUESTS
    decode_coalesce_ms = 0.0

    def __init__(self, *, tp_rank: int = 0, nccl_port: int | None = None) -> None:
        self.tp_rank = tp_rank
        self.nccl_port = nccl_port

    def resolve_checkpoint(self, model_path: str) -> str:
        self.root = resolve_index_package(model_path)
        self.package = OmniPackage.read(self.root)
        # note (Codex): The 35B MoE dropped target lines in large mixed batches.
        self.build_on_arrival = (
            self.package is not None and self.package.scale in DENSE_OMNI_SCALES
        )
        return str(self.package.language if self.package else self.root / "llm")

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        config = json.loads((Path(checkpoint_dir) / "config.json").read_text())
        if config["model_type"] == "qwen3_5":
            self.subtitle_2b = (
                Path(checkpoint_dir) == self.root / "llm"
                and config["text_config"]["hidden_size"] == 2048
                and not config.get("quantization_config")
            )
            self.model_arch_override = "IndexTranslateDense"
            ModelRegistry.models[self.model_arch_override] = IndexTranslateDense
        elif config["model_type"] in ("qwen3_5_moe_text", "qwen3_5_moe"):
            self.model_arch_override = "IndexTranslateMoe"
            ModelRegistry.models[self.model_arch_override] = IndexTranslateMoe
        else:
            self.model_arch_override = None

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        max_requests = self.server_args_overrides["max_running_requests"]
        assert isinstance(max_requests, int)
        self.prefill_batch_size = min(max_requests, MAX_PREFILL_REQUESTS)
        defaults: GenerationDefaults = {
            "max_running_requests": max_requests,
            "disable_cuda_graph": False,
            "enable_torch_compile": False,
            "disable_overlap_schedule": True,
            "disable_radix_cache": True,
            "enable_mixed_chunk": False,
            "chunked_prefill_size": -1,
            "max_prefill_tokens": self.context_length,
            # Prefills above the cap run eagerly.
            "cuda_graph_backend_prefill": CudaGraphBackend.BREAKABLE,
            "cuda_graph_max_bs_prefill": 2048,
            "trust_remote_code": False,
            "dtype": dtype,
        }
        # The Ascend chunk GDN operator requires a bfloat16 SSM state while the
        # checkpoint declares float32.
        if current_platform.is_npu():
            defaults["mamba_ssm_dtype"] = "bfloat16"
        else:
            pass
        # note (Codex): Derive the default bucket list from the operator's per-phase cap.
        cap = self.server_args_overrides.get("cuda_graph_max_bs_decode")
        if isinstance(cap, int):
            defaults["cuda_graph_max_bs"] = cap
        else:
            pass
        return defaults

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        # note (Codex): Free-form CLI lists arrive as JSON strings. Let SGLang reject conflicting explicit aliases.
        for name in ("cuda_graph_bs", "cuda_graph_bs_decode"):
            sizes = overrides.get(name)
            if isinstance(sizes, str):
                overrides[name] = json.loads(sizes)
            else:
                pass
        if (
            "cuda_graph_bs_decode" in overrides
            and "cuda_graph_bs" not in self.server_args_overrides
        ):
            overrides.pop("cuda_graph_bs")
        else:
            pass
        # note (Codex): SGLang still admits a single longer prompt whole.
        # Bound multi-request prefills by the largest captured bucket.
        buckets = overrides.get("cuda_graph_bs_prefill")
        if (
            self.build_on_arrival
            and isinstance(buckets, list)
            and buckets
            and "max_prefill_tokens" not in self.server_args_overrides
        ):
            overrides["max_prefill_tokens"] = min(self.context_length, max(buckets))
        else:
            pass
        algorithm = SpeculativeAlgorithm.from_string(
            overrides.get("speculative_algorithm")
        )
        if algorithm.is_none():
            if self.subtitle_2b and current_platform.is_cuda():
                scale = "2B"
            elif self.build_on_arrival and is_bf16_omni_on_cuda(self.root):
                assert self.package is not None
                scale = self.package.scale
            else:
                return
            if (
                overrides["dtype"] != "bfloat16"
                or overrides.get("quantization") is not None
                or overrides["disable_cuda_graph"]
            ):
                return
            elif scale == "9B":
                self.decode_coalesce_ms = 16.0
            else:
                max_rows = overrides["cuda_graph_max_bs"]
                assert isinstance(max_rows, int)
                self.use_2b_decode_defaults = scale == "2B" and max_rows <= 16
                if self.use_2b_decode_defaults and not {
                    "cuda_graph_bs",
                    "cuda_graph_bs_decode",
                }.intersection(self.server_args_overrides):
                    # note (Codex): Padded decode rows bypass metadata graph replay.
                    overrides["cuda_graph_bs"] = list(range(1, max_rows + 1))
                else:
                    pass
            return
        elif algorithm != SpeculativeAlgorithm.EAGLE:
            raise ValueError(
                "Index-Translate drafts with the checkpoint's own MTP layer. Set speculative_algorithm to NEXTN"
            )
        else:
            index = Path(self.checkpoint_dir) / "model.safetensors.index.json"
        if not index.is_file() or not any(
            name.startswith("mtp.")
            for name in json.loads(index.read_text())["weight_map"]
        ):
            raise ValueError(
                f"{self.checkpoint_dir} has no MTP layer. Turn off speculative decoding"
            )
        else:
            steps = overrides.get("speculative_num_steps") or 3
        overrides.update(
            speculative_draft_model_path=self.checkpoint_dir,
            speculative_draft_model_revision=None,
            speculative_num_steps=steps,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=steps + 1,
        )
        self.uses_draft = True

    def infra_kwargs(self) -> InfrastructureOptions:
        return {
            "supports_speculative_decoding": self.uses_draft,
            "enable_async_decode": self.uses_draft,
            "tp_rank": self.tp_rank,
            "nccl_port": self.nccl_port,
        }

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        super().validate_before_infrastructure(server_args)
        resolved = resolved_view(server_args)
        if (
            current_platform.is_npu()
            and resolved.tp_size > 1
            and (
                resolved.cuda_graph_config.decode.backend != CudaGraphBackend.DISABLED
                or resolved.cuda_graph_config.prefill.backend
                != CudaGraphBackend.DISABLED
            )
        ):
            # CANN 9.1 corrupts the host heap when per-stream task queues and
            # HCCL graph capture run together, so TP>1 graphs run without a
            # host task queue.
            if (
                os.environ.get("TASK_QUEUE_ENABLE", "1") != "0"
                or os.environ.get("ASCEND_LAUNCH_BLOCKING") == "1"
            ):
                raise ValueError(
                    f"{self.model_name} NPU graphs with tp_size>1 require "
                    "TASK_QUEUE_ENABLE=0 and ASCEND_LAUNCH_BLOCKING unset or 0 "
                    "before starting the server"
                )
            else:
                pass
        else:
            pass
        if not resolved.disable_radix_cache or resolved.chunked_prefill_size > 0:
            raise ValueError(
                "Index-Translate requires a full, uncached multimodal prefill"
            )
        else:
            decode = resolved.cuda_graph_config.decode
        # note (Codex): A per-phase switch or a nested decode configuration can override the proposed buckets.
        self.use_2b_decode_defaults = (
            self.use_2b_decode_defaults
            and decode.backend != CudaGraphBackend.DISABLED
            and decode.max_bs <= 16
            and decode.bs == list(range(1, decode.max_bs + 1))
        )
        if decode.backend == CudaGraphBackend.DISABLED:
            self.decode_coalesce_ms = 0.0
        elif self.use_2b_decode_defaults and self.build_on_arrival:
            self.decode_coalesce_ms = 32.0
        else:
            pass

    def before_memory_pool(
        self,
        *,
        model_worker: ModelWorker,
        checkpoint_dir: str,
        device: str,
        gpu_id: int,
        server_args: ServerArgs,
    ) -> None:
        if self.use_2b_decode_defaults and attention_backends_of(
            resolved_view(server_args)
        ) == ("fa3", "fa3"):
            # note (Codex): A captured metadata graph reads the same buffers on replay.
            glue = envs.SGLANG_ENABLE_METADATA_GLUE_GRAPH
            skip_view = envs.SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW
            if not glue.is_set():
                glue.set(True)
            else:
                pass
            if glue.get() and not skip_view.is_set():
                skip_view.set(True)
            else:
                pass
        else:
            pass
        self.frontend = IndexFrontend(self.root, device)

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> TranslationRunner:
        runner = TranslationRunner(model_worker, output_proc)
        runner.frontend = self.frontend
        runner.blocking_completion = self.use_2b_decode_defaults
        return runner

    def make_adapters(
        self, model: torch.nn.Module
    ) -> tuple[TranslationProcessor, ResultBuilder]:
        processor = TranslationProcessor(
            Path(self.checkpoint_dir), self.context_length, self.package
        )
        processor.uses_draft = self.uses_draft
        self.result = TranslationResult(processor)
        if self.use_2b_decode_defaults and self.build_on_arrival:
            # note (Codex): Coalesce visible translation deltas after the first, never the final flush.
            self.result.translation_interval = 0.008
        else:
            pass
        return processor, self.result.complete

    def extra_scheduler_kwargs(self) -> SchedulerExtras[TranslationRequest]:
        start_early = self.build_on_arrival or self.use_2b_decode_defaults
        return {
            "stream_output_builder": self.result,
            "enable_async_decode": True,
            "async_prefill": True,
            "request_build_max_workers": 4,
            "early_request_builds": start_early,
            "wake_on_admission_ready": self.use_2b_decode_defaults
            or (self.build_on_arrival and is_bf16_omni_on_cuda(self.root)),
            "request_build_max_pending": MAX_PREFILL_REQUESTS if start_early else None,
            "prefill_coalesce_requests": self.prefill_batch_size,
            "prefill_coalesce_wait_ms": self.decode_coalesce_ms or 8.0,
            "prefill_coalesce_after_builds_during_decode": self.decode_coalesce_ms > 0,
            "prefill_coalesce_when_idle": True,
            "prefill_coalesce_requires_pending_builds": True,
        }


class TranslationResult:
    translation_interval = 0.0

    def __init__(self, processor: TranslationProcessor) -> None:
        self.tokenizer = processor.tokenizer.backend_tokenizer

    @staticmethod
    def translated_lines(text: str) -> str:
        if "[" not in text:
            sections = [text]
        elif TIMESTAMP.match(text):
            # note (Codex): A missing translation must not turn the next cue's source into a target.
            stride = TIMESTAMP.groups + 1
            sections = TIMESTAMP.split(text)[stride::stride]
        else:
            # note (Codex): Untimed pairs can include a marker between the source and its translation.
            sections = [TIMESTAMP.sub("\n", text)]
        translations = []
        for section in sections:
            lines = [line.strip() for line in section.splitlines() if line.strip()]
            translations.extend(lines[1::2])
        return "\n".join(translations)

    def decode_translation(self, token_ids: list[int]) -> str:
        return self.translated_lines(self.decode(token_ids))

    def translation_decoder(self) -> TokenTextDecoder:
        prefix = ""
        decoded_tokens = 0

        def decode_increment(token_ids: list[int]) -> str:
            nonlocal prefix, decoded_tokens
            suffix = self.decode(token_ids[decoded_tokens:])
            text = prefix + suffix
            # note (Codex): Qwen2 byte tokens can finish a character in the next step.
            if not suffix.endswith("\ufffd"):
                prefix = text
                decoded_tokens = len(token_ids)
            else:
                pass
            # note (Codex): A closing bracket can turn an apparent target line into a timestamp.
            if "[" in text:
                text = INCOMPLETE_TIMESTAMP.sub("", text)
            else:
                pass
            return self.translated_lines(text)

        return decode_increment

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    def __call__(
        self, request_id: str, request: TranslationRequest, output: RequestOutput
    ) -> list[OutgoingMessage]:
        assert request.stage_payload is not None
        if not request.stage_payload.request.params.get("stream"):
            return []
        elif isinstance(request.stage_payload.data, SubtitleWindows):
            if output.data is not None:
                return []
            else:
                windows = request.stage_payload.data
                lines = windows.render(self.decode(request.output_ids))
                delta = ("\n" if windows.lines and lines else "") + "\n".join(lines)
        else:
            if request.stream_state is None:
                request.stream_state = ExactTextStreamState(
                    decoder=(
                        self.translation_decoder()
                        if request.only_translation
                        else self.decode
                    ),
                    interval_seconds=(
                        self.translation_interval if request.only_translation else 0.0
                    ),
                )
            elif output.finished and request.only_translation:
                request.stream_state.decoder = self.decode_translation
            else:
                pass
            delta = request.stream_state.step(
                output.data,
                terminal=output.finished,
                now_seconds=time.perf_counter(),
            )
        if not delta:
            return []
        else:
            return [
                OutgoingMessage(
                    request_id=request_id,
                    type="stream",
                    data={"text": delta, "modality": "text", "stage_name": "translate"},
                    metadata={"token_id": output.data, "modality": "text"},
                )
            ]

    def flush(
        self, request_id: str, request: TranslationRequest
    ) -> list[OutgoingMessage]:
        # Final token ids are authoritative only after scheduler completion.
        return self(
            request_id,
            request,
            RequestOutput(request_id=request_id, data=None, finished=True),
        )

    def complete(self, request: TranslationRequest) -> StagePayload:
        payload = request.stage_payload
        assert payload is not None and request.input_ids is not None
        decode = self.decode_translation if request.only_translation else self.decode
        text = decode(request.output_ids).strip()
        if isinstance(payload.data, SubtitleWindows):
            windows = payload.data
            windows.append(text)
            windows.prompt_tokens += len(request.input_ids)
            windows.completion_tokens += len(request.output_ids)
            windows.weight_version = request.weight_version
            if request.spec_tokens_details is not None:
                windows.spec_tokens_details.append(request.spec_tokens_details)
            else:
                pass
            if request.finish_reason == "length":
                windows.finish_reason = "length"
            else:
                pass
            return payload
        else:
            pass
        elapsed = time.perf_counter() - request.start_time
        return StagePayload(
            request_id=payload.request_id,
            request=payload.request,
            data={
                "modality": "text",
                "text": text,
                "language": request.language,
                "weight_version": request.weight_version,
                "spec_tokens_details": request.spec_tokens_details,
                "duration_s": request.duration_s,
                "token_ids": (
                    self.tokenizer.encode(text, add_special_tokens=False).ids
                    if request.only_translation
                    else request.output_ids
                ),
                "finish_reason": request.finish_reason,
                "usage": {
                    "prompt_tokens": len(request.input_ids),
                    "completion_tokens": len(request.output_ids),
                    "engine_time_s": elapsed,
                },
            },
        )


def create_executor(
    model_path: str,
    *,
    dtype: str,
    device: str | None = None,
    gpu_id: int | None = None,
    tp_rank: int = 0,
    tp_size: int = 1,
    nccl_port: int | None = None,
    server_args_overrides: Mapping[str, object] | None = None,
) -> OmniScheduler[TranslationRequest]:
    return TranslationEngine(tp_rank=tp_rank, nccl_port=nccl_port).build(
        (
            str(resolve_index_package(model_path, server_args_overrides))
            if server_args_overrides and server_args_overrides.get("revision")
            else model_path
        ),
        device=device,
        gpu_id=gpu_id,
        dtype=dtype,
        server_args_overrides={**(server_args_overrides or {}), "tp_size": tp_size},
    )

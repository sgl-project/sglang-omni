# SPDX-License-Identifier: Apache-2.0
"""Zonos3 SGLang engine builder: the AR stage that samples delayed frame rows."""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from pathlib import Path

import torch
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.environ import envs
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import cpu_has_amx_support
from tokenizers import Tokenizer
from transformers import AutoConfig

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.zonos3 import CAPABILITIES
from sglang_omni.models.zonos3.chat_format import ChatVocabulary
from sglang_omni.models.zonos3.chat_requests import (
    Zonos3ChatRequestBuilder,
    Zonos3ChatRequestData,
    Zonos3ChatResultAdapter,
    Zonos3ChatStreamOutputBuilder,
)
from sglang_omni.models.zonos3.chat_runner import Zonos3ChatModelRunner
from sglang_omni.models.zonos3.hf_config import (
    CHAT_FORMAT_VERSION,
    MODEL_TYPE,
    SGLANG_ARCHITECTURE,
    Zonos3Config,
    checkpoint_file,
    checkpoint_shards,
    language_model_directory,
    load_params,
    serving_checkpoint,
    zonos3_config_from_params,
)
from sglang_omni.models.zonos3.model_runner import Zonos3ModelRunner
from sglang_omni.models.zonos3.request_builders import (
    Zonos3RequestBuilder,
    Zonos3RequestData,
    Zonos3ResultAdapter,
    Zonos3StreamOutputBuilder,
)
from sglang_omni.models.zonos3.sglang_model import EXPERT_MODE, Zonos3SGLangModel
from sglang_omni.platforms import current_platform
from sglang_omni.scheduling.bootstrap import InfrastructureOptions
from sglang_omni.scheduling.engine_factory import (
    GenerationDefaults,
    SchedulerExtras,
    SGLangGenerationEngineBuilder,
)
from sglang_omni.scheduling.generation_batch_policy import CudaGraphBackend
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.speculative.dflash_draft import (
    draft_worker_class,
    materialize_draft_checkpoint,
)
from sglang_omni.vendor.sglang.server_args import override_server_args

# The Triton attention backend has no CPU build.
ATTENTION_BACKEND = "intel_amx" if current_platform.is_cpu() else "triton"
PAGE_SIZE = 1
# note (zhaochenyang20): A 60 s voice reference is about 900 prompt rows at 15 frames per second; larger prefills run eagerly. SeedTTS EN prompts (sheared reference, three condition rows, three silence rows) are 69-178 rows, and at concurrency 16 every prefill batch, at most 1275 rows, replayed a captured bucket on one H100.
PREFILL_CUDA_GRAPH_MAX_TOKENS = 2048
# note (wilsonzheng0327): verify keeps a gated delta state per draft position, 9 times the decode state; on two H100s at the default engine fraction 64 requests needed 15.8 GiB of state against a 4.2 GiB budget and 16 left 0.1 GiB for the KV cache, and with the DFlash2 draft greedy throughput no longer beat the plain server from 8 to 16 requests.
DRAFT_MAX_RUNNING_REQUESTS = 12
# note (wilsonzheng0327): two H200s hold the verify state of 32 requests at the default engine fraction, and the 32 slots raised greedy chat at 32 requests from 1225 to 1752 tok/s and ASR from 1278 to 1784 tok/s with the DFlash2 draft.
LARGE_GPU_DRAFT_MAX_RUNNING_REQUESTS = 32
LARGE_GPU_MIN_BYTES = 120 * 1024**3
# On one H200 the bf16 target and draft leave 3.30 GiB at the default
# fraction. Four requests need 2.43 GiB of verify state, 32 need 16.03 GiB.
SINGLE_GPU_DRAFT_MAX_RUNNING_REQUESTS = 4
SINGLE_GPU_LARGE_DRAFT_MIN_BYTES = 160 * 1024**3
# The file names the SGLang loader looks for next to config.json, by the checkpoint's own extension.
SHIM_CHECKPOINT_FILE_NAMES = {
    ".pth": "pytorch_model.bin",
    ".safetensors": "model.safetensors",
}


def chat_vocabulary(model_directory: str) -> ChatVocabulary:
    """The text ids of a chat-layout language model directory's tokenizer."""
    tokenizer_spec = load_params(model_directory)["model"]["text_tokenizer_spec"]
    return ChatVocabulary(
        tokenizer=Tokenizer.from_file(
            os.path.join(model_directory, tokenizer_spec["path"])
        ),
        text_token_offset=int(tokenizer_spec["offset"]),
        begin_of_text_id=int(tokenizer_spec["bos"]),
        end_of_text_id=int(tokenizer_spec["eos"]),
    )


class Zonos3EngineBuilder(
    SGLangGenerationEngineBuilder[Zonos3RequestData | Zonos3ChatRequestData]
):
    """One engine per tensor-parallel rank; no radix cache or chunked prefill; async decode overlaps the host and device steps of a model without the chat layout."""

    model_name = "Zonos3"
    supports_breakable_prefill_cuda_graph = (
        CAPABILITIES.supports_breakable_prefill_cuda_graph
    )

    def __init__(
        self,
        *,
        context_length: int,
        max_running_requests: int,
        mem_fraction_static: float | None,
        cuda_graph: bool,
        async_decode: bool,
        vocoder_initial_chunk_frames: int,
        vocoder_steady_chunk_frames: int,
        tp_rank: int,
        tp_size: int,
        nccl_port: int | None,
        has_sm9_pair: bool,
    ) -> None:
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.nccl_port = nccl_port
        self.model_directory: str | None = None
        self.context_length = context_length
        self.max_running_requests = max_running_requests
        self.mem_fraction_static = mem_fraction_static
        self.cuda_graph = cuda_graph
        self.is_small_chat = False
        self.async_decode = async_decode
        self.has_sm9_pair = has_sm9_pair
        self.vocoder_initial_chunk_frames = vocoder_initial_chunk_frames
        self.vocoder_steady_chunk_frames = vocoder_steady_chunk_frames
        self.model: Zonos3SGLangModel | None = None
        self.draft_checkpoint: tempfile.TemporaryDirectory[str] | None = None
        self.speculative_worker_class: type[DFlashWorkerV2] | None = None

    def resolve_checkpoint(self, model_path: str) -> str:
        """A directory the SGLang loader reads: config.json plus the language model weights."""
        model_directory = os.path.abspath(
            language_model_directory(serving_checkpoint(model_path))
        )
        self.model_directory = model_directory
        config = zonos3_config_from_params(load_params(model_directory))
        self.is_small_chat = (
            config.chat_format == CHAT_FORMAT_VERSION
            and config.hidden_size == 2560
            and config.num_hidden_layers == 48
            and config.has_split_linear_gates
        )
        if config.context_dequantizer_file:
            config.context_dequantizer_file = os.path.join(
                model_directory, config.context_dequantizer_file
            )
        else:
            pass
        shim_directory = tempfile.mkdtemp(prefix="zonos3_sglang_")
        atexit.register(shutil.rmtree, shim_directory, ignore_errors=True)
        config.save_pretrained(shim_directory)
        weights_file = checkpoint_file(model_directory)
        if weights_file.endswith(".index.json"):
            # Sharded weights: the index and every shard it names.
            shard_names = checkpoint_shards(Path(weights_file))
            for file_name in (os.path.basename(weights_file), *shard_names):
                os.symlink(
                    os.path.join(model_directory, file_name),
                    os.path.join(shim_directory, file_name),
                )
        else:
            os.symlink(
                weights_file,
                os.path.join(
                    shim_directory,
                    SHIM_CHECKPOINT_FILE_NAMES[os.path.splitext(weights_file)[1]],
                ),
            )
        return shim_directory

    def infra_kwargs(self) -> InfrastructureOptions:
        if self.speculative_worker_class is None:
            return {"tp_rank": self.tp_rank, "nccl_port": self.nccl_port}
        else:
            return {
                "tp_rank": self.tp_rank,
                "nccl_port": self.nccl_port,
                "supports_speculative_decoding": True,
                "speculative_worker_class": self.speculative_worker_class,
                "enable_async_decode": self.async_decode,
            }

    def pre_infra_setup(self, checkpoint_directory: str) -> None:
        """Register the classes the shim config names and size the gated delta net prefill graphs; the directory is the contract."""
        AutoConfig.register(MODEL_TYPE, Zonos3Config, exist_ok=True)
        ModelRegistry.models[SGLANG_ARCHITECTURE] = Zonos3SGLangModel
        # note (ratish): the linear backend reads both when the stage builds it; off by default, the extend would break the prefill graph at every GDN layer.
        envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.set(self.cuda_graph)
        envs.SGLANG_GDN_PREFILL_GRAPH_MAX_SEQS.set(self.max_running_requests)

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        return {
            "max_running_requests": self.max_running_requests,
            "disable_cuda_graph": not self.cuda_graph,
            # note (zhaochenyang20): an eager prefill launches every kernel of the residual mixing and the experts from Python while the running requests wait.
            "cuda_graph_backend_prefill": (
                CudaGraphBackend.BREAKABLE
                if self.cuda_graph
                else CudaGraphBackend.DISABLED
            ),
            "cuda_graph_max_bs_prefill": PREFILL_CUDA_GRAPH_MAX_TOKENS,
            "disable_overlap_schedule": True,
            "disable_radix_cache": True,
            "enable_mixed_chunk": False,
            "chunked_prefill_size": -1,
            "attention_backend": ATTENTION_BACKEND,
            "enable_torch_compile": False,
            "mem_fraction_static": self.mem_fraction_static,
            "sampling_backend": "pytorch",
            "trust_remote_code": False,
            "dtype": dtype,
        }

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        overrides.setdefault("page_size", PAGE_SIZE)
        overrides.setdefault("tp_size", self.tp_size)
        # note (zhaochenyang20): Capture each live batch from 9 through 16 on one or two ranks to reduce padding as streams finish.
        batch_sizes = overrides.get("cuda_graph_bs")
        if (
            self.is_small_chat
            and self.cuda_graph
            and not overrides.get("disable_cuda_graph")
            and overrides.get("max_running_requests") == 64
            and overrides.get("cuda_graph_max_bs") == 64
            and self.server_args_overrides.keys() <= {"cuda_graph_max_bs"}
            and isinstance(batch_sizes, list)
            and current_platform.is_cuda()
            and torch.device(self.device).type == "cuda"
            and (
                (
                    self.tp_size == 1
                    and torch.cuda.get_device_capability(self.device)[0] == 9
                )
                or (self.tp_size == 2 and self.has_sm9_pair)
            )
        ):
            overrides["cuda_graph_bs"] = sorted({*batch_sizes, *range(9, 16)})
        else:
            pass
        draft_model_path = overrides.get("speculative_draft_model_path")
        speculative_algorithm = SpeculativeAlgorithm.from_string(
            overrides.get("speculative_algorithm")
        )
        if speculative_algorithm.is_none():
            if draft_model_path is not None:
                raise ValueError(
                    "speculative_draft_model_path needs a speculative_algorithm"
                )
            else:
                pass
        elif not speculative_algorithm.is_dflash():
            raise ValueError(
                f"Zonos3 speculative decoding supports DFLASH, not {speculative_algorithm.name}"
            )
        elif draft_model_path is None:
            raise ValueError(
                "speculative_algorithm=DFLASH needs speculative_draft_model_path"
            )
        else:
            # note (wilsonzheng0327): SGLang reads the draft config while resolving the server args, so the flat copy must exist before that.
            self.draft_checkpoint = materialize_draft_checkpoint(
                str(draft_model_path), overrides.get("speculative_draft_model_revision")
            )
            overrides["speculative_draft_model_path"] = self.draft_checkpoint.name
            overrides["speculative_draft_model_revision"] = None
            self.speculative_worker_class = draft_worker_class(
                self.draft_checkpoint.name
            )
            # note (wilsonzheng0327): with Triton gated delta rule kernels the captured verify graph raised an illegal instruction from 3 requests on (H200, TP=2), and FlashInfer's ran clean at 2, 3, 4 and 8; SGLang runs FlashInfer verify only beside FlashInfer decode or prefill.
            overrides.setdefault("linear_attn_decode_backend", "flashinfer")
            overrides.setdefault("linear_attn_verify_backend", "flashinfer")
            if "max_running_requests" not in self.server_args_overrides:
                gpu_bytes = (
                    torch.cuda.get_device_properties(self.device).total_memory
                    if current_platform.is_cuda()
                    else 0
                )
                if (
                    self.is_small_chat
                    and self.tp_size == 1
                    and gpu_bytes < SINGLE_GPU_LARGE_DRAFT_MIN_BYTES
                ):
                    draft_limit = SINGLE_GPU_DRAFT_MAX_RUNNING_REQUESTS
                elif gpu_bytes >= LARGE_GPU_MIN_BYTES:
                    draft_limit = LARGE_GPU_DRAFT_MAX_RUNNING_REQUESTS
                else:
                    draft_limit = DRAFT_MAX_RUNNING_REQUESTS
                overrides["max_running_requests"] = min(
                    self.max_running_requests, draft_limit
                )
            else:
                pass

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        chunked_prefill_size = server_args.chunked_prefill_size or 0
        if current_platform.is_cpu() and not cpu_has_amx_support():
            raise ValueError(
                "Zonos3 on CPU requires an Intel Xeon with AMX: SGLang's CPU convolution reads weights that only AMX loading packs."
            )
        elif not server_args.disable_radix_cache:
            raise ValueError("Zonos3 needs disable_radix_cache=True")
        elif chunked_prefill_size > 0 or server_args.enable_mixed_chunk:
            raise ValueError(
                "Zonos3 needs chunked_prefill_size <= 0 and no mixed chunk: the frame "
                "state has no rollback for a partial prompt"
            )
        elif not server_args.disable_overlap_schedule:
            raise ValueError("Zonos3 runs without overlap scheduling")
        elif server_args.page_size != PAGE_SIZE:
            raise ValueError(f"Zonos3 keeps page_size={PAGE_SIZE}")
        elif (server_args.tp_size, server_args.pp_size, server_args.dp_size) != (
            self.tp_size,
            1,
            1,
        ):
            raise ValueError(
                f"Zonos3 runs on the tts_engine stage's {self.tp_size} tensor-parallel "
                f"ranks without pipeline or data parallelism"
            )
        else:
            pass
        resolved_server_args = resolved_view(server_args)
        if EXPERT_MODE == "nvfp4":
            if resolved_server_args.moe_runner_backend in (None, "auto"):
                # The automatic backend on Blackwell also quantizes activations, with scales the checkpoint does not have.
                override_server_args(
                    server_args,
                    "zonos3-nvfp4-expert-backend",
                    moe_runner_backend="marlin",
                )
            elif resolved_server_args.moe_runner_backend != "marlin":
                raise ValueError(
                    f"ZONOS3_EXPERTS=nvfp4 runs on moe_runner_backend=marlin, not {resolved_server_args.moe_runner_backend}"
                )
            else:
                pass
        else:
            pass
        if resolved_server_args.max_total_tokens is None:
            decode_graph_config = resolved_server_args.cuda_graph_config.decode
            graph_batch_size = max(
                [
                    resolved_server_args.max_running_requests,
                    decode_graph_config.max_bs or 0,
                    *(decode_graph_config.bs or []),
                ]
            )
            # note (zhaochenyang20): Without the radix cache only running contexts and one padding slot per graph request hold KV.
            override_server_args(
                server_args,
                "zonos3-reachable-kv-capacity",
                max_total_tokens=(
                    resolved_server_args.max_running_requests * self.context_length
                    + graph_batch_size
                ),
            )
        else:
            pass

    def setup_model(
        self,
        *,
        model_worker: ModelWorker,
        checkpoint_dir: str,
        device: str,
        gpu_id: int,
        server_args: ServerArgs,
    ) -> None:
        """Keep the model for the runner and adapters; the other arguments are the interface contract."""
        model = model_worker.model_runner.model
        assert isinstance(model, Zonos3SGLangModel)
        self.model = model

    def make_model_runner(
        self, model_worker: ModelWorker, output_processor: SGLangOutputProcessor
    ) -> Zonos3ModelRunner | Zonos3ChatModelRunner:
        assert self.model is not None and self.model_directory is not None
        if self.model.config.chat_format is None:
            return Zonos3ModelRunner(model_worker, output_processor, model=self.model)
        else:
            model_runner = Zonos3ChatModelRunner(
                model_worker,
                output_processor,
                model=self.model,
                vocabulary=chat_vocabulary(self.model_directory),
            )
            # Drafted requests decode greedily, so no seed reaches verify.
            model_runner.speculative_ignores_request_seed = True
            return model_runner

    def make_adapters(
        self, model: Zonos3SGLangModel
    ) -> (
        tuple[Zonos3RequestBuilder, Zonos3ResultAdapter]
        | tuple[Zonos3ChatRequestBuilder, Zonos3ChatResultAdapter]
    ):
        assert self.model_directory is not None
        if model.config.chat_format is None:
            return (
                Zonos3RequestBuilder(
                    config=model.config, context_length=self.context_length
                ),
                Zonos3ResultAdapter(
                    codebook_size=model.config.codebook_size,
                    codebook_count=model.config.codebook_count,
                ),
            )
        else:
            if self.speculative_worker_class is None:
                draft_stop_token_ids = None
            else:
                # The audio token opens a speech span, which a draft cannot propose rows of.
                draft_stop_token_ids = frozenset(
                    {chat_vocabulary(self.model_directory).control("audio")}
                )
            return (
                Zonos3ChatRequestBuilder(
                    config=model.config,
                    context_length=self.context_length,
                    draft_stop_token_ids=draft_stop_token_ids,
                ),
                Zonos3ChatResultAdapter(
                    vocabulary=chat_vocabulary(self.model_directory)
                ),
            )

    def extra_scheduler_kwargs(
        self,
    ) -> SchedulerExtras[Zonos3RequestData | Zonos3ChatRequestData]:
        assert self.model is not None and self.model_directory is not None
        if self.model.config.chat_format is not None:
            # The chat runner decides each request's next row on the host, one step at a time.
            return {
                "stream_output_builder": Zonos3ChatStreamOutputBuilder(
                    initial_chunk_frames=self.vocoder_initial_chunk_frames,
                    steady_chunk_frames=self.vocoder_steady_chunk_frames,
                    vocabulary=chat_vocabulary(self.model_directory),
                ),
                # The draft worker decodes a drafted engine's requests and leaves the runner only their prefill.
                "enable_async_decode": self.speculative_worker_class is not None
                and self.async_decode,
                "async_prefill": False,
                "should_run_top_priority_stream": current_platform.is_cuda(),
            }
        else:
            pass
        return {
            "stream_output_builder": Zonos3StreamOutputBuilder(
                codebook_size=self.model.config.codebook_size,
                codebook_count=self.model.config.codebook_count,
                vocoder_initial_chunk_frames=self.vocoder_initial_chunk_frames,
                vocoder_steady_chunk_frames=self.vocoder_steady_chunk_frames,
            ),
            "enable_async_decode": self.async_decode,
            # note (zhaochenyang20): A synchronous prefill drained the pending decode and waited for its own first rows, about 6 ms of the engine loop per prefill and a fifth of it on SeedTTS EN at concurrency 16 on one H100; a lookahead prefill reads them one step later like a decode, which served 2.1% more requests per second non-streaming and 1.9% streaming (3 ABBA pairs each).
            "async_prefill": self.async_decode,
            # note (0xtoward): The engine's steps take a stream above the codec's and the reference encoder's, so its kernels go first when they contend for the GPU.
            "should_run_top_priority_stream": current_platform.is_cuda(),
        }

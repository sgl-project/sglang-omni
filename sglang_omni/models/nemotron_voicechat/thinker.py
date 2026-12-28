from __future__ import annotations

import re

import torch
from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.nemotron_h import NemotronHForCausalLM
from sglang.srt.runtime_context import get_schedule
from sglang.srt.utils import use_intel_amx_backend
from torch import nn

from sglang_omni.models.nemotron_voicechat.fusion import AddFusion

FUNCTION_HEAD_KEY = "stt_model.function_head.weight"
INT8_WEIGHTS = re.compile(
    r"\.(in_proj|out_proj|up_proj|down_proj|q_proj|k_proj|v_proj|o_proj)\.weight$"
)
BACKBONE_RENAMES_MAP = (
    ("stt_model.llm.", "backbone."),
    ("stt_model.embed_tokens.", "backbone.embeddings."),
    ("stt_model.lm_head.", "lm_head."),
)


def quantize_weight_int8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric INT8 rows of a [output, input] weight, and the [output, 1] scale that restores them."""
    weight = weight.float()
    scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127
    return (weight / scale).round().to(torch.int8), scale


class NemotronVoiceChatForCausalLM(nn.Module):
    def __init__(self, *, config, quant_config=None, prefix=""):
        super().__init__()
        self.llm = NemotronHForCausalLM(
            config=config, quant_config=quant_config, prefix=add_prefix("llm", prefix)
        )
        self.function_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("function_head", prefix),
        )
        self.quantizes_int8 = isinstance(quant_config, W8A8Int8Config)
        self.fusion = AddFusion(config.duplex)
        embedding = self.llm.get_input_embeddings().weight
        max_batch = get_schedule().max_running_requests
        self.fusion_buffer = torch.zeros(
            max_batch,
            config.hidden_size,
            device=embedding.device,
            dtype=embedding.dtype,
        )
        self.function_ids = torch.zeros(
            max_batch, dtype=torch.long, device=embedding.device
        )
        self.fusion_token_ids: torch.Tensor = torch.zeros(
            max_batch, 2, dtype=torch.long, device=embedding.device
        )

    def get_input_embeddings(self) -> nn.Module:
        return self.llm.get_input_embeddings()

    def precompile_kernels_after_loading(self) -> None:
        self.llm.precompile_kernels_after_loading()

    def prepare_before_cuda_graph_capture(self, model_runner: ModelRunner) -> None:
        self.llm.prepare_before_cuda_graph_capture(model_runner)

    def forward(
        self, input_ids, positions, forward_batch, input_embeds=None, **omni_kwargs
    ):
        del omni_kwargs
        if input_embeds is None:
            batch_size = input_ids.shape[0]
            input_embeds = self.fusion_buffer[:batch_size]
        else:
            pass
        hidden = self.llm.model.forward(
            input_ids, positions, forward_batch, None, input_embeds
        )
        self.sample_function_ids(hidden, forward_batch)
        return self.llm.logits_processor(
            input_ids, hidden, self.llm.lm_head, forward_batch
        )

    def sample_function_ids(self, hidden, forward_batch):
        if forward_batch.forward_mode == ForwardMode.EXTEND:
            last = torch.cumsum(forward_batch.extend_seq_lens, dim=0) - 1
            hidden = hidden[last]
        else:
            pass
        if use_intel_amx_backend(self.function_head):
            logits = torch.ops.sgl_kernel.weight_packed_linear(
                hidden, self.function_head.weight, None, True
            )
        else:
            logits = self.function_head.quant_method.apply(self.function_head, hidden)
        batch = logits.shape[0]
        # The function id is only sampled at greedy sampling
        self.function_ids[:batch] = logits.argmax(dim=-1)

    def backbone_weights_stream(self, parameters, weights):
        # Drop RNN weights from the stream.
        for name, weight in weights:
            if name == FUNCTION_HEAD_KEY:
                parameter = parameters["function_head.weight"]
                default_weight_loader(parameter, weight)
                continue
            else:
                pass
            for source, target in BACKBONE_RENAMES_MAP:
                if name.startswith(source):
                    name = target + name[len(source) :]
                    if self.quantizes_int8 and INT8_WEIGHTS.search(name):
                        weight, scale = quantize_weight_int8(weight)
                        yield name.removesuffix("weight") + "weight_scale", scale
                    else:
                        pass
                    yield name, weight
                    break
                else:
                    pass

    def load_weights(self, weights):
        parameters = dict(self.named_parameters())
        self.llm.load_weights(self.backbone_weights_stream(parameters, weights))


EntryClass = NemotronVoiceChatForCausalLM

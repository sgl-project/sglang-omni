# SPDX-License-Identifier: Apache-2.0
"""Native LLaDA-Live: audio prefill followed by the BailingMoeV3 Clover engine."""

import os

import torch

from sglang_omni.models.llada3_live.sglang_ext.layers.llada_live_audio import (
    LLaDA3LiveAudioEncoder,
    LLaDA3LiveMultiModalProjector,
)
from sglang.srt.managers.mm_utils import embed_mm_inputs
from sglang.srt.managers.schedule_batch import MultimodalProcessorOutput
from sglang.srt.models.bailing_moe_v3 import BailingMoeV3ForCausalLM


class LLaDA3LiveForConditionalGeneration(BailingMoeV3ForCausalLM):
    def __init__(self, *, config, quant_config=None, prefix=""):
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        self.short_graphs = None
        self.short_warm = set()
        self.short_prefill = os.getenv("LLADA_LIVE_SHORT_PREFILL", "0") == "1"
        self.audio_encoder = LLaDA3LiveAudioEncoder(config.audio_config)
        self.multi_modal_projector = LLaDA3LiveMultiModalProjector(config)

    def pad_input_ids(self, input_ids, mm_inputs):
        padded = MultimodalProcessorOutput.build_padded_input_ids(
            input_ids, mm_inputs.mm_items
        )
        if padded is None:
            raise ValueError(
                "LLaDA-Live requires validated audio offsets from its processor"
            )
        return padded

    def get_audio_feature(self, items):
        parameter = next(self.audio_encoder.parameters())
        features = []
        # Each audio is independent, including short final windows. Do not join
        # waveforms or let attention span two audio occurrences.
        for item in items:
            mel = item.feature.to(device=parameter.device, dtype=parameter.dtype)
            length = int(item.feature_length)
            mask = torch.arange(mel.shape[-1], device=mel.device)[None, :] < length
            encoded = self.audio_encoder(mel, mask)
            features.append(self.multi_modal_projector(encoded))
        return torch.cat(features, dim=0)

    def forward(
        self,
        input_ids,
        positions,
        forward_batch,
        inputs_embeds=None,
        pp_proxy_tensors=None,
    ):
        if (
            inputs_embeds is None
            and forward_batch.contains_mm_inputs()
            and not forward_batch.forward_mode.is_decode()
            and not forward_batch.forward_mode.is_target_verify()
        ):
            mm_indices = [
                i for i, mm in enumerate(forward_batch.mm_inputs) if mm is not None
            ]
            inputs_embeds, _ = embed_mm_inputs(
                mm_inputs_list=[forward_batch.mm_inputs[i] for i in mm_indices],
                extend_prefix_lens=[
                    forward_batch.extend_prefix_lens_cpu[i] for i in mm_indices
                ],
                extend_seq_lens=[
                    forward_batch.extend_seq_lens_cpu[i] for i in mm_indices
                ],
                input_ids=input_ids,
                input_embedding=self.get_input_embeddings(),
                multimodal_model=self,
            )
        if (
            self.short_prefill
            and inputs_embeds is not None
            and forward_batch.forward_mode.is_extend()
            and not forward_batch.forward_mode.is_target_verify()
            and not forward_batch.return_logprob
            and pp_proxy_tensors is None
        ):
            lengths = tuple(forward_batch.extend_seq_lens_cpu)
            if (
                len(lengths) == forward_batch.batch_size <= 4
                and len(set(lengths)) == 1
                and lengths[0] in (16, 17, 18)
                and sum(lengths) == input_ids.numel()
                and min(forward_batch.extend_prefix_lens_cpu) > 0
            ):
                if lengths in self.short_warm:
                    return self._replay_short(forward_batch, inputs_embeds)
                self.short_warm.add(lengths)
        return super().forward(
            input_ids, positions, forward_batch, inputs_embeds, pp_proxy_tensors
        )

    def _replay_short(self, batch, embeds):
        from copy import copy
        from sglang.srt.model_executor.forward_context import get_attn_backend
        from sglang.srt.speculative.clover_graph import BlockSpecCudaGraphs

        backend = get_attn_backend()
        if self.short_graphs is None:
            self.short_graphs = BlockSpecCudaGraphs(backend)
        # Audio insertion is eager. Retain only tensors used by the language model.
        fb = copy(batch)
        fb.mm_inputs = None
        fb.input_embeds = embeds
        fb.llada_live_short = True
        forward = super().forward
        output = self.short_graphs.run(
            "prefill",
            fb,
            backend,
            lambda static: forward(
                static.input_ids, static.positions, static, static.input_embeds
            ),
        )
        result = copy(output)
        result.next_token_logits = output.next_token_logits.clone()
        return result

    def load_weights(self, weights, is_nextn=False):
        if is_nextn:
            raise ValueError("LLaDA-Live uses shared-model Clover, not an MTP draft")
        audio_parameters = {
            name: p
            for name, p in self.named_parameters()
            if name.startswith(("audio_encoder.", "multi_modal_projector."))
        }
        loaded_audio = set()
        expected_language = self._expected_language_weights()
        loaded_language = set()
        loaded_tied_head = False

        def backbone_weights():
            nonlocal loaded_tied_head
            for name, value in weights:
                if not name.startswith("thinker."):
                    raise ValueError(f"Unexpected Thinker weight: {name}")
                name = name.removeprefix("thinker.")
                if name.startswith("language_model."):
                    name = name.removeprefix("language_model.")
                    # The shared head is optional in a tied checkpoint and is
                    # intentionally skipped by the Bailing loader.
                    if self.config.tie_word_embeddings and name == "lm_head.weight":
                        if loaded_tied_head:
                            raise ValueError(
                                f"Duplicate LLaDA-Live language weight: {name}"
                            )
                        loaded_tied_head = True
                        continue
                    alias = name.replace(".dense.", ".o_proj.")
                    if name not in expected_language and alias in expected_language:
                        name = alias
                    if name not in expected_language:
                        raise ValueError(f"Unexpected LLaDA-Live language weight: {name}")
                    if name in loaded_language:
                        raise ValueError(f"Duplicate LLaDA-Live language weight: {name}")
                    loaded_language.add(name)
                    yield name, value
                elif name in audio_parameters:
                    parameter = audio_parameters[name]
                    if parameter.shape != value.shape or name in loaded_audio:
                        raise ValueError(
                            f"Invalid or duplicate LLaDA-Live audio weight: {name}"
                        )
                    with torch.no_grad():
                        parameter.copy_(value)
                    loaded_audio.add(name)
                else:
                    raise ValueError(f"Unexpected LLaDA-Live weight: {name}")
            # Exhaustion happens before the parent post-processes MLA weights.
            # Validate the checkpoint keys before the parent fuses parameters.
            missing = expected_language - loaded_language
            if missing:
                raise ValueError(
                    f"Missing LLaDA-Live language weights: {sorted(missing)}"
                )

        loaded = super().load_weights(backbone_weights())
        missing = audio_parameters.keys() - loaded_audio
        if missing:
            raise ValueError(f"Missing LLaDA-Live audio weights: {sorted(missing)}")
        return loaded | loaded_audio

    def _expected_language_weights(self):
        """Expand native fused parameters into the full LLaDA-Live export schema.

        Keep these inverse mappings aligned with BailingMoeV3.load_weights.
        Checking only native parameter names misses partial QKV/MLA projections
        and missing individual experts inside a fused MoE parameter.
        """
        packed = {
            "gate_up_proj": ("gate_proj", "up_proj"),
            "fused_qkvbfg_a_proj": (
                "q_proj",
                "k_proj",
                "v_proj",
                "b_proj",
                "f_a_proj",
                "g_a_proj",
            ),
            "fused_fg_b_proj": ("f_b_proj", "g_b_proj"),
            "qkv_proj": ("q_proj", "k_proj", "v_proj"),
            "qkv_conv1d": ("q_conv1d", "k_conv1d", "v_conv1d"),
            "qkv_conv1d_right": ("q_conv1d_right", "k_conv1d_right", "v_conv1d_right"),
            "fused_qkv_a_proj_with_mqa": ("q_a_proj", "kv_a_proj_with_mqa"),
        }
        expected = set()
        for name, _ in self.named_parameters():
            if name.startswith(("audio_encoder.", "multi_modal_projector.")):
                continue
            if self.config.tie_word_embeddings and name == "lm_head.weight":
                continue
            owner, leaf = name.rsplit(".", 1)
            prefix, module = owner.rsplit(".", 1) if "." in owner else ("", owner)
            if module == "experts" and leaf.startswith(("w13_", "w2_")):
                projections = (
                    ("gate_proj", "up_proj")
                    if leaf.startswith("w13_")
                    else ("down_proj",)
                )
                suffix = leaf.split("_", 1)[1]
                for expert in range(
                    self.config.num_experts + self.num_fused_shared_experts
                ):
                    expert_prefix = (
                        f"{owner}.{expert}"
                        if expert < self.config.num_experts
                        else f"{prefix}.shared_experts"
                    )
                    expected.update(
                        f"{expert_prefix}.{proj}.{suffix}" for proj in projections
                    )
            elif module == "fused_qkvbfg_proj":
                attention = self.model.layers[int(name.split(".")[2])].attention
                projections = ["q_proj", "k_proj", "v_proj", "f_proj", "g_proj"]
                if attention.fuse_no_lora_beta:
                    projections.append("b_proj")
                expected.update(f"{prefix}.{proj}.{leaf}" for proj in projections)
            elif module in packed:
                expected.update(f"{prefix}.{proj}.{leaf}" for proj in packed[module])
            else:
                expected.add(name)
        return expected


EntryClass = LLaDA3LiveForConditionalGeneration

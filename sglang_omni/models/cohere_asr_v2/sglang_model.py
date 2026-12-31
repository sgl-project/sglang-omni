# SPDX-License-Identifier: Apache-2.0
"""SGLang model for Cohere ASR v2: audio encoder plus a decoder with cached cross-attention."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.utils import async_h2d
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from sglang_omni.model_runner.decode_attention_metadata import DecodeAttentionMetadata
from sglang_omni.models.cohere_asr_v2.alignment import CohereAsrV2AlignmentHead
from sglang_omni.models.cohere_asr_v2.configuration_cohere_asr_v2 import (
    CohereAsrV2Config,
    CohereAsrV2DecoderConfig,
)
from sglang_omni.models.cohere_asr_v2.encoder import (
    CohereAsrV2Encoder,
    CohereAsrV2FeedForward,
    encoder_output_lengths,
)
from sglang_omni.models.cohere_asr_v2.encoder_cuda_graph import (
    CohereAsrV2EncoderCudaGraphRunner,
)
from sglang_omni.models.cohere_asr_v2.mel_features import (
    CohereAsrV2MelFrontend,
    mel_frame_count,
)
from sglang_omni.models.cohere_asr_v2.resample import CohereAsrV2Resampler

# Checkpoint key prefixes mapped onto this module tree, first match wins.
CHECKPOINT_PREFIX_RENAMES = (
    ("transf_decoder._decoder.embedding.token_embedding.", "decoder.embed_tokens."),
    ("transf_decoder._decoder.encoder_bridge.", "encoder_bridge."),
    ("transf_decoder._decoder.", "decoder."),
)
# The preprocessor is constructed by the runtime rather than loaded from the checkpoint.
CHECKPOINT_SKIPPED_PREFIXES = ("preprocessor.",)


def expand_key_value_heads(
    weight: torch.Tensor, num_key_value_heads: int, num_heads: int
) -> torch.Tensor:
    """Repeat each key/value head's projection rows for the query heads that share it."""
    head_rows = weight.view(num_key_value_heads, -1, weight.shape[-1])
    return head_rows.repeat_interleave(num_heads // num_key_value_heads, dim=0).reshape(
        -1, weight.shape[-1]
    )


class CohereAsrV2SelfAttention(nn.Module):
    """Causal self-attention; key/value heads are expanded to one per query head at load."""

    def __init__(self, config: CohereAsrV2DecoderConfig, layer_id: int) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        width = config.num_attention_heads * config.head_dim
        self.q_proj = nn.Linear(config.hidden_size, width, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, width, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, width, bias=config.attention_bias)
        self.o_proj = nn.Linear(width, config.hidden_size, bias=config.attention_bias)
        self.q_norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.rotary_emb = get_rope(
            config.head_dim,
            rotary_dim=config.head_dim,
            max_position=config.max_position_embeddings,
            base=config.rope_parameters["rope_theta"],
            is_neox_style=True,
        )
        self.attn = RadixAttention(
            config.num_attention_heads,
            config.head_dim,
            scaling=config.head_dim**-0.5,
            num_kv_heads=config.num_attention_heads,
            layer_id=layer_id,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        query = self.q_norm(self.q_proj(hidden_states).view(-1, self.head_dim))
        key = self.k_norm(self.k_proj(hidden_states).view(-1, self.head_dim))
        query, key = self.rotary_emb(
            positions, query.view(num_tokens, -1), key.view(num_tokens, -1)
        )
        value = self.v_proj(hidden_states)
        return self.o_proj(self.attn(query, key, value, forward_batch))


class CohereAsrV2CrossAttention(nn.Module):
    """Attention over the request's encoder states, whose keys and values sit in the KV pool."""

    def __init__(self, config: CohereAsrV2DecoderConfig, layer_id: int) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        width = config.num_attention_heads * config.head_dim
        self.q_proj = nn.Linear(config.hidden_size, width, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, width, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, width, bias=config.attention_bias)
        self.o_proj = nn.Linear(width, config.hidden_size, bias=config.attention_bias)
        self.q_norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.attn = RadixAttention(
            config.num_attention_heads,
            config.head_dim,
            scaling=config.head_dim**-0.5,
            num_kv_heads=config.num_attention_heads,
            layer_id=layer_id,
            is_cross_attention=True,
        )

    def cache_encoder_states(
        self, encoder_states: torch.Tensor, cache_locations: torch.Tensor
    ) -> None:
        key = self.k_norm(self.k_proj(encoder_states).view(-1, self.head_dim))
        value = self.v_proj(encoder_states)
        get_attn_backend().token_to_kv_pool.set_kv_buffer(
            self.attn,
            KVWriteLoc(cache_locations),
            key.view(-1, self.num_heads, self.head_dim),
            value.view(-1, self.num_heads, self.head_dim),
        )

    def forward(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        query = self.q_norm(self.q_proj(hidden_states).view(-1, self.head_dim))
        attention_output = self.attn(
            query.view(hidden_states.shape[0], -1), None, None, forward_batch
        )
        return self.o_proj(attention_output)


class CohereAsrV2DecoderLayer(nn.Module):
    def __init__(self, config: CohereAsrV2DecoderConfig, layer_index: int) -> None:
        super().__init__()
        self.self_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attention = CohereAsrV2SelfAttention(config, layer_id=layer_index)
        self.cross_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # note (0xjeffro): cross-attention layer ids follow every self-attention
        # layer, which is how the KV pool is sized for encoder-decoder models.
        self.cross_attention = CohereAsrV2CrossAttention(
            config, layer_id=config.num_hidden_layers + layer_index
        )
        self.ffn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn = CohereAsrV2FeedForward(
            config.hidden_size, config.intermediate_size, config.mlp_bias
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attention(
            self.self_norm(hidden_states), positions, forward_batch
        )
        hidden_states = hidden_states + self.cross_attention(
            self.cross_norm(hidden_states), forward_batch
        )
        return hidden_states + self.ffn(self.ffn_norm(hidden_states))


class CohereAsrV2Decoder(nn.Module):
    def __init__(self, config: CohereAsrV2DecoderConfig) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [
                CohereAsrV2DecoderLayer(config, layer_index)
                for layer_index in range(config.num_hidden_layers)
            ]
        )
        self.final_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def cache_encoder_states(
        self, encoder_states: torch.Tensor, cache_locations: torch.Tensor
    ) -> None:
        for layer in self.layers:
            layer.cross_attention.cache_encoder_states(encoder_states, cache_locations)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # A prefill graph replays this body from the embeddings the outer forward
        # computed, so it takes them as an input.
        hidden_states = (
            self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        )
        for layer in self.layers:
            hidden_states = layer(hidden_states, positions, forward_batch)
        return self.final_norm(hidden_states)


class CohereAsrV2ForConditionalGeneration(nn.Module):
    # note (0xjeffro): the checkpoint also ships FP8 encoder scales for another
    # runtime in a second safetensors file that this model does not read.
    allow_patterns_overrides = ["model.safetensors"]

    def __init__(
        self,
        config: CohereAsrV2Config,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        # note (0xjeffro): the SGLang model loader always passes quant_config;
        # no layer here is quantized.
        super().__init__()
        self.config = config
        self.encoder = CohereAsrV2Encoder(config.encoder_config)
        self.encoder_bridge = nn.Linear(
            config.encoder_config.hidden_size,
            config.decoder_config.hidden_size,
            bias=False,
        )
        self.decoder = CohereAsrV2Decoder(config.decoder_config)
        self.alignment_head = (
            CohereAsrV2AlignmentHead(config) if config.alignment_head_config else None
        )
        self.lm_head = self.decoder.embed_tokens
        self.logits_processor = LogitsProcessor(config)
        self.start_layer = 0
        self.end_layer = 2 * config.decoder_config.num_hidden_layers
        # Set by the engine builder once SGLang's own graphs are captured.
        self.encoder_graph_runner: CohereAsrV2EncoderCudaGraphRunner | None = None
        self.decode_attention_metadata: DecodeAttentionMetadata | None = None
        # Set by the engine builder when audio items carry waveforms, not mel features.
        self.mel_frontend: CohereAsrV2MelFrontend | None = None
        self.resampler: CohereAsrV2Resampler | None = None

    def device_waveforms(
        self,
        audio_features: list[torch.Tensor],
        sample_rates: list[int | None],
        dither_noises: list[torch.Tensor | None],
    ) -> list[torch.Tensor]:
        """Each 1-D waveform on the encoder's device at the extractor's rate, with its dither added.

        A waveform whose sample rate is given is first resampled to the extractor's rate; its dither noise, when it has one, is added after that.
        """
        assert self.mel_frontend is not None, "waveform audio needs the mel frontend"
        assert self.resampler is not None, "waveform audio needs the resampler"
        noise_indices = [
            index for index, noise in enumerate(dither_noises) if noise is not None
        ]
        # One copy carries every waveform and every noise to the device.
        staged = self.mel_frontend.to_device(
            audio_features + [dither_noises[index] for index in noise_indices]
        )
        waveforms = self.resampler(staged[: len(audio_features)], sample_rates)
        for index, noise in zip(noise_indices, staged[len(audio_features) :]):
            waveforms[index] = waveforms[index].to(noise.device) + noise
        return waveforms

    def mel_features(
        self,
        audio_features: list[torch.Tensor],
        sample_rates: list[int | None],
        dither_noises: list[torch.Tensor | None] | None = None,
    ) -> list[torch.Tensor]:
        """Turn the 1-D waveforms among audio_features into [mel_frames, mel_bins] features.

        The waveforms go through device_waveforms first.
        """
        waveform_rows = [
            row for row, features in enumerate(audio_features) if features.dim() == 1
        ]
        if not waveform_rows:
            return audio_features
        else:
            pass
        waveforms = self.device_waveforms(
            [audio_features[row] for row in waveform_rows],
            [sample_rates[row] for row in waveform_rows],
            [
                None if dither_noises is None else dither_noises[row]
                for row in waveform_rows
            ],
        )
        mel_features = list(audio_features)
        computed = self.mel_frontend(waveforms)
        for row, features in zip(waveform_rows, computed):
            mel_features[row] = features
        return mel_features

    def encode_waveforms(
        self,
        audio_features: list[torch.Tensor],
        sample_rates: list[int | None],
        dither_noises: list[torch.Tensor | None],
    ) -> list[torch.Tensor]:
        """encode_audio of the clips' mel_features, from encoder graphs that also run the log-mel frontend.

        Every clip is a 1-D waveform. A batch those graphs do not serve gets its features from the eager frontend, padded to its bucket's width when it has one.
        """
        waveforms = self.device_waveforms(audio_features, sample_rates, dither_noises)
        frame_counts = [
            mel_frame_count(self.mel_frontend.feature_extractor, waveform.numel())
            for waveform in waveforms
        ]
        encoder_states = self.encoder_graph_runner.encode_waveforms(
            waveforms, frame_counts
        )
        if encoder_states is None:
            key = self.encoder_graph_runner.bucket(len(waveforms), max(frame_counts))
            return self.encode_audio(
                self.mel_frontend(
                    waveforms,
                    pad_to_samples=(
                        None
                        if key is None
                        else self.mel_frontend.waveform_samples(key[1])
                    ),
                )
            )
        else:
            encoder_frame_counts = encoder_output_lengths(
                self.config.encoder_config, torch.tensor(frame_counts)
            )
            return [
                encoder_states[row, :frame_count]
                for row, frame_count in enumerate(encoder_frame_counts.tolist())
            ]

    @property
    def language_model(self) -> CohereAsrV2Decoder:
        """The decoder body, under the name SGLang's prefill graphs look it up by.

        A property rather than a second child module keeps the decoder's
        parameters under one name.
        """
        return self.decoder

    def prepare_audio_batch(
        self, mel_features: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        reference = self.encoder_bridge.weight
        lengths = [features.shape[0] for features in mel_features]
        host_mel_lengths = torch.tensor(lengths)
        if self.mel_frontend is not None:
            # note (0xjeffro): the mel frontend's kernels are already queued on this
            # stream; a pageable copy would wait for them before the encoder launches.
            mel_lengths = async_h2d(
                lengths, dtype=host_mel_lengths.dtype, device=reference.device
            )
        else:
            mel_lengths = host_mel_lengths.to(reference.device)
        padded = pad_sequence(
            [
                features.to(reference.device, reference.dtype)
                for features in mel_features
            ],
            batch_first=True,
        )
        return padded, mel_lengths

    def encode_audio(self, mel_features: list[torch.Tensor]) -> list[torch.Tensor]:
        """Encode [mel_frames, mel_bins] clips into one [frames, decoder_hidden] tensor each."""
        padded, mel_lengths = self.prepare_audio_batch(mel_features)
        encoder_states = (
            None
            if self.encoder_graph_runner is None
            else self.encoder_graph_runner.encode(padded, mel_lengths)
        )
        if encoder_states is None:
            encoder_states = self.encoder_bridge(self.encoder(padded, mel_lengths))
        else:
            pass
        host_mel_lengths = torch.tensor(
            [features.shape[0] for features in mel_features]
        )
        frame_counts = encoder_output_lengths(
            self.config.encoder_config, host_mel_lengths
        )
        return [
            encoder_states[row, :frame_count]
            for row, frame_count in enumerate(frame_counts.tolist())
        ]

    def encode_alignment(
        self, mel_features: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute word timestamp and boundary logits from the same encoder pass."""
        if self.alignment_head is None:
            raise ValueError("This checkpoint has no alignment head")
        else:
            pass
        padded, mel_lengths = self.prepare_audio_batch(mel_features)
        _, hidden_states = self.encoder(padded, mel_lengths, return_hidden_states=True)
        attention_mask = (
            torch.arange(padded.shape[1], device=padded.device) < mel_lengths[:, None]
        )
        return self.alignment_head(hidden_states, padded, attention_mask)

    def pending_encoder_states(
        self, forward_batch: ForwardBatch
    ) -> torch.Tensor | None:
        """Encoder states of the requests whose cross-attention keys are not cached yet."""
        if (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
            or all(forward_batch.encoder_cached)
        ):
            return None
        else:
            pass
        # Clips the encoder service already encoded keep their slot; the rest are
        # encoded here in one batch and fill the remaining slots in order.
        clip_states: list[torch.Tensor | None] = []
        mel_features: list[torch.Tensor] = []
        sample_rates: list[int | None] = []
        dither_noises: list[torch.Tensor | None] = []
        expected_frames = 0
        for index, multimodal_inputs in enumerate(forward_batch.mm_inputs):
            if forward_batch.encoder_cached[index] or multimodal_inputs is None:
                continue
            else:
                pass
            for item in multimodal_inputs.mm_items:
                if item.precomputed_embeddings is not None:
                    clip_states.append(torch.as_tensor(item.precomputed_embeddings))
                else:
                    clip_states.append(None)
                    mel_features.append(torch.as_tensor(item.feature).squeeze(0))
                    sample_rates.append(
                        item.model_specific_data.get("audio_sample_rate")
                    )
                    dither_noises.append(item.model_specific_data.get("audio_dither"))
            expected_frames += int(forward_batch.encoder_lens_cpu[index])
        if not clip_states:
            return None
        else:
            pass
        encoded = iter(
            self.encode_audio(
                self.mel_features(mel_features, sample_rates, dither_noises)
            )
            if mel_features
            else []
        )
        encoder_states = torch.cat(
            [next(encoded) if states is None else states for states in clip_states]
        )
        assert encoder_states.shape[0] == expected_frames, (
            encoder_states.shape,
            expected_frames,
        )
        return encoder_states

    def prepare_for_forward(self, forward_batch: ForwardBatch) -> None:
        """SGLang calls this before every forward; decode replays plan from the host lengths it records."""
        if self.decode_attention_metadata is not None:
            self.decode_attention_metadata.observe_forward(forward_batch)
        else:
            pass

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> LogitsProcessorOutput:
        encoder_states = self.pending_encoder_states(forward_batch)
        if encoder_states is not None:
            self.decoder.cache_encoder_states(
                encoder_states, forward_batch.encoder_out_cache_loc
            )
        else:
            pass
        hidden_states = self.decoder(
            input_ids,
            positions,
            forward_batch,
            input_embeds=self.decoder.embed_tokens(input_ids),
        )
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        targets = {**dict(self.named_parameters()), **dict(self.named_buffers())}
        decoder_config = self.config.decoder_config
        # Checkpoint tensors carry the unfolded macaron scale; it is folded again below.
        self.encoder.fold_feed_forward_residual_scales(False)
        loaded: set[str] = set()
        for checkpoint_name, weight in weights:
            if checkpoint_name.startswith(CHECKPOINT_SKIPPED_PREFIXES) or (
                checkpoint_name.startswith("aux_ctc.") and self.alignment_head is None
            ):
                continue
            else:
                pass
            name = checkpoint_name
            if name.startswith("aux_ctc.heads."):
                name = "alignment_head.word_timestamp_head." + name.removeprefix(
                    "aux_ctc.heads."
                ).replace(".net.1.", ".")
            elif name.startswith("aux_ctc.boundary_head.enc_proj."):
                name = (
                    "alignment_head.projector.encoder_projection."
                    + name.removeprefix("aux_ctc.boundary_head.enc_proj.")
                )
            elif name.startswith("aux_ctc.boundary_head.mel_proj."):
                name = "alignment_head.projector.mel_projection." + name.removeprefix(
                    "aux_ctc.boundary_head.mel_proj."
                )
            elif name == "aux_ctc.boundary_head.sub":
                name = "alignment_head.projector.subframe_embeddings"
            elif name.startswith("aux_ctc.boundary_head."):
                boundary_name = name.removeprefix("aux_ctc.boundary_head.")
                if boundary_name.startswith("out."):
                    boundary_name = "classifier." + boundary_name.removeprefix("out.")
                else:
                    pass
                boundary_name = boundary_name.replace("pw.", "pointwise_conv.")
                name = "alignment_head.word_boundary_head." + boundary_name
            elif name.startswith("aux_ctc.enc_proj."):
                name = (
                    "alignment_head.projector.encoder_projection."
                    + name.removeprefix("aux_ctc.enc_proj.")
                )
            elif name.startswith("aux_ctc.mel_proj."):
                name = "alignment_head.projector.mel_projection." + name.removeprefix(
                    "aux_ctc.mel_proj."
                )
            elif name == "aux_ctc.sub":
                name = "alignment_head.projector.subframe_embeddings"
            else:
                pass
            for checkpoint_prefix, module_prefix in CHECKPOINT_PREFIX_RENAMES:
                if name.startswith(checkpoint_prefix):
                    name = module_prefix + name.removeprefix(checkpoint_prefix)
                    break
                else:
                    pass
            if ".self_attention.k_proj." in name or ".self_attention.v_proj." in name:
                weight = expand_key_value_heads(
                    weight,
                    decoder_config.num_key_value_heads,
                    decoder_config.num_attention_heads,
                )
            else:
                pass
            default_weight_loader(targets[name], weight)
            loaded.add(name)
        self.encoder.fold_feed_forward_residual_scales(self.encoder.exact_fusions)
        missing = set(dict(self.named_parameters())) - loaded
        if missing:
            raise RuntimeError(f"Cohere ASR v2 checkpoint is missing {sorted(missing)}")
        else:
            pass


EntryClass = CohereAsrV2ForConditionalGeneration

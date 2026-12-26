# SPDX-License-Identifier: Apache-2.0
"""SoVITS inference: HuBERT features to semantic ids, and semantic ids plus phones to 32 kHz audio."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from sglang_omni.models.gpt_sovits.cutedsl.runtime import (
    HAS_CUTE_DSL,
    supports_cute_dsl,
)
from sglang_omni.models.gpt_sovits.frontend.symbols import SYMBOLS
from sglang_omni.models.gpt_sovits.sovits.config import (
    SEMANTIC_FRAME_STRIDE,
    SoVITSConfig,
)
from sglang_omni.models.gpt_sovits.sovits.decoder import (
    Generator,
    ResidualCouplingBlock,
    frame_mask,
    padded_lengths,
)
from sglang_omni.models.gpt_sovits.sovits.style_encoder import MelStyleEncoder
from sglang_omni.models.gpt_sovits.sovits.text_encoder import (
    HUBERT_CHANNELS,
    MULTI_REFERENCE_TIMBRE_HIDDEN_CHANNELS,
    ContentBatch,
    TextEncoder,
    speed_adjusted_lengths,
)
from sglang_omni.scheduling.stage_cache import StageOutputCache
from sglang_omni.utils.channels_last_conv import is_channels_last_conv_device

if HAS_CUTE_DSL:
    from sglang_omni.models.gpt_sovits.cutedsl.prior import PriorChain, PriorChainGraph
else:
    pass

CODEBOOK_SIZE = 1024
SPEAKER_EMBEDDING_CHANNELS = 20480
# note (XXXXRT666): the style encoder sees only the first 704 of 1025 bins (below 11 kHz at 32 kHz)
STYLE_FREQUENCY_BINS = 704
# note (XXXXRT666): a v2ProPlus voice stores about 28 KiB of projected conditioning.
TIMBRE_CACHE_BYTES = 1024 * 1024
# note (XXXXRT666): Finer buckets avoid running the 640x upsampler over long padded tails.
WAVEFORM_FRAME_CAPACITIES = (128, 192, 256, 320, 384, 448, 544)
PRIOR_FRAME_CAPACITIES = (192, 320, 448, 544)
PRIOR_ROW_CAPACITIES = (1, 4, 8, 16)


@dataclass(kw_only=True)
class VoiceReference:
    """One request's reference, shared by its sentences as they move between batches."""

    spectrogram: torch.Tensor
    key: str | None
    speaker_embedding: torch.Tensor | None = None
    prompt_semantic_ids: torch.Tensor | None = None
    prompt_phone_ids: torch.Tensor | None = None
    mel: torch.Tensor | None = None


def shared_voice(references: list[VoiceReference]) -> bool:
    first = references[0]
    return all(
        ref is first or (first.key is not None and ref.key == first.key)
        for ref in references
    )


def batch_content(
    semantic_ids: list[torch.Tensor], phone_ids: list[torch.Tensor]
) -> ContentBatch:
    assert len(semantic_ids) == len(phone_ids) > 0
    if len(semantic_ids) == 1:
        codes = semantic_ids[0].unsqueeze(0)
        phones = phone_ids[0].unsqueeze(0)
    else:
        codes = pad_sequence(semantic_ids, batch_first=True)
        phones = pad_sequence(phone_ids, batch_first=True)
    return ContentBatch(
        semantic_ids=codes.unsqueeze(0),
        phone_ids=phones,
        content_lengths=[row.numel() * SEMANTIC_FRAME_STRIDE for row in semantic_ids],
        phone_lengths=[row.numel() for row in phone_ids],
    )


def sample_noise(
    channels: int,
    frame_lengths: list[int],
    generators: list[torch.Generator | None],
    device: torch.device,
) -> torch.Tensor:
    """Draw only real frames so each sentence consumes the same random numbers as a standalone decode."""
    rows = [
        torch.randn(
            channels, frames, generator=generator, device=device, dtype=torch.float32
        )
        for frames, generator in zip(frame_lengths, generators, strict=True)
    ]
    if len(rows) == 1:
        return rows[0].unsqueeze(0)
    else:
        max_frames = max(frame_lengths)
        return torch.stack(
            [F.pad(row, (0, max_frames - row.shape[-1])) for row in rows]
        )


class SemanticQuantizer(nn.Module):
    """One-codebook vector quantizer between projected HuBERT features and semantic ids."""

    def __init__(self) -> None:
        super().__init__()
        codebook = nn.Module()
        codebook.register_buffer("embed", torch.zeros(CODEBOOK_SIZE, HUBERT_CHANNELS))
        # note (XXXXRT666): nested containers reproduce the checkpoint key vq.layers.0._codebook.embed
        self.vq = nn.ModuleDict(
            {"layers": nn.ModuleList([nn.ModuleDict({"_codebook": codebook})])}
        )

    @property
    def codebook(self) -> torch.Tensor:
        """Codewords [codebook size, 768]."""
        return self.vq["layers"][0]["_codebook"].embed

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        """Projected features [batch, 768, frames] to ids [batch, 1, frames] of the nearest codeword."""
        batch, channels, frames = features.shape
        vectors = features.transpose(1, 2).reshape(-1, channels)
        return torch.cdist(vectors, self.codebook).argmin(dim=-1).view(batch, 1, frames)

    def decode(self, semantic_ids: torch.Tensor) -> torch.Tensor:
        """Ids [1, batch, frames] to codewords [batch, 768, frames]."""
        return F.embedding(semantic_ids[0], self.codebook).transpose(1, 2)


class SemanticCodec(nn.Module):
    """HuBERT features to semantic ids and semantic ids back to codewords, the layers every SoVITS version shares; attribute names follow the checkpoint keys."""

    def __init__(self) -> None:
        super().__init__()
        self.ssl_proj = nn.Conv1d(
            HUBERT_CHANNELS,
            HUBERT_CHANNELS,
            SEMANTIC_FRAME_STRIDE,
            stride=SEMANTIC_FRAME_STRIDE,
        )
        self.quantizer = SemanticQuantizer()

    @torch.no_grad()
    def extract_latent(self, hubert_features: torch.Tensor) -> torch.Tensor:
        """HuBERT features [batch, 768, frames] to semantic ids [batch, 1, frames // 2]."""
        return self.quantizer.encode(self.ssl_proj(hubert_features.float()))

    def semantic_content(self, semantic_ids: torch.Tensor) -> torch.Tensor:
        """Semantic ids [1, batch, frames] to codewords [batch, 768, 2 * frames] at the HuBERT frame rate."""
        return torch.repeat_interleave(
            self.quantizer.decode(semantic_ids), SEMANTIC_FRAME_STRIDE, dim=-1
        )


class SoVITSSynthesizer(SemanticCodec):
    """SoVITS v2, v2Pro and v2ProPlus at inference; attribute names follow the checkpoint keys."""

    def __init__(self, config: SoVITSConfig) -> None:
        super().__init__()
        self.config = config
        self.prior_graphs: list[PriorGraph | PriorChainGraph] = []
        self.version = config.version
        self.sample_rate = config.sampling_rate
        self.reference_cache = StageOutputCache[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ](max_bytes=TIMBRE_CACHE_BYTES)
        self.enc_p = TextEncoder(
            out_channels=config.inter_channels,
            hidden_channels=config.hidden_channels,
            filter_channels=config.filter_channels,
            head_count=config.n_heads,
            layer_count=config.n_layers,
            kernel_size=config.kernel_size,
            vocabulary_size=len(SYMBOLS),
        )
        self.dec = Generator(
            initial_channels=config.inter_channels,
            resblock_kernel_sizes=config.resblock_kernel_sizes,
            resblock_dilation_sizes=config.resblock_dilation_sizes,
            upsample_rates=config.upsample_rates,
            upsample_initial_channel=config.upsample_initial_channel,
            upsample_kernel_sizes=config.upsample_kernel_sizes,
            timbre_channels=config.gin_channels,
            has_output_bias=False,
        )
        self.flow = ResidualCouplingBlock(
            channels=config.inter_channels,
            hidden_channels=config.hidden_channels,
            timbre_channels=config.gin_channels,
        )
        self.ref_enc = MelStyleEncoder(
            in_channels=STYLE_FREQUENCY_BINS, style_vector_channels=config.gin_channels
        )
        if config.uses_speaker_embedding:
            self.sv_emb = nn.Linear(SPEAKER_EMBEDDING_CHANNELS, config.gin_channels)
            self.ge_to512 = nn.Linear(
                config.gin_channels, MULTI_REFERENCE_TIMBRE_HIDDEN_CHANNELS
            )
            self.prelu = nn.PReLU(num_parameters=config.gin_channels)
        else:
            pass

    @classmethod
    def from_directory(
        cls,
        directory: Path,
        config: SoVITSConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
        max_batch_size: int,
    ) -> SoVITSSynthesizer:
        """Load the sovits/ weights export_sovits_checkpoint wrote into a checkpoint directory; dtype is the waveform generator's."""
        with torch.device("meta"):
            model = cls(config)
        model.load_state_dict(
            load_file(directory / "sovits" / "model.safetensors", device=str(device)),
            assign=True,
        )
        # note (XXXXRT666): only the generator leaves float32; fp16 in the cheap 50 Hz prior encoder alone cuts waveform SNR from about 50 dB to 34 dB (H200)
        model.dec.to(dtype=dtype)
        if is_channels_last_conv_device(device):
            model.dec.use_channels_last()
            if (
                dtype == torch.float16
                and torch.cuda.get_device_capability(device)[0] >= 8
            ):
                model.dec.capture_waveforms(
                    WAVEFORM_FRAME_CAPACITIES,
                    max_batch_size=(
                        max_batch_size if config.uses_speaker_embedding else 1
                    ),
                )
                if config.uses_speaker_embedding:
                    model.capture_priors(device)
                else:
                    pass
            else:
                pass
        else:
            pass
        return model.eval().requires_grad_(False)

    def capture_priors(self, device: torch.device) -> None:
        """Graphs of the V2 Pro prior and inverse flow in ascending capacity."""
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        pool = torch.cuda.graph_pool_handle()
        # note (XXXXRT666): the largest graph comes first so that the others reuse its blocks in the shared pool.
        capacities = [
            (rows, frames)
            for rows in reversed(PRIOR_ROW_CAPACITIES)
            for frames in reversed(PRIOR_FRAME_CAPACITIES)
        ]
        if supports_cute_dsl(device):
            chain = PriorChain(
                self.enc_p,
                self.flow,
                self.quantizer.codebook,
                frames=PRIOR_FRAME_CAPACITIES[-1],
                phones=prior_phone_capacity(PRIOR_FRAME_CAPACITIES[-1]),
            )
            voice = self.enc_p.ssl_proj.weight.new_zeros(1, self.config.gin_channels, 1)
            conditioning_shape = self.flow.condition(voice).shape[1:3]
            self.prior_graphs = [
                PriorChainGraph(
                    chain,
                    rows,
                    frames,
                    prior_phone_capacity(frames),
                    conditioning_shape,
                    stream,
                    pool,
                )
                for rows, frames in capacities
            ]
        else:
            self.prior_graphs = [
                PriorGraph(self, rows, frames, stream, pool)
                for rows, frames in capacities
            ]
        self.prior_graphs.reverse()

    def condition(
        self, reference: VoiceReference
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Style and content conditioning, independent of target phones and speed."""
        cached = self.reference_cache.get(reference.key)
        if cached is not None:
            assert isinstance(cached, tuple)
            return cached
        else:
            speaker_embedding = reference.speaker_embedding
        timbre_embedding = self.ref_enc(reference.spectrogram[:, :STYLE_FREQUENCY_BINS])
        if self.config.uses_speaker_embedding:
            assert (
                speaker_embedding is not None
            ), f"{self.version} needs a speaker embedding"
            timbre_embedding = self.prelu(
                timbre_embedding + self.sv_emb(speaker_embedding).unsqueeze(-1)
            )
            content_timbre = self.ge_to512(timbre_embedding.transpose(2, 1)).transpose(
                2, 1
            )
        else:
            assert speaker_embedding is None, "v2 takes no speaker embedding"
            content_timbre = timbre_embedding
        assert self.dec.cond is not None
        style_bias = self.dec.cond(timbre_embedding.to(self.dec.conv_pre.weight.dtype))
        condition = content_timbre, self.flow.condition(timbre_embedding), style_bias
        self.reference_cache.put(reference.key, condition)
        return condition

    @torch.no_grad()
    def decode(
        self,
        semantic_ids: list[torch.Tensor],
        phone_ids: list[torch.Tensor],
        references: list[VoiceReference],
        *,
        speed: float,
        noise_scale: float,
        generators: list[torch.Generator | None],
    ) -> list[torch.Tensor]:
        """Decode one waveform per sentence, broadcasting conditioning for a shared voice."""
        batch = batch_content(semantic_ids, phone_ids)
        assert len(references) == len(semantic_ids)
        if shared_voice(references):
            content_timbre, flow_bias, style_bias = self.condition(references[0])
        else:
            contents, flows, styles = zip(*(self.condition(ref) for ref in references))
            content_timbre = torch.cat(contents)
            flow_bias = torch.cat(flows)
            style_bias = torch.cat(styles)
        frame_counts = speed_adjusted_lengths(batch.content_lengths, speed)
        device = batch.semantic_ids.device
        frame_lengths = padded_lengths(frame_counts, device)
        noise = sample_noise(
            self.config.inter_channels, frame_counts, generators, device
        )
        for graph in self.prior_graphs:
            rows, frames, phones = graph.capacity
            if (
                speed == 1
                and len(frame_counts) <= rows
                and noise.shape[-1] <= frames
                and batch.phone_ids.shape[-1] <= phones
            ):
                latent = graph.replay(
                    batch, content_timbre, flow_bias, noise, noise_scale
                )
                break
            else:
                pass
        else:
            mean, log_scale = self.enc_p(
                self.semantic_content(batch.semantic_ids),
                batch.phone_ids,
                content_timbre,
                speed,
                content_lengths=batch.content_lengths,
                phone_lengths=batch.phone_lengths,
            )
            latent = self.flow(
                mean + noise * torch.exp(log_scale) * noise_scale,
                flow_bias,
                frame_mask(frame_lengths, mean.shape[-1]),
            )
        generator_dtype = self.dec.conv_pre.weight.dtype
        waveform = self.dec(
            latent.to(generator_dtype),
            style_bias,
            frame_lengths,
        )
        samples_per_frame = math.prod(self.config.upsample_rates)
        return [
            waveform[index, 0, : frames * samples_per_frame].float()
            for index, frames in enumerate(frame_counts)
        ]


def prior_phone_capacity(frames: int) -> int:
    return 64 if frames <= 192 else 128


class PriorGraph:
    """Capture the V2 Pro prior and inverse flow without consuming padded random draws."""

    @torch.no_grad()
    def __init__(
        self,
        model: SoVITSSynthesizer,
        rows: int,
        frames: int,
        stream: torch.cuda.Stream,
        pool: tuple[int, int],
    ) -> None:
        self.capacity = rows, frames, prior_phone_capacity(frames)
        weight = model.enc_p.ssl_proj.weight
        with torch.cuda.stream(stream):
            self.codes = weight.new_zeros(
                (1, rows, frames // SEMANTIC_FRAME_STRIDE), dtype=torch.long
            )
            self.phones = weight.new_zeros((rows, self.capacity[2]), dtype=torch.long)
            self.timbre = weight.new_zeros(
                rows, MULTI_REFERENCE_TIMBRE_HIDDEN_CHANNELS, 1
            )
            self.flow_bias = model.flow.condition(
                weight.new_zeros(rows, model.config.gin_channels, 1)
            )
            self.noise = weight.new_zeros(rows, model.config.inter_channels, frames)
            self.noise_scale = weight.new_zeros(())
            # note (XXXXRT666): unused rows need one valid key to keep softmax finite.
            self.lengths = weight.new_ones((2, rows), dtype=torch.int32)

            def decode() -> torch.Tensor:
                content_mask = frame_mask(self.lengths[0], frames)
                hidden = model.enc_p.encode_masked(
                    model.semantic_content(self.codes),
                    self.phones,
                    self.timbre,
                    content_mask,
                    frame_mask(self.lengths[1], self.phones.shape[-1]),
                )
                assert model.enc_p.proj is not None
                mean, log_scale = model.enc_p.proj(hidden).chunk(2, dim=1)
                return model.flow(
                    mean + self.noise * torch.exp(log_scale) * self.noise_scale,
                    self.flow_bias,
                    content_mask,
                )

            decode()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                self.graph, stream=stream, pool=pool, capture_error_mode="thread_local"
            ):
                self.latent = decode()

    def replay(
        self,
        batch: ContentBatch,
        timbre: torch.Tensor,
        flow_bias: torch.Tensor,
        noise: torch.Tensor,
        noise_scale: float,
    ) -> torch.Tensor:
        rows, _, frames = noise.shape
        self.codes[:, :rows, : batch.semantic_ids.shape[-1]].copy_(batch.semantic_ids)
        self.phones[:rows, : batch.phone_ids.shape[-1]].copy_(batch.phone_ids)
        self.timbre[:rows].copy_(timbre)
        self.flow_bias[:rows].copy_(flow_bias)
        self.noise[:rows, :, :frames].copy_(noise)
        self.noise_scale.fill_(noise_scale)
        self.lengths[:, :rows].copy_(
            torch.tensor(
                [batch.content_lengths, batch.phone_lengths],
                dtype=torch.int32,
                device="cpu",
            ),
            non_blocking=True,
        )
        self.graph.replay()
        return self.latent[:rows, :, :frames].clone()

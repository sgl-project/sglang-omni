# SPDX-License-Identifier: Apache-2.0
"""Stage factories for Irodori-TTS: host preprocessing, continuously batched latent generation and batched decoding with the DACVAE decoder or the fast decoder."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from sglang_omni.models.irodori_tts.attention import flash_kernels
from sglang_omni.models.irodori_tts.checkpoint import TOKENIZER_DIRECTORY, read_header
from sglang_omni.models.irodori_tts.codec import (
    CODEC_WEIGHTS_FILE,
    DECODE_FRAME_MULTIPLE,
    ClipDecoder,
    DACVAECodec,
    is_fast_decoder_file,
    read_codec_file,
    speech_end_frames,
)
from sglang_omni.models.irodori_tts.config import ModelDtype
from sglang_omni.models.irodori_tts.fast_decoder import FastDecoder
from sglang_omni.models.irodori_tts.generator import (
    GeneratedLatents,
    GeneratedSpeech,
    LatentGenerator,
)
from sglang_omni.models.irodori_tts.kernels import fp8_supported
from sglang_omni.models.irodori_tts.model import IrodoriModel
from sglang_omni.models.irodori_tts.request import (
    CODEC_SAMPLE_RATE,
    IrodoriPreprocessor,
)
from sglang_omni.models.irodori_tts.sampler import FlowBatcher
from sglang_omni.models.irodori_tts.scheduler import IrodoriGenerationScheduler
from sglang_omni.models.irodori_tts.text import IrodoriTokenizer
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.utils.audio_payload import audio_waveform_payload
from sglang_omni.utils.checkpoint import resolve_checkpoint
from sglang_omni.utils.device import device_guard, resolve_concrete_device
from sglang_omni.utils.hf import IRODORI_MODEL_FILE

logger = logging.getLogger(__name__)

# note (XXXXRT666): the codec's first call in a process sets up cuDNN (0.7 s for the encoder on H200), so stage creation pays it instead of the first request
CODEC_WARMUP_FRAMES = 8
# note (XXXXRT666): the decoder builds its cuDNN plans at startup for every padded length up to this many frames (20 s of audio); longer clips build theirs on first use
DECODE_WARMUP_FRAMES = 512
# note (XXXXRT666): silence between the chunks of a split text, after each chunk's trailing silence is trimmed
CHUNK_PAUSE_SECONDS = 0.3
# note (XXXXRT666): packed frames from which rectified-flow steps run in FP8 unless the configuration says otherwise; MeanFlow checkpoints stay in bfloat16 by default, since their four steps leave the FP8 error in the audio (at concurrency 16 one of 16 test clips came out as noise and the error rate rose from 3.4% to 7.0%)
DEFAULT_FP8_MIN_ROWS = 1024

TORCH_DTYPES: dict[ModelDtype, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def load_codec(
    codec_path: str, device: torch.device, dtype: torch.dtype
) -> DACVAECodec:
    """The codec for encoding; a fast-decoder file gives its encoder alone."""
    return DACVAECodec.from_file(
        Path(resolve_checkpoint(codec_path)) / CODEC_WEIGHTS_FILE
    ).to(device=device, dtype=dtype)


def load_clip_decoder(
    codec_path: str, device: torch.device, dtype: torch.dtype
) -> ClipDecoder:
    """The DACVAE decoder in dtype, or the fast decoder of a fast-decoder file, always in float32."""
    checkpoint = read_codec_file(
        Path(resolve_checkpoint(codec_path)) / CODEC_WEIGHTS_FILE
    )
    if is_fast_decoder_file(checkpoint):
        return FastDecoder.from_payload(checkpoint).to(device)
    else:
        return DACVAECodec.from_checkpoint(checkpoint).to(device=device, dtype=dtype)


def warm_up_decoder(decoder: ClipDecoder, device: torch.device) -> None:
    """Build the DACVAE decoder's cuDNN plans for every padded length up to DECODE_WARMUP_FRAMES, or capture the fast decoder's CUDA graphs; on XPU the fast decoder builds its kernels at the same padded lengths."""
    with torch.inference_mode():
        if isinstance(decoder, FastDecoder):
            if device.type == "cuda":
                decoder.capture_graphs()
            elif device.type == "xpu":
                decoder.warm_up_lengths()
            else:
                pass
        else:
            for frames in range(
                DECODE_FRAME_MULTIPLE, DECODE_WARMUP_FRAMES + 1, DECODE_FRAME_MULTIPLE
            ):
                decoder.decode_clip(
                    torch.zeros(frames, decoder.latent_dim, device=device)
                )


def create_preprocessing_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    max_concurrency: int,
    max_chunk_characters: int,
    max_one_pass_seconds: float,
) -> SimpleScheduler[StagePayload, StagePayload]:
    checkpoint_directory = Path(resolve_checkpoint(model_path))
    config, _ = read_header(checkpoint_directory / IRODORI_MODEL_FILE)
    tokenizer = IrodoriTokenizer(
        checkpoint_directory / TOKENIZER_DIRECTORY,
        config.text_add_bos,
        config.text_vocab_size + len(config.text_special_tokens),
    )
    return SimpleScheduler(
        IrodoriPreprocessor(
            tokenizer, config, max_chunk_characters, max_one_pass_seconds
        ),
        max_concurrency=max_concurrency,
    )


def load_generation_model(
    model_path: str, device: torch.device, dtype: torch.dtype
) -> tuple[IrodoriModel, int]:
    """The model with fused projections, and the text pad id."""
    checkpoint_directory = Path(resolve_checkpoint(model_path))
    config, text_encoder_config = read_header(checkpoint_directory / IRODORI_MODEL_FILE)
    # note (XXXXRT666): built on the device and filled by assignment, so the non-persistent rotary buffers of the text backbones keep float32
    with torch.device(device):
        model = IrodoriModel(config, text_encoder_config)
    state = load_file(
        str(checkpoint_directory / IRODORI_MODEL_FILE), device=str(device)
    )
    model.load_state_dict(
        {
            name: tensor.to(dtype) if tensor.is_floating_point() else tensor
            for name, tensor in state.items()
        },
        assign=True,
    )
    del state
    model.eval()
    model.fuse()
    pad_id = text_encoder_config["pad_token_id"]
    assert isinstance(pad_id, int)
    return model, pad_id


def create_generation_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: ModelDtype,
    codec_path: str,
    max_running_requests: int,
    max_admit_requests: int,
    cuda_graph_max_row_frames: int,
    fp8_min_rows: int | None = None,
) -> IrodoriGenerationScheduler:
    resolved_device = resolve_concrete_device(device, gpu_id)
    with device_guard(resolved_device):
        model, pad_id = load_generation_model(
            model_path, resolved_device, TORCH_DTYPES[dtype]
        )
        if fp8_min_rows is None:
            fp8_min_rows = 0 if model.config.is_meanflow else DEFAULT_FP8_MIN_ROWS
        else:
            pass
        if fp8_min_rows > 0 and fp8_supported(resolved_device):
            model.use_fp8(fp8_min_rows)
            logger.info(
                "Irodori-TTS FP8 projections for steps of %d frames or more",
                fp8_min_rows,
            )
        elif fp8_min_rows > 0:
            logger.warning(
                "Irodori-TTS FP8 needs sgl_kernel and a GPU with FP8 tensor cores; running in %s",
                dtype,
            )
        else:
            pass
        kernels = flash_kernels(resolved_device, TORCH_DTYPES[dtype])
        logger.info(
            "Irodori-TTS attention: %s",
            "PyTorch SDPA" if kernels is None else kernels.name,
        )
        model.warm_up_attention()
        codec = load_codec(codec_path, resolved_device, torch.float32)
        with torch.inference_mode():
            codec.encode(
                torch.zeros(
                    1, CODEC_WARMUP_FRAMES * codec.hop_length, device=resolved_device
                )
            )
        generator = LatentGenerator(model, codec, model.config, pad_id, resolved_device)
        batcher = FlowBatcher(
            model=model,
            max_requests=max_running_requests,
            device=resolved_device,
            graph_max_row_frames=cuda_graph_max_row_frames,
        )
        # note (siju-samuel): torch.cuda.empty_cache() does nothing on XPU, which would keep the cache of the float32 weight load (about 8 GiB) reserved
        current_platform.empty_cache()
    return IrodoriGenerationScheduler(
        generator, batcher, resolved_device, max_admit_requests
    )


def use_deterministic_onednn(device: torch.device) -> None:
    """On XPU, sets oneDNN's deterministic mode for the whole stage process: some fp32 GEMM row counts of the fast decoder otherwise change their last bits from run to run."""
    if device.type == "xpu":
        torch.backends.mkldnn.deterministic = True
    else:
        pass


def create_decoder_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: ModelDtype,
    codec_path: str,
    max_batch_size: int,
    max_batch_frames: int,
) -> SimpleScheduler[StagePayload, StagePayload]:
    resolved_device = resolve_concrete_device(device, gpu_id)
    use_deterministic_onednn(resolved_device)
    with device_guard(resolved_device):
        decoder = load_clip_decoder(codec_path, resolved_device, TORCH_DTYPES[dtype])
        warm_up_decoder(decoder, resolved_device)
        stream = (
            torch.cuda.Stream(resolved_device)
            if resolved_device.type == "cuda"
            else None
        )
    hop_length = decoder.hop_length

    def kept_samples(
        clip: GeneratedLatents, waveform: torch.Tensor, end_frame: int
    ) -> torch.Tensor:
        """The clip's requested samples at the decoder's rate, cut at its speech end when trimming."""
        kept = clip.target_samples * decoder.sample_rate // CODEC_SAMPLE_RATE
        if clip.trim_tail and end_frame > 0:
            kept = min(kept, end_frame * hop_length)
        else:
            pass
        return waveform[:kept]

    def clip_waveforms(clips: list[GeneratedLatents]) -> list[torch.Tensor]:
        """The clips' decoded audio; a continuation decodes after its context latents and drops their audio, as the original does."""
        waveforms = decoder.decode_clips(
            [
                (
                    clip.latents
                    if clip.context is None
                    else torch.cat((clip.context, clip.latents))
                )
                for clip in clips
            ]
        )
        return [
            (
                waveform
                if clip.context is None
                else waveform[clip.context.shape[0] * hop_length :]
            )
            for clip, waveform in zip(clips, waveforms, strict=True)
        ]

    @torch.inference_mode()
    def decode_batch(payloads: list[StagePayload]) -> list[StagePayload]:
        speeches = [payload.data for payload in payloads]
        assert all(isinstance(speech, GeneratedSpeech) for speech in speeches)
        clips = [clip for speech in speeches for clip in speech.clips]
        if stream is not None:
            # note (XXXXRT666): latents without a ready event come from the caller's stream
            stream.wait_stream(torch.cuda.current_stream(resolved_device))
        else:
            pass
        with device_guard(resolved_device), torch.cuda.stream(stream):
            for clip in clips:
                if stream is not None:
                    if clip.ready is not None:
                        stream.wait_event(clip.ready)
                    else:
                        pass
                    clip.latents.record_stream(stream)
                    if clip.context is not None:
                        clip.context.record_stream(stream)
                    else:
                        pass
                else:
                    pass
            lengths = [clip.latents.shape[0] for clip in clips]
            width = max(lengths)
            latents = torch.stack(
                [
                    F.pad(clip.latents, (0, 0, 0, width - length))
                    for clip, length in zip(clips, lengths, strict=True)
                ]
            )
            frame_counts = torch.tensor(lengths, pin_memory=stream is not None).to(
                resolved_device, non_blocking=True
            )
            end_frames = speech_end_frames(latents, frame_counts)
            waveforms = clip_waveforms(clips)
            joined = waveforms[0] if len(waveforms) == 1 else torch.cat(waveforms)
            use_pcm16 = (
                stream is not None
                and torch.version.cuda is not None
                and all(
                    payload.request.metadata.get("accept_pcm16") for payload in payloads
                )
            )
            if use_pcm16:
                # note (XXXXRT666): match the client's float32 clipping and truncation before transferring the samples
                joined = (
                    joined.float()
                    .clamp(-1, 1)
                    .mul_(torch.iinfo(torch.int16).max)
                    .to(torch.int16)
                )
            else:
                pass
            if stream is not None:
                # note (XXXXRT666): both copies go to pinned memory before one wait; copying the end frames into pageable memory held a driver lock while the GPU caught up, which stalled the generation thread's event creation for up to 96 ms at concurrency 32
                host_joined = torch.empty_like(joined, device="cpu", pin_memory=True)
                host_joined.copy_(joined, non_blocking=True)
                host_end_frames = torch.empty_like(
                    end_frames, device="cpu", pin_memory=True
                )
                host_end_frames.copy_(end_frames, non_blocking=True)
                stream.synchronize()
                end_frame_list = host_end_frames.tolist()
            else:
                host_joined = joined.cpu()
                end_frame_list = end_frames.tolist()
            host_waveforms = host_joined.split(
                [waveform.shape[0] for waveform in waveforms]
            )
        kept_waveforms = iter(
            kept_samples(clip, waveform, end_frame)
            for clip, waveform, end_frame in zip(
                clips, host_waveforms, end_frame_list, strict=True
            )
        )
        pause = host_joined.new_zeros(round(CHUNK_PAUSE_SECONDS * decoder.sample_rate))
        for payload, speech in zip(payloads, speeches, strict=True):
            pieces = []
            for index, clip in enumerate(speech.clips):
                pieces.append(next(kept_waveforms))
                if clip.trim_tail and index < len(speech.clips) - 1:
                    pieces.append(pause)
                else:
                    pass
            waveform = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
            if use_pcm16:
                payload.data = {
                    "audio_data": memoryview(waveform.numpy()).cast("B").toreadonly(),
                    "sample_rate": decoder.sample_rate,
                    "modality": "audio",
                }
            else:
                payload.data = audio_waveform_payload(
                    waveform, sample_rate=decoder.sample_rate, modality="audio"
                )
        return payloads

    def decode_one(payload: StagePayload) -> StagePayload:
        return decode_batch([payload])[0]

    def latent_frames(payload: StagePayload) -> int:
        assert isinstance(payload.data, GeneratedSpeech)
        return sum(
            clip.latents.shape[0]
            + (0 if clip.context is None else clip.context.shape[0])
            for clip in payload.data.clips
        )

    return SimpleScheduler(
        decode_one,
        batch_compute_fn=decode_batch,
        max_batch_size=max_batch_size,
        request_cost_fn=latent_frames,
        max_batch_cost=max_batch_frames,
    )

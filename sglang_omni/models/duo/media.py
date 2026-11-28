# SPDX-License-Identifier: Apache-2.0
"""Duo Codec: reference encoding and streaming video and audio decoding on the MiniMax H3 VAEs.

Ported from the Duo release (inclusionAI/Duo).
"""

import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from sglang.multimodal_gen.configs.models.vaes.minimax_h3_audio import (
    MiniMaxH3AudioVAEConfig,
)
from sglang.multimodal_gen.configs.models.vaes.minimax_h3_video import (
    MiniMaxH3VideoVAEConfig,
)
from sglang.multimodal_gen.runtime.distributed import (
    get_decode_parallel_group_coordinator,
)
from sglang.multimodal_gen.runtime.layers.attention import USPAttention
from sglang.multimodal_gen.runtime.loader.utils import (
    load_model_state_dict,
    set_default_torch_dtype,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import (
    MiniMaxH3AudioVAE,
    MiniMaxH3VideoVAE,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.attention import (
    Attention as VideoAttention,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.klvae import (
    DiagonalGaussianDistribution,
    get_tile_parallel_state,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

from sglang_omni.vendor.solarx import TileStreamingDecoder

JPEG_QUALITY = 85
# Note (Junnan Li): The released Codec weights come without their settings; these are the Duo release's video_vae.yaml and audio_vae.yaml as its preparation step hands them to the SGLang VAEs.
VIDEO_VAE_SETTINGS = {
    "latents_mean": [
        0.858090341091156,
        -0.9606591463088989,
        1.0661640167236328,
        -0.5090325474739075,
        -0.2727581858634949,
        -1.3675414323806763,
        -0.2553254961967468,
        -0.26907554268836975,
        -0.5376840829849243,
        -0.0464097298681736,
        0.6657370328903198,
        0.19690127670764923,
        -0.5460608005523682,
        -0.4035342037677765,
        -0.23683024942874908,
        0.25928452610969543,
        -0.30133944749832153,
        0.211341992020607,
        -1.1206848621368408,
        0.3581933379173279,
        -0.04225143790245056,
        0.2604829967021942,
        0.22864092886447906,
        0.7056031823158264,
    ],
    "latents_std": [
        1.2223774194717407,
        1.2767263650894165,
        1.6831774711608887,
        1.7549455165863037,
        1.5636216402053833,
        2.194143533706665,
        0.9653137922286987,
        1.0569885969161987,
        0.841948926448822,
        0.7729952931404114,
        1.8955937623977661,
        0.946841835975647,
        0.7996809482574463,
        0.44988900423049927,
        0.7197399735450745,
        0.6936293244361877,
        2.961095094680786,
        2.7694199085235596,
        3.0496184825897217,
        2.1088054180145264,
        3.276226282119751,
        3.1627357006073,
        2.2816812992095947,
        2.6127843856811523,
    ],
    "latent_channels": 24,
    "vae_clip_length": 17,
    "vae_token_drop": 3,
    "vae_encoder_tiling": True,
    "vae_decoder_tiling": True,
    "vae_tile_size": 256,
    "vae_tile_overlap_min": 64,
}
AUDIO_VAE_SETTINGS = {
    "latents_mean": [
        -0.020211687488382354,
        0.3876466479950502,
        -0.04398279799186767,
        -0.28591514936373,
        0.08179686214561671,
        -0.35782641352446604,
        0.040623809960919084,
        -0.01552534501956604,
        -0.223362481667332,
        0.1821006842509091,
        0.2941778783780663,
        -0.07901167601970885,
        -0.056815072777201,
        -0.3699028221860095,
        -0.31616315591624855,
        0.5905951377425391,
        -0.052139568068853864,
        0.013673160263486295,
        -0.03691647864630577,
        0.09732660653298163,
        -0.3394662328788498,
        -0.30685677538541667,
        -0.24504598907458763,
        -0.034698524462007344,
        0.02868032184767538,
        -0.21217779266454084,
        -0.1678263169941987,
        0.3221287889040614,
        -0.1223055851554907,
        0.4356604928128464,
        -0.0502599202236253,
        0.3979258376211797,
    ],
    "latents_std": [
        1.6895524230479284,
        2.76263727217653,
        1.7945344281264435,
        1.6801681847309828,
        1.6390226546605453,
        2.7788298348882177,
        1.7659090095747236,
        1.6199757612137327,
        2.6336525640336896,
        1.8539356672817833,
        2.5056497896915633,
        1.811019237886178,
        1.9579657790720237,
        1.6685498243529284,
        1.4922469314453364,
        3.298670198067373,
        1.9491804496832168,
        1.8720003270431442,
        1.8334080103291832,
        1.6488070416529093,
        1.6176957696319716,
        1.9131449234774398,
        1.5695245398428617,
        1.6943659940415912,
        1.8318420762504692,
        1.5540637421583379,
        1.9344930328968526,
        1.599198216109855,
        1.718045989838149,
        1.6307219190837705,
        1.8661226051202384,
        1.5613768203168363,
    ],
    "sample_rate": 32000,
    "latent_channels": 32,
}


def encode_jpeg(frame: np.ndarray) -> bytes:
    encoded = io.BytesIO()
    Image.fromarray(frame, mode="RGB").save(
        encoded, format="JPEG", quality=JPEG_QUALITY
    )
    return encoded.getvalue()


class DuoCodecs:
    def __init__(
        self,
        model_path: str,
        *,
        device: str,
        parallel_video_decode: bool = False,
        load_audio: bool = True,
    ) -> None:
        root = Path(model_path)
        video_config = MiniMaxH3VideoVAEConfig(
            use_parallel_decode=parallel_video_decode
        )
        video_config.update_model_arch(VIDEO_VAE_SETTINGS)
        audio_config = MiniMaxH3AudioVAEConfig()
        audio_config.update_model_arch(AUDIO_VAE_SETTINGS)
        with torch.device("cpu"):
            self.video = MiniMaxH3VideoVAE(video_config)
            self.audio = MiniMaxH3AudioVAE(audio_config) if load_audio else None
        video_weights = load_file(str(root / "video_vae/model.safetensors"))
        video_weights.pop("latents_mean", None)
        video_weights.pop("latents_std", None)
        load_model_state_dict(self.video, video_weights, strict=True, assign=True)
        self.video.eval().requires_grad_(False).to(device)
        if self.audio is not None:
            audio_weights = load_file(
                str(root / "audio_vae/diffusion_pytorch_model.safetensors")
            )
            audio_weights.pop("latents_mean", None)
            audio_weights.pop("latents_std", None)
            audio_weights = {
                name.replace(".weight_g", ".parametrizations.weight.original0").replace(
                    ".weight_v", ".parametrizations.weight.original1"
                ): tensor
                for name, tensor in audio_weights.items()
            }
            load_model_state_dict(self.audio, audio_weights, strict=True, assign=True)
            self.audio.eval().requires_grad_(False).to(device)
        else:
            pass
        self.streaming_decoders: dict[str, TileStreamingDecoder] = {}
        self.idle_streaming_decoder: TileStreamingDecoder | None = None
        # Note (Junnan Li): The decoder runs in BF16 while the VAE weights stay FP32, so its attention takes the default dtype at construction.
        with set_default_torch_dtype(torch.bfloat16):
            for module in self.video.modules():
                if isinstance(module, VideoAttention):
                    module.attn = USPAttention(
                        num_heads=module.heads,
                        head_size=module.dim_head,
                        causal=False,
                        required_attention_backend=AttentionBackendEnum.TORCH_CUDNN_SDPA,
                        skip_sequence_parallel=True,
                    )
                else:
                    pass
        self.device = torch.device(device)
        # Note (Junnan Li): Audio decodes on its own stream and thread while the video tiles decode.
        self.audio_decode_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=self.device) if load_audio else None
        )
        self.audio_decode_executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="duo-audio-decode")
            if load_audio
            else None
        )
        self.video_mean = torch.tensor(
            VIDEO_VAE_SETTINGS["latents_mean"], device=device
        ).reshape(1, 24, 1, 1, 1)
        self.video_std = torch.tensor(
            VIDEO_VAE_SETTINGS["latents_std"], device=device
        ).reshape(1, 24, 1, 1, 1)
        self.audio_mean = torch.tensor(
            AUDIO_VAE_SETTINGS["latents_mean"], device=device
        ).reshape(1, 32, 1)
        self.audio_std = torch.tensor(
            AUDIO_VAE_SETTINGS["latents_std"], device=device
        ).reshape(1, 32, 1)

    @torch.inference_mode()
    def encode_reference(self, pixels: torch.Tensor) -> torch.Tensor:
        with torch.cuda.device(self.device), torch.autocast("cuda", enabled=False):
            image = pixels.to(self.device, dtype=torch.float32)
            image = image.permute(2, 0, 1)[None, :, None] / 255
            image = self.video.processor.transform_tensor(image, runtime_owned=True)
            moments = self.video._adaptive_encode(
                image
            )  # noqa: leading-underscore - upstream VAE API
            mean = DiagonalGaussianDistribution(moments).mean.float()
        return ((mean - self.video_mean) / self.video_std)[0].cpu().to(torch.bfloat16)

    @torch.inference_mode()
    def decode_audio(self, audio_latents: torch.Tensor) -> torch.Tensor:
        assert self.audio is not None
        with (
            torch.cuda.device(self.device),
            torch.cuda.stream(self.audio_decode_stream),
            torch.jit.optimized_execution(False),
        ):
            return self.audio.decode(audio_latents).squeeze(1).float()

    def shutdown(self) -> None:
        if self.audio_decode_executor is not None:
            self.audio_decode_executor.shutdown(wait=True)
        else:
            pass

    @torch.inference_mode()
    def decode(
        self,
        video_latent: torch.Tensor,
        audio_latent: torch.Tensor,
        *,
        audio_samples: int,
        session_id: str,
    ) -> tuple[list[bytes], torch.Tensor]:
        """JPEG frames and the [2, audio_samples] wave of one block."""
        with torch.cuda.device(self.device):
            audio_latents = (
                audio_latent.to(self.device).float() * self.audio_std + self.audio_mean
            )
            caller_stream = torch.cuda.current_stream(self.device)
            self.audio_decode_stream.wait_stream(caller_stream)
            audio_latents.record_stream(self.audio_decode_stream)
            audio_future = self.audio_decode_executor.submit(
                self.decode_audio, audio_latents
            )
            try:
                frames = self.decode_video_stream(session_id, video_latent)
            finally:
                wave = audio_future.result()
                caller_stream.wait_stream(self.audio_decode_stream)
            wave.record_stream(caller_stream)
        if wave.shape[0] != 2 or wave.shape[1] < audio_samples:
            raise ValueError("Invalid seventeen-frame audio decode")
        else:
            pass
        return frames, wave[:, :audio_samples].cpu().contiguous()

    def close_stream(self, session_id: str) -> None:
        decoder = self.streaming_decoders.pop(session_id, None)
        if decoder is not None:
            decoder.reset()
            self.idle_streaming_decoder = decoder
        else:
            pass

    @torch.inference_mode()
    def decode_video_stream(
        self, session_id: str, latents: torch.Tensor
    ) -> list[bytes]:
        return [
            encode_jpeg(frame)
            for frame in self.decode_video_frames(session_id, latents).numpy()
        ]

    @torch.inference_mode()
    def decode_video_frames(
        self, session_id: str, latents: torch.Tensor
    ) -> torch.Tensor:
        with torch.cuda.device(self.device):
            if session_id not in self.streaming_decoders:
                if self.idle_streaming_decoder is not None:
                    decoder = self.idle_streaming_decoder
                    self.idle_streaming_decoder = None
                else:
                    self.video.decoder.to(dtype=torch.bfloat16)
                    self.video.post_quant_conv.to(dtype=torch.bfloat16)
                    _, tile_ranks = get_tile_parallel_state()
                    group = (
                        get_decode_parallel_group_coordinator()
                        if tile_ranks > 1
                        else None
                    )
                    decoder = TileStreamingDecoder(self.video, group=group)
                self.streaming_decoders[session_id] = decoder
            else:
                decoder = self.streaming_decoders[session_id]
            normalized = (
                latents[None].to(self.device).float() * self.video_std + self.video_mean
            )
            with torch.autocast("cuda", enabled=False):
                pixels = torch.cat(
                    [
                        decoder.push(normalized[:, :, index : index + 1])
                        for index in range(latents.shape[1])
                    ],
                    dim=2,
                )
                pixels = self.video.processor.revert_tensor(pixels.float())[0]
                frames = (pixels.permute(1, 2, 3, 0).clamp(0, 1) * 255).round().byte()
            return frames.cpu().contiguous()

# SPDX-License-Identifier: LicenseRef-AVTR-1-Community
# The AVTR-1 chunk recipe, written from a specification of the AVTR-1 release (Goodsize, AVTR-1 Community License); a Derivative of AVTR-1, see LICENSE-AVTR-1 in this directory.

from __future__ import annotations

import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps
from safetensors.torch import load_file
from torch import nn
from torchvision.io import encode_jpeg

from sglang_omni.models.avtr.hubert import AvtrHubert
from sglang_omni.models.avtr.liveportrait import (
    NUM_KEYPOINTS,
    SpadeDecoder,
    StitchingNetwork,
    WarpingNetwork,
    fold_spectral_norm,
)
from sglang_omni.models.avtr.modnet import Modnet
from sglang_omni.models.avtr.motion import (
    AUDIO_DIM,
    CHUNK_FRAMES,
    KEYPOINT_CONDITION_FEATURES,
    MOTION_FEATURES,
    PAST_FRAMES,
    AvtrMotionModel,
    chunk_noise,
    rotmat_to_rotvec,
    rotvec_to_rotmat,
)
from sglang_omni.models.avtr.node import (
    AVATAR_FILE,
    AVTR_REPO,
    AVTR_REVISION,
    CHUNK_MS,
    CONTEXT_SAMPLES,
    DITTO_REPO,
    DITTO_REVISION,
    FPS,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    LOOKAHEAD_SAMPLES,
    TRANSPARENT_BACKGROUND,
    Precision,
    avatar_settings_for,
    render_lead_or_chunk_ms,
)
from sglang_omni.models.speech_video_common.session import (
    ChunkGeometry,
    ChunkInput,
    ChunkRenderer,
    RendererState,
    SessionSettings,
    SpeechVideoHooks,
)
from sglang_omni.platforms import current_platform
from sglang_omni.proto.streams import SESSION_INPUT_SAMPLE_RATE_HZ
from sglang_omni.scheduling.session import DEFAULT_MAX_CONCURRENCY, SessionScheduler
from sglang_omni.utils.device import device_guard, resolve_concrete_device

logger = logging.getLogger(__name__)

MOTION_FILE = "build_artifacts/avtr1.scripted.pt"
HUBERT_FILE = "build_artifacts/hubert-lbs-avtr1.onnx"
MODNET_FILE = "build_artifacts/modnet.onnx"
WARP_FILE = "ditto_pytorch/models/warp_network.pth"
DECODER_FILE = "ditto_pytorch/models/decoder.pth"
STITCH_FILE = "ditto_pytorch/models/stitch_network.pth"
MATTING_SIZE = (288, 512)
# Note (Junnan Li): the 26 features of a chunk's audio window end with its five frames and five look-ahead frames, two 50 Hz features to a 25 Hz frame.
WINDOW_FEATURES = 4 * CHUNK_FRAMES
ODE_STEPS = 4
EXPRESSION_CLIP = 5.0
JPEG_QUALITY = 80
SEED = 0


@dataclass(frozen=True, kw_only=True)
class Avatar:
    """A prepared portrait: the LivePortrait source and the paste-back of its 512x512 face into the 1280x720 picture."""

    source: torch.Tensor
    mask: torch.Tensor
    paste_affine: torch.Tensor
    feature_volume: torch.Tensor
    keypoints: torch.Tensor
    expression: torch.Tensor
    scale: torch.Tensor
    translation: torch.Tensor
    rotation: torch.Tensor
    has_matting: bool

    @classmethod
    def load(cls, directory: str, device: torch.device) -> Avatar:
        tensors = load_file(str(Path(directory) / AVATAR_FILE), device=str(device))
        return cls(
            source=tensors["source"],
            mask=tensors["mask"],
            paste_affine=tensors["paste_affine"],
            feature_volume=tensors["feature_volume"],
            keypoints=tensors["kp"],
            expression=tensors["exp"],
            scale=tensors["scale"],
            translation=tensors["t"],
            rotation=tensors["rotation"],
            has_matting=bool(tensors["has_matting"].item()),
        )


@dataclass(frozen=True, kw_only=True)
class Portrait:
    """An avatar and what the motion model and the renderer derive from it once."""

    avatar: Avatar
    keypoint_condition: torch.Tensor
    past_motion: torch.Tensor
    source_keypoints: torch.Tensor
    paste_grid: torch.Tensor

    @classmethod
    def of(cls, avatar: Avatar, motion: AvtrMotionModel) -> Portrait:
        rotation = avatar.rotation
        so3 = (rotmat_to_rotvec(rotation) - motion.offset_so3) / motion.scale_so3
        # Note (Junnan Li): the expression the motion model predicts is the source's with the source's rotation taken out.
        expression = (
            (
                ((avatar.expression @ rotation.transpose(-1, -2)) - motion.offset_exp)
                / motion.scale_exp
            )
            .clamp(-EXPRESSION_CLIP, EXPRESSION_CLIP)
            .flatten(1)
        )
        keypoints = (
            ((avatar.keypoints - motion.offset_kp) / motion.scale_kp)
            .clamp(-EXPRESSION_CLIP, EXPRESSION_CLIP)
            .flatten(1)
        )
        neutral = torch.cat([so3, expression[:, motion.lipsync_coords]], dim=-1)
        source_keypoints = avatar.scale[:, :, None] * (
            avatar.keypoints @ rotation + avatar.expression
        )
        source_keypoints[..., :2] += avatar.translation[:, None, :2]
        return cls(
            avatar=avatar,
            keypoint_condition=torch.cat([so3, keypoints, expression], dim=-1)[:, None],
            past_motion=neutral[:, None].repeat(1, PAST_FRAMES, 1),
            source_keypoints=source_keypoints,
            paste_grid=F.affine_grid(
                avatar.paste_affine[None],
                [1, 3, FRAME_HEIGHT, FRAME_WIDTH],
                align_corners=False,
            ),
        )


@dataclass(frozen=True, kw_only=True)
class Guidance:
    """The weights of the agent's speech, the user's speech and the portrait's identity against the motion history alone."""

    own_speech: float
    other_speech: float
    identity: float


@dataclass(frozen=True, kw_only=True)
class Noise:
    """The pull of each frame's starting noise toward the previous frame's, and the bound of the noise."""

    alpha: float
    truncation: float


@dataclass(frozen=True, kw_only=True)
class Look:
    """What a Session renders by from its first chunk to its last."""

    portrait: Portrait
    background: torch.Tensor
    guidance: Guidance
    noise: Noise


@dataclass(frozen=True, kw_only=True)
class AvtrState(RendererState):
    look: Look
    # Note (Junnan Li): the normalized motion and the audio features of the last three seconds, the last noise frame the next chunk's noise continues from, and the Session's generator.
    past_motion: torch.Tensor
    audio_features: torch.Tensor
    noise_tail: torch.Tensor | None
    generator_state: torch.Tensor


def download(repo: str, filename: str, revision: str) -> str:
    return hf_hub_download(repo, filename, revision=revision)


class AvtrModel:
    """The AVTR-1 motion model, its HuBERT, the LivePortrait warping, decoding and stitching networks and MODNet."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.motion = AvtrMotionModel()
        # Note (Junnan Li): the release ships the motion model as TorchScript, whose parameters and buffers carry the checkpoint.
        self.motion.load_checkpoint(
            torch.jit.load(
                download(AVTR_REPO, MOTION_FILE, AVTR_REVISION), map_location="cpu"
            ).state_dict()
        )
        self.hubert = AvtrHubert()
        self.hubert.load_onnx(download(AVTR_REPO, HUBERT_FILE, AVTR_REVISION))
        self.modnet = Modnet()
        self.modnet.load_onnx(download(AVTR_REPO, MODNET_FILE, AVTR_REVISION))
        self.warp = WarpingNetwork()
        self.decoder = SpadeDecoder()
        for network, filename in ((self.warp, WARP_FILE), (self.decoder, DECODER_FILE)):
            network.load_state_dict(
                fold_spectral_norm(
                    torch.load(
                        download(DITTO_REPO, filename, DITTO_REVISION),
                        map_location="cpu",
                        weights_only=True,
                    )
                ),
                strict=True,
            )
        self.stitch = StitchingNetwork()
        self.stitch.load_state_dict(
            fold_spectral_norm(
                torch.load(
                    download(DITTO_REPO, STITCH_FILE, DITTO_REVISION),
                    map_location="cpu",
                    weights_only=True,
                )["retarget_shoulder"]
            ),
            strict=True,
        )
        for network in (
            self.motion,
            self.hubert,
            self.modnet,
            self.warp,
            self.decoder,
            self.stitch,
        ):
            network.to(device).eval()

    def compile(self) -> None:
        # Note (Junnan Li): HuBERT stays out, as it gains little and takes the longest to compile.
        self.motion.model.velocity = torch.compile(self.motion.model.velocity)
        for network in (self.modnet, self.warp, self.decoder):
            network.compile()

    def cast_weights_to_fp16(self) -> None:
        """The weights autocast would cast for every operation, cast once; the stitching network and the normalizations stay in fp32."""
        for network in (
            self.motion,
            self.hubert,
            self.modnet,
            self.warp,
            self.decoder,
        ):
            for module in network.modules():
                if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                    module.to(torch.float16)
                else:
                    pass


@dataclass(frozen=True, kw_only=True)
class MotionGraph:
    """A batch size's motion step recorded as one CUDA graph, with the tensors it reads and writes."""

    graph: torch.cuda.CUDAGraph
    inputs: tuple[torch.Tensor, ...]
    outputs: tuple[torch.Tensor, torch.Tensor]


class AvtrRenderer(ChunkRenderer):
    def __init__(
        self,
        model: AvtrModel,
        avatar: Avatar,
        background: torch.Tensor,
        geometry: ChunkGeometry,
        *,
        portraits: dict[str, Avatar],
        backgrounds: dict[str, torch.Tensor],
        guidance: Guidance,
        noise: Noise,
        width: int,
        height: int,
        jpeg_quality: int,
        precision: Precision,
        max_batch_size: int,
    ) -> None:
        self.model = model
        self.geometry = geometry
        self.width = width
        self.height = height
        self.jpeg_quality = jpeg_quality
        self.max_batch_size = max_batch_size
        # Note (Junnan Li): fp16 as the release's TensorRT engines run, whose normalizations stay in fp32 as autocast keeps them; a CPU has no fp16 convolutions to gain from.
        self.is_fp16 = precision == "fp16" and model.device.type != "cpu"
        if self.is_fp16:
            model.cast_weights_to_fp16()
        else:
            pass
        self.motion_graphs: dict[int, MotionGraph] = {}
        self.avatar_settings = avatar_settings_for(portraits, backgrounds)
        with device_guard(model.device), torch.inference_mode():
            default = Portrait.of(avatar, model.motion)
            self.portraits = {
                None: default,
                **{
                    name: Portrait.of(named, model.motion)
                    for name, named in portraits.items()
                },
            }
            self.backgrounds = {None: background, **backgrounds}
            self.idle_pictures = {
                (portrait_name, background_name): self.encode(
                    self.composite(
                        portrait.avatar.source[None], portrait.avatar, picture
                    )
                )[0]
                for portrait_name, portrait in self.portraits.items()
                for background_name, picture in self.backgrounds.items()
            }
        self.idle_picture = self.idle_pictures[None, None]
        self.default_look = Look(
            portrait=default,
            background=background,
            guidance=guidance,
            noise=noise,
        )
        # Note (Junnan Li): Every chunk runs on the one thread the warm-up primed, as a thread's first chunk on the GPU pays a one-time setup.
        self.device_thread = ThreadPoolExecutor(max_workers=1)

    def autocast(self) -> torch.autocast:
        return torch.autocast(
            self.model.device.type,
            dtype=torch.float16,
            enabled=self.is_fp16,
            # Note (Junnan Li): A CUDA graph may not read a cast that was cached outside it.
            cache_enabled=False,
        )

    def first_state(self, look: Look, seed: int) -> AvtrState:
        device = self.model.device
        return AvtrState(
            look=look,
            past_motion=look.portrait.past_motion,
            audio_features=torch.zeros(1, PAST_FRAMES, 2 * AUDIO_DIM, device=device),
            noise_tail=None,
            generator_state=torch.Generator(device=device)
            .manual_seed(seed)
            .get_state(),
        )

    def create_state(self) -> AvtrState:
        return self.first_state(self.default_look, SEED)

    def idle_picture_for(self, settings: SessionSettings) -> bytes:
        for setting, name, names in (
            ("portrait", settings.portrait, self.portraits),
            ("background", settings.background, self.backgrounds),
        ):
            if name not in names:
                raise ValueError(
                    f"avatar.{setting} {name!r} is none of the stage's {sorted(filter(None, names))}"
                )
            else:
                pass
        return self.idle_pictures[settings.portrait, settings.background]

    def prepare_state(self, settings: SessionSettings) -> Future[RendererState]:
        default = self.default_look
        look = Look(
            portrait=self.portraits[settings.portrait],
            background=self.backgrounds[settings.background],
            guidance=replace(default.guidance, **(settings.guidance or {})),
            noise=replace(default.noise, **(settings.noise or {})),
        )
        prepared: Future[RendererState] = Future()
        prepared.set_result(
            self.first_state(look, SEED if settings.seed is None else settings.seed)
        )
        return prepared

    def composite(
        self, blended: torch.Tensor, avatar: Avatar, background: torch.Tensor
    ) -> torch.Tensor:
        # Note (Junnan Li): a three-channel portrait has no matte, so it is shown as it is.
        if not avatar.has_matting:
            return blended
        else:
            small = F.interpolate(
                blended, size=MATTING_SIZE, mode="bilinear", align_corners=False
            )
            with self.autocast():
                matte = self.model.modnet((small - 0.5) / 0.5)
            alpha = F.interpolate(
                matte.float(),
                size=(FRAME_HEIGHT, FRAME_WIDTH),
                mode="bilinear",
                align_corners=False,
            )
            return background + alpha * (blended - background)

    def encode(self, frames: torch.Tensor) -> list[bytes]:
        if (self.width, self.height) == (FRAME_WIDTH, FRAME_HEIGHT):
            scaled = frames
        else:
            scaled = F.interpolate(frames, size=(self.height, self.width), mode="area")
        pixels = (scaled * 255).round().clamp(0, 255).to(torch.uint8)
        # note (anupa): torchvision encodes a JPEG on the device through nvjpeg, which only an NVIDIA CUDA build carries, so every other accelerator encodes the chunk's frames on the host.
        if current_platform.is_cuda() and self.model.device.type == "cuda":
            pass
        else:
            pixels = pixels.cpu()
        jpegs = encode_jpeg(list(pixels), quality=self.jpeg_quality)
        ends = np.cumsum([len(jpeg) for jpeg in jpegs])[:-1]
        return [
            jpeg.tobytes() for jpeg in np.split(torch.cat(jpegs).cpu().numpy(), ends)
        ]

    def frames(self, motion_chunks: torch.Tensor, looks: list[Look]) -> torch.Tensor:
        """The 1280x720 pictures of each Session's chunk, one Session's after another's, from their normalized motion [B, 5, 42]."""
        model = self.model
        motion = model.motion
        avatars = [look.portrait.avatar for look in looks]

        def per_frame(tensors: list[torch.Tensor]) -> torch.Tensor:
            return torch.cat(tensors).repeat_interleave(CHUNK_FRAMES, dim=0)

        frames = motion_chunks.flatten(0, 1)
        rotation = rotvec_to_rotmat(
            frames[:, :3] * motion.scale_so3 + motion.offset_so3
        )
        lips = frames[:, 3:] * motion.motion_scale[3:] + motion.motion_offset[3:]
        # Note (Junnan Li): the coordinates the model does not predict keep the source's expression as extracted, with its rotation still in.
        expression = per_frame([avatar.expression for avatar in avatars]).flatten(1)
        expression[:, motion.lipsync_coords] = lips
        driving_keypoints = (
            per_frame([avatar.scale for avatar in avatars])[:, :, None]
            * (
                (
                    per_frame([avatar.keypoints for avatar in avatars])
                    + expression.unflatten(1, (NUM_KEYPOINTS, 3))
                )
                @ rotation
            )
            + per_frame([avatar.translation for avatar in avatars])[:, None]
        )
        source_keypoints = per_frame([look.portrait.source_keypoints for look in looks])
        driving_keypoints = model.stitch(source_keypoints, driving_keypoints)
        with self.autocast():
            warped = model.warp(
                per_frame([avatar.feature_volume for avatar in avatars]),
                driving_keypoints,
                source_keypoints,
            )
            faces = model.decoder(warped)
        pictures = []
        for look, chunk_faces in zip(
            looks, faces.float().clamp(0, 1).split(CHUNK_FRAMES), strict=True
        ):
            avatar = look.portrait.avatar
            pasted = F.grid_sample(
                chunk_faces,
                look.portrait.paste_grid.expand(CHUNK_FRAMES, -1, -1, -1),
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            source = avatar.source[None]
            pictures.append(
                self.composite(
                    source + avatar.mask[None] * (pasted - source),
                    avatar,
                    look.background,
                )
            )
        return torch.cat(pictures)

    def motion_step(
        self,
        audio: torch.Tensor,
        noise: torch.Tensor,
        past_motion: torch.Tensor,
        audio_features: torch.Tensor,
        keypoint_condition: torch.Tensor,
        guidance: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The audio features and the normalized motion of a batch of chunks; audio holds each Session's speech and what it hears, one after the other."""
        with self.autocast():
            hidden = self.model.hubert(audio)
        features = (
            hidden[:, -WINDOW_FEATURES:]
            .float()
            .unflatten(1, (2 * CHUNK_FRAMES, 2))
            .mean(dim=2)
            .unflatten(0, (noise.shape[0], 2))
            .transpose(1, 2)
            .flatten(2)
        )
        with self.autocast():
            motion_chunks = self.model.motion.sample(
                noise,
                past_motion,
                torch.cat([audio_features, features], dim=1),
                keypoint_condition,
                guidance,
                ODE_STEPS,
            )
        return features, motion_chunks

    def run_motion(
        self,
        audio: torch.Tensor,
        noise: torch.Tensor,
        past_motion: torch.Tensor,
        audio_features: torch.Tensor,
        keypoint_condition: torch.Tensor,
        guidance: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """As motion_step, replayed from the CUDA graph recorded for the batch's size where there is one."""
        inputs = (
            audio,
            noise,
            past_motion,
            audio_features,
            keypoint_condition,
            guidance,
        )
        recorded = self.motion_graphs.get(noise.shape[0])
        if recorded is None:
            return self.motion_step(*inputs)
        else:
            for held, given in zip(recorded.inputs, inputs, strict=True):
                held.copy_(given)
            recorded.graph.replay()
            # Note (Junnan Li): The next replay writes the same tensors, and a Session keeps these.
            features, motion_chunks = recorded.outputs
            return features.clone(), motion_chunks.clone()

    def record_motion_graphs(self) -> None:
        device = self.model.device
        pool = torch.cuda.graph_pool_handle()
        with device_guard(device), torch.inference_mode():
            for batch_size in range(1, self.max_batch_size + 1):
                inputs = tuple(
                    torch.zeros(shape, device=device)
                    for shape in (
                        (2 * batch_size, self.geometry.window_samples),
                        (batch_size, CHUNK_FRAMES, MOTION_FEATURES),
                        (batch_size, PAST_FRAMES, MOTION_FEATURES),
                        (batch_size, PAST_FRAMES, 2 * AUDIO_DIM),
                        (batch_size, 1, KEYPOINT_CONDITION_FEATURES),
                        (3, batch_size, 1, 1),
                    )
                )
                # Note (Junnan Li): The first run at a batch size compiles for it and the second can compile once more for a varying one; neither may happen while the graph records.
                for _ in range(2):
                    self.motion_step(*inputs)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool):
                    outputs = self.motion_step(*inputs)
                self.motion_graphs[batch_size] = MotionGraph(
                    graph=graph, inputs=inputs, outputs=outputs
                )

    def prime(self) -> None:
        """Compiles the networks and records the motion step, which is mostly the launching of small kernels, as CUDA graphs where the device has them."""
        if current_platform.is_cuda() and self.model.device.type == "cuda":
            self.model.compile()
            self.device_thread.submit(self.record_motion_graphs).result()
        else:
            pass

    def draw(self, chunks: list[ChunkInput]) -> list[tuple[AvtrState, list[bytes]]]:
        device = self.model.device
        states = [chunk.state for chunk in chunks]
        looks = [state.look for state in states]
        with device_guard(device), torch.inference_mode():
            # Note (Junnan Li): an avatar that does not listen hears silence as the other speaker.
            audio = np.stack(
                [
                    track
                    for chunk in chunks
                    for track in (
                        chunk.speech,
                        (
                            np.zeros_like(chunk.speech)
                            if chunk.listen is None
                            else chunk.listen
                        ),
                    )
                ]
            )
            noises = []
            generators = []
            for state in states:
                generator = torch.Generator(device=device)
                generator.set_state(state.generator_state)
                noises.append(
                    chunk_noise(
                        state.noise_tail,
                        generator,
                        alpha=state.look.noise.alpha,
                        truncation=state.look.noise.truncation,
                        device=device,
                    )
                )
                generators.append(generator)
            features, motion_chunks = self.run_motion(
                torch.from_numpy(audio).to(device),
                torch.cat(noises),
                torch.cat([state.past_motion for state in states]),
                torch.cat([state.audio_features for state in states]),
                torch.cat([look.portrait.keypoint_condition for look in looks]),
                torch.tensor(
                    [
                        [
                            look.guidance.own_speech,
                            look.guidance.other_speech,
                            look.guidance.identity,
                        ]
                        for look in looks
                    ],
                    device=device,
                ).T[:, :, None, None],
            )
            jpegs = self.encode(self.frames(motion_chunks, looks))
            return [
                (
                    AvtrState(
                        look=state.look,
                        past_motion=torch.cat(
                            [
                                state.past_motion[:, CHUNK_FRAMES:],
                                motion_chunks[index : index + 1],
                            ],
                            dim=1,
                        ),
                        # Note (Junnan Li): the look-ahead frames' features are dropped, as the next chunk computes them again as its own frames.
                        audio_features=torch.cat(
                            [
                                state.audio_features[:, CHUNK_FRAMES:],
                                features[index : index + 1, :CHUNK_FRAMES],
                            ],
                            dim=1,
                        ),
                        noise_tail=noises[index][:, -1],
                        generator_state=generators[index].get_state(),
                    ),
                    jpegs[index * CHUNK_FRAMES : (index + 1) * CHUNK_FRAMES],
                )
                for index, state in enumerate(states)
            ]

    def render_batch(
        self, chunks: list[ChunkInput]
    ) -> list[tuple[AvtrState, list[bytes]]]:
        return self.device_thread.submit(self.draw, chunks).result()

    def close(self) -> None:
        self.device_thread.shutdown()


def load_background(path: str, device: torch.device) -> torch.Tensor:
    if path == TRANSPARENT_BACKGROUND:
        # Note (Junnan Li): the reserved transparent background is black, as a JPEG carries no alpha.
        return torch.zeros(1, 3, FRAME_HEIGHT, FRAME_WIDTH, device=device)
    else:
        pass
    with Image.open(path) as stored:
        # Note (Junnan Li): The picture is turned upright and cropped at its center to the frame's shape; PIL's box filter is the area average a downscale reads.
        picture = ImageOps.fit(
            ImageOps.exif_transpose(stored).convert("RGB"),
            (FRAME_WIDTH, FRAME_HEIGHT),
            Image.Resampling.BOX,
        )
        pixels = torch.from_numpy(np.asarray(picture).copy())
    return pixels.permute(2, 0, 1)[None].to(device, torch.float32) / 255


def create_scheduler(
    *,
    avatar_dir: str,
    speech_sample_rate_hz: int,
    max_output_lead_ms: float,
    background: str,
    portraits: dict[str, str] | None = None,
    backgrounds: dict[str, str] | None = None,
    device: str | None = None,
    gpu_id: int | None = None,
    width: int,
    height: int,
    jpeg_quality: int = JPEG_QUALITY,
    precision: Precision = "fp16",
    render_lead_ms: float | None = None,
    tail_ms: float = 0.0,
    input_sample_rate_hz: int = SESSION_INPUT_SAMPLE_RATE_HZ,
    max_open_sessions: int = 1,
    listen: bool,
    guidance_own_speech: float = 2.0,
    guidance_other_speech: float = 2.0,
    guidance_identity: float = 3.0,
    noise_alpha: float = 2.0,
    noise_truncation: float = 1.2,
    timed_speech_format: str | None = None,
) -> SessionScheduler:
    window_samples = (
        CONTEXT_SAMPLES
        + CHUNK_FRAMES * SESSION_INPUT_SAMPLE_RATE_HZ // FPS
        + LOOKAHEAD_SAMPLES
    )
    geometry = ChunkGeometry(
        fps=FPS,
        chunk_frames=CHUNK_FRAMES,
        context_samples=CONTEXT_SAMPLES,
        lookahead_samples=LOOKAHEAD_SAMPLES,
        # Note (Junnan Li): the user's audio is heard a whole window and the render lead late, as none of it after that has arrived when the chunk starts to render.
        listen_samples=window_samples if listen else 0,
    )
    torch_device = resolve_concrete_device(device, gpu_id)
    model = AvtrModel(torch_device)
    renderer = AvtrRenderer(
        model,
        Avatar.load(avatar_dir, torch_device),
        load_background(background, torch_device),
        geometry,
        portraits={
            name: Avatar.load(directory, torch_device)
            for name, directory in (portraits or {}).items()
        },
        backgrounds={
            name: load_background(path, torch_device)
            for name, path in (backgrounds or {}).items()
        },
        guidance=Guidance(
            own_speech=guidance_own_speech,
            other_speech=guidance_other_speech,
            identity=guidance_identity,
        ),
        noise=Noise(alpha=noise_alpha, truncation=noise_truncation),
        width=width,
        height=height,
        jpeg_quality=jpeg_quality,
        precision=precision,
        max_batch_size=max_open_sessions,
    )
    speech = (
        0.1 * np.random.default_rng(0).standard_normal(geometry.window_samples)
    ).astype(np.float32)
    start = time.perf_counter()
    renderer.prime()
    # Note (Junnan Li): the first chunk starts from no noise tail and the second from one, so both paths are primed before a Session renders.
    ((state, _),) = renderer.render_batch(
        [ChunkInput(state=renderer.create_state(), speech=speech, listen=speech)]
    )
    # Note (Junnan Li): Each batch size has convolution plans of its own.
    for batch_size in range(1, max_open_sessions + 1):
        renderer.render_batch(
            [ChunkInput(state=state, speech=speech, listen=speech)] * batch_size
        )
    matted_portrait = next(
        (
            name
            for name, portrait in renderer.portraits.items()
            if portrait.avatar.has_matting
        ),
        None,
    )
    # note (ratish): MODNet compiles at a chunk's first matte, which the chunks above never reach when the default portrait has none.
    if (
        matted_portrait is not None
        and not renderer.default_look.portrait.avatar.has_matting
    ):
        matted = renderer.prepare_state(SessionSettings(portrait=matted_portrait))
        renderer.render_batch(
            [ChunkInput(state=matted.result(), speech=speech, listen=speech)]
        )
    else:
        pass
    logger.info(f"avtr warm-up chunks: {(time.perf_counter() - start) * 1000:.1f} ms")
    render_lead_ms = render_lead_or_chunk_ms(render_lead_ms)
    scheduler = SessionScheduler(
        SpeechVideoHooks(
            renderer,
            speech_sample_rate_hz,
            render_lead_ms=render_lead_ms,
            # note (ratish): A chunk's frames are due from its first, so it starts rendering its render lead before that one.
            max_output_lead_ms=max(max_output_lead_ms, CHUNK_MS + render_lead_ms),
            tail_ms=tail_ms,
            timed_speech_format=timed_speech_format,
            input_sample_rate_hz=input_sample_rate_hz,
        ),
        max_open_sessions=max_open_sessions,
        max_concurrency=DEFAULT_MAX_CONCURRENCY,
    )

    def shutdown() -> None:
        try:
            scheduler.release_sessions_on_scheduler_stop()
        finally:
            renderer.close()

    scheduler.shutdown_callback = shutdown
    return scheduler


__all__ = [
    "Avatar",
    "AvtrModel",
    "AvtrRenderer",
    "AvtrState",
    "Guidance",
    "Noise",
    "create_scheduler",
]

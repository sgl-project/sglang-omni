# SPDX-License-Identifier: Apache-2.0
"""SenseNova-U1 interleaved text and image generation, and text answers, on the vendored NEOChatModel.

The interleaved loop is the model's own interleave_gen. Text decodes on the conditional cache until the model emits <img>. The image is then denoised with classifier-free guidance over the conditional, text-unconditional and image-unconditional caches. The understanding tower encodes the final pixels, which join the conditional and text-unconditional caches before text continues.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from PIL import Image
from transformers import PreTrainedTokenizerBase
from transformers.cache_utils import DynamicCache

from sglang_omni.models.sensenova_u1.interleave.decode import (
    TokenDecoder,
    append_tokens,
    prefill_cache,
)
from sglang_omni.models.sensenova_u1.native.image_edit import (
    flatten_reference_image,
    smart_resize,
)
from sglang_omni.models.sensenova_u1.native.options import RESOLUTION_ALIGNMENT
from sglang_omni.vendor.sensenova_u1.conversation import get_conv_template
from sglang_omni.vendor.sensenova_u1.image_edit import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    get_thw_indexes,
    load_image_native,
)
from sglang_omni.vendor.sensenova_u1.modeling_neo_chat import (
    NEOChatModel,
    clear_flash_kv_cache,
    prepare_flash_kv_cache,
)
from sglang_omni.vendor.sensenova_u1.modeling_neo_vit import (
    build_abs_positions_from_grid_hw,
)

IMAGE_START_TOKEN = "<img>"
IMAGE_END_TOKEN = "</img>"
IMAGE_CONTEXT_TOKEN = "<IMG_CONTEXT>"
IMAGE_PLACEHOLDER = "<image>"
NO_THINK_PREFIX = "<think>\n\n</think>\n\n"
# Input image budget of interleave_gen: at least 512^2 pixels, at most 2048^2 per image and 4096^2 in total.
INTERLEAVE_MIN_PIXELS = 512 * 512
INTERLEAVE_MAX_PIXELS = 2048 * 2048
INTERLEAVE_TOTAL_PIXELS = 4096 * 4096
# The text sampling stream is seeded apart from the image noise stream, so sampling leaves the noise of a seed unchanged.
TEXT_SAMPLING_SEED_OFFSET = 1
NO_ATTENTION_MASK: dict[str, torch.Tensor | None] = {"full_attention": None}


@dataclass(frozen=True, kw_only=True)
class SpecialTokens:
    end_of_turn: int
    image_start: int
    image_end: int
    image_context: int

    @classmethod
    def from_tokenizer(
        cls, tokenizer: PreTrainedTokenizerBase, template_name: str
    ) -> SpecialTokens:
        return cls(
            end_of_turn=tokenizer.convert_tokens_to_ids(
                get_conv_template(template_name).sep.strip()
            ),
            image_start=tokenizer.convert_tokens_to_ids(IMAGE_START_TOKEN),
            image_end=tokenizer.convert_tokens_to_ids(IMAGE_END_TOKEN),
            image_context=tokenizer.convert_tokens_to_ids(IMAGE_CONTEXT_TOKEN),
        )


@dataclass(frozen=True, kw_only=True)
class SamplingOptions:
    """temperature 0 decodes greedily; top_k 0 keeps every token."""

    temperature: float
    top_p: float
    top_k: int
    repetition_penalty: float


@dataclass(frozen=True, kw_only=True)
class ImageOptions:
    width: int
    height: int
    num_steps: int
    cfg_scale: float
    img_cfg_scale: float
    cfg_norm: Literal["none", "global", "channel"]
    timestep_shift: float
    enable_timestep_shift: bool
    cfg_interval: tuple[float, float]
    t_eps: float
    max_images: int


@dataclass(frozen=True, kw_only=True)
class GenerationRequest:
    """One answer. image_options None answers in text, the way the model's chat does, and never starts an image."""

    prompt: str
    images: list[Image.Image]
    system_message: str
    think_mode: bool
    max_new_tokens: int
    seed: int
    sampling: SamplingOptions
    image_options: ImageOptions | None


@dataclass(frozen=True, kw_only=True)
class TextSegment:
    text: str
    token_count: int


@dataclass(frozen=True, kw_only=True)
class ImageSegment:
    # (1, 3, height, width) in [-1, 1]
    pixels: torch.Tensor


@dataclass(frozen=True, kw_only=True)
class GenerationResult:
    segments: list[TextSegment | ImageSegment]
    finish_reason: Literal["stop", "length", "image_limit"]
    prompt_tokens: int
    generated_tokens: int


class TokenSampler:
    """Picks the next token: argmax at temperature 0, else temperature, top-k and top-p sampling, with the repetition penalty over the prompt and the generated tokens."""

    def __init__(
        self,
        options: SamplingOptions,
        prompt_token_ids: torch.Tensor,
        vocabulary: int,
        seed: int,
    ) -> None:
        device = prompt_token_ids.device
        self.options = options
        self.generator = (
            torch.Generator(device).manual_seed(seed + TEXT_SAMPLING_SEED_OFFSET)
            if options.temperature > 0
            else None
        )
        if options.repetition_penalty != 1.0:
            self.seen: torch.Tensor | None = torch.zeros(
                vocabulary, dtype=torch.bool, device=device
            )
            self.seen[prompt_token_ids] = True
        else:
            self.seen = None

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        """logits (vocabulary,) to the next token as a (1,) long tensor."""
        options = self.options
        scores = logits.float()
        if self.seen is not None:
            penalized = torch.where(
                scores > 0,
                scores / options.repetition_penalty,
                scores * options.repetition_penalty,
            )
            scores = torch.where(self.seen, penalized, scores)
        else:
            pass
        if self.generator is None:
            token = torch.argmax(scores, dim=-1, keepdim=True)
        else:
            scores = scores / options.temperature
            if 0 < options.top_k < scores.shape[0]:
                kth_score = torch.topk(scores, options.top_k).values[-1]
                scores = scores.masked_fill(scores < kth_score, float("-inf"))
            else:
                pass
            probabilities = torch.softmax(scores, dim=-1)
            if options.top_p < 1.0:
                sorted_probabilities, order = torch.sort(probabilities, descending=True)
                # The most likely token always stays.
                outside = (
                    torch.cumsum(sorted_probabilities, dim=0) - sorted_probabilities
                    >= options.top_p
                )
                sorted_probabilities = sorted_probabilities.masked_fill(outside, 0.0)
                probabilities = torch.zeros_like(probabilities).scatter_(
                    0, order, sorted_probabilities / sorted_probabilities.sum()
                )
            else:
                pass
            token = torch.multinomial(probabilities, 1, generator=self.generator)
        if self.seen is not None:
            self.seen[token] = True
        else:
            pass
        return token


@dataclass(kw_only=True)
class UnconditionalCaches:
    """The text-unconditional cache (the input images only) and the image-unconditional one (nothing but the image start)."""

    text_cache: DynamicCache
    text_position: int
    image_cache: DynamicCache
    image_position: int


@dataclass(frozen=True, kw_only=True)
class PendingImage:
    """A generated image that the text-unconditional cache appends before the next image needs it."""

    embeddings: torch.Tensor
    height_positions: torch.Tensor
    width_positions: torch.Tensor


class InterleaveGenerator:
    def __init__(
        self,
        model: NEOChatModel,
        tokenizer: PreTrainedTokenizerBase,
        decoder: TokenDecoder,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.decoder = decoder
        self.tokens = SpecialTokens.from_tokenizer(tokenizer, model.template)
        model.img_context_token_id = self.tokens.image_context
        model.img_start_token_id = self.tokens.image_start
        self.merge_size = int(1 / model.downsample_ratio)
        vision_config = model.config.vision_config
        self.understanding_pixels = (vision_config.min_pixels, vision_config.max_pixels)

    def prefill(
        self, query: str, images: list[Image.Image], min_pixels: int, max_pixels: int
    ) -> tuple[DynamicCache, int, torch.Tensor, torch.Tensor]:
        """Runs the prompt through the understanding decoder; returns the cache, the last time index, the logits of the next token and the prompt token ids."""
        model = self.model
        pixel_values = []
        grids = []
        for image in images:
            image = flatten_reference_image(image)
            height_pixels, width_pixels = smart_resize(
                image.height,
                image.width,
                alignment_pixels=RESOLUTION_ALIGNMENT,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
            )
            flattened_pixels, grid = load_image_native(
                image.resize((width_pixels, height_pixels)),
                model.patch_size,
                model.downsample_ratio,
            )
            pixel_values.append(flattened_pixels)
            grids.append(grid)
            image_tokens = int(grid[0, 0] * grid[0, 1]) // self.merge_size**2
            query = query.replace(
                IMAGE_PLACEHOLDER,
                IMAGE_START_TOKEN
                + IMAGE_CONTEXT_TOKEN * image_tokens
                + IMAGE_END_TOKEN,
                1,
            )
        input_ids = self.tokenizer(query, return_tensors="pt")["input_ids"].to(
            model.device
        )
        embeddings = model.language_model.get_input_embeddings()(input_ids)
        if images:
            grid_hw = torch.cat(grids).to(model.device)
            embeddings[input_ids == self.tokens.image_context] = model.extract_feature(
                torch.cat(pixel_values).to(model.device, model.dtype),
                grid_hw=grid_hw,
                gen_model=False,
            ).to(embeddings.dtype)
        else:
            grid_hw = None
        indexes = get_thw_indexes(model, input_ids[0], grid_hw)
        cache, logits = prefill_cache(model.language_model, embeddings, indexes)
        return cache, int(indexes[0].max().item()), logits, input_ids[0]

    def query(self, system_message: str, prompt: str, think_mode: bool) -> str:
        template = get_conv_template(self.model.template)
        template.system_message = system_message
        template.append_message(template.roles[0], prompt)
        template.append_message(template.roles[1], None)
        return template.get_prompt() + ("" if think_mode else NO_THINK_PREFIX)

    @torch.no_grad()
    def generate(self, request: GenerationRequest) -> GenerationResult:
        assert request.prompt.count(IMAGE_PLACEHOLDER) == len(
            request.images
        ), "every input image needs its placeholder in the prompt"
        if request.image_options is None:
            min_pixels, max_pixels = self.understanding_pixels
        else:
            min_pixels = INTERLEAVE_MIN_PIXELS
            max_pixels = min(
                INTERLEAVE_MAX_PIXELS,
                INTERLEAVE_TOTAL_PIXELS // max(1, len(request.images)),
            )
        cache, position, logits, prompt_token_ids = self.prefill(
            self.query(request.system_message, request.prompt, request.think_mode),
            request.images,
            min_pixels,
            max_pixels,
        )
        sampler = TokenSampler(
            request.sampling,
            prompt_token_ids,
            logits.shape[0],
            request.seed,
        )
        token = sampler(logits)
        image_options = request.image_options
        stop_tokens = (
            {self.tokens.end_of_turn}
            if image_options is None
            else {self.tokens.end_of_turn, self.tokens.image_start}
        )
        image_generator = torch.Generator(self.model.device).manual_seed(request.seed)
        segments: list[TextSegment | ImageSegment] = []
        generated = 0
        image_count = 0
        unconditional: UnconditionalCaches | None = None
        pending: PendingImage | None = None
        stepper = self.decoder.open(cache, request.max_new_tokens)
        while True:
            segment_tokens: list[int] = []
            hit_limit = False
            while int(token.item()) not in stop_tokens:
                segment_tokens.append(int(token.item()))
                generated += 1
                position += 1
                token = sampler(stepper.step(token, position))
                if generated >= request.max_new_tokens:
                    hit_limit = True
                    break
                else:
                    pass
            if segment_tokens:
                segments.append(
                    TextSegment(
                        text=self.tokenizer.decode(
                            segment_tokens, skip_special_tokens=True
                        ),
                        token_count=len(segment_tokens),
                    )
                )
            else:
                pass
            if int(token.item()) == self.tokens.end_of_turn:
                finish_reason = "stop"
                break
            elif hit_limit:
                finish_reason = "length"
                break
            else:
                assert image_options is not None, "only interleaving stops at <img>"
            if image_count >= image_options.max_images:
                finish_reason = "image_limit"
                break
            else:
                image_count += 1
            position += 1
            stepper.step(token, position)
            stepper.close()
            if unconditional is None:
                unconditional = self.unconditional_caches(
                    request, min_pixels, max_pixels
                )
            else:
                pass
            unconditional.text_position = self.append_to_text_unconditional(
                unconditional, pending
            )
            pending = None
            pixels = self.denoise(
                image_options, cache, position, unconditional, image_generator
            )
            segments.append(ImageSegment(pixels=pixels))
            embeddings, height_positions, width_positions = self.read_back(
                pixels, image_options
            )
            append_tokens(
                self.model.language_model,
                cache,
                embeddings,
                self.image_indexes(position + 1, height_positions, width_positions),
                bidirectional=True,
            )
            pending = PendingImage(
                embeddings=embeddings,
                height_positions=height_positions,
                width_positions=width_positions,
            )
            stepper = self.decoder.open(cache, request.max_new_tokens - generated)
            position += 2
            token = sampler(
                stepper.step(self.token_tensor(self.tokens.image_end), position)
            )
        stepper.close()
        return GenerationResult(
            segments=segments,
            finish_reason=finish_reason,
            prompt_tokens=int(prompt_token_ids.shape[0]),
            generated_tokens=generated,
        )

    def token_tensor(self, token_id: int) -> torch.Tensor:
        return torch.tensor([token_id], dtype=torch.long, device=self.model.device)

    def image_indexes(
        self,
        time_position: int,
        height_positions: torch.Tensor,
        width_positions: torch.Tensor,
    ) -> torch.Tensor:
        return torch.stack(
            [
                torch.full_like(height_positions, time_position),
                height_positions,
                width_positions,
            ]
        )

    def unconditional_caches(
        self, request: GenerationRequest, min_pixels: int, max_pixels: int
    ) -> UnconditionalCaches:
        """The caches interleave_gen builds up front; nothing generated enters them before the first image, so building them here gives the same caches."""
        model = self.model
        text_cache, text_position, _, _ = self.prefill(
            self.query(
                model.system_message, IMAGE_PLACEHOLDER * len(request.images), True
            ),
            request.images,
            min_pixels,
            max_pixels,
        )
        image_cache, image_position, _, _ = self.prefill(
            model._build_t2i_query(
                "", append_text=IMAGE_START_TOKEN
            ),  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            [],
            min_pixels,
            max_pixels,
        )
        return UnconditionalCaches(
            text_cache=text_cache,
            text_position=text_position,
            image_cache=image_cache,
            image_position=image_position,
        )

    def append_to_text_unconditional(
        self, unconditional: UnconditionalCaches, pending: PendingImage | None
    ) -> int:
        """Appends the previous image, if any, and then the image start; returns the new last time index."""
        position = unconditional.text_position
        tokens = [self.tokens.image_start]
        if pending is not None:
            append_tokens(
                self.model.language_model,
                unconditional.text_cache,
                pending.embeddings,
                self.image_indexes(
                    position + 1, pending.height_positions, pending.width_positions
                ),
                bidirectional=True,
            )
            position += 1
            tokens.insert(0, self.tokens.image_end)
        else:
            pass
        stepper = self.decoder.open(unconditional.text_cache, len(tokens))
        for token_id in tokens:
            position += 1
            stepper.step(self.token_tensor(token_id), position)
        stepper.close()
        return position

    def denoise(
        self,
        options: ImageOptions,
        cache: DynamicCache,
        position: int,
        unconditional: UnconditionalCaches,
        image_generator: torch.Generator,
    ) -> torch.Tensor:
        """Euler sampling of one image; position is the time index of its image start token."""
        model = self.model
        model.config.t_eps = options.t_eps
        latent_patch = model.patch_size * self.merge_size
        token_rows = options.height // latent_patch
        token_columns = options.width // latent_patch
        image_tokens = token_rows * token_columns
        grid_rows = options.height // model.patch_size
        grid_columns = options.width // model.patch_size
        generation_grid = torch.tensor([[grid_rows, grid_columns]], device=model.device)
        noise_scale = model.noise_scale
        if model.noise_scale_mode in ("resolution", "dynamic", "dynamic_sqrt"):
            noise_scale = math.sqrt(
                grid_rows
                * grid_columns
                / self.merge_size**2
                / float(model.noise_scale_base_image_seq_len)
            ) * float(model.noise_scale)
            if model.noise_scale_mode == "dynamic_sqrt":
                noise_scale = math.sqrt(noise_scale)
            else:
                pass
        else:
            pass
        noise_scale = min(noise_scale, model.noise_scale_max_value)
        noise = noise_scale * torch.randn(
            (1, 3, options.height, options.width),
            device=model.device,
            dtype=model.dtype,
            generator=image_generator,
        )
        latents = model.patchify(noise, latent_patch)
        if options.cfg_scale == 1 and options.img_cfg_scale == 1:
            caches = {"conditional": cache}
        elif options.img_cfg_scale == 1:
            caches = {"conditional": cache, "text": unconditional.text_cache}
        elif options.cfg_scale == options.img_cfg_scale:
            caches = {"conditional": cache, "image": unconditional.image_cache}
        else:
            caches = {
                "conditional": cache,
                "text": unconditional.text_cache,
                "image": unconditional.image_cache,
            }
        build_indexes = (
            model._build_t2i_image_indexes
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        indexes = {
            "conditional": build_indexes(
                token_rows, token_columns, position + 1, device=model.device
            ),
            "text": build_indexes(
                token_rows,
                token_columns,
                unconditional.text_position + 1,
                device=model.device,
            ),
            "image": build_indexes(
                token_rows,
                token_columns,
                unconditional.image_position + 1,
                device=model.device,
            ),
        }
        for branch_cache in caches.values():
            prepare_flash_kv_cache(branch_cache, current_len=image_tokens, batch_size=1)
        timesteps = torch.linspace(0.0, 1.0, options.num_steps + 1, device=model.device)
        if options.enable_timestep_shift:
            timesteps = model._apply_time_schedule(
                timesteps, options.timestep_shift
            )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        else:
            pass
        timestep_values = timesteps.tolist()
        for step in range(options.num_steps):
            t = timesteps[step]
            pixels = model.unpatchify(
                latents, latent_patch, options.height, options.width
            )
            patches = model.patchify(pixels, model.patch_size, channel_first=True)
            image_embeddings = model.extract_feature(
                patches.view(grid_rows * grid_columns, -1),
                grid_hw=generation_grid,
                gen_model=True,
            ).view(1, image_tokens, -1)
            expanded_t = t.expand(image_tokens)
            timestep_embeddings = model.fm_modules["timestep_embedder"](
                expanded_t
            ).view(1, image_tokens, -1)
            if model.add_noise_scale_embedding:
                timestep_embeddings = timestep_embeddings + model.fm_modules[
                    "noise_scale_embedder"
                ](
                    torch.full_like(
                        expanded_t, noise_scale / model.noise_scale_max_value
                    )
                ).view(
                    1, image_tokens, -1
                )
            else:
                pass
            image_embeddings = image_embeddings + timestep_embeddings
            velocities = {
                name: model._t2i_predict_v(  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
                    image_embeddings,
                    indexes[name],
                    NO_ATTENTION_MASK,
                    branch_cache,
                    t,
                    latents,
                    image_token_num=image_tokens,
                    image_size=(options.width, options.height),
                )
                for name, branch_cache in caches.items()
                if name == "conditional"
                or self.uses_guidance(options, timestep_values[step])
            }
            velocity = self.guided_velocity(options, velocities, timestep_values[step])
            latents = latents + (timesteps[step + 1] - t) * velocity
        for branch_cache in caches.values():
            clear_flash_kv_cache(branch_cache)
        return model.unpatchify(latents, latent_patch, options.height, options.width)

    @staticmethod
    def uses_guidance(options: ImageOptions, t: float) -> bool:
        interval_start, interval_end = options.cfg_interval
        return interval_start < t < interval_end or interval_start == 0

    def guided_velocity(
        self,
        options: ImageOptions,
        velocities: dict[str, torch.Tensor],
        t: float,
    ) -> torch.Tensor:
        conditional = velocities["conditional"]
        use_guidance = self.uses_guidance(options, t)
        if not use_guidance or (options.cfg_scale == 1 and options.img_cfg_scale == 1):
            velocity = conditional
        elif options.img_cfg_scale == 1:
            text = velocities["text"]
            velocity = text + options.cfg_scale * (conditional - text)
        elif options.cfg_scale == options.img_cfg_scale:
            image = velocities["image"]
            velocity = image + options.cfg_scale * (conditional - image)
        else:
            text = velocities["text"]
            image = velocities["image"]
            velocity = (
                image
                + options.cfg_scale * (conditional - text)
                + options.img_cfg_scale * (text - image)
            )
        if options.cfg_scale > 1 or (options.img_cfg_scale > 1 and use_guidance):
            if options.cfg_norm == "global":
                reference_norm = torch.norm(conditional, dim=(1, 2), keepdim=True)
                guided_norm = torch.norm(velocity, dim=(1, 2), keepdim=True)
            elif options.cfg_norm == "channel":
                reference_norm = torch.norm(conditional, dim=-1, keepdim=True)
                guided_norm = torch.norm(velocity, dim=-1, keepdim=True)
            else:
                return velocity
            return velocity * (reference_norm / (guided_norm + 1e-8)).clamp(0, 1.0)
        else:
            return velocity

    def read_back(
        self, pixels: torch.Tensor, options: ImageOptions
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encodes generated pixels with the understanding tower; returns the image embeddings and their height and width positions."""
        model = self.model
        image = pixels[0].unsqueeze(0).to(model.dtype)
        unit_range = image * 0.5 + 0.5
        mean = torch.tensor(IMAGENET_MEAN, dtype=unit_range.dtype, device=image.device)
        std = torch.tensor(IMAGENET_STD, dtype=unit_range.dtype, device=image.device)
        normalized = (unit_range - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)
        channels, height_pixels, width_pixels = normalized[0].shape
        patch = model.patch_size
        flattened = (
            normalized[0]
            .view(channels, height_pixels // patch, patch, width_pixels // patch, patch)
            .permute(1, 3, 0, 2, 4)
            .reshape((height_pixels // patch) * (width_pixels // patch), -1)
        )
        grid = torch.tensor(
            [[options.height // patch, options.width // patch]], device=image.device
        )
        embeddings = model.extract_feature(
            flattened, grid_hw=grid, gen_model=False
        ).unsqueeze(0)
        width_positions, height_positions = build_abs_positions_from_grid_hw(
            grid // self.merge_size, device=image.device
        )
        return embeddings, height_positions, width_positions

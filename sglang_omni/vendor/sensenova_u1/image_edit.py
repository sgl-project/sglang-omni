# SPDX-License-Identifier: Apache-2.0
"""Reference conditioning and Euler denoising for SenseNova image editing."""

import math
from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torchvision.transforms as T
from PIL import Image
from transformers import PreTrainedTokenizerBase
from transformers.cache_utils import DynamicCache

from sglang_omni.vendor.sensenova_u1.image_edit_memory import (
    estimate_it2i_prefix_memory_bytes,
)
from sglang_omni.vendor.sensenova_u1.modeling_neo_chat import (
    NEOChatModel,
    clear_flash_kv_cache,
    prepare_flash_kv_cache,
)
from sglang_omni.vendor.sensenova_u1.modeling_neo_vit import (
    build_abs_positions_from_grid_hw,
)
from sglang_omni.vendor.sensenova_u1.modeling_qwen3 import create_block_causal_mask
from sglang_omni.vendor.sensenova_u1.utils import SYSTEM_MESSAGE_FOR_GEN

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(kw_only=True)
class ImagePrefix:
    cache: DynamicCache
    image_indexes: torch.Tensor
    token_lengths: torch.Tensor


def load_image_native(
    image: Image.Image,
    patch_size: int,
    downsample_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize and pack a reference already resized by the input stage."""
    image_factor = int(patch_size / downsample_ratio)
    assert image.width % image_factor == 0 and image.height % image_factor == 0
    transform = T.Compose(
        [
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    pixel_values = transform(image).to(torch.float32)
    channel_count, height_pixels, width_pixels = pixel_values.shape
    grid_rows = height_pixels // patch_size
    grid_columns = width_pixels // patch_size
    flattened_pixels = (
        pixel_values.view(
            channel_count, grid_rows, patch_size, grid_columns, patch_size
        )
        .permute(1, 3, 0, 2, 4)
        .reshape(grid_rows * grid_columns, channel_count * patch_size**2)
    )
    grid_shape = torch.tensor([[grid_rows, grid_columns]], device=pixel_values.device)
    return flattened_pixels, grid_shape


def it2i_guidance_branch_count(cfg_scale: float, img_cfg_scale: float) -> int:
    """Count the model passes each editing step runs for its guidance."""
    if cfg_scale == 1 and img_cfg_scale == 1:
        return 1
    elif img_cfg_scale == 1 or cfg_scale == img_cfg_scale:
        return 2
    else:
        return 3


def build_it2i_queries(
    model: NEOChatModel,
    prompt: str,
    reference_sizes: list[tuple[int, int]],
    cfg_scale: float,
    img_cfg_scale: float,
    negative_prompt: str | None = None,
) -> list[str]:
    image_placeholders = prompt.count("<image>")
    if len(reference_sizes) > image_placeholders:
        if image_placeholders == 0 and len(reference_sizes) > 1:
            prompt = (
                "".join(
                    f"Image-{index + 1}:<image>\n"
                    for index in range(len(reference_sizes))
                )
                + prompt
            )
        else:
            prompt = "<image>\n" * (len(reference_sizes) - image_placeholders) + prompt
    else:
        pass
    queries = [
        model._build_t2i_query(
            prompt,
            system_message=SYSTEM_MESSAGE_FOR_GEN,
            append_text="<think>\n\n</think>\n\n<img>",
        )
    ]
    negative_text = negative_prompt or ""
    image_negative_text = "<image>" * len(reference_sizes)
    if negative_text:
        image_negative_text += "\n" + negative_text
    else:
        pass
    image_only_query = model._build_t2i_query(image_negative_text, append_text="<img>")
    unconditioned_query = model._build_t2i_query(negative_text, append_text="<img>")
    branch_count = it2i_guidance_branch_count(cfg_scale, img_cfg_scale)
    if branch_count == 1:
        pass
    elif branch_count == 2 and img_cfg_scale == 1:
        queries.append(image_only_query)
    elif branch_count == 2:
        queries.append(unconditioned_query)
    else:
        queries.extend([image_only_query, unconditioned_query])
    for width_pixels, height_pixels in reference_sizes:
        image_token_count = int(
            (height_pixels // model.patch_size)
            * (width_pixels // model.patch_size)
            * model.downsample_ratio**2
        )
        image_tokens = "<img>" + "<IMG_CONTEXT>" * image_token_count + "</img>"
        queries = [query.replace("<image>", image_tokens, 1) for query in queries]
    return queries


def build_it2i_inputs(
    model: NEOChatModel,
    input_ids: torch.Tensor,
    reference_embeddings: torch.Tensor | None = None,
    grid_hw: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    input_ids = input_ids.to(model.device)

    indexes = get_thw_indexes(model, input_ids[0], grid_hw)

    attention_mask = {"full_attention": create_block_causal_mask(indexes[0])}

    input_embeds = model.language_model.get_input_embeddings()(input_ids)
    batch_size, token_count, embedding_dimension = input_embeds.shape
    if reference_embeddings is not None:
        input_embeds = input_embeds.reshape(
            batch_size * token_count, embedding_dimension
        )
        input_ids = input_ids.reshape(batch_size * token_count)
        selected = input_ids == model.img_context_token_id
        assert selected.sum() != 0
        input_embeds[selected] = reference_embeddings.reshape(
            -1, embedding_dimension
        ).to(input_embeds.device)
        input_embeds = input_embeds.reshape(
            batch_size, token_count, embedding_dimension
        )
    else:
        pass

    return input_embeds, indexes, attention_mask


def get_thw_indexes(
    model: NEOChatModel, input_ids: torch.Tensor, grid_hw: torch.Tensor | None = None
) -> torch.Tensor:
    img_start_shift = torch.cat(
        [
            torch.zeros(1, dtype=torch.long).to(input_ids.device),
            (input_ids == model.img_start_token_id).long(),
        ],
        dim=0,
    )[:-1]
    not_img_token = (input_ids != model.img_context_token_id).long()
    t_indexes = (img_start_shift + not_img_token).cumsum(0) - 1
    h_indexes = torch.zeros_like(t_indexes).to(t_indexes.device)
    w_indexes = torch.zeros_like(t_indexes).to(t_indexes.device)

    if grid_hw is not None:
        selected = input_ids == model.img_context_token_id
        if selected.long().sum() > 0:
            abs_pos_w, abs_pos_h = build_abs_positions_from_grid_hw(
                grid_hw // int(1 / model.downsample_ratio), device=t_indexes.device
            )
            h_indexes[selected] = abs_pos_h.to(t_indexes.device, t_indexes.dtype)
            w_indexes[selected] = abs_pos_w.to(t_indexes.device, t_indexes.dtype)
        else:
            pass
    else:
        pass
    return torch.stack([t_indexes, h_indexes, w_indexes], dim=0)


@torch.no_grad()
def it2i_generate(
    model: NEOChatModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    images: list[Image.Image],
    *,
    image_size: tuple[int, int],
    num_steps: int,
    steps: Iterable[int],
    cfg_scale: float,
    img_cfg_scale: float,
    seed: int,
    timestep_shift: float,
    t_eps: float,
    memory_budget_bytes: int,
    negative_prompt: str | None = None,
) -> torch.Tensor:
    model.config.t_eps = t_eps
    model.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    model.img_start_token_id = tokenizer.convert_tokens_to_ids("<img>")
    reference_sizes_pixels = [image.size for image in images]
    queries = build_it2i_queries(
        model, prompt, reference_sizes_pixels, cfg_scale, img_cfg_scale, negative_prompt
    )
    query_input_ids = [
        tokenizer(query, return_tensors="pt")["input_ids"] for query in queries
    ]
    required_memory_bytes = estimate_it2i_prefix_memory_bytes(
        model,
        [input_ids.shape[1] for input_ids in query_input_ids],
        image_size,
        reference_sizes_pixels,
    )
    if required_memory_bytes > memory_budget_bytes:
        raise ValueError(
            f"SenseNova editing prefix requires an estimated {required_memory_bytes} bytes, "
            f"exceeding the available budget of {memory_budget_bytes} bytes; "
            "reduce reference image area, prompt length or output size"
        )
    else:
        pass
    reference_patches: list[torch.Tensor] = []
    reference_grids: list[torch.Tensor] = []
    for image in images:
        image_patches, image_grid = load_image_native(
            image, model.patch_size, model.downsample_ratio
        )
        reference_patches.append(
            image_patches.to(
                device=model.device, dtype=next(model.vision_model.parameters()).dtype
            )
        )
        reference_grids.append(image_grid.to(model.device))
    pixel_values = torch.cat(reference_patches)
    grid_shape = torch.cat(reference_grids)
    image_patch_size = model.patch_size * int(1 / model.downsample_ratio)
    reference_embeddings = model.extract_feature(
        pixel_values, grid_hw=grid_shape, gen_model=False
    )
    prefixes: list[ImagePrefix] = []
    for query, input_ids in zip(queries, query_input_ids):
        has_references = "<IMG_CONTEXT>" in query
        input_embeddings, indexes, attention_mask = build_it2i_inputs(
            model,
            input_ids,
            reference_embeddings if has_references else None,
            grid_shape if has_references else None,
        )
        prefix_output = model.language_model.model(
            inputs_embeds=input_embeddings,
            indexes=indexes,
            attention_mask=attention_mask,
            use_cache=True,
        )
        cache = prefix_output.past_key_values
        prefixes.append(
            ImagePrefix(
                cache=cache,
                image_indexes=model._build_t2i_image_indexes(
                    image_size[1] // image_patch_size,
                    image_size[0] // image_patch_size,
                    indexes[0].max() + 1,
                    device=input_embeddings.device,
                ),
                token_lengths=torch.tensor(
                    [cache.get_seq_length()], dtype=torch.long, device=model.device
                ),
            )
        )
    del reference_patches, reference_grids, image_patches, image_grid
    del pixel_values, grid_shape, input_embeddings, indexes, attention_mask
    del prefix_output, reference_embeddings
    batch_size = 1
    # The latent is subtracted from the flow-matching head output, which a spanned
    # backbone keeps on its last device rather than on the first cache layer's.
    device = next(model.fm_modules["fm_head"].parameters()).device
    dtype = prefixes[0].cache.layers[0].keys.dtype
    image_token_rows = image_size[1] // image_patch_size
    image_token_columns = image_size[0] // image_patch_size
    image_token_count = image_token_rows * image_token_columns
    attention_masks: list[dict[str, torch.Tensor | None]] = []
    try:
        for prefix in prefixes:
            prepare_flash_kv_cache(
                prefix.cache,
                current_len=image_token_count,
                batch_size=batch_size,
                prefix_lengths=prefix.token_lengths,
            )
            attention_masks.append({"full_attention": None})

        grid_rows = image_size[1] // model.patch_size
        grid_columns = image_size[0] // model.patch_size
        grid_shape = torch.tensor(
            [[grid_rows, grid_columns]] * batch_size, device=device
        )
        noise_scale = model.noise_scale
        if model.noise_scale_mode in ("resolution", "dynamic", "dynamic_sqrt"):
            resolution_scale = math.sqrt(
                image_token_count / float(model.noise_scale_base_image_seq_len)
            )
            noise_scale *= resolution_scale
            if model.noise_scale_mode == "dynamic_sqrt":
                noise_scale = math.sqrt(noise_scale)
            else:
                pass
        else:
            pass
        noise_scale = min(noise_scale, model.noise_scale_max_value)
        image_prediction = noise_scale * model.sample_image_noise(
            (batch_size, 3, image_size[1], image_size[0]),
            device=device,
            dtype=dtype,
            seed=seed,
        )
        timesteps = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
        timesteps = model._apply_time_schedule(timesteps, timestep_shift)

        for step_index in steps:
            timestep = timesteps[step_index]
            image_latents = model.patchify(image_prediction, image_patch_size)
            image_patches = model.patchify(
                image_prediction, model.patch_size, channel_first=True
            )
            image_embeddings = model.extract_feature(
                image_patches.view(batch_size * grid_rows * grid_columns, -1),
                gen_model=True,
                grid_hw=grid_shape,
            ).view(batch_size, image_token_count, -1)
            expanded_timestep = timestep.expand(batch_size * image_token_count)
            timestep_embeddings = model.fm_modules["timestep_embedder"](
                expanded_timestep
            ).view(batch_size, image_token_count, -1)
            if model.add_noise_scale_embedding:
                noise_scale_tensor = torch.full_like(
                    expanded_timestep, noise_scale / model.noise_scale_max_value
                )
                timestep_embeddings += model.fm_modules["noise_scale_embedder"](
                    noise_scale_tensor
                ).view(batch_size, image_token_count, -1)
            else:
                pass
            image_embeddings = image_embeddings + timestep_embeddings
            predicted_velocities = [
                model._t2i_predict_v(
                    image_embeddings,
                    prefix.image_indexes,
                    attention_mask,
                    prefix.cache,
                    timestep,
                    image_latents,
                    image_token_num=image_token_count,
                    image_size=image_size,
                )
                for prefix, attention_mask in zip(prefixes, attention_masks)
            ]
            if len(predicted_velocities) == 1:
                predicted_velocity = predicted_velocities[0]
            elif len(predicted_velocities) == 2:
                conditioned, baseline_velocity = predicted_velocities
                predicted_velocity = baseline_velocity + cfg_scale * (
                    conditioned - baseline_velocity
                )
            else:
                conditioned, image_conditioned, unconditioned = predicted_velocities
                predicted_velocity = (
                    unconditioned
                    + cfg_scale * (conditioned - image_conditioned)
                    + img_cfg_scale * (image_conditioned - unconditioned)
                )
            image_latents = (
                image_latents
                + (timesteps[step_index + 1] - timestep) * predicted_velocity
            )
            image_prediction = model.unpatchify(
                image_latents, image_patch_size, image_size[1], image_size[0]
            )
        return image_prediction
    finally:
        for prefix in prefixes:
            clear_flash_kv_cache(prefix.cache)

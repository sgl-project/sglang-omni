# SPDX-License-Identifier: Apache-2.0
"""Request parsing, sampling, decoding and the cache bookkeeping of SenseNova-U1 interleaving."""

from __future__ import annotations

import pytest
import torch
from transformers.cache_utils import DynamicCache

from sglang_omni.models.sensenova_u1.interleave import decode
from sglang_omni.models.sensenova_u1.interleave.decode import (
    EagerDecoder,
    EagerSession,
    GraphDecoder,
    append_tokens,
    fuse_weights,
    prefill_cache,
)
from sglang_omni.models.sensenova_u1.interleave.generation import (
    GenerationRequest,
    ImageOptions,
    ImageSegment,
    InterleaveGenerator,
    SamplingOptions,
    TextSegment,
    TokenSampler,
)
from sglang_omni.models.sensenova_u1.interleave.stage import decode_image
from sglang_omni.models.sensenova_u1.interleave.umm import (
    INTERLEAVE_SYSTEM_MESSAGE,
    phase_input,
    user_prompt,
)
from sglang_omni.pipeline.umm import UMMRequestError
from sglang_omni.proto import OmniRequest
from sglang_omni.vendor.sensenova_u1.configuration_neo_chat import NEOChatConfig
from sglang_omni.vendor.sensenova_u1.modeling_neo_chat import NEOChatModel
from sglang_omni.vendor.sensenova_u1.modeling_qwen3 import create_block_causal_mask
from tests.unit_test.fixtures.sensenova import (
    tiny_sensenova_model,
    tiny_sensenova_tokenizer,
)

IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
GREEDY = SamplingOptions(temperature=0.0, top_p=1.0, top_k=0, repetition_penalty=1.0)


@pytest.mark.parametrize(
    ("parts", "expected_prompt"),
    [
        (
            [{"type": "text", "text": "Q: "}, IMAGE, {"type": "text", "text": "A?"}],
            "Q: <image>\nA?",
        ),
        (
            [IMAGE, IMAGE, {"type": "text", "text": "Compare."}],
            "<image>\n<image>\nCompare.",
        ),
        (
            [{"type": "text", "text": "Before <image> after <image>."}, IMAGE, IMAGE],
            "Before <image> after <image>.",
        ),
    ],
)
def test_user_content_renders_like_the_chat_template_or_fills_placeholders(
    parts: list[dict[str, object]], expected_prompt: str
) -> None:
    prompt, images = user_prompt(parts)
    assert prompt == expected_prompt
    assert (
        images == [IMAGE["image_url"]["url"]] * 2
        if len(images) == 2
        else len(images) == 1
    )


def test_placeholders_must_match_the_images() -> None:
    with pytest.raises(UMMRequestError, match="2 image placeholders for 1 images"):
        user_prompt([{"type": "text", "text": "<image><image>"}, IMAGE])


def phase_request(params: dict[str, object], modalities: list[str]) -> OmniRequest:
    return OmniRequest(
        inputs=None, params=params, metadata={"output_modalities": modalities}
    )


def test_phase_input_selects_text_answers_or_interleaving() -> None:
    messages = [{"role": "user", "content": [IMAGE, {"type": "text", "text": "Why?"}]}]
    answer = phase_input(phase_request({}, ["text"]), messages)
    assert answer["image"] is None
    assert answer["system_message"] == ""
    assert answer["sampling"]["temperature"] == 0.0

    interleaved = phase_input(
        phase_request(
            {
                "max_new_tokens": 64,
                "seed": 7,
                "temperature": 0.6,
                "top_k": -1,
                "stage_params": {
                    "interleave": {"image_size": [1024, 512], "think_mode": False}
                },
            },
            ["text", "image"],
        ),
        messages,
    )
    assert interleaved["system_message"] == INTERLEAVE_SYSTEM_MESSAGE
    assert interleaved["image"] is not None and interleaved["image"]["image_size"] == [
        1024,
        512,
    ]
    assert (
        interleaved["max_new_tokens"],
        interleaved["seed"],
        interleaved["think_mode"],
    ) == (64, 7, False)
    assert interleaved["sampling"]["top_k"] == 0

    custom = phase_input(
        phase_request({}, ["text", "image"]),
        [{"role": "system", "content": "Be brief."}, *messages],
    )
    assert custom["system_message"] == "Be brief."


@pytest.mark.parametrize(
    "params",
    [
        {"min_p": 0.1},
        {"stop": ["\n"]},
        {"stage_params": {"interleave": {"image_size": [100, 100]}}},
        {"stage_params": {"interleave": {"image_size": [2080, 2048]}}},
        {"seed": 1 << 63},
        {"stage_params": {"interleave": {"unknown": 1}}},
        {"temperature": -1.0},
        {"repetition_penalty": float("nan")},
    ],
)
def test_phase_input_rejects_what_the_loop_cannot_honor(
    params: dict[str, object]
) -> None:
    with pytest.raises(UMMRequestError):
        phase_input(
            phase_request(params, ["text", "image"]),
            [{"role": "user", "content": "Hi"}],
        )


def test_corrupt_input_image_is_a_client_error() -> None:
    with pytest.raises(UMMRequestError, match="input image is not a decodable"):
        decode_image("data:image/png;base64,AAAA")


def test_token_sampler_greedy_top_k_top_p_and_repetition_penalty() -> None:
    logits = torch.tensor([0.5, 3.0, 2.9, -1.0])
    prompt = torch.tensor([0, 3])
    assert TokenSampler(GREEDY, prompt, 4, seed=0)(logits).tolist() == [1]
    top_one = SamplingOptions(
        temperature=1.0, top_p=1.0, top_k=1, repetition_penalty=1.0
    )
    assert all(
        TokenSampler(top_one, prompt, 4, seed=seed)(logits).tolist() == [1]
        for seed in range(8)
    )
    nucleus = SamplingOptions(
        temperature=1.0, top_p=0.01, top_k=0, repetition_penalty=1.0
    )
    assert all(
        TokenSampler(nucleus, prompt, 4, seed=seed)(logits).tolist() == [1]
        for seed in range(8)
    )
    # A repeated token loses its lead once it has been generated.
    penalized = TokenSampler(
        SamplingOptions(temperature=0.0, top_p=1.0, top_k=0, repetition_penalty=1.2),
        prompt,
        4,
        seed=0,
    )
    assert penalized(logits).tolist() == [1]
    assert penalized(logits).tolist() == [2]
    sampling = SamplingOptions(
        temperature=1.0, top_p=0.9, top_k=3, repetition_penalty=1.0
    )
    first = [int(TokenSampler(sampling, prompt, 4, seed=5)(logits)) for _ in range(4)]
    second = [int(TokenSampler(sampling, prompt, 4, seed=5)(logits)) for _ in range(4)]
    assert first == second


def masked_block_reference(
    model: NEOChatModel,
    cache: DynamicCache,
    embeddings: torch.Tensor,
    end_embedding: torch.Tensor,
    time_position: int,
    height_positions: torch.Tensor,
    width_positions: torch.Tensor,
) -> torch.Tensor:
    """The vendored forward over the image block and </img> with the block mask interleave_gen builds."""
    image_tokens = embeddings.shape[1]
    past = cache.get_seq_length()
    mask = torch.zeros(1, 1, image_tokens + 1, past + image_tokens + 1)
    mask[0, 0, :image_tokens, past + image_tokens] = float("-inf")
    indexes = torch.stack(
        [
            torch.tensor([time_position] * image_tokens + [time_position + 1]),
            torch.cat([height_positions, torch.zeros(1, dtype=torch.long)]),
            torch.cat([width_positions, torch.zeros(1, dtype=torch.long)]),
        ]
    )
    output = model.language_model(
        inputs_embeds=torch.cat([embeddings, end_embedding], dim=1),
        indexes=indexes,
        attention_mask={"full_attention": mask},
        past_key_values=cache,
        use_cache=True,
    )
    return output.logits[0, -1]


def prefix_cache(model: NEOChatModel, length: int) -> DynamicCache:
    output = model.language_model(
        input_ids=torch.arange(length, device=model.device).remainder(
            model.language_model.config.vocab_size
        )[None],
        use_cache=True,
    )
    return output.past_key_values


@torch.no_grad()
def test_flash_image_block_matches_the_masked_forward() -> None:
    """Appending the image block without a mask and then </img> as a decode step equals the masked forward."""
    model = tiny_sensenova_model(num_hidden_layers=2)
    hidden = model.language_model.config.hidden_size
    embeddings = torch.randn(1, 4, hidden, generator=torch.Generator().manual_seed(1))
    end_id = torch.tensor([3])
    end_embedding = model.language_model.get_input_embeddings()(end_id)[None]
    heights = torch.tensor([0, 0, 1, 1])
    widths = torch.tensor([0, 1, 0, 1])
    model.language_model.model.current_index = -1
    reference_cache = prefix_cache(model, 6)
    expected = masked_block_reference(
        model, reference_cache, embeddings, end_embedding, 6, heights, widths
    )
    model.language_model.model.current_index = -1
    cache = prefix_cache(model, 6)
    append_tokens(
        model.language_model,
        cache,
        embeddings,
        torch.stack([torch.full_like(heights, 6), heights, widths]),
        bidirectional=True,
    )
    actual = EagerSession(model.language_model, cache).step(end_id, 7)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    for layer, reference_layer in zip(
        cache.layers, reference_cache.layers, strict=True
    ):
        torch.testing.assert_close(
            layer.keys, reference_layer.keys, atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            layer.values, reference_layer.values, atol=1e-5, rtol=1e-5
        )


@torch.no_grad()
def test_piecewise_prefill_matches_the_block_causal_forward() -> None:
    """Text runs appended causally and image blocks bidirectionally equal one forward under the block-causal mask."""
    model = tiny_sensenova_model(num_hidden_layers=2)
    hidden = model.language_model.config.hidden_size
    # Two text tokens, a four-token image block (one time index), three text tokens.
    time_positions = torch.tensor([0, 1, 2, 2, 2, 2, 3, 4, 5])
    heights = torch.tensor([0, 0, 0, 0, 1, 1, 0, 0, 0])
    widths = torch.tensor([0, 0, 0, 1, 0, 1, 0, 0, 0])
    indexes = torch.stack([time_positions, heights, widths])
    embeddings = torch.randn(1, 9, hidden, generator=torch.Generator().manual_seed(3))
    reference = model.language_model(
        inputs_embeds=embeddings,
        indexes=indexes,
        attention_mask={"full_attention": create_block_causal_mask(time_positions)},
        use_cache=True,
    )
    cache, logits = prefill_cache(model.language_model, embeddings, indexes)
    torch.testing.assert_close(logits, reference.logits[0, -1], atol=1e-5, rtol=1e-5)
    for layer, reference_layer in zip(
        cache.layers, reference.past_key_values.layers, strict=True
    ):
        torch.testing.assert_close(
            layer.keys, reference_layer.keys, atol=1e-5, rtol=1e-5
        )


class ScriptedSampler:
    """Emits the given token ids in order, then the end of turn."""

    def __init__(self, token_ids: list[int], end_of_turn: int) -> None:
        self.token_ids = token_ids
        self.end_of_turn = end_of_turn

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        token_id = self.token_ids.pop(0) if self.token_ids else self.end_of_turn
        return torch.tensor([token_id])


@torch.no_grad()
def test_interleave_loop_keeps_both_caches_in_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two images: the conditional cache gains each image at once, the text-unconditional cache before the next image needs it."""
    model = tiny_sensenova_model(num_hidden_layers=1)
    tokenizer = tiny_sensenova_tokenizer()
    generator = InterleaveGenerator(
        model, tokenizer, EagerDecoder(model.language_model)
    )
    tokens = generator.tokens
    script = [5, tokens.image_start, 6, 7, tokens.image_start, 8]
    monkeypatch.setattr(
        "sglang_omni.models.sensenova_u1.interleave.generation.TokenSampler",
        lambda options, prompt, vocabulary, seed: ScriptedSampler(
            list(script), tokens.end_of_turn
        ),
    )
    seen: list[tuple[int, int]] = []
    denoise = generator.denoise

    def recording_denoise(
        options, cache, position, unconditional, image_generator
    ):  # noqa: ANN001, ANN202
        seen.append((cache.get_seq_length(), unconditional.text_cache.get_seq_length()))
        return denoise(options, cache, position, unconditional, image_generator)

    monkeypatch.setattr(generator, "denoise", recording_denoise)
    options = ImageOptions(
        width=32,
        height=32,
        num_steps=2,
        cfg_scale=4.0,
        img_cfg_scale=1.0,
        cfg_norm="none",
        timestep_shift=3.0,
        enable_timestep_shift=True,
        cfg_interval=(0.0, 1.0),
        t_eps=0.02,
        max_images=4,
    )
    result = generator.generate(
        GenerationRequest(
            prompt="draw",
            images=[],
            system_message="",
            think_mode=True,
            max_new_tokens=32,
            seed=0,
            sampling=GREEDY,
            image_options=options,
        )
    )
    kinds = [type(segment) for segment in result.segments]
    assert kinds == [TextSegment, ImageSegment, TextSegment, ImageSegment, TextSegment]
    assert result.finish_reason == "stop" and result.generated_tokens == 4
    assert result.segments[1].pixels.shape == (1, 3, 32, 32)
    image_tokens = 1
    conditional_first, text_first = seen[0]
    conditional_second, text_second = seen[1]
    # Between the images: </img>, two text tokens and <img> follow the image block in the conditional cache.
    assert conditional_second == conditional_first + image_tokens + 1 + 2 + 1
    # The text-unconditional cache holds no text: the previous image block, </img> and <img>.
    assert text_second == text_first + image_tokens + 2


def kernel_sized_model() -> NEOChatModel:
    """A random model whose shapes the Triton decode kernels accept."""
    torch.manual_seed(0)
    config = NEOChatConfig(
        vision_config={
            "hidden_size": 32,
            "llm_hidden_size": 256,
            "patch_size": 16,
            "max_position_embeddings_vision": 64,
        },
        llm_config={
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": 512,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "max_position_embeddings": 4096,
            "max_position_embeddings_hw": 64,
        },
        template="neo1_0",
        use_pixel_head=False,
        fm_head_layers=2,
        concat_time_token_num=0,
        noise_scale=1.0,
        noise_scale_mode="constant",
        noise_scale_base_image_seq_len=1,
        add_noise_scale_embedding=True,
        noise_scale_max_value=10.0,
    )
    return NEOChatModel(config).eval().to("cuda", torch.bfloat16)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_graph_decoder_matches_the_eager_forward_across_growth_and_buckets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Teacher-forced decoding through buffer growth and a switch to the larger graph bucket."""
    monkeypatch.setattr(decode, "KV_GROWTH_TOKENS", 16)
    small, large = decode.GRAPH_BUCKETS
    monkeypatch.setattr(decode, "GRAPH_BUCKETS", ((64, small[1]), (512, large[1])))
    model = kernel_sized_model()
    language_model = model.language_model
    model.language_model.model.current_index = -1
    eager_cache = prefix_cache(model, 40)
    graph_cache = DynamicCache()
    for layer in eager_cache.layers:
        graph_cache.update(
            layer.keys.clone(), layer.values.clone(), len(graph_cache.layers)
        )
    eager = EagerSession(language_model, eager_cache)
    graph = GraphDecoder(fuse_weights(language_model, max_positions=512)).open(
        graph_cache, 8
    )
    tokens = torch.randint(
        0, 512, (60,), generator=torch.Generator().manual_seed(2)
    ).cuda()
    for offset, token in enumerate(tokens):
        position = 40 + offset
        expected = eager.step(token.view(1), position).float()
        actual = graph.step(token.view(1), position).float()
        torch.testing.assert_close(actual, expected, atol=0.05, rtol=0.05)
    assert graph.bucket.max_keys == 512
    graph.close()
    assert graph_cache.get_seq_length() == eager_cache.get_seq_length() == 100
    for layer, eager_layer in zip(graph_cache.layers, eager_cache.layers, strict=True):
        torch.testing.assert_close(layer.keys, eager_layer.keys, atol=0.05, rtol=0.05)

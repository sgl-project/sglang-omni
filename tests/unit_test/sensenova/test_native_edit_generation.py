"""Exercise reference conditioning and prefix memory admission on CPU."""

import inspect
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("sglang")

import torch
from PIL import Image
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages import base as stage_base
from tqdm.auto import tqdm
from transformers import PreTrainedTokenizerFast
from transformers.cache_utils import DynamicCache

from sglang_omni.models.sensenova_u1.native.generation import SenseNovaU1GenerationStage
from sglang_omni.models.sensenova_u1.native.sampling import SenseNovaU1SamplingParams
from sglang_omni.native_generation import cancellation
from sglang_omni.vendor.sensenova_u1 import image_edit
from sglang_omni.vendor.sensenova_u1.image_edit import build_it2i_queries, it2i_generate
from sglang_omni.vendor.sensenova_u1.image_edit_memory import (
    estimate_it2i_prefix_memory_bytes,
)
from sglang_omni.vendor.sensenova_u1.modeling_neo_chat import (
    NEOChatModel,
    prepare_flash_kv_cache,
)
from tests.unit_test.fixtures.sensenova import (
    mock_cpu_device_memory,
    tiny_sensenova_config,
    tiny_sensenova_model,
    tiny_sensenova_tokenizer,
    torch_fused_op_backend,
)


@pytest.fixture(autouse=True)
def cpu_fused_ops() -> Iterator[None]:
    with torch_fused_op_backend():
        yield


@pytest.fixture
def edit_model_and_tokenizer() -> tuple[NEOChatModel, PreTrainedTokenizerFast]:
    return tiny_sensenova_model(), tiny_sensenova_tokenizer()


@pytest.mark.parametrize(
    "cfg_scale,img_cfg_scale", [(1.0, 1.0), (4.0, 1.0), (2.0, 2.0), (4.0, 1.5)]
)
def test_edit_denoising_uses_references_and_is_repeatable(
    edit_model_and_tokenizer: tuple[NEOChatModel, PreTrainedTokenizerFast],
    cfg_scale: float,
    img_cfg_scale: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, tokenizer = edit_model_and_tokenizer
    extract_feature = Mock(wraps=model.extract_feature)
    monkeypatch.setattr(model, "extract_feature", extract_feature)
    timestep_forward = Mock(wraps=model.fm_modules["timestep_embedder"].forward)
    noise_forward = Mock(wraps=model.fm_modules["noise_scale_embedder"].forward)
    monkeypatch.setattr(
        model.fm_modules["timestep_embedder"], "forward", timestep_forward
    )
    monkeypatch.setattr(
        model.fm_modules["noise_scale_embedder"], "forward", noise_forward
    )
    references = [Image.new("RGB", (32, 32), color) for color in ["red", "blue"]]
    parameters = dict(
        image_size=(64, 64),
        num_steps=2,
        steps=range(2),
        cfg_scale=cfg_scale,
        img_cfg_scale=img_cfg_scale,
        seed=7,
        timestep_shift=3.0,
        t_eps=0.02,
        memory_budget_bytes=1024**3,
    )
    first = it2i_generate(model, tokenizer, "edit", references, **parameters)
    repeated = it2i_generate(model, tokenizer, "edit", references, **parameters)
    changed = it2i_generate(
        model, tokenizer, "edit", list(reversed(references)), **parameters
    )
    assert first.shape == (1, 3, 64, 64)
    # note (Wes): Native CUDA embeds four image tokens per step, rather than broadcasting a precomputed embedding.
    expected_steps = [0.0, 0.25] * 3
    assert timestep_forward.call_count == len(expected_steps)
    assert noise_forward.call_count == len(expected_steps)
    for call, timestep in zip(timestep_forward.call_args_list, expected_steps):
        torch.testing.assert_close(call.args[0], torch.full((4,), timestep))
    for call in noise_forward.call_args_list:
        torch.testing.assert_close(call.args[0], torch.full((4,), 0.1))
    assert torch.isfinite(first).all()
    assert torch.equal(first, repeated)
    assert not torch.equal(first, changed)
    changed_guidance = it2i_generate(
        model,
        tokenizer,
        "edit",
        references,
        **(parameters | {"img_cfg_scale": img_cfg_scale + 0.5}),
    )
    assert not torch.equal(first, changed_guidance)
    reference_encoding_calls = [
        call
        for call in extract_feature.call_args_list
        if call.kwargs["gen_model"] is False
    ]
    assert len(reference_encoding_calls) == 4


@pytest.mark.parametrize(
    "is_edit,cfg_scale,img_cfg_scale",
    [
        (False, 1.0, 1.0),
        (False, 4.0, 1.0),
        (True, 1.0, 1.0),
        (True, 4.0, 1.0),
        (True, 2.0, 2.0),
        (True, 4.0, 1.5),
    ],
)
def test_negative_prompt_changes_guided_generation_only(
    edit_model_and_tokenizer: tuple[NEOChatModel, PreTrainedTokenizerFast],
    monkeypatch: pytest.MonkeyPatch,
    is_edit: bool,
    cfg_scale: float,
    img_cfg_scale: float,
) -> None:
    model, tokenizer = edit_model_and_tokenizer
    monkeypatch.setattr(
        stage_base,
        "get_global_server_args",
        lambda: SimpleNamespace(comfyui_mode=False),
    )
    mock_cpu_device_memory(monkeypatch)
    stage = SenseNovaU1GenerationStage(model, tokenizer)

    def generate(negative_prompt: str | None) -> torch.Tensor:
        sampling = SenseNovaU1SamplingParams(
            prompt="edit",
            negative_prompt=negative_prompt,
            image_path="reference.png" if is_edit else None,
            width=64,
            height=64,
            guidance_scale=cfg_scale,
            img_cfg_scale=img_cfg_scale,
            num_inference_steps=2,
            seed=7,
            generator_device="cpu",
            enable_cache_dit=False,
        )
        request = Req(sampling_params=sampling)
        sampling.apply_request_extra(request)
        if is_edit:
            request.condition_image = [Image.new("RGB", (32, 32), "red")]
        else:
            pass
        return stage.forward(request, None).output[0]

    baseline = generate(None)
    torch.testing.assert_close(baseline, generate(""), rtol=0, atol=0)
    guided = generate("watermark blurry")
    assert torch.isfinite(guided).all()
    if cfg_scale == 1 and img_cfg_scale == 1:
        torch.testing.assert_close(baseline, guided, rtol=0, atol=0)
    else:
        assert not torch.equal(baseline, guided)


@pytest.mark.parametrize(
    "cfg_scale,img_cfg_scale,negative_reference_counts",
    [(4.0, 1.0, [2]), (2.0, 2.0, [0]), (4.0, 1.5, [2, 0])],
)
def test_edit_negative_branches_keep_expected_references(
    edit_model_and_tokenizer: tuple[NEOChatModel, PreTrainedTokenizerFast],
    cfg_scale: float,
    img_cfg_scale: float,
    negative_reference_counts: list[int],
) -> None:
    model, _ = edit_model_and_tokenizer
    queries = build_it2i_queries(
        model, "edit", [(32, 32)] * 2, cfg_scale, img_cfg_scale, "watermark"
    )
    assert "watermark" not in queries[0]
    assert queries[0].count("<IMG_CONTEXT>") == 2
    assert len(queries) == 1 + len(negative_reference_counts)
    for query, reference_count in zip(
        queries[1:], negative_reference_counts, strict=True
    ):
        assert "watermark" in query
        assert query.count("<IMG_CONTEXT>") == reference_count


@pytest.mark.parametrize("budget_offset_bytes", [-1, 0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_edit_prefix_memory_budget_boundary(
    edit_model_and_tokenizer: tuple[NEOChatModel, PreTrainedTokenizerFast],
    monkeypatch: pytest.MonkeyPatch,
    budget_offset_bytes: int,
    dtype: torch.dtype,
) -> None:
    model, tokenizer = edit_model_and_tokenizer
    model.to(dtype=dtype)
    references = [Image.new("RGB", (32, 32), "red")]
    queries = build_it2i_queries(model, "edit", [(32, 32)], 4.0, 1.0)
    required_memory_bytes = estimate_it2i_prefix_memory_bytes(
        model,
        [len(tokenizer.encode(query)) for query in queries],
        (64, 64),
        [(32, 32)],
    )
    normalize = Mock(wraps=image_edit.load_image_native)
    encode = Mock(wraps=model.extract_feature)
    prefill = Mock(wraps=model.language_model.model.forward)
    monkeypatch.setattr(image_edit, "load_image_native", normalize)
    monkeypatch.setattr(model, "extract_feature", encode)
    monkeypatch.setattr(model.language_model.model, "forward", prefill)
    parameters = dict(
        image_size=(64, 64),
        num_steps=2,
        steps=range(2),
        cfg_scale=4.0,
        img_cfg_scale=1.0,
        seed=7,
        timestep_shift=3.0,
        t_eps=0.02,
        memory_budget_bytes=required_memory_bytes + budget_offset_bytes,
    )
    if budget_offset_bytes < 0:
        with pytest.raises(ValueError, match="exceeding the available budget"):
            it2i_generate(model, tokenizer, "edit", references, **parameters)
        normalize.assert_not_called()
        encode.assert_not_called()
        prefill.assert_not_called()
    else:
        output = it2i_generate(model, tokenizer, "edit", references, **parameters)
        assert output.shape == (1, 3, 64, 64)
        assert torch.isfinite(output).all()


@pytest.mark.parametrize(
    "reference_count,reference_size_pixels,prompt,output_size_pixels,"
    "budget_output_size_pixels,img_cfg_scale",
    [
        (64, (512, 512), "edit", (64, 64), (64, 64), 1.0),
        (1, (32, 32), "edit " * 1024, (64, 64), (64, 64), 1.0),
        (1, (32, 32), "edit", (4096, 4096), (64, 64), 1.0),
        (1, (32, 32), "edit", (4096, 4096), (4096, 4096), 1.5),
    ],
)
def test_edit_prefix_budget_accounts_for_references_text_and_output(
    edit_model_and_tokenizer: tuple[NEOChatModel, PreTrainedTokenizerFast],
    monkeypatch: pytest.MonkeyPatch,
    reference_count: int,
    reference_size_pixels: tuple[int, int],
    prompt: str,
    output_size_pixels: tuple[int, int],
    budget_output_size_pixels: tuple[int, int],
    img_cfg_scale: float,
) -> None:
    model, tokenizer = edit_model_and_tokenizer
    queries = build_it2i_queries(model, "edit", [(32, 32)], 4.0, 1.0)
    memory_budget_bytes = estimate_it2i_prefix_memory_bytes(
        model,
        [len(tokenizer.encode(query)) for query in queries],
        budget_output_size_pixels,
        [(32, 32)],
    )
    references = [Image.new("RGB", reference_size_pixels)] * reference_count
    normalize = Mock(wraps=image_edit.load_image_native)
    monkeypatch.setattr(image_edit, "load_image_native", normalize)
    with pytest.raises(ValueError, match="exceeding the available budget"):
        it2i_generate(
            model,
            tokenizer,
            prompt,
            references,
            image_size=output_size_pixels,
            num_steps=2,
            steps=range(2),
            cfg_scale=4.0,
            img_cfg_scale=img_cfg_scale,
            seed=7,
            timestep_shift=3.0,
            t_eps=0.02,
            memory_budget_bytes=memory_budget_bytes,
        )
    normalize.assert_not_called()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prefix_estimate_covers_observed_softmax_buffers(
    edit_model_and_tokenizer: tuple[NEOChatModel, PreTrainedTokenizerFast],
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
) -> None:
    model, tokenizer = edit_model_and_tokenizer
    model.to(dtype=dtype)
    weight_storages = {
        tensor.untyped_storage().data_ptr()
        for tensor in (*model.parameters(), *model.buffers())
    }
    prompt = "edit " * 256
    queries = build_it2i_queries(model, prompt, [(32, 32)], 4.0, 1.0)
    token_lengths = [len(tokenizer.encode(query)) for query in queries]
    live_attention_bytes = 0
    softmax_storage_bytes: dict[int, int] = {}
    softmax = torch.nn.functional.softmax
    dropout = torch.nn.functional.dropout

    def observe_softmax(
        scores: torch.Tensor, dim: int, dtype: torch.dtype
    ) -> torch.Tensor:
        nonlocal softmax_storage_bytes
        probabilities = softmax(scores, dim=dim, dtype=dtype)
        softmax_storage_bytes = {
            tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes()
            for tensor in (scores, probabilities)
        }
        return probabilities

    def observe_dropout(
        probabilities: torch.Tensor, p: float, training: bool
    ) -> torch.Tensor:
        nonlocal live_attention_bytes
        # note (Wes): Dropout receives the converted probabilities; FP32 conversion reuses storage.
        probability_storage = probabilities.untyped_storage()
        attention_storage_bytes = softmax_storage_bytes | {
            probability_storage.data_ptr(): probability_storage.nbytes()
        }
        frame = inspect.currentframe()
        while frame.f_code.co_name != "it2i_generate":
            frame = frame.f_back
            attention_storage_bytes |= {
                value.untyped_storage().data_ptr(): value.untyped_storage().nbytes()
                for value in frame.f_locals.values()
                if isinstance(value, torch.Tensor)
                and value.untyped_storage().data_ptr() not in weight_storages
            }
        live_attention_bytes = max(
            live_attention_bytes, sum(attention_storage_bytes.values())
        )
        return dropout(probabilities, p=p, training=training)

    monkeypatch.setattr(torch.nn.functional, "softmax", observe_softmax)
    monkeypatch.setattr(torch.nn.functional, "dropout", observe_dropout)
    it2i_generate(
        model,
        tokenizer,
        prompt,
        [Image.new("RGB", (32, 32))],
        image_size=(64, 64),
        num_steps=2,
        steps=range(2),
        cfg_scale=4.0,
        img_cfg_scale=1.0,
        seed=7,
        timestep_shift=3.0,
        t_eps=0.02,
        memory_budget_bytes=1024**3,
    )
    assert live_attention_bytes > 0
    assert (
        estimate_it2i_prefix_memory_bytes(model, token_lengths, (64, 64), [(32, 32)])
        >= live_attention_bytes
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("reference_sizes_pixels", [[(32, 32)], [(64, 32), (32, 64)]])
@torch.no_grad()
def test_prefix_estimate_includes_retained_reference_storage(
    edit_model_and_tokenizer: tuple[NEOChatModel, PreTrainedTokenizerFast],
    dtype: torch.dtype,
    reference_sizes_pixels: list[tuple[int, int]],
) -> None:
    """Reference storage must count during prefix forwards, but not after it is released."""
    model, _ = edit_model_and_tokenizer
    model.to(dtype=dtype)
    reference_patches = []
    reference_grids = []
    for size_pixels in reference_sizes_pixels:
        patches, grid = image_edit.load_image_native(
            Image.new("RGB", size_pixels), model.patch_size, model.downsample_ratio
        )
        reference_patches.append(patches.to(dtype=dtype))
        reference_grids.append(grid)
    pixel_values = torch.cat(reference_patches)
    reference_embeddings = model.extract_feature(
        pixel_values, grid_hw=torch.cat(reference_grids), gen_model=False
    )
    reference_storages = {
        tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes()
        for tensor in (*reference_patches, pixel_values, reference_embeddings)
    }
    without_references_bytes = estimate_it2i_prefix_memory_bytes(
        model, [512, 512], (64, 64), []
    )
    with_references_bytes = estimate_it2i_prefix_memory_bytes(
        model, [512, 512], (64, 64), reference_sizes_pixels
    )
    assert with_references_bytes - without_references_bytes == sum(
        reference_storages.values()
    )
    assert estimate_it2i_prefix_memory_bytes(
        model, [64, 64], (2048, 2048), reference_sizes_pixels
    ) == estimate_it2i_prefix_memory_bytes(model, [64, 64], (2048, 2048), [])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prefix_estimate_covers_allocated_caches(
    edit_model_and_tokenizer: tuple[NEOChatModel, PreTrainedTokenizerFast],
    dtype: torch.dtype,
) -> None:
    model, _ = edit_model_and_tokenizer
    model.to(dtype=dtype)
    caches = []
    position_tensors = []
    for _ in range(3):
        cache = DynamicCache(config=model.config.llm_config)
        cache.update(
            torch.zeros(1, 2, 64, 8, dtype=dtype),
            torch.zeros(1, 2, 64, 8, dtype=dtype),
            layer_idx=0,
        )
        prepare_flash_kv_cache(cache, current_len=4096, batch_size=1)
        caches.append(cache)
        position_tensors += [
            torch.zeros(1, 3, 4096, dtype=torch.long),
            torch.tensor([64]),
        ]
    allocated_cache_bytes = sum(
        tensor.nbytes
        for cache in caches
        for layer in cache.layers
        for tensor in (
            layer.keys,
            layer.values,
            layer.flash_k_cache,
            layer.flash_v_cache,
        )
    )
    # note (Richard Wang): Expansion holds contiguous copies of one layer's prefix keys and values.
    copied_layer = caches[-1].layers[0]
    assert estimate_it2i_prefix_memory_bytes(
        model, [64, 64, 64], (2048, 2048), [(32, 32)]
    ) >= allocated_cache_bytes + copied_layer.keys.nbytes + copied_layer.values.nbytes + sum(
        tensor.nbytes for tensor in position_tensors
    )


def test_edit_prefix_estimate_ignores_offload_placeholders() -> None:
    """Unloaded decoder layers still need their full KV caches during editing."""
    model = tiny_sensenova_model(num_hidden_layers=3)
    required_bytes = estimate_it2i_prefix_memory_bytes(
        model, [64, 64], (2048, 2048), [(32, 32)]
    )
    for layer in model.language_model.model.layers[1:]:
        for projection in (layer.self_attn.k_proj, layer.self_attn.v_proj):
            projection.weight.data = projection.weight.new_empty(1)

    assert (
        estimate_it2i_prefix_memory_bytes(model, [64, 64], (2048, 2048), [(32, 32)])
        == required_bytes
    )


@torch.no_grad()
def test_offloaded_npu_edit_budgets_packed_mlp(monkeypatch: pytest.MonkeyPatch) -> None:
    """The 8B decoder packs one gate/up pair while the edit caches are live."""
    config = tiny_sensenova_config(num_hidden_layers=42, head_dim=128)
    decoder = config.llm_config
    decoder.hidden_size = 4096
    decoder.intermediate_size = 12288
    decoder.num_attention_heads = 32
    decoder.num_key_value_heads = 8
    with torch.device("meta"):
        model = NEOChatModel(config).eval().bfloat16()
    mlp = model.language_model.model.layers[0].mlp
    monkeypatch.setattr(mlp, "can_use_npu_fused_mlp", lambda x: True)
    # note (Wes): The 512-pixel Google-to-Goose edit has 521 prefix tokens and 256 output tokens without guidance.
    prefix_tokens = 521
    output_tokens = 256

    def estimate_edit_bytes(token_count: int, output_side_pixels: int) -> int:
        return estimate_it2i_prefix_memory_bytes(
            model, [token_count], (output_side_pixels, output_side_pixels), [(512, 512)]
        )

    budget_bytes = 256 * 1024**2
    long_prompt_tokens = 4096
    resident_bytes = estimate_edit_bytes(prefix_tokens, 512)
    long_prompt_bytes = estimate_edit_bytes(long_prompt_tokens, 512)

    # note (Wes): Both KV buffers are live when the packed projection produces its first output.
    packed_weight = torch.cat((mlp.gate_proj.weight, mlp.up_proj.weight))
    gate_up = packed_weight.new_empty(output_tokens, packed_weight.shape[0])
    cache_shape = (
        decoder.num_hidden_layers,
        2,
        decoder.num_key_value_heads,
        decoder.head_dim,
    )
    prefix_cache = packed_weight.new_empty(prefix_tokens, *cache_shape)
    expanded_cache = packed_weight.new_empty(
        prefix_tokens + output_tokens, *cache_shape
    )
    cache_bytes = prefix_cache.nbytes + expanded_cache.nbytes

    for weight in (mlp.gate_proj.weight, mlp.up_proj.weight):
        monkeypatch.setattr(weight, "_sglang_layerwise_offloaded", True, raising=False)
        weight.data = weight.new_empty(1)
    offloaded_bytes = estimate_edit_bytes(prefix_tokens, 512)
    packed_peak_bytes = cache_bytes + packed_weight.nbytes + gate_up.nbytes
    assert resident_bytes < budget_bytes
    assert (
        packed_peak_bytes <= offloaded_bytes < packed_peak_bytes + packed_weight.nbytes
    )
    assert estimate_edit_bytes(long_prompt_tokens, 512) == long_prompt_bytes

    # note (Wes): At 4096 pixels per side the down projection peaks after the packed weights have been released.
    large_output_tokens = (4096 // 32) ** 2
    large_cache = packed_weight.new_empty(
        prefix_tokens + large_output_tokens, *cache_shape
    )
    large_gate_up = packed_weight.new_empty(large_output_tokens, packed_weight.shape[0])
    swiglu_output = packed_weight.new_empty(
        large_output_tokens, decoder.intermediate_size
    )
    down_output = mlp.down_proj(swiglu_output)
    hidden_states = packed_weight.new_empty(4, large_output_tokens, decoder.hidden_size)
    live_bytes = (
        prefix_cache.nbytes
        + large_cache.nbytes
        + hidden_states.nbytes
        + large_gate_up.nbytes
        + swiglu_output.nbytes
        + down_output.nbytes
    )
    large_edit_bytes = estimate_edit_bytes(prefix_tokens, 4096)
    assert live_bytes <= large_edit_bytes < live_bytes + packed_weight.nbytes

    monkeypatch.setattr(mlp, "can_use_npu_fused_mlp", lambda x: False)
    assert estimate_edit_bytes(prefix_tokens, 512) == resident_bytes


def test_prefix_attention_is_budgeted_sequentially(
    edit_model_and_tokenizer: tuple[NEOChatModel, PreTrainedTokenizerFast],
) -> None:
    model, _ = edit_model_and_tokenizer
    one_prefix_bytes = estimate_it2i_prefix_memory_bytes(
        model, [4096], (64, 64), [(32, 32)]
    )
    two_prefixes_bytes = estimate_it2i_prefix_memory_bytes(
        model, [4096, 4096], (64, 64), [(32, 32)]
    )
    assert one_prefix_bytes < two_prefixes_bytes < 2 * one_prefix_bytes


@pytest.mark.parametrize("armed", [False, True])
def test_edit_loop_checks_cancellation_between_steps(
    edit_model_and_tokenizer: tuple[NEOChatModel, PreTrainedTokenizerFast],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    armed: bool,
) -> None:
    """An edit must stop at the next step after cancellation and release its caches."""
    model, tokenizer = edit_model_and_tokenizer
    monkeypatch.setattr(
        stage_base,
        "get_global_server_args",
        lambda: SimpleNamespace(comfyui_mode=False),
    )
    mock_cpu_device_memory(monkeypatch)
    monkeypatch.setattr(cancellation.CancellationState, "enabled", True)
    original_progress_bar = stage_base.PipelineStage.progress_bar

    def progress_bar(
        stage: stage_base.PipelineStage, iterable: range, *, batch: Req
    ) -> tqdm:
        return cancellation.around_progress_bar(
            original_progress_bar, stage, iterable, batch=batch
        )

    monkeypatch.setattr(stage_base.PipelineStage, "progress_bar", progress_bar)
    sampling = SenseNovaU1SamplingParams(
        prompt="edit",
        image_path="reference.png",
        width=64,
        height=64,
        num_inference_steps=3,
        guidance_scale=4.0,
        seed=7,
        generator_device="cpu",
        output_path=str(tmp_path),
    )
    request = Req(sampling_params=sampling)
    sampling.apply_request_extra(request)
    request.condition_image = [Image.new("RGB", (32, 32))]
    stage = SenseNovaU1GenerationStage(model, tokenizer)
    baseline = stage.forward(request, None)
    if armed:
        (tmp_path / cancellation.ARMED_MARKER).touch()
    else:
        pass
    unpatchify = model.unpatchify

    def cancel_after_step(
        image_latents: torch.Tensor, patch_size: int, height: int, width: int
    ) -> torch.Tensor:
        result = unpatchify(image_latents, patch_size, height, width)
        (tmp_path / cancellation.CANCELLED_MARKER).touch()
        return result

    completed_steps = Mock(side_effect=cancel_after_step)
    clear_cache = Mock(wraps=image_edit.clear_flash_kv_cache)
    monkeypatch.setattr(model, "unpatchify", completed_steps)
    monkeypatch.setattr(image_edit, "clear_flash_kv_cache", clear_cache)
    if armed:
        with pytest.raises(cancellation.GenerationCancelled):
            stage.forward(request, None)
        assert completed_steps.call_count == 1
    else:
        output = stage.forward(request, None)
        assert completed_steps.call_count == 3
        assert torch.equal(output.output[0], baseline.output[0])
    assert clear_cache.call_count == 2
    for call in clear_cache.call_args_list:
        for layer in call.args[0].layers:
            assert not hasattr(layer, "flash_k_cache")
            assert not hasattr(layer, "flash_v_cache")

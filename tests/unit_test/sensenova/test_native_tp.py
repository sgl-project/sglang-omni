# SPDX-License-Identifier: Apache-2.0
"""Exercise the native SenseNova worker on CPU tensor-parallel ranks."""
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("sglang")

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from PIL import Image
from sglang.multimodal_gen.runtime.distributed import (
    cleanup_dist_env_and_memory,
    get_tp_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.server_args import ServerArgs, set_global_server_args
from transformers import AutoTokenizer

from sglang_omni.models.sensenova_u1.native import loader
from sglang_omni.models.sensenova_u1.native.generation import SenseNovaU1GenerationStage
from sglang_omni.models.sensenova_u1.native.loader import TensorParallelSenseNovaModel
from sglang_omni.models.sensenova_u1.native.pipeline import SenseNovaU1Pipeline
from sglang_omni.models.sensenova_u1.native.pipeline_config import (
    SenseNovaU1PipelineConfig,
)
from sglang_omni.models.sensenova_u1.native.sampling import SenseNovaU1SamplingParams
from sglang_omni.vendor.sensenova_u1.image_edit import build_it2i_queries
from sglang_omni.vendor.sensenova_u1.image_edit_memory import (
    estimate_it2i_prefix_memory_bytes,
)
from sglang_omni.vendor.sensenova_u1.modeling_neo_chat import NEOChatModel
from tests.unit_test.fixtures.sensenova import (
    mock_cpu_device_memory,
    tiny_sensenova_config,
    tiny_sensenova_tokenizer,
    torch_fused_op_backend,
)


def generate(
    stage: SenseNovaU1GenerationStage,
    args: ServerArgs,
    *,
    edit: bool,
    cache: bool,
    seed: int,
    think_mode: bool = False,
) -> tuple[OutputBatch, int]:
    sampling = SenseNovaU1SamplingParams.from_user_sampling_params_args(
        args.model_path,
        args,
        prompt="edit" if edit else "a red apple",
        image_path=["red.png", "blue.png"] if edit else None,
        width=64,
        height=64,
        num_inference_steps=4,
        guidance_scale=4 if edit else 1,
        seed=seed,
        think_mode=think_mode,
        generator_device="cpu",
        enable_cache_dit=cache,
        cache_dit_params={
            "Fn_compute_blocks": 1,
            "Bn_compute_blocks": 0,
            "max_warmup_steps": 0,
            "residual_diff_threshold": 1.0,
            "max_continuous_cached_steps": -1,
        },
    )
    request = Req(sampling_params=sampling)
    sampling.apply_request_extra(request)
    if edit:
        request.condition_image = [
            Image.new("RGB", (32, 32), color) for color in ("red", "blue")
        ]
    last_layer = stage.model.language_model.model.layers[-1]
    with patch.object(last_layer, "forward", wraps=last_layer.forward) as forwards:
        result = stage.forward(request, args)
    return result, forwards.call_count


def edit_budget(stage: SenseNovaU1GenerationStage) -> int:
    sizes = [(32, 32), (32, 32)]
    queries = build_it2i_queries(stage.model, "edit", sizes, 4, 1)
    lengths = [len(stage.tokenizer(query).input_ids) for query in queries]
    return estimate_it2i_prefix_memory_bytes(stage.model, lengths, (64, 64), sizes)


def check_tp_generation(rank: int, tp_size: int, checkpoint: Path) -> None:
    torch.set_num_threads(1)
    args = SimpleNamespace(
        model_path=str(checkpoint),
        pipeline_class_name="SenseNovaU1Pipeline",
        pipeline_config=SenseNovaU1PipelineConfig(model_precision="fp32"),
        num_gpus=1,
        tp_size=1,
        revision=None,
        trust_remote_code=False,
        pin_cpu_memory=False,
        comfyui_mode=False,
        output_path=None,
    )
    set_global_server_args(args)
    with pytest.MonkeyPatch.context() as monkeypatch, torch_fused_op_backend():
        mock_cpu_device_memory(monkeypatch)
        reference = SenseNovaU1GenerationStage(
            NEOChatModel.from_pretrained(checkpoint),
            AutoTokenizer.from_pretrained(checkpoint),
        )
        expected_think, _ = generate(
            reference, args, edit=False, cache=True, seed=7, think_mode=True
        )
        expected_think_text = expected_think.usage["think_text"]
        assert expected_think_text.endswith("</think>")
        assert expected_think_text.removesuffix("</think>").strip()
        single_rank_budget = edit_budget(reference)
        expected = {}
        for edit in (False, True):
            for cache in (True, False):
                expected[edit, cache] = generate(
                    reference, args, edit=edit, cache=cache, seed=7
                )
            assert expected[edit, True][1] < expected[edit, False][1]

        next_image, _ = generate(reference, args, edit=False, cache=False, seed=8)
        args = ServerArgs(
            model_path=str(checkpoint),
            pipeline_class_name="SenseNovaU1Pipeline",
            pipeline_config=SenseNovaU1PipelineConfig(model_precision="fp32"),
            num_gpus=tp_size,
            tp_size=tp_size,
            batching_max_size=2,
            pin_cpu_memory=False,
        )
        set_global_server_args(args)
        monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:False")
        init_distributed_environment(
            world_size=tp_size,
            rank=rank,
            local_rank=rank,
            distributed_init_method=(checkpoint / "rendezvous").as_uri(),
            backend="gloo",
            timeout=60,
        )
        try:
            initialize_model_parallel(
                tensor_parallel_degree=tp_size,
                sequence_parallel_degree=1,
                backend="gloo",
            )
            pipeline = SenseNovaU1Pipeline(str(checkpoint), args)
            stage = pipeline.get_stage("sensenova_u1_generation_stage")
            mlp = stage.model.language_model.model.layers[0].mlp_mot_gen
            reference_mlp = reference.model.language_model.model.layers[0].mlp_mot_gen
            mlp._pack_npu_gate_up_weights()  # noqa: leading-underscore -- exercise Ascend weight packing on a real shard.
            for name in ("gate_proj", "up_proj"):
                local = getattr(mlp, name).weight
                full = getattr(reference_mlp, name).weight
                torch.testing.assert_close(
                    local, full.chunk(tp_size)[rank], rtol=0, atol=0
                )

            budget = edit_budget(stage)
            assert budget < single_rank_budget
            free_bytes = 4 * 1024**3 if rank == 0 else budget - 1
            monkeypatch.setattr(
                torch.cpu, "mem_get_info", lambda device: (free_bytes, 0)
            )
            with pytest.raises(
                ValueError, match=f"available budget of {budget - 1} bytes"
            ):
                generate(stage, args, edit=True, cache=False, seed=7)
            free_bytes = 4 * 1024**3 if rank == 0 else budget

            for edit, cache in (
                (False, False),
                (False, True),
                (True, True),
                (True, False),
            ):
                with patch.object(
                    dist, "all_reduce", wraps=dist.all_reduce
                ) as reductions:
                    result, calls = generate(
                        stage, args, edit=edit, cache=cache, seed=7 + rank
                    )
                # Cache hits depend on a scalar similarity shared by the TP ranks.
                if cache:
                    assert any(
                        call.args[0].numel() == 1
                        and call.kwargs.get("group") is get_tp_group().device_group
                        for call in reductions.call_args_list
                    )
                expected_result, expected_calls = expected[edit, cache]
                assert calls == expected_calls
                torch.testing.assert_close(
                    result.output[0], expected_result.output[0], rtol=2e-4, atol=2e-4
                )
            sampling = SenseNovaU1SamplingParams.from_user_sampling_params_args(
                str(checkpoint),
                args,
                prompt="a red apple",
                width=64,
                height=64,
                num_inference_steps=4,
                guidance_scale=1,
                seed=7,
                generator_device="cpu",
                num_outputs_per_prompt=2,
                enable_cache_dit=False,
            )
            request = Req(sampling_params=sampling)
            sampling.apply_request_extra(request)
            first, second = pipeline.forward_batch_sequentially([request], args)
            torch.testing.assert_close(
                first.output[0],
                expected[False, False][0].output[0],
                rtol=2e-4,
                atol=2e-4,
            )
            torch.testing.assert_close(
                second.output[0], next_image.output[0], rtol=2e-4, atol=2e-4
            )
            requests = []
            for prompt, seed in (("a red apple", 7), ("word7", 8)):
                options = replace(
                    sampling, prompt=prompt, seed=seed, num_outputs_per_prompt=1
                )
                item = Req(sampling_params=options)
                options.apply_request_extra(item)
                assert args.pipeline_config.supports_dynamic_batching_for_request(item)
                requests.append(item)
            assert args.pipeline_config.supports_dynamic_batching()
            first_options, second_options = (item.sampling_params for item in requests)
            differing_fields = [
                field
                for field in fields(first_options)
                if getattr(first_options, field.name)
                != getattr(second_options, field.name)
            ]
            # The scheduler batches requests whose sampling fields differ only where marked batch_sig_exclude.
            assert {field.name for field in differing_fields} == {"prompt", "seed"}
            assert all(
                field.metadata.get("batch_sig_exclude", False)
                for field in differing_fields
            )
            # A dynamic batch carries the member prompts and per-member seeds on one request.
            merged_options = replace(sampling, num_outputs_per_prompt=1)
            merged = Req(sampling_params=merged_options)
            merged_options.apply_request_extra(merged)
            merged.prompt = [item.prompt for item in requests]
            merged.extra["dynamic_batch_seeds"] = [item.seed for item in requests]
            images = stage.forward(merged, args).output
            for image, item in zip(images, requests, strict=True):
                expected_image = reference.forward(item, args).output[0]
                torch.testing.assert_close(image, expected_image, rtol=2e-4, atol=2e-4)

            think_result, _ = generate(
                stage, args, edit=False, cache=True, seed=7, think_mode=True
            )
            assert think_result.usage["think_text"] == expected_think_text
            torch.testing.assert_close(
                think_result.output[0], expected_think.output[0], rtol=2e-4, atol=2e-4
            )
        finally:
            cleanup_dist_env_and_memory()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize("tp_size", [2, 4, 8])
def test_tensor_parallel_generation_and_editing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tp_size: int
) -> None:
    monkeypatch.setenv("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
    config = tiny_sensenova_config(num_hidden_layers=2)
    config.llm_config.num_attention_heads = 16
    config.llm_config.num_key_value_heads = 8
    config.llm_config.hidden_size = 128
    config.vision_config.llm_hidden_size = (config.llm_config.hidden_size,)
    config.llm_config.vocab_size = 64
    # note (Wes): This checkpoint emits one word before the think terminator on the last LM head shard.
    torch.manual_seed(12)
    model = NEOChatModel(config).eval()
    model.save_pretrained(tmp_path)
    tokenizer = tiny_sensenova_tokenizer()
    vocab_size = model.config.llm_config.vocab_size
    tokenizer.add_tokens([f"word{i}" for i in range(len(tokenizer), vocab_size - 1)])
    tokenizer.add_tokens(["</think>"])
    tokenizer.save_pretrained(tmp_path)
    mp.spawn(check_tp_generation, args=(tp_size, tmp_path), nprocs=tp_size)


@pytest.mark.parametrize("tp_size", [3, 4])
def test_tensor_parallel_size_must_divide_checkpoint_widths(
    monkeypatch: pytest.MonkeyPatch, tp_size: int
) -> None:
    monkeypatch.setattr(
        loader, "get_tp_group", lambda: SimpleNamespace(world_size=tp_size)
    )
    # The tiny checkpoint has 4 attention heads, 2 KV heads, MLP width 64 and a vocabulary of 16.
    with pytest.raises(
        ValueError, match=rf"tp_size={tp_size} .* supports tp_size in \[1, 2\]"
    ):
        TensorParallelSenseNovaModel(tiny_sensenova_config())

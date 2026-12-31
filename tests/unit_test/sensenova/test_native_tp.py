# SPDX-License-Identifier: Apache-2.0
"""Exercise the native SenseNova worker on CPU tensor-parallel ranks."""
from copy import deepcopy
from dataclasses import dataclass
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
from sglang.multimodal_gen.runtime.loader import fsdp_load
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages import base as stage_base
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs, set_global_server_args

from sglang_omni.models.sensenova_u1.native.generation import SenseNovaU1GenerationStage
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

TP_SIZES = (2, 4, 8)


@dataclass(kw_only=True)
class SingleRankReference:
    checkpoint_dir: Path
    rank_budget_bytes_by_tp_size: dict[int, int]
    outputs: dict[tuple[bool, bool], tuple[torch.Tensor, int]]
    next_image: torch.Tensor
    think_image: torch.Tensor
    think_text: str
    dense_embeddings: torch.Tensor
    mlp_weights: dict[str, torch.Tensor]


def generate(
    stage: SenseNovaU1GenerationStage,
    args: ServerArgs | SimpleNamespace,
    *,
    edit: bool,
    cache: bool,
    seed: int,
    think_mode: bool = False,
) -> tuple[OutputBatch, int]:
    with patch.object(current_platform, "is_cpu", return_value=False):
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
    else:
        pass
    last_layer = stage.model.language_model.model.layers[-1]
    with patch.object(last_layer, "forward", wraps=last_layer.forward) as forwards:
        result = stage.forward(request, args)
    return result, forwards.call_count


def check_tp_generation(
    rank: int,
    tp_size: int,
    rendezvous_uri: str,
    reference: SingleRankReference,
) -> None:
    torch.set_num_threads(1)
    rank_budget_bytes = reference.rank_budget_bytes_by_tp_size[tp_size]
    vocabulary_size = reference.dense_embeddings.shape[0]
    with pytest.MonkeyPatch.context() as monkeypatch, torch_fused_op_backend():
        mock_cpu_device_memory(monkeypatch)
        args = ServerArgs(
            model_path=str(reference.checkpoint_dir),
            pipeline_class_name="SenseNovaU1Pipeline",
            pipeline_config=SenseNovaU1PipelineConfig(model_precision="fp32"),
            num_gpus=tp_size,
            tp_size=tp_size,
            pin_cpu_memory=False,
        )
        set_global_server_args(args)
        monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:False")
        init_distributed_environment(
            world_size=tp_size,
            rank=rank,
            local_rank=rank,
            distributed_init_method=rendezvous_uri,
            backend="gloo",
            timeout=60,
        )
        try:
            initialize_model_parallel(
                tensor_parallel_degree=tp_size,
                sequence_parallel_degree=1,
                backend="gloo",
            )
            with patch.object(
                fsdp_load,
                "safetensors_weights_iterator",
                wraps=fsdp_load.safetensors_weights_iterator,
            ) as full_checkpoint_iterator:
                pipeline = SenseNovaU1Pipeline(str(reference.checkpoint_dir), args)
            full_checkpoint_iterator.assert_not_called()
            stage = pipeline.get_stage("sensenova_u1_generation_stage")
            embedding_layer = stage.model.language_model.get_input_embeddings()
            assert embedding_layer.weight.shape[0] == vocabulary_size // tp_size
            torch.testing.assert_close(
                embedding_layer(torch.arange(vocabulary_size)),
                reference.dense_embeddings,
                rtol=0,
                atol=0,
            )
            mlp = stage.model.language_model.model.layers[0].mlp_mot_gen
            mlp._pack_npu_gate_up_weights()  # noqa: leading-underscore -- exercise Ascend weight packing on a real shard.
            for name, full in reference.mlp_weights.items():
                local = getattr(mlp, name).weight
                torch.testing.assert_close(
                    local, full.chunk(tp_size)[rank], rtol=0, atol=0
                )

            free_bytes = rank_budget_bytes - 1
            if rank == tp_size - 1:
                monkeypatch.setattr(
                    torch.cpu, "mem_get_info", lambda device: (free_bytes, 0)
                )
            else:
                pass
            with pytest.raises(
                ValueError, match=f"available budget of {rank_budget_bytes - 1} bytes"
            ):
                generate(stage, args, edit=True, cache=False, seed=7)
            free_bytes = rank_budget_bytes

            for edit, cache in (
                (False, False),
                (False, True),
                (True, True),
                (True, False),
            ):
                with (
                    patch.object(torch, "randn", wraps=torch.randn) as sample_noise,
                    patch.object(
                        dist, "all_reduce", wraps=dist.all_reduce
                    ) as reductions,
                ):
                    result, calls = generate(
                        stage, args, edit=edit, cache=cache, seed=7
                    )
                assert sample_noise.call_count == int(rank == 0)
                # note (Wes): Cache hits synchronize a floating-point scalar similarity on the TP device group.
                if cache:
                    assert any(
                        call.args[0].numel() == 1
                        and call.args[0].is_floating_point()
                        and call.kwargs.get("group") is get_tp_group().device_group
                        for call in reductions.call_args_list
                    )
                else:
                    pass
                expected_image, expected_calls = reference.outputs[edit, cache]
                assert calls == expected_calls
                torch.testing.assert_close(
                    result.output[0], expected_image, rtol=2e-4, atol=2e-4
                )
            sampling = SenseNovaU1SamplingParams.from_user_sampling_params_args(
                str(reference.checkpoint_dir),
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
                reference.outputs[False, False][0],
                rtol=2e-4,
                atol=2e-4,
            )
            torch.testing.assert_close(
                second.output[0], reference.next_image, rtol=2e-4, atol=2e-4
            )

            think_result, _ = generate(
                stage, args, edit=False, cache=True, seed=7, think_mode=True
            )
            assert think_result.usage["think_text"] == reference.think_text
            torch.testing.assert_close(
                think_result.output[0], reference.think_image, rtol=2e-4, atol=2e-4
            )
        finally:
            cleanup_dist_env_and_memory()


@pytest.fixture(scope="module")
def single_rank_reference(
    tmp_path_factory: pytest.TempPathFactory,
) -> SingleRankReference:
    """Build one read-only checkpoint and single-rank reference shared by all TP sizes."""
    checkpoint_dir = tmp_path_factory.mktemp("sensenova_tp_checkpoint")
    config = tiny_sensenova_config(num_hidden_layers=2)
    config.llm_config.num_attention_heads = 16
    config.llm_config.num_key_value_heads = 8
    config.llm_config.hidden_size = 128
    config.vision_config.llm_hidden_size = (config.llm_config.hidden_size,)
    config.llm_config.vocab_size = 64
    # note (Wes): This checkpoint emits one word before the think terminator on the last LM head shard.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(12)
        model = NEOChatModel(config).eval()
    model.save_pretrained(checkpoint_dir)
    tokenizer = tiny_sensenova_tokenizer()
    vocabulary_size = model.config.llm_config.vocab_size
    tokenizer.add_tokens(
        [f"word{i}" for i in range(len(tokenizer), vocabulary_size - 1)]
    )
    tokenizer.add_tokens(["</think>"])
    tokenizer.save_pretrained(checkpoint_dir)

    # note (Wes): Each rank needs the same prefix memory as a dense model with just its query and KV heads.
    reference_sizes = [(32, 32), (32, 32)]
    queries = build_it2i_queries(model, "edit", reference_sizes, 4, 1)
    token_lengths = [len(tokenizer(query).input_ids) for query in queries]
    full_budget_bytes = estimate_it2i_prefix_memory_bytes(
        model, token_lengths, (64, 64), reference_sizes
    )
    rank_budget_bytes_by_tp_size: dict[int, int] = {}
    for tp_size in TP_SIZES:
        rank_config = deepcopy(config)
        rank_config.llm_config.num_attention_heads //= tp_size
        rank_config.llm_config.num_key_value_heads //= tp_size
        with torch.device("meta"):
            rank_model = NEOChatModel(rank_config)
        budget_bytes = estimate_it2i_prefix_memory_bytes(
            rank_model, token_lengths, (64, 64), reference_sizes
        )
        assert budget_bytes < full_budget_bytes
        rank_budget_bytes_by_tp_size[tp_size] = budget_bytes

    with pytest.MonkeyPatch.context() as monkeypatch, torch_fused_op_backend():
        monkeypatch.setenv("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        mock_cpu_device_memory(monkeypatch)
        server_args = SimpleNamespace(
            model_path=str(checkpoint_dir),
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
        monkeypatch.setattr(stage_base, "get_global_server_args", lambda: server_args)
        stage = SenseNovaU1GenerationStage(model, tokenizer)
        think_result, _ = generate(
            stage, server_args, edit=False, cache=True, seed=7, think_mode=True
        )
        think_text = think_result.usage["think_text"]
        assert think_text.endswith("</think>")
        assert think_text.removesuffix("</think>").strip()
        outputs: dict[tuple[bool, bool], tuple[torch.Tensor, int]] = {}
        for edit in (False, True):
            for cache in (True, False):
                result, calls = generate(
                    stage, server_args, edit=edit, cache=cache, seed=7
                )
                outputs[edit, cache] = result.output[0], calls
            assert outputs[edit, True][1] < outputs[edit, False][1]
        next_image, _ = generate(stage, server_args, edit=False, cache=False, seed=8)
        assert not torch.equal(outputs[False, False][0], next_image.output[0])

    decoder = model.language_model.model
    mlp = decoder.layers[0].mlp_mot_gen
    dense_embeddings = model.language_model.get_input_embeddings()(
        torch.arange(vocabulary_size)
    ).detach()
    return SingleRankReference(
        checkpoint_dir=checkpoint_dir,
        rank_budget_bytes_by_tp_size=rank_budget_bytes_by_tp_size,
        outputs=outputs,
        next_image=next_image.output[0],
        think_image=think_result.output[0],
        think_text=think_text,
        dense_embeddings=dense_embeddings,
        mlp_weights={
            "gate_proj": mlp.gate_proj.weight.detach(),
            "up_proj": mlp.up_proj.weight.detach(),
        },
    )


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize("tp_size", TP_SIZES)
def test_tensor_parallel_generation_and_editing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    single_rank_reference: SingleRankReference,
    tp_size: int,
) -> None:
    """TP workers load local shards, coordinate edit budgets and match single-rank generation."""
    monkeypatch.setenv("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    mp.spawn(
        check_tp_generation,
        args=(tp_size, (tmp_path / "rendezvous").as_uri(), single_rank_reference),
        nprocs=tp_size,
    )

# SPDX-License-Identifier: Apache-2.0
"""Intel CPU serving contracts for Ming-Omni-TTS."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

if os.environ.get("SGLANG_USE_CPU_ENGINE") != "1":
    pytest.skip(
        "SGLang picks its CPU layer kernels from SGLANG_USE_CPU_ENGINE at import time",
        allow_module_level=True,
    )
else:
    from sglang_omni.models.ming_tts import engine_builder, sglang_model, stages
    from sglang_omni.models.ming_tts.config import (
        AUDIO_DECODE_STAGE,
        MODEL_STAGES,
        REFERENCE_ENCODE_STAGE,
        TTS_ENGINE_STAGE,
        MingTTSPipelineConfig,
    )
    from sglang_omni.models.ming_tts.engine_builder import MingTtsEngineBuilder
    from sglang_omni.modules.ming_audio.flow.aggregator import Aggregator
    from sglang_omni.modules.ming_audio.flow.flow_loss import FlowLoss
    from sglang_omni.modules.ming_audio.flow.rotary import CachedRotaryEmbedding
    from sglang_omni.modules.ming_audio.vae.configuration_audio_vae import (
        AudioVAEconfig,
    )
    from sglang_omni.modules.ming_audio.vae.modeling_audio_vae import AudioVAE
    from sglang_omni.utils import cpu as cpu_utils

CONTEXT_LENGTH = 32768
HIDDEN_SIZE = 128
HEAD_COUNT = 2
HEAD_SIZE = HIDDEN_SIZE // HEAD_COUNT
LATENT_SIZE = 4
PATCH_SIZE = 4
HISTORY_PATCH_SIZE = 32


class TinyBackbone(torch.nn.Module):
    def __init__(
        self, config: SimpleNamespace, quant_config: None, prefix: str
    ) -> None:
        super().__init__()
        self.word_embeddings = torch.nn.Embedding(1, config.hidden_size)


def build_tiny_model(
    monkeypatch: pytest.MonkeyPatch,
) -> sglang_model.MingTTSSGLangModel:
    monkeypatch.setattr(sglang_model, "MingBailingMoeTextModel", TinyBackbone)
    monkeypatch.setattr(
        sglang_model,
        "get_exec",
        lambda: SimpleNamespace(graph=SimpleNamespace(disable_cuda_graph=True)),
    )
    monkeypatch.setattr(
        sglang_model, "get_schedule", lambda: SimpleNamespace(max_running_requests=2)
    )
    monkeypatch.setattr(
        sglang_model, "get_model", lambda: SimpleNamespace(context_length=8)
    )
    transformer = {"hidden_size": HIDDEN_SIZE, "depth": 1, "num_heads": HEAD_COUNT}
    torch.manual_seed(0)
    model = sglang_model.MingTTSSGLangModel(
        SimpleNamespace(
            llm_config=SimpleNamespace(hidden_size=16, vocab_size=1),
            audio_tokenizer_config=SimpleNamespace(
                enc_kwargs={"latent_dim": LATENT_SIZE}
            ),
            ditar_config={
                **transformer,
                "patch_size": PATCH_SIZE,
                "history_patch_size": HISTORY_PATCH_SIZE,
                "attn_mask_enabled": False,
            },
            aggregator_config={**transformer, "attn_mask_enabled": False},
        )
    )
    for output in (
        model.flowloss.cfm.model.final_layer.linear,
        model.linear_proj_audio.final_layer.linear,
    ):
        torch.nn.init.xavier_uniform_(output.weight)
    return model.to(dtype=torch.bfloat16).eval()


def rotate_reference(states: torch.Tensor) -> torch.Tensor:
    inverse_frequencies = 10000.0 ** (-torch.arange(0, HEAD_SIZE, 2) / HEAD_SIZE)
    angles = torch.arange(states.shape[2])[:, None] * inverse_frequencies
    pairs = torch.view_as_complex(states.float().unflatten(-1, (-1, 2)).contiguous())
    return torch.view_as_real(
        pairs * torch.polar(torch.ones_like(angles), angles)
    ).flatten(-2)


def test_cpu_tail_rotates_packed_query_and_key_views_in_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transformer = build_tiny_model(monkeypatch).flowloss.cfm.model
    assert isinstance(transformer.rotary_embed, CachedRotaryEmbedding)
    sequence_length = 1 + HISTORY_PATCH_SIZE + PATCH_SIZE
    packed = torch.randn(2, sequence_length, 3 * HIDDEN_SIZE, dtype=torch.bfloat16)
    before = [
        part.view(2, -1, HEAD_COUNT, HEAD_SIZE).transpose(1, 2).clone()
        for part in packed.chunk(3, dim=-1)
    ]
    query, key, value = (
        part.view(2, -1, HEAD_COUNT, HEAD_SIZE).transpose(1, 2)
        for part in packed.chunk(3, dim=-1)
    )

    rope = transformer.rotary_embed.for_batch(2)
    sglang_model.rotate_query_key_on_cpu(
        query.transpose(1, 2).view(-1, HEAD_COUNT, HEAD_SIZE),
        key.transpose(1, 2).view(-1, HEAD_COUNT, HEAD_SIZE),
        rope.cos_sin_cache,
        rope.positions,
        is_neox=False,
    )

    assert rope.kernel is sglang_model.rotate_query_key_on_cpu
    torch.testing.assert_close(
        query.float(), rotate_reference(before[0]), rtol=0, atol=0.03
    )
    torch.testing.assert_close(
        key.float(), rotate_reference(before[1]), rtol=0, atol=0.03
    )
    assert torch.equal(value, before[2])


def test_cpu_tail_step_matches_float32_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = build_tiny_model(monkeypatch)
    reference_flow = FlowLoss(
        LATENT_SIZE,
        model.hidden_size,
        hidden_size=HIDDEN_SIZE,
        depth=1,
        num_heads=HEAD_COUNT,
        attn_backend="torch",
        attn_mask_enabled=False,
    ).eval()
    reference_aggregator = Aggregator(
        LATENT_SIZE,
        hidden_size=HIDDEN_SIZE,
        depth=1,
        num_heads=HEAD_COUNT,
        llm_input_dim=model.hidden_size,
        attn_backend="torch",
        attn_mask_enabled=False,
    ).eval()
    for source, target in (
        (model.flowloss, reference_flow),
        (model.linear_proj_audio, reference_aggregator),
    ):
        weights = {}
        for name, weight in source.state_dict().items():
            if ".to_qkv." in name:
                for projection, shard in zip("qkv", weight.chunk(3)):
                    weights[name.replace("to_qkv", f"to_{projection}")] = shard
            else:
                weights[name] = weight
        incompatible = target.load_state_dict(weights, strict=False)
        assert not incompatible.missing_keys or all(
            name.endswith("inv_freq") for name in incompatible.missing_keys
        )
    hidden_states = torch.randn(2, 1, model.hidden_size, dtype=torch.bfloat16)
    latent_history = torch.randn(2, HISTORY_PATCH_SIZE, LATENT_SIZE)
    noise, timesteps, sde_random = model.make_tail_sampling_inputs(
        batch_size=2, device=torch.device("cpu")
    )
    guidance, sigma, temperature = (
        torch.full((2,), value) for value in (2.0, 0.25, 0.0)
    )

    with torch.no_grad():
        outputs = model.compute_tail_step(
            sglang_model.MingTTSTailInputs(
                hidden_states=hidden_states,
                latent_history=latent_history,
                cfg=guidance,
                sigma=sigma,
                temperature=temperature,
            ),
            noise=noise,
            timesteps=timesteps,
            sde_random=sde_random,
        )
        sampled = reference_flow.sample(
            z=hidden_states.float(),
            latent_history=latent_history,
            noise=noise,
            timesteps=timesteps,
            sde_random=sde_random,
            cfg=guidance,
            sigma=sigma,
            temperature=temperature,
        )
        feedback = reference_aggregator(sampled).flatten(1)

    torch.testing.assert_close(outputs.sampled.float(), sampled, rtol=0, atol=0.05)
    torch.testing.assert_close(
        outputs.feedback_embeddings.float(), feedback, rtol=0, atol=0.05
    )


@pytest.mark.parametrize(
    ("overrides", "kv_cache_bytes", "expected_tokens"),
    [
        ({"max_running_requests": 8}, None, 8 * CONTEXT_LENGTH),
        ({"max_running_requests": 3}, None, 3 * CONTEXT_LENGTH),
        ({"max_running_requests": 8, "max_total_tokens": 4096}, None, 4096),
        ({"max_running_requests": 8}, 1 << 30, None),
    ],
    ids=["default", "request-limit", "token-limit", "byte-budget"],
)
def test_cpu_kv_pool_covers_the_running_requests(
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, int],
    kv_cache_bytes: int | None,
    expected_tokens: int | None,
) -> None:
    monkeypatch.setattr(
        engine_builder, "peek_stage_kv_cache_bytes", lambda: kv_cache_bytes
    )
    builder = MingTtsEngineBuilder()
    builder.context_length = CONTEXT_LENGTH
    resolved = {
        "disable_overlap_schedule": True,
        "disable_radix_cache": True,
        **overrides,
    }

    builder.adjust_overrides(resolved)

    assert resolved.get("max_total_tokens") == expected_tokens


def test_cpu_engine_refuses_float32_before_loading_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        engine_builder, "resolved_view", lambda server_args: server_args
    )
    builder = MingTtsEngineBuilder()

    builder.validate_before_infrastructure(SimpleNamespace(dtype="bfloat16"))
    with pytest.raises(ValueError, match="requires a bfloat16 tts_engine"):
        builder.validate_before_infrastructure(SimpleNamespace(dtype="float32"))


def test_cpu_stages_share_one_openmp_default_unless_the_process_sets_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cpu_utils, "effective_cpu_count", lambda: 64)
    config = MingTTSPipelineConfig(model_path="unused")
    monkeypatch.setattr(
        type(sglang_model.current_platform),
        "get_process_thread_budget",
        lambda platform: 48,
    )

    for stage_name in MODEL_STAGES:
        assert config.resolved_stage_env_defaults(stage_name)["OMP_NUM_THREADS"] == "12"
    config.stage_named(TTS_ENGINE_STAGE).env["OMP_NUM_THREADS"] = "20"
    assert (
        config.resolved_stage_env_defaults(TTS_ENGINE_STAGE)["OMP_NUM_THREADS"] == "20"
    )
    assert "OMP_NUM_THREADS" not in config.resolved_stage_env_defaults(
        AUDIO_DECODE_STAGE
    )


def test_cpu_audio_decode_stage_streams_and_decodes_float32(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backbone = {
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "max_position_embeddings": 256,
        "max_window_layers": 0,
        "sliding_window": 64,
        "use_sliding_window": True,
        "vocab_size": 1,
    }
    audio_config = AudioVAEconfig(
        sample_rate=44100,
        patch_size=PATCH_SIZE,
        enc_kwargs={
            "backbone": {**backbone, "num_hidden_layers": 4},
            "input_dim": 4,
            "latent_dim": LATENT_SIZE,
        },
        dec_kwargs={
            "backbone": {**backbone, "num_hidden_layers": 1},
            "output_dim": 4,
            "latent_dim": LATENT_SIZE,
        },
    )
    monkeypatch.setattr(stages, "get_gpu_device_info", None)
    monkeypatch.setattr(stages, "_resolve_checkpoint", lambda model_path: model_path)
    monkeypatch.setattr(
        stages,
        "load_ming_tts_config",
        lambda model_path: SimpleNamespace(
            audio_tokenizer_config=None,
            audio_patch_size=PATCH_SIZE,
            latent_dim=LATENT_SIZE,
        ),
    )
    monkeypatch.setattr(
        stages,
        "resolve_ming_tts_audio_vae_config",
        lambda config, attn_implementation: audio_config,
    )
    monkeypatch.setattr(
        stages,
        "load_ming_tts_audio_vae",
        lambda checkpoint, config, device, dtype: AudioVAE(config)
        .eval()
        .to(device=device, dtype=dtype),
    )
    pipeline = MingTTSPipelineConfig(model_path="unused")
    stage_dtype = pipeline.stage_named(AUDIO_DECODE_STAGE).factory.dtype
    patches = tuple(torch.randn(3, PATCH_SIZE, LATENT_SIZE))

    scheduler = stages.create_audio_decode_executor(
        "unused", gpu_id=0, dtype=stage_dtype, process_total_gpu_memory_fraction=0.5
    )
    complete = scheduler.decoder.decode_full(torch.stack(patches))
    opening = scheduler.decoder.run_streaming(
        slot_ids=(0,), patch_groups=(patches[:2],), terminal_flags=(False,)
    )
    closing = scheduler.decoder.run_streaming(
        slot_ids=(0,), patch_groups=(patches[2:],), terminal_flags=(True,)
    )

    assert pipeline.stage_named(REFERENCE_ENCODE_STAGE).factory.dtype == "float32"
    assert stages.resolve_audio_vae_dtype("auto") == torch.float32
    torch.testing.assert_close(
        torch.cat((*opening, *closing)), complete, rtol=1e-3, atol=1e-3
    )
    with pytest.raises(ValueError, match="requires float32 on cpu"):
        stages.create_audio_decode_executor("unused", gpu_id=0, dtype="bfloat16")

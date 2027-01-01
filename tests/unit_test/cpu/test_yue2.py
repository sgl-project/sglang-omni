# SPDX-License-Identifier: Apache-2.0
"""CPU engine contracts for YuE2."""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
import soundfile as sf
import torch
from safetensors.torch import save_file
from sglang.srt.arg_groups.model_override_base import resolved_view

from sglang_omni.models.yue2 import config, engine_builder, stages
from sglang_omni.models.yue2.config import Yue2PipelineConfig
from sglang_omni.models.yue2.engine_builder import Yue2EngineBuilder
from sglang_omni.models.yue2.layers import Yue2ModelConfig
from sglang_omni.models.yue2.model import Yue2Model
from sglang_omni.models.yue2.model_runner import Yue2ModelRunner
from sglang_omni.models.yue2.request import CODEC_OFFSET, TEXT_END, SamplingConfig
from sglang_omni.models.yue2.runtime import Yue2Runtime
from sglang_omni.models.yue2.sglang_request_builder import Yue2ARRequestData
from sglang_omni.models.yue2.vae import DecoderConfig, VaeConfig, Yue2Vae
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.scheduling import bootstrap, sglang_backend
from sglang_omni.utils.port_claim import claim_tcp_port, release_tcp_port


@pytest.fixture
def checkpoints(tmp_path: Path) -> tuple[str, str]:
    model_config = Yue2ModelConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        intermediate_size=64,
        max_position_embeddings=1024,
        max_latent_frames=1024,
    )
    vae_config = VaeConfig(
        decoder_config=DecoderConfig(channels=2, c_mults=[1, 2], strides=[2, 2]),
        downsampling_ratio=4,
    )
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(7)
        modules = {
            "model": (Yue2Model(model_config), model_config),
            "vae": (Yue2Vae(vae_config), vae_config),
        }
    for name, (module, config) in modules.items():
        (tmp_path / name).mkdir()
        save_file(module.state_dict(), tmp_path / name / "model.safetensors")
        (tmp_path / name / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["YuE2ForCausalLM"],
                    "model_type": "yue2",
                    **config.model_dump(),
                }
            )
        )
    ranks = [
        bytes([rank]) if rank < 256 else b"\xff" + rank.to_bytes(3, "big")
        for rank in range(TEXT_END)
    ]
    (tmp_path / "model" / "qwen.tiktoken").write_text(
        "".join(
            f"{base64.b64encode(token).decode()} {rank}\n"
            for rank, token in enumerate(ranks)
        )
    )
    return str(tmp_path / "model"), str(tmp_path / "vae")


@pytest.fixture
def restored_torch_settings() -> Iterator[None]:
    flags = (
        (torch.backends.cudnn, "benchmark"),
        (torch.backends.cudnn, "deterministic"),
        (torch.backends.cudnn, "allow_tf32"),
        (torch.backends.cuda.matmul, "allow_tf32"),
        (torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction"),
    )
    values = [getattr(backend, name) for backend, name in flags]
    matmul_precision = torch.get_float32_matmul_precision()
    yield
    for (backend, name), value in zip(flags, values, strict=True):
        setattr(backend, name, value)
    torch.set_float32_matmul_precision(matmul_precision)


@pytest.mark.usefixtures("restored_torch_settings")
def test_acoustic_stage_renders_from_a_checkpoint_on_cpu(
    monkeypatch: pytest.MonkeyPatch, checkpoints: tuple[str, str]
) -> None:
    monkeypatch.setattr(stages, "current_platform", CPUOmniPlatform())
    model_path, vae_path = checkpoints

    scheduler = stages.create_acoustic_executor(
        model_path,
        vae_path=vae_path,
        vae_core_frames=16,
        vae_halo_frames=64,
        fuse_projections=False,
        fused_kernels=False,
        share_ar_weights=True,
        device="cpu",
    )
    runtime: Yue2Runtime = scheduler.runtime
    semantic_tokens = [CODEC_OFFSET + token for token in range(40)]
    songs = [
        runtime.render([1, 2, 3], semantic_tokens, seed, 2, lambda: False)
        for seed in (42, 42, 7)
    ]

    assert runtime.model.llm2vae.weight.dtype is torch.bfloat16
    assert next(runtime.vae.parameters()).dtype is torch.float32
    assert songs[0].shape == (2, 40 * 4)
    assert torch.isfinite(songs[0]).all() and songs[0].abs().max() > 0
    assert torch.equal(songs[0], songs[1])
    assert not torch.equal(songs[0], songs[2])


def test_cpu_host_without_the_cpu_engine_is_told_how_to_enable_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stages, "current_platform", CUDAOmniPlatform())

    with pytest.raises(ValueError, match="SGLANG_USE_CPU_ENGINE=1"):
        engine_builder.create_ar_executor("model", max_concurrency=1, device="cpu")


@pytest.mark.parametrize(
    ("option", "shared_weights_dir", "fused_kernels"),
    [("shared_weights_dir", "weights", False), ("fused_kernels", None, True)],
)
def test_cpu_acoustic_stage_refuses_cuda_options_before_loading(
    monkeypatch: pytest.MonkeyPatch,
    option: str,
    shared_weights_dir: str | None,
    fused_kernels: bool,
) -> None:
    load_runtime = Mock()
    monkeypatch.setattr(stages, "current_platform", CPUOmniPlatform())
    monkeypatch.setattr(Yue2Runtime, "from_pretrained", load_runtime)

    with pytest.raises(ValueError, match=option):
        stages.create_acoustic_executor(
            "model",
            vae_path="vae",
            vae_core_frames=16,
            vae_halo_frames=64,
            fuse_projections=False,
            fused_kernels=fused_kernels,
            share_ar_weights=True,
            shared_weights_dir=shared_weights_dir,
            device="cpu",
        )

    load_runtime.assert_not_called()


@pytest.mark.parametrize(
    ("stage", "option", "value"),
    [
        (0, "shared_weights_dir", "weights"),
        (1, "shared_weights_dir", "weights"),
        (1, "fused_kernels", True),
    ],
)
def test_cpu_pipeline_refuses_cuda_options_before_starting_workers(
    monkeypatch: pytest.MonkeyPatch, stage: int, option: str, value: str | bool
) -> None:
    settings = Yue2PipelineConfig(model_path="model").model_dump()
    settings["stages"][stage]["factory"][option] = value

    monkeypatch.setattr(config, "current_platform", CUDAOmniPlatform())
    Yue2PipelineConfig.model_validate(settings)
    monkeypatch.setattr(config, "current_platform", CPUOmniPlatform())
    stage_name = settings["stages"][stage]["name"]
    with pytest.raises(ValueError, match=f"{stage_name}.factory.{option}"):
        Yue2PipelineConfig.model_validate(settings)


def test_cpu_ar_stage_refuses_to_share_weights_before_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build_engine = Mock()
    monkeypatch.setattr(stages, "current_platform", CPUOmniPlatform())
    monkeypatch.setattr(Yue2EngineBuilder, "build", build_engine)

    with pytest.raises(ValueError, match="shared_weights_dir"):
        engine_builder.create_ar_executor(
            "model", max_concurrency=1, shared_weights_dir="weights", device="cpu"
        )

    build_engine.assert_not_called()


def test_cpu_ar_stage_requires_sglang_to_select_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stages, "current_platform", CPUOmniPlatform())
    monkeypatch.setattr(
        engine_builder,
        "srt_platforms",
        SimpleNamespace(current_platform=CUDAOmniPlatform()),
    )

    with pytest.raises(ValueError, match="both SGLang-Omni and SGLang to select CPU"):
        engine_builder.create_ar_executor("model", max_concurrency=1, device="cpu")


@pytest.mark.skipif(
    not current_platform.is_cpu(), reason="needs SGLANG_USE_CPU_ENGINE=1"
)
def test_ar_stage_starts_on_cpu_by_default(
    monkeypatch: pytest.MonkeyPatch, checkpoints: tuple[str, str]
) -> None:
    model_path, _ = checkpoints
    build_server_args = Mock(wraps=sglang_backend.build_sglang_server_args)
    create_infrastructure = Mock(return_value=(False, [Mock() for _ in range(5)]))
    scheduler = object()
    monkeypatch.setattr(sglang_backend, "build_sglang_server_args", build_server_args)
    monkeypatch.setattr(
        bootstrap,
        "create_sglang_infrastructure_defer_cuda_graph",
        create_infrastructure,
    )
    monkeypatch.setattr(sglang_backend, "SGLangOutputProcessor", Mock())
    monkeypatch.setattr(
        Yue2EngineBuilder, "make_adapters", lambda self, model: (None, None)
    )
    create_scheduler = Mock(return_value=scheduler)
    monkeypatch.setattr(engine_builder, "Yue2Scheduler", create_scheduler)

    started = engine_builder.create_ar_executor(model_path, max_concurrency=16)

    assert started is scheduler
    assert create_scheduler.call_args.kwargs["enable_async_decode"] is False
    server_args = resolved_view(create_infrastructure.call_args.args[0])
    assert server_args.device == "cpu"
    assert server_args.dtype == "bfloat16"
    assert server_args.max_total_tokens == engine_builder.DEFAULT_KV_CACHE_TOKENS
    assert "mem_fraction_static" not in build_server_args.call_args.kwargs


@pytest.mark.skipif(
    not current_platform.is_cpu(), reason="needs SGLANG_USE_CPU_ENGINE=1"
)
def test_mixed_case_float32_override_is_refused_before_the_engine_is_built(
    monkeypatch: pytest.MonkeyPatch, checkpoints: tuple[str, str]
) -> None:
    create_infrastructure = Mock()
    monkeypatch.setattr(engine_builder, "cpu_has_amx_support", lambda: True)
    monkeypatch.setattr(
        bootstrap,
        "create_sglang_infrastructure_defer_cuda_graph",
        create_infrastructure,
    )

    with pytest.raises(ValueError, match="bfloat16 backbone"):
        engine_builder.create_ar_executor(
            checkpoints[0],
            max_concurrency=1,
            server_args_overrides={"dtype": "Float32"},
        )
    create_infrastructure.assert_not_called()


@pytest.mark.skipif(
    not current_platform.is_cpu(), reason="needs SGLANG_USE_CPU_ENGINE=1"
)
def test_server_generates_a_song_from_a_small_checkpoint_on_cpu(
    request: pytest.FixtureRequest, checkpoints: tuple[str, str], tmp_path: Path
) -> None:
    model_path, vae_path = checkpoints
    port = claim_tcp_port()
    request.addfinalizer(lambda: release_tcp_port(port))
    log_path = tmp_path / "server.log"
    with log_path.open("w") as log:
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "sglang_omni.cli",
                "serve",
                "--model-path",
                model_path,
                "--yue2_acoustic.factory.vae_path",
                vae_path,
                "--yue2_acoustic.factory.vae_halo_frames",
                "64",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "SGLANG_OMNI_STRICT_PORT": "1"},
            start_new_session=True,
        )
    try:
        with httpx.Client(
            base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=120
        ) as client:
            deadline = time.monotonic() + 300
            while True:
                assert server.poll() is None, log_path.read_text()
                probe_timeout = min(3.0, deadline - time.monotonic())
                assert probe_timeout > 0, log_path.read_text()
                try:
                    if client.get("/health", timeout=probe_timeout).status_code == 200:
                        assert time.monotonic() < deadline, log_path.read_text()
                        break
                    else:
                        pass
                except httpx.TransportError:
                    pass
                time.sleep(1)
            response = client.post(
                "/v1/audio/speech",
                json={
                    "model": model_path,
                    "input": "Sing",
                    "instructions": "pop",
                    "seed": 42,
                    "response_format": "wav",
                    "max_new_tokens": 16,
                    "stage_params": {
                        "synthesis": {
                            "abc_max_tokens": 8,
                            "ode_steps": 2,
                            "cfg_scale": 1.5,
                        }
                    },
                },
            )
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()

    assert response.status_code == 200, log_path.read_text()
    audio, sample_rate = sf.read(io.BytesIO(response.content), always_2d=True)
    assert sample_rate == 48000
    assert audio.shape == (16 * 4, 2)
    assert audio.any(), "YuE2 returned a silent WAV"


@pytest.mark.parametrize(
    ("device", "uses_lookahead"), [("cpu", False), ("cuda:0", True)]
)
def test_decode_lookahead_is_off_only_on_cpu(device: str, uses_lookahead: bool) -> None:
    builder = Yue2EngineBuilder(max_running_requests=16)
    builder.device = device

    assert builder.extra_scheduler_kwargs() == {"enable_async_decode": uses_lookahead}


@pytest.mark.parametrize(
    ("platform", "expected_memory_fraction"),
    [(CPUOmniPlatform(), None), (CUDAOmniPlatform(), 0.5)],
    ids=["cpu", "cuda"],
)
def test_gpu_memory_fraction_does_not_reach_the_cpu_engine(
    monkeypatch: pytest.MonkeyPatch,
    platform: CPUOmniPlatform | CUDAOmniPlatform,
    expected_memory_fraction: float | None,
) -> None:
    monkeypatch.setattr(engine_builder, "current_platform", platform)

    defaults = Yue2EngineBuilder(max_running_requests=16).generation_defaults(
        dtype="bfloat16"
    )

    assert defaults.get("mem_fraction_static") == expected_memory_fraction


@pytest.mark.parametrize(
    ("platform", "has_amx", "dtype", "is_rejected"),
    [
        (CPUOmniPlatform(), True, "float32", True),
        (CPUOmniPlatform(), True, "float", True),
        (CPUOmniPlatform(), True, "Float32", True),
        (CPUOmniPlatform(), True, "bfloat16", False),
        (CPUOmniPlatform(), False, "float32", False),
        (CUDAOmniPlatform(), True, "float32", False),
    ],
    ids=[
        "amx-float32",
        "amx-float",
        "amx-mixed-case",
        "amx-bfloat16",
        "no-amx-float32",
        "cuda-float32",
    ],
)
def test_amx_engine_refuses_a_float32_backbone(
    monkeypatch: pytest.MonkeyPatch,
    platform: CPUOmniPlatform | CUDAOmniPlatform,
    has_amx: bool,
    dtype: str,
    is_rejected: bool,
) -> None:
    monkeypatch.setattr(engine_builder, "current_platform", platform)
    monkeypatch.setattr(engine_builder, "cpu_has_amx_support", lambda: has_amx)
    builder = Yue2EngineBuilder(max_running_requests=16)
    server_args = SimpleNamespace(dtype=dtype)

    if is_rejected:
        with pytest.raises(ValueError, match="bfloat16 backbone"):
            builder.validate_before_infrastructure(server_args)
    else:
        builder.validate_before_infrastructure(server_args)


@pytest.mark.skipif(
    not current_platform.is_cpu(), reason="needs SGLANG_USE_CPU_ENGINE=1"
)
def test_batched_rows_sample_like_single_rows_on_cpu() -> None:
    logits = torch.randn(
        (4, 184704), generator=torch.Generator().manual_seed(0), dtype=torch.float32
    ).to(torch.bfloat16)

    def members() -> list[Yue2ARRequestData]:
        return [
            Yue2ARRequestData(
                sampling=SamplingConfig(),
                sampling_seed=100 + index,
                generated_tokens=300 + 7 * index,
            )
            for index in range(4)
        ]

    together = Yue2ModelRunner.sample_group(logits, members(), "semantic", False)
    alone = [
        Yue2ModelRunner.sample_group(
            logits[index : index + 1], [member], "semantic", False
        ).item()
        for index, member in enumerate(members())
    ]

    assert together.tolist() == alone

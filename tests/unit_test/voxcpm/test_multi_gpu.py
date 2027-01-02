# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from queue import Empty
from unittest.mock import MagicMock, Mock, call, patch

import pytest
import torch
from torch.testing import assert_close

from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.runtime import resolve_stage_factory_args as resolve
from sglang_omni.models.voxcpm2.config import VoxCPM2PipelineConfig
from sglang_omni.models.voxcpm.config import VoxCPMPipelineConfig
from sglang_omni.models.voxcpm_common import audio_vae_arena as audio
from sglang_omni.models.voxcpm_common import core, engine_builder, kernels, model_runner
from sglang_omni.models.voxcpm_common.audio_vae import AudioVAEV2, Snake1d
from sglang_omni.pipeline import runtime_config as runtime
from sglang_omni.pipeline.mp_runner import build_stage_groups as build
from tests.unit_test.fixtures.accelerator import require_cuda
from tests.unit_test.fixtures.pipeline_fakes import FakeMpContext as FakeMP

CONFIGS = Path(__file__).resolve().parents[3] / "examples" / "configs"
DP = "--processes.pipeline.num_replicas 2 --processes.pipeline.replica_devices"
Builder = engine_builder.VoxCPMEngineBuilder
vae_graph = partial(audio.AudioVAEGraphRunner, batch_sizes=[1], patch_size=2)
rope = partial(kernels.apply_fused_causal_rotary_embedding, num_heads=2, num_kv_heads=1)


@pytest.mark.parametrize("config_class", [VoxCPMPipelineConfig, VoxCPM2PipelineConfig])
def test_voxcpm_configs_reject_tp_size_above_one(config_class: type) -> None:
    manager = ConfigManager(config_class(model_path="checkpoint"))
    flags = dict(tp_size=2, gpu=[0, 1], process="engine")
    with pytest.raises(ValueError, match="tp_size=1.*num_replicas.*replica_devices"):
        manager.merge_config({f"tts_engine.{k}": v for k, v in flags.items()})


@pytest.mark.parametrize("is_cpu", [True, False])
@pytest.mark.parametrize("name", ["voxcpm1", "voxcpm", "voxcpm2"])
@pytest.mark.parametrize("n", [1, 2])
def test_voxcpm_replica2_example_configs_expand_and_resolve_gpu_ids(name, n, is_cpu):
    count = patch.object(runtime, "visible_device_count", lambda: None if is_cpu else 2)
    with patch.object(core.current_platform, "is_cpu", lambda: is_cpu), count:
        base = cfg = ConfigManager.from_file(str(CONFIGS / f"{name}.yaml")).config
        if n == 2:
            cfg = ConfigManager.from_file(str(CONFIGS / f"{name}_replica2.yaml")).config
            assert type(cfg) is type(base) and cfg.model_path == base.model_path
        with (rt := runtime.prepare_pipeline_runtime(cfg)).runtime_dir:
            keys = "stages_cfg endpoints placement_plan process_plan replica_topology"
            groups = build(cfg, FakeMP(), **{k: getattr(rt, k) for k in keys.split()})
        assert len(groups) == n
        stages = {s.name: s for s in rt.stages_cfg}
        for i, (prep, tts) in enumerate(group.specs for group in groups):
            suffix = f"@r{i}" if n > 1 else ""
            assert prep.stage_name == f"preprocessing{suffix}" and prep.gpu_id is None
            assert tts.stage_name == f"tts_engine{suffix}" and tts.gpu_id == i
            args = resolve(stages[tts.stage_name], cfg, gpu_id=tts.gpu_id)
            assert tts.factory_arg_defaults["gpu_id"] == i == args["gpu_id"]
            assert args["variant"] == base.stage_named("tts_engine").factory.variant


@patch.object(runtime, "visible_device_count", lambda: 2)
def test_voxcpm_cli_dotted_flags_configure_multi_gpu_replicas_and_fill_requests():
    cm = ConfigManager.from_file(str(CONFIGS / "voxcpm2.yaml"))
    args = cm.parse_extra_args(f"{DP} 0,1 --processes.pipeline.fill_requests 4".split())
    with (rt := runtime.prepare_pipeline_runtime(cm.merge_config(args))).runtime_dir:
        p = rt.logical_process_plan.get("pipeline")
        gpus = {s.name: s.gpu for s in rt.stages_cfg if s.gpu is not None}
    assert (p.num_replicas, p.replica_devices, p.fill_requests) == (2, ((0,), (1,)), 4)
    assert gpus == {"tts_engine@r0": 0, "tts_engine@r1": 1}


def test_same_gpu_replicas_require_and_accept_memory_fraction() -> None:
    manager = ConfigManager.from_file(str(CONFIGS / "voxcpm2.yaml"))
    flags = manager.parse_extra_args(f"{DP} 0,0".split())
    with pytest.raises(ValueError, match="gpu_memory_fraction"):
        runtime.prepare_pipeline_runtime(manager.merge_config(flags))
    config = manager.merge_config([*flags, ("tts_engine.gpu_memory_fraction", "0.45")])
    with (rt := runtime.prepare_pipeline_runtime(config)).runtime_dir:
        assert rt.placement_plan.gpus[0].total_gpu_memory_fraction == pytest.approx(0.9)
        assert len(engines := [s for s in rt.stages_cfg if s.gpu is not None]) == 2
        for stage in engines:
            args = resolve(stage, config, gpu_id=stage.gpu)
            assert args["total_gpu_memory_fraction"] == 0.45


def test_engine_builder_forwards_declared_gpu_memory_fraction() -> None:
    assert Builder(variant="voxcpm").infra_kwargs() == {}
    builder = Builder(variant="voxcpm2", total_gpu_memory_fraction=0.45)
    assert builder.infra_kwargs() == {"total_gpu_memory_fraction": 0.45}


@pytest.fixture(name="op")
def operations(monkeypatch: pytest.MonkeyPatch) -> Mock:
    log = Mock(patch=monkeypatch.setattr)

    @contextmanager
    def guard(dev: torch.device) -> Iterator[None]:
        log.enter(dev)
        try:
            yield
        finally:
            log.leave()

    for module in (engine_builder, audio, core, kernels, model_runner):
        monkeypatch.setattr(module, "device_guard", guard)
    return log


@pytest.mark.parametrize("device", ["cuda", "cuda:1", "xpu:1", "cpu", "mps"])
def test_voxcpm_setup_model_guards_and_synchronizes_target_device(device, op):
    worker, dev = MagicMock(), torch.device(device)
    model = worker.model_runner.model.model
    model.prepare_for_inference, model.attach_audio_vae_arena = op.prepare, op.attach
    vae = MagicMock(optimize_for_inference=op.optimize, decode=op.decode)
    op.patch(engine_builder, "load_voxcpm_tokenizer", Mock())
    op.patch(engine_builder, "AudioVAEV2", Mock(return_value=vae))
    op.patch(torch, "zeros", Mock(return_value="latents"))
    op.patch(torch, "get_device_module", Mock(return_value=op))
    args = dict(checkpoint_dir="checkpoint", gpu_id=dev.index or 0, server_args=Mock())
    Builder(variant="voxcpm2").setup_model(model_worker=worker, device=device, **args)
    warmup = [call.prepare(compile_local=True), call.optimize(cast_decoder_bf16=True)]
    decode = [call.attach(), call.decode("latents"), call.synchronize(device)]
    expected = [call.enter(dev), *warmup, *decode, call.leave()]
    assert op.mock_calls == ([] if device in {"cpu", "mps"} else expected)


def small_diffusion_model(d: torch.device) -> core.VoxCPMCore:
    m = core.VoxCPMCore.__new__(core.VoxCPMCore)
    torch.nn.Module.__init__(m)
    m.hidden_size, m.patch_size, m.feat_dim, m.version = 4, 2, 2, "v1"
    m.state_pool = core.VoxCPMRequestStatePool(1, 4, 2, 2, device=d, dtype=torch.float)
    m.lm_to_dit_proj = m.res_to_dit_proj = torch.nn.Identity()
    m.stop_proj = m.stop_actn = m.stop_head = torch.nn.Identity()
    m.feat_encoder, m.enc_to_lm_proj = torch.nn.Flatten(1), torch.nn.Identity()
    estimator = Mock(return_value=torch.ones(2, 2, 2, device=d))
    dims = dict(feat_dim=2, patch_size=2, inference_timesteps=2)
    m.feat_decoder = core.UnifiedCFM(estimator, mean_mode=False, version="v1", **dims)
    return m


def test_audio_vae_graph_runner_and_diffusion_graphs_guard_target_device(op):
    d = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target = (model := small_diffusion_model(d)).state_pool.feedback.device
    graph = Mock(core.DeviceGraphBackend, graph_pool_handle=op.pool, capture=op.capture)
    graph.capture.return_value = nullcontext(Mock())
    op.patch(core.current_platform, "get_device_graph_backend", lambda device: graph)
    op.patch(torch, "get_device_module", Mock(return_value=MagicMock(Stream=op.stream)))
    model.init_diffusion_graphs([1])
    vae = Mock(storage=torch.zeros(1, device=d), spare_slot=1, reset_slot=op.reset_slot)
    vae.decode_step.return_value = torch.zeros(1, 1, device=d)
    vae_graph(vae, latent_dim=2, audio_sample_count=1, backend=graph).reset_slot(0)
    assert op.enter.call_args_list == [call(target)] * 3
    order = "enter pool stream capture leave enter stream pool capture leave"
    assert [c[0] for c in op.method_calls] == f"{order} enter reset_slot leave".split()


def test_voxcpm_fused_triton_launchers_guard_tensor_device(op: Mock) -> None:
    x = torch.ones(1, 2, 4, device="cuda" if torch.cuda.is_available() else "cpu")
    op.patch(kernels, "triton", Mock(cdiv=Mock(return_value=1)))
    for name, launch in (
        ("snake1d_forward", op.snake),
        ("causal_rotary_embedding", op.rotary),
    ):
        kernel = MagicMock(**{"__getitem__.return_value": launch})
        op.patch(kernels, f"{name}_kernel", kernel, False)
    alpha = x.new_ones(2)
    kernels.apply_fused_snake1d(x, alpha, alpha)
    rope(x.new_zeros(1, dtype=torch.long), x, x[:, :1], x[0], x[0], head_dim=4)
    assert op.enter.call_args_list == [call(x.device)] * 2
    names = [entry[0] for entry in op.method_calls]
    assert names == "enter snake leave enter rotary leave".split()


@pytest.mark.parametrize("d", ["cuda:1", "xpu:1", "cpu", "mps"])
def test_voxcpm_model_runner_emitter_thread_binds_device_when_streams_supported(d, op):
    worker, dev = MagicMock(gpu_id=0), torch.device(d)
    worker.model_runner.model.model.state_pool.feedback.device = dev
    op.patch(core.current_platform, "get_device", lambda index: torch.device("cpu"))
    op.patch(torch, "get_device_module", Mock(return_value=op))
    with patch.object(model_runner, "threading", Event=threading.Event):
        with patch.multiple(torch, empty=Mock(), empty_like=Mock()):
            runner = model_runner.VoxCPMModelRunner(worker, Mock())
    ev = [call.Event()] * (model_runner.AUDIO_RING_SLOT_COUNT + 2)
    assert op.mock_calls == ([] if d == "cpu" else [call.enter(dev), *ev, call.leave()])
    op.reset_mock()
    runner.emit_queue, barrier = op.queue, threading.Event()
    runner.emit_queue.get.side_effect = [barrier, Empty]
    pytest.raises(Empty, runner.emit_audio_loop)
    bind = [call.set_device(dev)] if d in {"cuda:1", "xpu:1"} else []
    assert barrier.is_set() and op.mock_calls == bind + [call.queue.get()] * 2


@pytest.mark.accelerator
@pytest.mark.multi_gpu
@torch.no_grad()
def test_voxcpm_cuda_non_zero_device_graphs_and_triton_parity() -> None:
    require_cuda(min_devices=2)
    assert kernels.HAS_TRITON
    dev = torch.device("cuda:1")
    with torch.cuda.device(0):
        torch.manual_seed(17)
        act = Snake1d(2).to(dev)
        x, alpha = torch.randn(1, 2, 32, device=dev), act.alpha.flatten()
        assert_close(kernels.apply_fused_snake1d(x, alpha, alpha.reciprocal()), act(x))
        assert torch.cuda.current_device() == 0
        shape = dict(num_attention_heads=2, hidden_size=32, max_position_embeddings=8)
        r = core.MiniCPMLongRoPE(shape, version="v2").to(dev)
        p = torch.tensor([3, 1], device=dev)
        q, k = (torch.randn(2, size, device=dev) for size in (32, 16))
        assert_close(rope(p, q, k, r.cos_cached, r.sin_cached, head_dim=16), r(p, q, k))
        assert torch.cuda.current_device() == 0
        model = small_diffusion_model(dev)
        model.init_diffusion_graphs([1])
        assert torch.cuda.current_device() == 0
        graph, inputs, *outputs = model.diffusion_graphs[1]
        inputs["z_noise"].normal_()
        inputs["hidden_states"].normal_()
        eager = model.run_diffusion(**inputs, inference_timesteps=2)
        graph.replay()
        assert_close(tuple(outputs), eager)
        assert torch.cuda.current_device() == 0
        assert (api := core.current_platform.get_device_graph_backend(dev)) is not None
        encoder = dict(encoder_dim=16, encoder_rates=[2])
        vae = AudioVAEV2(**encoder, latent_dim=4, decoder_dim=32, decoder_rates=[2, 2])
        vae.to(dev).eval().optimize_for_inference()
        arena = audio.AudioVAEStateArena(vae, slot_count=2)
        sizes = dict(latent_dim=4, audio_sample_count=2 * vae.decoder_chunk_size)
        runner = vae_graph(arena, backend=api, **sizes)
        assert torch.cuda.current_device() == 0
        slot = runner.entry_for(1)
        wave = arena.decode_step(slot.latents_bct.normal_(), slot.slot_indices.zero_())
        pcm = wave.flatten(1).clamp(-1, 1).mul(32767).to(torch.int16)
        runner.stream.wait_stream(torch.cuda.current_stream(dev))
        runner.reset_slot(0)
        with torch.cuda.stream(runner.stream):
            slot.graph.replay()
        runner.stream.synchronize()
        assert torch.equal(slot.pcm16_samples, pcm) and torch.cuda.current_device() == 0

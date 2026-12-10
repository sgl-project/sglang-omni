# SPDX-License-Identifier: Apache-2.0
"""CPU tests for Ming 3 TTS (no accelerator required).

These drive CPUOmniPlatform directly instead of reading current_platform, so the
CPU contract is checked on accelerator hosts too, where a
current_platform-based test would silently pass on the accelerator path.
"""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from sglang_omni.model_runner import model_worker as model_worker_module
from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.models.ming3_tts import config as config_module
from sglang_omni.models.ming3_tts import stages as engine_module
from sglang_omni.models.ming3_tts import vocoder as vocoder_module
from sglang_omni.models.ming3_tts.config import Ming3TTSPipelineConfig, default_stages
from sglang_omni.models.ming3_tts.model_runner import Ming3TTSRequestData
from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY
from sglang_omni.modules.ming_audio.vae.configuration_audio_vae import AudioVAEconfig
from sglang_omni.modules.ming_audio.vae.modeling_audio_vae import AudioVAE
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling import bootstrap
from sglang_omni.scheduling.generation_batch_policy import CudaGraphBackend
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler

CHECKPOINT_ARCHITECTURE = "LingV3TTSForConditionalGeneration"
LATENT_DIM = 4
SAMPLE_RATE = 44100
DENSE_CHECKPOINT_CONFIG = {
    "model_type": "dense",
    "audio_tokenizer_config": {"enc_kwargs": {"latent_dim": LATENT_DIM}},
}


def tiny_audio_vae() -> AudioVAE:
    """An AudioVAE small enough to decode in a unit test, on CPU."""
    backbone = {
        "_attn_implementation": "sdpa",
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "num_hidden_layers": 1,
        "max_position_embeddings": 512,
        "sliding_window": 64,
        "use_sliding_window": True,
        "max_window_layers": 0,
        "vocab_size": 1,
    }
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        return AudioVAE(
            AudioVAEconfig(
                sample_rate=SAMPLE_RATE,
                patch_size=4,
                enc_kwargs={
                    "backbone": {**backbone, "num_hidden_layers": 4},
                    "input_dim": LATENT_DIM,
                    "latent_dim": LATENT_DIM,
                },
                dec_kwargs={
                    "backbone": backbone,
                    "output_dim": LATENT_DIM,
                    "latent_dim": LATENT_DIM,
                },
            )
        ).eval()


def test_ming3_tts_is_registered_in_a_cpu_only_image() -> None:
    """The CPU dependency set must carry the acoustic and AudioVAE packages.

    Importing the engine and vocoder modules at the top of this file is what
    pulls x_transformers and diffusers in, so a pyproject_cpu.toml that drops
    either one fails this module's collection instead of failing when a CPU
    worker binds a port.
    """
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config(CHECKPOINT_ARCHITECTURE)
        is Ming3TTSPipelineConfig
    )


@pytest.mark.parametrize("dense", [False, True])
def test_cpu_engine_stage_bounds_the_kv_pool_in_bytes(
    monkeypatch: pytest.MonkeyPatch, dense: bool
) -> None:
    """A CPU KV pool is sized from host RAM, so mem_fraction_static alone claimed
    hundreds of gigabytes of a large Xeon's memory. The pool takes the byte
    budget the schema makes authoritative, which a colocation plan can still
    replace, and keeps deferring to the fraction on an accelerator.
    """
    monkeypatch.setattr(config_module, "current_platform", CPUOmniPlatform())
    engine_stage = next(
        stage for stage in default_stages(dense) if stage.name == "tts_engine"
    )

    assert engine_stage.engine.kv_cache_bytes == config_module.CPU_KV_CACHE_BYTES
    assert engine_stage.engine.mem_fraction_static is None
    assert engine_stage.engine.max_total_tokens is None

    monkeypatch.setattr(config_module, "current_platform", CUDAOmniPlatform())
    accelerator_stage = next(
        stage for stage in default_stages(dense) if stage.name == "tts_engine"
    )

    assert accelerator_stage.engine.kv_cache_bytes is None
    assert accelerator_stage.engine.mem_fraction_static == 0.75


def test_cpu_engine_factory_leaves_every_graph_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stage defaults ask for decode and prefill graphs that a CPU engine
    cannot record, which SGLang only reports once capture starts.
    """
    monkeypatch.setattr(config_module, "current_platform", CPUOmniPlatform())
    engine_stage = next(
        stage for stage in default_stages(True) if stage.name == "tts_engine"
    )

    assert engine_stage.engine.disable_cuda_graph is True

    monkeypatch.setattr(engine_module, "resolve_checkpoint", lambda path: path)
    monkeypatch.setattr(
        engine_module, "load_checkpoint_config", lambda path: DENSE_CHECKPOINT_CONFIG
    )
    captured: dict[str, object] = {}

    class StopBeforeInfrastructure(Exception):
        pass

    def build_server_args(checkpoint: str, **arguments: object) -> None:
        captured.update(arguments)
        raise StopBeforeInfrastructure

    monkeypatch.setattr(engine_module, "build_sglang_server_args", build_server_args)
    with pytest.raises(StopBeforeInfrastructure):
        engine_module.create_tts_engine_executor(
            "checkpoint",
            max_seq_len=4096,
            enable_acoustic_graph=True,
            prefill_graph_token_counts=[64, 128],
            prefill_graph_max_requests=32,
            enable_async_decode=True,
            enable_fused_flow_head=True,
            device="cpu",
            server_args_overrides=engine_stage.engine.overrides(),
        )

    assert captured["disable_cuda_graph"] is True
    assert "cuda_graph_bs_prefill" not in captured
    assert "cuda_graph_backend_prefill" not in captured


def test_cpu_engine_result_carries_latents_without_a_side_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """torch.cpu.Stream takes no device, so the side stream the result copy runs
    on used to raise TypeError while the CPU stage was still being built.
    """
    monkeypatch.setattr(
        engine_module, "resolve_concrete_device", lambda *arguments: torch.device("cpu")
    )
    monkeypatch.setattr(engine_module, "resolve_checkpoint", lambda path: path)
    monkeypatch.setattr(
        engine_module, "load_checkpoint_config", lambda path: DENSE_CHECKPOINT_CONFIG
    )
    monkeypatch.setattr(
        engine_module,
        "build_sglang_server_args",
        lambda *arguments, **keywords: SimpleNamespace(
            max_running_requests=32,
            cuda_graph_config=SimpleNamespace(
                prefill=SimpleNamespace(backend=CudaGraphBackend.DISABLED)
            ),
        ),
    )
    monkeypatch.setattr(
        engine_module,
        "create_sglang_infrastructure",
        lambda *arguments, **keywords: (None, None, None, None, None),
    )
    monkeypatch.setattr(
        engine_module, "get_tokenizer", lambda *arguments, **keywords: None
    )
    monkeypatch.setattr(engine_module, "Ming3TTSModelRunner", Mock())
    scheduler_factory = Mock()
    monkeypatch.setattr(engine_module, "OmniScheduler", scheduler_factory)

    engine_module.create_tts_engine_executor(
        "checkpoint",
        max_seq_len=4096,
        enable_acoustic_graph=False,
        enable_dense_streaming=True,
        use_streaming_vocoder=False,
        device="cpu",
    )

    generated_latents = torch.randn(
        5, 1, LATENT_DIM, generator=torch.Generator().manual_seed(19)
    )
    request = Ming3TTSRequestData(
        stage_payload=StagePayload(
            "speech", OmniRequest("text", params={"stream": False}), {}
        ),
        input_ids=torch.tensor([1, 2]),
        output_ids=[3] * 5,
        speaker_embedding=torch.zeros(LATENT_DIM),
        speaker_position=0,
        sampling_temperature=0.0,
        noise_generator=torch.Generator(),
        latent_history=torch.zeros(1, LATENT_DIM),
        latents=list(generated_latents),
        finish_reason="stop",
    )
    result = scheduler_factory.call_args.kwargs["result_adapter"](request)

    assert result.data["latents"].device.type == "cpu"
    assert result.data["latents"].dtype == torch.float32
    torch.testing.assert_close(result.data["latents"], generated_latents)


def test_cpu_bootstrap_restores_the_rank_cores_of_the_stage_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SGLang binds this thread to the engine rank's first core while it builds a
    CPU worker, and every thread the stage started afterwards inherited that one
    core, which left synthesis running on a single CPU. The thread goes back to
    the cores its own rank was assigned, not to every core the stage may use.
    """
    stage_cpu_ids = os.sched_getaffinity(0)
    if len(stage_cpu_ids) < 3:
        pytest.skip("this host gives the test process too few cores to narrow")
    else:
        pass
    rank_cpu_ids = set(sorted(stage_cpu_ids)[:2])

    class StopAfterModelWorker(Exception):
        pass

    class UnpublishedContext:
        def is_config_namespace_published(self, namespace: str) -> bool:
            return False

    class CoreBindingWorker:
        """Narrows the calling thread the way SGLang's OpenMP binding does."""

        def __init__(self, **keywords: object) -> None:
            os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})

        @property
        def model_runner(self) -> None:
            raise StopAfterModelWorker

    monkeypatch.setattr(bootstrap, "current_platform", CPUOmniPlatform())
    monkeypatch.setattr(bootstrap, "get_context", lambda: UnpublishedContext())
    monkeypatch.setattr(
        bootstrap,
        "describe_sglang_runtime_configuration",
        lambda server_args, gpu_id: "CPU test runtime",
    )
    monkeypatch.setattr(model_worker_module, "ModelWorker", CoreBindingWorker)
    monkeypatch.setattr(
        model_worker_module, "ModelWorkerConfig", lambda **keywords: keywords
    )
    monkeypatch.delenv(bootstrap.CPU_OMP_THREADS_BIND, raising=False)
    monkeypatch.setattr(
        bootstrap,
        "get_cpu_ids_by_node",
        lambda: [",".join(str(cpu) for cpu in sorted(rank_cpu_ids)), "0"],
    )
    stage_intraop_threads = torch.get_num_threads()

    try:
        with pytest.raises(StopAfterModelWorker):
            bootstrap.create_sglang_infrastructure(
                SimpleNamespace(disable_cuda_graph=True, speculative_algorithm=None),
                gpu_id=0,
            )
        assert os.sched_getaffinity(0) == rank_cpu_ids
        assert torch.get_num_threads() <= len(rank_cpu_ids)
    finally:
        os.sched_setaffinity(0, stage_cpu_ids)
        torch.set_num_threads(stage_intraop_threads)


def test_cpu_model_runner_stages_unpinned_host_buffers() -> None:
    """Pinned host memory needs an accelerator allocator, so every acoustic step
    raised RuntimeError on a CPU-only build before the first latent was sampled.
    """

    class HostBufferRunner:
        """Only what pinned_pingpong reads, so no engine has to be built."""

        pinned_pingpong = ModelRunner.pinned_pingpong

        def __init__(self) -> None:
            self.device = torch.device("cpu")
            self.step_input_host_bufs: list[torch.Tensor] = []
            self.step_input_host_slot = 0

    runner = HostBufferRunner()
    first = runner.pinned_pingpong(
        "step_input_host_bufs",
        "step_input_host_slot",
        (4, 2),
        torch.float32,
        realloc_on_grow=True,
    )
    second = runner.pinned_pingpong(
        "step_input_host_bufs",
        "step_input_host_slot",
        (4, 2),
        torch.float32,
        realloc_on_grow=True,
    )

    assert not first.is_pinned()
    assert first.device.type == "cpu"
    assert first is not second


def test_cpu_vocoder_returns_one_finite_waveform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A CPU vocoder decodes a whole utterance at once: the streaming vocoder and
    the captured decoder transformer are both accelerator-only, so this stage
    must still answer with a serialized waveform.
    """
    monkeypatch.setattr(vocoder_module, "resolve_checkpoint", lambda path: ".")
    monkeypatch.setattr(
        vocoder_module, "load_checkpoint_config", lambda path: DENSE_CHECKPOINT_CONFIG
    )
    monkeypatch.setattr(
        vocoder_module,
        "load_audio_vae",
        lambda *arguments, **keywords: (
            tiny_audio_vae().to(dtype=torch.bfloat16),
            SAMPLE_RATE,
        ),
    )

    scheduler = vocoder_module.create_vocoder_executor(
        "checkpoint", graph_latent_steps=384, device="cpu"
    )
    assert isinstance(scheduler, SimpleScheduler)

    waveforms: dict[int, np.ndarray] = {}
    for latent_steps in (6, 12):
        payload = StagePayload(
            f"speech-{latent_steps}",
            OmniRequest("text", params={"stream": False}),
            {
                "latents": torch.randn(
                    latent_steps,
                    1,
                    LATENT_DIM,
                    generator=torch.Generator().manual_seed(3),
                ),
                "usage": {"prompt_tokens": 2, "completion_tokens": latent_steps},
                "finish_reason": "stop",
            },
        )
        loop = asyncio.new_event_loop()
        try:
            scheduler.run_single(
                IncomingMessage(
                    request_id=payload.request_id, type="new_request", data=payload
                ),
                loop,
            )
        finally:
            loop.close()
        response = next(
            message.data
            for message in scheduler.outbox.queue
            if message.type == "result" and message.request_id == payload.request_id
        )
        assert response.data["sample_rate"] == SAMPLE_RATE
        assert response.data["usage"]["completion_tokens"] == latent_steps
        waveforms[latent_steps] = np.frombuffer(
            response.data["audio_waveform"], dtype=np.float32
        )

    assert waveforms[6].size > 0
    assert all(np.isfinite(waveform).all() for waveform in waveforms.values())
    # The decoder emits a fixed number of samples per latent, with no streaming
    # buffer to carry a tail between requests.
    assert waveforms[12].size == 2 * waveforms[6].size

# SPDX-License-Identifier: Apache-2.0
"""Tests for the MOSS-TD Whisper encoder graph runner."""

from __future__ import annotations

import ast
import glob
import inspect
import os
import textwrap
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem
from sglang.srt.models.whisper import WhisperEncoder

from sglang_omni.models.moss_transcribe_diarize.encoder_cuda_graph import (
    WhisperEncoderCudaGraphRunner,
)
from sglang_omni.models.moss_transcribe_diarize.sglang_model import (
    MossTranscribeDiarizeForConditionalGeneration,
    VQAdaptor,
)
from sglang_omni.models.moss_transcribe_diarize.whisper_encoder import (
    PackedWhisperEncoder,
)
from sglang_omni.platforms import current_platform
from sglang_omni.utils.device import resolve_concrete_device
from sglang_omni.utils.port_claim import claim_tcp_port

pytestmark = pytest.mark.accelerator

DEVICE = resolve_concrete_device(None, 0)
DEVICE_MODULE = (
    torch.get_device_module(DEVICE) if DEVICE.type in ("cuda", "xpu", "npu") else None
)
GRAPH_BACKEND = (
    current_platform.get_device_graph_backend(DEVICE)
    if DEVICE_MODULE is not None and DEVICE_MODULE.is_available()
    else None
)
HAS_DEVICE_GRAPH = GRAPH_BACKEND is not None

CKPT_GLOB = os.environ.get(
    "MOSS_TD_TEST_MODEL_PATH",
    "/root/.cache/huggingface/hub/"
    "models--OpenMOSS-Team--MOSS-Transcribe-Diarize/snapshots/*/",
)

INPUT_FEATURE_LEN = 3000
CHUNK_BUCKETS = [1, 2, 4, 8, 16, 32]
# Chunk counts exercised by the bit-identity test: exact bucket hits plus counts
# that pad up to the next bucket (3->4, 5->8, 12->16, 20->32).
TEST_CHUNKS = [1, 2, 3, 4, 5, 8, 12, 16, 20, 32]


QKV_FUSED_NAMES = (
    ("self_attn.qkv_proj", "self_attn.q_proj", "q"),
    ("self_attn.qkv_proj", "self_attn.k_proj", "k"),
    ("self_attn.qkv_proj", "self_attn.v_proj", "v"),
)


def load_encoder_checkpoint(encoder: torch.nn.Module, snapshot: str) -> None:
    """Load the checkpoint Whisper encoder. Random bf16 init overflows to NaN."""
    weight_paths = sorted(glob.glob(os.path.join(snapshot, "*.safetensors")))
    if not weight_paths:
        return
    else:
        from safetensors.torch import load_file
        from sglang.srt.model_loader.weight_utils import default_weight_loader

        checkpoint_tensors: dict[str, torch.Tensor] = {}
        for weight_path in weight_paths:
            checkpoint_tensors.update(load_file(weight_path))
        prefix = "model.whisper_encoder."
        encoder_weights = {
            name[len(prefix) :]: tensor
            for name, tensor in checkpoint_tensors.items()
            if name.startswith(prefix)
        }
        for name, tensor in list(encoder_weights.items()):
            if ".self_attn.k_proj.weight" not in name:
                continue
            else:
                bias_name = name.replace(".k_proj.weight", ".k_proj.bias")
                if bias_name not in encoder_weights:
                    encoder_weights[bias_name] = torch.zeros(
                        tensor.shape[0], dtype=tensor.dtype
                    )
                else:
                    pass
        parameters = dict(encoder.named_parameters())
        for name, tensor in encoder_weights.items():
            mapped_name = name
            shard_id = None
            for fused_name, source_name, shard in QKV_FUSED_NAMES:
                if source_name in mapped_name:
                    mapped_name = mapped_name.replace(source_name, fused_name)
                    shard_id = shard
                    break
                else:
                    pass
            if mapped_name not in parameters:
                continue
            else:
                parameter = parameters[mapped_name]
                if shard_id is None:
                    default_weight_loader(parameter, tensor)
                else:
                    parameter.weight_loader(parameter, tensor, shard_id)


def test_capture_uses_thread_local_error_mode():
    source = textwrap.dedent(
        inspect.getsource(WhisperEncoderCudaGraphRunner.capture_bucket)
    )
    tree = ast.parse(source)
    graph_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "capture"
    ]
    assert graph_calls, "encoder graph capture call not found"
    assert any(
        kw.arg == "thread_local_errors"
        and isinstance(kw.value, ast.Constant)
        and kw.value.value is True
        for call in graph_calls
        for kw in call.keywords
    ), "encoder graph capture must request thread-local error mode"


@pytest.fixture(scope="module")
def encoder_bundle():
    """sglang WhisperEncoder built from the MOSS-TD checkpoint. sglang's encoder
    uses TP-parallel layers, so a TP=1 group must exist before construction."""
    if not HAS_DEVICE_GRAPH:
        pytest.skip("needs CUDA, XPU or NPU graph support")
    else:
        pass
    snaps = glob.glob(CKPT_GLOB)
    if not snaps:
        pytest.skip("MOSS-Transcribe-Diarize checkpoint snapshot not found")
    else:
        pass

    from sglang.srt.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        get_default_distributed_backend,
        init_distributed_environment,
        initialize_model_parallel,
        model_parallel_is_initialized,
    )
    from sglang.srt.models.whisper import WhisperEncoder
    from sglang.srt.runtime_context import get_context, get_parallel
    from transformers import AutoConfig

    DEVICE_MODULE.set_device(DEVICE)

    audio_config = AutoConfig.from_pretrained(
        snaps[0], trust_remote_code=True
    ).audio_config
    published = get_context().override_server_args()
    published.install()
    # note (wilsonzheng0327): this group lives in the pytest process, so it claims its own port instead of exporting MASTER_PORT, and is destroyed at teardown so later tests and their subprocesses never meet a port it still holds.
    owns_world = not torch.distributed.is_initialized()
    owns_model_parallel = False
    try:
        with get_parallel().override(tp_rank=0, attn_tp_rank=0):
            if owns_world:
                init_distributed_environment(
                    world_size=1,
                    rank=0,
                    local_rank=0,
                    distributed_init_method=f"tcp://127.0.0.1:{claim_tcp_port()}",
                    backend=get_default_distributed_backend(DEVICE.type),
                )
            else:
                pass
            owns_model_parallel = not model_parallel_is_initialized()
            if owns_model_parallel:
                initialize_model_parallel()
            else:
                pass
            encoder = WhisperEncoder(audio_config)
            load_encoder_checkpoint(encoder, snaps[0])
            encoder = encoder.to(device=DEVICE, dtype=torch.bfloat16).eval()
            num_mel_bins = int(audio_config.num_mel_bins)
            runner = WhisperEncoderCudaGraphRunner(
                encoder,
                num_mel_bins,
                INPUT_FEATURE_LEN,
                graph_backend=GRAPH_BACKEND,
            )
            runner.capture(CHUNK_BUCKETS)
            yield encoder, num_mel_bins, runner
    finally:
        if owns_model_parallel:
            destroy_model_parallel()
        else:
            pass
        if owns_world:
            destroy_distributed_environment()
        else:
            pass
        published.restore()


def make_feat(num_mel_bins: int, n: int) -> torch.Tensor:
    return torch.randn(
        n, num_mel_bins, INPUT_FEATURE_LEN, device=DEVICE, dtype=torch.bfloat16
    )


def make_pos() -> torch.Tensor:
    encoder_len = (INPUT_FEATURE_LEN - 1) // 2 + 1
    return torch.arange(encoder_len, device=DEVICE, dtype=torch.long)


def test_some_graphs_captured(encoder_bundle):
    _, _, runner = encoder_bundle
    assert runner.graphs, "no encoder graphs captured (all fell back to eager)"
    assert set(runner.graphs) == set(CHUNK_BUCKETS)


@pytest.mark.parametrize("n", TEST_CHUNKS)
def test_graph_bit_identical_to_eager(encoder_bundle, n):
    """Graphed replay must equal eager bit-for-bit at the SAME batch size. When n
    pads up to a larger bucket, we compare against eager run at that padded batch
    (not batch n) to avoid batch sizes affecting kernel selections."""
    encoder, num_mel_bins, runner = encoder_bundle
    pos = make_pos()
    chunk_bucket = min(c for c in CHUNK_BUCKETS if c >= n)
    torch.manual_seed(100 + n)
    feat = make_feat(num_mel_bins, n)
    feat_padded = torch.zeros(
        chunk_bucket,
        num_mel_bins,
        INPUT_FEATURE_LEN,
        device=DEVICE,
        dtype=torch.bfloat16,
    )
    feat_padded[:n] = feat
    with current_platform.graph_capture_attention(), torch.no_grad():
        eager = encoder(feat_padded, pos, None)[:n]
        graphed = runner.run(feat, pos, None)
    assert torch.equal(eager, graphed), (
        f"graph replay not bit-identical to same-batch eager (n={n}, "
        f"bucket={chunk_bucket}): "
        f"max|delta|={(eager.float() - graphed.float()).abs().max().item():.3e}"
    )


def test_over_largest_bucket_falls_back_to_eager(encoder_bundle):
    """A chunk count above the largest captured bucket falls back to eager and
    still matches a direct eager call."""
    encoder, num_mel_bins, _ = encoder_bundle
    runner = WhisperEncoderCudaGraphRunner(
        encoder,
        num_mel_bins,
        INPUT_FEATURE_LEN,
        graph_backend=GRAPH_BACKEND,
    )
    runner.capture([1, 2])
    feat = make_feat(num_mel_bins, 5)
    pos = make_pos()
    with current_platform.graph_capture_attention(), torch.no_grad():
        eager = encoder(feat, pos, None)
        out = runner.run(feat, pos, None)
    assert torch.equal(eager, out)


def test_vram_guard_skips_capture(encoder_bundle):
    """Below the configured VRAM headroom, capture is skipped (no graphs); forced
    via an absurd min_free_gb."""
    encoder, num_mel_bins, _ = encoder_bundle
    runner = WhisperEncoderCudaGraphRunner(
        encoder,
        num_mel_bins,
        INPUT_FEATURE_LEN,
        graph_backend=GRAPH_BACKEND,
        min_free_gb=100000.0,
    )
    runner.capture(CHUNK_BUCKETS)
    assert runner.graphs == {}, "VRAM guard must skip all captures"


def test_capture_failure_falls_back_to_eager(encoder_bundle):
    """A capture exception is caught per-bucket, that bucket dropped; run() then
    falls back to eager, bit-identical to a direct eager call."""
    encoder, num_mel_bins, _ = encoder_bundle
    runner = WhisperEncoderCudaGraphRunner(
        encoder,
        num_mel_bins,
        INPUT_FEATURE_LEN,
        graph_backend=GRAPH_BACKEND,
    )

    def boom(*args, **kwargs):
        raise RuntimeError("simulated capture OOM")

    runner.capture_bucket = boom
    runner.capture(CHUNK_BUCKETS)
    assert runner.graphs == {}, "capture failures must be caught -> no graphs"

    feat = make_feat(num_mel_bins, 2)
    pos = make_pos()
    with current_platform.graph_capture_attention(), torch.no_grad():
        eager = encoder(feat, pos, None)
        out = runner.run(feat, pos, None)
    assert torch.equal(eager, out)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))


@pytest.mark.skipif(
    not HAS_DEVICE_GRAPH or DEVICE.type not in ("cuda", "npu"),
    reason="needs CUDA or NPU device graphs",
)
@pytest.mark.parametrize("chunk_count", [1, 3, 5])
def test_host_chunks_match_reference_graph_and_keep_consumed_output(
    encoder_bundle: tuple[WhisperEncoder, int, WhisperEncoderCudaGraphRunner],
    chunk_count: int,
) -> None:
    """Host-copy replay must preserve padded chunks and an already consumed output."""
    _, num_mel_bins, runner = encoder_bundle
    generator = torch.Generator().manual_seed(415 + chunk_count)
    host_features = torch.randn(
        chunk_count, num_mel_bins, INPUT_FEATURE_LEN, generator=generator
    )
    expected = runner.run(
        host_features.to(device=DEVICE, dtype=torch.bfloat16), make_pos(), None
    )
    actual = runner.run_chunks(list(host_features.unbind(0))).clone()
    runner.run_chunks(list(torch.zeros_like(host_features).unbind(0)))
    DEVICE_MODULE.synchronize()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not HAS_DEVICE_GRAPH or DEVICE.type != "cuda", reason="needs CUDA graphs"
)
def test_packed_encoder_graph_matches_loaded_bf16_encoder(
    encoder_bundle: tuple[WhisperEncoder, int, WhisperEncoderCudaGraphRunner]
) -> None:
    """Packed projections must preserve the loaded encoder's BF16 graph output."""
    encoder, num_mel_bins, _ = encoder_bundle
    runner = WhisperEncoderCudaGraphRunner(
        PackedWhisperEncoder(encoder),
        num_mel_bins,
        INPUT_FEATURE_LEN,
        graph_backend=GRAPH_BACKEND,
    )
    runner.capture([1, 2])
    torch.manual_seed(415)
    for chunk_count in [1, 2, 9]:
        features = make_feat(num_mel_bins, chunk_count)
        with current_platform.graph_capture_attention(), torch.no_grad():
            expected = encoder(features, make_pos(), None)
            actual = runner.run(features, make_pos(), None)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not HAS_DEVICE_GRAPH or DEVICE.type not in ("cuda", "npu"),
    reason="needs CUDA or NPU device graphs",
)
def test_production_audio_embeddings_survive_next_encoder_replay(
    encoder_bundle: tuple[WhisperEncoder, int, WhisperEncoderCudaGraphRunner],
) -> None:
    """A later replay must not overwrite embeddings retained by the production consumer."""
    encoder, num_mel_bins, _ = encoder_bundle
    torch.manual_seed(417)
    features = make_feat(num_mel_bins, 2).cpu()
    with current_platform.graph_capture_attention(), torch.no_grad():
        encoded = encoder(features.to(DEVICE), make_pos(), None)
    model = MossTranscribeDiarizeForConditionalGeneration.__new__(
        MossTranscribeDiarizeForConditionalGeneration
    )
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        audio_merge_size=2, audio_config=SimpleNamespace(num_mel_bins=num_mel_bins)
    )
    model.encoder_is_unquantized = True
    model.whisper_encoder = encoder
    model.vq_adaptor = (
        VQAdaptor(encoded.shape[-1] * 2, 8)
        .to(device=DEVICE, dtype=torch.bfloat16)
        .eval()
    )
    model.compiled_encoder = None
    model.encoder_graph_runner = None
    audio_item = MultimodalDataItem(
        modality=Modality.AUDIO,
        feature=features,
        model_specific_data={
            "audio_feature_lengths": torch.tensor([37, 49]),
            "audio_chunk_mapping": torch.tensor([0, 1]),
        },
    )
    with current_platform.graph_capture_attention(), torch.no_grad():
        expected = model.get_audio_feature_uncached([audio_item], None)
        model.init_encoder_graphs([2], INPUT_FEATURE_LEN)
        assert 2 in model.encoder_graph_runner.graphs
        if current_platform.is_cuda():
            assert isinstance(model.encoder_graph_runner.encoder, PackedWhisperEncoder)
        else:
            assert model.encoder_graph_runner.encoder is encoder
        actual = model.get_audio_feature_uncached([audio_item], None)
        audio_item.feature = torch.zeros_like(features)
        following = model.get_audio_feature_uncached([audio_item], None)
    DEVICE_MODULE.synchronize()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.equal(actual, following)

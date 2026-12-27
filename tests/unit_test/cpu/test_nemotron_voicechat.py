# SPDX-License-Identifier: Apache-2.0
"""Intel CPU execution of the Nemotron VoiceChat engines."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.layers.amx_utils import (  # noqa: leading-underscore  # upstream name
    _init_amx_conv_state,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.server_args import ServerArgs

from sglang_omni.models.nemotron_voicechat import duplex_config, engine_builder
from sglang_omni.models.nemotron_voicechat.codec import ConvNeXtBlock
from sglang_omni.models.nemotron_voicechat.config import NemotronVoiceChatPipelineConfig
from sglang_omni.models.nemotron_voicechat.duplex_config import (
    NemotronVoiceChatDuplexPipelineConfig,
)
from sglang_omni.models.nemotron_voicechat.duplex_stages import (
    TalkerBuilder,
    ThinkerBuilder,
)
from sglang_omni.models.nemotron_voicechat.engine_builder import (
    NemotronVoiceChatEngineBuilder,
    NemotronVoiceChatTalkerEngineBuilder,
    VoiceChatEngineBuilder,
)
from sglang_omni.models.nemotron_voicechat.talker import HeadRMSNorm
from sglang_omni.models.nemotron_voicechat.thinker import (
    NemotronVoiceChatForCausalLM,
    quantize_weight_int8,
)
from sglang_omni.scheduling.stage_kv_budget import (
    consume_stage_kv_cache_bytes,
    stage_kv_cache_budget,
)

if os.environ.get("SGLANG_USE_CPU_ENGINE") != "1":
    pytest.skip(
        "SGLang picks its CPU layer kernels from SGLANG_USE_CPU_ENGINE at import time",
        allow_module_level=True,
    )
else:
    from sglang_omni.models.nemotron_voicechat.cpu_mamba import (
        SCAN_CHUNK_TOKENS,
        VoiceChatCPUMamba2Backend,
    )

HEADS = 4
HEAD_DIM = 16
STATE_DIM = 8
GROUPS = 2
CHANNELS = HEADS * HEAD_DIM
CONV_DIM = CHANNELS + 2 * GROUPS * STATE_DIM
CONV_WIDTH = 4
HIDDEN = 32
STATE_SLOTS = 3


def mamba_reference(
    *,
    hidden_TH: torch.Tensor,
    projection: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor,
    decay_rates: torch.Tensor,
    skip_weights: torch.Tensor,
    time_step_bias: torch.Tensor,
) -> torch.Tensor:
    gate, conv_input, time_steps = (
        (hidden_TH @ projection).float().split([CHANNELS, CONV_DIM, HEADS], dim=-1)
    )
    convolved = torch.nn.functional.conv1d(
        conv_input.T[None],
        conv_weight.float()[:, None],
        conv_bias,
        padding=CONV_WIDTH - 1,
        groups=CONV_DIM,
    )[0, :, : hidden_TH.shape[0]].T
    inputs, input_projection, output_projection = torch.nn.functional.silu(
        convolved
    ).split([CHANNELS, GROUPS * STATE_DIM, GROUPS * STATE_DIM], dim=-1)
    time_steps = torch.log1p(torch.exp(time_steps + time_step_bias))
    outputs = torch.empty_like(inputs)
    for head in range(HEADS):
        channels = slice(head * HEAD_DIM, (head + 1) * HEAD_DIM)
        group = head // (HEADS // GROUPS)
        states = slice(group * STATE_DIM, (group + 1) * STATE_DIM)
        state = torch.zeros(HEAD_DIM, STATE_DIM)
        for token in range(hidden_TH.shape[0]):
            step = time_steps[token, head]
            state = state * torch.exp(step * decay_rates[head]) + step * torch.outer(
                inputs[token, channels], input_projection[token, states]
            )
            outputs[token, channels] = (
                state @ output_projection[token, states]
                + skip_weights[head] * inputs[token, channels]
            )
    return outputs + gate


def test_mamba_steps_follow_the_recurrence() -> None:
    torch.manual_seed(0)
    projection = (torch.randn(HIDDEN, CHANNELS + CONV_DIM + HEADS) / HIDDEN**0.5).to(
        torch.bfloat16
    )
    conv_weight = torch.randn(CONV_DIM, CONV_WIDTH, dtype=torch.bfloat16)
    conv_bias = torch.randn(CONV_DIM)
    decay_rates = -torch.linspace(0.5, 2.0, HEADS)
    skip_weights = torch.linspace(0.25, 1.0, HEADS)
    time_step_bias = torch.linspace(-3.0, -1.0, HEADS)
    mixer = SimpleNamespace(
        num_heads=HEADS,
        head_dim=HEAD_DIM,
        ssm_state_size=STATE_DIM,
        n_groups=GROUPS,
        groups_ssm_state_size=GROUPS * STATE_DIM,
        intermediate_size=CHANNELS,
        conv_dim=CONV_DIM,
        activation="silu",
        in_proj=lambda hidden: (hidden @ projection, None),
        conv1d=SimpleNamespace(
            weight=torch.ops.sgl_kernel.causal_conv1d_weight_pack(conv_weight),
            bias=conv_bias,
        ),
        A=decay_rates,
        D=skip_weights,
        dt_bias=time_step_bias,
        norm=lambda mixed, gate: mixed.float() + gate.float(),
        out_proj=lambda mixed: (mixed, None),
    )
    # Each row is (sequence, slot, tokens); sequences 2 and 3 take over the slots 0 and 1 left.
    schedule: list[tuple[bool, list[tuple[int, int, int]]]] = [
        (True, [(0, 2, SCAN_CHUNK_TOKENS + 5), (1, 0, 3)]),
        (True, [(0, 2, 1), (1, 0, 2)]),
        (False, [(0, 2, 1), (1, 0, 1)]),
        (True, [(2, 2, 1)]),
        (True, [(1, 0, 5), (2, 2, 1)]),
        (True, [(2, 2, 1), (3, 0, 2)]),
        (False, [(3, 0, 1), (2, 2, 1)]),
    ]
    sequences = [
        torch.randn(
            sum(n for _, rows in schedule for row, _, n in rows if row == sequence),
            HIDDEN,
            dtype=torch.bfloat16,
        )
        for sequence in range(4)
    ]
    outputs_by_sequence: list[list[torch.Tensor]] = [[], [], [], []]
    consumed = [0, 0, 0, 0]
    conv_state = _init_amx_conv_state(
        [torch.randn(1, STATE_SLOTS, CONV_DIM, CONV_WIDTH - 1, dtype=torch.bfloat16)]
    )[0]
    scan_state = torch.randn(STATE_SLOTS, HEADS, HEAD_DIM, STATE_DIM)
    unused_slot = scan_state[1].clone()
    backend = VoiceChatCPUMamba2Backend.__new__(VoiceChatCPUMamba2Backend)
    backend.state_layer_cache = lambda layer_id: SimpleNamespace(
        conv=conv_state, temporal=scan_state
    )
    forward_batch = SimpleNamespace(mamba_track_mask=None)
    for is_prefill, rows in schedule:
        lengths = [length for _, _, length in rows]
        has_state = [consumed[sequence] > 0 for sequence, _, _ in rows]
        tokens = torch.cat(
            [
                sequences[sequence][consumed[sequence] :][:length]
                for sequence, _, length in rows
            ]
        )
        backend.forward_metadata = SimpleNamespace(
            num_prefills=len(rows) if is_prefill else 0,
            num_decodes=0 if is_prefill else len(rows),
            mamba_cache_indices=torch.tensor(
                [slot for _, slot, _ in rows], dtype=torch.int32
            ),
            mixed_metadata=SimpleNamespace(
                has_initial_states=torch.tensor(has_state),
                extend_seq_lens_cpu=lengths,
            ),
        )
        outputs = backend.forward(mixer, tokens, None, 0, forward_batch).split(lengths)
        for (sequence, _, length), row_outputs in zip(rows, outputs, strict=True):
            outputs_by_sequence[sequence].append(row_outputs)
            consumed[sequence] += length

    for sequence, row_outputs in zip(sequences, outputs_by_sequence, strict=True):
        actual = torch.cat(row_outputs)
        expected = mamba_reference(
            hidden_TH=sequence,
            projection=projection,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            decay_rates=decay_rates,
            skip_weights=skip_weights,
            time_step_bias=time_step_bias,
        )
        torch.testing.assert_close(actual, expected, atol=0.05, rtol=0.02)
    assert torch.equal(scan_state[1], unused_slot)


@torch.inference_mode()
def test_codec_block_matches_its_pointwise_convolutions() -> None:
    torch.manual_seed(0)
    block = ConvNeXtBlock(channels=8, kernel_size=7)
    block.norm.weight.normal_()
    block.norm.bias.normal_()
    hidden = torch.randn(2, 8, 20)

    normalized = block.norm(block.dwconv(torch.nn.functional.pad(hidden, (6, 0))))
    expected = hidden + block.pwconv2(block.act(block.pwconv1(normalized)))

    torch.testing.assert_close(block(hidden), expected)


def test_talker_head_norm_accepts_split_heads() -> None:
    torch.manual_seed(0)
    norm = HeadRMSNorm(72, eps=1e-6).to(torch.bfloat16)
    norm.weight.data.normal_()
    queries = torch.randn(5, 16, 72, dtype=torch.bfloat16)

    torch.testing.assert_close(norm.forward_cpu(queries), norm.forward_native(queries))


def test_function_head_reads_amx_packed_weights() -> None:
    torch.manual_seed(0)
    weight = torch.randn(64, 32, dtype=torch.bfloat16)
    hidden = torch.randn(5, 32, dtype=torch.bfloat16)
    model = SimpleNamespace(
        function_head=SimpleNamespace(
            weight=torch.ops.sgl_kernel.convert_weight_packed(weight),
            use_intel_amx_backend=True,
        ),
        function_ids=torch.zeros(5, dtype=torch.long),
    )

    NemotronVoiceChatForCausalLM.sample_function_ids(
        model, hidden, SimpleNamespace(forward_mode=ForwardMode.DECODE)
    )

    assert torch.equal(
        model.function_ids, (hidden.float() @ weight.float().T).argmax(-1)
    )


@pytest.mark.parametrize(
    ("is_cpu", "written_tokens", "kv_cache_bytes", "expected"),
    [
        (True, None, None, 3 * duplex_config.CONTEXT_LENGTH),
        (True, 4096, None, 4096),
        (True, None, 2 * 1024**3, None),
        (False, None, None, None),
    ],
)
def test_cpu_kv_pool_holds_one_context_per_running_request(
    monkeypatch: pytest.MonkeyPatch,
    is_cpu: bool,
    written_tokens: int | None,
    kv_cache_bytes: int | None,
    expected: int | None,
) -> None:
    monkeypatch.setattr(engine_builder.current_platform, "is_cpu", lambda: is_cpu)
    overrides: dict[str, object] = {
        "max_running_requests": 3,
        "max_total_tokens": written_tokens,
    }

    with stage_kv_cache_budget("talker", kv_cache_bytes):
        NemotronVoiceChatTalkerEngineBuilder().adjust_overrides(overrides)
        consume_stage_kv_cache_bytes()

    assert overrides["max_total_tokens"] == expected


@pytest.mark.parametrize(
    ("builder", "expected"),
    [
        (NemotronVoiceChatEngineBuilder(), None),
        (ThinkerBuilder(), None),
        (NemotronVoiceChatTalkerEngineBuilder(), "torch_native"),
        (TalkerBuilder(), "torch_native"),
    ],
    ids=["thinker", "session_thinker", "talker", "session_talker"],
)
def test_cpu_attention_backend(
    builder: VoiceChatEngineBuilder, expected: str | None
) -> None:
    defaults = builder.generation_defaults(dtype="bfloat16")

    assert defaults.get("attention_backend") == expected


@pytest.mark.parametrize(
    ("has_amx", "dtype", "message"),
    [(False, "bfloat16", "with AMX"), (True, "float32", "requires bfloat16")],
)
def test_cpu_engine_refuses_what_its_kernels_cannot_run(
    monkeypatch: pytest.MonkeyPatch, has_amx: bool, dtype: str, message: str
) -> None:
    monkeypatch.setattr(engine_builder, "cpu_has_amx_support", lambda: has_amx)

    with pytest.raises(ValueError, match=message):
        NemotronVoiceChatEngineBuilder().validate_before_infrastructure(
            ServerArgs(model_path="unused", dtype=dtype)
        )


@pytest.mark.parametrize(
    "config_class",
    [NemotronVoiceChatPipelineConfig, NemotronVoiceChatDuplexPipelineConfig],
)
@pytest.mark.parametrize("stage_name", duplex_config.STAGES)
@pytest.mark.parametrize(
    ("usable_cpus", "node_cores", "threads"),
    [(512, 128, "32"), (192, 48, "12"), (24, 128, "6"), (64, None, "16"), (2, 2, "1")],
)
def test_cpu_stage_threads_leave_room_for_every_openmp_pool(
    monkeypatch: pytest.MonkeyPatch,
    config_class: (
        type[NemotronVoiceChatPipelineConfig]
        | type[NemotronVoiceChatDuplexPipelineConfig]
    ),
    stage_name: str,
    usable_cpus: int,
    node_cores: int | None,
    threads: str,
) -> None:
    monkeypatch.setattr(duplex_config, "effective_cpu_count", lambda: usable_cpus)
    monkeypatch.setattr(
        duplex_config.current_platform, "get_process_thread_budget", lambda: node_cores
    )
    config = config_class(model_path="unused")

    assert config.resolved_stage_env_defaults(stage_name)["OMP_NUM_THREADS"] == threads
    config.stage_named(stage_name).env["OMP_NUM_THREADS"] = "48"
    assert config.resolved_stage_env_defaults(stage_name)["OMP_NUM_THREADS"] == "48"


@pytest.mark.parametrize(
    "config_type",
    [NemotronVoiceChatPipelineConfig, NemotronVoiceChatDuplexPipelineConfig],
)
@pytest.mark.parametrize("stage_name", ["thinker", "talker"])
def test_tensor_parallel_stage_is_refused(config_type: type, stage_name: str) -> None:
    stages = config_type(model_path="voicechat").stages
    sharded = [
        (
            stage.model_copy(
                update={"tp_size": 2, "gpu": [0, 1], "process": stage_name}
            )
            if stage.name == stage_name
            else stage
        )
        for stage in stages
    ]

    with pytest.raises(ValueError, match="tp_size=1 only"):
        config_type(model_path="voicechat", stages=sharded)


@torch.inference_mode()
def test_int8_kernel_multiplies_like_the_bf16_weight() -> None:
    torch.manual_seed(0)
    weight = torch.randn(64, 128, dtype=torch.bfloat16)
    weight[3] *= 50
    hidden = torch.randn(2, 128, dtype=torch.bfloat16)
    rows, scale = quantize_weight_int8(weight)

    outputs = torch.ops.sgl_kernel.int8_scaled_mm_with_quant(
        hidden,
        torch.ops.sgl_kernel.convert_weight_packed(rows),
        scale,
        None,
        torch.bfloat16,
        True,
    )

    expected = hidden.float() @ weight.float().T
    error = (outputs.float() - expected).norm(dim=0) / weight.float().norm(dim=1)
    assert error.max() < 0.05


def test_only_the_session_thinker_defaults_to_int8() -> None:
    offline = NemotronVoiceChatPipelineConfig(model_path="unused")
    session = NemotronVoiceChatDuplexPipelineConfig(model_path="unused")
    assert session.stage_named("thinker").engine.quantization == "w8a8_int8"
    assert session.stage_named("talker").engine.quantization is None
    assert offline.stage_named("thinker").engine.quantization is None


@pytest.mark.parametrize(
    "config_class",
    [NemotronVoiceChatPipelineConfig, NemotronVoiceChatDuplexPipelineConfig],
)
def test_cpu_engines_take_no_gpu_share(
    config_class: (
        type[NemotronVoiceChatPipelineConfig]
        | type[NemotronVoiceChatDuplexPipelineConfig]
    ),
) -> None:
    config = config_class(model_path="unused")
    engines = [config.stage_named(name).engine for name in ("thinker", "talker")]

    assert [engine.mem_fraction_static for engine in engines] == [None, None]


@pytest.mark.parametrize(
    "config_class",
    [NemotronVoiceChatPipelineConfig, NemotronVoiceChatDuplexPipelineConfig],
)
def test_cpu_stages_run_in_their_own_process(
    config_class: (
        type[NemotronVoiceChatPipelineConfig]
        | type[NemotronVoiceChatDuplexPipelineConfig]
    ),
) -> None:
    config = config_class(model_path="unused")
    processes = {config.stage_named(name).process for name in duplex_config.STAGES}

    assert len(processes) == len(duplex_config.STAGES)

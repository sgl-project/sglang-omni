# SPDX-License-Identifier: Apache-2.0
"""Build the dots latent engine with AmphionLive session and feedback hooks."""

from __future__ import annotations

from transformers import AutoTokenizer

from sglang_omni.admission import REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.amphionlive.engine_builder import EngineOverrideValue
from sglang_omni.models.amphionlive.spec import DEFAULT_MAX_PATCHES, AmphionLiveSpec
from sglang_omni.models.amphionlive.talker_runner import SpeechInbox, SpeechRunner
from sglang_omni.models.amphionlive.talker_session import SpeechAdapter
from sglang_omni.models.amphionlive.talker_utils import (
    TalkerManifest,
    resolve_amphionlive_talker_assets,
)
from sglang_omni.models.amphionlive.talker_voice import AmphionLiveVoiceCache
from sglang_omni.models.dots_tts.codec import (
    DotsReferenceEncoder,
    load_dots_audio_codec,
)
from sglang_omni.models.dots_tts.engine_builder import (
    DotsSchedulerExtras,
    DotsTTSEngineBuilder,
    DotsTTSSessionAdapterFactory,
)
from sglang_omni.models.dots_tts.model_runner import DotsTTSModelRunner
from sglang_omni.models.dots_tts.request_builders import build_stream_output
from sglang_omni.models.dots_tts.sglang_model import DotsTTSSGLangModel
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.step_scheduler import ShutdownCallback
from sglang_omni.utils.device import resolve_concrete_device

MIN_ENGINE_TOTAL_TOKENS = 4096
ENGINE_TOKEN_HEADROOM = 128
DEFAULT_INITIAL_SILENCE_PATCHES = 2


class SpeechEngineBuilder(DotsTTSEngineBuilder):
    """Size the speech tail by open sessions and the backbone by request slots."""

    def __init__(
        self,
        *,
        max_open_sessions: int,
        ode_steps: int,
        dit_patch_capacity: int,
        enable_cuda_graph: bool,
        session_adapter_factory: DotsTTSSessionAdapterFactory,
    ) -> None:
        super().__init__(
            optimize=enable_cuda_graph,
            num_steps=ode_steps,
            max_audio_patches=DEFAULT_MAX_PATCHES,
            max_running_requests=(
                max_open_sessions + REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
            ),
            dit_patch_capacity=dit_patch_capacity,
            enable_streaming_session=True,
            session_adapter_factory=session_adapter_factory,
        )
        self.max_open_sessions: int = max_open_sessions

    def prepare_acoustic_tail(
        self, model: DotsTTSSGLangModel, max_running_requests: int, num_steps: int
    ) -> None:
        # note (NEMOyota): A session holds at most one reply, even when the scheduler reserves extra slots for retained KV.
        super().prepare_acoustic_tail(model, self.max_open_sessions, num_steps)

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> SpeechRunner:
        self.model_runner = SpeechRunner(model_worker, output_proc)
        return self.model_runner

    def extra_scheduler_kwargs(self) -> DotsSchedulerExtras:
        return {
            **super().extra_scheduler_kwargs(),
            "stream_output_builder": build_stream_output,
        }

    def extra_scheduler_callbacks(self) -> dict[str, ShutdownCallback]:
        assert isinstance(self.session_adapter, SpeechAdapter)
        adapter = self.session_adapter
        tail = self.acoustic_tail
        assert tail is not None

        def shutdown() -> None:
            for identity in list(adapter.sessions):
                adapter.close(identity)
            adapter.voices.reference_encoder.close()
            tail.log_graph_counters()

        return {"shutdown_callback": shutdown}


def create_speech_engine(
    model_path: str,
    *,
    max_open_sessions: int,
    ode_steps: int,
    dit_patch_capacity: int,
    default_voice: str,
    enable_cuda_graph: bool,
    dtype: str,
    eos_threshold: float | None,
    device: str | None = None,
    gpu_id: int | None = None,
    total_gpu_memory_fraction: float | None = None,
    server_args_overrides: dict[str, EngineOverrideValue] | None = None,
) -> OmniScheduler:
    """Reserve one text and one feedback position per acoustic patch."""
    target = resolve_concrete_device(device, gpu_id)
    resolved_eos_threshold = (
        eos_threshold
        if eos_threshold is not None
        else AmphionLiveSpec.from_model_dir(model_path).decode_preset.eos_threshold
    )
    talker, voices_dir, manifest = resolve_amphionlive_talker_assets(model_path)
    talker_manifest = (
        TalkerManifest()
        if manifest is None
        else TalkerManifest.model_validate_json(manifest.read_bytes())
    )
    checkpoint = str(talker)
    codec = load_dots_audio_codec(checkpoint, device=str(target))
    silence = codec.compute_initial_silence_patches(
        DEFAULT_INITIAL_SILENCE_PATCHES, talker / "latent_stats.pt"
    )
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)

    def create_adapter(model_runner: DotsTTSModelRunner) -> SpeechAdapter:
        assert isinstance(model_runner, SpeechRunner)
        encoder = DotsReferenceEncoder(codec, model_id=checkpoint)
        voices = AmphionLiveVoiceCache(encoder, voices_dir=voices_dir)
        return SpeechAdapter(
            model_runner,
            tokenizer,
            voices,
            silence,
            should_spell_numbers=talker_manifest.talker_number_words,
            default_voice=default_voice,
            eos_threshold=resolved_eos_threshold,
            ode_steps=ode_steps,
        )

    builder = SpeechEngineBuilder(
        max_open_sessions=max_open_sessions,
        ode_steps=ode_steps,
        dit_patch_capacity=dit_patch_capacity,
        enable_cuda_graph=enable_cuda_graph,
        session_adapter_factory=create_adapter,
    )
    scheduler = builder.build(
        str(talker),
        device=target.type,
        gpu_id=target.index,
        dtype=dtype,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
        server_args_overrides={
            "attention_backend": "triton",
            "disable_cuda_graph": not enable_cuda_graph,
            "page_size": 1,
            "sampling_backend": "pytorch",
            "max_total_tokens": max(
                MIN_ENGINE_TOTAL_TOKENS,
                builder.max_running_requests
                * (2 * DEFAULT_MAX_PATCHES + ENGINE_TOKEN_HEADROOM),
            ),
            **(server_args_overrides or {}),
        },
    )
    scheduler.inbox = SpeechInbox(builder.model_runner.request_data)
    return scheduler

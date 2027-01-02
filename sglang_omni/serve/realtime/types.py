"""Realtime unit identity, adapter contracts, session failures and resource configuration."""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from typing import Literal, Protocol, get_args

from sglang_omni.pipeline.types import SessionIdleTimeoutError, SessionOutputBudgetError
from sglang_omni.profiler.duplex_events import SessionUnitReadyObservation
from sglang_omni.proto.avatar import AvatarSetting
from sglang_omni.proto.session import (
    DEFAULT_IDLE_TIMEOUT_S,
    DEFAULT_SESSION_UPDATE_TIMEOUT_S,
)
from sglang_omni.proto.streams import PluginPort
from sglang_omni.serve.realtime.constants import (
    CLOSE_REASON_CONTEXT_LIMIT,
    CLOSE_REASON_INTERNAL,
    CLOSE_REASON_OUTPUT_BUDGET_EXHAUSTED,
    CLOSE_REASON_SESSION_IDLE_TIMEOUT,
    CLOSE_REASON_SESSION_OPEN_TIMEOUT,
    G711_AUDIO_FORMATS,
    G711_OUTPUT_PCM_SAMPLE_RATES_HZ,
    G711_SAMPLE_RATE_HZ,
)
from sglang_omni.serve.realtime.control import ControlEvent
from sglang_omni.serve.realtime.output import OutputEvent, PlaybackControl
from sglang_omni.serve.realtime.schema import (
    AudioFormat,
    GrantedCapabilities,
    Interaction,
    PartialStyle,
    SessionConfiguration,
    TailPolicy,
)

DEFAULT_SAMPLE_RATE_HZ = 16000
PCM16_BYTES_PER_SAMPLE = 2
MS_PER_SECOND = 1000
MAX_BUFFERED_INPUT_S = 60
SUPPORTED_OUTPUT_MODALITIES = frozenset({"text", "audio"})


class ProtocolError(ValueError):
    def __init__(self, code: str, message: str, param: str | None = None) -> None:
        self.code = code
        self.param = param
        super().__init__(message)


class ContextLimitError(RuntimeError):
    """A single response's text outgrew max_history_chars."""

    MESSAGE = "response text context limit"

    def __init__(self) -> None:
        super().__init__(self.MESSAGE)


class OutputBudgetError(RuntimeError):
    """Session output outgrew its bounded buffer."""

    MESSAGE = "outbound event budget exhausted"

    def __init__(self, message: str = MESSAGE) -> None:
        super().__init__(message)


class SessionOpenTimeoutError(TimeoutError):
    """The backend did not finish opening a realtime session in time."""


def failure_code(exc: Exception) -> str:
    """Client-facing error code of a server-side session failure."""
    if isinstance(exc, ContextLimitError):
        return CLOSE_REASON_CONTEXT_LIMIT
    elif isinstance(exc, (OutputBudgetError, SessionOutputBudgetError)):
        return CLOSE_REASON_OUTPUT_BUDGET_EXHAUSTED
    elif isinstance(exc, SessionIdleTimeoutError):
        return CLOSE_REASON_SESSION_IDLE_TIMEOUT
    elif isinstance(exc, SessionOpenTimeoutError):
        return CLOSE_REASON_SESSION_OPEN_TIMEOUT
    else:
        return CLOSE_REASON_INTERNAL


def samples_to_ms(sample_count: int, sample_rate_hz: int) -> float:
    return sample_count * MS_PER_SECOND / sample_rate_hz


@dataclass(frozen=True)
class RuntimeLimits:
    max_input_bytes: int = (
        MAX_BUFFERED_INPUT_S * DEFAULT_SAMPLE_RATE_HZ * PCM16_BYTES_PER_SAMPLE
    )
    max_output_bytes: int = 32 * 1024 * 1024
    max_history_chars: int = 64 * 1024
    cleanup_timeout_s: float = 30
    session_update_timeout_s: float = DEFAULT_SESSION_UPDATE_TIMEOUT_S
    idle_timeout_s: float = DEFAULT_IDLE_TIMEOUT_S

    def __post_init__(self) -> None:
        if any(
            not math.isfinite(limit) or limit <= 0 for limit in asdict(self).values()
        ):
            raise ValueError("runtime limits must be finite and positive")
        else:
            pass


@dataclass(frozen=True)
class Capabilities:
    interaction: Interaction = "native"
    input_sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ
    output_sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ
    output_modalities: tuple[str, ...] = ("text",)
    max_granted_modalities: int = 1
    turn_control: tuple[str | None, ...] = (None,)
    native_unit_ms: int = 20
    tail_policy: TailPolicy = "flush"
    partial_style: PartialStyle = "append_only"
    input_modalities: tuple[str, ...] = ("audio",)
    max_image_bytes: int = 512 * 1024
    sampling_parameters: tuple[str, ...] = ()
    # note (BKtensor): The names of session.sglang.engine the deployment's own engine takes per session.
    engine_options: tuple[str, ...] = ()
    # The functions the session asks the client to run, which the client may declare as tools.
    function_names: tuple[str, ...] = ()
    accepts_client_tools: bool = False
    supports_reference_audio: bool = False
    # Note (Junnan Li): The fields of session.sglang.avatar the deployment's nodes render by.
    avatar_settings: tuple[AvatarSetting, ...] = ()
    voices: tuple[str, ...] = ()
    supports_instruction_updates: bool = False
    supports_sampling_updates: bool = False
    supports_text_injection: bool = False
    supports_truncate: bool = False
    supports_cancel: bool = False
    supports_client_commit: bool = False
    skips_screen_blocks: bool = False
    supports_natural_finish: bool = False
    # note (Junnan Li): Frame cap per unit, indexed by the session's max_slice_nums minus one.
    image_frames_per_unit: tuple[int, ...] = (1,)
    default_max_slice_nums: int = 1
    # note (CuzMi): Largest session stack_frames; a unit of N frames reaches the model as its first frame plus one frame stacking the rest.
    max_stack_frames: int = 1
    # note (CuzMi): Largest max_slice_nums a session may use with stack_frames above 1.
    max_stack_slice_nums: int = 1
    native_input_frame_samples: int | None = None
    # Note (Junnan Li): Only the ports the protocol does not interpret; reply audio is the granted output format above.
    plugin_output_ports: tuple[PluginPort, ...] = ()
    supports_priority_output_control: bool = False
    input_channels: tuple[int, ...] = (1,)
    output_channels: tuple[int, ...] = (1,)
    # note (bianyutong): Draining needs a separate empty EOS because only audio receives a unit receipt.
    separate_audio_eos: bool = False
    ordered_tool_inputs: bool = False
    supports_tentative_barge_in: bool = False
    # Whether the session logs how far its answers lag its input; for units answered one for one.
    reports_unit_lateness: bool = False

    def __post_init__(self) -> None:
        if self.interaction not in get_args(Interaction):
            raise ValueError("unsupported interaction")
        elif (
            self.input_sample_rate_hz <= 0
            or self.output_sample_rate_hz <= 0
            or self.native_unit_ms <= 0
        ):
            raise ValueError("positive rates and cadence required")
        elif self.input_sample_rate_hz * self.native_unit_ms % MS_PER_SECOND:
            raise ValueError("native cadence must contain whole samples")
        elif (self.separate_audio_eos or self.ordered_tool_inputs) and (
            self.interaction != "native" or self.native_input_frame_samples is not None
        ):
            raise ValueError(
                "separate_audio_eos and ordered_tool_inputs require whole native units"
            )
        elif self.native_input_frame_samples is not None and (
            self.interaction != "native"
            or self.input_modalities != ("audio",)
            or type(self.native_input_frame_samples) is not int
            or self.native_input_frame_samples <= 0
            or self.native_unit_bytes
            % (self.native_input_frame_samples * PCM16_BYTES_PER_SAMPLE)
        ):
            raise ValueError(
                "audio-only native input frames must divide the native unit"
            )
        elif (
            self.max_image_bytes <= 0
            or min(self.image_frames_per_unit) <= 0
            or self.max_stack_frames <= 0
        ):
            raise ValueError("positive image byte and frame limits required")
        elif not 1 <= self.default_max_slice_nums <= len(self.image_frames_per_unit):
            raise ValueError("default slice count exceeds the slice limit")
        elif not 1 <= self.max_stack_slice_nums <= len(self.image_frames_per_unit):
            raise ValueError("stacking slice count exceeds the slice limit")
        elif self.tail_policy not in get_args(TailPolicy):
            raise ValueError("unsupported tail policy")
        elif (
            not self.output_modalities
            or set(self.output_modalities) - SUPPORTED_OUTPUT_MODALITIES
        ):
            raise ValueError("unsupported output modalities")
        elif self.max_granted_modalities < 1 or not self.turn_control:
            raise ValueError("a grant needs one modality and one turn control")
        elif (
            1 not in self.input_channels
            or 1 not in self.output_channels
            or set(self.input_channels + self.output_channels) - {1, 2}
        ):
            # Note (Junnan Li): A format without channels is mono, so every model takes mono.
            raise ValueError("audio channel counts are mono, optionally stereo")
        else:
            pass

    @property
    def native_unit_bytes(self) -> int:
        native_unit_samples = (
            self.input_sample_rate_hz * self.native_unit_ms // MS_PER_SECOND
        )
        return native_unit_samples * PCM16_BYTES_PER_SAMPLE

    def input_duration_ms(self, sample_count: int) -> float:
        return samples_to_ms(sample_count, self.input_sample_rate_hz)

    def supported_audio_formats(
        self, direction: Literal["input", "output"]
    ) -> list[AudioFormat]:
        if direction == "input":
            sample_rate_hz = self.input_sample_rate_hz
            supports_g711 = (
                "audio" in self.input_modalities
                and sample_rate_hz == DEFAULT_SAMPLE_RATE_HZ
            )
        else:
            sample_rate_hz = self.output_sample_rate_hz
            supports_g711 = (
                "audio" in self.output_modalities
                and sample_rate_hz in G711_OUTPUT_PCM_SAMPLE_RATES_HZ
            )
        formats: list[AudioFormat] = [dict(type="audio/pcm", rate=sample_rate_hz)]
        if self.interaction == "native" and supports_g711:
            formats.extend(
                dict(type=format_type, rate=G711_SAMPLE_RATE_HZ)
                for format_type in G711_AUDIO_FORMATS
            )
        else:
            pass
        return formats

    def to_granted_capabilities(self) -> GrantedCapabilities:
        granted: GrantedCapabilities = dict(
            interaction=self.interaction,
            native_full_duplex=self.interaction == "native",
            proactive_output=False,
            turn_control=list(self.turn_control),
            client_commit=self.supports_client_commit,
            input_modalities=list(self.input_modalities),
            output_modalities=list(self.output_modalities),
            input_audio_format=dict(type="audio/pcm", rate=self.input_sample_rate_hz),
            output_audio_format=dict(type="audio/pcm", rate=self.output_sample_rate_hz),
            native_unit_ms=self.native_unit_ms,
            first_unit_ms=self.native_unit_ms,
            microturn_ms="variable",
            tail_policy=self.tail_policy,
            supports_server_interrupt=False,
            supports_truncate=self.supports_truncate,
            supports_cancel=self.supports_cancel,
            supports_resume=False,
            supports_priority_output_control=self.supports_priority_output_control,
            supports_tentative_barge_in=self.supports_tentative_barge_in,
            partial_style=self.partial_style,
            pressure_policy="reject",
            strict_order=True,
            sampling_parameters=list(self.sampling_parameters),
            supports_reference_audio=self.supports_reference_audio,
            supports_instruction_updates=self.supports_instruction_updates,
            supports_sampling_updates=self.supports_sampling_updates,
            skips_screen_blocks=self.skips_screen_blocks,
        )

        input_audio_formats = self.supported_audio_formats("input")
        if len(input_audio_formats) > 1:
            granted["input_audio_formats"] = input_audio_formats
        else:
            pass
        output_audio_formats = self.supported_audio_formats("output")
        if len(output_audio_formats) > 1:
            granted["output_audio_formats"] = output_audio_formats
        else:
            pass

        if self.supports_natural_finish:
            granted["supports_natural_finish"] = True
        else:
            pass
        if self.supports_text_injection:
            granted["supports_text_injection"] = True
        else:
            pass

        if self.voices:
            granted["voices"] = list(self.voices)
        else:
            pass
        if self.avatar_settings:
            granted["avatar_settings"] = list(self.avatar_settings)
        else:
            pass
        if self.input_channels != (1,) or self.output_channels != (1,):
            granted["input_audio_channels"] = list(self.input_channels)
            granted["output_audio_channels"] = list(self.output_channels)
        else:
            pass
        if self.plugin_output_ports:
            granted["plugin_output_ports"] = [
                port.to_dict() for port in self.plugin_output_ports
            ]
        else:
            pass
        if "image" in self.input_modalities:
            granted["input_image_format"] = dict(
                types=["image/jpeg", "image/png"],
                max_bytes=self.max_image_bytes,
                max_frames_per_unit=self.image_frames_per_unit[
                    self.default_max_slice_nums - 1
                ],
                max_slice_nums=len(self.image_frames_per_unit),
                default_max_slice_nums=self.default_max_slice_nums,
                max_stack_frames=self.max_stack_frames,
                max_stack_slice_nums=self.max_stack_slice_nums,
            )
        else:
            pass
        return granted


@dataclass(frozen=True)
class Unit:
    index: int
    start_sample: int
    pcm: bytes
    real_samples: int
    eos: bool = False
    output_modalities: tuple[str, ...] | None = None
    images: tuple[bytes, ...] = ()
    ready_observation: SessionUnitReadyObservation | None = None
    input_sequence: int | None = None

    @property
    def unit_id(self) -> str:
        return f"unit_{self.index}"

    @property
    def pipeline_sequence(self) -> int:
        return self.index if self.input_sequence is None else self.input_sequence


@dataclass(frozen=True, kw_only=True)
class Envelope:
    event: OutputEvent | ControlEvent
    # Note (Junnan Li): Control acknowledgements and response terminals survive the purge at close.
    is_control: bool = False
    unit: Unit | None = None
    chunk_index: int = 0
    output_modalities: tuple[str, ...] | None = None


class OutputSink(Protocol):
    def __call__(
        self, event: OutputEvent, unit: Unit | None = None
    ) -> Awaitable[None]: ...


PlaybackControlSink = Callable[[PlaybackControl], None]


class AnswerListener(Protocol):
    def __call__(self) -> None: ...


class InteractionAdapter:
    """Adapters override what they support; the runtime never probes for methods."""

    tentative_barge_in_enabled: bool = False
    # Units the adapter keeps in the pipeline at once; above 1, process returns before the unit is answered.
    max_unanswered_units: int = 1
    # Set when max_unanswered_units is above 1 and the runtime times the units; the adapter calls it for each answer.
    unit_answered: AnswerListener | None = None

    def set_limits(self, limits: RuntimeLimits) -> None:
        pass

    def set_playback_control_sink(self, sink: PlaybackControlSink | None) -> None:
        pass

    async def open(
        self, session_id: str, config: SessionConfiguration, emit: OutputSink
    ) -> None:
        raise NotImplementedError

    def startup_output(self) -> tuple[OutputEvent, ...]:
        """Return output prepared at admission, after session.updated."""
        return ()

    async def process(self, unit: Unit) -> int | tuple[int, int]:
        raise NotImplementedError

    async def clear(self) -> int:
        return 0

    async def cancel(self) -> None:
        raise ProtocolError("not_supported", "this session does not cancel responses")

    async def cancel_at_input(self, accepted_samples: int) -> None:
        """A cancel arriving after accepted_samples of input, some of which may still wait for the model."""
        await self.cancel()

    async def truncate(self, item_id: str, audio_end_ms: float) -> None:
        raise ProtocolError("not_supported", "this session does not truncate responses")

    async def answer_call(self, call_id: str, output: str) -> None:
        raise ProtocolError("not_supported", "this session makes no function calls")

    async def create_item(self, role: Literal["user", "system"], text: str) -> None:
        raise ProtocolError(
            "not_supported", "this session does not accept injected messages"
        )

    async def say(self, text: str) -> None:
        raise ProtocolError("not_supported", "this session does not speak given text")

    async def commit(self) -> None:
        raise ProtocolError(
            "not_supported", "this session does not take client commits"
        )

    async def update(self, config: SessionConfiguration) -> None:
        """A hot update of an OPEN session; admission fields never change here."""

    async def update_at_input(
        self, config: SessionConfiguration, accepted_samples: int
    ) -> None:
        """A hot update arriving after accepted_samples of input; an adapter that applies updates at an input position overrides this."""
        await self.update(config)

    async def finish_tail(self, last_unit: Unit, max_tail_units: int) -> None:
        """Finish a native reply after the client's final input unit."""
        raise ProtocolError("not_supported", "natural finish is unavailable")

    async def close(self) -> None:
        raise NotImplementedError


class AdapterFactory(Protocol):
    def __call__(self) -> InteractionAdapter: ...

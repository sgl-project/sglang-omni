"""Realtime unit identity, adapter contracts, session failures and resource configuration."""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Protocol, get_args

from sglang_omni.pipeline.types import SessionIdleTimeoutError, SessionOutputBudgetError
from sglang_omni.profiler.duplex_events import SessionUnitReadyObservation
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
)
from sglang_omni.serve.realtime.control import ControlEvent
from sglang_omni.serve.realtime.output import OutputEvent, PlaybackControl
from sglang_omni.serve.realtime.schema import (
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
    output_audio_channels: int = 1
    output_modalities: tuple[str, ...] = ("text",)
    max_granted_modalities: int = 1
    turn_control: tuple[str | None, ...] = (None,)
    native_unit_ms: int = 20
    # Note (Junnan Li): The exact unit, in input samples, of a cadence that is not whole samples. Units then differ by one sample so their boundaries never drift from it, and native_unit_ms is its rounded wire value.
    native_unit_samples: Fraction | None = None
    tail_policy: TailPolicy = "flush"
    partial_style: PartialStyle = "append_only"
    input_modalities: tuple[str, ...] = ("audio",)
    max_image_bytes: int = 512 * 1024
    sampling_parameters: tuple[str, ...] = ()
    # The functions the session asks the client to run, which the client may declare as tools.
    function_names: tuple[str, ...] = ()
    supports_reference_audio: bool = False
    voices: tuple[str, ...] = ()
    supports_instruction_updates: bool = False
    supports_sampling_updates: bool = False
    supports_truncate: bool = False
    supports_cancel: bool = False
    supports_client_commit: bool = False
    skips_screen_blocks: bool = False
    supports_natural_finish: bool = False
    # note (Junnan Li): Frame cap per unit, indexed by the session's max_slice_nums minus one.
    image_frames_per_unit: tuple[int, ...] = (1,)
    default_max_slice_nums: int = 1
    # Note (Junnan Li): Keys of sglang.model_options the deployment's model defines; the adapter owns their values. The hot ones may change while the session is OPEN.
    model_options: tuple[str, ...] = ()
    hot_model_options: tuple[str, ...] = ()
    native_input_frame_samples: int | None = None
    # Note (Junnan Li): Only the ports the protocol does not interpret; reply audio is the granted output format above.
    plugin_output_ports: tuple[PluginPort, ...] = ()
    supports_priority_output_control: bool = False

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
        elif self.native_unit_samples is not None and self.native_unit_ms != round(
            samples_to_ms(self.native_unit_samples, self.input_sample_rate_hz)
        ):
            raise ValueError("native_unit_ms must round the declared unit samples")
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
        elif self.max_image_bytes <= 0 or min(self.image_frames_per_unit) <= 0:
            raise ValueError("positive image byte and frame limits required")
        elif not 1 <= self.default_max_slice_nums <= len(self.image_frames_per_unit):
            raise ValueError("default slice count exceeds the slice limit")
        elif self.tail_policy not in get_args(TailPolicy):
            raise ValueError("unsupported tail policy")
        elif (
            not self.output_modalities
            or set(self.output_modalities) - SUPPORTED_OUTPUT_MODALITIES
        ):
            raise ValueError("unsupported output modalities")
        elif self.max_granted_modalities < 1 or not self.turn_control:
            raise ValueError("a grant needs one modality and one turn control")
        else:
            pass

    @property
    def native_unit_bytes(self) -> int:
        native_unit_samples = (
            self.input_sample_rate_hz * self.native_unit_ms // MS_PER_SECOND
        )
        return native_unit_samples * PCM16_BYTES_PER_SAMPLE

    def unit_start_sample(self, unit_index: int) -> int:
        """The first sample of a unit on the declared cadence."""
        if self.native_unit_samples is None:
            return unit_index * self.native_unit_bytes // PCM16_BYTES_PER_SAMPLE
        else:
            return math.floor(unit_index * self.native_unit_samples)

    def unit_bytes(self, unit_index: int) -> int:
        if self.native_unit_samples is None:
            return self.native_unit_bytes
        else:
            return (
                self.unit_start_sample(unit_index + 1)
                - self.unit_start_sample(unit_index)
            ) * PCM16_BYTES_PER_SAMPLE

    def split_units(self, first_unit_index: int, byte_count: int) -> tuple[int, int]:
        """Whole units in the audio that starts unit first_unit_index, and the bytes left after them."""
        if self.native_unit_samples is None:
            return divmod(byte_count, self.native_unit_bytes)
        else:
            start_sample = self.unit_start_sample(first_unit_index)
            end_sample = start_sample + byte_count // PCM16_BYTES_PER_SAMPLE
            end_unit_index = math.ceil((end_sample + 1) / self.native_unit_samples) - 1
            return (
                end_unit_index - first_unit_index,
                (end_sample - self.unit_start_sample(end_unit_index))
                * PCM16_BYTES_PER_SAMPLE,
            )

    def unit_offset_at(self, first_unit_index: int, offset_ms: float) -> int:
        """Units between first_unit_index and the unit holding the instant offset_ms after it starts."""
        if self.native_unit_samples is None:
            return math.floor(offset_ms / self.native_unit_ms)
        else:
            sample = self.unit_start_sample(first_unit_index) + math.floor(
                offset_ms * self.input_sample_rate_hz / MS_PER_SECOND
            )
            return (
                math.ceil((sample + 1) / self.native_unit_samples)
                - 1
                - first_unit_index
            )

    def input_duration_ms(self, sample_count: int) -> float:
        return samples_to_ms(sample_count, self.input_sample_rate_hz)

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
            partial_style=self.partial_style,
            pressure_policy="reject",
            strict_order=True,
            sampling_parameters=list(self.sampling_parameters),
            supports_reference_audio=self.supports_reference_audio,
            supports_instruction_updates=self.supports_instruction_updates,
            supports_sampling_updates=self.supports_sampling_updates,
            skips_screen_blocks=self.skips_screen_blocks,
        )
        if self.native_unit_samples is not None:
            granted["native_unit_samples"] = dict(
                numerator=self.native_unit_samples.numerator,
                denominator=self.native_unit_samples.denominator,
            )
        else:
            pass
        if self.output_audio_channels != 1:
            granted["output_audio_format"]["channels"] = self.output_audio_channels
        else:
            pass
        if self.model_options:
            granted["model_options"] = list(self.model_options)
            granted["hot_model_options"] = list(self.hot_model_options)
        else:
            pass

        if self.supports_natural_finish:
            granted["supports_natural_finish"] = True
        else:
            pass

        if self.voices:
            granted["voices"] = list(self.voices)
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


class InteractionAdapter:
    """Adapters override what they support; the runtime never probes for methods."""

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

    async def truncate(self, item_id: str, audio_end_ms: float) -> None:
        raise ProtocolError("not_supported", "this session does not truncate responses")

    async def answer_call(self, call_id: str, output: str) -> None:
        raise ProtocolError("not_supported", "this session makes no function calls")

    async def commit(self) -> None:
        raise ProtocolError(
            "not_supported", "this session does not take client commits"
        )

    async def update(self, config: SessionConfiguration) -> None:
        """A hot update of an OPEN session; admission fields never change here."""

    async def finish_tail(self, last_unit: Unit, max_tail_units: int) -> None:
        """Finish a native reply after the client's final input unit."""
        raise ProtocolError("not_supported", "natural finish is unavailable")

    async def close(self) -> None:
        raise NotImplementedError


class AdapterFactory(Protocol):
    def __call__(self) -> InteractionAdapter: ...

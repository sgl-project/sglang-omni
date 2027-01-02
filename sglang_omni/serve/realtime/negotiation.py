"""Validate and negotiate realtime session configuration."""

import copy
from dataclasses import dataclass

from pydantic import ValidationError

from sglang_omni.serve.realtime.schema import (
    DEFAULT_MAX_TAIL_UNITS,
    GrantedCapabilities,
    SessionConfiguration,
    SessionState,
    SessionType,
    SessionUpdateRequest,
)
from sglang_omni.serve.realtime.types import Capabilities, ProtocolError, RuntimeLimits


def merge_config(
    current: dict[str, object], patch: dict[str, object]
) -> dict[str, object]:
    merged_config = copy.deepcopy(current)
    for key, patch_value in patch.items():
        current_value = merged_config.get(key)
        if isinstance(patch_value, dict) and isinstance(current_value, dict):
            merged_config[key] = merge_config(current_value, patch_value)
        else:
            merged_config[key] = copy.deepcopy(patch_value)
    return merged_config


def admission_fields(
    config: SessionConfiguration, *, capabilities: Capabilities
) -> SessionConfiguration:
    """Fields fixed once the session is OPEN; everything else may be hot-updated."""
    admission_config = copy.deepcopy(config)
    admission_config.pop("output_modalities", None)
    if not admission_config.get("sglang", {}).get("tentative_barge_in", False):
        admission_config.get("audio", {}).get("input", {}).pop("turn_detection", None)
    else:
        pass
    admission_config.pop("tools", None)
    admission_config.pop("tool_choice", None)
    if capabilities.supports_instruction_updates:
        admission_config.pop("instructions", None)
    else:
        pass
    # Node options change the way instructions do: through the graph's configure.
    admission_config.get("sglang", {}).pop("nodes", None)
    if not admission_config.get("sglang", True):
        admission_config.pop("sglang", None)
    else:
        pass
    if capabilities.supports_sampling_updates:
        extension = admission_config.get("sglang", {})
        extension.pop("sampling", None)
        # Note (ruoyu): A session opened without sglang must compare equal to one whose only sglang field was sampling.
        if not extension:
            admission_config.pop("sglang", None)
        else:
            pass
    else:
        pass
    return admission_config


@dataclass(kw_only=True)
class SessionNegotiation:
    model: str
    capabilities: Capabilities
    limits: RuntimeLimits

    def negotiate(
        self, current: SessionConfiguration, state: SessionState, patch: object
    ) -> tuple[SessionConfiguration, GrantedCapabilities]:
        try:
            candidate = SessionUpdateRequest.model_validate(
                {
                    "session": (
                        merge_config(dict(current), patch)
                        if isinstance(patch, dict)
                        else patch
                    )
                }
            ).session
        except ValidationError as exc:
            location = ".".join(str(part) for part in exc.errors()[0]["loc"])
            raise ProtocolError(
                "invalid_request", "invalid session configuration", location
            ) from exc
        if state == "OPEN" and admission_fields(
            candidate, capabilities=self.capabilities
        ) != admission_fields(current, capabilities=self.capabilities):
            raise ProtocolError("invalid_state", "session field is frozen")
        elif (
            "instructions" in candidate
            and len(candidate["instructions"]) > self.limits.max_history_chars
        ):
            raise ProtocolError(
                "invalid_request", "instructions exceed context or have invalid type"
            )
        elif candidate.get("model", self.model) != self.model:
            raise ProtocolError("invalid_request", "model differs from deployment")
        elif candidate.get("type", "realtime") != "realtime":
            raise ProtocolError("invalid_request", "session type is unavailable")
        elif not self.capabilities.accepts_client_tools and any(
            tool["name"] not in self.capabilities.function_names
            for tool in candidate.get("tools", [])
        ):
            raise ProtocolError(
                "not_applicable", "function is unavailable", "session.tools"
            )
        elif candidate.get("tool_choice", "auto") != "auto":
            # note (cuzmi): The model alone decides when it calls a function, so a client can neither require a call nor rule one out.
            raise ProtocolError(
                "not_applicable", "tool choice is unavailable", "session.tool_choice"
            )
        else:
            pass
        self.validate_audio(candidate)
        requested_modalities = candidate.get(
            "output_modalities", list(self.capabilities.output_modalities)
        )
        granted_modalities = [
            modality
            for modality in requested_modalities
            if modality in self.capabilities.output_modalities
        ][: self.capabilities.max_granted_modalities]
        if not granted_modalities:
            raise ProtocolError("invalid_request", "no supported output combination")
        else:
            pass
        self.validate_extension(candidate)
        extension = candidate.get("sglang", {})
        if extension.get("tentative_barge_in", False):
            if not extension.get("priority_output_control", False):
                raise ProtocolError(
                    "invalid_request",
                    "tentative barge-in requires priority output control",
                    "session.sglang.tentative_barge_in",
                )
            elif "audio" not in granted_modalities:
                raise ProtocolError(
                    "invalid_request",
                    "tentative barge-in requires granted audio output",
                    "session.sglang.tentative_barge_in",
                )
            else:
                pass
        else:
            pass
        return self.grant(candidate, requested_modalities, granted_modalities)

    def validate_audio(self, candidate: SessionConfiguration) -> None:
        audio = candidate.get("audio", {})
        for direction, audio_format, sample_rate_hz, channel_counts in (
            (
                "input",
                audio.get("input", {}).get("format"),
                self.capabilities.input_sample_rate_hz,
                self.capabilities.input_channels,
            ),
            (
                "output",
                audio.get("output", {}).get("format"),
                self.capabilities.output_sample_rate_hz,
                self.capabilities.output_channels,
            ),
        ):
            if audio_format is None:
                pass
            elif {
                key: value for key, value in audio_format.items() if key != "channels"
            } != dict(type="audio/pcm", rate=sample_rate_hz):
                raise ProtocolError(
                    "invalid_request",
                    "unsupported PCM format or sample rate",
                    f"session.audio.{direction}.format",
                )
            elif audio_format.get("channels", 1) not in channel_counts:
                raise ProtocolError(
                    "not_applicable",
                    f"{audio_format['channels']}-channel {direction} audio is unavailable",
                    f"session.audio.{direction}.format.channels",
                )
            else:
                pass
        turn_detection = audio.get("input", {}).get("turn_detection")
        if turn_detection is None:
            pass
        elif not any(self.capabilities.turn_control):
            raise ProtocolError(
                "not_applicable", "VAD is only available for turn-based sessions"
            )
        elif (
            turn_detection.get("type", "server_vad")
            not in self.capabilities.turn_control
        ):
            raise ProtocolError(
                "not_applicable",
                "turn detection type is unavailable",
                "session.audio.input.turn_detection.type",
            )
        else:
            pass

    def validate_extension(self, candidate: SessionConfiguration) -> None:
        extension = candidate.get("sglang", {})
        finish_mode = extension.get("finish_mode", "input_end")
        if finish_mode == "natural" and not self.capabilities.supports_natural_finish:
            raise ProtocolError(
                "not_applicable",
                "natural finish is unavailable",
                "session.sglang.finish_mode",
            )
        elif "max_tail_units" in extension and finish_mode != "natural":
            raise ProtocolError(
                "invalid_request",
                "max_tail_units requires natural finish",
                "session.sglang.max_tail_units",
            )
        else:
            pass
        if (
            extension.get("priority_output_control", False)
            and not self.capabilities.supports_priority_output_control
        ):
            raise ProtocolError(
                "not_applicable",
                "priority output control is unavailable",
                "session.sglang.priority_output_control",
            )
        else:
            pass
        if (
            extension.get("tentative_barge_in", False)
            and not self.capabilities.supports_tentative_barge_in
        ):
            raise ProtocolError(
                "not_applicable",
                "tentative barge-in is unavailable",
                "session.sglang.tentative_barge_in",
            )
        else:
            pass
        unsupported_sampling = set(extension.get("sampling", {})) - set(
            self.capabilities.sampling_parameters
        )
        if unsupported_sampling:
            raise ProtocolError(
                "not_applicable",
                f"unsupported sampling parameters: {', '.join(sorted(unsupported_sampling))}",
                "session.sglang.sampling",
            )
        else:
            pass
        unsupported_engine = set(extension.get("engine", {})) - set(
            self.capabilities.engine_options
        )
        if unsupported_engine:
            raise ProtocolError(
                "not_applicable",
                f"unsupported engine options: {', '.join(sorted(unsupported_engine))}",
                "session.sglang.engine",
            )
        else:
            pass
        if "voice" in extension and extension["voice"] not in self.capabilities.voices:
            raise ProtocolError(
                "not_applicable",
                "voice is unavailable",
                "session.sglang.voice",
            )
        else:
            pass
        for field in ("reference_audio", "tts_reference_audio"):
            if field in extension and not self.capabilities.supports_reference_audio:
                raise ProtocolError(
                    "not_applicable",
                    "reference audio is unavailable",
                    f"session.sglang.{field}",
                )
            else:
                pass
        unsupported_avatar = set(extension.get("avatar", {})) - set(
            self.capabilities.avatar_settings
        )
        if unsupported_avatar:
            raise ProtocolError(
                "not_applicable",
                f"unsupported avatar settings: {', '.join(sorted(unsupported_avatar))}",
                "session.sglang.avatar",
            )
        else:
            pass
        if (
            "max_slice_nums" in extension
            and "image" not in self.capabilities.input_modalities
        ):
            raise ProtocolError(
                "not_applicable",
                "image input is unavailable",
                "session.sglang.max_slice_nums",
            )
        elif "max_slice_nums" in extension and extension["max_slice_nums"] > len(
            self.capabilities.image_frames_per_unit
        ):
            raise ProtocolError(
                "invalid_request",
                "slice count exceeds deployment limit",
                "session.sglang.max_slice_nums",
            )
        else:
            pass
        stack_frames = extension.get("stack_frames", 1)
        slice_count = extension.get(
            "max_slice_nums", self.capabilities.default_max_slice_nums
        )
        if (
            "stack_frames" in extension
            and "image" not in self.capabilities.input_modalities
        ):
            raise ProtocolError(
                "not_applicable",
                "image input is unavailable",
                "session.sglang.stack_frames",
            )
        elif stack_frames > self.capabilities.max_stack_frames:
            raise ProtocolError(
                "invalid_request",
                "stacked frame count exceeds deployment limit",
                "session.sglang.stack_frames",
            )
        elif stack_frames > 1 and slice_count > self.capabilities.max_stack_slice_nums:
            raise ProtocolError(
                "invalid_request",
                f"stacked frames need max_slice_nums {self.capabilities.max_stack_slice_nums} or lower",
                "session.sglang.stack_frames",
            )
        else:
            pass
        native_unit_ms = extension.get("timebase", {}).get(
            "native_unit_ms", self.capabilities.native_unit_ms
        )
        if (
            extension.get("tail_policy", self.capabilities.tail_policy)
            != self.capabilities.tail_policy
        ):
            raise ProtocolError("invalid_request", "tail policy is unavailable")
        elif native_unit_ms != self.capabilities.native_unit_ms:
            raise ProtocolError("invalid_request", "native cadence is fixed")
        else:
            pass

    def grant(
        self,
        candidate: SessionConfiguration,
        requested_modalities: list[str],
        granted_modalities: list[str],
    ) -> tuple[SessionConfiguration, GrantedCapabilities]:
        granted = self.capabilities.to_granted_capabilities()
        if "image" in self.capabilities.input_modalities:
            slice_count = candidate.get("sglang", {}).get(
                "max_slice_nums", self.capabilities.default_max_slice_nums
            )
            stack_frames = candidate.get("sglang", {}).get("stack_frames", 1)
            if stack_frames > 1:
                granted["input_image_format"]["max_frames_per_unit"] = stack_frames
            else:
                granted["input_image_format"]["max_frames_per_unit"] = (
                    self.capabilities.image_frames_per_unit[slice_count - 1]
                )
        else:
            pass
        granted.update(
            {
                "output_modalities": granted_modalities,
                "limits": self.limits.granted_limits(),
                "rejections": [],
            }
        )
        requested_microturn_ms = (
            candidate.get("sglang", {}).get("timebase", {}).get("microturn_ms")
        )
        if requested_microturn_ms is not None:
            granted["rejections"].append(
                dict(
                    field="sglang.timebase.microturn_ms",
                    requested=requested_microturn_ms,
                    reason="external chunks are variable length; no fixed external cadence",
                    granted=None,
                )
            )
        else:
            pass
        granted["microturn_ms"] = None
        if self.capabilities.supports_natural_finish:
            extension = candidate.setdefault("sglang", {})
            extension.setdefault("finish_mode", "input_end")
            if extension["finish_mode"] == "natural":
                extension.setdefault("max_tail_units", DEFAULT_MAX_TAIL_UNITS)
            else:
                pass
        else:
            pass
        if granted_modalities != requested_modalities:
            granted["rejections"].append(
                dict(
                    field="output_modalities",
                    requested=requested_modalities,
                    reason="deployment modalities",
                    granted=granted_modalities,
                )
            )
        else:
            pass
        audio = candidate.setdefault("audio", {})
        audio.setdefault("input", {}).setdefault(
            "format",
            dict(type="audio/pcm", rate=self.capabilities.input_sample_rate_hz),
        )
        audio.setdefault("output", {}).setdefault(
            "format",
            dict(type="audio/pcm", rate=self.capabilities.output_sample_rate_hz),
        )
        if "channels" in audio["input"]["format"]:
            granted["input_audio_format"]["channels"] = audio["input"]["format"][
                "channels"
            ]
        else:
            pass
        if "channels" in audio["output"]["format"]:
            granted["output_audio_format"]["channels"] = audio["output"]["format"][
                "channels"
            ]
        else:
            pass
        session_type: SessionType = "realtime"
        candidate.update(
            {
                "model": self.model,
                "type": session_type,
                "output_modalities": granted_modalities,
            }
        )
        return candidate, granted

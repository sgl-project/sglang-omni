# SPDX-License-Identifier: Apache-2.0
"""Pure session.update normalization and GA echo builder."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from sglang_omni.agent.adapters.realtime_protocol import (
    optional_string,
    pcm_format_dict,
)


@dataclass(frozen=True, kw_only=True)
class SessionUpdateConfig:
    echo: dict[str, object]
    voice: str
    instructions: str
    turn_detection: dict[str, object]
    tools: list[dict[str, object]]
    schemas: dict[str, dict[str, object]]


def build_session_update_config(
    session_obj: Mapping[str, object], default_voice: str, model_name: str
) -> SessionUpdateConfig:
    audio_raw = session_obj.get("audio")
    audio = audio_raw if isinstance(audio_raw, Mapping) else {}
    input_raw = audio.get("input")
    input_audio = input_raw if isinstance(input_raw, Mapping) else {}
    output_raw = audio.get("output")
    output_audio = output_raw if isinstance(output_raw, Mapping) else {}
    vad_raw = input_audio.get("turn_detection")
    vad_cfg = vad_raw if isinstance(vad_raw, Mapping) else {}

    turn_detection: dict[str, object] = {
        "type": "server_vad",
        "create_response": True,
        "interrupt_response": True,
    }
    for numeric_key in ("threshold", "prefix_padding_ms", "silence_duration_ms"):
        value = vad_cfg.get(numeric_key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            turn_detection[numeric_key] = value
        else:
            pass

    pcm_format = pcm_format_dict()
    instruction_text = optional_string(session_obj.get("instructions")) or ""
    voice_value = optional_string(output_audio.get("voice"))
    voice = voice_value if voice_value else default_voice
    tools_raw = session_obj.get("tools")
    tools: list[dict[str, object]] = []
    if isinstance(tools_raw, list):
        for entry in tools_raw:
            if isinstance(entry, dict):
                tools.append({str(k): v for k, v in entry.items()})
            else:
                pass
    else:
        pass

    schemas: dict[str, dict[str, object]] = {}
    for tool in tools:
        name = optional_string(tool.get("name"))
        params = tool.get("parameters")
        if name is not None:
            schemas[name] = (
                dict(params) if isinstance(params, Mapping) else {"type": "object"}
            )
        else:
            pass

    echo = dict(session_obj)
    echo["type"] = "realtime"
    echo["model"] = model_name
    echo["instructions"] = instruction_text
    echo["output_modalities"] = ["audio"]
    echo["audio"] = {
        "input": {"format": dict(pcm_format), "turn_detection": dict(turn_detection)},
        "output": {"format": dict(pcm_format), "voice": voice},
    }
    echo["tools"] = tools
    if "tool_choice" not in echo:
        echo["tool_choice"] = "auto"
    else:
        pass
    return SessionUpdateConfig(
        echo=echo,
        voice=voice,
        instructions=instruction_text,
        turn_detection=turn_detection,
        tools=tools,
        schemas=schemas,
    )

"""The gateway's settings: launch arguments, then an optional YAML file."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from typing import Literal, get_args, get_origin

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic.fields import FieldInfo

MIGRATED_VARIABLES = {
    "ASR_BASE_URL",
    "ASR_MODEL",
    "CDP_PORT",
    "DESKTOP",
    "DUMP_DIR",
    "EXECUTOR_BASE_URL",
    "EXECUTOR_MODEL",
    "EXECUTOR_REASONING",
    "EXECUTOR_STYLE",
    "FRONT_WS",
    "HEADED",
    "MAX_STEPS",
    "NATIVE_CAPTURE_HELPER",
    "NATIVE_CLIENT",
    "SESSION_LOG_DIR",
    "START_URL",
    "STATUS_BAR",
    "VAD_RMS",
    "VAD_TRACE",
    "VISION_BASE_URL",
    "VISION_MODEL",
    "VISION_REASONING",
    "VOCABULARY",
}
RETIRED_VARIABLES = {
    "CALLS_PER_STEP": "fixed",
    "EXECUTOR_THINKING": "removed",
    "FRONT_FRAME_PERIOD_S": "fixed",
    "KEPT_SCREENSHOTS": "fixed",
    "MEMORY_BUDGET_CHARACTERS": "fixed",
    "MEMORY_RECENT_EVENTS": "fixed",
    "NATIVE_CLIENT_URL": "derived from --host and --port",
    "PARTIAL_EVERY_S": "fixed",
    "REASONING_TOKENS": "fixed",
}


def option(
    default: str | int | float | bool | None, group: str, text: str
) -> FieldInfo:
    return Field(default, description=text, json_schema_extra={"group": group})


class Settings(BaseModel):
    """Each field is a launch argument (max_steps is --max-steps) and a field of the YAML file."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    host: str = option("127.0.0.1", "server", "address to listen on")
    port: int = option(8900, "server", "port to listen on")

    executor_base_url: str = option(
        "http://127.0.0.1:28903/v1", "models", "router and fast path endpoint"
    )
    executor_model: str = option("Qwen/Qwen3.8-27B", "models", "router model")
    executor_reasoning: str | None = option(
        None, "models", "reasoning_effort of the router, for example none"
    )
    vision_base_url: str = option(
        "", "models", "screenshot executor endpoint (default: --executor-base-url)"
    )
    vision_model: str = option(
        "", "models", "screenshot executor model (default: --executor-model)"
    )
    vision_reasoning: str | None = option(
        None, "models", "reasoning_effort of the screenshot executor, for example low"
    )
    asr_base_url: str = option(
        "http://127.0.0.1:28902/v1", "models", "speech recognition endpoint"
    )
    asr_model: str = option("Qwen/Qwen3-ASR-1.7B", "models", "speech recognition model")
    front_ws: str = option(
        "", "models", "full-duplex front WebSocket URL (default: off)"
    )

    vocabulary: str = option(
        "SGLang, SGLive, vLLM", "voice", "names the recognizer tends to mangle"
    )
    vad_rms: float = option(500, "voice", "how loud a chunk must be to count as speech")

    executor_style: Literal["line", "tools"] = option(
        "line", "executor", "action lines or streamed function calls"
    )
    max_steps: int = option(25, "executor", "most steps in one request")
    executor_notes: bool = option(
        False, "executor", "keep notes across pages, in line style"
    )

    desktop: bool = option(False, "screen", "operate the real macOS or Windows desktop")
    headed: bool = option(False, "screen", "show the browser window")
    start_url: str | None = option(
        None, "screen", "pages to open, comma-separated (default: testpage/form.html)"
    )
    status_bar: bool = option(True, "screen", "status bar above every window")
    native_client: bool = option(False, "screen", "macOS desktop without a web page")
    native_capture_helper: str | None = option(
        None, "screen", "microphone program to use instead of the included one"
    )

    dump_dir: str | None = option(
        None, "debug", "folder for screenshots and the action log"
    )
    vad_trace: str | None = option(
        None, "debug", "file for microphone levels and transcripts"
    )
    session_log_dir: str | None = option(
        None, "debug", "folder for browser session logs (default: results/sessions)"
    )
    cdp_port: int | None = option(
        None, "debug", "port for a test or recorder to attach to the browser"
    )

    @field_validator("front_ws", mode="before")
    @classmethod
    def front_off(cls, value: object) -> object:
        # YAML reads a bare off as false.
        return "" if value is False or value == "off" else value

    @model_validator(mode="before")
    @classmethod
    def vision_follows_executor(cls, values: dict[str, object]) -> dict[str, object]:
        defaults = cls.model_fields
        values = dict(values)
        for name in ("base_url", "model"):
            values[f"vision_{name}"] = values.get(f"vision_{name}") or values.get(
                f"executor_{name}", defaults[f"executor_{name}"].default
            )
        return values

    @property
    def native_client_url(self) -> str:
        host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(self.host, self.host)
        return f"ws://{f'[{host}]' if ':' in host else host}:{self.port}/ws"


def from_command_line(arguments: Sequence[str] | None = None) -> Settings:
    parser = argparse.ArgumentParser(
        prog="python -m gateway",
        usage="%(prog)s [--config FILE] [options]",
        description="Start the SGLive gateway. API keys stay in environment variables.",
        argument_default=argparse.SUPPRESS,
        allow_abbrev=False,
    )
    parser.add_argument(
        "--config", help="YAML file with the same names, such as max_steps: 40"
    )
    ignored = []
    groups: dict[str, argparse._ArgumentGroup] = {}
    for name, field in Settings.model_fields.items():
        group = field.json_schema_extra["group"]
        if group not in groups:
            groups[group] = parser.add_argument_group(group)
        else:
            pass
        has_default = field.default not in (None, "")
        text = field.description + (
            f" (default: {field.default})" if has_default else ""
        )
        flag = f"--{name.replace('_', '-')}"
        if field.annotation is bool:
            argument = groups[group].add_argument(
                flag, help=text, action=argparse.BooleanOptionalAction
            )
        elif get_origin(field.annotation) is Literal:
            argument = groups[group].add_argument(
                flag, help=text, choices=get_args(field.annotation)
            )
        else:
            argument = groups[group].add_argument(flag, help=text)
        variable = name.upper()
        if variable in MIGRATED_VARIABLES and variable in os.environ:
            flags = " or ".join(argument.option_strings)
            ignored.append(f"{variable} (use {flags})")
        else:
            pass
    parsed, unknown = parser.parse_known_args(arguments)
    if unknown:
        # Only the names: the value can be a key.
        names = [part.split("=")[0] for part in unknown if part.startswith("--")]
        parser.error(f"unrecognized arguments: {' '.join(names) or 'extra values'}")
    else:
        chosen = vars(parsed)
    path = chosen.pop("config", None)
    try:
        loaded = Settings.model_validate((read_file(path) if path else {}) | chosen)
    except ValidationError as error:
        # Without the values: a key put in the wrong place must not be printed.
        parser.error(
            "; ".join(
                f"{'.'.join(map(str, item['loc']))}: {item['msg']}"
                for item in error.errors()
            )
        )
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(f"--config: {error}")
    ignored.extend(
        f"{variable} ({reason})"
        for variable, reason in RETIRED_VARIABLES.items()
        if variable in os.environ
    )
    if ignored:
        print(
            f"Warning: SGLive ignores legacy environment variables {', '.join(ignored)}",
            file=sys.stderr,
        )
    else:
        pass
    return loaded


def read_file(path: str) -> dict[str, object]:
    with open(path, encoding="utf-8") as file:
        values = yaml.safe_load(file) or {}
    if not isinstance(values, dict):
        raise ValueError(f"{path} must hold one name: value a line")
    else:
        return {name: value for name, value in values.items() if value is not None}


# python -m gateway replaces this before it imports the modules that read it.
settings = Settings()

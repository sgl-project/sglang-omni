"""The gateway's settings: launch arguments, an optional YAML file, then the old environment variables."""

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
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic.fields import FieldInfo

# These also have an old environment variable of the same name in capitals. A new setting does not get one.
OLD_VARIABLES = (
    "executor_base_url",
    "executor_model",
    "executor_reasoning",
    "vision_base_url",
    "vision_model",
    "vision_reasoning",
    "asr_base_url",
    "asr_model",
    "front_ws",
    "vocabulary",
    "vad_rms",
    "executor_style",
    "max_steps",
    "desktop",
    "headed",
    "start_url",
    "status_bar",
    "native_client",
    "native_capture_helper",
    "dump_dir",
    "vad_trace",
    "session_log_dir",
    "cdp_port",
)
# These are fixed now, so setting one has no effect.
REMOVED_VARIABLES = (
    "REASONING_TOKENS",
    "KEPT_SCREENSHOTS",
    "CALLS_PER_STEP",
    "EXECUTOR_THINKING",
    "PARTIAL_EVERY_S",
    "FRONT_FRAME_PERIOD_S",
    "MEMORY_RECENT_EVENTS",
    "MEMORY_BUDGET_CHARACTERS",
)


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

    _from_environment: list[str] = PrivateAttr(default_factory=list)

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

    def warn_old_variables(self) -> None:
        for name in self._from_environment:
            prefix = "--no-" if getattr(self, name) is False else "--"
            flag = prefix + name.replace("_", "-")
            print(
                f"{name.upper()} is an old environment variable; use {flag} instead.",
                file=sys.stderr,
            )
        for variable in REMOVED_VARIABLES:
            if os.environ.get(variable):
                print(f"{variable} no longer has an effect.", file=sys.stderr)
            else:
                pass


def from_environment() -> dict[str, str | bool]:
    values: dict[str, str | bool] = {}
    for name in OLD_VARIABLES:
        value = os.environ.get(name.upper())
        if not value:
            pass
        elif name == "status_bar":
            values[name] = value.casefold() not in ("0", "off")
        elif Settings.model_fields[name].annotation is bool:
            values[name] = value == "1"
        else:
            values[name] = value
    return values


def load(chosen: dict[str, object]) -> Settings:
    old = from_environment()
    loaded = Settings.model_validate(old | chosen)
    loaded._from_environment = [name for name in old if name not in chosen]
    return loaded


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
            groups[group].add_argument(
                flag, help=text, action=argparse.BooleanOptionalAction
            )
        elif get_origin(field.annotation) is Literal:
            groups[group].add_argument(
                flag, help=text, choices=get_args(field.annotation)
            )
        else:
            groups[group].add_argument(flag, help=text)
    chosen = vars(parser.parse_args(arguments))
    path = chosen.pop("config", None)
    try:
        return load((read_file(path) if path else {}) | chosen)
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


def read_file(path: str) -> dict[str, object]:
    with open(path, encoding="utf-8") as file:
        values = yaml.safe_load(file) or {}
    if not isinstance(values, dict):
        raise ValueError(f"{path} must hold one name: value a line")
    else:
        return {name: value for name, value in values.items() if value is not None}


def __getattr__(name: str) -> Settings:
    # Read on first use, so python -m gateway can set it first and an argument can replace a malformed variable.
    if name == "settings":
        return globals().setdefault(name, load({}))
    else:
        raise AttributeError(name)

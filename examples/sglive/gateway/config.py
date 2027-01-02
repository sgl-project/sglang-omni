"""The gateway's settings: launch arguments, then an optional YAML file."""

from __future__ import annotations

import argparse
import ipaddress
import re
import sys
from collections.abc import Sequence
from typing import Literal, get_args, get_origin
from urllib.parse import urlsplit

import yaml
from gateway.model_profiles import model_profile
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic.fields import FieldInfo


def option(
    default: str | int | float | bool | None,
    group: str,
    text: str,
    *,
    ge: int | float | None = None,
    le: int | float | None = None,
    gt: int | float | None = None,
    allow_inf_nan: bool | None = None,
) -> FieldInfo:
    return Field(
        default,
        description=text,
        json_schema_extra={"group": group},
        ge=ge,
        le=le,
        gt=gt,
        allow_inf_nan=allow_inf_nan,
    )


LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
WILDCARD_TO_LOOPBACK = {"0.0.0.0": "127.0.0.1", "::": "::1"}


def is_own_server(url: str) -> bool:
    """Whether the address is a loopback or private one; anything else may be a hosted endpoint that charges for each request."""
    host = urlsplit(url).hostname
    try:
        return host == "localhost" or not ipaddress.ip_address(host).is_global
    except ValueError:
        return False


class RequestShape(BaseModel):
    """How one model service wants a Chat Completions request, from a supervisor that knows the service."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    # A JSON merge patch for every request: an object is merged into, and null takes a field out.
    extra_body: dict[str, JsonValue] = {}


class Settings(BaseModel):
    """Each field is a launch argument (max_steps is --max-steps) and a field of the YAML file."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    host: str = option("127.0.0.1", "server", "address to listen on")
    port: int = option(8900, "server", "port to listen on", ge=0, le=65535)
    supervised: bool = option(
        False,
        "server",
        "for a program that starts the gateway: key and token on standard input, and exit when that ends",
    )
    permissions: bool = option(
        False,
        "server",
        "print which macOS permissions --desktop has, as JSON, and exit without asking for them",
    )

    executor_base_url: str = option(
        "http://127.0.0.1:28903/v1", "models", "router and fast path endpoint"
    )
    executor_model: str = option("Qwen/Qwen3.8-27B", "models", "router model")
    executor_reasoning: str | None = option(
        None, "models", "reasoning_effort of the router, for example none"
    )
    decision_base_url: str = option(
        "", "models", "semantic decision endpoint; defaults to the router endpoint"
    )
    decision_model: str = option(
        "", "models", "semantic decision model; defaults to the router model"
    )
    decision_reasoning: str | None = option(
        None, "models", "reasoning effort for semantic decisions"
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
    tick_base_url: str = option(
        "http://127.0.0.1:28904/v1", "models", "tick policy endpoint, in tick style"
    )
    tick_model: str = option(
        "gui-duplex-agent-tick", "models", "tick policy model, in tick style"
    )
    asr_base_url: str = option(
        "http://127.0.0.1:28902/v1", "models", "speech recognition endpoint"
    )
    asr_model: str = option("Qwen/Qwen3-ASR-1.7B", "models", "speech recognition model")
    tts_base_url: str = option("", "models", "speech synthesis endpoint (default: off)")
    tts_model: str = option(
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "models", "speech synthesis model"
    )
    tts_voice: str = option("default", "models", "speech synthesis voice")
    tts_ref_audio: str | None = option(
        None, "models", "reference audio path or URL for voice cloning"
    )
    tts_ref_text: str | None = option(
        None, "models", "transcript of the reference audio"
    )
    front_ws: str = option(
        "", "models", "full-duplex front WebSocket URL (default: off)"
    )
    front_hooks: str = option(
        "", "models", "module:Class of hooks for a front that does more than talk"
    )
    front_frames_on_change: bool = option(
        False,
        "models",
        "send the front a screen frame soon after the screen changes instead of every 4 s",
    )

    vocabulary: str = option(
        "SGLang, SGLive, vLLM", "voice", "names the recognizer tends to mangle"
    )
    task_progress: bool = Field(
        default=False,
        description="answer progress questions during native macOS and browser screen tasks",
        json_schema_extra={"group": "voice"},
    )
    speech_in_steps: bool = Field(
        default=True,
        description="include microphone transcripts in the next vision request during local screen tasks with the line executor",
        json_schema_extra={"group": "voice"},
    )
    polish_requests: bool = option(
        False,
        "voice",
        "have the server of --asr-base-url clean up what the user says, at its /polish, and use that text for the request",
    )
    vad_rms: float = option(
        500,
        "voice",
        "how loud a chunk must be to count as speech",
        gt=0,
        allow_inf_nan=False,
    )
    tts_progress: bool = option(
        True, "voice", "read automatic task progress updates aloud"
    )
    tts_barge_in: bool = option(True, "voice", "let speech interrupt a spoken reply")
    tts_barge_in_min_seconds: float = option(
        0.0,
        "voice",
        "seconds of continuous speech before a spoken reply is interrupted",
        ge=0,
        allow_inf_nan=False,
    )

    executor_style: Literal["line", "tools", "tick"] = option(
        "line",
        "executor",
        "action lines, streamed function calls, or a policy that decides every 0.2 s",
    )
    max_steps: int = option(50, "executor", "most steps in one request", ge=1, le=300)
    approve_all: bool = option(
        False,
        "executor",
        "ask only before a payment, an order, a transfer or a permanent deletion that the screen names",
    )
    speculate: bool = option(
        True, "executor", "start the first step while the router decides"
    )
    draft_steps: bool = option(
        True,
        "executor",
        "write the next reply while a click settles",
    )
    executor_check: bool = option(
        False,
        "executor",
        "compare the request with the page before a task counts as done, in line style",
    )
    executor_select_text: bool = option(
        False,
        "executor",
        'offer select "TEXT" to select that text in a rich-text editor, in line style',
    )
    fresh_verifier: bool = option(
        False,
        "executor",
        "ask a model without the task's history to verify the first done, in line style",
    )
    executor_screens: int | None = option(
        None,
        "executor",
        "earlier screenshots a desktop request keeps, in line style; 0 for none (default: by model)",
        ge=0,
    )
    executor_notes: bool = option(
        True, "executor", "keep notes across pages or windows, in line style"
    )

    desktop: bool = option(False, "screen", "operate the real macOS or Windows desktop")
    annotate: bool = option(
        False,
        "screen",
        "let the model draw on-screen highlights, circles and arrows in desktop mode",
    )
    client_screen: bool = option(
        False,
        "screen",
        "let the connected Voxt app read and operate its screen, in place of this process (experiment)",
    )
    headed: bool = option(False, "screen", "show the browser window")
    browser_profile: str | None = option(
        None, "screen", "folder that keeps the browser's sign-ins between runs"
    )
    start_url: str | None = option(
        None, "screen", "pages to open, comma-separated (default: testpage/form.html)"
    )
    status_bar: bool = option(True, "screen", "status bar above every window")
    large_bar: bool = option(False, "screen", "larger macOS controls and captions")
    bar_theme: Literal["light", "dark", "black"] = option(
        "dark",
        "screen",
        "colors of the status bar: light, dark or black (default dark)",
    )
    bar_color: str | None = option(
        None,
        "screen",
        "accent color of the status bar as #rrggbb (default: the green of Voxt)",
    )
    bar_font: Literal["serif", "system", "mono"] = option(
        "serif",
        "screen",
        "font of the status bar on macOS: serif, system or mono (default serif)",
    )
    reply_seconds: float | None = option(
        None,
        "screen",
        "seconds a finished reply stays beside the pointer or over the status bar (default: until the next reply)",
        gt=0,
        allow_inf_nan=False,
    )
    native_client: bool = option(
        False,
        "screen",
        "desktop without a web page; --desktop turns it on unless another setting needs the page",
    )
    native_capture_helper: str | None = option(
        None, "screen", "microphone program to use instead of the included one"
    )
    native_mic_voice_processing: bool = option(
        True, "voice", "echo cancellation for the included macOS microphone component"
    )

    dump_dir: str | None = option(
        None,
        "debug",
        "folder for screenshots, what the model was told, and the actions",
    )
    vad_trace: str | None = option(
        None, "debug", "file for microphone levels and transcripts"
    )
    session_log_dir: str | None = option(
        None, "debug", "folder for browser session logs (default: results/sessions)"
    )
    cdp_port: int | None = option(
        None,
        "debug",
        "port for a test or recorder to attach to the browser",
        ge=1,
        le=65535,
    )

    @field_validator(
        "executor_base_url",
        "decision_base_url",
        "vision_base_url",
        "tick_base_url",
        "asr_base_url",
        "tts_base_url",
    )
    @classmethod
    def strip_trailing_slashes(cls, value: str) -> str:
        return value.rstrip("/")

    @field_validator("bar_color")
    @classmethod
    def is_hex_color(cls, value: str | None) -> str | None:
        if value is None or re.fullmatch(r"#[0-9a-fA-F]{6}", value):
            return value
        else:
            raise ValueError("Input should be a color as #rrggbb")

    @field_validator("front_ws", "tts_base_url", mode="before")
    @classmethod
    def endpoint_off(cls, value: object) -> object:
        # YAML reads a bare off as false.
        if value is False or (
            isinstance(value, str) and value.strip().casefold() == "off"
        ):
            return ""
        else:
            return value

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

    @field_validator(
        "port",
        "cdp_port",
        "max_steps",
        "executor_screens",
        "vad_rms",
        "reply_seconds",
        "tts_barge_in_min_seconds",
        mode="before",
    )
    @classmethod
    def reject_bool_number(cls, value: object) -> object:
        # YAML reads bare on/yes as booleans, which Python treats as 1.
        if isinstance(value, bool):
            raise ValueError("Input should be a valid number")
        else:
            return value

    @model_validator(mode="after")
    def measured_defaults(self) -> Settings:
        # select "TEXT" and the fresh verifier act only in the browser in line style, and low reasoning is not used without
        # them. A server of one's own may send raw reasoning, whose lines would run as actions, so it keeps thinking off.
        if (
            model_profile(self.vision_model).faster_defaults
            and self.executor_style == "line"
            and not (self.desktop or self.client_screen)
            and not is_own_server(self.vision_base_url or self.executor_base_url)
        ):
            for name in ("executor_select_text", "fresh_verifier"):
                if name not in self.model_fields_set:
                    object.__setattr__(self, name, True)  # the settings are frozen
            if (
                "vision_reasoning" not in self.model_fields_set
                and self.executor_select_text
                and self.fresh_verifier
            ):
                object.__setattr__(self, "vision_reasoning", "low")
            else:
                pass
        else:
            pass
        # The first action waits for the router, which at the model's own effort thinks longer than the first step.
        if (
            model_profile(self.executor_model).faster_defaults
            and not (self.desktop or self.client_screen)
            and not is_own_server(self.executor_base_url)
            and "executor_reasoning" not in self.model_fields_set
        ):
            object.__setattr__(self, "executor_reasoning", "low")
        else:
            pass
        return self

    @model_validator(mode="after")
    def validate_tts(self) -> Settings:
        if self.tts_ref_text and not self.tts_ref_audio:
            raise ValueError("--tts-ref-text requires --tts-ref-audio")
        else:
            return self

    @model_validator(mode="after")
    def validate_client_screen(self) -> Settings:
        if self.client_screen and self.executor_style != "line":
            # Tool calls neither get the list of controls nor can name one of its numbers, and the tick policy sees only a phone page.
            raise ValueError("--client-screen requires --executor-style line")
        else:
            return self

    @model_validator(mode="after")
    def validate_tick(self) -> Settings:
        if self.desktop and self.executor_style == "tick":
            raise ValueError(
                "--executor-style tick drives a phone-sized browser page; leave out --desktop"
            )
        else:
            return self

    @model_validator(mode="after")
    def validate_permissions(self) -> Settings:
        if self.permissions and sys.platform != "darwin":
            raise ValueError("--permissions requires macOS")
        else:
            return self

    @model_validator(mode="after")
    def validate_supervised(self) -> Settings:
        if not self.supervised:
            return self
        elif not (self.desktop or self.client_screen):
            raise ValueError("--supervised requires --desktop or --client-screen")
        elif self.model_fields_set & {"host", "port"}:
            raise ValueError(
                "--supervised chooses the address; leave out --host --port"
            )
        elif self.native_client and sys.platform != "darwin":
            # Otherwise the supervisor hears that a gateway without a microphone is ready.
            raise ValueError("--native-client requires macOS")
        else:
            return self

    @model_validator(mode="after")
    def default_native_client(self) -> Settings:
        """A desktop needs no web page, except for a Voxt client or a setup that the native client refuses."""
        if (
            "native_client" not in self.model_fields_set
            and self.desktop
            and self.status_bar
            and self.port != 0
            and self.has_loopback_name()
            and not self.client_screen
            # Voxt starts this mode, and connects itself unless it asks for the native client.
            and not self.supervised
        ):
            return self.model_copy(update={"native_client": True})
        else:
            return self

    def has_loopback_name(self) -> bool:
        host = WILDCARD_TO_LOOPBACK.get(self.host, self.host)
        return host.lower() in LOOPBACK_HOSTS

    @model_validator(mode="after")
    def validate_native_client(self) -> Settings:
        if not self.native_client:
            return self
        elif not self.desktop:
            raise ValueError("--native-client requires --desktop")
        elif not self.status_bar:
            raise ValueError("--native-client requires --status-bar")
        elif self.port == 0:
            raise ValueError("--native-client requires a nonzero --port")
        elif not self.has_loopback_name():
            raise ValueError(
                "--native-client requires a loopback or wildcard --host "
                "(127.0.0.1, localhost, ::1, 0.0.0.0, or ::)"
            )
        else:
            return self

    @model_validator(mode="after")
    def validate_browser_profile(self) -> Settings:
        # A script sends no Origin, so any machine that reaches the port could act with the saved sign-ins.
        if self.browser_profile and self.host.lower() not in LOOPBACK_HOSTS:
            raise ValueError(
                "--browser-profile requires a loopback --host (127.0.0.1, localhost or ::1)"
            )
        else:
            return self

    @property
    def native_client_url(self) -> str:
        host = WILDCARD_TO_LOOPBACK.get(self.host, self.host)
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
    parsed, unknown = parser.parse_known_args(arguments)
    if unknown:
        # Only the names: the value can be a key.
        names = [part.split("=")[0] for part in unknown if part.startswith("--")]
        parser.error(f"unrecognized arguments: {' '.join(names) or 'extra values'}")
    else:
        chosen = vars(parsed)
    path = chosen.pop("config", None)
    try:
        return Settings.model_validate((read_file(path) if path else {}) | chosen)
    except ValidationError as error:
        # Without the values: a key put in the wrong place must not be printed.
        messages = []
        for item in error.errors():
            message = item["msg"].removeprefix("Value error, ")
            if item["loc"]:
                messages.append(f"{'.'.join(map(str, item['loc']))}: {message}")
            else:
                messages.append(message)
        parser.error("; ".join(messages))
    except yaml.YAMLError as error:
        if isinstance(error, yaml.MarkedYAMLError) and error.problem_mark is not None:
            mark = error.problem_mark
            location = f" at line {mark.line + 1}, column {mark.column + 1}"
        else:
            location = ""
        parser.error(f"--config: invalid YAML{location}")
    except (OSError, ValueError) as error:
        parser.error(f"--config: {error}")


def read_file(path: str) -> dict[str, object]:
    with open(path, encoding="utf-8") as file:
        values = yaml.safe_load(file) or {}
    if not isinstance(values, dict):
        raise ValueError(f"{path} must hold one name: value a line")
    else:
        return {name: value for name, value in values.items() if value is not None}


# python -m gateway replaces this before it imports the modules that read it.
settings = Settings()
# None leaves the requests as they are, with the fields of an SGLang server.
request_shape: RequestShape | None = None
decision_request_shape: RequestShape | None = None

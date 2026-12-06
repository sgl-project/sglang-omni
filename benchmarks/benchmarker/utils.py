# SPDX-License-Identifier: Apache-2.0
"""Shared utilities: WAV duration, SSE parsing, service health check."""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Generator, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from urllib.parse import urlsplit

import requests as requests_lib

logger = logging.getLogger(__name__)

STARTUP_TIMEOUT = 600
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
GPU_CLEANUP_SCRIPT = REPO_ROOT / ".github/scripts/delete_gpu_process.sh"
GPU_IDLE_THRESHOLD_MB = 2048
GPU_IDLE_WAIT_SECONDS = 600
GPU_IDLE_POLL_SECONDS = 5
WAV_HEADER_SIZE = 44
SSE_DATA_PREFIX = "data: "
SSE_DONE_MARKER = "data: [DONE]"
STREAM_SERVER_LOGS_ENV = "OMNI_CI_STREAM_SERVER_LOGS"


@contextmanager
def disable_proxy() -> Generator[None, None, None]:
    """Temporarily disable proxy env vars for loopback requests."""
    proxy_vars = (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "http_proxy",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
        "NO_PROXY",
        "no_proxy",
    )
    saved_env = {k: os.environ[k] for k in proxy_vars if k in os.environ}
    for k in proxy_vars:
        os.environ.pop(k, None)
    try:
        yield
    finally:
        for k in proxy_vars:
            os.environ.pop(k, None)
        os.environ.update(saved_env)


PROXY_ENV_KEYS = {"http_proxy", "https_proxy", "all_proxy", "no_proxy"}


def no_proxy_env() -> dict[str, str]:
    """Return a copy of os.environ with proxy variables removed, for subprocess use."""
    return {k: v for k, v in os.environ.items() if k.lower() not in PROXY_ENV_KEYS}


def server_log_file(tmp_path_factory, prefix: str = "server_logs") -> Path | None:
    """Capture server logs to a file on CI; stream to the terminal locally."""
    is_ci = os.environ.get("GITHUB_ACTIONS") == "true"
    if not is_ci or os.environ.get(STREAM_SERVER_LOGS_ENV) == "1":
        return None
    return tmp_path_factory.mktemp(prefix) / "server.log"


def stop_server(proc: subprocess.Popen) -> None:
    """Gracefully stop the server process group, tolerating already-dead processes."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=30)
    except (ProcessLookupError, ChildProcessError):
        return
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait(timeout=10)
        except (ProcessLookupError, ChildProcessError):
            return


def wait_for_gpu_memory_release(
    *,
    memory_threshold_mb: int | None = None,
    wait_timeout_seconds: int | None = None,
    poll_seconds: int | None = None,
) -> None:
    """Kill orphan GPU processes on this job's GPUs; wait until they are idle.

    Requires CUDA_VISIBLE_DEVICES (physical ids) so concurrent calibration
    groups cannot wipe each other. Single-tenant CI may omit it when
    GITHUB_ACTIONS=true.
    """
    if not GPU_CLEANUP_SCRIPT.exists():
        raise FileNotFoundError(f"GPU cleanup script missing: {GPU_CLEANUP_SCRIPT}")

    env = os.environ.copy()
    if not env.get("CUDA_VISIBLE_DEVICES") and env.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError(
            "wait_for_gpu_memory_release requires CUDA_VISIBLE_DEVICES "
            "(physical GPU ids owned by this job) when not on GitHub Actions"
        )
    env["OMNI_CI_GPU_MEMORY_CLEAN_THRESHOLD_MB"] = str(
        memory_threshold_mb
        if memory_threshold_mb is not None
        else GPU_IDLE_THRESHOLD_MB
    )
    env["OMNI_CI_GPU_CLEAN_WAIT_SECONDS"] = str(
        wait_timeout_seconds
        if wait_timeout_seconds is not None
        else GPU_IDLE_WAIT_SECONDS
    )
    env["OMNI_CI_GPU_CLEAN_POLL_SECONDS"] = str(
        poll_seconds if poll_seconds is not None else GPU_IDLE_POLL_SECONDS
    )

    print(
        f"[gpu cleanup] running ensure_gpus_idle "
        f"scope={env.get('CUDA_VISIBLE_DEVICES', 'ci-unscoped')} "
        f"(threshold={env['OMNI_CI_GPU_MEMORY_CLEAN_THRESHOLD_MB']} MiB)...",
        flush=True,
    )
    result = subprocess.run(
        ["bash", str(GPU_CLEANUP_SCRIPT), "--kill-orphans"],
        env=env,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "GPU memory was not released after stopping the inference server. "
            f"delete_gpu_process.sh exit={result.returncode}"
        )


def wait_healthy(
    proc: subprocess.Popen,
    port: int,
    log_file: Path | None,
    timeout: int = STARTUP_TIMEOUT,
    *,
    health_path: str = "/health",
    health_body_contains: str | None = "healthy",
) -> None:
    """Wait for a server to report healthy, stopping it and raising on failure."""
    try:
        with disable_proxy():
            wait_for_service(
                f"http://localhost:{port}",
                timeout=timeout,
                server_process=proc,
                server_log_file=log_file,
                health_path=health_path,
                health_body_contains=health_body_contains,
            )
    except Exception as exc:
        stop_server(proc)
        log_text = (
            log_file.read_text() if log_file is not None and log_file.exists() else ""
        )
        message = str(exc)
        if log_text and log_text not in message:
            message = f"{message}\n{log_text}"
        if isinstance(exc, TimeoutError):
            raise TimeoutError(message) from exc
        if isinstance(exc, RuntimeError):
            raise RuntimeError(message) from exc
        raise


def start_server_from_cmd(
    cmd: list[str],
    log_file: Path | None,
    port: int,
    timeout: int = STARTUP_TIMEOUT,
    env: dict[str, str] | None = None,
    tee: bool = False,
    strip_proxy: bool = False,
    health_path: str = "/health",
    health_body_contains: str | None = "healthy",
) -> subprocess.Popen:
    """Start a server from an arbitrary command and wait until healthy."""
    process_env = os.environ.copy()
    if strip_proxy:
        for key in list(process_env):
            if key.lower() in PROXY_ENV_KEYS:
                del process_env[key]
    if env is not None:
        process_env.update(env)
    if log_file is None:
        proc = subprocess.Popen(
            cmd,
            env=process_env,
            start_new_session=True,
        )
    elif tee:
        # Tee (file + stdout): TP=2 fixture wants the file for grep + live
        # output for `pytest -s`. Pattern from sglang's popen_launch_server.
        # Keep the log open after return; the tee thread closes it in finally.
        with ExitStack() as stack:
            log_handle = stack.enter_context(open(log_file, "w"))
            proc = subprocess.Popen(
                cmd,
                env=process_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                text=True,
                bufsize=1,
            )

            def _tee_stdout(src, sink) -> None:
                try:
                    for line in iter(src.readline, ""):
                        sink.write(line)
                        sink.flush()
                        sys.stdout.write(line)
                        sys.stdout.flush()
                finally:
                    src.close()
                    sink.close()

            threading.Thread(
                target=_tee_stdout,
                args=(proc.stdout, log_handle),
                daemon=True,
            ).start()
            stack.pop_all()
    else:
        with open(log_file, "w") as log_handle:
            proc = subprocess.Popen(
                cmd,
                env=process_env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    wait_healthy(
        proc,
        port,
        log_file,
        timeout=timeout,
        health_path=health_path,
        health_body_contains=health_body_contains,
    )
    return proc


@contextmanager
def managed_omni_server(
    *,
    model_path: str,
    port: int,
    host: str,
    log_file: Path | None,
    server_config: str | None = None,
    max_running_requests: int | None = None,
    max_queued_requests: int | None = None,
    cuda_graph_max_bs: int | None = None,
    mem_fraction_static: float | None = None,
    quantization: str | None = None,
    timeout: int = STARTUP_TIMEOUT,
    wait_for_gpu_release: bool = True,
) -> Iterator[None]:
    """Start an ``sglang_omni.cli serve`` process and clean it up on exit."""
    _ensure_port_available(host, port)
    model_path = _pinned_model_path(model_path, server_config)
    cmd = [
        sys.executable,
        "-m",
        "sglang_omni.cli",
        "serve",
        "--model-path",
        model_path,
        "--port",
        str(port),
        "--host",
        host,
    ]
    if server_config is not None:
        cmd.extend(["--config", server_config])
    engine_overrides = {
        "max_running_requests": max_running_requests,
        "max_queued_requests": max_queued_requests,
        "cuda_graph_max_bs": cuda_graph_max_bs,
        "quantization": quantization,
    }
    if any(value is not None for value in engine_overrides.values()):
        engine_stage = _resolve_managed_server_engine_stage(
            model_path=model_path,
            server_config=server_config,
        )
        for name, value in engine_overrides.items():
            if value is not None:
                cmd.extend([f"--{engine_stage}.engine.{name}", str(value)])
    if mem_fraction_static is not None:
        cmd.extend(["--mem-fraction-static", str(mem_fraction_static)])
    logger.info(f"Starting server: {' '.join(cmd)}")
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
    proc = start_server_from_cmd(cmd, log_file, port, timeout=timeout)
    try:
        yield
    finally:
        logger.info(f"Stopping server ({model_path})")
        stop_server(proc)
        if wait_for_gpu_release:
            wait_for_gpu_memory_release()


def _pinned_model_path(model_path: str, server_config: str | None) -> str:
    # note (db-ol): --model-path outranks the config, so a bare repo id would
    # drop the revision a config pins for that same repo. Serve the pin.
    if server_config is None:
        return model_path
    from sglang_omni.config.manager import ConfigManager

    pinned = ConfigManager.from_file(server_config).config.model_path
    if pinned and pinned.startswith(f"{model_path}@"):
        return pinned
    return model_path


def _resolve_managed_server_engine_stage(
    *,
    model_path: str,
    server_config: str | None,
) -> str:
    from sglang_omni.config.manager import ConfigManager

    config_manager = (
        ConfigManager.from_file(server_config)
        if server_config is not None
        else ConfigManager.from_model_path(model_path)
    )
    config = config_manager.config
    assert config is not None
    config_cls = type(config)
    engine_stages = [
        stage.name
        for stage in config.stages
        if config_cls.stage_config_cls(stage.name).engine_stage
    ]
    if len(engine_stages) != 1:
        raise ValueError(
            "managed server engine overrides require exactly one SGLang "
            f"engine stage; found {engine_stages}"
        )
    return engine_stages[0]


def _ensure_port_available(host: str, port: int) -> None:
    probe_host = "" if host in {"0.0.0.0", "::"} else host
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((probe_host, port))
    except OSError as exc:
        raise RuntimeError(
            f"Port {port} is already in use on {host}; pass a free --port."
        ) from exc


def get_wav_duration(wav_bytes: bytes) -> float:
    """Return PCM playback length in seconds for WAV bytes, or 0.0 for other formats."""
    if len(wav_bytes) < 12 or wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        return 0.0
    sample_rate = num_channels = bits_per_sample = 0
    pos = 12
    while pos + 8 <= len(wav_bytes):
        chunk_id = wav_bytes[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", wav_bytes, pos + 4)[0]
        body = pos + 8
        if chunk_id == b"fmt " and chunk_size >= 16 and body + 16 <= len(wav_bytes):
            num_channels, sample_rate = struct.unpack_from("<HI", wav_bytes, body + 2)
            bits_per_sample = struct.unpack_from("<H", wav_bytes, body + 14)[0]
        elif chunk_id == b"data":
            bytes_per_sample = num_channels * bits_per_sample // 8
            if sample_rate == 0 or bytes_per_sample == 0:
                return 0.0
            # note (WenJing95): a streamed WAV may carry a placeholder data size, so count only the bytes received.
            pcm_size = min(chunk_size, len(wav_bytes) - body)
            return pcm_size / (sample_rate * bytes_per_sample)
        pos = body + chunk_size + chunk_size % 2
    return 0.0


def parse_sse_event(line: str) -> dict | None:
    """Parse one Server-Sent Event (SSE) JSON line."""
    if not line.startswith(SSE_DATA_PREFIX) or line == SSE_DONE_MARKER:
        return None
    return json.loads(line[len(SSE_DATA_PREFIX) :])


def wait_for_service(
    base_url: str,
    timeout: int = 1200,
    *,
    server_process: subprocess.Popen | None = None,
    server_log_file: str | os.PathLike[str] | None = None,
    health_path: str = "/health",
    health_body_contains: str | None = None,
    trust_env: bool = True,
) -> None:
    """Wait for SGLang Omni Server to be ready."""
    logger.info(f"Waiting for service at {base_url} ...")
    start = time.time()
    while True:
        if server_process is not None:
            exit_code = server_process.poll()
            if exit_code is not None:
                log_text = ""
                if server_log_file is not None:
                    log_path = os.fspath(server_log_file)
                    if os.path.isfile(log_path):
                        with open(log_path) as f:
                            log_text = f.read()
                raise RuntimeError(f"Server exited with code {exit_code}.\n{log_text}")
        try:
            if trust_env:
                resp = requests_lib.get(f"{base_url}{health_path}", timeout=1)
            else:
                with requests_lib.Session() as session:
                    session.trust_env = False
                    resp = session.get(f"{base_url}{health_path}", timeout=1)
            if resp.status_code == 200 and (
                health_body_contains is None or health_body_contains in resp.text
            ):
                logger.info("Service is ready.")
                return
        except requests_lib.exceptions.RequestException as exc:
            logger.debug(f"Health check failed for {base_url}: {exc}")
        if time.time() - start > timeout:
            raise TimeoutError(f"Service at {base_url} not ready within {timeout}s")
        time.sleep(1)


def save_json_results(results: dict, output_dir: str, filename: str) -> str:
    """Write results as JSON to output_dir/filename and return the path."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    with open(path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"Results saved to {path}")
    return path


SENSITIVE_ENV_SEGMENTS: frozenset[str] = frozenset(
    {
        "KEY",
        "KEYS",
        "APIKEY",
        "TOKEN",
        "SECRET",
        "SECRETS",
        "PASS",
        "PASSWORD",
        "PASSWD",
        "PASSPHRASE",
        "CREDENTIAL",
        "CREDENTIALS",
        "AUTH",
        "AUTHORIZATION",
        "BEARER",
        "COOKIE",
        "COOKIES",
        "SESSIONID",
        "HEADER",
        "HEADERS",
        "JWT",
        "NETRC",
        "USERINFO",
        "CERT",
        "OAUTH",
        "OAUTH2",
        "SASL",
    }
)
SENSITIVE_FLAG_SEGMENTS: frozenset[str] = frozenset(
    {
        "key",
        "keys",
        "apikey",
        "token",
        "secret",
        "secrets",
        "pass",
        "password",
        "passwd",
        "pwd",
        "passphrase",
        "credential",
        "credentials",
        "auth",
        "authorization",
        "bearer",
        "cookie",
        "cookies",
        "sessionid",
        "header",
        "headers",
        "jwt",
        "user",
        "username",
        "login",
        "netrc",
        "cert",
        "oauth",
        "oauth2",
        "sasl",
    }
)
SAFE_KEY_FLAGS: frozenset[str] = frozenset(
    {"sort-key", "sort-keys", "cache-key", "partition-key", "extra-keys"}
)
SAFE_ENV_NAMES: frozenset[str] = frozenset(
    {
        "CUDA_VISIBLE_DEVICES",
        "ASCEND_RT_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NCCL_P2P_DISABLE",
        "NCCL_IB_DISABLE",
        "NCCL_DEBUG",
        "TORCH_CUDA_ARCH_LIST",
        "SGLANG_ENABLE_TORCH_COMPILE",
        "PYTHONUNBUFFERED",
        "VLLM_ATTENTION_BACKEND",
    }
)
SHELL_WRAPPER_NAMES: frozenset[str] = frozenset(
    {"sh", "bash", "zsh", "dash", "ksh", "fish", "csh", "tcsh"}
)
SAFE_SERVER_EXECUTABLES: frozenset[str] = frozenset(
    {
        "env",
        "uv",
        "python",
        "python3",
        "sgl-omni",
        "sglang_omni",
        "sglang",
        "vllm",
        "torchrun",
    }
)
SAFE_SUBCOMMANDS: frozenset[str] = frozenset({"run", "serve", "launch"})
SAFE_BOOLEAN_FLAGS: frozenset[str] = frozenset(
    {
        "--enable-realtime",
        "--no-enable-realtime",
        "--text-only",
        "--trust-remote-code",
        "--disable-cuda-graph",
        "--disable-radix-cache",
        "--enable-metrics",
        "--enable-torch-compile",
        "--skip-server-warmup",
    }
)
SAFE_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--model-path",
        "--model",
        "--model-name",
        "--served-model-name",
        "--variant",
        "--port",
        "--host",
        "--tp",
        "--tp-size",
        "--dp",
        "--dp-size",
        "--pp-size",
        "--ep-size",
        "--dtype",
        "--quantization",
        "--mem-fraction-static",
        "--max-running-requests",
        "--max-total-tokens",
        "--max-seq-len",
        "--context-length",
        "--attention-backend",
        "--sampling-backend",
        "--reasoning-parser",
        "--device",
        "--seed",
        "--log-level",
        "--chat-template",
        "--config",
        "--config-path",
        "--profile",
        "--max-sessions",
        "--max_sessions",
        "--voice",
        "--timeout-s",
        "--timeout_s",
        "--realtime-idle-timeout-s",
        "--realtime_idle_timeout_s",
        "--realtime-session-update-timeout-s",
        "--realtime_session_update_timeout_s",
    }
)
SAFE_DOTTED_CONFIG_PREFIXES: frozenset[str] = frozenset(
    {
        "sampling",
        "vision",
        "speech",
        "window",
        "preprocessing",
        "perception",
        "thinker",
        "talker",
        "talker_ar",
        "code2wav",
        "mimi_encode",
        "lm",
        "asr",
        "tts",
        "vad",
        "turn_detection",
        "session_nodes",
        "services",
        "stages",
        "engine",
    }
)
SAFE_URL_OPTION_SUFFIXES: frozenset[str] = frozenset(
    {
        ".base_url",
        ".alignment_url",
        ".heard_asr_url",
    }
)
SAFE_EMPTY_VALUE_OPTION_SUFFIXES: frozenset[str] = frozenset(
    {
        ".alignment_url",
        ".heard_asr_url",
    }
)
SAFE_DOTTED_CONFIG_FLAG_RE = re.compile(
    r"^--[A-Za-z_][A-Za-z0-9_-]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)+$"
)
SAFE_PLAIN_LONG_FLAG_RE = re.compile(r"^--[A-Za-z_][A-Za-z0-9_-]*$")
BLOCKED_LONG_CODE_FLAGS: frozenset[str] = frozenset(
    {"c", "e", "eval", "command", "exec", "code", "script"}
)
SAFE_EXECUTABLE_TOKEN_RE = re.compile(r"^(?:/[A-Za-z0-9_./-]+|[A-Za-z0-9_.-]+)$")
SAFE_SCALAR_VALUE_RE = re.compile(r"^[A-Za-z0-9_./-]+$")
SAFE_HOST_VALUE_RE = re.compile(r"^\[?[A-Za-z0-9_.:-]+\]?$")
SAFE_ENV_VALUE_RE = re.compile(r"^[A-Za-z0-9_.,-]+$")
SAFE_MODULE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
EMBEDDED_URL_USERINFO_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s'\"/\\<>]+@")


def is_allowed_server_executable(executable_name: str) -> bool:
    return (
        executable_name in SAFE_SERVER_EXECUTABLES
        or executable_name in SHELL_WRAPPER_NAMES
        or bool(re.fullmatch(r"python3\.\d+", executable_name))
    )


def is_safe_executable_token(raw_token: str) -> bool:
    if (
        ".." in raw_token
        or SAFE_EXECUTABLE_TOKEN_RE.fullmatch(raw_token) is None
        or has_url_userinfo(raw_token)
        or contains_embedded_credential_syntax(raw_token)
    ):
        return False
    else:
        return is_allowed_server_executable(Path(raw_token).name.lower())


def is_safe_dotted_config_flag(flag_token: str) -> bool:
    if SAFE_DOTTED_CONFIG_FLAG_RE.fullmatch(flag_token) is None:
        return False
    elif KNOWN_TOKEN_PREFIX_RE.search(flag_token) is not None:
        return False
    elif is_sensitive_cli_flag(flag_token):
        return False
    else:
        dotted_parts = flag_token.lstrip("-").split(".")
        if len(dotted_parts) > 5:
            return False
        elif not all(
            SAFE_DOTTED_PATH_COMPONENT_RE.fullmatch(part) is not None
            for part in dotted_parts
        ):
            return False
        else:
            top_namespace = dotted_parts[0].lower()
            segments = [
                part.lower()
                for part in split_identifier_segments(flag_token.lstrip("-"))
            ]
            return top_namespace in SAFE_DOTTED_CONFIG_PREFIXES and not any(
                part in BLOCKED_LONG_CODE_FLAGS for part in segments
            )


def is_safe_value_flag(flag_token: str) -> bool:
    return flag_token.lower() in SAFE_VALUE_FLAGS or is_safe_dotted_config_flag(
        flag_token
    )


def is_safe_http_endpoint_value(value_token: str) -> bool:
    if has_url_userinfo(value_token) or contains_embedded_credential_syntax(
        value_token
    ):
        return False
    else:
        try:
            parsed = urlsplit(value_token)
            return (
                parsed.scheme in ("http", "https")
                and bool(parsed.hostname)
                and (parsed.port is None or 1 <= parsed.port <= 65535)
                and parsed.username is None
                and parsed.password is None
                and not parsed.query
                and not parsed.fragment
                and bool(re.fullmatch(r"^[A-Za-z0-9_./-]*$", parsed.path))
            )
        except ValueError:
            return False


SAFE_DOTTED_PATH_COMPONENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,31}$")
KNOWN_TOKEN_PREFIX_RE = re.compile(
    r"(?:sk-[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{8,}|ghp_[A-Za-z0-9]{8,}|"
    r"github_pat_[A-Za-z0-9_]{8,}|xox[bp]-[A-Za-z0-9-]{8,}|"
    r"AKIA[0-9A-Z]{12,}|ASIA[0-9A-Z]{12,}|eyJ[A-Za-z0-9_-]{10,}\.)"
)
CANONICAL_SENSITIVE_LEAF_NAMES: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "openai_api_key",
        "anthropic_api_key",
        "hf_token",
        "token",
        "access_token",
        "auth_token",
        "bearer_token",
        "secret",
        "client_secret",
        "password",
        "passwd",
        "pass",
        "passphrase",
        "credential",
        "credentials",
        "authorization",
        "header",
        "headers",
        "cookie",
        "cookies",
        "user",
        "username",
        "proxy_user",
        "cert",
    }
)


def is_well_formed_sensitive_flag_name(flag_token: str) -> bool:
    if (
        has_url_userinfo(flag_token)
        or KNOWN_TOKEN_PREFIX_RE.search(flag_token) is not None
    ):
        return False
    elif SAFE_PLAIN_LONG_FLAG_RE.fullmatch(flag_token) is not None:
        normalized_plain = flag_token.lstrip("-").lower().replace("-", "_")
        return normalized_plain in CANONICAL_SENSITIVE_LEAF_NAMES
    elif SAFE_DOTTED_CONFIG_FLAG_RE.fullmatch(flag_token) is not None:
        dotted_parts = flag_token.lstrip("-").split(".")
        if len(dotted_parts) > 5:
            return False
        else:
            leaf_normalized = dotted_parts[-1].lower().replace("-", "_")
            non_leaf_parts = dotted_parts[:-1]
            return (
                leaf_normalized in CANONICAL_SENSITIVE_LEAF_NAMES
                and all(
                    SAFE_DOTTED_PATH_COMPONENT_RE.fullmatch(part) is not None
                    for part in non_leaf_parts
                )
                and not any(
                    is_sensitive_cli_flag(f"--{part}") for part in non_leaf_parts
                )
            )
    else:
        return False


def is_safe_flag_scalar_value(flag_token: str, value_token: str) -> bool:
    lowered_flag = flag_token.lower()
    if value_token == "" and any(
        lowered_flag.endswith(suffix) for suffix in SAFE_EMPTY_VALUE_OPTION_SUFFIXES
    ):
        return True
    elif has_url_userinfo(value_token) or contains_embedded_credential_syntax(
        value_token
    ):
        return False
    elif lowered_flag == "--host":
        return "://" not in value_token and bool(
            SAFE_HOST_VALUE_RE.fullmatch(value_token)
        )
    elif lowered_flag == "--device":
        return bool(
            re.fullmatch(
                r"^(?:cpu|cuda(?::\d+)?|xpu(?::\d+)?|npu(?::\d+)?)$", value_token
            )
        )
    elif any(lowered_flag.endswith(suffix) for suffix in SAFE_URL_OPTION_SUFFIXES):
        return is_safe_http_endpoint_value(value_token)
    else:
        return bool(SAFE_SCALAR_VALUE_RE.fullmatch(value_token))


def split_identifier_segments(identifier: str) -> list[str]:
    decamelized = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", identifier)
    return [part for part in re.split(r"[^A-Za-z0-9]+", decamelized) if part]


def is_sensitive_env_name(variable_name: str) -> bool:
    segments = [part.upper() for part in split_identifier_segments(variable_name)]
    return any(part in SENSITIVE_ENV_SEGMENTS for part in segments)


def is_sensitive_cli_flag(flag_token: str) -> bool:
    if flag_token == "-H":
        return True
    elif not flag_token.startswith("--"):
        return False
    else:
        segments = [
            part.lower() for part in split_identifier_segments(flag_token.lstrip("-"))
        ]
        hyphenated = "-".join(segments)
        if hyphenated in SAFE_KEY_FLAGS:
            return False
        else:
            return any(part in SENSITIVE_FLAG_SEGMENTS for part in segments)


def has_url_userinfo(token_value: str) -> bool:
    if EMBEDDED_URL_USERINFO_RE.search(token_value) is not None:
        return True
    elif "://" not in token_value:
        return False
    else:
        try:
            parsed = urlsplit(token_value)
            return parsed.username is not None or parsed.password is not None
        except ValueError:
            return True


def contains_embedded_credential_syntax(argument_value: str) -> bool:
    if has_url_userinfo(argument_value):
        return True
    elif re.search(r"\bBearer\s+\S+", argument_value, flags=re.IGNORECASE):
        return True
    elif re.search(
        r"\b(?:sk-[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{8,}|ghp_[A-Za-z0-9]{8,}|"
        r"github_pat_[A-Za-z0-9_]{8,}|xox[bp]-[A-Za-z0-9-]{8,}|"
        r"AKIA[0-9A-Z]{12,}|ASIA[0-9A-Z]{12,}|eyJ[A-Za-z0-9_-]{10,}\.)\b",
        argument_value,
    ):
        return True
    else:
        for key_match in re.finditer(
            r'([A-Za-z][A-Za-z0-9_.-]*)["\']*\s*(?:[:=]|->)', argument_value
        ):
            key_identifier = key_match.group(1)
            if is_sensitive_cli_flag(f"--{key_identifier}") or is_sensitive_env_name(
                key_identifier
            ):
                return True
            else:
                pass
        for xml_match in re.finditer(r"<([A-Za-z][A-Za-z0-9_.-]*)>", argument_value):
            tag_identifier = xml_match.group(1)
            if is_sensitive_cli_flag(f"--{tag_identifier}") or is_sensitive_env_name(
                tag_identifier
            ):
                return True
            else:
                pass
        if not any(
            ch.isspace() for ch in argument_value
        ) and not argument_value.startswith("-"):
            return False
        else:
            try:
                inner_tokens = shlex.split(argument_value, posix=True)
            except ValueError:
                return True
            for subtoken in inner_tokens:
                if (
                    subtoken.startswith("-")
                    and not subtoken.startswith("--")
                    and len(subtoken) >= 2
                    and not subtoken[1:].isdigit()
                ):
                    return True
                elif subtoken.startswith("-") and "=" in subtoken:
                    subflag, subval = subtoken.split("=", 1)
                    if is_sensitive_cli_flag(subflag) or has_url_userinfo(subval):
                        return True
                    else:
                        pass
                elif is_sensitive_cli_flag(subtoken):
                    return True
                elif has_url_userinfo(subtoken):
                    return True
                else:
                    pass
            return False


def sanitize_launch_command(
    launch_command: str | None, *, nesting_depth: int = 0
) -> str | None:
    if launch_command is None:
        return None
    elif nesting_depth > 3:
        raise ValueError(
            "Nested shell wrappers exceed maximum depth in --launch-command"
        )
    elif any(char in launch_command for char in ("\n", "\r", "\x00")):
        raise ValueError("Control characters are not permitted in --launch-command")
    elif "`" in launch_command or "$(" in launch_command:
        raise ValueError("Command substitution is not permitted in --launch-command")
    else:
        try:
            lexer = shlex.shlex(launch_command, posix=True, punctuation_chars=True)
            lexer.whitespace_split = True
            punct_tokens = list(lexer)
            raw_tokens = shlex.split(launch_command, posix=True)
        except ValueError:
            raise ValueError("Invalid shell quoting in --launch-command") from None
        if any(
            punct_tok in {";", "|", "||", "&&", "&", "(", ")"}
            for punct_tok in punct_tokens
        ):
            raise ValueError(
                "Shell compound operators are not permitted in --launch-command"
            )
        else:
            pass
        sanitized_tokens: list[str] = []
        executable_seen = False
        current_executable = ""
        index = 0
        while index < len(raw_tokens):
            token = raw_tokens[index]
            if not executable_seen:
                if (
                    not token.startswith("-")
                    and "=" in token
                    and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token.split("=", 1)[0])
                ):
                    env_name, env_val = token.split("=", 1)
                    if has_url_userinfo(env_val) or contains_embedded_credential_syntax(
                        env_val
                    ):
                        if is_sensitive_env_name(env_name):
                            sanitized_tokens.append(f"{env_name}=<REDACTED>")
                        else:
                            raise ValueError(
                                "Embedded credentials in environment assignment are not permitted in --launch-command"
                            )
                    elif is_sensitive_env_name(env_name):
                        sanitized_tokens.append(f"{env_name}=<REDACTED>")
                    elif env_name in SAFE_ENV_NAMES and bool(
                        SAFE_ENV_VALUE_RE.fullmatch(env_val)
                    ):
                        sanitized_tokens.append(token)
                    else:
                        raise ValueError(
                            "Unsupported environment assignment in --launch-command; "
                            "only allowlisted runtime variables or redacted credential variables are permitted"
                        )
                    index += 1
                elif token.startswith("-"):
                    raise ValueError(
                        "Unexpected option before executable in --launch-command"
                    )
                else:
                    if not is_safe_executable_token(token):
                        raise ValueError(
                            "Unsupported or unsafe executable token in --launch-command"
                        )
                    else:
                        candidate_name = Path(token).name.lower()
                    if candidate_name == "env":
                        sanitized_tokens.append(token)
                        index += 1
                    elif candidate_name in SHELL_WRAPPER_NAMES:
                        if index + 3 != len(raw_tokens):
                            raise ValueError(
                                f"Shell wrapper {candidate_name} in --launch-command must have exact form "
                                f"'{candidate_name} -c|-lc <quoted-command>'"
                            )
                        else:
                            wrapper_flag = raw_tokens[index + 1]
                            script_body = raw_tokens[index + 2]
                            if wrapper_flag not in (
                                "-c",
                                "-lc",
                            ) or script_body.startswith("-"):
                                raise ValueError(
                                    f"Unsupported {candidate_name} wrapper flags in --launch-command"
                                )
                            else:
                                nested_sanitized = sanitize_launch_command(
                                    script_body, nesting_depth=nesting_depth + 1
                                )
                                assert nested_sanitized is not None
                                sanitized_tokens.extend(
                                    [token, wrapper_flag, nested_sanitized]
                                )
                                index += 3
                                executable_seen = True
                                current_executable = candidate_name
                    else:
                        executable_seen = True
                        current_executable = candidate_name
                        sanitized_tokens.append(token)
                        index += 1
            elif token.startswith("-") and not token.startswith("--"):
                if token == "-H":
                    if index + 1 >= len(raw_tokens) or raw_tokens[index + 1].startswith(
                        "-"
                    ):
                        raise ValueError(
                            "Option -H requires a header value in --launch-command"
                        )
                    else:
                        sanitized_tokens.extend(["-H", "<REDACTED>"])
                        index += 2
                elif token == "-m" and current_executable.startswith("python"):
                    if index + 1 >= len(raw_tokens) or raw_tokens[index + 1].startswith(
                        "-"
                    ):
                        raise ValueError(
                            "Option -m requires a Python module name in --launch-command"
                        )
                    else:
                        module_token = raw_tokens[index + 1]
                        if not SAFE_MODULE_NAME_RE.fullmatch(
                            module_token
                        ) or contains_embedded_credential_syntax(module_token):
                            raise ValueError(
                                "Invalid Python module name in --launch-command"
                            )
                        else:
                            sanitized_tokens.extend(["-m", module_token])
                            index += 2
                else:
                    raise ValueError(
                        "Unsupported or ambiguous short option in --launch-command; "
                        "use explicit long --flag options"
                    )
            elif token.startswith("--") and "=" in token:
                flag_part, value_part = token.split("=", 1)
                normalized_flag = flag_part.lstrip("-").lower()
                if normalized_flag in BLOCKED_LONG_CODE_FLAGS:
                    raise ValueError(
                        "Inline code option is not permitted in --launch-command"
                    )
                elif "." in normalized_flag and not is_safe_value_flag(flag_part):
                    if (
                        is_sensitive_cli_flag(flag_part)
                        and is_well_formed_sensitive_flag_name(flag_part)
                        and (
                            normalized_flag.split(".", 1)[0]
                            in SAFE_DOTTED_CONFIG_PREFIXES
                        )
                    ):
                        sanitized_tokens.append(f"{flag_part}=<REDACTED>")
                        index += 1
                        continue
                    else:
                        raise ValueError(
                            "Unsupported dotted option in --launch-command"
                        )
                elif is_sensitive_cli_flag(flag_part):
                    if not is_well_formed_sensitive_flag_name(flag_part):
                        raise ValueError(
                            "Malformed sensitive option name in --launch-command"
                        )
                    else:
                        sanitized_tokens.append(f"{flag_part}=<REDACTED>")
                elif is_safe_value_flag(flag_part) and is_safe_flag_scalar_value(
                    flag_part, value_part
                ):
                    sanitized_tokens.append(token)
                else:
                    raise ValueError(
                        "Unsupported option or non-scalar value in --launch-command"
                    )
                index += 1
            elif token.startswith("--"):
                normalized_flag = token.lstrip("-").lower()
                if normalized_flag in BLOCKED_LONG_CODE_FLAGS:
                    raise ValueError(
                        "Inline code option is not permitted in --launch-command"
                    )
                elif "." in normalized_flag and not is_safe_value_flag(token):
                    if (
                        is_sensitive_cli_flag(token)
                        and is_well_formed_sensitive_flag_name(token)
                        and (
                            normalized_flag.split(".", 1)[0]
                            in SAFE_DOTTED_CONFIG_PREFIXES
                        )
                    ):
                        if index + 1 >= len(raw_tokens) or raw_tokens[
                            index + 1
                        ].startswith("-"):
                            raise ValueError(
                                "Sensitive option requires a non-flag value in --launch-command"
                            )
                        else:
                            sanitized_tokens.extend([token, "<REDACTED>"])
                            index += 2
                            continue
                    else:
                        raise ValueError(
                            "Unsupported dotted option in --launch-command"
                        )
                elif is_sensitive_cli_flag(token):
                    if not is_well_formed_sensitive_flag_name(token):
                        raise ValueError(
                            "Malformed sensitive option name in --launch-command"
                        )
                    elif index + 1 >= len(raw_tokens) or raw_tokens[
                        index + 1
                    ].startswith("-"):
                        raise ValueError(
                            "Sensitive option requires a non-flag value in --launch-command"
                        )
                    else:
                        sanitized_tokens.extend([token, "<REDACTED>"])
                        index += 2
                elif normalized_flag in {
                    flag.lstrip("-") for flag in SAFE_BOOLEAN_FLAGS
                }:
                    sanitized_tokens.append(token)
                    index += 1
                elif is_safe_value_flag(token):
                    if index + 1 >= len(raw_tokens) or raw_tokens[index + 1].startswith(
                        "-"
                    ):
                        raise ValueError(
                            "Allowlisted option requires a scalar value in --launch-command"
                        )
                    else:
                        val_tok = raw_tokens[index + 1]
                        if not is_safe_flag_scalar_value(token, val_tok):
                            raise ValueError(
                                "Unsafe or non-scalar option value in --launch-command"
                            )
                        else:
                            sanitized_tokens.extend([token, val_tok])
                            index += 2
                else:
                    raise ValueError("Unsupported CLI option in --launch-command")
            elif has_url_userinfo(token) or contains_embedded_credential_syntax(token):
                raise ValueError(
                    "Embedded credentials are not permitted in --launch-command"
                )
            else:
                if token in SAFE_SUBCOMMANDS:
                    sanitized_tokens.append(token)
                    index += 1
                elif is_safe_executable_token(token):
                    candidate_name = Path(token).name.lower()
                    if candidate_name in SHELL_WRAPPER_NAMES:
                        if index + 3 != len(raw_tokens):
                            raise ValueError(
                                f"Shell wrapper {candidate_name} in --launch-command must have exact form "
                                f"'{candidate_name} -c|-lc <quoted-command>'"
                            )
                        else:
                            wrapper_flag = raw_tokens[index + 1]
                            script_body = raw_tokens[index + 2]
                            if wrapper_flag not in (
                                "-c",
                                "-lc",
                            ) or script_body.startswith("-"):
                                raise ValueError(
                                    f"Unsupported {candidate_name} wrapper flags in --launch-command"
                                )
                            else:
                                nested_sanitized = sanitize_launch_command(
                                    script_body, nesting_depth=nesting_depth + 1
                                )
                                assert nested_sanitized is not None
                                sanitized_tokens.extend(
                                    [token, wrapper_flag, nested_sanitized]
                                )
                                index += 3
                                current_executable = candidate_name
                    else:
                        if candidate_name.startswith("python"):
                            current_executable = candidate_name
                        else:
                            pass
                        sanitized_tokens.append(token)
                        index += 1
                else:
                    raise ValueError(
                        "Unsupported positional argument in --launch-command"
                    )
        if not executable_seen:
            raise ValueError("Missing command executable in --launch-command")
        else:
            return shlex.join(sanitized_tokens)

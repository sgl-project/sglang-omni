#!/usr/bin/env python3
"""
Voxt CUDA speech runtime for Linux (RTX 2070 Super / Turing sm_75+).

Implements the exact SGLang-Omni native server contract used by Voxt's internal/omni:
  - Supervised startup protocol: ready JSON line on stdout, shutdown JSON/EOF on stdin
  - POST /v1/audio/transcriptions (multipart WAV -> SSE stream with heartbeats)
  - WS   /v1/realtime             (live streaming preview + transcription.done)
  - POST /v1/vad/speech_timestamps (Silero VAD offline speech segments)
  - WS   /v1/vad/stream            (Silero VAD 512-sample float32 streaming)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import signal
import socket
import sys
import threading
import time
import uuid
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse

ISO_TO_QWEN_LANG = {
    "zh": "Chinese",
    "en": "English",
    "yue": "Cantonese",
    "ar": "Arabic",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "pt": "Portuguese",
    "id": "Indonesian",
    "it": "Italian",
    "ko": "Korean",
    "ru": "Russian",
    "th": "Thai",
    "vi": "Vietnamese",
    "ja": "Japanese",
    "tr": "Turkish",
    "hi": "Hindi",
    "ms": "Malay",
    "nl": "Dutch",
    "sv": "Swedish",
    "da": "Danish",
    "fi": "Finnish",
    "pl": "Polish",
    "cs": "Czech",
    "tl": "Filipino",
    "fa": "Persian",
    "el": "Greek",
    "ro": "Romanian",
    "hu": "Hungarian",
    "mk": "Macedonian",
}
QWEN_TO_ISO_LANG = {v.lower(): k for k, v in ISO_TO_QWEN_LANG.items()}


def log_err(msg: str) -> None:
    sys.stderr.write(msg.rstrip() + "\n")
    sys.stderr.flush()


def normalize_lang_in(lang: Optional[str]) -> Optional[str]:
    if not lang:
        return None
    s = lang.strip()
    if not s or s.lower() == "auto":
        return None
    low = s.lower()
    if low in ISO_TO_QWEN_LANG:
        return ISO_TO_QWEN_LANG[low]
    if low in QWEN_TO_ISO_LANG:
        return ISO_TO_QWEN_LANG[QWEN_TO_ISO_LANG[low]]
    base = low.split("-")[0].split("_")[0]
    if base in ISO_TO_QWEN_LANG:
        return ISO_TO_QWEN_LANG[base]
    return None


def normalize_lang_out(lang: Optional[str]) -> Optional[str]:
    if not lang:
        return None
    first = lang.split(",")[0].strip().lower()
    return QWEN_TO_ISO_LANG.get(first, first or None)


def decode_audio_bytes(raw: bytes) -> tuple[np.ndarray, int]:
    try:
        data, sr = sf.read(io.BytesIO(raw), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        return np.ascontiguousarray(data, dtype=np.float32), int(sr)
    except Exception:
        with wave.open(io.BytesIO(raw), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
            if ch > 1:
                pcm = pcm.reshape(-1, ch).mean(axis=1)
            return (pcm.astype(np.float32) / 32768.0), int(sr)


def resample_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000 or len(audio) == 0:
        return audio
    from scipy.signal import resample_poly
    import math

    g = math.gcd(sr, 16000)
    return resample_poly(audio, 16000 // g, sr // g).astype(np.float32)


class Qwen3ASRRunner:
    def __init__(self, model_dir: str) -> None:
        from qwen_asr import Qwen3ASRModel

        resolved = self._resolve_model_path(model_dir)
        use_cuda = torch.cuda.is_available()
        # Turing (sm_75, e.g. RTX 2070 Super) has native FP16 Tensor Cores and no HW BF16.
        dtype = torch.float16 if use_cuda else torch.float32
        device_map = "cuda:0" if use_cuda else "cpu"
        log_err(f"loading Qwen3-ASR from {resolved} on {device_map} ({dtype})")
        kwargs: dict[str, Any] = {
            "dtype": dtype,
            "device_map": device_map,
            "max_inference_batch_size": 1,
            "max_new_tokens": 1024,
        }
        if use_cuda:
            kwargs["attn_implementation"] = "sdpa"
        self.model = Qwen3ASRModel.from_pretrained(resolved, **kwargs)
        self.lock = threading.Lock()
        self.model_name = Path(resolved).name
        # Quick warmup on 0.5s silence so first real transcription has low latency.
        try:
            silence = np.zeros(8000, dtype=np.float32)
            with self.lock:
                self.model.transcribe(audio=(silence, 16000))
        except Exception as exc:
            log_err(f"warmup warning: {exc}")

    @staticmethod
    def _resolve_model_path(model_dir: str) -> str:
        p = Path(model_dir)
        cfg_path = p / "config.json"
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                # Detect MLX quantized configs if someone passes an MLX snapshot.
                if "quantization" in cfg and "mlx" in str(model_dir).lower():
                    if "0.6B" in str(model_dir) or "0.6b" in str(model_dir):
                        log_err("detected MLX 0.6B snapshot; mapping to Qwen/Qwen3-ASR-0.6B")
                        return "Qwen/Qwen3-ASR-0.6B"
                    log_err("detected MLX 1.7B snapshot; mapping to Qwen/Qwen3-ASR-1.7B")
                    return "Qwen/Qwen3-ASR-1.7B"
            except Exception:
                pass
        return model_dir

    def transcribe(
        self,
        audio: np.ndarray,
        sr: int,
        language: Optional[str] = None,
        context: str = "",
        max_new_tokens: Optional[int] = None,
    ) -> tuple[str, Optional[str], int]:
        if len(audio) == 0:
            return "", normalize_lang_out(language), 0
        audio_16k = resample_16k(audio, sr)
        qwen_lang = normalize_lang_in(language)
        with self.lock:
            orig_max = getattr(self.model, "max_new_tokens", 1024)
            if max_new_tokens and max_new_tokens > 0:
                self.model.max_new_tokens = min(int(max_new_tokens), 4096)
            try:
                results = self.model.transcribe(
                    audio=(audio_16k, 16000),
                    context=context or "",
                    language=qwen_lang,
                    return_time_stamps=False,
                )
            finally:
                self.model.max_new_tokens = orig_max
        if not results:
            return "", normalize_lang_out(language), 0
        res = results[0]
        text = (res.text or "").strip()
        det_lang = normalize_lang_out(res.language) or normalize_lang_out(language)
        approx_tokens = max(1, len(text)) if text else 0
        return text, det_lang, approx_tokens


class SileroVADRunner:
    def __init__(self) -> None:
        from silero_vad import load_silero_vad

        log_err("loading Silero VAD (ONNX CPU)")
        self.model = load_silero_vad(onnx=True)
        self.lock = threading.Lock()
        self.model_name = "silero-vad-v6"

    def speech_timestamps(
        self,
        audio: np.ndarray,
        sr: int,
        threshold: float,
        min_speech_ms: int,
        min_silence_ms: int,
        speech_pad_ms: int,
    ) -> list[dict[str, int]]:
        from silero_vad import get_speech_timestamps

        audio_16k = resample_16k(audio, sr)
        # Boost very quiet Linux PipeWire microphones (e.g. -45 dBFS) before Silero VAD
        # while keeping true silence (< -54 dBFS) untouched.
        if len(audio_16k) > 0:
            peak = float(np.max(np.abs(audio_16k)))
            if 0.002 < peak < 0.25:
                gain = min(0.35 / peak, 12.0)
                audio_16k = np.clip(audio_16k * gain, -1.0, 1.0)
        tensor = torch.from_numpy(audio_16k)
        with self.lock:
            self.model.reset_states()
            segs = get_speech_timestamps(
                tensor,
                self.model,
                threshold=threshold,
                sampling_rate=16000,
                min_speech_duration_ms=min_speech_ms,
                min_silence_duration_ms=min_silence_ms,
                speech_pad_ms=speech_pad_ms,
            )
            self.model.reset_states()
        return [{"start": int(s["start"]), "end": int(s["end"])} for s in segs]

    def new_stream_model(self) -> Any:
        from silero_vad import load_silero_vad

        return load_silero_vad(onnx=True)


def build_app(
    kind: str,
    asr_runner: Optional[Qwen3ASRRunner],
    vad_runner: Optional[SileroVADRunner],
    first_decode_ms: int,
    decode_interval_ms: int,
) -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "kind": kind}

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(
        file: UploadFile = File(...),
        model: str = Form(""),
        stream: str = Form("false"),
        language: Optional[str] = Form(None),
        prompt: Optional[str] = Form(None),
        max_new_tokens: Optional[int] = Form(None),
    ) -> Any:
        if asr_runner is None:
            return JSONResponse({"error": {"code": "unsupported", "message": "not an ASR server"}}, status_code=400)
        raw = await file.read()
        audio, sr = decode_audio_bytes(raw)
        want_stream = str(stream).lower() in ("true", "1", "yes")

        if not want_stream:
            text, det_lang, tokens = await asyncio.to_thread(
                asr_runner.transcribe, audio, sr, language, prompt or "", max_new_tokens
            )
            return JSONResponse({"text": text, "language": det_lang})

        async def sse_gen():
            task = asyncio.create_task(
                asyncio.to_thread(
                    asr_runner.transcribe, audio, sr, language, prompt or "", max_new_tokens
                )
            )
            while not task.done():
                yield ": heartbeat\n\n"
                try:
                    await asyncio.wait_for(asyncio.shield(task), timeout=0.25)
                except asyncio.TimeoutError:
                    continue
            try:
                text, det_lang, tokens = task.result()
                ev = {
                    "type": "transcript.text.done",
                    "text": text,
                    "generation_metadata": {
                        "generated_token_count": tokens,
                        "language": det_lang,
                        "finish_reason": "stop",
                    },
                }
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
            except Exception as exc:
                log_err(f"transcribe error: {exc}")
                ev = {"type": "error", "error": {"type": "server_error", "code": "transcribe_failed"}}
                yield f"data: {json.dumps(ev)}\n\n"
                yield "data: [DONE]\n\n"

        return StreamingResponse(sse_gen(), media_type="text/event-stream")

    @app.websocket("/v1/realtime")
    async def realtime(ws: WebSocket) -> None:
        await ws.accept()
        if asr_runner is None:
            await ws.send_json({"type": "error", "error": {"type": "invalid_request", "code": "unsupported"}})
            await ws.close()
            return

        session_id = uuid.uuid4().hex
        language: Optional[str] = None
        context = ""
        pcm_buf = bytearray()
        last_decoded_bytes = 0
        last_decode_at = 0.0
        event_index = 0
        last_text = ""
        decode_lock = asyncio.Lock()

        async def maybe_preview(force: bool = False) -> str:
            nonlocal last_decoded_bytes, last_decode_at, event_index, last_text
            now = time.monotonic()
            min_bytes = max(3200, int(16000 * 2 * (first_decode_ms / 1000.0)))
            if not force:
                if len(pcm_buf) < min_bytes:
                    return last_text
                if len(pcm_buf) - last_decoded_bytes < 8000:
                    return last_text
                if (now - last_decode_at) < (decode_interval_ms / 1000.0):
                    return last_text
            if len(pcm_buf) < 3200:
                return last_text
            async with decode_lock:
                snapshot = bytes(pcm_buf)
                last_decoded_bytes = len(snapshot)
                last_decode_at = time.monotonic()
                samples = np.frombuffer(snapshot, dtype=np.int16).astype(np.float32) / 32768.0
                # Bound preview window to last 30s so preview stays snappy on 2070S.
                if len(samples) > 16000 * 30:
                    samples = samples[-16000 * 30 :]
                text, _, _ = await asyncio.to_thread(
                    asr_runner.transcribe, samples, 16000, language, context, 512
                )
                last_text = text
                if text or force:
                    event_index += 1
                    await ws.send_json(
                        {
                            "type": "transcription.segment",
                            "event_index": event_index,
                            "segment_id": 0,
                            "text": text,
                            "is_final": force,
                        }
                    )
                return text

        preview_task: Optional[asyncio.Task[Any]] = None
        stop_preview = asyncio.Event()

        async def preview_loop() -> None:
            while not stop_preview.is_set():
                try:
                    await asyncio.wait_for(stop_preview.wait(), timeout=0.35)
                except asyncio.TimeoutError:
                    try:
                        await maybe_preview(force=False)
                    except Exception as exc:
                        log_err(f"realtime preview error: {exc}")

        try:
            while True:
                msg = await ws.receive_json()
                mtype = msg.get("type", "")
                if mtype == "session.update":
                    sess = msg.get("session") or {}
                    language = sess.get("language") or None
                    context = sess.get("final_prompt") or sess.get("prompt") or ""
                    await ws.send_json({"type": "transcription_session.updated", "session_id": session_id})
                    if preview_task is None:
                        preview_task = asyncio.create_task(preview_loop())
                elif mtype == "input_audio_buffer.append":
                    b64 = msg.get("audio", "")
                    if b64:
                        pcm_buf.extend(base64.b64decode(b64))
                elif mtype == "transcription.done":
                    stop_preview.set()
                    if preview_task is not None:
                        await preview_task
                    final_text = await maybe_preview(force=True)
                    await ws.send_json({"type": "transcription.completed", "text": final_text})
                    break
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            log_err(f"realtime ws error: {exc}")
        finally:
            stop_preview.set()
            if preview_task is not None and not preview_task.done():
                preview_task.cancel()

    @app.post("/v1/vad/speech_timestamps")
    async def vad_timestamps(
        file: UploadFile = File(...),
        threshold: float = Form(0.5),
        min_speech_duration_ms: int = Form(250),
        min_silence_duration_ms: int = Form(100),
        speech_pad_ms: int = Form(30),
    ) -> Any:
        if vad_runner is None:
            return JSONResponse({"error": "not a VAD server"}, status_code=400)
        raw = await file.read()
        audio, sr = decode_audio_bytes(raw)
        segs = await asyncio.to_thread(
            vad_runner.speech_timestamps,
            audio,
            sr,
            float(threshold),
            int(min_speech_duration_ms),
            int(min_silence_duration_ms),
            int(speech_pad_ms),
        )
        return JSONResponse({"timestamps": segs})

    @app.websocket("/v1/vad/stream")
    async def vad_stream(ws: WebSocket) -> None:
        await ws.accept()
        if vad_runner is None:
            await ws.send_json({"error": "not a VAD server"})
            await ws.close()
            return
        stream_model = await asyncio.to_thread(vad_runner.new_stream_model)
        running_peak = 0.01
        try:
            while True:
                raw = await ws.receive_bytes()
                chunk = np.frombuffer(raw, dtype=np.float32).copy()
                if len(chunk) > 0:
                    c_peak = float(np.max(np.abs(chunk)))
                    if c_peak > running_peak:
                        running_peak = c_peak
                    else:
                        running_peak = running_peak * 0.995 + c_peak * 0.005
                    if 0.002 < running_peak < 0.25 and c_peak > 0.0015:
                        gain = min(0.30 / running_peak, 10.0)
                        chunk = np.clip(chunk * gain, -1.0, 1.0)
                tensor = torch.from_numpy(chunk)
                prob = float(stream_model(tensor, 16000).item())
                await ws.send_json({"probability": prob})
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            log_err(f"vad stream error: {exc}")

    return app


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Voxt CUDA Omni server")
    p.add_argument("--supervised", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--model-directory", default="")
    p.add_argument("--model-kind", default="qwen3_asr")
    p.add_argument("--startup-timeout-s", type=float, default=180.0)
    p.add_argument("--first-decode-ms", type=int, default=200)
    p.add_argument("--decode-interval-ms", type=int, default=1000)
    p.add_argument("--max-segment-ms", type=int, default=30000)
    p.add_argument("--cache-limit-mb", type=int, default=0)
    args, _ = p.parse_known_args()
    if args.cache_limit_mb < 0:
        log_err("--cache-limit-mb must be non-negative")
        sys.exit(2)
    return args


def bind_socket(host: str, port: int) -> tuple[socket.socket, int]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen(64)
    sock.setblocking(False)
    actual_port = int(sock.getsockname()[1])
    return sock, actual_port


def main() -> None:
    args = parse_args()
    asr_runner: Optional[Qwen3ASRRunner] = None
    vad_runner: Optional[SileroVADRunner] = None

    try:
        if args.model_kind == "silero_vad":
            vad_runner = SileroVADRunner()
            model_name = vad_runner.model_name
        elif args.model_kind == "qwen3_asr":
            if not args.model_directory:
                raise ValueError("--model-directory is required for qwen3_asr")
            asr_runner = Qwen3ASRRunner(args.model_directory)
            model_name = asr_runner.model_name
        else:
            raise ValueError(f"unsupported model-kind on Linux CUDA runtime: {args.model_kind}")
    except Exception as exc:
        if args.supervised:
            sys.stdout.write(json.dumps({"event": "failed", "reason": str(exc)}) + "\n")
            sys.stdout.flush()
        log_err(f"startup failed: {exc}")
        sys.exit(1)

    app = build_app(
        args.model_kind,
        asr_runner,
        vad_runner,
        args.first_decode_ms,
        args.decode_interval_ms,
    )
    sock, port = bind_socket(args.host, args.port)
    config = uvicorn.Config(app, host=args.host, port=port, log_level="warning")
    uv_server = uvicorn.Server(config)

    def watch_stdin() -> None:
        try:
            for line in sys.stdin:
                try:
                    msg = json.loads(line)
                    if msg.get("command") == "shutdown":
                        break
                except Exception:
                    continue
        except Exception:
            pass
        uv_server.should_exit = True

    if args.supervised:
        threading.Thread(target=watch_stdin, daemon=True).start()

    orig_startup = uv_server.startup

    async def startup_with_ready(sockets=None):
        await orig_startup(sockets=sockets)
        if args.supervised:
            ev = {
                "event": "ready",
                "host": args.host,
                "port": port,
                "model_name": model_name,
                "server_pid": os.getpid(),
            }
            sys.stdout.write(json.dumps(ev) + "\n")
            sys.stdout.flush()

    uv_server.startup = startup_with_ready  # type: ignore[method-assign]

    def on_signal(_signum: int, _frame: Any) -> None:
        uv_server.should_exit = True

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    asyncio.run(uv_server.serve(sockets=[sock]))


if __name__ == "__main__":
    main()

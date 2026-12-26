"""Compare the C++ server of this folder with Voxt's MLX server, both on the same GPU: how long texts take without and with previews while the user speaks."""

from __future__ import annotations

import argparse
import base64
import http.client
import io
import json
import statistics
import threading
import time
import uuid
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile
from benchmark import (
    LENGTH_BUCKETS_SECONDS,
    MOSS_PROMPT,
    SAMPLE_RATE,
    error_rate,
    load_clips,
    spread_by_length,
)
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import ClientConnection, connect

MOSS_WINDOW_SECONDS = 30
CHUNK_SECONDS = 0.1


@dataclass(kw_only=True)
class Answer:
    text: str
    latency_ms: float


def post(address: str, samples: np.ndarray, fields: Mapping[str, str]) -> Answer:
    """Send a recording to /v1/audio/transcriptions and time the answer."""
    file = io.BytesIO()
    soundfile.write(file, samples, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    boundary = uuid.uuid4().hex
    header = f"--{boundary}\r\nContent-Disposition: form-data; name="
    parts = [f'{header}"{name}"\r\n\r\n{x}\r\n'.encode() for name, x in fields.items()]
    parts.append(f'{header}"file"; filename="audio.wav"\r\n\r\n'.encode())
    body = b"".join((*parts, file.getvalue(), f"\r\n--{boundary}--\r\n".encode()))
    started = time.perf_counter()
    connection = http.client.HTTPConnection(address)
    connection.request(
        "POST",
        "/v1/audio/transcriptions",
        body,
        {"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    response = connection.getresponse()
    content = response.read()
    latency_ms = 1e3 * (time.perf_counter() - started)
    connection.close()
    if response.status != 200:
        raise RuntimeError(f"{address}: {response.status} {content[:300]!r}")
    return Answer(text=json.loads(content).get("text", ""), latency_ms=latency_ms)


def join_segments(texts: list[str]) -> str:
    """One text, with a space only between two letters of languages that write spaces."""
    joined = ""
    for text in texts:
        is_spaced = joined[-1:] < "\u2e80" and text[:1] < "\u2e80"
        joined += f" {text}" if joined and is_spaced else text
    return joined


class Playback:
    """The time in a recording that is played faster than it was spoken."""

    def __init__(self, speed: float) -> None:
        self.speed = speed
        self.started = time.perf_counter()

    def wait_until(self, seconds: float) -> None:
        now = time.perf_counter() - self.started
        time.sleep(max(0.0, seconds / self.speed - now))


class ExecuTorchServer:
    """Previews are requests with the recording so far, which the server continues by itself."""

    name = "ExecuTorch"

    def __init__(self, address: str) -> None:
        self.address = address
        self.previews = ThreadPoolExecutor(1)

    def transcribe(self, samples: np.ndarray) -> Answer:
        return post(self.address, samples, {})

    def dictate(self, samples: np.ndarray, speed: float) -> Answer:
        playback = Playback(speed)
        preview: Future[Answer] | None = None
        for second in range(1, -(-len(samples) // SAMPLE_RATE)):
            playback.wait_until(second)
            if preview is None or preview.done():
                heard = samples[: second * SAMPLE_RATE]
                preview = self.previews.submit(
                    post, self.address, heard, {"preview": "true"}
                )
        playback.wait_until(len(samples) / SAMPLE_RATE)
        # note (XXXXRT): the server stops a preview that still runs.
        answer = post(self.address, samples, {})
        if preview is not None:
            preview.result()
        return answer


class MlxServer:
    """Previews come from a realtime session, whose results the final request names, as Voxt does it."""

    name = "MLX"

    def __init__(self, address: str, is_moss: bool) -> None:
        self.address = address
        self.is_moss = is_moss
        self.windows = ThreadPoolExecutor(1)
        self.fields = {"stop_at_end_of_text": "true", "stop_on_token_loop": "true"}
        if is_moss:
            self.fields |= {"prompt": MOSS_PROMPT, "independent_chunks": "true"}
        else:
            self.fields |= {"audio_layout": "voxt_swift"}

    def transcribe(self, samples: np.ndarray) -> Answer:
        return post(self.address, samples, self.fields)

    def dictate(self, samples: np.ndarray, speed: float) -> Answer:
        session: dict[str, str | None] = {
            "input_audio_format": "pcm16",
            "turn_detection": None,
        }
        session |= {"prompt": MOSS_PROMPT} if self.is_moss else {"final_prompt": ""}
        with connect(f"ws://{self.address}/v1/realtime?intent=transcription") as socket:
            socket.send(json.dumps({"type": "session.update", "session": session}))
            while (event := json.loads(socket.recv()))["type"] != (
                "transcription_session.updated"
            ):
                pass
            segments: dict[int, str] = {}
            reader = threading.Thread(
                target=self.read_segments, args=(socket, segments), daemon=True
            )
            reader.start()
            window = self.play(socket, samples, speed)
            fields = dict(self.fields)
            if self.is_moss:
                fields["guessed_text"] = join_segments(
                    [text for _, text in sorted(segments.items())]
                )
            else:
                fields["realtime_session"] = event["session_id"]
                fields["guess_auto_language"] = "true"
            answer = post(self.address, samples, fields)
            if window is not None:
                window.result()
        reader.join()
        return answer

    def play(
        self, socket: ClientConnection, samples: np.ndarray, speed: float
    ) -> Future[Answer] | None:
        """Send a recording at its pace, and the first whole window of MOSS-Transcribe-Diarize to be encoded for the final request."""
        playback = Playback(speed)
        window: Future[Answer] | None = None
        window_size = MOSS_WINDOW_SECONDS * SAMPLE_RATE
        chunk = int(CHUNK_SECONDS * SAMPLE_RATE)
        for start in range(0, len(samples), chunk):
            end = min(start + chunk, len(samples))
            playback.wait_until(end / SAMPLE_RATE)
            pcm = (samples[start:end] * 32768).clip(-32768, 32767).astype("<i2")
            audio = base64.b64encode(pcm.tobytes()).decode()
            socket.send(
                json.dumps({"type": "input_audio_buffer.append", "audio": audio})
            )
            if self.is_moss and window is None and end > window_size:
                fields = self.fields | {"prefill_only": "true"}
                window = self.windows.submit(
                    post, self.address, samples[:window_size], fields
                )
        return window

    @staticmethod
    def read_segments(socket: ClientConnection, segments: dict[int, str]) -> None:
        """Keep the latest text of every segment until the socket is closed."""
        while True:
            try:
                event = json.loads(socket.recv())
            except ConnectionClosed:
                return
            if event["type"] == "transcription.segment":
                segments[event["segment_id"]] = event["text"]
            elif event["type"] == "error":
                raise RuntimeError(event["error"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executorch", default="127.0.0.1:8000", help="its address")
    parser.add_argument("--mlx", help="address of an MLX server with the same model")
    parser.add_argument(
        "--moss", action="store_true", help="the model is MOSS-Transcribe-Diarize"
    )
    parser.add_argument("--every", type=int, default=16, help="use every n-th clip")
    parser.add_argument(
        "--speed",
        type=float,
        default=1,
        help="how much faster to play the clips; the MLX server schedules part of its preview work by the clock, so it loses by this",
    )
    parser.add_argument(
        "--no-previews", action="store_true", help="only time clips without previews"
    )
    parser.add_argument("--output", type=Path, help="write every result to this JSONL")
    arguments = parser.parse_args()

    servers: list[ExecuTorchServer | MlxServer] = [
        ExecuTorchServer(arguments.executorch)
    ]
    if arguments.mlx:
        servers.append(MlxServer(arguments.mlx, arguments.moss))
    clips = load_clips(arguments.every)
    for server in servers:
        for clip in spread_by_length(clips):
            server.transcribe(clip.samples)
            if not arguments.no_previews:
                server.dictate(clip.samples, speed=20)

    # note (XXXXRT): all clips without previews first, because a server may reuse what it still has of the same recording.
    columns: dict[str, list[Answer]] = {}
    for kind in ("without previews", "final latency")[
        : 1 if arguments.no_previews else 2
    ]:
        for server in servers:
            columns[f"{server.name}, {kind}"] = []
        for i, clip in enumerate(clips):
            for server in servers[:: 1 if i % 2 else -1]:
                if kind == "final latency":
                    answer = server.dictate(clip.samples, arguments.speed)
                else:
                    answer = server.transcribe(clip.samples)
                columns[f"{server.name}, {kind}"].append(answer)
    if arguments.output:
        with arguments.output.open("w", encoding="utf-8") as file:
            for i, clip in enumerate(clips):
                row = {"clip": clip.path.name, "seconds": clip.seconds}
                row |= {title: asdict(answers[i]) for title, answers in columns.items()}
                file.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("| Audio | Clips | " + " | ".join(columns) + " |")
    print("|---|---|" + "---|" * len(columns))
    for low, high in (*LENGTH_BUCKETS_SECONDS, (0, 100)):
        bucket = [i for i, clip in enumerate(clips) if low <= clip.seconds < high]
        if bucket:
            means = [
                statistics.mean(x[i].latency_ms for i in bucket)
                for x in columns.values()
            ]
            cells = " | ".join(f"{ms:.1f} ms" for ms in means)
            print(f"| {low}-{high} s | {len(bucket)} | {cells} |")
    for title, percentile in (("Median", 50), ("90th percentile", 90)):
        cells = " | ".join(
            f"{np.percentile([x.latency_ms for x in answers], percentile):.1f} ms"
            for answers in columns.values()
        )
        print(f"| {title} | {len(clips)} | {cells} |")
    cells = " | ".join(
        f"{error_rate(clips, [x.text for x in answers]):.2f}%"
        for answers in columns.values()
    )
    print(f"| Error rate | {len(clips)} | {cells} |")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
"""Write TTS audio artifacts without blocking benchmark requests."""

import asyncio
import wave
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(kw_only=True)
class TtsAudioArtifacts:
    output_directory: Path
    tasks: set[asyncio.Task[None]] = field(default_factory=set, init=False)
    path_locks: dict[Path, asyncio.Lock] = field(default_factory=dict, init=False)
    failure: BaseException | None = field(default=None, init=False)

    def stage(
        self,
        request_id: str,
        chunks: tuple[bytes, ...],
        pcm_format: tuple[int, int, int] | None = None,
    ) -> str:
        audio_path = self.output_directory / f"{request_id}.wav"
        path_lock = self.path_locks.setdefault(audio_path, asyncio.Lock())

        def write_file() -> None:
            if pcm_format is None:
                with audio_path.open("wb") as audio_file:
                    for chunk in chunks:
                        if audio_file.write(chunk) != len(chunk):
                            raise OSError(f"Incomplete audio write: {audio_path}")
                        else:
                            pass
            else:
                sample_rate, channels, sample_width = pcm_format
                with wave.open(str(audio_path), "wb") as audio_file:
                    audio_file.setframerate(sample_rate)
                    audio_file.setnchannels(channels)
                    audio_file.setsampwidth(sample_width)
                    audio_file.setnframes(
                        sum(map(len, chunks)) // (channels * sample_width)
                    )
                    for chunk in chunks:
                        audio_file.writeframesraw(chunk)

        async def write_artifact() -> None:
            async with path_lock:
                await asyncio.to_thread(write_file)

        task = asyncio.create_task(write_artifact())
        self.tasks.add(task)
        task.add_done_callback(self._record_task_result)
        return str(audio_path)

    async def flush(self) -> None:
        tasks = tuple(self.tasks)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
            await asyncio.sleep(0)
        else:
            pass
        if self.failure is not None:
            failure = self.failure
            self.failure = None
            raise failure
        else:
            pass

    def _record_task_result(self, task: asyncio.Task[None]) -> None:
        self.tasks.discard(task)
        if not task.cancelled():
            failure = task.exception()
            if failure is not None and self.failure is None:
                self.failure = failure
            else:
                pass
        else:
            pass

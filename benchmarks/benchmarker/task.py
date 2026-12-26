# SPDX-License-Identifier: Apache-2.0
"""What a benchmark is: a dataset, the defaults it runs with, and the task that loads, sends and scores it.

run() owns the ladder of loads, repeats, cache states, monitoring and results; everything that differs by family is behind Task.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, Literal, Protocol, TypeVar, runtime_checkable

import aiohttp
from pydantic import JsonValue

from benchmarks.benchmarker.data import RequestResult
from benchmarks.benchmarker.options import RunOptions
from benchmarks.benchmarker.results import LoadResult, RepeatResult

SampleT = TypeVar("SampleT")


@dataclass(frozen=True, kw_only=True)
class DatasetSpec:
    loader: str
    # note (wilsonzheng0327): a repository id, or for long-form the registered dataset name.
    source: str
    revision: str | None
    subset: str | None = None
    split: str | None = None
    language: str | None = None
    # note (wilsonzheng0327): the rows of the pinned revision; None when a run picks the subset.
    expected_sample_count: int | None = None
    fingerprint_namespace: str


@dataclass(kw_only=True)
class LoadedSamples(Generic[SampleT]):
    samples: list[SampleT]
    unique_count: int
    dataset_id: str
    revision: str | None
    # note (wilsonzheng0327): None sends no language, which only the transcribe-diarize benchmarks allow.
    language: str | None
    # note (wilsonzheng0327): one input outside the measured set, for warming a cold server up.
    extra_sample: SampleT | None = None


# note (wilsonzheng0327): the options only some families take. A task names the ones it honors, and run() refuses the rest before anything loads.
FAMILY_SCOPED_OPTIONS = (
    "inputs",
    "request_rate",
    "max_tokens",
    "temperature",
    "seed",
    "sample_offset",
    "arrival_seed",
    "duration_s",
    "top_p",
    "top_k",
    "repetition_penalty",
    "asr",
    "omni",
    "tts",
    "talker",
)


def refuse_unaccepted_options(benchmark: Benchmark, options: RunOptions) -> None:
    """Fail when a run sets a family-scoped option its benchmark's task does not accept."""
    defaults = RunOptions()
    refused = [
        (
            f"{name} options"
            if name in ("asr", "omni", "tts", "talker")
            else f"--{name.removesuffix('_s').replace('_', '-')}"
        )
        for name in FAMILY_SCOPED_OPTIONS
        if name not in benchmark.task.accepts
        and getattr(options, name) != getattr(defaults, name)
    ]
    if refused:
        raise ValueError(f"{benchmark.id} takes no {', '.join(refused)}")
    elif 0 in (options.concurrency or []) and not isinstance(
        benchmark.task, LadderTask
    ):
        raise ValueError(f"{benchmark.id} needs a --concurrency above 0")
    else:
        pass


class Task(Protocol[SampleT]):
    """The family-specific half of a run. One instance serves every benchmark of its family."""

    # note (wilsonzheng0327): the FAMILY_SCOPED_OPTIONS this task honors.
    accepts: frozenset[str]

    def check(self, benchmark: Benchmark, options: RunOptions) -> None:
        """Refuse options this benchmark cannot honor, before anything loads."""

    def load(self, benchmark: Benchmark, options: RunOptions) -> LoadedSamples[SampleT]:
        """The samples a run measures, as the options select them."""

    def input_sha256(self, benchmark: Benchmark, loaded: LoadedSamples[SampleT]) -> str:
        """A fingerprint of exactly what will be sent."""

    async def send(
        self,
        samples: list[SampleT],
        loaded: LoadedSamples[SampleT],
        options: RunOptions,
        *,
        benchmark: Benchmark,
        model: str,
        concurrency: int,
        warmup: int,
        session: aiohttp.ClientSession | None,
    ) -> tuple[list[RequestResult], float]:
        """Send the samples once at one concurrency; the replies and the wall-clock seconds of the timed pass."""

    def score(
        self,
        loaded: LoadedSamples[SampleT],
        outputs: list[RequestResult],
        wall_clock_s: float,
        *,
        benchmark: Benchmark,
        model: str,
        concurrency: int,
        repeat: int,
    ) -> tuple[RepeatResult, list[dict[str, JsonValue]]]:
        """One pass scored: its counts, speed and accuracy, and one record per request. run() adds what it measured around the pass."""


@runtime_checkable
class LadderTask(Protocol[SampleT]):
    """A task whose loads are not one timed pass per concurrency, so it plans and measures them itself.

    The speech benchmarks are these: a load can be a mixture of clients or a soak, and every pass saves audio in a directory of its own.
    """

    accepts: frozenset[str]

    def check(self, benchmark: Benchmark, options: RunOptions) -> None:
        """Refuse options this benchmark cannot honor, before anything loads."""

    def load(self, benchmark: Benchmark, options: RunOptions) -> LoadedSamples[SampleT]:
        """The samples a run measures, as the options select them."""

    def input_sha256(self, benchmark: Benchmark, loaded: LoadedSamples[SampleT]) -> str:
        """A fingerprint of exactly what will be sent."""

    def concurrencies(
        self, benchmark: Benchmark, options: RunOptions, *, model: str
    ) -> list[int]:
        """The clients in flight of each load the run will measure, in order."""

    def planned(
        self,
        benchmark: Benchmark,
        options: RunOptions,
        *,
        model: str,
        concurrencies: list[int],
    ) -> dict[str, JsonValue]:
        """The options this task fills from its own defaults when the run leaves them unset, as results.json records them."""

    async def measure_loads(
        self,
        benchmark: Benchmark,
        loaded: LoadedSamples[SampleT],
        options: RunOptions,
        *,
        model: str,
        output_dir: Path,
        loads: list[LoadResult],
        keep_records: Callable[[list[dict[str, JsonValue]]], None],
        server_identity: dict[str, JsonValue],
    ) -> None:
        """Measure every load, adding to loads and handing over request records as each repeat finishes, and fill server_identity while the server is up when options.fingerprint asks for it."""


@dataclass(frozen=True, kw_only=True)
class Benchmark:
    id: str
    family: Literal["asr", "omni", "tts", "talker"]
    dataset: DatasetSpec
    task: Task | LadderTask
    concurrency: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
    repeats: int = 3
    # note (wilsonzheng0327): None warms up with as many requests as the load's concurrency.
    warmup: int | None = 0
    # note (wilsonzheng0327): the token budget and timeout a benchmark sends when the run names none; None leaves them to the server and the task.
    max_tokens: int | None = None
    timeout_s: int | None = None
    # note (wilsonzheng0327): a server this run starts gets max_running_requests and cuda_graph_max_bs equal to the load's concurrency, as the transcribe-diarize script set them; otherwise its config's.
    sizes_server_to_load: bool = False
    temperature: float | None = None
    prompt: str | None = None
    # note (wilsonzheng0327): whether a run samples GPU memory unless told otherwise; each family keeps what its scripts did.
    monitor: bool = True

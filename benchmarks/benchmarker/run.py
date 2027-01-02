# SPDX-License-Identifier: Apache-2.0
"""Run one registered benchmark: select inputs, set the cache state, measure each load and write the results."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import socket
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp
import requests
import yaml
from pydantic import JsonValue

from benchmarks.benchmarker.asr_profiling import (
    UtilizationSampler,
    event_buffer_capacity_for_samples,
    run_profiled_pass,
)
from benchmarks.benchmarker.cache import (
    cache_delta,
    observe_repeat_cache,
    try_flush_cache,
)
from benchmarks.benchmarker.fingerprint import (
    collect_environment_fingerprint,
    collect_server_identity,
)
from benchmarks.benchmarker.options import RunOptions
from benchmarks.benchmarker.registry import BENCHMARKS
from benchmarks.benchmarker.results import (
    RAW_OUTPUTS_FILE,
    REQUESTS_FILE,
    Distribution,
    InputCounts,
    LoadResult,
    RepeatResult,
    Results,
    aggregate_repeats,
    append_request_records,
    write_results,
)
from benchmarks.benchmarker.runner import resolve_warmup
from benchmarks.benchmarker.task import (
    Benchmark,
    LadderTask,
    LoadedSamples,
    refuse_unaccepted_options,
)
from benchmarks.benchmarker.utils import managed_omni_server
from benchmarks.runtime_metrics import ResourceMonitor, collect_benchmark_provenance
from benchmarks.tasks.asr import QWEN3_ASR_REQUEST_TIMEOUT_S
from sglang_omni.config.manager import ConfigManager

logger = logging.getLogger(__name__)

PORT_RELEASE_TIMEOUT_S = 120


def fetch_worker_snapshot(base_url: str) -> dict[str, int] | None:
    """Best-effort read of the router's per-worker request counts."""
    with requests.Session() as session:
        session.trust_env = False
        try:
            response = session.get(f"{base_url}/diagnostics", timeout=10)
            response.raise_for_status()
            return {
                str(worker.get("worker_id")): sum(
                    int(entry.get("requests", 0))
                    for entry in worker.get("dispatches", [])
                )
                for worker in response.json().get("workers", [])
            }
        except (requests.RequestException, ValueError, TypeError, AttributeError):
            return None


def worker_delta(
    before: dict[str, int] | None, after: dict[str, int] | None
) -> dict[str, int | dict[str, int]]:
    """Requests each worker took between two snapshots."""
    if not before or not after:
        return {}
    else:
        routed = {
            worker_id: count - before.get(worker_id, 0)
            for worker_id, count in after.items()
        }
        return {
            "total_routed_requests": sum(routed.values()),
            "per_worker_routed": routed,
        }


def served_model(options: RunOptions) -> str:
    """The model name to request: --model, else the one --serve-config serves, else the first the server lists."""
    if options.model is not None:
        return options.model
    elif options.serve_config is not None:
        configured = ConfigManager.from_file(options.serve_config).config.model_path
        if not configured:
            raise ValueError(
                f"{options.serve_config} names no model_path; pass --model"
            )
        else:
            # note (wilsonzheng0327): a config may pin a revision as repo@revision; requests carry the repo id.
            return configured.partition("@")[0]
    else:
        models = collect_server_identity(options.base_url)["models"]
        if not models:
            raise RuntimeError(
                f"{options.base_url}/v1/models lists no model; start the server, or pass --model or --serve-config"
            )
        else:
            return models[0]


def config_sets(serve_config: str, key: str) -> bool:
    """Whether the serve config sets key at any depth."""

    def holds(node: object) -> bool:
        if isinstance(node, dict):
            return key in node or any(holds(child) for child in node.values())
        elif isinstance(node, list):
            return any(holds(child) for child in node)
        else:
            return False

    return holds(yaml.safe_load(Path(serve_config).read_text()))


@contextmanager
def managed_server(
    options: RunOptions,
    model: str,
    output_dir: Path,
    *,
    slots: int | None = None,
) -> Iterator[None]:
    """Serve the model from --serve-config for the duration."""
    address = urlsplit(options.base_url)
    # note (wilsonzheng0327): a server stopped for a cold restart can hold its port for a few seconds.
    deadline = time.monotonic() + PORT_RELEASE_TIMEOUT_S
    while time.monotonic() < deadline:
        try:
            with socket.socket() as probe:
                probe.bind((address.hostname, address.port))
            break
        except OSError:
            time.sleep(1)
    log_index = len(list(output_dir.glob("server_*.log"))) + 1
    with managed_omni_server(
        model_path=model,
        port=address.port,
        host=address.hostname,
        log_file=output_dir / f"server_{log_index}.log",
        server_config=options.serve_config,
        # note (wilsonzheng0327): None keeps the config's own limits, and a limit the config sets itself wins over the load's size.
        **{
            limit: (
                None
                if slots is None or config_sets(options.serve_config, limit)
                else slots
            )
            for limit in ("max_running_requests", "cuda_graph_max_bs")
        },
        timeout=options.server_timeout_s,
        # note (wilsonzheng0327): waiting for the release also ends every other process on the GPU.
        wait_for_gpu_release=False,
    ):
        yield


def warmup_count(benchmark: Benchmark, options: RunOptions, concurrency: int) -> int:
    """Untimed copies of one request before each repeat: --warmup, else one per concurrent request under cold or where the benchmark sets none, else the benchmark's."""
    if options.warmup is not None:
        return options.warmup
    elif options.cache == "cold" or benchmark.warmup is None:
        return concurrency
    else:
        return benchmark.warmup


def server_slots(benchmark: Benchmark, concurrencies: list[int]) -> int | None:
    """The running limit and CUDA graph batch of a server this run starts, where the benchmark sizes it to the load."""
    return max(concurrencies) if benchmark.sizes_server_to_load else None


async def measure_repeat(
    benchmark: Benchmark,
    loaded: LoadedSamples,
    options: RunOptions,
    *,
    model: str,
    concurrency: int,
    warmup: int,
    repeat: int,
    session: aiohttp.ClientSession | None = None,
    output_dir: Path | None = None,
) -> tuple[RepeatResult, list[dict[str, JsonValue]]]:
    """One timed pass at one concurrency, scored by the benchmark's task, with what was measured around it."""
    monitor = (
        ResourceMonitor(
            gpu_index=options.monitor_gpu_index,
            interval_s=options.monitor_interval_s,
            gpu_process_pids=options.monitor_pids or None,
        ).start()
        if (benchmark.monitor if options.monitor is None else options.monitor)
        else None
    )
    sampler = None
    try:
        if options.monitor_utilization:
            sampler = UtilizationSampler(
                gpu_ids=options.monitor_utilization_gpus,
                interval_s=options.monitor_utilization_interval_s,
            )
            sampler.start()
        else:
            pass
        before = fetch_worker_snapshot(options.base_url)
        async with observe_repeat_cache(
            options.base_url, enabled=repeat > 0
        ) as snapshots:
            outputs, wall_clock_s = await benchmark.task.send(
                loaded.samples,
                loaded,
                options,
                benchmark=benchmark,
                model=model,
                concurrency=concurrency,
                warmup=warmup,
                session=session,
            )
        after = fetch_worker_snapshot(options.base_url)
    finally:
        resources = (
            monitor.stop()
            if monitor is not None
            else {"available": False, "error": "resource monitoring disabled"}
        )
        utilization = sampler.stop().to_dict() if sampler is not None else None
    if output_dir is not None and repeat > 0:
        # note (wilsonzheng0327): replies are saved before they are scored, so a scoring failure after an hour of long audio loses none of them.
        with open(output_dir / RAW_OUTPUTS_FILE, "a", encoding="utf-8") as raw_file:
            for output in outputs:
                raw_file.write(
                    json.dumps(
                        {
                            "concurrency": concurrency,
                            "repeat": repeat,
                            **dataclasses.asdict(output),
                        },
                        ensure_ascii=False,
                        default=str,
                    )
                    + "\n"
                )
    else:
        pass
    result, records = benchmark.task.score(
        loaded,
        outputs,
        wall_clock_s,
        benchmark=benchmark,
        model=model,
        concurrency=concurrency,
        repeat=repeat,
    )
    if len(snapshots) == 2:
        result.cache_stats, result.prefix_cache_stats = cache_delta(*snapshots)
    else:
        pass
    result.workers = worker_delta(before, after)
    result.resources = resources
    result.utilization = utilization
    return result, records


async def measure_loads(
    benchmark: Benchmark,
    loaded: LoadedSamples,
    options: RunOptions,
    *,
    model: str,
    output_dir: Path,
    loads: list[LoadResult],
    keep_records: Callable[[list[dict[str, JsonValue]]], None],
    server_identity: dict[str, JsonValue],
) -> None:
    """Measure every load, adding to loads and handing over request records as each repeat finishes."""
    concurrencies = options.concurrency or list(benchmark.concurrency)
    repeat_count = options.repeats or benchmark.repeats
    is_cold = options.cache == "cold"
    with ExitStack() as server:
        server_is_fresh = False

        def start_server() -> None:
            server.enter_context(
                managed_server(
                    options,
                    model,
                    output_dir,
                    slots=server_slots(benchmark, concurrencies),
                )
            )

        async def flush_or_restart(*, profiling: bool = False) -> None:
            nonlocal server_is_fresh
            if server_is_fresh:
                server_is_fresh = False
                return
            else:
                pass
            failure = await asyncio.to_thread(try_flush_cache, options.base_url)
            if failure is None:
                return
            elif options.serve_config is None:
                raise RuntimeError(
                    f"Cannot run remote {options.cache} benchmark: {failure}"
                )
            else:
                logger.warning(f"{failure}, restarting managed server")
                server.close()
                start_server()
                if options.fingerprint and not profiling:
                    server_identity.clear()
                else:
                    pass

        if is_cold and options.serve_config is not None:
            start_server()
            server_is_fresh = True
        else:
            pass

        for concurrency in concurrencies:
            warmup = warmup_count(benchmark, options, concurrency)
            # note (evanderfff123-boop): one HTTP session across the warm pass, the repeats and the profiled pass, so each reuses keep-alive connections instead of handshaking every slot at t0. Cold passes open fresh connections in case of restart.
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(
                    total=options.timeout_s or QWEN3_ASR_REQUEST_TIMEOUT_S
                ),
                connector=aiohttp.TCPConnector(limit=0),
                trust_env=False,
            ) as shared_session:
                session = None if is_cold else shared_session
                if options.cache == "warm":
                    print(f"[conc={concurrency}] warm pass ...")
                    await benchmark.task.send(
                        loaded.samples,
                        loaded,
                        options,
                        benchmark=benchmark,
                        model=model,
                        concurrency=concurrency,
                        warmup=0,
                        session=session,
                    )
                else:
                    pass
                repeats: list[RepeatResult] = []
                for repeat in range(1, repeat_count + 1):
                    if is_cold:
                        await flush_or_restart()
                    else:
                        pass
                    if is_cold and warmup > 0:
                        # note (wilsonzheng0327): a cold run warms up on an input outside the measured set, so graphs compile while the caches stay empty for what is timed.
                        await benchmark.task.send(
                            [loaded.extra_sample] * warmup,
                            loaded,
                            options,
                            benchmark=benchmark,
                            model=model,
                            concurrency=concurrency,
                            warmup=0,
                            session=None,
                        )
                    else:
                        pass
                    result, repeat_records = await measure_repeat(
                        benchmark,
                        loaded,
                        options,
                        model=model,
                        concurrency=concurrency,
                        warmup=0 if is_cold else warmup,
                        repeat=repeat,
                        session=session,
                        output_dir=output_dir,
                    )
                    if options.fingerprint and not server_identity:
                        # note (wilsonzheng0327): read while the server is up; a managed one is stopped by the time results are summarized.
                        server_identity.update(
                            collect_server_identity(options.base_url)
                        )
                    else:
                        pass
                    repeats.append(result)
                    keep_records(repeat_records)
                    print(repeat_line(concurrency, result))
                    # note (wilsonzheng0327): loads is current after every repeat, so a run that stops early keeps what it finished.
                    load = aggregate_repeats(concurrency, repeats)
                    if repeat == 1:
                        loads.append(load)
                    else:
                        loads[-1] = load
                if options.profile_events:
                    print(f"[conc={concurrency}] profiled pass ...")
                    run_id = f"asrbench-c{concurrency}-{int(time.time())}"

                    async def profiled_pass() -> dict[str, JsonValue]:
                        result, _ = await measure_repeat(
                            benchmark,
                            loaded,
                            options,
                            model=model,
                            concurrency=concurrency,
                            warmup=0,
                            repeat=0,
                            session=session,
                        )
                        return result.model_dump(mode="json")

                    if is_cold:
                        await flush_or_restart(profiling=True)
                    else:
                        pass
                    load.profile = await run_profiled_pass(
                        run_id=run_id,
                        event_dir=os.path.join(options.profile_dir, run_id),
                        profile_urls=options.profile_urls or [options.base_url],
                        event_buffer_capacity=(
                            options.profile_event_buffer_capacity
                            if options.profile_event_buffer_capacity is not None
                            else event_buffer_capacity_for_samples(len(loaded.samples))
                        ),
                        run_pass=profiled_pass,
                        log_prefix=f"[conc={concurrency}]",
                    )
                else:
                    pass


def metric(value: float | None, digits: int, suffix: str = "") -> str:
    return "n/a" if value is None else f"{value:.{digits}f}{suffix}"


def repeat_line(concurrency: int, result: RepeatResult) -> str:
    latency = result.speed.latency_s or Distribution()
    rtf = result.speed.rtf or Distribution()
    error_rate, corpus_error = next(iter(result.accuracy.items()))
    line = (
        f"[conc={concurrency} rep={result.repeat}] wall={result.wall_s:.3f}s "
        f"thrpt={result.speed.throughput_rps:.3f}/s rtfx={metric(result.speed.rtfx, 3)} "
        f"lat_mean={metric(latency.mean, 3, 's')} lat_p95={metric(latency.p95, 3, 's')} "
        f"rtf_mean={metric(rtf.mean, 4)} "
    )
    if result.speed.first_output_s is not None:
        line += f"ttft_mean={metric(result.speed.first_output_s.mean, 4, 's')} "
    else:
        pass
    line += f"corpus_{error_rate}={metric(corpus_error, 4)} scored={result.scored}/{result.requests}"
    if result.workers:
        line += f"\n    routed per worker: {result.workers['per_worker_routed']}"
    else:
        pass
    return line


def print_table(loads: list[LoadResult]) -> None:
    def mean(load: LoadResult, name: str) -> float | None:
        return load.aggregate[name].mean if name in load.aggregate else None

    def peak(load: LoadResult, name: str) -> float | None:
        return load.aggregate[name].max if name in load.aggregate else None

    is_streamed = any("speed.first_output_s.mean" in load.aggregate for load in loads)
    error_rate = next(iter(loads[0].repeats[0].accuracy))
    header = (
        "| load | scored/requests | failed | rejected | wall(s) mean | req/s mean | req/s best | RTFx mean | "
        "lat mean(s) | lat p50(s) | lat p95(s) | RTF mean | RTF p95 | "
    )
    if is_streamed:
        header += "TTFT mean(s) | TTFT p95(s) | ITL mean(s) | "
    else:
        pass
    header += f"corpus {error_rate.upper()} | max {error_rate.upper()} |"
    print("\n" + header)
    print("|---:" * header.count("|", 1) + "|")
    for load in loads:
        row = (
            f"| {load.name or load.concurrency} | {load.scored}/{load.requests} | {load.failed} | {load.rejected} "
            f"| {metric(mean(load, 'wall_s'), 3)} "
            f"| {metric(mean(load, 'speed.throughput_rps'), 3)} "
            f"| {metric(peak(load, 'speed.throughput_rps'), 3)} "
            f"| {metric(mean(load, 'speed.rtfx'), 3)} "
            f"| {metric(mean(load, 'speed.latency_s.mean'), 3)} "
            f"| {metric(mean(load, 'speed.latency_s.p50'), 3)} "
            f"| {metric(mean(load, 'speed.latency_s.p95'), 3)} "
            f"| {metric(mean(load, 'speed.rtf.mean'), 4)} "
            f"| {metric(mean(load, 'speed.rtf.p95'), 4)} "
        )
        if is_streamed:
            row += (
                f"| {metric(mean(load, 'speed.first_output_s.mean'), 4)} "
                f"| {metric(mean(load, 'speed.first_output_s.p95'), 4)} "
                f"| {metric(mean(load, 'speed.inter_chunk_s.mean'), 4)} "
            )
        else:
            pass
        # note (wilsonzheng0327): the worst repeat of an error rate, and the mean of an accuracy.
        primary = mean if error_rate == "accuracy" else peak
        row += (
            f"| {metric(primary(load, f'accuracy.{error_rate}'), 4)} "
            f"| {metric(peak(load, 'accuracy.per_sample_max'), 4)} |"
        )
        print(row)


def summarize(
    benchmark: Benchmark,
    loaded: LoadedSamples,
    options: RunOptions,
    *,
    model: str,
    concurrencies: list[int],
    repeat_count: int,
    warmup: int | None,
    counts: InputCounts,
    input_sha256: str,
    loads: list[LoadResult],
    records: list[dict[str, JsonValue]],
    server_identity: dict[str, JsonValue],
) -> Results:
    """The results of what finished, with what was planned and where it ran."""
    provenance = collect_benchmark_provenance(
        model_id=model,
        model_revision=options.model_revision,
        dataset_id=loaded.dataset_id,
        dataset_revision=loaded.revision,
        launch_command=options.launch_command,
        server_config={"serve_config": options.serve_config, **options.server_info},
        evaluation_input_sha256=input_sha256,
    )
    if options.fingerprint:
        # note (wilsonzheng0327): the client fingerprint equals the server's only when both share one host and checkout.
        provenance["environment_fingerprint"] = {
            "client": collect_environment_fingerprint(model),
            "server": server_identity,
        }
    else:
        pass
    planned_fields = {
        "model": model,
        "language": loaded.language,
        "concurrency": concurrencies,
        "repeats": repeat_count,
        # note (wilsonzheng0327): None is one warmup request per concurrent slot, which differs by load.
        "warmup": (
            resolve_warmup(warmup, concurrencies[0])
            if len(concurrencies) == 1
            else warmup
        ),
        "temperature": (
            benchmark.temperature
            if options.temperature is None
            else options.temperature
        ),
        # note (wilsonzheng0327): what a request carried, the benchmark's own default included.
        "max_tokens": options.max_tokens or benchmark.max_tokens,
        "timeout_s": options.timeout_s or benchmark.timeout_s,
        "output_dir": None,
    }
    if isinstance(benchmark.task, LadderTask):
        planned_fields.update(
            benchmark.task.planned(
                benchmark, options, model=model, concurrencies=concurrencies
            )
        )
    else:
        pass
    planned = dataclasses.replace(options, **planned_fields)
    finished = sum(len(load.repeats) for load in loads)
    return Results(
        benchmark=benchmark.id,
        provenance=provenance,
        options=dataclasses.asdict(planned),
        inputs=counts,
        partial=finished < len(concurrencies) * repeat_count,
        loads=loads,
        requests=records,
    )


def run(benchmark_id: str, options: RunOptions) -> Results:
    """Run a registered benchmark and write results.json and requests.jsonl."""
    benchmark = BENCHMARKS[benchmark_id]
    address = urlsplit(options.base_url)
    if address.scheme != "http" or address.hostname is None or address.port is None:
        raise ValueError(
            f"--base-url must be http://host:port, got {options.base_url!r}"
        )
    else:
        refuse_unaccepted_options(benchmark, options)
        benchmark.task.check(benchmark, options)
    # note (wilsonzheng0327): the server is asked for its model before a dataset of several gigabytes loads.
    model = served_model(options)
    loaded = benchmark.task.load(benchmark, options)
    # note (wilsonzheng0327): None under cold without --warmup, which warms up with one copy per concurrent request.
    warmup = (
        options.warmup
        if options.warmup is not None or options.cache == "cold"
        else benchmark.warmup
    )
    if not loaded.samples:
        raise RuntimeError(f"No samples loaded for {benchmark_id}")
    elif options.cache == "cold" and warmup != 0 and loaded.extra_sample is None:
        raise ValueError(
            "a cold run warms up on a clip the timed pass never sends: set --max-samples to leave one in the dataset, or --warmup 0"
        )
    else:
        pass
    # note (wilsonzheng0327): a ladder task plans and measures its own loads; every other task gets one timed pass per concurrency from measure_loads.
    if isinstance(benchmark.task, LadderTask):
        concurrencies = benchmark.task.concurrencies(benchmark, options, model=model)
        ladder = benchmark.task.measure_loads
    else:
        concurrencies = options.concurrency or list(benchmark.concurrency)
        ladder = measure_loads
    repeat_count = options.repeats or benchmark.repeats
    output_dir = options.output_dir or Path("results") / benchmark_id / time.strftime(
        "%Y%m%d-%H%M%S"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / RAW_OUTPUTS_FILE).unlink(missing_ok=True)
    counts = InputCounts(sent=len(loaded.samples), unique=loaded.unique_count)
    print(
        f"{benchmark_id}: {counts.sent} requests per pass over {counts.unique} distinct inputs "
        f"({loaded.dataset_id}), inputs={options.inputs or 'every row'} cache={options.cache}, against {options.base_url} ({model})"
    )
    if counts.unique < counts.sent:
        logger.warning(
            f"{counts.sent - counts.unique} requests repeat an input already sent"
            + (
                "; --inputs unique sends each once"
                if "inputs" in benchmark.task.accepts
                else ""
            )
        )
    else:
        pass
    input_sha256 = benchmark.task.input_sha256(benchmark, loaded)

    loads: list[LoadResult] = []
    records: list[dict[str, JsonValue]] = []
    server_identity: dict[str, JsonValue] = {}

    async def measure() -> None:
        is_one_server = options.serve_config is not None and options.cache != "cold"
        with (
            managed_server(
                options,
                model,
                output_dir,
                slots=server_slots(benchmark, concurrencies),
            )
            if is_one_server
            else nullcontext()
        ):
            await ladder(
                benchmark,
                loaded,
                options,
                model=model,
                output_dir=output_dir,
                loads=loads,
                keep_records=keep_records,
                server_identity=server_identity,
            )

    with open(output_dir / REQUESTS_FILE, "w", encoding="utf-8") as requests_file:

        def keep_records(repeat_records: list[dict[str, JsonValue]]) -> None:
            records.extend(repeat_records)
            append_request_records(requests_file, repeat_records)

        try:
            asyncio.run(measure())
        finally:
            # note (wilsonzheng0327): a run that is interrupted or fails still writes every repeat it finished, marked partial.
            # note (wilsonzheng0327): a speech pass has no accuracy until score rates it, and prints its own line per pass.
            if loads and loads[0].repeats[0].accuracy:
                print_table(loads)
            else:
                pass
            if loads:
                results = summarize(
                    benchmark,
                    loaded,
                    options,
                    model=model,
                    concurrencies=concurrencies,
                    repeat_count=repeat_count,
                    warmup=warmup,
                    counts=counts,
                    input_sha256=input_sha256,
                    loads=loads,
                    records=records,
                    server_identity=server_identity,
                )
                write_results(results, output_dir)
                print(
                    f"\nWrote {'partial ' if results.partial else ''}results to {output_dir.resolve()}"
                )
            else:
                pass
    return results

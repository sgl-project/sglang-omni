# SPDX-License-Identifier: Apache-2.0
"""Step 1: record overlap and clean sessions (v1.5) and one session per sample
(v1.0) against the model server, then export fixed-window scoring audio."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from benchmarks.duplex.fdb.common import (
    ENGINE_FILE,
    REPO_ROOT,
    V10_DIR,
    Settings,
    follow_log,
    log,
    log_tail,
    run_command,
    visible_devices,
)
from benchmarks.duplex.fdb.selection import (
    SampleSelection,
    both_left_out_error,
    check_matches_other_repeats,
    describe,
    ids_text,
    leave_out_hint,
    select_samples,
    select_v10_samples,
)
from benchmarks.duplex.fdb.servers import (
    max_sessions_override,
    model_server,
    server_gpu_count_override,
)
from benchmarks.duplex.run_artifacts import accounting, load_run
from benchmarks.duplex.v10_dataset import SUBSETS as V10_SUBSETS

PROGRESS_INTERVAL_S = 60
WARMUP_DIR = "warmup"


def record_command(
    settings: Settings, module: str, dataset: Path, revision_file: Path, timeout_s: str
) -> list[str]:
    """One recorder command shared by every shard, without output or samples."""
    server_revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    engine = settings.engine
    turn_detection_arguments = (
        []
        if engine.turn_detection is None
        else ["--turn-detection", engine.turn_detection]
    )
    revision_arguments = (
        []
        if settings.model_revision is None
        else ["--model-revision", settings.model_revision]
    )
    return [
        sys.executable,
        "-m",
        module,
        "record",
        "--profile",
        engine.record_profile,
        *turn_detection_arguments,
        "--dataset-root",
        str(dataset),
        "--dataset-revision",
        revision_file.read_text().strip(),
        "--url",
        settings.realtime_url,
        "--model",
        engine.model_id,
        *revision_arguments,
        "--server-revision",
        server_revision,
        "--timeout",
        timeout_s,
    ]


def v15_record_command(settings: Settings) -> list[str]:
    return record_command(
        settings,
        "benchmarks.eval.benchmark_duplex_v15",
        settings.dataset,
        settings.dataset_revision_file,
        settings.session_timeout_s,
    )


def v10_record_command(settings: Settings) -> list[str]:
    return record_command(
        settings,
        "benchmarks.eval.benchmark_duplex_v10",
        settings.dataset_v10,
        settings.dataset_v10_revision_file,
        settings.v10_session_timeout_s,
    )


def run_shards(
    base_commands: list[list[str]],
    root: Path,
    sample_ids: list[str],
    sessions_per_sample: int,
    num_shards: int,
) -> tuple[list[Path], int]:
    """Run num_shards recorders in parallel under root/recording, shard i on model
    server i mod the server count; returns the shard directories and how many
    shards had a session that did not pass."""
    session_count = sessions_per_sample * len(sample_ids)
    shards = [
        (
            root / "recording" / f"shard-{index}",
            sample_ids[index::num_shards],
        )
        for index in range(num_shards)
    ]
    shards = [(shard_dir, shard_ids) for shard_dir, shard_ids in shards if shard_ids]
    with ExitStack() as stack:
        processes = []
        for index, (shard_dir, shard_ids) in enumerate(shards):
            shard_log_path = root / "logs" / f"record-{shard_dir.name}.log"
            shard_log = stack.enter_context(shard_log_path.open("w"))
            stack.enter_context(follow_log(shard_log_path))
            sample_arguments = [
                argument
                for sample_id in shard_ids
                for argument in ("--sample-id", sample_id)
            ]
            processes.append(
                subprocess.Popen(
                    [
                        *base_commands[index % len(base_commands)],
                        "--output",
                        str(shard_dir),
                        *sample_arguments,
                    ],
                    cwd=REPO_ROOT,
                    stdout=shard_log,
                    stderr=subprocess.STDOUT,
                )
            )
        pending = list(processes)
        while pending:
            try:
                pending[0].wait(timeout=PROGRESS_INTERVAL_S)
            except subprocess.TimeoutExpired:
                finished = len(list((root / "recording").rglob("report.json")))
                log(
                    f"   {time.strftime('%H:%M:%S')} finished sessions: {finished} / {session_count}"
                )
            pending = [process for process in pending if process.poll() is None]
    return [shard_dir for shard_dir, _ in shards], sum(
        process.returncode != 0 for process in processes
    )


def record_shards(
    base_commands: list[list[str]],
    root: Path,
    sample_ids: list[str],
    sessions_per_sample: int,
    num_shards: int,
) -> list[Path]:
    """Record the scored sessions; returns the shard directories."""
    shard_dirs, failed_shards = run_shards(
        base_commands, root, sample_ids, sessions_per_sample, num_shards
    )
    if failed_shards:
        log(
            f"WARNING: {failed_shards} shard(s) had non-passing sessions; they stay in the denominator."
        )
    else:
        pass
    return shard_dirs


def warm_up(
    base_commands: list[list[str]],
    repeat_dir: Path,
    sample_id: str,
    sessions_per_sample: int,
    num_shards: int,
) -> None:
    """Record sample_id once in every shard under repeat_dir/warmup before the
    scored sessions; nothing scores these sessions."""
    # note (jeffro): the first sessions on a fresh server pay its first-use
    # costs, and with every shard starting at once some H100 runs first spoke
    # seconds late, after the overlap they were meant to test had ended. One
    # session per shard reproduces the scored run's concurrency, and like
    # BenchmarkRunner's warmup it repeats one sample, the first selected.
    root = repeat_dir / WARMUP_DIR
    (root / "logs").mkdir(parents=True)
    log(
        f"== Warming up with {sample_id} in {num_shards} shard(s), "
        f"{sessions_per_sample * num_shards} unscored session(s) -> {root}"
    )
    _, failed_shards = run_shards(
        base_commands, root, [sample_id] * num_shards, sessions_per_sample, num_shards
    )
    if failed_shards:
        log(
            f"WARNING: {failed_shards} warmup shard(s) had non-passing sessions; "
            f"see {root / 'logs'}. The scored recording follows."
        )
    else:
        pass


def print_variant_status(root: Path, shard_dir: Path) -> None:
    log(f"-- {shard_dir.name}: variant status")
    if not (shard_dir / "run.json").is_file():
        log(log_tail(root / "logs" / f"record-{shard_dir.name}.log"))
        return
    else:
        pass
    manifest, run, _ = load_run(shard_dir)
    log(json.dumps(accounting(manifest, run)["variant_status"]))


def export_reference_audio(
    settings: Settings, repeat_dir: Path, shard_dirs: list[Path], sample_ids: list[str]
) -> None:
    log("== Exporting fixed-window scoring audio")
    command = [
        sys.executable,
        "-m",
        "benchmarks.eval.benchmark_duplex_reference",
        "export",
        "--engine",
        settings.engine.name,
        "--trace-format",
        settings.engine.trace_format.value,
        "--dataset-root",
        str(settings.dataset),
        "--out",
        str(repeat_dir / "reference-audio"),
    ]
    for shard_dir in shard_dirs:
        command += ["--run", str(shard_dir)]
    for sample_id in sample_ids:
        command += ["--only", sample_id]
    if not run_command(command):
        raise SystemExit("ERROR: export failed; see the message above.")
    else:
        pass


def export_v10_reference(
    settings: Settings, v10_dir: Path, shard_dirs: list[Path]
) -> None:
    log("== Exporting v1.0 fixed-window scoring audio")
    command = [
        sys.executable,
        "-m",
        "benchmarks.eval.benchmark_duplex_v10",
        "reference-export",
        "--dataset-root",
        str(settings.dataset_v10),
        "--out",
        str(v10_dir / "reference"),
        "--trace-format",
        settings.engine.trace_format.value,
    ]
    for shard_dir in shard_dirs:
        command += ["--run", str(shard_dir)]
    if not run_command(command):
        raise SystemExit("ERROR: v1.0 export failed; see the message above.")
    else:
        pass


def generate(
    settings: Settings,
    repeat: int,
    selection: SampleSelection,
    v10_selection: SampleSelection,
    num_shards: int,
    gpus: tuple[str, ...],
    *,
    should_warm_up: bool = True,
) -> None:
    replicas = [settings.on_gpu(gpu) for gpu in gpus]
    max_sessions = max_sessions_override(settings.engine.max_sessions)
    server_gpu_count = server_gpu_count_override(settings.engine.server_gpu_count)
    if server_gpu_count > 1 and len(gpus) > 1:
        raise SystemExit(
            f"ERROR: ENGINE={settings.engine.name} runs one server on every visible "
            "GPU; leave out --gpus and raise --num-shards for parallel sessions."
        )
    elif num_shards < len(gpus):
        raise SystemExit(
            f"ERROR: --num-shards {num_shards} leaves model servers idle; "
            f"use at least one shard per GPU in --gpus ({len(gpus)})."
        )
    elif math.ceil(num_shards / len(gpus)) > max_sessions:
        raise SystemExit(
            f"ERROR: --num-shards {num_shards} over {len(gpus)} GPU(s) exceeds the "
            f"model server's max_sessions {max_sessions}; it rejects extra "
            "connections with HTTP 503."
        )
    elif "CUDA_VISIBLE_DEVICES" in os.environ and not set(gpus) <= set(
        visible_devices()
    ):
        raise SystemExit(
            f"ERROR: --gpus {','.join(gpus)} reaches outside "
            f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}; list only "
            "visible GPUs."
        )
    elif len({replica.server_port for replica in replicas}) < len(replicas):
        raise SystemExit(
            "ERROR: SERVER_PORT gives every model server the same port; unset it "
            "so each GPU in --gpus derives its own."
        )
    else:
        pass
    repeat_dir = settings.repeat_dir(repeat)
    v10_dir = repeat_dir / V10_DIR
    if (repeat_dir / "recording").exists() or (v10_dir / "recording").exists():
        raise SystemExit(
            f"ERROR: {repeat_dir} already holds a recording. "
            f"Use a new --repeat, or delete {repeat_dir} to redo it."
        )
    elif v10_dir.exists():
        # note (luojiaxuan): without a recording, a v10/ directory is the marker
        # of an attempt that stopped before the server came up; this attempt's
        # own selection decides whether the repeat has a v1.0 half.
        shutil.rmtree(v10_dir)
    else:
        pass
    if (repeat_dir / WARMUP_DIR).exists():
        # note (jeffro): no recording follows a warmup that is still here, and
        # this attempt warms its own server up again.
        shutil.rmtree(repeat_dir / WARMUP_DIR)
    else:
        pass
    sample_ids = select_samples(settings.dataset, selection)
    v10_sample_ids = select_v10_samples(settings.dataset_v10, v10_selection)
    if not sample_ids and not v10_sample_ids:
        raise both_left_out_error()
    else:
        pass
    v10_hint = leave_out_hint(v10_selection)
    check_matches_other_repeats(repeat_dir, sample_ids, v10_sample_ids, v10_hint)
    if v10_sample_ids and not settings.dataset_v10_revision_file.is_file():
        raise SystemExit(
            f"ERROR: {settings.dataset_v10_revision_file} is missing. Run "
            f"`python -m benchmarks.duplex.fdb setup` again, or {v10_hint}."
        )
    else:
        pass
    # note (luojiaxuan): both recorder commands read pinned inputs; resolving
    # them here fails before a single session is recorded.
    record = [v15_record_command(replica) for replica in replicas] if sample_ids else []
    v10_record = (
        [v10_record_command(replica) for replica in replicas] if v10_sample_ids else []
    )
    (repeat_dir / "logs").mkdir(parents=True, exist_ok=True)
    (settings.run_root / ENGINE_FILE).write_text(f"{settings.engine.name}\n")
    (repeat_dir / "sample-ids.txt").write_text(ids_text(sample_ids))
    if sample_ids:
        log(f"== Selected {len(sample_ids)} v1.5 pairs: {describe(sample_ids)}")
    else:
        log("== v1.5 left out")
    if v10_sample_ids:
        (v10_dir / "logs").mkdir(parents=True, exist_ok=True)
        (v10_dir / "sample-ids.txt").write_text(ids_text(v10_sample_ids))
        log(
            f"== Selected {len(v10_sample_ids)} v1.0 samples: "
            f"{describe(v10_sample_ids, V10_SUBSETS)}"
        )
    else:
        pass
    with ExitStack() as stack:
        servers = [
            stack.enter_context(
                model_server(
                    replica, repeat_dir / "logs" / f"model-server-gpu{replica.gpu}.log"
                )
            )
            for replica in replicas
        ]
        if not should_warm_up:
            log("== Warmup skipped")
        elif sample_ids:
            warm_up(record, repeat_dir, sample_ids[0], 2, num_shards)
        else:
            warm_up(v10_record, repeat_dir, v10_sample_ids[0], 1, num_shards)
        shard_dirs = []
        if sample_ids:
            (repeat_dir / "recording").mkdir()
            log(
                f"== Recording {len(sample_ids)} v1.5 pairs "
                f"({2 * len(sample_ids)} sessions) in {num_shards} shard(s) "
                f"on {len(gpus)} GPU(s) "
                f"-> {repeat_dir}"
            )
            shard_dirs = record_shards(record, repeat_dir, sample_ids, 2, num_shards)
        else:
            pass
        v10_shard_dirs = []
        if v10_sample_ids:
            (v10_dir / "recording").mkdir()
            log(
                f"== Recording {len(v10_sample_ids)} v1.0 samples (one session each) "
                f"in {num_shards} shard(s) on {len(gpus)} GPU(s) -> {v10_dir}"
            )
            v10_shard_dirs = record_shards(
                v10_record, v10_dir, v10_sample_ids, 1, num_shards
            )
        else:
            pass
        for server in servers:
            server.ensure_alive("during the recordings")
    for shard_dir in shard_dirs:
        print_variant_status(repeat_dir, shard_dir)
    if shard_dirs:
        export_reference_audio(settings, repeat_dir, shard_dirs, sample_ids)
    else:
        pass
    for shard_dir in v10_shard_dirs:
        print_variant_status(v10_dir, shard_dir)
    if v10_shard_dirs:
        export_v10_reference(settings, v10_dir, v10_shard_dirs)
    else:
        pass
    log(f"Step 1 done: {repeat_dir}")

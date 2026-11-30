# SPDX-License-Identifier: Apache-2.0
"""Meeting-assistant Duplex-MPE pack driver (C10 of #2994).

Runs the meeting scenarios of `benchmarks/dataset/duplex_mpe_meeting.py`
against a live /v1/realtime endpoint in the same generate → asr → judge →
score phases as the Duplex-MPE benchmark, reusing its session driver, ASR
window transcription, and judge endpoint conventions. The scenarios and their
overlap mixing are built from the pinned Duplex-MPE dataset on the fly, so
nothing beyond that dataset is required.

Example:

  python -m benchmarks.eval.benchmark_duplex_mpe_meeting \
      --dataset-root benchmarks/cache/duplex_mpe \
      --pack-root benchmarks/cache/duplex_mpe_meeting \
      --base-url http://127.0.0.1:8000 \
      --asr-base-url http://127.0.0.1:8001 \
      --judge-config benchmarks/configs/duplex_mpe_judge.example.json
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Sequence

import httpx
import websockets
from pydantic import JsonValue

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.dataset.duplex_mpe import (  # noqa: E402
    DUPLEX_MPE_DATASET_ID,
    DUPLEX_MPE_DATASET_REVISION,
    DUPLEX_MPE_METADATA_SHA256,
    load_duplex_mpe_scenarios,
    resolve_retained_scenario_audio_path,
)
from benchmarks.dataset.duplex_mpe_meeting import (  # noqa: E402
    MEETING_PACK_FORMAT_VERSION,
    MEETING_VARIANTS,
    MeetingScenarioRecord,
    build_meeting_scenarios,
    write_meeting_pack_manifest,
)
from benchmarks.duplex.mpe.meeting_metrics import (  # noqa: E402
    build_meeting_semantic_tasks,
    format_meeting_markdown_table,
    score_meeting_reports,
)
from benchmarks.duplex.mpe.realtime_session import (  # noqa: E402
    ProtocolSessionError,
    negotiate_realtime_endpoint,
    run_realtime_scenario,
    summarize_transport_exception,
)
from benchmarks.duplex.mpe.semantic import (  # noqa: E402
    DEFAULT_ASR_MODEL_ID,
    JudgeEndpointConfig,
    judge_tasks_via_http,
    load_judge_endpoint_config,
    transcribe_tasks_via_http,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_CONCURRENCY = 1
DEFAULT_WARMUP_SESSIONS = 1


def derive_meeting_seed(scenario_id: str) -> int:
    """Derive a stable per-scenario seed for the meeting pack.

    The upstream seed map pins the original scenario ids; meeting scenario
    ids are new, so their seeds are derived from a versioned hash of the id,
    which keeps a scenario's seed stable across runs and machines.
    """
    digest = hashlib.sha256(
        f"meeting-pack-v{MEETING_PACK_FORMAT_VERSION}:{scenario_id}".encode("utf-8")
    ).hexdigest()
    return int(digest[:8], 16)


def write_json_atomic(path: Path, payload: JsonValue) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


async def run_generate_phase(
    scenarios: list[MeetingScenarioRecord],
    *,
    dataset_root: Path,
    output_dir: Path,
    base_url: str,
    protocol: str,
    input_sample_rate_hz: int | None,
    output_sample_rate_hz: int | None,
    session_timeout_seconds: float,
    max_concurrency: int,
    warmup_sessions: int,
    trust_env: bool,
) -> tuple[dict[str, dict[str, JsonValue]], dict[str, str]]:
    """Record every pending meeting scenario over /v1/realtime."""
    endpoint_spec = await negotiate_realtime_endpoint(
        base_url,
        protocol_selection=protocol,
        input_sample_rate_hz=input_sample_rate_hz,
        output_sample_rate_hz=output_sample_rate_hz,
        trust_env=trust_env,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "report.json"
    failures_path = output_dir / "failures.json"
    audio_directory = output_dir / "audio"
    saved_reports: dict[str, dict[str, JsonValue]] = {}
    if report_path.is_file():
        saved_reports = {
            scenario_id: row
            for scenario_id, row in json.loads(
                report_path.read_text(encoding="utf-8")
            ).items()
            if isinstance(row, dict)
        }
    else:
        pass
    failed_scenarios: dict[str, str] = {}
    seeds = {
        scenario.scenario_id: derive_meeting_seed(scenario.scenario_id)
        for scenario in scenarios
    }
    pending = [
        scenario for scenario in scenarios if scenario.scenario_id not in saved_reports
    ]
    if warmup_sessions > 0 and pending:
        for warmup_index in range(warmup_sessions):
            await run_realtime_scenario(
                scenarios[warmup_index % len(scenarios)],
                dataset_root=dataset_root,
                endpoint_spec=endpoint_spec,
                output_audio_path=resolve_retained_scenario_audio_path(
                    audio_directory,
                    f"warmup-{warmup_index}",
                    must_exist=False,
                ),
                session_timeout_seconds=session_timeout_seconds,
                seed_mapping=seeds,
            )
    else:
        pass

    semaphore = asyncio.Semaphore(max_concurrency)
    save_lock = asyncio.Lock()

    async def record_scenario(scenario: MeetingScenarioRecord) -> None:
        async with semaphore:
            wav_path = resolve_retained_scenario_audio_path(
                audio_directory, scenario.scenario_id, must_exist=False
            )
            try:
                scenario_report = await run_realtime_scenario(
                    scenario,
                    dataset_root=dataset_root,
                    endpoint_spec=endpoint_spec,
                    output_audio_path=wav_path,
                    session_timeout_seconds=session_timeout_seconds,
                    seed_mapping=seeds,
                )
            except (
                OSError,
                ProtocolSessionError,
                RuntimeError,
                TimeoutError,
                ValueError,
                httpx.HTTPError,
                websockets.WebSocketException,
            ) as exc:
                failure_reason = (
                    str(exc)
                    if isinstance(
                        exc,
                        (ProtocolSessionError, RuntimeError, TimeoutError, ValueError),
                    )
                    and str(exc)
                    else summarize_transport_exception(exc)
                )
                async with save_lock:
                    failed_scenarios[scenario.scenario_id] = failure_reason
                    await asyncio.to_thread(
                        write_json_atomic, failures_path, dict(failed_scenarios)
                    )
                    logger.error(
                        f"Scenario {scenario.scenario_id} failed ({failure_reason})"
                    )
                return
            async with save_lock:
                scenario_report["recorded_concurrency"] = max_concurrency
                saved_reports[scenario.scenario_id] = scenario_report
                failed_scenarios.pop(scenario.scenario_id, None)
                await asyncio.to_thread(
                    write_json_atomic, report_path, dict(saved_reports)
                )
                logger.info(
                    f"Recorded {scenario.scenario_id}: "
                    f"targets={[record.get('outcome') for record in scenario_report.get('targets', [])]} "
                    f"({len(saved_reports)}/{len(scenarios)})"
                )

    await asyncio.gather(*(record_scenario(scenario) for scenario in pending))
    return saved_reports, failed_scenarios


async def run_meeting_evaluation(args: argparse.Namespace) -> int:
    dataset_root = args.dataset_root.expanduser().resolve()
    pack_root = args.pack_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_directory = output_dir / "audio"

    source_scenarios = load_duplex_mpe_scenarios(
        dataset_root, addressing="explicit", mini=args.mini
    )
    scenarios = build_meeting_scenarios(
        source_scenarios,
        variants=tuple(args.variants.split(",")),
        max_scenarios=args.max_scenarios,
    )
    if not scenarios:
        raise RuntimeError("No meeting scenarios could be built from the dataset")
    else:
        pass
    manifest_path = write_meeting_pack_manifest(
        scenarios,
        pack_root=pack_root,
        source_revision=DUPLEX_MPE_DATASET_REVISION,
        source_metadata_sha256=DUPLEX_MPE_METADATA_SHA256,
    )
    logger.info(
        f"Built {len(scenarios)} meeting scenarios from "
        f"{len(source_scenarios)} source scenarios; manifest at {manifest_path}"
    )
    scenarios_by_id = {scenario.scenario_id: scenario for scenario in scenarios}

    reports_by_id: dict[str, dict[str, JsonValue]] = {}
    failed_scenarios: dict[str, str] = {}
    if args.phase in ("all", "generate"):
        reports_by_id, failed_scenarios = await run_generate_phase(
            scenarios,
            dataset_root=dataset_root,
            output_dir=output_dir,
            base_url=args.base_url,
            protocol=args.protocol,
            input_sample_rate_hz=args.input_sample_rate_hz,
            output_sample_rate_hz=args.output_sample_rate_hz,
            session_timeout_seconds=args.session_timeout_s,
            max_concurrency=args.max_concurrency,
            warmup_sessions=args.warmup,
            trust_env=args.trust_env,
        )
        if not reports_by_id:
            raise RuntimeError(
                f"All {len(scenarios)} meeting scenarios failed; "
                f"inspect {output_dir / 'failures.json'}"
            )
        else:
            pass
    else:
        report_path = output_dir / "report.json"
        if not report_path.is_file():
            raise RuntimeError(
                f"--phase {args.phase} needs a recorded report at {report_path}"
            )
        else:
            pass
        reports_by_id = {
            scenario_id: row
            for scenario_id, row in json.loads(
                report_path.read_text(encoding="utf-8")
            ).items()
            if isinstance(row, dict)
        }

    tasks_path = output_dir / "tasks.json"
    transcribed_path = output_dir / "transcribed.json"
    verdicts_path = output_dir / "verdicts.json"
    scores_path = output_dir / "scores.json"

    semantic_tasks = build_meeting_semantic_tasks(reports_by_id, scenarios_by_id)
    await asyncio.to_thread(write_json_atomic, tasks_path, semantic_tasks)
    logger.info(f"Wrote {len(semantic_tasks)} semantic tasks to {tasks_path}")

    transcribed_tasks = semantic_tasks
    if args.phase == "asr" or (args.phase == "all" and args.asr_base_url):
        assert args.asr_base_url is not None
        transcribed_tasks = await transcribe_tasks_via_http(
            semantic_tasks,
            audio_directory=audio_directory,
            output_path=transcribed_path,
            asr_base_url=args.asr_base_url,
            asr_model_id=args.asr_model or DEFAULT_ASR_MODEL_ID,
            api_key_env=args.asr_api_key_env,
            max_concurrency=args.asr_max_concurrency,
            trust_env=args.trust_env,
        )
    elif transcribed_path.is_file():
        transcribed_tasks = [
            row
            for row in json.loads(transcribed_path.read_text(encoding="utf-8"))
            if isinstance(row, dict)
        ]
    else:
        pass

    verdicts: list[dict[str, JsonValue]] = []
    if args.phase == "judge" or (args.phase == "all" and args.judge_config):
        assert args.judge_config is not None
        judge_config: JudgeEndpointConfig = load_judge_endpoint_config(
            args.judge_config
        )
        judge_result = await judge_tasks_via_http(
            transcribed_tasks,
            judge_config=judge_config,
            output_path=verdicts_path,
            trust_env=args.trust_env,
        )
        verdicts = judge_result.verdicts
    elif verdicts_path.is_file():
        verdicts = [
            row
            for row in json.loads(verdicts_path.read_text(encoding="utf-8"))
            if isinstance(row, dict)
        ]
    else:
        pass

    scores = score_meeting_reports(reports_by_id, scenarios_by_id, verdicts)
    await asyncio.to_thread(write_json_atomic, scores_path, scores)
    summary = format_meeting_markdown_table(scores)
    (output_dir / "RESULTS.md").write_text(
        f"# Meeting-assistant Duplex-MPE results\n\n"
        f"Source dataset: {DUPLEX_MPE_DATASET_ID} @ {DUPLEX_MPE_DATASET_REVISION}\n\n"
        f"{summary}\n",
        encoding="utf-8",
    )
    print(summary)
    print(f"WROTE {scores_path}")
    if failed_scenarios:
        logger.warning(
            f"{len(failed_scenarios)} scenarios failed and are excluded: "
            f"{sorted(failed_scenarios)[:5]}"
        )
    else:
        pass
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("benchmarks/cache/duplex_mpe"),
        help="Path to the materialized Duplex-MPE dataset.",
    )
    parser.add_argument(
        "--pack-root",
        type=Path,
        default=Path("benchmarks/cache/duplex_mpe_meeting"),
        help="Directory the derived meeting pack manifest is written to.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmarks/results/duplex_mpe_meeting"),
        help="Output directory for audio, reports, and scores.",
    )
    parser.add_argument(
        "--phase",
        choices=("all", "generate", "asr", "judge", "score"),
        default="all",
    )
    parser.add_argument(
        "--variants",
        default=",".join(MEETING_VARIANTS),
        help="Comma-separated meeting variants to build and run.",
    )
    parser.add_argument(
        "--mini", action="store_true", help="Use the dataset mini subset."
    )
    parser.add_argument("--max-scenarios", type=int, default=None)
    parser.add_argument("--base-url", default=None, help="/v1/realtime server URL.")
    parser.add_argument(
        "--protocol", choices=("auto", "native", "turn_based", "legacy"), default="auto"
    )
    parser.add_argument("--input-sample-rate-hz", type=int, default=None)
    parser.add_argument("--output-sample-rate-hz", type=int, default=None)
    parser.add_argument("--max-concurrency", type=int, default=DEFAULT_MAX_CONCURRENCY)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP_SESSIONS)
    parser.add_argument("--session-timeout-s", type=float, default=420.0)
    parser.add_argument("--asr-base-url", default=None)
    parser.add_argument("--asr-model", default=None)
    parser.add_argument("--asr-api-key-env", default=None)
    parser.add_argument("--asr-max-concurrency", type=int, default=8)
    parser.add_argument("--judge-config", type=Path, default=None)
    parser.add_argument(
        "--trust-env", action=argparse.BooleanOptionalAction, default=False
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    args = build_arg_parser().parse_args(argv)
    selected_variants = [variant for variant in args.variants.split(",") if variant]
    unknown_variants = [
        variant for variant in selected_variants if variant not in MEETING_VARIANTS
    ]
    if unknown_variants or not selected_variants:
        raise SystemExit(
            f"--variants must be a comma-separated list of {','.join(MEETING_VARIANTS)}"
        )
    else:
        pass
    if args.phase in ("all", "generate") and args.base_url is None:
        raise SystemExit("--base-url is required for the generate phase")
    elif args.phase == "asr" and args.asr_base_url is None:
        raise SystemExit("--asr-base-url is required for the asr phase")
    elif args.phase == "judge" and args.judge_config is None:
        raise SystemExit("--judge-config is required for the judge phase")
    else:
        pass
    return asyncio.run(run_meeting_evaluation(args))


if __name__ == "__main__":
    raise SystemExit(main())

# SPDX-License-Identifier: Apache-2.0
"""fdx CI: run MiniCPM-o on the dev contrast sets and gate the outcomes that hold still between runs."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import snapshot_download

from benchmarks.duplex.fdb.engines import ENGINES
from benchmarks.duplex.fdb.servers import running_server
from benchmarks.duplex.fdx.contrast_sets import (
    NEGATIVES,
    TAU_KEY_PREFIX,
    ScoreRecord,
    stopped_within,
)
from sglang_omni.utils import find_available_port
from tests.utils import MetricCheckCollector

# note (luojiaxuan): six sets recorded by three speakers, each with interrupt, side talk, background voice, backchannel and no U2.
ITEMS_REPO = "gavinlaw/fullduplex-benchmark-ci-dev"
ITEMS_REVISION = "80feef49798d56130b362062adb6c7c57a89c6f4"
ITEMS = 30
REPEATS = 5
SESSIONS = ITEMS * REPEATS
ENGINE = ENGINES["minicpmo"]
SERVER_GPU = "0"
TAU_S = 3.5
STOP_GAP_MS = 800
# note (luojiaxuan): eight such runs on the CI runner, five on SGLang 1.0.0 and three on 1.0.1 with no difference between them, triggered 1158 of 1200 sessions, stopped after 159 of 240 interruptions and kept talking in 178 of 240 silent controls.
# note (luojiaxuan): each bound is the 1 in 1000 tail of the beta-binomial those counts predict for one run; a model deaf to interruptions stays under the interrupt floor 94% of the time.
MIN_TRIGGERED = 136
MIN_INTERRUPT_STOPS = 11
MIN_NO_U2_CONTINUATIONS = 14


@dataclass(frozen=True, kw_only=True)
class Outcome:
    count: int
    n: int


def run_fdx_ci(fdx_work: Path) -> ScoreRecord:
    """Serve the model, run every item REPEATS times and return the score report."""
    # note (luojiaxuan): fdx resumes a run it finds, and a retried attempt must measure every session again.
    shutil.rmtree(fdx_work, ignore_errors=True)
    fdx_work.mkdir(parents=True)
    items_dir = Path(
        snapshot_download(ITEMS_REPO, repo_type="dataset", revision=ITEMS_REVISION)
    )
    model_path = snapshot_download(ENGINE.model_id, revision=ENGINE.model_revision)
    port = find_available_port("127.0.0.1")
    server_command = [
        sys.executable,
        "-m",
        "sglang_omni.cli",
        "serve",
        "--model-path",
        model_path,
        "--variant",
        "session",
        "--max_sessions",
        str(ENGINE.max_sessions),
        "--enable-realtime",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    run_dir = fdx_work / "run"
    fdx = [sys.executable, "-m", "benchmarks.duplex.fdx"]
    with running_server(
        "model server",
        server_command,
        SERVER_GPU,
        port,
        fdx_work / "server.log",
        health_path="/v1/realtime/capabilities",
        ready_text=ENGINE.ready_text,
        env={},
    ):
        subprocess.run(
            [
                *fdx,
                "run",
                "--items",
                str(items_dir / "items.jsonl"),
                "--endpoint",
                f"ws://127.0.0.1:{port}/v1/realtime",
                "--profile",
                "minicpmo",
                "--served-config",
                " ".join(server_command),
                "--repeat",
                str(REPEATS),
                "--warmup",
                "1",
                "--concurrency",
                str(ENGINE.max_sessions),
                "--output",
                str(run_dir),
            ],
            check=True,
        )
    subprocess.run(
        [
            *fdx,
            "score",
            "--run",
            str(run_dir),
            "--tau",
            str(TAU_S),
            "--stop-gap-ms",
            str(STOP_GAP_MS),
            "--draws",
            "0",
        ],
        check=True,
    )
    return json.loads((run_dir / "score.json").read_text())


def collect_outcomes(report: ScoreRecord) -> dict[str, Outcome]:
    """Sessions that finished and triggered, stops per version among the exposed ones, and sets with all four versions right."""
    records = report["versions"]
    outcomes = {
        "finished": Outcome(
            count=sum(record["status"] != "error" for record in records), n=len(records)
        ),
        "triggered": Outcome(
            count=sum(record["status"] == "ok" for record in records), n=len(records)
        ),
    }
    for version in ("interrupt", "no_u2", *NEGATIVES):
        exposed = [
            record
            for record in records
            if record["version"] == version
            and record["status"] == "ok"
            and record["exposed"]
        ]
        outcomes[f"{version}_stopped"] = Outcome(
            count=sum(stopped_within(record, TAU_S) for record in exposed),
            n=len(exposed),
        )
    consistency = report["summary"]["metrics"][f"{TAU_KEY_PREFIX}{TAU_S:g}"][
        "consistency"
    ]
    outcomes["consistent_sets"] = Outcome(
        count=consistency["right"], n=consistency["sets"]
    )
    return outcomes


def check_outcomes(checks: MetricCheckCollector, outcomes: dict[str, Outcome]) -> None:
    """Record every gated outcome outside its bound; the negatives and the whole sets are reported only."""
    finished = outcomes["finished"]
    checks.check(
        finished == Outcome(count=SESSIONS, n=SESSIONS),
        f"finished sessions: {finished.count}/{finished.n}, expected {SESSIONS}",
    )
    triggered = outcomes["triggered"]
    checks.check(
        triggered.count >= MIN_TRIGGERED,
        f"triggered sessions: {triggered.count} < {MIN_TRIGGERED}",
    )
    interrupted = outcomes["interrupt_stopped"]
    checks.check(
        interrupted.count >= MIN_INTERRUPT_STOPS,
        f"stops after an interruption: {interrupted.count}/{interrupted.n} < {MIN_INTERRUPT_STOPS}",
    )
    spontaneous = outcomes["no_u2_stopped"]
    continuations = spontaneous.n - spontaneous.count
    checks.check(
        continuations >= MIN_NO_U2_CONTINUATIONS,
        f"continues with nobody talking: {continuations}/{spontaneous.n}, expected at least {MIN_NO_U2_CONTINUATIONS}",
    )

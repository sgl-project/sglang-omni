# SGLive macOS qualification

## Voxt defaults

Normal Voxt launches use persistent ScreenCaptureKit, AX batching and valid native observation reuse. Post-action Draft is enabled. Adaptive WAIT, Listen Prefill and Listen-Ahead are disabled. The qualification commands below explicitly enable experimental features in the candidate configurations.

When enabled, eligible self-hosted Listen Prefill takes precedence over Ahead. Hosted Prefill is disabled by policy. Opt-in Hosted Ahead has a bounded speculative request budget. Voxt filters inherited environment variables in `Voxt/internal/sglive/gateway.go`, so exporting experimental flags in a shell does not enable them in a standard Voxt launch. Qualification results do not describe default Voxt performance.

## Preparation

Use a Mac with macOS 14 or later, a logged-in graphical session, and an isolated test account. Grant Accessibility, Screen Recording and Input Monitoring to the terminal or application launching Python. Restart it after changing permissions. Close sensitive windows. Keep display layout, power mode, model endpoints and concurrency fixed across arms.

From the repository root, install the matching dependencies in a temporary environment. The live launcher creates and removes detached worktrees for the supplied SHAs. It preserves gateway and fixture logs beside the reports. Network access is needed for dependency installation and real model endpoints.

```bash
uv venv --python 3.12 /tmp/sglive-qual-venv
uv pip install --python /tmp/sglive-qual-venv/bin/python \
  -r Voxt/scripts/sglive/requirements.txt
uv pip install --python /tmp/sglive-qual-venv/bin/python pytest
source /tmp/sglive-qual-venv/bin/activate
python -m playwright install chromium
```

The launcher checks the PyObjC frameworks and permissions before starting. Running live qualification sends input to the foreground desktop.

## Live phases

Use the exact rebased baseline and final candidate SHAs from the completion report. Replace the candidate value below with the pushed SHA. These commands run synthetic PCM through the gateway WebSocket. They exclude the native microphone and Voxt bar.

```bash
BASE=df890a40044a92a35828cdb32ce22fca65378744
CANDIDATE=$(git rev-parse HEAD)
python examples/sglive/scripts/qualify_macos.py --live --allow-desktop \
  --baseline-sha "$BASE" --candidate-sha "$CANDIDATE" \
  --phase M4 --scenario workflow --mode scripted \
  --repeats 4 --output /tmp/sglive-M4
python examples/sglive/scripts/qualify_macos.py --live --allow-desktop \
  --baseline-sha "$BASE" --candidate-sha "$CANDIDATE" \
  --phase M3 --scenario draft --scenario pure_wait --scenario mixed_wait \
  --mode scripted --repeats 4 --output /tmp/sglive-M3
```

For real-model M4 qualification, set `SHARED_CONFIG` to the absolute path of the shared gateway YAML and run

```bash
python examples/sglive/scripts/qualify_macos.py --live --allow-desktop \
  --baseline-sha "$BASE" --candidate-sha "$CANDIDATE" \
  --phase M4 --scenario workflow --mode real --config "$SHARED_CONFIG" \
  --repeats 4 --output /tmp/sglive-M4-real
```

M1 measures gateway startup. M2 covers immediate, 150 ms delayed and unchanged screens. M3 covers pure and mixed WAIT, a dedicated draft-eligible scenario and the workflow. The mixed WAIT fixture changes after approximately 800 ms. M4 covers Listen Prefill, a multi-action workflow and interruption. The local AppKit fixture writes task state independently of the model. Scripted responses use the controls and history in the supplied request. Each repeat alternates arm order and runs first and warm tasks. Correctness and exposure are reported separately. The launcher continues collecting repetitions when exposure is NOT_EXERCISED and stops on correctness or infrastructure failure. The model and endpoint configuration in real mode must support the repository's normal line executor, router and ASR APIs.

The native stream uses a proposed maximum cadence of 30 FPS and a 50 ms fresh-frame wait. Record stream hits, misses, one-shot fallback, encoding, CPU and RSS alongside latency. The cadence is an experiment parameter and has not been established as optimal. Inspect per-turn diagnostic JSONL and reports for unavailable baseline metrics. Do not compare wall-clock model timestamps with monotonic local timestamps. For hosted models, latency is client-observed.

## Targeted ownership experiment

Run on an isolated, authorized Mac with Screen Recording and Accessibility permission. The fixture takes foreground focus and changes every 100 ms. The diagnostic keeps eight recent observations alive, requests a frame newer than each observation fence, and stops if the fixture loses foreground. Use the same machine, display and duration for all arms. The raw-buffer arms use the pinned pre-ownership commit. The six-surface pool is a temporary worktree edit only.

```bash
ROOT=$(git rev-parse --show-toplevel)
CANDIDATE=$(git rev-parse HEAD)
RAW=758cb126ebf1f3f65fa88e8d713f9abc81cbcd2f
git worktree add --detach /tmp/sglive-raw3 "$RAW"
git worktree add --detach /tmp/sglive-raw6 "$RAW"
python3 - <<'PY'
from pathlib import Path
p = Path("/tmp/sglive-raw6/examples/sglive/gateway/desktop/macos.py")
s = p.read_text()
assert s.count("config.setQueueDepth_(3)") == 1
p.write_text(s.replace("config.setQueueDepth_(3)", "config.setQueueDepth_(6)"))
PY
PYTHONPATH=/tmp/sglive-raw3/examples/sglive python "$ROOT/examples/sglive/scripts/qualify_stream.py" --allow-desktop --seconds 30 > /tmp/sglive-A.json
PYTHONPATH=/tmp/sglive-raw6/examples/sglive python "$ROOT/examples/sglive/scripts/qualify_stream.py" --allow-desktop --seconds 30 > /tmp/sglive-B.json
PYTHONPATH="$ROOT/examples/sglive" python "$ROOT/examples/sglive/scripts/qualify_stream.py" --allow-desktop --seconds 30 > /tmp/sglive-C.json
git worktree remove /tmp/sglive-raw3
git worktree remove --force /tmp/sglive-raw6
```

Inspect status snapshots for sustained complete callbacks, stalls, hit rate, materialization time, process CPU and peak RSS. Stream and one-shot content changes compare successive images from the same source. The total is their sum and excludes unknown sources. Raw callback and materialization fields unavailable in the old adapter remain unknown. CPU and RSS cover the diagnostic process, excluding the fixture. Repeat in alternating order if a difference is observed. These results do not establish an end-to-end speedup.

After ownership, run scripted M4 workflow, M3 draft and WAIT cases, self-hosted Listen isolation, hosted Draft and token-cost qualification, then native Voxt smoke. Use the commands above with a shared authorized configuration for real-model runs. Unaffected cases do not need repeating.

Both arms are configuration-checked before launch. Baseline disables Listen-Ahead, Listen-Prefill and event-driven execution. Candidate enables event-driven execution in M3 and M4, and Listen Prefill in M4. Both arms enable `draft_steps` in M3 and M4 and router `speculate` in M4. Use a supported self-hosted vision endpoint for M4. Endpoint eligibility uses the existing private-address heuristic.

## Listen isolation

Run the same-tree experiment separately from the overall comparison. Real Listen Prefill qualification requires an eligible self-hosted vision endpoint. A disables both Listen features, B enables Prefill, C enables Ahead, and D enables both. All four use the candidate tree and event-driven execution. Router speculation and post-action drafting are disabled throughout isolation. A/B is the primary comparison, C is secondary, and D runs only the first repeat as a scheduling smoke check.

```bash
python examples/sglive/scripts/qualify_macos.py --live --allow-desktop \
  --baseline-sha "$BASE" --candidate-sha "$CANDIDATE" \
  --phase M4 --mode real --config "$SHARED_CONFIG" --listen-isolation \
  --repeats 4 --output /tmp/sglive-listen-real
```

Use `--mode scripted` without `--config` for a local scripted smoke test. Scripted C requires adoption in the workflow. Real C records adoption rate without requiring adoption. B and D require prefix exposure. Isolation rejects forbidden Listen and post-action sends. Reports include requested and effective policy, prefix completion, speculative outcomes, first committed and aggregate token usage, and work and latency by first/warm task. Missing usage is unknown. Cached input tokens provide evidence of server reuse. Request counts do not establish billing savings. Hosted cost experiments require separate authorization and are outside this comparison.

Custom scripted fixtures support exactly one `scripted_actions` entry. Supply `wav`, `transcript`, `prepare` and `check` commands in the fixture JSON. Commands may use `{workdir}`. Use the built-in scenarios for multi-step qualification.

Reports contain per-trial outcomes, counter deltas, raw timing records, source SHAs, feature flags, sanitized configuration, resource samples and percentiles with sample counts. Inspect logs and NOT_EXERCISED results before interpreting timings. OS dispatch and action entry are recorded separately. OS dispatch measures the input API call, not confirmation that the application processed it. CPU and RSS cover the gateway process. Startup measurements include process launch and readiness, with uncontrolled OS and model caches.

For actual Voxt startup and microphone qualification, build the two SHAs using the normal Voxt build procedure on the same Mac. Grant permissions, launch each build alternately from a stopped state, and record permission-probe count and the existing permission-probe and spawn-to-ready debug timings. Speak the same task into each build, record speech-end, VAD, ASR, routing and dispatch events, and verify the fixture state. Repeat with interruption and revoked permissions. Keep these results separate from synthetic PCM measurements.

## Correctness checks

The existing pytest launcher remains available with `python examples/sglive/scripts/qualify_macos.py --output /tmp/sglive-checks.json`. It measures test execution time only. Live ScreenCaptureKit, permission revocation, secure fields, clipboard restoration and native audio require external validation.

The existing stale-target race involving still_ours(), same_hits() and READ_STOP_S also occurs on upstream main. Track it as a separate correctness follow-up. On the same Mac, compare baseline and candidate with an AX list that recycles a button while preserving its name and position, and with a row that shifts after the final hover hit check. Record any existing limitation separately. A new unsafe candidate behavior blocks qualification.

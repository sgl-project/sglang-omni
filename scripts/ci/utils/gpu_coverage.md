# GPU timing and coverage

## Run one calibration pair

Dispatch [GPU Timing A/B](../../../.github/workflows/gpu-timing-ab.yaml) on the upstream main branch. No PR checkout or custom SHA is accepted. Choose `AB` or `BA` and `record` or `enforce`. The manual workflow ignores the repository coverage setting. It runs once per dispatch and never starts on a PR.

Both arms share the same commit, container, virtual environment, runner and GPU pair. A runs the existing accelerator command without tracing. B runs the same command with tracing and verifies the reports after the retry wrapper exits. Each arm has one attempt. If the first arm fails, the second does not start. A failed or incomplete pair remains a failure.

Collect at least 20 pairs, alternating the order. Check the SHA in each summary. The summary reports whole seconds per arm including verification and lists verification time separately. Add the upload step duration to B. Treat a subsecond difference as inconclusive. Compare independently reviewed test IDs, assignments and outcomes as well as elapsed times. Shared setup and cleanup make this a test-step comparison. Before changing defaults, measure end-to-end median and P95 job duration, GPU minutes and retry rates separately. Keep instrumentation off if performance or coverage regresses.

## Review exceptions

Use `record` only to gather evidence. Missing, repeated, misrouted and incomplete executions still fail. Recording warns that it does not enforce skip policy. Compare `exceptions.json` against a known-good reference on the same hardware. Never copy a candidate report into the policy automatically.

In `enforce`, each exception must match an entry in `.github/gpu_test_exceptions.json`. This JSON object maps exact node IDs to `[phase, outcome, kind, reason]`. Collection skips use the collector ID. An absent policy allows no skips or expected failures. Remove obsolete exceptions when fixing a skip.

## Normal accelerator jobs

Leave the repository variable `OMNI_GPU_COVERAGE` unset to keep the existing PR path. Enabling `record` or `enforce` here affects normal jobs, including older checkouts that may lack instrumentation. Only enable it after calibration and compatibility checks. Unset it to roll back.

The existing multi-GPU pytest invocation supplies the manifest before filtering. It sees accelerator items excluding benchmarks. This cannot detect files absent before collection, marker changes, or changed assertion behavior. Do not prefilter imports based on these reports.

The `gpu-coverage-<run-id>-<run-attempt>` artifact stores the SHA and a directory per attempt. The verifier checks the successful attempt outside the retry loop. Retries use full serial partitions. Keep them separate from first-attempt calibration. Each report records node ID, phase, outcome, duration, worker, xfail flag and reason. Summed worker seconds include setup and teardown and may overlap. Use elapsed seconds for wall time.

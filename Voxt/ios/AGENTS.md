# Voxt iOS Development & Release Gate

## Mandatory 4-Step Feature Workflow

For any new feature, threshold, DSP/audio logic, ASR parameter, or UX behavior change, follow these four steps in order without skipping:

1. **Hypothesis**: State the problem, the proposed mechanism, quantitative success criteria (e.g. FP/TP rate, error rate, latency), and what result falsifies it.
2. **Dataset Validation**: Before writing production code, test the hypothesis against real diagnostic clips, eval datasets (`Voxt/testdata/eval/`, `~/.cache/voxt-eval-noise/`), or real logs. If the data refutes it, revise or drop the hypothesis first.
3. **Red TDD**: Encode the validated criteria and edge cases as failing tests and observe them fail for the right reason.
4. **Implementation + Mechanical Gate**: Implement the minimal fix until tests pass, then run the full verification gate below.

## Mandatory Verification & Release Gate

Before reporting any iOS / ASR / DSP fix as complete, pushing changes, or archiving a TestFlight build, **always run the mechanical verification gate**:

```sh
./Voxt/ios/scripts/ios-gate.sh
```

Use `--full` when changing ASR providers, language hints, DSP/GTCRN parameters, or streaming framing (runs all 29 live remote ASR eval clips in addition to the Apple Speech DSP E2E gate and all Go + Swift regression suites).

Rules:
- Never ship a TestFlight build or report work complete based only on unit tests when audio, DSP, or ASR code changed — `ios-gate.sh` runs `VOXT_EVAL_SPEECH=1` (pure-noise FP=0/22, code-switching 9/9, 5-min endurance) and `TestEvalRemoteASR` automatically.
- Never archive or upload an IPA unless `ios-gate.sh` exited `0` on the exact tree being archived.
- Never push `wang-307-testflight` to upstream `sgl-project/sglang-omni`.

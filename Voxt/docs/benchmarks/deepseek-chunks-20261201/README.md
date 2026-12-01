# DeepSeek confirmed-chunk pilot — 2026-12-01

Confirmed-chunk cleanup reduced estimated token fees by **50.6%**, but increased median Stop-to-result time from **0.803 s to 1.671 s** in this controlled replay. All eight paired comparisons were slower and cheaper. This does not support enabling the proposed DeepSeek policy by default; the PR withdraws that policy and retains DeepSeek's original cleanup strategy plus accurate cache-token accounting.

## Scope and method

This is a real DeepSeek LLM experiment with controlled ASR events, synthetic PCM timing and fake text insertion. It does **not** measure microphone recognition, ASR/GPU contention, a deployed SGLang server, native paste or actual end-to-end application latency. Stop-to-result ends when the session reports completion; it is not time to first streamed token.

- A: original policy at `f1b67b297e08d879fd94cfb753bc95df3b677d95` (speculative whole-text cleanup and existing long-recording chunk reuse).
- B: proposed confirmed-chunk policy at `0922e61e2a06f8310c8b2d2bfdc05bdca288da15` (no speculative generation; confirmed chunks may clean before 60 seconds). This is the tested candidate, **before the policy was withdrawn**.
- Four cases, each in ABBA order: two runs per arm per case, 16 valid sessions total. Pair adjacent A/B runs; retain all valid runs. No performance sample was retried or dropped.
- Official `https://api.deepseek.com/v1/chat/completions`, `deepseek-flash`, thinking disabled, output limit 512, provider-default temperature, identical cleanup/structure options and four-term public glossary. Production retry policy permits two attempts; all 46 measured calls returned usage without errors or truncation.
- Identical real-time partial/piece timelines and 100 ms synthetic audio frames; Final arrives 800 ms after Finish in both arms. Quiet intervals permit the baseline's actual headstart policy. These favorable stable-prefix conditions are a counterexample to universal speedup, not an estimate across users' recordings.
- Two short public repo fixtures (Chinese filler removal and English release scheduling), plus invented technical dictation and cross-chunk self-correction. Long fixtures stop at 34 seconds and emit confirmed pieces at 21 and 29 seconds. Recordings over 60 seconds, where the original policy already cleans confirmed chunks, were not tested.
- The system prompt hash matches across arms for each case. Identical fixtures are in the evidence archive; SHA-256 `270cd7931324bc72a34ce395c0fd6f3887ddf53b19330e9bb6e7a33d195ab800`.

## Latency and token fees

| Case | A median Stop-to-result | B median Stop-to-result | A mean token fee/session | B mean token fee/session |
| --- | ---: | ---: | ---: | ---: |
| Short Chinese, 10.5 s | 0.803 s | 1.763 s | $0.000124962 | $0.000044454 |
| Short English, 9.5 s | 0.802 s | 1.634 s | $0.000065658 | $0.000033654 |
| Technical dictation, 34 s | 0.803 s | 1.691 s | $0.000384438 | $0.000196062 |
| Self-correction across chunks, 34 s | 0.803 s | 1.522 s | $0.000345888 | $0.000181062 |

| All eight sessions per arm | A original | B chunks |
| --- | ---: | ---: |
| Inference requests | 30 | 16 |
| Input tokens | 29,758 | 15,628 |
| Cache-hit input tokens | 24,064 | 12,288 |
| Cache-miss input tokens | 5,694 | 3,340 |
| Output tokens | 1,526 | 621 |
| Estimated token fees | $0.001841892 | $0.000910464 |
| Median Stop-to-result | 0.803 s | 1.671 s |

Fees use real provider-reported usage and the [official Flash price table](https://api-docs.deepseek.com/quick_start/pricing/) checked for this experiment: per million tokens, off-peak cache miss $0.15, cache hit $0.003, output $0.60. All measured requests fell outside weekday UTC peak hours (01–04 and 06–10). These are list-price estimates, not deductions verified against an account invoice. Warm-up, smoke/probe and invalid setup attempts are outside the matched-session totals; those totals are not the entire experiment's bill.

The baseline already reused a large cached instruction prefix. B's savings are consistent with fewer speculative versions and fewer generated output tokens. Independent chunk cleanup is **not cumulative transcript-only prefill**. B still needs to clean the tail after Final, whereas A can adopt a matching answer already generated during recording. A's approximately 0.8-second result reflects the deliberately fixed 800 ms ASR finalization delay.

## Cleanup quality

Review used fixture facts, filler removal, preservation of technical terms, resolution of self-correction and paragraph structure. Outputs and source text are included for inspection; this is a small descriptive review, not an independent blinded assessment or a statistically established quality comparison. Sampling remained stochastic.

- Short Chinese and English: all eight outputs were identical across arms and preserved the intended content.
- Technical dictation: all four outputs preserved the checked facts and terms. A produced paragraphs in one run and one paragraph in the other; both B runs produced one paragraph. Structure varied in the baseline too.
- Self-correction: all four outputs included the final Thursday 09:30 Beijing arrangement. A removed the obsolete Friday 10:00 Shanghai arrangement in one of two runs; the other A run and both B runs retained it. Both B runs also retained editing instructions about changing the date/location. These are unresolved correction artifacts, not evidence that the final date was universally wrong.

The pilot cannot establish lossless quality. Independent chunks lack later context and cannot revise an already adopted earlier answer. A quality-preserving variant would need to revisit affected prior text; its additional calls and post-Stop work require their own cost/latency comparison.

## Zero-output probe

A separate real request with `model=deepseek-flash`, thinking disabled and `max_tokens=0` returned **HTTP 400**, reporting a valid range starting at 1. See `zero-output-probe.json` in the archive. This establishes rejection on the tested route, not the absence of every possible future/provider-specific cache API. DeepSeek's [automatic prefix cache](https://api-docs.deepseek.com/guides/kv_cache/) is best effort and can take seconds to persist. Periodic one-token completions are billed generation and were not substituted for zero-output prefill.

## Evidence and reproduction

[summary.json](summary.json) gives machine-readable totals and source identifiers. [evidence.zip](evidence.zip) contains all 16 measured result JSONs and logs, exact fixtures, source/binary hashes, request bodies without headers, reported usage, final outputs, the Go harness, build/run/analysis scripts, warm-ups, probe and setup records. No binaries, credentials or private application history are published. The archive was scanned against the actual credential before publication.

To inspect without API spending, extract the archive into an empty directory and run `python3 analyze.py`; it recomputes `analysis.json` from the recorded responses. `quality-blind.json` merely relabels outputs for inspection; it is not evidence of an independent reviewer.

To rerun paid requests manually, use a separate clean checkout of the tested B commit at `/tmp/voxt-deepseek-prefill`, extract the archive at `/tmp/voxt-deepseek-ab-20261130`, and copy its `deepseek_ab_eval_test.go` into `Voxt/internal/session/`. Read the harness/scripts first. They use a locally configured macOS Keychain credential (`VoxtNew` / `llm.deepseek`), never a checked-in key. `build_ab.py` builds both source snapshots and restores the candidate source; `run_ab.py` performs warm-ups and 16 sessions; `analyze.py` reads the results. Use a new output directory or preserve the original archive because rerunning overwrites files. Provider models, prices and cache state may change; this is not a deterministic benchmark. The archived harness is a manual evaluation artifact, not an app test or a default CI path.

Before the valid run, an observer was wired after Manager construction had already captured its callback. One attempt timed out without an observed result; a following attempt was interrupted to repair the harness. These setup failures and their available logs remain in `setup-failure/`. Their per-call billing record is incomplete, so their token cost is unknown. The fixed callback was installed before construction and checked with a no-API dry run. All 16 subsequent valid sessions completed successfully and are included above.

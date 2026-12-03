# VoxCPM path-consistent retraction follow-up

## Verified defect and limits

Live V1.5 scheduler pause/retract and continue reconstructs the correct prompt-plus-three-patch range, reclaims resources, and resumes, but its output diverges from an unretracted request. At the first replayed generation step, conditioning and request noise are exact while hidden states differ. First-layer inputs, projected Q/K/V history and physically gathered K/V are exact at the compared position; attention prefill/decode outputs first differ by 0.000244141. Both paths have comparable independent CPU FP32 error. Triton also diverges, so switching attention backend is not an established fix. Detailed evidence is in the [M0 status](voxcpm_m0_status.md) and local retraction trace directories.

This is not evidence of a missing token, incorrect position or corrupted cache in the traced case. It is not evidence that arbitrary numerical differences are acceptable. Free-generation amplification makes a backend-scale difference significant at the waveform level.

## Current runtime contract

ModelRunner.prepare_and_forward receives one scheduler-owned ScheduleBatch and ForwardBatch for the entire extend or decode operation. custom_prefill_forward can compute the model result, but it does not own scheduler KV allocation or the request-to-token lifetime. on_request_retracted is a notification, not a replay allocation interface. The inspected interface has no explicit operation that rebuilds prompt KV and then replays generated patches through scheduler-owned decode batches without committing additional generation steps.

A model-local loop must not fabricate decode ForwardBatch objects, rewrite shared allocator state or temporarily change scheduler sequence lengths behind the scheduler. Such a workaround would bypass the ownership, async and cancellation contracts that this migration is required to preserve.

## Required implementation contract

A path-consistent replay should restore the prompt using the same prompt execution policy, then replay retained generated patches through the same decode path as normal generation, without sampling new noise, running CFM or emitting audio for replay-only operations. It should retain the current request's RNG and VAE contexts, not regenerate previously delivered output.

Before implementing it, the scheduler and runner need a concrete replay operation with these properties:

- KV slots, sequence lengths, positions and request-to-token mappings remain scheduler-owned throughout replay.
- Replay inputs name retained acoustic patches and their already-derived feedback embeddings, with an exact absolute position per patch.
- Replay-only outputs do not advance generation_steps, consume RNG, append latent history or emit stream messages.
- The last rebuilt LM result is used once for the next genuine generation step, avoiding an extra or skipped patch.
- Pause/abort/error handling releases partially rebuilt KV and preserves or explicitly terminates request-owned state.
- Async launch/resolve cannot race replay ownership; mixed active requests cannot inherit replay flags or conditioning.
- Bounded memory exhaustion during replay has an explicit recoverable error contract, not a partial success.

This is a shared-runtime behavior change, not a naming cleanup. Existing model hooks can help consume replay results, but the inspected contract is insufficient to claim a safe implementation without corresponding scheduler changes and tests.

## Native-interface implementation checkpoint

Inspection of the installed SGLang 0.5.23 runtime confirms specific coupling that a replay patch must address. Req.refresh_fill_ids builds full_untruncated_fill_ids from origin_input_ids plus committed output_ids. Prefill admission derives extend length from that entire array, and prepare_for_extend allocates KV using the admitted extend_end. Merely overriding get_fill_ids does not change admission accounting. Native prepare_for_decode allocates one KV position and increments sequence lengths, but expects batch.input_ids from the preceding genuine generation result. Upstream result processing also assumes a token-generation commit.

A supported native request view therefore needs an explicit admission input end independent of committed output_ids, and a decode preparation operation accepting the retained replay token/patch position without invoking penalty-history accumulation or generation-result insertion. Omni additionally needs a replay-only result commit that updates KV ownership without emitting tokens or advancing generation counters. Those contracts must be represented explicitly rather than achieved by temporarily clearing output_ids, globally changing chunked-prefill limits, or mutating allocator bookkeeping from VoxCPM.

The approved implementation checkpoint stops before an unsafe model-local workaround when those operations are unavailable. A subsequent CPU probe of a real Req subclass shows a viable local extension for the input view: override refresh_fill_ids to explicitly bound the derived full_untruncated_fill_ids while preserving the committed output_ids object/content, then restore the full derived view after prompt reconstruction. Admission sees the bounded length because it reads that derived array directly. This corrects the earlier overly strong suggestion that prompt admission necessarily requires editing the installed dependency. The native origin/output representation must use array-backed IDs; the first probe used a list origin and failed before testing the view, while the corrected array-backed probe passed.

The probe does not allocate KV, prepare a decode batch or commit replay results. Safe scheduler ownership and replay-only decode/result processing still require implementation and tests in the repository. No replay code has been installed in production or the dependency. Evidence is native-replay-input-view-probe.json; a passing CPU view probe is not an end-to-end retraction repair.

## Verification before adoption

Use a deterministic event/barrier to pause at a declared completed patch boundary, not a timed race. Record actual retracted count and replay count. Verify that request RNG state, emitted chunks and generation counters are unchanged across replay-only work. Compare prompt embeddings, positions, first-layer Q/K/V and cache contents before comparing downstream outputs.

The live V1.5 failure must become a passing regression on the proposed implementation, followed by V1 and V2, supported reference modes, custom CFM counts, mixed batches, multiple retractions, abort during replay and subsequent slot reuse. Retain the original failed waveform and do not widen tolerances to make the test pass. If any numerical contract other than exact latent/stop continuity is proposed, its rationale and predeclared acceptance criteria must be reviewed separately from these observed failures.

The same candidate then needs affected formal quality, streaming/service and performance verification. A replay fix does not automatically resolve the separately observed ASR quality failures. No replay implementation or default execution-policy change is claimed by this document.

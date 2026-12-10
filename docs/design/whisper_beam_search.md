# Whisper beam search with N-best output (design note)

Issue: sgl-project/sglang-omni#4331. Status: implemented as described below.

## Goal

- `beam_width` per request, on Whisper ASR stage requests and on `/v1/audio/transcriptions`.
- Return all `beam_width` hypotheses, best first, each with its text and its raw cumulative log-prob.
- Optional `beam_search_diversity_rate`, TensorRT-LLM semantics: a ranking-only bonus of `rate * parent_beam_index`; returned log-probs stay raw. The issue gave the bonus as `rate * (rank_within_parent % beam_width)`, but TensorRT-LLM's beam search kernel ranks by the parent beam's index (#4910). `beam_search_diversity_mode=rank` keeps the issue's bonus, because the better rule depends on the model.
- Greedy and beam requests share one server and one decode forward.

## What sglang 0.5.23 already gives us

`python/sglang/srt/beam_search/` runs a beam request as one leader `Req` plus `k-1` bare member rows in `req_to_token`. The member rows ride the normal decode batch (`append_beam_tail`), alias the leader's prompt KV, and share decoded KV on fork (reparenting remaps `req_to_token`, no KV copy). Admission, retraction, decode memory checks and the result processor already know about beam groups.

What does not fit Whisper in omni:

1. `validate_and_init` refuses encoder-decoder models, and omni never calls it: the Whisper request builder constructs the `Req` itself, so `handle_generate_request` does not run.
2. Candidates are scored on raw logits. Whisper's `suppress_tokens`, begin-suppress and timestamp rules never reach the beams. This is a correctness bug, not only a gap.
3. `append_beam_tail` / `strip_beam_tail` do not extend `encoder_lens`; decode allocation computes `encoder_lens + seq_lens`, so the tail rows break the shape (the issue author hit this).
4. Omni's runner samples and relays tokens itself (`ModelRunner.sample_next_token_ids`, `SGLangExecutionBridge.publish_next_tokens`), so sglang's pre-sample logits capture (in `tp_worker`) and its selection hook (`Scheduler._relay_forward_payload`) never run.
5. Selection semantics differ from Hugging Face: no early stopping (every group decodes to `max_new_tokens`, which for Whisper also lets repetition loops win on length-normalized score), finished hypotheses are not limited to the top `k` ranks, and there is no diversity term.

## Recommended first version: answers to the issue's four questions

**1. Speculative decoding.** Beam requests are accepted only on servers without speculative decoding. On a spec server (`whisper_large_v3_speculative.yaml`) a request with `beam_width > 1` gets HTTP 400. Spec is a server-level opt-in today, and a per-request bypass would need the spec worker to run part of a batch without drafts, which is a separate project.

**2. Async decode and CUDA graphs.**

- Encoder CUDA graph and dense-prefill CUDA graph: unchanged. Only the leader prefills, exactly like a greedy request; member rows never prefill.
- Draft CUDA graph: not reached (no beam on spec servers).
- Decode CUDA graph: member rows are extra rows of the same decode forward, so the graph bucket is chosen by `reqs + member rows`. Each member row gets its leader's `encoder_lens`, so cross-attention reads the leader's encoder KV.
- Async decode (launch-first lookahead): beam leaders are eligible. The launch half of a step selects on the device and advances the frontier, the logit-rule and repetition state and the KV remap; it queues one host copy of the selection and one of the remap behind an event (`HostCopyQueue`). The commit runs when the step resolves, tick-gated in SGLang's `commit_decode`, and reads those copies, so a group that a commit finishes has run one more step, which SGLang's coordinator discards. Nothing on the launch path reads the device: the member rows take their leader's lengths through one gather per tensor, the leader logits are kept with `index_select`, and the masks use `index_fill_`. Prefill batches with a beam leader still run synchronously.

**3. Encoder cache.** One entry per request. The leader's prefill writes the cross-attention KV once; member rows alias the leader's `req_to_token` prefix (encoder slots plus decoder prompt), so there is no second encoder run, no second pre-LM cache entry, and no encoder KV copy. The decoded region is owned by the group and freed once at finish (`free_member_rows`).

**4. `segment_timestamps`, `detect_language`, streaming.**

- `segment_timestamps`: supported. Timestamp rules run per beam before selection, from per-beam device state (last token, penultimate token, last timestamp) that is gathered by parent index on every step. The first step, with an empty history, uses the existing host rules, including `max_initial_timestamp_index`.
- `detect_language`: rejected with `beam_width > 1` (it is a one-token decode).
- Streaming: final transcripts only. `stream=true` with `beam_width > 1` gets 400; internally a beam leader emits no partial chunks, and its terminal payload carries the N-best.
- Long audio that `/v1/audio/transcriptions` splits into chunks: rejected with `beam_width > 1` in this version, because per-chunk N-best lists do not compose into an N-best for the file.

## Scoring and selection (Hugging Face `generate` semantics)

Per step, for each group with `k = beam_width` rows (one row at the leader's prefill step):

1. `logprob = log_softmax(raw_logits)`, then mask with `suppress_tokens`, `begin_suppress_tokens` (first generated position only) and the timestamp rules. Masked tokens get `-inf`; the rest are not renormalized. This is the order HF uses (log-softmax, then logits processors).
2. Each row contributes its top `2k` tokens. Ranking key: `cum_logprob[parent] + logprob + rate * parent`, where `parent` is the parent row's index. Rows are in the previous step's ranking order, so `parent` is the parent beam's rank. With `beam_search_diversity_mode=rank` the bonus is `rate * (rank_within_parent % k)` instead. With `rate = 0` this is exactly HF's top-`2k` over `k x vocab`.
3. Survivors: the first `k` non-EOS candidates in ranking order. They carry the raw cumulative log-prob (no bonus). A masked candidate, whose cumulative log-prob is `-inf`, neither survives nor finishes. When fewer than `k` candidates survive, as on the first step with timestamps when `max_initial_timestamp_index + 1 < k`, the empty slots repeat the first survivor at `-inf`: their rows keep decoding but never rank, as HF's `-1e9` initial beams do.
4. Finished: EOS candidates among the top `k` ranks. Score = `raw_cum / len ** length_penalty`, with `len` counting the EOS and `length_penalty` from `beam_search_length_penalty` (default 1.0, HF's default; 0 ranks by the raw log-prob, TensorRT-LLM's default). The best `k` finished are kept.
5. Stop at `max_new_tokens`, where the top `k` candidates are finished as `length`, or once `k` hypotheses are finished and `beam_search_early_stopping`, HF's `early_stopping`, says so. `false` (default): the best running beam's `raw_cum / len ** length_penalty` at its current length is not above the worst finished score. `true`: at once. `"never"`: the same check with `len = max_new_tokens` when `length_penalty > 0`. TensorRT-LLM's `early_stopping` 1 and above 1 behave as `true` and `"never"`; its 0 differs from `false` by scoring the step's best candidate, finished candidates and the diversity bonus included.
6. Output: the best `k` finished hypotheses, sorted by score; each has text, `token_ids`, `token_logprobs` (unrenormalized per-token log-probs without the diversity bonus; penalized when `repetition_penalty` is not 1), `cum_logprob` (excluding the diversity bonus, equal to the sum of `token_logprobs` up to float32 rounding), `score` (length-normalized), and `finish_reason`. When the masks leave fewer than `k` hypotheses within `max_new_tokens`, the N-best is shorter, where HF pads it with `-1e9` placeholders.

Selection is a fixed-shape tensor function with no host sync, like sglang's `joint_select`; the group state machine commits on the host after the step's D2H, where early stopping is decided.

Repetition penalty: with `repetition_penalty` other than 1, step 1's log-probs are penalized as TensorRT-LLM's beam search (its penalty layer turns the logits into log-probs first when `beam_width > 1`) and HF's `RepetitionPenaltyLogitsProcessor` in beam search do: a token already in the row's sequence, decoder prompt included, has its log-prob multiplied by the penalty, and the row is not renormalized. The penalty comes before the suppress and timestamp rules, the order in which HF runs its processors, so the rule that forces a timestamp compares penalized scores. Each row's set of tokens is a device bool mask, gathered by parent index on every step like the timestamp state.

Omni's greedy path does not apply `begin_suppress_tokens` today, while HF and openai-whisper do. The beam path applies it for parity; fixing greedy is a separate change.

## Admission, retraction and aborts

- Request rows: a beam request takes `k` request rows, the leader's at admission and `k - 1` member rows right after its prefill. SGLang's allocatable row count subtracts the member rows still to spawn, both of running groups and of leaders admitted earlier in the same prefill pass, so a request admitted after a leader cannot take the rows its spawn needs.
- Decode KV: the leader row runs with `ignore_eos`, because its group decides when to stop, so on every pass after admission SGLang's adder charges it its full remaining budget; a greedy row is charged its remaining budget times `new_token_ratio`, which decays to about 0.1. Member rows are not charged. At that ratio a beam-5 group on whisper-large-v3 (448 decoder positions) is charged about 400 tokens more than a greedy request, which covers its four extra rows for transcripts up to about 100 tokens. Charging `k` times the remaining budget would charge such a group about 2,240 tokens for at most 500 used.
- When that estimate falls short, the decode memory check counts the member rows and retraction takes greedy rows first; they are requeued and prefill again. A beam group cannot be requeued, because its members alias the leader's prompt KV and its beams live in the group, not in `output_ids`, so it is aborted only when retracting every other row is not enough. This is SGLang's own rule.
- Aborts that free KV at once (admin aborts, batch failures) free the member rows and their shared decode KV before the leader's KV. `pause_generation(mode="retract")` ends beam requests with an admin-dropped error instead of requeueing them, as newer SGLang's `retract_all` does.
- Priority preemption (`--enable-priority-scheduling`) never picks a beam leader: SGLang's adder leaves beam leaders out of the preemptible rows, since releasing one like any request would leave its member rows held and requeue a group it cannot rebuild.

## API

- Whisper stage request params: `beam_width` (int, default 1), `beam_search_diversity_rate` (float, default 0.0), `beam_search_length_penalty` (float, default 1.0) and `beam_search_early_stopping` (`true`, `false` or `"never"`, default `false`). Stage params are untyped, so a `beam_width` that is not an integer (such as `1.5` or `true`), a diversity rate or length penalty that is not a number, or any other early-stopping value gets 400 instead of being converted.
- `/v1/audio/transcriptions` form fields: the same four names; `beam_search_early_stopping` takes `true`, `false` or `never`.
- Validation (400): `beam_width` above 16; with `beam_width > 1` also reject models whose transcription adapter has no beam-search capability (every model but Whisper), `temperature > 0`, `stream=true`, `detect_language`, chunked long audio, `/v1/audio/translations`, and speculative servers. A `beam_width` below 1 is a form validation error (422), like the other numeric form fields.
- `repetition_penalty`, a shared sampling field, reaches both greedy and beam Whisper requests. Greedy requests go through SGLang's penalizer, which scales logits and counts generated tokens only; beam requests penalize log-probs and also count the decoder prompt, as TensorRT-LLM's beam search and HF do.
- The HTTP checks run before the audio is decoded. The chunked-audio check uses the probed duration that decides chunking, so a beam request for long audio gets its 400 before it waits for a long-audio admission slot.
- Response: OpenAI has no N-best field, so it is `sglext.n_best`, a list of `{text, cum_logprob, score, finish_reason, token_ids, token_logprobs}` in score order, present only when `beam_width > 1`. Top-level `text` stays the best hypothesis. `sglext` is the repo's existing home for fields outside the OpenAI schema.
- `json` and `verbose_json` carry `sglext.n_best`. On HTTP, model timestamps come only with `srt` and `vtt`, which are plain text, so those return the best hypothesis only; a stage request with `segment_timestamps` and `beam_width` gets the timestamped N-best.

## Implementation map

- `sglang_omni/scheduling/beam_search.py` (new): the selection function, the group state machine (`OmniBeamGroup`, HF finish rules), `OmniBeamCoordinator` (a subclass of SGLang's `BeamCoordinator`: validation without the encoder-decoder refusal, group creation, selection on masked log-probs, group teardown), and the encoder-aware `append_beam_tail` / `strip_beam_tail`.
- `sglang_omni/scheduling/types.py`: `BeamSearchSettings`, `BeamHypothesis` and the `BeamLogitRules` protocol, plus the request data fields.
- `sglang_omni/models/whisper_asr/beam_rules.py` (new): per-beam suppress, begin-suppress and timestamp masks, with per-beam timestamp state.
- `sglang_omni/scheduling/omni_scheduler.py`: install the coordinator, validate and attach the group when a built request enters the queue, gate async lookahead and async prefill, tear groups down on immediate aborts and retracting pauses, and copy the group's results into the request data at finish.
- `sglang_omni/model_runner/base.py` and `sglang_omni/model_runner/sglang_execution.py`: capture and slice the member-row logits before sampling, and run selection plus the relay stash after sampling (the omni equivalents of SGLang's two hooks).
- `sglang_omni/models/whisper_asr/text_streaming.py`: no partial chunks for beam requests.
- `sglang_omni/models/whisper_asr/request_builders.py`: the params, their validation, and the N-best in the result.
- `sglang_omni/client/`, `sglang_omni/serve/speech_to_text.py`, `sglang_omni/serve/transcriptions.py`, `sglang_omni/serve/translations.py`, `sglang_omni/serve/protocol.py` and the `supports_beam_search` adapter capability in `sglang_omni/serve/transcription_adapters/`: the form fields, the HTTP checks, and `sglext.n_best`.

## Tests and parity

- CPU unit tests: the N-best against HF `generate` on a tiny GPT-2 (early stopping, the length limit, and timestamp rules that allow fewer first tokens than beams), the diversity bonus, the top-`k` finish rule, per-beam timestamp state, encoder-aware tail append and strip, request rows at admission, aborts, retracting pauses and priority preemption, parameter validation, and the response schema.
- GPU parity on one RTX 4090 D: whisper-large-v3 against HF `generate(num_beams=5, num_return_sequences=5)` with the same processors and `max_new_tokens`, on a few clips, with and without timestamps. Compare token sequences and order of all 5 hypotheses, and cumulative log-probs within a tolerance. Also run greedy and beam requests together on one server.
- Performance numbers for Baseten are a later step on B200.

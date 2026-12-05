# presence_penalty under speculative verify (design note)

Issue: sgl-project/sglang-omni#2941, proposed as a P0 item. PR: #5022. Status: proposed, nothing implemented yet.

## Goal

Serve a request that sets `presence_penalty` on a server with a draft, with the penalty applied to every verify row exactly as plain decode applies it at that position.

`frequency_penalty` stays refused, and this note says why that is the right line to draw rather than a shortcut: presence needs no state that does not already exist, while frequency needs committed counts, and all of the cost and all of the risk of the pair sits on that one difference. Splitting them keeps this change to one new function and one widened predicate.

Both fields are refused today in `OmniScheduler.speculative_request_error`, for every draft algorithm and every model, with no runner opt-in:

```python
("frequency_penalty", sampling_params.frequency_penalty != 0.0),
("presence_penalty", sampling_params.presence_penalty != 0.0),
```

`repetition_penalty`, the next entry down, is refused only when the runner declares no owner, which is how #4045, #4369, #4556, #4704, #4734 and #4850 turned it on one model at a time. #4850 recorded why these two stayed behind: exact verify needs per-request token counts across the drafts, not the presence bits `committed_token_presence` keeps. That reason applies to `frequency_penalty`. It does not apply to `presence_penalty`, which wants exactly those bits.

## Why the exactness argument carries over unchanged

Plain decode subtracts `presence_penalty` from the logit of every token the request has already output.

Verify row j follows input token j of a block, where token 0 is the committed anchor and tokens 1 onward are drafts, so its history is the committed output plus drafts 1 to j. A row commits only when every draft before it was accepted. That is the sentence `sglang_omni/speculative/repetition_penalty.py` opens with, and it is the whole correctness argument: nothing in it depends on the penalty being multiplicative.

What differs is the form. `repetition_penalty` scales a logit by the penalty or its reciprocal depending on sign, which is why its kernel holds a sign mask and a second logits buffer. `presence_penalty` subtracts a constant, so it needs neither, and it stays correct for a negative penalty, which boosts a repeated token instead of suppressing it, with no sign branch.

## What this change does not have to touch

Everything in this list exists and is correct for the new penalty as it stands. The change is small because it adds to them rather than reshaping them:

- `committed_token_presence`, its bool dtype, its lazy allocation, and its `[slots, vocab + 1]` layout with the last column absorbing the uncommitted tail.
- `record_committed_tokens`, including its no-host-sync property.
- The per-prefill rebuild from `req.output_ids` in `record_speculative_output` that makes a retraction safe.
- `verify_penalty_temporary_bytes` and `SPECULATIVE_PENALTY_CHUNK_BYTES`. The presence pass holds one float32 row per vocabulary entry; the repetition pass holds at least ten bytes per entry at every block size, so the existing bound covers both.
- The repetition kernel's arithmetic, and its tests.
- Every model module. Seven runners already set `speculative_repetition_penalty_owner` to `"verify_logits"`, and the presence pass runs on the same rows through the same chunk loop, so none of them changes.

## The hinge: which rows keep a history

`ModelRunner.speculative_penalized_rows` returns the rows whose `repetition_penalty` is not 1.0, and `record_speculative_output` records committed tokens for exactly those rows. So a request that sets only `presence_penalty` has no recorded history today, and widening the refusal without widening this predicate would penalize it against an empty history, which no test in the suite would catch. This is where the change starts:

```python
def speculative_penalized_rows(self, requests: list[Req]) -> list[int]:
    """Batch rows whose output penalties this runner applies in speculative verify."""
    if self.speculative_repetition_penalty_owner == "verify_logits":
        return [
            index
            for index, request in enumerate(requests)
            if request.sampling_params.repetition_penalty != 1.0
            or request.sampling_params.presence_penalty != 0.0
        ]
    else:
        return []
```

## The owner flag keeps its name

An earlier revision of this note proposed renaming `speculative_repetition_penalty_owner` to `speculative_output_penalty_owner`. That is wrong, and the reason is worth recording so the next revision does not repeat it.

The flag has two non-null values. `"verify_logits"` means this runner penalizes SGLang's verify rows, which is the path presence joins. `"draft_worker"` means the model's own draft worker verifies against its own sampler, and Fun-CosyVoice3 is the only runner that sets it; its DSpark worker reads `repetition_penalty` and nothing else. Renaming the flag would make `"draft_worker"` claim a penalty it does not apply, which is a worse name than the one standing today.

So `presence_penalty` is gated on `speculative_repetition_penalty_owner == "verify_logits"`, not on the flag being set, and the refusal is not symmetric with `repetition_penalty`'s. The naming question returns only if `frequency_penalty` lands on a path where one owner cannot speak for every penalty.

## The change, file by file

| File | Change |
|---|---|
| `sglang_omni/speculative/repetition_penalty.py` | Rename to `output_penalties.py`, since it stops holding one penalty. Extract the shared draft predicate. Add `apply_verify_presence_penalty`. |
| `sglang_omni/model_runner/base.py` | `speculative_penalized_rows` also returns rows that set `presence_penalty`. `apply_speculative_repetition_penalty` becomes `apply_speculative_output_penalties`, builds a presence tensor per chunk beside the repetition one, and calls both kernels. Import path follows the file rename. |
| `sglang_omni/scheduling/omni_scheduler.py` | The `presence_penalty` entry gains `and self.model_runner.speculative_repetition_penalty_owner != "verify_logits"`. The compact DSpark branch below also refuses it, for the reason it already refuses `repetition_penalty`. The `frequency_penalty` entry is untouched. |
| `sglang_omni/speculative/target_worker.py` | Follows the method rename, and clears SGLang's additive penalty accumulator beside `acc_scaling_penalties` on the EAGLE-family path, so the sampler does not apply presence a second time. |
| `docs/cookbook/*.md` | The sampling bullet of each model whose draft now accepts the field. |

## The shared predicate, and the new function

The repetition kernel already computes the mask the presence pass needs, as `needs_draft_scale`: for row j and block column i, whether the token at column i appears among drafts 1 to j and was not already committed. With a second caller it earns a name of its own, which is also the first time the non-duplication rule allows extracting it:

```python
def is_uncommitted_draft_before_row(
    verify_input_ids: torch.Tensor,
    committed_token_presence: torch.Tensor,
) -> torch.Tensor:
    """Per row and block column, whether that column's token is drafted before the row and not committed.

    Args:
        verify_input_ids: [requests, block] int64, the anchor then the drafts.
        committed_token_presence: [requests, vocab] bool, the committed output tokens.

    Returns:
        [requests, block, block] bool, indexed by verify row then block column.
    """
```

The presence pass is then two subtractions. The committed term does not depend on the row, so it broadcasts over the block. The draft term touches at most `block_size` columns of a row, so it reuses the gather, transform and scatter the repetition kernel does, with the same note about duplicate draft tokens: every column holding the same token id computes the same value from the same gathered logit, so the scatter stays deterministic.

```python
def apply_verify_presence_penalty(
    verify_logits: torch.Tensor,
    verify_input_ids: torch.Tensor,
    committed_token_presence: torch.Tensor,
    presence_penalties: torch.Tensor,
) -> None:
    """Subtract each verify row's presence penalty over its committed output and the drafts before it."""
```

A row that sets no presence penalty gets 0.0 and the pass is a no-op on it, so the chunk loop stays one loop over one row list. `apply_speculative_min_p` already does this with a negative-infinity margin, so the pattern is the established one rather than a new convention.

## Order against repetition_penalty

Scaling and subtraction do not commute: `logits / penalty - presence` is not `(logits - presence) / penalty`. A request that sets both fields is exact only if verify applies them in the order plain decode does, so that order has to be read off SGLang's penalizer orchestrator before the kernels are called in sequence, and a test row has to set both fields rather than one at a time.

## What stays refused

- `frequency_penalty`, which needs committed counts. A client that sets it still gets 400, so the sampling row of #4087 only half-clears. The counts buffer, its dtype, its overflow argument, its memory, and the accumulating write it needs are the whole reason this is a separate change.
- The compact DSpark verify, Ascend NPU and Intel XPU, for the reasons they refuse `repetition_penalty` today.
- Letting the draft see the penalty. It does not see `repetition_penalty` either, which is why a strong penalty lowers acceptance rather than breaking exactness.

## Style rules this change has to satisfy

From `.claude/skills/code-review/coding-style.md`, the rules this diff is most likely to trip:

- Every `if` has an `else`, including a short one, with `else: pass` when the other branch does nothing. The surrounding code is written that way and a pre-commit hook enforces it.
- Names say the unit in full words, and the same value keeps one name through every function it passes.
- No backticks in Python comments or docstrings; identifiers stay in plain text. Docstrings are Google-style and one to three lines, with Args and Returns only where the shape is not obvious, which for these tensors it is not.
- A non-obvious comment is signed, as `# note (zheyuan-lin): ...`.
- Imports at module scope.
- A prose paragraph is one line, in Markdown too, which is why this file has no hard wraps.

`CONTRIBUTING.md` asks for the contributor checklist in the pull request description, since this touches `docs/`. There is no performance claim to make, so `Performance: not applicable`.

## Tests

Four cases, each an extension of an existing one rather than a new file, and each with the diff it turns red.

1. `tests/unit_test/speculative/test_repetition_penalty.py`, the greedy end-to-end case: add a presence penalty to the parametrization, including a negative one, and extend its `plain_penalized_logits` reference to subtract it. One row sets both penalties at once, which is the row that catches the order question above. Red on an error in the draft-prefix term, on charging an already-committed token twice, and on a rounding difference in bfloat16, which the case already parametrizes.
2. The same file's runner case: add a request that sets only `presence_penalty`, with `repetition_penalty` at 1.0. Red if `speculative_penalized_rows` still names only `repetition_penalty`, which would leave that request penalized against an empty history. This is the case that guards the hinge.
3. The same file's accelerator case: call the presence kernel inside the existing temporary-byte bound. Red if the pass ever grows a vocabulary-sized intermediate the chunking does not account for.
4. `tests/unit_test/pipeline/test_scheduler.py`, the admission table: two rows, `presence_penalty` accepted under the `"verify_logits"` owner and still refused under `"draft_worker"`, since Fun-CosyVoice3's draft worker does not apply it. The `frequency_penalty` row stays as it is, which pins the scope.

An accelerator run on one model with its draft on, before marking the pull request ready: every request a server without a draft accepts gets the same status, answers stay within the spread of two runs of the same side, and the logged acceptance length is reported next to the result, since the draft does not see the penalty.

Checks: `pre-commit run --files <changed-files>`, then `pytest tests/unit_test/speculative/test_repetition_penalty.py tests/unit_test/pipeline/test_scheduler.py`.

## Confirm before writing code

- The order SGLang's penalizer orchestrator applies the scaling and the additive penalties in, which the paragraph above turns into a correctness requirement rather than a detail.
- SGLang's additive counterpart of `acc_scaling_penalties` in `SamplingBatchInfo`, and whether the EAGLE-family path applies it to verify rows at all. If it does not, `target_worker.py` needs no clearing and the diff loses a branch.
- Whether turning the field on for all seven `"verify_logits"` runners at once is what review wants, or whether it should land per model as `repetition_penalty` did. The code path is identical for all seven and the exactness proof is shared, so one change is the proposal here, but the gate culture in #2941 is per model.

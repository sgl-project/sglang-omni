# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-o duplex token sampling over a batch of thinker sessions."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import torch
import torch.nn.functional as F

from sglang_omni.models.minicpm_o.special_tokens import MiniCPMOSpecialTokenIds
from sglang_omni.models.minicpm_o.thinker_state import MiniCPMOThinkerSessionState


def build_forbidden_token_index(
    special_tokens: MiniCPMOSpecialTokenIds, vocab_size: int, device: torch.device
) -> torch.Tensor:
    """Rows the second-stage sample never picks, resolved once instead of per step."""
    forbidden_token_ids = sorted(
        token_id
        for token_id in {special_tokens.chunk_eos, *special_tokens.forbidden}
        if token_id < vocab_size
    )
    return torch.tensor(forbidden_token_ids, dtype=torch.long, device=device)


def fc_protocol_token_ids(special_tokens: MiniCPMOSpecialTokenIds) -> frozenset[int]:
    """Every token id the FC slot protocol defines; none of them is spoken text."""
    fc = special_tokens.fc
    if fc is None:
        return frozenset()
    else:
        return frozenset(getattr(fc, item.name) for item in fields(fc))


def build_fc_forbidden_token_index(
    special_tokens: MiniCPMOSpecialTokenIds,
    vocab_size: int,
    device: torch.device,
    *,
    spoken_content: bool = False,
) -> torch.Tensor:
    """Rows FC sampling never picks: bad tokens and slot boundaries.

    Spoken-content draws also forbid the FC protocol's own marks. Those marks
    belong to the non-spoken slot and are not talker text tokens, so sampling
    one as speech would index the talker's text embedding out of range. The
    non-spoken slot keeps them reachable, so it uses the default mask.

    Unlike the chat sampler's second stage, FC keeps <tts_pad> and <chunk_eos>
    reachable because the protocol decides them itself.
    """
    forbidden_ids = {
        *special_tokens.forbidden,
        *special_tokens.slot_boundary_tokens,
    }
    if spoken_content:
        forbidden_ids.update(fc_protocol_token_ids(special_tokens))
    else:
        pass
    forbidden_token_ids = sorted(
        token_id
        for token_id in forbidden_ids
        if token_id != special_tokens.tts_pad and token_id < vocab_size
    )
    return torch.tensor(forbidden_token_ids, dtype=torch.long, device=device)


def filter_top_k_top_p(
    logits: torch.Tensor, *, top_k: int, top_p: float
) -> torch.Tensor:
    """Mask every row of a (rows, vocab) batch outside its top-k and its nucleus."""
    filtered_logits = logits.clone()
    if 0 < top_k < filtered_logits.shape[-1]:
        thresholds = torch.topk(filtered_logits, top_k, dim=-1).values[:, -1:]
        filtered_logits.masked_fill_(filtered_logits < thresholds, -torch.inf)
    else:
        pass
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(
            filtered_logits, descending=True, dim=-1
        )
        cumulative_probabilities = torch.cumsum(
            F.softmax(sorted_logits, dim=-1), dim=-1
        )
        should_remove = cumulative_probabilities > top_p
        should_remove[:, 1:] = should_remove[:, :-1].clone()
        should_remove[:, 0] = False
        filtered_logits.scatter_(
            -1, sorted_indices, sorted_logits.masked_fill(should_remove, -torch.inf)
        )
    else:
        pass
    return filtered_logits


def draw_token_ids(
    logits: torch.Tensor, exponential_noise: torch.Tensor
) -> torch.Tensor:
    """One categorical draw per row from softmax(logits) and one Exp(1) draw per vocabulary entry, with no device sync."""
    probabilities = F.softmax(logits, dim=-1)
    # note (ruoyu): The argmax of probability over an exponential draw is a categorical sample; torch.multinomial syncs twice per call.
    return torch.argmax(probabilities / exponential_noise, dim=-1)


def sample_rows(
    logits: torch.Tensor,
    greedy_flags: list[bool],
    exponential_noise: torch.Tensor | None,
) -> torch.Tensor:
    """One token id per row: the argmax for greedy rows, a softmax draw for the rest; the noise is read only when a row is not greedy."""
    if all(greedy_flags):
        return torch.argmax(logits, dim=-1)
    else:
        assert exponential_noise is not None
    if not any(greedy_flags):
        return draw_token_ids(logits, exponential_noise)
    else:
        token_ids = torch.argmax(logits, dim=-1)
        sampled_rows = torch.tensor(
            [row for row, is_greedy in enumerate(greedy_flags) if not is_greedy],
            dtype=torch.long,
            device=logits.device,
        )
        token_ids[sampled_rows] = draw_token_ids(
            logits[sampled_rows], exponential_noise[sampled_rows]
        )
        return token_ids


def apply_turn_eos_length_penalty(
    logits: torch.Tensor,
    thinker_states: list[MiniCPMOThinkerSessionState],
    special_tokens: MiniCPMOSpecialTokenIds,
) -> None:
    """Scale each row's turn_eos logit by its length_penalty, in place.

    Matches the reference MiniCPM-o decoder: a positive turn_eos logit is divided
    and a non-positive one multiplied by the penalty, so values above 1 suppress
    turn_eos and let a reply run longer.
    """
    penalties = [state.sampling.length_penalty for state in thinker_states]
    if all(penalty == 1.0 for penalty in penalties):
        return
    else:
        pass
    values = logits[:, special_tokens.turn_eos]
    scales = torch.tensor(penalties, dtype=logits.dtype, device=logits.device)
    logits[:, special_tokens.turn_eos] = torch.where(
        values > 0, values / scales, values * scales
    )


def listen_speak_probability(
    logits: torch.Tensor, special_tokens: MiniCPMOSpecialTokenIds
) -> torch.Tensor:
    """P(speak | listen, speak) for a (rows, vocab) batch, from the raw decision logits."""
    pair = torch.stack(
        [
            logits[:, special_tokens.listen],
            logits[:, special_tokens.speak],
        ],
        dim=-1,
    ).float()
    return torch.softmax(pair, dim=-1)[:, 1]


def commit_candidate_token(
    thinker_state: MiniCPMOThinkerSessionState,
    candidate_token_id: int,
    special_tokens: MiniCPMOSpecialTokenIds,
) -> int:
    """Record a sampled token and return the token the session emits for it."""
    sampling = thinker_state.sampling
    # note (Junnan Li): History retains controls before the mid-turn listen rewrite.
    history = thinker_state.generated_history
    history.append(candidate_token_id)
    del history[: -sampling.repetition_window_size]
    if candidate_token_id == special_tokens.listen and not thinker_state.is_turn_ended:
        candidate_token_id = special_tokens.tts_bos
    else:
        pass
    if candidate_token_id == special_tokens.turn_eos:
        thinker_state.is_turn_ended = True
    elif candidate_token_id not in special_tokens.chunk_terminators:
        thinker_state.is_turn_ended = False
    else:
        pass
    return candidate_token_id


def append_fc_history(
    thinker_state: MiniCPMOThinkerSessionState, token_id: int
) -> None:
    """Record an FC token in the bounded history used by repetition penalties."""
    history = thinker_state.generated_history
    history.append(token_id)
    del history[: -thinker_state.sampling.repetition_window_size]


def fc_ordinary_scores(
    logits: torch.Tensor,
    special_tokens: MiniCPMOSpecialTokenIds,
    forbidden_index: torch.Tensor | None,
) -> torch.Tensor:
    """Keep ordinary text only. The current slot restores its legal controls."""
    scores = logits.clone()
    if special_tokens.ordinary_end is not None:
        scores[special_tokens.ordinary_end :] = -torch.inf
    else:
        for index in special_tokens.protocol_token_ids():
            if 0 <= index < scores.numel():
                scores[index] = -torch.inf
            else:
                pass
    if forbidden_index is not None:
        scores[forbidden_index] = -torch.inf
    else:
        pass
    return scores


def fc_spoken_scores(
    logits: torch.Tensor,
    state: MiniCPMOThinkerSessionState,
    special_tokens: MiniCPMOSpecialTokenIds,
    forbidden_index: torch.Tensor | None,
) -> torch.Tensor:
    """Limit strict FC decisions, fresh speech and continuing speech separately."""
    t = special_tokens
    if state.fc_spoken_count == 0:
        scores = torch.full_like(logits, -torch.inf)
        scores[t.speak] = logits[t.speak]
        if state.is_turn_ended:
            scores[t.listen] = logits[t.listen]
        elif state.sampling.tts_pad_protocol == "legacy":
            scores[t.tts_pad] = logits[t.tts_pad]
        else:
            pass
    else:
        scores = fc_ordinary_scores(logits, t, forbidden_index)
        scores[t.turn_eos] = logits[t.turn_eos]
        if state.fc_spoken_count > 1:
            scores[t.chunk_eos] = logits[t.chunk_eos]
        elif not state.is_turn_ended and state.sampling.tts_pad_protocol == "revised":
            scores[t.tts_pad] = logits[t.tts_pad]
        else:
            pass
    return scores


def draw_non_spoken(
    logits: torch.Tensor,
    state: MiniCPMOThinkerSessionState,
    special_tokens: MiniCPMOSpecialTokenIds,
    forbidden_index: torch.Tensor | None,
) -> int:
    """Constrain generation before sampling, carrying unfinished spans across units."""
    fc = special_tokens.fc
    assert fc is not None
    closer = state.fc_non_spoken_closer
    if closer is None:
        end = fc.non_spoken_eos if state.fc_non_spoken_eos_owed else fc.no_action
        allowed = (end, fc.think_start, fc.tool_call_start)
        scores = torch.full_like(logits, -torch.inf)
        for index in allowed:
            scores[index] = logits[index]
    else:
        scores = fc_ordinary_scores(logits, special_tokens, forbidden_index)
        if closer != fc.tool_call_end or state.fc_non_spoken_has_payload:
            scores[closer] = logits[closer]
        else:
            pass

    token = fc_draw_token(scores, state)
    if closer is None:
        if token == fc.think_start:
            state.fc_non_spoken_closer = fc.think_end
        elif token == fc.tool_call_start:
            state.fc_non_spoken_closer = fc.tool_call_end
        else:
            pass
        state.fc_non_spoken_eos_owed = False
        state.fc_non_spoken_has_payload = False
    elif token == closer:
        state.fc_non_spoken_closer = None
        state.fc_non_spoken_eos_owed = True
        state.fc_non_spoken_has_payload = False
    else:
        state.fc_non_spoken_has_payload = True
    return token


def fc_draw_token(
    logits: torch.Tensor,
    thinker_state: MiniCPMOThinkerSessionState,
    *,
    forbidden_index: torch.Tensor | None = None,
    turn_eos: int | None = None,
) -> int:
    """Draw one FC token with the session's sampling filters and turn_eos length penalty."""
    sampling = thinker_state.sampling
    scores = logits.to(torch.float32).clone()
    if forbidden_index is not None and forbidden_index.numel():
        scores[forbidden_index] = -torch.inf
    else:
        pass
    if turn_eos is not None and sampling.length_penalty != 1.0:
        value = scores[turn_eos]
        scores[turn_eos] = torch.where(
            value > 0, value / sampling.length_penalty, value * sampling.length_penalty
        )
    else:
        pass
    if sampling.greedy or sampling.temperature <= 0:
        token_id = int(torch.argmax(scores).item())
    else:
        # The reference FC sampler applies repetition, top-k/top-p and temperature
        # only on the sampling path; greedy/argmax returns the raw argmax.
        penalized = scores.unsqueeze(0)
        apply_repetition_penalty(penalized, [thinker_state])
        filtered = filter_top_k_top_p(
            penalized / max(sampling.temperature, 1e-5),
            top_k=sampling.top_k,
            top_p=sampling.top_p,
        )
        probabilities = torch.softmax(filtered[0], dim=-1)
        token_id = int(torch.multinomial(probabilities, 1).item())
    append_fc_history(thinker_state, token_id)
    return token_id


def fc_decision_token(
    thinker_state: MiniCPMOThinkerSessionState,
    special_tokens: MiniCPMOSpecialTokenIds,
    probability: float,
    *,
    logits: torch.Tensor,
    listen_forced: bool,
) -> int | None:
    """The spoken-slot decision token in binary mode, or None when direct sampling decides.

    Mirrors the reference decoder: an open turn locks speak except for legacy padding, a forced
    listen wins only while no turn is open, and otherwise the {listen, speak}
    pair probability is compared strictly against speak_threshold.
    """
    sampling = thinker_state.sampling
    turn_open = not thinker_state.is_turn_ended
    if sampling.listen_speak_decision_mode != "binary":
        return special_tokens.listen if listen_forced and not turn_open else None
    elif turn_open:
        if (
            sampling.tts_pad_protocol == "legacy"
            and logits[special_tokens.tts_pad] > logits[special_tokens.speak]
        ):
            return special_tokens.tts_pad
        else:
            return special_tokens.speak
    elif listen_forced:
        return special_tokens.listen
    else:
        return (
            special_tokens.speak
            if probability > sampling.speak_threshold
            else special_tokens.listen
        )


def fc_sample_step(
    logits: torch.Tensor,
    thinker_state: MiniCPMOThinkerSessionState,
    special_tokens: MiniCPMOSpecialTokenIds,
    *,
    forbidden_index: torch.Tensor | None = None,
    spoken_forbidden_index: torch.Tensor | None = None,
    listen_forced: bool = False,
) -> int:
    """One FC protocol token: spoken slot, then the non-spoken slot inside the same unit."""
    fc = special_tokens.fc
    assert fc is not None, "the FC protocol needs the FC special tokens"
    sampling = thinker_state.sampling

    def emit(token_id: int, kind: str) -> int:
        thinker_state.fc_step_kind = kind
        return token_id

    if thinker_state.fc_close_queue:
        token_id = thinker_state.fc_close_queue.pop(0)
        if token_id == fc.ai_non_spoken_slot_start:
            thinker_state.fc_phase = "non_spoken"
            thinker_state.fc_non_spoken_count = 0
            return emit(token_id, "fc_force_non_spoken_open")
        elif fc.ai_non_spoken_slot_end == token_id:
            thinker_state.fc_phase = "done"
            thinker_state.fc_non_spoken_ids.append(token_id)
            return emit(token_id, "fc_stop")
        elif token_id == fc.non_spoken_budget_reached:
            thinker_state.fc_non_spoken_ids.append(token_id)
            return emit(token_id, "fc_non_spoken_term")
        elif token_id == special_tokens.chunk_eos:
            return emit(token_id, "fc_force_spoken_eos")
        else:
            return emit(token_id, "fc_force_spoken_close")
    else:
        pass

    if thinker_state.fc_phase in ("idle", "spoken"):
        thinker_state.fc_phase = "spoken"
        decision_token_id: int | None = None
        if thinker_state.fc_spoken_count == 0:
            pair = torch.softmax(
                torch.stack(
                    [
                        logits[special_tokens.listen],
                        logits[special_tokens.speak],
                    ]
                ).float(),
                dim=-1,
            )
            thinker_state.speak_probability = float(pair[1])
            decision_token_id = fc_decision_token(
                thinker_state,
                special_tokens,
                thinker_state.speak_probability,
                logits=logits,
                listen_forced=listen_forced,
            )
        else:
            pass
        if decision_token_id is None:
            forbidden = (
                spoken_forbidden_index
                if spoken_forbidden_index is not None
                else forbidden_index
            )
            if sampling.strict_unit:
                logits = fc_spoken_scores(
                    logits, thinker_state, special_tokens, forbidden
                )
                forbidden = None
            else:
                pass
            token_id = fc_draw_token(
                logits,
                thinker_state,
                forbidden_index=forbidden,
                turn_eos=special_tokens.turn_eos,
            )
        else:
            token_id = decision_token_id
            append_fc_history(thinker_state, token_id)
        thinker_state.fc_spoken_ids.append(token_id)
        thinker_state.fc_spoken_count += 1
        if token_id == special_tokens.listen:
            thinker_state.fc_close_queue = [
                special_tokens.ai_spoken_slot_end,
                fc.ai_non_spoken_slot_start,
            ]
            return emit(token_id, "fc_spoken_listen")
        elif token_id == special_tokens.speak:
            thinker_state.fc_is_speaking = True
            return emit(token_id, "fc_spoken_speak")
        elif token_id == special_tokens.turn_eos:
            thinker_state.fc_turn_eos = True
            thinker_state.fc_close_queue = [
                special_tokens.chunk_eos,
                special_tokens.ai_spoken_slot_end,
                fc.ai_non_spoken_slot_start,
            ]
            return emit(token_id, "fc_spoken_turn_eos")
        elif token_id == special_tokens.chunk_eos:
            thinker_state.fc_close_queue = [
                special_tokens.ai_spoken_slot_end,
                fc.ai_non_spoken_slot_start,
            ]
            return emit(token_id, "fc_spoken_term")
        elif token_id == special_tokens.tts_pad:
            if sampling.tts_pad_protocol == "legacy":
                thinker_state.fc_close_queue = [
                    special_tokens.ai_spoken_slot_end,
                    fc.ai_non_spoken_slot_start,
                ]
            elif (
                sampling.strict_unit
                or thinker_state.fc_spoken_count >= sampling.max_new_tokens_per_unit
            ):
                thinker_state.fc_close_queue = [
                    special_tokens.chunk_eos,
                    special_tokens.ai_spoken_slot_end,
                    fc.ai_non_spoken_slot_start,
                ]
            else:
                pass
            return emit(token_id, "fc_spoken_content")
        elif token_id == special_tokens.ai_spoken_slot_end:
            thinker_state.fc_close_queue = [fc.ai_non_spoken_slot_start]
            return emit(token_id, "fc_spoken_close")
        else:
            if thinker_state.fc_spoken_count >= sampling.max_new_tokens_per_unit:
                thinker_state.fc_close_queue = [
                    special_tokens.chunk_eos,
                    special_tokens.ai_spoken_slot_end,
                    fc.ai_non_spoken_slot_start,
                ]
            else:
                pass
            return emit(token_id, "fc_spoken_content")
    else:
        pass

    if thinker_state.fc_phase == "non_spoken":
        budget = (
            sampling.non_spoken_budget_while_speaking
            if thinker_state.fc_is_speaking
            else sampling.non_spoken_budget_while_listening
        )
        if budget is not None and thinker_state.fc_non_spoken_count >= budget:
            thinker_state.fc_non_spoken_eos_owed = (
                thinker_state.fc_non_spoken_closer is None
            )
            thinker_state.fc_close_queue = [
                fc.non_spoken_budget_reached,
                fc.ai_non_spoken_slot_end,
            ]
            token_id = thinker_state.fc_close_queue.pop(0)
            thinker_state.fc_non_spoken_ids.append(token_id)
            return emit(token_id, "fc_non_spoken_term")
        else:
            pass
        token_id = draw_non_spoken(
            logits, thinker_state, special_tokens, forbidden_index
        )
        thinker_state.fc_non_spoken_ids.append(token_id)
        if token_id == fc.ai_non_spoken_slot_end:
            thinker_state.fc_phase = "done"
            return emit(token_id, "fc_stop")
        elif token_id in fc.non_spoken_natural_terminators:
            thinker_state.fc_close_queue = [fc.ai_non_spoken_slot_end]
            return emit(token_id, "fc_non_spoken_term")
        else:
            thinker_state.fc_non_spoken_count += 1
            if budget is not None and thinker_state.fc_non_spoken_count >= budget:
                thinker_state.fc_close_queue = [
                    fc.non_spoken_budget_reached,
                    fc.ai_non_spoken_slot_end,
                ]
            else:
                pass
            return emit(token_id, "fc_non_spoken_content")
    else:
        pass

    raise RuntimeError(f"invalid FC phase: {thinker_state.fc_phase!r}")


def duplex_sample_batch(
    logits: torch.Tensor,
    thinker_states: list[MiniCPMOThinkerSessionState],
    *,
    special_tokens: MiniCPMOSpecialTokenIds,
    forbidden_token_index: torch.Tensor,
    generation_steps: list[int],
    listen_forced_flags: list[bool],
    unit_indices: list[int],
    slot_forbidden_index: torch.Tensor | None = None,
    fc_forbidden_index: torch.Tensor | None = None,
    fc_spoken_forbidden_index: torch.Tensor | None = None,
) -> list[int]:
    """Apply the two-stage unit sampler to every row with two token-id transfers per step.

    Each row's draws come from its session's noise at its unit and step, so a row sampled twice at the same place draws the same noise.
    """
    device = logits.device
    decided_token_ids: dict[int, int] = {}
    undecided_rows: list[int] = []
    for row, thinker_state in enumerate(thinker_states):
        sampling = thinker_state.sampling
        if sampling.duplex_protocol == "fc":
            decided_token_ids[row] = fc_sample_step(
                logits[row],
                thinker_state,
                special_tokens,
                forbidden_index=fc_forbidden_index,
                spoken_forbidden_index=fc_spoken_forbidden_index,
                listen_forced=listen_forced_flags[row],
            )
        elif generation_steps[row] >= sampling.max_new_tokens_per_unit - 1:
            decided_token_ids[row] = special_tokens.chunk_eos
        elif generation_steps[row] == 0 and listen_forced_flags[row]:
            decided_token_ids[row] = special_tokens.listen
        else:
            undecided_rows.append(row)
    if not undecided_rows:
        return [decided_token_ids[row] for row in range(len(thinker_states))]
    else:
        pass

    # note (MayDomine): The binary head decides at the first position only, from the
    # pair's raw logits; text sampling below keeps the legacy distribution.
    binary_rows = [
        row
        for row in undecided_rows
        if generation_steps[row] == 0
        and thinker_states[row].sampling.listen_speak_decision_mode == "binary"
    ]
    if binary_rows:
        binary_probabilities = listen_speak_probability(
            logits[torch.tensor(binary_rows, dtype=torch.long, device=device)],
            special_tokens,
        ).tolist()
        for position, row in enumerate(binary_rows):
            thinker_state = thinker_states[row]
            probability = binary_probabilities[position]
            thinker_state.speak_probability = probability
            if not thinker_state.is_turn_ended:
                # note (MayDomine): A turn already speaking cannot listen mid-unit.
                candidate_token_id = special_tokens.speak
            else:
                candidate_token_id = (
                    special_tokens.speak
                    if probability > thinker_state.sampling.speak_threshold
                    else special_tokens.listen
                )
            decided_token_ids[row] = commit_candidate_token(
                thinker_state, candidate_token_id, special_tokens
            )
        binary_row_set = set(binary_rows)
        undecided_rows = [row for row in undecided_rows if row not in binary_row_set]
        if not undecided_rows:
            return [decided_token_ids[row] for row in range(len(thinker_states))]
        else:
            pass
    else:
        pass

    # note (MayDomine): log_prob reports the decision margin on the legacy path too.
    probability_rows = [
        row
        for row in undecided_rows
        if generation_steps[row] == 0 and thinker_states[row].sampling.log_prob
    ]
    if probability_rows:
        probabilities = listen_speak_probability(
            logits[torch.tensor(probability_rows, dtype=torch.long, device=device)],
            special_tokens,
        ).tolist()
        for position, row in enumerate(probability_rows):
            thinker_states[row].speak_probability = probabilities[position]
    else:
        pass

    undecided_states = [thinker_states[row] for row in undecided_rows]
    undecided_logits = logits[
        torch.tensor(undecided_rows, dtype=torch.long, device=device)
    ].float()
    if slot_forbidden_index is not None and slot_forbidden_index.numel():
        # Force-fed slot boundaries must never be sampled at any position.
        undecided_logits[:, slot_forbidden_index] = -torch.inf
    else:
        pass
    # note (MayDomine): strict_unit removes the chunk_eos pre-sample at the decision
    # position, which training never labels with <|chunk_eos|>.
    disable_presample_rows = [
        position
        for position, row in enumerate(undecided_rows)
        if generation_steps[row] == 0 and thinker_states[row].sampling.strict_unit
    ]
    if disable_presample_rows:
        undecided_logits[
            torch.tensor(disable_presample_rows, dtype=torch.long, device=device),
            special_tokens.chunk_eos,
        ] = -torch.inf
    else:
        pass
    vocab_size = undecided_logits.shape[-1]

    def stage_noise(rows: list[int], stage_index: int) -> torch.Tensor:
        if all(thinker_states[row].noise_seed is None for row in rows):
            return torch.empty(len(rows), vocab_size, device=device).exponential_()
        else:
            pass
        return torch.stack(
            [
                unit_step_noise(
                    thinker_states[row],
                    unit_indices[row],
                    generation_steps[row],
                    stage_index,
                    vocab_size,
                    device,
                )
                for row in rows
            ]
        )

    greedy_flags = [thinker_states[row].sampling.greedy for row in undecided_rows]
    if all(greedy_flags):
        first_stage_noise = None
    else:
        first_stage_noise = stage_noise(undecided_rows, 0)
    apply_turn_eos_length_penalty(undecided_logits, undecided_states, special_tokens)

    # note (Junnan Li): The first sample must use the unscaled model distribution.
    first_token_ids = sample_rows(
        undecided_logits, greedy_flags, first_stage_noise
    ).tolist()
    second_stage_positions: list[int] = []
    for candidate_position, row in enumerate(undecided_rows):
        if first_token_ids[candidate_position] == special_tokens.chunk_eos:
            decided_token_ids[row] = special_tokens.chunk_eos
        else:
            second_stage_positions.append(candidate_position)
    if not second_stage_positions:
        return [decided_token_ids[row] for row in range(len(thinker_states))]
    else:
        pass

    second_stage_rows = [
        undecided_rows[position] for position in second_stage_positions
    ]
    second_stage_states = [thinker_states[row] for row in second_stage_rows]
    second_stage_logits = undecided_logits[
        torch.tensor(second_stage_positions, dtype=torch.long, device=device)
    ]
    second_stage_logits[:, forbidden_token_index] = -torch.inf
    if any(state.sampling.strict_unit for state in second_stage_states):
        # note (MayDomine): Outside the decision position, training never places
        # <|listen|> or <|speak|>; only the decision position may choose them.
        for position, candidate_position in enumerate(second_stage_positions):
            row = undecided_rows[candidate_position]
            if generation_steps[row] == 0:
                continue
            elif second_stage_states[position].sampling.strict_unit:
                second_stage_logits[
                    position, [special_tokens.listen, special_tokens.speak]
                ] = -torch.inf
            else:
                pass
    else:
        pass
    apply_repetition_penalty(second_stage_logits, second_stage_states)

    listen_scales = [state.sampling.listen_prob_scale for state in second_stage_states]
    if any(scale != 1.0 for scale in listen_scales):
        second_stage_logits[:, special_tokens.listen] *= torch.tensor(
            listen_scales, dtype=torch.float32, device=device
        )
    else:
        pass

    if any(
        not state.sampling.greedy and state.sampling.temperature > 0
        for state in second_stage_states
    ):
        second_stage_noise = stage_noise(second_stage_rows, 1)
    else:
        second_stage_noise = None
    candidate_token_ids = sample_candidates(
        second_stage_logits, second_stage_states, second_stage_noise
    ).tolist()
    for candidate_position, candidate_token_id in zip(
        second_stage_positions, candidate_token_ids, strict=True
    ):
        row = undecided_rows[candidate_position]
        decided_token_ids[row] = commit_candidate_token(
            thinker_states[row], candidate_token_id, special_tokens
        )
    return [decided_token_ids[row] for row in range(len(thinker_states))]


@dataclass
class DraftVerification:
    """One drafted unit's rows for verify_drafts: its logits at the unit's first position and after each draft, in order."""

    position_logits: torch.Tensor
    thinker_state: MiniCPMOThinkerSessionState
    draft_token_ids: list[int]
    generation_step: int
    is_listen_forced: bool
    unit_index: int


def verify_drafts_sequential(
    verification: DraftVerification,
    *,
    special_tokens: MiniCPMOSpecialTokenIds,
    forbidden_token_index: torch.Tensor,
) -> tuple[int, int]:
    """(accepted drafts, token after them): each position sampled on its own after the drafts accepted before it."""
    draft_token_ids = verification.draft_token_ids
    for position in range(len(draft_token_ids) + 1):
        [token_id] = duplex_sample_batch(
            verification.position_logits[position : position + 1],
            [verification.thinker_state],
            special_tokens=special_tokens,
            forbidden_token_index=forbidden_token_index,
            generation_steps=[verification.generation_step + position],
            listen_forced_flags=[verification.is_listen_forced],
            unit_indices=[verification.unit_index],
        )
        if position == len(draft_token_ids) or token_id != draft_token_ids[position]:
            break
        else:
            pass
    return position, token_id


def verify_drafts(
    verifications: list[DraftVerification],
    *,
    special_tokens: MiniCPMOSpecialTokenIds,
    forbidden_token_index: torch.Tensor,
) -> list[tuple[int, int]]:
    """verify_drafts_sequential for every drafted unit of a step in one sampler call.

    Position p of a unit samples on a copy of the session state advanced as if drafts 0..p-1 were accepted, each draft
    being the candidate the sampler recorded; that is the state the sequential walk reaches whenever it gets to p.
    The walk then keeps the leading positions whose token equals the draft and whose recorded candidate is the draft,
    and the first position after them; the session state becomes that position's copy. A unit whose accepted draft came
    from another candidate (a listen the sampler rewrote) is verified again position by position.
    """
    rows_logits: list[torch.Tensor] = []
    copies: list[MiniCPMOThinkerSessionState] = []
    steps: list[int] = []
    forced: list[bool] = []
    units: list[int] = []
    spans: list[tuple[int, int]] = []
    for verification in verifications:
        state = verification.thinker_state
        window = state.sampling.repetition_window_size
        history = list(state.generated_history)
        is_turn_ended = state.is_turn_ended
        start = len(copies)
        for position in range(len(verification.draft_token_ids) + 1):
            copies.append(
                replace(
                    state, generated_history=list(history), is_turn_ended=is_turn_ended
                )
            )
            steps.append(verification.generation_step + position)
            forced.append(verification.is_listen_forced)
            units.append(verification.unit_index)
            if position < len(verification.draft_token_ids):
                token_id = verification.draft_token_ids[position]
                history.append(token_id)
                del history[:-window]
                if token_id == special_tokens.turn_eos:
                    is_turn_ended = True
                elif token_id not in special_tokens.chunk_terminators:
                    is_turn_ended = False
                else:
                    pass
            else:
                pass
        rows_logits.append(verification.position_logits)
        spans.append((start, len(copies)))
    token_ids = duplex_sample_batch(
        torch.cat(rows_logits),
        copies,
        special_tokens=special_tokens,
        forbidden_token_index=forbidden_token_index,
        generation_steps=steps,
        listen_forced_flags=forced,
        unit_indices=units,
    )
    outcomes: list[tuple[int, int]] = []
    for verification, (start, end) in zip(verifications, spans, strict=True):
        draft_token_ids = verification.draft_token_ids
        is_consistent = True
        for position in range(end - start):
            token_id = token_ids[start + position]
            if (
                position == len(draft_token_ids)
                or token_id != draft_token_ids[position]
            ):
                break
            elif copies[start + position].generated_history[-1:] != [token_id]:
                is_consistent = False
                break
            else:
                pass
        if is_consistent:
            state = verification.thinker_state
            state.generated_history = copies[start + position].generated_history
            state.is_turn_ended = copies[start + position].is_turn_ended
            outcomes.append((position, token_id))
        else:
            outcomes.append(
                verify_drafts_sequential(
                    verification,
                    special_tokens=special_tokens,
                    forbidden_token_index=forbidden_token_index,
                )
            )
    return outcomes


def apply_repetition_penalty(
    logits: torch.Tensor, thinker_states: list[MiniCPMOThinkerSessionState]
) -> None:
    """Divide each row's recently generated token logits by that session's penalty, in place."""
    penalty_windows: list[list[int]] = []
    for thinker_state in thinker_states:
        sampling = thinker_state.sampling
        history = thinker_state.generated_history
        if sampling.repetition_penalty != 1.0 and history:
            penalty_windows.append(
                sorted(set(history[-sampling.repetition_window_size :]))
            )
        else:
            penalty_windows.append([])
    window_width = max(len(window) for window in penalty_windows)
    if window_width == 0:
        return
    else:
        pass
    vocab_size = logits.shape[-1]
    penalties = torch.tensor(
        [[state.sampling.repetition_penalty] for state in thinker_states],
        dtype=torch.float32,
        device=logits.device,
    )
    # note (ruoyu): A spare vocabulary column absorbs the padding of shorter windows.
    padded_index = torch.tensor(
        [
            window + [vocab_size] * (window_width - len(window))
            for window in penalty_windows
        ],
        dtype=torch.long,
        device=logits.device,
    )
    widened_logits = torch.cat([logits, logits.new_zeros(logits.shape[0], 1)], dim=-1)
    # note (Junnan Li): Matches the checkpoint sampler, which ignores the logit sign.
    widened_logits.scatter_(
        -1, padded_index, widened_logits.gather(-1, padded_index) / penalties
    )
    logits.copy_(widened_logits[:, :vocab_size])


def sample_candidates(
    logits: torch.Tensor,
    thinker_states: list[MiniCPMOThinkerSessionState],
    exponential_noise: torch.Tensor | None,
) -> torch.Tensor:
    """Second-stage token per row: argmax for greedy rows, filtered draws grouped by settings; the noise is read only when a row draws."""
    token_ids = torch.argmax(logits, dim=-1)
    sampled_groups: dict[tuple[float, int, float], list[int]] = {}
    for row, thinker_state in enumerate(thinker_states):
        sampling = thinker_state.sampling
        if sampling.greedy or sampling.temperature <= 0:
            pass
        else:
            sampled_groups.setdefault(
                (sampling.temperature, sampling.top_k, sampling.top_p), []
            ).append(row)
    for (temperature, top_k, top_p), group_rows in sampled_groups.items():
        assert exponential_noise is not None
        row_index = torch.tensor(group_rows, dtype=torch.long, device=logits.device)
        filtered_logits = filter_top_k_top_p(
            logits[row_index] / temperature, top_k=top_k, top_p=top_p
        )
        token_ids[row_index] = draw_token_ids(
            filtered_logits, exponential_noise[row_index]
        )
    return token_ids


generators: dict[torch.device, torch.Generator] = {}
# note (bianyutong): The seed places the unit index above the generation step and the sampler stage bit, so one session's (unit, step, stage) triples never collide below 2**24 units; the modulus keeps the sum in the signed range manual_seed takes.
UNIT_INDEX_SEED_SHIFT = 24
GENERATION_STEP_SEED_SHIFT = 1
SEED_MODULUS = 2**63


def unit_step_noise(
    thinker_state: MiniCPMOThinkerSessionState,
    unit_index: int,
    generation_step: int,
    stage_index: int,
    vocab_size: int,
    device: torch.device,
) -> torch.Tensor:
    """The Exp(1) draws for one sampler stage at a session's unit and step."""
    assert thinker_state.noise_seed is not None, "seeded noise needs a session seed"
    generator = generators.get(device)
    if generator is None:
        generator = torch.Generator(device=device)
        generators[device] = generator
    else:
        pass
    # note (bianyutong): Every TP rank must draw the same noise, so the seed is integer arithmetic and the session id, a string, is hashed with sha256 once at open; manual_seed fixes the draw, so one generator per device serves every session.
    seed = (
        thinker_state.noise_seed
        + (
            (unit_index << UNIT_INDEX_SEED_SHIFT)
            | (generation_step << GENERATION_STEP_SEED_SHIFT)
            | stage_index
        )
    ) % SEED_MODULUS
    generator.manual_seed(seed)
    return torch.empty(vocab_size, device=device).exponential_(generator=generator)

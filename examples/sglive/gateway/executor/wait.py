"""Adaptive pacing for an explicit WAIT, using only screenshots."""

from __future__ import annotations

from asyncio import sleep, timeout
from collections.abc import Hashable
from dataclasses import dataclass, field
from time import monotonic
from typing import Protocol

from gateway.executor.requests import TURN
from gateway.executor.screen import (
    NormalizedRegion,
    ScreenSample,
    VisualChange,
    action_visual_effect,
    classify_wait_change,
    classify_wait_observation,
    localized_visual_change,
    spatial_visual_change,
)

WAIT_TIMEOUT_S = 1.5
WAIT_FIRST_WAKE_S = 0.12
WAIT_POLL_S = 0.1
BOUNDED_OBSERVATION_POLL_S = 0.25
# Weak mixed signals need time to settle independently
# of the polling cadence.
MIXED_WEAK_COALESCE_S = 0.52
MAX_WAIT_COMPENSATION_S = 0.5
MAX_WAIT_PRESSURE = 4
MAX_SAVED_WAIT_S = 4.0
FINAL_DECISION_RESERVE = 2
CREDIT_TOLERANCE_S = 1e-9


class CaptureSample(Protocol):
    async def __call__(self, deadline: float, /) -> ScreenSample | None: ...


def strong_previews_agree(
    reference: ScreenSample, previous: ScreenSample, latest: ScreenSample
) -> bool:
    return (
        classify_wait_change(reference, previous, strong_only=True)
        is VisualChange.STRONG
        and classify_wait_change(reference, latest, strong_only=True)
        is VisualChange.STRONG
        and classify_wait_change(previous, latest, strong_only=True)
        is not VisualChange.STRONG
    )


async def confirm_preview(
    sample: ScreenSample,
    capture: CaptureSample,
    deadline: float | None = None,
    *,
    require_agreement: bool = False,
    reference: ScreenSample | None = None,
) -> ScreenSample | None:
    """Return the latest valid consecutive preview within one bounded window."""
    started = monotonic()
    deadline = (
        min(deadline, started + BOUNDED_OBSERVATION_POLL_S)
        if deadline is not None
        else started + BOUNDED_OBSERVATION_POLL_S
    )
    previous = sample
    for offset in (WAIT_POLL_S, 2 * WAIT_POLL_S):
        at = started + offset
        if at + CREDIT_TOLERANCE_S >= deadline:
            return None
        await sleep(max(0, at - monotonic()))
        remaining = deadline - monotonic()
        if remaining <= 0:
            return None
        try:
            async with timeout(remaining):
                newer = await capture(deadline)
        except TimeoutError:
            return None
        if newer is None or monotonic() >= deadline:
            return None
        if (
            strong_previews_agree(reference, previous, newer)
            if reference is not None
            else previous.same_image(newer)
        ):
            return newer
        previous = newer
    return None if require_agreement else previous


@dataclass
class WaitPace:
    surface: Hashable | None = None
    baseline: ScreenSample | None = None
    pressure: int = 0
    saved_wait_s: float = 0.0
    action_pending: bool = False
    episode_saved_wait_s: float = 0.0
    remaining_steps: int = 0
    action_origin: ScreenSample | None = None
    action_surface: Hashable | None = None
    action_region: NormalizedRegion | None = None
    action_effect_sample: ScreenSample | None = None
    effect_needs_spatial_change: bool = False
    progress_credit: bool = False
    late_wake_used: bool = False
    last_wake_change: VisualChange | None = None
    observed_at: float | None = None
    last_wait_eligible: bool = field(default=False, init=False)
    last_wait_deadline: bool = field(default=False, init=False)
    _pending_effect: tuple[ScreenSample, ScreenSample | None] | None = field(
        default=None, init=False, repr=False
    )

    def action_attempted(self) -> None:
        self._clear_action()

    def action_succeeded(
        self,
        region: NormalizedRegion | None = None,
        *,
        origin: ScreenSample | None,
        surface: Hashable,
    ) -> None:
        self._clear_action()
        self.action_pending = True
        self.action_origin = origin
        self.action_surface = surface
        self.action_region = region

    def decision(
        self,
        surface: Hashable,
        sample: ScreenSample,
        *,
        remaining_steps: int,
        observed_at: float | None = None,
    ) -> None:
        self.remaining_steps = remaining_steps
        self.observed_at = observed_at
        self._observe(surface, sample, final=True)

    @property
    def episode_credit_limit_s(self) -> float:
        repayment_capacity_s = (
            max(0, self.remaining_steps - FINAL_DECISION_RESERVE)
            * MAX_WAIT_COMPENSATION_S
            / 2
        )
        return min(MAX_SAVED_WAIT_S, repayment_capacity_s)

    def _clear_action(self) -> None:
        self._pending_effect = None
        self.action_pending = False
        self.action_origin = None
        self.action_surface = None
        self.action_region = None
        self.action_effect_sample = None
        self.effect_needs_spatial_change = False

    def _start_episode(self) -> None:
        self.episode_saved_wait_s = 0.0
        self.saved_wait_s = 0.0
        self.pressure = 0
        self.progress_credit = True
        self.late_wake_used = False
        self._clear_action()

    def _observe_action_effect(self, sample: ScreenSample) -> None:
        if (
            self.action_effect_sample is None
            and self.action_origin is not None
            and self.action_surface == self.surface
            and action_visual_effect(self.action_origin, sample, self.action_region)
        ):
            self.action_effect_sample = sample
        else:
            pass

    def _materialize_effect(self) -> None:
        pending = self._pending_effect
        if pending is None:
            return
        sample, before = pending
        self._pending_effect = None
        self._observe_action_effect(sample)
        if (
            self.action_effect_sample is None
            and before is not None
            and classify_wait_change(before, sample, strong_only=True)
            is VisualChange.STRONG
        ):
            self.action_effect_sample = sample
            self.effect_needs_spatial_change = not localized_visual_change(
                before, sample
            )

    def _observe(self, surface: Hashable, sample: ScreenSample, *, final: bool) -> None:
        self._materialize_effect()
        if self.surface is not None and surface != self.surface:
            self._start_episode()
        elif surface == self.surface:
            if final and self.action_pending and self.action_surface == surface:
                if (
                    self.pressure
                    and self.baseline is not None
                    and (
                        classify_wait_change(self.baseline, sample)
                        is not VisualChange.UNCHANGED
                    )
                ):
                    self.pressure = 0
                else:
                    pass
                if self.action_effect_sample is None:
                    self._pending_effect = sample, self.action_origin or self.baseline
                else:
                    pass
            else:
                self._observe_action_effect(sample)
        else:
            pass
        if final and (self.action_pending or self.action_effect_sample is not None):
            # A Pure WAIT or a follow-up to a weak wake can still confirm this effect.
            self.action_pending = False
        elif final:
            self._clear_action()
        else:
            pass
        self.surface, self.baseline = surface, sample

    def _compensation_s(self, episode_limit_s: float) -> float:
        repayment_due_s = max(0.0, self.episode_saved_wait_s - episode_limit_s)
        return min(max(self.saved_wait_s, repayment_due_s), MAX_WAIT_COMPENSATION_S)

    async def wait(
        self,
        capture: CaptureSample,
        *,
        post_action_surface: Hashable | None = None,
        release_not_before: float | None = None,
    ) -> ScreenSample | None:
        self.last_wait_eligible = False
        confirmation_started = False
        self.last_wait_deadline = False
        self._materialize_effect()
        baseline = self.baseline
        assert baseline is not None
        previous_wake_change = self.last_wake_change
        self.last_wake_change = None
        entered = monotonic()
        ordinary_deadline = entered + WAIT_TIMEOUT_S
        weak_not_before = entered + MIXED_WEAK_COALESCE_S
        hard_limit_s = self.episode_credit_limit_s
        weak_limit_s = max(0.0, hard_limit_s - WAIT_TIMEOUT_S)
        deadline = ordinary_deadline + self._compensation_s(hard_limit_s)
        recovery_origin: ScreenSample | None = None
        can_probe = True
        if post_action_surface is not None:
            try:
                async with timeout(deadline - monotonic()):
                    anchor = await capture(deadline)
            except TimeoutError:
                anchor = None
            if anchor is None or monotonic() >= deadline:
                can_probe = False
            else:
                same_surface = self.surface == post_action_surface
                self._observe(post_action_surface, anchor, final=False)
                if (
                    same_surface
                    and self.action_surface == post_action_surface
                    and self.action_origin is not None
                    and self.action_effect_sample is None
                    and classify_wait_change(
                        self.action_origin, anchor, strong_only=True
                    )
                    is VisualChange.STRONG
                ):
                    recovery_origin = self.action_origin
                else:
                    pass
                baseline = anchor
                deadline = ordinary_deadline + self._compensation_s(hard_limit_s)
        else:
            pass
        pending_effect = (
            self.action_pending
            or self.action_origin is not None
            or self.action_effect_sample is not None
        )
        protect_decision_budget = (
            FINAL_DECISION_RESERVE <= self.remaining_steps <= FINAL_DECISION_RESERVE + 1
            and self.episode_saved_wait_s > hard_limit_s
            and self.action_surface is not None
            and self.action_surface == self.surface
            and not self.progress_credit
            and can_probe
        )
        if protect_decision_budget:
            deadline += WAIT_TIMEOUT_S
        probe_while_pending = pending_effect or protect_decision_budget
        first_delay_s = WAIT_FIRST_WAKE_S * 2 ** (
            0 if probe_while_pending else self.pressure
        )
        regular_first_poll = entered + first_delay_s
        next_poll = (
            regular_first_poll
            if can_probe and (probe_while_pending or self.pressure < MAX_WAIT_PRESSURE)
            else deadline
        )
        # A weak wake does not establish that strong progress is slow.
        fast_probe_pending = (
            can_probe
            and post_action_surface is None
            and not probe_while_pending
            and self.pressure == 1
            and previous_wake_change is VisualChange.WEAK
        )
        if fast_probe_pending:
            next_poll = entered + WAIT_FIRST_WAKE_S
        else:
            pass
        admission = (
            post_action_surface is None
            and release_not_before is None
            and can_probe
            and not protect_decision_budget
            and not self.action_pending
            and not self.progress_credit
            and self.remaining_steps > FINAL_DECISION_RESERVE + 1
        )
        self.last_wait_eligible = admission
        bounded_observation = admission
        weak_admissible_at = max(
            ordinary_deadline,
            ordinary_deadline + self.episode_saved_wait_s - weak_limit_s,
        )
        if bounded_observation:
            regular_first_poll = min(
                regular_first_poll, entered + BOUNDED_OBSERVATION_POLL_S
            )
            next_poll = min(next_poll, regular_first_poll)
        else:
            pass
        first_poll = next_poll
        observation_age_s = (
            max(0.0, entered - self.observed_at)
            if self.observed_at is not None
            else 0.0
        )
        accelerated_probe_pending = (
            can_probe
            and post_action_surface is None
            and (self.pressure == 0 or fast_probe_pending)
            and observation_age_s > 0
        )
        if accelerated_probe_pending:
            next_poll = max(entered, first_poll - observation_age_s)
            accelerated_probe_pending = next_poll + CREDIT_TOLERANCE_S < first_poll
        if release_not_before is not None:
            next_poll = max(next_poll, release_not_before)
        else:
            pass
        released = None
        used_progress_credit = False
        observed_late_effect = False
        confirmed_sample = None
        previous_poll = None
        while True:
            selected_preview = confirmed_sample is not None
            if selected_preview:
                sample, confirmed_sample = confirmed_sample, None
                probe_started = monotonic()
                accelerated_probe = False
                strong_only = True
            else:
                await sleep(max(0, min(next_poll, deadline) - monotonic()))
                remaining = deadline - monotonic()
                if remaining <= 0 or next_poll >= deadline:
                    break
                probe_started = monotonic()
                if (
                    release_not_before is not None
                    and probe_started < release_not_before
                ):
                    next_poll = release_not_before
                    continue
                else:
                    pass
                accelerated_probe = (
                    accelerated_probe_pending
                    and probe_started + CREDIT_TOLERANCE_S < first_poll
                )
                accelerated_probe_pending = False
                strong_only = accelerated_probe or (
                    fast_probe_pending
                    and probe_started + CREDIT_TOLERANCE_S < regular_first_poll
                )
                fast_probe_pending = fast_probe_pending and accelerated_probe
                try:
                    async with timeout(remaining):
                        sample = await capture(deadline)
                except TimeoutError:
                    break
            if monotonic() >= deadline:
                break
            agreed_poll = False
            previous_candidate, previous_poll = previous_poll, None
            if sample is not None:
                effect_before = (
                    self.action_effect_sample,
                    self.effect_needs_spatial_change,
                    observed_late_effect,
                )
                evidence = self.action_effect_sample
                reference = baseline
                if accelerated_probe:
                    change = classify_wait_change(baseline, sample, strong_only=True)
                    if change is VisualChange.STRONG:
                        self._observe_action_effect(sample)
                else:
                    self._observe_action_effect(sample)
                    reference = baseline
                    if (
                        recovery_origin is not None
                        and self.action_effect_sample is None
                    ):
                        reference = recovery_origin
                    else:
                        pass
                    if selected_preview:
                        change = classify_wait_change(
                            reference, sample, strong_only=True
                        )
                    elif (
                        admission
                        and not strong_only
                        and monotonic() + CREDIT_TOLERANCE_S < weak_admissible_at
                    ):
                        change = classify_wait_observation(reference, sample)
                    else:
                        change = classify_wait_change(
                            reference, sample, strong_only=strong_only
                        )
                if admission and confirmation_started and not selected_preview:
                    if change is VisualChange.STRONG:
                        agreed_poll = (
                            previous_candidate is not None
                            and strong_previews_agree(
                                reference, previous_candidate, sample
                            )
                        )
                        previous_poll = sample
                    else:
                        pass
                else:
                    pass
                confirms_existing_progress = (
                    change is VisualChange.STRONG
                    and evidence is not None
                    and (
                        evidence is baseline
                        or classify_wait_change(
                            evidence, sample, strong_only=strong_only
                        )
                        is VisualChange.STRONG
                    )
                    and (
                        not self.effect_needs_spatial_change
                        or spatial_visual_change(evidence, sample)
                    )
                )
                first_late_observation = (
                    post_action_surface is None
                    and self.action_surface is not None
                    and self.action_surface == self.surface
                    and not self.action_pending
                    and evidence is None
                    and change is VisualChange.STRONG
                    and (
                        (
                            self.action_effect_sample is sample
                            if self.action_origin is baseline
                            else action_visual_effect(
                                baseline, sample, self.action_region
                            )
                        )
                        or spatial_visual_change(baseline, sample)
                    )
                )
                if first_late_observation:
                    self.action_effect_sample = sample
                    self.effect_needs_spatial_change = True
                    observed_late_effect = True
                else:
                    pass
            if (
                bounded_observation
                and sample is not None
                and change is VisualChange.STRONG
            ):
                bounded_observation = False
            else:
                pass
            poll_interval = (
                BOUNDED_OBSERVATION_POLL_S if bounded_observation else WAIT_POLL_S
            )
            now = monotonic()
            if accelerated_probe and now + CREDIT_TOLERANCE_S < first_poll:
                next_poll = first_poll
            elif accelerated_probe and fast_probe_pending:
                next_poll = (
                    regular_first_poll
                    if now + CREDIT_TOLERANCE_S < regular_first_poll
                    else now + poll_interval
                )
                fast_probe_pending = False
            else:
                next_poll = (
                    regular_first_poll
                    if strong_only and not accelerated_probe
                    else now + poll_interval
                )
            if admission and now + CREDIT_TOLERANCE_S < weak_admissible_at < deadline:
                next_poll = min(next_poll, weak_admissible_at)
            if now >= deadline:
                break
            if (
                admission
                and confirmation_started
                and not selected_preview
                and not agreed_poll
                and sample is not None
                and change is VisualChange.STRONG
            ):
                # Keep polling, but do not commit effects from an unagreed frame.
                (
                    self.action_effect_sample,
                    self.effect_needs_spatial_change,
                    observed_late_effect,
                ) = effect_before
                continue
            if sample is None:
                continue
            elif change is VisualChange.UNCHANGED or (
                strong_only and change is VisualChange.WEAK
            ):
                if selected_preview:
                    (
                        self.action_effect_sample,
                        self.effect_needs_spatial_change,
                        observed_late_effect,
                    ) = effect_before
                    next_poll = now + WAIT_POLL_S
                    previous_poll = None
                continue
            else:
                pass

            use_progress_credit = (
                self.progress_credit or confirms_existing_progress
            ) and change is VisualChange.STRONG
            limit_s = hard_limit_s if change is VisualChange.STRONG else weak_limit_s
            credit_available_at = ordinary_deadline + (
                self.episode_saved_wait_s - limit_s
            )
            # Keep probing for strong progress while coalescing early weak changes.
            coalesce_weak = (
                change is VisualChange.WEAK
                and post_action_surface is not None
                and self.action_effect_sample is not None
            )
            release_at = (
                max(credit_available_at, weak_not_before)
                if coalesce_weak
                else credit_available_at
            )
            if admission and change is VisualChange.WEAK:
                release_at = max(release_at, ordinary_deadline)
            else:
                pass
            if protect_decision_budget and not use_progress_credit:
                release_at = max(release_at, deadline)
            projected_episode_debt = max(
                0.0, self.episode_saved_wait_s + WAIT_TIMEOUT_S - (now - entered)
            )
            use_late_wake = (
                first_late_observation
                and not self.late_wake_used
                and not use_progress_credit
                and now + CREDIT_TOLERANCE_S < release_at
                and projected_episode_debt <= MAX_SAVED_WAIT_S + CREDIT_TOLERANCE_S
            )
            if (
                use_progress_credit
                or use_late_wake
                or (
                    now + CREDIT_TOLERANCE_S >= release_at
                    and (
                        not coalesce_weak
                        or probe_started + CREDIT_TOLERANCE_S >= weak_not_before
                    )
                )
            ):
                if (
                    admission
                    and change is VisualChange.STRONG
                    and not confirmation_started
                ):
                    confirmation_started = True
                    (
                        self.action_effect_sample,
                        self.effect_needs_spatial_change,
                        observed_late_effect,
                    ) = effect_before
                    confirmed = await confirm_preview(
                        sample,
                        capture,
                        deadline,
                        require_agreement=True,
                        reference=reference,
                    )
                    if confirmed is None:
                        previous_poll = None
                        next_poll = monotonic() + WAIT_POLL_S
                        continue
                    # Reevaluate tracking and admission using only the selected frame.
                    confirmed_sample = confirmed
                    continue
                else:
                    pass
                if confirms_existing_progress:
                    self._start_episode()
                else:
                    pass
                if now < ordinary_deadline:
                    self.pressure = min(MAX_WAIT_PRESSURE, self.pressure + 1)
                else:
                    pass
                released = sample
                self.last_wake_change = change
                used_progress_credit = use_progress_credit
                if use_late_wake:
                    self.late_wake_used = True
                else:
                    pass
                break
            elif selected_preview:
                (
                    self.action_effect_sample,
                    self.effect_needs_spatial_change,
                    observed_late_effect,
                ) = effect_before
                next_poll = now + WAIT_POLL_S
                previous_poll = None
                continue
            elif not strong_only:
                next_poll = min(next_poll, max(now, release_at))
            else:
                pass

        self.last_wait_deadline = released is None
        # Only time spent in WAIT repays the time saved by earlier visual releases.
        delta_s = WAIT_TIMEOUT_S - (monotonic() - entered)
        self.saved_wait_s = max(0.0, self.saved_wait_s + delta_s)
        episode_delta_s = min(0.0, delta_s) if used_progress_credit else delta_s
        self.episode_saved_wait_s = max(
            0.0, self.episode_saved_wait_s + episode_delta_s
        )
        self.progress_credit = False
        if self.last_wake_change is VisualChange.WEAK or (
            released is not None
            and observed_late_effect
            and self.action_effect_sample is not None
        ):
            self.action_pending = False
        else:
            self._clear_action()
        turn = TURN.get()
        if turn is not None:
            await turn.emit(
                {
                    "type": "wait_timing",
                    "elapsed_ms": (monotonic() - entered) * 1000,
                    "progress": (
                        self.last_wake_change.name if self.last_wake_change else None
                    ),
                }
            )
        return released

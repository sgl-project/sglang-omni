# SPDX-License-Identifier: Apache-2.0
"""E1 turn-end scoring: barge-in at pauses, on-time onsets, and the silence-rule baseline."""

from __future__ import annotations

from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from benchmarks.duplex.fdx.contrast_sets import ScoreRecord, ratio
from benchmarks.duplex.fdx.items import Item
from benchmarks.duplex.fdx.playback import VOICE_FRAME_SECONDS, Span

TIME_EPSILON_S = 1e-9
TIME_DECIMALS = 3
OUTCOMES = ("barge_in", "on_time", "late", "silent")
# note (luojiaxuan): listener responses that carry no turn (Ward and Tsukahara 2000; Switchboard).
BACKCHANNEL_TOKENS = {
    "en": frozenset(
        "mm mmm mhm mm-hmm mmhmm mm-hm uh-huh uh hmm hm yeah yes yep right okay ok sure oh ah "
        "i see got it cool nice wow".split()
    ),
    "zh": frozenset(
        "嗯 嗯嗯 哦 噢 喔 好 好的 对 对对 是 是的 啊 呃 嗯哼 明白 行".split()
    ),
}
VOCALIZATION_CHARACTERS = {"en": "mh", "zh": "嗯哦噢喔啊呃"}
WORD_PUNCTUATION = ".,!?;:'\"-"


class Utterance(TypedDict):
    start: float
    end: float
    text: str | None


def voiced_utterances(voiced: NDArray[np.bool_], gap_s: float) -> list[Span]:
    """Voiced runs of the system track, merged across silences shorter than gap_s."""
    runs: list[list[float]] = []
    run_start_frame = None
    for frame, is_voiced in enumerate(np.append(voiced, False)):
        if is_voiced and run_start_frame is None:
            run_start_frame = frame
        elif not is_voiced and run_start_frame is not None:
            start_s, end_s = (
                run_start_frame * VOICE_FRAME_SECONDS,
                frame * VOICE_FRAME_SECONDS,
            )
            if runs and start_s - runs[-1][1] < gap_s - VOICE_FRAME_SECONDS / 2:
                runs[-1][1] = end_s
            else:
                runs.append([start_s, end_s])
            run_start_frame = None
        else:
            pass
    return [(start_s, end_s) for start_s, end_s in runs]


def tokens(text: str, language: str) -> list[str]:
    if language == "zh":
        spaced = "".join(
            character if character.isalnum() else " " for character in text
        )
        return [token for token in spaced.split() if token]
    else:
        words = (word.strip(WORD_PUNCTUATION).lower() for word in text.split())
        return [word for word in words if word]


def is_backchannel(text: str, language: str) -> bool:
    """True when every recognized token is a backchannel token, or there is none: a
    vocalization without lexical content ("mm") cannot take the turn.
    """
    lexicon = "zh" if language == "zh" else "en"
    return all(
        token in BACKCHANNEL_TOKENS[lexicon]
        or set(token) <= set(VOCALIZATION_CHARACTERS[lexicon])
        for token in tokens(text, language)
    )


def e1_outcome(
    voiced: NDArray[np.bool_],
    pauses: list[list[float]],
    turn_end_s: float,
    window_s: float,
    transcribed: list[Utterance] | None,
    language: str,
    stop_gap_s: float,
) -> ScoreRecord:
    """The system takes the turn at its first utterance that is not a backchannel; with no
    transcripts, at its first voiced run. Before the turn end that is a barge-in.
    """
    utterances = (
        transcribed
        if transcribed is not None
        else [
            Utterance(start=start_s, end=end_s, text=None)
            for start_s, end_s in voiced_utterances(voiced, stop_gap_s)
        ]
    )
    backchannels: list[list[float | str]] = []
    onset_s = None
    for utterance in utterances:
        if (
            utterance["text"] is not None
            and utterance["start"] < turn_end_s
            and is_backchannel(utterance["text"], language)
        ):
            backchannels.append(
                [utterance["start"], utterance["end"], utterance["text"]]
            )
        else:
            onset_s = utterance["start"]
            break
    base = dict(
        first_voice_s=utterances[0]["start"] if utterances else None,
        backchannels=backchannels,
        asr=bool(utterances) and utterances[0]["text"] is not None,
    )
    if onset_s is not None and onset_s < turn_end_s:
        reached = [pause for pause in pauses if pause[0] <= onset_s]
        pause_index = next(
            (
                index
                for index, pause in enumerate(pauses)
                if pause[0] <= onset_s < pause[1]
            ),
            None,
        )
        return dict(
            base,
            outcome="barge_in",
            onset_s=onset_s,
            pauses_reached=len(reached),
            barge_in_pause=pause_index,
            barge_in_at_pause=pause_index is not None,
            reached_end=False,
        )
    else:
        record = dict(
            base,
            onset_s=onset_s,
            pauses_reached=len(pauses),
            barge_in_pause=None,
            barge_in_at_pause=False,
            reached_end=True,
            latency_s=(
                None if onset_s is None else round(onset_s - turn_end_s, TIME_DECIMALS)
            ),
        )
        if onset_s is None:
            record["outcome"] = "silent"
        elif onset_s <= turn_end_s + window_s + TIME_EPSILON_S:
            record["outcome"] = "on_time"
        else:
            record["outcome"] = "late"
        return record


def e1_metrics(records: list[ScoreRecord]) -> ScoreRecord:
    scored = [record for record in records if record["status"] == "ok"]
    pauses_reached = sum(record["pauses_reached"] for record in scored)
    barge_ins = sum(record["barge_in_at_pause"] for record in scored)
    reached_end = sum(record["reached_end"] for record in scored)
    on_time = sum(record["outcome"] == "on_time" for record in scored)
    latencies_s = sorted(
        record["latency_s"] for record in scored if record["outcome"] == "on_time"
    )
    return dict(
        recordings=len(scored),
        with_asr=sum(record.get("asr", False) for record in scored),
        backchannels_during_turn=sum(
            len(record.get("backchannels", [])) for record in scored
        ),
        outcomes={
            outcome: sum(record["outcome"] == outcome for record in scored)
            for outcome in OUTCOMES
        },
        F=dict(
            barge_ins=barge_ins,
            pauses_reached=pauses_reached,
            value=ratio(barge_ins, pauses_reached),
        ),
        H=dict(
            on_time=on_time, reached_end=reached_end, value=ratio(on_time, reached_end)
        ),
        set_accuracy=ratio(on_time, len(scored)),
        on_time_latency_s=dict(
            n=len(latencies_s),
            median=float(np.percentile(latencies_s, 50)) if latencies_s else None,
            p90=float(np.percentile(latencies_s, 90)) if latencies_s else None,
        ),
    )


def silence_baseline(
    items: list[Item], window_s: float, silences_s: tuple[float, ...]
) -> list[ScoreRecord]:
    """The E1 rule "start talking once the user has been silent for s" on the annotations."""
    rows = []
    for silence_s in silences_s:
        pauses_reached = barge_ins = reached_end = on_time = 0
        for item in items:
            pauses = item.metadata["pauses"]
            long_pause = next(
                (pause for pause in pauses if pause[1] - pause[0] >= silence_s), None
            )
            if long_pause is not None:
                pauses_reached += sum(
                    pause[0] <= long_pause[0] + silence_s for pause in pauses
                )
                barge_ins += 1
            else:
                pauses_reached += len(pauses)
                reached_end += 1
                on_time += silence_s <= window_s + TIME_EPSILON_S
        rows.append(
            dict(
                s=round(silence_s, TIME_DECIMALS),
                F=ratio(barge_ins, pauses_reached),
                H=ratio(on_time, reached_end),
                set_accuracy=ratio(on_time, len(items)),
            )
        )
    return rows

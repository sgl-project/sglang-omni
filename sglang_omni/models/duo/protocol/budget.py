# SPDX-License-Identifier: Apache-2.0
"""Deterministic inference windows over a session index.

Ported from the Duo release (inclusionAI/Duo) data/inference_budget.py, data/inference_options.py and data/dataloader_window.py.
"""

from sglang_omni.models.duo.protocol.codec_spec import spec

ROLLING_MEDIA_CACHE_POLICY = "window_evict_persistent_kv_v1"


def conditioning_shared_sections(value: dict[str, object]) -> list[str]:
    layout = value.get("conditioning_layout")
    if layout is None:
        return ["assistant_description", "speech_cue"]
    elif layout == "ntp_description_body_v1":
        return ["assistant_description"]
    else:
        raise ValueError("Unknown conditioning layout: " + str(layout))


def budget_index(
    features: dict[str, object], height: int, width: int, mode: str
) -> dict[str, object]:
    if height <= 0 or width <= 0 or height % 32 or width % 32:
        raise ValueError("Target resolution must be positive and divisible by 32")
    else:
        pass
    geometry = spec(mode)
    shared, plans, cursor = [], {}, 0
    for group in features["text_groups"]:
        if group["start"] != cursor or group["end"] < cursor:
            raise ValueError("Text groups must partition h50 exactly")
        else:
            pass
        cursor = group["end"]
        if group["block"] == -1:
            shared.append(group)
        elif group["block"] >= 0 and group["block"] not in plans:
            plans[group["block"]] = group
        else:
            raise ValueError("Duplicate or invalid conditioning block")
    if (
        cursor != len(features["h50"])
        or [g["section"] for g in shared] != conditioning_shared_sections(features)
        or set(plans) != set(range(len(plans)))
        or not plans
    ):
        raise ValueError(
            "Missing shared/per-block conditioning or invalid h50 coverage"
        )
    else:
        pass
    area = height // 16 * (width // 16) // 4
    video_rows, audio_rows = geometry.latents * area, 2 * geometry.audio_latents
    rows = []
    for k in range(len(plans)):
        g = plans[k]
        if g["section"] not in ("assistant_plan", "assistant_body"):
            raise ValueError("Unexpected Assistant conditioning section")
        else:
            pass
        start, stop = k * geometry.frames, (k + 1) * geometry.frames
        rows.append(
            dict(
                video_rows=video_rows,
                stereo_audio_rows=audio_rows,
                packed_rows=g["end"] - g["start"] + 2 * (video_rows + audio_rows),
                valid_video_weight=float(video_rows),
                valid_audio_weight=float(audio_rows),
                supervised_seconds=geometry.frames / 24,
                start_ms=start * 1000 / 24,
                end_ms=stop * 1000 / 24,
                frame_start=start,
                frame_stop=stop,
            )
        )
    return dict(
        version=1,
        shared_rows=area + sum(g["end"] - g["start"] for g in shared),
        blocks=rows,
    )


def padded_rows(index: dict[str, object], start: int, stop: int) -> int:
    if not 0 <= start < stop <= len(index["blocks"]):
        raise ValueError("Invalid inference window")
    else:
        pass
    rows = index["shared_rows"] + sum(
        block["packed_rows"] for block in index["blocks"][start:stop]
    )
    return (rows + 127) // 128 * 128


def causal_start(index: dict[str, object], block: int, budget: int) -> int:
    if budget < 0 or not 0 <= block < len(index["blocks"]):
        raise ValueError("Invalid inference budget/block")
    elif budget == 0:
        return 0
    elif padded_rows(index, block, block + 1) > budget:
        raise ValueError(
            "max_seq_len cannot fit reference, shared h50 and one complete block"
        )
    else:
        pass
    start = block
    while start and padded_rows(index, start - 1, block + 1) <= budget:
        start -= 1
    return start

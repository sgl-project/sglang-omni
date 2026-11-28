# SPDX-License-Identifier: Apache-2.0
"""Frame-v5 Intent ChatML: User video, Assistant text and the selected h50 spans.

Ported from the Duo release (inclusionAI/Duo) torchtitan/models/duo_realization/modules/intent_conditioning.py.
"""

import json
from pathlib import Path

import numpy as np
from transformers import PreTrainedTokenizerBase, ProcessorMixin

from sglang_omni.models.duo.protocol.codec_spec import FPS, contains
from sglang_omni.models.duo.protocol.intent_tokens import encode_protocol

PROTOCOL = "duplex_frame_chatml_v5"
TEMPLATE_VERSION = "assistant_description_plan_v1"
INTRO = (
    "<chunk_160> You are the assistant in a real-time full-duplex video call.\n"
    "The assistant's visual appearance and scene are described as follows:\n\""
)
INSTRUCTION = (
    '"\nPredict what the assistant should say in the next chunk. Output <wait> '
    "if the assistant is waiting or continuing an unfinished utterance.\n"
)
SPEECH_CUE = "In this chunk, the assistant should say:"
DESCRIPTION_FIELDS = ("appearance", "environment", "initial_pose")


def describe(record: dict[str, object]) -> dict[str, object]:
    """Read existing static metadata, never dialogue or future action descriptions."""
    path = Path(record["canonical"]["source"]["metadata"]).resolve()
    fields = record.get("assistant_description_override")
    if fields is None:
        script = json.loads(path.read_bytes())["script"]
        if script.get("sample_id", record["sample_id"]) != record["sample_id"]:
            raise ValueError("Assistant metadata sample identity differs")
        else:
            pass
        fields = script["assistant"]
    else:
        pass
    if any(
        not isinstance(fields.get(k), str) or not fields[k].strip()
        for k in DESCRIPTION_FIELDS
    ):
        raise ValueError(
            f"Missing Assistant appearance/environment/initial_pose: {path}"
        )
    else:
        pass
    description = " ".join(fields[k].strip() for k in DESCRIPTION_FIELDS)
    if any(t in description for t in ("<|", "<wait>", "<blank>", "<chunk_")):
        raise ValueError("Assistant description contains protocol controls")
    else:
        pass
    return dict(
        text=description,
        fields={k: fields[k] for k in DESCRIPTION_FIELDS},
        source=(
            dict(kind="config_first_frame_description", fields=dict(fields))
            if record.get("assistant_description_override") is not None
            else dict(path=str(path))
        ),
    )


def serialize(
    record: dict[str, object],
    tokenizer: PreTrainedTokenizerBase,
    visuals: dict[tuple[str, int], dict[str, object]],
    mode: str = "planning",
    *,
    stop_block: int | None = None,
    assistant_bodies: dict[int, list[int]] | None = None,
    generation: bool = False,
    context_mode: str = "full_gt",
) -> dict[str, object]:
    """Serialize causal Intent input and select exactly the Realization conditioning rows.

    Selected: static Assistant description, shared speech cue, Assistant body
    for each block. User video/text remains Intent context, not a selected h50
    span. ChatML delimiters, timestamps and the virtual initial wait are omitted
    from the selected matrix. Each body stops before its closing delimiter.
    """
    if context_mode not in ("full_gt", "closed_loop"):
        raise ValueError("Unknown Intent context mode")
    else:
        pass
    blocks, canonical = record["blocks"], record["canonical"]
    stop = len(blocks) - 1 if stop_block is None else stop_block
    if not 0 <= stop < len(blocks):
        raise ValueError("Invalid current block")
    else:
        pass
    description = describe(record)
    (
        input_token_ids,
        selected_token_mask,
        text_groups,
        selected_spans,
        grids,
        patches,
        controls,
        h50_ends,
        messages,
    ) = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    selected_rows = 0
    input_spans = []

    def encoded(value: str) -> list[int]:
        return encode_protocol(tokenizer, value)

    def append(
        part: list[int],
        section: str | None = None,
        block: int = -1,
        *,
        source_section: str | None = None,
        role: str | None = None,
        visual: dict[str, object] | None = None,
    ) -> None:
        nonlocal selected_rows
        part = list(part)
        start = len(input_token_ids)
        input_token_ids.extend(part)
        if part:
            span = dict(
                start=start,
                end=len(input_token_ids),
                block=block,
                role=role or ("assistant" if block >= 0 else "system"),
                section=source_section or section,
            )
            if span["section"] is None:
                raise ValueError("Missing Intent input provenance")
            else:
                pass
            if visual is not None:
                span.update(visual)
            else:
                pass
            input_spans.append(span)
        else:
            pass
        selected_token_mask.extend([section is not None] * len(part))
        if section is not None and part:
            text_groups.append(
                dict(
                    start=selected_rows,
                    end=selected_rows + len(part),
                    role="assistant" if block >= 0 else "system",
                    block=block,
                    phase=block,
                    section=section,
                )
            )
            selected_spans.append(
                dict(
                    start=start, end=len(input_token_ids), section=section, block=block
                )
            )
            selected_rows += len(part)
        else:
            pass

    # Explicit fragment boundaries make the selected token spans unambiguous.
    append(
        encoded(
            "<|im_start|>system\n"
            + INTRO.replace(
                "<chunk_160>",
                getattr(tokenizer, "duplex_chunk_token", "<chunk_160>"),
                1,
            )
        ),
        source_section="system_control",
    )
    append(encoded(description["text"]), "assistant_description")
    append(encoded(INSTRUCTION), source_section="system_instruction")
    append(encoded(SPEECH_CUE), "speech_cue")
    append(
        encoded("<|im_end|>\n<|im_start|>assistant\n<wait><|im_end|>\n"),
        source_section="virtual_initial_wait",
        role="assistant",
    )
    messages.extend(
        [
            dict(
                role="system",
                content=INTRO + description["text"] + INSTRUCTION + SPEECH_CUE,
            ),
            dict(role="assistant", content="<wait>"),
        ]
    )
    for k, b in enumerate(blocks[: stop + 1]):
        include_user = context_mode == "full_gt" or k < stop
        if include_user:
            spec = visuals["user", k]
            grids.append(spec["grid"])
            patches.append(spec["patches"])
            video = visual_payload(b, spec)
            user = body_ids(canonical, b, "user", mode, tokenizer)
            # Keep the original encoded fragments intact; annotations never retokenize.
            prefix = encoded("<|im_start|>user\n" + video)
            pad = tokenizer.convert_tokens_to_ids("<|video_pad|>")
            offset = len(input_token_ids)
            video_rows = [offset + i for i, token in enumerate(prefix) if token == pad]
            append(
                prefix,
                block=k,
                source_section="user_video_context",
                role="user",
                visual=dict(
                    frame_start=b["frame_start"],
                    frame_stop=b["frame_stop"],
                    start_ms=b["start_ms"],
                    end_ms=b["end_ms"],
                    video_grid_thw=spec["grid"],
                    video_token_rows=video_rows,
                ),
            )
            append(user, block=k, source_section="user_body", role="user")
            append(
                encoded("<|im_end|>\n<|im_start|>assistant\n"),
                block=k,
                source_section="user_to_assistant_separator",
                role="protocol",
            )
        else:
            append(
                encoded("<|im_start|>assistant\n"),
                block=k,
                source_section="assistant_generation_start",
                role="protocol",
            )
        body = (
            []
            if generation and k == stop
            else (
                list(assistant_bodies[k])
                if assistant_bodies is not None and k in assistant_bodies
                else body_ids(canonical, b, "assistant", mode, tokenizer)
            )
        )
        if not body and not (generation and k == stop):
            raise ValueError("Empty Assistant body")
        else:
            pass
        append(body, "assistant_plan", k)
        h50_ends.append(selected_rows)
        controls.append(
            tokenizer.decode(
                body, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
        )
        if include_user:
            messages.append(
                dict(
                    role="user",
                    content=video + tokenizer.decode(user, skip_special_tokens=False),
                )
            )
        else:
            pass
        messages.append(dict(role="assistant", content=controls[-1], open=k == stop))
        if k < stop:
            append(
                encoded("<|im_end|>\n"),
                block=k,
                source_section="assistant_message_end",
                role="protocol",
            )
        else:
            pass
    return dict(
        input_ids=input_token_ids,
        input_spans=input_spans,
        keep=selected_token_mask,
        text_groups=text_groups,
        h50_ends=h50_ends,
        controls=controls,
        messages=messages,
        video_grid_thw=grids,
        patches=patches,
        protocol=PROTOCOL,
        selected_spans=selected_spans,
        assistant_description=description,
        template_version=TEMPLATE_VERSION,
    )


def speech_ids(
    canonical: dict[str, object], block: dict[str, object], role: str, mode: str
) -> list[int]:
    key = "start_ms" if role == "assistant" and mode == "planning" else "commit_ms"
    return [
        int(t["token_id"])
        for t in canonical["text_tokens"]
        if t["role"] == role and contains(block, t[key])
    ]


def body_ids(
    canonical: dict[str, object],
    block: dict[str, object],
    role: str,
    mode: str,
    tokenizer: PreTrainedTokenizerBase,
) -> list[int]:
    # Only the clock changes. Keep natural IDs and the original emotion placement.
    input_token_ids = speech_ids(canonical, block, role, mode)
    if not input_token_ids:
        input_token_ids = encode_protocol(
            tokenizer, "<blank>" if role == "user" else "<wait>"
        )
    else:
        pass
    tag = emotion(canonical, block, role, mode)
    emotion_ids = encode_protocol(tokenizer, tag)
    return (
        input_token_ids + emotion_ids
        if role == "user"
        else emotion_ids + input_token_ids
    )


def visual_patch(processor: ProcessorMixin, rgb: np.ndarray) -> dict[str, object]:
    """One independent codec block; temporal padding repeats only its last frame."""
    frames = len(rgb)
    if frames not in (4, 5, 17):
        raise ValueError(
            "Intent visual observation must contain a complete codec block"
        )
    else:
        pass
    if frames % 2:
        rgb = np.concatenate([rgb, rgb[-1:]], axis=0)
    else:
        pass
    result = processor.video_processor(
        videos=[rgb], do_sample_frames=False, return_tensors="pt"
    )
    grid = result["video_grid_thw"][0].tolist()
    if len(grid) != 3 or grid[0] != (frames + 1) // 2:
        raise ValueError(f"Unexpected Intent temporal patch count, got {grid}")
    else:
        pass
    return dict(
        patches=result["pixel_values_videos"].cpu().contiguous(),
        grid=grid,
        merge=int(processor.video_processor.merge_size),
    )


def visual_payload(block: dict[str, object], spec: dict[str, object]) -> str:
    t, h, w = spec["grid"]
    count = h * w // spec["merge"] ** 2
    if t != (block["frame_stop"] - block["frame_start"] + 1) // 2 or count < 1:
        raise ValueError("Invalid codec-block visual grid")
    else:
        pass
    return "".join(
        f"<{min(block['frame_start'] + 2 * j + 1, block['frame_stop'] - 1) / FPS:.1f} seconds>"
        + "<|vision_start|>"
        + "<|video_pad|>" * count
        + "<|vision_end|>"
        for j in range(t)
    )


def emotion(
    canonical: dict[str, object], block: dict[str, object], role: str, mode: str
) -> str:
    meta = canonical.get("emotions", {})
    events = meta.get("attachments", meta.get("turns", []))
    result = []
    for item in events:
        if item.get("role") != role or not item.get("usable_for_training"):
            continue
        else:
            pass
        token = item.get("user_token" if role == "user" else "assistant_token")
        if not token:
            continue
        else:
            pass
        timestamp = item.get(
            "commit_ms" if role == "user" else "assistant_target_commit_ms"
        )
        if role == "assistant" and mode == "planning":
            # Move the existing emotion attachment with the token(s) that the
            # original serializer put immediately after it, not to every block.
            candidates = [
                t["start_ms"]
                for t in canonical["text_tokens"]
                if t["role"] == role
                and t.get("turn_id") == item.get("turn_id")
                and t["commit_ms"] == timestamp
            ]
            timestamp = min(candidates) if candidates else timestamp
        else:
            pass
        if timestamp is not None and block["start_ms"] <= timestamp < block["end_ms"]:
            result.append(token)
        else:
            pass
    return "".join(result)

# SPDX-License-Identifier: Apache-2.0
"""Frame-v5 Realization sequence layout, packing and device finalization.

Ported from the Duo release (inclusionAI/Duo) data/dataloader_realization.py and data/dataloader_realization_sequence.py.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import torch

from sglang_omni.models.duo.protocol.budget import conditioning_shared_sections

PROTOCOL = "duplex_frame_chatml_v5"


@dataclass(frozen=True)
class RealizationSequence:
    video: torch.Tensor
    audio: torch.Tensor
    text: torch.Tensor
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    text_indices: torch.Tensor
    positions: torch.Tensor
    tags: torch.Tensor
    roles: torch.Tensor
    time_ids: torch.Tensor
    video_weights: torch.Tensor
    audio_weights: torch.Tensor
    groups: tuple[dict[str, object], ...]
    text_groups: tuple[dict[str, object], ...]
    samples: tuple[dict[str, object], ...]
    seeds: tuple[int, ...]
    refiner_text: torch.Tensor
    refiner_groups: tuple[dict[str, object], ...]
    text_selection: torch.Tensor

    @property
    def device(self) -> torch.device:
        return self.video.device

    @property
    def length(self) -> int:
        return len(self.tags)

    def with_media(
        self, video: torch.Tensor, audio: torch.Tensor
    ) -> RealizationSequence:
        if video.shape != self.video.shape or audio.shape != self.audio.shape:
            raise ValueError("Media row shape differs")
        else:
            pass
        return replace(self, video=video, audio=audio)

    def select(
        self,
        predicate: Callable[[dict[str, object]], bool],
        *,
        rename: dict[str, str] | None = None,
        multiple: int = 128,
    ) -> RealizationSequence:
        """Select complete semantic groups, preserving patch/channel ordering."""
        selected = [g for g in self.groups if g["kind"] != "padding" and predicate(g)]
        positions, groups, cursor = [], [], 0
        for g in selected:
            ids = torch.arange(g["start"], g["end"], device=self.device)
            positions.append(ids)
            groups.append(
                dict(
                    g,
                    start=cursor,
                    end=cursor + len(ids),
                    kind=(rename or {}).get(g["kind"], g["kind"]),
                )
            )
            cursor += len(ids)
        ids = (
            torch.cat(positions)
            if positions
            else torch.empty(0, dtype=torch.long, device=self.device)
        )
        length = max(multiple, math.ceil(cursor / multiple) * multiple)
        remap = torch.full((self.length,), -1, device=self.device, dtype=torch.long)
        remap[ids] = torch.arange(cursor, device=self.device)
        outputs = {}
        for name in ("video", "audio", "text"):
            old = getattr(self, name + "_indices")
            keep = remap[old] >= 0
            outputs[name] = getattr(self, name)[:, keep]
            outputs[name + "_indices"] = remap[old[keep]]
            if name == "text":
                outputs["text_selection"] = self.text_selection[keep]
            else:
                pass
            if name != "text":
                outputs[name + "_weights"] = getattr(self, name + "_weights")[keep]
            else:
                pass
        pos = torch.zeros(length, 3, device=self.device, dtype=self.positions.dtype)
        tags = torch.zeros(length, device=self.device, dtype=torch.long)
        roles = torch.full_like(tags, -1)
        times = torch.zeros_like(tags)
        pos[:cursor], tags[:cursor], roles[:cursor], times[:cursor] = (
            self.positions[ids],
            self.tags[ids],
            self.roles[ids],
            self.time_ids[ids],
        )
        if length > cursor:
            groups.append(
                dict(sample=-1, block=-1, kind="padding", start=cursor, end=length)
            )
        else:
            pass
        tg = []
        textcursor = 0
        for g in groups:
            if g["kind"] in ("shared", "text"):
                n = g["end"] - g["start"]
                tg.append(dict(g, start=textcursor, end=textcursor + n))
                textcursor += n
            else:
                pass
        return replace(
            self,
            **outputs,
            positions=pos,
            tags=tags,
            roles=roles,
            time_ids=times,
            groups=tuple(groups),
            text_groups=tuple(tg),
        )


def materialize_realization(
    prepared: dict[str, object], device: torch.device | str
) -> tuple[dict[str, RealizationSequence], tuple[()], dict[str, object]]:
    x = prepared["inputs"]
    device = torch.device(device)

    def to(t: torch.Tensor) -> torch.Tensor:
        return t.to(device, non_blocking=t.is_pinned())

    vi = to(x["img_pos_info"]["position_ids"])
    ai = to(x["audio_pos_info"]["position_ids"])
    ti = to(x["text_pos_info"]["position_ids"])
    sequence = RealizationSequence(
        video=to(x["x"])[:, vi].clone(),
        audio=to(x["audio_x"])[:, ai].clone(),
        text=to(x["prompt_embeds"])[None],
        video_indices=vi,
        audio_indices=ai,
        text_indices=ti,
        positions=to(x["img_position_ids"])[0],
        tags=to(x["token_tags"]).clamp_min(0),
        roles=to(x["role_ids"]),
        time_ids=to(x["inverse_indices"]),
        video_weights=to(prepared["weights"][0]),
        audio_weights=to(prepared["weights"][1]),
        groups=tuple(dict(g) for g in prepared["layout"]["groups"]),
        text_groups=tuple(dict(g) for g in prepared["layout"]["refiner_groups"]),
        samples=tuple(dict(g) for g in prepared["layout"]["samples"]),
        seeds=tuple(n["seed"] for n in prepared["noise"]),
        refiner_text=to(x["prompt_embeds"])[None],
        refiner_groups=tuple(dict(g) for g in prepared["layout"]["refiner_groups"]),
        text_selection=torch.arange(len(ti), device=device),
    )
    return {"sequence": sequence}, (), prepared["layout"]


def video_rows(z: torch.Tensor) -> torch.Tensor:
    c, t, h, w = z.shape
    if c != 24 or h % 2 or w % 2:
        raise ValueError("expected [24,T,even H,even W] video latent")
    else:
        pass
    return (
        z.reshape(c, t, h // 2, 2, w // 2, 2).permute(1, 2, 4, 0, 3, 5).reshape(-1, 96)
    )


def media_rows(media: dict[str, torch.Tensor]) -> tuple[int, int]:
    _, t, h, w = media["video"].shape
    return t * h * w // 4, media["audio"].shape[0] * media["audio"].shape[-1]


def block_seed(seed: int, sample_id: str, block: int) -> int:
    return int(
        hashlib.sha256(f"{seed}:{sample_id}:{block}".encode()).hexdigest()[:15], 16
    )


def session_stats(session: dict[str, object]) -> dict[str, object]:
    rows = (
        len(session["h50"])
        + session["reference"].shape[-2] * session["reference"].shape[-1] // 4
    )
    video_weight = audio_weight = seconds = 0.0
    for block in session["blocks"]:
        block_media = block["assistant"]
        rows += 2 * sum(media_rows(block_media))
        video_weight += float(block_media["video_weight"].sum()) * (
            block_media["video"].shape[-2] * block_media["video"].shape[-1] // 4
        )
        audio_weight += float(block_media["audio_weight"].sum()) * 2
        seconds += (block["end_ms"] - block["start_ms"]) / 1000
    return dict(
        packed_rows=rows,
        padded_rows=math.ceil(rows / 128) * 128,
        target_blocks=len(session["blocks"]),
        valid_video_weight=video_weight,
        valid_audio_weight=audio_weight,
        supervised_seconds=seconds,
        duration_ms=session["blocks"][-1]["end_ms"] - session["blocks"][0]["start_ms"],
    )


def prepare_sequence(
    sessions: list[tuple[dict[str, object], bool]],
    *,
    seed: int,
    max_seq_len: int,
    position_builder: Callable[[dict[str, object]], torch.Tensor],
    sample_seeds: list[int] | None = None,
    target_blocks: list[set[int]] | None = None,
    layout: str = "compact",
    inference_mode: str | None = None,
) -> dict[str, object]:
    """Materialize deterministic CPU tensors; retain only small noise recipes."""
    if (
        not sessions
        or layout not in ("compact", "plain")
        or inference_mode not in (None, "bidirectional")
    ):
        raise ValueError("Invalid sessions/layout")
    else:
        pass
    if sample_seeds is not None and (
        len(sample_seeds) != len(sessions)
        or any(type(s) is not int or s < 0 for s in sample_seeds)
    ):
        raise ValueError("Expected one nonnegative seed per conversation occurrence")
    else:
        pass
    groups = []
    refiner_groups = []
    media = []
    text_layout = []
    h50_segments = []
    infos = []
    sample_lens = []
    sequence_cursor = 0
    h50_cursor = 0
    for sample_index, (session, valid) in enumerate(sessions):
        if session.get("protocol") != PROTOCOL:
            raise ValueError("Expected frame-v5 features")
        else:
            pass
        block_count = len(session["blocks"])
        h50 = session["h50"]
        text_groups = session["text_groups"]
        if not block_count or h50.ndim != 2 or h50.shape[1] != 5120:
            raise ValueError("Invalid conversation features")
        else:
            pass
        ends = [group["end"] for group in text_groups]
        if [group["start"] for group in text_groups] != [0] + ends[:-1] or ends[
            -1
        ] != len(h50):
            raise ValueError("Text spans must partition h50 exactly")
        else:
            pass
        shared = [group for group in text_groups if group["block"] == -1]
        plans = {group["block"]: group for group in text_groups if group["block"] >= 0}
        expected_shared = conditioning_shared_sections(session)
        if (
            [group["section"] for group in shared] != expected_shared
            or set(plans) != set(range(block_count))
            or len(text_groups) != block_count + len(expected_shared)
        ):
            raise ValueError(
                "Expected declared shared spans and one Assistant body per block"
            )
        else:
            pass
        selected = (
            set(range(block_count))
            if target_blocks is None
            else set(target_blocks[sample_index])
        )
        if any(type(k) is not int or not 0 <= k < block_count for k in selected):
            raise ValueError("Invalid noisy block selection")
        else:
            pass
        clean_count = session.get("clean_blocks", block_count)
        if type(clean_count) is not int or not 0 <= clean_count <= block_count:
            raise ValueError("Invalid generated clean prefix")
        else:
            pass
        if inference_mode == "bidirectional":
            if clean_count != 0 or selected != set(range(block_count)):
                raise ValueError(
                    "Joint inference requires every noisy block and no clean copies"
                )
            else:
                pass
        elif clean_count < block_count and selected != {clean_count}:
            raise ValueError("Inference selects exactly the next block")
        else:
            pass
        start = sequence_cursor
        h50_segments.append(h50)
        for group in text_groups:
            if group["start"] == group["end"]:
                continue
            else:
                pass
            refiner_groups.append(
                dict(
                    group,
                    sample=sample_index,
                    kind="shared" if group["block"] < 0 else "text",
                    start=h50_cursor + group["start"],
                    end=h50_cursor + group["end"],
                )
            )

        def add_text(text_group: dict[str, object]) -> None:
            nonlocal sequence_cursor
            length = text_group["end"] - text_group["start"]
            if length == 0:
                return
            else:
                pass
            sequence_group = dict(
                text_group,
                sample=sample_index,
                kind="shared" if text_group["block"] < 0 else "text",
                start=sequence_cursor,
                end=sequence_cursor + length,
            )
            groups.append(sequence_group)
            text_layout.append(
                (
                    sequence_group,
                    h50_cursor + text_group["start"],
                    h50_cursor + text_group["end"],
                )
            )
            sequence_cursor += length

        def add_media(block_index: int, kind: str) -> None:
            nonlocal sequence_cursor
            if kind == "reference":
                ref = session["reference"]
                if ref.ndim != 4 or ref.shape[1] != 1:
                    raise ValueError("Invalid reference latent")
                else:
                    pass
                block = dict(start_ms=0.0)
                block_media = dict(
                    video=ref,
                    audio=torch.empty(2, 32, 0),
                    video_weight=torch.zeros(1),
                    audio_weight=torch.empty(0),
                    video_spans=[[0.0, 0.0]],
                )
            else:
                block = session["blocks"][block_index]
                block_media = block["assistant"]
            video_row_count, audio_row_count = media_rows(block_media)
            video_slice = slice(sequence_cursor, sequence_cursor + video_row_count)
            audio_slice = slice(video_slice.stop, video_slice.stop + audio_row_count)
            group = dict(
                sample=sample_index,
                block=block_index,
                phase=block_index,
                role="assistant",
                kind=kind,
                video_shape=tuple(block_media["video"].shape[1:]),
                start_ms=block["start_ms"],
                end_ms=block.get("end_ms", block["start_ms"]),
            )
            preparation = session.get("preparation", {})
            group["valid_end_ms"] = (
                min(group["end_ms"], preparation["original_frames"] * 1000 / 24)
                if preparation.get("tail_policy") == "pad"
                else group["end_ms"]
            )
            groups.append(
                dict(
                    group,
                    start=video_slice.start,
                    end=video_slice.stop,
                    modality="video",
                )
            )
            if audio_row_count:
                groups.append(
                    dict(
                        group,
                        start=audio_slice.start,
                        end=audio_slice.stop,
                        modality="audio",
                    )
                )
            else:
                pass
            media.append(
                (
                    sample_index,
                    session,
                    block_index,
                    block,
                    kind,
                    valid,
                    block_media,
                    video_slice,
                    audio_slice,
                )
            )
            sequence_cursor = audio_slice.stop

        # Physical row order for one TRAINING conversation:
        # [reference][shared h50: description + cue][clean A/V 0...n-1]
        # [Assistant h50 0][noisy A/V 0][Assistant h50 1][noisy A/V 1]...
        # Each A/V group stores video rows first, then both audio channels.
        # In INFERENCE, clean rows contain only generated blocks 0...k-1;
        # selected={k} adds only the current noisy block. User media is never
        # present in this sequence. Visibility is defined by masks.visible,
        # independently of this storage order.
        if layout == "plain":
            for group in text_groups:
                add_text(group)
        else:
            pass
        add_media(-1, "reference")
        if layout == "compact":
            for group in shared:
                add_text(group)
        else:
            pass
        for block_index in range(clean_count):
            add_media(block_index, "clean")
        for block_index in range(block_count):
            if layout == "compact":
                add_text(plans[block_index])
            else:
                pass
            if block_index in selected:
                add_media(block_index, "noisy")
            else:
                pass
        sample_lens.append(sequence_cursor - start)
        h50_cursor += len(h50)
        infos.append(
            dict(
                sample_id=session["sample_id"],
                padding=not valid,
                unit="conversation",
                block_id=min(selected) if selected else 0,
                target_blocks=sorted(selected),
                start_ms=session["blocks"][0]["start_ms"],
                end_ms=session["blocks"][-1]["end_ms"],
                text_rows=len(h50),
                sequence_rows=sequence_cursor - start,
                **{
                    k: v
                    for k, v in session_stats(session).items()
                    if k != "target_blocks"
                },
            )
        )
    live_rows = sequence_cursor
    padded_rows = math.ceil(live_rows / 128) * 128
    if max_seq_len < 0 or (max_seq_len and padded_rows > max_seq_len):
        raise ValueError(
            f"Conversation pack requires {padded_rows} rows > {max_seq_len}; no truncation"
        )
    else:
        pass
    if padded_rows > live_rows:
        groups.append(
            dict(
                sample=-1,
                kind="padding",
                role="padding",
                block=-1,
                phase=-1,
                start=live_rows,
                end=padded_rows,
            )
        )
    else:
        pass
    video_input = torch.zeros(1, padded_rows, 96)
    audio_input = torch.zeros(1, padded_rows, 32)
    position_metadata = dict(total_rows=padded_rows, text=[], media=[])
    token_tags = torch.full((padded_rows,), -1, dtype=torch.long)
    role_ids = token_tags.clone()
    timestep_indices = torch.zeros(padded_rows, dtype=torch.long)
    text_positions = torch.empty(h50_cursor, dtype=torch.long)
    video_positions, audio_positions = [], []
    video_weights, audio_weights, noise = [], [], []
    video_offset = audio_offset = 0
    for group, lo, hi in text_layout:
        indices = torch.arange(group["start"], group["end"])
        text_positions[lo:hi] = indices
        token_tags[indices] = 1
        text_metadata = dict(
            sample=group["sample"],
            kind=group["kind"],
            start=group["start"],
            end=group["end"],
        )
        if group["kind"] != "shared":
            role_ids[indices] = 1
            text_metadata["start_ms"] = sessions[group["sample"]][0]["blocks"][
                group["block"]
            ]["start_ms"]
        else:
            pass
        position_metadata["text"].append(text_metadata)
    for (
        sample_index,
        session,
        block_index,
        block,
        kind,
        valid,
        block_media,
        vs,
        aus,
    ) in media:
        cv = video_rows(block_media["video"]).float()
        ca = block_media["audio"].permute(0, 2, 1).reshape(-1, 32).float()
        video_input[0, vs] = cv
        audio_input[0, aus] = ca
        vp, ap = torch.arange(vs.start, vs.stop), torch.arange(aus.start, aus.stop)
        video_positions.append(vp)
        audio_positions.append(ap)
        token_tags[vp], token_tags[ap] = 0, 2
        role_ids[vs.start : aus.stop] = 1
        spatial = block_media["video"].shape[-2] * block_media["video"].shape[-1] // 4
        vw = block_media["video_weight"].float().repeat_interleave(spatial)
        aw = block_media["audio_weight"].float().repeat(2)
        if kind == "noisy":
            noise.append(
                dict(
                    video=(vs.start, vs.stop),
                    audio=(aus.start, aus.stop),
                    video_target=(video_offset, video_offset + len(cv)),
                    audio_target=(audio_offset, audio_offset + len(ca)),
                    seed=block_seed(
                        seed if sample_seeds is None else sample_seeds[sample_index],
                        session["sample_id"],
                        block.get("source_block_id", block_index),
                    ),
                )
            )
            timestep_indices[vs.start : aus.stop] = len(noise)
        else:
            pass
        video_weights.append(vw if kind == "noisy" and valid else vw * 0)
        audio_weights.append(aw if kind == "noisy" and valid else aw * 0)
        video_offset += len(cv)
        audio_offset += len(ca)
        frames, height, width = block_media["video"].shape[1:]
        position_metadata["media"].append(
            dict(
                video_rows=(vs.start, vs.stop),
                audio_rows=(aus.start, aus.stop),
                video_shape=(frames, height, width),
                video_spans=block_media["video_spans"],
                audio_steps=block_media["audio"].shape[-1],
                start_ms=block["start_ms"],
            )
        )
    position_ids = position_builder(position_metadata)
    if (
        not isinstance(position_ids, torch.Tensor)
        or position_ids.device.type != "cpu"
        or position_ids.ndim != 2
        or len(position_ids) != padded_rows
    ):
        raise ValueError(
            "Position builder must return a CPU matrix with one row per sequence token"
        )
    else:
        pass
    vp, ap = torch.cat(video_positions), torch.cat(audio_positions)
    vw, aw = torch.cat(video_weights), torch.cat(audio_weights)
    cumulative = [0]
    for h50 in h50_segments:
        cumulative.append(cumulative[-1] + len(h50))
    inputs = dict(
        x=video_input,
        audio_x=audio_input,
        role_ids=role_ids,
        img_position_ids=position_ids[None],
        inverse_indices=timestep_indices,
        update_mask=vw > 0,
        token_tags=token_tags,
        prompt_embeds=torch.cat(h50_segments),
        img_pos_info={"position_ids": vp},
        audio_pos_info={"position_ids": ap},
        text_pos_info={"position_ids": text_positions},
        refiner_packed_seq_params=dict(
            cu_seqlens_q=torch.tensor(cumulative, dtype=torch.int32),
            max_seqlen_q=max(map(len, h50_segments)),
        ),
        sample_lens=torch.tensor(sample_lens, dtype=torch.int32),
        skip_mask_out_condition=True,
    )
    return dict(
        inputs=inputs,
        weights=(vw, aw),
        noise=noise,
        target_rows=(video_offset, audio_offset),
        layout=dict(
            samples=infos,
            total_rows=padded_rows,
            live_rows=live_rows,
            padding_rows=padded_rows - live_rows,
            groups=groups,
            refiner_groups=refiner_groups,
            layout=layout,
        ),
    )

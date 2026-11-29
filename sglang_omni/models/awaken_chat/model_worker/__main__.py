# SPDX-License-Identifier: Apache-2.0
"""Advance independent Awaken conversations on shared Qwen and codec weights."""

import sys
from collections import deque
from multiprocessing.connection import Connection

import numpy as np
import torch
from awaken_chat.codec.detokenizer import AudioDetokenizer
from awaken_chat.codec.streaming import StreamingDetokSession
from awaken_chat.frame import (
    AUDIO,
    FRAME_HZ,
    SAMPLES_PER_FRAME_IN,
    SR_IN,
    TEXT,
    system_prompt,
)
from awaken_chat.inference.params import LIVE, SessionLimits
from awaken_chat.inference.sampling import apply_repetition_penalty
from awaken_chat.models.ear import MAX_SESSION_S, StreamingEar
from awaken_chat.models.loaders import LoadedModel, load_model
from decoder_slots import DecoderSlots

# note (wirybeaver): Match the live renderer's maximum voiced run before flushing HiFT.
MAX_VOCODER_TOKENS = 300
FrameOutput = tuple[str, bytes, bool]
WorkerResult = tuple[str | None, list[FrameOutput]]


def pcm16(samples: torch.Tensor) -> bytes:
    waveform = samples.numpy()
    if not np.isfinite(waveform).all():
        raise ValueError("Awaken vocoder produced nonfinite waveform samples")
    else:
        return (waveform.clip(-1, 1) * 32767).astype("<i2").tobytes()


class AwakenConversation:
    def __init__(
        self,
        model: LoadedModel,
        codec: AudioDetokenizer,
        slot: int,
        position: int,
        seed: int | None,
    ) -> None:
        self.codec = codec
        self.slot = slot
        self.position = position
        self.generator = torch.Generator(device=model.device)
        if seed is None:
            self.generator.seed()
        else:
            self.generator.manual_seed(seed % (1 << 64))
        self.ear = StreamingEar(model.model.ear, model.feature_extractor)
        self.vocoder: StreamingDetokSession | None = None
        self.text_id = TEXT.pad
        self.audio_ids = [AUDIO.pad] * model.model.group_size
        self.recent_text: deque[int] = deque(maxlen=LIVE.text_rep_window)
        self.voicing = False
        self.depth_position = 0
        self.silent_tokens = 0

    def features(self, microphone_pcm: bytes, end_of_input: bool) -> list[torch.Tensor]:
        microphone = (
            np.frombuffer(microphone_pcm, dtype="<i2").astype(np.float32) / 32768
        )
        total_samples = self.ear.n_track + microphone.size
        total_frames = (
            total_samples + SAMPLES_PER_FRAME_IN - 1
        ) // SAMPLES_PER_FRAME_IN
        remaining_frames = total_frames - self.ear.next_frame
        if end_of_input and remaining_frames:
            # note (wirybeaver): Right context completes the last real frame without adding another model step.
            microphone = np.pad(
                microphone,
                (0, (total_frames + 1) * SAMPLES_PER_FRAME_IN - total_samples),
            )
        else:
            pass
        if self.ear.n_track + microphone.size > MAX_SESSION_S * SR_IN:
            raise ValueError("context_exhausted: Awaken streaming ear is full")
        else:
            return self.ear.feed(microphone)[:remaining_frames]

    def sample(
        self, logits: torch.Tensor, temperature: float, top_k: int
    ) -> torch.Tensor:
        values, indices = logits.float().topk(top_k)
        probabilities = torch.softmax(values / temperature, dim=-1)
        choice = torch.multinomial(probabilities, 1, generator=self.generator)
        return indices[choice].squeeze(0)

    def begin_frame(self) -> None:
        if self.voicing:
            self.voicing = self.audio_ids[0] != AUDIO.eos
        elif TEXT.is_content(self.text_id):
            self.voicing = True
            self.depth_position = 0
            self.silent_tokens = 0
            self.audio_ids = [AUDIO.bos] * len(self.audio_ids)
        else:
            self.audio_ids = [AUDIO.pad] * len(self.audio_ids)

    def sample_text(self, logits: torch.Tensor) -> torch.Tensor:
        logits = apply_repetition_penalty(
            logits[None], self.recent_text, LIVE.text_rep_penalty
        )[0]
        in_burst = TEXT.is_content(self.text_id)
        if self.voicing and not in_burst:
            logits[: TEXT.first_special] = float("-inf")
        else:
            pass
        return self.sample(
            logits,
            LIVE.burst_temperature if in_burst else LIVE.text_temperature,
            LIVE.burst_top_k if in_burst else LIVE.text_top_k,
        )

    def needs_speech_codes(self, text_id: int, depth_limit: int) -> bool:
        self.text_id = text_id
        if TEXT.is_content(self.text_id):
            self.recent_text.append(self.text_id)
        else:
            pass
        if not self.voicing:
            return False
        elif (
            self.text_id == TEXT.pad
            or self.depth_position + len(self.audio_ids) > depth_limit
        ):
            self.text_id = TEXT.pad
            self.audio_ids = [AUDIO.eos] * len(self.audio_ids)
            return False
        else:
            return True

    def finish_audio(self) -> bytes:
        if self.vocoder is None:
            return b""
        else:
            samples = self.vocoder.flush()
            self.vocoder = None
            return pcm16(samples)

    def render(self) -> bytes:
        if not all(AUDIO.is_code(token) for token in self.audio_ids):
            return self.finish_audio()
        else:
            pass
        if self.vocoder is None:
            self.vocoder = self.codec.stream_session()
        else:
            pass
        audio = pcm16(self.vocoder.push(self.audio_ids))
        if len(self.vocoder.tokens) >= MAX_VOCODER_TOKENS:
            audio += self.finish_audio()
        else:
            pass
        return audio


class AwakenBatch:
    """Advance one frame per ready session, then decode the voiced rows together."""

    def __init__(
        self, model: LoadedModel, codec: AudioDetokenizer, capacity: int
    ) -> None:
        self.model = model
        self.codec = codec
        limits = SessionLimits()
        self.backbone = DecoderSlots(
            model.model.language_model.model, capacity, limits.backbone_len
        )
        self.depth = DecoderSlots(
            model.model.depth.crq_transformer, capacity, limits.depth_len
        )
        self.sessions: dict[int, AwakenConversation] = {}
        self.quiet_codes = sorted(AUDIO.quiet)

    def open(self, slot: int, instructions: str, seed: int | None) -> None:
        ids = self.model.prompt_ids(system_prompt(instructions))
        position = self.backbone.prefill(slot, ids)
        self.sessions[slot] = AwakenConversation(
            self.model, self.codec, slot, position, seed
        )

    def generate(
        self, sessions: list[AwakenConversation], features: list[torch.Tensor]
    ) -> None:
        model = self.model.model
        device = self.model.device
        text_ids = torch.tensor([s.text_id for s in sessions], device=device)
        audio_ids = torch.tensor([s.audio_ids for s in sessions], device=device)
        text_embeddings = model.embed_text(text_ids)
        embeddings = model.frame_input(
            text_embeddings, audio_ids, torch.stack(features)
        )
        hidden = self.backbone.step(
            [s.slot for s in sessions], [s.position for s in sessions], embeddings
        )
        logits = model.language_model.lm_head(hidden)
        depth_limit = min(
            self.depth.max_tokens,
            int(LIVE.max_utterance_s * FRAME_HZ) * model.group_size,
        )
        text_ids = torch.stack(
            [
                session.sample_text(row)
                for session, row in zip(sessions, logits, strict=True)
            ]
        ).tolist()
        voiced_rows = []
        for row, (session, text_id) in enumerate(zip(sessions, text_ids, strict=True)):
            session.position += 1
            if session.needs_speech_codes(text_id, depth_limit):
                voiced_rows.append(row)
            else:
                pass
        if not voiced_rows:
            return
        else:
            voices = [sessions[row] for row in voiced_rows]
        depth = model.depth
        groups = depth.expand(
            hidden[voiced_rows],
            text_embeddings[voiced_rows],
            audio_ids[voiced_rows, -1],
        )
        for column in range(model.group_size):
            inputs = depth.input_matching(groups[:, column])
            hidden = self.depth.step(
                [s.slot for s in voices], [s.depth_position for s in voices], inputs
            )
            logits = depth.lm_head(depth.output_matching(hidden))
            tokens = []
            for row, session in enumerate(voices):
                if session.silent_tokens >= LIVE.max_silent_run:
                    logits[row, self.quiet_codes] = float("-inf")
                else:
                    pass
                token = session.sample(
                    logits[row], LIVE.audio_temperature, LIVE.audio_top_k
                )
                tokens.append(token)
            sampled = torch.stack(tokens)
            for session, token in zip(voices, sampled.tolist(), strict=True):
                session.silent_tokens = (
                    session.silent_tokens + 1 if token in AUDIO.quiet else 0
                )
                session.depth_position += 1
                session.audio_ids[column] = token
            if column + 1 < model.group_size:
                groups[:, column + 1] += depth.embed(sampled)
            else:
                pass
        for session in voices:
            if AUDIO.eos in session.audio_ids:
                session.audio_ids = [AUDIO.eos] * model.group_size
            else:
                pass

    def append(self, units: list[tuple[int, bytes, bool]]) -> list[WorkerResult]:
        replies: list[WorkerResult] = [(None, []) for _ in units]
        pending: dict[int, list[torch.Tensor]] = {}
        for row, (slot, pcm, eos) in enumerate(units):
            session = self.sessions[slot]
            try:
                features = session.features(pcm, eos)
                if session.position + len(features) > self.backbone.max_tokens:
                    raise ValueError("context_exhausted: Awaken backbone cache is full")
                else:
                    pending[row] = features
            except (ValueError, RuntimeError) as exc:
                replies[row] = (str(exc), [])
        for frame in range(max(map(len, pending.values()), default=0)):
            active = []
            features = []
            for row, available in pending.items():
                if replies[row][0] or frame >= len(available):
                    continue
                else:
                    session = self.sessions[units[row][0]]
                session.begin_frame()
                try:
                    text = (
                        self.model.tokenizer.decode([session.text_id])
                        if TEXT.is_content(session.text_id)
                        else ""
                    )
                    replies[row][1].append(
                        (text, session.render(), session.audio_ids[0] == AUDIO.eos)
                    )
                except (ValueError, RuntimeError) as exc:
                    replies[row] = (str(exc), [])
                else:
                    active.append(session)
                    features.append(available[frame])
            if active:
                self.generate(active, features)
            else:
                pass
        for row, (slot, _, eos) in enumerate(units):
            if eos and not replies[row][0]:
                try:
                    replies[row][1].append(
                        ("", self.sessions[slot].finish_audio(), True)
                    )
                except (ValueError, RuntimeError) as exc:
                    replies[row] = (str(exc), [])
            else:
                pass
        return replies


@torch.inference_mode()
def serve(connection: Connection, model_path: str, gpu_id: int, capacity: int) -> None:
    torch.cuda.set_device(gpu_id)
    device = torch.device("cuda", gpu_id)
    model = load_model(model_path, device=device)
    codec = AudioDetokenizer.load(device=device, prefer_trt=False)
    batch = AwakenBatch(model, codec, capacity)
    connection.send((None, []))
    while True:
        try:
            operation, argument = connection.recv()
        except EOFError:
            return
        replies: list[WorkerResult] = []
        try:
            if operation == "open":
                batch.open(*argument)
            elif operation == "close":
                batch.sessions.pop(argument)
            else:
                assert operation == "append"
                replies = batch.append(argument)
        except (ValueError, RuntimeError) as exc:
            connection.send((str(exc), []))
        else:
            connection.send((None, replies))


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as worker_connection:
        serve(worker_connection, sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
else:
    pass

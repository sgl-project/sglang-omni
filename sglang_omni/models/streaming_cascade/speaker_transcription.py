# SPDX-License-Identifier: Apache-2.0
"""The speaker_transcription recognizer: MOSS-Transcribe-Diarize transcripts with session speaker labels."""

import asyncio
import re
from collections import defaultdict
from collections.abc import AsyncIterator
from dataclasses import replace
from itertools import groupby
from operator import attrgetter
from typing import Literal

import httpx
import numpy as np
from pydantic import Field
from scipy.optimize import linear_sum_assignment

from sglang_omni.audio.speaker_embedding import (
    SPEAKER_EMBEDDING_REPOSITORY,
    load_speaker_embedding_model,
)
from sglang_omni.models.streaming_cascade.base import (
    ComponentConfig,
    SpeakerSegment,
    StreamComponent,
    audio_bytes,
    bearer_headers,
    probe_openai_service,
    transcript_chunk,
)
from sglang_omni.models.streaming_cascade.recognizers import (
    TranscriptionExtraBody,
    TranscriptionResult,
    UtteranceRecognizer,
    request_transcription,
)
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import (
    PCM16_BYTES_PER_SAMPLE,
    SESSION_INPUT_SAMPLE_RATE_HZ,
)

PCM16_BYTES_PER_MS = PCM16_BYTES_PER_SAMPLE * SESSION_INPUT_SAMPLE_RATE_HZ // 1000
# note (fweilun): the [start][Sxx] head of a MOSS-Transcribe-Diarize segment and its closing [end], times in seconds.
SPEAKER_HEAD = re.compile(r"\[(\d+(?:[.,]\d+)?)\]\s*\[(S\d+)\]")
SEGMENT_END = re.compile(r"\[(\d+(?:[.,]\d+)?)\]\s*$")
MARKUP_TAG = re.compile(r"\[[^\[\]]*(?:\]|$)")
SPEAKER_TAG = re.compile(r"\[(S\d+)\]")
# note (fweilun): the fbank of shorter speech has too few frames to say whose voice it is, so its speaker takes a new label.
MIN_EMBEDDING_SAMPLES = SESSION_INPUT_SAMPLE_RATE_HZ // 10


class SpeakerTranscriptionRecognizerConfig(ComponentConfig):
    """Speaker-attributed transcripts from the /audio/transcriptions endpoint of a MOSS-Transcribe-Diarize service; one final transcript per utterance.

    Each utterance is transcribed alone; each of its speakers takes the label of the session speaker whose voice embedding it matches at speaker_similarity or above, and a new label otherwise.
    """

    kind: Literal["speaker_transcription"] = "speaker_transcription"
    base_url: str = Field(pattern=r"^https?://[^/]+")
    model: str
    speaker_model_path: str = SPEAKER_EMBEDDING_REPOSITORY
    # note (fweilun): tuned on Movies800Time clips and AISHELL-4 meetings: of 0.2 to 0.5, 0.3 had the lowest summed speaker error.
    speaker_similarity: float = Field(default=0.3, ge=-1, le=1)
    api_key_env: str = "OPENAI_API_KEY"
    extra_body: TranscriptionExtraBody = Field(default_factory=dict)


async def probe_speaker_transcription(
    config: SpeakerTranscriptionRecognizerConfig,
) -> None:
    """The service answers, and the speaker model is downloaded and checked before the first session."""
    await probe_openai_service(config)
    await asyncio.to_thread(load_speaker_embedding_model, config.speaker_model_path)


def seconds_ms(seconds: str) -> float:
    return float(round(float(seconds.replace(",", ".")) * 1000))


def spoken_words(text: str) -> str:
    return " ".join(MARKUP_TAG.sub(" ", text).split())


def parse_speaker_segments(markup: str, duration_ms: float) -> list[SpeakerSegment]:
    """The segments of a MOSS-Transcribe-Diarize transcript, each running to the next segment head; a segment without its [end] ends where the next one starts, and words without time markers are one segment over the whole audio, of the first speaker they name."""
    segments: list[SpeakerSegment] = []
    heads = list(SPEAKER_HEAD.finditer(markup))
    for head, following in zip(heads, [*heads[1:], None]):
        text = markup[
            head.end() : len(markup) if following is None else following.start()
        ]
        if words := spoken_words(text):
            start_ms = seconds_ms(head.group(1))
            end = SEGMENT_END.search(text)
            if end is not None:
                end_ms = seconds_ms(end.group(1))
            elif following is not None:
                end_ms = seconds_ms(following.group(1))
            else:
                end_ms = duration_ms
            segments.append(
                SpeakerSegment(
                    speaker=head.group(2),
                    start_ms=start_ms,
                    end_ms=max(end_ms, start_ms),
                    text=words,
                )
            )
        else:
            pass
    words = spoken_words(markup)
    if segments or not words:
        return segments
    else:
        named = SPEAKER_TAG.search(markup)
        return [
            SpeakerSegment(
                speaker=named.group(1) if named else "",
                start_ms=0,
                end_ms=duration_ms,
                text=words,
            )
        ]


def speaker_lines(segments: list[SpeakerSegment]) -> str:
    """One "[S01] words" line per run of one speaker's segments."""
    return "\n".join(
        f"[{speaker}] {' '.join(segment.text for segment in run)}"
        for speaker, run in groupby(segments, key=attrgetter("speaker"))
    )


class SpeakerTranscriptionRecognizer(UtteranceRecognizer):
    """Transcribes each finished utterance with speaker labels that hold for the whole session."""

    def __init__(self, config: SpeakerTranscriptionRecognizerConfig) -> None:
        super().__init__()
        self.config = config
        self.client = httpx.AsyncClient(
            timeout=config.timeout_s, headers=bearer_headers(config.api_key_env)
        )
        self.speaker_model = None
        self.speaker_count = 0
        # note (fweilun): per session label, the sum of its speech's unit embeddings weighted by their seconds.
        self.speaker_embeddings: dict[str, np.ndarray] = {}

    def adopt(self, previous: StreamComponent) -> None:
        super().adopt(previous)
        if isinstance(previous, SpeakerTranscriptionRecognizer):
            self.speaker_count = previous.speaker_count
            self.speaker_embeddings = previous.speaker_embeddings
        else:
            pass

    def state_bytes(self) -> int:
        return sum(embedding.nbytes for embedding in self.speaker_embeddings.values())

    def embed_speakers(
        self, pcm: bytes, segments: list[SpeakerSegment]
    ) -> dict[str, tuple[np.ndarray, float]]:
        """Per label of the segments, the embedding of its speech in pcm and that speech's seconds."""
        if self.speaker_model is None:
            self.speaker_model = load_speaker_embedding_model(
                self.config.speaker_model_path
            )
        else:
            pass

        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        samples_per_ms = SESSION_INPUT_SAMPLE_RATE_HZ / 1000
        embeddings: dict[str, tuple[np.ndarray, float]] = {}
        parts: dict[str, list[np.ndarray]] = defaultdict(list)
        for segment in segments:
            parts[segment.speaker].append(
                samples[
                    int(segment.start_ms * samples_per_ms) : int(
                        segment.end_ms * samples_per_ms
                    )
                ]
            )
        for label, chunks in parts.items():
            speech = np.concatenate(chunks)
            if speech.size >= MIN_EMBEDDING_SAMPLES:
                embeddings[label] = (
                    self.speaker_model.embed(speech),
                    speech.size / SESSION_INPUT_SAMPLE_RATE_HZ,
                )
            else:
                pass
        return embeddings

    async def utterance(
        self, audio: AsyncIterator[TimedChunk]
    ) -> AsyncIterator[TimedChunk]:
        chunks = [chunk async for chunk in audio]
        if not chunks:
            yield transcript_chunk("", True)
            return
        else:
            pass
        pcm = b"".join(audio_bytes(chunk) for chunk in chunks)
        response = await request_transcription(
            self.client,
            self.config.base_url,
            self.config.model,
            pcm,
            SESSION_INPUT_SAMPLE_RATE_HZ,
            language=None,
            response_format="json",
            extra_body=self.config.extra_body,
        )
        response.raise_for_status()
        segments = parse_speaker_segments(
            TranscriptionResult.model_validate(response.json()).text,
            len(pcm) / PCM16_BYTES_PER_MS,
        )
        embeddings = await asyncio.to_thread(self.embed_speakers, pcm, segments)
        session_labels = list(self.speaker_embeddings)
        utterance_labels = list(embeddings)
        labels: dict[str, str] = {}
        if session_labels and utterance_labels:
            voices = np.stack(
                [self.speaker_embeddings[label] for label in session_labels]
            )
            similarity = (
                np.stack([embeddings[label][0] for label in utterance_labels])
                @ (voices / np.linalg.norm(voices, axis=1, keepdims=True)).T
            )
            rows, columns = linear_sum_assignment(
                np.maximum(similarity - self.config.speaker_similarity, 0),
                maximize=True,
            )
            labels = {
                utterance_labels[row]: session_labels[column]
                for row, column in zip(rows, columns)
                if similarity[row, column] >= self.config.speaker_similarity
            }
        else:
            pass
        for label in dict.fromkeys(segment.speaker for segment in segments):
            if label not in labels:
                self.speaker_count += 1
                labels[label] = f"S{self.speaker_count:02d}"
            else:
                pass
        for label, (embedding, seconds) in embeddings.items():
            self.speaker_embeddings[labels[label]] = (
                self.speaker_embeddings.get(labels[label], 0) + embedding * seconds
            )
        offset_ms = chunks[0].t_start_ms
        labelled = [
            replace(
                segment,
                speaker=labels[segment.speaker],
                start_ms=segment.start_ms + offset_ms,
                end_ms=segment.end_ms + offset_ms,
            )
            for segment in segments
        ]
        yield transcript_chunk(speaker_lines(labelled), True, segments=labelled)

    async def close(self) -> None:
        await self.client.aclose()

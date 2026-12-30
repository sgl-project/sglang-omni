"""Tells by voice whether the person who asked for the running task is speaking, or someone else in the room."""

from __future__ import annotations

import asyncio
import logging
from contextvars import ContextVar
from dataclasses import dataclass

import httpx
import kaldi_native_fbank
import numpy as np
import onnxruntime
from gateway.config import settings
from huggingface_hub import hf_hub_download

logger = logging.getLogger(__name__)

SPEAKER_MODEL_REPOSITORY = "csukuangfj/speaker-embedding-models"
SPEAKER_MODEL_FILENAME = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
SPEAKER_MODEL_REVISION = "0743f301363dec56491a490f6d6cbc9d67f9a3bf"
SAMPLE_RATE_HZ = 16000
MEL_BINS = 80
LOUDNESS_FRAME_SAMPLES = 320
# Note (Zihao Wang): A reply as short as the gateway accepts can be compared but cannot teach us a voice.
SHORTEST_REPLY_SECONDS = 0.10
SHORTEST_REQUEST_SECONDS = 1.0
# More speech tells no more about the voice, and recognition waits for the answer.
LONGEST_SPEECH_S = 10.0
# Someone who talks on right before or after the user makes the whole sound theirs. With the first and last seconds looked at too, 2% of such requests are lost on AliMeeting instead of 45%.
EDGE_SPEECH_S = 2.0
# Measured on AliMeeting with one microphone on the table: each loses about 1% of the user's own sentences.
FIRST_SENTENCES_SIMILARITY = 0.19
SIMILARITY = 0.30
# Note (Zihao Wang): On Speech Commands, keeping 200 ms on each side saved quiet syllables. Without that much quiet audio in total, noisy replies needed a lower threshold.
REPLY_CONTEXT_FRAMES = 10
LOW_CONTEXT_SIMILARITY = 0.06
LEARNED_SENTENCES = 3
# In the job of an utterance, the voice that says it, see Speakers.voice_in.
VOICE: ContextVar[list[np.ndarray]] = ContextVar("VOICE")


def load_speaker_model() -> onnxruntime.InferenceSession | None:
    """The speaker model, which is downloaded the first time. Without it nobody is told apart."""
    try:
        path = hf_hub_download(
            SPEAKER_MODEL_REPOSITORY,
            SPEAKER_MODEL_FILENAME,
            revision=SPEAKER_MODEL_REVISION,
        )
    except (httpx.HTTPError, OSError) as exc:
        logger.warning(
            f"People are not told apart by voice: the speaker model was not downloaded ({type(exc).__name__})"
        )
        return None
    else:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2
        return onnxruntime.InferenceSession(
            path, options, providers=["CPUExecutionProvider"]
        )


class ShortReply(list[np.ndarray]):
    """A voice for comparison only, even if the reply changes the task."""

    def __init__(self, parts: list[np.ndarray], *, quiet_frames: int) -> None:
        super().__init__(parts)
        self.threshold = (
            FIRST_SENTENCES_SIMILARITY
            if quiet_frames >= REPLY_CONTEXT_FRAMES
            else LOW_CONTEXT_SIMILARITY
        )


@dataclass(kw_only=True)
class KnownVoice:
    """One person who asks SGLive for tasks, as the sum of the unit-length embeddings of their first requests."""

    embedding_sum: np.ndarray
    sentence_count: int = 1

    def similarity(self, embedding: np.ndarray) -> float:
        return float(
            embedding @ self.embedding_sum / np.linalg.norm(self.embedding_sum)
        )

    def is_in(self, voice: list[np.ndarray]) -> bool:
        if isinstance(voice, ShortReply):
            threshold = voice.threshold
        elif self.sentence_count >= LEARNED_SENTENCES:
            threshold = SIMILARITY
        else:
            threshold = FIRST_SENTENCES_SIMILARITY
        return any(self.similarity(embedding) >= threshold for embedding in voice)


class Speakers:
    """Whose voice may touch the running task. Voices are only kept in memory."""

    def __init__(self) -> None:
        self.model: onnxruntime.InferenceSession | None = None
        self.known_voices: list[KnownVoice] = []
        # Of the people who asked for the running task or changed it.
        self.task_voices: list[KnownVoice] = []

    def load(self) -> None:
        self.model = load_speaker_model()

    def forget(self) -> None:
        self.known_voices, self.task_voices = [], []

    def begin_task(self, voice: list[np.ndarray], *, is_change: bool) -> None:
        """The speaker of the request may touch the task from now on. Without a voice to go by, as when it was typed, anyone may."""
        speaker = self.learn(voice)
        if not is_change:
            self.task_voices = []
        else:
            pass
        if speaker is not None and all(
            speaker is not known for known in self.task_voices
        ):
            self.task_voices.append(speaker)
        else:
            pass

    def learn(self, voice: list[np.ndarray]) -> KnownVoice | None:
        if isinstance(voice, ShortReply):
            return None
        else:
            pass
        # The best match of the whole sound, its start and its end.
        matches = [
            max(
                ((known.similarity(part), known, part) for known in self.known_voices),
                key=lambda match: match[0],
                default=(-1.0, None, None),
            )
            for part in voice
        ]
        matches = [match for match in matches if match[0] >= SIMILARITY]
        if matches:
            _, known, embedding = max(matches, key=lambda match: match[0])
            assert known is not None
            if any(other is not known for _, other, _ in matches):
                # Two people who asked for tasks are in it, and nothing tells which of them asked this time.
                return None
            else:
                pass
            if known.sentence_count < LEARNED_SENTENCES:
                # When someone else talks on right after the user, only the user's end of the sound is learned.
                known.embedding_sum = known.embedding_sum + embedding
                known.sentence_count += 1
            else:
                pass
            return known
        elif not voice or (
            len(voice) > 1 and voice[1] @ voice[2] < FIRST_SENTENCES_SIMILARITY
        ):
            # It begins and ends in different voices. Taken for one, it could keep the user out of their own task.
            return None
        else:
            known = KnownVoice(embedding_sum=voice[0])
            self.known_voices.append(known)
            return known

    def is_someone_else(self, voice: list[np.ndarray]) -> bool:
        """Whether this is clearly nobody who asked for the running task or changed it."""
        return (
            bool(voice)
            and bool(self.task_voices)
            and not any(known.is_in(voice) for known in self.task_voices)
        )

    async def voice_in(self, pcm: bytes) -> list[np.ndarray]:
        """The embeddings of a sound and, when it is long enough, of its start and its end. Empty when it is too short to tell whose it is."""
        if self.model is None:
            return []
        else:
            pass
        samples = np.frombuffer(pcm, "<i2").astype(np.float32)
        frames = samples[
            : len(samples) // LOUDNESS_FRAME_SAMPLES * LOUDNESS_FRAME_SAMPLES
        ].reshape(-1, LOUDNESS_FRAME_SAMPLES)
        loudness = np.sqrt((frames**2).mean(axis=1))
        loud_frames = np.flatnonzero(loudness >= settings.vad_rms)
        loud_seconds = len(loud_frames) * LOUDNESS_FRAME_SAMPLES / SAMPLE_RATE_HZ
        is_short = loud_seconds < SHORTEST_REQUEST_SECONDS
        if loud_seconds < SHORTEST_REPLY_SECONDS or (is_short and not self.task_voices):
            return []
        elif is_short:
            start = max(0, loud_frames[0] - REPLY_CONTEXT_FRAMES)
            end = loud_frames[-1] + 1 + REPLY_CONTEXT_FRAMES
            levels = loudness[start:end]
            quiet_frames = int(
                np.count_nonzero((levels > 0) & (levels < settings.vad_rms))
            )
            parts = await asyncio.to_thread(
                self.embed_parts, frames[start:end].reshape(-1)
            )
            return ShortReply(parts, quiet_frames=quiet_frames)
        else:
            speech = frames[loud_frames[0] : loud_frames[-1] + 1].reshape(-1)
            return await asyncio.to_thread(self.embed_parts, speech)

    def embed_parts(self, speech: np.ndarray) -> list[np.ndarray]:
        edge_samples = int(EDGE_SPEECH_S * SAMPLE_RATE_HZ)
        parts = [speech[: int(LONGEST_SPEECH_S * SAMPLE_RATE_HZ)]]
        if len(speech) > edge_samples:
            parts += [speech[:edge_samples], speech[-edge_samples:]]
        else:
            pass
        return [self.embed(part) for part in parts]

    def embed(self, speech: np.ndarray) -> np.ndarray:
        """The unit-length embedding of a speech segment."""
        options = kaldi_native_fbank.FbankOptions()
        options.frame_opts.dither = 0
        options.frame_opts.samp_freq = SAMPLE_RATE_HZ
        options.mel_opts.num_bins = MEL_BINS
        filterbank = kaldi_native_fbank.OnlineFbank(options)
        filterbank.accept_waveform(SAMPLE_RATE_HZ, (speech / 32768).tolist())
        filterbank.input_finished()
        mel_features = np.stack(
            [filterbank.get_frame(i) for i in range(filterbank.num_frames_ready)]
        )
        mel_features -= mel_features.mean(axis=0)
        assert self.model is not None
        (embeddings,) = self.model.run(
            None, {self.model.get_inputs()[0].name: mel_features[np.newaxis]}
        )
        return embeddings[0] / np.linalg.norm(embeddings[0])

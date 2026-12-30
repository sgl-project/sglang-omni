"""Opt-in anti-interruption and anti-hijack guard for SGLive sessions."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import httpx
import kaldi_native_fbank
import numpy as np
import onnxruntime
from gateway.executor.requests import THINKING_OFF, executor_headers
from huggingface_hub import hf_hub_download
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

SAMPLE_RATE_HZ = 16000
MEL_BINS = 80
LOUDNESS_FRAME_SAMPLES = 320
VOICED_RMS_FLOOR = 400.0
MIN_SPEECH_SECONDS = 0.18
MAX_SPEECH_SECONDS = 10.0
EDGE_WINDOW_SECONDS = 1.5
EDGE_SPLIT_MIN_SECONDS = 2.0
SHORT_DURATION_FLOOR_SECONDS = 0.25
FULL_DURATION_SECONDS = 1.0
SHORT_THRESHOLD_FLOOR = 0.21
COLD_SPEAKER_THRESHOLD = 0.25
WARM_SPEAKER_THRESHOLD = 0.30
LEARNED_SENTENCES = 3
SIDE_CONVERSATION_INERTIA_SECONDS = 2.0
INERTIA_LLR_THRESHOLD = 0.75
MIN_SPEAKER_PCM_BYTES = 3200
SPEAKER_MODEL_REPOSITORY = "csukuangfj/speaker-embedding-models"
SPEAKER_MODEL_FILENAME = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
SPEAKER_MODEL_REVISION = "0743f301363dec56491a490f6d6cbc9d67f9a3bf"

GuardMode = Literal["task", "confirm", "question"]

TASK_GATE_SYSTEM_PROMPT = (
    "You are a binary addressee gate for a voice Computer-Use Agent currently executing a task. "
    "Decide whether the user's spoken transcript is a DIRECT INSTRUCTION OR STOP COMMAND ADDRESSED TO THE AI ASSISTANT (Yes), "
    "OR side-talk addressed to another human/pet/colleague, a phone call, background conversation, or passive backchannel (No).\n"
    "- Sentences addressed to another person/pet/colleague (even containing 'stop', 'wait', 'don't', 'cancel', '停', '别', '等一下', "
    "such as 'Tommy, put that down! Stop it!' or '小王别动那个，停一下！') are side-talk -> answer No.\n"
    "- Passive acknowledgments ('yeah', 'uh-huh', 'okay', '嗯', '好的') with no explicit command to the agent -> answer No.\n"
    "- Direct stop/cancel/pause/redirect commands addressed to the AI assistant (including minor ASR homophones like '听下来' for '停下来') -> answer Yes.\n"
    "Reply with one single word: Yes or No."
)

CONFIRM_GATE_SYSTEM_PROMPT = (
    "You are a binary addressee gate for a voice Computer-Use Agent that has an OPEN CONFIRMATION DIALOG "
    "(asking the user to approve or decline a sensitive action like Submit Order, Send, Pay, or Delete). "
    "Decide whether the user's spoken transcript is a DIRECT REPLY TO THE CONFIRMATION DIALOG (Yes), "
    "OR unrelated side-talk addressed to another person/pet/colleague in the room (No).\n"
    "- Short direct replies addressed to the agent such as 'Yes', 'Confirm', 'Go ahead', 'Okay', 'No', 'Cancel', "
    "'好的', '确认', '是的', '可以', '取消', '不要' with NO other person addressed ARE replies to the confirmation -> answer Yes.\n"
    "- Sentences addressed to another person/colleague/family member (such as 'Hey Alex, okay, let us meet at three' "
    "or '小王，好的，那咱们下午三点楼下见') are side-talk, NOT replies to the confirmation dialog -> answer No.\n"
    "Reply with one single word: Yes or No."
)


def pcm16_to_float(pcm_bytes: bytes) -> NDArray[np.float32]:
    if not pcm_bytes:
        return np.zeros(0, dtype=np.float32)
    else:
        return np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0


def float_to_pcm16(samples: NDArray[np.float32]) -> bytes:
    if samples.size == 0:
        return b""
    else:
        return np.clip(samples * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes()


class CausalEchoFilter:
    """Zero-parameter causal NLMS echo canceller subtracting playback audio before VAD."""

    def __init__(
        self,
        filter_taps: int = 128,
        step_size: float = 0.65,
        max_delay_milliseconds: int = 240,
    ) -> None:
        self.filter_taps = filter_taps
        self.step_size = step_size
        self.max_delay_samples = max_delay_milliseconds * SAMPLE_RATE_HZ // 1000
        self.weights: NDArray[np.float32] = np.zeros(filter_taps, dtype=np.float32)
        self.reference_history: NDArray[np.float32] = np.zeros(0, dtype=np.float32)
        self.microphone_history: NDArray[np.float32] = np.zeros(0, dtype=np.float32)
        self.delay_samples = 0
        self.is_delay_locked = False
        self.erle_decibels = 0.0

    def reset(self) -> None:
        self.weights.fill(0.0)
        self.reference_history = np.zeros(0, dtype=np.float32)
        self.microphone_history = np.zeros(0, dtype=np.float32)
        self.delay_samples = 0
        self.is_delay_locked = False
        self.erle_decibels = 0.0

    def estimate_delay_samples(self) -> int:
        reference = self.reference_history
        microphone = self.microphone_history
        sample_count = min(len(reference), len(microphone))
        if sample_count < 1600:
            return 0
        else:
            pass
        reference_tail = reference[-sample_count:]
        microphone_tail = microphone[-sample_count:]
        fft_size = 1 << (2 * sample_count - 1).bit_length()
        correlation = np.fft.irfft(
            np.fft.rfft(microphone_tail, fft_size)
            * np.conj(np.fft.rfft(reference_tail, fft_size)),
            fft_size,
        )
        max_lag = min(self.max_delay_samples, sample_count - 1)
        if max_lag <= 0:
            return 0
        else:
            return int(np.argmax(np.abs(correlation[: max_lag + 1])))

    def process_pcm(
        self, microphone_pcm: bytes, reference_pcm: bytes | None = None
    ) -> bytes:
        if not reference_pcm:
            return microphone_pcm
        else:
            pass
        microphone = pcm16_to_float(microphone_pcm)
        reference = pcm16_to_float(reference_pcm)
        sample_count = len(microphone)
        if len(reference) < sample_count:
            reference = np.pad(reference, (0, sample_count - len(reference)))
        elif len(reference) > sample_count:
            reference = reference[:sample_count]
        else:
            pass

        history_limit = self.max_delay_samples + self.filter_taps + SAMPLE_RATE_HZ
        self.reference_history = np.concatenate([self.reference_history, reference])[
            -history_limit:
        ]
        self.microphone_history = np.concatenate([self.microphone_history, microphone])[
            -history_limit:
        ]

        if (
            not self.is_delay_locked
            and float(np.mean(self.reference_history**2)) > 1e-5
            and len(self.reference_history) >= 2048
        ):
            self.delay_samples = self.estimate_delay_samples()
            self.is_delay_locked = True
        else:
            pass

        if float(np.mean(reference * reference)) < 1e-7:
            return microphone_pcm
        else:
            pass

        half_taps = self.filter_taps // 2
        reference_end = len(self.reference_history) - sample_count
        cleaned = np.empty(sample_count, dtype=np.float32)
        weights = self.weights
        base_offset = reference_end - self.delay_samples + half_taps
        block_size = 16
        tap_offsets = np.arange(self.filter_taps)[None, :]
        for start_index in range(0, sample_count, block_size):
            stop_index = min(start_index + block_size, sample_count)
            microphone_block = microphone[start_index:stop_index]
            indices = (
                np.arange(start_index, stop_index)[:, None] - tap_offsets + base_offset
            )
            indices = np.clip(indices, 0, len(self.reference_history) - 1)
            design_matrix = self.reference_history[indices]
            error_block = microphone_block - (design_matrix @ weights)
            cleaned[start_index:stop_index] = error_block
            energy = float(np.sum(design_matrix * design_matrix)) + 1e-4
            weights = weights + (self.step_size / energy) * (
                design_matrix.T @ error_block
            )
        self.weights = weights
        input_power = float(np.mean(microphone * microphone)) + 1e-9
        output_power = float(np.mean(cleaned * cleaned)) + 1e-9
        self.erle_decibels = 10.0 * float(np.log10(input_power / output_power))
        return float_to_pcm16(cleaned)


def load_speaker_model() -> onnxruntime.InferenceSession | None:
    """Load the 28 MB CPU CAM++ speaker model on first use."""
    try:
        model_path = hf_hub_download(
            SPEAKER_MODEL_REPOSITORY,
            SPEAKER_MODEL_FILENAME,
            revision=SPEAKER_MODEL_REVISION,
        )
    except (httpx.HTTPError, OSError) as exc:
        logger.warning(
            f"DuplexGuard speaker model unavailable ({type(exc).__name__}); skipping L1 check"
        )
        return None
    else:
        session_options = onnxruntime.SessionOptions()
        session_options.intra_op_num_threads = 2
        return onnxruntime.InferenceSession(
            model_path, session_options, providers=["CPUExecutionProvider"]
        )


def embed_speaker_waveform(
    session: onnxruntime.InferenceSession, speech_int16_scale: NDArray[np.float32]
) -> NDArray[np.float32]:
    fbank_options = kaldi_native_fbank.FbankOptions()
    fbank_options.frame_opts.dither = 0
    fbank_options.frame_opts.samp_freq = SAMPLE_RATE_HZ
    fbank_options.mel_opts.num_bins = MEL_BINS
    filterbank = kaldi_native_fbank.OnlineFbank(fbank_options)
    filterbank.accept_waveform(SAMPLE_RATE_HZ, (speech_int16_scale / 32768.0).tolist())
    filterbank.input_finished()
    frame_count = filterbank.num_frames_ready
    if frame_count < 5:
        return np.zeros(192, dtype=np.float32)
    else:
        pass
    features = np.stack([filterbank.get_frame(i) for i in range(frame_count)])
    features -= features.mean(axis=0)
    (raw_embedding,) = session.run(
        None, {session.get_inputs()[0].name: features[np.newaxis]}
    )
    vector = np.asarray(raw_embedding[0], dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    return vector / max(norm, 1e-8)


def extract_speaker_embeddings(
    session: onnxruntime.InferenceSession,
    audio_pcm: bytes,
    *,
    use_edge_windows: bool = True,
) -> tuple[list[NDArray[np.float32]], float]:
    """Extract whole-utterance and edge-window CAM++ embeddings down to 0.18 s."""
    samples = np.frombuffer(audio_pcm, "<i2").astype(np.float32)
    frame_count = len(samples) // LOUDNESS_FRAME_SAMPLES
    if frame_count == 0:
        return [], 0.0
    else:
        pass
    frames = samples[: frame_count * LOUDNESS_FRAME_SAMPLES].reshape(
        frame_count, LOUDNESS_FRAME_SAMPLES
    )
    loud_indices = np.flatnonzero(np.sqrt((frames**2).mean(axis=1)) >= VOICED_RMS_FLOOR)
    if len(loud_indices) == 0:
        speech = samples
        voiced_seconds = len(samples) / SAMPLE_RATE_HZ
    else:
        speech = frames[loud_indices[0] : loud_indices[-1] + 1].reshape(-1)
        voiced_seconds = len(loud_indices) * LOUDNESS_FRAME_SAMPLES / SAMPLE_RATE_HZ
    if len(speech) < int(MIN_SPEECH_SECONDS * SAMPLE_RATE_HZ):
        return [], voiced_seconds
    else:
        pass
    capped = speech[: int(MAX_SPEECH_SECONDS * SAMPLE_RATE_HZ)]
    embeddings = [embed_speaker_waveform(session, capped)]
    edge_samples = int(EDGE_WINDOW_SECONDS * SAMPLE_RATE_HZ)
    if use_edge_windows and len(capped) > int(EDGE_SPLIT_MIN_SECONDS * SAMPLE_RATE_HZ):
        embeddings.append(embed_speaker_waveform(session, capped[:edge_samples]))
        embeddings.append(embed_speaker_waveform(session, capped[-edge_samples:]))
    else:
        pass
    return embeddings, voiced_seconds


def campp_duration_threshold(
    voiced_seconds: float, *, base_threshold: float = COLD_SPEAKER_THRESHOLD
) -> float:
    """Duration-aware CAM++ threshold scaling smoothly from 0.25 s to 1.0 s."""
    if voiced_seconds >= FULL_DURATION_SECONDS:
        return base_threshold
    else:
        fraction = max(
            0.0,
            min(
                1.0,
                (voiced_seconds - SHORT_DURATION_FLOOR_SECONDS)
                / (FULL_DURATION_SECONDS - SHORT_DURATION_FLOOR_SECONDS),
            ),
        )
        return (
            SHORT_THRESHOLD_FLOOR + (base_threshold - SHORT_THRESHOLD_FLOOR) * fraction
        )


def parse_yes_no_log_likelihood_ratio(payload: Mapping[str, object]) -> float:
    choices = payload.get("choices")
    if (
        not isinstance(choices, list)
        or not choices
        or not isinstance(choices[0], Mapping)
    ):
        return 0.0
    else:
        pass
    first_choice = choices[0]
    message = first_choice.get("message")
    raw_content = message.get("content") if isinstance(message, Mapping) else ""
    content = raw_content.strip().lower() if isinstance(raw_content, str) else ""
    logprobs = first_choice.get("logprobs")
    token_entries = logprobs.get("content") if isinstance(logprobs, Mapping) else None
    yes_logprobs: list[float] = []
    no_logprobs: list[float] = []
    if (
        isinstance(token_entries, list)
        and token_entries
        and isinstance(token_entries[0], Mapping)
    ):
        top_entries = token_entries[0].get("top_logprobs")
        if isinstance(top_entries, list):
            for entry in top_entries:
                if not isinstance(entry, Mapping):
                    continue
                else:
                    pass
                token_value = entry.get("token")
                logprob_value = entry.get("logprob")
                if not isinstance(token_value, str) or not isinstance(
                    logprob_value, (int, float)
                ):
                    continue
                else:
                    pass
                token = token_value.strip().lower()
                clamped = max(float(logprob_value), -20.0)
                if token in ("yes", "y"):
                    yes_logprobs.append(clamped)
                elif token in ("no", "n"):
                    no_logprobs.append(clamped)
                else:
                    pass
        else:
            pass
    else:
        pass

    if yes_logprobs and no_logprobs:
        max_yes = max(yes_logprobs)
        max_no = max(no_logprobs)
        log_yes = max_yes + math.log(sum(math.exp(v - max_yes) for v in yes_logprobs))
        log_no = max_no + math.log(sum(math.exp(v - max_no) for v in no_logprobs))
        return float(log_yes - log_no)
    elif content.startswith("yes"):
        return 6.0
    elif content.startswith("no"):
        return -6.0
    else:
        return 0.0


@dataclass(kw_only=True)
class GuardDecision:
    allow_interrupt: bool
    reason: str
    speaker_cosine: float | None = None
    log_likelihood_ratio: float | None = None
    latency_milliseconds: float | None = None


class DuplexGuard:
    """Four-layer anti-interruption and anti-hijack controller for one SGLive session."""

    def __init__(
        self,
        *,
        executor_base_url: str,
        executor_model: str,
        cold_threshold: float = COLD_SPEAKER_THRESHOLD,
        warm_threshold: float = WARM_SPEAKER_THRESHOLD,
        use_edge_windows: bool = True,
        inertia_seconds: float = SIDE_CONVERSATION_INERTIA_SECONDS,
    ) -> None:
        self.executor_base_url = executor_base_url.rstrip("/")
        self.executor_model = executor_model
        self.cold_threshold = cold_threshold
        self.warm_threshold = warm_threshold
        self.use_edge_windows = use_edge_windows
        self.inertia_seconds = inertia_seconds
        self.echo_filter = CausalEchoFilter()
        self.speaker_session: onnxruntime.InferenceSession | None = None
        self.speaker_lock = asyncio.Lock()
        self.conversation_generation = 0
        self.voiceprint_vector: NDArray[np.float32] | None = None
        self.voiceprint_sum: NDArray[np.float32] | None = None
        self.voiceprint_count = 0
        self.inertia_until = 0.0
        self.last_decision: GuardDecision | None = None

    def load(self) -> None:
        self.speaker_session = load_speaker_model()

    def reset_conversation(self) -> None:
        """Discard speech state and invalidate pending checks while keeping the loaded encoder."""
        self.conversation_generation += 1
        self.echo_filter.reset()
        self.inertia_until = 0.0
        self.last_decision = None
        self.voiceprint_vector = None
        self.voiceprint_sum = None
        self.voiceprint_count = 0

    def add_voiceprint(self, embedding: NDArray[np.float32]) -> None:
        vector = np.asarray(embedding, dtype=np.float32)
        unit = vector / max(float(np.linalg.norm(vector)), 1e-8)
        if self.voiceprint_sum is None:
            self.voiceprint_sum = unit.copy()
            self.voiceprint_count = 1
        else:
            self.voiceprint_sum = self.voiceprint_sum + unit
            self.voiceprint_count += 1
        self.voiceprint_vector = self.voiceprint_sum / max(
            float(np.linalg.norm(self.voiceprint_sum)), 1e-8
        )

    async def enroll_pcm(self, audio_pcm: bytes) -> bool:
        if self.speaker_session is None or len(audio_pcm) < MIN_SPEAKER_PCM_BYTES:
            return False
        else:
            pass
        generation = self.conversation_generation
        async with self.speaker_lock:
            embeddings, voiced_seconds = await asyncio.to_thread(
                extract_speaker_embeddings,
                self.speaker_session,
                audio_pcm,
                use_edge_windows=False,
            )
        # Note (Zihao Wang): enroll only from utterances of at least 1.0 s so short noises never corrupt the centroid.
        if (
            generation != self.conversation_generation
            or not embeddings
            or voiced_seconds < FULL_DURATION_SECONDS
        ):
            return False
        else:
            self.add_voiceprint(embeddings[0])
            return True

    async def speaker_similarity(self, audio_pcm: bytes) -> tuple[float | None, float]:
        base_threshold = (
            self.warm_threshold
            if self.voiceprint_count >= LEARNED_SENTENCES
            else self.cold_threshold
        )
        if (
            self.speaker_session is None
            or self.voiceprint_vector is None
            or len(audio_pcm) < MIN_SPEAKER_PCM_BYTES
        ):
            return None, base_threshold
        else:
            pass
        generation = self.conversation_generation
        async with self.speaker_lock:
            embeddings, voiced_seconds = await asyncio.to_thread(
                extract_speaker_embeddings,
                self.speaker_session,
                audio_pcm,
                use_edge_windows=self.use_edge_windows,
            )
        if generation != self.conversation_generation or not embeddings:
            return None, base_threshold
        else:
            best_cosine = max(
                float(np.dot(self.voiceprint_vector, part)) for part in embeddings
            )
            effective_threshold = campp_duration_threshold(
                voiced_seconds, base_threshold=base_threshold
            )
            return best_cosine, effective_threshold

    async def query_addressee_gate(
        self,
        http_client: httpx.AsyncClient,
        task_context: str,
        transcript: str,
        *,
        mode: GuardMode,
        executor_base_url: str | None = None,
        executor_model: str | None = None,
    ) -> tuple[float, float]:
        started = time.perf_counter()
        endpoint = (executor_base_url or self.executor_base_url).rstrip("/")
        model_name = executor_model or self.executor_model
        system_prompt = (
            CONFIRM_GATE_SYSTEM_PROMPT if mode == "confirm" else TASK_GATE_SYSTEM_PROMPT
        )
        user_message = (
            f"Active task: {task_context.strip() or '(none)'}\n"
            f"Spoken transcript: {transcript.strip() or '(empty)'}\n"
            "Addressed to AI assistant (Yes or No):"
        )
        headers = {"Content-Type": "application/json", **executor_headers()}
        body = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": 5,
            "thinking": THINKING_OFF,
        }
        response = await http_client.post(
            f"{endpoint}/chat/completions", json=body, headers=headers
        )
        response.raise_for_status()
        raw_payload = response.json()
        log_likelihood_ratio = (
            parse_yes_no_log_likelihood_ratio(raw_payload)
            if isinstance(raw_payload, Mapping)
            else 0.0
        )
        latency_milliseconds = (time.perf_counter() - started) * 1000.0
        return log_likelihood_ratio, latency_milliseconds

    async def evaluate_utterance(
        self,
        http_client: httpx.AsyncClient,
        *,
        task_context: str,
        transcript: str,
        audio_pcm: bytes,
        mode: GuardMode,
        in_step: bool = False,
        executor_base_url: str | None = None,
        executor_model: str | None = None,
    ) -> GuardDecision:
        """Check the speaker and leave task speech to the screen model when it can hear it."""
        generation = self.conversation_generation
        speaker_cosine, effective_threshold = await self.speaker_similarity(audio_pcm)
        if generation != self.conversation_generation:
            return GuardDecision(allow_interrupt=False, reason="conversation_changed")
        elif speaker_cosine is not None and speaker_cosine < effective_threshold:
            self.inertia_until = time.monotonic() + self.inertia_seconds
            decision = GuardDecision(
                allow_interrupt=False,
                reason="other_voice",
                speaker_cosine=speaker_cosine,
            )
            self.last_decision = decision
            return decision
        else:
            pass

        if mode == "question" or (mode == "task" and in_step):
            decision = GuardDecision(
                allow_interrupt=True,
                reason="question_user_ok" if mode == "question" else "step_speech",
                speaker_cosine=speaker_cosine,
            )
            self.last_decision = decision
            return decision
        else:
            pass

        if not transcript.strip():
            decision = GuardDecision(
                allow_interrupt=True,
                reason="empty_fallback",
                speaker_cosine=speaker_cosine,
            )
            self.last_decision = decision
            return decision
        else:
            pass

        try:
            log_likelihood_ratio, latency_milliseconds = (
                await self.query_addressee_gate(
                    http_client,
                    task_context,
                    transcript,
                    mode=mode,
                    executor_base_url=executor_base_url,
                    executor_model=executor_model,
                )
            )
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            if generation != self.conversation_generation:
                return GuardDecision(
                    allow_interrupt=False, reason="conversation_changed"
                )
            else:
                pass
            logger.warning(
                f"DuplexGuard addressee gate failed open ({type(exc).__name__})"
            )
            decision = GuardDecision(
                allow_interrupt=True,
                reason="gate_error_fail_open",
                speaker_cosine=speaker_cosine,
            )
            self.last_decision = decision
            return decision
        if generation != self.conversation_generation:
            return GuardDecision(allow_interrupt=False, reason="conversation_changed")
        else:
            pass

        llr_threshold = (
            0.0
            if mode == "confirm"
            else (
                INERTIA_LLR_THRESHOLD if time.monotonic() < self.inertia_until else 0.0
            )
        )
        if log_likelihood_ratio > llr_threshold:
            decision = GuardDecision(
                allow_interrupt=True,
                reason=f"directed_{mode}",
                speaker_cosine=speaker_cosine,
                log_likelihood_ratio=log_likelihood_ratio,
                latency_milliseconds=latency_milliseconds,
            )
        else:
            self.inertia_until = time.monotonic() + self.inertia_seconds
            decision = GuardDecision(
                allow_interrupt=False,
                reason=f"side_talk_{mode}",
                speaker_cosine=speaker_cosine,
                log_likelihood_ratio=log_likelihood_ratio,
                latency_milliseconds=latency_milliseconds,
            )
        self.last_decision = decision
        return decision

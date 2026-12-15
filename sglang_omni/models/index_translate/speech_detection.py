# SPDX-License-Identifier: Apache-2.0
"""Run Silero VAD over a whole recording at once instead of one 32 ms window per call."""

from functools import cache

import torch
from silero_vad import get_speech_timestamps, load_silero_vad
from torch import nn

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 512
CONTEXT_SAMPLES = 64
# Bounds the spectrogram memory of long recordings, about two minutes each.
WINDOWS_PER_BATCH = 4096


class WindowProbabilities:
    """Answer the window-by-window calls of get_speech_timestamps from computed probabilities."""

    def __init__(self, probabilities: torch.Tensor) -> None:
        self.remaining = iter(probabilities)

    def reset_states(self) -> None:
        return None

    def __call__(self, window: torch.Tensor, sampling_rate: int) -> torch.Tensor:
        return next(self.remaining)


class SpeechDetector:
    """Only Silero's LSTM depends on earlier windows, so the layers before and after it take all windows as a batch.

    It holds no state between calls, so request threads can share it.
    """

    def __init__(self) -> None:
        network = load_silero_vad()._model  # noqa: leading-underscore
        self.spectrogram = network.stft
        self.encoder = network.encoder
        self.classifier = network.decoder.decoder
        cell = network.decoder.rnn
        self.lstm = nn.LSTM(cell.weight_ih.shape[1], cell.weight_hh.shape[1])
        self.lstm.load_state_dict(
            {f"{name}_l0": weight for name, weight in cell.state_dict().items()}
        )

    @torch.inference_mode()
    def probabilities(self, samples: torch.Tensor) -> torch.Tensor:
        """The speech probability of each window, with the last one padded by zeros."""
        padding = -samples.numel() % WINDOW_SAMPLES
        windows = nn.functional.pad(samples, (CONTEXT_SAMPLES, padding)).unfold(
            0, CONTEXT_SAMPLES + WINDOW_SAMPLES, WINDOW_SAMPLES
        )
        features = torch.cat(
            [
                self.encoder(self.spectrogram(batch)).squeeze(-1)
                for batch in windows.split(WINDOWS_PER_BATCH)
            ]
        )
        hidden, _ = self.lstm(features)
        return self.classifier(hidden.unsqueeze(-1)).flatten()

    def spans(
        self, samples: torch.Tensor, *, min_silence_duration_ms: int = 100
    ) -> list[tuple[float, float]]:
        """Speech intervals in seconds."""
        if not samples.numel():
            return []
        else:
            intervals = get_speech_timestamps(
                samples,
                WindowProbabilities(self.probabilities(samples)),
                sampling_rate=SAMPLE_RATE,
                min_silence_duration_ms=min_silence_duration_ms,
                return_seconds=True,
            )
        return [(span["start"], span["end"]) for span in intervals]


@cache
def speech_detector() -> SpeechDetector:
    return SpeechDetector()

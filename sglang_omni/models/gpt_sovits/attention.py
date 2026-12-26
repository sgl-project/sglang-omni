# SPDX-License-Identifier: Apache-2.0
"""Attention backend scope for GPT-SoVITS forwards whose sequence length changes with every request."""

from __future__ import annotations

import contextlib
import threading

import torch


class CudnnAttentionOff(contextlib.ContextDecorator):
    """Keeps SDPA off cuDNN, which builds a new plan (about 2 ms of host time per layer) for every new sequence length.

    The backend flag is process-global, so overlapping stage threads share one depth count; the flag returns to its earlier value when the last scope exits.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.depth = 0
        self.was_enabled = True

    def __enter__(self) -> None:
        with self.lock:
            if self.depth == 0:
                self.was_enabled = torch.backends.cuda.cudnn_sdp_enabled()
                torch.backends.cuda.enable_cudnn_sdp(False)
            else:
                pass
            self.depth += 1

    def __exit__(self, *exc_info: object) -> None:
        with self.lock:
            self.depth -= 1
            if self.depth == 0:
                torch.backends.cuda.enable_cudnn_sdp(self.was_enabled)
            else:
                pass


CUDNN_ATTENTION_OFF = CudnnAttentionOff()

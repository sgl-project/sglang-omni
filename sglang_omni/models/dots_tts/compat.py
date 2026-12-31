# SPDX-License-Identifier: Apache-2.0
"""Import dots.tts on the pinned torch stack."""

from __future__ import annotations

import importlib
import importlib.metadata
import sys
import threading
from types import ModuleType

_IMPORT_LOCK = threading.Lock()


def import_dots_tts() -> ModuleType:
    """Import the dots_tts package past its torch/torchaudio version check.

    dots.tts refuses to import unless the torch and torchaudio distributions
    share a minor version (dots_tts/__init__.py, _check_torch_install, which
    reads both through importlib.metadata.version). The pinned torch and
    torchaudio releases have different minor versions and work together: the
    torchaudio surface dots.tts uses (functional.resample, compliance.kaldi
    fbank, transforms.Resample) is torch ops. For the single package import,
    the torchaudio distribution is reported at torch's version and the reader
    is restored before returning. The replacement is process-global for that
    moment, so every omni import of dots_tts goes through this function and
    nothing else may read distribution versions concurrently with the first
    one. Remove this once torchaudio ships a release matching torch's minor
    or dots.tts drops the equality check.
    """
    with _IMPORT_LOCK:
        if "dots_tts" in sys.modules:
            return importlib.import_module("dots_tts")
        else:
            pass
        reader = importlib.metadata.version

        def bridged(distribution_name: str) -> str:
            if distribution_name == "torchaudio":
                return reader("torch")
            else:
                pass
            return reader(distribution_name)

        importlib.metadata.version = bridged
        try:
            return importlib.import_module("dots_tts")
        finally:
            importlib.metadata.version = reader

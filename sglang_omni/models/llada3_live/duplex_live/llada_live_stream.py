"""The Thinker's audio encoder and projector, loaded from the release's checkpoint."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors import safe_open
from transformers import WhisperFeatureExtractor

from sglang_omni.models.llada3_live.config import INPUT_SAMPLE_RATE_HZ
from sglang_omni.models.llada3_live.duplex_live.left_context_encoder import (
    LeftContextEncoder,
)
from sglang_omni.models.llada3_live.duplex_live.streaming.audio_config import (
    LLaDA3LiveAudioEncoderConfig,
)
from sglang_omni.models.llada3_live.duplex_live.streaming.audio_encoder import (
    LLaDA3LiveAudioEncoder,
    LLaDA3LiveMultiModalProjector,
)


class LLaDA3LiveAudio:
    def __init__(self, device: str, source: Path) -> None:
        thinker_config = json.loads((source / "config.json").read_text())
        config = LLaDA3LiveAudioEncoderConfig.from_dict(
            thinker_config["thinker_config"]["audio_config"]
        )
        config._attn_implementation = (
            "sdpa"  # noqa: leading-underscore, the attribute transformers reads
        )
        self.encoder = LLaDA3LiveAudioEncoder(config).to(dtype=torch.bfloat16)
        self.projector = LLaDA3LiveMultiModalProjector(config).to(dtype=torch.bfloat16)
        encoder, projector = {}, {}
        with safe_open(
            source / "model.safetensors", framework="pt", device="cpu"
        ) as weights:
            for key in weights.keys():
                if key.startswith("thinker.audio_encoder."):
                    encoder[key.removeprefix("thinker.audio_encoder.")] = (
                        weights.get_tensor(key)
                    )
                elif key.startswith("thinker.multi_modal_projector."):
                    projector[key.removeprefix("thinker.multi_modal_projector.")] = (
                        weights.get_tensor(key)
                    )
                else:
                    pass
        self.encoder.load_state_dict(encoder, strict=True)
        self.projector.load_state_dict(projector, strict=True)
        self.encoder.to(device).eval()
        self.projector.to(device).eval()
        self.extractor = WhisperFeatureExtractor.from_pretrained(source)
        self.device = device
        self.contexts: dict[str, LeftContextEncoder] = {}
        self.context_model = SimpleNamespace(
            audio_encoder=self.encoder, multi_modal_projector=self.projector
        )

    def open_context(self, session_id: str) -> None:
        self.contexts[session_id] = LeftContextEncoder(self.context_model)

    def close_context(self, session_id: str) -> None:
        self.contexts.pop(session_id, None)

    @torch.inference_mode()
    def encode(self, context: LeftContextEncoder, wave: np.ndarray) -> torch.Tensor:
        """One chunk's five audio embeddings, computed eagerly over the context's left window."""
        features = self.extractor(
            wave,
            sampling_rate=INPUT_SAMPLE_RATE_HZ,
            padding=False,
            truncation=False,
            return_tensors="np",
        ).input_features[0]
        mel = torch.nn.functional.pad(torch.as_tensor(features).float(), (0, 60))[
            None
        ].to(self.device, torch.bfloat16)
        return context.encode(mel)[0]

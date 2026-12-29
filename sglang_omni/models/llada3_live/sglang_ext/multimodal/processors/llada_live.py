# SPDX-License-Identifier: Apache-2.0
"""Accept the exact HF processor inputs produced by Antoc.

No prompt decode/re-tokenize and no second audio feature extraction. Features
are JSON float32 arrays; the encoder still runs in the SGLang GPU process.
"""

import base64
import os
import hashlib

import torch

from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalProcessorOutput,
)
from sglang_omni.models.llada3_live.sglang_ext.models.llada_live import LLaDA3LiveForConditionalGeneration
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor


class LLaDA3LiveMultimodalProcessor(BaseMultimodalProcessor):
    models = [LLaDA3LiveForConditionalGeneration]
    preserve_processor_input_ids = True
    prefer_tokenized_input = True

    async def process_mm_data_async(
        self, audio_data=None, input_text=None, request_obj=None, **kwargs
    ):
        if not audio_data:
            return None
        if not isinstance(input_text, list) or any(
            type(t) is not int for t in input_text
        ):
            raise ValueError(
                "LLaDA-Live audio requests require the HF processor's input_ids"
            )
        items, previous_end = [], -1
        config = self.hf_config.audio_config
        chunk = config.n_window * 2
        if chunk != 100:
            raise ValueError(
                "LLaDA-Live currently requires the trained 100-frame CNN chunk"
            )
        for data in audio_data:
            if (
                isinstance(data, dict)
                and data.get("format") == "llada3_live_left8_bf16"
                and os.environ.get("DUPLEX_LLADA_LIVE_AUDIO_MODE") == "cnn_left8"
            ):
                # Local duplex worker owns the session CNN history. Accept only
                # one projected 400ms block at the exact placeholder boundary.
                offset = data["offset"]
                width = config.adapter_output_dim
                encoded = data["embeddings"]
                if (
                    len(audio_data) != 1
                    or type(offset) is not int
                    or offset < 0
                    or input_text[offset : offset + 5]
                    != [self.hf_config.audio_token_id] * 5
                    or not isinstance(encoded, str)
                    or len(encoded) != 4 * ((10 * width + 2) // 3)
                ):
                    raise ValueError("Invalid LLaDA-Live Left8 input")
                raw = bytearray(base64.b64decode(encoded, validate=True))
                if len(raw) != 10 * width:
                    raise ValueError("Invalid LLaDA-Live Left8 embedding length")
                embedding = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(
                    5, width
                )
                if not torch.isfinite(embedding).all():
                    raise ValueError("Nonfinite LLaDA-Live Left8 embedding")
                item = MultimodalDataItem(
                    modality=Modality.AUDIO,
                    offsets=[(offset, offset + 4)],
                    precomputed_embeddings=embedding,
                )
                item.set_hash(
                    int.from_bytes(
                        hashlib.blake2b(raw, digest_size=8).digest(), "little"
                    )
                )
                items.append(item)
                continue
            if (
                not isinstance(data, dict)
                or data.get("format") != "llada3_live_features_v1"
            ):
                raise ValueError(
                    "Expected preprocessed LLaDA-Live audio features"
                )
            length, offset = data["feature_length"], data["offset"]
            if type(length) is not int or length <= 0 or type(offset) is not int:
                raise ValueError("Invalid LLaDA-Live audio length/offset")
            mel = torch.as_tensor(data["input_features"], dtype=torch.float32)
            if (
                mel.ndim != 2
                or mel.shape[0] != config.num_mel_bins
                or mel.shape[1] != ((length + chunk - 1) // chunk) * chunk
                or not torch.isfinite(mel).all()
            ):
                raise ValueError("Invalid LLaDA-Live mel shape, padding or values")
            count = (length // chunk) * 13 + ((length % chunk) + 7) // 8
            end = offset + count - 1
            if (
                offset <= previous_end
                or end >= len(input_text)
                or input_text[offset : end + 1]
                != [self.hf_config.audio_token_id] * count
            ):
                raise ValueError(
                    "LLaDA-Live audio features do not match prompt audio tokens"
                )
            item = MultimodalDataItem(
                modality=Modality.AUDIO,
                feature=mel.unsqueeze(0),
                offsets=[(offset, end)],
                model_specific_data={"feature_length": length},
            )
            # Equal padded features with different valid lengths must not share
            # the encoder cache entry. Recompute the hash on the server.
            digest = hashlib.blake2b(
                mel.numpy().tobytes() + str(length).encode(), digest_size=8
            ).digest()
            item.set_hash(int.from_bytes(digest, "little"))
            items.append(item)
            previous_end = end
        return MultimodalProcessorOutput(
            mm_items=items,
            input_ids=input_text,
            audio_token_id=self.hf_config.audio_token_id,
            padded_input_ids=MultimodalProcessorOutput.build_padded_input_ids(
                input_text, items
            ),
        )

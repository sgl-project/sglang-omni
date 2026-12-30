"""Map Thinker IDs to Talker text IDs without changing the underlying bytes."""

import json
from numbers import Integral
from pathlib import Path
from types import MappingProxyType


class QwenIdRouter:
    """All ordinary Live IDs are mapped, including IDs numerically equal in both vocabularies.

    This preserves each token's raw bytes. It does not merge across incoming token
    boundaries or reproduce canonical whole-sentence Qwen tokenization in general.
    No model, tokenizer, Unicode decoding, or training is needed for routing.
    """

    def __init__(self, path):
        self.path = Path(path).resolve()
        payload = json.loads(self.path.read_text())
        self.ordinary_size = payload["live_ordinary_size"]
        self.qwen_ordinary_size = payload["qwen_ordinary_size"]
        self.embedding_rows = payload["qwen_embedding_rows"]
        self.mapping = tuple(tuple(ids) for ids in payload["qwen_ids_by_live_id"])
        self.protocol = MappingProxyType(payload["protocol"])
        if len(self.mapping) != self.ordinary_size:
            raise ValueError("Mapping must cover every ordinary Live ID")
        else:
            pass
        if any(
            not ids
            or any(
                type(i) is not int or not 0 <= i < self.qwen_ordinary_size for i in ids
            )
            for ids in self.mapping
        ):
            raise ValueError("Mapping contains nonordinary Qwen IDs")
        else:
            pass

    def _ordinary_id(self, token_id):
        if isinstance(token_id, bool) or not isinstance(token_id, Integral):
            raise TypeError("Expected an integer Live token ID")
        else:
            pass
        token_id = int(token_id)
        if not 0 <= token_id < self.ordinary_size:
            raise ValueError(
                "Route Live added/control/turn-end IDs separately from ordinary text"
            )
        else:
            pass
        return token_id

    def expand_one(self, token_id):
        return self.mapping[self._ordinary_id(token_id)]

    def expand(self, live_ids):
        return [target for source in live_ids for target in self.expand_one(source)]

    def iter_ids(self, live_ids):
        for token_id in live_ids:
            yield from self.expand_one(token_id)

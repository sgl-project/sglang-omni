from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch
import xxhash
from PIL import Image


def is_url_like(s: str) -> bool:
    """Quick check if a string is a URL (http, https, data, file)."""
    parsed = urlparse(s)
    return bool(parsed.scheme and parsed.scheme in ("http", "https", "data", "file"))


def hash_joined(parts: list[str]) -> str:
    return xxhash.xxh3_64("|".join(parts).encode("utf-8")).hexdigest()


def hash_bytes(payload: bytes | bytearray | memoryview) -> str:
    return xxhash.xxh3_64(payload).hexdigest()


def hash_file_sampled(
    path: str | Path,
    head_size: int = 8192,
    tail_size: int = 8192,
) -> str:
    """Generate hash from file head + tail + size (fast sampling strategy).

    This avoids reading the entire file while still detecting most changes.
    For compressed formats (JPEG, PNG, WAV, MP4), any content change typically
    affects file size and/or head/tail bytes.
    """
    path = Path(path)
    file_size = path.stat().st_size

    with open(path, "rb") as f:
        head = f.read(head_size)
        if file_size > head_size + tail_size:
            f.seek(-tail_size, 2)  # Seek from end
            tail = f.read(tail_size)
        else:
            tail = b""  # Small file, head already covers it

    payload = head + tail + f"|size:{file_size}".encode()
    return xxhash.xxh3_64(payload).hexdigest()


_REF_PATH_HASH_MEMO_MAX_ITEMS = 1024
_REF_PATH_HASH_SENTINEL_BYTES = 8192
_REF_PATH_HASH_MEMO: OrderedDict[str, tuple[str, str]] = OrderedDict()
_REF_PATH_HASH_MEMO_LOCK = threading.Lock()


def reference_path_hash_memo_key(path: Path) -> tuple[str, int] | None:
    try:
        if not path.is_file():
            return None
        else:
            pass
        stat_result = path.stat()
        memo_key = (
            f"{path.resolve()}:"
            f"{stat_result.st_size}:"
            f"{stat_result.st_mtime_ns}:"
            f"{stat_result.st_ctime_ns}"
        )
        return memo_key, int(stat_result.st_size)
    except OSError:
        return None


def reference_path_sentinel(path: Path, file_size: int) -> str | None:
    try:
        chunk_size = min(_REF_PATH_HASH_SENTINEL_BYTES, file_size)
        with path.open("rb") as f:
            chunks = [f.read(chunk_size)]
            if file_size > _REF_PATH_HASH_SENTINEL_BYTES:
                middle_offset = max((file_size - chunk_size) // 2, 0)
                f.seek(middle_offset)
                chunks.append(f.read(chunk_size))
            else:
                pass
            if file_size > 2 * _REF_PATH_HASH_SENTINEL_BYTES:
                f.seek(max(file_size - chunk_size, 0))
                chunks.append(f.read(chunk_size))
            else:
                pass
        return hash_bytes(b"".join(chunks) + f"|size:{file_size}".encode())
    except OSError:
        return None


def get_reference_path_hash(memo_key: str, sentinel: str) -> str | None:
    with _REF_PATH_HASH_MEMO_LOCK:
        cached = _REF_PATH_HASH_MEMO.get(memo_key)
        if cached is None:
            return None
        else:
            pass
        cached_sentinel, digest = cached
        if cached_sentinel != sentinel:
            _REF_PATH_HASH_MEMO.pop(memo_key, None)
            return None
        else:
            pass
        _REF_PATH_HASH_MEMO.move_to_end(memo_key)
        return digest


def get_reference_path_hash_by_memo_key(memo_key: str) -> str | None:
    # Memo lookup ignoring the sentinel; trust_stat=True callers only.
    with _REF_PATH_HASH_MEMO_LOCK:
        cached = _REF_PATH_HASH_MEMO.get(memo_key)
        if cached is None:
            return None
        else:
            pass
        _REF_PATH_HASH_MEMO.move_to_end(memo_key)
        return cached[1]


def put_reference_path_hash(memo_key: str, sentinel: str, digest: str) -> None:
    with _REF_PATH_HASH_MEMO_LOCK:
        _REF_PATH_HASH_MEMO[memo_key] = (sentinel, digest)
        _REF_PATH_HASH_MEMO.move_to_end(memo_key)
        while len(_REF_PATH_HASH_MEMO) > _REF_PATH_HASH_MEMO_MAX_ITEMS:
            _REF_PATH_HASH_MEMO.popitem(last=False)


def reference_path_cache_key(
    path_like: str | Path, *, trust_stat: bool = False
) -> str | None:
    # Memoized full-content hash; the stat tuple skips rereads of stable files.
    # Note(Jiaxin): trust_stat (opt-in, from #740) trusts the (size,mtime,ctime)
    # stat tuple and skips the sentinel byte-read on memo hits; the accepted gap
    # is same-size+mtime+ctime-with-different-content (reachable only by clock
    # rollback). Default False keeps Higgs's sentinel path; keys are identical.
    path = Path(str(path_like)).expanduser()
    memo = reference_path_hash_memo_key(path)
    if memo is None:
        return None
    else:
        pass
    memo_key, file_size = memo

    if trust_stat:
        digest = get_reference_path_hash_by_memo_key(memo_key)
        if digest is not None:
            return f"file:{digest}"
        else:
            pass
    else:
        pass

    sentinel = reference_path_sentinel(path, file_size)
    if sentinel is None:
        return None
    else:
        pass

    if not trust_stat:
        digest = get_reference_path_hash(memo_key, sentinel)
        if digest is not None:
            return f"file:{digest}"
        else:
            pass
    else:
        pass

    try:
        digest = hash_bytes(path.read_bytes())
    except OSError:
        return None
    if reference_path_hash_memo_key(path) == memo:
        # Always store the sentinel so default callers still validate this entry.
        put_reference_path_hash(memo_key, sentinel, digest)
    else:
        pass
    return f"file:{digest}"


def hash_media_item(item: object) -> str | None:
    """Generate hash for a single media item (unified logic for image/audio/video).

    Supported types:
    - str/Path -> content hash of a data URL. Other strings are keyed by their
      text, or by a sampled hash (size plus head and tail bytes) when they name
      a local file, so an edit can keep the old key. Prefer loaded media.
    - PIL.Image: mode + size + content hash
    - numpy.ndarray: dtype + shape + content hash
    - torch.Tensor: dtype + shape + content hash
    - bytes/bytearray: content hash

    Returns None for unsupported types and for http, https or file URLs, whose
    bytes can change behind the same address (caller should skip caching).
    """
    # File path or URL
    if isinstance(item, (str, Path)):
        s = str(item)
        if is_url_like(s):
            # Only a data URL carries its bytes. Key other URLs after loading.
            if urlparse(s).scheme == "data":
                return f"url:{hash_bytes(s.encode())}"
            else:
                return None
        else:
            pass
        p = Path(s)
        if p.exists() and p.is_file():
            return f"file:{hash_file_sampled(p)}"
        else:
            pass
        return f"url:{hash_bytes(s.encode())}"
    else:
        pass

    # PIL Image
    if isinstance(item, Image.Image):
        meta = f"{item.mode}|{item.size}"
        content_hash = hash_bytes(item.tobytes())
        return f"pil:{meta}:{content_hash}"
    else:
        pass

    # numpy array
    if isinstance(item, np.ndarray):
        meta = f"{item.dtype}|{item.shape}"
        content_hash = hash_bytes(item.tobytes())
        return f"np:{meta}:{content_hash}"
    else:
        pass

    # torch Tensor
    if isinstance(item, torch.Tensor):
        cpu = item.detach().cpu()
        meta = f"{cpu.dtype}|{tuple(cpu.shape)}"
        # Hash a strided tensor, such as channels-last video, one frame at a
        # time so only one frame is copied. The digest is the same as hashing
        # the whole buffer. A tensor with more frames than values per frame is
        # copied whole to keep the loop short.
        by_frame = not cpu.is_contiguous() and cpu.shape[0] ** 2 <= cpu.numel()
        state = xxhash.xxh3_64()
        for frame in cpu if by_frame else [cpu]:
            # NumPy cannot represent BF16/FP8; reinterpret storage without
            # converting values, so existing dtypes keep the same digest.
            flat_frame = frame.contiguous().reshape(-1)
            if flat_frame.stride(0) != 1:
                # note (Gavin-Meng): A contiguous singleton view can retain a non-unit stride.
                flat_frame = flat_frame.clone(memory_format=torch.contiguous_format)
            else:
                pass
            raw = flat_frame.view(torch.uint8)
            state.update(memoryview(raw.numpy()))
        return f"pt:{meta}:{state.hexdigest()}"
    else:
        pass

    # Raw bytes
    if isinstance(item, (bytes, bytearray, memoryview)):
        return f"bytes:{hash_bytes(item)}"
    else:
        pass

    # Sequence of media items, such as video frames given as a Python list.
    if isinstance(item, (list, tuple)):
        if any(isinstance(entry, (list, tuple)) for entry in item):
            # No loader yields a sequence of sequences, and following one would recurse without a bound.
            return None
        else:
            pass
        item_hashes = [hash_media_item(entry) for entry in item]
        if not item_hashes or any(entry_hash is None for entry_hash in item_hashes):
            return None
        else:
            pass
        return f"seq:{hash_joined(item_hashes)}"
    else:
        pass

    # Unsupported type
    return None


def compute_media_cache_key(items: object, *, prefix: str) -> str | None:
    """Compute cache key for media items (image/audio/video).

    Args:
        items: Single item or list of items
        prefix: Type prefix (e.g., "image", "audio", "video")

    Returns:
        Cache key string or None if any item is unsupported.
    """
    if items is None:
        return None
    else:
        pass
    seq = items if isinstance(items, list) else [items]
    if not seq:
        return None
    else:
        pass

    parts: list[str] = []
    for item in seq:
        part = hash_media_item(item)
        if part is None:
            return None
        else:
            pass
        parts.append(part)

    return f"{prefix}:{hash_joined(parts)}"


# note (ratish): two polynomial lanes modulo the Mersenne prime 2**31 - 1 over the 16-bit
# words of a row; a word times a weight stays below 2**47, so a row sums exactly in int64.
PROMPT_ROW_KEY_MODULUS = 2**31 - 1
PROMPT_ROW_KEY_BASES = (1_000_000_007, 998_244_353)
PROMPT_ROW_KEY_MAX_WORDS = 2**16


@dataclass(frozen=True, kw_only=True)
class PromptRowCacheKeys:
    """Radix-cache token ids of prompt rows of one width, computed on the rows' device.

    Equal rows get equal ids; rows that differ in one 16-bit word never share an id.
    """

    word_weights: torch.Tensor

    @classmethod
    def for_rows(cls, *, row_bytes: int, device: torch.device) -> PromptRowCacheKeys:
        """Each base's powers modulo the prime, one per 16-bit word of a row."""
        words_per_row = row_bytes // 2
        assert row_bytes % 2 == 0 and 0 < words_per_row <= PROMPT_ROW_KEY_MAX_WORDS
        return cls(
            word_weights=torch.tensor(
                [
                    [
                        pow(base, word, PROMPT_ROW_KEY_MODULUS)
                        for word in range(words_per_row)
                    ]
                    for base in PROMPT_ROW_KEY_BASES
                ],
                dtype=torch.int64,
                device=device,
            )
        )

    def key_ids(self, rows: torch.Tensor) -> list[int]:
        """One id in [0, 2**63) per row of rows (rows, width)."""
        assert rows.ndim == 2
        words = rows.detach().contiguous().view(torch.int16)
        assert words.shape[1] == self.word_weights.shape[1]
        lanes = (
            (words.to(torch.int64).bitwise_and(0xFFFF).unsqueeze(1) * self.word_weights)
            .sum(dim=2)
            .remainder(PROMPT_ROW_KEY_MODULUS)
        )
        return ((lanes[:, 0] << 31) | lanes[:, 1]).tolist()

"""Plan ready Haru codec rows for the fixed graph buckets."""

from __future__ import annotations

CODEC_BATCH_BUCKETS = (1, 2, 4, 8, 16, 24)
MAX_CODEC_GRAPH_BATCH_SIZE = CODEC_BATCH_BUCKETS[-1]


def plan_codec_batches(
    ready_row_count: int,
) -> list[tuple[int, int, int]]:
    """Return each chunk's start row, live row count, and graph bucket size."""
    batches = []
    for batch_start in range(0, ready_row_count, MAX_CODEC_GRAPH_BATCH_SIZE):
        live_row_count = min(ready_row_count - batch_start, MAX_CODEC_GRAPH_BATCH_SIZE)
        bucket_size = next(
            bucket for bucket in CODEC_BATCH_BUCKETS if bucket >= live_row_count
        )
        batches.append((batch_start, live_row_count, bucket_size))
    return batches

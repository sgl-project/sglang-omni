"""Plan ready Haru decoder rows for the fixed graph buckets."""

from __future__ import annotations

DECODER_BATCH_BUCKETS = (1, 2, 4, 8, 16, 24)
MAX_DECODER_GRAPH_BATCH_SIZE = DECODER_BATCH_BUCKETS[-1]


def plan_decoder_batches(
    ready_row_count: int,
) -> list[tuple[int, int, int]]:
    """Return each chunk's start row, live row count, and graph bucket size."""
    batches = []
    for batch_start in range(0, ready_row_count, MAX_DECODER_GRAPH_BATCH_SIZE):
        live_row_count = min(
            ready_row_count - batch_start, MAX_DECODER_GRAPH_BATCH_SIZE
        )
        bucket_size = next(
            bucket for bucket in DECODER_BATCH_BUCKETS if bucket >= live_row_count
        )
        batches.append((batch_start, live_row_count, bucket_size))
    return batches

# SPDX-License-Identifier: Apache-2.0
"""Entering new rows: their sampling state, KV slots and input embeddings, read from what the host wrote to pinned memory."""

from enum import IntEnum

import cutlass
from cutlass import cute
from cutlass.experimental import primitives as p

from sglang_omni.models.gpt_sovits.cutedsl.primitives import (
    halves,
    pack_halves,
    pointer,
    round_half,
    shared_array,
)

THREADS = 256
WIDTH = 512
FEATURES = 1024
VOCABULARY = 1025
FEATURE_TILE = 16
TOKEN_TILE = 16


class Entry(IntEnum):
    """The 64-bit words that describe one new row. An address is that of a tensor on the device."""

    POOL_ROW = 0
    PHONES = 1
    HISTORY = 2
    FIRST_SLOT = 3
    MAX_NEW_TOKENS = 4
    TOP_K = 5
    SEED = 6
    HAS_SEED = 7
    PHONE_IDS = 8
    BERT_FEATURES = 9
    BERT_FEATURE_STRIDE = 10
    SEMANTIC_IDS = 11
    PENALTY_AND_TOP_P = 12
    TEMPERATURE = 13


ENTRY_WORDS = 16


def device_array(
    address: cutlass.Int64, dtype: type[cutlass.Numeric]
) -> cutlass.Pointer:
    return cutlass.inttoptr(address, cutlass.AddressSpace.gmem, dtype)


def float_bits(word: cutlass.Int64) -> cutlass.Float32:
    return cutlass.Uint32(word).bitcast(cutlass.Float32)


def channel_pair(
    tensor: cute.Tensor, row: cutlass.Int64, thread: cutlass.Int32
) -> cutlass.Pointer:
    """The two channels of a row of [rows, width] that a thread works on."""
    return pointer(tensor, cutlass.Uint32) + row * (WIDTH // 2) + thread


@cute.kernel
def admit_kernel(
    host_entries: cutlass.Int64,
    count: cutlass.Int32,
    cache_slots: cute.Tensor,
    entries: cute.Tensor,
    locations: cute.Tensor,
    lengths: cute.Tensor,
    pool_rows: cute.Tensor,
    phone_counts: cute.Tensor,
    generated_counts: cute.Tensor,
    max_new_tokens: cute.Tensor,
    finished: cute.Tensor,
    seen: cute.Tensor,
    knobs: cute.Tensor,
    top_ks: cute.Tensor,
    seeds: cute.Tensor,
    seeded: cute.Tensor,
    tokens: cutlass.Int32,
) -> None:
    """One block a row: its state in the request pool, its KV slots and the ids its repetition penalty starts from. A row past count stays empty and draws for the scratch pool row."""
    row, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    words = shared_array(cutlass.Int64, ENTRY_WORDS)
    if thread < ENTRY_WORDS:
        word = cutlass.Int64(0)
        if row < count:
            source = device_array(host_entries, cutlass.Int64)
            word = (source + row * ENTRY_WORDS + thread).load()
        else:
            pass
        (words + thread).store(word)
        entries[row, thread] = word
    else:
        pass
    p.barrier_cta_sync()
    entry = [(words + index).load() for index in range(len(Entry))]
    pool_row = cutlass.Int32(entry[Entry.POOL_ROW])
    phones = cutlass.Int32(entry[Entry.PHONES])
    history = cutlass.Int32(entry[Entry.HISTORY])
    if thread == 0:
        lengths[0, row] = phones + history
        lengths[1, row] = phones
        pool_rows[row] = cutlass.select_(
            row < count, entry[Entry.POOL_ROW], cutlass.Int64(top_ks.shape[0] - 1)
        )
    else:
        pass
    if row < count:
        if thread == 0:
            phone_counts[pool_row] = entry[Entry.PHONES]
            generated_counts[pool_row] = cutlass.Int64(0)
            max_new_tokens[pool_row] = entry[Entry.MAX_NEW_TOKENS]
            finished[pool_row] = cutlass.Uint8(0)
            top_ks[pool_row] = entry[Entry.TOP_K]
            seeds[pool_row] = entry[Entry.SEED]
            seeded[pool_row] = cutlass.Uint8(entry[Entry.HAS_SEED])
            knobs[0, pool_row] = float_bits(entry[Entry.PENALTY_AND_TOP_P])
            knobs[1, pool_row] = float_bits(entry[Entry.PENALTY_AND_TOP_P] >> 32)
            knobs[2, pool_row] = float_bits(entry[Entry.TEMPERATURE])
        else:
            pass
        first_slot = cutlass.Int32(entry[Entry.FIRST_SLOT])
        for token in range(thread, phones + history, THREADS):
            locations[row * tokens + token] = cache_slots[first_slot + token]
        flags = pointer(seen, cutlass.Uint8) + cutlass.Int64(pool_row) * VOCABULARY
        for token in range(thread, VOCABULARY, THREADS):
            (flags + token).store(cutlass.Uint8(0))
        p.barrier_cta_sync()
        semantic_ids = device_array(entry[Entry.SEMANTIC_IDS], cutlass.Int64)
        for index in range(thread, history, THREADS):
            (flags + (semantic_ids + index).load()).store(cutlass.Uint8(1))
    else:
        pass


@cute.kernel
def gather_features_kernel(
    entries: cute.Tensor, features: cute.Tensor, tokens: cutlass.Int32
) -> None:
    """BERT features [channels, phones] of each row to [phones, channels] at its place in the batch."""
    tile, row, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    phones = cutlass.Int32(entries[row, int(Entry.PHONES)])
    source = device_array(entries[row, int(Entry.BERT_FEATURES)], cutlass.Uint16)
    stride = entries[row, int(Entry.BERT_FEATURE_STRIDE)]
    target = pointer(features, cutlass.Uint16)
    for item in range(thread, phones * FEATURE_TILE, THREADS):
        channel = tile * FEATURE_TILE + item % FEATURE_TILE
        phone = item // FEATURE_TILE
        value = (source + cutlass.Int64(channel) * stride + phone).load()
        place = cutlass.Int64(row * tokens + phone) * FEATURES + channel
        (target + place).store(value)


@cute.kernel
def embed_prompt_kernel(
    entries: cute.Tensor,
    projected: cute.Tensor,
    text_embedding: cute.Tensor,
    audio_embedding: cute.Tensor,
    position_table: cute.Tensor,
    text_position_alpha: cute.Tensor,
    audio_position_alpha: cute.Tensor,
    output: cute.Tensor,
    tokens: cutlass.Int32,
) -> None:
    """Phones with their projected BERT features, then semantic ids, each counting positions from zero. A thread adds two channels of the tokens of its tile."""
    tile, row, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    phones = cutlass.Int32(entries[row, int(Entry.PHONES)])
    length = phones + cutlass.Int32(entries[row, int(Entry.HISTORY)])
    phone_ids = device_array(entries[row, int(Entry.PHONE_IDS)], cutlass.Int64)
    semantic_ids = device_array(entries[row, int(Entry.SEMANTIC_IDS)], cutlass.Int64)
    text_alpha = cutlass.Float32(text_position_alpha[0])
    audio_alpha = cutlass.Float32(audio_position_alpha[0])

    first = tile * TOKEN_TILE
    for token in range(first, cute.math.min(length, first + TOKEN_TILE)):
        cell = cutlass.Int64(row * tokens + token)
        position, alpha = token, text_alpha
        low, high = cutlass.Float32(0), cutlass.Float32(0)
        if token < phones:
            phone = (phone_ids + token).load()
            low, high = halves([channel_pair(text_embedding, phone, thread).load()])
            low_update, high_update = halves(
                [channel_pair(projected, cell, thread).load()]
            )
            low = round_half(low + low_update)
            high = round_half(high + high_update)
        else:
            position, alpha = token - phones, audio_alpha
            semantic_id = (semantic_ids + position).load()
            low, high = halves(
                [channel_pair(audio_embedding, semantic_id, thread).load()]
            )
        low_place, high_place = halves(
            [channel_pair(position_table, cutlass.Int64(position), thread).load()]
        )
        channel_pair(output, cell, thread).store(
            pack_halves(
                low + round_half(alpha * low_place),
                high + round_half(alpha * high_place),
            )
        )

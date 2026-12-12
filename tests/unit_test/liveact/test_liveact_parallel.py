# SPDX-License-Identifier: Apache-2.0

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from sglang_omni.models.liveact.model import BLOCK_LATENTS
from sglang_omni.models.liveact.transformer import (
    MEMORY_LATENTS,
    LiveActTransformer,
    SelfAttention,
)

HEADS = 4
HEAD_DIM = 32
SIZE = 8
FRAME_TOKENS = (SIZE // 2) ** 2


def tiny_transformer(group: dist.ProcessGroup | None) -> LiveActTransformer:
    torch.manual_seed(0)
    model = LiveActTransformer(
        in_dim=36,
        dim=HEADS * HEAD_DIM,
        ffn_dim=256,
        freq_dim=256,
        out_dim=16,
        num_heads=HEADS,
        num_layers=2,
        eps=1e-6,
        text_len=8,
        audio_window=5,
        intermediate_dim=32,
        output_dim=64,
        context_tokens=4,
        vae_scale=4,
        group=group,
    )
    for parameter in model.parameters():
        parameter.data.normal_(0, 0.05)
    return model.to(torch.bfloat16).eval()


def run_blocks(model: LiveActTransformer, heads: int) -> list[torch.Tensor]:
    torch.manual_seed(1)
    cache = {
        step: {
            layer: {
                name: torch.zeros(
                    1, FRAME_TOKENS * 14, heads, HEAD_DIM, dtype=torch.bfloat16
                )
                for name in "kv"
            }
            for layer in range(2)
        }
        for step in range(3)
    }
    outputs = []
    # Note (Junnan Li): The model runs under bf16 autocast, as on the GPU.
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        context = model.embed_context(
            torch.randn(5, 4096).bfloat16(), torch.randn(1, 257, 1280).bfloat16()
        )
        audio = torch.randn(1, 53, 5, 12, 768)
        condition = torch.randn(20, 14, SIZE, SIZE).bfloat16()
        for block in range(3):
            if block == 0:
                start, end = 0, MEMORY_LATENTS
            else:
                start, end = MEMORY_LATENTS, MEMORY_LATENTS + BLOCK_LATENTS
            latent = torch.randn(16, end - start, SIZE, SIZE).bfloat16()
            for step in range(3):
                outputs.append(
                    model(
                        latent,
                        torch.tensor([1000.0 - 100 * step]),
                        y=condition[:, start:end],
                        context=context,
                        audio=audio,
                        cache=cache[step],
                        start=start * FRAME_TOKENS,
                        end=end * FRAME_TOKENS,
                        update_cache=block > 1,
                        skip_audio=step == 0,
                    )
                )
    return outputs


def rank_main(rank: int, port: int, queue, received) -> None:
    dist.init_process_group(
        "gloo",
        store=dist.TCPStore("127.0.0.1", port, is_master=False),
        rank=rank,
        world_size=2,
    )
    model = tiny_transformer(dist.group.WORLD)
    outputs = run_blocks(model, HEADS // 2)
    if rank == 0:
        queue.put(outputs)
        received.wait(120)
    else:
        pass
    dist.destroy_process_group()


def test_two_ranks_split_by_heads_match_one_before_the_memory_updates():
    # Note (Junnan Li): The test holds the store's port from the start, so no other process can take it before the ranks connect.
    store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
    port = store.port
    context = mp.get_context("spawn")
    queue = context.Queue()
    received = context.Event()
    ranks = [
        context.Process(target=rank_main, args=(r, port, queue, received))
        for r in (0, 1)
    ]
    for process in ranks:
        process.start()
    split = queue.get(timeout=120)
    received.set()
    for process in ranks:
        process.join(60)
    whole = run_blocks(tiny_transformer(None), HEADS)
    # Note (Junnan Li): Blocks 0 and 1 read the same caches on one GPU and two, so their outputs differ only by bf16 rounding in a different summation order, within one bf16 step of the output's largest value; from block 2 on the memory is compressed by the two-GPU rule, which the next test checks.
    for one, two in zip(whole[:6], split[:6]):
        torch.testing.assert_close(
            two,
            one,
            rtol=0,
            atol=torch.finfo(torch.bfloat16).eps * one.abs().max().item(),
        )


def compressed_rank_main(rank: int, port: int, queue, received) -> None:
    dist.init_process_group(
        "gloo",
        store=dist.TCPStore("127.0.0.1", port, is_master=False),
        rank=rank,
        world_size=2,
    )
    attention = SelfAttention(HEADS * HEAD_DIM, HEADS, 1e-6, dist.group.WORLD, rank)
    attention.memory_proj_k.weight.data = memory_weight()
    heads = slice(rank * HEADS // 2, (rank + 1) * HEADS // 2)
    cache = memory_cache()[:, :, heads].contiguous()
    with torch.no_grad():
        attention.update_memory(cache, FRAME_TOKENS)
    queue.put((rank, cache))
    received.wait(120)
    dist.destroy_process_group()


def memory_weight() -> torch.Tensor:
    torch.manual_seed(2)
    return torch.randn(HEADS * HEAD_DIM, 1, 5)


def memory_cache() -> torch.Tensor:
    torch.manual_seed(3)
    return torch.randn(1, 14 * FRAME_TOKENS, HEADS, HEAD_DIM)


def authors_compress(frames: torch.Tensor) -> torch.Tensor:
    b, n, h, c = frames.shape
    x = F.conv1d(
        frames.reshape(b, n, h * c).transpose(1, 2),
        memory_weight(),
        stride=5,
        groups=h * c,
    )
    return x.view(b, h, c, n // 5).permute(0, 3, 1, 2)


def test_two_ranks_compress_the_memory_as_the_authors_two_gpu_code_does():
    store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
    port = store.port
    context = mp.get_context("spawn")
    queue = context.Queue()
    received = context.Event()
    ranks = [
        context.Process(target=compressed_rank_main, args=(r, port, queue, received))
        for r in (0, 1)
    ]
    for process in ranks:
        process.start()
    caches = dict(queue.get(timeout=120) for _ in ranks)
    received.set()
    for process in ranks:
        process.join(60)
    fs = FRAME_TOKENS
    cache = memory_cache()
    # Note (Junnan Li): The authors' two-GPU code (model_memory_sp.py) holds memory frames 0-2 and block frames 0-3 on the first GPU and the rest on the second, with every head, and compresses each GPU's own frames.
    first = torch.cat([cache[:, : 3 * fs], cache[:, 6 * fs : 10 * fs]], dim=1)
    second = torch.cat([cache[:, 3 * fs : 6 * fs], cache[:, 10 * fs : 14 * fs]], dim=1)
    first[:, 2 * fs : 3 * fs] = authors_compress(first[:, 2 * fs : 7 * fs])
    second[:, :fs] = authors_compress(second[:, : 5 * fs])
    second[:, fs : 3 * fs] = second[:, 5 * fs : 7 * fs]
    memory = torch.cat([first[:, : 3 * fs], second[:, : 3 * fs]], dim=1)
    for rank in (0, 1):
        heads = slice(rank * HEADS // 2, (rank + 1) * HEADS // 2)
        torch.testing.assert_close(
            caches[rank][:, : MEMORY_LATENTS * fs], memory[:, :, heads]
        )

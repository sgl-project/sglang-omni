# SPDX-License-Identifier: Apache-2.0

import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang_omni.models.liveact.transformer import (
    BLOCK_LATENTS,
    MEMORY_LATENTS,
    LiveActTransformer,
)

HEADS = 4
HEAD_DIM = 32
SIZE = 8
FRAME_TOKENS = (SIZE // 2) ** 2


def tiny_transformer() -> LiveActTransformer:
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
            first = min(block, 1)
            start = (0, MEMORY_LATENTS)[first]
            end = start + (MEMORY_LATENTS, BLOCK_LATENTS)[first]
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


def rank_main(rank: int, port: int, queue) -> None:
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2
    )
    model = tiny_transformer()
    model.parallelize(dist.group.WORLD)
    outputs = run_blocks(model, HEADS // 2)
    if rank == 0:
        queue.put(outputs)
    else:
        pass
    dist.destroy_process_group()


def test_two_ranks_split_by_heads_match_one_before_the_memory_updates():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    context = mp.get_context("spawn")
    queue = context.Queue()
    ranks = [context.Process(target=rank_main, args=(r, port, queue)) for r in (0, 1)]
    for process in ranks:
        process.start()
    split = queue.get(timeout=120)
    for process in ranks:
        process.join(60)
    whole = run_blocks(tiny_transformer(), HEADS)
    # Note (Junnan Li): Blocks 0 and 1 read the same caches on one GPU and two; block 2 compresses the memory by the two-GPU rule.
    same = max(
        (a.float() - b.float()).abs().max().item() for a, b in zip(whole[:6], split[:6])
    )
    assert same < 1e-2
    assert (whole[6].float() - split[6].float()).abs().max().item() > 10 * max(
        same, 1e-3
    )


def test_the_two_gpu_memory_rule_compresses_each_gpus_own_frames(monkeypatch):
    model = tiny_transformer()
    attention = model.blocks[0].self_attn
    cache = torch.randn(1, FRAME_TOKENS * 14, HEADS, HEAD_DIM, dtype=torch.bfloat16)
    frames = [frame.clone() for frame in cache.split(FRAME_TOKENS, dim=1)]
    expected = list(frames)
    # Note (Junnan Li): The authors' first GPU holds memory frames 0-2 and block frames 0-3, the second memory 3-5 and block 4-7.
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    with torch.no_grad():
        expected[2] = attention.compress(torch.cat([frames[2], *frames[6:10]], dim=1))
        expected[3] = attention.compress(
            torch.cat([*frames[3:6], *frames[10:12]], dim=1)
        )
        expected[4], expected[5] = frames[12], frames[13]
        attention.group = object()
        attention.update_memory(cache, FRAME_TOKENS)
    assert torch.allclose(cache, torch.cat(expected, dim=1))

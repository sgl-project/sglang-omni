# SPDX-License-Identifier: Apache-2.0

import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from diffusers import AutoencoderKLWan

from sglang_omni.models.liveact.decoder import HALO_ROWS, StreamingDecoder

ROWS = 2 * HALO_ROWS
COLUMNS = 3


def tiny_vae() -> AutoencoderKLWan:
    torch.manual_seed(0)
    vae = AutoencoderKLWan(base_dim=8, z_dim=4, dim_mult=[1, 2, 2, 2])
    for parameter in vae.parameters():
        parameter.data.normal_(0, 0.2)
    return vae.eval()


def decode_blocks(group: dist.ProcessGroup | None) -> list[torch.Tensor]:
    vae = tiny_vae()
    mean = torch.zeros(1, 4, 1, 1, 1)
    inv_std = torch.ones(1, 4, 1, 1, 1)
    decoder = StreamingDecoder(vae, mean, inv_std, ROWS, group)
    torch.manual_seed(1)
    with torch.no_grad():
        return [
            decoder.decode(torch.randn(4, latents, ROWS, COLUMNS), index == 0)
            for index, latents in enumerate((2, 3, 3))
        ]


def rank_main(rank: int, port: int, queue) -> None:
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2
    )
    outputs = decode_blocks(dist.group.WORLD)
    if rank == 0:
        queue.put(outputs)
    else:
        pass
    dist.destroy_process_group()


def test_two_ranks_decoding_bands_match_the_whole_frame_decode():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    context = mp.get_context("spawn")
    queue = context.Queue()
    ranks = [context.Process(target=rank_main, args=(r, port, queue)) for r in (0, 1)]
    for process in ranks:
        process.start()
    split = queue.get(timeout=300)
    for process in ranks:
        process.join(60)
    whole = decode_blocks(None)
    assert [video.shape for video in split] == [video.shape for video in whole]
    # Note (Junnan Li): the first block's first latent makes one frame, each later latent four.
    assert [video.shape[2] for video in whole] == [5, 12, 12]
    for a, b in zip(split, whole):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

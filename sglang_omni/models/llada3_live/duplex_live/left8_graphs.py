"""Batched CNN Left8 inference. One audio worker owns all replay buffers."""

import time
from collections import Counter

import torch
import torch.nn.functional as F

from sglang_omni.models.llada3_live.duplex_live.left_context_encoder import (
    LeftContextEncoder,
)


class Left8Graphs:
    def __init__(self, audio, limit):
        self.audio = audio
        self.graphs = {}
        self.counts = Counter()
        self.limit = limit
        self.buckets = [n for n in (1, 2, 4, 8) if n < limit] + [limit]
        self.context = LeftContextEncoder(audio.context_model, 8)
        self.stream = torch.cuda.Stream(device=audio.device)
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.inference_mode(), torch.cuda.stream(self.stream):
            # HF may retain this non-persistent buffer in FP32. Captured
            # kernels hold only a pointer, so keep the BF16 cast alive.
            self.pos = audio.encoder.positional_embedding.positional_embedding[:5].to(
                audio.encoder.conv1.weight
            )
            for n in range(1, 10):
                for batch in self.buckets:
                    self.capture(batch, n)
        self.stream.synchronize()

    def capture(self, batch, n):
        encoder = self.audio.encoder
        weight = encoder.conv1.weight
        mel = weight.new_zeros((batch, 128, 100))
        pos = self.pos
        history = weight.new_zeros((batch, n - 1, 5, pos.shape[-1]))
        # The delivery SDPA layers call lengths.tolist() to split sequences.
        # These boundaries are constants at capture time, never GPU reads.
        cu = torch.arange(2, dtype=torch.int32, device="cpu") * (5 * n)

        def forward():
            current = self.context.cnn(mel)
            blocks = torch.cat((history, current[:, None]), dim=1)
            # Position numbering starts at zero independently for each chunk.
            # Preserve the delivery's BF16 GEMM shapes across batch sizes.
            tails = []
            for hidden in (blocks + pos).flatten(1, 2).unbind(0):
                for layer in encoder.layers:
                    hidden = layer(hidden, cu)[0]
                tails.append(encoder.layer_norm(hidden)[-5:])
            return current, self.audio.projector(torch.stack(tails))

        for _ in range(2):
            forward()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream):
            current, result = forward()
        self.graphs[batch, n] = (graph, mel, history, current, result)

    @torch.inference_mode()
    def encode(self, contexts, waves):
        started = time.perf_counter()
        size = len(contexts)
        n = min(9, contexts[0].seen + 1)
        batch = next(b for b in self.buckets if b >= size)
        graph, mel, history, current, result = self.graphs[batch, n]
        features = self.audio.extractor(
            list(waves),
            sampling_rate=16000,
            padding=False,
            truncation=False,
            return_tensors="np",
        ).input_features
        if features.shape != (size, 128, 40):
            raise ValueError(f"Invalid batched Mel shape: {features.shape}")
        else:
            pass
        with torch.cuda.stream(self.stream):
            mel[:size].copy_(F.pad(torch.as_tensor(features), (0, 60)))
            if n > 1:
                for row, ctx in enumerate(contexts):
                    torch.stack(list(ctx.history)[1 - n :], out=history[row])
            else:
                pass
            prepare = (time.perf_counter() - started) * 1000
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            graph.replay()
            stop.record()
            # Graph outputs are overwritten on the next replay. Neither the
            # session deque nor the asynchronous Thinker may alias them.
            cnn = current[:size].clone()
            embeds = result[:size].clone()
            finite = torch.isfinite(embeds).all(dim=(1, 2)).tolist()
        self.counts[size] += 1
        for i, ctx in enumerate(contexts):
            if finite[i]:
                ctx.history.append(cnn[i])
                ctx.seen += 1
                ctx.record()
            else:
                pass
        timing = dict(
            prepare=prepare,
            audio_encoder=start.elapsed_time(stop),
            audio_batch=size,
            audio_graph_batch=batch,
        )
        return embeds, finite, timing

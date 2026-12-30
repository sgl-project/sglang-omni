"""Windowed left context over per-400ms CNN tokens; emit current 5 tokens only."""

from collections import deque

import torch
import torch.nn.functional as F

# The audio encoder attends to this many chunks before the current one.
LEFT_CONTEXT_CHUNKS = 8


class LeftContextEncoder:
    def __init__(self, model):
        self.model = model
        self.encoder = model.audio_encoder
        self.history = deque(maxlen=LEFT_CONTEXT_CHUNKS + 1)
        self.seen = 0

    def cnn(self, mel):
        e = self.encoder
        assert mel.shape[1:] == (128, 100)
        x = F.gelu(e.conv1(mel[:, None]))
        x = F.gelu(e.conv2(x))
        x = F.gelu(e.conv3(x))
        b, c, f, t = x.shape
        x = e.conv_out(x.permute(0, 3, 1, 2).contiguous().view(b, t, c * f))
        return x[:, :5].contiguous()

    def window(self, blocks):
        e = self.encoder
        pos = e.positional_embedding.positional_embedding[:5]
        x = torch.cat([b + pos.to(b.dtype) for b in blocks], dim=0)
        # Preserve the original encoder's per-CNN-block positional convention.
        cu = torch.tensor([0, len(x)], device=x.device, dtype=torch.int32)
        for layer in e.layers:
            x = layer(x, cu)[0]
        x = e.layer_norm(x)
        return self.model.multi_modal_projector(x[-5:])[None]

    def encode(self, mel):
        mel = mel.to(
            device=self.encoder.conv1.weight.device,
            dtype=self.encoder.conv1.weight.dtype,
        )
        self.history.append(self.cnn(mel)[0])
        self.seen += 1
        return self.window(self.history)

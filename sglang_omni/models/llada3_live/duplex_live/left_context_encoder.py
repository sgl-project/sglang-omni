"""Windowed left context over per-400ms CNN tokens; emit current 5 tokens only."""

from collections import deque

import torch
import torch.nn.functional as F


class LeftContextEncoder:
    def __init__(self, model, left_chunks):
        assert isinstance(left_chunks, int) and left_chunks >= 0
        self.model = model
        self.encoder = model.audio_encoder
        self.left_chunks = left_chunks
        self.history = deque(maxlen=left_chunks + 1)
        self.seen = 0
        self.audit = []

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
        assert x.shape[0] <= 5 * (self.left_chunks + 1)
        # Preserve the original encoder's per-CNN-block positional convention.
        cu = torch.tensor([0, len(x)], device=x.device, dtype=torch.int32)
        for layer in e.layers:
            x = layer(x, cu)[0]
        x = e.layer_norm(x)
        return self.model.multi_modal_projector(x[-5:])[None]

    def encode(self, mel, frames):
        assert frames == 40
        mel = mel.to(
            device=self.encoder.conv1.weight.device,
            dtype=self.encoder.conv1.weight.dtype,
        )
        self.history.append(self.cnn(mel)[0])
        self.seen += 1
        y = self.window(self.history)
        assert y.shape[1] == 5 and torch.isfinite(y).all()
        self.record()
        return y

    def record(self):
        self.audit.append(
            {
                "current_chunk": self.seen - 1,
                "first_visible_chunk": max(0, self.seen - 1 - self.left_chunks),
                "visible_chunks": len(self.history),
                "encoder_tokens": len(self.history) * 5,
                "emitted_tokens": 5,
            }
        )

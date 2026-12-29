"""Encode the previous eight raw 400 ms slices and emit the current five tokens.

This optional audio mode recomputes Mel, CNN and attention over
each complete window. Encoder KV or independently computed Mel blocks are not
equivalent to that training path.
"""

import time
import types
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
from .streaming.audio_encoder import (
    ALL_ATTENTION_FUNCTIONS,
    eager_attention_forward,
)


def _capture_attention(self, hidden_states, cu_seqlens, **kwargs):
    """Use the encoder's attention arithmetic with a static capture length."""
    length = hidden_states.size(0)
    query = self.q_proj(hidden_states).reshape(length, self.num_heads, -1)
    key = self.k_proj(hidden_states).reshape(length, self.num_heads, -1)
    value = self.v_proj(hidden_states).reshape(length, self.num_heads, -1)
    query = query.transpose(0, 1).unsqueeze(0)
    key = key.transpose(0, 1).unsqueeze(0)
    value = value.transpose(0, 1).unsqueeze(0)
    interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
    )
    output, _ = interface(
        self,
        query,
        key,
        value,
        attention_mask=None,
        scaling=self.scaling,
        dropout=0.0,
        cu_seq_lens_q=cu_seqlens,
        cu_seq_lens_k=cu_seqlens,
        max_length_q=self._left_graph_max_length,
        max_length_k=self._left_graph_max_length,
        is_causal=False,
        **kwargs,
    )
    return self.out_proj(output.reshape(length, -1).contiguous())


class RawWaveWindowEngine:
    def __init__(self, audio):
        self.audio = audio
        encoder = audio.encoder
        pe = encoder.positional_embedding
        existing = pe.positional_embedding
        table = type(pe)(
            max(len(existing), 45), existing.shape[1], max_timescale=pe.max_timescale
        )
        self.positions = table.positional_embedding.to(
            device=existing.device, dtype=existing.dtype
        )
        assert torch.equal(self.positions[: len(existing)], existing)
        for conv in [encoder.conv1, encoder.conv2, encoder.conv3]:
            assert (
                conv.kernel_size[-1],
                conv.stride[-1],
                conv.padding[-1],
                conv.dilation[-1],
            ) == (3, 2, 1, 1)
        self.cu = {
            n: torch.tensor([0, n * 5], device=audio.device, dtype=torch.int32)
            for n in range(1, 10)
        }
        self.graphs = {}
        original = [layer.self_attn.forward for layer in encoder.layers]
        try:
            for layer in encoder.layers:
                layer.self_attn.forward = types.MethodType(
                    _capture_attention, layer.self_attn
                )
            for n in range(1, 10):
                mel = torch.zeros(
                    1, 128, n * 40, device=audio.device, dtype=torch.bfloat16
                )
                for layer in encoder.layers:
                    layer.self_attn._left_graph_max_length = n * 5
                graph, value = self.capture(lambda: self.window(mel))
                self.graphs[n] = (mel, graph, value)
        finally:
            for layer, forward in zip(encoder.layers, original):
                layer.self_attn.forward = forward

    @staticmethod
    def capture(function):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                function()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            value = function()
        return graph, value

    def window(self, mel):
        encoder = self.audio.encoder
        x = F.gelu(encoder.conv1(mel[:, None]))
        x = F.gelu(encoder.conv2(x))
        x = F.gelu(encoder.conv3(x))
        batch, channels, frequency, frames = x.shape
        x = encoder.conv_out(
            x.permute(0, 3, 1, 2).contiguous().view(batch, frames, channels * frequency)
        )[0]
        x = x + self.positions[:frames].to(x.dtype)
        for layer in encoder.layers:
            x = layer(x, self.cu[frames // 5])[0]
        return self.audio.projector(encoder.layer_norm(x)[-5:])

    def project(self, mel, n):
        buffer, graph, value = self.graphs[n]
        buffer.copy_(mel)
        graph.replay()
        return value.clone()


class RawWaveContext:
    def __init__(self, audio):
        self.audio = audio
        self.history = deque(maxlen=9)
        self.seen = 0
        self.audit = []

    @torch.inference_mode()
    def encode(self, wave):
        wave = np.asarray(wave, dtype=np.float32)
        if wave.shape != (6400,) or not np.isfinite(wave).all():
            raise ValueError("Expected one finite 400ms mono chunk")
        started = time.perf_counter()
        self.history.append(wave.copy())
        self.seen += 1
        window = np.concatenate(list(self.history))
        n = len(self.history)
        features = self.audio.extractor(
            window,
            sampling_rate=16000,
            padding=False,
            truncation=False,
            return_tensors="pt",
        ).input_features[0]
        if features.shape != (128, 40 * n):
            raise ValueError("Raw-window Mel shape mismatch")
        mel = features[None].to(self.audio.device, torch.bfloat16)
        prepare = (time.perf_counter() - started) * 1000
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        a.record()
        encoded = self.audio.raw_engine.project(mel, n)
        b.record()
        b.synchronize()
        if encoded.shape != (5, 1536) or not torch.isfinite(encoded).all():
            raise ValueError("Invalid current-five embedding")
        self.audit.append(
            dict(
                current_chunk=self.seen - 1,
                first_visible_chunk=max(0, self.seen - 9),
                visible_chunks=n,
                encoder_tokens=n * 5,
                emitted_tokens=5,
                position_policy="continuous_window",
                position_start=0,
                position_end=5 * n - 1,
                current_position_start=5 * (n - 1),
                raw_window_samples=len(window),
                mel_frames=40 * n,
                cnn_internal_splits=1,
                history_order="received_chunk_order",
            )
        )
        return encoded, dict(prepare=prepare, audio_encoder=a.elapsed_time(b))

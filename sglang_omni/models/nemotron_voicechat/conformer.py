from __future__ import annotations

import math

import torch
from einops import einsum, rearrange
from torch import nn

from sglang_omni.models.nemotron_voicechat.cuda_graph import GRAPH_DEVICE_TYPES
from sglang_omni.models.nemotron_voicechat.preprocess import (
    DEFAULT_LOG_ZERO_GUARD,
    DEFAULT_PREEMPHASIS,
    LogMelFeatures,
)
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import ReplayableGraph

SAMPLES_PER_FRAME = 1_280
SUBSAMPLING_KERNEL_SIZE = 3
SUBSAMPLING_STRIDE = 2
SUBSAMPLING_CACHE_SIZE = SUBSAMPLING_KERNEL_SIZE - 1
POINTWISE_CONV_KERNEL_SIZE = 1
FEED_FORWARD_RESIDUAL_SCALE = 0.5
GRAPH_WARMUP_STEPS = 3


class CausalConv2d(nn.Conv2d):
    def __init__(self, in_channels, out_channels, *, groups=1):
        super().__init__(
            in_channels,
            out_channels,
            kernel_size=SUBSAMPLING_KERNEL_SIZE,
            stride=SUBSAMPLING_STRIDE,
            padding=0,
            groups=groups,
        )
        self.causal_padding = (SUBSAMPLING_KERNEL_SIZE - 1, SUBSAMPLING_STRIDE - 1)


class ConvSubsampling(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        num_mels = int(config["feat_in"])
        hidden_size = int(config["d_model"])
        channels = int(config["subsampling_conv_channels"])
        factor = int(config["subsampling_factor"])
        num_stages = int(math.log2(factor))

        subsampling_layers: list[nn.Module] = [
            CausalConv2d(in_channels=1, out_channels=channels),
            nn.ReLU(inplace=True),
        ]
        for _ in range(num_stages - 1):
            subsampling_layers.extend(
                (
                    CausalConv2d(
                        in_channels=channels, out_channels=channels, groups=channels
                    ),
                    nn.Conv2d(
                        in_channels=channels,
                        out_channels=channels,
                        kernel_size=1,
                    ),
                    nn.ReLU(inplace=True),
                )
            )

        self.conv = nn.Sequential(*subsampling_layers)
        left_padding = SUBSAMPLING_KERNEL_SIZE - 1
        right_padding = SUBSAMPLING_STRIDE - 1
        for _ in range(num_stages):
            num_mels = (
                num_mels + left_padding + right_padding - SUBSAMPLING_KERNEL_SIZE
            ) // SUBSAMPLING_STRIDE + 1
        self.out = nn.Linear(in_features=channels * num_mels, out_features=hidden_size)


class CausalConv1d(nn.Conv1d):
    def __init__(self, in_channels, out_channels, *, kernel_size, groups=1, bias=True):
        super().__init__(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=0,
            groups=groups,
            bias=bias,
        )
        self.left_padding = kernel_size - 1


class ConformerConvolution(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        hidden_size = int(config["d_model"])
        kernel_size = int(config["conv_kernel_size"])
        use_bias = bool(config["use_bias"])
        self.pointwise_conv1 = nn.Conv1d(
            in_channels=hidden_size,
            out_channels=2 * hidden_size,
            kernel_size=POINTWISE_CONV_KERNEL_SIZE,
            bias=use_bias,
        )
        self.depthwise_conv = CausalConv1d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=kernel_size,
            groups=hidden_size,
            bias=use_bias,
        )
        # Name is misleading, it's not batch norm, but layer norm
        self.batch_norm = nn.LayerNorm(hidden_size)
        self.activation = nn.SiLU()
        self.pointwise_conv2 = nn.Conv1d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=POINTWISE_CONV_KERNEL_SIZE,
            bias=use_bias,
        )


class ConformerFeedForward(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        hidden_size = int(config["d_model"])
        expansion = int(config["ff_expansion_factor"])
        intermediate_size = int(hidden_size * expansion)
        use_bias = bool(config["use_bias"])
        self.linear1 = nn.Linear(
            in_features=hidden_size, out_features=intermediate_size, bias=use_bias
        )
        self.activation = nn.SiLU()
        self.linear2 = nn.Linear(
            in_features=intermediate_size, out_features=hidden_size, bias=use_bias
        )

    def forward(self, hidden_BTD):
        expanded_BTE = self.linear1(hidden_BTD)
        expanded_BTE = self.activation(expanded_BTE)
        hidden_BTD = self.linear2(expanded_BTE)
        return hidden_BTD


class RelPositionalEncoding(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        hidden_size = int(config["d_model"])
        inverse_freq_H = torch.exp(
            torch.arange(0, hidden_size, 2, dtype=torch.float32)
            * -(math.log(10000.0) / hidden_size)
        )
        self.register_buffer("inverse_freq_H", inverse_freq_H, persistent=False)


class RelPositionMultiHeadAttention(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        hidden_size = int(config["d_model"])
        self.num_heads = int(config["n_heads"])
        self.head_size = hidden_size // self.num_heads
        use_bias = bool(config["use_bias"])
        self.left_context, self.right_context = (
            int(value) for value in config["att_context_size"]
        )

        self.linear_q = nn.Linear(hidden_size, hidden_size, bias=use_bias)
        self.linear_k = nn.Linear(hidden_size, hidden_size, bias=use_bias)
        self.linear_v = nn.Linear(hidden_size, hidden_size, bias=use_bias)
        self.linear_out = nn.Linear(hidden_size, hidden_size, bias=use_bias)
        self.linear_pos = nn.Linear(hidden_size, hidden_size, bias=False)
        self.pos_bias_u = nn.Parameter(torch.zeros(self.num_heads, self.head_size))
        self.pos_bias_v = nn.Parameter(torch.zeros(self.num_heads, self.head_size))


class ConformerLayer(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        hidden_size = int(config["d_model"])
        self.norm_feed_forward1 = nn.LayerNorm(hidden_size)
        self.feed_forward1 = ConformerFeedForward(config)
        self.norm_self_att = nn.LayerNorm(hidden_size)
        self.self_attn = RelPositionMultiHeadAttention(config)
        self.norm_conv = nn.LayerNorm(hidden_size)
        self.conv = ConformerConvolution(config)
        self.norm_feed_forward2 = nn.LayerNorm(hidden_size)
        self.feed_forward2 = ConformerFeedForward(config)
        self.norm_out = nn.LayerNorm(hidden_size)


class ConformerEncoder(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.pre_encode = ConvSubsampling(config)
        self.pos_enc = RelPositionalEncoding(config)
        self.layers = nn.ModuleList(
            ConformerLayer(config) for _ in range(int(config["n_layers"]))
        )
        self.xscaling = bool(config["xscaling"])


class AudioPerception(nn.Module):
    """Weights container plus the one inference path: streaming.

    Whole-utterance encoding is the streaming loop run to completion — the
    trailing row the causal right-padding used to produce comes from flush().
    """

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.preprocessor = LogMelFeatures(config["preprocessor"])
        self.encoder = ConformerEncoder(config["encoder"])
        self.proj = nn.Linear(
            int(config["encoder"]["d_model"]), int(config["output_dim"])
        )

    def forward(
        self,
        waveforms: list[torch.Tensor],
        *,
        stream: StreamingPerception | None = None,
    ) -> list[torch.Tensor]:
        assert all(waveform.shape[0] % SAMPLES_PER_FRAME == 0 for waveform in waveforms)
        if stream is None:
            stream = StreamingPerception(self, batch_size=len(waveforms))
        else:
            stream.reset()
        frame_counts = [
            waveform.shape[0] // SAMPLES_PER_FRAME for waveform in waveforms
        ]
        longest = max(frame_counts)
        blocks_TBS = torch.zeros(
            longest,
            stream.batch_size,
            SAMPLES_PER_FRAME,
            device=stream.device,
            dtype=stream.dtype,
        )
        for row, waveform in enumerate(waveforms):
            blocks_TBS[: frame_counts[row], row] = waveform.view(-1, SAMPLES_PER_FRAME)
        rows_TBD = torch.empty(
            longest,
            stream.batch_size,
            self.proj.out_features,
            device=stream.device,
            dtype=stream.dtype,
        )
        trailing_BD_by_frame_count: dict[int, torch.Tensor] = {}
        for step in range(longest + 1):
            if step in frame_counts:
                trailing_BD_by_frame_count[step] = stream.flush()
            else:
                pass
            if step < longest:
                rows_TBD[step] = stream.push(blocks_TBS[step])
            else:
                pass
        return [
            torch.cat(
                (rows_TBD[:count, row], trailing_BD_by_frame_count[count][row, None])
            )
            for row, count in enumerate(frame_counts)
        ]


class StreamingPerception:
    """Incremental encoding, one 1280-sample block to one acoustic row.

    Attention keeps at most left_context+1 keys per layer, the convolutions
    keep their causal left windows, and the featurizer keeps the STFT overlap
    plus the preemphasis carry, so each push touches one frame of compute.
    """

    def __init__(self, perception: AudioPerception, *, batch_size: int) -> None:
        self.perception = perception
        self.batch_size = batch_size
        parameter = perception.proj.weight
        self.device = parameter.device
        self.dtype = parameter.dtype

        preprocessor = perception.preprocessor
        assert SAMPLES_PER_FRAME % preprocessor.hop_length == 0

        encoder = perception.encoder
        convs = list(encoder.pre_encode.conv)
        self.sub_stages = ((convs[0], None), (convs[2], convs[3]), (convs[5], convs[6]))
        self.xscale = (
            math.sqrt(encoder.layers[0].norm_out.weight.shape[0])
            if encoder.xscaling
            else 1.0
        )

        attention = encoder.layers[0].self_attn
        assert attention.right_context == 0
        self.max_keys = attention.left_context + 1
        self.num_heads = attention.num_heads
        self.head_size = attention.head_size

        with torch.inference_mode():
            offsets_P = torch.arange(
                self.max_keys - 1, -1, -1, device=self.device, dtype=torch.float32
            )
            angles_PH = einsum(offsets_P, encoder.pos_enc.inverse_freq_H, "p, h -> p h")
            encoding_PD = rearrange(
                torch.stack((angles_PH.sin(), angles_PH.cos()), dim=-1),
                "p h two -> p (h two)",
            ).to(self.dtype)
            # Row p holds the encoding for relative offset max_keys - 1 - p, so
            # row order matches cache order (oldest key first) once sliced to
            # the current number of keys.
            self.posproj_LPHS = [
                rearrange(
                    layer.self_attn.linear_pos(encoding_PD),
                    "p (h s) -> p h s",
                    h=self.num_heads,
                )
                for layer in encoder.layers
            ]

        self.preemphasis_carry = torch.empty(
            batch_size, 1, device=self.device, dtype=self.dtype
        )
        self.sample_buffer = torch.empty(
            batch_size, preprocessor.left_padding, device=self.device, dtype=self.dtype
        )

        num_mels = preprocessor.featurizer.fb.shape[1]
        sub_cache_shapes: list[tuple[int, int, int, int]] = []
        channels, freqs = 1, num_mels
        for conv, _ in self.sub_stages:
            sub_cache_shapes.append(
                (batch_size, channels, SUBSAMPLING_CACHE_SIZE, freqs)
            )
            channels = conv.out_channels
            freqs = freqs // SUBSAMPLING_STRIDE + 1
        self.sub_caches = [
            torch.empty(shape, device=self.device, dtype=self.dtype)
            for shape in sub_cache_shapes
        ]

        layers = perception.encoder.layers
        self.key_caches = [
            torch.empty(
                batch_size,
                self.max_keys,
                self.num_heads,
                self.head_size,
                device=self.device,
                dtype=self.dtype,
            )
            for _ in layers
        ]
        self.value_caches = [torch.empty_like(keys) for keys in self.key_caches]
        self.conv_caches = [
            torch.empty(
                batch_size,
                layer.conv.depthwise_conv.in_channels,
                layer.conv.depthwise_conv.left_padding,
                device=self.device,
                dtype=self.dtype,
            )
            for layer in layers
        ]
        self.cached_frame_count = torch.empty(
            batch_size, device=self.device, dtype=torch.long
        )
        self.key_positions_K = torch.arange(self.max_keys, device=self.device)
        self.reset()

    def state_buffers(self) -> list[torch.Tensor]:
        return [
            self.sample_buffer,
            self.preemphasis_carry,
            *self.sub_caches,
            *self.key_caches,
            *self.value_caches,
            *self.conv_caches,
            self.cached_frame_count,
        ]

    @torch.inference_mode()
    def reset(self) -> None:
        for buffer in self.state_buffers():
            buffer.zero_()

    @torch.inference_mode()
    def push(self, samples_BS: torch.Tensor) -> torch.Tensor:
        """One 1280-sample block in, one acoustic row out; call i yields
        encoder row i (the first call returns the leading pad row)."""
        assert samples_BS.shape == (self.batch_size, SAMPLES_PER_FRAME)
        samples_BS = samples_BS.to(device=self.device, dtype=self.dtype)
        mel_BTM = self.featurize(samples_BS)
        return self.encode(mel_BTM)

    @torch.inference_mode()
    def flush(self) -> torch.Tensor:
        """The trailing row whole-utterance encoding gets from its causal
        right padding; live sessions never need it."""
        # note (Xinhao Tan): batch rows end at different steps, so flush keeps all state.
        saved_buffers = [buffer.clone() for buffer in self.state_buffers()]
        num_mels = self.perception.preprocessor.featurizer.fb.shape[1]
        zero_mel_B1M = torch.zeros(
            self.batch_size, 1, num_mels, device=self.device, dtype=self.dtype
        )
        trailing_BD = self.encode(zero_mel_B1M)
        for buffer, saved_buffer in zip(
            self.state_buffers(), saved_buffers, strict=True
        ):
            buffer.copy_(saved_buffer)
        return trailing_BD

    def featurize(self, samples_BS: torch.Tensor) -> torch.Tensor:
        preprocessor = self.perception.preprocessor
        previous_BS = torch.cat((self.preemphasis_carry, samples_BS[:, :-1]), dim=1)
        preemphasized_BS = samples_BS - DEFAULT_PREEMPHASIS * previous_BS
        window_BW = torch.cat((self.sample_buffer, preemphasized_BS), dim=1)
        self.sample_buffer.copy_(window_BW[:, -preprocessor.left_padding :])
        self.preemphasis_carry.copy_(samples_BS[:, -1:])

        spectrum_BFT = torch.stft(
            window_BW,
            n_fft=preprocessor.n_fft,
            hop_length=preprocessor.hop_length,
            win_length=preprocessor.win_length,
            return_complex=True,
            center=False,
            window=preprocessor.featurizer.window,
        )
        power_BFT = spectrum_BFT.abs().square()
        mel_BMT = einsum(
            preprocessor.featurizer.fb[0], power_BFT, "m f, b f t -> b m t"
        )
        log_mel_BMT = torch.log(mel_BMT + DEFAULT_LOG_ZERO_GUARD)
        return rearrange(log_mel_BMT, "b m t -> b t m")

    def encode(self, mel_BTM: torch.Tensor) -> torch.Tensor:
        hidden_B1D = self.subsample(mel_BTM) * self.xscale
        for index, layer in enumerate(self.perception.encoder.layers):
            hidden_B1D = hidden_B1D + FEED_FORWARD_RESIDUAL_SCALE * layer.feed_forward1(
                layer.norm_feed_forward1(hidden_B1D)
            )
            hidden_B1D = hidden_B1D + self.attend(
                index, layer.self_attn, layer.norm_self_att(hidden_B1D)
            )
            hidden_B1D = hidden_B1D + self.convolve(
                index, layer.conv, layer.norm_conv(hidden_B1D)
            )
            hidden_B1D = hidden_B1D + FEED_FORWARD_RESIDUAL_SCALE * layer.feed_forward2(
                layer.norm_feed_forward2(hidden_B1D)
            )
            hidden_B1D = layer.norm_out(hidden_B1D)
        self.cached_frame_count.add_(1).clamp_(max=self.max_keys)
        return self.perception.proj(hidden_B1D)[:, 0]

    def subsample(self, mel_BTM: torch.Tensor) -> torch.Tensor:
        hidden_BCTM = rearrange(mel_BTM, "b t m -> b 1 t m")
        for stage, (conv, pointwise) in enumerate(self.sub_stages):
            hidden_BCTM = torch.cat((self.sub_caches[stage], hidden_BCTM), dim=2)
            self.sub_caches[stage].copy_(hidden_BCTM[:, :, -SUBSAMPLING_CACHE_SIZE:])
            # The cache stands in for the module's causal time padding; only
            # the frequency axis still pads here.
            padded_BCTM = nn.functional.pad(hidden_BCTM, (*conv.causal_padding, 0, 0))
            hidden_BCTM = nn.Conv2d.forward(conv, padded_BCTM)
            if pointwise is not None:
                hidden_BCTM = pointwise(hidden_BCTM)
            else:
                pass
            hidden_BCTM = torch.relu(hidden_BCTM)
        return self.perception.encoder.pre_encode.out(
            rearrange(hidden_BCTM, "b c t m -> b t (c m)")
        )

    def attend(
        self,
        index: int,
        attention: RelPositionMultiHeadAttention,
        hidden_B1D: torch.Tensor,
    ) -> torch.Tensor:
        query_BHS = rearrange(
            attention.linear_q(hidden_B1D), "b 1 (h s) -> b h s", h=self.num_heads
        )
        key_BHS = rearrange(
            attention.linear_k(hidden_B1D), "b 1 (h s) -> b h s", h=self.num_heads
        )
        value_BHS = rearrange(
            attention.linear_v(hidden_B1D), "b 1 (h s) -> b h s", h=self.num_heads
        )
        keys_BKHS = torch.cat((self.key_caches[index], key_BHS[:, None]), dim=1)[:, 1:]
        values_BKHS = torch.cat((self.value_caches[index], value_BHS[:, None]), dim=1)[
            :, 1:
        ]
        self.key_caches[index].copy_(keys_BKHS)
        self.value_caches[index].copy_(values_BKHS)
        content_BKH = einsum(
            query_BHS + attention.pos_bias_u, keys_BKHS, "b h s, b k h s -> b k h"
        )
        position_BKH = einsum(
            query_BHS + attention.pos_bias_v,
            self.posproj_LPHS[index],
            "b h s, k h s -> b k h",
        )
        num_keys = (self.cached_frame_count + 1).clamp(max=self.max_keys)
        is_padding_BK1 = (self.key_positions_K < (self.max_keys - num_keys)[:, None])[
            :, :, None
        ]
        scores_BKH = (content_BKH + position_BKH) / math.sqrt(self.head_size)
        weights_BKH = scores_BKH.masked_fill(is_padding_BK1, float("-inf")).softmax(
            dim=1
        )
        attended_BHS = einsum(weights_BKH, values_BKHS, "b k h, b k h s -> b h s")
        return attention.linear_out(rearrange(attended_BHS, "b h s -> b 1 (h s)"))

    def convolve(
        self, index: int, conv: ConformerConvolution, hidden_B1D: torch.Tensor
    ) -> torch.Tensor:
        gates_BGt = conv.pointwise_conv1(rearrange(hidden_B1D, "b t d -> b d t"))
        hidden_BDt = nn.functional.glu(gates_BGt, dim=1)
        window_BDT = torch.cat((self.conv_caches[index], hidden_BDt), dim=2)
        self.conv_caches[index].copy_(window_BDT[:, :, 1:])
        hidden_BDt = nn.Conv1d.forward(conv.depthwise_conv, window_BDT)
        hidden_B1D = conv.batch_norm(rearrange(hidden_BDt, "b d t -> b t d"))
        hidden_BDt = conv.activation(rearrange(hidden_B1D, "b t d -> b d t"))
        hidden_BDt = conv.pointwise_conv2(hidden_BDt)
        return rearrange(hidden_BDt, "b d t -> b t d")


class GraphPerception(StreamingPerception):
    def __init__(self, perception: AudioPerception, *, batch_size: int) -> None:
        super().__init__(perception, batch_size=batch_size)
        self.graph_backend = (
            current_platform.get_device_graph_backend(self.device)
            if self.device.type in GRAPH_DEVICE_TYPES
            else None
        )
        self.graph: ReplayableGraph | None = None
        self.graph_input: torch.Tensor | None = None
        self.graph_output: torch.Tensor | None = None

    @torch.inference_mode()
    def push(self, samples: torch.Tensor) -> torch.Tensor:
        assert samples.shape == (self.batch_size, SAMPLES_PER_FRAME)
        if self.graph_backend is None:
            return super().push(samples)
        elif current_platform.supports_graph_captured_fft(
            self.perception.preprocessor.n_fft
        ):
            graph_input, graph_forward = samples, super().push
        else:
            # A graph that cannot record the STFT replays the encoder after an eager featurize.
            graph_input = self.featurize(
                samples.to(device=self.device, dtype=self.dtype)
            )
            graph_forward = self.encode
        if self.graph is None:
            buffers = self.state_buffers()
            saved_values = [buffer.clone() for buffer in buffers]
            self.graph_input = graph_input.to(
                device=self.device, dtype=self.dtype
            ).clone()
            device_module = torch.get_device_module(self.device)
            capture_stream = device_module.Stream(device=self.device)
            current_stream = device_module.current_stream(self.device)
            capture_stream.wait_stream(current_stream)
            with device_module.stream(capture_stream):
                for iteration in range(GRAPH_WARMUP_STEPS):
                    graph_forward(self.graph_input)
            current_stream.wait_stream(capture_stream)
            for buffer, saved_value in zip(buffers, saved_values, strict=True):
                buffer.copy_(saved_value)
            # note (Xinhao Tan): other threads of the stage process may use CUDA while a bucket captures.
            with self.graph_backend.capture(
                stream=capture_stream, thread_local_errors=True
            ) as graph:
                self.graph_output = graph_forward(self.graph_input)
            self.graph = graph
        else:
            pass
        assert self.graph_input is not None and self.graph_output is not None
        self.graph_input.copy_(graph_input)
        self.graph.replay()
        return self.graph_output.clone()

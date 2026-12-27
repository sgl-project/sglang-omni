"""The speech models of one program: what they load from a checkpoint and the methods that they export."""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from conformer import ConformerConfig, ConformerEncoder, conformer_weights
from encoder_decoder import (
    Begin,
    CohereEncoder,
    Continue,
    Read,
    ReadingDecoder,
    WhisperEncoder,
    fixed_positions,
)
from features import KaldiFeatures
from huggingface_hub import snapshot_download
from lowering import lower
from modules import EncoderConfig, load_weights, with_prefix
from nemotron import LOOKBACK_ROWS, StreamingEncoder
from safetensors.torch import load_file
from sensevoice import SenseVoice, sensevoice_weights
from torch.export import Dim, export
from transducer import Transducer, transducer_weights


@dataclass(kw_only=True)
class Method:
    """A module to export with example inputs on the GPU, of which the dimensions named in shapes may change."""

    module: nn.Module
    inputs: tuple[torch.Tensor, ...] = ()
    shapes: tuple[dict[int, object] | None, ...] | None = None


def number(value: int) -> torch.Tensor:
    return torch.full((1,), value, device="cuda")


def silence(count: int) -> torch.Tensor:
    return torch.zeros(count, device="cuda")


def read_checkpoint(checkpoint: Path) -> tuple[dict, dict[str, torch.Tensor]]:
    weights: dict[str, torch.Tensor] = {}
    for file in checkpoint.glob("*.safetensors"):
        weights.update(load_file(file))
    return json.loads((checkpoint / "config.json").read_text()), weights


def to_half(module: nn.Module) -> nn.Module:
    """bfloat16 weights, while the buffers keep their types."""
    for parameter in module.parameters():
        parameter.data = parameter.data.to(torch.bfloat16)
    return module.cuda()


class Transcribe(nn.Module):
    """The encoder's rows of a whole recording to the transducer; returns how many there are."""

    def __init__(self, encoder: ConformerEncoder, transducer: Transducer) -> None:
        super().__init__()
        self.encoder, self.transducer = encoder, transducer

    def forward(
        self, samples: torch.Tensor, valid_frames: torch.Tensor
    ) -> torch.Tensor:
        encoded = self.encoder(samples, valid_frames)[0]
        rows = torch.full((1,), encoded.shape[0], device=encoded.device)
        self.transducer.start(
            encoded, rows, torch.zeros_like(rows), torch.ones_like(rows)
        )
        return rows


class TransducerRound(nn.Module):
    def __init__(self, transducer: Transducer) -> None:
        super().__init__()
        self.transducer = transducer

    def forward(self, stream: torch.Tensor) -> torch.Tensor:
        return self.transducer(stream)


class Stream(nn.Module):
    """The same for chunks of a stream."""

    def __init__(
        self, encoder: StreamingEncoder, transducer: Transducer, chunk_rows: int
    ) -> None:
        super().__init__()
        self.encoder, self.transducer = encoder, transducer
        self.chunk_rows = chunk_rows

    def forward(
        self,
        samples: torch.Tensor,
        frame_count: torch.Tensor,
        first_row: torch.Tensor,
        row_count: torch.Tensor,
        prompt: torch.Tensor,
        stream: torch.Tensor,
        is_first: torch.Tensor,
    ) -> torch.Tensor:
        encoded = self.encoder(
            samples,
            frame_count,
            first_row,
            row_count,
            prompt,
            stream,
            is_first,
            self.chunk_rows,
        )
        self.transducer.start(encoded, row_count, stream, is_first)
        return row_count + 0


def conformer_config(
    encoder: dict, *, has_bias: bool, is_causal: bool
) -> ConformerConfig:
    return ConformerConfig(
        size=encoder["d_model"],
        heads=encoder["n_heads"],
        layers=encoder["n_layers"],
        channels=encoder["subsampling_conv_channels"],
        kernel_size=encoder["conv_kernel_size"],
        has_bias=has_bias,
        is_causal=is_causal,
    )


PARAKEET_MAX_ROWS = 3752


def load_parakeet(checkpoint: Path) -> tuple[dict[str, Method], dict]:
    config, weights = read_checkpoint(checkpoint)
    shape = conformer_config(config["encoder"], has_bias=False, is_causal=False)
    encoder = ConformerEncoder(shape, PARAKEET_MAX_ROWS)
    load_weights(encoder, conformer_weights(weights, shape, lambda name: name))
    transducer = Transducer(
        size=config["decoder"]["prednet"]["pred_hidden"],
        vocabulary=len(config["joint"]["vocabulary"]),
        layers=config["decoder"]["prednet"]["pred_rnn_layers"],
        encoder_size=shape.size,
        durations=config["decoding"]["durations"],
        max_symbols=config["decoding"]["greedy"]["max_symbols"],
        max_rows=PARAKEET_MAX_ROWS,
    )
    load_weights(transducer, transducer_weights(weights))
    module = to_half(Transcribe(encoder, transducer))
    transducer.compute_first_state()
    rows = Dim("rows", min=2, max=PARAKEET_MAX_ROWS)
    methods = {
        "encode": Method(
            module=module,
            inputs=(silence(1280 * 125 + 241), number(1000)),
            shapes=({0: 1280 * rows + 241}, None),
        ),
        "round": Method(module=TransducerRound(transducer), inputs=(number(0),)),
    }
    settings = {
        "max_rows": PARAKEET_MAX_ROWS,
        "vocabulary": config["joint"]["vocabulary"],
    }
    return methods, settings


NEMOTRON_CHUNK_ROWS = 14
# note (XXXXRT): the last chunk of a recording may have one more row.
NEMOTRON_ALONE_ROWS = 16
NEMOTRON_MAX_CHUNKS = 16
# note (XXXXRT): Voxt transcribes parts of a recording while the live stream of it goes on.
NEMOTRON_STREAMS = 4


def load_nemotron(checkpoint: Path) -> tuple[dict[str, Method], dict]:
    config, weights = read_checkpoint(checkpoint)
    shape = conformer_config(config["encoder"], has_bias=False, is_causal=True)
    encoder = StreamingEncoder(
        shape,
        config["default_att_context_size"][0],
        NEMOTRON_ALONE_ROWS,
        config["prompt"]["num_prompts"],
        config["prompt"]["prompt_hidden"],
        NEMOTRON_STREAMS,
    )
    encoder_weights = conformer_weights(weights, shape, lambda name: name)
    encoder_weights |= with_prefix(weights, "prompt_kernel.0.", "prompt1.")
    encoder_weights |= with_prefix(weights, "prompt_kernel.2.", "prompt2.")
    load_weights(encoder, encoder_weights)
    max_rows = NEMOTRON_CHUNK_ROWS * NEMOTRON_MAX_CHUNKS
    transducer = Transducer(
        size=config["joint"]["joint_hidden"],
        vocabulary=len(config["vocabulary"]),
        layers=config["decoder"]["pred_rnn_layers"],
        encoder_size=shape.size,
        durations=[],
        max_symbols=config["max_symbols"],
        max_rows=max_rows,
        streams=NEMOTRON_STREAMS,
    )
    load_weights(transducer, transducer_weights(weights))
    alone = to_half(Stream(encoder, transducer, NEMOTRON_ALONE_ROWS))
    transducer.compute_first_state()

    def inputs(rows: int) -> tuple[torch.Tensor, ...]:
        samples = silence(1280 * (rows + LOOKBACK_ROWS) + 241)
        frames = 8 * (rows + LOOKBACK_ROWS)
        numbers = (frames, LOOKBACK_ROWS, rows, 0, 0, 0)
        return samples, *(number(value) for value in numbers)

    chunks = Dim("chunks", min=2, max=NEMOTRON_MAX_CHUNKS)
    length = 1280 * NEMOTRON_CHUNK_ROWS * chunks + 1280 * LOOKBACK_ROWS + 241
    methods = {
        "encode_chunk": Method(module=alone, inputs=inputs(NEMOTRON_ALONE_ROWS)),
        "encode_chunks": Method(
            module=Stream(encoder, transducer, NEMOTRON_CHUNK_ROWS),
            inputs=inputs(4 * NEMOTRON_CHUNK_ROWS),
            shapes=({0: length}, *[None] * 6),
        ),
        "round": Method(module=TransducerRound(transducer), inputs=(number(0),)),
    }
    settings = {
        "chunk_rows": NEMOTRON_CHUNK_ROWS,
        "alone_rows": NEMOTRON_ALONE_ROWS,
        "max_chunks": NEMOTRON_MAX_CHUNKS,
        "streams": NEMOTRON_STREAMS,
        "vocabulary": config["vocabulary"],
        "default_language": config["default_language"],
        "prompts": config["prompt"]["prompt_dictionary"],
    }
    return methods, settings


# note (XXXXRT): two minutes, while Voxt sends at most 30 s at once.
SENSEVOICE_MAX_ROWS = 2000


def read_statistics(text: str, name: str) -> torch.Tensor:
    values = re.search(rf"<{name}>.*?<LearnRateCoef>[^\[]*\[([^\]]*)\]", text, re.S)
    return torch.tensor([float(value) for value in values[1].split()])


def load_sensevoice(checkpoint: Path) -> tuple[dict[str, Method], dict]:
    config, weights = read_checkpoint(checkpoint)
    encoder = config["encoder_conf"]
    statistics = (checkpoint / "am.mvn").read_text()
    features = KaldiFeatures(
        config["frontend_conf"]["n_mels"],
        read_statistics(statistics, "AddShift"),
        read_statistics(statistics, "Rescale"),
    )
    module = SenseVoice(
        features=features,
        input_size=config["input_size"],
        size=encoder["output_size"],
        heads=encoder["attention_heads"],
        kernel_size=encoder["kernel_size"],
        blocks=encoder["num_blocks"],
        last_blocks=encoder["tp_blocks"],
        vocabulary=config["vocab_size"],
        max_rows=SENSEVOICE_MAX_ROWS,
    )
    load_weights(module, sensevoice_weights(weights))
    rows = Dim("rows", min=2, max=SENSEVOICE_MAX_ROWS)
    queries = torch.tensor([0, 1, 2, 14], device="cuda")
    transcribe = Method(
        module=to_half(module),
        inputs=(silence(960 * 150 + 240), number(900), queries),
        shapes=({0: 960 * rows + 240}, None, None),
    )
    return {"transcribe": transcribe}, {"max_rows": SENSEVOICE_MAX_ROWS}


def decoder_methods(encoder: nn.Module, decoder: ReadingDecoder) -> dict[str, Method]:
    length = Dim("length", min=2, max=decoder.positions.shape[0])
    prompt = torch.zeros(9, dtype=torch.long, device="cuda")
    return {
        "encode": Method(module=Read(encoder, decoder).cuda()),
        "begin": Method(
            module=Begin(decoder),
            inputs=(prompt, number(125)),
            shapes=({0: length}, None),
        ),
        "round": Method(
            module=Continue(decoder), inputs=(number(0), number(9), number(125))
        ),
    }


# note (XXXXRT): a chunk of 35 s that ends up to 5 s later, where it is quietest.
COHERE_MAX_ROWS = 512


def load_cohere(checkpoint: Path) -> tuple[dict[str, Method], dict]:
    config, weights = read_checkpoint(checkpoint)
    shape = conformer_config(config["encoder"], has_bias=True, is_causal=False)
    decoder_config = config["transf_decoder"]["config_dict"]
    size, length = decoder_config["hidden_size"], decoder_config["max_sequence_length"]
    encoder = CohereEncoder(shape, size, COHERE_MAX_ROWS)
    renamed = {
        "encoder.subsampling.": "encoder.pre_encode.",
        ".qkv_proj.": ".linear_qkv.",
        ".pos_proj.": ".linear_pos.",
        ".out_proj.": ".linear_out.",
    }

    def rename(name: str) -> str:
        for old, new in renamed.items():
            name = name.replace(old, new)
        return name

    encoder_weights = {
        f"conformer.{name}": weight
        for name, weight in conformer_weights(weights, shape, rename).items()
    }
    encoder_weights |= with_prefix(weights, "bridge_proj.", "bridge.")
    load_weights(encoder, encoder_weights)
    vocabulary = config["head"]["num_classes"]
    decoder = ReadingDecoder(
        size=size,
        heads=decoder_config["num_attention_heads"],
        layers=decoder_config["num_layers"],
        vocabulary=vocabulary,
        cache_length=length,
        max_rows=COHERE_MAX_ROWS,
        activation="relu",
        has_embedding_norm=True,
        biases=torch.zeros(1, 1),
    )
    load_weights(decoder, cohere_decoder_weights(weights, length, size))
    to_half(encoder)
    methods = decoder_methods(encoder, to_half(decoder))
    rows = Dim("rows", min=2, max=COHERE_MAX_ROWS)
    methods["encode"].inputs = (silence(1280 * 125 + 241), number(1000))
    methods["encode"].shapes = ({0: 1280 * rows + 241}, (None,))
    return methods, {"max_rows": COHERE_MAX_ROWS, "cache_length": length}


def cohere_decoder_weights(
    weights: dict[str, torch.Tensor], length: int, size: int
) -> dict[str, torch.Tensor]:
    result = {"positions": fixed_positions(length, size)}
    for kind in ("weight", "bias"):
        result[f"head.{kind}"] = weights[f"lm_head.{kind}"]
        result[f"norm.{kind}"] = weights[f"decoder.core.final_layer_norm.{kind}"]
        result[f"embedding_norm.{kind}"] = weights[
            f"decoder.embedding.layer_norm.{kind}"
        ]
    result["embed.weight"] = weights["decoder.embedding.token_embedding.weight"]
    names = {
        "layer_norm_1.": "writing_norm.",
        "layer_norm_2.": "reading_norm.",
        "layer_norm_3.": "feed_forward_norm.",
        "first_sub_layer.qkv_proj.": "writing.qkv.",
        "first_sub_layer.out_proj.": "writing.out.",
        "second_sub_layer.out_proj.": "reading.out.",
        "third_sub_layer.dense_in.": "linear1.",
        "third_sub_layer.dense_out.": "linear2.",
    }
    for name, weight in with_prefix(weights, "decoder.core.layers.").items():
        index, rest = name.split(".", 1)
        kind = rest.rsplit(".", 1)[1]
        if rest.startswith("second_sub_layer.qkv_proj."):
            result[f"layers.{index}.reading.query.{kind}"] = weight[:size]
            result[f"layers.{index}.reading.key_value.{kind}"] = weight[size:]
        else:
            part = rest.removesuffix(kind)
            result[f"layers.{index}.{names[part]}{kind}"] = weight
    return result


WHISPER_CACHE_LENGTH = 448


def load_whisper(checkpoint: Path) -> tuple[dict[str, Method], dict]:
    config, weights = read_checkpoint(checkpoint)
    generation = json.loads((checkpoint / "generation_config.json").read_text())
    weights = with_prefix(weights, "model.")
    encoder = WhisperEncoder(
        EncoderConfig.from_checkpoint(config), config["num_mel_bins"]
    )
    load_weights(encoder, with_prefix(weights, "encoder."))
    size, vocabulary = config["d_model"], config["vocab_size"]
    decoder = ReadingDecoder(
        size=size,
        heads=config["decoder_attention_heads"],
        layers=config["decoder_layers"],
        vocabulary=vocabulary,
        cache_length=WHISPER_CACHE_LENGTH,
        max_rows=1500,
        activation="gelu",
        has_embedding_norm=False,
        biases=whisper_biases(generation, vocabulary),
    )
    load_weights(decoder, whisper_decoder_weights(weights, size, vocabulary))
    to_half(encoder)
    methods = decoder_methods(encoder, to_half(decoder))
    methods["encode"].inputs = (silence(480240),)
    return methods, {"cache_length": WHISPER_CACHE_LENGTH}


def whisper_biases(generation: dict, vocabulary: int) -> torch.Tensor:
    """What to add to the scores of the first token and of any later one, which are not all allowed."""
    biases = torch.zeros(2, vocabulary)
    biases[:, generation["suppress_tokens"]] = -torch.inf
    biases[:, generation["no_timestamps_token_id"] + 1 :] = -torch.inf
    biases[0, generation["begin_suppress_tokens"]] = -torch.inf
    return biases


def whisper_decoder_weights(
    weights: dict[str, torch.Tensor], size: int, vocabulary: int
) -> dict[str, torch.Tensor]:
    source = with_prefix(weights, "decoder.")
    result = {
        "embed.weight": source["embed_tokens.weight"],
        "head.weight": source["embed_tokens.weight"],
        "head.bias": torch.zeros(vocabulary),
        "positions": source["embed_positions.weight"],
    }
    names = {
        "self_attn_layer_norm": "writing_norm",
        "encoder_attn_layer_norm": "reading_norm",
        "final_layer_norm": "feed_forward_norm",
        "self_attn.out_proj": "writing.out",
        "encoder_attn.q_proj": "reading.query",
        "encoder_attn.out_proj": "reading.out",
        "fc1": "linear1",
        "fc2": "linear2",
    }
    joined = {
        "writing.qkv": [f"self_attn.{part}_proj" for part in "qkv"],
        "reading.key_value": [f"encoder_attn.{part}_proj" for part in "kv"],
    }
    layers = 1 + max(int(name.split(".")[1]) for name in source if "layers." in name)
    for kind in ("weight", "bias"):
        result[f"norm.{kind}"] = source[f"layer_norm.{kind}"]
        for i in range(layers):
            for theirs, ours in names.items():
                weight = source[f"layers.{i}.{theirs}.{kind}"]
                result[f"layers.{i}.{ours}.{kind}"] = weight
            for ours, parts in joined.items():
                # note (XXXXRT): Whisper's keys are the only products without a bias.
                weight = [
                    source.get(f"layers.{i}.{part}.{kind}", torch.zeros(size))
                    for part in parts
                ]
                result[f"layers.{i}.{ours}.{kind}"] = torch.cat(weight)
    return result


@dataclass(kw_only=True)
class SpeechModel:
    checkpoint: str
    revision: str
    load: Callable[[Path], tuple[dict[str, Method], dict]]
    # note (XXXXRT): what the server reads besides the programs.
    files: tuple[str, ...] = ()


SPEECH_MODELS = {
    "whisper-large-v3-turbo": SpeechModel(
        checkpoint="openai/whisper-large-v3-turbo",
        revision="41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
        load=load_whisper,
        files=(
            "generation_config.json",
            "merges.txt",
            "tokenizer_config.json",
            "vocab.json",
        ),
    ),
    "parakeet-tdt-0.6b-v3": SpeechModel(
        checkpoint="mlx-community/parakeet-tdt-0.6b-v3",
        revision="ed2b7e8c15f9aaa0b5772e2efb986255eaef7e15",
        load=load_parakeet,
    ),
    "sensevoice-small": SpeechModel(
        checkpoint="mlx-community/SenseVoiceSmall",
        revision="8ddd966bd96243cff196422f81f0c5d955814792",
        load=load_sensevoice,
        files=("chn_jpn_yue_eng_ko_spectok.bpe.model",),
    ),
    "cohere-transcribe-03-2026": SpeechModel(
        checkpoint="beshkenadze/cohere-transcribe-03-2026-mlx-fp16",
        revision="06bbe0d853a93cbbf7c1f40cffccd4c5481459ef",
        load=load_cohere,
        files=("tokenizer.model", "tokenizer_config.json"),
    ),
    "nemotron-3.5-asr-0.6b": SpeechModel(
        checkpoint="mlx-community/nemotron-3.5-asr-streaming-0.6b",
        revision="e550040c0478027ed679b2b6b0d055502c103663",
        load=load_nemotron,
    ),
}


def export_speech_model(name: str, output: Path, is_for_windows: bool) -> None:
    source = SPEECH_MODELS[name]
    checkpoint = Path(snapshot_download(source.checkpoint, revision=source.revision))
    for file in source.files:
        shutil.copyfile(checkpoint / file, output / file)
    methods, settings = source.load(checkpoint)
    (output / "settings.json").write_text(json.dumps({"model": name} | settings))
    programs = {
        name: export(
            method.module.eval(),
            method.inputs,
            dynamic_shapes=method.shapes,
            strict=False,
        )
        for name, method in methods.items()
    }
    lower(programs, "model", output, is_for_windows)

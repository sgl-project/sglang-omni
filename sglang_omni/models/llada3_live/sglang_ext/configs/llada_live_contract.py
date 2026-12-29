"""Versioned LLaDA-Live export contract; also usable before importing the runtime."""

import argparse
import json
from pathlib import Path

BIKDA_ALGORITHM = "llada_hybrid_bikda_ar2bd_v1"
RIGHT_CONV_SUFFIXES = tuple(f"{name}_conv1d_right.weight" for name in "qkv")


def linear_layers(text):
    count, schedule = text["num_hidden_layers"], text["layer_group_size"]
    if type(count) is not int or count <= 0:
        raise ValueError("num_hidden_layers must be a positive integer")
    if type(schedule) is int and schedule > 0:
        if count % schedule:
            raise ValueError(
                "SGLang requires complete layer groups; export an explicit per-layer schedule"
            )
        return [i for i in range(count) if (i + 1) % schedule != 0]
    if (
        isinstance(schedule, list)
        and len(schedule) == count
        and all(type(item) is int and item in (0, 1) for item in schedule)
    ):
        return [i for i, kind in enumerate(schedule) if kind == 1]
    raise ValueError("Invalid layer_group_size schedule")


def validate_llada_live_contract(root):
    """Validate the shared HF configuration before constructing either engine."""
    if root.get("model_type") != "llada3_live" or root.get("architectures") != [
        "LLaDA3LiveForConditionalGeneration"
    ]:
        raise ValueError("Expected the LLaDA3.0-Live Thinker")
    thinker = root.get("thinker_config")
    if not isinstance(thinker, dict) or not isinstance(
        thinker.get("audio_config"), dict
    ):
        raise ValueError("Missing thinker_config or audio_config")
    if type(root.get("audio_token_id")) is not int or root[
        "audio_token_id"
    ] != thinker.get("audio_token_id"):
        raise ValueError("Inconsistent audio token IDs")
    text = thinker.get("text_config")
    if not isinstance(text, dict):
        raise ValueError("Missing text_config")
    contract = text.get("self_spec_config")
    if not isinstance(contract, dict) or contract.get("algorithm") != BIKDA_ALGORITHM:
        raise ValueError(f"Expected {BIKDA_ALGORITHM} in self_spec_config")
    if contract.get("bidirectional_preview") is not True:
        raise ValueError("BiKDA requires bidirectional preview")
    if contract.get("preview_mixer", "bidirectional") != "bidirectional":
        raise ValueError("BiKDA requires bidirectional preview_mixer")
    for key, expected in (("block_origin", "response"), ("full_width_blocks", True)):
        if type(contract.get(key)) is not type(expected) or contract[key] != expected:
            raise ValueError(f"BiKDA requires {key}={expected!r}")
    vocab, valid, mask = (
        text.get("vocab_size"),
        contract.get("valid_vocab_size"),
        text.get("mask_token_id"),
    )
    if (
        any(type(value) is not int for value in (vocab, valid, mask))
        or not 0 <= mask < valid <= vocab
    ):
        raise ValueError("BiKDA mask/valid vocabulary must fit the model vocabulary")
    linear_layers(text)
    validate_bikda_block_size(contract.get("block_size"))
    return thinker


def validate_bikda_block_size(width):
    if type(width) is not int or width <= 0:
        raise ValueError("Clover block_size must be a positive integer")


def inspect_checkpoint(checkpoint):
    checkpoint = Path(checkpoint)
    root = json.loads((checkpoint / "config.json").read_text())
    text = validate_llada_live_contract(root)["text_config"]
    weights = checkpoint / "model.safetensors"
    if (
        not weights.is_file()
        or set(checkpoint.glob("*.safetensors")) != {weights}
        or any(checkpoint.glob("*.safetensors.index.json"))
    ):
        raise ValueError("Expected only model.safetensors in the Thinker directory")
    with weights.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 0 < size <= 100_000_000 or size + 8 >= weights.stat().st_size:
            raise ValueError("Invalid safetensors header size")
        header = json.loads(stream.read(size))
    header.pop("__metadata__", None)
    if not header or not all(name.startswith("thinker.") for name in header):
        raise ValueError("Expected a Thinker-only LLaDA3.0-Live checkpoint")
    expected = {
        f"thinker.language_model.model.layers.{i}.attention.{suffix}"
        for i in linear_layers(text)
        for suffix in RIGHT_CONV_SUFFIXES
    }
    actual = {
        name for name in header if "_conv1d_right" in name or ".bd_softmax_" in name
    }
    if actual != expected:
        raise ValueError(
            f"Clover tensor index mismatch: missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
        )
    shape = [
        text["num_attention_heads"] * text["head_dim"],
        1,
        text["short_conv_kernel_size"] - 1,
    ]
    for name in sorted(expected):
        tensor = header[name]
        if tensor.get("dtype") != "F32" or tensor.get("shape") != shape:
            raise ValueError(f"BiKDA right convolution requires FP32 {shape}: {name}")
    return dict(
        algorithm=BIKDA_ALGORITHM,
        clover_tensor_count=len(expected),
        block_size=text["self_spec_config"]["block_size"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    print(json.dumps(inspect_checkpoint(args.checkpoint), sort_keys=True))

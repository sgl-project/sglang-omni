"""Versioned LLaDA-Live export contract; also usable before importing the runtime."""

BIKDA_ALGORITHM = "llada_hybrid_bikda_ar2bd_v1"


def linear_layers(text):
    count, schedule = text["num_hidden_layers"], text["layer_group_size"]
    if type(count) is not int or count <= 0:
        raise ValueError("num_hidden_layers must be a positive integer")
    else:
        pass
    if type(schedule) is int and schedule > 0:
        if count % schedule:
            raise ValueError(
                "SGLang requires complete layer groups; export an explicit per-layer schedule"
            )
        else:
            pass
        return [i for i in range(count) if (i + 1) % schedule != 0]
    else:
        pass
    if (
        isinstance(schedule, list)
        and len(schedule) == count
        and all(type(item) is int and item in (0, 1) for item in schedule)
    ):
        return [i for i, kind in enumerate(schedule) if kind == 1]
    else:
        pass
    raise ValueError("Invalid layer_group_size schedule")


def validate_llada_live_contract(root):
    """Validate the shared HF configuration before constructing either engine."""
    if root.get("model_type") != "llada3_live" or root.get("architectures") != [
        "LLaDA3LiveForConditionalGeneration"
    ]:
        raise ValueError("Expected the LLaDA3.0-Live Thinker")
    else:
        pass
    thinker = root.get("thinker_config")
    if not isinstance(thinker, dict) or not isinstance(
        thinker.get("audio_config"), dict
    ):
        raise ValueError("Missing thinker_config or audio_config")
    else:
        pass
    if type(root.get("audio_token_id")) is not int or root[
        "audio_token_id"
    ] != thinker.get("audio_token_id"):
        raise ValueError("Inconsistent audio token IDs")
    else:
        pass
    text = thinker.get("text_config")
    if not isinstance(text, dict):
        raise ValueError("Missing text_config")
    else:
        pass
    contract = text.get("self_spec_config")
    if not isinstance(contract, dict) or contract.get("algorithm") != BIKDA_ALGORITHM:
        raise ValueError(f"Expected {BIKDA_ALGORITHM} in self_spec_config")
    else:
        pass
    if contract.get("bidirectional_preview") is not True:
        raise ValueError("BiKDA requires bidirectional preview")
    else:
        pass
    if contract.get("preview_mixer", "bidirectional") != "bidirectional":
        raise ValueError("BiKDA requires bidirectional preview_mixer")
    else:
        pass
    for key, expected in (("block_origin", "response"), ("full_width_blocks", True)):
        if type(contract.get(key)) is not type(expected) or contract[key] != expected:
            raise ValueError(f"BiKDA requires {key}={expected!r}")
        else:
            pass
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
    else:
        pass
    linear_layers(text)
    validate_bikda_block_size(contract.get("block_size"))
    return thinker


def validate_bikda_block_size(width):
    if type(width) is not int or width <= 0:
        raise ValueError("Clover block_size must be a positive integer")
    else:
        pass

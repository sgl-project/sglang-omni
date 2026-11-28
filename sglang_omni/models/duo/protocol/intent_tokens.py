# SPDX-License-Identifier: Apache-2.0
"""Adapted Intent tokenizer identity, trained control tokens and protocol encoding.

Ported from the Duo release (inclusionAI/Duo) torchtitan/models/duo_realization/modules/intent.py.
"""

import hashlib
import json
from argparse import Namespace
from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from sglang_omni.models.duo.protocol.codec_spec import spec

EMOTIONS = ("happy", "sad", "angry", "fearful", "disgusted", "surprised")
SPECIALS = ["<wait>", "<blank>", "<chunk_160>"] + [f"<emo_{e}>" for e in EMOTIONS]


def resolve_chunk_token(
    args: Namespace,
    tokenizer: PreTrainedTokenizerBase,
    adapter_config: dict[str, object],
) -> str:
    geometry = spec(args.decode)
    adapter = Path(args.intent_adapter)
    external = args.intent_protocol_manifest
    path = Path(external) if external else adapter / "protocol_manifest.json"
    if external and not path.is_file():
        raise FileNotFoundError(path)
    else:
        pass
    manifest = json.loads(path.read_text()) if path.is_file() else None
    requested = args.intent_chunk_token
    if manifest is None:
        if geometry.name not in ("old", "sana_1_4"):
            raise ValueError(
                "New codec modes require the adapted Intent protocol_manifest.json"
            )
        else:
            pass
        token = requested or "<chunk_160>"
    else:
        declared = manifest.get("chunk_tokens", {})
        choices = {v["text"]: v for v in declared.values()}
        if requested:
            token = requested
        elif len(choices) == 1:
            token = next(iter(choices))
        else:
            raise ValueError(
                "Intent declares multiple chunk tokens; specify --intent-chunk-token"
            )
        ids = tokenizer.encode(token, add_special_tokens=False)
        if token not in choices or len(ids) != 1 or choices[token]["id"] != ids[0]:
            raise ValueError(
                "Intent chunk token differs from protocol manifest/tokenizer"
            )
        else:
            pass
        for declaration in (manifest, choices[token]):
            for key, expected in (("frames_per_block", geometry.frames), ("fps", 24)):
                if key in declaration and declaration[key] != expected:
                    raise ValueError(
                        "Intent manifest clock differs from video codec: " + key
                    )
                else:
                    pass
    tokenizer.duplex_chunk_token = token
    tokenizer.duplex_protocol_manifest = manifest
    if manifest is not None:
        for field, filename in (
            ("tokenizer_json_sha256", "tokenizer.json"),
            ("chat_template_sha256", "chat_template.jinja"),
        ):
            if (
                manifest.get(field)
                and hashlib.sha256((adapter / filename).read_bytes()).hexdigest()
                != manifest[field]
            ):
                raise ValueError("Intent protocol checksum differs: " + filename)
            else:
                pass
        key = next(key for key, value in declared.items() if value["text"] == token)
        allowed_ms = {4: {"160", "166", "167"}, 5: {"208"}, 17: {"708"}}[
            geometry.frames
        ]
        if key not in allowed_ms:
            raise ValueError("Intent chunk clock differs from selected codec")
        else:
            pass
    else:
        pass
    args.intent_identity = dict(
        chunk_token=token,
        protocol_manifest_sha256=(
            hashlib.sha256(path.read_bytes()).hexdigest() if manifest else None
        ),
        frames_per_block=geometry.frames,
        fps=24,
        adapter_weights={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(args.intent_adapter).glob("*.safetensors"))
        },
    )
    if external:
        for field, filename in (
            ("adapter_model_sha256", "adapter_model.safetensors"),
            ("adapter_config_sha256", "adapter_config.json"),
        ):
            actual = hashlib.sha256((adapter / filename).read_bytes()).hexdigest()
            if manifest.get(field) != actual:
                raise ValueError(
                    "External Intent protocol does not match adapter: " + filename
                )
            else:
                pass
        if manifest.get("adapter_step") != int(adapter.name.removeprefix("step_")):
            raise ValueError("External Intent protocol has a different adapter step")
        else:
            pass
    else:
        pass
    return token


def verify_tokens(
    tokenizer: PreTrainedTokenizerBase,
    adapter_config: dict[str, object],
    chunk_token: str = "<chunk_160>",
) -> dict[str, int]:
    trained = adapter_config["trainable_token_indices"]
    trained = (
        set(i for values in trained.values() for i in values)
        if isinstance(trained, dict)
        else set(trained)
    )
    manifest = tokenizer.duplex_protocol_manifest
    specials = [t if t != "<chunk_160>" else chunk_token for t in SPECIALS]
    if manifest is not None:
        declared = manifest["special_tokens"]
        entries = [
            declared["wait"],
            declared["blank"],
            *declared.get("emotions", {}).values(),
        ]
        specials = [e["text"] for e in entries] + [chunk_token]
        if manifest.get("training_options", {}).get("explicit_speak_token"):
            specials.append("<speak>")
        else:
            pass
        for entry in entries:
            if tokenizer.encode(entry["text"], add_special_tokens=False) != [
                entry["id"]
            ]:
                raise ValueError("Intent special token differs from manifest")
            else:
                pass
        if set(manifest["trainable_token_ids"]) != trained:
            raise ValueError("Intent trained token IDs differ from adapter config")
        else:
            pass
    else:
        pass
    ids = {}
    for token in specials:
        encoded = tokenizer.encode(token, add_special_tokens=False)
        if len(encoded) != 1 or encoded[0] not in trained:
            raise ValueError(f"missing trained special token: {token}")
        else:
            pass
        ids[token] = encoded[0]
    if len(set(ids.values())) != len(ids):
        raise ValueError("special token IDs collide")
    else:
        pass
    return ids


def encode_protocol(tokenizer: PreTrainedTokenizerBase, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)


def prepare_tokenizer(
    args: Namespace,
) -> tuple[PreTrainedTokenizerBase, dict[str, int]]:
    """CPU identity preflight shared by extraction and online loading."""
    adapter = Path(args.intent_adapter)
    config = json.loads((adapter / "adapter_config.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True)
    chunk = resolve_chunk_token(args, tokenizer, config)
    return tokenizer, verify_tokens(tokenizer, config, chunk)

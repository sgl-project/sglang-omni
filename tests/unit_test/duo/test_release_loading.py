# SPDX-License-Identifier: Apache-2.0
"""Duo loads from the released checkpoints: the release resolves to Duo, Realization reads the DMD manifest over the base release's backbone, and Intent merges its adapter at load."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from sglang_omni.models.duo import intent_srt
from sglang_omni.models.duo.block_spec import CODEC_IDENTITY
from sglang_omni.models.duo.config import DUO_ARCHITECTURE
from sglang_omni.models.duo.intent_srt import IntentH50Worker, merged_intent_weights
from sglang_omni.models.duo.realization_loading import read_realization_checkpoint
from sglang_omni.utils.hf import try_resolve_arch_from_duo_layout

ADAPTER_WEIGHTS = {"adapter_model.safetensors": "0" * 64}


def write_releases(root: Path, *, stage: str = "dmd") -> tuple[Path, Path]:
    backbone = root / "base/realization/backbone"
    backbone.mkdir(parents=True)
    (backbone / "config.json").write_text("{}")
    (backbone / "model.safetensors.index.json").write_text('{"weight_map": {}}')
    realization = root / "distill/realization"
    realization.mkdir(parents=True)
    (root / "distill/release.json").write_text(
        json.dumps({"schema": "duo-release-v1", "name": "Duo-1.0-distill"})
    )
    (realization / "complete.json").write_text(
        json.dumps(
            {
                "format": "duo-release-dcp-v1",
                "stage": stage,
                "identity": {
                    "codec": CODEC_IDENTITY,
                    "intent": {
                        "adapter_weights": ADAPTER_WEIGHTS,
                        "chunk_token": "<chunk_708>",
                    },
                },
                "inference": {"flow_shift": 5.0, "sampling_steps": 4},
                "models": {
                    "generator": {
                        "mode": "lora",
                        "role_embedding": False,
                        "base": {
                            "format": "original_duo",
                            "path": "backbone",
                            "config_sha256": hashlib.sha256(b"{}").hexdigest(),
                            "index_sha256": hashlib.sha256(
                                b'{"weight_map": {}}'
                            ).hexdigest(),
                        },
                        "config": {"hidden_size": 8},
                        "lora": {"rank": 2, "alpha": 2, "modules": ["proj_in"]},
                    }
                },
            }
        )
    )
    return root / "distill", root / "base"


def test_release_manifest_resolves_to_duo(tmp_path: Path) -> None:
    release, base = write_releases(tmp_path)
    assert try_resolve_arch_from_duo_layout(str(release)) == DUO_ARCHITECTURE
    assert try_resolve_arch_from_duo_layout(str(base)) is None


def test_realization_reads_the_distill_release_over_the_base_backbone(
    tmp_path: Path,
) -> None:
    release, base = write_releases(tmp_path)
    checkpoint = read_realization_checkpoint(
        release / "realization", base / "realization"
    )
    assert checkpoint.backbone == base / "realization/backbone"
    assert checkpoint.lora_modules == ("proj_in",)
    assert checkpoint.intent_adapter_weights == ADAPTER_WEIGHTS
    assert checkpoint.intent_chunk_token == "<chunk_708>"


def test_realization_refuses_the_causal_release(tmp_path: Path) -> None:
    release, base = write_releases(tmp_path, stage="causal")
    with pytest.raises(ValueError, match="DMD"):
        read_realization_checkpoint(release / "realization", base / "realization")


def test_intent_merge_follows_peft_on_the_resized_vocabulary(tmp_path: Path) -> None:
    generator = torch.Generator().manual_seed(0)
    hidden, vocab, adapted_vocab, rank = 16, 12, 10, 2
    base = {
        "model.language_model.embed_tokens.weight": torch.randn(
            vocab, hidden, generator=generator
        ).bfloat16(),
        "lm_head.weight": torch.randn(vocab, hidden, generator=generator).bfloat16(),
        "model.language_model.layers.0.self_attn.q_proj.weight": torch.randn(
            hidden, hidden, generator=generator
        ).bfloat16(),
        "model.language_model.layers.0.mlp.up_proj.weight": torch.randn(
            hidden, hidden, generator=generator
        ).bfloat16(),
    }
    save_file(base, tmp_path / "model-00001.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: "model-00001.safetensors" for name in base}})
    )
    adapter = {
        "lm_head.lora_A.weight": torch.randn(rank, hidden, generator=generator),
        "lm_head.lora_B.weight": torch.randn(adapted_vocab, rank, generator=generator),
        "model.language_model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(
            rank, hidden, generator=generator
        ),
        "model.language_model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(
            hidden, rank, generator=generator
        ),
        "model.language_model.embed_tokens.token_adapter.trainable_tokens_delta": torch.randn(
            2, hidden, generator=generator
        ),
    }
    adapter = {name: tensor.bfloat16() for name, tensor in adapter.items()}
    config = {"r": rank, "lora_alpha": 4, "trainable_token_indices": [9, 7]}

    merged = dict(merged_intent_weights(tmp_path, adapter, config))

    embeddings = merged["model.language_model.embed_tokens.weight"]
    assert embeddings.shape == (adapted_vocab, hidden)
    assert torch.equal(
        embeddings[:7], base["model.language_model.embed_tokens.weight"][:7]
    )
    assert torch.equal(
        embeddings[[9, 7]],
        adapter[
            "model.language_model.embed_tokens.token_adapter.trainable_tokens_delta"
        ],
    )
    for module, rows in (
        ("lm_head", adapted_vocab),
        ("model.language_model.layers.0.self_attn.q_proj", hidden),
    ):
        delta = (
            adapter[f"{module}.lora_B.weight"].float()
            @ adapter[f"{module}.lora_A.weight"].float()
        ) * 2
        expected = base[f"{module}.weight"][:rows].clone()
        expected += delta.bfloat16()
        assert torch.equal(merged[f"{module}.weight"], expected)
    assert torch.equal(
        merged["model.language_model.layers.0.mlp.up_proj.weight"],
        base["model.language_model.layers.0.mlp.up_proj.weight"],
    )


def test_intent_overrides_both_vocabulary_sizes_with_the_adapter_s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapted_vocab = 11
    (tmp_path / "adapter_config.json").write_text("{}")
    monkeypatch.setattr(
        intent_srt,
        "load_file",
        lambda path: {
            "base_model.model.lm_head.lora_B.weight": torch.zeros(adapted_vocab, 2)
        },
    )
    server_arguments: dict[str, object] = {}

    class Stop(Exception):
        pass

    def capture(**arguments: object) -> None:
        server_arguments.update(arguments)
        raise Stop

    monkeypatch.setattr(intent_srt, "ServerArgs", capture)
    with pytest.raises(Stop):
        IntentH50Worker(
            "intent",
            str(tmp_path),
            device=0,
            memory_fraction=0.5,
            tp_size=1,
            tp_rank=0,
            nccl_port=0,
            kv_window_tokens=1,
        )
    assert json.loads(server_arguments["json_model_override_args"]) == {
        "vocab_size": adapted_vocab,
        "text_config": {"vocab_size": adapted_vocab},
    }

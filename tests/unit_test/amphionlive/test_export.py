# SPDX-License-Identifier: Apache-2.0
"""Contract tests for scripts/export_amphionlive.py against published HF layouts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file as save_safetensors
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from scripts.export_amphionlive import DEFAULT_CONTRACT_PATH, export_hf_bundle
from scripts.export_amphionlive import main as export_main
from scripts.export_amphionlive import verify_export_directory
from sglang_omni.models.amphionlive.fusion import DuplexHeads
from sglang_omni.models.amphionlive.spec import AmphionLiveSpec, YieldAudioSpec
from sglang_omni.models.amphionlive.talker_utils import (
    resolve_amphionlive_talker_assets,
)


def write_synthetic_tokenizer(target_dir: Path) -> None:
    token_vocabulary = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<tool_call>": 3,
        "</tool_call>": 4,
        "hello": 5,
        "<|text_cond_end|>": 6,
        "<|audio_gen_start|>": 7,
    }
    backend = Tokenizer(WordLevel(vocab=token_vocabulary, unk_token="<|endoftext|>"))
    backend.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=[
            "<|im_start|>",
            "<|im_end|>",
            "<tool_call>",
            "</tool_call>",
        ],
    ).save_pretrained(str(target_dir))


def build_synthetic_hf_repos(tmp_path: Path) -> tuple[Path, Path, Path]:
    thinker_dir = tmp_path / "hf_thinker"
    talker_dir = tmp_path / "hf_talker"
    encoder_dir = tmp_path / "hf_encoder"
    for directory in (thinker_dir, talker_dir, encoder_dir):
        directory.mkdir(parents=True, exist_ok=True)

    write_synthetic_tokenizer(thinker_dir)
    (thinker_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5_text", "hidden_size": 32, "vocab_size": 64}),
        encoding="utf-8",
    )
    contract_json = json.loads(DEFAULT_CONTRACT_PATH.read_text(encoding="utf-8"))
    (thinker_dir / "duplex_config.json").write_text(
        json.dumps(
            {
                "frontend_contract": "frontend_contract_v5_1.json",
                "frontend_contract_sha256": contract_json["sha256"],
                "header_frames": 0,
                "talker_number_words": True,
                "speech_delay_frames": 1,
                "fused_call_after_reply": True,
            }
        ),
        encoding="utf-8",
    )
    save_safetensors(
        {"model.embed_tokens.weight": torch.zeros((64, 32))},
        str(thinker_dir / "model.safetensors"),
    )
    heads = DuplexHeads(
        hidden_size=32,
        encoder_dimension=16,
        fusion_dimension=16,
        fusion_window_frames=13,
        open_user_norm=False,
        yield_audio=YieldAudioSpec(
            audio_dim=16,
            dim=16,
            window_frames=13,
            num_layers=2,
            num_heads=4,
            ffn_mult=2,
            null_hidden=True,
            banded=True,
        ),
    )
    state_dict = heads.state_dict()
    save_safetensors(
        {
            weight_name.removeprefix("audio_proj."): tensor
            for weight_name, tensor in state_dict.items()
            if weight_name.startswith("audio_proj.")
        },
        str(thinker_dir / "audio_proj.safetensors"),
    )
    save_safetensors(
        {
            weight_name: tensor
            for weight_name, tensor in state_dict.items()
            if not weight_name.startswith("audio_proj.")
        },
        str(thinker_dir / "heads.safetensors"),
    )

    write_synthetic_tokenizer(talker_dir)
    (talker_dir / "config.json").write_text("{}", encoding="utf-8")
    (talker_dir / "llm_config.json").write_text('{"vocab_size": 8}', encoding="utf-8")
    save_safetensors(
        {"llm.model.embed_tokens.weight": torch.zeros(8, 4)},
        str(talker_dir / "model.safetensors"),
    )
    for filename in (
        "vocoder.safetensors",
        "speaker_encoder.safetensors",
    ):
        save_safetensors({"dummy": torch.zeros(1)}, str(talker_dir / filename))
    torch.save(
        {"mean": torch.zeros(4), "var": torch.ones(4)}, talker_dir / "latent_stats.pt"
    )
    (encoder_dir / "config.json").write_text("{}", encoding="utf-8")
    save_safetensors({"dummy": torch.zeros(1)}, str(encoder_dir / "model.safetensors"))
    return thinker_dir, talker_dir, encoder_dir


def test_export_hf_bundle_roundtrip_and_loading(tmp_path: Path) -> None:
    thinker_dir, talker_dir, encoder_dir = build_synthetic_hf_repos(tmp_path)
    output_dir = tmp_path / "exported_bundle"
    export_hf_bundle(
        str(thinker_dir),
        output_dir,
        talker_source=str(talker_dir),
        encoder_source=str(encoder_dir),
    )
    summary = verify_export_directory(output_dir)
    assert summary["model_type"] == "qwen3_5_text"
    assert summary["shard_count"] == 1
    assert summary["talker_ready"] is True and summary["encoder_ready"] is True

    spec = AmphionLiveSpec.from_model_dir(output_dir)
    assert spec.model_type == "qwen3_5_text" and spec.is_hybrid_backbone is True
    assert spec.decode_preset.yield_threshold == 0.03
    heads = DuplexHeads.from_spec(spec, device=torch.device("cpu"))
    projected = heads.project_user(torch.zeros(1, 1, spec.encoder_dim))
    assert projected.shape[-1] == spec.hidden_size == 32
    resolved_talker_dir, voices_dir, manifest_path = resolve_amphionlive_talker_assets(
        output_dir
    )
    assert resolved_talker_dir == output_dir / "talker"
    assert voices_dir == output_dir / "voices"
    assert manifest_path == output_dir / "amphionlive.json"
    assert (resolved_talker_dir / "model.safetensors").is_file()


def test_export_and_verify_error_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    thinker, talker, encoder = build_synthetic_hf_repos(tmp_path)
    non_empty = tmp_path / "existing"
    non_empty.mkdir()
    (non_empty / "sentinel.json").write_bytes(b"keep")
    for destination, reason in [
        (non_empty, "empty"),
        (thinker, "must not match thinker"),
        (encoder / "nested", "overlap"),
    ]:
        with pytest.raises(ValueError, match=reason):
            export_hf_bundle(
                str(thinker),
                destination,
                talker_source=str(talker),
                encoder_source=str(encoder),
                copy_assets=True,
            )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export_amphionlive.py",
            "--verify",
            "--thinker",
            str(thinker),
            "--output",
            str(tmp_path / "out"),
        ],
    )
    with pytest.raises(ValueError, match="--verify is verify-only"):
        export_main()

    output = export_hf_bundle(
        str(thinker),
        tmp_path / "bundle",
        talker_source=str(talker),
        encoder_source=str(encoder),
        copy_assets=True,
    )
    contract_file = output / "frontend_contract.json"
    original_contract = contract_file.read_text("utf-8")
    tampered = json.loads(original_contract)
    tampered["system_prompt"] = "tampered"
    contract_file.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="prompt and tools hash to"):
        verify_export_directory(output)
    contract_file.write_text(original_contract, encoding="utf-8")

    for path in (output / "talker").glob("tokenizer*.json"):
        path.unlink()
    with pytest.raises(ValueError, match="Talker tokenizer"):
        verify_export_directory(output)

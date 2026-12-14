# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for scripts/export_amphionlive.py against published HF layouts."""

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
    vocab = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<tool_call>": 3,
        "</tool_call>": 4,
        "hello": 5,
        "world": 6,
        "<|text_cond_end|>": 7,
    }
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    backend.pre_tokenizer = Whitespace()
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=[
            "<|im_start|>",
            "<|im_end|>",
            "<tool_call>",
            "</tool_call>",
        ],
    )
    fast_tokenizer.save_pretrained(str(target_dir))


def build_synthetic_hf_repos(
    tmp_path: Path, *, null_hidden: bool = True
) -> tuple[Path, Path, Path]:
    thinker_dir = tmp_path / "hf_thinker"
    talker_dir = tmp_path / "hf_talker"
    encoder_dir = tmp_path / "hf_encoder"
    for directory in (thinker_dir, talker_dir, encoder_dir):
        directory.mkdir(parents=True, exist_ok=True)

    hidden_size = 32
    encoder_dim = 16
    fusion_dim = 16
    vocab_size = 64

    write_synthetic_tokenizer(thinker_dir)
    (thinker_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5_text",
                "hidden_size": hidden_size,
                "vocab_size": vocab_size,
            }
        ),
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
        {"model.embed_tokens.weight": torch.zeros((vocab_size, hidden_size))},
        str(thinker_dir / "model.safetensors"),
    )

    heads = DuplexHeads(
        hidden_size=hidden_size,
        encoder_dim=encoder_dim,
        fusion_dim=fusion_dim,
        fusion_window_frames=13,
        open_user_norm=False,
        yield_audio=YieldAudioSpec(
            audio_dim=encoder_dim,
            dim=16,
            window_frames=13,
            num_layers=2,
            num_heads=4,
            ffn_mult=2,
            null_hidden=null_hidden,
            banded=True,
        ),
    )
    state_dict = heads.state_dict()
    audio_proj_tensors = {
        key.removeprefix("audio_proj."): tensor
        for key, tensor in state_dict.items()
        if key.startswith("audio_proj.")
    }
    head_tensors = {
        key: tensor
        for key, tensor in state_dict.items()
        if not key.startswith("audio_proj.")
    }
    save_safetensors(audio_proj_tensors, str(thinker_dir / "audio_proj.safetensors"))
    save_safetensors(head_tensors, str(thinker_dir / "heads.safetensors"))

    write_synthetic_tokenizer(talker_dir)
    (talker_dir / "config.json").write_text(json.dumps({}), encoding="utf-8")
    (talker_dir / "llm_config.json").write_text(json.dumps({}), encoding="utf-8")
    for filename in (
        "model.safetensors",
        "vocoder.safetensors",
        "speaker_encoder.safetensors",
    ):
        save_safetensors({"dummy": torch.zeros(1)}, str(talker_dir / filename))
    torch.save(
        {"mean": torch.zeros(4), "var": torch.ones(4)},
        talker_dir / "latent_stats.pt",
    )

    (encoder_dir / "config.json").write_text(json.dumps({}), encoding="utf-8")
    save_safetensors({"dummy": torch.zeros(1)}, str(encoder_dir / "model.safetensors"))

    return thinker_dir, talker_dir, encoder_dir


def test_export_hf_bundle_assembles_verifies_and_loads_manifest(
    tmp_path: Path,
) -> None:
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
    assert summary["hidden_size"] == 32
    assert summary["vocab_size"] == 64
    assert summary["shard_count"] == 1
    assert summary["talker_ready"] is True
    assert summary["encoder_ready"] is True

    spec = AmphionLiveSpec.from_model_dir(output_dir)
    assert spec.model_type == "qwen3_5_text"
    assert spec.encoder_dim == 16
    assert spec.fusion_dim == 16
    assert spec.fusion_window_frames == 13
    assert spec.open_user_norm is False
    assert spec.yield_audio is not None
    assert spec.yield_audio.num_layers == 2
    assert spec.yield_audio.num_heads == 4
    assert spec.yield_audio.window_frames == 13
    assert spec.yield_audio.ffn_mult == 2
    assert spec.yield_audio.null_hidden is True
    assert spec.yield_audio.banded is True
    assert spec.im_start_token_id == 1
    assert spec.im_end_token_id == 2
    assert spec.tool_open_token_id == 3
    assert spec.tool_close_token_id == 4

    loaded_heads = DuplexHeads.from_spec(spec, device=torch.device("cpu"))
    assert loaded_heads.audio_proj.fc2.out_features == 32

    talker_dir, voices_dir, manifest_path, checkpoint_paths = (
        resolve_amphionlive_talker_assets(output_dir)
    )
    assert talker_dir == output_dir / "talker"
    assert voices_dir == output_dir / "voices"
    assert manifest_path == output_dir / "amphionlive.json"
    assert checkpoint_paths.core_weights_path is None
    assert (checkpoint_paths.base_dir / "model.safetensors").is_file()
    assert checkpoint_paths.vocoder_weights_path.is_file()
    assert checkpoint_paths.speaker_weights_path.is_file()
    assert checkpoint_paths.latent_stats_path.is_file()


@pytest.mark.parametrize(
    ("null_hidden", "override_threshold", "expected_threshold"),
    [(False, None, 0.25), (True, None, 0.03), (False, 0.12, 0.12)],
    ids=["v3", "v4.1", "explicit-override"],
)
def test_export_decode_preset_uses_checkpoint_family(
    tmp_path: Path,
    null_hidden: bool,
    override_threshold: float | None,
    expected_threshold: float,
) -> None:
    thinker_dir, talker_dir, encoder_dir = build_synthetic_hf_repos(
        tmp_path, null_hidden=null_hidden
    )
    if override_threshold is not None:
        config_path = thinker_dir / "duplex_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["decode_preset"] = {"yield_threshold": override_threshold}
        config_path.write_text(json.dumps(config), encoding="utf-8")
    else:
        pass
    output_dir = tmp_path / "exported"
    export_hf_bundle(
        str(thinker_dir),
        output_dir,
        talker_source=str(talker_dir),
        encoder_source=str(encoder_dir),
    )
    manifest = json.loads((output_dir / "amphionlive.json").read_text(encoding="utf-8"))
    if override_threshold is None:
        assert "decode_preset" not in manifest
    else:
        assert manifest["decode_preset"] == {"yield_threshold": override_threshold}
    spec = AmphionLiveSpec.from_model_dir(output_dir)
    assert spec.decode_preset.yield_threshold == expected_threshold


def test_export_hf_bundle_dense_sharded_with_voices_and_copy(tmp_path: Path) -> None:
    thinker_dir, talker_dir, encoder_dir = build_synthetic_hf_repos(tmp_path)
    (thinker_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "hidden_size": 32, "vocab_size": 64}),
        encoding="utf-8",
    )
    (thinker_dir / "model.safetensors").unlink()
    save_safetensors(
        {"model.embed_tokens.weight": torch.zeros((64, 32))},
        str(thinker_dir / "model-00001-of-00002.safetensors"),
    )
    save_safetensors(
        {"lm_head.weight": torch.zeros((64, 32))},
        str(thinker_dir / "model-00002-of-00002.safetensors"),
    )
    (thinker_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                    "lm_head.weight": "model-00002-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    voices_src = tmp_path / "voices_src"
    voices_src.mkdir()
    (voices_src / "serena.wav").write_bytes(b"RIFF")

    output_dir = tmp_path / "exported_dense"
    export_hf_bundle(
        str(thinker_dir),
        output_dir,
        talker_source=str(talker_dir),
        encoder_source=str(encoder_dir),
        voices_dir=voices_src,
        copy_assets=True,
    )
    summary = verify_export_directory(output_dir)
    assert summary["model_type"] == "qwen3"
    assert summary["shard_count"] == 2
    assert summary["voice_wav_count"] == 1
    assert not (output_dir / "model-00001-of-00002.safetensors").is_symlink()


def test_export_rejects_existing_assets_and_nested_paths(tmp_path: Path) -> None:
    thinker, talker, encoder = build_synthetic_hf_repos(tmp_path)
    output = tmp_path / "bundle"
    output.mkdir()
    sentinel = output / "model.safetensors.index.json"
    sentinel.write_bytes(b"old index")
    for destination, reason in [
        (output, "empty"),
        (encoder / "new", "overlap"),
        (tmp_path, "overlap"),
    ]:
        with pytest.raises(ValueError, match=reason):
            export_hf_bundle(
                str(thinker),
                destination,
                talker_source=str(talker),
                encoder_source=str(encoder),
                copy_assets=True,
            )
    assert list(output.iterdir()) == [sentinel]
    assert sentinel.read_bytes() == b"old index"
    assert not (encoder / "new").exists()
    assert (thinker / "model.safetensors").is_file()


def test_verify_rejects_missing_talker_tokenizer(tmp_path: Path) -> None:
    thinker, talker, encoder = build_synthetic_hf_repos(tmp_path)
    output = export_hf_bundle(
        str(thinker),
        tmp_path / "bundle",
        talker_source=str(talker),
        encoder_source=str(encoder),
        copy_assets=True,
    )
    for path in (output / "talker" / "dots_base").glob("tokenizer*.json"):
        path.unlink()
    with pytest.raises(ValueError, match="Talker tokenizer"):
        verify_export_directory(output)


def test_export_hf_bundle_rejects_inplace_and_conflicting_cli_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    thinker_dir, talker_dir, encoder_dir = build_synthetic_hf_repos(tmp_path)
    with pytest.raises(ValueError, match="must not match thinker"):
        export_hf_bundle(
            str(thinker_dir),
            thinker_dir,
            talker_source=str(talker_dir),
            encoder_source=str(encoder_dir),
        )
    assert (thinker_dir / "model.safetensors").is_file()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export_amphionlive.py",
            "--verify",
            "--thinker",
            str(thinker_dir),
            "--output",
            str(tmp_path / "out"),
        ],
    )
    with pytest.raises(ValueError, match="--verify is verify-only"):
        export_main()


def test_export_hf_bundle_validates_canonical_contract_sha(tmp_path: Path) -> None:
    thinker_dir, talker_dir, encoder_dir = build_synthetic_hf_repos(tmp_path)
    raw_contract = json.loads(DEFAULT_CONTRACT_PATH.read_text(encoding="utf-8"))
    raw_contract.pop("sha256", None)
    contract_no_sha = tmp_path / "contract_no_sha.json"
    contract_no_sha.write_text(json.dumps(raw_contract), encoding="utf-8")

    with pytest.raises(ValueError, match="sha256"):
        export_hf_bundle(
            str(thinker_dir),
            tmp_path / "exported_missing_sha",
            talker_source=str(talker_dir),
            encoder_source=str(encoder_dir),
            contract_path=contract_no_sha,
        )

    output_dir = tmp_path / "exported_contract"
    export_hf_bundle(
        str(thinker_dir),
        output_dir,
        talker_source=str(talker_dir),
        encoder_source=str(encoder_dir),
    )
    summary = verify_export_directory(output_dir)
    assert summary["model_type"] == "qwen3_5_text"

    tampered = json.loads((output_dir / "frontend_contract.json").read_text("utf-8"))
    tampered["system_prompt"] = "tampered prompt"
    (output_dir / "frontend_contract.json").write_text(
        json.dumps(tampered), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="prompt and tools hash to"):
        verify_export_directory(output_dir)

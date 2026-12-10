# SPDX-License-Identifier: Apache-2.0
"""Export an AmphionLive checkpoint into a self-contained serving directory."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from pydantic import JsonValue
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3_5 import Qwen3_5ForCausalLM

logger = logging.getLogger(__name__)

TalkerResolutionTier = Literal["donor", "checkpoint", "released"]

DEFAULT_ATT_CONTEXT_SIZE: list[int] = [56, 1]
DEFAULT_ENCODER_PRIME_FRAMES = 76
DEFAULT_ENCODER_DIM = 1024
DEFAULT_FUSION_DIM = 1024
DEFAULT_FUSION_WINDOW_FRAMES = 38
DEFAULT_YIELD_READOUT = "real"
DEFAULT_YIELD_THRESHOLD = 0.03
DEFAULT_YIELD_WINDOW_FRAMES = 3
DEFAULT_MIN_USER_SPEECH_FRAMES = 3
DEFAULT_START_PAD_BIAS = -1.5
DEFAULT_BIAS_WINDOW_FRAMES: list[int] = [10, 38]


@dataclass(frozen=True, kw_only=True)
class TalkerExportSummary:
    resolution_tier: TalkerResolutionTier
    has_trained_weights: bool
    merged_lora_layer_count: int
    bridge_text_scale: float
    source_path: str
    dots_base_path: str


def read_json_object(json_path: Path) -> dict[str, JsonValue]:
    loaded: object = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected JSON object in {json_path}")
    else:
        return loaded


def resolve_base_model_and_context(
    checkpoint_dir: Path,
    checkpoint_config: dict[str, JsonValue],
    base_model_override: Path | None,
) -> tuple[Path, list[int]]:
    init_from_raw = checkpoint_config.get("init_from")
    att_context_size = list(DEFAULT_ATT_CONTEXT_SIZE)
    if isinstance(init_from_raw, str) and init_from_raw:
        asr_config_path = Path(init_from_raw) / "asr_lora_config.json"
        if asr_config_path.is_file():
            asr_config = read_json_object(asr_config_path)
            raw_context = asr_config.get("att_context_size")
            if isinstance(raw_context, list) and len(raw_context) == 2:
                att_context_size = [int(raw_context[0]), int(raw_context[1])]
            else:
                pass
            if base_model_override is not None:
                return base_model_override, att_context_size
            else:
                pass
            base_pretrained = asr_config.get("base_lm_pretrained")
            if isinstance(base_pretrained, str) and base_pretrained:
                return Path(base_pretrained), att_context_size
            else:
                pass
        else:
            pass
    else:
        pass
    if base_model_override is not None:
        return base_model_override, att_context_size
    else:
        raise FileNotFoundError(
            f"Could not determine base_lm_pretrained for {checkpoint_dir}; pass --base-model"
        )


@torch.no_grad()
def merge_thinker_lora(
    language_model: torch.nn.Module,
    adapter_tensors: dict[str, torch.Tensor],
    lora_scale: float,
) -> int:
    adapter_pairs: dict[str, dict[str, torch.Tensor]] = {}
    for tensor_name, tensor_value in adapter_tensors.items():
        stem_name, lora_side = tensor_name.removeprefix("base_model.model.").rsplit(
            ".lora_", 1
        )
        if lora_side not in ("A.weight", "B.weight"):
            raise ValueError(f"Unexpected Thinker LoRA tensor: {tensor_name}")
        else:
            adapter_pairs.setdefault(stem_name, {})[lora_side[0]] = tensor_value

    model_parameters = dict(language_model.named_parameters())
    missing_stems = [
        stem_name
        for stem_name in adapter_pairs
        if f"{stem_name}.weight" not in model_parameters
    ]
    incomplete_pairs = [
        stem_name for stem_name, pair in adapter_pairs.items() if len(pair) != 2
    ]
    if missing_stems or incomplete_pairs:
        raise ValueError(
            f"Thinker LoRA mismatch: missing={missing_stems[:5]} incomplete={incomplete_pairs[:5]}"
        )
    else:
        pass

    for stem_name, pair in adapter_pairs.items():
        weight_parameter = model_parameters[f"{stem_name}.weight"]
        matrix_a = pair["A"].to(device=weight_parameter.device, dtype=torch.float32)
        matrix_b = pair["B"].to(device=weight_parameter.device, dtype=torch.float32)
        merged_weight = weight_parameter.float() + lora_scale * (matrix_b @ matrix_a)
        weight_parameter.copy_(merged_weight.to(weight_parameter.dtype))
    return len(adapter_pairs)


@torch.no_grad()
def merge_dots_core_state(
    raw_state: dict[str, torch.Tensor],
    talker_lora_config: dict[str, JsonValue] | None,
    *,
    target_dtype: torch.dtype = torch.bfloat16,
) -> tuple[dict[str, torch.Tensor], int]:
    """Unwrap PEFT llm.base_model.model keys and merge Talker LoRA in fp32 if present."""
    has_peft_keys = any(
        tensor_name.startswith("llm.base_model.model.") for tensor_name in raw_state
    )
    if not has_peft_keys:
        clean_state: dict[str, torch.Tensor] = {}
        for tensor_name, tensor_value in raw_state.items():
            cpu_tensor = tensor_value.detach().cpu()
            if cpu_tensor.is_floating_point():
                clean_state[tensor_name] = cpu_tensor.to(
                    dtype=target_dtype
                ).contiguous()
            else:
                clean_state[tensor_name] = cpu_tensor.contiguous()
        return clean_state, 0
    else:
        pass

    if talker_lora_config is None:
        raise ValueError(
            "dots_core.pt contains PEFT keys but duplex_config.json has no talker_lora config"
        )
    else:
        pass
    raw_alpha = talker_lora_config.get("alpha")
    raw_rank = talker_lora_config.get("rank")
    if not isinstance(raw_alpha, (int, float)) or not isinstance(
        raw_rank, (int, float)
    ):
        raise ValueError(f"Invalid talker_lora config: {talker_lora_config}")
    else:
        pass
    lora_scale = float(raw_alpha) / float(raw_rank)

    base_weights: dict[str, torch.Tensor] = {}
    lora_pairs: dict[str, dict[str, torch.Tensor]] = {}
    other_tensors: dict[str, torch.Tensor] = {}

    peft_prefix = "llm.base_model.model."
    for tensor_name, tensor_value in raw_state.items():
        if not tensor_name.startswith(peft_prefix):
            other_tensors[tensor_name] = tensor_value
            continue
        else:
            pass
        inner_name = "llm." + tensor_name[len(peft_prefix) :]
        if ".lora_A." in inner_name:
            stem_name = inner_name.split(".lora_A.", 1)[0]
            lora_pairs.setdefault(stem_name, {})["A"] = tensor_value
        elif ".lora_B." in inner_name:
            stem_name = inner_name.split(".lora_B.", 1)[0]
            lora_pairs.setdefault(stem_name, {})["B"] = tensor_value
        elif ".base_layer." in inner_name:
            clean_name = inner_name.replace(".base_layer.", ".")
            base_weights[clean_name] = tensor_value
        else:
            base_weights[inner_name] = tensor_value

    merged_layer_count = 0
    for stem_name, pair in lora_pairs.items():
        weight_name = f"{stem_name}.weight"
        if weight_name not in base_weights or "A" not in pair or "B" not in pair:
            raise ValueError(f"Unpaired Talker LoRA at {stem_name}")
        else:
            pass
        base_fp32 = base_weights[weight_name].float()
        matrix_a = pair["A"].float()
        matrix_b = pair["B"].float()
        base_weights[weight_name] = (base_fp32 + lora_scale * (matrix_b @ matrix_a)).to(
            dtype=target_dtype
        )
        merged_layer_count += 1

    output_state: dict[str, torch.Tensor] = {}
    for tensor_name, tensor_value in base_weights.items():
        output_state[tensor_name] = (
            tensor_value.detach().to(dtype=target_dtype, device="cpu").contiguous()
        )
    for tensor_name, tensor_value in other_tensors.items():
        cpu_tensor = tensor_value.detach().cpu()
        if cpu_tensor.is_floating_point():
            output_state[tensor_name] = cpu_tensor.to(dtype=target_dtype).contiguous()
        else:
            output_state[tensor_name] = cpu_tensor.contiguous()
    return output_state, merged_layer_count


def link_or_copy_asset(
    source_path: Path,
    destination_path: Path,
    *,
    copy_assets: bool,
) -> None:
    if destination_path.exists() or destination_path.is_symlink():
        if destination_path.is_symlink() or destination_path.is_file():
            destination_path.unlink()
        else:
            shutil.rmtree(destination_path)
    else:
        pass
    if copy_assets:
        if source_path.is_dir():
            shutil.copytree(source_path, destination_path)
        else:
            shutil.copy2(source_path, destination_path)
    else:
        os.symlink(str(source_path.resolve()), str(destination_path))


def compute_fusion_window_frames(heads_checkpoint: dict[str, object]) -> int:
    fusion_section = heads_checkpoint.get("fusion")
    if not isinstance(fusion_section, dict):
        return DEFAULT_FUSION_WINDOW_FRAMES
    else:
        total_extra_frames = 0
        for tensor_name, tensor_value in fusion_section.items():
            if (
                isinstance(tensor_name, str)
                and tensor_name.startswith("window_transformer.")
                and tensor_name.endswith(".relative_bias")
                and isinstance(tensor_value, torch.Tensor)
            ):
                total_extra_frames += int(tensor_value.shape[-1]) - 1
            else:
                pass
        return 1 + total_extra_frames


def is_audio_yield_banded(heads_checkpoint: dict[str, object]) -> bool:
    yield_weights = heads_checkpoint.get("audio_yield_head")
    if not isinstance(yield_weights, dict):
        return False
    else:
        return "layers.0.relative_bias" in yield_weights


def export_talker_weights(
    checkpoint_dir: Path,
    checkpoint_config: dict[str, JsonValue],
    output_dir: Path,
    *,
    talker_donor_dir: Path | None,
    dots_base_override: Path | None,
    copy_assets: bool,
    skip_talker_merge: bool,
) -> TalkerExportSummary:
    """Resolve Talker weights with 3-tier priority: donor, checkpoint, then released base."""
    dots_path_from_config = checkpoint_config.get("dots_path")
    if dots_base_override is not None:
        dots_base_dir = dots_base_override
    elif isinstance(dots_path_from_config, str) and dots_path_from_config:
        dots_base_dir = Path(dots_path_from_config)
    else:
        raise FileNotFoundError(
            "Could not resolve dots_base directory; pass --dots-base or set dots_path in duplex_config.json"
        )
    if not dots_base_dir.is_dir():
        raise FileNotFoundError(f"dots_base directory does not exist: {dots_base_dir}")
    else:
        pass

    talker_dir = output_dir / "talker"
    talker_dir.mkdir(parents=True, exist_ok=True)
    link_or_copy_asset(dots_base_dir, talker_dir / "dots_base", copy_assets=copy_assets)

    selected_source_dir: Path | None = None
    resolution_tier: TalkerResolutionTier = "released"
    selected_talker_lora: dict[str, JsonValue] | None = None

    if talker_donor_dir is not None and not skip_talker_merge:
        donor_dots_file = talker_donor_dir / "dots_core.pt"
        if not donor_dots_file.is_file():
            raise FileNotFoundError(
                f"Donor checkpoint missing dots_core.pt: {donor_dots_file}"
            )
        else:
            pass
        selected_source_dir = talker_donor_dir
        resolution_tier = "donor"
        donor_config_path = talker_donor_dir / "duplex_config.json"
        if donor_config_path.is_file():
            donor_config = read_json_object(donor_config_path)
            raw_donor_lora = donor_config.get("talker_lora")
            if isinstance(raw_donor_lora, dict):
                selected_talker_lora = raw_donor_lora
            else:
                pass
        else:
            pass
    elif not skip_talker_merge and (checkpoint_dir / "dots_core.pt").is_file():
        selected_source_dir = checkpoint_dir
        resolution_tier = "checkpoint"
        raw_ckpt_lora = checkpoint_config.get("talker_lora")
        if isinstance(raw_ckpt_lora, dict):
            selected_talker_lora = raw_ckpt_lora
        else:
            pass
    else:
        selected_source_dir = None
        resolution_tier = "released"

    if selected_source_dir is None:
        logger.info(f"Talker uses released dots_base={dots_base_dir}")
        return TalkerExportSummary(
            resolution_tier="released",
            has_trained_weights=False,
            merged_lora_layer_count=0,
            bridge_text_scale=0.0,
            source_path=str(dots_base_dir.resolve()),
            dots_base_path=str(dots_base_dir.resolve()),
        )
    else:
        started_seconds = time.perf_counter()
        raw_dots_loaded: object = torch.load(
            selected_source_dir / "dots_core.pt",
            map_location="cpu",
            weights_only=False,
        )
        if not isinstance(raw_dots_loaded, dict):
            raise ValueError(
                f"Expected dict state in {selected_source_dir / 'dots_core.pt'}"
            )
        else:
            pass
        raw_dots_tensors: dict[str, torch.Tensor] = {}
        for tensor_name, tensor_value in raw_dots_loaded.items():
            if isinstance(tensor_name, str) and isinstance(tensor_value, torch.Tensor):
                raw_dots_tensors[tensor_name] = tensor_value
            else:
                raise ValueError(f"Non-tensor entry in dots_core.pt: {tensor_name}")
        merged_dots, merged_layer_count = merge_dots_core_state(
            raw_dots_tensors,
            selected_talker_lora,
            target_dtype=torch.bfloat16,
        )
        save_safetensors(merged_dots, str(talker_dir / "dots_core.safetensors"))
        elapsed_seconds = time.perf_counter() - started_seconds
        logger.info(
            f"Saved talker/dots_core.safetensors tier={resolution_tier} "
            f"merged_lora_layers={merged_layer_count} elapsed_s={elapsed_seconds:.1f}"
        )

        bridge_text_scale = 0.0
        bridge_pt_path = selected_source_dir / "bridge.pt"
        if bridge_pt_path.is_file():
            raw_bridge: object = torch.load(
                bridge_pt_path, map_location="cpu", weights_only=False
            )
            if isinstance(raw_bridge, dict):
                bridge_tensors: dict[str, torch.Tensor] = {}
                for tensor_name, tensor_value in raw_bridge.items():
                    if isinstance(tensor_name, str) and isinstance(
                        tensor_value, torch.Tensor
                    ):
                        bridge_tensors[tensor_name] = (
                            tensor_value.detach().float().cpu().contiguous()
                        )
                    else:
                        pass
                if "text_scale" in bridge_tensors:
                    bridge_text_scale = float(bridge_tensors["text_scale"].item())
                else:
                    pass
                save_safetensors(bridge_tensors, str(talker_dir / "bridge.safetensors"))
                logger.info(
                    f"Saved talker/bridge.safetensors text_scale={bridge_text_scale:.6f}"
                )
            else:
                pass
        else:
            pass

        return TalkerExportSummary(
            resolution_tier=resolution_tier,
            has_trained_weights=True,
            merged_lora_layer_count=merged_layer_count,
            bridge_text_scale=bridge_text_scale,
            source_path=str(selected_source_dir.resolve()),
            dots_base_path=str(dots_base_dir.resolve()),
        )


def export_checkpoint(
    checkpoint_dir: Path,
    output_dir: Path,
    *,
    base_model_override: Path | None,
    encoder_dir: Path | None,
    contract_path: Path | None,
    voices_dir: Path | None,
    talker_donor_dir: Path | None,
    dots_base_override: Path | None,
    copy_assets: bool,
    skip_talker_merge: bool,
    talker_only: bool,
) -> dict[str, JsonValue]:
    started_seconds = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_config = read_json_object(checkpoint_dir / "duplex_config.json")

    if talker_only:
        manifest_path = output_dir / "amphionlive.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"--talker-only requires an existing export manifest at {manifest_path}"
            )
        else:
            pass
        spec = read_json_object(manifest_path)
        talker_summary = export_talker_weights(
            checkpoint_dir,
            checkpoint_config,
            output_dir,
            talker_donor_dir=talker_donor_dir,
            dots_base_override=dots_base_override,
            copy_assets=copy_assets,
            skip_talker_merge=skip_talker_merge,
        )
        spec["talker_has_trained_weights"] = talker_summary.has_trained_weights
        spec["talker_resolution_tier"] = talker_summary.resolution_tier
        spec["talker_source"] = talker_summary.source_path
        spec["talker_bridge_text_scale"] = talker_summary.bridge_text_scale
        manifest_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        logger.info(
            f"Updated Talker export in {output_dir} elapsed_s={time.perf_counter() - started_seconds:.1f}"
        )
        return spec
    else:
        pass

    base_model_dir, att_context_size = resolve_base_model_and_context(
        checkpoint_dir, checkpoint_config, base_model_override
    )
    logger.info(
        f"Exporting checkpoint={checkpoint_dir} base_model={base_model_dir} "
        f"att_context_size={att_context_size}"
    )

    model_config = AutoConfig.from_pretrained(base_model_dir)
    model_type = str(model_config.model_type)
    if model_type.startswith("qwen3_5"):
        language_model: torch.nn.Module = Qwen3_5ForCausalLM.from_pretrained(
            base_model_dir, dtype=torch.bfloat16
        )
    elif model_type == "qwen3":
        language_model = AutoModelForCausalLM.from_pretrained(
            base_model_dir, dtype=torch.bfloat16
        )
    else:
        raise ValueError(f"Unsupported Thinker model_type: {model_type}")

    full_lm_path = checkpoint_dir / "lm.pt"
    if full_lm_path.is_file():
        full_state: object = torch.load(
            full_lm_path, map_location="cpu", weights_only=False
        )
        if not isinstance(full_state, dict):
            raise ValueError(f"Expected dict state in {full_lm_path}")
        else:
            pass
        language_model.load_state_dict(full_state)
        logger.info("Loaded full lm.pt into Thinker")
    else:
        raw_lora_cfg = checkpoint_config.get("thinker_lora")
        if not isinstance(raw_lora_cfg, dict):
            raise ValueError("Missing thinker_lora in duplex_config.json")
        else:
            pass
        raw_alpha = raw_lora_cfg.get("alpha")
        raw_rank = raw_lora_cfg.get("rank")
        if not isinstance(raw_alpha, (int, float)) or not isinstance(
            raw_rank, (int, float)
        ):
            raise ValueError(f"Invalid thinker_lora config: {raw_lora_cfg}")
        else:
            pass
        raw_adapters: object = torch.load(
            checkpoint_dir / "lora.pt", map_location="cpu", weights_only=False
        )
        if not isinstance(raw_adapters, dict):
            raise ValueError(f"Expected dict state in {checkpoint_dir / 'lora.pt'}")
        else:
            pass
        adapter_tensors: dict[str, torch.Tensor] = {}
        for tensor_name, tensor_value in raw_adapters.items():
            if isinstance(tensor_name, str) and isinstance(tensor_value, torch.Tensor):
                adapter_tensors[tensor_name] = tensor_value
            else:
                raise ValueError(f"Non-tensor entry in lora.pt: {tensor_name}")
        merged_count = merge_thinker_lora(
            language_model, adapter_tensors, float(raw_alpha) / float(raw_rank)
        )
        logger.info(
            f"Merged {merged_count} Thinker LoRA layers rank={raw_rank} alpha={raw_alpha}"
        )

    language_model.eval()
    language_model.save_pretrained(
        output_dir, safe_serialization=True, max_shard_size="4GB"
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_dir)
    tokenizer.save_pretrained(output_dir)

    hidden_size = int(language_model.config.hidden_size)
    vocab_size = int(language_model.config.vocab_size)
    resolved_model_type = str(language_model.config.model_type)

    raw_audio_proj: object = torch.load(
        checkpoint_dir / "audio_proj.pt", map_location="cpu", weights_only=False
    )
    raw_heads: object = torch.load(
        checkpoint_dir / "heads.pt", map_location="cpu", weights_only=False
    )
    if not isinstance(raw_audio_proj, dict) or not isinstance(raw_heads, dict):
        raise ValueError("audio_proj.pt and heads.pt must hold state dicts")
    else:
        pass

    flat_heads: dict[str, torch.Tensor] = {}
    for tensor_name, tensor_value in raw_audio_proj.items():
        if isinstance(tensor_name, str) and isinstance(tensor_value, torch.Tensor):
            flat_heads[f"audio_proj.{tensor_name}"] = (
                tensor_value.detach().float().cpu().contiguous()
            )
        else:
            pass
    for section_name in (
        "fusion",
        "control_embedding",
        "control_head",
        "audio_yield_head",
    ):
        section_value = raw_heads.get(section_name)
        if isinstance(section_value, dict):
            for tensor_name, tensor_value in section_value.items():
                if isinstance(tensor_name, str) and isinstance(
                    tensor_value, torch.Tensor
                ):
                    flat_heads[f"{section_name}.{tensor_name}"] = (
                        tensor_value.detach().float().cpu().contiguous()
                    )
                else:
                    pass
        else:
            pass
    save_safetensors(flat_heads, str(output_dir / "duplex_heads.safetensors"))
    logger.info(f"Saved duplex_heads.safetensors tensor_count={len(flat_heads)}")

    talker_summary = export_talker_weights(
        checkpoint_dir,
        checkpoint_config,
        output_dir,
        talker_donor_dir=talker_donor_dir,
        dots_base_override=dots_base_override,
        copy_assets=copy_assets,
        skip_talker_merge=skip_talker_merge,
    )

    if encoder_dir is not None:
        if not encoder_dir.is_dir():
            raise FileNotFoundError(f"Encoder directory not found: {encoder_dir}")
        else:
            link_or_copy_asset(
                encoder_dir, output_dir / "encoder", copy_assets=copy_assets
            )
    else:
        pass
    if voices_dir is not None and voices_dir.is_dir():
        link_or_copy_asset(voices_dir, output_dir / "voices", copy_assets=copy_assets)
    else:
        pass
    if contract_path is not None:
        if not contract_path.is_file():
            raise FileNotFoundError(f"Frontend contract not found: {contract_path}")
        else:
            shutil.copy2(contract_path, output_dir / "frontend_contract.json")
    else:
        pass

    fusion_section = raw_heads.get("fusion")
    fusion_dim = DEFAULT_FUSION_DIM
    open_user_norm = False
    if isinstance(fusion_section, dict):
        carrier_weight = fusion_section.get("carrier_proj.weight")
        if isinstance(carrier_weight, torch.Tensor):
            fusion_dim = int(carrier_weight.shape[0])
        else:
            pass
        open_user_norm = "text_rms" in fusion_section
    else:
        pass

    yield_audio_config = raw_heads.get("yield_audio_config")
    serialized_yield_cfg: JsonValue
    if isinstance(yield_audio_config, dict):
        serialized_yield_cfg = {
            str(entry_key): entry_value
            for entry_key, entry_value in yield_audio_config.items()
        }
    else:
        serialized_yield_cfg = None

    speech_delay = checkpoint_config.get("speech_delay_frames")
    user_lag = checkpoint_config.get("user_frame_lag")
    fused_call = checkpoint_config.get("fused_call_after_reply")
    dots_yield_token = checkpoint_config.get("dots_yield_token")
    contract_sha256 = checkpoint_config.get("frontend_contract_sha256")

    spec: dict[str, JsonValue] = {
        "format": "amphionlive_export_v1",
        "source_checkpoint": str(checkpoint_dir.resolve()),
        "source_base_model": str(base_model_dir.resolve()),
        "model_type": resolved_model_type,
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "pad_id": int(tokenizer.pad_token_id),
        "im_start_id": int(tokenizer.convert_tokens_to_ids("<|im_start|>")),
        "im_end_id": int(tokenizer.convert_tokens_to_ids("<|im_end|>")),
        "tool_open_id": int(tokenizer.convert_tokens_to_ids("<tool_call>")),
        "tool_close_id": int(tokenizer.convert_tokens_to_ids("</tool_call>")),
        "speech_delay_frames": (
            int(speech_delay) if isinstance(speech_delay, int) else 1
        ),
        "user_frame_lag": int(user_lag) if isinstance(user_lag, int) else 1,
        "encoder_prime_frames": DEFAULT_ENCODER_PRIME_FRAMES,
        "att_context_size": att_context_size,
        "encoder_dim": DEFAULT_ENCODER_DIM,
        "fusion_dim": fusion_dim,
        "fusion_window_frames": compute_fusion_window_frames(raw_heads),
        "open_user_norm": open_user_norm,
        "yield_audio_config": serialized_yield_cfg,
        "yield_audio_banded": is_audio_yield_banded(raw_heads),
        "fused_call_after_reply": (
            bool(fused_call) if isinstance(fused_call, bool) else True
        ),
        "header_frames": 0,
        "talker_number_words": True,
        "dots_yield_token": (
            str(dots_yield_token)
            if isinstance(dots_yield_token, str)
            else "<|audio_gen_yield|>"
        ),
        "talker_has_trained_weights": talker_summary.has_trained_weights,
        "talker_resolution_tier": talker_summary.resolution_tier,
        "talker_source": talker_summary.source_path,
        "talker_bridge_enabled": False,
        "talker_bridge_text_scale": talker_summary.bridge_text_scale,
        "decode_preset": {
            "yield_readout": DEFAULT_YIELD_READOUT,
            "yield_threshold": DEFAULT_YIELD_THRESHOLD,
            "yield_window": DEFAULT_YIELD_WINDOW_FRAMES,
            "min_user_speech_frames": DEFAULT_MIN_USER_SPEECH_FRAMES,
            "start_pad_bias": DEFAULT_START_PAD_BIAS,
            "bias_window": list(DEFAULT_BIAS_WINDOW_FRAMES),
        },
        "frontend_contract_sha256": (
            str(contract_sha256) if isinstance(contract_sha256, str) else None
        ),
    }
    (output_dir / "amphionlive.json").write_text(
        json.dumps(spec, indent=2) + "\n", encoding="utf-8"
    )
    logger.info(
        f"Export finished output={output_dir} elapsed_s={time.perf_counter() - started_seconds:.1f}"
    )
    return spec


def verify_export_directory(export_dir: Path) -> dict[str, JsonValue]:
    required_files = (
        "config.json",
        "amphionlive.json",
        "duplex_heads.safetensors",
        "frontend_contract.json",
        "tokenizer.json",
    )
    missing_files = [
        name for name in required_files if not (export_dir / name).is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            f"Export directory {export_dir} missing required files: {missing_files}"
        )
    else:
        pass

    required_dirs = ("encoder", "talker/dots_base")
    missing_dirs = [name for name in required_dirs if not (export_dir / name).is_dir()]
    if missing_dirs:
        raise FileNotFoundError(
            f"Export directory {export_dir} missing required directories: {missing_dirs}"
        )
    else:
        pass

    spec = read_json_object(export_dir / "amphionlive.json")
    shard_paths = sorted(export_dir.glob("model*.safetensors"))
    if not shard_paths:
        raise FileNotFoundError(f"No model safetensors shards found in {export_dir}")
    else:
        pass

    heads_tensor_count = 0
    with safe_open(
        str(export_dir / "duplex_heads.safetensors"), framework="pt"
    ) as handle:
        heads_keys = list(handle.keys())
        heads_tensor_count = len(heads_keys)
        for sample_key in heads_keys[:5]:
            sample_tensor = handle.get_tensor(sample_key)
            if not torch.isfinite(sample_tensor).all():
                raise ValueError(
                    f"Non-finite values in duplex_heads tensor {sample_key}"
                )
            else:
                pass

    talker_core_path = export_dir / "talker" / "dots_core.safetensors"
    talker_tensor_count = 0
    talker_has_peft_keys = False
    if talker_core_path.is_file():
        with safe_open(str(talker_core_path), framework="pt") as handle:
            talker_keys = list(handle.keys())
            talker_tensor_count = len(talker_keys)
            talker_has_peft_keys = any(
                key_name.startswith("llm.base_model.model.") for key_name in talker_keys
            )
            if talker_has_peft_keys:
                raise ValueError(f"Unmerged PEFT keys remain in {talker_core_path}")
            else:
                pass
    else:
        pass

    return {
        "export_dir": str(export_dir.resolve()),
        "model_type": spec.get("model_type"),
        "hidden_size": spec.get("hidden_size"),
        "vocab_size": spec.get("vocab_size"),
        "shard_count": len(shard_paths),
        "duplex_heads_tensor_count": heads_tensor_count,
        "talker_has_dots_core": talker_core_path.is_file(),
        "talker_core_tensor_count": talker_tensor_count,
        "talker_has_dots_base": (export_dir / "talker" / "dots_base").is_dir(),
        "talker_resolution_tier": spec.get("talker_resolution_tier"),
        "encoder_ready": (export_dir / "encoder").is_dir(),
        "voices_ready": (export_dir / "voices").is_dir(),
    }


def parse_cli_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export or verify an AmphionLive self-contained model directory."
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, default=None)
    parser.add_argument("--encoder-dir", type=Path, default=None)
    parser.add_argument("--contract", type=Path, default=None)
    parser.add_argument("--voices-dir", type=Path, default=None)
    parser.add_argument("--talker-from", type=Path, default=None)
    parser.add_argument("--dots-base", type=Path, default=None)
    parser.add_argument("--copy-assets", action="store_true")
    parser.add_argument("--skip-talker-merge", action="store_true")
    parser.add_argument("--talker-only", action="store_true")
    parser.add_argument("--verify", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parsed_arguments = parse_cli_arguments()
    if parsed_arguments.verify:
        summary = verify_export_directory(parsed_arguments.output)
        print(json.dumps(summary, indent=2))
    else:
        if parsed_arguments.checkpoint is None:
            raise ValueError("--checkpoint is required unless --verify is set")
        else:
            pass
        export_checkpoint(
            parsed_arguments.checkpoint,
            parsed_arguments.output,
            base_model_override=parsed_arguments.base_model,
            encoder_dir=parsed_arguments.encoder_dir,
            contract_path=parsed_arguments.contract,
            voices_dir=parsed_arguments.voices_dir,
            talker_donor_dir=parsed_arguments.talker_from,
            dots_base_override=parsed_arguments.dots_base,
            copy_assets=bool(parsed_arguments.copy_assets),
            skip_talker_merge=bool(parsed_arguments.skip_talker_merge),
            talker_only=bool(parsed_arguments.talker_only),
        )
        summary = verify_export_directory(parsed_arguments.output)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

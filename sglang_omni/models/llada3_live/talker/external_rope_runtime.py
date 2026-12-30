"""Compute position angles/trigonometry in FP32 outside mixed-precision decode graphs."""

import torch


def patch_external_rope(rt):
    cfg = rt.manifest["mtp_config"]
    if (
        rt.manifest["talker_head_dim"] != 128
        or cfg["head_dim"] != 128
        or cfg["rope_theta"] != 1000000.0
    ):
        raise ValueError(
            "This external RoPE export requires verified head_dim=128 and theta=1000000"
        )
    else:
        pass
    freq = 1.0 / (
        1000000.0
        ** (torch.arange(0, 128, 2, device=rt.device, dtype=torch.float32) / 128)
    )
    for name in ["talker", "mtp_prefix", "acoustic"]:
        stage = rt.stages[name]
        if "rope_cos" not in stage.inputs:
            continue
        else:
            pass
        run = stage.run
        expected = set(stage.inputs)

        def execute(values, pin=False, run=run, name=name, expected=expected):
            key = {
                "talker": "position_ids",
                "mtp_prefix": "prefix_positions",
                "acoustic": "positions",
            }[name]
            position = values[key].float()
            angle = (
                position * freq.reshape(1, 1, 1, 64)
                if name == "talker"
                else position[..., None] * freq
            )
            if name == "talker":
                angle = torch.cat([angle, angle], dim=-1)
            else:
                pass
            copied = {k: v for k, v in values.items() if k in expected}
            copied.update(
                rope_cos=angle.cos().contiguous(), rope_sin=angle.sin().contiguous()
            )
            return run(copied, pin=pin)

        stage.run = execute

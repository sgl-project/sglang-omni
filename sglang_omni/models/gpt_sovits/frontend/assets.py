# SPDX-License-Identifier: Apache-2.0
"""Exports every data file the text frontend loads into a converted checkpoint directory."""

from __future__ import annotations

from pathlib import Path

from sglang_omni.models.gpt_sovits.frontend.chinese_assets import export_chinese_assets
from sglang_omni.models.gpt_sovits.frontend.english_assets import export_english_assets


def export_frontend_assets(
    gpt_sovits_directory: Path, g2pw_directory: Path, output_directory: Path
) -> None:
    """Writes output_directory/g2pw and output_directory/frontend from the GPT_SoVITS source and G2PW directories."""
    export_chinese_assets(gpt_sovits_directory, g2pw_directory, output_directory)
    export_english_assets(gpt_sovits_directory, output_directory)

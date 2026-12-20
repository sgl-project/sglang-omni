# SPDX-License-Identifier: Apache-2.0
"""Convert a GPT-SoVITS release into one checkpoint directory of safetensors and JSON.

python -m sglang_omni.models.gpt_sovits.convert --gpt-sovits-directory <GPT_SoVITS> --text-to-semantic-checkpoint <s1v3.ckpt> --sovits-checkpoint <s2Gv2ProPlus.pth> --sovits-version v2ProPlus --g2pw-directory <g2pw-chinese> --output-directory <directory>; V5 adds --vocoder-checkpoint <vocoder.pth>.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from safetensors import SafetensorError
from safetensors.torch import load_file

from sglang_omni.models.gpt_sovits.encoders.convert import export_encoder_checkpoints
from sglang_omni.models.gpt_sovits.frontend.assets import export_frontend_assets
from sglang_omni.models.gpt_sovits.frontend.chinese import (
    PINYIN_TO_PHONES_FILE,
    POLYPHONIC_WORDS_FILE,
)
from sglang_omni.models.gpt_sovits.frontend.chinese_assets import G2PW_TABLE_FILES
from sglang_omni.models.gpt_sovits.frontend.english import (
    CMU_DICTIONARY_FILE,
    HOMOGRAPH_FILE,
    NAME_DICTIONARY_FILE,
    PART_OF_SPEECH_TAGGER_FILE,
    PHONEME_PREDICTOR_FILE,
    WORD_BIGRAM_FILE,
    WORD_UNIGRAM_FILE,
)
from sglang_omni.models.gpt_sovits.hf_config import ARCHITECTURE
from sglang_omni.models.gpt_sovits.sglang_model import (
    export_text_to_semantic_checkpoint,
)
from sglang_omni.models.gpt_sovits.sovits.config import (
    FLOW_MATCHING_VERSIONS,
    SOVITS_VERSIONS,
    SPEAKER_EMBEDDING_VERSIONS,
    SoVITSVersion,
)
from sglang_omni.models.gpt_sovits.sovits.convert import export_sovits_checkpoint
from sglang_omni.models.gpt_sovits.sovits_v5.convert import export_sovits_v5_checkpoint

REQUIRED_FILES = (
    "config.json",
    "model.safetensors",
    "sovits/config.json",
    "sovits/model.safetensors",
    "bert/config.json",
    "bert/tokenizer.json",
    "bert/model.safetensors",
    "hubert/config.json",
    "hubert/model.safetensors",
    "g2pw/config.json",
    "g2pw/tokenizer.json",
    "g2pw/model.safetensors",
    *(f"g2pw/{file_name}" for file_name in G2PW_TABLE_FILES),
    *(
        f"frontend/{file_name}"
        for file_name in (
            PINYIN_TO_PHONES_FILE,
            POLYPHONIC_WORDS_FILE,
            CMU_DICTIONARY_FILE,
            NAME_DICTIONARY_FILE,
            HOMOGRAPH_FILE,
            PART_OF_SPEECH_TAGGER_FILE,
            WORD_UNIGRAM_FILE,
            WORD_BIGRAM_FILE,
            PHONEME_PREDICTOR_FILE,
        )
    ),
)
SPEAKER_VERIFICATION_FILES = (
    "speaker_verification/config.json",
    "speaker_verification/model.safetensors",
)
VOCODER_FILES = ("vocoder/config.json", "vocoder/model.safetensors")
# note (XXXXRT666): loading these formats can run code, so a converted checkpoint holds none of them
PICKLE_SUFFIXES = frozenset({".bin", ".ckpt", ".pickle", ".pkl", ".pt", ".pth"})
LICENSE_TABLE = """| Part | Files | Source | License |
| --- | --- | --- | --- |
| GPT-SoVITS text-to-semantic model, SoVITS model, frontend tables | config.json, model.safetensors, sovits/, frontend/chinese_*.json, frontend/english_names.json | RVC-Boss/GPT-SoVITS | MIT |
| chinese-roberta-wwm-ext-large | bert/ | hfl/chinese-roberta-wwm-ext-large | Apache-2.0 |
| chinese-hubert-base | hubert/ | [TencentGameMate/chinese-hubert-base](https://huggingface.co/TencentGameMate/chinese-hubert-base) | MIT |
| G2PW polyphone model | g2pw/ | g2pW | Apache-2.0 |
| CMU Pronouncing Dictionary | frontend/english_cmudict.json | CMUdict, through GPT-SoVITS | BSD-style |
| g2p_en homographs and out-of-vocabulary predictor | frontend/english_homographs.json, frontend/english_phoneme_predictor.safetensors | g2p_en | Apache-2.0 |
| wordsegment word counts | frontend/english_word_unigrams.txt, frontend/english_word_bigrams.txt | wordsegment | Apache-2.0 |
| NLTK averaged perceptron tagger | frontend/english_part_of_speech_tagger.json | [NLTK averaged_perceptron_tagger_eng](https://github.com/nltk/nltk_data/blob/gh-pages/packages/taggers/averaged_perceptron_tagger_eng.xml) | MIT |
"""
SPEAKER_VERIFICATION_LICENSE_ROW = "| ERes2NetV2 speaker verification | speaker_verification/ | 3D-Speaker | Apache-2.0 |\n"
VOCODER_LICENSE_ROW = "| SoVITS V5 48 kHz vocoder | vocoder/ | RVC-Boss/GPT-SoVITS (lj1995/GPT-SoVITS gsv-v5-pretrained) | MIT |\n"


def version_files(version: SoVITSVersion) -> tuple[str, ...]:
    """Files only some SoVITS versions load: speaker verification for v2Pro and v2ProPlus, the vocoder for V5."""
    if version in SPEAKER_EMBEDDING_VERSIONS:
        return SPEAKER_VERIFICATION_FILES
    elif version in FLOW_MATCHING_VERSIONS:
        return VOCODER_FILES
    else:
        return ()


def validate_checkpoint_directory(
    checkpoint_directory: Path, version: SoVITSVersion
) -> None:
    """Raise ValueError unless every file the pipeline loads is present, every JSON parses and every safetensors file loads."""
    required_files = REQUIRED_FILES + version_files(version)
    missing_files = [
        file_name
        for file_name in required_files
        if not (checkpoint_directory / file_name).is_file()
    ]
    pickle_files = [
        str(path.relative_to(checkpoint_directory))
        for path in checkpoint_directory.rglob("*")
        if path.suffix in PICKLE_SUFFIXES
    ]
    if missing_files:
        raise ValueError(f"{checkpoint_directory} is missing {missing_files}")
    elif pickle_files:
        raise ValueError(f"{checkpoint_directory} holds pickle files {pickle_files}")
    else:
        pass
    for path in sorted(checkpoint_directory.rglob("*.json")):
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"{path} is not valid JSON: {error}") from error
    for path in sorted(checkpoint_directory.rglob("*.safetensors")):
        try:
            load_file(path)
        except SafetensorError as error:
            raise ValueError(f"{path} does not load: {error}") from error
    architectures = json.loads(
        (checkpoint_directory / "config.json").read_text(encoding="utf-8")
    )["architectures"]
    sovits_version = json.loads(
        (checkpoint_directory / "sovits/config.json").read_text(encoding="utf-8")
    )["version"]
    if architectures != [ARCHITECTURE]:
        raise ValueError(f"config.json names {architectures}, not [{ARCHITECTURE!r}]")
    elif sovits_version != version:
        raise ValueError(f"sovits/config.json is {sovits_version}, not {version}")
    else:
        pass


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Convert a GPT-SoVITS release into an sglang-omni checkpoint directory."
    )
    parser.add_argument(
        "--gpt-sovits-directory",
        type=Path,
        required=True,
        help="The GPT_SoVITS source directory, holding text/ and pretrained_models/.",
    )
    parser.add_argument(
        "--text-to-semantic-checkpoint",
        type=Path,
        required=True,
        help="The text-to-semantic model checkpoint (s1v3.ckpt).",
    )
    parser.add_argument("--sovits-checkpoint", type=Path, required=True)
    parser.add_argument("--sovits-version", choices=SOVITS_VERSIONS, required=True)
    parser.add_argument(
        "--vocoder-checkpoint",
        type=Path,
        default=None,
        help="The 48 kHz vocoder (vocoder.pth) that v5dev and v5turbo decode mels with; required for them and rejected for the v2 family.",
    )
    parser.add_argument(
        "--g2pw-directory",
        type=Path,
        required=True,
        help="The PyTorch G2PW directory (g2pw-chinese).",
    )
    parser.add_argument(
        "--pretrained-directory",
        type=Path,
        default=None,
        help="Holds chinese-roberta-wwm-ext-large, chinese-hubert-base and sv/; defaults to <gpt-sovits-directory>/pretrained_models.",
    )
    parser.add_argument("--output-directory", type=Path, required=True)
    arguments = parser.parse_args(argv)
    sovits_version: SoVITSVersion = arguments.sovits_version
    is_flow_matching = sovits_version in FLOW_MATCHING_VERSIONS
    if is_flow_matching and arguments.vocoder_checkpoint is None:
        parser.error(f"--sovits-version {sovits_version} needs --vocoder-checkpoint")
    elif not is_flow_matching and arguments.vocoder_checkpoint is not None:
        parser.error(
            f"--vocoder-checkpoint applies only to {', '.join(FLOW_MATCHING_VERSIONS)}"
        )
    else:
        pass
    pretrained_directory = (
        arguments.gpt_sovits_directory / "pretrained_models"
        if arguments.pretrained_directory is None
        else arguments.pretrained_directory
    )
    output_directory: Path = arguments.output_directory
    export_text_to_semantic_checkpoint(
        arguments.text_to_semantic_checkpoint, output_directory
    )
    if is_flow_matching:
        export_sovits_v5_checkpoint(
            arguments.sovits_checkpoint,
            arguments.vocoder_checkpoint,
            sovits_version,
            output_directory,
        )
        sources = [
            ("Text-to-semantic checkpoint", arguments.text_to_semantic_checkpoint),
            ("SoVITS checkpoint", arguments.sovits_checkpoint),
            ("Vocoder checkpoint", arguments.vocoder_checkpoint),
        ]
    else:
        export_sovits_checkpoint(
            arguments.sovits_checkpoint, sovits_version, output_directory
        )
        sources = [
            ("Text-to-semantic checkpoint", arguments.text_to_semantic_checkpoint),
            ("SoVITS checkpoint", arguments.sovits_checkpoint),
        ]
    export_encoder_checkpoints(pretrained_directory, sovits_version, output_directory)
    export_frontend_assets(
        arguments.gpt_sovits_directory, arguments.g2pw_directory, output_directory
    )
    validate_checkpoint_directory(output_directory, sovits_version)
    source_lines: list[str] = []
    for label, path in sources:
        with path.open("rb") as checkpoint_file:
            digest = hashlib.file_digest(checkpoint_file, "sha256").hexdigest()
        source_lines.append(f"- {label}: {path.name}, sha256 {digest}")
    if sovits_version in SPEAKER_EMBEDDING_VERSIONS:
        conversion_notes = "SoVITS weight norm is folded and its training-only posterior encoder dropped, BERT keeps its first 22 layers, and the speaker verification head is dropped"
        license_table = LICENSE_TABLE + SPEAKER_VERIFICATION_LICENSE_ROW
        pretrained_parts = "BERT, HuBERT and speaker verification"
    elif is_flow_matching:
        conversion_notes = "SoVITS and vocoder weight norm is folded, the SoVITS training-only layers are dropped, and BERT keeps its first 22 layers"
        license_table = LICENSE_TABLE + VOCODER_LICENSE_ROW
        pretrained_parts = "BERT and HuBERT"
    else:
        conversion_notes = "SoVITS weight norm is folded and its training-only posterior encoder dropped, and BERT keeps its first 22 layers"
        license_table = LICENSE_TABLE
        pretrained_parts = "BERT and HuBERT"
    readme_lines = [
        f"# GPT-SoVITS {sovits_version} for sglang-omni",
        "",
        f"Every weight is safetensors and every table JSON or text, written by python -m sglang_omni.models.gpt_sovits.convert. Weights keep their stored dtypes; {conversion_notes}.",
        "",
        "## Sources",
        "",
        *source_lines,
        f"- {pretrained_parts}: {pretrained_directory.name}/",
        f"- G2PW: {arguments.g2pw_directory.name}/",
        "",
        "## Licenses",
        "",
        license_table,
    ]
    (output_directory / "README.md").write_text(
        "\n".join(readme_lines), encoding="utf-8"
    )
    print(f"Wrote and validated {output_directory}")


if __name__ == "__main__":
    main()
else:
    pass

# SPDX-License-Identifier: Apache-2.0
"""Converts the English frontend data into checkpoint assets: dictionaries, tagger, word counts and predictor."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import pickle
import shutil
from pathlib import Path

import nltk
import numpy as np
import torch
from safetensors.torch import save_file

from sglang_omni.models.gpt_sovits.frontend.english import (
    CMU_DICTIONARY_FILE,
    HOMOGRAPH_FILE,
    NAME_DICTIONARY_FILE,
    PART_OF_SPEECH_TAGGER_FILE,
    PHONEME_PREDICTOR_FILE,
    WORD_BIGRAM_FILE,
    WORD_UNIGRAM_FILE,
    Homograph,
)
from sglang_omni.models.gpt_sovits.frontend.english_models import (
    OutOfVocabularyPredictor,
)

CMU_DICTIONARY_FIRST_ENTRY_LINE = 57
# note (XXXXRT666): abbreviations read letter by letter instead of by their dictionary entry.
SPELLED_ABBREVIATIONS = ("ae", "ai", "ar", "ios", "hud", "os")
HOMOGRAPH_CORRECTIONS = {
    "read": Homograph(
        tagged_pronunciation=["R", "IY1", "D"],
        other_pronunciation=["R", "EH1", "D"],
        part_of_speech="VBP",
    ),
    "complex": Homograph(
        tagged_pronunciation=["K", "AH0", "M", "P", "L", "EH1", "K", "S"],
        other_pronunciation=["K", "AA1", "M", "P", "L", "EH0", "K", "S"],
        part_of_speech="JJ",
    ),
}
TAGGER_RESOURCE = (
    "taggers/averaged_perceptron_tagger_eng/averaged_perceptron_tagger_eng"
)
TAGGER_RESOURCE_PARTS = {
    "feature_weights": "weights",
    "tag_dictionary": "tagdict",
    "tags": "classes",
}
PREDICTOR_SOURCE_NAMES = {
    "grapheme_embedding.weight": "enc_emb",
    "encoder.weight_ih_l0": "enc_w_ih",
    "encoder.weight_hh_l0": "enc_w_hh",
    "encoder.bias_ih_l0": "enc_b_ih",
    "encoder.bias_hh_l0": "enc_b_hh",
    "phoneme_embedding.weight": "dec_emb",
    "decoder.weight_ih": "dec_w_ih",
    "decoder.weight_hh": "dec_w_hh",
    "decoder.bias_ih": "dec_b_ih",
    "decoder.bias_hh": "dec_b_hh",
    "classifier.weight": "fc_w",
    "classifier.bias": "fc_b",
}


def installed_package_directory(package_name: str) -> Path:
    """Directory of an installed package, located without importing it."""
    package_spec = importlib.util.find_spec(package_name)
    if package_spec is None or package_spec.origin is None:
        raise FileNotFoundError(
            f"Install {package_name} to export the English frontend assets"
        )
    else:
        return Path(package_spec.origin).parent


def export_english_assets(gpt_sovits_directory: Path, output_directory: Path) -> None:
    """Writes the English frontend assets under output_directory/frontend.

    gpt_sovits_directory is the GPT_SoVITS source directory holding text/; g2p_en, wordsegment and the nltk averaged_perceptron_tagger_eng data must be installed.
    """
    text_directory = gpt_sovits_directory / "text"
    g2p_package_directory = installed_package_directory("g2p_en")
    word_segment_package_directory = installed_package_directory("wordsegment")
    frontend_directory = output_directory / "frontend"
    frontend_directory.mkdir(parents=True, exist_ok=True)

    pronunciations: dict[str, list[str]] = {}
    with (text_directory / "cmudict.rep").open(encoding="utf-8") as dictionary_file:
        for line_number, line in enumerate(dictionary_file, start=1):
            if line_number >= CMU_DICTIONARY_FIRST_ENTRY_LINE:
                word, pronunciation = line.strip().split("  ")[:2]
                pronunciations[word.lower()] = pronunciation.split(" ")
            else:
                pass
    with (text_directory / "cmudict-fast.rep").open(
        encoding="utf-8"
    ) as dictionary_file:
        for line in dictionary_file:
            word, *pronunciation = line.strip().split(" ")
            pronunciations.setdefault(word.lower(), pronunciation)
    with (text_directory / "engdict-hot.rep").open(encoding="utf-8") as dictionary_file:
        for line in dictionary_file:
            word, *pronunciation = line.strip().split(" ")
            pronunciations[word.lower()] = pronunciation
    for word in SPELLED_ABBREVIATIONS:
        pronunciations.pop(word)
    (frontend_directory / CMU_DICTIONARY_FILE).write_text(
        json.dumps(pronunciations, separators=(",", ":")), encoding="utf-8"
    )

    with (text_directory / "namedict_cache.pickle").open("rb") as name_file:
        name_pronunciations: dict[str, list[list[str]]] = pickle.load(name_file)
    (frontend_directory / NAME_DICTIONARY_FILE).write_text(
        json.dumps(
            {word: variants[0] for word, variants in name_pronunciations.items()},
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )

    homographs: dict[str, Homograph] = {}
    homograph_text = (g2p_package_directory / "homographs.en").read_text(
        encoding="utf-8"
    )
    for line in homograph_text.splitlines():
        if line.startswith("#"):
            pass
        else:
            word, tagged_pronunciation, other_pronunciation, part_of_speech = (
                line.strip().split("|")
            )
            homographs[word.lower()] = Homograph(
                tagged_pronunciation=tagged_pronunciation.split(),
                other_pronunciation=other_pronunciation.split(),
                part_of_speech=part_of_speech,
            )
    homographs.update(HOMOGRAPH_CORRECTIONS)
    (frontend_directory / HOMOGRAPH_FILE).write_text(
        json.dumps(
            {word: dataclasses.asdict(entry) for word, entry in homographs.items()},
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )

    tagger_model: dict[
        str, dict[str, dict[str, float]] | dict[str, str] | list[str]
    ] = {}
    for field_name, resource_suffix in TAGGER_RESOURCE_PARTS.items():
        with nltk.data.find(
            f"{TAGGER_RESOURCE}.{resource_suffix}.json"
        ).open() as part_file:
            tagger_model[field_name] = json.load(part_file)
    (frontend_directory / PART_OF_SPEECH_TAGGER_FILE).write_text(
        json.dumps(tagger_model, separators=(",", ":")), encoding="utf-8"
    )

    shutil.copyfile(
        word_segment_package_directory / "unigrams.txt",
        frontend_directory / WORD_UNIGRAM_FILE,
    )
    shutil.copyfile(
        word_segment_package_directory / "bigrams.txt",
        frontend_directory / WORD_BIGRAM_FILE,
    )

    predictor_checkpoint = np.load(g2p_package_directory / "checkpoint20.npz")
    predictor = OutOfVocabularyPredictor()
    predictor.load_state_dict(
        {
            name: torch.from_numpy(predictor_checkpoint[source_name])
            for name, source_name in PREDICTOR_SOURCE_NAMES.items()
        }
    )
    save_file(predictor.state_dict(), frontend_directory / PHONEME_PREDICTOR_FILE)

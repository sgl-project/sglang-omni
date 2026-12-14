# SPDX-License-Identifier: Apache-2.0 AND MIT
# Portions derived from https://github.com/step-out/C3 (Copyright (c) 2025-2026 C3 Benchmark Authors, MIT License; see benchmarks/licenses/LICENSE.c3).
"""Dataset registry, pinned SHA256SUMS verification, and downloader for the C3 benchmark."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from huggingface_hub import snapshot_download
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    ValidationError,
)

logger = logging.getLogger(__name__)

C3_DATASET_ID = "ChengqianMa/C3"
C3_DATASET_REVISION = "451b53144ab4276a6a020609c16e324bf91e8410"
C3_MINI_INSTANCES_PER_SUBTASK = 2
C3_SHA256SUMS_DIGEST = (
    "e46f1861760bd0c70c0a8d5204493b302e1b4ba33eeddbe9840097a3b5db51f3"
)

C3Language = Literal["en", "zh"]
C3LanguageSelection = Literal["all", "en", "zh"]
C3Phenomenon = Literal[
    "phonological", "semantic", "omission", "coreference", "multi-turn"
]
C3SubtaskName = Literal[
    "coreference_detection",
    "coreference_resolution",
    "multiturn",
    "omission_completion",
    "omission_detection",
    "phonological_generation",
    "phonological_generation_heteronym",
    "phonological_generation_pause",
    "phonological_generation_tone",
    "phonological_heterograph",
    "phonological_heteronym",
    "phonological_intonation",
    "phonological_pause",
    "phonological_stress",
    "phonological_tone",
    "semantic",
    "semantic_lexical",
    "semantic_syntactic",
]
C3JudgeTemplateId = Literal[
    "ambiguity_phonological",
    "ambiguity_phonological_heterograph",
    "ambiguity_phonological_intonation",
    "ambiguity_phonological_pause",
    "ambiguity_phonological_stress",
    "ambiguity_semantic",
    "ambiguity_semantic_lexical",
    "ambiguity_semantic_syntactic",
    "context_dependency_coreference_detection",
    "context_dependency_coreference_resolution",
    "context_dependency_multi_turn",
    "context_dependency_omission_completion",
    "context_dependency_omission_detection",
]
C3EvaluationScope = Literal["auto", "single_turn", "full", "subset"]
C3OutputModality = Literal["text", "audio"]
C3VerificationScope = Literal["metadata_and_selected_audio_sha256", "metadata_only"]

C3_LANGUAGES: tuple[C3Language, C3Language] = ("en", "zh")
C3_PHENOMENA: tuple[C3Phenomenon, ...] = (
    "phonological",
    "semantic",
    "omission",
    "coreference",
    "multi-turn",
)
SAFE_SUBTASK_ID_RE = re.compile(r"^[a-z0-9_]+/[a-z0-9_]+/[0-9]+$")
NonBlankReferenceText = Annotated[str, StringConstraints(pattern=r"(?s).*\S.*")]

C3_METADATA_SHA256: dict[str, str] = {
    "chinese/text/ambiguity/phonological/generation/heteronym.json": "b912c1718fcf3b9ef0cd2b6e98b60d0df4bd1a3e69e8d84b51b201afac637cdb",
    "chinese/text/ambiguity/phonological/generation/pause.json": "30b05f1ab0077dd8eff70cb2aaacb4594a5db832d097ce35f64d66d91262525f",
    "chinese/text/ambiguity/phonological/generation/tone.json": "add83c85b69457df52b61f913b80243873f3d7c9564a222947926e4a289bc39a",
    "chinese/text/ambiguity/phonological/heterograph.json": "fdcebce11b21cd3c11c1da6d3f6f917fc61078cd23ef212c0e06e27c51afc549",
    "chinese/text/ambiguity/phonological/heteronym.json": "c360e0ac8b77a45ecfcc05afcf64bf592470a72adfb5fd2652f55c5c11fc1611",
    "chinese/text/ambiguity/phonological/pause.json": "574da8650b8d99b2d158c86f65f9f27910ddaec64df9cd8c3c8e818f56be17b8",
    "chinese/text/ambiguity/phonological/tone.json": "f56521b320c2584c5d316a9766ed86512fbce53cd92293be010d899039992747",
    "chinese/text/ambiguity/semantic.json": "dd9238ccb224790976a73d2cd516b6f445f28ceb6b8e6bb456a1ad243941c6fa",
    "chinese/text/context-dependency/coreference.json": "2b1a4ba588440b3fb0b027c993dc02967fe7daccccd713af95404eac8418e680",
    "chinese/text/context-dependency/multi-turn.json": "fbdd7591e730a122a4f6b8509acfd7b1cb54e59219e62b2bb2266fc46993e870",
    "chinese/text/context-dependency/omission.json": "5ac19d38b28f1edaba8edfbac92bb070b833d11f1ce3e358750dc32c6b8e07ed",
    "english/text/ambiguity/phonological/generation.json": "c35c26117687936c229a0dcda316a8ce9643dc7dfb0b73da18f6628fb172d0af",
    "english/text/ambiguity/phonological/heterograph.json": "f3680a7e5a4558d020838aa85817eb941395f3c9b89bd80fe1eb15fa38814b70",
    "english/text/ambiguity/phonological/intonation.json": "6b44da7ce979a97e6732e3209c45438de8becb10aad995aaa27274159dd08c8f",
    "english/text/ambiguity/phonological/pause.json": "a5ce9015d5e8866ba52993ace7943c038586798847b203aa7438028667c7a91d",
    "english/text/ambiguity/phonological/stress.json": "6b6f17a9d578c9bf7c56e68cac4325c523b0d22c3920472e1d43be3b954a9b83",
    "english/text/ambiguity/semantic/lexical.json": "e8db2974d62539c89a23f67287b35a89e8c302273c154954a8941a160fa3b26c",
    "english/text/ambiguity/semantic/syntactic.json": "b07f3e93a252c528c458f752b562666de25494679a86a44c66505ae065c833f3",
    "english/text/context-dependency/coreference.json": "0e61847af8ce9d6f02438e96fe7e33f0e1c69a6c7d3aef06f9a9a7d10bd25708",
    "english/text/context-dependency/multi-turn.json": "6b210154ffd12541bf0e2a6421e7ee1ef47a6faf9330cd180aab0b67da0c9008",
    "english/text/context-dependency/omission.json": "d9cb9a2516b2bbc8e151b192e5c7b0151b164c09cde6aab6b31bc10a3f7b603f",
}


@dataclass(frozen=True, kw_only=True)
class C3SubtaskSpec:
    language: C3Language
    phenomenon: C3Phenomenon
    subtask: C3SubtaskName
    category_path: str
    reference_json_relative_path: str
    speech_directory_relative_path: str
    judge_template_id: C3JudgeTemplateId | None
    expected_instance_count: int
    is_multiturn: bool = False
    requires_human_audio_annotation: bool = False


PHENOMENA_BY_NAME: dict[str, C3Phenomenon] = {name: name for name in C3_PHENOMENA}
SUBTASK_NAMES_BY_TEXT: dict[str, C3SubtaskName] = {
    "coreference_detection": "coreference_detection",
    "coreference_resolution": "coreference_resolution",
    "multiturn": "multiturn",
    "omission_completion": "omission_completion",
    "omission_detection": "omission_detection",
    "phonological_generation": "phonological_generation",
    "phonological_generation_heteronym": "phonological_generation_heteronym",
    "phonological_generation_pause": "phonological_generation_pause",
    "phonological_generation_tone": "phonological_generation_tone",
    "phonological_heterograph": "phonological_heterograph",
    "phonological_heteronym": "phonological_heteronym",
    "phonological_intonation": "phonological_intonation",
    "phonological_pause": "phonological_pause",
    "phonological_stress": "phonological_stress",
    "phonological_tone": "phonological_tone",
    "semantic": "semantic",
    "semantic_lexical": "semantic_lexical",
    "semantic_syntactic": "semantic_syntactic",
}
JUDGE_TEMPLATE_IDS_BY_TEXT: dict[str, C3JudgeTemplateId] = {
    "ambiguity_phonological": "ambiguity_phonological",
    "ambiguity_phonological_heterograph": "ambiguity_phonological_heterograph",
    "ambiguity_phonological_intonation": "ambiguity_phonological_intonation",
    "ambiguity_phonological_pause": "ambiguity_phonological_pause",
    "ambiguity_phonological_stress": "ambiguity_phonological_stress",
    "ambiguity_semantic": "ambiguity_semantic",
    "ambiguity_semantic_lexical": "ambiguity_semantic_lexical",
    "ambiguity_semantic_syntactic": "ambiguity_semantic_syntactic",
    "context_dependency_coreference_detection": "context_dependency_coreference_detection",
    "context_dependency_coreference_resolution": "context_dependency_coreference_resolution",
    "context_dependency_multi_turn": "context_dependency_multi_turn",
    "context_dependency_omission_completion": "context_dependency_omission_completion",
    "context_dependency_omission_detection": "context_dependency_omission_detection",
}

COMPACT_SUBTASK_LINES: tuple[str, ...] = (
    "en|phonological|phonological_heterograph|/ambiguity/phonological/heterograph|english/text/ambiguity/phonological/heterograph.json|english/speech/ambiguity/phonological/heterograph|ambiguity_phonological_heterograph|5|0|0",
    "en|phonological|phonological_pause|/ambiguity/phonological/pause|english/text/ambiguity/phonological/pause.json|english/speech/ambiguity/phonological/pause|ambiguity_phonological_pause|2|0|0",
    "en|phonological|phonological_stress|/ambiguity/phonological/stress|english/text/ambiguity/phonological/stress.json|english/speech/ambiguity/phonological/stress|ambiguity_phonological_stress|6|0|0",
    "en|phonological|phonological_intonation|/ambiguity/phonological/intonation|english/text/ambiguity/phonological/intonation.json|english/speech/ambiguity/phonological/intonation|ambiguity_phonological_intonation|4|0|0",
    "en|semantic|semantic_lexical|/ambiguity/semantic/lexical|english/text/ambiguity/semantic/lexical.json|english/speech/ambiguity/semantic/lexical|ambiguity_semantic_lexical|13|0|0",
    "en|semantic|semantic_syntactic|/ambiguity/semantic/syntactic|english/text/ambiguity/semantic/syntactic.json|english/speech/ambiguity/semantic/syntactic|ambiguity_semantic_syntactic|38|0|0",
    "en|omission|omission_detection|/context-dependency/omission-detection|english/text/context-dependency/omission.json|english/speech/context-dependency/omission-detection|context_dependency_omission_detection|51|0|0",
    "en|omission|omission_completion|/context-dependency/omission-completion|english/text/context-dependency/omission.json|english/speech/context-dependency/omission-completion|context_dependency_omission_completion|51|0|0",
    "en|coreference|coreference_detection|/context-dependency/coreference-detection|english/text/context-dependency/coreference.json|english/speech/context-dependency/coreference-detection|context_dependency_coreference_detection|270|0|0",
    "en|coreference|coreference_resolution|/context-dependency/coreference-resolution|english/text/context-dependency/coreference.json|english/speech/context-dependency/coreference-resolution|context_dependency_coreference_resolution|270|0|0",
    "en|multi-turn|multiturn|/context-dependency/multi-turn|english/text/context-dependency/multi-turn.json|english/speech/context-dependency/multi-turn|context_dependency_multi_turn|34|1|0",
    "zh|phonological|phonological_pause|/ambiguity/phonological/pause|chinese/text/ambiguity/phonological/pause.json|chinese/speech/ambiguity/phonological/pause|ambiguity_phonological|5|0|0",
    "zh|phonological|phonological_heteronym|/ambiguity/phonological/heteronym|chinese/text/ambiguity/phonological/heteronym.json|chinese/speech/ambiguity/phonological/heteronym|ambiguity_phonological|2|0|0",
    "zh|phonological|phonological_heterograph|/ambiguity/phonological/heterograph|chinese/text/ambiguity/phonological/heterograph.json|chinese/speech/ambiguity/phonological/heterograph|ambiguity_phonological|3|0|0",
    "zh|phonological|phonological_tone|/ambiguity/phonological/tone|chinese/text/ambiguity/phonological/tone.json|chinese/speech/ambiguity/phonological/tone|ambiguity_phonological|5|0|0",
    "zh|semantic|semantic|/ambiguity/semantic|chinese/text/ambiguity/semantic.json|chinese/speech/ambiguity/semantic|ambiguity_semantic|118|0|0",
    "zh|omission|omission_detection|/context-dependency/omission-detection|chinese/text/context-dependency/omission.json|chinese/speech/context-dependency/omission-detection|context_dependency_omission_detection|35|0|0",
    "zh|omission|omission_completion|/context-dependency/omission-completion|chinese/text/context-dependency/omission.json|chinese/speech/context-dependency/omission-completion|context_dependency_omission_completion|35|0|0",
    "zh|coreference|coreference_detection|/context-dependency/coreference-detection|chinese/text/context-dependency/coreference.json|chinese/speech/context-dependency/coreference-detection|context_dependency_coreference_detection|30|0|0",
    "zh|coreference|coreference_resolution|/context-dependency/coreference-resolution|chinese/text/context-dependency/coreference.json|chinese/speech/context-dependency/coreference-resolution|context_dependency_coreference_resolution|30|0|0",
    "zh|multi-turn|multiturn|/context-dependency/multi-turn|chinese/text/context-dependency/multi-turn.json|chinese/speech/context-dependency/multi-turn|context_dependency_multi_turn|38|1|0",
    "en|phonological|phonological_generation|/ambiguity/phonological/generation|english/text/ambiguity/phonological/generation.json|english/speech/ambiguity/phonological/generation||12|0|1",
    "zh|phonological|phonological_generation_pause|/ambiguity/phonological/generation/pause|chinese/text/ambiguity/phonological/generation/pause.json|chinese/speech/ambiguity/phonological/generation/pause||10|0|1",
    "zh|phonological|phonological_generation_heteronym|/ambiguity/phonological/generation/heteronym|chinese/text/ambiguity/phonological/generation/heteronym.json|chinese/speech/ambiguity/phonological/generation/heteronym||4|0|1",
    "zh|phonological|phonological_generation_tone|/ambiguity/phonological/generation/tone|chinese/text/ambiguity/phonological/generation/tone.json|chinese/speech/ambiguity/phonological/generation/tone||8|0|1",
)

C3_SUBTASK_SPECS: tuple[C3SubtaskSpec, ...] = tuple(
    C3SubtaskSpec(
        language=("en" if cols[0] == "en" else "zh"),
        phenomenon=PHENOMENA_BY_NAME[cols[1]],
        subtask=SUBTASK_NAMES_BY_TEXT[cols[2]],
        category_path=cols[3],
        reference_json_relative_path=cols[4],
        speech_directory_relative_path=cols[5],
        judge_template_id=JUDGE_TEMPLATE_IDS_BY_TEXT[cols[6]] if cols[6] else None,
        expected_instance_count=int(cols[7]),
        is_multiturn=(cols[8] == "1"),
        requires_human_audio_annotation=(cols[9] == "1"),
    )
    for raw_line in COMPACT_SUBTASK_LINES
    for cols in (raw_line.split("|"),)
)
C3_AUTOMATED_SUBTASK_SPECS: tuple[C3SubtaskSpec, ...] = tuple(
    spec for spec in C3_SUBTASK_SPECS if not spec.requires_human_audio_annotation
)


class C3FrozenSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class C3EnglishExplanationReference(C3FrozenSchema):
    content: NonBlankReferenceText
    notation: NonBlankReferenceText


class C3EnglishHeterographReference(C3FrozenSchema):
    content: NonBlankReferenceText
    problem: NonBlankReferenceText
    notation: NonBlankReferenceText


class C3SyntacticNotationBlock(C3FrozenSchema):
    ambiguity: NonBlankReferenceText
    interpretations: tuple[NonBlankReferenceText, ...] = Field(min_length=1)


class C3EnglishSyntacticReference(C3FrozenSchema):
    content: NonBlankReferenceText
    notation: C3SyntacticNotationBlock


class C3EnglishCoreferenceReference(C3FrozenSchema):
    content: NonBlankReferenceText
    problem: NonBlankReferenceText
    answer: NonBlankReferenceText


class C3EnglishMultiturnReference(C3FrozenSchema):
    turns: tuple[NonBlankReferenceText, ...] = Field(min_length=2)


class C3ChineseAmbiguityReference(C3FrozenSchema):
    content: NonBlankReferenceText
    annotation: NonBlankReferenceText
    answer: str | None = None


class C3ChineseContextReference(C3FrozenSchema):
    history: tuple[NonBlankReferenceText, ...] = Field(min_length=1)
    omission_complete: str | None = None
    coreference_complete: str | None = None


class C3ChineseMultiturnReference(C3FrozenSchema):
    history: tuple[NonBlankReferenceText, ...] = Field(min_length=1)
    question: NonBlankReferenceText


C3ReferenceRecord = (
    C3EnglishExplanationReference
    | C3EnglishHeterographReference
    | C3EnglishSyntacticReference
    | C3EnglishCoreferenceReference
    | C3EnglishMultiturnReference
    | C3ChineseAmbiguityReference
    | C3ChineseContextReference
    | C3ChineseMultiturnReference
)


@dataclass(frozen=True, kw_only=True)
class C3InstanceRecord:
    instance_id: str
    language: C3Language
    phenomenon: C3Phenomenon
    subtask: C3SubtaskName
    category_path: str
    source_index: int
    audio_relative_paths: tuple[str, ...]
    user_turn_texts: tuple[str, ...]
    reference_record: C3ReferenceRecord
    judge_template_id: C3JudgeTemplateId | None
    is_multiturn: bool
    requires_human_audio_annotation: bool


@dataclass(frozen=True, kw_only=True)
class C3DatasetIdentitySummary:
    expected_huggingface_revision: str
    verification_scope: C3VerificationScope
    metadata_sha256: dict[str, str]
    sha256sums_verified: bool
    selected_audio_sha256_verified: bool
    metadata_matches_expected_revision: bool
    dataset_matches_expected_revision: bool


@dataclass(frozen=True, kw_only=True)
class C3LoadedDatasetSnapshot:
    instances: list[C3InstanceRecord]
    identity: C3DatasetIdentitySummary


def validate_c3_instance_id(instance_id: str) -> str:
    if (
        not isinstance(instance_id, str)
        or SAFE_SUBTASK_ID_RE.fullmatch(instance_id) is None
    ):
        raise ValueError(f"Unsafe C3 instance_id: {instance_id!r}")
    else:
        return instance_id


def select_c3_subtask_specs(
    *,
    language: C3LanguageSelection = "all",
    include_human_generation: bool = False,
    include_multiturn: bool = True,
    subtask_filter: tuple[str, ...] | None = None,
) -> list[C3SubtaskSpec]:
    """Select C3 subtasks while validating every supplied filter token."""
    allowed_languages = C3_LANGUAGES if language == "all" else (language,)
    by_qualified = {
        f"{spec.language}/{spec.subtask}": spec for spec in C3_SUBTASK_SPECS
    }
    by_unqualified: dict[str, list[C3SubtaskSpec]] = {}
    for spec in C3_SUBTASK_SPECS:
        by_unqualified.setdefault(spec.subtask, []).append(spec)

    if subtask_filter is not None:
        if not subtask_filter:
            raise ValueError("--subtasks must not be empty when specified")
        else:
            pass
        for token in subtask_filter:
            if "/" in token:
                matched = by_qualified.get(token)
                if matched is None:
                    raise ValueError(f"Unknown C3 subtask {token!r}")
                elif matched.language not in allowed_languages:
                    raise ValueError(
                        f"Subtask {token!r} conflicts with --language {language!r}"
                    )
                elif matched.is_multiturn and not include_multiturn:
                    raise ValueError(
                        f"Multi-turn subtask {token!r} conflicts with single-turn scope"
                    )
                elif (
                    matched.requires_human_audio_annotation
                    and not include_human_generation
                ):
                    raise ValueError(
                        f"Human-scored generation subtask {token!r} is excluded under automated scope"
                    )
                else:
                    pass
            elif token not in by_unqualified:
                raise ValueError(f"Unknown C3 subtask {token!r}")
            elif not any(
                spec.language in allowed_languages
                and (include_multiturn or not spec.is_multiturn)
                and (
                    include_human_generation or not spec.requires_human_audio_annotation
                )
                for spec in by_unqualified[token]
            ):
                raise ValueError(
                    f"Subtask {token!r} has no eligible splits under language={language!r}"
                )
            else:
                pass
    else:
        pass

    filter_set = set(subtask_filter) if subtask_filter is not None else None
    selected = [
        spec
        for spec in C3_SUBTASK_SPECS
        if spec.language in allowed_languages
        and (include_human_generation or not spec.requires_human_audio_annotation)
        and (include_multiturn or not spec.is_multiturn)
        and (
            filter_set is None
            or f"{spec.language}/{spec.subtask}" in filter_set
            or spec.subtask in filter_set
        )
    ]
    if not selected:
        raise ValueError("No C3 subtasks matched the requested selection")
    else:
        return selected


def parse_reference_record_for_spec(
    subtask_spec: C3SubtaskSpec, raw_record: JsonValue, source_index: int
) -> tuple[tuple[str, ...], C3ReferenceRecord]:
    location = f"{subtask_spec.reference_json_relative_path}[{source_index}]"
    try:
        if subtask_spec.is_multiturn and subtask_spec.language == "en":
            if not isinstance(raw_record, list):
                raise ValueError(f"{location} must be a JSON list of user turns")
            else:
                en_multi = C3EnglishMultiturnReference.model_validate(
                    {"turns": tuple(raw_record)}
                )
                return en_multi.turns, en_multi
        elif not isinstance(raw_record, dict):
            raise ValueError(f"{location} must be a JSON object")
        elif subtask_spec.is_multiturn and subtask_spec.language == "zh":
            zh_multi = C3ChineseMultiturnReference.model_validate(
                {
                    "history": (
                        tuple(raw_record["history"])
                        if isinstance(raw_record.get("history"), list)
                        else raw_record.get("history")
                    ),
                    "question": raw_record.get("question"),
                }
            )
            return (*zh_multi.history, zh_multi.question), zh_multi
        elif subtask_spec.language == "en":
            if subtask_spec.subtask == "phonological_heterograph":
                en_het = C3EnglishHeterographReference.model_validate(raw_record)
                return (en_het.content,), en_het
            elif subtask_spec.subtask == "semantic_syntactic":
                notation = raw_record.get("notation")
                normalized = dict(raw_record)
                if isinstance(notation, dict) and isinstance(
                    notation.get("interpretations"), list
                ):
                    normalized["notation"] = {
                        **notation,
                        "interpretations": tuple(notation["interpretations"]),
                    }
                else:
                    pass
                en_syn = C3EnglishSyntacticReference.model_validate(normalized)
                return (en_syn.content,), en_syn
            elif subtask_spec.phenomenon == "coreference":
                en_coref = C3EnglishCoreferenceReference.model_validate(raw_record)
                return (en_coref.content,), en_coref
            else:
                en_exp = C3EnglishExplanationReference.model_validate(raw_record)
                return (en_exp.content,), en_exp
        elif subtask_spec.phenomenon in ("omission", "coreference"):
            normalized = dict(raw_record)
            if isinstance(raw_record.get("history"), list):
                normalized["history"] = tuple(raw_record["history"])
            else:
                pass
            zh_ctx = C3ChineseContextReference.model_validate(normalized)
            if (
                subtask_spec.subtask == "omission_completion"
                and not (zh_ctx.omission_complete or "").strip()
            ):
                raise ValueError(f"{location} missing non-empty omission_complete")
            elif (
                subtask_spec.subtask == "coreference_resolution"
                and not (zh_ctx.coreference_complete or "").strip()
            ):
                raise ValueError(f"{location} missing non-empty coreference_complete")
            else:
                return ("\n".join(zh_ctx.history),), zh_ctx
        else:
            zh_amb = C3ChineseAmbiguityReference.model_validate(raw_record)
            return (zh_amb.content,), zh_amb
    except ValidationError as validation_error:
        raise ValueError(f"Invalid record at {location}: {validation_error}") from None


def load_and_verify_c3_snapshot(
    dataset_root: Path,
    *,
    subtask_specs: list[C3SubtaskSpec] | None = None,
    mini: bool = False,
    max_samples_per_subtask: int | None = None,
    strict_counts: bool = True,
) -> C3LoadedDatasetSnapshot:
    """Load C3 metadata and verify SHA256SUMS digests against the pinned Hugging Face revision."""
    resolved_root = dataset_root.expanduser().resolve()
    if not resolved_root.is_dir():
        raise FileNotFoundError(f"C3 dataset directory not found: {resolved_root}")
    else:
        pass
    selected_specs = (
        subtask_specs if subtask_specs is not None else list(C3_AUTOMATED_SUBTASK_SPECS)
    )
    if mini and max_samples_per_subtask is not None:
        max_per_subtask: int | None = min(
            C3_MINI_INSTANCES_PER_SUBTASK, max_samples_per_subtask
        )
    elif mini:
        max_per_subtask = C3_MINI_INSTANCES_PER_SUBTASK
    else:
        max_per_subtask = max_samples_per_subtask

    observed_json_hashes: dict[str, str] = {}
    json_cache: dict[str, list[JsonValue]] = {}
    all_json_matched = True
    for spec in selected_specs:
        rel_json = spec.reference_json_relative_path
        if rel_json not in json_cache:
            json_path = (resolved_root / rel_json).resolve()
            if not json_path.is_relative_to(resolved_root) or not json_path.is_file():
                raise FileNotFoundError(f"Missing C3 metadata file: {json_path}")
            else:
                json_bytes = json_path.read_bytes()
            digest = hashlib.sha256(json_bytes).hexdigest()
            observed_json_hashes[rel_json] = digest
            if C3_METADATA_SHA256.get(rel_json) != digest:
                all_json_matched = False
            else:
                pass
            parsed_json = json.loads(json_bytes.decode("utf-8"))
            if not isinstance(parsed_json, list) or not parsed_json:
                raise ValueError(f"Expected non-empty JSON list in {rel_json}")
            else:
                json_cache[rel_json] = parsed_json
        else:
            pass

    pinned_sums: dict[str, str] | None = None
    sums_path = resolved_root / "SHA256SUMS"
    if sums_path.is_file():
        sums_bytes = sums_path.read_bytes()
        if hashlib.sha256(sums_bytes).hexdigest() == C3_SHA256SUMS_DIGEST:
            parsed_sums: dict[str, str] = {}
            valid_sums = True
            for raw_line in sums_bytes.decode("utf-8").splitlines():
                if not raw_line.strip():
                    continue
                else:
                    digest_part, separator, path_part = raw_line.partition("  ")
                    if not separator or len(digest_part) != 64 or not path_part:
                        valid_sums = False
                        break
                    else:
                        parsed_sums[path_part] = digest_part
            if valid_sums:
                pinned_sums = parsed_sums
            else:
                pass
        else:
            pass
    else:
        pass

    instances: list[C3InstanceRecord] = []
    audio_hashes_matched = pinned_sums is not None
    for spec in selected_specs:
        json_records = json_cache[spec.reference_json_relative_path]
        if strict_counts and len(json_records) != spec.expected_instance_count:
            raise ValueError(
                f"{spec.reference_json_relative_path} has {len(json_records)} records, "
                f"expected {spec.expected_instance_count}"
            )
        else:
            pass
        count = (
            min(len(json_records), max_per_subtask)
            if max_per_subtask is not None
            else len(json_records)
        )
        for source_index in range(count):
            user_turns, reference_record = parse_reference_record_for_spec(
                spec, json_records[source_index], source_index
            )
            audio_paths = (
                [
                    f"{spec.speech_directory_relative_path}/{source_index}/{i}.mp3"
                    for i in range(len(user_turns))
                ]
                if spec.is_multiturn
                else [f"{spec.speech_directory_relative_path}/{source_index}.mp3"]
            )
            for rel_audio in audio_paths:
                audio_path = (resolved_root / rel_audio).resolve()
                if (
                    not audio_path.is_relative_to(resolved_root)
                    or not audio_path.is_file()
                ):
                    raise FileNotFoundError(
                        f"Missing C3 dataset audio file: {audio_path}"
                    )
                elif pinned_sums is not None and audio_hashes_matched:
                    if hashlib.sha256(
                        audio_path.read_bytes()
                    ).hexdigest() != pinned_sums.get(rel_audio):
                        audio_hashes_matched = False
                    else:
                        pass
                else:
                    pass
            instances.append(
                C3InstanceRecord(
                    instance_id=validate_c3_instance_id(
                        f"{spec.language}/{spec.subtask}/{source_index}"
                    ),
                    language=spec.language,
                    phenomenon=spec.phenomenon,
                    subtask=spec.subtask,
                    category_path=spec.category_path,
                    source_index=source_index,
                    audio_relative_paths=tuple(audio_paths),
                    user_turn_texts=user_turns,
                    reference_record=reference_record,
                    judge_template_id=spec.judge_template_id,
                    is_multiturn=spec.is_multiturn,
                    requires_human_audio_annotation=spec.requires_human_audio_annotation,
                )
            )

    fully_verified = all_json_matched and audio_hashes_matched
    return C3LoadedDatasetSnapshot(
        instances=instances,
        identity=C3DatasetIdentitySummary(
            expected_huggingface_revision=C3_DATASET_REVISION,
            verification_scope=(
                "metadata_and_selected_audio_sha256"
                if audio_hashes_matched
                else "metadata_only"
            ),
            metadata_sha256=dict(sorted(observed_json_hashes.items())),
            sha256sums_verified=(pinned_sums is not None),
            selected_audio_sha256_verified=audio_hashes_matched,
            metadata_matches_expected_revision=all_json_matched,
            dataset_matches_expected_revision=fully_verified,
        ),
    )


def load_c3_instances(
    dataset_root: Path,
    *,
    subtask_specs: list[C3SubtaskSpec] | None = None,
    mini: bool = False,
    max_samples_per_subtask: int | None = None,
    strict_counts: bool = True,
) -> list[C3InstanceRecord]:
    return load_and_verify_c3_snapshot(
        dataset_root,
        subtask_specs=subtask_specs,
        mini=mini,
        max_samples_per_subtask=max_samples_per_subtask,
        strict_counts=strict_counts,
    ).instances


def download_c3_dataset(
    destination_dir: Path,
    *,
    revision: str = C3_DATASET_REVISION,
    mini: bool = False,
    quiet: bool = False,
) -> Path:
    """Download C3 from Hugging Face at the pinned revision and verify SHA256SUMS."""
    if revision != C3_DATASET_REVISION:
        raise ValueError(f"C3 must use pinned revision {C3_DATASET_REVISION}")
    else:
        target_dir = destination_dir.expanduser().resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
    subset_label = "mini (2 per subtask)" if mini else "full (1,079 instances)"
    if not quiet:
        logger.info(
            f"Downloading {C3_DATASET_ID} ({subset_label}) revision={revision} to {target_dir} ..."
        )
    else:
        pass
    if mini:
        allow_patterns = [
            "README.md",
            "LICENSE",
            "SHA256SUMS",
            *sorted(C3_METADATA_SHA256.keys()),
        ]
        for spec in C3_SUBTASK_SPECS:
            for idx in range(
                min(C3_MINI_INSTANCES_PER_SUBTASK, spec.expected_instance_count)
            ):
                allow_patterns.append(
                    f"{spec.speech_directory_relative_path}/{idx}/*.mp3"
                    if spec.is_multiturn
                    else f"{spec.speech_directory_relative_path}/{idx}.mp3"
                )
    else:
        allow_patterns = [
            "README.md",
            "LICENSE",
            "SHA256SUMS",
            "english/**",
            "chinese/**",
        ]
    snapshot_download(
        repo_id=C3_DATASET_ID,
        repo_type="dataset",
        revision=revision,
        local_dir=str(target_dir),
        allow_patterns=allow_patterns,
    )
    verified = load_and_verify_c3_snapshot(
        target_dir, subtask_specs=list(C3_SUBTASK_SPECS), mini=mini, strict_counts=True
    )
    if not verified.identity.dataset_matches_expected_revision:
        raise RuntimeError(
            f"Downloaded C3 files in {target_dir} failed SHA-256 verification against {revision}"
        )
    elif not quiet:
        logger.info(f"Verified C3 ({subset_label}) in {target_dir}.")
    else:
        pass
    return target_dir

# SPDX-License-Identifier: Apache-2.0
"""Dataset pinning, prompt-template digest, verdict parsing, and scoring unit tests for C3."""

from __future__ import annotations

import asyncio
import base64
import io
from pathlib import Path

import pytest
import soundfile

from benchmarks.benchmarker.utils import sanitize_launch_command
from benchmarks.dataset.c3 import (
    C3_DATASET_ID,
    C3_DATASET_REVISION,
    C3InstanceRecord,
    download_c3_dataset,
    load_and_verify_c3_snapshot,
    load_c3_instances,
    select_c3_subtask_specs,
)
from benchmarks.dataset.prepare import DATASETS, download_dataset
from benchmarks.eval.benchmark_omni_c3 import (
    C3EvalConfig,
    parse_c3_cli_config,
    run_c3_evaluation,
)
from benchmarks.metrics.c3 import score_c3_language_instances
from benchmarks.tasks.c3 import encode_audio_file_to_wav_base64, write_json_atomic
from benchmarks.tasks.c3_prompts import (
    C3_EVALUATION_TEMPLATES,
    build_c3_judge_messages,
    compute_c3_judge_prompt_sha256,
    compute_c3_prompt_bundle_sha256,
    parse_c3_judge_verdict,
)
from benchmarks.tasks.socialomni_protocol import (
    extract_response_text_and_audio,
    load_judge_config,
    validate_endpoint_url,
    validate_judge_credentials,
)
from tests.unit_test.fixtures.c3_fixtures import (
    build_pinned_synthetic_c3_dataset,
    build_synthetic_c3_dataset,
    write_synthetic_audio_clip,
)

EXPECTED_PROMPT_BUNDLE_SHA256 = (
    "f6dc1f4b9b8078861239ade5aff37b9dfe5fa5bb448dc77459645644243d9d03"
)

EXPECTED_SUBTASK_RENDERED_PROMPT_SHA256: dict[str, str] = {
    "en/coreference_detection": "2f817f375e277f0cbe626f7614d2f08b239a9dad6783190677e0ab83ea82eb4d",
    "en/coreference_resolution": "1e4b3c1dd7b9d12f79be91b6310a1f94f9ce5464b61604df7e0575edc1351805",
    "en/multiturn": "9716daef5c2f24b3ed24b2570fa33b883ae01a092e798492e080ed0d5bfe8a80",
    "en/omission_completion": "6ec11a7018447b9aacf140d80eb7ab2519cef80c9f2db7131b07875c0425717a",
    "en/omission_detection": "36c2b6982e427d30e0173949330077fffc591fa7f5ee07368318a123ef179c09",
    "en/phonological_heterograph": "55169a4399fb14dc00c275c50d947a6affd7bd46227d7eaf822ad43136c8340c",
    "en/phonological_intonation": "8630a4bda420f99ad24d3257b27f9518838b002b9e4261e415d72a21eb4274a6",
    "en/phonological_pause": "7d67cd42ca1f8a987afbcc0c7f01d30230a73bbc574be9ac0071a5a95c72a9bd",
    "en/phonological_stress": "2fe3d797b061bc6df60210c442990fa05d53f371d94e61aef9556c6d624270c5",
    "en/semantic_lexical": "7a4a2b9e7965cded84630a0766331c8e0bd67d68230658acf8bf58234b77e8e2",
    "en/semantic_syntactic": "5e067ce16f0d3efa1e8f50504628493016cad2d6242444e471219f95847fafcd",
    "zh/coreference_detection": "f520c3d2600d31a6c505dc2f9a6a05fa9f1e4ab56975d5b5d3a54c62ee4157be",
    "zh/coreference_resolution": "f1d37e444748e882611e8bc52d146f24f7007f40a6a55aed928e57e9a847aa9d",
    "zh/multiturn": "f71fa7bd377d7910c653e3a9da7d7ffc1190df4f516ea39f9520fd0a05aceccf",
    "zh/omission_completion": "2cb50d424468a4821ef988414d6e0139f57aa0b386f5f4074d3119b7528c91b7",
    "zh/omission_detection": "67cc62a9bf7cb88a653d797fcb14aff3dc8930e54714d7f6f32145e250be2438",
    **dict.fromkeys(
        (
            "zh/phonological_heterograph",
            "zh/phonological_heteronym",
            "zh/phonological_pause",
            "zh/phonological_tone",
            "zh/semantic",
        ),
        "8083f8a4e6bb99641a84340932fcf0883579365ae22eb1da54e06c22e4f5fb39",
    ),
}


def test_c3_dataset_prepare_registry_and_subtask_filtering(tmp_path: Path) -> None:
    """Verify prepare.py dataset entries, empty --subtasks rejection, and subtask filtering."""
    assert DATASETS["c3"] == C3_DATASET_ID
    assert DATASETS["c3-mini"] == f"{C3_DATASET_ID}:mini"
    assert len(select_c3_subtask_specs(include_human_generation=False)) == 21
    assert len(select_c3_subtask_specs(include_human_generation=True)) == 25

    with pytest.raises(ValueError, match="pinned dataset revision"):
        download_dataset("ChengqianMa/C3", revision="deadbeef" * 5)
    with pytest.raises(ValueError, match="Unsupported C3 subset"):
        download_dataset("ChengqianMa/C3:invalid_split")
    with pytest.raises(ValueError, match="Unknown C3 subtask"):
        select_c3_subtask_specs(
            subtask_filter=("en/phonological_pause", "en/phonological_generation_typo")
        )
    with pytest.raises(ValueError, match="excluded under automated scope"):
        select_c3_subtask_specs(
            include_human_generation=False,
            subtask_filter=("en/phonological_generation",),
        )

    parsed_empty = parse_c3_cli_config(
        [
            "--dataset-root",
            str(tmp_path / "ds"),
            "--output-dir",
            str(tmp_path / "out"),
            "--phase",
            "score",
            "--subtasks",
            "",
        ]
    )
    assert parsed_empty.subtasks == ()
    with pytest.raises(ValueError, match="--subtasks must not be empty"):
        asyncio.run(run_c3_evaluation(parsed_empty))


def test_c3_mp3_to_wav_encoding(tmp_path: Path) -> None:
    """Verify 24 kHz MP3 clips transcode cleanly to PCM16 WAV base64."""
    real_mp3_path = tmp_path / "real_sample.mp3"
    write_synthetic_audio_clip(real_mp3_path, use_real_mp3=True)
    encoded_wav_base64 = encode_audio_file_to_wav_base64(real_mp3_path)
    audio_info = soundfile.info(
        io.BytesIO(base64.b64decode(encoded_wav_base64, validate=True))
    )
    assert audio_info.format == "WAV"
    assert audio_info.samplerate == 24000
    assert audio_info.frames > 0


def test_c3_unverified_snapshot_rejected_on_official_scope(tmp_path: Path) -> None:
    """Reject unverified local snapshots on official auto scope unless --allow-unverified-dataset is set."""
    unverified_root = build_synthetic_c3_dataset(tmp_path / "unverified_full")
    unverified_snapshot = load_and_verify_c3_snapshot(unverified_root)
    assert unverified_snapshot.identity.dataset_matches_expected_revision is False
    assert (
        len(
            load_and_verify_c3_snapshot(
                unverified_root, mini=True, strict_counts=True
            ).instances
        )
        == 42
    )
    with pytest.raises(ValueError, match="do not match the pinned Hugging Face"):
        asyncio.run(
            run_c3_evaluation(
                C3EvalConfig(
                    dataset_root=unverified_root,
                    output_dir=tmp_path / "reject_unverified",
                    phase="generate",
                    scope="auto",
                    base_url="http://127.0.0.1:8000",
                    model="m",
                )
            )
        )


def test_c3_downloader_sha256sums_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify download_c3_dataset enforces the pinned revision and SHA256SUMS digest."""
    with pytest.raises(ValueError, match="pinned revision"):
        download_c3_dataset(tmp_path / "bad_revision", revision="0" * 40)

    captured_revisions: list[str] = []

    def fake_unverified_download(
        *,
        repo_id: str,
        repo_type: str,
        revision: str,
        local_dir: str,
        allow_patterns: list[str],
    ) -> str:
        assert repo_id == C3_DATASET_ID and repo_type == "dataset" and allow_patterns
        captured_revisions.append(revision)
        build_synthetic_c3_dataset(Path(local_dir), instances_with_audio_per_subtask=2)
        return local_dir

    monkeypatch.setattr(
        "benchmarks.dataset.c3.snapshot_download", fake_unverified_download
    )
    with pytest.raises(RuntimeError, match="failed SHA-256 verification"):
        download_dataset("ChengqianMa/C3:mini", local_dir=str(tmp_path / "bad_dl"))
    assert captured_revisions == [C3_DATASET_REVISION]

    def fake_verified_download(
        *,
        repo_id: str,
        repo_type: str,
        revision: str,
        local_dir: str,
        allow_patterns: list[str],
    ) -> str:
        assert revision == C3_DATASET_REVISION and allow_patterns
        build_pinned_synthetic_c3_dataset(
            Path(local_dir), monkeypatch, instances_with_audio_per_subtask=2
        )
        return local_dir

    monkeypatch.setattr(
        "benchmarks.dataset.c3.snapshot_download", fake_verified_download
    )
    download_dataset("ChengqianMa/C3:mini", local_dir=str(tmp_path / "good_dl"))
    verified_mini = load_and_verify_c3_snapshot(tmp_path / "good_dl", mini=True)
    assert verified_mini.identity.dataset_matches_expected_revision is True
    assert len(verified_mini.instances) == 42


@pytest.mark.parametrize(
    ("raw_text", "language", "expected_verdict"),
    [
        ("Analysis...\nThe answer is: yes.", "en", True),
        ("...\n**The answer is: yes.**", "en", True),
        ("**The answer is:** yes.", "en", True),
        ("The answer is: *yes*", "en", True),
        ("The answer is: __yes__", "en", True),
        ("The answer is: yes", "en", True),
        ("The answer is: yes. The reading matches.", "en", True),
        ("The answer is: no. Wait — The answer is: yes.", "en", True),
        ("the answer is: yes. Actually, The answer is: no.", "en", False),
        ("Incorrect.The answer is: no.", "en", False),
        ("The answer is: NO!", "en", False),
        ("分析如下。\n最终答案为：是。", "zh", True),
        ("...\n**最终答案为：是。**", "zh", True),
        ("未能理解语义。最终答案为：否。", "zh", False),
        ("最终答案为: 否", "zh", False),
        ("", "en", None),
        ("yes", "en", None),
        ("The answer is: maybe.", "en", None),
        ("我觉得是对的。", "zh", None),
    ],
)
def test_c3_judge_verdict_parsing_matches_upstream_process_results(
    raw_text: str, language: str, expected_verdict: bool | None
) -> None:
    """Match upstream split-on-marker + startswith behavior including Markdown emphasis and trailing notes."""
    parsed = parse_c3_judge_verdict(raw_text, "en" if language == "en" else "zh")
    assert parsed is expected_verdict


def test_c3_all_18_official_prompt_templates_and_golden_digests(
    tmp_path: Path,
) -> None:
    """Verify upstream prompt bundle SHA-256 and rendered prompt SHA-256 across all 21 automated subtasks."""
    assert len(C3_EVALUATION_TEMPLATES["en"]) == 11
    assert len(C3_EVALUATION_TEMPLATES["zh"]) == 7
    assert compute_c3_prompt_bundle_sha256() == EXPECTED_PROMPT_BUNDLE_SHA256

    full_dataset = build_synthetic_c3_dataset(tmp_path / "full_c3")
    auto_instances = load_c3_instances(full_dataset)
    assert len(auto_instances) == 1045
    assert sum(1 for instance in auto_instances if instance.language == "en") == 744
    assert sum(1 for instance in auto_instances if instance.language == "zh") == 301

    first_instance_by_subtask: dict[str, C3InstanceRecord] = {}
    observed_template_keys: set[tuple[str, str]] = set()
    for instance in auto_instances:
        qualified_subtask = f"{instance.language}/{instance.subtask}"
        if qualified_subtask not in first_instance_by_subtask:
            first_instance_by_subtask[qualified_subtask] = instance
        else:
            pass
        assert instance.judge_template_id is not None
        observed_template_keys.add((instance.language, instance.judge_template_id))

    assert len(first_instance_by_subtask) == 21 and len(observed_template_keys) == 18

    observed_rendered_sha256: dict[str, str] = {}
    for qualified_subtask, instance in sorted(first_instance_by_subtask.items()):
        assistant_turns = [
            f"Candidate answer round {round_index}"
            for round_index in range(len(instance.user_turn_texts))
        ]
        system_prompt, user_prompt = build_c3_judge_messages(instance, assistant_turns)
        observed_rendered_sha256[qualified_subtask] = compute_c3_judge_prompt_sha256(
            system_prompt, user_prompt
        )
    assert observed_rendered_sha256 == EXPECTED_SUBTASK_RENDERED_PROMPT_SHA256


def test_c3_phenomenon_branch_and_macro_aggregation(tmp_path: Path) -> None:
    """Verify unequal-branch averaging on omission, five-phenomenon macro, and pending guards."""
    full_dataset = build_synthetic_c3_dataset(tmp_path / "scoring_c3")
    auto_instances = load_c3_instances(full_dataset)

    verdicts_judge_one = {
        instance.instance_id: (instance.subtask != "omission_completion")
        for instance in auto_instances
    }
    verdicts_judge_two = {
        instance.instance_id: (instance.subtask == "omission_detection")
        for instance in auto_instances
    }
    english_scored = score_c3_language_instances(
        "en",
        auto_instances,
        {"gpt-4o": verdicts_judge_one, "deepseek-r1": verdicts_judge_two},
        ("gpt-4o", "deepseek-r1"),
        scope="auto",
        dataset_matches_pinned_revision=True,
    )
    assert english_scored.phenomena["omission"].mean_accuracy == pytest.approx(0.5)
    assert english_scored.macro_accuracy_by_judge == {
        "gpt-4o": pytest.approx(0.9),
        "deepseek-r1": pytest.approx(0.1),
    }
    assert english_scored.mean_macro_accuracy == pytest.approx(0.5)
    assert english_scored.macro_metric_name == "c3_auto_macro_accuracy"

    unequal_subset = [
        instance
        for instance in auto_instances
        if (instance.subtask == "omission_detection" and instance.source_index < 1)
        or (instance.subtask == "omission_completion" and instance.source_index < 3)
    ]
    unequal_scored = score_c3_language_instances(
        "en",
        unequal_subset,
        {"gpt-4o": verdicts_judge_one},
        ("gpt-4o",),
        scope="subset",
        dataset_matches_pinned_revision=True,
    )
    assert unequal_scored.phenomena["omission"].mean_accuracy == pytest.approx(0.5)

    partial_one = dict(verdicts_judge_one)
    partial_one.pop("en/multiturn/0")
    partial_scored = score_c3_language_instances(
        "en",
        auto_instances,
        {"gpt-4o": partial_one, "deepseek-r1": verdicts_judge_two},
        ("gpt-4o", "deepseek-r1"),
        scope="auto",
        dataset_matches_pinned_revision=True,
    )
    assert partial_scored.mean_macro_accuracy is None
    assert partial_scored.subtasks["multiturn"].pending_instances == 1


def test_c3_socialomni_judge_loader_and_opt_in_audio_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SocialOmni strict judge schema by default and C3 extended fields when opted in."""
    with pytest.raises(ValueError):
        validate_endpoint_url("http://user:secret@127.0.0.1:8000/v1")

    extended_config = tmp_path / "c3_judges.json"
    write_json_atomic(
        extended_config,
        {
            "judges": [
                {
                    "name": "qwen3.8-27b",
                    "model": "qwen3.8-27b",
                    "model_revision": "dbdc473d",
                    "base_url": "http://127.0.0.1:18901/v1",
                    "api_key_env": "C3_TEST_KEY",
                    "max_concurrency": 8,
                    "enable_thinking": False,
                    "temperature": 0.0,
                    "max_tokens": 4096,
                }
            ]
        },
    )
    with pytest.raises(ValueError, match="invalid fields"):
        load_judge_config(extended_config, expected_names=None)

    loaded_judges = load_judge_config(
        extended_config, expected_names=None, allow_extended_fields=True
    )
    assert len(loaded_judges) == 1
    assert loaded_judges[0].enable_thinking is False
    assert loaded_judges[0].max_tokens == 4096

    monkeypatch.delenv("C3_TEST_KEY", raising=False)
    with pytest.raises(RuntimeError, match="C3_TEST_KEY"):
        validate_judge_credentials(loaded_judges)

    body_with_ancillary_audio = {
        "choices": [
            {
                "message": {
                    "content": "Answer: A",
                    "audio": {"data": "!!!not-base64!!!", "transcript": "fallback"},
                }
            }
        ]
    }
    text_only, audio_bytes = extract_response_text_and_audio(
        body_with_ancillary_audio, allow_audio_output=False
    )
    assert text_only == "Answer: A" and audio_bytes is None
    with pytest.raises(ValueError, match="base64"):
        extract_response_text_and_audio(
            body_with_ancillary_audio, allow_audio_output=True
        )


def test_c3_launch_command_sanitization() -> None:
    """Verify shared benchmarker/utils launch command sanitizer redacts secret environment tokens."""
    redacted = sanitize_launch_command(
        "CUDA_VISIBLE_DEVICES=0 OPENAI_API_KEY=sk-secret123456 "
        "python -m sglang_omni.cli serve --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct --text-only --port 8000"
    )
    assert redacted is not None
    assert "sk-secret123456" not in redacted
    assert "OPENAI_API_KEY=<REDACTED>" in redacted

# SPDX-License-Identifier: Apache-2.0
"""Score one complete VoxCPM cell using explicit pinned local metric models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

import jiwer
import librosa
import pyarrow.parquet as parquet
import soundfile
import torch
from pydantic import BaseModel, ConfigDict
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from benchmarks.metrics.speaker_similarity import WavLMSpeakerSimilarity
from benchmarks.tasks.asr import normalize_text
from scripts.voxcpm_generate import EvaluationSample


class GenerationRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    index: int
    sample_id: str
    version: Literal["v1", "v15", "v2"]
    language: Literal["en", "zh"]
    mode: Literal["text", "continuation", "isolated"]
    implementation: Literal["official", "omni"]
    status: Literal["success"]
    audio_path: str


def load_generation_records(path: Path, expected_pairs: int) -> list[GenerationRecord]:
    records: list[GenerationRecord] = []
    for line in path.read_bytes().splitlines(keepends=True):
        if not line.endswith(b"\n"):
            raise ValueError("truncated generation record")
        else:
            records.append(GenerationRecord.model_validate_json(line))
    if len(records) != expected_pairs or {record.index for record in records} != set(
        range(8, 8 + expected_pairs)
    ):
        raise ValueError("generation cell must contain every unique formal index")
    else:
        return sorted(records, key=lambda record: record.index)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-directory", type=Path, required=True)
    parser.add_argument("--artifact-base", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--metric", choices=["asr", "similarity"], required=True)
    parser.add_argument("--asr-model", type=Path)
    parser.add_argument("--speaker-checkpoint", type=Path)
    parser.add_argument("--wavlm-base", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.metric == "asr" and arguments.asr_model is None:
        raise ValueError("ASR requires --asr-model at a pinned local revision")
    elif arguments.metric == "similarity" and (
        arguments.speaker_checkpoint is None or arguments.wavlm_base is None
    ):
        raise ValueError("similarity requires both pinned speaker model paths")
    else:
        pass
    candidate_path = arguments.cell_directory / "omni" / "records.jsonl"
    first = GenerationRecord.model_validate_json(
        candidate_path.read_bytes().splitlines()[0]
    )
    expected_pairs = 1080 if first.language == "en" else 2012
    candidate = load_generation_records(candidate_path, expected_pairs)
    official = load_generation_records(
        arguments.cell_directory / "official" / "records.jsonl", expected_pairs
    )
    samples = parquet.read_table(arguments.dataset).to_pylist()
    identity = (first.version, first.language, first.mode)
    for implementation, records in [("official", official), ("omni", candidate)]:
        for record in records:
            if (
                record.version,
                record.language,
                record.mode,
            ) != identity or record.implementation != implementation:
                raise ValueError("mixed generation cells or implementations")
            elif record.sample_id != EvaluationSample(samples[record.index]).sample_id:
                raise ValueError("generation identity differs from frozen dataset")
            else:
                pass
    if first.mode == "isolated" and first.version != "v2":
        raise ValueError("reference-only mode requires VoxCPM2")
    elif arguments.metric == "similarity" and first.mode == "text":
        raise ValueError("text-only cells have no speaker similarity gate")
    else:
        pass
    if arguments.metric == "asr":
        model = (
            AutoModelForSpeechSeq2Seq.from_pretrained(
                str(arguments.asr_model), dtype=torch.float16
            )
            .to("cuda")
            .eval()
        )
        processor = AutoProcessor.from_pretrained(str(arguments.asr_model))
    else:
        scorer = WavLMSpeakerSimilarity(
            finetune_checkpoint=str(arguments.speaker_checkpoint),
            wavlm_base=str(arguments.wavlm_base),
            device="cuda:0",
        )
    failures = 0
    with arguments.output.open("x") as output, torch.inference_mode():
        for implementation, records in [("official", official), ("omni", candidate)]:
            for record in records:
                score: dict[str, str | int | float] = {
                    "version": record.version,
                    "language": record.language,
                    "mode": record.mode,
                    "index": record.index,
                    "sample_id": record.sample_id,
                    "implementation": implementation,
                    "metric": arguments.metric,
                }
                try:
                    sample = EvaluationSample(samples[record.index])
                    audio_path = arguments.artifact_base / record.audio_path
                    if arguments.metric == "asr":
                        waveform, sample_rate = soundfile.read(
                            audio_path, dtype="float32"
                        )
                        if sample_rate != 16000:
                            waveform = librosa.resample(
                                waveform, orig_sr=sample_rate, target_sr=16000
                            )
                        else:
                            pass
                        features = processor(
                            waveform,
                            sampling_rate=16000,
                            return_tensors="pt",
                            return_attention_mask=True,
                        )
                        tokens = model.generate(
                            input_features=features.input_features.to(
                                "cuda", torch.float16
                            ),
                            attention_mask=features.attention_mask.to("cuda"),
                            language=(
                                "english" if record.language == "en" else "chinese"
                            ),
                            task="transcribe",
                            max_new_tokens=256,
                        )
                        hypothesis = processor.batch_decode(
                            tokens, skip_special_tokens=True
                        )[0]
                        reference = normalize_text(sample.target_text, record.language)
                        normalized = normalize_text(hypothesis, record.language)
                        errors = jiwer.process_words(reference, normalized)
                        score.update(
                            status="success",
                            hypothesis=hypothesis,
                            reference_normalized=reference,
                            hypothesis_normalized=normalized,
                            errors=errors.substitutions
                            + errors.deletions
                            + errors.insertions,
                            reference_units=errors.hits
                            + errors.substitutions
                            + errors.deletions,
                        )
                    else:
                        reference_path = (
                            arguments.cell_directory
                            / implementation
                            / f"{record.index}-reference.wav"
                        )
                        similarity = (
                            scorer.score_batch(
                                [str(reference_path)], [str(audio_path)]
                            )[0]
                            / 100
                        )
                        score.update(status="success", similarity=similarity)
                except Exception as error:
                    failures += 1
                    score.update(
                        status="failed", error=f"{type(error).__name__}: {error}"
                    )
                output.write(json.dumps(score, ensure_ascii=False) + "\n")
                output.flush()
                print(json.dumps(score, ensure_ascii=False), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

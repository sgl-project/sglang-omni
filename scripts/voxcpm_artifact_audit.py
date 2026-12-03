# SPDX-License-Identifier: Apache-2.0
"""Audit frozen VoxCPM generation artifacts without changing acceptance results."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
from pydantic import BaseModel, ConfigDict, Field


class GenerationRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    index: int
    sample_id: str
    status: str
    partition: str | None = None
    audio_path: str | None = None
    audio_sha256: str | None = None
    samples: int | None = Field(default=None, gt=0)
    sample_rate: int | None = Field(default=None, gt=0)
    error: str | None = None


@dataclass(kw_only=True)
class AuditResult:
    expected_pairs: int
    verified_outputs: int = 0
    verified_pairs: int = 0
    problems: list[str] = field(default_factory=list)
    acceptance_complete: bool = False


def audit_formal_artifacts(
    generation_root: Path,
    *,
    artifact_base: Path,
    english_samples: int = 1080,
    chinese_samples: int = 2012,
    first_index: int = 8,
) -> AuditResult:
    if min(english_samples, chinese_samples) < 1 or first_index < 0:
        raise ValueError("sample counts must be positive and first_index nonnegative")
    else:
        pass
    result = AuditResult(expected_pairs=7 * (english_samples + chinese_samples))
    sample_rates = {"v1": 16000, "v15": 44100, "v2": 48000}
    for version, expected_rate in sample_rates.items():
        modes = (
            ("text", "continuation", "isolated")
            if version == "v2"
            else ("text", "continuation")
        )
        for language, sample_count in (
            ("en", english_samples),
            ("zh", chinese_samples),
        ):
            expected_indices = set(range(first_index, first_index + sample_count))
            for mode in modes:
                identities: dict[str, dict[int, str]] = {}
                for implementation in ("official", "omni"):
                    records_path = (
                        generation_root
                        / version
                        / language
                        / mode
                        / implementation
                        / "records.jsonl"
                    )
                    identities[implementation] = {}
                    if not records_path.is_file():
                        result.problems.append(f"Missing records: {records_path}")
                        continue
                    else:
                        pass
                    seen_indices: set[int] = set()
                    for line_number, line in enumerate(
                        records_path.read_bytes().splitlines(keepends=True), 1
                    ):
                        location = f"{records_path}:{line_number}"
                        if not line.endswith(b"\n"):
                            result.problems.append(f"Incomplete record: {location}")
                            continue
                        else:
                            pass
                        try:
                            record = GenerationRecord.model_validate_json(line)
                        except ValueError as error:
                            result.problems.append(
                                f"Invalid record: {location}: {error}"
                            )
                            continue
                        else:
                            pass
                        if record.index in seen_indices:
                            result.problems.append(
                                f"Duplicate index {record.index}: {location}"
                            )
                            continue
                        else:
                            seen_indices.add(record.index)
                        if (
                            record.index not in expected_indices
                            or record.partition != "formal"
                        ):
                            result.problems.append(f"Wrong partition/index: {location}")
                            continue
                        elif record.status != "success":
                            result.problems.append(
                                f"Generation failure: {location}: {record.error}"
                            )
                            continue
                        elif record.audio_path is None or record.audio_sha256 is None:
                            result.problems.append(
                                f"Missing audio provenance: {location}"
                            )
                            continue
                        else:
                            pass
                        audio_path = Path(record.audio_path)
                        if not audio_path.is_absolute():
                            audio_path = artifact_base / audio_path
                        else:
                            pass
                        try:
                            digest = hashlib.sha256(audio_path.read_bytes()).hexdigest()
                            waveform, sample_rate = sf.read(audio_path, dtype="float32")
                        except (OSError, sf.LibsndfileError) as error:
                            result.problems.append(
                                f"Unreadable audio: {location}: {error}"
                            )
                            continue
                        else:
                            pass
                        if digest != record.audio_sha256:
                            result.problems.append(f"Checksum mismatch: {location}")
                        elif (
                            waveform.ndim != 1
                            or waveform.size != record.samples
                            or not np.isfinite(waveform).all()
                        ):
                            result.problems.append(f"Invalid mono waveform: {location}")
                        elif (
                            sample_rate != expected_rate
                            or sample_rate != record.sample_rate
                        ):
                            result.problems.append(f"Sample-rate mismatch: {location}")
                        else:
                            identities[implementation][record.index] = record.sample_id
                            result.verified_outputs += 1
                    if seen_indices != expected_indices:
                        result.problems.append(
                            f"Coverage mismatch: {records_path}: missing={sorted(expected_indices - seen_indices)}, extra={sorted(seen_indices - expected_indices)}"
                        )
                    else:
                        pass
                official = identities["official"]
                omni = identities["omni"]
                for index in official.keys() & omni.keys():
                    if official[index] != omni[index]:
                        result.problems.append(
                            f"Paired identity mismatch: {version}/{language}/{mode}/{index}"
                        )
                    else:
                        result.verified_pairs += 1
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation-root", type=Path, required=True)
    parser.add_argument("--artifact-base", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = audit_formal_artifacts(
        arguments.generation_root, artifact_base=arguments.artifact_base
    )
    arguments.output.write_text(json.dumps(asdict(result), indent=2) + "\n")
    print(json.dumps(asdict(result), indent=2))
    return int(bool(result.problems) or result.verified_pairs != result.expected_pairs)


if __name__ == "__main__":
    raise SystemExit(main())

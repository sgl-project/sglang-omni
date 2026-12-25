# SPDX-License-Identifier: Apache-2.0
"""Checks the native runtime against a model's golden outputs on the frozen corpus.

Greedy decoding follows each Apple chip's GPU arithmetic, so a golden file keeps
exact outputs per chip; other chips are gated on error rates within tolerance.
Silero VAD and Sortformer golden files are checked within kernel tolerances.
Voxtral TTS and Fish S2-Pro golden files hold seeded speech requests' codes,
exact per chip.
A request with draft_model_path ({"model": repo}) decodes with that draft:
DFlash for the ASR models, DSpark for Fun-CosyVoice3.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Callable, Protocol

from rapidfuzz.distance import Levenshtein

# (runtime bin, data root, golden file, manifest of the clips to run) -> outputs
TranscribeCorpus = Callable[[Path, Path, dict, dict[str, dict]], dict[str, dict]]

import cosyvoice3_golden
import fish_s2_pro_golden
import fishaudio_drama3_golden
import haru_golden
import music3_golden
import qwen3_tts_golden
import sortformer_golden
import speech_golden
import vad_golden
import voxtral_golden
from speech_golden import SpeechCase, SpeechOutputs
from transcript_tokens import tokens

CI_DIRECTORY = Path(__file__).resolve().parent


class SpeechSynthesizer(Protocol):
    """A seeded speech case's outputs through a model's synthesis tool."""

    def __call__(
        self, runtime_bin: Path, model_directory: Path, case: SpeechCase
    ) -> SpeechOutputs: ...


# The speech golden kinds, checked by speech_golden.check.
SPEECH_SYNTHESIZERS: dict[str, SpeechSynthesizer] = {
    "voxtral_tts": voxtral_golden.synthesize,
    "qwen3_tts": qwen3_tts_golden.synthesize,
    "fishaudio_drama3": fishaudio_drama3_golden.synthesize,
    "fish_s2_pro": fish_s2_pro_golden.synthesize,
}
COMPARED_FIELDS = ("text", "language", "generated_token_count", "finish_reason")
QUALITY_GROUPS = {
    "wer_en": lambda clip: clip["lang"] == "en"
    and clip["stratum"] not in ("silence", "noise"),
    "cer_zh": lambda clip: clip["lang"] == "zh",
    "mer_mixed": lambda clip: clip["stratum"] == "mixed",
}
# MOSS-Transcribe-Diarize tags: timestamps, speaker labels and acoustic events,
# which Voxt's plain-text rendering drops before the text is shown.
MOSS_TAG = re.compile(r"\[\d+(?:[.,]\d+)?\]|\[S\d+\]|\[[a-z][a-z0-9 _-]{0,31}\]")


def quality(manifest: dict[str, dict], texts: dict[str, str]) -> dict[str, float]:
    metrics = {}
    for name, keep in QUALITY_GROUPS.items():
        errors = total = 0
        for clip_id, text in texts.items():
            clip = manifest[clip_id]
            if keep(clip):
                reference = tokens(clip["reference"])
                errors += Levenshtein.distance(reference, tokens(text))
                total += len(reference)
            else:
                pass
        metrics[name] = round(errors / total, 5) if total else 0.0
    return metrics


def spoken_text(text: str, model_kind: str | None) -> str:
    """The text error rates are scored on: what Voxt shows of a model's output."""
    if model_kind == "moss_transcribe_diarize":
        return " ".join(MOSS_TAG.sub(" ", text).split())
    else:
        return text


def clip_metrics(
    manifest: dict[str, dict], clips: dict[str, dict], model_kind: str | None
) -> dict[str, float]:
    return quality(
        manifest,
        {
            clip_id: spoken_text(outputs["text"], model_kind)
            for clip_id, outputs in clips.items()
        },
    )


def transcribe(
    runtime_bin: Path,
    model_directory: Path,
    clips: list[Path],
    request: dict,
    draft_directory: Path | None,
) -> dict[str, dict]:
    command = [
        str(runtime_bin / "qwen3_asr_transcribe"),
        "--model-path", str(model_directory),
        "--layout", request["layout"],
        "--max-new-tokens", str(request["max_new_tokens"]),
    ]  # fmt: skip
    language = request.get("language")
    if language is not None:
        command += ["--language", language]
    else:
        pass
    if draft_directory is not None:
        # Exact goldens predate timing-dependent adaptive backoff.
        command += [
            "--draft-model-path",
            str(draft_directory),
            "--draft-policy",
            "fixed",
        ]
    else:
        pass
    if request["stop_at_end_of_text"]:
        command.append("--stop-at-end-of-text")
    else:
        pass
    if request["stop_on_token_loop"]:
        command.append("--stop-on-token-loop")
    else:
        pass
    completed = subprocess.run(
        command + [str(clip) for clip in clips],
        check=True,
        capture_output=True,
        text=True,
    )
    results = {}
    for line in completed.stdout.splitlines():
        row = json.loads(line)
        results[Path(row["file"]).stem] = {
            field: row[field] for field in COMPARED_FIELDS
        }
    return results


def model_directory(data_root: Path, repo: str) -> Path:
    return data_root / "models" / repo.replace("/", "_")


def chip() -> str:
    return subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def write_golden(path: Path, golden: dict) -> None:
    path.write_text(json.dumps(golden, ensure_ascii=False, indent=1) + "\n")


def report(lines: list[str], failures: list[str]) -> None:
    text = "\n".join(lines + [f"\n- {failure}" for failure in failures[:10]]) + "\n"
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as handle:
            handle.write(text)
    else:
        pass
    sys.exit(1 if failures else 0)


def transcribed_controls(
    clips: dict, clip_ids: list[str], model_kind: str | None
) -> int:
    return sum(
        any(char.isalnum() for char in spoken_text(clips[clip_id]["text"], model_kind))
        for clip_id in clip_ids
    )


def check(
    golden: dict, device: str, results: dict, metrics: dict, manifest: dict[str, dict]
) -> tuple[list[str], list[str]]:
    """Returns (report lines, failures)."""
    devices = golden["devices"]
    tolerance = golden["tolerance"]
    if device in devices:
        reference_device = device
    else:
        reference_device = next(iter(devices))
    reference = devices[reference_device]
    identical = sum(
        results.get(clip_id) == outputs
        for clip_id, outputs in reference["clips"].items()
    )
    total = len(reference["clips"])
    failures = []
    if not total:
        failures.append("the golden file has no clips")
    elif device in devices:
        failures += [
            f"`{clip_id}` differs from its golden output"
            for clip_id, outputs in reference["clips"].items()
            if results.get(clip_id) != outputs
        ]
    else:
        if identical < tolerance["min_identical"] * total:
            failures.append(
                f"only {identical}/{total} clips match {reference_device}'s outputs"
            )
        else:
            pass
        reference_metrics = clip_metrics(
            manifest, reference["clips"], golden.get("model_kind")
        )
        for name, value in metrics.items():
            delta = (value - reference_metrics[name]) * 100
            if abs(delta) > tolerance["metric_pp"]:
                failures.append(f"{name} is {delta:+.2f} pp from {reference_device}'s")
            else:
                pass
    mode = (
        "exact"
        if device in devices
        else f"no golden outputs for this chip; error rates within "
        f"{tolerance['metric_pp']} pp of {reference_device}'s"
    )
    lines = [
        f"### {golden['model']} on {device}",
        "",
        f"Golden clips identical to {reference_device}: {identical}/{total} ({mode})",
        "",
        "| | Original Voxt (Swift) | Native runtime | Δ |",
        "|---|---|---|---|",
    ]
    for name, value in metrics.items():
        if golden["baseline"].get("source") == "pending":
            lines.append(f"| {name} | pending | {value:.2%} | n/a |")
        else:
            baseline = golden["baseline"][name]
            lines.append(
                f"| {name} | {baseline:.2%} | {value:.2%} | {(value - baseline) * 100:+.2f} pp |"
            )
    for stratum in ("silence", "noise"):
        clip_ids = [key for key, clip in manifest.items() if clip["stratum"] == stratum]
        if not clip_ids:
            continue
        else:
            pass
        missing = [
            key
            for key in clip_ids
            if key not in results or key not in reference["clips"]
        ]
        if missing:
            failures.append(
                f"Missing {stratum} controls in runtime or golden: {', '.join(missing)}"
            )
            continue
        else:
            pass
        recorded = transcribed_controls(
            reference["clips"], clip_ids, golden.get("model_kind")
        )
        observed = transcribed_controls(results, clip_ids, golden.get("model_kind"))
        lines.append(
            f"\n{stratum.capitalize()} clips with transcribed words: {observed}/{len(clip_ids)} "
            f"({reference_device} golden: {recorded}/{len(clip_ids)})"
        )
        if observed > recorded:
            failures.append(
                f"More {stratum} clips transcribed than {reference_device}: {observed} > {recorded}"
            )
        else:
            pass
    return lines, failures


def run(transcribe_corpus: TranscribeCorpus) -> None:
    """Checks, records or imports one golden file; transcribe_corpus runs the model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-bin", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--golden", type=Path, required=True)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--outputs", type=Path)
    parser.add_argument("--import", dest="import_path", type=Path)
    parser.add_argument(
        "--automatic-language",
        action="store_true",
        help="Evaluate Qwen3-ASR without a language hint against corpus reference texts.",
    )
    arguments = parser.parse_args()

    golden = json.loads(arguments.golden.read_text())
    if arguments.automatic_language:
        if arguments.write or arguments.import_path:
            parser.error(
                "--automatic-language cannot be combined with --write or --import"
            )
        elif golden.get("kind") is not None or "tool" in golden:
            parser.error("--automatic-language requires a native Qwen3-ASR golden")
        else:
            golden["request"].pop("language", None)
    else:
        pass
    print(f"Golden: {arguments.golden.name}")
    if arguments.import_path:
        outputs = json.loads(arguments.import_path.read_text())
        if outputs["model"] != golden["model"]:
            raise SystemExit(f"{arguments.import_path} is not {golden['model']}")
        elif "request" in outputs and outputs["request"] != golden.get("request", {}):
            raise SystemExit(
                f"{arguments.import_path} was recorded with a different request"
            )
        else:
            pass
        if golden.get("kind") == "minimax_music3":
            failures = music3_golden.validate_outputs(golden, outputs["clips"])
            if failures:
                raise SystemExit("; ".join(failures))
            else:
                pass
        else:
            pass
        golden["devices"][outputs["device"]] = {"clips": outputs["clips"]}
        write_golden(arguments.golden, golden)
        print(f"added {outputs['device']} to {arguments.golden}")
        return
    elif arguments.runtime_bin is None or arguments.data_root is None:
        raise SystemExit("--runtime-bin and --data-root are required")
    else:
        pass

    if golden.get("kind") == "minimax_music3":
        report(
            *music3_golden.check(
                golden,
                arguments.runtime_bin,
                arguments.data_root,
                chip(),
                arguments.outputs,
                arguments.golden if arguments.write else None,
            )
        )
    else:
        pass

    manifest = {
        row["id"]: row
        for row in map(
            json.loads,
            (CI_DIRECTORY / "corpus" / "manifest.jsonl").read_text().splitlines(),
        )
        if row["duration"] > golden.get("clips_over_seconds", 0)
    }
    if golden.get("kind") == "silero_vad":
        report(
            *vad_golden.check(
                golden, arguments.runtime_bin, arguments.data_root, list(manifest)
            )
        )
    elif golden.get("kind") == "sortformer":
        report(
            *sortformer_golden.check(golden, arguments.runtime_bin, arguments.data_root)
        )
    elif golden.get("kind") in SPEECH_SYNTHESIZERS:
        synthesize = SPEECH_SYNTHESIZERS[golden["kind"]]
        results = {
            case_id: synthesize(
                arguments.runtime_bin,
                model_directory(arguments.data_root, golden["model"]),
                case,
            )
            for case_id, case in golden["cases"].items()
        }
        metrics = {}
    elif golden.get("kind") == "cosyvoice3":
        results = cosyvoice3_golden.synthesize_cases(
            arguments.runtime_bin, arguments.data_root, golden, chip()
        )
        metrics = {}
    elif golden.get("kind") == "haru":
        results = {
            case_id: haru_golden.synthesize(
                arguments.runtime_bin,
                model_directory(arguments.data_root, golden["model"]),
                case,
            )
            for case_id, case in golden["cases"].items()
        }
        metrics = {}
    else:
        results = transcribe_corpus(
            arguments.runtime_bin, arguments.data_root, golden, manifest
        )
        metrics = clip_metrics(manifest, results, golden.get("model_kind"))
    device = chip()

    if arguments.outputs:
        arguments.outputs.mkdir(parents=True, exist_ok=True)
        output_name = (
            f"{arguments.golden.stem}-auto.json"
            if arguments.automatic_language
            else arguments.golden.name
        )
        (arguments.outputs / output_name).write_text(
            json.dumps(
                {
                    "model": golden["model"],
                    "request": golden.get("request", {}),
                    "device": device,
                    "metrics": metrics,
                    "clips": results,
                },
                ensure_ascii=False,
                indent=1,
            )
            + "\n"
        )
    else:
        pass
    if arguments.write:
        golden["devices"][device] = {"clips": results}
        write_golden(arguments.golden, golden)
        print(f"wrote {len(results)} clips for {device} to {arguments.golden}")
        return
    else:
        pass
    if arguments.automatic_language:
        failures = (
            ["transcribed clips do not match the corpus manifest"]
            if results.keys() != manifest.keys()
            else []
        )
        report(
            [
                f"### {golden['model']} on {device} (automatic language)",
                "",
                f"Corpus clips: {len(results)}/{len(manifest)}",
                "",
                "| Metric | Error rate |",
                "|---|---|",
                *(f"| {name} | {value:.3%} |" for name, value in metrics.items()),
            ],
            failures,
        )
    elif golden.get("kind") in SPEECH_SYNTHESIZERS:
        report(*speech_golden.check(golden, device, results))
    elif golden.get("kind") == "haru":
        report(*haru_golden.check(golden, device, results))
    elif golden.get("kind") == "cosyvoice3":
        report(*cosyvoice3_golden.check(golden, device, results))
    else:
        report(*check(golden, device, results, metrics, manifest))


def transcribe_qwen3_asr(
    runtime_bin: Path, data_root: Path, golden: dict, manifest: dict[str, dict]
) -> dict[str, dict]:
    clips = [
        data_root / "corpus" / "v1" / "clips" / f"{clip_id}.wav" for clip_id in manifest
    ]
    request = golden["request"]
    if "draft_model_path" in request:
        draft_directory = model_directory(
            data_root, request["draft_model_path"]["model"]
        )
    else:
        draft_directory = None
    return transcribe(
        runtime_bin,
        model_directory(data_root, golden["model"]),
        clips,
        request,
        draft_directory,
    )


if __name__ == "__main__":
    run(transcribe_qwen3_asr)

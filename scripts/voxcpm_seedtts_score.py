# SPDX-License-Identifier: Apache-2.0
"""Score a complete offline VoxCPM cloning split using Seed-TTS-Eval conventions."""

import argparse
import hashlib
import json
import math
import statistics
import string
from pathlib import Path
from typing import Literal

import jiwer
import librosa
import pyarrow.parquet as parquet
import scipy.signal
import soundfile
import torch
import torchaudio
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from zhon.hanzi import punctuation

from benchmarks.metrics.speaker_similarity import WavLMSpeakerSimilarity

try:
    import zhconv
    from funasr import AutoModel
except ImportError as error:
    chinese_import_error = error
else:
    chinese_import_error = None


def utterance_error_rate(
    target: str, transcript: str, language: Literal["en", "zh"]
) -> float:
    """Follow seed-tts-eval run_wer.py at 752f4297, including apostrophe handling."""
    if language == "zh":
        if chinese_import_error is not None:
            raise RuntimeError(
                "Chinese scoring requires FunASR and zhconv"
            ) from chinese_import_error
        else:
            transcript = zhconv.convert(transcript, "zh-cn")
    else:
        pass
    for character in punctuation + string.punctuation:
        if character != "'":
            target = target.replace(character, "")
            transcript = transcript.replace(character, "")
        else:
            pass
    target = target.replace("  ", " ")
    transcript = transcript.replace("  ", " ")
    if language == "zh":
        target = " ".join(target)
        transcript = " ".join(transcript)
    else:
        target = target.lower()
        transcript = transcript.lower()
    return jiwer.process_words(target, transcript).wer


def speaker_embedding(scorer: WavLMSpeakerSimilarity, path: Path) -> torch.Tensor:
    """Resample and embed each mono waveform independently, without batch padding."""
    waveform, sample_rate = librosa.load(str(path), sr=None, mono=False)
    if waveform.ndim != 1:
        raise ValueError(f"Expected mono audio: {path}")
    else:
        samples = torch.from_numpy(waveform).unsqueeze(0).float()
    resampled = torchaudio.transforms.Resample(sample_rate, 16000)(samples)
    return scorer.model([resampled[0].cuda()])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--metric", choices=["asr", "sim"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--wavlm-base", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    folder = arguments.generation
    manifest = json.loads((folder / "manifest.json").read_text())
    language = manifest["language"]
    version = manifest["version"]
    expected_count = 1088 if language == "en" else 2020
    recipe = "ref_continuation" if version == "v2" else "continuation"
    if (
        not manifest.get("seedtts_eval")
        or manifest["streaming"]
        or manifest["mode"] != "continuation"
    ):
        raise ValueError("Expected offline --seedtts-eval generation")
    elif (
        manifest["dataset_sha256"]
        != hashlib.sha256(arguments.dataset.read_bytes()).hexdigest()
    ):
        raise ValueError("Dataset checksum mismatch")
    else:
        samples = parquet.read_table(arguments.dataset).to_pylist()
    records = [
        json.loads(line) for line in (folder / "records.jsonl").read_text().splitlines()
    ]
    if len(samples) != expected_count or [row["index"] for row in records] != list(
        range(expected_count)
    ):
        raise ValueError("Expected every Seed-TTS-Eval index exactly once in order")
    else:
        pass
    if arguments.metric == "sim":
        if arguments.wavlm_base is None:
            parser.error("--wavlm-base is required for sim")
        else:
            speaker = WavLMSpeakerSimilarity(
                finetune_checkpoint=arguments.checkpoint,
                wavlm_base=arguments.wavlm_base,
                device="cuda:0",
            )
    elif language == "zh":
        if chinese_import_error is not None:
            raise RuntimeError(
                "Chinese scoring requires FunASR and zhconv"
            ) from chinese_import_error
        else:
            recognizer = AutoModel(
                model=str(arguments.checkpoint),
                disable_update=True,
                device="cuda:0",
                trust_remote_code=False,
            )
    else:
        processor = WhisperProcessor.from_pretrained(
            arguments.checkpoint, local_files_only=True
        )
        whisper = (
            WhisperForConditionalGeneration.from_pretrained(
                arguments.checkpoint, local_files_only=True
            )
            .cuda()
            .eval()
        )
        forced_ids = processor.get_decoder_prompt_ids(
            language="english", task="transcribe"
        )
    scores: list[float] = []
    with torch.inference_mode(), arguments.output.open("x") as output:
        for index, (record, sample) in enumerate(zip(records, samples, strict=True)):
            audio = folder / f"{index}.wav"
            reference = folder / f"{index}-reference.wav"
            if (
                record["status"] != "success"
                or record["sample_id"] != sample["sample_id"]
                or record["version"] != version
                or record["language"] != language
                or record["recipe"] != recipe
                or record["implementation"] != "omni"
            ):
                raise ValueError(f"Invalid generation record at index {index}")
            elif (
                reference.read_bytes() != sample["ref_audio"]["bytes"]
                or hashlib.sha256(audio.read_bytes()).hexdigest()
                != record["audio_sha256"]
            ):
                raise ValueError(f"Audio checksum mismatch at index {index}")
            else:
                result = {
                    "index": index,
                    "sample_id": record["sample_id"],
                    "metric": arguments.metric,
                    "audio_sha256": record["audio_sha256"],
                }
            if arguments.metric == "sim":
                score = torch.nn.functional.cosine_similarity(
                    speaker_embedding(speaker, reference),
                    speaker_embedding(speaker, audio),
                ).item()
            else:
                if language == "zh":
                    transcript = recognizer.generate(
                        input=str(audio), batch_size_s=300
                    )[0]["text"]
                else:
                    waveform, sample_rate = soundfile.read(audio)
                    if sample_rate != 16000:
                        waveform = scipy.signal.resample(
                            waveform, int(len(waveform) * 16000 / sample_rate)
                        )
                    else:
                        pass
                    features = processor(
                        waveform, sampling_rate=16000, return_tensors="pt"
                    ).input_features.cuda()
                    tokens = whisper.generate(features, forced_decoder_ids=forced_ids)
                    transcript = processor.batch_decode(
                        tokens, skip_special_tokens=True
                    )[0]
                result["raw_transcript"] = transcript
                score = utterance_error_rate(
                    sample["target_text"], transcript, language
                )
            if not math.isfinite(score):
                raise ValueError(f"Nonfinite score at index {index}")
            else:
                scores.append(score)
                result["score"] = score
                print(
                    json.dumps(result, ensure_ascii=False, allow_nan=False), file=output
                )
    print(
        json.dumps(
            {
                "metric": arguments.metric,
                "samples": len(scores),
                "mean_percent": statistics.mean(scores) * 100,
            }
        )
    )


if __name__ == "__main__":
    main()

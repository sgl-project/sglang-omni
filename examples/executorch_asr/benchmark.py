"""Time exported speech recognition programs on one NVIDIA GPU, one request at a time."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import statistics
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import executorch.runtime
import numpy as np
import soundfile
import torch
import torch.nn.functional as F
from executorch.runtime import Method, Program, Runtime
from huggingface_hub import snapshot_download
from rapidfuzz.distance import Levenshtein
from tokenizers import Tokenizer
from transformers.audio_utils import mel_filter_bank

SAMPLE_RATE = 16000
CORPUS = "XXXXRT/qwen3-asr-test-corpus"
CORPUS_REVISION = "f9feac766b68130358bc889d97d61cfb58fa3702"
LENGTH_BUCKETS_SECONDS = ((0, 5), (5, 10), (10, 20), (20, 32), (32, 100))
MOSS_PROMPT = "Transcribe the audio as plain text without timestamps or speaker labels."


@dataclass(kw_only=True)
class Clip:
    path: Path
    seconds: float
    reference: str


@dataclass(kw_only=True)
class Transcription:
    text: str
    encode_ms: float
    prefill_ms: float
    decode_ms: float
    tokens: int
    rounds: int

    @property
    def total_ms(self) -> float:
        return self.encode_ms + self.prefill_ms + self.decode_ms


class LogMel:
    """Whisper's log-mel spectrogram on the GPU, normalized over the samples it is given."""

    def __init__(self, mel_bins: int) -> None:
        filters = mel_filter_bank(
            201, mel_bins, 0.0, 8000.0, SAMPLE_RATE, norm="slaney", mel_scale="slaney"
        )
        self.filters = torch.tensor(filters.T, dtype=torch.float32, device="cuda")
        self.window = torch.hann_window(400, device="cuda")

    def __call__(self, samples: torch.Tensor) -> torch.Tensor:
        spectrum = torch.stft(
            samples, 400, 160, window=self.window, return_complex=True
        )
        power = spectrum[..., :-1].abs() ** 2
        mel = (self.filters @ power).clamp(min=1e-10).log10()
        mel = torch.maximum(mel, mel.amax((-2, -1), keepdim=True) - 8.0)
        return ((mel + 4.0) / 4.0).to(torch.bfloat16)


def load_windows_backend() -> None:
    """Register the CUDA backend, which the Windows wheel of ExecuTorch ships but does not load."""
    package = Path(executorch.runtime.__file__).parents[1]
    torch_libraries = Path(torch.__file__).parent / "lib"
    for folder in (package / "lib", package / "backends" / "cuda", torch_libraries):
        os.add_dll_directory(str(folder))
    ctypes.CDLL(str(package / "lib" / "executorch_backend_cuda.dll"))


class Recognizer:
    """Greedy transcription with the encode, prefill and round programs of one exported folder."""

    def __init__(self, folder: Path) -> None:
        settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
        self.is_moss = settings["model"] == "moss-transcribe-diarize"
        self.cache_length: int = settings["cache_length"]
        self.encoder_windows: int = settings["encoder_windows"]
        if sys.platform == "win32":
            load_windows_backend()
        runtime = Runtime.get()
        for option in (
            {"weight_sharing_across_methods": True},
            {"enable_cuda_graph_for_method": "round"},
        ):
            runtime.backend_registry.set_option("CudaBackend", option)
        # note (XXXXRT): a method does not keep the program it came from alive.
        self.programs: list[Program] = [
            runtime.load_program(
                folder / f"{name}.pte", data_path=folder / f"{name}.ptd"
            )
            for name in ("encoder", "decoder")
        ]
        self.encoder = self.programs[0].load_method("encode")
        self.prefill = self.programs[1].load_method("prefill")
        self.round = self.programs[1].load_method("round")

        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.stop_token_ids = {
            self.tokenizer.token_to_id(token)
            for token in ("<|im_end|>", "<|endoftext|>")
        }
        self.digit_token_ids = [self.tokenize(str(digit))[0] for digit in range(10)]
        system = "\nYou are a helpful assistant." if self.is_moss else "\n"
        instruction = f"\n{MOSS_PROMPT}" if self.is_moss else ""
        self.prompt_start = self.tokenize(
            f"<|im_start|>system{system}<|im_end|>\n<|im_start|>user\n<|audio_start|>"
        )
        self.prompt_end = self.tokenize(
            f"<|audio_end|>{instruction}<|im_end|>\n<|im_start|>assistant\n"
        )
        self.log_mel = LogMel(80 if self.is_moss else 128)
        self.positions = torch.arange(self.cache_length, device="cuda")
        # note (XXXXRT): the programs expect 16-byte aligned inputs, so each position is stored twice.
        self.aligned_positions = self.positions.repeat_interleave(2)

    def tokenize(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def run(self, method: Method, *inputs: torch.Tensor) -> torch.Tensor:
        """Run a program; its next call reuses the memory of the output."""
        return method.execute(list(inputs), clone_outputs=False)[0]

    def encoder_inputs(
        self, samples: np.ndarray
    ) -> tuple[tuple[torch.Tensor, ...], int]:
        """Mel windows, for Qwen3-ASR also their row counts, and the number of audio rows."""
        waveform = torch.from_numpy(samples).cuda()
        if self.is_moss:
            window_samples = 30 * SAMPLE_RATE
            windows = max(1, -(-len(samples) // window_samples))
            padded = F.pad(waveform, (0, windows * window_samples - len(samples)))
            last_samples = max(1, len(samples) - (windows - 1) * window_samples)
            rows = (windows - 1) * 375 + (last_samples - 1) // 1280 + 1
            return (self.log_mel(padded.view(windows, -1)),), rows
        mel = self.log_mel(waveform)
        frames = mel.shape[1]
        windows = max(1, -(-frames // 800))
        rows = frames // 100 * 13 + -(-(frames % 100) // 8)
        mel = F.pad(mel, (0, windows * 800 - frames)).view(128, windows, 800)
        row_counts = torch.full((windows,), 104, device="cuda")
        row_counts[-1] = rows - 104 * (windows - 1)
        return (mel.transpose(0, 1).contiguous(), row_counts), rows

    def encode(self, inputs: tuple[torch.Tensor, ...]) -> torch.Tensor:
        windows, limit = len(inputs[0]), self.encoder_windows
        if windows <= limit:
            return self.run(self.encoder, *inputs)
        parts = [
            self.run(
                self.encoder, *(x[first : first + limit].clone() for x in inputs)
            ).clone()
            for first in range(0, windows, limit)
        ]
        return torch.cat(parts)

    def prompt(self, audio_rows: int) -> tuple[list[int], list[int]]:
        """Token ids of the prompt, and for each the audio row that replaces it or -1."""
        token_ids, rows = list(self.prompt_start), [-1] * len(self.prompt_start)
        for row in range(audio_rows):
            token_ids.append(0)
            rows.append(row)
            # note (XXXXRT): the model was trained with the elapsed seconds after every 62 rows, about five seconds.
            if self.is_moss and (row + 1) % 62 == 0:
                marker = (row + 1) // 62
                if marker <= int(audio_rows / 12.5) // 5:
                    digits = [self.digit_token_ids[int(d)] for d in str(marker * 5)]
                    token_ids += digits
                    rows += [-1] * len(digits)
        return token_ids + self.prompt_end, rows + [-1] * len(self.prompt_end)

    @torch.no_grad()
    def transcribe(self, samples: np.ndarray) -> Transcription:
        started = time.perf_counter()
        inputs, audio_rows = self.encoder_inputs(samples)
        audio = self.encode(inputs)
        torch.cuda.synchronize()
        encoded = time.perf_counter()

        prompt = torch.tensor(self.prompt(audio_rows)).cuda()
        prompt_length = prompt.shape[1]
        first_token = self.run(
            self.prefill,
            prompt[:1].contiguous(),
            audio,
            prompt[1].clone(),
            self.positions[:prompt_length],
        )
        tokens = [int(first_token)]
        prefilled = time.perf_counter()

        expected = max(256, int(len(samples) / SAMPLE_RATE * 28) + 64)
        limit = min(expected, self.cache_length - prompt_length - 9)
        rounds = 0
        while tokens[-1] not in self.stop_token_ids and len(tokens) < limit:
            index = 2 * (prompt_length + len(tokens) - 1)
            accepted, *predicted = self.run(
                self.round,
                torch.tensor([tokens[-1]]).cuda(),
                self.aligned_positions[index : index + 1],
            ).tolist()
            rounds += 1
            for token in predicted[: accepted + 1]:
                tokens.append(token)
                if token in self.stop_token_ids:
                    break
        decoded = time.perf_counter()
        text = self.tokenizer.decode(
            [token for token in tokens if token not in self.stop_token_ids],
            skip_special_tokens=False,
        )
        return Transcription(
            text=" ".join(text.split("<asr_text>")[-1].split()),
            encode_ms=1e3 * (encoded - started),
            prefill_ms=1e3 * (prefilled - encoded),
            decode_ms=1e3 * (decoded - prefilled),
            tokens=len(tokens),
            rounds=rounds,
        )


def load_clips(folder: Path) -> Iterator[Clip]:
    for subset in ("corpus", "joined"):
        metadata = (folder / subset / "metadata.jsonl").read_text(encoding="utf-8")
        for line in metadata.splitlines():
            row = json.loads(line)
            yield Clip(
                path=folder / subset / row["file_name"],
                seconds=row["duration"],
                reference=row["reference"],
            )


def split_units(text: str) -> list[str]:
    """Chinese characters and words of other languages, without the times and speakers that MOSS-Transcribe-Diarize sometimes adds."""
    text = re.sub(r"\[(\d+[.,]\d+|S\d+)\]", " ", text)
    return re.findall(r"[一-鿿]|[a-z0-9']+", text.lower())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="folder of the exported programs")
    parser.add_argument("--rounds", type=int, default=3, help="passes over the clips")
    parser.add_argument("--every", type=int, default=1, help="use every n-th clip")
    parser.add_argument("--output", type=Path, help="write every result to this JSONL")
    arguments = parser.parse_args()

    corpus = Path(
        snapshot_download(CORPUS, repo_type="dataset", revision=CORPUS_REVISION)
    )
    clips = list(load_clips(corpus))[:: arguments.every]
    recordings = [soundfile.read(clip.path, dtype="float32")[0] for clip in clips]
    free_before, _ = torch.cuda.mem_get_info()
    started = time.perf_counter()
    recognizer = Recognizer(arguments.folder)
    load_seconds = time.perf_counter() - started
    started = time.perf_counter()
    recognizer.transcribe(recordings[0])
    first_seconds = time.perf_counter() - started
    for i in sorted(range(len(clips)), key=lambda i: clips[i].seconds)[
        :: len(clips) // 8 or 1
    ]:
        recognizer.transcribe(recordings[i])

    results = [
        [recognizer.transcribe(samples) for samples in recordings]
        for _ in range(arguments.rounds)
    ]
    free_after, _ = torch.cuda.mem_get_info()
    if arguments.output:
        with arguments.output.open("w", encoding="utf-8") as file:
            for clip, *transcriptions in zip(clips, *results):
                row = {"clip": clip.path.name, "seconds": clip.seconds}
                row["results"] = [asdict(result) for result in transcriptions]
                file.write(json.dumps(row, ensure_ascii=False) + "\n")

    def median_ms(clip_index: int, stage: str) -> float:
        return statistics.median(getattr(run[clip_index], stage) for run in results)

    totals = [median_ms(i, "total_ms") for i in range(len(clips))]
    stages = [
        statistics.mean(median_ms(i, stage) for i in range(len(clips)))
        for stage in ("encode_ms", "prefill_ms", "decode_ms")
    ]
    errors = units = 0
    for clip, result in zip(clips, results[-1]):
        reference = split_units(clip.reference)
        units += len(reference)
        errors += Levenshtein.distance(reference, split_units(result.text))
    gpu = subprocess.run(
        [
            "nvidia-smi",
            f"--id=GPU-{torch.cuda.get_device_properties(0).uuid}",
            "--query-gpu=name,driver_version",
            "--format=csv,noheader",
        ],
        capture_output=True,
        check=True,
        text=True,
    ).stdout.strip()
    print(f"\n| {arguments.folder.name} | {gpu} |\n|---|---|")
    print(
        f"| Mean / median per clip | {statistics.mean(totals):.1f} / {statistics.median(totals):.1f} ms |"
    )
    print(
        "| Encode / prefill / decode | "
        + " / ".join(f"{x:.1f}" for x in stages)
        + " ms |"
    )
    for low, high in LENGTH_BUCKETS_SECONDS:
        bucket = [t for t, c in zip(totals, clips) if low <= c.seconds < high]
        if bucket:
            print(
                f"| {low}-{high} s of audio | {statistics.mean(bucket):.1f} ms ({len(bucket)} clips) |"
            )
    print(f"| Error rate | {100 * errors / units:.2f}% |")
    print(f"| Load / first request | {load_seconds:.1f} / {first_seconds:.1f} s |")
    print(f"| GPU memory | {(free_before - free_after) / 2**20:.0f} MiB |")


if __name__ == "__main__":
    main()

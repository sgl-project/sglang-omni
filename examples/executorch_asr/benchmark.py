"""Time exported speech recognition programs on one NVIDIA GPU, one request at a time."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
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
MAX_PROPOSED_TOKENS = 32
GUESS_SEARCH_TOKENS = 16
PREFILL_STEP_ROWS = 32
SHORT_ENCODER_STEP_FRAMES = 40
CORPUS = "XXXXRT/qwen3-asr-test-corpus"
CORPUS_REVISION = "f9feac766b68130358bc889d97d61cfb58fa3702"
LENGTH_BUCKETS_SECONDS = ((0, 5), (5, 10), (10, 20), (20, 32), (32, 100))
# note (XXXXRT): one of the model's official prompts. Asked for plain text, MOSS sometimes translates a recording that mixes languages or is longer than its encoder takes at once, or stops after a few words.
MOSS_PROMPT = "转录为文本，使用 [S01] [S02] [S03]等说话人标签。"
MOSS_TAG = re.compile(r"\[(?:\d+\.\d+|S\d+)\]")


@dataclass(kw_only=True)
class Clip:
    path: Path
    samples: np.ndarray
    seconds: float
    reference: str


@dataclass(kw_only=True)
class Transcription:
    text: str
    encode_ms: float
    prefill_ms: float
    decode_ms: float
    tokens: list[int]
    rounds: int

    @property
    def total_ms(self) -> float:
        return self.encode_ms + self.prefill_ms + self.decode_ms


@dataclass(kw_only=True)
class ThinnedWindow:
    """What MossShortEncoder needs to know about a 30 s window, by where its silence starts."""

    encoder: Method
    is_fixed: bool
    dense_frames: int
    samples: int
    sources: torch.Tensor
    positions: torch.Tensor
    log_counts: torch.Tensor

    @classmethod
    def with_silence_after(
        cls, dense_frames: int, encoder: Method, is_fixed: bool = False
    ) -> "ThinnedWindow":
        """Keep the first dense_frames of 1500 frames and one of every eight after them."""
        starts = [*range(dense_frames), *range(dense_frames, 1500, 8)]
        ends = [*starts[1:], 1500]
        positions = [(start + end) // 2 for start, end in zip(starts, ends)]
        log_counts = [math.log(end - start) for start, end in zip(starts, ends)]
        # note (XXXXRT): silence differs from frame to frame only in its position, so 40 frames of it are enough.
        computed_frames = dense_frames + 40
        return cls(
            encoder=encoder,
            is_fixed=is_fixed,
            dense_frames=dense_frames,
            samples=computed_frames * 320,
            sources=torch.tensor(positions).clamp(max=computed_frames - 2).cuda(),
            positions=torch.tensor(positions).cuda(),
            log_counts=torch.tensor(log_counts, dtype=torch.bfloat16).cuda(),
        )


@dataclass(kw_only=True)
class FixedPrefill:
    """A prefill for one number of rows, whose kernels a CUDA graph starts together."""

    rows: int
    method: Method


class Guesses:
    """Tokens of an earlier transcription, which often differs from the final one in only a few places."""

    def __init__(self, tokens: Sequence[int]) -> None:
        self.tokens = list(tokens)
        self.next = 0
        self.has_failed = False

    def accept(self, proposed: list[int], predicted: list[int]) -> int:
        """The number of proposed tokens that the model predicted."""
        accepted = next(
            (i for i, token in enumerate(proposed) if token != predicted[i]),
            len(proposed),
        )
        self.next += accepted
        self.has_failed = accepted == 0
        return accepted

    def propose(self, tokens: list[int], room: int) -> list[int]:
        """The guesses after the place near the last one used where the last two tokens occur."""
        # note (XXXXRT): after a proposal of which nothing held, the draft goes first.
        if self.has_failed:
            self.has_failed = False
            return []
        first = max(1, self.next - GUESS_SEARCH_TOKENS)
        last = min(len(self.tokens) - 1, self.next + GUESS_SEARCH_TOKENS)
        matches = [
            i for i in range(first, last) if self.tokens[i - 1 : i + 1] == tokens[-2:]
        ]
        if not matches:
            return []
        self.next = min(matches, key=lambda i: abs(i - self.next)) + 1
        return self.tokens[self.next : self.next + min(MAX_PROPOSED_TOKENS, room)]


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

    def __init__(
        self,
        folder: Path,
        uses_cuda_graph: bool = True,
        uses_fixed_lengths: bool = True,
    ) -> None:
        settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
        self.is_moss = settings["model"] == "moss-transcribe-diarize"
        self.cache_length: int = settings["cache_length"]
        self.encoder_windows: int = settings["encoder_windows"]
        self.most_rows: int = settings["prefill_rows"]
        system = "windows" if sys.platform == "win32" else "linux"
        if system == "windows":
            load_windows_backend()
        # note (XXXXRT): only a CUDA graph makes a fixed length faster than the exact one. Older programs have no fixed lengths.
        fixed_rows: list[int] = []
        fixed_frames: list[int] = []
        if uses_cuda_graph and uses_fixed_lengths:
            fixed_rows = settings.get("fixed_rows", [])
            fixed_frames = settings.get("fixed_frames", [])
        graph_methods = ["round", *(["encode_one"] if fixed_rows else [])]
        graph_methods += [f"prefill_{rows}" for rows in fixed_rows]
        graph_methods += [f"encode_short_{frames}" for frames in fixed_frames]
        runtime = Runtime.get()
        options: list[dict[str, bool | str]] = [{"weight_sharing_across_methods": True}]
        if uses_cuda_graph:
            options.append({"enable_cuda_graph_for_method": ",".join(graph_methods)})
        for option in options:
            runtime.backend_registry.set_option("CudaBackend", option)
        # note (XXXXRT): a method does not keep the program it came from alive.
        self.programs: list[Program] = [
            runtime.load_program(
                folder / system / f"{name}.pte", data_path=folder / f"{name}.ptd"
            )
            for name in ("encoder", "decoder")
        ]
        self.encoder = self.programs[0].load_method("encode")
        self.one_window_encoder = self.encoder
        if fixed_rows:
            self.one_window_encoder = self.programs[0].load_method("encode_one")
        self.prefill = self.programs[1].load_method("prefill")
        self.round = self.programs[1].load_method("round")
        self.positions = torch.arange(self.cache_length, device="cuda")
        # note (XXXXRT): the programs expect 16-byte aligned inputs, so each position is stored twice.
        self.aligned_positions = self.positions.repeat_interleave(2)
        self.fixed_prefills: dict[int, FixedPrefill] = {}
        self.fixed_output_rows = 0
        if fixed_rows:
            self.fixed_output_rows = settings["fixed_output_rows"]
            self.choose_prefills(fixed_rows, settings["hidden_size"])
        # note (XXXXRT): programs exported before encode_short was added do not have this setting.
        self.short_rows: int = settings.get("short_rows", 0)
        self.thinned_windows: dict[int, ThinnedWindow] = {}
        if self.short_rows:
            self.choose_thinned_windows(fixed_frames)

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
        self.forget()

    def choose_prefills(self, fixed_rows: list[int], hidden_size: int) -> None:
        """Find the numbers of rows for which this GPU runs a fixed length faster than the exact one."""
        longest = fixed_rows[-1]
        token_ids = torch.zeros(1, longest, dtype=torch.long, device="cuda")
        audio = torch.zeros(longest, hidden_size, dtype=torch.bfloat16, device="cuda")
        audio_rows = torch.full((longest,), -1, device="cuda")

        def shortest_ms(method: Method, rows: int, output_rows: int) -> float:
            return self.shortest_ms(
                method,
                token_ids[:, :rows],
                audio[:rows],
                audio_rows[:rows],
                self.positions[:rows],
                self.positions[:output_rows],
            )

        steps = range(PREFILL_STEP_ROWS, longest + 1, PREFILL_STEP_ROWS)
        # note (XXXXRT): twice, because an idle GPU needs some work before it runs at full speed.
        for _ in range(2):
            exact_ms = {rows: shortest_ms(self.prefill, rows, 1) for rows in steps}
        shorter = 0
        for fixed in fixed_rows:
            method = self.programs[1].load_method(f"prefill_{fixed}")
            fixed_ms = shortest_ms(method, fixed, self.fixed_output_rows)
            for rows in range(
                shorter + PREFILL_STEP_ROWS, fixed + 1, PREFILL_STEP_ROWS
            ):
                if fixed_ms < exact_ms[rows]:
                    self.fixed_prefills[rows] = FixedPrefill(rows=fixed, method=method)
            shorter = fixed

    def choose_thinned_windows(self, fixed_frames: list[int]) -> None:
        """Find the fastest encoder on this GPU for every place where the silence of a window can start."""
        fixed_windows = [
            ThinnedWindow.with_silence_after(
                frames, self.programs[0].load_method(f"encode_short_{frames}"), True
            )
            for frames in fixed_frames
        ]
        fixed_ms = [self.window_ms(window) for window in fixed_windows]
        encoder = self.programs[0].load_method("encode_short")
        step = SHORT_ENCODER_STEP_FRAMES
        for frames in range(step, 4 * self.short_rows + 12 + step, step):
            window = ThinnedWindow.with_silence_after(frames, encoder)
            longer = [i for i, x in enumerate(fixed_frames) if x >= frames]
            if longer and fixed_ms[longer[0]] < self.window_ms(window):
                window = fixed_windows[longer[0]]
            self.thinned_windows[frames] = window

    def window_ms(self, window: ThinnedWindow) -> float:
        mel_frames = window.samples // 160
        return self.shortest_ms(
            window.encoder,
            torch.zeros(1, 80, mel_frames, dtype=torch.bfloat16, device="cuda"),
            window.sources,
            window.positions,
            window.log_counts,
            self.positions[: window.dense_frames - 12],
        )

    def shortest_ms(self, method: Method, *inputs: torch.Tensor) -> float:
        """The shortest of six calls; a CUDA graph is ready after the third."""
        calls_ms = []
        for _ in range(6):
            torch.cuda.synchronize()
            started = time.perf_counter()
            self.run(method, *inputs)
            torch.cuda.synchronize()
            calls_ms.append(1e3 * (time.perf_counter() - started))
        return min(calls_ms)

    def forget(self) -> None:
        """Reuse nothing of the previous recording."""
        self.held_windows = torch.empty(0)
        self.held_audio: list[torch.Tensor] = []

    def tokenize(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def run(self, method: Method, *inputs: torch.Tensor) -> torch.Tensor:
        """Run a program; its next call reuses the memory of the output."""
        return method.execute(list(inputs), clone_outputs=False)[0]

    def encode_windows(self, *inputs: torch.Tensor) -> torch.Tensor:
        is_one = len(inputs[0]) == 1
        return self.run(self.one_window_encoder if is_one else self.encoder, *inputs)

    def last_moss_window(self, samples: torch.Tensor) -> torch.Tensor:
        """Audio rows of the last 30 s window, whose silence is left out where that is faster."""
        rows = max(2, -(-len(samples) // 1280))
        if rows > self.short_rows:
            padded = F.pad(samples, (0, 30 * SAMPLE_RATE - len(samples)))
            return self.encode_windows(self.log_mel(padded[None]))[:rows]
        audio_frames = 4 * rows
        step = SHORT_ENCODER_STEP_FRAMES
        # note (XXXXRT): at least 12 frames, 0.24 s, of the silence are kept in full.
        window = self.thinned_windows[-(-(audio_frames + 12) // step) * step]
        if window.is_fixed:
            audio_frames = window.dense_frames - 12
        padded = F.pad(samples, (0, window.samples - len(samples)))
        return self.run(
            window.encoder,
            self.log_mel(padded[None]),
            window.sources,
            window.positions,
            window.log_counts,
            self.positions[:audio_frames],
        )[:rows]

    def encode_moss(self, samples: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Audio rows of a recording, and how many of them the previous recording had too."""
        size = 30 * SAMPLE_RATE
        whole = max(0, len(samples) - 1) // size
        windows = samples[: whole * size].view(whole, size)
        held = self.hold(windows)
        for first in range(held, whole, self.encoder_windows):
            mel = self.log_mel(windows[first : first + self.encoder_windows])
            self.held_audio.append(self.encode_windows(mel).clone())
        last = self.last_moss_window(samples[whole * size :])
        return torch.cat((*self.held_audio, last)), held * 375

    def encode_qwen(self, samples: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Audio rows of a recording, and how many of them the previous recording had too."""
        mel = self.log_mel(samples)
        frames = mel.shape[1]
        whole = frames // 800
        last_frames = frames - 800 * whole
        windows = -(-frames // 800)
        mel = F.pad(mel, (0, windows * 800 - frames)).view(128, windows, 800)
        mel = mel.transpose(0, 1).contiguous()
        held = self.hold(mel[:whole])
        row_counts = torch.full((windows,), 104, device="cuda")
        last_rows = last_frames // 100 * 13 + -(-(last_frames % 100) // 8)
        if last_frames:
            row_counts[-1] = last_rows
        encoded = [
            self.encode_windows(
                mel[first : first + self.encoder_windows].clone(),
                row_counts[first : first + self.encoder_windows].clone(),
            ).clone()
            for first in range(held, windows, self.encoder_windows)
        ]
        audio = torch.cat((*self.held_audio, *encoded))
        self.held_audio = [audio[: whole * 104]]
        return audio[: whole * 104 + last_rows], held * 104

    def hold(self, windows: torch.Tensor) -> int:
        """Remember the whole windows of a recording and return how many of the first ones are unchanged."""
        same = min(len(windows), len(self.held_windows))
        while same and not torch.equal(windows[:same], self.held_windows[:same]):
            same -= 1
        rows = same * (375 if self.is_moss else 104)
        self.held_audio = [torch.cat(self.held_audio)[:rows]] if same else []
        self.held_windows = windows.clone()
        return same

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

    def prefill_tokens(
        self,
        token_ids: list[int],
        audio: torch.Tensor,
        audio_rows: list[int],
        start: int,
        outputs: int,
    ) -> list[int]:
        """Store token_ids from position start on and return the token after each of the last outputs ones."""
        end = len(token_ids)
        if end > self.most_rows:
            # The last step has all the rows whose outputs are asked for.
            count = min(self.most_rows, end - max(2, outputs))
            self.prefill_tokens(
                token_ids[:count], audio, audio_rows[:count], start, outputs=1
            )
            return self.prefill_tokens(
                token_ids[count:], audio, audio_rows[count:], start + count, outputs
            )
        first_output = end - outputs
        # Only the audio of these rows, and the two that the programs need at least.
        first_audio = next((row for row in audio_rows if row >= 0), 0)
        first_audio = min(first_audio, len(audio) - 2)
        audio = audio[first_audio : max(first_audio + 2, max(audio_rows) + 1)]
        audio_rows = [row - first_audio if row >= 0 else -1 for row in audio_rows]
        fixed = self.fixed_prefills.get(
            -(-end // PREFILL_STEP_ROWS) * PREFILL_STEP_ROWS
        )
        if (
            fixed is None
            or outputs > self.fixed_output_rows
            or start + fixed.rows > self.cache_length
        ):
            inputs = torch.tensor([token_ids, audio_rows]).cuda()
            return self.run(
                self.prefill,
                inputs[:1].contiguous(),
                audio,
                inputs[1].clone(),
                self.positions[start : start + end].clone(),
                self.positions[first_output:end].clone(),
            ).tolist()
        # note (XXXXRT): the rows after the end are filler, which later calls overwrite before anything reads it.
        filler = fixed.rows - end
        inputs = torch.tensor(
            [token_ids + [0] * filler, audio_rows + [-1] * filler]
        ).cuda()
        output_rows = self.positions[
            first_output : first_output + self.fixed_output_rows
        ]
        return self.run(
            fixed.method,
            inputs[:1].contiguous(),
            F.pad(audio, (0, 0, 0, fixed.rows - len(audio))),
            inputs[1].clone(),
            self.positions[start : start + fixed.rows].clone(),
            output_rows.clamp(max=fixed.rows - 1),
        ).tolist()[:outputs]

    @torch.no_grad()
    def transcribe(
        self,
        samples: np.ndarray,
        guess: Sequence[int] = (),
        time_limit_ms: float = math.inf,
    ) -> Transcription:
        """Transcribe a recording, or as much of it as the time limit allows; guess holds the tokens of an earlier transcription of its beginning."""
        started = time.perf_counter()
        waveform = torch.from_numpy(samples).cuda()
        encode = self.encode_moss if self.is_moss else self.encode_qwen
        audio, held_rows = encode(waveform)
        torch.cuda.synchronize()
        encoded = time.perf_counter()

        prompt, prompt_audio_rows = self.prompt(len(audio))
        prompt_length = len(prompt)
        # note (XXXXRT): the caches still hold the prompt of the previous recording up to its last row that is unchanged.
        start = prompt_audio_rows.index(held_rows - 1) + 1 if held_rows else 0
        guesses = Guesses(guess[: self.cache_length - prompt_length - 9])
        predicted = self.prefill_tokens(
            [*prompt[start:], *guesses.tokens],
            audio,
            prompt_audio_rows[start:] + [-1] * len(guesses.tokens),
            start=start,
            outputs=len(guesses.tokens) + 1,
        )
        tokens = predicted[: guesses.accept(guesses.tokens, predicted) + 1]
        prefilled = time.perf_counter()

        expected = max(256, int(len(samples) / SAMPLE_RATE * 28) + 64)
        limit = min(expected, self.cache_length - prompt_length - 9)
        rounds = 0
        while tokens[-1] not in self.stop_token_ids and len(tokens) < limit:
            if 1e3 * (time.perf_counter() - started) > time_limit_ms:
                break
            position = prompt_length + len(tokens) - 1
            proposed = guesses.propose(tokens, self.cache_length - position - 1)
            if proposed:
                predicted = self.prefill_tokens(
                    [tokens[-1], *proposed],
                    audio,
                    [-1] * (len(proposed) + 1),
                    start=position,
                    outputs=len(proposed) + 1,
                )
                accepted = guesses.accept(proposed, predicted)
            else:
                accepted, *predicted = self.run(
                    self.round,
                    torch.tensor([tokens[-1]]).cuda(),
                    self.aligned_positions[2 * position : 2 * position + 1],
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
        if self.is_moss:
            text = MOSS_TAG.sub(" ", text)
        return Transcription(
            text=" ".join(text.split("<asr_text>")[-1].split()),
            encode_ms=1e3 * (encoded - started),
            prefill_ms=1e3 * (prefilled - encoded),
            decode_ms=1e3 * (decoded - prefilled),
            tokens=tokens,
            rounds=rounds,
        )


def load_clips(every: int) -> list[Clip]:
    """Every n-th clip of the test corpus, which is downloaded first if it is missing."""
    folder = Path(
        snapshot_download(CORPUS, repo_type="dataset", revision=CORPUS_REVISION)
    )
    clips = []
    for subset in ("corpus", "joined"):
        metadata = (folder / subset / "metadata.jsonl").read_text(encoding="utf-8")
        for line in metadata.splitlines():
            row = json.loads(line)
            path = folder / subset / row["file_name"]
            clips.append(
                Clip(
                    path=path,
                    samples=soundfile.read(path, dtype="float32")[0],
                    seconds=row["duration"],
                    reference=row["reference"],
                )
            )
    return clips[::every]


def spread_by_length(clips: list[Clip]) -> list[Clip]:
    """About eight clips from the shortest to the longest, to warm up with."""
    return sorted(clips, key=lambda clip: clip.seconds)[:: len(clips) // 8 or 1]


def split_units(text: str) -> list[str]:
    """Chinese characters and words of other languages, without the times and speakers that MOSS-Transcribe-Diarize sometimes adds."""
    text = re.sub(r"\[(\d+[.,]\d+|S\d+)\]", " ", text)
    return re.findall(r"[一-鿿]|[a-z0-9']+", text.lower())


def error_rate(clips: list[Clip], texts: list[str]) -> float:
    """Wrong characters and words in percent of those in the references."""
    errors = units = 0
    for clip, text in zip(clips, texts):
        reference = split_units(clip.reference)
        units += len(reference)
        errors += Levenshtein.distance(reference, split_units(text))
    return 100 * errors / units


def gpu_name() -> str:
    """Name and driver version of the GPU in use."""
    return subprocess.run(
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="folder of the exported programs")
    parser.add_argument(
        "--no-cuda-graph", action="store_true", help="start every kernel separately"
    )
    parser.add_argument("--rounds", type=int, default=3, help="passes over the clips")
    parser.add_argument("--every", type=int, default=1, help="use every n-th clip")
    parser.add_argument("--output", type=Path, help="write every result to this JSONL")
    arguments = parser.parse_args()

    clips = load_clips(arguments.every)
    free_before, _ = torch.cuda.mem_get_info()
    started = time.perf_counter()
    recognizer = Recognizer(arguments.folder, not arguments.no_cuda_graph)
    load_seconds = time.perf_counter() - started
    started = time.perf_counter()
    recognizer.transcribe(clips[0].samples)
    first_seconds = time.perf_counter() - started
    for clip in spread_by_length(clips):
        recognizer.transcribe(clip.samples)

    results: list[list[Transcription]] = []
    for _ in range(arguments.rounds):
        results.append([])
        for clip in clips:
            recognizer.forget()
            results[-1].append(recognizer.transcribe(clip.samples))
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
    errors = error_rate(clips, [result.text for result in results[-1]])
    print(f"\n| {arguments.folder.name} | {gpu_name()} |\n|---|---|")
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
    print(f"| Error rate | {errors:.2f}% |")
    print(f"| Load / first request | {load_seconds:.1f} / {first_seconds:.1f} s |")
    print(f"| GPU memory | {(free_before - free_after) / 2**20:.0f} MiB |")


if __name__ == "__main__":
    main()

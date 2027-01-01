#!/usr/bin/env python3
"""
Local real-device diagnostic corpus regression evaluator for Voxt iOS.

Runs strictly against a user-local directory outside git (default:
$VOXT_PRIVATE_EVAL_DIR or $HOME/.local/share/voxt-private-eval) so private
recordings are never committed while every past real-device failure case
becomes a permanent quantitative regression gate.

Modes:
  default       Fast audio capture-health regression (zero-gating & clipping).
  --dsp         Also runs production Go AdaptiveFrontEnd (`Voxt/cmd/voxt-dsp-eval`)
                on every clean clip and verifies zero clipping, zero newly-introduced
                zero-gating, and real-time DSP latency (RTF < 0.20).
  --asr         Runs raw + Go-DSP-cleaned audio through an ASR backend (`mlx` or
                `openai-compat`) and enforces CER regression redlines against
                `$VOXT_PRIVATE_EVAL_DIR/asr_baseline.json`.
  --update-baseline
                With `--asr`, writes the measured transcripts/CER baseline to
                `$VOXT_PRIVATE_EVAL_DIR/asr_baseline.json` (strictly outside git).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
import wave
from pathlib import Path

ZERO_THRESHOLD = 1e-4  # ~ -80 dBFS hard digital-zero gate floor
MOSS_TAG_RE = re.compile(r"\[(?:\d+(?:\.\d+)?|S\d+|spk\d+)\]", re.IGNORECASE)
PUNCT_SPACE_RE = re.compile(
    r"[\s\.,!?;:'\"()\[\]{}\-—–…，。！？；：、“”‘’（）【】《》、·]+"
)


def analyze_wav(path: Path) -> dict:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if sw != 2 or nframes == 0 or sr <= 0:
        raise ValueError(
            f"Unsupported WAV format in {path.name}: sr={sr} ch={ch} sw={sw} n={nframes}"
        )
    ints = struct.unpack(f"<{nframes * ch}h", raw)
    samples = (
        [ints[i] / 32768.0 for i in range(0, len(ints), ch)]
        if ch > 1
        else [x / 32768.0 for x in ints]
    )

    n = len(samples)
    zero_count = 0
    clipped = 0
    sum_sq = 0.0
    max_abs = 0.0
    for s in samples:
        a = abs(s)
        sum_sq += s * s
        if a > max_abs:
            max_abs = a
        if a >= 0.99:
            clipped += 1
        if a < ZERO_THRESHOLD:
            zero_count += 1

    exact_zero_pct = (zero_count / n) * 100.0
    frame_len = max(sr // 100, 1)  # 10 ms frames
    max_run_frames = 0
    cur_run = 0
    for start in range(0, n - frame_len + 1, frame_len):
        peak = 0.0
        for s in samples[start : start + frame_len]:
            a = abs(s)
            if a > peak:
                peak = a
        if peak < ZERO_THRESHOLD:
            cur_run += 1
            if cur_run > max_run_frames:
                max_run_frames = cur_run
        else:
            cur_run = 0
    max_zero_run_ms = max_run_frames * 10

    zero_gated = (
        max_zero_run_ms >= 180 and exact_zero_pct >= 10.0
    ) or max_zero_run_ms >= 300
    rms = math.sqrt(sum_sq / n)
    rms_db = max(20.0 * math.log10(rms), -120.0) if rms > 0 else -120.0
    return {
        "durSec": round(n / sr, 2),
        "rmsDB": round(rms_db, 1),
        "clipped": clipped,
        "exactZeroPct": round(exact_zero_pct, 1),
        "maxZeroRunMs": max_zero_run_ms,
        "zeroGated": zero_gated,
    }


def normalize_text(text: str) -> str:
    cleaned = MOSS_TAG_RE.sub("", text or "")
    cleaned = PUNCT_SPACE_RE.sub("", cleaned).lower()
    return cleaned


def cer(ref: str, hyp: str) -> float:
    r = normalize_text(ref)
    h = normalize_text(hyp)
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        curr = [i] + [0] * len(h)
        for j, hc in enumerate(h, 1):
            cost = 0 if rc == hc else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1] / len(r)


def normalize_words(text: str) -> list[str]:
    cleaned = MOSS_TAG_RE.sub("", text or "")
    cleaned = re.sub(
        r"[\.,!?;:'\"()\[\]{}\-—–…，。！？；：、“”‘’（）【】《》、·]+", " ", cleaned
    ).lower()
    return [w for w in cleaned.split() if w]


def wer(ref: str, hyp: str) -> float:
    r = normalize_words(ref)
    h = normalize_words(hyp)
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        curr = [i] + [0] * len(h)
        for j, hw in enumerate(h, 1):
            cost = 0 if rw == hw else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1] / len(r)


def build_dsp_cli(voxt_dir: Path, tmp_dir: Path) -> Path:
    bin_path = tmp_dir / "voxt-dsp-eval"
    subprocess.run(
        ["go", "build", "-o", str(bin_path), "./cmd/voxt-dsp-eval"],
        cwd=str(voxt_dir),
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return bin_path


def run_dsp_cli(bin_path: Path, in_wav: Path, out_wav: Path) -> dict:
    proc = subprocess.run(
        [str(bin_path), "-in", str(in_wav), "-out", str(out_wav)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return json.loads(proc.stdout)


def post_audio_openai_compat(
    endpoint: str, model: str, wav_path: Path, api_key: str = ""
) -> str:
    boundary = uuid.uuid4().hex
    data = wav_path.read_bytes()
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{model}\r\n'.encode(),
        f'--{boundary}\r\nContent-Disposition: form-data; name="response_format"\r\n\r\njson\r\n'.encode(),
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{wav_path.name}"\r\n'
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode()
        + data
        + b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ]
    body = b"".join(parts)
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(endpoint, data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return payload.get("text", "")


class LocalMLXMTDServer:
    def __init__(self, bin_path: Path, model_path: Path, port: int = 18769):
        self.bin_path = bin_path
        self.model_path = model_path
        self.port = port
        self.proc: subprocess.Popen | None = None
        self.log_file = None

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1/audio/transcriptions"

    def __enter__(self) -> "LocalMLXMTDServer":
        log_path = (
            Path(tempfile.gettempdir()) / f"voxt-private-eval-mlx-{self.port}.log"
        )
        self.log_file = open(log_path, "w")
        self.proc = subprocess.Popen(
            [
                str(self.bin_path),
                "--model-path",
                str(self.model_path),
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
            ],
            stdout=self.log_file,
            stderr=subprocess.STDOUT,
        )
        for _ in range(90):
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{self.port}/health", timeout=1
                ) as resp:
                    if resp.status == 200:
                        return self
            except Exception:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"Local MLX server exited early; see {log_path}")
                time.sleep(0.5)
        raise TimeoutError(f"Local MLX server did not become healthy; see {log_path}")

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
        if self.log_file is not None:
            self.log_file.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Voxt local private real-device regression evaluator"
    )
    parser.add_argument(
        "--dsp",
        action="store_true",
        help="Run production Go AdaptiveFrontEnd DSP verification",
    )
    parser.add_argument(
        "--asr",
        action="store_true",
        help="Run raw + DSP ASR CER regression against baseline",
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Update local private ASR baseline JSON",
    )
    parser.add_argument("--backend", choices=["mlx", "openai-compat"], default="mlx")
    parser.add_argument(
        "--endpoint",
        default="",
        help="OpenAI-compatible transcription URL (for --backend openai-compat)",
    )
    parser.add_argument("--model", default="moss-transcribe-diarize")
    parser.add_argument(
        "--max-clip-cer-delta",
        type=float,
        default=0.03,
        help="Max allowed per-clip CER regression",
    )
    parser.add_argument(
        "--max-avg-cer-delta",
        type=float,
        default=0.01,
        help="Max allowed mean CER regression",
    )
    parser.add_argument(
        "--max-gt-cer",
        type=float,
        default=0.25,
        help="Max allowed ground-truth CER when clip has groundTruth",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail non-zero if private eval manifest is missing or has 0 cases",
    )
    args = parser.parse_args()

    if args.asr:
        args.dsp = True

    env_dir = os.environ.get("VOXT_PRIVATE_EVAL_DIR", "").strip()
    corpus_dir = (
        Path(env_dir)
        if env_dir
        else (Path.home() / ".local" / "share" / "voxt-private-eval")
    )
    manifest_path = corpus_dir / "capture_health_manifest.json"
    if not manifest_path.is_file():
        if args.strict:
            print(
                f"FAIL: missing local private eval manifest at {manifest_path} (--strict)",
                file=sys.stderr,
            )
            return 1
        print(f"SKIP: no local private eval manifest at {manifest_path}")
        return 0

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = manifest.get("cases", [])
    if not cases:
        if args.strict:
            print(
                f"FAIL: private eval manifest at {manifest_path} has 0 cases (--strict)",
                file=sys.stderr,
            )
            return 1
        print("SKIP: private eval manifest has 0 cases")
        return 0

    voxt_dir = Path(__file__).resolve().parents[2]
    failures: list[str] = []
    cleaned_map: dict[str, tuple[Path, dict]] = {}

    with tempfile.TemporaryDirectory(prefix="voxt-private-eval-") as td:
        tmp_dir = Path(td)
        dsp_bin = build_dsp_cli(voxt_dir, tmp_dir) if args.dsp else None

        print("=== Private Corpus Audio-Health & DSP Eval ===")
        for case in cases:
            rel = case["file"]
            wav_path = corpus_dir / rel
            if not wav_path.is_file():
                failures.append(f"{rel}: missing file")
                continue
            metrics = analyze_wav(wav_path)
            exp_gated = bool(case.get("expectZeroGated", False))
            ok = metrics["zeroGated"] == exp_gated

            dsp_note = ""
            if dsp_bin is not None and not exp_gated:
                out_wav = tmp_dir / f"cleaned_{Path(rel).name}"
                dsp_res = run_dsp_cli(dsp_bin, wav_path, out_wav)
                rep = dsp_res.get("report", {})
                post_health = analyze_wav(out_wav)
                cleaned_map[rel] = (out_wav, rep)
                dsp_rtf = float(rep.get("rtf", 0.0) or 0.0)
                post_clipped = int(post_health["clipped"])
                raw_clipped = int(metrics["clipped"])
                # DSP limiter must prevent newly-introduced clipping on unclipped recordings
                # (and never worsen already-hot recordings by more than tiny HPF overshoot).
                new_clips_ok = (
                    (post_clipped == 0)
                    if raw_clipped == 0
                    else (post_clipped <= raw_clipped + 20)
                )
                dsp_ok = (
                    (not post_health["zeroGated"]) and new_clips_ok and dsp_rtf < 0.20
                )
                if not dsp_ok:
                    ok = False
                    failures.append(
                        f"{rel}: DSP regression (postZeroGated={post_health['zeroGated']} "
                        f"rawClipped={raw_clipped} postClipped={post_clipped} dspRTF={dsp_rtf:.3f})"
                    )
                dsp_note = (
                    f" | dsp: bypass={rep.get('denoiseBypassed')} wet={rep.get('denoiseWetMix', 0):.2f} "
                    f"gain={rep.get('gainDB', 0):+.1f}dB clip={raw_clipped}->{post_clipped} rtf={dsp_rtf:.3f}"
                )

            tag = "PASS" if ok else "FAIL"
            print(
                f"  [{tag}] {rel:28s} dur={metrics['durSec']:5.2f}s "
                f"zero={metrics['exactZeroPct']:5.1f}% run={metrics['maxZeroRunMs']:4d}ms "
                f"gated={str(metrics['zeroGated']):5s}{dsp_note}"
            )
            if metrics["zeroGated"] != exp_gated:
                failures.append(
                    f"{rel}: zeroGated={metrics['zeroGated']} expected={exp_gated} "
                    f"(exactZeroPct={metrics['exactZeroPct']}%, maxZeroRunMs={metrics['maxZeroRunMs']}ms)"
                )

        if args.asr and not failures:
            print("=== Private Corpus ASR (Raw vs Go-DSP) CER Regression Eval ===")
            baseline_path = corpus_dir / "asr_baseline.json"
            existing_baseline = (
                json.loads(baseline_path.read_text(encoding="utf-8"))
                if baseline_path.is_file()
                else {}
            )
            baseline_entries = existing_baseline.get("clips", {})

            def run_asr_pass(endpoint: str, api_key: str) -> None:
                measured_clips: dict[str, dict] = {}
                dsp_vs_raw_cers: list[float] = []
                dsp_vs_base_deltas: list[float] = []

                for case in cases:
                    rel = case["file"]
                    if case.get("expectZeroGated", False):
                        continue
                    wav_path = corpus_dir / rel
                    cleaned_wav, rep = cleaned_map[rel]
                    raw_text = post_audio_openai_compat(
                        endpoint, args.model, wav_path, api_key
                    )
                    dsp_text = post_audio_openai_compat(
                        endpoint, args.model, cleaned_wav, api_key
                    )
                    drift_raw_vs_dsp = cer(raw_text, dsp_text)
                    dsp_vs_raw_cers.append(drift_raw_vs_dsp)

                    measured_clips[rel] = {
                        "rawChars": len(normalize_text(raw_text)),
                        "dspChars": len(normalize_text(dsp_text)),
                        "dspVsRawCER": round(drift_raw_vs_dsp, 4),
                        "bypassed": bool(rep.get("denoiseBypassed", False)),
                        "rawRef": raw_text,
                        "dspRef": dsp_text,
                    }

                    ground_truth = str(case.get("groundTruth") or "").strip()
                    gt_note = ""
                    gt_ok = True
                    if ground_truth:
                        raw_gt_cer = cer(ground_truth, raw_text)
                        dsp_gt_cer = cer(ground_truth, dsp_text)
                        raw_gt_wer = wer(ground_truth, raw_text)
                        dsp_gt_wer = wer(ground_truth, dsp_text)
                        measured_clips[rel]["rawGtCER"] = round(raw_gt_cer, 4)
                        measured_clips[rel]["dspGtCER"] = round(dsp_gt_cer, 4)
                        measured_clips[rel]["rawGtWER"] = round(raw_gt_wer, 4)
                        measured_clips[rel]["dspGtWER"] = round(dsp_gt_wer, 4)
                        max_gt_cer = float(case.get("maxCER", args.max_gt_cer))
                        gt_note = (
                            f" gt_CER={dsp_gt_cer*100:5.2f}% (raw={raw_gt_cer*100:5.2f}%) "
                            f"gt_WER={dsp_gt_wer*100:5.2f}%"
                        )
                        if dsp_gt_cer > max_gt_cer:
                            gt_ok = False
                            failures.append(
                                f"{rel}: ground-truth CER {dsp_gt_cer*100:.2f}% > {max_gt_cer*100:.2f}%"
                            )
                        if dsp_gt_cer - raw_gt_cer > args.max_clip_cer_delta:
                            gt_ok = False
                            failures.append(
                                f"{rel}: DSP worsened ground-truth CER ({raw_gt_cer*100:.2f}% -> {dsp_gt_cer*100:.2f}%)"
                            )
                        if (
                            not args.update_baseline
                            and rel in baseline_entries
                            and "dspGtCER" in baseline_entries[rel]
                        ):
                            base_gt_cer = float(baseline_entries[rel]["dspGtCER"])
                            if dsp_gt_cer - base_gt_cer > args.max_clip_cer_delta:
                                gt_ok = False
                                failures.append(
                                    f"{rel}: ground-truth CER regressed vs baseline "
                                    f"({base_gt_cer*100:.2f}% -> {dsp_gt_cer*100:.2f}%)"
                                )

                    if args.update_baseline or rel not in baseline_entries:
                        btag = "BASE" if gt_ok else "FAIL"
                        print(
                            f"  [{btag}] {rel:28s} chars={measured_clips[rel]['dspChars']:3d} "
                            f"dsp_vs_raw_CER={drift_raw_vs_dsp*100:5.2f}% bypass={rep.get('denoiseBypassed')}{gt_note}"
                        )
                    else:
                        base_entry = baseline_entries[rel]
                        base_ref = (
                            base_entry.get("dspRef") or base_entry.get("rawRef") or ""
                        )
                        base_cer_vs_raw = float(base_entry.get("dspVsRawCER", 0.0))
                        curr_cer_vs_base = cer(base_ref, dsp_text)
                        delta = drift_raw_vs_dsp - base_cer_vs_raw
                        dsp_vs_base_deltas.append(curr_cer_vs_base)
                        clip_ok = (
                            gt_ok
                            and curr_cer_vs_base <= args.max_clip_cer_delta
                            and delta <= args.max_clip_cer_delta
                        )
                        ctag = "PASS" if clip_ok else "FAIL"
                        print(
                            f"  [{ctag}] {rel:28s} dsp_vs_base_CER={curr_cer_vs_base*100:5.2f}% "
                            f"dsp_vs_raw={drift_raw_vs_dsp*100:5.2f}% (base={base_cer_vs_raw*100:5.2f}%){gt_note}"
                        )
                        if (
                            curr_cer_vs_base > args.max_clip_cer_delta
                            or delta > args.max_clip_cer_delta
                        ):
                            failures.append(
                                f"{rel}: ASR CER regression (vsBase={curr_cer_vs_base*100:.2f}%, "
                                f"dspVsRaw={drift_raw_vs_dsp*100:.2f}% vs base {base_cer_vs_raw*100:.2f}%)"
                            )

                if args.update_baseline:
                    out_payload = {
                        "version": 1,
                        "backend": args.backend,
                        "model": args.model,
                        "updatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "meanDspVsRawCER": round(
                            sum(dsp_vs_raw_cers) / max(len(dsp_vs_raw_cers), 1), 4
                        ),
                        "clips": measured_clips,
                    }
                    baseline_path.write_text(
                        json.dumps(out_payload, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    print(
                        f"UPDATED baseline ({len(measured_clips)} clips, mean dsp_vs_raw_CER="
                        f"{out_payload['meanDspVsRawCER']*100:.2f}%) at {baseline_path}"
                    )
                elif dsp_vs_base_deltas:
                    mean_delta = sum(dsp_vs_base_deltas) / len(dsp_vs_base_deltas)
                    print(
                        f"Summary: mean dsp_vs_baseline_CER={mean_delta*100:.2f}% (limit={args.max_avg_cer_delta*100:.2f}%)"
                    )
                    if mean_delta > args.max_avg_cer_delta:
                        failures.append(
                            f"Aggregate mean CER regression: {mean_delta*100:.2f}% > {args.max_avg_cer_delta*100:.2f}%"
                        )

            if args.backend == "mlx":
                mlx_bin = Path(
                    os.environ.get(
                        "VOXT_MLX_MTD_BIN",
                        "/tmp/mlx-mtd-bench/runtime/bin/moss_transcribe_diarize_server",
                    )
                )
                mlx_model = Path(
                    os.environ.get(
                        "VOXT_MLX_MTD_MODEL", "/tmp/mlx-mtd-bench/models/moss-td"
                    )
                )
                if not mlx_bin.is_file() or not mlx_model.is_dir():
                    print(
                        f"FAIL: local MLX MTD binary/model not found ({mlx_bin}, {mlx_model})",
                        file=sys.stderr,
                    )
                    return 1
                with LocalMLXMTDServer(mlx_bin, mlx_model) as srv:
                    run_asr_pass(srv.endpoint, "")
            else:
                if not args.endpoint:
                    print(
                        "FAIL: --endpoint required for --backend openai-compat",
                        file=sys.stderr,
                    )
                    return 2
                run_asr_pass(args.endpoint, os.environ.get("VOXT_EVAL_ASR_API_KEY", ""))

    if failures:
        print("FAIL: private corpus regression detected:", file=sys.stderr)
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return 1

    print(f"PASS: private real-device eval ({len(cases)}/{len(cases)} clips)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

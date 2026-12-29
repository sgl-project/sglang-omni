#!/usr/bin/env python3
"""Compare local Nemotron 3 helpers on the repository's public PCM fixtures."""
import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
import wave

ROOT = Path(__file__).resolve().parents[1]


def evaluate(binary, model, pcm, packet):
    requests = []
    for pos in range(0, len(pcm), packet * 2):
        data = base64.b64encode(pcm[pos:pos + packet * 2]).decode("ascii")
        requests.append({"op": "audio", "audio": data})
    requests.append({"op": "finish"})
    payload = "".join(json.dumps(x, separators=(",", ":")) + "\n" for x in requests)
    start = time.monotonic()
    child = subprocess.run([binary, "--model", model], input=payload.encode(),
                           capture_output=True, timeout=180)
    if child.returncode:
        raise RuntimeError((child.stderr + child.stdout[-240:]).decode(errors="replace"))
    lines = [json.loads(line) for line in child.stdout.splitlines()]
    if len(lines) != len(requests) + 1 or not lines[0].get("ready"):
        raise ValueError("invalid handshake or missing replies")
    scores = []
    for line in lines[1:]:
        if line.get("error") or line["start_frame"] != len(scores):
            raise ValueError("missing or duplicated frames")
        for row in line["frames"]:
            if len(row) != 8 or any(not math.isfinite(p) or not 0 <= p <= 1 for p in row):
                raise ValueError("invalid speaker probabilities")
            scores.append(row)
    if abs(len(scores) - len(pcm) // 320) > 8:
        raise ValueError(f"unexpected duration: {len(scores)} frames for {len(pcm)//320}")
    labels = bytes(1 + row.index(max(row)) if max(row) >= .5 else 0 for row in scores)
    elapsed = time.monotonic() - start
    print(f"{Path(binary).name} packet={packet} frames={len(scores)} "
          f"speakers={sorted(set(labels) - {0})} silent={labels.count(0)} "
          f"seconds={elapsed:.3f} label_sha256={hashlib.sha256(labels).hexdigest()}", flush=True)
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--compare-model", type=Path)
    parser.add_argument("--wav", type=Path, default=ROOT / "ios/BenchFixtures/u5_multi_speaker.wav")
    parser.add_argument("--repeat", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.repeat <= 10:
        parser.error("repeat must be between 1 and 10")
    with wave.open(str(args.wav), "rb") as source:
        if source.getparams()[:3] != (1, 2, 16000):
            parser.error("use a mono 16 kHz PCM16 fixture")
        pcm = source.readframes(source.getnframes()) * args.repeat
    print(f"audio_seconds={len(pcm)/32000:.4f} pcm_sha256={hashlib.sha256(pcm).hexdigest()}", flush=True)
    first = evaluate(args.binary, args.model, pcm, 16000)
    second = evaluate(args.binary, args.model, pcm, 4739)
    if first != second:
        raise ValueError("packet boundaries changed speaker labels")
    if not any(first):
        raise ValueError("no voices found")
    if args.compare:
        if not args.compare_model:
            parser.error("provide --compare-model along with --compare")
        ref = evaluate(args.compare, args.compare_model, pcm, 16000)
        same = sum(x == y for x, y in zip(first, ref))
        both = [(x, y) for x, y in zip(first, ref) if x and y]
        print(f"same_slot_including_silence={same / max(len(first), len(ref)):.3%} "
              f"same_slot_on_joint_speech={sum(x == y for x,y in both) / max(1, len(both)):.3%}")
        # This describes raw slot agreement, not accuracy or a DER benchmark.


if __name__ == "__main__":
    main()

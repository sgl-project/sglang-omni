#!/usr/bin/env bash
# Downloads a small set of real physical-microphone background noise recordings
# from the MIT/CC-BY ESC-50 environmental sound corpus into ~/.cache/voxt-eval-noise
# (outside git) and converts them to 16 kHz mono PCM16 WAV for Voxt audio eval gates.
set -euo pipefail

CACHE_DIR="${VOXT_REAL_NOISE_DIR:-$HOME/.cache/voxt-eval-noise}"
mkdir -p "$CACHE_DIR"

# Real physical recordings from ESC-50 (airplane, keyboard typing, vacuum/fan, rain/cafe ambience, wind):
SAMPLES=(
  "airplane_real|https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-11687-A-47.wav"
  "keyboard_real|https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-137-A-32.wav"
  "fan_vacuum_real|https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-100210-A-36.wav"
  "wind_street_real|https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-137296-A-16.wav"
  "rain_ambience_real|https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-17367-A-10.wav"
)

for entry in "${SAMPLES[@]}"; do
  name="${entry%%|*}"
  url="${entry#*|}"
  out="$CACHE_DIR/${name}.wav"
  if [[ -f "$out" ]]; then
    echo "cached: $out"
    continue
  fi
  tmp="$CACHE_DIR/.${name}.src.wav"
  echo "fetching $name..."
  curl -fsSL "$url" -o "$tmp"
  if command -v afconvert >/dev/null 2>&1; then
    afconvert -f WAVE -d LEI16@16000 -c 1 "$tmp" "$out"
  elif command -v ffmpeg >/dev/null 2>&1; then
    ffmpeg -y -loglevel error -i "$tmp" -ar 16000 -ac 1 -c:a pcm_s16le "$out"
  else
    echo "error: need afconvert (macOS) or ffmpeg to resample to 16 kHz mono WAV" >&2
    rm -f "$tmp"
    exit 1
  fi
  rm -f "$tmp"
  echo "ready: $out"
done

echo "Real noise eval corpus ready in $CACHE_DIR"

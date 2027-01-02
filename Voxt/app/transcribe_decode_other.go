//go:build !darwin

package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// decodeAudioToWAV writes the same PCM as decodeAudio to wavPath. Only macOS
// has afconvert; this platform's WAV-only fallback is retained for tests and
// for importing an already converted recording.
func decodeAudioToWAV(ctx context.Context, path, wavPath string) error {
	pcm, err := decodeAudio(path)
	if err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	return os.WriteFile(wavPath, asr.WAV(pcm, asr.SampleRate), 0o644)
}

// decodeAudio is the file's sound as Voxt's PCM (16-bit, mono, 16 kHz).
// Without macOS's afconvert only WAV files are read; compressed audio
// and video files need an external decoder first.
func decodeAudio(path string) ([]byte, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	pcm, rate, channels, err := asr.ReadWAV(data)
	if err != nil {
		ext := strings.TrimPrefix(filepath.Ext(path), ".")
		if ext == "" {
			ext = "this"
		}
		return nil, fmt.Errorf("Voxt reads WAV files on this platform; convert %s to WAV first (%v)", ext, err)
	}
	return pcm16Mono(asr.SampleRate, pcm, rate, channels), nil
}

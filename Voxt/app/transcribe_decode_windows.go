package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/macx"
)

// Use the system audio stream of a file, including a video's audio track.
// Keep uncompressed WAV available on Windows N without the Media Feature Pack.
func decodeAudio(path string) ([]byte, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() {
		return nil, fmt.Errorf("not an audio or video file")
	}
	// Media Foundation reads no AIFF or CAF, and WAV needs no codec.
	if data, err := os.ReadFile(path); err == nil {
		pcm, rate, ch, err := asr.ReadPCMFile(path, data)
		if err == nil {
			return pcm16Mono(asr.SampleRate, pcm, rate, ch), nil
		}
		if ext := strings.ToLower(filepath.Ext(path)); ext != ".wav" && !errors.Is(err, asr.ErrNotPCMFile) {
			return nil, fmt.Errorf("Voxt reads uncompressed %s files on Windows: %w", strings.TrimPrefix(ext, "."), err)
		}
	}
	pcm, rate, err := macx.ReadAudioFile(path)
	if err != nil {
		return nil, fmt.Errorf("not an audio or video file Windows can read: %w", err)
	}
	if rate == asr.SampleRate {
		return pcm, nil
	}
	return pcm16Mono(asr.SampleRate, pcm, rate, 1), nil
}

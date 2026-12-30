//go:build darwin

package main

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// decodeAudioToWAV is the one afconvert decoding path used by the Transcribe
// command and by meeting imports. afconvert reads the sound of videos too and
// writes PCM16 mono at Voxt's rate without building a second PCM copy in Go.
func decodeAudioToWAV(ctx context.Context, path, wavPath string) error {
	if _, err := os.Stat(path); err != nil {
		return err
	}
	path, err := filepath.Abs(path) // a name starting with "-" is not an option to afconvert
	if err != nil {
		return err
	}
	msg, err := exec.CommandContext(ctx, "/usr/bin/afconvert", "-f", "WAVE", "-d", fmt.Sprintf("LEI16@%d", asr.SampleRate), "-c", "1", path, wavPath).CombinedOutput()
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if err != nil {
		if m := strings.TrimSpace(string(msg)); m != "" {
			return fmt.Errorf("not an audio or video file macOS can read (%s)", m)
		}
		return err
	}
	return nil
}

// decodeAudio is the file's sound as Voxt's PCM (16-bit, mono, 16 kHz).
func decodeAudio(path string) ([]byte, error) {
	dir, err := os.MkdirTemp("", "voxt-transcribe-")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	wav := filepath.Join(dir, "audio.wav")
	if err := decodeAudioToWAV(context.Background(), path, wav); err != nil {
		return nil, err
	}
	data, err := os.ReadFile(wav)
	if err != nil {
		return nil, err
	}
	pcm, _, _, err := asr.ReadWAV(data)
	return pcm, err
}

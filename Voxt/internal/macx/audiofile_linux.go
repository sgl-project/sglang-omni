//go:build linux

package macx

import (
	"context"
	"encoding/binary"
	"fmt"
	"os/exec"
)

func encodeAAC(ctx context.Context, wav, out string) error {
	ffmpeg, err := exec.LookPath("ffmpeg")
	if err != nil {
		return ErrNoAudioFile
	}
	cmd := exec.CommandContext(ctx, ffmpeg, "-y", "-v", "error", "-i", wav, "-c:a", "aac", "-b:a", "64k", out)
	if outBytes, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("ffmpeg: %w: %s", err, string(outBytes))
	}
	return nil
}

func openAudioFile(path string) (*AudioFile, error) {
	ffmpeg, err := exec.LookPath("ffmpeg")
	if err != nil {
		return nil, ErrNoAudioFile
	}
	const targetRate = 16000
	cmd := exec.Command(ffmpeg, "-v", "error", "-i", path, "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1")
	raw, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("ffmpeg decode %s: %w", path, err)
	}
	n := len(raw) / 2
	samples := make([]int16, n)
	for i := range n {
		samples[i] = int16(binary.LittleEndian.Uint16(raw[i*2:]))
	}
	return &AudioFile{
		rate:   targetRate,
		length: int64(n),
		pcm:    samples,
	}, nil
}

func (f *AudioFile) read(dst []int16) (int, error) {
	if f.pos >= len(f.pcm) {
		return 0, nil
	}
	n := copy(dst, f.pcm[f.pos:])
	f.pos += n
	return n, nil
}

func (f *AudioFile) seek(frame int64) error {
	if frame < 0 {
		frame = 0
	}
	if int(frame) > len(f.pcm) {
		frame = int64(len(f.pcm))
	}
	f.pos = int(frame)
	return nil
}

func (f *AudioFile) close() error {
	f.pcm = nil
	f.pos = 0
	return nil
}

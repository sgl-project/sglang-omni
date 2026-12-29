package macx

import (
	"context"
	"errors"
	"io"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestWindowsMediaRoundTrip(t *testing.T) {
	dir := t.TempDir()
	wav := filepath.Join(dir, "会议 语音.wav")
	m4a := filepath.Join(dir, "会议 语音.m4a")
	writeTone(t, wav, 16000, 48000)
	part := m4a + ".part"
	if err := EncodeAAC(t.Context(), wav, part); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(part, m4a); err != nil {
		t.Fatal(err)
	}
	pcm, rate, err := ReadAudioFile(m4a)
	if err != nil {
		t.Fatal(err)
	}
	if rate != 16000 || math.Abs(float64(len(pcm)/2-48000)) > 1600 || math.Abs(rms(pcm)-8000/math.Sqrt2) > 900 {
		t.Fatalf("rate %d, frames %d, RMS %.0f", rate, len(pcm)/2, rms(pcm))
	}
	f, err := OpenAudioFile(m4a)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if f.Channels() != 1 || f.SampleRate() != 16000 || f.Len() < 46400 || f.Len() > 49600 {
		t.Fatalf("invalid stream metadata: %d Hz, length %d", f.SampleRate(), f.Len())
	}
	buf := make([]float32, 4096)
	if err = f.SetPosition(45000); err != nil {
		t.Fatal(err)
	}
	n, err := f.Read(buf)
	if err != nil || n < 1200 || n > 4096 {
		t.Fatalf("seek: read %d: %v", n, err)
	}
	if _, err = f.Read(buf); err != nil && !errors.Is(err, io.EOF) {
		t.Fatal(err)
	}
	if err = f.SetPosition(0); err != nil {
		t.Fatal(err)
	}
	if n, err = f.Read(buf); n != len(buf) || err != nil {
		t.Fatalf("rewind: %d: %v", n, err)
	}
	if err = f.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err = f.Read(buf); !errors.Is(err, os.ErrClosed) {
		t.Fatal("read after close", err)
	}
	if err = f.SetPosition(0); !errors.Is(err, os.ErrClosed) {
		t.Fatal("seek after close", err)
	}
}

func TestWindowsMediaFailuresKeepSource(t *testing.T) {
	dir := t.TempDir()
	wav := filepath.Join(dir, "invalid.wav")
	out := filepath.Join(dir, "output.m4a.part")
	if err := os.WriteFile(wav, []byte("not audio"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenAudioFile(wav); err == nil {
		t.Fatal("accepted invalid media")
	}
	if err := EncodeAAC(t.Context(), wav, out); err == nil {
		t.Fatal("encoded invalid media")
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := EncodeAAC(ctx, wav, out); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	if _, err := os.Stat(out); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("incomplete movie present", err)
	}
	if b, err := os.ReadFile(wav); err != nil || string(b) != "not audio" {
		t.Fatal("source changed", err)
	}
}

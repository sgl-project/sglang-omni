//go:build darwin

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

func TestAACRoundTrip(t *testing.T) {
	dir := t.TempDir()
	wav, m4a := filepath.Join(dir, "mic.wav"), filepath.Join(dir, "mic.m4a.part")
	const rate, frames = 16000, 3 * 16000
	writeTone(t, wav, rate, frames)
	if err := EncodeAAC(context.Background(), wav, m4a); err != nil {
		t.Fatal(err)
	}
	pcm, gotRate, err := ReadAudioFile(m4a)
	if err != nil {
		t.Fatal(err)
	}
	// ExtAudioFile trims the AAC priming: the frame count and the RMS are kept.
	if gotRate != rate || len(pcm) != 2*frames {
		t.Fatalf("rate %d, %d frames; want %d, %d", gotRate, len(pcm)/2, rate, frames)
	}
	if r := rms(pcm); math.Abs(r-8000/math.Sqrt2) > 600 {
		t.Fatalf("rms %.0f, want about %.0f", r, 8000/math.Sqrt2)
	}

	f, err := OpenAudioFile(m4a)
	if err != nil {
		t.Fatal(err)
	}
	if f.SampleRate() != rate || f.Channels() != 1 || f.Len() != frames {
		t.Fatalf("rate %d channels %d len %d", f.SampleRate(), f.Channels(), f.Len())
	}
	if err := f.SetPosition(frames - 1000); err != nil {
		t.Fatal(err)
	}
	buf := make([]float32, 4096)
	n, err := f.Read(buf)
	if err != nil || n != 1000 {
		t.Fatalf("read %d after the seek, err %v; want the last 1000", n, err)
	}
	if n, err := f.Read(buf); n != 0 || !errors.Is(err, io.EOF) {
		t.Fatalf("read %d at the end, err %v", n, err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := f.Read(buf); !errors.Is(err, os.ErrClosed) {
		t.Fatalf("read after close: %v", err)
	}
	if err := f.SetPosition(0); !errors.Is(err, os.ErrClosed) {
		t.Fatalf("seek after close: %v", err)
	}
}

func TestOpenAudioFileFailsOnText(t *testing.T) {
	path := filepath.Join(t.TempDir(), "notes.m4a")
	if err := os.WriteFile(path, []byte("not audio"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenAudioFile(path); err == nil {
		t.Fatal("opened text as audio")
	}
}

func TestEncodeAACStopsWithContext(t *testing.T) {
	dir := t.TempDir()
	wav := filepath.Join(dir, "mic.wav")
	writeTone(t, wav, 16000, 16000)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := EncodeAAC(ctx, wav, filepath.Join(dir, "mic.m4a")); err == nil {
		t.Fatal("encoded with a cancelled context")
	}
}

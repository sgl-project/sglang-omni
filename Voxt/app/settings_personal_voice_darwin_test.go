package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

func TestPersonalVoiceSampleDuration(t *testing.T) {
	const rate = 48000
	path := filepath.Join(t.TempDir(), "sample.wav")
	for _, seconds := range []int{2, 3, 12, 13} {
		if err := os.WriteFile(path, asr.WAV(make([]byte, seconds*rate*2), rate), 0600); err != nil {
			t.Fatal(err)
		}
		pcm, err := readVoiceSample(path)
		if seconds >= 3 && seconds <= 12 {
			if err != nil || len(pcm) != seconds*asr.BytesPerSecond {
				t.Fatalf("%ds: got %d bytes, %v", seconds, len(pcm), err)
			}
		} else if err == nil {
			t.Fatalf("accepted a %ds file", seconds)
		}
	}
}

package winsound

import (
	"errors"
	"flag"
	"math"
	"testing"
	"time"
)

var playOnDevice = flag.Bool("winsound.play", false, "play test tones on the default Windows audio device")

// tone is seconds of a quiet 440 Hz sine at 44.1 kHz.
func tone(seconds float64) (left, right []float32) {
	n := int(seconds * 44100)
	left = make([]float32, n)
	for i := range left {
		left[i] = float32(0.2 * math.Sin(2*math.Pi*440*float64(i)/44100))
	}
	return left, left
}

func play(t *testing.T, seconds, volume float64) *Voice {
	t.Helper()
	left, right := tone(seconds)
	v, err := Play(left, right, 44100, volume)
	if errors.Is(err, ErrNoDevice) {
		t.Skip("this computer has no sound output")
	}
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func ended(t *testing.T, v *Voice, within time.Duration, what string) {
	t.Helper()
	select {
	case <-v.Done():
	case <-time.After(within):
		t.Fatalf("%s: the sound did not end within %v", what, within)
	}
}

// TestPlayOnWindows plays on the default output: a short sound ends by
// itself, a long one ends at Stop, sounds overlap, and Stop after the end
// is harmless. #6048: no cue played on Windows.
func TestPlayOnWindows(t *testing.T) {
	if !*playOnDevice {
		t.Skip("to play test tones, run go test ./internal/winsound -run '^TestPlayOnWindows$' -count=1 -args -winsound.play")
	}
	short := play(t, 0.05, 0.01)
	ended(t, short, 3*time.Second, "short")
	short.Stop()

	long, other := play(t, 10, 0.01), play(t, 10, 0.01)
	long.Stop()
	ended(t, long, 2*time.Second, "stopped")
	select {
	case <-other.Done():
		t.Fatal("stopping one sound ended the other")
	default:
	}
	other.Stop()
	ended(t, other, 2*time.Second, "second stopped")
}

func TestPlayEmptyOnWindows(t *testing.T) {
	if _, err := Play(nil, nil, 44100, 1); !errors.Is(err, ErrEmpty) {
		t.Errorf("no samples: %v", err)
	}
}

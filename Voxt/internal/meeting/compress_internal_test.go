package meeting

import (
	"testing"
	"time"
)

// WaitCompressForTest waits for the recordings m is compressing.
func WaitCompressForTest(m *Manager) { m.compressing.Wait() }

// A long recording gets longer to encode than a short one; an hour takes about 3 s.
func TestCompressTimeoutFollowsLength(t *testing.T) {
	for _, c := range []struct{ audio, want time.Duration }{
		{0, 10 * time.Second},
		{time.Hour, 70 * time.Second},
		{10 * time.Hour, 610 * time.Second},
	} {
		if got := compressTimeout(c.audio); got != c.want {
			t.Errorf("%v of audio: %v, want %v", c.audio, got, c.want)
		}
	}
}

package meeting

import (
	"slices"
	"testing"
)

// A meeting stops its microphone before the system audio, every time: the
// helper cancels the echo in the microphone's last frames against the
// system's sound (once a map's order, which stopped the system first half
// the time and left the last 100–200 ms with the echo in).
func TestOpenSourcesListTheMicrophoneFirst(t *testing.T) {
	m := &Manager{tracks: map[Source]*track{SourceSystem: {}, SourceMic: {}}}
	for range 64 {
		if got := m.openSourcesLocked(); !slices.Equal(got, []Source{SourceMic, SourceSystem}) {
			t.Fatalf("open sources %v, want the microphone first", got)
		}
	}
}

package models

import (
	"testing"

	fammodels "github.com/hehehai/actnowkit/models"
)

// TestLiveSpeakerModel: Windows labels speakers as they speak with
// Sortformer on the native runtime, claimed as a diarization model; other
// platforms keep Core ML's Nemotron 3.
func TestLiveSpeakerModel(t *testing.T) {
	for goos, want := range map[string]Runtime{"windows": Omni, "darwin": CoreML, "linux": CoreML} {
		m, ok := Lookup(LiveSpeakerModel(goos))
		if !ok || m.Kind != Speaker || m.Runtime != want {
			t.Errorf("%s: %+v", goos, m)
		}
	}
	m, _ := Lookup(SpeakerSortformer)
	if e := m.Entry(""); e.Role != fammodels.RoleDiarize || len(e.Files) != 2 {
		t.Errorf("Sortformer's entry %+v", e)
	}
}

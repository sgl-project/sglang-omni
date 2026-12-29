package local

import (
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
)

// All served Whisper variants are selectable. A Core ML meeting model
// in an imported library must never appear as a CUDA provider.
func TestInstalledServedOnly(t *testing.T) {
	ids := []string{models.ASRFast, models.ASRWhisperTurbo, models.ASRWhisperLarge, models.ASRWhisperSmall}
	m, _ := openModels(t, append(ids, models.ANECohereNano)...)
	got := NewLibrary(m, Openers{}, nil).Installed(ASR)
	if len(got) != len(ids) {
		t.Fatalf("unexpected models: %+v", got)
	}
	for _, id := range ids {
		if !slices.ContainsFunc(got, func(m Model) bool { return m.ID == id }) {
			t.Errorf("missing %s", id)
		}
	}
}

package local

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
)

// TestInstalledServedOnly: a model the Windows runtime does not serve,
// though on disk (another app's download), is offered for no feature.
func TestInstalledServedOnly(t *testing.T) {
	m, _ := openModels(t, models.ASRFast, models.ASRWhisperLarge)
	if l := NewLibrary(m, Openers{}, nil).Installed(ASR); len(l) != 1 || l[0].ID != models.ASRFast {
		t.Errorf("asr %+v", l)
	}
}

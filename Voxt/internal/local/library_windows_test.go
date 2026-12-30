package local

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
)

// TestInstalledServedOnly: the installed models the Windows runtime serves
// are offered, Whisper among them since it runs on CUDA (omni.Runs).
func TestInstalledServedOnly(t *testing.T) {
	m, _ := openModels(t, models.ASRFast, models.ASRWhisperLarge)
	l := NewLibrary(m, Openers{}, nil).Installed(ASR)
	if len(l) != 2 || l[0].ID != models.ASRFast || l[1].ID != models.ASRWhisperLarge {
		t.Errorf("asr %+v", l)
	}
}

package providers

import (
	"context"
	"errors"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestNamedSpeechModelNotReplacedByRemote: a feature that names an on-device
// speech model that is not installed (deleted, not downloaded yet, or one this
// computer cannot run) must not get a remote service the user set up for
// something else: its audio would leave the computer. The remote service is
// still opened when it is the one named.
func TestNamedSpeechModelNotReplacedByRemote(t *testing.T) {
	opened := ""
	svc := NewServices(local.NotInstalled{}, func(kind local.Kind, p settings.Provider) string { return p.ID }, nil,
		func(_ context.Context, p settings.Provider) (asr.Provider, error) {
			opened = p.ID
			return NewASR(p, "k", nil)
		})
	svc.SetReady(local.ASR, []settings.Provider{{ID: GroqASR}})
	if _, m, err := svc.ASR(context.Background(), "asr.accurate"); opened != "" || !errors.Is(err, local.ErrNotInstalled) {
		t.Fatalf("a missing on-device model opened %q (model %+v, err %v)", opened, m, err)
	}
	if _, m, err := svc.ASR(context.Background(), GroqASR); err != nil || m.ID != GroqASR || opened != GroqASR {
		t.Fatalf("the named remote service: %+v %v %q", m, err, opened)
	}
}

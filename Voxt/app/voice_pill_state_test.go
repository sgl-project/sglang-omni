package main

import (
	"fmt"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestTabHintStays: "Tab to switch mode" shows in every recording that can
// switch, however many there were and however often the user switched.
func TestTabHintStays(t *testing.T) {
	a, _, _ := newTestApp(t)
	hint := i18n.T("Tab to switch mode")
	for i := range 8 {
		for _, kind := range []store.Kind{store.KindTranscribe, store.KindTranslate, store.KindRewrite} {
			s := session.Snapshot{ID: fmt.Sprint(i), Kind: kind, State: session.Recording, Switchable: true, Partial: "Meet at three"}
			snap(a, s)
			if tt := drawPreview(a); !tt.HasText(hint) {
				t.Fatalf("recording %d, %s: no hint in %q", i+1, kind, tt.Texts())
			}
		}
	}
	for name, s := range map[string]session.Snapshot{
		"it cannot switch": {ID: "fixed", Kind: store.KindTranscribe, State: session.Recording},
		"it is over":       {ID: "over", Kind: store.KindTranscribe, State: session.Recognizing, Switchable: true},
	} {
		snap(a, s)
		if tt := drawPreview(a); tt.HasText(hint) {
			t.Errorf("the hint shows when %s", name)
		}
	}
}

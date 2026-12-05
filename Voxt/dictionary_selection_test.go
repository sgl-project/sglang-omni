package main

import (
	"context"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// Selecting text must not turn the Transcribe shortcut into a dictionary write
// or prevent it from starting a recording (#4878).
func TestTranscribeShortcutWithSelectionStartsRecording(t *testing.T) {
	for _, test := range []struct {
		name    string
		options string
	}{
		{"selected term", helpertest.Opt("selection", "Ghostty")},
		{"no selection", ""},
	} {
		t.Run(test.name, func(t *testing.T) {
			set, keys, _ := fileSetup(t, "hello", &fakeChat{text: "Hello."})
			events := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger))
			options := strings.TrimPrefix(test.options+","+events, ",")
			a := newSessionApp(t, options, set, keys)
			a.pump("the shortcut to be handled", func() bool {
				return a.sess.State == session.Recording || a.notice != nil
			})
			if a.sess.State != session.Recording || a.sess.Kind != store.KindTranscribe {
				t.Errorf("shortcut did not start transcription: session %+v", a.sess)
			}
			terms, err := a.lib.store.Dictionary().List(context.Background(), "")
			if err != nil {
				t.Fatal(err)
			}
			if len(terms) != 0 {
				t.Errorf("selected text was added to the dictionary: %+v", terms)
			}
		})
	}
}

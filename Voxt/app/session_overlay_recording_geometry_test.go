package main

import (
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestVoiceRecordingPreviewGeometry: voice features share the recording
// preview, including the first line reserved before the first words.
func TestVoiceRecordingPreviewGeometry(t *testing.T) {
	type frame struct {
		step       string
		mode       overlayMode
		x, y, w, h int
	}
	sequences := map[store.Kind][]frame{}
	for _, kind := range store.Kinds {
		t.Run(string(kind), func(t *testing.T) {
			a, _, _ := newTestApp(t)
			if !a.prefs.Overlay.LiveLines {
				t.Fatal("the recording preview does not use lines")
			}
			start := session.Recording
			if kind == store.KindTranslate {
				start = session.Reading // no selection: Translate then records
			}
			snapshot := session.Snapshot{ID: "voice-" + string(kind), Kind: kind, State: start}
			var sequence []frame
			record := func(step string) {
				t.Helper()
				a.sess = snapshot
				a.overlaySync()
				f := frame{step: step, mode: a.ov.mode, x: a.ov.frame.X, y: a.ov.frame.Y, w: a.ov.w, h: a.ov.h}
				sequence = append(sequence, f)
				t.Logf("%-14s %-9s content=%dx%d frame=(%d,%d %dx%d)", step, f.mode, f.w, f.h,
					f.x, f.y, a.ov.frame.Width, a.ov.frame.Height)
			}
			record("pressed")
			snapshot.State = session.Recording
			record("empty")
			snapshot.Partial = "Meet"
			record("first-words")
			if sequence[2].h != sequence[1].h {
				t.Errorf("first words changed the height: empty=%+v first-words=%+v", sequence[1], sequence[2])
			}
			snapshot.Partial = strings.Repeat("and then the meeting moves to Thursday ", 12)
			record("many-lines")
			sequences[kind] = sequence
		})
	}
	for _, kind := range store.Kinds[1:] {
		if len(sequences[kind]) != len(sequences[store.KindTranscribe]) {
			t.Fatalf("missing geometry sequence for %s", kind)
		}
		for i, got := range sequences[kind] {
			want := sequences[store.KindTranscribe][i]
			if got != want {
				t.Errorf("%s step %q geometry = %+v, want transcribe's %+v", kind, got.step, got, want)
			}
		}
	}
}

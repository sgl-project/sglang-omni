package main

import (
	"bytes"
	"context"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestAskDraftSurvivesRestartWithHistory(t *testing.T) {
	dir := t.TempDir()
	jpeg := boxJPEG(t)
	t.Run("save", func(t *testing.T) {
		a := newSessionAppIn(t, dir, "", func(s *settings.Settings) {
			s.Privacy.KeepHistory = true
		}, nil)
		a.boxIn(textEditApp)
		a.box.text = "Unsaved question"
		a.boxAttach(jpeg)
		a.closeBox()
		if _, ok, err := a.lib.store.Documents().Get(context.Background(), askDraftKey); err != nil || !ok {
			t.Fatalf("draft missing: %v, %v", ok, err)
		}
	})
	a := newSessionAppIn(t, dir, "", func(s *settings.Settings) {
		s.Privacy.KeepHistory = true
	}, nil)
	a.loadAskDraft()
	a.pump("the saved draft", func() bool { return a.askDraft.Text != "" })
	a.boxIn(textEditApp)
	if a.box.text != "Unsaved question" || len(a.box.images) != 1 || !bytes.Equal(a.box.images[0], jpeg) {
		t.Fatalf("restored text %q, pictures %d", a.box.text, len(a.box.images))
	}
	a.closeBox()
	a.updateSettings(func(s *settings.Settings) { s.Privacy.KeepHistory = false })
	a.pump("draft removed from disk", func() bool {
		_, ok, err := a.lib.store.Documents().Get(context.Background(), askDraftKey)
		return err == nil && !ok
	})
	a.boxIn(textEditApp)
	if a.box.text != "Unsaved question" || len(a.box.images) != 1 {
		t.Fatal("the draft should stay in memory when history is off")
	}
}

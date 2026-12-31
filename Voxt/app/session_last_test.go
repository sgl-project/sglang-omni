package main

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestPasteLastWithHistoryOff(t *testing.T) {
	dir := t.TempDir()
	t.Run("with history", func(t *testing.T) {
		a := newSessionAppIn(t, dir, "", func(s *settings.Settings) {
			s.Privacy.KeepHistory = true
		}, nil)
		seedHistory(t, a.app)
	})
	a := newSessionAppIn(t, dir, "", func(s *settings.Settings) {
		s.Privacy.KeepHistory = false
	}, nil)
	a.drain(250 * time.Millisecond)
	if last := a.mgr.Last(); last != "" {
		t.Fatalf("restored a result with history off: %q", last)
	}
	a.mgr.SetLast("current session result")
	if last := a.mgr.Last(); last != "current session result" {
		t.Fatalf("in-memory last result: %q", last)
	}
}

// With history off a result waiting in the card is still the last result once
// the next session closed the card; the clipboard is left alone.
func TestWaitingResultStaysTheLastOne(t *testing.T) {
	chat := &fakeChat{text: "the answer"}
	a, _, _ := rewriteSelecting(t, chat, chatA, "summarize")
	a.updateSettings(func(s *settings.Settings) { s.Privacy.KeepHistory = false })
	copied := false
	a.copyText = func(string) error { copied = true; return nil }
	// External Transcribe keeps a Rewrite card or box open; a Translate card is
	// the one whose place the next dictation still takes.
	a.dropBox()
	a.boxSync()
	a.answer.kind = store.KindTranslate
	id, notice := a.startSessionID(session.StartRequest{Kind: store.KindTranscribe})
	if id == "" {
		t.Fatalf("no session: %+v", notice)
	}
	if a.answer.open || copied || a.mgr.Last() != "the answer" {
		t.Fatalf("card open %v, copied %v, last %q", a.answer.open, copied, a.mgr.Last())
	}
}

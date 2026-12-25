package main

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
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

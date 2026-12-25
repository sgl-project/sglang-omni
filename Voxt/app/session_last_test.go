package main

import (
	"slices"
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

// With history off a result nobody took is copied as the next session takes
// its card's place, and the bar says so; one kept or copied is left alone.
func TestWaitingResultIsCopiedWithHistoryOff(t *testing.T) {
	for _, test := range []struct {
		name         string
		keep, copied bool
		want         []string
	}{
		{name: "history off", want: []string{"the answer"}},
		{name: "history on", keep: true},
		{name: "copied already", copied: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			a := newSessionAppIn(t, t.TempDir(), "", func(s *settings.Settings) { s.Privacy.KeepHistory = test.keep }, &fakeLocal{ASRP: fakeStreamer{final: "next"}})
			var copies []string
			a.copyText = func(s string) error { copies = append(copies, s); return nil }
			a.answer = answerCard{open: true, id: "old", kind: store.KindTranscribe, text: "the answer", replace: true}
			if test.copied {
				a.answer.copySeq = 1
			}
			id, notice := a.startSessionID(session.StartRequest{Kind: store.KindTranscribe})
			if id == "" {
				t.Fatalf("no session: %+v", notice)
			}
			if !slices.Equal(copies, test.want) || a.answer.open {
				t.Fatalf("copied %q, want %q; card open %v", copies, test.want, a.answer.open)
			}
			if said := a.pillNote.id == id && a.pillNote.text != ""; said != (len(test.want) > 0) {
				t.Errorf("the bar says %q", a.pillNote.text)
			}
			a.pump("recording", func() bool { return a.sess.State == session.Recording })
			if text := a.pillSession().Partial; len(test.want) > 0 && text != "The last result was copied" {
				t.Errorf("the recording's bar says %q", text)
			}
		})
	}
}

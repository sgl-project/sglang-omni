package main

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// What is said and typed in the Rewrite card and not sent is still there
// after a dictation elsewhere and the Rewrite shortcut again.
func TestRewriteUnsentInputSurvivesDictationElsewhere(t *testing.T) {
	for _, way := range []string{"open", "typed only", "closed", "closed, sessions off", "hold transcribe while recording"} {
		t.Run(way, func(t *testing.T) { unsentSurvives(t, way) })
	}
}

func unsentSurvives(t *testing.T, way string) {
	selFile := filepath.Join(t.TempDir(), "selection")
	selectNow(t, selFile, "")
	a, tr, timers := newBoxCoexistApp(t, selFile, &fakeChat{text: "x"}, "spoken half")
	newNativeBoxWindows(t, a)
	if way == "closed, sessions off" {
		a.prefs.Features.SessionsOn = false
	}
	tr.setText("spoken half")
	fireBoxHotkey(t, a, "rewrite/0", textEditApp)
	pumpCoexist(t, a, timers, "the recording", func() bool {
		return a.box.open && a.sess.State == session.Recording && !a.sess.ReadingSelection && len(a.sess.Levels) >= 5
	})
	first := a.sess.ID
	end := "rewrite/0"
	if way == "hold transcribe while recording" {
		a.boxActions().textChanged("typed half")
		end = "transcribe/0"
	}
	fireBoxHotkey(t, a, end, textEditApp) // ends it; nothing is sent
	pumpCoexist(t, a, timers, "the words", func() bool { return a.sess.ID == first && a.sess.State.Ended() })
	a.boxActions().textChanged("typed half")
	if way == "typed only" {
		a.box.held = "" // as when only typed
	}
	if strings.HasPrefix(way, "closed") {
		a.boxCloseCard()
	}
	t.Logf("after the first: text %q held %q segments %+v slot %d title %q", a.box.text, a.box.held, a.box.textSegments, a.slot, a.slots[a.slotIndex(a.slot)].title)

	slack := helpertest.Apps["com.tinyspeck.slackmacgap"]
	tr.setText("dictated elsewhere")
	fireBoxHotkey(t, a, "transcribe/0", slack)
	pumpCoexist(t, a, timers, "dictating", func() bool {
		return a.sess.Kind == store.KindTranscribe && a.sess.State == session.Recording && len(a.sess.Levels) >= 5
	})
	other := a.sess.ID
	fireBoxHotkey(t, a, "transcribe/0", slack)
	pumpCoexist(t, a, timers, "dictated", func() bool { return a.sess.ID == other && a.sess.State.Ended() })
	t.Logf("after dictation: open %v shown %v text %q held %q", a.box.open, a.box.shown, a.box.text, a.box.held)

	fireBoxHotkey(t, a, "rewrite/0", slack)
	pumpCoexist(t, a, timers, "rewrite again", func() bool { return a.sess.Kind == store.KindRewrite && a.sess.State == session.Recording })
	all := a.box.text + a.box.held
	for _, s := range a.box.textSegments {
		all += s.Text
	}
	t.Logf("again: slot %d slots %d text %q held %q segments %+v", a.slot, len(a.slots), a.box.text, a.box.held, a.box.textSegments)
	if !a.box.open || !strings.Contains(all, "typed half") {
		t.Fatalf("the unsent input is gone: %q", all)
	}
}

// A draft under an answer stays with its tab: the shortcut from another app
// opens a new one beside it (#7203).
func TestRewriteDraftStaysWithAnsweredTab(t *testing.T) {
	selFile := filepath.Join(t.TempDir(), "selection")
	selectNow(t, selFile, "")
	a, tr, timers := newBoxCoexistApp(t, selFile, &fakeChat{text: "An answer."}, "first instruction")
	newNativeBoxWindows(t, a)
	tr.setText("first instruction")
	fireBoxHotkey(t, a, "rewrite/0", textEditApp)
	pumpCoexist(t, a, timers, "the recording", func() bool {
		return a.box.open && a.sess.State == session.Recording && !a.sess.ReadingSelection && len(a.sess.Levels) >= 5
	})
	a.boxSendNow()
	pumpCoexist(t, a, timers, "the answer", func() bool { return a.sess.State.Ended() && a.boxAnswered() })
	a.boxActions().textChanged("typed under the answer")
	a.boxCloseCard()

	fireBoxHotkey(t, a, "rewrite/0", helpertest.Apps["com.tinyspeck.slackmacgap"])
	pumpCoexist(t, a, timers, "rewrite again", func() bool { return a.sess.State == session.Recording })
	if len(a.slots) != 2 || a.slots[0].draft.Text != "typed under the answer" || a.box.text != "" {
		t.Fatalf("tabs %d, old draft %q, new input %q", len(a.slots), a.slots[0].draft.Text, a.box.text)
	}
}

// Words still being said, shown live, are kept when Transcribe's shortcut
// ends the recording, through a dictation elsewhere, closing the card and
// the Rewrite shortcut again.
func TestRewriteLiveWordsSurviveTranscribe(t *testing.T) {
	selFile := filepath.Join(t.TempDir(), "selection")
	selectNow(t, selFile, "")
	set, models, _ := fileSetup(t, "unused", &fakeChat{text: "x"})
	models.ASRP = fakeStreamer{partial: "a long instruction", final: "a long instruction"}
	models.Chat = titleSplitChat{main: models.Chat, titles: &fakeChat{text: "Named tab"}}
	a := newSessionApp(t, "frame-ms=2,switch=com.apple.TextEdit,"+helpertest.Opt("selection-file", selFile)+","+script(t), func(s *settings.Settings) {
		set(s)
		s.Features.Rewrite.ShowCard, s.Features.SessionsOn, s.Privacy.KeepHistory = true, true, true
		s.Features.Rewrite.PolishInstruction, s.Features.Transcribe.Enhance, s.Features.Transcribe.ShowCard = false, false, false
		s.Audio.Sounds, s.Audio.Clean.Off, s.Audio.VAD.Off = false, true, true
	}, models)
	timers := (&fakeTimers{}).install(a.app)
	a.loadSessions()
	pumpCoexist(t, a, timers, "saved sessions", func() bool { return a.sessionsLoaded })
	newNativeBoxWindows(t, a)
	slack := helpertest.Apps["com.tinyspeck.slackmacgap"]
	recording := func(kind store.Kind) {
		pumpCoexist(t, a, timers, "recording", func() bool {
			return a.sess.Kind == kind && a.sess.State == session.Recording && !a.sess.ReadingSelection && a.sess.Partial != ""
		})
	}
	ended := func() {
		pumpCoexist(t, a, timers, "the end", func() bool { return a.sess.State.Ended() })
	}
	fireBoxHotkey(t, a, "rewrite/0", textEditApp)
	recording(store.KindRewrite)
	fireBoxHotkey(t, a, "transcribe/0", slack) // ends it
	ended()
	fireBoxHotkey(t, a, "transcribe/0", slack)
	recording(store.KindTranscribe)
	fireBoxHotkey(t, a, "transcribe/0", slack)
	ended()
	if got := a.box.text + a.box.held; !a.box.open || got != "a long instruction" {
		t.Fatalf("after the dictation: open %v, %q", a.box.open, got)
	}
	a.boxCloseCard()
	fireBoxHotkey(t, a, "rewrite/0", slack)
	recording(store.KindRewrite)
	if got := a.box.text + a.box.held; got != "a long instruction" {
		t.Fatalf("after reopening: tab %d of %d, %q", a.slot+1, len(a.slots), got)
	}
}

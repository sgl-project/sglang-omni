package main

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func streamingCard(t *testing.T, top bool) (*sessionApp, *fakeTranscriptions) {
	t.Helper()
	full := "先订会议室 then email Ann。"
	chat := &fakeChat{texts: []string{`{"title":"Plan","content":"` + full + `"}`, "unused"}, stall: true, chunkDelay: 50 * time.Millisecond}
	set, keys, tr := fileSetup(t, "plan the offsite", chat)
	ev := script(t, hotkeyLine(0, "rewrite/0", proto.PhaseTrigger), hotkeyLine(500, "rewrite/0", proto.PhaseTrigger))
	a := newSessionApp(t, ev, func(s *settings.Settings) {
		set(s)
		s.Features.Rewrite.ShowCard = true
		s.Features.Transcribe.Enhance = false
		if top {
			s.Overlay.Position = "top"
		}
	}, keys)
	a.pump("the whole answer in the card", func() bool {
		return a.sess.CanStop() && a.ov.mode == ovAnswer && a.sess.Draft == full
	})
	return a, tr
}

func TestTranscribeRefusedKeepsTheAnswerStreaming(t *testing.T) {
	// A longer answer: the stream spans draftEvery, so the draft publishes.
	chat := &fakeChat{text: `{"title":"Plan","content":"先订会议室 then email Ann。"}`, stall: true}
	// The speech model serves Rewrite, not Transcribe: the transcribe
	// shortcut has no model to start with.
	svc := withChat(&fakeLocal{ASRP: &fakeTranscriptions{text: "plan the offsite"}, ASRFeatures: []string{"rewrite"}}, chat)
	ev := script(t, hotkeyLine(0, "rewrite/0", proto.PhaseTrigger), hotkeyLine(500, "rewrite/0", proto.PhaseTrigger))
	a := newSessionApp(t, ev, func(s *settings.Settings) { s.Features.Rewrite.ShowCard = true }, svc)
	a.pump("the answer streaming", func() bool { return a.sess.CanStop() && a.ov.mode == ovAnswer })
	tap(a, "transcribe/0", textEditApp)
	a.pump("the notice", func() bool { return a.notice != nil })
	if a.notice.text != "No speech model is installed." || a.bgID != "" || !a.sess.CanStop() || a.overlayModeNow() != ovAnswer || a.cachedCard().Message != a.notice.text {
		t.Fatalf("notice=%+v bg=%q sess=%s pill=%s", a.notice, a.bgID, a.sess.State, a.overlayModeNow())
	}
	// The refused press changed nothing: the answer still streams in the
	// foreground, and stopping it works as ever (#3886).
	a.hotkeyFired(proto.HotkeyEventParams{Binding: proto.HotkeyCancel, Phase: proto.PhaseTrigger})
	a.pump("the answer's end", func() bool { return a.sess.State.Ended() })
	if a.sess.State != session.Done || !a.answer.open || a.answer.text != "先订会议室 then email Ann。" {
		t.Fatalf("end %s, card %+v", a.sess.State, a.answer)
	}
	// Not bricked: the next press is judged on its own.
	tap(a, "transcribe/0", textEditApp)
	a.pump("the notice again", func() bool { return a.notice != nil && a.notice.text == "No speech model is installed." })
	if a.bgID != "" {
		t.Fatalf("a refused start backgrounded: %q", a.bgID)
	}
}

func TestTryWaitsForTheStreamingFollowUp(t *testing.T) {
	chat := &fakeChat{texts: []string{`{"title":"Plan","content":"one"}`, "two, and more to come"}}
	set, keys, tr := fileSetup(t, "plan the offsite", chat)
	ev := script(t, hotkeyLine(0, "rewrite/0", proto.PhaseTrigger), hotkeyLine(500, "rewrite/0", proto.PhaseTrigger))
	a := newSessionApp(t, ev, func(s *settings.Settings) {
		set(s)
		s.Features.Rewrite.ShowCard = true
		s.Features.Transcribe.Enhance = false
	}, keys)
	a.pump("the first answer's card", func() bool { return a.sess.State.Ended() && a.answer.open })
	chat.mu.Lock()
	chat.stall = true
	chat.mu.Unlock()
	tr.setText("longer")
	first := a.sess.ID
	if !a.followUpAnswer("") {
		t.Fatalf("Continue did nothing: %+v", a.answer)
	}
	a.pump("the follow-up's audio", func() bool {
		return a.sess.ID != first && a.sess.State == session.Recording && len(a.sess.Levels) >= 5
	})
	a.stopSession()
	a.pump("the follow-up's answer", func() bool { return a.sess.CanStop() })
	followUp := a.sess.ID

	if id, _ := a.startTry(store.KindTranscribe); id != "" {
		t.Errorf("a try started beside the streaming follow-up: %q", id)
	}
	if a.bgID != "" || a.sess.ID != followUp || a.mgr.Current().ID != followUp || !a.answer.open || len(a.answer.turns) != 1 {
		t.Fatalf("the try changed the follow-up: bg=%q sess=%q card=%+v", a.bgID, a.sess.ID, a.answer)
	}
	a.hotkeyFired(proto.HotkeyEventParams{Binding: proto.HotkeyCancel, Phase: proto.PhaseTrigger})
	a.pump("the follow-up's end", func() bool { return a.sess.State.Ended() })
	if !a.answer.open || len(a.answer.turns) != 2 || a.answer.turns[1].Answer.Content != "two, and more to come" {
		t.Fatalf("the conversation lost a turn: %+v", a.answer)
	}
}

func TestSinglePanelBackgroundAnswer(t *testing.T) {
	for _, history := range []bool{true, false} {
		t.Run(map[bool]string{true: "history", false: "memory"}[history], func(t *testing.T) {
			usd := .012
			chat := &fakeChat{text: "The earlier answer.", delay: 2 * time.Second, reportedUSD: &usd}
			set, keys, tr := fileSetup(t, "first question", chat)
			a := newSessionApp(t, boxScript(t), func(s *settings.Settings) {
				set(s)
				s.Privacy.KeepHistory = history
				s.General.CopyResult = true
				s.Features.Rewrite.ShowCard = true
				s.Features.Transcribe.Enhance = false
			}, keys)
			a.pump("the first answer composing", func() bool { return a.sess.State == session.Composing && a.sess.Card })
			old := a.sess.ID
			var copied []string
			a.copyText = func(text string) error { copied = append(copied, text); return nil }
			tr.setText("dictated words")
			tap(a, "transcribe/0", textEditApp)
			a.pump("the new recording", func() bool { return a.sess.ID != old && a.sess.State == session.Recording })
			if !a.detachedAnswers[old] || a.answer.open || a.box.open || a.ov.mode != ovRecording {
				t.Fatalf("new panel: detached %v, answer %v, Ask %v, mode %s", a.detachedAnswers, a.answer.open, a.box.open, a.ov.mode)
			}
			a.pump("the earlier answer finishes without cancelling", func() bool { return !a.detachedAnswers[old] })
			if history {
				a.pump("activity loaded", func() bool { return a.act.loaded })
			}
			if got := a.act.log.Cost.Micros; history && got != 12000 || !history && got != 0 {
				t.Fatalf("history %v: detached cost %d", history, got)
			}
			if a.answer.open || a.box.open || a.ov.mode != ovRecording || len(copied) != 0 || a.mgr.Last() != "The earlier answer." {
				t.Fatalf("background completion took over: card %v, Ask %v, mode %s, clipboard %v, last %q", a.answer.open, a.box.open, a.ov.mode, copied, a.mgr.Last())
			}
			if entries := a.history(); history && (len(entries) != 1 || entries[0].Result != "The earlier answer.") || !history && len(entries) != 0 {
				t.Fatalf("history %v: %+v", history, entries)
			}
			tap(a, "transcribe/0", textEditApp)
			a.pump("the new recording ends", func() bool { return a.sess.State.Ended() })
			if a.answer.open || a.box.open || a.ov.mode == ovAnswer {
				t.Fatal("the old answer came back")
			}
		})
	}
}

func TestSinglePanelSwitchKeepsAnchor(t *testing.T) {
	for _, top := range []bool{true, false} {
		a, tr := streamingCard(t, top)
		frame := a.ov.frame
		old := a.sess.ID
		startSaying(a, tr, "transcribe/0", textEditApp, "dictated")
		if a.ov.mode != ovRecording || a.answer.open || a.box.open || !a.detachedAnswers[old] {
			t.Fatalf("switched: %s, detached %v", a.ov.mode, a.detachedAnswers)
		}
		if a.ov.frame.X+a.ov.frame.Width/2 != frame.X+frame.Width/2 {
			t.Fatalf("anchor moved: %v to %v", frame, a.ov.frame)
		}
		tap(a, "transcribe/0", textEditApp)
		a.pump("the recording ends", func() bool { return a.sess.State.Ended() })
		if a.hotkeyPhase() != hotkey.Idle {
			t.Fatalf("detached answer blocks new shortcuts: %v", a.hotkeyPhase())
		}
		tr.setText("new question")
		tap(a, "rewrite/0", textEditApp)
		a.pump("another Ask recording", func() bool { return a.sess.State == session.Recording && a.box.open })
		if !a.detachedAnswers[old] {
			t.Fatal("the old answer was cancelled by the next Ask")
		}
	}
}

func TestSinglePanelDraftRestoredAfterFeatureSwitch(t *testing.T) {
	set, keys, _ := fileSetup(t, "dictated words", &fakeChat{text: "translated"})
	for _, keep := range []bool{true, false} {
		a := newSessionApp(t, script(t), func(s *settings.Settings) {
			set(s)
			s.Privacy.KeepHistory = keep
			s.Features.Translate.ShowCard = false
		}, keys)
		a.boxIn(textEditApp)
		a.box.text = "Unsent text"
		tap(a, "translate/0", textEditApp)
		a.pump("translation recording", func() bool { return a.sess.State == session.Recording })
		if a.box.open || a.ov.mode != ovRecording {
			t.Fatalf("Ask stayed open: %v, mode %s", a.box.open, a.ov.mode)
		}
		tap(a, "translate/0", textEditApp)
		a.pump("translated", func() bool { return a.sess.State.Ended() })
		a.boxIn(textEditApp)
		if a.boxTextContent() != "Unsent text" {
			t.Fatalf("lost draft: %q", a.boxTextContent())
		}
	}
}

func TestSinglePanelSeveralDetachedAnswers(t *testing.T) {
	chat := &fakeChat{texts: []string{"first answer", "second answer"}, delay: 4 * time.Second}
	set, keys, tr := fileSetup(t, "first question", chat)
	a := newSessionApp(t, boxScript(t), func(s *settings.Settings) {
		set(s)
		s.Features.Rewrite.ShowCard = true
		s.Features.Transcribe.Enhance = false
	}, keys)
	a.pump("first request", func() bool { return a.sess.State == session.Composing && a.sess.Card })
	first := a.sess.ID
	tr.setText("second question")
	tap(a, "rewrite/0", textEditApp)
	a.pump("second recording", func() bool { return a.sess.ID != first && a.sess.State == session.Recording })
	a.pump("second recording audio", func() bool { return len(a.sess.Levels) >= 5 })
	tap(a, "rewrite/0", textEditApp)
	a.pump("second request", func() bool { return a.sess.State == session.Composing && a.sess.Card })
	second := a.sess.ID
	tr.setText("third recording")
	tap(a, "transcribe/0", textEditApp)
	a.pump("third recording", func() bool { return a.sess.ID != second && a.sess.State == session.Recording })
	if !a.detachedAnswers[first] || !a.detachedAnswers[second] || a.ov.mode != ovRecording || a.box.open {
		t.Fatalf("two detached answers: %v, mode %s, box %v", a.detachedAnswers, a.ov.mode, a.box.open)
	}
	a.pump("both answers finished", func() bool { return len(a.detachedAnswers) == 0 })
	if a.ov.mode != ovRecording || a.answer.open || a.box.open || len(a.history()) != 2 {
		t.Fatalf("background completion replaced the recording: %s, history %d", a.ov.mode, len(a.history()))
	}
}

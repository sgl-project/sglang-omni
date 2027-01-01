package main

import (
	"testing"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestTranscribeKeyDuringRewriteBoxRecording guards routing that the
// coexist table never drives: it presses Transcribe while Rewrite's own
// box session is still recording (the table stops Rewrite's recording
// before starting Transcribe). Default routing stops the box
// recording, which then waits for Send (boxShortcutStop); Strict shortcuts ignore the
// Transcribe key so Rewrite's own key must stop it.
func TestTranscribeKeyDuringRewriteBoxRecording(t *testing.T) {
	for _, strict := range []bool{false, true} {
		name := "default"
		if strict {
			name = "strict"
		}
		t.Run(name, func(t *testing.T) {
			chat := &fakeChat{text: "rewritten result"}
			set, models, _ := fileSetup(t, "make it polite", chat)
			a := newSessionApp(t, script(t, hotkeyLine(0, "rewrite/0", proto.PhaseTrigger)), func(s *settings.Settings) {
				set(s)
				s.Features.Rewrite.ShowCard = true
				s.Features.Transcribe.Enhance = false
				s.Features.StrictShortcuts = strict
			}, models)
			a.pump("box recording", func() bool {
				return a.sess.State == session.Recording && a.box.open && a.box.session == a.sess.ID && len(a.sess.Levels) >= 5
			})
			rid := a.sess.ID
			tap(a, "transcribe/0", textEditApp)
			if strict {
				// hotkey.Route returns Decision{} synchronously for another
				// feature under StrictShortcuts; flush posts already queued.
				settleQueue(a)
				if a.sess.ID != rid || a.sess.State != session.Recording || a.sess.Kind != store.KindRewrite {
					t.Fatalf("strict: Transcribe key acted on Rewrite recording: %+v", a.sess)
				}
				tap(a, "rewrite/0", textEditApp)
			}
			a.pump("what was said waits to be sent", func() bool { return a.box.held != "" && !a.sess.State.Live() })
			if a.sess.ID != rid {
				t.Fatalf("another session took over: %+v", a.sess)
			}
			a.boxSendNow()
			a.pump("Rewrite session ended", func() bool { return a.sess.State.Ended() && a.sess.Result != "" })
			if a.sess.Kind != store.KindRewrite || a.sess.StartKind != store.KindRewrite || a.sess.Result != "rewritten result" {
				t.Fatalf("end kind=%s start=%s result=%q", a.sess.Kind, a.sess.StartKind, a.sess.Result)
			}
			if len(a.pasted()) != 0 {
				t.Fatalf("Rewrite answer went outside the card: %+v", a.pasted())
			}
			a.pump("Rewrite card or box answer", func() bool { return a.boxAnswered() || a.answer.open })
			if a.answer.conv == "" {
				t.Fatal("Rewrite card has no conversation saved")
			}
		})
	}
}

// TestTranscribeFailuresBesideRewrite guards failure and cancel paths
// the coexist table never triggers (its dictations always succeed and
// end by stop): Esc cancelling an external dictation beside an answered
// card or a background follow-up stream (cancelling only the dictation,
// keeping bgID/bgSess/followUp so boxStop then merges the follow-up),
// ProblemNoWords and ProblemASR with their notices, zero pastes,
// boxDictationID cleared and box.text untouched, and the disk Card ref
// unchanged.
func TestTranscribeFailuresBesideRewrite(t *testing.T) {
	checkUntouched := func(t *testing.T, a *sessionApp, conv, text, boxText string, turns int, wantSaved string) {
		t.Helper()
		if len(a.pasted()) != 0 {
			t.Fatalf("pasted on failure: %+v", a.pasted())
		}
		if a.boxDictationID != "" || a.box.text != boxText {
			t.Fatalf("box touched: dictationID=%q text=%q want %q", a.boxDictationID, a.box.text, boxText)
		}
		if !a.answer.open || a.answer.kind != store.KindRewrite || a.answer.conv != conv || a.answer.text != text || len(a.answer.turns) != turns {
			t.Fatalf("Rewrite card touched: %+v", a.answer)
		}
		if wantSaved != "" {
			pumpSavedDoc(t, a)
			ss := slotSaved(t, readSavedSessions(t, a), a.slot)
			if ss.Card != wantSaved {
				t.Fatalf("saved card conv = %q, want %q", ss.Card, wantSaved)
			}
		}
	}

	t.Run("cancel by Esc while Rewrite answered", func(t *testing.T) {
		chat := &fakeChat{text: "one"}
		a, tr := keptApp(t, t.TempDir(), "switch=com.apple.TextEdit,"+boxScript(t), chat, "summarize", true)
		a.pump("card", func() bool { return a.answer.open })
		a.updateSettings(func(s *settings.Settings) { s.Features.Transcribe.Enhance = false })
		conv, text, boxText, wantSaved := a.answer.conv, a.answer.text, a.box.text, a.answer.conv
		startSaying(a, tr, "transcribe/0", textEditApp, "cancel me")
		tap(a, proto.HotkeyCancel, textEditApp)
		// sessionChanged runs sessionEnded (notice, boxDictationID, resurface)
		// in the same queue callback before pump sees Cancelled.
		a.pump("dictation cancelled", func() bool { return a.sess.State == session.Cancelled })
		settleQueue(a)
		checkUntouched(t, a, conv, text, boxText, 1, wantSaved)
	})

	t.Run("cancel while background follow-up streams", func(t *testing.T) {
		chat := &fakeChat{text: "one"}
		a, tr := keptApp(t, t.TempDir(), "switch=com.apple.TextEdit,"+boxScript(t), chat, "summarize", true)
		a.pump("card", func() bool { return a.answer.open })
		a.updateSettings(func(s *settings.Settings) { s.Features.Transcribe.Enhance = false })
		conv := a.answer.conv
		chat.mu.Lock()
		chat.stall = true
		chat.text = "second answer partial"
		chat.chunkDelay = 60 * time.Millisecond
		chat.mu.Unlock()
		tr.setText("second instruction")
		if !a.followUpAnswer("") {
			t.Fatal("follow-up did not start")
		}
		a.pump("follow-up recording", func() bool { return a.sess.State == session.Recording && len(a.sess.Levels) >= 5 })
		a.boxSendNow()
		a.pump("follow-up streaming", func() bool { return a.sess.CanStop() })
		startSaying(a, tr, "transcribe/0", textEditApp, "dictation to cancel")
		tap(a, proto.HotkeyCancel, textEditApp)
		a.pump("dictation cancelled, follow-up still streaming", func() bool { return a.sess.State == session.Cancelled })
		if a.bgID == "" || a.bgSess.State != session.Composing || a.followUp != a.answer.id {
			t.Fatalf("Esc stole the background follow-up: bg=%q bgState=%s followUp=%q", a.bgID, a.bgSess.State, a.followUp)
		}
		if len(a.pasted()) != 0 || !a.box.shown || a.boxViewState().Card == nil {
			t.Fatalf("card or paste wrong after cancel: pasted=%v box=%v", a.pasted(), a.box.shown)
		}
		a.boxStop()
		a.pump("follow-up stopped into card", func() bool { return a.bgID == "" && a.answer.open && len(a.answer.turns) == 2 })
		if a.answer.conv != conv || len(a.pasted()) != 0 {
			t.Fatalf("after follow-up stop: conv=%q want %q pasted=%v", a.answer.conv, conv, a.pasted())
		}
	})

	t.Run("no speech", func(t *testing.T) {
		chat := &fakeChat{text: "one"}
		a, tr := keptApp(t, t.TempDir(), "switch=com.apple.TextEdit,"+boxScript(t), chat, "summarize", true)
		a.pump("card", func() bool { return a.answer.open })
		a.updateSettings(func(s *settings.Settings) { s.Features.Transcribe.Enhance = false })
		conv, text, boxText := a.answer.conv, a.answer.text, a.box.text
		startSaying(a, tr, "transcribe/0", textEditApp, "")
		tap(a, "transcribe/0", textEditApp)
		a.pump("no-speech end and notice", func() bool { return a.sess.State.Ended() && a.notice != nil })
		if a.sess.Inserted || a.sess.Result != "" || a.sess.Problem == nil || a.sess.Problem.Code != session.ProblemNoWords || a.notice == nil {
			t.Fatalf("no-speech rule changed: result=%q inserted=%v problem=%+v notice=%+v", a.sess.Result, a.sess.Inserted, a.sess.Problem, a.notice)
		}
		checkUntouched(t, a, conv, text, boxText, 1, conv)
	})

	t.Run("ASR failure", func(t *testing.T) {
		chat := &fakeChat{text: "one"}
		set, models, tr := fileSetup(t, "summarize", chat)
		wrapped := &toggleFailASR{fakeTranscriptions: tr}
		models.ASRP = wrapped
		a := newSessionApp(t, "switch=com.apple.TextEdit,"+boxScript(t), func(s *settings.Settings) {
			set(s)
			s.Features.Rewrite.ShowCard = true
			s.Features.Transcribe.Enhance = false
		}, models)
		a.pump("card", func() bool { return a.answer.open && a.sess.State.Ended() })
		conv, text := a.answer.conv, a.answer.text
		wrapped.fail.Store(true)
		startSaying(a, tr, "transcribe/0", textEditApp, "will fail")
		tap(a, "transcribe/0", textEditApp)
		a.pump("ASR failure end and notice", func() bool { return a.sess.State.Ended() && a.notice != nil })
		if a.sess.Inserted || a.sess.Result != "" || a.sess.Problem == nil || a.sess.Problem.Code != session.ProblemASR || a.notice == nil {
			t.Fatalf("ASR failure rule changed: result=%q inserted=%v problem=%+v notice=%+v", a.sess.Result, a.sess.Inserted, a.sess.Problem, a.notice)
		}
		checkUntouched(t, a, conv, text, "", 1, "")
	})
}

// TestTranscribeFailuresWhileRewriteStreams guards failed dictations
// beside a streaming Rewrite, which coexist never drives (its guest
// dictations never fail and its refused-dictation case in
// TestTranscribeRefusedKeepsTheAnswerStreaming only covers a streaming
// card without checking a.sessionsSaved): (1) ProblemNoWords and (2)
// ProblemASR mid-first-turn-stream keep bgID/bgSess Composing, the card
// view and the recording bar beside them, paste nothing, and the stream
// still finishes once into the card via boxStop; (3) a refused Transcribe
// start (no transcribe ASR model) beside an answered Rewrite card shows
// the exact notice and leaves turns and a.sessionsSaved unchanged.
func TestTranscribeFailuresWhileRewriteStreams(t *testing.T) {
	newStreaming := func(t *testing.T, failASR bool) (*sessionApp, *fakeTranscriptions, *toggleFailASR, string) {
		t.Helper()
		chat := &fakeChat{text: "streaming first answer that takes a while", stall: true, chunkDelay: 30 * time.Millisecond}
		set, models, tr := fileSetup(t, "first instruction", chat)
		wrapped := &toggleFailASR{fakeTranscriptions: tr}
		models.ASRP = wrapped
		a := newSessionApp(t, "switch=com.apple.TextEdit,"+boxScript(t), func(s *settings.Settings) {
			set(s)
			s.Features.Rewrite.ShowCard = true
			s.Features.Transcribe.Enhance = false
		}, models)
		a.pump("first turn streaming", func() bool { return a.sess.State == session.Composing && a.sess.CanStop() && a.sess.Draft != "" })
		wrapped.fail.Store(failASR)
		s1 := a.sess.ID
		return a, tr, wrapped, s1
	}

	checkStreamKept := func(t *testing.T, a *sessionApp, s1 string) {
		t.Helper()
		if len(a.pasted()) != 0 || a.boxDictationID != "" {
			t.Fatalf("pasted or box filled on failed dictation: pasted=%v boxDictation=%q", a.pasted(), a.boxDictationID)
		}
		if a.bgID != s1 || a.bgSess.Kind != store.KindRewrite || a.bgSess.State != session.Composing || !a.box.shown || a.boxViewState().Card == nil {
			t.Fatalf("Rewrite stream disturbed: bg=%q (want %q) state=%s boxShown=%v", a.bgID, s1, a.bgSess.State, a.box.shown)
		}
		if a.overlayModeNow() != ovRecording {
			t.Fatalf("streaming card not beside recording bar: mode %s", a.overlayModeNow())
		}
	}

	t.Run("no speech while first turn streams", func(t *testing.T) {
		a, tr, _, s1 := newStreaming(t, false)
		startSaying(a, tr, "transcribe/0", textEditApp, "")
		checkStreamKept(t, a, s1)
		tap(a, "transcribe/0", textEditApp)
		a.pump("T1 no-speech end and notice", func() bool { return a.sess.State.Ended() && a.notice != nil })
		if a.sess.Problem == nil || a.sess.Problem.Code != session.ProblemNoWords || a.notice == nil {
			t.Fatalf("no-speech problem/notice missing: problem=%+v notice=%+v", a.sess.Problem, a.notice)
		}
		if a.bgID != s1 || !a.box.shown || a.boxViewState().Card == nil || len(a.pasted()) != 0 || a.boxDictationID != "" {
			t.Fatalf("after T1 no speech: bg=%q box=%v card=%v pasted=%v", a.bgID, a.box.shown, a.boxViewState().Card != nil, a.pasted())
		}
		a.boxStop()
		a.pump("first turn finishes into card once", func() bool { return a.bgID == "" && a.answer.open })
		if a.answer.text != "streaming first answer that takes a while" || len(a.answer.turns) != 1 || a.answer.conv != s1 || len(a.pasted()) != 0 {
			t.Fatalf("stream end after failed dictation: %+v pasted=%v", a.answer, a.pasted())
		}
	})

	t.Run("ASR failure while first turn streams", func(t *testing.T) {
		a, tr, _, s1 := newStreaming(t, true)
		startSaying(a, tr, "transcribe/0", textEditApp, "will fail")
		checkStreamKept(t, a, s1)
		tap(a, "transcribe/0", textEditApp)
		a.pump("T1 ASR failure end and notice", func() bool { return a.sess.State.Ended() && a.notice != nil })
		if a.sess.Problem == nil || a.sess.Problem.Code != session.ProblemASR || a.notice == nil {
			t.Fatalf("ASR failure problem/notice missing: problem=%+v notice=%+v", a.sess.Problem, a.notice)
		}
		if a.bgID != s1 || !a.box.shown || a.boxViewState().Card == nil || len(a.pasted()) != 0 || a.boxDictationID != "" {
			t.Fatalf("after T1 ASR failure: bg=%q box=%v card=%v pasted=%v", a.bgID, a.box.shown, a.boxViewState().Card != nil, a.pasted())
		}
		a.boxStop()
		a.pump("first turn finishes into card once", func() bool { return a.bgID == "" && a.answer.open })
		if a.answer.text != "streaming first answer that takes a while" || len(a.answer.turns) != 1 || a.answer.conv != s1 || len(a.pasted()) != 0 {
			t.Fatalf("stream end after failed dictation: %+v pasted=%v", a.answer, a.pasted())
		}
	})

	t.Run("refused start beside answered Rewrite card", func(t *testing.T) {
		chat := &fakeChat{text: "one"}
		set, models, _ := fileSetup(t, "summarize", chat)
		models.ASRFeatures = []string{"rewrite"} // no transcribe speech model -> sessionBlocker refuses start
		a := newSessionApp(t, "switch=com.apple.TextEdit,"+boxScript(t), func(s *settings.Settings) {
			set(s)
			s.Privacy.KeepHistory = true
			s.Features.SessionsOn = true
			s.Features.Rewrite.ShowCard = true
			s.Features.Transcribe.Enhance = false
		}, models)
		a.loadSessions()
		a.pump("sessions loaded", func() bool { return a.sessionsLoaded })
		a.pump("answered Rewrite card and title", func() bool {
			return a.answer.open && a.answer.text == "one" && a.sess.State.Ended() && a.slots[0].title == "one"
		})
		pumpSavedDoc(t, a)
		savedBefore, conv, turns := a.sessionsSaved, a.answer.conv, len(a.answer.turns)
		tap(a, "transcribe/0", textEditApp)
		a.pump("refused notice", func() bool { return a.notice != nil })
		settleQueue(a)
		if a.notice.text != "No speech model is installed." || a.sess.Kind != store.KindRewrite || !a.answer.open || a.answer.conv != conv || len(a.answer.turns) != turns || a.boxDictationID != "" || len(a.pasted()) != 0 {
			t.Fatalf("refused start disturbed Rewrite card: notice=%q answer=%+v pasted=%v", a.notice.text, a.answer, a.pasted())
		}
		pumpSavedDoc(t, a)
		if a.sessionsSaved != savedBefore {
			t.Fatalf("refused start changed saved sessions:\nbefore %s\nafter  %s", savedBefore, a.sessionsSaved)
		}
	})
}

// TestTranscribeNonInsertedCardKeepsRewrite guards uninserted Transcribe
// cards that the coexist table never produces (its only guest card is a
// Translate temporary card closed by Esc before any copy/replace):
//   - ReasonReplace card fields and cachedCard().Replace, slot conv and
//     disk Card ref still pointing at Rewrite's conv while guest card is up,
//     and Esc (not insert) restoring Rewrite with zero pastes;
//   - ShowCard on ReasonReplace + insertAnswer pasting once and restoring;
//   - ReasonCard CanCopy with CopyResult=false neither auto-copying nor
//     pasting, and closeAnswer restoring the Rewrite card and box;
//   - read-only target auto-copying once (copied/copyText) without pasting
//     and closeAnswer restoring Rewrite's conv.
//
// The per-subtest assertions below are these guards, kept intact.
func TestTranscribeNonInsertedCardKeepsRewrite(t *testing.T) {
	selectionOpts := "switch=com.apple.TextEdit," + helpertest.Opt("selection", "Good morning.") + "," + boxScript(t)

	t.Run("selection ReasonReplace ShowCard off then Esc restores Rewrite", func(t *testing.T) {
		chat := &fakeChat{text: "one"}
		a, tr := keptApp(t, t.TempDir(), selectionOpts, chat, "summarize", true)
		a.pump("card", func() bool { return a.answer.open && a.sess.State.Ended() })
		a.updateSettings(func(s *settings.Settings) { s.Features.Transcribe.Enhance = false })
		conv, idx := a.answer.conv, a.slotIndex(a.slot)
		slotConv := a.slots[idx].conv
		startSaying(a, tr, "transcribe/0", textEditApp, "replacement words")
		tap(a, "transcribe/0", textEditApp)
		a.pump("Replace card", func() bool { return a.sess.State == session.Done && a.sess.Delivery == deliver.ReasonReplace })
		if !a.answer.open || a.answer.kind != store.KindTranscribe || !a.answer.temporary || !a.answer.replace {
			t.Fatalf("Replace card state: %+v", a.answer)
		}
		if cardTextForTest(a.cachedCard()) != "replacement words" || !a.cachedCard().Replace || a.slots[idx].conv != slotConv || len(a.pasted()) != 0 {
			t.Fatalf("Replace card view/refs: text=%q slots.conv=%q pasted=%v", cardTextForTest(a.cachedCard()), a.slots[idx].conv, a.pasted())
		}
		pumpSavedDoc(t, a)
		if got := slotSaved(t, readSavedSessions(t, a), a.slot).Card; got != conv {
			t.Fatalf("disk card while Replace card open = %q, want Rewrite conv %q", got, conv)
		}
		tap(a, proto.HotkeyCancel, textEditApp)
		a.pump("Esc closed Replace card", func() bool { return a.answer.open && a.answer.kind == store.KindRewrite })
		if a.answer.conv != conv || a.answer.text != "one" || len(a.answer.turns) != 1 || a.under.open || !a.box.open || len(a.pasted()) != 0 || a.slots[idx].conv != slotConv {
			t.Fatalf("after Esc: answer=%+v under=%v box=%v pasted=%v", a.answer, a.under.open, a.box.open, a.pasted())
		}
	})

	t.Run("selection ReasonReplace ShowCard on then Insert pastes once and restores Rewrite", func(t *testing.T) {
		chat := &fakeChat{text: "one"}
		a, tr := keptApp(t, t.TempDir(), selectionOpts, chat, "summarize", true)
		a.pump("card", func() bool { return a.answer.open && a.sess.State.Ended() })
		a.updateSettings(func(s *settings.Settings) {
			s.Features.Transcribe.Enhance = false
			s.Features.Transcribe.ShowCard = true
		})
		conv, idx := a.answer.conv, a.slotIndex(a.slot)
		slotConv := a.slots[idx].conv
		startSaying(a, tr, "transcribe/0", textEditApp, "replacement words")
		tap(a, "transcribe/0", textEditApp)
		a.pump("Replace card with ShowCard on", func() bool { return a.sess.State == session.Done && a.sess.Card })
		if !a.answer.open || a.answer.kind != store.KindTranscribe || !a.answer.temporary || !a.answer.replace || len(a.pasted()) != 0 {
			t.Fatalf("ShowCard Replace card: %+v pasted=%v", a.answer, a.pasted())
		}
		a.insertAnswer()
		a.pump("Replace pasted and Rewrite card back", func() bool { return a.answer.open && a.answer.kind == store.KindRewrite })
		if p := a.pasted(); len(p) != 1 || p[0].Text != "replacement words" || p[0].TargetPID != textEditApp.PID {
			t.Fatalf("Replace pasted %+v", p)
		}
		if a.answer.conv != conv || a.answer.text != "one" || len(a.answer.turns) != 1 || !a.box.open || a.slots[idx].conv != slotConv {
			t.Fatalf("after Replace insert: answer=%+v box=%v slotConv=%q", a.answer, a.box.open, a.slots[idx].conv)
		}
	})

	t.Run("ShowCard on plain dictation ReasonCard keeps copy rules and box", func(t *testing.T) {
		chat := &fakeChat{text: "one"}
		a, tr := keptApp(t, t.TempDir(), "switch=com.apple.TextEdit,"+boxScript(t), chat, "summarize", true)
		a.pump("card", func() bool { return a.answer.open && a.sess.State.Ended() })
		var copied []string
		a.copyText = func(s string) error { copied = append(copied, s); return nil }
		a.updateSettings(func(s *settings.Settings) {
			s.Features.Transcribe.Enhance = false
			s.Features.Transcribe.ShowCard = true
			s.General.CopyResult = false
		})
		conv := a.answer.conv
		startSaying(a, tr, "transcribe/0", textEditApp, "card only words")
		tap(a, "transcribe/0", textEditApp)
		a.pump("ReasonCard card", func() bool { return a.sess.State == session.Done && a.sess.Delivery == deliver.ReasonCard })
		if !a.answer.open || a.answer.kind != store.KindTranscribe || !a.answer.temporary || a.answer.replace || len(a.pasted()) != 0 || len(copied) != 0 {
			t.Fatalf("ReasonCard: card=%+v pasted=%v copied=%v", a.answer, a.pasted(), copied)
		}
		if !a.cachedCard().CanCopy || cardTextForTest(a.cachedCard()) != "card only words" {
			t.Fatalf("ReasonCard copy affordance missing: %+v", a.cachedCard())
		}
		a.closeAnswer()
		if !a.answer.open || a.answer.kind != store.KindRewrite || a.answer.conv != conv || !a.box.open || a.boxAnswered() == false {
			t.Fatalf("after closing ReasonCard: %+v box=%v answered=%v", a.answer, a.box.open, a.boxAnswered())
		}
	})

	t.Run("readonly target not inserted copies and restores on close", func(t *testing.T) {
		chat := &fakeChat{text: "one"}
		opts := "switch=com.apple.TextEdit," + helpertest.Opt("readonly", textEditApp.BundleID) + "," + boxScript(t)
		a, tr := keptApp(t, t.TempDir(), opts, chat, "summarize", true)
		a.pump("card", func() bool { return a.answer.open && a.sess.State.Ended() })
		var copied []string
		a.copyText = func(s string) error { copied = append(copied, s); return nil }
		a.updateSettings(func(s *settings.Settings) {
			s.Features.Transcribe.Enhance = false
			s.Features.Transcribe.ShowCard = false
			s.General.CopyResult = false
		})
		conv := a.answer.conv
		startSaying(a, tr, "transcribe/0", textEditApp, "readonly words")
		tap(a, "transcribe/0", textEditApp)
		a.pump("not inserted card", func() bool { return a.sess.State == session.Done && a.sess.Card })
		if !a.answer.open || a.answer.kind != store.KindTranscribe || !a.answer.temporary || !a.answer.readOnly || !a.answer.copied || len(copied) != 1 || copied[0] != "readonly words" || len(a.pasted()) != 0 {
			t.Fatalf("readonly card: %+v copied=%v pasted=%v", a.answer, copied, a.pasted())
		}
		a.closeAnswer()
		if !a.answer.open || a.answer.kind != store.KindRewrite || a.answer.conv != conv || len(copied) != 1 {
			t.Fatalf("readonly after close: %+v copied=%v", a.answer, copied)
		}
	})
}

// TestTranscribeResultCardOverBackgroundAnswer guards a guest card over
// a background answer that coexist never builds: coexist's guest cards
// are Translate cards and close before any stream finishes. Here (1) a
// Transcribe ReasonCard stays on top while a background follow-up
// finishes into a.under (turns=2, text merged once) without displacing
// it, and closeAnswer reveals the merged Rewrite card; (2) Esc closes the
// Transcribe card without stopping the background first-turn stream.
// LLM gates replace the 3.2 s and 4.5 s fixed delays.
func TestTranscribeResultCardOverBackgroundAnswer(t *testing.T) {
	t.Run("background follow-up merges under T1 card and merges once on close", func(t *testing.T) {
		chat := &fakeChat{text: "one"}
		a, tr := keptApp(t, t.TempDir(), "switch=com.apple.TextEdit,"+boxScript(t), chat, "summarize", true)
		a.pump("card", func() bool { return a.answer.open && a.sess.State.Ended() })
		a.updateSettings(func(s *settings.Settings) {
			s.Features.Transcribe.Enhance = false
			s.Features.Transcribe.ShowCard = true
		})
		conv := a.answer.conv
		gate := make(chan struct{})
		chat.mu.Lock()
		chat.text = "second answer"
		chat.onRequest = func() { <-gate }
		chat.mu.Unlock()
		tr.setText("second instruction")
		if !a.followUpAnswer("") {
			t.Fatal("follow-up did not start")
		}
		a.pump("follow-up recording", func() bool { return a.sess.State == session.Recording && len(a.sess.Levels) >= 5 })
		a.boxSendNow()
		a.pump("follow-up composing", func() bool { return a.sess.State == session.Composing && a.sess.Card })
		s2 := a.sess.ID
		startSaying(a, tr, "transcribe/0", textEditApp, "top dictation card")
		if a.bgID != s2 {
			t.Fatalf("follow-up not backgrounded: bg=%q want %q", a.bgID, s2)
		}
		tap(a, "transcribe/0", textEditApp)
		a.pump("T1 card on top", func() bool {
			return a.sess.State == session.Done && a.sess.Delivery == deliver.ReasonCard && a.answer.kind == store.KindTranscribe
		})
		if !(a.answer.temporary && a.answer.kind == store.KindTranscribe && (a.under.open || a.box.open || a.bgVisible())) {
			t.Fatalf("T1 card not over Rewrite: answer=%+v under=%+v", a.answer, a.under)
		}
		// While T1's card is still open, the background follow-up finishes.
		close(gate)
		a.pump("follow-up finishes under T1 card", func() bool { return a.bgID == "" })
		if !a.answer.open || a.answer.kind != store.KindTranscribe || !a.answer.temporary {
			t.Fatalf("T1 card displaced by background finish: %+v", a.answer)
		}
		if !a.under.open || a.under.conv != conv || len(a.under.turns) != 2 || a.under.text != "second answer" {
			t.Fatalf("under card not merged once: %+v", a.under)
		}
		if !a.box.open || len(a.pasted()) != 0 {
			t.Fatalf("box dropped or pasted: box=%v pasted=%v", a.box.open, a.pasted())
		}
		a.closeAnswer()
		if !a.answer.open || a.answer.kind != store.KindRewrite || a.answer.temporary || a.answer.conv != conv || len(a.answer.turns) != 2 || a.answer.text != "second answer" || !a.box.open || !a.boxAnswered() {
			t.Fatalf("after closing T1 card: answer=%+v boxAnswered=%v", a.answer, a.boxAnswered())
		}
	})

	t.Run("Esc closes T1 card without stopping streaming background answer", func(t *testing.T) {
		gate := make(chan struct{})
		chat := &fakeChat{text: "box first answer", onRequest: func() { <-gate }}
		set, models, tr := fileSetup(t, "first box instruction", chat)
		a := newSessionApp(t, "switch=com.apple.TextEdit,"+boxScript(t), func(s *settings.Settings) {
			set(s)
			s.Features.Rewrite.ShowCard = true
			s.Features.Transcribe.Enhance = false
			s.Features.Transcribe.ShowCard = true
		}, models)
		a.pump("box first turn composing", func() bool { return a.sess.State == session.Composing && a.sess.Card && a.box.open })
		s1 := a.sess.ID
		startSaying(a, tr, "transcribe/0", textEditApp, "t1 over first turn")
		tap(a, "transcribe/0", textEditApp)
		a.pump("T1 card over first turn", func() bool {
			return a.sess.State == session.Done && a.answer.open && a.answer.kind == store.KindTranscribe
		})
		if a.bgID != s1 || !(a.answer.temporary && a.answer.kind == store.KindTranscribe) {
			t.Fatalf("not over first-turn stream: bg=%q answer=%+v", a.bgID, a.answer)
		}
		tap(a, proto.HotkeyCancel, textEditApp)
		a.pump("Esc closed T1 card", func() bool { return !a.answer.open })
		if a.bgID != s1 || a.bgSess.State != session.Composing {
			t.Fatalf("Esc stopped background stream: bg=%q state=%s", a.bgID, a.bgSess.State)
		}
		close(gate)
		a.pump("first turn finishes after T1 card closed", func() bool { return a.bgID == "" && a.answer.open })
		if a.answer.kind != store.KindRewrite || a.answer.text != "box first answer" || len(a.answer.turns) != 1 || len(a.pasted()) != 0 {
			t.Fatalf("first turn after Esc: %+v pasted=%v", a.answer, a.pasted())
		}
	})
}

// A dictation's bar beside a Rewrite window that fills the screen stays on
// the screen, over a part of the window, on the side with more room.
func TestBesideBarStaysOnScreen(t *testing.T) {
	area := mygo.Rectangle{Y: 25, Width: 1280, Height: 695}
	for name, tc := range map[string]struct {
		cardY, cardH int
		top          bool
	}{
		"more room below": {25, 617, false},
		"more room above": {103, 617, true},
		"full height":     {25, 695, true},
	} {
		for _, position := range []string{"top", "bottom"} {
			t.Run(name+"/"+position, func(t *testing.T) {
				a, _, _ := newTestApp(t)
				a.prefs.Overlay.Position = position
				a.ov.area = area
				a.box.open, a.box.shown, a.box.winShown = true, true, true
				a.box.frame = mygo.Rectangle{X: 340, Y: tc.cardY, Width: 600, Height: tc.cardH}
				a.sess.ID, a.sess.Kind, a.sess.State = "dictation", store.KindTranscribe, session.Recording
				f := a.overlayFrame(ovRecording, 300, 112)
				if f.Y < area.Y-layout.Pad || f.Y+f.Height > area.Y+area.Height+layout.Pad {
					t.Fatalf("the bar is off the screen: %+v in %+v", f, area)
				}
				if top := f.Y+f.Height/2 < area.Y+area.Height/2; top != tc.top {
					t.Fatalf("the bar is on the side with less room: %+v, window %+v", f, a.box.frame)
				}
			})
		}
	}
}

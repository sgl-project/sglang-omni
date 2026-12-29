package main

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func newDegradedPolishApp(t *testing.T, keepHistory bool) (*sessionApp, *fakeChat, *fakeTranscriptions) {
	t.Helper()
	chat := &fakeChat{status: 500}
	set, keys, transcriptions := fileSetup(t, "hello there", chat)
	events := script(t,
		hotkeyLine(0, "transcribe/0", proto.PhaseTrigger),
		hotkeyLine(400, "transcribe/0", proto.PhaseTrigger),
	)
	a := newSessionApp(t, events, func(s *settings.Settings) {
		set(s)
		s.Privacy.KeepHistory = keepHistory
	}, keys)
	a.pump("the degraded result", func() bool { return a.sess.State.Ended() })
	if !a.sess.CanRetryPolish() {
		t.Fatalf("no polish retry for %+v", a.sess)
	}
	if a.notice == nil || a.notice.action != actionPolishRetry {
		t.Fatalf("degraded notice action: %+v", a.notice)
	}
	return a, chat, transcriptions
}

func currentPolishCard(a *sessionApp) sessionCardViewState {
	return buildSessionCardViewState(i18n.NewTranslator("en"), a.sessionCardProjectionInput())
}

func TestSessionPolishRetryFromNotice(t *testing.T) {
	for _, keepHistory := range []bool{true, false} {
		t.Run(map[bool]string{true: "history on", false: "history off"}[keepHistory], func(t *testing.T) {
			a, chat, transcriptions := newDegradedPolishApp(t, keepHistory)
			id := a.sess.ID
			requests, asrCalls, pastes := len(chat.requests()), transcriptions.calls, len(a.pasted())
			chat.set("Polished.", 0)
			a.noticeAction(actionPolishRetry)
			a.pump("the polished card", func() bool { return a.answer.polishResolved })
			if got := len(chat.requests()); got != requests+1 {
				t.Errorf("%d LLM requests after retry, want %d", got, requests+1)
			}
			if transcriptions.calls != asrCalls || len(a.pasted()) != pastes {
				t.Errorf("retry recognised or pasted again: ASR %d -> %d, pastes %d -> %d",
					asrCalls, transcriptions.calls, pastes, len(a.pasted()))
			}
			card := currentPolishCard(a)
			if len(card.Blocks) == 0 || card.Blocks[0].Text != "Polished." || card.Busy || card.CanRetryPolish || !card.CanInsert {
				t.Errorf("polished card: %+v", card)
			}
			entries := a.history()
			if keepHistory {
				if len(entries) != 1 || entries[0].ID != id || entries[0].RawText != "hello there" ||
					entries[0].Result != "Polished." || entries[0].Error != "" {
					t.Errorf("same history entry was not updated in place: %+v", entries)
				}
			} else if len(entries) != 0 {
				t.Errorf("history disabled but retry created an entry: %+v", entries)
			}
		})
	}
}

func TestSessionPolishRetryFailureKeepsRecognisedTextAndRetry(t *testing.T) {
	a, chat, transcriptions := newDegradedPolishApp(t, true)
	asrCalls, pastes := transcriptions.calls, len(a.pasted())
	warning := degradedLLMText(a.sess.Problem, false)
	a.noticeAction(actionPolishRetry) // the same HTTP failure happens again
	a.pump("the failed retry", func() bool { return a.answer.open && !a.answer.polishing })
	card := currentPolishCard(a)
	if len(card.Blocks) == 0 || card.Blocks[0].Text != "hello there" || card.Message != warning {
		t.Errorf("failed retry did not retain recognised text and warning: %+v", card)
	}
	if !card.CanRetryPolish || card.Busy || a.answer.polishResolved {
		t.Errorf("failed retry is not available again: %+v", card)
	}
	if transcriptions.calls != asrCalls || len(a.pasted()) != pastes {
		t.Errorf("failed retry recognised or pasted again")
	}
	if entries := a.history(); len(entries) != 1 || entries[0].Error == "" || entries[0].Result != "hello there" {
		t.Errorf("failed retry changed history: %+v", entries)
	}
	chat.set("Polished.", 0)
	a.retryPolish()
	a.pump("a later successful retry", func() bool { return a.answer.polishResolved })
	if a.answer.text != "Polished." {
		t.Errorf("retry after failure: %q", a.answer.text)
	}
}

func TestSessionPolishRetryDoubleClickRunsOnce(t *testing.T) {
	a, chat, _ := newDegradedPolishApp(t, true)
	requests := len(chat.requests())
	chat.set("Polished.", 0)
	secondClick := false
	chat.onRequest = func() {
		if !secondClick {
			secondClick = true
			a.retryPolish() // the in-flight click: the real action must ignore it
		}
	}
	a.noticeAction(actionPolishRetry)
	a.pump("the only polish retry", func() bool { return a.answer.polishResolved })
	if !secondClick || len(chat.requests()) != requests+1 {
		t.Errorf("double click started %d requests, want one", len(chat.requests())-requests)
	}
}

func TestSessionPolishRetryNewDictationSupersedes(t *testing.T) {
	a, chat, _ := newDegradedPolishApp(t, true)
	oldID, requests, pastes := a.sess.ID, len(chat.requests()), len(a.pasted())
	chat.set("Polished.", 0)
	started := false
	var blocker *sessionNotice
	chat.onRequest = func() {
		if started {
			return
		}
		started = true
		_, blocker = a.startSessionID(session.StartRequest{Kind: store.KindTranscribe, Target: a.sess.Target})
	}
	a.noticeAction(actionPolishRetry)
	a.pump("the new dictation", func() bool { return a.sess.ID != oldID && a.sess.State.Live() })
	a.drain(100 * time.Millisecond) // let the superseded retry completion land
	if !started || blocker != nil {
		t.Errorf("new dictation did not start: started=%t blocker=%+v", started, blocker)
	}
	if a.polishRetry.id != "" || a.answer.open && a.answer.id == oldID {
		t.Errorf("superseded retry still owns the card: %+v", a.answer)
	}
	if len(chat.requests()) != requests+1 || len(a.pasted()) != pastes {
		t.Errorf("superseded retry delivered more work: requests=%d pastes=%d", len(chat.requests())-requests, len(a.pasted())-pastes)
	}
}

func TestSessionPolishRetryCloseCancels(t *testing.T) {
	a, chat, _ := newDegradedPolishApp(t, true)
	requests := len(chat.requests())
	chat.set("Polished.", 0)
	closed := false
	chat.onRequest = func() {
		if !closed {
			closed = true
			a.closeAnswer()
		}
	}
	a.noticeAction(actionPolishRetry)
	a.drain(100 * time.Millisecond)
	if !closed || a.answer.open || a.polishRetry.id != "" {
		t.Errorf("closed retry reopened or stayed active: closed=%t card=%+v retry=%+v", closed, a.answer, a.polishRetry)
	}
	if len(chat.requests()) != requests+1 {
		t.Errorf("closed retry started %d requests, want one", len(chat.requests())-requests)
	}
}

func TestSessionPolishRetryWhenRawTextNotInserted(t *testing.T) {
	chat := &fakeChat{status: 500}
	set, keys, transcriptions := fileSetup(t, "hello there", chat)
	events := script(t,
		hotkeyLine(0, "transcribe/0", proto.PhaseTrigger),
		hotkeyLine(400, "transcribe/0", proto.PhaseTrigger),
	)
	a := newSessionApp(t, "readonly,"+events, set, keys)
	a.pump("the degraded card", func() bool { return a.sess.State.Ended() })
	if !a.sess.CanRetryPolish() || a.sess.Inserted || !a.sess.Card || !a.answer.open || len(a.pasted()) != 0 {
		t.Fatalf("raw text was not already left in the card: %+v", a.sess)
	}
	if state := currentPolishCard(a); !state.CanRetryPolish || state.Busy {
		t.Fatalf("card retry projection: %+v", state)
	}
	asrCalls := transcriptions.calls
	chat.set("Polished.", 0)
	a.retryPolish()
	a.pump("the polished card", func() bool { return a.answer.polishResolved })
	if a.answer.text != "Polished." || transcriptions.calls != asrCalls || len(a.pasted()) != 0 {
		t.Errorf("retry inserted or recognised text: card=%q ASR=%d pastes=%d", a.answer.text, transcriptions.calls, len(a.pasted()))
	}
	if state := currentPolishCard(a); state.CanRetryPolish || state.Busy {
		t.Errorf("resolved card retry projection: %+v", state)
	}
}

func TestSessionCardPolishRetryProjection(t *testing.T) {
	snapshot := session.Snapshot{ID: "transcribe-1", Kind: store.KindTranscribe, State: session.Done, Spoken: "hello there",
		Problem: &session.Problem{Code: session.ProblemLLM, Degraded: true}}
	answer := answerCard{open: true, id: snapshot.ID, kind: store.KindTranscribe, text: "hello there"}
	input := sessionCardProjectionInput{Snapshot: snapshot, Answer: answer}
	state := buildSessionCardViewState(i18n.NewTranslator("en"), input)
	if !state.CanRetryPolish || state.CanRetry || state.Failed {
		t.Fatalf("degraded Transcribe projection: %+v", state)
	}
	key, label, enabled, _ := cardMain(&state)
	if key != "ov-card-polish-retry" || label != "Polish again" || !enabled {
		t.Errorf("polish retry control: %q %q %t", key, label, enabled)
	}
	if got := noticeActionLabelFor(i18n.NewTranslator("en"), actionPolishRetry); got != "Polish again" {
		t.Errorf("notice retry label: %q", got)
	}
	input.Answer.polishing = true
	state = buildSessionCardViewState(i18n.NewTranslator("en"), input)
	if state.CanRetryPolish || !state.Busy {
		t.Errorf("in-flight projection: %+v", state)
	}
	input.Answer.polishing, input.Answer.polishResolved = false, true
	state = buildSessionCardViewState(i18n.NewTranslator("en"), input)
	if state.CanRetryPolish || state.Busy {
		t.Errorf("resolved projection: %+v", state)
	}
}

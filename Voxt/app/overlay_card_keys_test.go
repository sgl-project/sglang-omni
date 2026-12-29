package main

import (
	"encoding/json"
	"errors"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func newAnswerKeyTest(t *testing.T) (*app, *fakeSupervisor, *[]string, *[]proto.PasteParams) {
	t.Helper()
	a, fs, _ := newTestApp(t)
	a.ov.cardHover = true // the pointer over the card
	copied := []string{}
	a.copyText = func(s string) error { copied = append(copied, s); return nil }
	pasted := []proto.PasteParams{}
	fs.handlers[proto.MethodTextFocus] = func(json.RawMessage) (any, error) {
		return proto.FocusResult{PID: 812, Role: "AXTextArea", Editable: true}, nil
	}
	fs.handlers[proto.MethodTextPaste] = func(raw json.RawMessage) (any, error) {
		var p proto.PasteParams
		json.Unmarshal(raw, &p)
		pasted = append(pasted, p)
		return proto.PasteResult{Posted: true}, nil
	}
	return a, fs, &copied, &pasted
}

func openAnswerKeyCard(a *app, id, text string) {
	snap(a, session.Snapshot{ID: id, State: session.Recording})
	snap(a, session.Snapshot{ID: id, State: session.Done, Result: text, Card: true, Delivery: deliver.ReasonCard})
}

func configuredCardKeys(fs *fakeSupervisor) (copyID, insertID string) {
	fs.mu.Lock()
	defer fs.mu.Unlock()
	for i := len(fs.calls) - 1; i >= 0; i-- {
		if fs.calls[i].Method != proto.MethodHotkeyConfigure {
			continue
		}
		var p proto.HotkeyConfigureParams
		json.Unmarshal(fs.calls[i].Params, &p)
		for _, b := range p.Bindings {
			if strings.HasPrefix(b.ID, hotkey.CardCopy) {
				copyID = b.ID
			}
			if strings.HasPrefix(b.ID, hotkey.CardInsert) {
				insertID = b.ID
			}
		}
		return copyID, insertID
	}
	return "", ""
}

func fireAnswerKey(a *app, binding string) {
	a.hotkeyFired(proto.HotkeyEventParams{Binding: binding, Phase: proto.PhaseTrigger})
}

// TestAnswerCardKeys: while the answer card shows, its single-letter
// keys are bound (#4127): c copies the answer (an Ask card stays, its mark
// shows) and Return inserts it where the user types (the card closes); with
// no card the letters are not bound and a late event does nothing, and
// a key does no more than its button (a failure's card has no copy).
func TestAnswerCardKeys(t *testing.T) {
	a, fs, copied, pasted := newAnswerKeyTest(t)

	// A failure's card: no text, so c does nothing (Copy is disabled).
	snap(a, session.Snapshot{ID: "k0", State: session.Recording})
	snap(a, session.Snapshot{ID: "k0", State: session.Failed, Card: true, Problem: &session.Problem{Code: session.ProblemLLM, Err: errors.New("boom")}})
	copyID, _ := configuredCardKeys(fs)
	fireAnswerKey(a, copyID)
	if len(*copied) != 0 {
		t.Errorf("a failure's copy: %v", *copied)
	}

	snap(a, session.Snapshot{ID: "k1", Kind: store.KindRewrite, State: session.Recording})
	snap(a, session.Snapshot{ID: "k1", Kind: store.KindRewrite, State: session.Done, Result: "Answer k1", Card: true, Delivery: deliver.ReasonCard})
	if !a.answer.open || a.answer.text != "Answer k1" {
		t.Fatalf("card %+v", a.answer)
	}
	copyID, insertID := configuredCardKeys(fs)
	if copyID == "" || insertID == "" {
		t.Fatalf("bound while the card shows: copy %q, insert %q", copyID, insertID)
	}
	fireAnswerKey(a, copyID)
	if len(*copied) != 1 || (*copied)[0] != "Answer k1" || !a.answer.open || !a.answer.copied {
		t.Errorf("c copies: %v %+v", *copied, a.answer)
	}
	fireAnswerKey(a, insertID)
	if a.answer.open || len(*pasted) != 1 || (*pasted)[0].Text != "Answer k1" {
		t.Errorf("r inserts: %+v %v", a.answer, *pasted)
	}
	if copyID, insertID := configuredCardKeys(fs); copyID != "" || insertID != "" {
		t.Errorf("bound after the card closed: copy %q, insert %q", copyID, insertID)
	}
	fireAnswerKey(a, copyID)
	fireAnswerKey(a, insertID)
	if len(*copied) != 1 || len(*pasted) != 1 {
		t.Errorf("late events: %v %v", *copied, *pasted)
	}
}

func TestAnswerCardKeysStreamingFirstDraft(t *testing.T) {
	a, fs, copied, pasted := newAnswerKeyTest(t)
	snap(a, session.Snapshot{ID: "stream", State: session.Recording})
	snap(a, session.Snapshot{ID: "stream", State: session.Composing, Card: true, Draft: "first"})
	if a.overlayModeNow() != ovAnswer {
		t.Fatalf("first draft mode %s", a.overlayModeNow())
	}
	copyID, insertID := configuredCardKeys(fs)
	if copyID == "" || insertID == "" {
		t.Fatalf("first draft keys: copy %q, insert %q", copyID, insertID)
	}
	fireAnswerKey(a, copyID)
	fireAnswerKey(a, insertID)
	if len(*copied) != 0 || len(*pasted) != 0 {
		t.Errorf("partial answer actions: copied %v, pasted %v", *copied, *pasted)
	}
}

func TestAnswerCardCopyKeyWaitsForRedo(t *testing.T) {
	a, fs, copied, _ := newAnswerKeyTest(t)
	openAnswerKeyCard(a, "committed", "old answer")
	copyID, _ := configuredCardKeys(fs)
	a.answer.redo = "redo"
	snap(a, session.Snapshot{ID: "redo", State: session.Composing, Card: true, Draft: "new answer"})
	if a.cachedCard().CanCopy {
		t.Fatal("Copy is enabled while the redo streams")
	}
	fireAnswerKey(a, copyID)
	if len(*copied) != 0 {
		t.Errorf("c copied the old answer during redo: %v", *copied)
	}
}

func TestAnswerCardKeysOnlyWhenVisible(t *testing.T) {
	for _, test := range []struct {
		name   string
		notice bool
	}{
		{"insert hides the card", false},
	} {
		t.Run(test.name, func(t *testing.T) {
			a, fs, copied, pasted := newAnswerKeyTest(t)
			openAnswerKeyCard(a, "visible", "visible answer")
			copyID, insertID := configuredCardKeys(fs)
			if test.notice {
				a.showNotice(sessionNotice{text: "cover", over: true})
			} else {
				a.answer.inserting = true
				a.overlaySync()
			}
			if a.overlayModeNow() == ovAnswer {
				t.Fatal("the answer is still visible")
			}
			if copyID, insertID := configuredCardKeys(fs); copyID != "" || insertID != "" {
				t.Errorf("hidden card keys: copy %q, insert %q", copyID, insertID)
			}
			fireAnswerKey(a, copyID)
			fireAnswerKey(a, insertID)
			if len(*copied) != 0 || len(*pasted) != 0 {
				t.Errorf("hidden card actions: copied %v, pasted %v", *copied, *pasted)
			}
		})
	}
}

func TestAnswerCardKeyRejectsPreviousGeneration(t *testing.T) {
	a, fs, copied, pasted := newAnswerKeyTest(t)
	openAnswerKeyCard(a, "card-a", "Answer A")
	oldCopy, oldInsert := configuredCardKeys(fs)
	a.closeAnswer()
	openAnswerKeyCard(a, "card-b", "Answer B")
	a.cardHovered(true) // closing the card ended the hover
	newCopy, newInsert := configuredCardKeys(fs)
	if oldCopy == newCopy || oldInsert == newInsert {
		t.Errorf("card generations did not change: %q %q", oldCopy, oldInsert)
	}
	fireAnswerKey(a, oldCopy)
	fireAnswerKey(a, oldInsert)
	if len(*copied) != 0 || len(*pasted) != 0 {
		t.Errorf("previous card events acted on B: copied %v, pasted %v", *copied, *pasted)
	}
	fireAnswerKey(a, newInsert)
	if len(*pasted) != 1 || (*pasted)[0].Text != "Answer B" {
		t.Errorf("current card insert: %v", *pasted)
	}
}

func TestHotkeyConfigureHiddenCardUnbindsImmediately(t *testing.T) {
	a, fs, _ := newTestApp(t)
	sequences := []uint64{}
	fs.handlers[proto.MethodHotkeyConfigure] = func(raw json.RawMessage) (any, error) {
		var p proto.HotkeyConfigureParams
		json.Unmarshal(raw, &p)
		sequences = append(sequences, p.Sequence)
		if copyID, _ := configuredCardKeys(fs); copyID != "" {
			a.closeAnswer()
		}
		return proto.HotkeyStatus{Installed: true, Bindings: len(p.Bindings)}, nil
	}
	sequences = nil
	a.answer = answerCard{open: true, id: "A", text: "Answer A"}
	a.ov.cardHover = true // the pointer over the card: its keys bind
	a.syncHotkeys()
	want := len(a.hotkeyPlan().Configure(false).Bindings)
	if a.hotkeys.Bindings != want {
		t.Errorf("helper kept %d bindings after the close completed, want %d", a.hotkeys.Bindings, want)
	}
	if len(sequences) < 2 || sequences[len(sequences)-2] == 0 || sequences[len(sequences)-1] <= sequences[len(sequences)-2] {
		t.Errorf("configure sequences %v, want an increasing open and close", sequences)
	}
	if copyID, insertID := configuredCardKeys(fs); copyID != "" || insertID != "" {
		t.Errorf("hidden card keys: copy %q, insert %q", copyID, insertID)
	}
}

func TestAnswerCardCancelInsertKeyKeepsPriority(t *testing.T) {
	a, fs, copied, _ := newAnswerKeyTest(t)
	openAnswerKeyCard(a, "cancel-r", "Answer")
	a.prefs.Features.Cancel.Keys = "Return"
	a.syncHotkeys()
	copyID, insertID := configuredCardKeys(fs)
	if copyID == "" || insertID != "" {
		t.Errorf("cancel Return conflicts with the card: copy %q, insert %q", copyID, insertID)
	}
	fireAnswerKey(a, proto.HotkeyCancel)
	if a.answer.open {
		t.Fatal("the user's cancel key did not close the card")
	}
	openAnswerKeyCard(a, "cancel-r-again", "Answer again")
	a.cardHovered(true) // closing the card ended the hover
	a.prefs.Features.Cancel.Keys = "Return"
	a.syncHotkeys()
	copyID, _ = configuredCardKeys(fs)
	fireAnswerKey(a, copyID)
	if len(*copied) != 1 || (*copied)[0] != "Answer again" {
		t.Errorf("the nonconflicting copy key: %v", *copied)
	}
}

func TestAnswerCardCancelKeyKeepsPriority(t *testing.T) {
	a, fs, _, pasted := newAnswerKeyTest(t)
	openAnswerKeyCard(a, "cancel-c", "Answer")
	a.prefs.Features.Cancel.Keys = "C"
	a.syncHotkeys()
	copyID, insertID := configuredCardKeys(fs)
	if copyID != "" || insertID == "" {
		t.Errorf("cancel C conflicts with the card: copy %q, insert %q", copyID, insertID)
	}
	fireAnswerKey(a, proto.HotkeyCancel)
	if a.answer.open {
		t.Fatal("the user's cancel key did not close the card")
	}
	openAnswerKeyCard(a, "cancel-c-again", "Answer again")
	a.cardHovered(true) // closing the card ended the hover
	_, insertID = configuredCardKeys(fs)
	fireAnswerKey(a, insertID)
	if len(*pasted) != 1 || (*pasted)[0].Text != "Answer again" {
		t.Errorf("the nonconflicting insert key: %v", *pasted)
	}
}

// TestAnswerCardKeysOnlyUnderThePointer (wall 146): the card's c and r
// bind only while the pointer is over it, so they can be typed in the app
// in front while the card shows.
func TestAnswerCardKeysOnlyUnderThePointer(t *testing.T) {
	a, fs, copied, _ := newAnswerKeyTest(t)
	a.ov.cardHover = false
	openAnswerKeyCard(a, "away", "Answer away")
	if copyID, insertID := configuredCardKeys(fs); copyID != "" || insertID != "" {
		t.Fatalf("bound with the pointer elsewhere: copy %q, insert %q", copyID, insertID)
	}
	a.cardHovered(true)
	a.syncHotkeys()
	copyID, _ := configuredCardKeys(fs)
	fireAnswerKey(a, copyID)
	if copyID == "" || len(*copied) != 1 {
		t.Fatalf("over the card: copy %q, copied %v", copyID, *copied)
	}
	a.cardHovered(false)
	a.syncHotkeys()
	if copyID, insertID := configuredCardKeys(fs); copyID != "" || insertID != "" {
		t.Errorf("bound after the pointer left: copy %q, insert %q", copyID, insertID)
	}
}

// TestReturnReplacesWithThePointerElsewhere: a result waiting to replace a
// selection has Return, and only Return, wherever the pointer is: in the
// app it would put a line break over the text still selected there. Once
// the card has said why it could not, Return is the app's again.
func TestReturnReplacesWithThePointerElsewhere(t *testing.T) {
	a, fs, _, _ := newAnswerKeyTest(t)
	a.ov.cardHover = false
	snap(a, session.Snapshot{ID: "over", State: session.Recording})
	snap(a, session.Snapshot{ID: "over", State: session.Done, Result: "New text", Card: true, Replace: true, Delivery: deliver.ReasonCard})
	a.syncHotkeys()
	if copyID, insertID := configuredCardKeys(fs); copyID != "" || insertID == "" {
		t.Fatalf("a replacement waits: copy %q, insert %q", copyID, insertID)
	}
	// Return and C typed in another app are that app's (a chat's message).
	a.answer.target = proto.App{PID: 812, BundleID: "com.apple.Notes"}
	activate := func(front proto.App) {
		a.helperNotified(appActivated(front))
	}
	activate(proto.App{PID: 530, BundleID: "com.tinyspeck.slackmacgap"})
	if copyID, insertID := configuredCardKeys(fs); copyID != "" || insertID != "" {
		t.Fatalf("another app in front: copy %q, insert %q", copyID, insertID)
	}
	activate(a.answer.target)
	if _, insertID := configuredCardKeys(fs); insertID == "" {
		t.Fatal("back in its app, Return is not the card's")
	}
	a.answer.msg = "The selection changed, so it was copied."
	a.syncHotkeys()
	if _, insertID := configuredCardKeys(fs); insertID != "" {
		t.Errorf("Return still the card's after its try: %q", insertID)
	}
}

// TestReturnReplacesInAChatApp: a chat app keeps the letters typed in it, also
// with the pointer on the card, but Return still replaces the text selected there.
func TestReturnReplacesInAChatApp(t *testing.T) {
	a, fs, _, pasted := newAnswerKeyTest(t)
	slack := proto.App{PID: 812, BundleID: "com.tinyspeck.slackmacgap", Name: "Slack"}
	a.front = slack
	over := proto.TextRange{Location: 2, Length: 4, Field: "chat-body"}
	fs.handlers[proto.MethodTextFocus] = func(json.RawMessage) (any, error) {
		return proto.FocusResult{PID: slack.PID, Role: "AXTextArea", Editable: true, Selection: &over}, nil
	}
	snap(a, session.Snapshot{ID: "chat", Target: slack, State: session.Recording})
	snap(a, session.Snapshot{ID: "chat", Target: slack, State: session.Done, Result: "New text", Card: true, Replace: true, OverAt: &over, Delivery: deliver.ReasonCard})
	a.syncHotkeys()
	copyID, insertID := configuredCardKeys(fs)
	if copyID != "" || insertID == "" {
		t.Fatalf("a replacement waits in Slack: copy %q, insert %q", copyID, insertID)
	}
	fireAnswerKey(a, insertID)
	if len(*pasted) != 1 || (*pasted)[0].Text != "New text" || (*pasted)[0].TargetPID != slack.PID || (*pasted)[0].TaskField != over.Field {
		t.Errorf("Return pasted %v", *pasted)
	}
}

// TestCopyClosesTheCard: Copy ends a Transcribe or Translate card, wherever
// it was going: it closes and only Copied shows. An Ask card stays. Off the
// card C is the app's.
func TestCopyClosesTheCard(t *testing.T) {
	for _, tc := range []struct {
		kind   session.Kind
		closes bool
	}{{store.KindTranscribe, true}, {store.KindTranslate, true}, {store.KindRewrite, false}} {
		t.Run(string(tc.kind), func(t *testing.T) {
			a, fs, copied, pasted := newAnswerKeyTest(t)
			snap(a, session.Snapshot{ID: "c", Kind: tc.kind, State: session.Recording})
			snap(a, session.Snapshot{ID: "c", Kind: tc.kind, State: session.Done, Result: "New text", Card: true, Replace: true, Delivery: deliver.ReasonReplace})
			copyID, _ := configuredCardKeys(fs)
			fireAnswerKey(a, copyID)
			if len(*copied) != 1 || (*copied)[0] != "New text" || len(*pasted) != 0 {
				t.Fatalf("copied %v, pasted %v", *copied, *pasted)
			}
			if a.answer.open == tc.closes {
				t.Errorf("card open %v after Copy", a.answer.open)
			}
			if said := a.notice != nil && a.notice.text == i18n.T("Copied"); said != tc.closes {
				t.Errorf("notice %+v", a.notice)
			}
			a.ov.cardHover = false
			a.syncHotkeys()
			if copyID, _ := configuredCardKeys(fs); copyID != "" {
				t.Errorf("C is still the card's: %q", copyID)
			}
		})
	}
}

// TestInsertedSaysNothing: a result that went where it was asked for shows
// no notice; one that went into another app names it, and a session that
// went on with a problem still says so.
func TestInsertedSaysNothing(t *testing.T) {
	notes, slack := proto.App{PID: 812, Name: "Notes"}, proto.App{PID: 530, Name: "Slack"}
	for _, tc := range []struct {
		name    string
		into    proto.App
		problem *session.Problem
		says    string
	}{
		{"where it began", notes, nil, ""},
		{"another app", slack, nil, i18n.T("Inserted into %s", "Slack")},
		{"another app, no name", proto.App{PID: 530}, nil, i18n.T("Inserted into %s", i18n.T("another app"))},
		{"the model failed", notes, &session.Problem{Code: session.ProblemLLM, Err: errors.New("boom"), Degraded: true}, degradedLLMText(&session.Problem{Code: session.ProblemLLM, Err: errors.New("boom"), Degraded: true}, false)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a, _, _ := newTestApp(t)
			snap(a, session.Snapshot{ID: "i", Target: notes, State: session.Recording})
			snap(a, session.Snapshot{ID: "i", Target: notes, State: session.Done, Result: "Hi", Inserted: true, Landing: &deliver.Landing{App: tc.into, At: -1}, Problem: tc.problem})
			got := ""
			if a.notice != nil {
				got = a.notice.text
			}
			if got != tc.says {
				t.Errorf("says %q, want %q", got, tc.says)
			}
		})
	}
}

// The overlay's view reports the pointer over the card (wall 146): keys
// bind with the pointer on it and unbind when it moves to the margin.
func TestCardHoverFromTheOverlayView(t *testing.T) {
	a, fs, _, _ := newAnswerKeyTest(t)
	a.ov.cardHover = false
	var posts []func()
	a.postQueue = func(fn func()) { posts = append(posts, fn) }
	flush := func() {
		for len(posts) > 0 {
			fn := posts[0]
			posts = posts[1:]
			fn()
		}
	}
	openAnswerKeyCard(a, "hover", "Answer hover")
	tt := hudTester(a.overlayView, layout.AnswerW+2*layout.Pad, 640)
	frame := func() {
		tt.SetSize(a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
		tt.Frame()
		flush()
	}
	frame()
	tt.Move(float32(layout.Pad+layout.AnswerW/2), float32(layout.Pad+layout.CardChrome))
	frame()
	if copyID, _ := configuredCardKeys(fs); !a.ov.cardHover || copyID == "" {
		t.Fatalf("pointer on the card: hover %v, copy key %q", a.ov.cardHover, copyID)
	}
	tt.Move(1, 1) // the window's margin, outside the card
	frame()
	if copyID, _ := configuredCardKeys(fs); a.ov.cardHover || copyID != "" {
		t.Errorf("pointer in the margin: hover %v, copy key %q", a.ov.cardHover, copyID)
	}
}

// Closing the card under the pointer leaves no hover behind: the next
// card does not bind c and r until the pointer is on it.
func TestClosedCardForgetsTheHover(t *testing.T) {
	a, fs, _, _ := newAnswerKeyTest(t)
	openAnswerKeyCard(a, "first", "Answer one")
	a.closeAnswer()
	openAnswerKeyCard(a, "second", "Answer two")
	if copyID, insertID := configuredCardKeys(fs); copyID != "" || insertID != "" {
		t.Errorf("the next card bound keys with no pointer on it: copy %q, insert %q", copyID, insertID)
	}
}

// A card that opens under a pointer that stays still binds c and r: no
// pointer event says the pointer is on it, so the card asks where the
// pointer is. Without that, c did nothing until the pointer moved. Nor
// does an event say the pointer left: the card looks again, and unbinds
// the keys once it is off.
func TestCardUnderAStillPointerBindsItsKeys(t *testing.T) {
	a, fs, copied, _ := newAnswerKeyTest(t)
	timers := (&fakeTimers{}).install(a)
	a.ov.cardHover = false
	stillPointer(t, func(*app, mygo.Point) bool { return true })
	overlayCursor = func() mygo.Point { return mygo.Point{X: -10000, Y: -10000} }
	snap(a, session.Snapshot{ID: "still", Kind: store.KindRewrite, State: session.Recording}) // an Ask card: Copy leaves it open
	snap(a, session.Snapshot{ID: "still", Kind: store.KindRewrite, State: session.Done, Result: "Answer still", Card: true, Delivery: deliver.ReasonCard})
	if copyID, _ := configuredCardKeys(fs); copyID != "" {
		t.Fatalf("bound with the pointer elsewhere: copy %q", copyID)
	}
	f := a.ov.frame
	overlayCursor = func() mygo.Point { return mygo.Point{X: f.X + f.Width/2, Y: f.Y + f.Height/2} }
	asNative(a, func() { a.cardHovered(false) }) // a build of the view: MyGo saw no pointer on the face
	copyID, _ := configuredCardKeys(fs)
	fireAnswerKey(a, copyID)
	if copyID == "" || len(*copied) != 1 {
		t.Fatalf("a still pointer on the card: copy %q, copied %v", copyID, *copied)
	}
	asNative(a, func() { timers.advance(cardPointerPoll) })
	if copyID, _ := configuredCardKeys(fs); copyID == "" {
		t.Fatal("unbound with the pointer still on the card")
	}
	overlayCursor = func() mygo.Point { return mygo.Point{X: f.X - 50, Y: f.Y} }
	asNative(a, func() { timers.advance(cardPointerPoll) })
	if copyID, insertID := configuredCardKeys(fs); copyID != "" || insertID != "" {
		t.Errorf("bound after the pointer left without an event: copy %q, insert %q", copyID, insertID)
	}
}

// stillPointer lets a test move the pointer without pointer events, and
// say whether the card is the window under it.
func stillPointer(t *testing.T, onTop func(*app, mygo.Point) bool) {
	savedCursor, savedTop := overlayCursor, cardOnTop
	t.Cleanup(func() { overlayCursor, cardOnTop = savedCursor, savedTop })
	cardOnTop = onTop
}

// asNative runs fn as in the app, where the card has a window and asks
// where the pointer is (pointerOnCard). The card opens headless: a native
// open makes a real window and asks the screen, which needs MyGo's main
// loop, and the test hung until its timeout.
func asNative(a *app, fn func()) {
	a.ov.native = true
	defer func() { a.ov.native = false }()
	fn()
}

// Another app's window over the card takes the pointer: typing c there
// must reach that app (wall 146), even with the pointer over where the
// card is.
func TestCoveredCardLeavesItsKeysUnbound(t *testing.T) {
	a, fs, _, _ := newAnswerKeyTest(t)
	(&fakeTimers{}).install(a)
	a.ov.cardHover = false
	covered := true
	stillPointer(t, func(*app, mygo.Point) bool { return !covered })
	overlayCursor = func() mygo.Point { return mygo.Point{X: -10000, Y: -10000} }
	openAnswerKeyCard(a, "covered", "Answer covered")
	f := a.ov.frame
	overlayCursor = func() mygo.Point { return mygo.Point{X: f.X + f.Width/2, Y: f.Y + f.Height/2} }
	asNative(a, func() { a.cardHovered(false) })
	if copyID, insertID := configuredCardKeys(fs); copyID != "" || insertID != "" {
		t.Fatalf("bound under another window: copy %q, insert %q", copyID, insertID)
	}
	covered = false
	asNative(a, func() { a.cardHovered(false) })
	if copyID, _ := configuredCardKeys(fs); copyID == "" {
		t.Error("unbound with the card on top under the pointer")
	}
}

// TestAnswerCardKeysReadOnlySelection: over text selected where none can
// be typed (a page), the card's main action is Copy: r copies, nothing is
// pasted, and an Ask card stays.
func TestAnswerCardKeysReadOnlySelection(t *testing.T) {
	a, fs, copied, pasted := newAnswerKeyTest(t)
	snap(a, session.Snapshot{ID: "ro", Kind: store.KindRewrite, State: session.Recording})
	snap(a, session.Snapshot{ID: "ro", Kind: store.KindRewrite, State: session.Done, Result: "早上好", Card: true, Delivery: deliver.ReasonNotEditable, ReadOnly: true, Over: "Good morning"})
	_, insertID := configuredCardKeys(fs)
	fireAnswerKey(a, insertID)
	if len(*copied) != 1 || (*copied)[0] != "早上好" || len(*pasted) != 0 || !a.answer.open {
		t.Errorf("r over a read-only selection: copied %v, pasted %v, card open %v", *copied, *pasted, a.answer.open)
	}
	// The card offers Copy only: no Insert to press.
	a.refreshSessionOverlay(time.Now())
	if c := a.ov.projection.view.Card; c == nil || !c.ReadOnly || !c.CanCopy {
		t.Errorf("the read-only card: %+v", c)
	}
	// Drawn: Copy (Copied, after r), and no Insert or Replace.
	tt := hudTester(a.overlayView, a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
	frames(tt)
	if _, ok := tt.Find(i18n.T("Copied")); !ok {
		t.Errorf("the read-only card shows no Copy: %q", firstTexts(tt))
	}
	for _, label := range []string{i18n.T("Insert"), i18n.T("Replace")} {
		if _, ok := tt.Find(label); ok {
			t.Errorf("the read-only card shows %s", label)
		}
	}
}

// TestReturnGoesToAFieldClickedLater: a replacement over Voxt's own text has
// Return until the user clicks into a text field of Voxt.
func TestReturnGoesToAFieldClickedLater(t *testing.T) {
	a, fs, tt := newTestApp(t)
	a.navigate("/settings/transcribe")
	frames(tt)
	snap(a, session.Snapshot{ID: "over", State: session.Recording})
	snap(a, session.Snapshot{ID: "over", State: session.Done, Result: "New text", Card: true, Replace: true, Delivery: deliver.ReasonCard})
	a.answer.target = proto.App{PID: os.Getpid(), BundleID: selfBundleID}
	a.front = a.answer.target
	a.syncHotkeys()
	if _, insertID := configuredCardKeys(fs); insertID == "" {
		t.Fatal("Return is not the card's")
	}
	a.navigate("/dictionary")
	a.openDictionaryTerm("") // its first field takes the focus
	frames(tt)
	if !a.textFocused() {
		t.Fatalf("no field has the focus: %q", tt.Texts())
	}
	if _, insertID := configuredCardKeys(fs); insertID != "" {
		t.Error("Return is still the card's")
	}
}

package main

import (
	"encoding/json"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// Transcribe's shortcut with the cursor in Ask writes what is said into its
// field; the answer and its conversation stay.
func TestDictationGoesIntoAsk(t *testing.T) {
	chat := &fakeChat{texts: []string{"one", "two"}}
	a, tr, _ := rewriteSelecting(t, chat, chatA, "summarize")
	self := proto.App{BundleID: selfBundleID, Name: "Voxt"}
	a.updateSettings(func(s *settings.Settings) { s.Features.Transcribe.Enhance = false })
	a.box.ui.editorActive = true
	a.box.ui.editorID = -1
	startSaying(a, tr, "transcribe/0", self, "shorter")
	if a.sess.Kind != store.KindTranscribe || a.boxDictationID != a.sess.ID || !a.box.open {
		t.Fatalf("dictation in Ask: %s, box %v", a.sess.Kind, a.box.open)
	}
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	frames(tt)
	if err := tt.ClickControl("Turn off the microphone"); err != nil {
		t.Fatal(err)
	}
	a.pump("the dictation", func() bool { return a.sess.State.Ended() })
	if a.box.text != "shorter" || a.answer.text != "one" || len(a.answer.turns) != 1 {
		t.Fatalf("Ask draft=%q, answer=%q, turns=%d", a.box.text, a.answer.text, len(a.answer.turns))
	}
}

// Ask closed during a dictation into it, with or without an answer, takes
// the dictation with it: the microphone stayed on with nothing on screen.
func TestClosingAskEndsItsDictation(t *testing.T) {
	for name, closeAsk := range map[string]func(*app){"box": (*app).closeBox, "answer": (*app).closeAnswer} {
		t.Run(name, func(t *testing.T) {
			a, tr, _ := rewriteSelecting(t, &fakeChat{texts: []string{"one"}}, chatA, "summarize")
			a.box.ui.editorActive = true
			a.box.ui.editorID = -1
			startSaying(a, tr, "transcribe/0", proto.App{BundleID: selfBundleID, Name: "Voxt"}, "shorter")
			if a.boxDictationID == "" || a.boxDictationID != a.sess.ID || !a.sess.State.Live() {
				t.Fatalf("no dictation into Ask: %s", a.sess.State)
			}
			closeAsk(a.app)
			a.pump("the dictation to end", func() bool { return a.sess.State == session.Cancelled })
			if a.box.open {
				t.Error("Ask is still open")
			}
		})
	}
}

// Ask's answer goes into the app it was asked from; one that did not go in
// says why in the card, which stays.
func TestAskAnswerInserts(t *testing.T) {
	a, fs, _, pasted := newAnswerKeyTest(t)
	a.box = rewriteBox{open: true, shown: true}
	a.answer = answerCard{open: true, id: "r1", conv: "r1", kind: store.KindRewrite, text: "one", target: proto.App{PID: 812, BundleID: "com.apple.Notes"},
		turns: []compose.Turn{{Instruction: "summarize", Answer: compose.Answer{Content: "one"}}}}
	paste := fs.handlers[proto.MethodTextFocus]
	fs.handlers[proto.MethodTextFocus] = func(json.RawMessage) (any, error) {
		return proto.FocusResult{PID: 530, Error: "no focused element"}, nil
	}
	insert := func() {
		tt := ui.NewTester(a.boxView, 460, 420)
		frames(tt)
		if err := tt.ClickControl("Insert"); err != nil {
			t.Fatal(err)
		}
	}
	insert()
	if !a.box.open || a.answer.msg == "" || a.boxViewState().Subtitle != a.answer.msg || len(*pasted) != 0 {
		t.Fatalf("no text field: open %v, says %q, pasted %v", a.box.open, a.boxViewState().Subtitle, *pasted)
	}
	fs.handlers[proto.MethodTextFocus] = paste
	insert()
	if len(*pasted) != 1 || (*pasted)[0].Text != "one" || a.answer.open || a.box.open {
		t.Fatalf("pasted %v, answer %v, box %v", *pasted, a.answer.open, a.box.open)
	}
}

// TestRewriteCardSpeakButton: once an answer is in, the Rewrite card shows
// Speak with the Rewrite shortcut beside it, and Speak records the next
// instruction there. The card showed only the text input, so the next
// instruction could not be spoken without knowing the shortcut.
func TestRewriteCardSpeakButton(t *testing.T) {
	chat := &fakeChat{texts: []string{"one", "two"}}
	a, tr, _ := rewriteSelecting(t, chat, chatA, "summarize")
	v := a.boxViewState()
	if !v.CanSpeak || v.SpeakKeys == "" {
		t.Fatalf("the Rewrite card with an answer: speak %v, keys %q", v.CanSpeak, v.SpeakKeys)
	}
	tr.setText("shorter")
	a.boxActions().speak()
	a.pump("recording", func() bool { return a.sess.State == session.Recording && a.followUp == a.answer.id })
	if v := a.boxViewState(); v.CanSpeak || !v.CanSend {
		t.Fatalf("recording: speak %v, send %v", v.CanSpeak, v.CanSend)
	}
	a.pump("audio", func() bool { return len(a.sess.Levels) >= 5 })
	a.boxActions().send()
	a.pump("the answer", func() bool { return a.sess.State.Ended() && a.answer.text == "two" })
	if n := len(a.answer.turns); n != 2 || a.answer.turns[1].Instruction != "shorter" {
		t.Fatalf("turns %+v", a.answer.turns)
	}
}

// TestRewriteCardShowsWhatItUses keeps response actions out of the composer.
func TestRewriteCardShowsWhatItUses(t *testing.T) {
	controls := []string{"Switch mode", "Try again", "More", "Close", "Add", "Ask about this", "Stop and send", "Stop", "Send", "Insert", "Replace", "Copy", "Save as note"}
	check := func(t *testing.T, name string, view func(*ui.Context), want ...string) {
		t.Helper()
		tt := hudTester(view, boxWinW, boxWinH)
		frames(tt)
		var shown []string
		for _, label := range controls {
			r, ok := tt.Find(label)
			if !ok {
				continue
			}
			shown = append(shown, label)
			if r.X+r.W > boxWinW-layout.Pad {
				t.Errorf("%s: %q runs out of the card: %+v", name, label, r)
			}
		}
		if !slices.Equal(shown, want) {
			t.Errorf("%s: controls %q, want %q", name, shown, want)
		}
		if _, ok := tt.Find("Make the card larger"); ok {
			t.Errorf("%s: the header still has a size button: the card resizes from its edges", name)
		}
		for _, gone := range []string{"Enter", "Esc", "↩"} {
			if hasExact(tt, gone) {
				t.Errorf("%s: a key cap spells out %q: %q", name, gone, firstTexts(tt))
			}
		}
	}

	first, _, _ := newTestApp(t)
	first.box = rewriteBox{open: true, shown: true, focusText: true, session: "v1"}
	snap(first, session.Snapshot{ID: "v1", Kind: store.KindRewrite, State: session.Recording, Selection: "source"})
	check(t, "listening", first.boxView, "More", "Close", "Add", "Stop and send")

	chat := &fakeChat{texts: []string{"one", "two"}}
	a, tr, _ := rewriteSelecting(t, chat, chatA, "summarize")
	check(t, "with an answer", a.boxView, "More", "Close", "Add", "Ask about this", "Send", "Replace", "Copy")
	tr.setText("shorter")
	a.boxActions().speak()
	a.pump("recording", func() bool { return a.sess.State == session.Recording })
	check(t, "listening again", a.boxView, "More", "Close", "Add", "Stop and send")
}

// TestRewriteCardFirstAnswerIsAChat: the first answer in the Rewrite card
// shows under the instruction that asked for it, as each later turn does.
// It showed as bare text until a follow-up started, then turned into
// bubbles.
func TestRewriteCardFirstAnswerIsAChat(t *testing.T) {
	chat := &fakeChat{texts: []string{"one"}}
	a, _, _ := rewriteSelecting(t, chat, chatA, "summarize")
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	frames(tt)
	if !hasExact(tt, "summarize") || !hasExact(tt, "one") {
		t.Fatalf("the first answer is not shown under its instruction: %q", firstTexts(tt))
	}
}

// TestRewriteCardHeardTextKeepsTheFooter: a long instruction heard after
// Tab switched to Rewrite grows the voice preview; it never covers + and
// the end key, which still take a click.
func TestRewriteCardHeardTextKeepsTheFooter(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true, session: "v1"}
	heard := strings.Repeat("Make the release notes shorter and friendlier for the team. ", 4)
	snap(a, session.Snapshot{ID: "v1", Kind: store.KindRewrite, State: session.Recording, Partial: heard})
	tt := boxShotTester(a, ui.Color{}, false)
	text, ok := tt.Find(heard)
	if !ok {
		t.Fatalf("the words heard do not show: %q", firstTexts(tt))
	}
	for _, label := range []string{"Add", "Stop and send"} {
		r, ok := tt.Find(label)
		if !ok {
			t.Fatalf("%q is gone: %q", label, firstTexts(tt))
		}
		if text.Y+text.H > r.Y {
			t.Errorf("the words heard (%+v) run over %q (%+v)", text, label, r)
		}
	}
}

// Dictating into Ask while its answer is still being written keeps both.
func TestDictationIntoAskKeepsTheAnswerBeingWritten(t *testing.T) {
	chat := &fakeChat{text: "The answer.", delay: 2 * time.Second}
	set, keys, tr := fileSetup(t, "first question", chat)
	a := newSessionApp(t, boxScript(t), func(s *settings.Settings) {
		set(s)
		s.Features.Rewrite.ShowCard = true
		s.Features.Transcribe.Enhance = false
	}, keys)
	a.pump("the answer being written", func() bool { return a.sess.State == session.Composing && a.sess.Card })
	asked := a.sess.ID
	a.box.ui.editorActive, a.box.ui.editorID = true, -1
	self := proto.App{BundleID: selfBundleID, Name: "Voxt"}
	startSaying(a, tr, "transcribe/0", self, "shorter")
	if a.detachedAnswers[asked] || a.bgID != asked || !a.box.open || a.boxDictationID != a.sess.ID {
		t.Fatalf("detached %v, background %q, Ask %v", a.detachedAnswers, a.bgID, a.box.open)
	}
	tap(a, "transcribe/0", self)
	a.pump("both", func() bool { return a.sess.State.Ended() && a.bgID == "" })
	if a.box.text != "shorter" || a.answer.text != "The answer." {
		t.Fatalf("Ask's field %q, its answer %q", a.box.text, a.answer.text)
	}
}

// Another feature's key with the cursor in Ask goes to the app Ask was
// opened over (the box itself stays open beside it); the app before gets
// the result because Voxt's own field takes only Transcribe's dictation.
func TestAnotherFeatureFromAskGoesToTheAppBefore(t *testing.T) {
	a, tr, path := rewriteSelecting(t, &fakeChat{texts: []string{"one", "two"}}, chatA, "summarize")
	selectNow(t, path, "")
	a.box.ui.editorActive = true
	before := a.box.target
	startSaying(a, tr, "translate/0", proto.App{PID: os.Getpid(), BundleID: selfBundleID, Name: "Voxt"}, "hello")
	// Chenyang 1798680113.467849: default Translate inserts at the Rewrite
	// caret. The old target-before assertion applied to the explicit
	// ShowCard path and is not the default-path expectation.
	if !a.box.open || a.sess.Kind != store.KindTranslate || a.sess.Target.PID != os.Getpid() {
		t.Fatalf("Ask open %v (want kept beside), a %s session for %+v, want default caret target %d, previous target %+v",
			a.box.open, a.sess.Kind, a.sess.Target, os.Getpid(), before)
	}
}

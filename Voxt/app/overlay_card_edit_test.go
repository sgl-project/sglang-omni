package main

import (
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func editCard(t *testing.T, kind store.Kind) (*app, *ui.Tester) {
	t.Helper()
	a, _, _ := newTestApp(t)
	a.answer = answerCard{open: true, id: "e1", kind: kind, text: "See you on Friday.", input: session.TextInput{Raw: "x"},
		turns: []compose.Turn{{Instruction: "x", Answer: compose.Answer{Content: "See you on Friday."}}}}
	a.overlaySync()
	tt := cardTester(t, a)
	frames(tt)
	return a, tt
}

// TestCardTextIsEditedInPlace: a click in the answer opens its field, what
// is typed is what Copy and Insert take, and a click elsewhere ends it.
func TestCardTextIsEditedInPlace(t *testing.T) {
	for _, kind := range []store.Kind{store.KindTranscribe, store.KindRewrite, store.KindTranslate} {
		a, tt := editCard(t, kind)
		if err := tt.Click("See you on Friday."); err != nil {
			t.Fatal(err)
		}
		frames(tt)
		tt.Advance(pressSettles + 20*time.Millisecond)
		frames(tt)
		if !a.answer.ui.editing || !tt.Focused(i18n.T("Edit the answer")) {
			t.Fatalf("%s: a click opened no field (editing %v): %q", kind, a.answer.ui.editing, firstTexts(tt))
		}
		a.ov.cardHover = true
		if g := a.cardHotkeyGeneration(); g != 0 {
			t.Errorf("%s: the card's letter keys are bound while it is edited", kind)
		}
		tt.Key(ui.Cmd, ui.KeyA)
		tt.Type("See you on Monday.")
		frames(tt)
		if a.answer.text != "See you on Monday." || a.answer.turns[0].Answer.Content != "See you on Monday." {
			t.Errorf("%s: the answer is %q, the turn %q", kind, a.answer.text, a.answer.turns[0].Answer.Content)
		}
		tt.Key(0, ui.KeyEscape)
		frames(tt)
		if a.answer.ui.editing || !a.answer.open || !tt.HasText("See you on Monday.") {
			t.Errorf("%s: after Escape: editing %v, open %v, %q", kind, a.answer.ui.editing, a.answer.open, firstTexts(tt))
		}
	}
}

// TestCardSelectionGoesWithAFollowUp: selecting in the answer makes the
// follow-up's button say it is about the selection and opens no field; the
// button's name goes back with the selection.
func TestCardSelectionGoesWithAFollowUp(t *testing.T) {
	a, tt := editCard(t, store.KindRewrite)
	label := i18n.T("Ask about the selection")
	named := func(name string) bool { _, ok := tt.Find(name); return ok }
	r, ok := tt.Find("See you on Friday.")
	if !ok || named(label) {
		t.Fatalf("before: text %v, label %v", ok, named(label))
	}
	drag := func() {
		tt.Press(r.X+1, r.Y+r.H/2)
		tt.Move(r.X+r.W-1, r.Y+r.H/2)
		tt.Release(r.X+r.W-1, r.Y+r.H/2)
		frames(tt)
	}
	drag()
	if !named(label) || a.answer.ui.editing || a.answer.ui.selection == "" {
		t.Fatalf("selected %q, editing %v, %q", a.answer.ui.selection, a.answer.ui.editing, firstTexts(tt))
	}
	mic, ok := tt.Find(label)
	if !ok {
		t.Fatal("no microphone")
	}
	tt.Press(mic.X+mic.W/2, mic.Y+mic.H/2)
	frames(tt)
	if a.answer.ui.selection == "" {
		t.Error("pressing the microphone lost the selection")
	}
}

// TestSlowCapsuleGrows: × comes with time alone, and the
// window grows to it.
func TestSlowCapsuleGrows(t *testing.T) {
	a, _, _ := newTestApp(t)
	now := time.Now()
	// Transcribe still uses the working capsule; Translate stays in its preview.
	s := session.Snapshot{ID: "s1", Kind: store.KindTranscribe, State: session.Composing, StartedAt: now.Add(-9 * time.Second), StoppedAt: now.Add(-8 * time.Second), CanSkip: true}
	snap(a, s)
	a.overlaySync()
	word := a.ov.w
	a.sess.StoppedAt = now.Add(-pillSlowAfter)
	a.refreshSessionOverlay(time.Now()) // a frame, two seconds on
	if a.ov.w <= word {
		t.Errorf("the capsule stays %d wide with ×", a.ov.w)
	}
}

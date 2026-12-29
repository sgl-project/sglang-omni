package main

import (
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestStreamedAnswerCalm (#3836): a fast model streams a long Rewrite
// answer, 8 runes every 20 ms as the fake model does. The card shows it
// at a steady pace, the text a part of the draft, and its height grows by
// a line at a time and never goes back; when the model ends, the rest streams on
// and shows in full within about two seconds.
func TestStreamedAnswerCalm(t *testing.T) {
	a, _, _ := newTestApp(t)
	clock := (&fakeTimers{}).install(a)
	long := strings.Repeat("The meeting moves to Thursday at three, and the room is the big one upstairs. ", 20)
	s := session.Snapshot{ID: "r1", Kind: store.KindRewrite, State: session.Composing, Card: true, Partial: "make it longer", Selection: "x"}
	var changes []time.Duration
	lastH := -1
	for n := 8; n < len(long); n += 8 {
		s.Draft = long[:n]
		snap(a, s)
		clock.advance(20 * time.Millisecond)
		v := a.cachedCard()
		if !v.Writing || !strings.HasPrefix(s.Draft, cardTextForTest(v)) {
			t.Fatalf("at %d runes the card shows %q (writing %v)", n, cardTextForTest(v), v.Writing)
		}
		if _, h, _ := a.cardSize(); h != lastH {
			if h < lastH || lastH > 0 && h > lastH+3*layout.CardLongLine { // the third line comes with the long form
				t.Fatalf("at %d runes the card went from %d to %d pt", n, lastH, h)
			}
			changes, lastH = append(changes, clock.now), h
		}
	}
	if v := a.cachedCard(); len(cardTextForTest(v)) >= len(long)-8 {
		t.Errorf("the card kept up with the model (%d of %d): no pace", len(cardTextForTest(v)), len(long))
	}
	if len(changes) < 3 {
		t.Errorf("the card grew %d times over %v: it should grow with the answer", len(changes), clock.now)
	}
	s.State, s.Result, s.Delivery = session.Done, long, deliver.ReasonCard
	snap(a, s)
	// The rest streams on, as Claude's answers do, and catches up soon.
	shown := len(cardTextForTest(a.cachedCard()))
	if a.answer.text != long || shown >= len(strings.TrimSpace(long)) || shown == 0 {
		t.Errorf("the model ended: result %d bytes, card shows %d of %d runes at once", len(a.answer.text), shown, len(long))
	}
	clock.advance(100 * time.Millisecond)
	if more := len(cardTextForTest(a.cachedCard())); more <= shown || !strings.HasPrefix(long, cardTextForTest(a.cachedCard())) {
		t.Errorf("after the end the card went from %d to %d runes", shown, more)
	}
	clock.advance(2300 * time.Millisecond)
	if v := a.cachedCard(); cardTextForTest(v) != strings.TrimSpace(long) {
		t.Errorf("2.4 s after the end the card shows %d of %d runes", len(cardTextForTest(v)), len(long))
	}
	clock.advance(time.Second)
	if len(clock.timers) != 0 {
		t.Errorf("%d steps still on their way after the model ended", len(clock.timers))
	}
}

// TestStreamedAnswerAskedAgain: an open translation card looks untranslated,
// and the model is asked again, strictly: the draft starts over. The new
// answer showed at once up to where the first one had got, instead of at the
// pace from its start.
func TestStreamedAnswerAskedAgain(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.answer = answerCard{open: true, id: "t1", kind: store.KindTranslate, redo: "t1", text: "previous answer"}
	clock := (&fakeTimers{}).install(a)
	s := session.Snapshot{ID: "t1", Kind: store.KindTranslate, State: session.Composing, Card: true, Selection: "x", TargetLanguage: "zh-Hans",
		Draft: strings.Repeat("The meeting moves to Thursday. ", 6)}
	snap(a, s)
	clock.advance(5 * time.Second)
	if v := a.cachedCard(); !v.Writing || cardTextForTest(v) != strings.TrimSpace(s.Draft) {
		t.Fatalf("the first answer: the card shows %q (writing %v)", cardTextForTest(v), v.Writing)
	}
	s.Retried, s.Draft = true, ""
	snap(a, s)
	s.Draft = "会议改到周四。"
	snap(a, s)
	if v := a.cachedCard(); !v.Writing || cardTextForTest(v) == s.Draft {
		t.Errorf("asked again: the card shows %q at once (writing %v)", cardTextForTest(v), v.Writing)
	}
	clock.advance(time.Second)
	if v := a.cachedCard(); cardTextForTest(v) != s.Draft {
		t.Errorf("asked again: after a second the card shows %q", cardTextForTest(v))
	}
}

// TestStreamedAnswerNoDip (#3839 verify): on the Mac the view measures
// each new text a frame after the card first sized it from a guess, and
// the guess runs long. The card must not grow a step on the guess and
// drop back when the measure comes: while the answer streams its height
// never goes down.
func TestStreamedAnswerNoDip(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.measureHook = nil // the overlay's view measures its texts, as on the Mac
	defer func() { a.measureHook = guessText }()
	clock := (&fakeTimers{}).install(a)
	long := strings.Repeat("The meeting moves to Thursday at three, and the room is the big one upstairs. ", 20)
	s := session.Snapshot{ID: "r1", Kind: store.KindRewrite, State: session.Composing, Card: true, Partial: "make it longer", Selection: "x"}
	last := 0
	check := func(when string) {
		t.Helper()
		if _, h, _ := a.cardSize(); h < last {
			t.Fatalf("at %d of %d runes (%s) the card went from %d to %d pt", len(cardTextForTest(a.cachedCard())), len(long), when, last, h)
		} else {
			last = h
		}
	}
	for n := 8; n < len(long); n += 8 {
		s.Draft = long[:n]
		snap(a, s)
		clock.advance(20 * time.Millisecond)
		check("guessed")
		for _, k := range sessionOverlayTexts(&a.ov.projection.view, a.currentSessionOverlayLayout()) { // the view's measure: a line less than the guess
			if _, ok := a.ov.textW[k]; !ok {
				w, h := guessText(k)
				if a.ov.textW == nil {
					a.ov.textW = map[ovSized]ovMeasured{}
				}
				a.ov.textW[k] = ovMeasured{w, max(h-19, 19)}
			}
		}
		check("measured")
	}
}

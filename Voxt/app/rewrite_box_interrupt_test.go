package main

import (
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// typeNextInCard types text into the Rewrite card's field, as its view does.
func (a *sessionApp) typeNextInCard(text string) { a.boxActions().textChanged(text) }

// TestRewriteSendInterruptsTheAnswer: text typed while an answer is
// written, then Send: the answer stops where it is, stays in the card as a
// turn, and the text is asked next. Send used to do nothing until the
// answer was finished.
func TestRewriteSendInterruptsTheAnswer(t *testing.T) {
	chat := &fakeChat{texts: []string{"A long answer, streamed in many small pieces, one after another.", "Kurz."}, chunkDelay: 60 * time.Millisecond}
	a := newBoxApp(t, boxScript(t), chat)
	a.pump("the answer's first words", func() bool { return a.boxSent() && a.sess.CanStop() })
	first := a.sess.ID
	if v := a.boxViewState(); v.CanInterrupt {
		t.Fatal("Send is offered with nothing typed")
	}
	a.typeNextInCard("in German, please")
	if v := a.boxViewState(); !v.CanInterrupt || v.Text != "in German, please" {
		t.Fatalf("Send is not offered beside the answer being written: %+v", v)
	}
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	frames(tt)
	for _, button := range []string{"Stop", "Send"} {
		if _, ok := tt.Find(button); !ok {
			t.Fatalf("no %s while text waits: %q", button, tt.AccessLabels())
		}
	}
	if err := tt.ClickControl("Send"); err != nil {
		t.Fatal(err)
	}
	a.boxSendNow() // a second press sends nothing twice
	a.pump("the second answer", func() bool { return a.sess.ID != first && a.sess.State == session.Done })
	if n := len(chat.requests()); n != 2 {
		t.Fatalf("%d requests, want 2", n)
	}
	msgs := chatMessages(chat.requests()[1])
	if len(msgs) != 4 || !strings.HasPrefix("A long answer, streamed in many small pieces, one after another.", strings.TrimSpace(msgs[2][1])) || !strings.Contains(msgs[3][1], "in German, please") {
		t.Fatalf("the second request: %q", msgs)
	}
	if v := a.boxViewState(); len(a.answer.turns) != 2 || a.answer.text != "Kurz." || v.Text != "" {
		t.Fatalf("after the second answer: %d turns, %q, composer %q", len(a.answer.turns), a.answer.text, v.Text)
	}
}

// TestRewriteSendBeforeTheFirstWord: the same before the answer has a word.
// The first request is withdrawn, and one request asks for both, with what
// was typed and pasted beside either instruction.
func TestRewriteSendBeforeTheFirstWord(t *testing.T) {
	chat := &fakeChat{texts: []string{"Never seen.", "Both."}, delay: 700 * time.Millisecond}
	a := newBoxApp(t, boxScript(t), chat)
	a.pump("the card and the microphone", func() bool { return a.box.open && a.sess.State == session.Recording })
	a.postQueue(func() { a.box.text = "and the tickets"; a.boxAttach(boxJPEG(t)) })
	a.pump("the first request", func() bool { return a.boxSent() && len(chat.requests()) == 1 })
	first := a.sess.ID
	if a.sess.CanStop() {
		t.Fatal("the answer has words already")
	}
	a.typeNextInCard("in German, please")
	a.boxAttach(boxJPEG(t))
	a.boxSendNow()
	a.pump("the answer", func() bool { return a.sess.ID != first && a.sess.State == session.Done })
	last := chat.requests()[len(chat.requests())-1]
	all := lastUserOf(last)
	for _, want := range []string{"the selected text", "and the tickets", "make it shorter\nin German, please"} {
		if !strings.Contains(all, want) {
			t.Errorf("the request misses %q: %q", want, all)
		}
	}
	pictures, _ := last["images"].([][]byte)
	if len(pictures) != 2 || a.answer.text != "Both." || len(a.answer.turns) != 1 {
		t.Errorf("%d pictures, answer %q, %d turns", len(pictures), a.answer.text, len(a.answer.turns))
	}
}

// TestRewritePictureDuringTheAnswer: a picture added while an answer is
// written goes with the next instruction, whether that interrupts the
// answer or follows it, and the earlier turn keeps its own.
func TestRewritePictureDuringTheAnswer(t *testing.T) {
	for _, interrupt := range []bool{true, false} {
		chat := &fakeChat{texts: []string{"A long answer, streamed in many small pieces.", "Two."}, chunkDelay: 60 * time.Millisecond}
		a := newBoxApp(t, boxScript(t), chat)
		a.pump("the answer's first words", func() bool { return a.boxSent() && a.sess.CanStop() })
		first := a.sess.ID
		a.boxAttach(boxJPEG(t))
		a.boxAttach(boxJPEG(t))
		a.boxRemoveImage(0)
		if v := a.boxViewState(); len(v.Thumbnails) != 1 || v.ManualImages != 1 || v.Subtitle != "" || len(a.box.sent.pictures.images) != 0 {
			t.Fatalf("the composer shows %d pictures, %q; the sent turn has %d", len(v.Thumbnails), v.Subtitle, len(a.box.sent.pictures.images))
		}
		if !interrupt {
			a.pump("the first answer", func() bool { return a.sess.State == session.Done && a.boxAnswered() })
			if v := a.boxViewState(); len(v.Thumbnails) != 1 {
				t.Fatalf("the answer's end took the picture: %d", len(v.Thumbnails))
			}
		}
		a.typeNextInCard("describe this")
		a.boxSendNow()
		a.pump("the second answer", func() bool { return a.sess.ID != first && a.sess.State == session.Done })
		requests := chat.requests()
		one, _ := requests[0]["images"].([][]byte)
		two, _ := requests[len(requests)-1]["images"].([][]byte)
		if len(requests) != 2 || len(one) != 0 || len(two) != 1 || a.answer.text != "Two." {
			t.Errorf("interrupt %v: %d requests with %d and %d pictures, answer %q", interrupt, len(requests), len(one), len(two), a.answer.text)
		}
		if v := a.boxViewState(); len(v.Thumbnails) != 0 {
			t.Errorf("interrupt %v: the composer keeps %d sent pictures", interrupt, len(v.Thumbnails))
		}
	}
}

// TestRewriteFieldStaysOpenWhileListening: what is heard shows under the
// text field and never in its place, so the user types and pastes while
// speaking, with the same field before and after.
func TestRewriteFieldStaysOpenWhileListening(t *testing.T) {
	a, _, _ := newTestApp(t)
	setGeometryLanguage("zh-Hans")(t, a)
	a.box = rewriteBox{open: true, shown: true, session: "r1", focusText: true}
	heard := "把语气改得更正式一点，然后翻译成英文"
	snap(a, session.Snapshot{ID: "r1", Kind: store.KindRewrite, State: session.Recording, Card: true, Partial: heard})
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	frames(tt)
	place := func(s string) ui.Rect {
		t.Helper()
		r, ok := tt.Find(s)
		if !ok {
			t.Fatalf("%q does not show: %q", s, firstTexts(tt))
		}
		return r
	}
	label := i18n.T("More text for the rewrite")
	field := place(label)
	if words := place(heard); words.Y < field.Y+field.H {
		t.Fatalf("what is heard (%v) covers the field (%v)", words, field)
	}
	tt.Type("附上会议时间")
	frames(tt)
	if a.box.text != "附上会议时间" {
		t.Fatalf("typed while listening: %q", a.box.text)
	}
	if texts := firstTexts(tt); !slices.Contains(texts, heard) {
		t.Fatalf("typing hid what is heard: %q", texts)
	}
	if now := place(label); now != field {
		t.Fatalf("the field moved from %v to %v", field, now)
	}
}

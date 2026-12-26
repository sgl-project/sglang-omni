package main

import (
	"strings"
	"testing"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestSessionStreamKeepsNextInput(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.setSessionsOn(true)
	a.box = rewriteBox{open: true, shown: true, sending: "r1", area: ovTestArea, focusText: true, text: "already sent"}
	s := session.Snapshot{ID: "r1", Kind: store.KindRewrite, State: session.Composing, Card: true, Raw: "Rewrite"}
	f := a.boxFrame()
	b := hudTester(a.boxView, f.Width, f.Height)
	b.SetFocused(true)
	for _, n := range []int{1, 8, 20, 60, 61} {
		s.Draft = strings.Repeat("合成文本。Synthetic paragraph.\n", n) + "END" + itoa(n)
		if n == 61 {
			s.State = session.Done
			s.Result = s.Draft
		}
		snap(a, s)
		frames(b)
		if n == 1 {
			if a.boxTextContent() != "" {
				t.Fatal("sent input still in editor")
			}
			b.Type("next")
			frames(b)
		}
		active, _ := b.TextInputActive()
		if !active || a.boxTextContent() != "next" || a.boxFrame().Width != f.Width || !b.HasText("END"+itoa(n)) {
			t.Fatalf("step %d active %v text %q frame %v", n, active, a.boxTextContent(), a.boxFrame())
		}
		if scroll := a.box.ui.turnScroll; n >= 60 && (scroll.MaxY <= 0 || scroll.Y < scroll.MaxY-1) {
			t.Fatalf("tail at %v of %v", scroll.Y, scroll.MaxY)
		}
	}
}

func TestSessionFrameFromTask(t *testing.T) {
	for _, area := range []mygo.Rectangle{ovTestArea, {X: -1280, Y: -240, Width: 1280, Height: 920}, {X: 1440, Y: 25, Width: 480, Height: 600}, {Y: 25, Width: 360, Height: 280}} {
		t.Run(itoa(area.Width), func(t *testing.T) {
			r := newPanelRig(t)
			a := r.a
			a.setSessionsOn(true)
			a.boxIn(panelNotes)
			a.panel.win.area = area
			a.panelListen()
			f := a.panelFrame()
			if f.X+layout.Pad < area.X || f.Y+layout.Pad < area.Y || f.X+f.Width-layout.Pad > area.X+area.Width || f.Y+f.Height-layout.Pad > area.Y+area.Height {
				t.Fatalf("frame %v outside %v", f, area)
			}
			a.panel.win.shown, a.panel.win.card, a.panel.win.frame = true, true, f
			r.tt.SetSize(f.Width, f.Height)
			frames(r.tt)
			title, ok := r.tt.Find("Voxt")
			send, shown := r.tt.Find("Send")
			if !ok || !shown || send.Y+send.H > float32(f.Height-layout.Pad) || send.X+send.W > float32(f.Width-layout.Pad) {
				t.Fatalf("task controls %v %v in %v", title, send, f)
			}
			click(t, r.tt, "Session 1")
			a.panel.win.shown = false
			a.box.area = area
			g := a.boxFrame()
			a.box.frame, a.box.winShown = g, true
			b := hudTester(a.boxView, g.Width, g.Height)
			frames(b)
			_, ok = b.Find("Voxt")
			if !ok || g.X != f.X || g.Width != f.Width || g.Y+layout.Pad < area.Y || g.Y+g.Height-layout.Pad > area.Y+area.Height || !a.box.open {
				t.Fatalf("task %v %v rewrite %v", f, title, g)
			}
			a.sessionShortcut(1, false)
			if !a.taskInFront() || a.panelFrame() != f {
				t.Fatalf("return %v want %v", a.panelFrame(), f)
			}
			t.Logf("task, rewrite and back %v title %v", f, title)
		})
	}
}

func TestSessionFrameLongResults(t *testing.T) {
	saved := ovTestArea
	t.Cleanup(func() { ovTestArea = saved })
	for _, area := range []mygo.Rectangle{saved, {X: -360, Y: 25, Width: 360, Height: 280}} {
		ovTestArea = area
		r := newPanelRig(t)
		a := r.a
		a.setSessionsOn(true)
		a.boxIn(panelNotes)
		a.newSession()
		a.panel.win.area = area
		a.panelListen()
		want := a.panelFrame()
		for i, kind := range []store.Kind{store.KindTranslate, store.KindTranscribe} {
			text := strings.Repeat("测试。Long line of synthetic text.\n", 60) + "LASTLINE"
			card := answerCard{open: true, id: string(kind), kind: kind, text: text}
			if i == 0 {
				card.lang = "zh-Hant"
			}
			a.slots[i].answer = card
			a.panel.win.shown, a.panel.win.card, a.panel.win.frame = true, true, want
			a.box.winShown = false
			a.switchSession(i)
			a.panel.win.shown = false
			if a.ov.frame.Width != want.Width || a.ov.frame.X != want.X || a.ov.frame.Height > area.Height+2*layout.Pad || a.answer.text != text {
				t.Fatalf("%s %v want %v", kind, a.ov.frame, want)
			}
			tt := hudTester(a.overlayView, a.ov.frame.Width, a.ov.frame.Height)
			frames(tt)
			closeButton, ok := tt.Find("Close")
			if !ok || closeButton.X+closeButton.W > float32(want.Width-layout.Pad) {
				t.Fatalf("%s close %v in %v", kind, closeButton, want)
			}
			tt.Scroll(float32(want.Width)/2, 160, 0, 50000)
			frames(tt)
			if sc := a.ov.ui.cardScroll; sc.MaxY <= 0 || sc.Y < sc.MaxY-1 || !tt.HasText("LASTLINE") {
				t.Fatalf("%s tail %v/%v", kind, sc.Y, sc.MaxY)
			}
			a.sessionShortcut(2, false)
			if !a.taskInFront() || a.panelFrame() != want {
				t.Fatal("task moved after", kind)
			}
		}
	}
}

// A standalone task can be narrower than the other session cards. Neither
// an old saved width nor a new drag should make the window jump on a switch.
func TestSessionSwitchKeepsTheCardSize(t *testing.T) {
	for _, drag := range []bool{false, true} {
		a := newPanelRig(t).a
		a.setSessionsOn(false)
		a.setCardFrame("task", settings.CardFrame{W: 360, H: 400})
		a.setSessionsOn(true)
		a.boxIn(panelNotes)
		a.newSession()
		a.panel.win.area = ovTestArea
		a.panelListen()
		if drag {
			a.resizeTaskCard(cardEdgeRight, -200, 0)
			if w, _ := a.panelFace(); w != layout.AnswerW {
				t.Errorf("task shrank to %d during drag, want %d", w, layout.AnswerW)
			}
			a.endTaskResize()
		}
		f := a.panelFrame()
		a.panel.win.shown, a.panel.win.card, a.panel.win.frame = true, true, f
		a.box.winShown = false
		a.slots[0].answer = answerCard{open: true, id: "answer", kind: store.KindTranscribe, text: "Hello"}
		a.switchSession(0)
		if a.answer.text != "Hello" || a.ov.frame.Width == 0 {
			t.Fatal("the transcription card did not open")
		}
		if a.ov.frame.Width != f.Width {
			t.Errorf("drag=%t: task width %d, transcription width %d", drag, f.Width, a.ov.frame.Width)
		}
	}
}

func TestSessionResizeKeepsIndependentHeight(t *testing.T) {
	a := newPanelRig(t).a
	a.setSessionsOn(true)
	a.panel.win.area = ovTestArea
	a.panelListen()
	a.box.area = ovTestArea
	a.setCardFrame(string(store.KindRewrite), settings.CardFrame{W: 520, H: 378})
	w, h := a.panelFace()
	if w != 520 || h != panelDraftH {
		t.Fatalf("draft %dx%d", w, h)
	}
	a.resizeTaskCard(cardEdgeRight|cardEdgeBottom, 42, 50)
	a.endTaskResize()
	bw, _ := a.boxFace()
	pw, ph := a.panelFace()
	if pw != 562 || bw != pw || ph != h+50 || a.prefs.Features.CardFrames[string(store.KindRewrite)].H != 378 {
		t.Fatalf("resized: box %d, panel %dx%d, saved %v", bw, pw, ph, a.prefs.Features.CardFrames)
	}
	a.setCardSize(string(store.KindRewrite), 1)
	if pw, ph = a.panelFace(); pw != 600 || ph != h+50 {
		t.Fatalf("size preset %dx%d", pw, ph)
	}
	a.resizeTaskCard(cardEdgeBottom, 0, 18)
	a.endTaskResize()
	if pw, ph = a.panelFace(); pw != 600 || ph != h+68 || a.prefs.Features.CardFrames["task"].W != 562 {
		t.Fatalf("vertical drag overwrote width: %dx%d, %v", pw, ph, a.prefs.Features.CardFrames)
	}
	a.setSessionsOn(false)
	if pw, ph = a.panelFace(); pw != 562 || ph != h+68 {
		t.Fatalf("independent %dx%d", pw, ph)
	}
}

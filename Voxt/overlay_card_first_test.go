package main

import (
	"errors"
	"os"
	"testing"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/macx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

type cardFirstWindowFake struct {
	frontRecorder
	bounds    mygo.Rectangle
	destroyed bool
}

func (w *cardFirstWindowFake) Bounds() mygo.Rectangle              { return w.bounds }
func (w *cardFirstWindowFake) ContentBounds() mygo.Rectangle       { return w.bounds }
func (w *cardFirstWindowFake) Destroy()                            { w.destroyed = true }
func (w *cardFirstWindowFake) Hide()                               {}
func (w *cardFirstWindowFake) Invalidate()                         {}
func (w *cardFirstWindowFake) IsVisible() bool                     { return !w.destroyed }
func (w *cardFirstWindowFake) NativeHandle() uintptr               { return 0 }
func (w *cardFirstWindowFake) OnMove(func()) func()                { return func() {} }
func (w *cardFirstWindowFake) SetIgnoreMouseEvents(bool)           {}
func (w *cardFirstWindowFake) SetOpacity(float64)                  {}
func (w *cardFirstWindowFake) SetVibrancyStyle(mygo.VibrancyStyle) {}
func (w *cardFirstWindowFake) SetVisibleOnAllWorkspaces(bool)      {}
func (w *cardFirstWindowFake) Update(fn func())                    { fn() }

func (w *cardFirstWindowFake) SetContentBounds(bounds mygo.Rectangle) { w.bounds = bounds }

func (w *cardFirstWindowFake) SetPosition(x, y int) {
	w.bounds.X, w.bounds.Y = x, y
}

// TestCardFirstOverlay covers the whole live card lifecycle, including
// hidden live text, without changing Rewrite's separate input flow.
func TestCardFirstOverlay(t *testing.T) {
	for _, kind := range []store.Kind{store.KindTranslate, store.KindTranscribe} {
		t.Run(string(kind), func(t *testing.T) {
			a, _, _ := newTestApp(t)
			for _, state := range []session.State{session.Recording, session.Recognizing, session.Composing} {
				snap(a, session.Snapshot{ID: "card-first", Kind: kind, State: state, Card: true,
					Selection: "We plan to ship on Friday.", Partial: "this Friday", Levels: wave(), HeardAt: time.Now()})
				if a.ov.mode != ovAnswer || a.ov.passThrough || !a.ov.shown || a.pill.shown {
					t.Fatalf("%s: mode %s, pass-through %v, card shown %v, pill shown %v", state, a.ov.mode, a.ov.passThrough, a.ov.shown, a.pill.shown)
				}
				if state == session.Recording {
					a.prefs.Features.SessionsOn = true
					a.overlaySync()
					if len(a.cachedCard().Sessions) != 1 {
						t.Fatal("the live card lost its session row")
					}
					tt := cardTester(t, a)
					frames(tt)
					if !has(tt, a.sess.Selection) || !has(tt, "Input level") || !has(tt, "Done") {
						t.Fatalf("recording card: %v", firstTexts(tt))
					}
				}
				a.prefs.Overlay.HideLiveText = true
				if a.overlayModeNow() != ovAnswer || a.cardNow().text != "" {
					t.Fatal("hiding live text must keep the card and hide partial text")
				}
				a.prefs.Overlay.HideLiveText = false
			}
			for _, state := range []session.State{session.Done, session.Cancelled} {
				snap(a, session.Snapshot{ID: "card-first", Kind: kind, State: state})
				if a.ov.mode != ovHidden {
					t.Fatalf("%s: the live card stayed open", state)
				}
			}
		})
	}
}

// TestCardFirstUsesSavedCardFrame keeps main's dragged card size on the
// branch's recording and composing card.
func TestCardFirstUsesSavedCardFrame(t *testing.T) {
	a, _, _ := newTestApp(t)
	kind := store.KindTranscribe
	want := settings.CardFrame{W: 640, H: 520}
	a.prefs.Features.CardFrames = map[string]settings.CardFrame{string(kind): want}

	snap(a, session.Snapshot{ID: "card-first", Kind: kind, State: session.Recording, Card: true})

	if got := a.cachedCard().Frame; got != want {
		t.Errorf("the live card frame is %+v, want %+v", got, want)
	}
	if a.ov.w != want.W || a.ov.h != want.H {
		t.Errorf("the live window is %d×%d, want %d×%d", a.ov.w, a.ov.h, want.W, want.H)
	}
}

// TestCardFirstOverlayWithBackgroundAnswerInAnotherSession keeps a background
// answer in its own slot from hiding the current session's speech card.
func TestCardFirstOverlayWithBackgroundAnswerInAnotherSession(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.prefs.Features.SessionsOn = true
	a.bgID = "rewrite-in-session-1"
	a.bgSlot = a.slot
	a.bgSess = session.Snapshot{ID: a.bgID, Kind: store.KindRewrite, State: session.Composing, Card: true}
	a.newSession()
	if a.slot != 1 || a.bgVisible() {
		t.Fatalf("background answer setup: slot %d, visible %v", a.slot, a.bgVisible())
	}
	snap(a, session.Snapshot{ID: "card-first", Kind: store.KindTranscribe, State: session.Recording, Card: true, Levels: wave(), HeardAt: time.Now()})
	if !a.liveCard() || a.ov.mode != ovAnswer || a.pill.shown || a.cachedCard().Empty || !a.cachedCard().Speech {
		t.Fatalf("live %v, mode %s, pill %v, card %+v", a.liveCard(), a.ov.mode, a.pill.shown, a.cachedCard())
	}
}

// TestCardFirstFrontOwnership keeps the live card above the target app
// without activating Voxt, then restores the answer card's front behavior.
func TestCardFirstFrontOwnership(t *testing.T) {
	t.Run("native window activation follows the card phase", func(t *testing.T) {
		a, _, _ := newTestApp(t)
		oldFactory := newSessionOverlayWindow
		oldFrame, oldMatching, oldPointer := overlayFocusedWindowFrame, overlayDisplayMatching, overlayPointerDisplay
		oldBounds, oldDown := overlayWindowBounds, overlayPointerDown
		t.Cleanup(func() {
			newSessionOverlayWindow = oldFactory
			overlayFocusedWindowFrame, overlayDisplayMatching, overlayPointerDisplay = oldFrame, oldMatching, oldPointer
			overlayWindowBounds, overlayPointerDown = oldBounds, oldDown
		})
		display := mygo.Display{WorkArea: ovTestArea}
		overlayFocusedWindowFrame = func() (macx.WindowFrame, bool) { return macx.WindowFrame{}, false }
		overlayDisplayMatching = func(mygo.Rectangle) mygo.Display { return display }
		overlayPointerDisplay = func() mygo.Display { return display }
		overlayWindowBounds = func(window sessionOverlayWindow, _ bool) mygo.Rectangle { return window.ContentBounds() }
		overlayPointerDown = func() bool { return false }
		var options []mygo.WindowOptions
		var windows []*cardFirstWindowFake
		newSessionOverlayWindow = func(opts mygo.WindowOptions) sessionOverlayWindow {
			options = append(options, opts)
			window := &cardFirstWindowFake{}
			windows = append(windows, window)
			return window
		}
		(&fakeTimers{}).install(a)
		a.ov.native = true
		a.sess = session.Snapshot{ID: "card-first", Kind: store.KindTranscribe, State: session.Recording, Card: true, Target: slackApp}
		a.overlaySync()
		if len(windows) != 1 || a.ov.win != windows[0] || !options[0].NonActivating || !a.ov.nonActivating {
			t.Fatalf("recording window: created %d, options %+v, state %v", len(windows), options, a.ov.nonActivating)
		}
		recordingWindow := windows[0]
		a.sess.State, a.sess.Result = session.Done, "Answer"
		a.answer = answerCard{open: true, id: "answer", target: slackApp}
		a.overlaySync()
		if len(windows) != 2 || a.ov.win != windows[1] || a.ov.win == recordingWindow {
			t.Fatalf("answer did not replace the recording window: created %d", len(windows))
		}
		if !recordingWindow.destroyed || options[1].NonActivating || a.ov.nonActivating {
			t.Fatalf("answer window: destroyed %v, options %+v, state %v", recordingWindow.destroyed, options, a.ov.nonActivating)
		}
	})

	t.Run("live card floats until the answer opens", func(t *testing.T) {
		a, _, _ := newTestApp(t)
		previous := frontmostPID
		t.Cleanup(func() { frontmostPID = previous })
		frontmostPID = func() int { return slackApp.PID }
		win := &frontRecorder{onTop: true}
		a.sess = session.Snapshot{ID: "card-first", Kind: store.KindTranscribe, State: session.Recording, Card: true, Target: slackApp}
		a.syncOverlayFront(win, ovAnswer, true)
		if !win.onTop || win.focused != 0 {
			t.Fatalf("recording: on top %v, focused %d", win.onTop, win.focused)
		}
		a.answer = answerCard{open: true, id: "answer", target: slackApp}
		a.syncOverlayFront(win, ovAnswer, false)
		if win.onTop || win.focused != 1 {
			t.Fatalf("real answer: on top %v, focused %d", win.onTop, win.focused)
		}
	})

	t.Run("close returns to the session target", func(t *testing.T) {
		a, _, _ := newTestApp(t)
		previousFront, previousActivate := frontmostPID, activateTarget
		t.Cleanup(func() { frontmostPID, activateTarget = previousFront, previousActivate })
		activated := make(chan int, 1)
		activateTarget = func(pid int) (bool, time.Duration) {
			activated <- pid
			return true, 0
		}
		a.sess = session.Snapshot{ID: "card-first", Kind: store.KindTranscribe, State: session.Recording, Card: true, Target: slackApp}
		frontmostPID = func() int { return os.Getpid() }
		a.closeAnswer()
		select {
		case pid := <-activated:
			if pid != slackApp.PID {
				t.Fatalf("activated %d, want %d", pid, slackApp.PID)
			}
		case <-time.After(time.Second):
			t.Fatal("Close did not return the front to the session target")
		}
	})
}

// TestCardFirstFailureOffersRetry: a card-first Transcribe whose speech
// model fails ends with Card off (session.run.endFailed): no card opens,
// and the overlay's notice retries the kept recording.
func TestCardFirstFailureOffersRetry(t *testing.T) {
	a, _, _ := newTestApp(t)
	snap(a, session.Snapshot{ID: "card-first", Kind: store.KindTranscribe, State: session.Recording, Card: true, Levels: wave(), HeardAt: time.Now()})
	snap(a, session.Snapshot{ID: "card-first", Kind: store.KindTranscribe, State: session.Failed, Recording: true,
		Problem: &session.Problem{Code: session.ProblemASR, Err: errors.New("500")}})
	if a.answer.open {
		t.Fatal("a card opened for a failure with nothing to show")
	}
	if a.notice == nil || a.notice.action != actionRetry || a.notice.entry != "card-first" {
		t.Fatalf("notice %+v", a.notice)
	}
}

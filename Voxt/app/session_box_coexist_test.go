package main

import (
	"context"
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/macx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/reveal"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// fireBoxHotkey delivers a hotkey event the way the helper socket does
// (hotkey.event notification -> hotkeyFired -> hotkey.Route).
func fireBoxHotkey(t *testing.T, a *sessionApp, binding string, front proto.App) {
	t.Helper()
	params, err := json.Marshal(proto.HotkeyEventParams{Binding: binding, Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Front: &front})
	if err != nil {
		t.Fatal(err)
	}
	a.helperNotified(proto.Message{Method: proto.MethodHotkeyEvent, Params: params})
}

// nativeBoxWindows gives a session app a fake native window factory and a
// fixed display, so box window identity, visibility, level, raises and
// focus calls are observed without touching real screens or apps.
// a.ov.native stays false outside boxNativeSync: overlaySync then updates
// a.ov.mode/shown for a guest's recording bar without calling mygo.NewWindow
// (whose waitReady blocks on a UI event loop tests do not run).
type nativeBoxWindows struct {
	made     []*fakeBoxDropWindow
	frontPID int
}

func newNativeBoxWindows(t *testing.T, a *sessionApp) *nativeBoxWindows {
	t.Helper()
	n := &nativeBoxWindows{frontPID: textEditApp.PID}
	a.ov.native = false
	oldFactory := newBoxNativeWindow
	oldFrame, oldMatching, oldPointer := overlayFocusedWindowFrame, overlayDisplayMatching, overlayPointerDisplay
	oldFront, oldActivate := frontmostPID, activateTarget
	newBoxNativeWindow = func(mygo.WindowOptions) boxDropWindow {
		w := &fakeBoxDropWindow{}
		n.made = append(n.made, w)
		return w
	}
	overlayFocusedWindowFrame = func() (macx.WindowFrame, bool) { return macx.WindowFrame{}, false }
	overlayDisplayMatching = func(mygo.Rectangle) mygo.Display {
		return mygo.Display{ID: 1, Label: "test", WorkArea: ovTestArea}
	}
	overlayPointerDisplay = func() mygo.Display { return overlayDisplayMatching(mygo.Rectangle{}) }
	frontmostPID = func() int { return n.frontPID }
	activateTarget = func(int) (bool, time.Duration) { return true, 0 }
	t.Cleanup(func() {
		a.ov.native = false
		newBoxNativeWindow = oldFactory
		overlayFocusedWindowFrame, overlayDisplayMatching, overlayPointerDisplay = oldFrame, oldMatching, oldPointer
		frontmostPID, activateTarget = oldFront, oldActivate
	})
	return n
}

// boxNativeSync runs boxSync's native path against the fake box window and
// restores a.ov.native=false so later overlaySync calls never open a real
// overlay window. Call it after hotkeys/pumps before reading window fields.
func boxNativeSync(a *sessionApp) {
	prev := a.ov.native
	a.ov.native = true
	defer func() { a.ov.native = prev }()
	a.boxSync()
}

// boxStreamDraft returns the streaming answer draft of the box's own Rewrite
// session, whether it is still in the foreground session or moved to a
// background slot by a guest.
func boxStreamDraft(a *sessionApp) string {
	if a.bgID != "" {
		return a.bgSess.Draft
	}
	if a.sess.Kind == store.KindRewrite {
		return a.sess.Draft
	}
	return ""
}

// titleSplitChat keeps tab-title requests off the session fakeChat, so the
// queued session answers and the request count only see Rewrite and
// Translate generation calls.
type titleSplitChat struct {
	main, titles local.Chat
}

func (c titleSplitChat) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	if len(req.Messages) > 0 && req.Messages[0].Content == sessionTitlePrompt {
		return c.titles.Chat(ctx, req)
	}
	return c.main.Chat(ctx, req)
}

func newBoxCoexistApp(t *testing.T, selFile string, chat *fakeChat, asrText string) (*sessionApp, *fakeTranscriptions, *fakeTimers) {
	t.Helper()
	set, models, tr := fileSetup(t, asrText, chat)
	models.Chat = titleSplitChat{main: models.Chat, titles: &fakeChat{text: "Named tab"}}
	a := newSessionApp(t, "frame-ms=2,switch=com.apple.TextEdit,"+helpertest.Opt("selection-file", selFile)+","+script(t), func(s *settings.Settings) {
		set(s)
		s.Features.Rewrite.ShowCard = true
		s.Features.SessionsOn = true
		s.Privacy.KeepHistory = true
		s.Features.Rewrite.PolishInstruction = false
		s.Features.Transcribe.Enhance = false
		s.Features.Transcribe.ShowCard = false
		s.Features.Translate.ShowCard = false
		// Real cue playback (215 ms per Transcribe/Translate start and stop)
		// and neural DSP on stop are sound I/O, not coexistence behavior.
		s.Audio.Sounds = false
		s.Audio.Clean.Off = true
		s.Audio.VAD.Off = true
	}, models)
	timers := (&fakeTimers{}).install(a.app)
	// Leave out boxWatchSelection's periodic external-selection polling (it
	// would write selFile's text into a.box.selection mid-cell); tests that
	// assert quoting call a.boxLook explicitly.
	innerLater := a.laterHook
	a.laterHook = func(d time.Duration, fn func()) {
		if d == boxLookEvery {
			return
		}
		innerLater(d, fn)
	}
	a.loadSessions()
	pumpCoexist(t, a, timers, "saved sessions loaded", func() bool { return a.sessionsLoaded })
	return a, tr, timers
}

// pumpCoexist serves main-thread posts and drives the app's virtual timers
// (stream reveal, panel fade, selection watch) instead of letting boxNativeSync
// create wall-clock time.AfterFunc callbacks. It is a state wait, not a sleep:
// it loops only until cond holds (with a failure deadline).
func pumpCoexist(t *testing.T, a *sessionApp, timers *fakeTimers, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	drainQueue := func() {
		for {
			select {
			case fn := <-a.queue:
				fn()
			default:
				return
			}
		}
	}
	for !cond() {
		drainQueue()
		if cond() {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s (session %s %+v)", what, a.sess.State, a.sess.Problem)
		}
		if len(timers.timers) > 0 {
			timers.advance(reveal.Frame)
		} else {
			select {
			case fn := <-a.queue:
				fn()
			case <-time.After(time.Millisecond):
			}
		}
	}
	// Finish any in-flight typewriter/fade reveal in virtual time too, so
	// assertions right after the pump see the settled view state.
	timers.advance(time.Second)
	drainQueue()
}

// TestRewriteBoxSettlesToNormalLevel covers item one: the box opens in
// front, settles to an ordinary window level, lets another app cover it
// without stealing focus, still quotes text selected there, and the
// Rewrite shortcut brings it back to front without losing its window,
// draft or tabs. Full-screen panels and pill/preview levels stay floating.
func TestRewriteBoxSettlesToNormalLevel(t *testing.T) {
	t.Run("ordinary window settles, is covered, quotes and returns", func(t *testing.T) {
		selFile := filepath.Join(t.TempDir(), "selection")
		selectNow(t, selFile, "opening quote")
		answer1 := "First line of the answer.\nSecond line of the answer.\nThird line of the answer."
		chat := &fakeChat{text: answer1}
		a, tr, timers := newBoxCoexistApp(t, selFile, chat, "shorten this")
		n := newNativeBoxWindows(t, a)

		fireBoxHotkey(t, a, "rewrite/0", textEditApp)
		pumpCoexist(t, a, timers, "box recording with selection read", func() bool {
			boxNativeSync(a)
			return a.box.open && a.sess.State == session.Recording && !a.sess.ReadingSelection && len(a.sess.Levels) >= 5 && a.box.winShown
		})
		boxNativeSync(a)
		if len(n.made) != 1 {
			t.Fatalf("native windows created at open: %d", len(n.made))
		}
		w, boxWin := n.made[0], a.box.win
		boxNativeSync(a)
		if w.raised == 0 {
			t.Fatalf("box never opened in front: raised %d, onTop %v", w.raised, w.onTop)
		}
		// Chenyang 1798696633.378129 supersedes only the old "Rewrite is
		// never on top" assertion: during its own voice/ASR this box floats.
		// The after-answer assertion below still requires the normal level.
		if !w.onTop || a.box.front.lowered {
			t.Fatalf("box voice/ASR is not floating: onTop %v, lowered %v", w.onTop, a.box.front.lowered)
		}

		// The Rewrite shortcut again finishes the recording and sends.
		fireBoxHotkey(t, a, "rewrite/0", textEditApp)
		pumpCoexist(t, a, timers, "first answer in box", func() bool { return a.boxAnswered() && a.sess.State.Ended() && a.answer.text == answer1 })
		boxNativeSync(a)
		if w.onTop || a.box.win != boxWin {
			t.Fatalf("after answer: onTop %v, same window %v", w.onTop, a.box.win == boxWin)
		}
		slotsBefore := len(a.slots)
		raisedBase, focusedBase := w.raised, w.focused

		// Another app comes in front and covers the box.
		other := proto.App{PID: 4242, BundleID: "com.example.notes", Name: "Notes"}
		n.frontPID = other.PID
		a.front = other
		for i := 0; i < 4; i++ {
			boxNativeSync(a)
		}
		if !a.box.open || !a.box.winShown || w.onTop || w.destroyed || w.raised != raisedBase || w.focused != focusedBase {
			t.Fatalf("covered by another app: open %v shown %v onTop %v destroyed %v raised %d/%d focused %d/%d",
				a.box.open, a.box.winShown, w.onTop, w.destroyed, w.raised, raisedBase, w.focused, focusedBase)
		}

		// Text selected in that other app is still quoted into the box.
		selectNow(t, selFile, "selected in notes")
		a.postQueue(a.boxLook)
		pumpCoexist(t, a, timers, "quote read from the covering app", func() bool { return a.boxViewState().Selection == "selected in notes" })
		if w.onTop || w.focused != focusedBase || w.raised != raisedBase {
			t.Fatalf("quoting raised or focused the box: onTop %v raised %d/%d focused %d/%d",
				w.onTop, w.raised, raisedBase, w.focused, focusedBase)
		}

		// An unsent draft typed in the editor.
		const draft = "unsent draft kept while away"
		a.boxActions().textChanged(draft)
		tr.setText("make it warmer")
		selectNow(t, selFile, "selected in notes")
		fireBoxHotkey(t, a, "rewrite/0", other)
		boxNativeSync(a)

		// The press raised the box again without stealing the other app's focus.
		if !a.box.open || a.box.win != boxWin || len(n.made) != 1 || w.destroyed {
			t.Fatalf("shortcut replaced box window: open %v windows %d destroyed %v", a.box.open, len(n.made), w.destroyed)
		}
		if w.raised != raisedBase+1 || w.focused != focusedBase {
			t.Fatalf("shortcut did not bring box back cleanly: raised %d/%d focused %d/%d",
				w.raised, raisedBase+1, w.focused, focusedBase)
		}
		pumpCoexist(t, a, timers, "follow-up recording and floating", func() bool {
			boxNativeSync(a)
			return a.sess.State == session.Recording && a.sess.Kind == store.KindRewrite && !a.sess.ReadingSelection && w.onTop && !a.box.front.lowered && !a.box.front.waiting
		})
		if !w.onTop || w.focused != focusedBase || a.boxTextContent() != draft || len(a.slots) != slotsBefore {
			t.Fatalf("after return floating: onTop %v focused %d/%d draft %q (want %q), slots %d/%d",
				w.onTop, w.focused, focusedBase, a.boxTextContent(), draft, len(a.slots), slotsBefore)
		}
		a.boxActions().send()
		pumpCoexist(t, a, timers, "follow-up answer", func() bool { return a.sess.State.Ended() && a.boxAnswered() && len(a.answer.turns) == 2 })
		boxNativeSync(a)
		if !a.box.open || a.box.win != boxWin || w.onTop || a.boxTextContent() != draft || len(a.slots) != slotsBefore {
			t.Fatalf("after follow-up: open %v sameWin %v onTop %v draft %q slots %d",
				a.box.open, a.box.win == boxWin, w.onTop, a.boxTextContent(), len(a.slots))
		}
	})

	t.Run("full-screen panel floats and pill floats", func(t *testing.T) {
		a, _, _ := newTestApp(t)
		a.ov.native = true
		var made []*fakeBoxDropWindow
		oldFactory, oldFront := newBoxNativeWindow, frontmostPID
		oldFrame, oldMatching, oldPointer := overlayFocusedWindowFrame, overlayDisplayMatching, overlayPointerDisplay
		newBoxNativeWindow = func(mygo.WindowOptions) boxDropWindow {
			w := &fakeBoxDropWindow{fakeBoxWindow: fakeBoxWindow{offSpace: true}} // another app's full-screen Space
			made = append(made, w)
			return w
		}
		overlayFocusedWindowFrame = func() (macx.WindowFrame, bool) { return macx.WindowFrame{}, false }
		overlayDisplayMatching = func(mygo.Rectangle) mygo.Display { return mygo.Display{ID: 1, Label: "test", WorkArea: ovTestArea} }
		overlayPointerDisplay = func() mygo.Display { return overlayDisplayMatching(mygo.Rectangle{}) }
		frontmostPID = func() int { return 4242 } // user stays in the full-screen app
		t.Cleanup(func() {
			a.ov.native = false
			newBoxNativeWindow, frontmostPID = oldFactory, oldFront
			overlayFocusedWindowFrame, overlayDisplayMatching, overlayPointerDisplay = oldFrame, oldMatching, oldPointer
		})

		a.box = rewriteBox{open: true, shown: true, area: ovTestArea}
		a.sess = session.Snapshot{ID: "r1", Kind: store.KindRewrite, State: session.Recording, ReadingSelection: true}
		a.showBox(proto.App{PID: 42}, "r1")
		a.sess.ReadingSelection = false
		for i := 0; i < 4; i++ {
			a.boxSync()
		}
		if !a.box.panel || len(made) != 2 || !made[0].destroyed || !made[1].onTop {
			t.Fatalf("full-screen panel not floating: panel %v windows %d panel onTop %v", a.box.panel, len(made), len(made) == 2 && made[1].onTop)
		}
		panelWin := made[1]
		a.sess = session.Snapshot{ID: "r1", Kind: store.KindRewrite, State: session.Composing, Raw: "streaming", Rev: a.sess.Rev + 1}
		a.boxSync()
		if !panelWin.onTop || panelWin.focused != 0 {
			t.Fatalf("panel lowered or focused during stream: onTop %v focused %d", panelWin.onTop, panelWin.focused)
		}

		// A preview/recording window is born AlwaysOnTop (sessionOverlayWindowOptions
		// -> floatingWindowOptions) and overlayFront keeps a non-card window there.
		pillOpts := sessionOverlayWindowOptions(mygo.Rectangle{Width: 200, Height: 60}, nil)
		var pillFront overlayFront
		pill := &fakeBoxDropWindow{onTop: pillOpts.AlwaysOnTop}
		pillFront.sync(pill, false, true, "", func() cardMay { return cardTake })
		if !pill.onTop || pill.raised != 0 || pill.focused != 0 {
			t.Fatalf("recording pill stopped floating above windows: onTop %v raised %d focused %d", pill.onTop, pill.raised, pill.focused)
		}
	})
}

// TestRewriteBoxFeatureCoexistence is the feature-coexistence matrix: an
// open Rewrite box in four pre-states, and Transcribe, Translate (insert
// and card), or Rewrite again (in the box's app or another app) triggered
// through the real hotkey entry.
func TestRewriteBoxFeatureCoexistence(t *testing.T) {
	const (
		answerA1     = "First answer opening line.\nSecond answer line."
		answerB1     = "Second tab answer."
		otherAnswer  = "Other app fresh answer."
		followAnswer = "Follow-up answer line one.\nFollow-up answer line two."
		dictationTxt = "external dictation words only"
		translateTxt = "翻译结果第一行，内容完整。\n翻译结果第二行，保留换行。"
		draftText    = "unsent draft in the rewrite editor"
	)
	// Plain text (no tags) long enough to stay mid-stream past chunk 1 while the
	// guest starts, short enough that fakeChat's per-chunk sleep stays brief.
	firstLong := "First answer keeps streaming beside the box!"
	otherApp := helpertest.Apps["com.tinyspeck.slackmacgap"]

	for _, pre := range []string{"composing", "done", "draft", "two-slots"} {
		for _, trig := range []string{"transcribe", "translate-insert", "translate-card", "rewrite-same-app", "rewrite-other-app"} {
			t.Run(pre+"/"+trig, func(t *testing.T) {
				selFile := filepath.Join(t.TempDir(), "selection")
				selectNow(t, selFile, "original selection")
				firstAnswer := answerA1
				if pre == "composing" {
					firstAnswer = firstLong
				}
				// Queue every LLM answer this cell can request up front, in the
				// exact order generation calls are made (titles use their own fake).
				texts := []string{firstAnswer}
				if pre == "two-slots" {
					texts = append(texts, answerB1)
				}
				switch trig {
				case "translate-insert", "translate-card":
					texts = append(texts, translateTxt)
				case "rewrite-same-app":
					if pre == "composing" {
						texts = append(texts, otherAnswer)
					} else {
						texts = append(texts, followAnswer)
					}
				case "rewrite-other-app":
					texts = append(texts, otherAnswer)
				}
				chat := &fakeChat{texts: texts}
				if pre == "composing" {
					chat.chunkDelay = 45 * time.Millisecond // above draftEvery (40ms): every piece publishes
				}
				a, tr, timers := newBoxCoexistApp(t, selFile, chat, "first instruction")
				n := newNativeBoxWindows(t, a)

				// Open the Rewrite box through the hotkey and speak the first instruction.
				tr.setText("first spoken instruction")
				fireBoxHotkey(t, a, "rewrite/0", textEditApp)
				pumpCoexist(t, a, timers, "box recording", func() bool {
					return a.box.open && a.sess.Kind == store.KindRewrite && a.sess.State == session.Recording && !a.sess.ReadingSelection && len(a.sess.Levels) >= 5
				})
				r1ID := a.sess.ID
				fireBoxHotkey(t, a, "rewrite/0", textEditApp) // stop and send

				if pre == "composing" {
					pumpCoexist(t, a, timers, "first answer composing", func() bool {
						return a.sess.State == session.Composing && a.sess.ID == r1ID && len(boxStreamDraft(a)) > 0
					})
				} else {
					pumpCoexist(t, a, timers, "first answer done", func() bool { return a.sess.State.Ended() && a.boxAnswered() && len(a.answer.turns) == 1 })
				}

				if pre == "draft" {
					a.boxActions().textChanged(draftText)
				}
				if pre == "two-slots" {
					// New Session creates a second tab (a slot hotkey switches only to
					// a tab that already exists); session hotkeys switch between them.
					a.newSession()
					pumpCoexist(t, a, timers, "second slot open", func() bool { return len(a.slots) == 2 && a.slotIndex(a.slot) == 1 })
					if len(a.slots) != 2 || !a.box.open || a.boxAnswered() {
						t.Fatalf("slots after newSession: count %d boxOpen %v answered %v", len(a.slots), a.box.open, a.boxAnswered())
					}
					selectNow(t, selFile, "second tab selection")
					tr.setText("second tab instruction")
					fireBoxHotkey(t, a, "rewrite/0", textEditApp)
					pumpCoexist(t, a, timers, "second tab box recording", func() bool {
						return a.box.open && a.sess.Kind == store.KindRewrite && a.sess.State == session.Recording && a.sess.ID != r1ID && !a.sess.ReadingSelection && len(a.sess.Levels) >= 5
					})
					fireBoxHotkey(t, a, "rewrite/0", textEditApp)
					pumpCoexist(t, a, timers, "second tab answer", func() bool {
						return a.sess.State.Ended() && a.boxAnswered() && len(a.answer.turns) == 1 && a.answer.text == answerB1
					})
					fireBoxHotkey(t, a, hotkey.Session1, textEditApp)
					pumpCoexist(t, a, timers, "switched to first tab by hotkey", func() bool {
						boxNativeSync(a)
						return a.slotIndex(a.slot) == 0
					})
					fireBoxHotkey(t, a, hotkey.Session2, textEditApp)
					pumpCoexist(t, a, timers, "returned to second tab by hotkey", func() bool {
						boxNativeSync(a)
						return a.slotIndex(a.slot) == 1 && a.boxAnswered() && a.answer.text == answerB1
					})
				}

				pumpCoexist(t, a, timers, "slot titles settled", func() bool {
					for _, p := range a.slots {
						if p.titled != "" || (pre != "composing" && p.title == "") {
							return false
						}
					}
					return true
				})
				boxNativeSync(a)
				if a.box.win == nil {
					t.Fatal("expected a native box window before trigger")
				}
				boxWin := a.box.win
				w := boxWin.(*fakeBoxDropWindow)
				madeBefore := len(n.made)
				boxNativeSync(a)
				if !a.box.open || !a.box.winShown || w.onTop {
					t.Fatalf("box not open at normal level before trigger: open %v winShown %v onTop %v", a.box.open, a.box.winShown, w.onTop)
				}

				rawAtTrigger := boxStreamDraft(a)
				if pre == "composing" && (len(rawAtTrigger) == 0 || len(rawAtTrigger) >= len(firstLong) || !strings.HasPrefix(firstLong, rawAtTrigger)) {
					t.Fatalf("pre-state not mid-stream: %d of %d bytes: %q", len(rawAtTrigger), len(firstLong), rawAtTrigger)
				}
				turnsBefore := len(a.answer.turns)
				textBefore, convBefore, draftBefore := a.answer.text, a.answer.conv, a.boxTextContent()
				firstTurnBefore := ""
				if turnsBefore > 0 {
					firstTurnBefore = a.answer.turns[0].Answer.Content
				}
				if pre == "draft" && draftBefore != draftText {
					t.Fatalf("draft pre-state draft = %q, want %q", draftBefore, draftText)
				}
				slotBefore, slotsBefore := a.slot, len(a.slots)
				var slotIDs []int
				var titles []string
				parkedConvs := make([]string, len(a.slots))
				parkedTexts := make([]string, len(a.slots))
				parkedTurns := make([]int, len(a.slots))
				for i, p := range a.slots {
					slotIDs = append(slotIDs, p.id)
					titles = append(titles, p.title)
					parkedConvs[i] = p.conv + "\x00" + p.answer.conv
					parkedTexts[i] = p.answer.text
					parkedTurns[i] = len(p.answer.turns)
				}
				reqsBefore := len(chat.requests())
				pastedBefore := len(a.pasted())
				isRewrite := trig == "rewrite-same-app" || trig == "rewrite-other-app"
				newTab := trig == "rewrite-other-app" || (trig == "rewrite-same-app" && pre == "composing")
				pressApp := textEditApp
				if trig == "rewrite-other-app" {
					pressApp = otherApp
				}

				switch trig {
				case "transcribe":
					selectNow(t, selFile, "")
					tr.setText(dictationTxt)
					fireBoxHotkey(t, a, "transcribe/0", textEditApp)
					pumpCoexist(t, a, timers, "transcribe recording beside box", func() bool {
						return a.sess.Kind == store.KindTranscribe && a.sess.State == session.Recording && len(a.sess.Levels) >= 5
					})
					boxNativeSync(a)
					if !a.box.open || !a.box.shown || !a.box.winShown || a.ov.mode != ovRecording || !a.guestBesideBox() || a.box.win != boxWin || w.onTop {
						t.Fatalf("during transcribe: box open %v shown %v winShown %v ov %s guestBeside %v sameWin %v onTop %v",
							a.box.open, a.box.shown, a.box.winShown, a.ov.mode, a.guestBesideBox(), a.box.win == boxWin, w.onTop)
					}
					if pre == "composing" {
						pumpCoexist(t, a, timers, "first answer keeps progressing during transcribe", func() bool {
							return len(boxStreamDraft(a)) > len(rawAtTrigger)
						})
					}
					fireBoxHotkey(t, a, "transcribe/0", textEditApp) // stop and insert
					pumpCoexist(t, a, timers, "transcript pasted once outside", func() bool { return len(a.pasted()) == 1 && a.sess.State.Ended() })

				case "translate-insert", "translate-card":
					showCard := trig == "translate-card"
					a.updateSettings(func(s *settings.Settings) { s.Features.Translate.ShowCard = showCard })
					selectNow(t, selFile, "") // speech Translate, not selection translation
					tr.setText("source words to translate")
					fireBoxHotkey(t, a, "translate/0", textEditApp)
					pumpCoexist(t, a, timers, "translate recording beside box", func() bool {
						return a.sess.Kind == store.KindTranslate && a.sess.State == session.Recording && len(a.sess.Levels) >= 5
					})
					boxNativeSync(a)
					if !a.box.open || !a.box.shown || !a.box.winShown || a.ov.mode != ovRecording || !a.guestBesideBox() || a.box.win != boxWin || w.onTop {
						t.Fatalf("during translate: box open %v shown %v winShown %v ov %s guestBeside %v sameWin %v onTop %v",
							a.box.open, a.box.shown, a.box.winShown, a.ov.mode, a.guestBesideBox(), a.box.win == boxWin, w.onTop)
					}
					if pre == "composing" {
						pumpCoexist(t, a, timers, "first answer keeps progressing during translate", func() bool {
							return len(boxStreamDraft(a)) > len(rawAtTrigger)
						})
					}
					fireBoxHotkey(t, a, "translate/0", textEditApp) // stop and deliver
					if !showCard {
						pumpCoexist(t, a, timers, "translation pasted once outside", func() bool { return len(a.pasted()) == 1 && a.sess.State.Ended() })
						p := a.pasted()
						if p[0].Text != translateTxt || p[0].TargetPID != textEditApp.PID {
							t.Fatalf("translation pasted wrong: %+v", p)
						}
					} else {
						pumpCoexist(t, a, timers, "translation guest card open", func() bool {
							return a.sess.State.Ended() && a.answer.open && a.answer.kind == store.KindTranslate && a.answer.temporary
						})
						if len(a.pasted()) != pastedBefore || a.answer.text != translateTxt || len(a.answer.turns) != 0 || !a.box.open || a.box.win != boxWin {
							t.Fatalf("guest translate card wrong: text %q turns %d pasted %d boxOpen %v sameWin %v",
								a.answer.text, len(a.answer.turns), len(a.pasted()), a.box.open, a.box.win == boxWin)
						}
					}

				case "rewrite-same-app", "rewrite-other-app":
					tr.setText("second spoken instruction")
					selectNow(t, selFile, "second turn selection")
					fireBoxHotkey(t, a, "rewrite/0", pressApp)
					boxNativeSync(a)
					if newTab {
						// A new session in a new tab of the same window; an
						// in-flight first answer moves to the old tab's background.
						pumpCoexist(t, a, timers, "new session recording in same box window", func() bool {
							boxNativeSync(a)
							return a.box.open && a.sess.Kind == store.KindRewrite && a.sess.State == session.Recording && a.sess.ID != r1ID && !a.sess.ReadingSelection && len(a.sess.Levels) >= 5
						})
						if a.box.win != boxWin || len(n.made) != madeBefore || w.destroyed || a.boxTextContent() != "" {
							t.Fatalf("new tab changed window or draft: sameWin %v made %d (was %d) destroyed %v draft %q",
								a.box.win == boxWin, len(n.made), madeBefore, w.destroyed, a.boxTextContent())
						}
						fireBoxHotkey(t, a, "rewrite/0", pressApp) // stop and send in the new tab
						pumpCoexist(t, a, timers, "new tab answer", func() bool {
							boxNativeSync(a)
							return a.sess.State.Ended() && a.sess.ID != r1ID && a.boxAnswered() && len(a.answer.turns) == 1 && a.answer.text == otherAnswer
						})
					} else {
						pumpCoexist(t, a, timers, "same-app follow-up recording in box", func() bool {
							boxNativeSync(a)
							return a.box.open && a.sess.Kind == store.KindRewrite && a.sess.State == session.Recording && !a.sess.ReadingSelection && len(a.sess.Levels) >= 5
						})
						boxNativeSync(a)
						if a.box.win != boxWin || len(n.made) != madeBefore || a.boxTextContent() != draftBefore {
							t.Fatalf("follow-up changed window or draft: sameWin %v made %d draft %q (want %q)",
								a.box.win == boxWin, len(n.made), a.boxTextContent(), draftBefore)
						}
						fireBoxHotkey(t, a, "rewrite/0", pressApp) // stop and send follow-up
						pumpCoexist(t, a, timers, "same-app follow-up answer appended", func() bool {
							return a.sess.State.Ended() && a.boxAnswered() && len(a.answer.turns) == turnsBefore+1 && a.answer.text == followAnswer
						})
					}
				}

				if a.answer.open && a.answer.temporary && besideGuestKind(a.answer.kind) {
					fireBoxHotkey(t, a, proto.HotkeyCancel, textEditApp)
					pumpCoexist(t, a, timers, "guest card closed and Rewrite restored", func() bool {
						boxNativeSync(a)
						return !a.answer.temporary && !a.under.open
					})
				}
				if pre == "composing" {
					if newTab {
						pumpCoexist(t, a, timers, "in-flight first answer finishes in old tab", func() bool {
							return a.bgID == "" && !(a.sess.Kind == store.KindRewrite && a.sess.State.Live()) &&
								a.slots[a.slotIndex(slotBefore)].answer.text == firstLong
						})
					} else {
						pumpCoexist(t, a, timers, "in-flight first answer finishes in box once", func() bool {
							boxNativeSync(a)
							c := boxConversationCard(a)
							return !a.bgSess.State.Live() && !(a.sess.Kind == store.KindRewrite && a.sess.State.Live()) &&
								c.kind == store.KindRewrite && len(c.turns) == 1 && c.turns[0].Answer.Content == firstLong && c.text == firstLong
						})
					}
				}
				if isRewrite {
					pumpCoexist(t, a, timers, "box settles to normal level after rewrite", func() bool {
						boxNativeSync(a)
						return a.box.open && a.box.winShown && !w.onTop && a.box.front.lowered && !a.box.front.waiting
					})
				}
				boxNativeSync(a)

				// 1. Box window still open and is the very same native window.
				if !a.box.open || !a.box.shown || !a.box.winShown || a.box.win != boxWin || w.destroyed || len(n.made) != madeBefore {
					t.Fatalf("box window not preserved: open %v shown %v winShown %v sameWin %v destroyed %v made %d (was %d)",
						a.box.open, a.box.shown, a.box.winShown, a.box.win == boxWin, w.destroyed, len(n.made), madeBefore)
				}

				// 2. Normal window level, and another app can cover it without it re-raising.
				if w.onTop || !a.box.front.lowered {
					t.Fatalf("box still always-on-top after settle: onTop %v lowered %v", w.onTop, a.box.front.lowered)
				}
				n.frontPID = 5252
				a.front = proto.App{PID: 5252, BundleID: "com.example.covering", Name: "Covering"}
				rNow, fNow := w.raised, w.focused
				for i := 0; i < 3; i++ {
					boxNativeSync(a)
				}
				if w.onTop || w.raised != rNow || w.focused != fNow {
					t.Fatalf("covering app could not keep box below or focus was touched: onTop %v raised %d/%d focused %d/%d",
						w.onTop, w.raised, rNow, w.focused, fNow)
				}

				// 3. Tabs (slots): other-app (and same-app while streaming) adds one new tab at the end;
				// everything else leaves tab count, order and current slot unchanged.
				if newTab {
					if a.slot == slotBefore || len(a.slots) != slotsBefore+1 {
						t.Fatalf("new tab not added: slot %d (was %d), count %d (was %d)", a.slot, slotBefore, len(a.slots), slotsBefore)
					}
				} else if a.slot != slotBefore || len(a.slots) != slotsBefore {
					t.Fatalf("tabs changed: slot %d/%d count %d/%d", a.slot, slotBefore, len(a.slots), slotsBefore)
				}
				for i := 0; i < slotsBefore; i++ {
					p := a.slots[i]
					if p.id != slotIDs[i] {
						t.Fatalf("slot order changed at %d: %d want %d", i, p.id, slotIDs[i])
					}
					if p.id != slotBefore {
						if p.title != titles[i] || p.conv+"\x00"+p.answer.conv != parkedConvs[i] ||
							p.answer.text != parkedTexts[i] || len(p.answer.turns) != parkedTurns[i] {
							t.Fatalf("other tab %d changed: title %q/%q conv %q parkedConv %q text %q/%q turns %d/%d",
								i, p.title, titles[i], p.conv+"\x00"+p.answer.conv, parkedConvs[i], p.answer.text, parkedTexts[i], len(p.answer.turns), parkedTurns[i])
						}
					} else if !newTab && pre != "composing" && p.title != titles[i] {
						t.Fatalf("current tab title changed: %q want %q", p.title, titles[i])
					}
				}

				// 4. Turns, conversation, in-flight completion once, and draft.
				if !a.answer.open || a.answer.kind != store.KindRewrite || a.answer.temporary || a.under.open {
					t.Fatalf("visible card is not the box's Rewrite card: open %v kind %s temp %v under %v", a.answer.open, a.answer.kind, a.answer.temporary, a.under.open)
				}
				switch {
				case newTab:
					if len(a.answer.turns) != 1 || a.answer.text != otherAnswer || a.answer.conv == "" || a.answer.conv == convBefore ||
						!strings.Contains(a.answer.turns[0].Instruction, "second spoken instruction") {
						t.Fatalf("new tab session wrong: turns %+v conv %q (old %q)", a.answer.turns, a.answer.conv, convBefore)
					}
					if lastUser := lastUser(chat, len(chat.requests())-1); !strings.Contains(lastUser, "second turn selection") {
						t.Fatalf("new tab did not read second turn selection: %q", lastUser)
					}
					if pre == "composing" {
						oldP := a.slots[a.slotIndex(slotBefore)]
						countFirst := 0
						for _, turn := range oldP.answer.turns {
							if turn.Answer.Content == firstLong {
								countFirst++
							}
						}
						if !oldP.answer.open || oldP.answer.text != firstLong || countFirst != 1 || oldP.answer.conv == "" {
							t.Fatalf("old tab did not finish first answer once: card open %v text %q count %d turns %+v",
								oldP.answer.open, oldP.answer.text, countFirst, oldP.answer.turns)
						}
					}
				case pre == "composing":
					if len(a.answer.turns) != 1 || a.answer.text != firstLong || a.answer.conv == "" {
						t.Fatalf("composing first answer not kept in box: turns %d text %q conv %q", len(a.answer.turns), a.answer.text, a.answer.conv)
					}
				case isRewrite:
					if len(a.answer.turns) != turnsBefore+1 || a.answer.conv != convBefore || a.answer.turns[0].Answer.Content != firstTurnBefore || a.answer.text != followAnswer {
						t.Fatalf("same-app follow-up lost prior turn or conv: turns %d (want %d) conv %q (want %q) text %q", len(a.answer.turns), turnsBefore+1, a.answer.conv, convBefore, a.answer.text)
					}
				default:
					if len(a.answer.turns) != turnsBefore || a.answer.text != textBefore || convBefore != "" && a.answer.conv != convBefore {
						t.Fatalf("turns/text changed by guest: turns %d (want %d) text %q (want %q) conv %q (want %q)",
							len(a.answer.turns), turnsBefore, a.answer.text, textBefore, a.answer.conv, convBefore)
					}
				}
				if pre == "composing" && !newTab {
					countFirst := 0
					for _, turn := range a.answer.turns {
						if turn.Answer.Content == firstLong {
							countFirst++
						}
					}
					if countFirst != 1 || a.answer.conv == "" {
						t.Fatalf("in-flight answer recorded %d times (conv %q), want once", countFirst, a.answer.conv)
					}
				}
				if newTab {
					if a.boxTextContent() != "" {
						t.Fatalf("new tab box draft not empty: %q", a.boxTextContent())
					}
					if oldDraft := a.slots[a.slotIndex(slotBefore)].draft.Text; oldDraft != draftBefore {
						t.Fatalf("old tab parked draft = %q, want %q", oldDraft, draftBefore)
					}
				} else if a.boxTextContent() != draftBefore {
					t.Fatalf("draft lost: %q, want %q", a.boxTextContent(), draftBefore)
				}

				// 5. Guest output went only where it belongs, never into the Rewrite conversation, card or draft.
				wantPastes := 0
				if trig == "transcribe" || trig == "translate-insert" {
					wantPastes = 1
				}
				if got := len(a.pasted()) - pastedBefore; got != wantPastes {
					t.Fatalf("external pastes = %d, want %d: %+v", got, wantPastes, a.pasted()[pastedBefore:])
				}
				if trig == "transcribe" {
					p := a.pasted()[pastedBefore:]
					if p[0].Text != dictationTxt || p[0].TargetPID != textEditApp.PID {
						t.Fatalf("transcript target wrong: %+v", p)
					}
				}
				wantReqs := 0
				if trig == "translate-insert" || trig == "translate-card" || isRewrite {
					wantReqs = 1
				}
				if got := len(chat.requests()) - reqsBefore; got != wantReqs {
					t.Fatalf("LLM requests after trigger = %d, want %d", got, wantReqs)
				}
				joinedTurns := ""
				for _, turn := range a.answer.turns {
					joinedTurns += turn.Answer.Content + "\n" + turn.Instruction
				}
				if trig == "transcribe" && (strings.Contains(joinedTurns, dictationTxt) || strings.Contains(a.answer.text, dictationTxt) || strings.Contains(a.boxTextContent(), dictationTxt) || strings.Contains(a.slots[a.slotIndex(a.slot)].title, dictationTxt)) {
					t.Fatal("transcript leaked into Rewrite session, tab title or draft")
				}
				if (trig == "translate-insert" || trig == "translate-card") && (strings.Contains(joinedTurns, translateTxt) || strings.Contains(a.answer.text, translateTxt) || strings.Contains(a.boxTextContent(), translateTxt) || strings.Contains(a.slots[a.slotIndex(a.slot)].title, translateTxt)) {
					t.Fatal("translation leaked into Rewrite session, tab title or draft")
				}

				// 6. Switching to the old tab shows its Q&A and draft; switching back shows the new tab's.
				if newTab {
					newIdx := a.slotIndex(a.slot)
					fireBoxHotkey(t, a, hotkey.Sessions[a.slotIndex(slotBefore)], pressApp)
					pumpCoexist(t, a, timers, "switched to old tab", func() bool {
						return a.slot == slotBefore && a.boxAnswered()
					})
					oldWant, oldTurns := textBefore, turnsBefore
					if pre == "composing" {
						oldWant, oldTurns = firstLong, 1
					}
					if a.answer.text != oldWant || len(a.answer.turns) != oldTurns || a.boxTextContent() != draftBefore {
						t.Fatalf("old tab on switch-back: text %q (want %q) turns %d (want %d) draft %q (want %q)",
							a.answer.text, oldWant, len(a.answer.turns), oldTurns, a.boxTextContent(), draftBefore)
					}
					fireBoxHotkey(t, a, hotkey.Sessions[newIdx], pressApp)
					pumpCoexist(t, a, timers, "switched back to new tab", func() bool {
						boxNativeSync(a)
						return a.slot != slotBefore && a.boxAnswered() && a.answer.text == otherAnswer
					})
				}
			})
		}
	}
}

// boxConversationCard returns the Rewrite card of the box's conversation,
// whether it is on screen or waiting under a temporary guest card.
func boxConversationCard(a *sessionApp) answerCard {
	if a.answer.open && a.answer.kind == store.KindRewrite && !a.answer.temporary {
		return a.answer
	}
	if a.under.open && a.under.kind == store.KindRewrite {
		return a.under
	}
	return answerCard{}
}

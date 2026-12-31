package main

import (
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestRewriteShortcutElsewhereAsksDuringTheAnswer: the shortcut while the
// answer is written says the next instruction in that card also when the user
// works in another app, or clicked beside the text field: the answer goes on.
func TestRewriteShortcutElsewhereAsksDuringTheAnswer(t *testing.T) {
	for _, front := range []proto.App{textEditApp, {BundleID: selfBundleID, Name: "Voxt"}} {
		t.Run(front.Name, func(t *testing.T) {
			chat := &fakeChat{texts: []string{"A long answer, streamed in many small pieces, one after another.", "Kurz."}, chunkDelay: 100 * time.Millisecond}
			set, keys, tr := fileSetup(t, "make it shorter", chat)
			a := newSessionApp(t, boxScript(t), func(s *settings.Settings) {
				set(s)
				s.Features.Rewrite.ShowCard, s.Features.Transcribe.Enhance = true, false
			}, keys)
			a.pump("the answer on its way", func() bool { return a.boxSent() && a.sess.CanStop() })
			asked, target := a.sess.ID, a.box.target
			a.box.raise = false // the window shown for the answer has taken the front already
			startSaying(a, tr, "rewrite/0", front, "in German")
			if !a.box.raise {
				t.Error("the window stays behind the other app while it records")
			}
			if !a.boxDictationAsk || a.bgID != asked || a.detachedAnswers[asked] || !a.boxSent() || a.box.target != target {
				t.Fatalf("the next instruction %v, in the background %q, detached %v, the card's target %+v", a.boxDictationAsk, a.bgID, a.detachedAnswers, a.box.target)
			}
			tap(a, "rewrite/0", front)
			a.pump("the words and the first answer", func() bool { return a.box.held == "in German" && a.bgID == "" && a.answer.open })
			if n := len(chat.requests()); n != 1 || !strings.HasSuffix(a.answer.text, "one after another.") {
				t.Fatalf("%d requests, the answer %q", n, a.answer.text)
			}
			a.boxSendNow()
			a.pump("the second answer", func() bool { return a.answer.text == "Kurz." && !a.sess.State.Live() })
			if len(a.answer.turns) != 2 {
				t.Errorf("%d turns", len(a.answer.turns))
			}
		})
	}
}

// TestRewriteReturnOutsideTheField: Return, and Return with Control or
// Command, send once wherever the keyboard is in the card. A button reached
// with Tab and an open menu keep Return, and so does a recording with the
// Return switch off.
func TestRewriteReturnOutsideTheField(t *testing.T) {
	type key struct {
		mods ui.Modifiers
		sent int
	}
	all := []key{{0, 1}, {ui.Ctrl, 1}, {ui.Cmd, 1}, {ui.Shift, 0}}
	click := func(label string) func(*testing.T, *app, *ui.Tester) {
		return func(t *testing.T, _ *app, tt *ui.Tester) {
			if err := tt.Click(label); err != nil {
				t.Fatal(err)
			}
		}
	}
	for _, tc := range []struct {
		name string
		do   func(*testing.T, *app, *ui.Tester)
		keys []key
	}{
		{"the field", func(*testing.T, *app, *ui.Tester) {}, all[:3]},
		{"a picture opened", click("Preview a.jpg"), all},
		{"a picture removed", click("Remove this image"), all},
		{"what was said", click("in German"), all},
		{"the empty area", func(_ *testing.T, _ *app, tt *ui.Tester) {
			title, _ := tt.Find("Rewrite")
			tt.ClickAt(title.X+title.W+60, title.Y+title.H/2)
		}, all},
		{"a button with Tab", func(_ *testing.T, _ *app, tt *ui.Tester) {
			tt.Key(0, ui.KeyTab)
			frames(tt)
		}, []key{{0, 0}}},
		{"a menu", click("Add"), []key{{0, 0}}},
		{"a recording, Return off", func(t *testing.T, a *app, tt *ui.Tester) {
			a.prefs.Features.ReturnFinishes, a.box.session = false, "v1"
			snap(a, session.Snapshot{ID: "v1", Kind: store.KindRewrite, State: session.Recording})
			click("Rewrite")(t, a, tt)
		}, []key{{0, 0}, {ui.Ctrl, 1}}},
	} {
		for _, k := range tc.keys {
			t.Run(tc.name+" "+[]string{"", "with a modifier"}[min(int(k.mods), 1)], func(t *testing.T) {
				a, _, _ := newTestApp(t)
				a.box = rewriteBox{open: true, shown: true, focusText: true, held: "in German", area: ovTestArea}
				a.boxAttach(boxJPEG(t), "a.jpg")
				sent := 0
				tt := hudTester(func(c *ui.Context) {
					actions := a.boxActions()
					actions.send = func() { sent++ }
					rewriteBoxView(c, a.boxViewState(), actions, &a.box.ui)
				}, boxWinW, boxWinH)
				frames(tt)
				tc.do(t, a, tt)
				frames(tt)
				tt.Key(k.mods, ui.KeyEnter)
				frames(tt)
				if sent != k.sent {
					t.Errorf("sent %d times, want %d", sent, k.sent)
				}
			})
		}
	}
}

// TestRewriteSendsWithoutWords: a picture or the clipboard's text goes alone,
// with Send while Voxt listens and after it heard nothing, first or as a
// follow-up. A selection alone says nothing to do: the card asks for it.
func TestRewriteSendsWithoutWords(t *testing.T) {
	front := helpertest.Apps["com.tinyspeck.slackmacgap"]
	for _, what := range []string{"picture", "clipboard", "selection"} {
		for _, when := range []string{"listening", "heard nothing", "follow-up listening", "follow-up"} {
			follow := strings.HasPrefix(when, "follow-up")
			if what == "selection" && follow {
				continue
			}
			t.Run(what+", "+when, func(t *testing.T) {
				chat := &fakeChat{texts: []string{"One.", "Two."}}
				set, keys, tr := fileSetup(t, "", chat)
				selection := ""
				if what == "selection" {
					selection = "the selected text"
				}
				a := newSessionApp(t, helpertest.Opt("selection", selection)+","+script(t), func(s *settings.Settings) {
					set(s)
					s.Features.Rewrite.ShowCard = true
				}, keys)
				before := 0
				if follow {
					startSaying(a, tr, "rewrite/0", front, "a question")
					a.boxSendNow()
					a.pump("the first answer", func() bool { return a.answer.open && !a.sess.State.Live() })
					before = 1
				}
				startSaying(a, tr, "rewrite/0", front, "")
				listening := strings.HasSuffix(when, "listening")
				add := func() {
					switch what {
					case "picture":
						a.boxAttach(boxJPEG(t), "a.jpg")
					case "clipboard":
						a.box.textSegments = append(a.box.textSegments, a.newBoxTextSegment("copied", "Clipboard", true))
						a.box.textSegmentsDirty = true
						a.boxSync()
					}
				}
				add()
				if !listening {
					tap(a, "rewrite/0", front)
					a.pump("the end of the recording", func() bool { return !a.sess.State.Live() })
				}
				if n := len(chat.requests()); n != before {
					t.Fatalf("%d requests before Send", n-before)
				}
				if v := a.boxViewState(); v.CanSend != (listening || what != "selection") {
					t.Fatalf("Send can be clicked: %v", v.CanSend)
				}
				a.boxSendNow()
				if what == "selection" {
					a.pump("the end", func() bool { return !a.sess.State.Live() })
					a.drain(100 * time.Millisecond)
					if v := a.boxViewState(); len(chat.requests()) != 0 || !a.box.open || v.EditorPlaceholder != "Type what to do with the selected text" || v.Selection != selection {
						t.Errorf("%d requests, the field says %q", len(chat.requests()), v.EditorPlaceholder)
					}
					return
				}
				a.pump("the answer", func() bool { return a.answer.open && len(chat.requests()) == before+1 && !a.sess.State.Live() })
				last := chat.requests()[before]
				want, pictures := "<instruction>\n\n</instruction>", 1
				if what == "clipboard" {
					want, pictures = "<instruction>\ncopied\n</instruction>", 0
				}
				if images, _ := last["images"].([][]byte); len(images) != pictures || lastUserOf(last) != want {
					t.Errorf("sent %d pictures and %q", len(images), lastUserOf(last))
				}
				if len(a.answer.turns) != before+1 || len(a.box.images) != 0 || a.boxViewState().CanSend {
					t.Errorf("%d turns, %d pictures left", len(a.answer.turns), len(a.box.images))
				}
			})
		}
	}
}

// TestRewriteSendsAPictureDuringTheAnswer: a picture added while an answer is
// written can be sent alone too: the answer stops there and the next one is
// about the picture.
func TestRewriteSendsAPictureDuringTheAnswer(t *testing.T) {
	chat := &fakeChat{texts: []string{"A long answer, streamed in many small pieces, one after another.", "Kurz."}, chunkDelay: 100 * time.Millisecond}
	set, keys, _ := fileSetup(t, "make it shorter", chat)
	a := newSessionApp(t, boxScript(t), func(s *settings.Settings) {
		set(s)
		s.Features.Rewrite.ShowCard = true
	}, keys)
	a.pump("the answer on its way", func() bool { return a.boxSent() && a.sess.CanStop() })
	if a.boxViewState().CanInterrupt {
		t.Fatal("there is nothing to send yet")
	}
	a.boxAttach(boxJPEG(t), "a.jpg")
	if !a.boxViewState().CanInterrupt {
		t.Fatal("the picture cannot be sent")
	}
	a.boxSendNow()
	a.pump("the second answer", func() bool { return a.answer.text == "Kurz." && !a.sess.State.Live() })
	last := chat.requests()[1]
	if images, _ := last["images"].([][]byte); len(images) != 1 || len(a.answer.turns) != 2 {
		t.Errorf("%d pictures, %d turns", len(images), len(a.answer.turns))
	}
}

// TestRewriteFailedPictureStays: a picture sent alone that got no answer is
// still there, to send again.
func TestRewriteFailedPictureStays(t *testing.T) {
	chat := &fakeChat{status: 400}
	set, keys, tr := fileSetup(t, "", chat)
	a := newSessionApp(t, script(t), set, keys)
	startSaying(a, tr, "rewrite/0", helpertest.Apps["com.tinyspeck.slackmacgap"], "")
	a.boxAttach(boxJPEG(t), "a.jpg")
	sent := 0
	for range 2 {
		a.boxSendNow()
		a.pump("the failure", func() bool { return a.box.err != "" && !a.sess.State.Live() })
		// The client tries more than once by itself.
		if n := len(chat.requests()); n <= sent || len(a.box.images) != 1 || !a.boxViewState().CanSend {
			t.Fatalf("%d requests after %d, %d pictures, Send can be clicked: %v", n, sent, len(a.box.images), a.boxViewState().CanSend)
		}
		sent = len(chat.requests())
		a.box.err = ""
	}
}

// TestRewriteVoicePreviewScrollBar: the preview's scroll bar is drawn with the
// pointer elsewhere, and only when there is more to read.
func TestRewriteVoicePreviewScrollBar(t *testing.T) {
	a, _, _ := newTestApp(t)
	for _, lines := range []int{2, 12} {
		words := strings.TrimSpace(strings.Repeat("word\n", lines))
		a.box = rewriteBox{open: true, shown: true, held: words, area: ovTestArea}
		tt := hudTester(a.boxView, boxWinW, boxWinH)
		frames(tt)
		frames(tt)
		view, _ := tt.Find(words)
		x := int(view.X + view.W + boxBarRoom - 6)
		img, seen := tt.Image(), 0
		for y := int(view.Y); y < int(view.Y+view.H); y++ {
			if img.RGBAAt(x, y) != img.RGBAAt(x-6, y) {
				seen++
			}
		}
		if thumb := int(view.H / 2); lines == 2 && seen != 0 || lines == 12 && (seen < thumb-6 || seen > thumb+6) {
			t.Errorf("%d lines: %d points of a scroll bar in %v", lines, seen, view.H)
		}
	}
	if a.box.ui.heardScroll.MaxY == 0 {
		t.Error("twelve lines do not scroll")
	}
}

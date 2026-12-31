package main

// VX-177: with sessions on and Translate's card on, a Translate beside a
// Rewrite card that is not in an open box is a new session (wall 144); it
// used to take the place of the Rewrite session's card and keep its title.
// Beside an open Rewrite box it runs as a guest so the box stays in place.

import (
	"path/filepath"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// Translate beside an open Rewrite box shows its result on a temporary
// guest card: it never takes the Rewrite session's card, title, slot or
// conversation, and closing it gives the Rewrite card back in the box.
func TestTranslateCardBesideBoxKeepsRewriteSession(t *testing.T) {
	chat := &fakeChat{texts: []string{"one", "Bonjour.", "Greeting", "Greeting"}}
	a, tr, path := rewriteSelecting(t, chat, chatA, "summarize")
	sessionsOn(a)
	a.updateSettings(func(s *settings.Settings) { s.Features.Translate.ShowCard = true })
	first, conv := a.slot, a.answer.conv
	selectNow(t, path, "")
	startSaying(a, tr, "translate/0", textEditApp, "hello")
	tap(a, "translate/0", textEditApp)
	a.pump("the translation's card", func() bool {
		return a.sess.State.Ended() && a.answer.open && a.answer.kind == store.KindTranslate
	})
	if !a.box.open || len(a.slots) != 1 || a.slot != first || !a.answer.temporary {
		t.Fatalf("box open %v, sessions %d, current %d (was %d), temporary %v", a.box.open, len(a.slots), a.slot, first, a.answer.temporary)
	}
	if a.under.kind != store.KindRewrite || a.under.conv != conv || len(a.under.turns) != 1 || a.under.turns[0].Answer.Content == "Bonjour." {
		t.Fatalf("the Rewrite session lost its card underneath: %+v", a.under)
	}
	if p := a.slots[0]; p.conv != "" && p.conv != conv {
		t.Fatalf("the Rewrite slot took another conversation: %q, want %q", p.conv, conv)
	}
	a.closeAnswer() // Esc closes only the guest translation card
	if !a.box.open || a.slot != first || !a.answer.open || a.answer.kind != store.KindRewrite || a.answer.text != "one" || a.answer.conv != conv || len(a.answer.turns) != 1 {
		t.Fatalf("after closing the guest card: box open %v, card %+v", a.box.open, a.answer)
	}
}

// Without an open box, a Translate card still opens its own session and
// leaves the Rewrite card's session and conversation untouched (VX-177).
func TestTranslateCardWithoutBoxOpensItsOwnSession(t *testing.T) {
	chat := &fakeChat{texts: []string{"one", "Bonjour.", "Greeting", "Greeting"}}
	a, tr, path := rewriteSelecting(t, chat, chatA, "summarize")
	sessionsOn(a)
	a.updateSettings(func(s *settings.Settings) { s.Features.Translate.ShowCard = true })
	first, conv := a.slot, a.answer.conv
	a.dropBox()
	a.boxSync()
	selectNow(t, path, "")
	startSaying(a, tr, "translate/0", textEditApp, "hello")
	tap(a, "translate/0", textEditApp)
	a.pump("the translation's card", func() bool {
		return a.sess.State.Ended() && a.answer.open && a.answer.kind == store.KindTranslate
	})
	if len(a.slots) != 2 || a.slot == first || a.slots[0].id != first {
		t.Fatalf("sessions %d, current %d (Rewrite's was %d)", len(a.slots), a.slot, first)
	}
	if p := a.slots[0]; conv == "" || p.conv != conv && p.answer.conv != conv {
		t.Fatalf("the Rewrite session lost its conversation: conv %q, card %q, want %q", p.conv, p.answer.conv, conv)
	}
	a.switchSession(first)
	a.pump("the Rewrite card back", func() bool { return a.answer.open && a.answer.text == "one" })
	if a.answer.kind != store.KindRewrite {
		t.Fatalf("session 1's card is a %s card", a.answer.kind)
	}
}

// A default translation goes to the cursor, not to a guest result card.
func TestTranslateInsertsAtTheCursorBesideRewriteBox(t *testing.T) {
	for _, destination := range []string{"box", "other app"} {
		t.Run(destination, func(t *testing.T) {
			chat := &fakeChat{texts: []string{"one", "Bonjour.", "Greeting", "Greeting"}}
			path := filepath.Join(t.TempDir(), "selection")
			selectNow(t, path, chatA)
			a, tr := rewriteOnce(t, helpertest.Opt("selection-file", path)+","+helpertest.Opt("selection-log", path+".log")+",front=com.apple.TextEdit,", chat, "summarize")
			sessionsOn(a)
			a.updateSettings(func(s *settings.Settings) { s.Features.Translate.Target = "fr" })
			conversation, draft, slots := a.answer.conv, a.box.text, len(a.slots)
			selectNow(t, path, "")
			target := textEditApp
			if destination == "box" {
				target = proto.App{BundleID: selfBundleID, Name: "Voxt"}
				a.box.ui.editorActive = true
				a.box.ui.editorID = -1
			}
			startSaying(a, tr, "translate/0", target, "hello")
			tap(a, "translate/0", target)
			a.pump("the translated text delivered", func() bool {
				if !a.sess.State.Ended() {
					return false
				}
				if destination == "box" {
					return a.box.text == "Bonjour."
				}
				return len(a.pasted()) == 1
			})
			if !a.box.open || len(a.slots) != slots || a.answer.conv != conversation || a.answer.kind != store.KindRewrite || a.answer.temporary || a.under.open {
				t.Fatalf("box, tabs or Rewrite conversation changed: box %v slots %d/%d conv %q/%q kind %s temporary %v under %v",
					a.box.open, len(a.slots), slots, a.answer.conv, conversation, a.answer.kind, a.answer.temporary, a.under.open)
			}
			if destination == "box" {
				if len(a.pasted()) != 0 {
					t.Fatalf("translation also went to another app: %+v", a.pasted())
				}
				return
			}
			if p := a.pasted(); len(p) != 1 || p[0].Text != "Bonjour." || p[0].TargetPID != textEditApp.PID {
				t.Fatalf("translation did not insert exactly once at the cursor: %+v", p)
			}
			if a.box.text != draft {
				t.Fatalf("Rewrite draft changed: %q, want %q", a.box.text, draft)
			}
		})
	}
}

// A refused Translate shows its notice, though the new session it
// opened gives way to the Rewrite session again.
func TestRefusedTranslateCardKeepsItsNotice(t *testing.T) {
	chat := &fakeChat{texts: []string{"one"}}
	a, _, _ := rewriteSelecting(t, chat, chatA, "summarize")
	sessionsOn(a)
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Translate.ShowCard, s.Features.Translate.LLM, s.Features.Translate.Fallback = true, "gone", ""
	})
	first := a.slot
	tap(a, "translate/0", textEditApp)
	if len(a.slots) != 1 || a.slot != first {
		t.Fatalf("sessions %d, current %d, want only %d", len(a.slots), a.slot, first)
	}
	if a.notice == nil || a.notice.text != "No language model is set up." {
		t.Fatalf("notice = %+v", a.notice)
	}
}

// A default Translate inserts at the caret without losing the rest of a
// non-empty Rewrite draft. The previous Rewrite answer also has to finish
// when Translate arrives while that answer is still streaming.
func TestTranslateKeepsNonEmptyRewriteDraftAndGuestAnswer(t *testing.T) {
	for _, destination := range []string{"box", "other app"} {
		for _, progress := range []string{"streaming", "done"} {
			t.Run(destination+"/"+progress, func(t *testing.T) {
				chat := &fakeChat{texts: []string{"First answer.", "Bonjour."}}
				if progress == "streaming" {
					chat.delay = 2 * time.Second
				}
				path := filepath.Join(t.TempDir(), "selection")
				selectNow(t, path, chatA)
				set, keys, tr := fileSetup(t, "summarize", chat)
				ev := script(t, hotkeyLine(0, "rewrite/0", proto.PhaseTrigger), hotkeyLine(500, "rewrite/0", proto.PhaseTrigger))
				a := newSessionApp(t, helpertest.Opt("selection-file", path)+","+helpertest.Opt("selection-log", path+".log")+",front=com.apple.TextEdit,"+ev, func(s *settings.Settings) {
					set(s)
					s.Features.Rewrite.ShowCard = true
					s.Features.Translate.Target = "fr"
				}, keys)
				sessionsOn(a)
				if progress == "streaming" {
					a.pump("the first answer is streaming", func() bool {
						return a.sess.State == session.Composing && a.sess.Card
					})
				} else {
					a.pump("the first answer is done", func() bool {
						return a.sess.State.Ended() && a.answer.text == "First answer."
					})
				}
				firstSession, slots := a.sess.ID, len(a.slots)
				selectNow(t, path, "")
				a.boxActions().textChanged("before after")
				target := textEditApp
				if destination == "box" {
					target = proto.App{BundleID: selfBundleID, Name: "Voxt"}
					a.box.ui.editorActive = true
					a.box.ui.editorID = -1
					a.box.ui.editorStart, a.box.ui.editorEnd = len([]rune("before ")), len([]rune("before "))
				}
				startSaying(a, tr, "translate/0", target, "hello")
				if progress == "streaming" && a.bgID != firstSession {
					t.Fatalf("streaming answer was not kept alive: background %q, want %q", a.bgID, firstSession)
				}
				if progress == "streaming" && destination == "box" && a.boxDictationID != a.sess.ID {
					t.Fatalf("box translation is not the Ask insertion: dictation %q, translate %q", a.boxDictationID, a.sess.ID)
				}
				tap(a, "translate/0", target)
				a.pump("Translate and the first Rewrite answer both finish", func() bool {
					return a.sess.State.Ended() && (progress == "done" || a.bgID == "")
				})
				if !a.box.open || len(a.slots) != slots || a.answer.kind != store.KindRewrite || a.answer.text != "First answer." {
					t.Fatalf("Rewrite conversation did not finish unchanged: box %v slots %d/%d kind %s text %q", a.box.open, len(a.slots), slots, a.answer.kind, a.answer.text)
				}
				if len(a.answer.turns) != 1 || a.answer.turns[0].Answer.Content != "First answer." {
					t.Fatalf("first Rewrite answer did not finish exactly once: %+v", a.answer.turns)
				}
				if destination == "box" {
					if a.box.text != "before Bonjour.after" {
						t.Fatalf("translation did not replace only the caret: %q", a.box.text)
					}
					if len(a.pasted()) != 0 {
						t.Fatalf("box translation also pasted into another app: %+v", a.pasted())
					}
					return
				}
				if a.box.text != "before after" {
					t.Fatalf("external translation changed the Rewrite draft: %q", a.box.text)
				}
				if p := a.pasted(); len(p) != 1 || p[0].Text != "Bonjour." || p[0].TargetPID != textEditApp.PID {
					t.Fatalf("translation did not insert exactly once at the other app's cursor: %+v", p)
				}
			})
		}
	}
}

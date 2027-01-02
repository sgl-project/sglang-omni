package main

// Whole sessions of Translate on Linux (the fakes are in session_e2e_test.go).

import (
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestTranslateSelectionEndToEnd: with text selected, the Translate
// shortcut records nothing: the selection is translated (streamed) and
// pasted over it, and kept in the history with its target.
func TestTranslateSelectionEndToEnd(t *testing.T) {
	chat := &fakeChat{text: "早上好，团队。"}
	set, keys, tr := fileSetup(t, "unused", chat)
	ev := script(t, hotkeyLine(0, "translate/0", proto.PhaseTrigger))
	a := newSessionApp(t, helpertest.Opt("selection", "Good morning, team.")+","+ev, func(s *settings.Settings) {
		set(s)
		s.Features.Translate.Target = "zh-Hans"
	}, keys)
	var states []session.State
	a.pump("the end", func() bool {
		if n := len(states); n == 0 || states[n-1] != a.sess.State {
			states = append(states, a.sess.State)
		}
		return a.sess.State.Ended()
	})
	end := a.sess
	// The translation waits in the card for Replace.
	if end.State != session.Done || end.Result != "早上好，团队。" || end.Inserted || end.Delivery != deliver.ReasonReplace || !a.answer.replace ||
		end.Selection != "Good morning, team." || end.SelectionVia != proto.ViaAX {
		t.Fatalf("end %+v", end)
	}
	if got := fmt.Sprint(states); !strings.Contains(got, "reading composing") || strings.Contains(got, "recording") {
		t.Errorf("states %s", got)
	}
	a.insertAnswer()
	a.pump("the replace", func() bool { return !a.answer.open })
	if p := a.pasted(); len(p) != 1 || p[0].Text != "早上好，团队。" || p[0].TargetPID != 812 {
		t.Errorf("pasted %+v", p)
	}
	if tr.count() != 0 {
		t.Errorf("%d uploads", tr.count())
	}
	reqs := chat.requests()
	if len(reqs) != 1 || reqs[0]["stream"] != true {
		t.Fatalf("chats %v", reqs)
	}
	msgs := chatMessages(reqs[0])
	if !strings.Contains(msgs[0][1], "into Simplified Chinese") || msgs[1][1] != "<input>\nGood morning, team.\n</input>" {
		t.Errorf("messages %q", msgs)
	}
	es := a.history()
	if len(es) != 1 || es[0].Kind != store.KindTranslate || es[0].SourceText != "Good morning, team." || es[0].TargetLang != "zh-Hans" ||
		es[0].Delivery != "insert" || es[0].AudioMS != 0 {
		t.Errorf("history %+v", es)
	}
}

// TestTranslateUnchangedAnswer: a Chinese-to-English request that gets the
// Chinese source back twice fails instead of replacing the selection with it.
func TestTranslateUnchangedAnswer(t *testing.T) {
	const source = "我们周五发布"
	chat := &fakeChat{text: source}
	set, keys, _ := fileSetup(t, "unused", chat)
	ev := script(t, hotkeyLine(0, "translate/0", proto.PhaseTrigger))
	a := newSessionApp(t, helpertest.Opt("selection", source)+","+ev, func(s *settings.Settings) {
		set(s)
		s.Features.Translate.Target = "en"
	}, keys)
	a.pump("the end", func() bool { return a.sess.State.Ended() })
	if a.sess.State != session.Failed || a.sess.Result != "" || a.sess.Inserted || a.sess.Problem == nil || a.sess.Problem.Code != session.ProblemLLM || !a.answer.open {
		t.Fatalf("end %+v, card %+v", a.sess, a.answer)
	}
	if pasted := a.pasted(); len(pasted) != 0 {
		t.Errorf("pasted %+v", pasted)
	}
	reqs := chat.requests()
	if len(reqs) != 2 {
		t.Fatalf("%d requests", len(reqs))
	}
	for i, req := range reqs {
		msgs := chatMessages(req)
		if !strings.Contains(msgs[0][1], "into English") || msgs[1][1] != "<input>\n"+source+"\n</input>" || i == 1 && !strings.Contains(msgs[0][1], "Strict:") {
			t.Errorf("request %d: %q", i+1, msgs)
		}
	}
	if entries := a.history(); len(entries) != 1 || entries[0].Status != store.StatusFailed || entries[0].SourceText != source {
		t.Errorf("history %+v", entries)
	}
	card := a.cachedCard()
	if len(card.Blocks) == 0 || card.Blocks[0].Text != "The language model did not translate the text. Try again." {
		t.Errorf("failure text %+v", card.Blocks)
	}
	a.updateSettings(func(s *settings.Settings) { s.General.Language = "zh-Hans" })
	a.applyLocale()
	card = a.cachedCard()
	if len(card.Blocks) == 0 || card.Blocks[0].Text != "语言模型没有翻译这段文字，请重试。" {
		t.Errorf("zh-Hans failure text %+v", card.Blocks)
	}
}

// TestTranslateCopySelection: Accessibility shows no selection, ⌘C is
// allowed in Slack: the selection comes through the clipboard.
func TestTranslateCopySelection(t *testing.T) {
	chat := &fakeChat{text: "晚安"}
	set, keys, _ := fileSetup(t, "unused", chat)
	ev := script(t, hotkeyLine(0, "translate/0", proto.PhaseTrigger))
	a := newSessionApp(t, helpertest.Opt("copy-selection", "Good night")+","+ev, set, keys)
	a.pump("the end", func() bool { return a.sess.State.Ended() })
	if a.sess.Result != "晚安" || a.sess.SelectionVia != proto.ViaCopy || !a.answer.replace || a.answer.readOnly {
		t.Errorf("end %+v", a.sess)
	}
}

// An embedded terminal shares its app with editable fields. Only the
// helper knows whether Copy read terminal output or an editable selection.
func TestTranslateTerminalCopyOnly(t *testing.T) {
	for name, status := range map[string]int{"copy": 0, "accessibility": 0, "retry": 500} {
		t.Run(name, func(t *testing.T) {
			chat := &fakeChat{status: status, text: "构建失败"}
			set, keys, tr := fileSetup(t, "unused", chat)
			ev := script(t, hotkeyLine(0, "translate/0", proto.PhaseTrigger))
			source := "copy-selection"
			if name == "accessibility" {
				source = "selection"
			}
			a := newSessionApp(t, helpertest.Opt(source, "build failed\n")+",terminal=xterm,"+ev, set, keys)
			a.pump("the end", func() bool { return a.sess.State.Ended() })
			if name == "accessibility" && a.sess.SelectionVia != proto.ViaAX {
				t.Fatalf("selection via %q", a.sess.SelectionVia)
			}
			if status == 500 {
				if a.sess.State != session.Failed || !a.answer.readOnly {
					t.Fatalf("failed translation %+v", a.sess)
				}
				chat.set("构建失败", 0)
				first := a.sess.ID
				a.retryAnswer("")
				a.pump("the retry", func() bool { return a.sess.ID != first && a.sess.State.Ended() })
			}
			a.front = a.answer.target
			key, _, enabled, _ := cardMain(a.cachedCardRef())
			if a.sess.Result != "构建失败" || !a.answer.open || a.answer.replace || a.cardAwaitsReturn() || key != "ov-card-copy" || !enabled {
				t.Fatalf("action %q, enabled %v, card %+v", key, enabled, a.answer)
			}
			a.insertAnswer() // Even a stale Insert action must not paste into the prompt.
			if a.answer.inserting || len(a.pasted()) != 0 || tr.count() != 0 {
				t.Errorf("inserting %v, pastes %v, uploads %d", a.answer.inserting, a.pasted(), tr.count())
			}
		})
	}
}

// TestTranslateSpeechCard: nothing selected, the speech is translated
// into the card (the setting), streaming; the card's language select
// translates the same text again, into Japanese, without recording.
func TestTranslateSpeechCard(t *testing.T) {
	chat := &fakeChat{texts: []string{"See you on Thursday.", "木曜日に会いましょう。"}}
	set, keys, tr := fileSetup(t, "周四见", chat)
	ev := script(t, hotkeyLine(0, "translate/0", proto.PhaseTrigger), hotkeyLine(500, "translate/0", proto.PhaseTrigger))
	a := newSessionApp(t, ev, func(s *settings.Settings) {
		set(s)
		s.Features.Translate.ShowCard = true
		s.Features.Translate.Cleanup = true
		s.General.MainLanguage = "zh" // the target is English
	}, keys)
	// The draft stays out of the pill (FB6); the translation streams into
	// the card, in its language, from its first words. It used to wait in
	// the pill until the whole translation was in.
	draftInPill, streamed := false, false
	a.pump("the end", func() bool {
		draftInPill = draftInPill || a.sess.State == session.Composing && liveLineText(a.sess) == strings.TrimSpace(a.sess.Draft) && a.sess.Draft != ""
		if a.sess.State == session.Composing && a.ov.mode == ovAnswer {
			v := a.cardNow()
			streamed = streamed || v.writing && v.lang == "en" && v.canStopAnswer && strings.HasPrefix(a.sess.Draft, v.text)
		}
		return a.sess.State.Ended()
	})
	if draftInPill || !streamed {
		t.Errorf("the draft in the pill %v, streamed into the card %v", draftInPill, streamed)
	}
	if a.sess.Result != "See you on Thursday." || a.sess.Raw != "周四见" || a.sess.Inserted || !a.answer.open || a.answer.lang != "en" || a.ov.mode != ovAnswer {
		t.Fatalf("end %+v, card %+v", a.sess, a.answer)
	}
	if len(a.pasted()) != 0 || tr.count() != 1 {
		t.Errorf("pasted %+v, %d uploads", a.pasted(), tr.count())
	}
	if msgs := chatMessages(chat.requests()[0]); len(msgs) != 4 || msgs[2][0] != "assistant" || msgs[3][1] != "<input>\n周四见\n</input>" {
		t.Errorf("first request %q", msgs)
	}
	// Another language: into the card whatever the setting (Voxt's menu
	// replaces the card's answer); the card keeps its text, with a spinner
	// and the new language in its menu, until the new translation's first
	// words stream in over it.
	a.updateSettings(func(s *settings.Settings) { s.Features.Translate.ShowCard = false })
	first := a.sess.ID
	chat.mu.Lock()
	chat.delay = 150 * time.Millisecond
	chat.mu.Unlock()
	a.retryAnswer("ja")
	a.pump("the second session", func() bool { return a.sess.ID != first && a.sess.State == session.Composing })
	if v := a.cachedCard(); a.ov.mode != ovAnswer || !v.Busy || cardTextForTest(v) != "See you on Thursday." || v.Language != "ja" || v.CanInsert || v.CanLanguage || !v.CanCopy {
		t.Errorf("on its way: %s %+v", a.ov.mode, v)
	}
	redoStreamed := false
	a.pump("the second end", func() bool {
		if a.sess.ID != first && a.sess.State == session.Composing && a.sess.Draft != "" {
			v := a.cardNow()
			redoStreamed = redoStreamed || v.writing && v.lang == "ja" && !v.canCopy && !v.canInsert && strings.HasPrefix(a.sess.Draft, v.text)
		}
		return a.sess.ID != first && a.sess.State.Ended()
	})
	if !redoStreamed {
		t.Error("the new language did not stream into the card")
	}
	if a.sess.Result != "木曜日に会いましょう。" || a.sess.TargetLanguage != "ja" || !a.answer.open || a.answer.lang != "ja" || tr.count() != 1 {
		t.Errorf("again %+v, card %+v", a.sess, a.answer)
	}
	if a.answer.text != "木曜日に会いましょう。" || a.answer.id != a.sess.ID || a.answer.redo != "" || a.sess.Inserted || len(a.pasted()) != 0 || a.ov.mode != ovAnswer {
		t.Errorf("replaced: %+v %+v", a.answer, a.pasted())
	}
	if msgs := chatMessages(chat.requests()[1]); !strings.Contains(msgs[0][1], "翻译成日语") || msgs[1][1] != "<input>\n周四见\n</input>" {
		t.Errorf("second request %q", msgs)
	}
	if es := a.history(); len(es) != 2 || es[0].TargetLang != "ja" || es[0].Delivery != "card" || es[0].Kind != store.KindTranslate || es[1].Kind != store.KindTranslate {
		t.Errorf("history %+v", es)
	}
	// A language that fails: the card stays as it was, and says so.
	chat.set("", 500)
	second := a.sess.ID
	a.retryAnswer("ko")
	a.pump("the third end", func() bool { return a.sess.ID != second && a.sess.State.Ended() })
	if a.answer.text != "木曜日に会いましょう。" || a.answer.lang != "ja" || a.answer.redo != "" || !strings.HasPrefix(a.answer.msg, "Not translated into Korean: ") || a.notice != nil {
		t.Errorf("failed: %+v notice %+v", a.answer, a.notice)
	}
	// Escape while another language is on its way closes the card.
	chat.set("x", 0)
	chat.mu.Lock()
	chat.delay = time.Second
	chat.mu.Unlock()
	third := a.sess.ID
	a.retryAnswer("fr")
	a.pump("the fourth session", func() bool { return a.sess.ID != third && a.sess.State == session.Composing })
	a.hotkeyFired(proto.HotkeyEventParams{Binding: proto.HotkeyCancel, Phase: proto.PhaseTrigger})
	a.pump("the cancel", func() bool { return a.sess.State.Ended() })
	if a.answer.open || a.sess.State != session.Cancelled || a.ov.shown {
		t.Errorf("escape: %+v %s", a.answer, a.sess.State)
	}
}

// TestTranslateFailureRetry: the model fails: the card shows why, with
// Try again, which translates the selection again; its Replace pastes it.
func TestTranslateFailureRetry(t *testing.T) {
	chat := &fakeChat{status: 500}
	set, keys, _ := fileSetup(t, "unused", chat)
	ev := script(t, hotkeyLine(0, "translate/0", proto.PhaseTrigger))
	a := newSessionApp(t, helpertest.Opt("selection", "Hello")+","+ev, set, keys)
	a.pump("the end", func() bool { return a.sess.State.Ended() })
	if a.sess.State != session.Failed || !a.answer.open || a.answer.problem == nil || a.answer.problem.Code != session.ProblemLLM || a.notice != nil {
		t.Fatalf("end %+v card %+v notice %+v", a.sess, a.answer, a.notice)
	}
	if es := a.history(); len(es) != 1 || es[0].Status != store.StatusFailed || es[0].SourceText != "Hello" {
		t.Errorf("history %+v", es)
	}
	chat.set("你好", 0)
	first := a.sess.ID
	a.retryAnswer("")
	a.pump("the retry", func() bool { return a.sess.ID != first && a.sess.State.Ended() })
	if a.sess.State != session.Done || a.sess.Result != "你好" || a.sess.Inserted || !a.answer.open || !a.answer.replace {
		t.Errorf("retry %+v card %+v", a.sess, a.answer)
	}
	a.insertAnswer()
	a.pump("the replace", func() bool { return !a.answer.open })
	if p := a.pasted(); len(p) != 1 || p[0].Text != "你好" {
		t.Errorf("pasted %+v", p)
	}
}

// TestTranslateContinue: the tester's case 4 (#3897). English selected,
// the main language Chinese: Translate writes Chinese, into the card,
// which offers Continue; a spoken follow-up changes that translation, the
// request holding the source and the translation the card shows (here
// into Japanese, picked on the card); Insert pastes the changed one.
func TestTranslateContinue(t *testing.T) {
	const src = "Good morning, team. The release moves to Friday because the tests are still running."
	chat := &fakeChat{texts: []string{"早上好，团队。测试还在跑，发布改到周五。", "テストがまだ走っているので、リリースは金曜日に移ります。", "リリースは金曜日。"}}
	set, keys, tr := fileSetup(t, "unused", chat)
	ev := script(t, hotkeyLine(0, "translate/0", proto.PhaseTrigger))
	a := newSessionApp(t, helpertest.Opt("selection", src)+","+ev, func(s *settings.Settings) {
		set(s)
		s.Features.Translate.ShowCard = true
		s.General.MainLanguage = "zh"
	}, keys)
	a.pump("the end", func() bool { return a.sess.State.Ended() })
	if a.sess.TargetLanguage != "zh-Hans" || !a.answer.open || a.answer.lang != "zh-Hans" {
		t.Fatalf("end %+v, card %+v", a.sess, a.answer)
	}
	if v := a.cachedCard(); !v.CanFollowUp || !v.CanLanguage {
		t.Errorf("the card offers no Continue: %+v", v)
	}
	a.chooseLanguage("ja")
	a.pump("Japanese", func() bool { return a.answer.redo == "" && a.answer.lang == "ja" })
	if got := a.prefs.Features.Translate.Target; got != "" {
		t.Errorf("the language picked on the card became Translate's target: %q", got)
	}
	a.recordFollowUp(t, tr, "make it shorter")
	msgs := chatMessages(chat.requests()[2])
	if len(msgs) != 4 || !strings.Contains(msgs[1][1], "Japanese") || !strings.Contains(msgs[1][1], "<selected_text>\n"+src+"\n</selected_text>") ||
		msgs[2] != [2]string{"assistant", "テストがまだ走っているので、リリースは金曜日に移ります。"} || msgs[3][1] != "<instruction>\nmake it shorter\n</instruction>" {
		t.Errorf("follow-up messages %q", msgs)
	}
	if a.answer.text != "リリースは金曜日。" || len(a.answer.turns) != 2 || !a.cachedCard().Conversation {
		t.Errorf("card %+v", a.answer)
	}
	a.insertAnswer()
	a.pump("the insert", func() bool { return !a.answer.open })
	if p := a.pasted(); len(p) != 1 || p[0].Text != "リリースは金曜日。" {
		t.Errorf("pasted %+v", p)
	}
}

// Ask's shortcut with a translation still on screen starts a new Ask: the
// card used to open with "Translate into English", which nobody had said.
// The translation's own Ask button goes on with it, and what is being said
// is in the input alone.
func TestAskOverATranslation(t *testing.T) {
	for _, button := range []bool{false, true} {
		chat := &fakeChat{texts: []string{"Test, test.", "Tested."}}
		set, keys, _ := fileSetup(t, "make it longer", chat)
		a := newSessionApp(t, helpertest.Opt("selection", "测试，测试。")+","+script(t, hotkeyLine(0, "translate/0", proto.PhaseTrigger)), func(s *settings.Settings) {
			set(s)
			s.Features.Translate.ShowCard = true
		}, keys)
		a.pump("the translation", func() bool { return a.sess.State.Ended() && a.answer.open })
		target := a.answer.target
		if button {
			a.followUpAnswer("")
		} else {
			a.hotkeyFired(proto.HotkeyEventParams{Binding: hotkey.ID(hotkey.Rewrite, 0), Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Front: &target})
		}
		a.pump("Ask's recording", func() bool { return a.sess.Kind == store.KindRewrite && a.sess.State == session.Recording })
		if !a.box.open || (a.followUp != "") != button {
			t.Fatalf("button %v: box open %v, follows up %q", button, a.box.open, a.followUp)
		}
		a.sess.Partial = "make it"
		if card := a.boxCardView(); (card != nil) != button || card != nil && card.LiveCount != 0 {
			t.Errorf("button %v: above the input %+v", button, card)
		}
	}
}

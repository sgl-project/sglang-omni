package main

import (
	"errors"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// pageTester is the test app on a feature page, in a tall window.
func pageTester(t *testing.T, path string) (*app, *ui.Tester) {
	t.Helper()
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 3000) // the Transcribe page's strategy picture
	a.navigate(path)
	frames(tt)
	return a, tt
}

func TestTranslatePage(t *testing.T) {
	a, tt := pageTester(t, "/settings/translate")
	for _, s := range []string{
		"Translate", "Translate can’t hear you yet",
		"Translate needs an LLM service", "Translate into", "Automatic (now: Simplified Chinese)",
		"Rules for Translate",
	} {
		if !has(tt, s) {
			t.Errorf("no %q in %q", s, firstTexts(tt))
		}
	}
	if has(tt, "Paste the last result") {
		t.Error("paste-last belongs to Transcribe")
	}
	if has(tt, "After you speak") {
		t.Error("where the text goes is no setting")
	}
	if has(tt, "Basic clean-up") {
		t.Error("legacy controls visible")
	}
	chooseOption(t, tt, "Translate into", "Japanese")
	if got := a.lib.settings.Get().Features.Translate.Target; got != "ja" {
		t.Errorf("target %q", got)
	}
	chooseOption(t, tt, "Translate into", "Automatic (now: Simplified Chinese)")
	if got := a.lib.settings.Get().Features.Translate.Target; got != "" {
		t.Errorf("target %q", got)
	}
	a.savePrompt(hotkey.Translate, "Use British spelling.")
	if p := a.lib.settings.Get().Features.Translate.Prompt; p != "Use British spelling." || a.lib.settings.Get().Features.Transcribe.Prompt != "" {
		t.Errorf("rules %q", p)
	}
	// Ready services: no notices.
	a.navigate("/settings/translate")
	readyModels(a)
	frames(tt)
	if has(tt, "Translate needs an LLM service") {
		t.Error("notice with a ready model")
	}
}

func TestRewritePage(t *testing.T) {
	a, tt := pageTester(t, "/settings/rewrite")
	for _, s := range []string{
		"Rewrite", "Rewrite needs a speech model", "Rewrite needs an LLM service",
		"Rules for Rewrite",
	} {
		if !has(tt, s) {
			t.Errorf("no %q in %q", s, firstTexts(tt))
		}
	}
	if has(tt, "Clean up the instruction") {
		t.Error("legacy controls visible")
	}
	if has(tt, "Input box") {
		t.Error("the input box switch is back: the box is the only Rewrite")
	}
	if has(tt, "Long answers in the card") {
		t.Error("0.1.0's card length setting is back")
	}
	openInstructions(t, a, tt)
}

// TestOverlayWriting: selected-text and speech Translate keep the transcription
// preview until the answer card, a failure waits in the card with Try again,
// and a follow-up records over the card.
func TestOverlayWriting(t *testing.T) {
	a, _, _ := newTestApp(t)
	previewH := layout.PillH
	if a.prefs.Overlay.LiveLines {
		previewH = layout.LiveH
	}
	snap(a, session.Snapshot{ID: "t1", Kind: store.KindTranslate, State: session.Reading})
	if a.ov.mode != ovRecording || !a.ov.projection.view.Pill.Starting || a.hotkeyPhase() != hotkey.Busy {
		t.Errorf("reading %s", a.ov.mode)
	}
	snap(a, session.Snapshot{ID: "t1", Kind: store.KindTranslate, State: session.Composing, Selection: "Hi", Draft: "你"})
	// Selected-text Translate keeps the same preview before and after its
	// first draft arrives.
	if a.ov.mode != ovRecording || a.ov.h != previewH || a.ov.projection.view.Pill.Title != "Translating" || liveLineText(a.sess) != "Hi" {
		t.Errorf("selection %s %dx%d %q text %q", a.ov.mode, a.ov.w, a.ov.h, a.ov.projection.view.Pill.Title, liveLineText(a.sess))
	}
	snap(a, session.Snapshot{ID: "t1", Kind: store.KindTranslate, State: session.Composing, Selection: "Hi", Draft: "你好", Card: true, TargetLanguage: "zh-Hans"})
	if a.ov.mode != ovRecording || a.ov.h != previewH || a.ov.projection.view.Pill.Title != "Translating" {
		t.Errorf("streaming selection left the preview: %s %dx%d %+v", a.ov.mode, a.ov.w, a.ov.h, a.ov.projection.view.Pill)
	}
	// The preview stays put while the draft arrives; the pill line keeps the
	// selection, not the draft.
	if v := a.cardNow(); a.ov.mode != ovRecording || a.answer.open || v.writing || v.text != "" || liveLineText(a.sess) != "Hi" {
		t.Errorf("the draft before the answer card: %s %+v text %q", a.ov.mode, v, liveLineText(a.sess))
	}
	snap(a, session.Snapshot{ID: "t1", Kind: store.KindTranslate, State: session.Done, Selection: "Hi", Result: "你好", Card: true, Delivery: deliver.ReasonCard, TargetLanguage: "zh-Hans"})
	if !a.answer.open || a.answer.input.Selection != "Hi" || a.answer.lang != "zh-Hans" {
		t.Fatalf("card %+v", a.answer)
	}
	// Another language: nothing is set up, so the card says why.
	a.retryAnswer("ja")
	if !a.answer.open || a.answer.msg != "No language model is set up." || a.sess.ID != "t1" {
		t.Errorf("retry blocked %+v", a.answer)
	}
	a.closeAnswer()

	// A failure: the card, no notice.
	snap(a, session.Snapshot{ID: "r1", Kind: store.KindRewrite, State: session.Recording})
	snap(a, session.Snapshot{ID: "r1", Kind: store.KindRewrite, State: session.Failed, Card: true, Raw: "shorter", Selection: "a long text",
		Problem: &session.Problem{Code: session.ProblemLLM, Err: errors.New("503")}})
	if a.ov.mode != ovAnswer || a.answer.problem == nil || a.notice != nil || a.answer.input.Raw != "shorter" {
		t.Fatalf("failure %s %+v %+v", a.ov.mode, a.answer, a.notice)
	}
	tt := cardTester(t, a)
	frames(tt)
	for _, s := range []string{"Close", "Try again", "shorter", "a long text"} {
		if !has(tt, s) {
			t.Errorf("failure card: no %q in %q", s, firstTexts(tt))
		}
	}
	if has(tt, "Insert") {
		t.Error("a failed card offers Insert")
	}
	a.closeAnswer()

	// A Rewrite answer: its title, and the shortcut follows up.
	snap(a, session.Snapshot{ID: "r2", Kind: store.KindRewrite, State: session.Recording})
	snap(a, session.Snapshot{ID: "r2", Kind: store.KindRewrite, State: session.Done, Card: true, Delivery: deliver.ReasonCard, Raw: "write a note",
		Title: "A note", Result: "Long note."})
	if len(a.answer.turns) != 1 || a.answer.turns[0].Answer != (compose.Answer{Title: "A note", Content: "Long note."}) {
		t.Fatalf("turns %+v", a.answer.turns)
	}
	frames(tt)
	for _, s := range []string{"Long note.", "Ask about this", "Insert", "Copy", "Close"} {
		if !has(tt, s) {
			t.Errorf("answer card: no %q in %q", s, firstTexts(tt))
		}
	}
	// The follow-up of a card whose app is set up runs as a Rewrite with the turns.
	// It records in the card, a conversation (Voxt's).
	a.followUp = "r2"
	snap(a, session.Snapshot{ID: "r3", Kind: store.KindRewrite, State: session.Recording})
	if v := a.cachedCard(); a.ov.mode != ovAnswer || !a.answer.open || !v.Conversation || !v.Recording || !v.CanStop {
		t.Errorf("follow-up recording %s %+v", a.ov.mode, v)
	}
	snap(a, session.Snapshot{ID: "r3", Kind: store.KindRewrite, State: session.Done, Card: true, Delivery: deliver.ReasonCard, Raw: "shorter", Title: "Note", Result: "Note."})
	if a.answer.id != "r3" || len(a.answer.turns) != 2 || a.answer.turns[1].Instruction != "shorter" || a.followUp != "" {
		t.Errorf("after the follow-up %+v", a.answer)
	}
	// Without a model the shortcut on the card says so, and the card stays.
	a.hotkeyFired(proto.HotkeyEventParams{Binding: hotkey.ID(hotkey.Rewrite, 0), Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap})
	if !a.answer.open || a.notice == nil || a.followUp != "" {
		t.Errorf("blocked follow-up: card %v notice %+v", a.answer.open, a.notice)
	}
}

func TestSessionBlocker(t *testing.T) {
	a, _, _ := newTestApp(t)
	for _, k := range []store.Kind{store.KindTranscribe, store.KindTranslate, store.KindRewrite} {
		if n := a.sessionBlocker(k); n == nil {
			t.Errorf("%s: no blocker with nothing set up", k)
		}
	}
	a.local = withChat(&fakeLocal{}, &fakeChat{})
	if n := a.sessionBlocker(store.KindTranslate); n != nil {
		t.Errorf("translate needs no speech model: %+v", n)
	}
	if n := a.sessionBlocker(store.KindRewrite); n == nil || n.text != "No speech model is installed." {
		t.Errorf("rewrite: %+v", n)
	}
	readyModels(a)
	for _, k := range []store.Kind{store.KindTranscribe, store.KindTranslate, store.KindRewrite} {
		if n := a.sessionBlocker(k); n != nil {
			t.Errorf("%s: %+v", k, n)
		}
	}
}

// The Tasks settings page defaults to asking. TestTasksPageAsksFirst exercises switching presets.
func TestTasksAskSwitch(t *testing.T) {
	a, tt := pageTester(t, tasksSettingsPath)
	if a.prefs.Features.TaskPermission != settings.TaskAutomatic || !has(tt, "Ask before changes") {
		t.Fatal("missing safe default")
	}
}

func checkTaskPresets(t *testing.T, a *app, tt *ui.Tester) {
	for i, key := range []ui.Key{ui.KeyDown, ui.KeyUp} {
		if err := tt.ClickControl("Task permissions"); err != nil {
			t.Fatal(err)
		}
		frames(tt)
		tt.Key(0, key)
		frames(tt)
		tt.Key(0, ui.KeyEnter)
		frames(tt)
		if i == 0 && a.prefs.Features.TaskPermission != settings.TaskCritical {
			t.Fatal("critical preset was not saved")
		}
	}
}

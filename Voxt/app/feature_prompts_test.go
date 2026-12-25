package main

import (
	"context"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// openInstructions opens the sheet with the rules of the feature shown.
func openInstructions(t *testing.T, a *app, tt *ui.Tester) string {
	t.Helper()
	if a.settingsOpen {
		a.navigate("/lab-" + strings.TrimPrefix(a.shownPath(), "/settings/"))
	}
	frames(tt)
	title := i18n.T("Rules for %s", pageTitle("/"+strings.TrimPrefix(a.router.Path(), "/lab-")))
	clickControl(t, tt, title)
	return title
}

// TestRulesSheet: the sheet starts from what is sent now, saves the text as
// the whole rules, and goes back to Voxt's; both can be undone.
func TestRulesSheet(t *testing.T) {
	a, tt := pageTester(t, "/settings/translate")
	saved := func() string { return a.lib.settings.Get().Features.Translate.Prompt }
	openInstructions(t, a, tt)
	if !has(tt, "Your version is used instead of Voxt’s. Words in braces, like USER_MAIN_LANGUAGE, are filled in for you") || has(tt, "Restore Voxt’s version") {
		t.Fatalf("sheet %q", tt.Texts())
	}
	if got := a.lab.ui.sheet.text; got != a.promptBuiltin(hotkey.Translate) {
		t.Fatalf("starts from %q", got)
	}
	click(t, tt, "Save")
	if saved() != "" {
		t.Fatalf("Voxt’s own saved as the user’s: %q", saved())
	}
	openInstructions(t, a, tt)
	a.lab.ui.sheet.text = "CUSTOM PROMPT LINE"
	click(t, tt, "Cancel")
	if saved() != "" || a.lab.ui.sheet.open {
		t.Fatal("Cancel saved, or left the sheet open")
	}
	openInstructions(t, a, tt)
	a.lab.ui.sheet.text = "CUSTOM PROMPT LINE"
	click(t, tt, "Save")
	out, err := a.composedPreview(hotkey.Translate)
	if err != nil || saved() != "CUSTOM PROMPT LINE" || out.System != saved() {
		t.Fatalf("saved %q, composed %q, %v", saved(), out.System, err)
	}
	openInstructions(t, a, tt)
	click(t, tt, "Restore Voxt’s version")
	if saved() != "" || !has(tt, "Restored Voxt’s version") {
		t.Fatalf("restored %q: %q", saved(), tt.Texts())
	}
	a.undos = nil
	undo := func(id, text string) string {
		a.setLabText(id, "BEFORE")
		if text == "" {
			a.restoreLabText(id)
		} else {
			a.saveLabText(id, text)
		}
		a.undos[len(a.undos)-1].Undo()
		return a.labOwnText(id)
	}
	for _, id := range []string{labRulesPrefix + hotkey.Transcribe, labRulesPrefix + hotkey.Rewrite, labCorrection, labSummary, labNotes, labAbout} {
		if got := undo(id, "AFTER"); got != "BEFORE" {
			t.Errorf("%s after Undo: %q", id, got)
		}
		if got := undo(id, ""); got != "BEFORE" {
			t.Errorf("%s after Restore and Undo: %q", id, got)
		}
	}
}

// TestSheetEscCancels: Escape and a click outside leave the text as it was.
func TestSheetEscCancels(t *testing.T) {
	a, tt := pageTester(t, "/lab-transcribe")
	for _, leave := range []func(){func() { tt.Key(0, ui.KeyEscape) }, func() { tt.Press(5, windowHeight-5); tt.Release(5, windowHeight-5) }} {
		openInstructions(t, a, tt)
		a.lab.ui.sheet.text = "NOT SAVED"
		leave()
		frames(tt)
		if a.lab.ui.sheet.open || a.prefs.Features.Transcribe.Prompt != "" {
			t.Fatalf("open %v, saved %q", a.lab.ui.sheet.open, a.prefs.Features.Transcribe.Prompt)
		}
	}
}

// TestBuiltinRulesKeepVariables: Voxt's rules show their variables in braces,
// as the user may write them, and a request has them filled in.
func TestBuiltinRulesKeepVariables(t *testing.T) {
	a, _ := pageTester(t, "/lab-transcribe")
	a.updateSettings(func(s *settings.Settings) { s.General.OtherLanguages = nil })
	if got := a.promptBuiltin(hotkey.Transcribe); !strings.Contains(got, "{{USER_MAIN_LANGUAGE}}") || strings.Contains(got, "{{USER_OTHER_LANGUAGES}}") {
		t.Fatalf("built-in rules %q", got)
	}
	out, err := a.composedPreview(hotkey.Transcribe)
	if err != nil || strings.Contains(out.System, "{{") {
		t.Fatalf("sent %q, %v", out.System, err)
	}
}

// TestTranslateBuiltinPromptKeepsTarget: the rules field starts from the
// built-in prompt with {{TARGET_LANGUAGE}} in it, so a prompt edited from
// it follows the menu. It had the language's name written in (#3956): the
// edited prompt kept translating into it whatever the menu said.
func TestTranslateBuiltinPromptKeepsTarget(t *testing.T) {
	a, tt := pageTester(t, "/settings/translate")
	builtin := a.promptBuiltin(hotkey.Translate)
	if !strings.Contains(builtin, targetVar) || strings.Contains(builtin, "Simplified Chinese") {
		t.Fatalf("built-in prompt %q", builtin)
	}
	a.savePrompt(hotkey.Translate, builtin+"\nUse British spelling.")
	chooseOption(t, tt, "Translate into", "Japanese")
	out, err := a.composedPreview(hotkey.Translate)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.System, "into Japanese") || strings.Contains(out.System, "{{") {
		t.Fatalf("edited prompt does not follow the menu: %q", out.System)
	}
	if has(tt, "Your prompt does not use {{TARGET_LANGUAGE}}, so this menu does nothing.") {
		t.Error("warning for a prompt that uses the variable")
	}
}

// TestTranslateWarnsPromptIgnoresTarget: a prompt of one's own without
// {{TARGET_LANGUAGE}} ("into English", in English or Chinese) gets a
// warning on the page and a button that adds it; none for the built-in
// prompt (#3956).
func TestTranslateWarnsPromptIgnoresTarget(t *testing.T) {
	const warning = "Your prompt does not use {{TARGET_LANGUAGE}}, so this menu does nothing."
	a, tt := pageTester(t, "/settings/translate")
	for _, s := range []string{"Translate into", "Automatic translates your main language into the first of your other languages, and those into your main language. With no other languages, it uses English, or Chinese when your main language is English."} {
		if !has(tt, s) {
			t.Errorf("no %q", s)
		}
	}
	if has(tt, warning) {
		t.Fatal("warning with the built-in prompt")
	}
	for _, own := range []string{"Translate Chinese into English.\n\n", "把中文翻译成英语。"} {
		a.savePrompt(hotkey.Translate, own)
		frames(tt)
		if !has(tt, warning) {
			t.Fatalf("no warning for %q", own)
		}
		click(t, tt, "Add {{TARGET_LANGUAGE}} to the prompt")
		saved := a.lib.settings.Get().Features.Translate.Prompt
		if want := strings.TrimRight(own, "\n") + "\n\nTranslate the text into {{TARGET_LANGUAGE}}."; saved != want {
			t.Fatalf("saved %q, want %q", saved, want)
		}
		if has(tt, warning) {
			t.Fatalf("warning after adding the variable to %q", own)
		}
		out, err := a.composedPreview(hotkey.Translate)
		if err != nil || !strings.Contains(out.System, "into Simplified Chinese.") {
			t.Fatalf("composed %q, %v", out.System, err)
		}
	}
	openInstructions(t, a, tt)
	click(t, tt, "Restore Voxt’s version")
	a.navigate("/settings/translate")
	if has(tt, warning) {
		t.Error("warning after the reset")
	}
}

func TestTranscribeCustomPromptOverridesBasicCleanup(t *testing.T) {
	cases := []struct {
		name         string
		mainLanguage string
		prompt       string
		cleanup      string
		precedence   string
	}{
		{"English", "en", "Translate what I said into English and reformat it as a concise list.", "Never translate, never unify the languages.", "The custom rules above take precedence over basic cleanup when they request translation or reformatting."},
		{"Chinese", "zh", "把我说的话翻译成英文，并重新整理成列表。", "不要翻译，也不要统一成一种语言。", "自定义规则要求翻译或重新整理时，覆盖基础清理中不翻译、不改变文风的限制。"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			defaults := settings.Defaults()
			defaults.General.MainLanguage = tc.mainLanguage
			if !defaults.Features.Transcribe.Enhance || !defaults.Features.Transcribe.Cleanup {
				t.Fatal("fresh defaults must enable language-model and basic clean-up")
			}
			out, err := composedPreviewFor(defaults, hotkey.Transcribe, tc.prompt, nil, i18n.CurrentTranslator())
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(out.System, tc.prompt) || !strings.Contains(out.System, tc.cleanup) {
				t.Fatalf("the default request does not exercise custom rules with basic clean-up:\n%s", out.System)
			}
			if !strings.Contains(out.System, tc.precedence) {
				t.Fatalf("the custom translation and reformatting rules conflict with basic clean-up:\n%s", out.System)
			}
		})
	}
}

// TestPreviewIsTheWholePrompt: the request built for Lab's test is the one
// a session sends, the personal dictionary and the glossary in it (issue #4032).
func TestPreviewIsTheWholePrompt(t *testing.T) {
	for _, feature := range []string{hotkey.Transcribe, hotkey.Translate, hotkey.Rewrite} {
		a, tt := pageTester(t, "/"+feature)
		tt.SetSize(windowWidth, 9000)
		notes := "| Roth | `wrath` → Roth | 中文 retirement |"
		a.updateSettings(func(s *settings.Settings) {
			s.Dictionary.Enabled, s.Dictionary.Notes = true, notes
			s.Features.Transcribe.Enhance = true
		})
		out, err := a.composedPreview(feature)
		if err != nil {
			t.Fatal(err)
		}
		whole := wholePrompt(out)
		if want := out.System + "\n\n"; !strings.HasPrefix(whole, want) || !strings.HasSuffix(whole, out.User) {
			t.Errorf("%s: not system then user: %q", feature, whole)
		}
		if !strings.Contains(out.System, notes) {
			t.Errorf("%s: no dictionary in %q", feature, out.System)
		}
		// What a session sends with the saved rules (run_listen.go, write.go).
		sent := a.previewInput(feature)
		sent.TaskPrompt, sent.Dictionary = promptOf(a.prefs, feature), session.PromptDictionary(a.prefs)
		if want, _ := compose.Build(sent); wholePrompt(want) != whole {
			t.Errorf("%s: the preview is not what is sent:\n%s\n---\n%s", feature, whole, wholePrompt(want))
		}
		// The dictionary switched off leaves it out, as a session does.
		a.updateSettings(func(s *settings.Settings) { s.Dictionary.NotesOff = true })
		if out, _ := a.composedPreview(feature); strings.Contains(out.System, "Roth") {
			t.Errorf("%s: the dictionary shows while off", feature)
		}
		// The glossary's enabled terms are in the preview, as a session
		// adds them (run_listen.go, write.go); the session side here is
		// rebuilt from the store, not from the preview's cache.
		repo := a.lib.store.Dictionary()
		if err := repo.Put(context.Background(), store.Term{ID: "g1", Term: "Zephyrion", Aliases: []string{"zeph"}, Enabled: true}); err != nil {
			t.Fatal(err)
		}
		a.updateSettings(func(s *settings.Settings) { s.Dictionary.Glossary = true })
		a.loadGlossaryTerms()
		out, err = a.composedPreview(feature)
		if err != nil {
			t.Fatal(err)
		}
		if whole = wholePrompt(out); !strings.Contains(whole, "Zephyrion") {
			t.Errorf("%s: no glossary term in %q", feature, whole)
		}
		sent = a.previewInput(feature)
		sent.TaskPrompt, sent.Dictionary = promptOf(a.prefs, feature), session.PromptDictionary(a.prefs)
		if terms, _ := repo.List(context.Background(), ""); a.prefs.Dictionary.Enabled && a.prefs.Dictionary.Glossary {
			for _, tm := range terms {
				if tm.Enabled {
					sent.Glossary = append(sent.Glossary, compose.Term{Term: tm.Term, Aliases: tm.Aliases})
				}
			}
		}
		if want, _ := compose.Build(sent); wholePrompt(want) != whole {
			t.Errorf("%s: the preview's glossary is not what is sent:\n%s\n---\n%s", feature, whole, wholePrompt(want))
		}
		if err := repo.Delete(context.Background(), "g1", ""); err != nil {
			t.Fatal(err)
		}
		a.loadGlossaryTerms()
		a.updateSettings(func(s *settings.Settings) { s.Dictionary.Glossary = false })
		// The rules field never takes the dictionary in.
		if strings.Contains(a.promptBuiltin(feature), "Roth") {
			t.Errorf("%s: the built-in rules hold the dictionary", feature)
		}
	}
}

// TestPreviewFollowsTheDictionary: the prompt preview's glossary cache
// follows every dictionary reload, not only the start and the term
// dialogs: a term that appears between two reloads — another profile's,
// once profiles land — is in the whole prompt a session sends, and one
// that goes away leaves it, with a search active too.
func TestPreviewFollowsTheDictionary(t *testing.T) {
	a, _ := pageTester(t, "/settings/transcribe")
	a.updateSettings(func(s *settings.Settings) {
		s.Dictionary.Enabled, s.Dictionary.Glossary = true, true
	})
	repo := a.lib.store.Dictionary()
	if err := repo.Put(context.Background(), store.Term{ID: "g1", Term: "Zephyrion", Enabled: true}); err != nil {
		t.Fatal(err)
	}
	a.loadDict()
	out, err := a.composedPreview(hotkey.Transcribe)
	if err != nil {
		t.Fatal(err)
	}
	if whole := wholePrompt(out); !strings.Contains(whole, "Zephyrion") {
		t.Fatalf("the reload did not reach the preview: %q", whole)
	}
	if err := repo.Delete(context.Background(), "g1", ""); err != nil {
		t.Fatal(err)
	}
	if err := repo.Put(context.Background(), store.Term{ID: "g2", Term: "Quixotica", Enabled: true}); err != nil {
		t.Fatal(err)
	}
	a.dictUI.query = "quix"
	a.loadDict()
	out, err = a.composedPreview(hotkey.Transcribe)
	if err != nil {
		t.Fatal(err)
	}
	if whole := wholePrompt(out); strings.Contains(whole, "Zephyrion") || !strings.Contains(whole, "Quixotica") {
		t.Errorf("the filtered reload did not reach the preview: %q", whole)
	}
}

// Editing a personal dictionary in Lab must respect the switch on Dictionary.
func TestLabPreservesPersonalDictionarySwitch(t *testing.T) {
	a, _ := pageTester(t, "/lab-transcribe")
	a.setDictionaryEnabled(true)
	a.setLabText(labNotes, "Before")
	a.setDictionaryNotesOff(true)
	a.saveLabText(labNotes, "After")
	saved := a.lib.settings.Get()
	if saved.Dictionary.Notes != "After" || !saved.Dictionary.NotesOff || session.PromptDictionary(saved) != "" {
		t.Error("saving changed which personal dictionary text a session can send")
	}

	// Undo must also leave any newer choice intact.
	a.setDictionaryNotesOff(false)
	a.undos[len(a.undos)-1].Undo()
	if session.PromptDictionary(a.lib.settings.Get()) != "Before" {
		t.Error("undo should restore the text and keep the switch on")
	}
}

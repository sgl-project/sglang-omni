package main

import (
	"context"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestLLMDebugRuns: the debug page sends Transcribe's request for typed
// text with the prompt as edited there, shows the answer and the
// messages sent, and saves nothing until the prompt is used.
func TestLLMDebugRuns(t *testing.T) {
	srv, requests := mockOpenAI(t, "Hello there.")
	useKeys(t, &memKeys{m: map[string]string{"llm." + llm.Custom: "sk-mock-123"}})
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400) // note (luojiaxuan): tall enough to keep Run on screen where text measures taller (Linux CI)
	a.updateSettings(func(s *settings.Settings) {
		s.Providers.LLM = []settings.Provider{{ID: llm.Custom, Endpoint: srv.URL + "/v1", Model: "mock-model"}}
	})
	a.readUnreadKeys()
	a.navigate(llmDebugPath)
	frames(tt)
	a.llmDbg.prompt = "Fix the punctuation. NO-OTHER-RULES"
	a.llmDbg.input = "um hello there"
	frames(tt)
	click(t, tt, "Run")
	frames(tt)
	got := requests()
	if len(got) != 1 || !strings.Contains(got[0], "NO-OTHER-RULES") || !strings.Contains(got[0], "um hello there") {
		t.Fatalf("requests %q, result %+v", got, a.llmDbg.res)
	}
	if !has(tt, "Hello there.") || !has(tt, "Messages sent") || !has(tt, "system") {
		t.Fatalf("page %q", tt.Texts())
	}
	if a.prefs.Features.Transcribe.Prompt != "" {
		t.Fatal("saved before Use this prompt")
	}
	click(t, tt, "Use this prompt")
	frames(tt)
	if a.prefs.Features.Transcribe.Prompt != "Fix the punctuation. NO-OTHER-RULES" {
		t.Errorf("saved %q", a.prefs.Features.Transcribe.Prompt)
	}
}

// TestLLMDebugPromptGrows: the debug page's prompt field is as high as
// its text, however long, under the page's one scroll bar, as Your rules
// on a feature's page; it was 160 high with a scroll bar of its own
// inside the scrolling page (11-09: a 25 000-character prompt). The page
// says the prompt is the feature's Your rules.
func TestLLMDebugPromptGrows(t *testing.T) {
	srv, _ := mockOpenAI(t, "Hello there.")
	useKeys(t, &memKeys{m: map[string]string{"llm." + llm.Custom: "sk-mock-123"}})
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 9000) // room for the whole field
	a.updateSettings(func(s *settings.Settings) {
		s.Providers.LLM = []settings.Provider{{ID: llm.Custom, Endpoint: srv.URL + "/v1", Model: "mock-model"}}
	})
	a.readUnreadKeys()
	a.navigate(llmDebugPath)
	frames(tt)
	a.llmDbg.prompt = "x"
	frames(tt)
	short, ok := tt.Find("System prompt")
	a.llmDbg.prompt = strings.Repeat("Keep product names in English.\n", 200)
	frames(tt)
	long, _ := tt.Find("System prompt")
	if line := short.H / llmDebugPromptLines; !ok || long.H < 150*line {
		t.Errorf("a 200-line prompt's field is %.0f high: %.0f lines", long.H, long.H/line)
	}
}

// TestLLMDebugButtonsFit: the debug page's Open Language models is a
// button on the left, under the page's caption; it filled the column, its
// label centred, and did not look clickable (#3644).
func TestLLMDebugButtonsFit(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	for _, c := range []struct{ path, caption, label string }{
		{llmDebugPath, "Try a prompt on your own text. Nothing is saved until you click Use this prompt.", "Open Models"},
	} {
		a.navigate(c.path)
		frames(tt)
		cap, ok1 := tt.Find(c.caption)
		r, ok2 := tt.Find(c.label)
		if !ok1 || !ok2 || r.X-cap.X > 32 || r.W > cap.W/2 {
			t.Errorf("%s: %q at %+v, the caption at %+v", c.path, c.label, r, cap)
		}
	}
}

// TestLLMDebugCloses: Esc or × leaves the debug page for Language
// models; it had neither, so with no model set up its only way out was
// Open Language models (#3781). Esc in an open menu closes only the menu.
func TestLLMDebugPresetUsesItsSavedPrompt(t *testing.T) {
	useKeys(t, &memKeys{m: map[string]string{"llm." + llm.Custom: "sk-mock-123"}})
	a, _, _ := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) {
		s.Providers.LLM = []settings.Provider{{ID: llm.Custom, Endpoint: "http://localhost/v1", Model: "mock-model"}}
		s.Features.Transcribe.Prompt = "Transcribe saved"
		s.Features.Rewrite.Prompt = "Rewrite saved"
	})
	a.readUnreadKeys()
	a.navigate(llmDebugPath)
	model := a.llmDebugModel()
	if model.SavedPrompt != "Transcribe saved" || model.Edited {
		t.Fatalf("initial prompt %q, edited %v", model.SavedPrompt, model.Edited)
	}
	a.llmDbg.preset = "Rewrite"
	model = a.llmDebugModel()
	if model.SavedPrompt != "Rewrite saved" || model.PromptLabel != "System prompt" || !model.Instruction || model.Edited || a.llmDbg.prompt != "Rewrite saved" {
		t.Fatalf("rewrite state %+v, local prompt %q", model, a.llmDbg.prompt)
	}
	if len(model.PresetStates) != 3 || model.PresetStates[0].SavedPrompt != "Transcribe saved" || model.PresetStates[2].SavedPrompt != "Rewrite saved" {
		t.Fatalf("preset prompts %+v", model.PresetStates)
	}
}

// Returning to the debug page reloads a changed group prompt unless the user has a draft.
func TestLLMDebugReloadsUneditedGroupPrompt(t *testing.T) {
	srv, requests := mockOpenAI(t, "Hello there.")
	useKeys(t, &memKeys{m: map[string]string{"llm." + llm.Custom: "sk-mock-123"}})
	a, _, tt := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) {
		s.Providers.LLM = []settings.Provider{{ID: llm.Custom, Endpoint: srv.URL + "/v1", Model: "mock-model"}}
	})
	a.readUnreadKeys()
	setPrompt := func(prompt string) {
		t.Helper()
		data := []byte(`{"version":1,"groups":[{"id":"g-chat","name":"Chat","enabled":true,"prompt":"` + prompt + `","features":{"transcribe":true,"translate":false,"rewrite":true}}]}`)
		if _, err := a.setRulesForCommand(context.Background(), data, false); err != nil {
			t.Fatal(err)
		}
	}
	setPrompt("Old prompt")
	a.navigate(llmDebugPath)
	a.llmDbg.preset = "App rules: Chat"
	frames(tt)
	model := a.llmDebugModel()
	if a.llmDbg.prompt != "Old prompt" || model.SavedPrompt != "Old prompt" || model.Edited {
		t.Fatalf("initial state %+v, local prompt %q", model, a.llmDbg.prompt)
	}

	a.navigate("/home")
	frames(tt)
	setPrompt("New prompt")
	a.navigate(llmDebugPath)
	frames(tt)
	model = a.llmDebugModel()
	if a.llmDbg.prompt != "New prompt" || model.SavedPrompt != "New prompt" || model.Edited {
		t.Fatalf("reloaded state %+v, local prompt %q", model, a.llmDbg.prompt)
	}
	a.llmDbg.input = "hello"
	a.runRemoteDebug()
	frames(tt)
	got := requests()
	if len(got) != 1 || !strings.Contains(got[0], "New prompt") || strings.Contains(got[0], "Old prompt") {
		t.Fatalf("requests %q, result %+v", got, a.llmDbg.res)
	}
	a.useRemoteDebugPrompt()
	frames(tt)
	if page, stored := a.aeRules.Groups[0].Prompt, storedRules(t, a).Groups[0].Prompt; page != "New prompt" || stored != "New prompt" {
		t.Fatalf("after Use this prompt: page %q, stored %q", page, stored)
	}

	a.llmDbg.prompt = "User draft"
	frames(tt)
	if !a.llmDebugModel().Edited {
		t.Fatal("draft not marked edited")
	}
	a.navigate("/home")
	frames(tt)
	setPrompt("Newest prompt")
	a.navigate(llmDebugPath)
	frames(tt)
	model = a.llmDebugModel()
	if a.llmDbg.prompt != "User draft" || model.SavedPrompt != "Newest prompt" || !model.Edited {
		t.Fatalf("draft state %+v, local prompt %q", model, a.llmDbg.prompt)
	}
}

// LLM Debug tracks group drafts and save targets by stable group ID across CLI
// renames, replacements under the same name, removals, and duplicate names.
func TestLLMDebugTracksGroupDraftByID(t *testing.T) {
	newDebugApp := func(t *testing.T) (*app, func() []string, *ui.Tester, func(raw string)) {
		t.Helper()
		srv, requests := mockOpenAI(t, "Hello there.")
		useKeys(t, &memKeys{m: map[string]string{"llm." + llm.Custom: "sk-mock-123"}})
		a, _, tt := newTestApp(t)
		tt.SetSize(windowWidth, 2400)
		a.updateSettings(func(s *settings.Settings) {
			s.Providers.LLM = []settings.Provider{{ID: llm.Custom, Endpoint: srv.URL + "/v1", Model: "mock-model"}}
		})
		a.readUnreadKeys()
		setJSON := func(raw string) {
			t.Helper()
			if _, err := a.setRulesForCommand(context.Background(), []byte(raw), false); err != nil {
				t.Fatal(err)
			}
		}
		return a, requests, tt, setJSON
	}

	t.Run("renaming same ID preserves draft and saves to renamed group", func(t *testing.T) {
		a, requests, tt, setJSON := newDebugApp(t)
		setJSON(`{"version":1,"groups":[{"id":"g-chat","name":"Chat","enabled":true,"prompt":"Old prompt","features":{"transcribe":true,"translate":false,"rewrite":true}}]}`)
		a.navigate(llmDebugPath)
		a.llmDbg.preset = "App rules: Chat"
		frames(tt)

		a.llmDbg.prompt = "Draft survives rename"
		frames(tt)
		a.navigate("/home")
		frames(tt)

		setJSON(`{"version":1,"groups":[{"id":"g-chat","name":"Team Chat","enabled":true,"prompt":"CLI prompt","features":{"transcribe":true,"translate":false,"rewrite":true}}]}`)
		a.navigate(llmDebugPath)
		frames(tt)

		model := a.llmDebugModel()
		if model.TargetRemoved || a.llmDbg.preset != "App rules: Team Chat" || a.llmDbg.prompt != "Draft survives rename" || model.SavedPrompt != "CLI prompt" || !model.Edited {
			t.Fatalf("after rename: model=%+v preset=%q prompt=%q", model, a.llmDbg.preset, a.llmDbg.prompt)
		}
		a.llmDbg.input = "hello"
		a.runRemoteDebug()
		frames(tt)
		got := requests()
		if len(got) != 1 || !strings.Contains(got[0], "Draft survives rename") || !strings.Contains(got[0], "Team Chat") {
			t.Fatalf("requests %q, result %+v", got, a.llmDbg.res)
		}
		a.useRemoteDebugPrompt()
		frames(tt)
		if page, stored := a.aeRules.Groups[0].Prompt, storedRules(t, a).Groups[0].Prompt; page != "Draft survives rename" || stored != "Draft survives rename" {
			t.Fatalf("after Use this prompt: page %q, stored %q", page, stored)
		}
		if a.llmDebugModel().Edited {
			t.Fatal("still marked edited after saving to renamed group")
		}

		// An unedited prompt follows a same-ID rename and reloads the new saved prompt.
		a.navigate("/home")
		frames(tt)
		setJSON(`{"version":1,"groups":[{"id":"g-chat","name":"Renamed Again","enabled":true,"prompt":"Fresh prompt","features":{"transcribe":true,"translate":false,"rewrite":true}}]}`)
		a.navigate(llmDebugPath)
		frames(tt)
		model = a.llmDebugModel()
		if model.TargetRemoved || a.llmDbg.preset != "App rules: Renamed Again" || a.llmDbg.prompt != "Fresh prompt" || model.SavedPrompt != "Fresh prompt" || model.Edited {
			t.Fatalf("after unedited rename: model=%+v preset=%q prompt=%q", model, a.llmDbg.preset, a.llmDbg.prompt)
		}
	})

	t.Run("replacing with new ID under same name keeps draft recoverable without binding to namesake", func(t *testing.T) {
		a, requests, tt, setJSON := newDebugApp(t)
		setJSON(`{"version":1,"groups":[{"id":"g-old","name":"Chat","enabled":true,"prompt":"Old prompt","features":{"transcribe":true,"translate":false,"rewrite":true}}]}`)
		a.navigate(llmDebugPath)
		a.llmDbg.preset = "App rules: Chat"
		frames(tt)

		a.llmDbg.prompt = "Old group draft"
		frames(tt)
		a.navigate("/home")
		frames(tt)

		setJSON(`{"version":1,"groups":[{"id":"g-new","name":"Chat","enabled":true,"prompt":"New group prompt","features":{"transcribe":true,"translate":false,"rewrite":true}}]}`)
		a.navigate(llmDebugPath)
		frames(tt)

		model := a.llmDebugModel()
		if !model.TargetRemoved || a.llmDbg.prompt != "Old group draft" || a.llmDbg.preset != "App rules: Chat (removed)" {
			t.Fatalf("after replacement: model=%+v preset=%q prompt=%q", model, a.llmDbg.preset, a.llmDbg.prompt)
		}
		if !has(tt, "This rule was removed. Copy your draft or choose another request.") {
			t.Fatalf("missing removed-rule notice: %q", tt.Texts())
		}

		// Calling Use this prompt directly (or via UI) must never overwrite the namesake group.
		a.useRemoteDebugPrompt()
		frames(tt)
		if page, stored := a.aeRules.Groups[0].Prompt, storedRules(t, a).Groups[0].Prompt; page != "New group prompt" || stored != "New group prompt" {
			t.Fatalf("namesake group was overwritten: page=%q stored=%q", page, stored)
		}
		if a.llmDbg.prompt != "Old group draft" {
			t.Fatalf("removed draft lost after blocked save: %q", a.llmDbg.prompt)
		}

		// The user can still test-run the detached draft.
		a.llmDbg.input = "hello"
		a.runRemoteDebug()
		frames(tt)
		got := requests()
		if len(got) != 1 || !strings.Contains(got[0], "Old group draft") || !strings.Contains(got[0], "Chat") {
			t.Fatalf("detached draft run requests %q, result %+v", got, a.llmDbg.res)
		}

		// Explicitly selecting the new namesake group loads its own saved prompt and targets g-new.
		a.llmDbg.preset = "App rules: Chat"
		frames(tt)
		model = a.llmDebugModel()
		if model.TargetRemoved || a.llmDbg.prompt != "New group prompt" || model.SavedPrompt != "New group prompt" || model.Edited {
			t.Fatalf("after selecting namesake: model=%+v preset=%q prompt=%q", model, a.llmDbg.preset, a.llmDbg.prompt)
		}
		a.llmDbg.prompt = "Intentional edit for g-new"
		frames(tt)
		a.useRemoteDebugPrompt()
		frames(tt)
		if page, stored := a.aeRules.Groups[0].Prompt, storedRules(t, a).Groups[0].Prompt; page != "Intentional edit for g-new" || stored != "Intentional edit for g-new" {
			t.Fatalf("after intentional save to g-new: page=%q stored=%q", page, stored)
		}
	})

	t.Run("same-frame useRemoteDebugPrompt refuses to save into namesake replacement", func(t *testing.T) {
		a, _, tt, setJSON := newDebugApp(t)
		setJSON(`{"version":1,"groups":[{"id":"g-old","name":"Chat","enabled":true,"prompt":"Old prompt","features":{"transcribe":true,"translate":false,"rewrite":true}}]}`)
		a.navigate(llmDebugPath)
		a.llmDbg.preset = "App rules: Chat"
		frames(tt)
		a.llmDbg.prompt = "Unsaved old draft"
		frames(tt)

		// CLI replaces g-old with a namesake g-new before the next frame renders.
		setJSON(`{"version":1,"groups":[{"id":"g-new","name":"Chat","enabled":true,"prompt":"Fresh namesake prompt","features":{"transcribe":true,"translate":false,"rewrite":true}}]}`)
		a.useRemoteDebugPrompt()
		frames(tt)

		if page, stored := a.aeRules.Groups[0].Prompt, storedRules(t, a).Groups[0].Prompt; page != "Fresh namesake prompt" || stored != "Fresh namesake prompt" {
			t.Fatalf("same-frame save overwrote namesake: page=%q stored=%q", page, stored)
		}
		if a.llmDbg.prompt != "Unsaved old draft" || !a.llmDebugModel().TargetRemoved {
			t.Fatalf("draft not kept detached: prompt=%q model=%+v", a.llmDbg.prompt, a.llmDebugModel())
		}
	})

	t.Run("removed group draft stays recoverable and rebinds if same ID returns", func(t *testing.T) {
		a, _, tt, setJSON := newDebugApp(t)
		setJSON(`{"version":1,"groups":[{"id":"g-chat","name":"Chat","enabled":true,"prompt":"Old prompt","features":{"transcribe":true,"translate":false,"rewrite":true}}]}`)
		a.navigate(llmDebugPath)
		a.llmDbg.preset = "App rules: Chat"
		frames(tt)
		a.llmDbg.prompt = "Keep me safe"
		frames(tt)

		a.navigate("/home")
		frames(tt)
		setJSON(`{"version":1,"groups":[]}`)
		a.navigate(llmDebugPath)
		frames(tt)
		model := a.llmDebugModel()
		if !model.TargetRemoved || a.llmDbg.prompt != "Keep me safe" {
			t.Fatalf("removed group dropped draft: model=%+v prompt=%q", model, a.llmDbg.prompt)
		}

		// Restoring the same ID reattaches the draft cleanly.
		a.navigate("/home")
		frames(tt)
		setJSON(`{"version":1,"groups":[{"id":"g-chat","name":"Chat Restored","enabled":true,"prompt":"Restored prompt","features":{"transcribe":true,"translate":false,"rewrite":true}}]}`)
		a.navigate(llmDebugPath)
		frames(tt)
		model = a.llmDebugModel()
		if model.TargetRemoved || a.llmDbg.preset != "App rules: Chat Restored" || a.llmDbg.prompt != "Keep me safe" || model.SavedPrompt != "Restored prompt" {
			t.Fatalf("restored group did not reattach draft: model=%+v preset=%q prompt=%q", model, a.llmDbg.preset, a.llmDbg.prompt)
		}
		a.useRemoteDebugPrompt()
		frames(tt)
		if got := storedRules(t, a).Groups[0].Prompt; got != "Keep me safe" {
			t.Fatalf("saved restored draft = %q", got)
		}
	})

	t.Run("unedited removed group does not bind to namesake", func(t *testing.T) {
		a, _, tt, setJSON := newDebugApp(t)
		setJSON(`{"version":1,"groups":[{"id":"g-old","name":"Chat","enabled":true,"prompt":"Old prompt","features":{"transcribe":true,"translate":false,"rewrite":true}}]}`)
		a.navigate(llmDebugPath)
		a.llmDbg.preset = "App rules: Chat"
		frames(tt)

		a.navigate("/home")
		frames(tt)
		setJSON(`{"version":1,"groups":[{"id":"g-new","name":"Chat","enabled":true,"prompt":"New group prompt","features":{"transcribe":true,"translate":false,"rewrite":true}}]}`)
		a.navigate(llmDebugPath)
		frames(tt)

		model := a.llmDebugModel()
		if model.TargetRemoved || a.llmDbg.preset != "Transcribe" || a.llmDbg.prompt == "Old prompt" {
			t.Fatalf("unedited removed group bound unexpectedly: model=%+v preset=%q prompt=%q", model, a.llmDbg.preset, a.llmDbg.prompt)
		}
	})

	t.Run("duplicate live group names stay distinct by ID", func(t *testing.T) {
		a, _, tt, setJSON := newDebugApp(t)
		setJSON(`{"version":1,"groups":[{"id":"g-one","name":"Chat","enabled":true,"prompt":"First","features":{"transcribe":true,"translate":false,"rewrite":true}},{"id":"g-two","name":"Chat","enabled":true,"prompt":"Second","features":{"transcribe":true,"translate":false,"rewrite":true}}]}`)
		a.navigate(llmDebugPath)
		frames(tt)

		a.llmDbg.preset = "App rules: Chat (g-two)"
		frames(tt)
		if a.llmDbg.prompt != "Second" {
			t.Fatalf("selected g-two prompt = %q, want Second", a.llmDbg.prompt)
		}
		a.llmDbg.prompt = "Updated second"
		frames(tt)
		a.useRemoteDebugPrompt()
		frames(tt)
		stored := storedRules(t, a)
		if stored.Groups[0].Prompt != "First" || stored.Groups[1].Prompt != "Updated second" {
			t.Fatalf("duplicate-name save hit wrong group: %+v", stored.Groups)
		}
	})
}

func TestLLMDebugCloses(t *testing.T) {
	srv, _ := mockOpenAI(t, "Hello there.")
	useKeys(t, &memKeys{m: map[string]string{"llm." + llm.Custom: "sk-mock-123"}})
	a, _, tt := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) {
		s.Providers.LLM = []settings.Provider{{ID: llm.Custom, Endpoint: srv.URL + "/v1", Model: "mock-model"}}
	})
	a.readUnreadKeys()
	a.navigate(llmDebugPath)
	rewrites := func() int { return strings.Count("\x00"+strings.Join(tt.Texts(), "\x00")+"\x00", "\x00Rewrite\x00") }
	frames(tt)
	before := rewrites() // The sidebar can also show Rewrite.
	click(t, tt, "Request")
	if rewrites() != before+1 {
		t.Fatalf("menu not open: %q", tt.Texts())
	}
	tt.Key(0, ui.KeyEscape)
	frames(tt)
	if p := a.router.Path(); p != llmDebugPath || rewrites() != before {
		t.Fatalf("Esc in the menu: at %q, %q", p, tt.Texts())
	}
	tt.Key(0, ui.KeyEscape)
	frames(tt)
	if p := a.shownPath(); p != remotePath {
		t.Fatalf("Esc: at %q", p)
	}
	// Closing Settings must not bring the debug page back.
	a.settingsOpen = false
	if p := a.shownPath(); p == llmDebugPath {
		t.Fatalf("the debug page came back after Settings closed")
	}
	a.navigate(llmDebugPath)
	frames(tt)
	click(t, tt, "Close")
	frames(tt)
	if p := a.shownPath(); p != remotePath {
		t.Fatalf("Close: at %q", p)
	}
	a.settingsOpen = false
	if p := a.shownPath(); p == llmDebugPath {
		t.Fatalf("the debug page came back after Settings closed")
	}
}

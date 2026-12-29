package main

import (
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestLabTriesInstructionsInPlace: Settings sends the user's own text through
// the saved instructions, and shows the answer on the same page.
func TestLabTriesInstructionsInPlace(t *testing.T) {
	srv, requests := mockOpenAI(t, "Hello there.")
	useKeys(t, &memKeys{m: map[string]string{"llm." + llm.Custom: "sk-mock-123"}})
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	a.updateSettings(func(s *settings.Settings) {
		s.Providers.LLM = []settings.Provider{{ID: llm.Custom, Endpoint: srv.URL + "/v1", Model: "mock-model"}}
		s.Features.Transcribe.Prompt = "MY-SAVED-RULES"
	})
	a.readUnreadKeys()
	a.navigate("/settings/transcribe")
	frames(tt)
	a.labTestFor("transcribe").input = "um hello there"
	frames(tt)
	click(t, tt, "Run")
	frames(tt)
	got := requests()
	if len(got) != 1 || !strings.Contains(got[0], "MY-SAVED-RULES") || !strings.Contains(got[0], "um hello there") {
		t.Fatalf("requests %q", got)
	}
	if a.shownPath() != "/settings/transcribe" || !hasExact(tt, "Hello there.") {
		t.Fatalf("at %q: %q", a.shownPath(), tt.Texts())
	}
	if a.labTestFor("translate").input == "um hello there" {
		t.Error("another feature's test kept this one's text")
	}
}

// TestLabTestShowsWhatIsInserted: the test's answer is tidied as a session's
// is, for each feature, and a meeting's summary shows with all its parts.
func TestLabTestShowsWhatIsInserted(t *testing.T) {
	for feature, test := range map[string]struct{ answer, want string }{
		"transcribe": {"I removed the filler.\n<output>\nHello there.\n</output>", "Hello there."},
		"translate":  {"“Hello there.”", "Hello there."},
		"rewrite":    {"<selected_text>\nHello there.\n</selected_text>", "Hello there."},
		labSummary: {
			`{"transcript_summary":{"title":"Weekly sync","summary":"We talked.","takeaways":["We ship on Friday"]},"todo_list":["Send the notes"]}`,
			"Weekly sync\nWe talked.\nWe ship on Friday\nSend the notes",
		},
	} {
		srv, _ := mockOpenAI(t, test.answer)
		useKeys(t, &memKeys{m: map[string]string{"llm." + llm.Custom: "sk-mock-123"}})
		a, _, tt := newTestApp(t)
		a.updateSettings(func(s *settings.Settings) {
			s.Providers.LLM = []settings.Provider{{ID: llm.Custom, Endpoint: srv.URL + "/v1", Model: "mock-model"}}
			s.Features.Transcribe.Prompt = "MY-RULES"
		})
		a.readUnreadKeys()
		a.runLabTest(feature)
		frames(tt)
		res := a.labTestFor(feature).res
		if res == nil {
			t.Fatalf("%s: no answer", feature)
		}
		if res.answer != test.want {
			t.Errorf("%s: %q, error %q", feature, res.answer, res.err)
		}
	}
}

// TestLabTestLeavesLayersOut: a layer whose eye is off is not in the test's
// request, and the settings stay as they were.
func TestLabTestLeavesLayersOut(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) {
		s.Dictionary.Notes, s.Features.Transcribe.Prompt = "MY-NOTES", "MY-RULES"
	})
	a.glossaryTerms = []store.Term{{Term: "MY-WORD", Enabled: true}, {Term: "OFF-WORD"}}
	group := appctx.NewGroup("g1", "Chat")
	group.Enabled, group.Features.Transcribe, group.Prompt = true, true, "MY-APP-RULE"
	a.setRules(appctx.Rules{Groups: []appctx.Group{group}})
	a.updateSettings(func(s *settings.Settings) { s.AppEnhancement.Enabled = true })
	u := a.labTestFor("transcribe")
	if model := a.labTestModel("transcribe"); !slices.Equal(model.Apps, []string{"Any other app", "Chat"}) || len(model.Layers) != 5 {
		t.Fatalf("apps %q, layers %+v", model.Apps, model.Layers)
	}
	u.preset = "Chat"
	sent := func() string {
		t.Helper()
		out, err := compose.Build(a.labTestInput("transcribe", u))
		if err != nil {
			t.Fatal(err)
		}
		return out.System
	}
	marks := map[string]string{layerRules: "MY-RULES", layerApp: "MY-APP-RULE", layerWords: "MY-WORD",
		layerCleanup: strings.SplitN(compose.CleanupRules(compose.Input{MainLanguage: "en"}), "\n", 2)[0]}
	all := sent()
	for id, mark := range marks {
		if !strings.Contains(all, mark) {
			t.Errorf("%s is not sent: %q", id, all)
		}
		u.skipped = map[string]bool{id: true}
		if got := sent(); strings.Contains(got, mark) || id == layerWords && strings.Contains(got, "MY-NOTES") {
			t.Errorf("%s is sent with its eye off", id)
		}
	}
	u.skipped = map[string]bool{layerRules: true, layerCleanup: true}
	if strings.Contains(sent(), marks[layerCleanup]) {
		t.Error("the clean-up rules are sent with their eye off")
	}
	if strings.Contains(all, "OFF-WORD") {
		t.Error("a word that is off is sent")
	}
	if a.prefs.Dictionary.Notes != "MY-NOTES" || a.prefs.Features.Transcribe.Prompt != "MY-RULES" {
		t.Error("the test changed the settings")
	}
}

// TestLabMeetingRules: a meeting's two sets of instructions are saved apart,
// and Voxt's own words save as none.
func TestLabMeetingRules(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.saveLabText(labCorrection, "Keep the tone.")
	a.saveLabText(labSummary, "Three lines.")
	if m := a.prefs.Features.Meeting; m.CorrectionStyle != "Keep the tone." || m.Prompt != "Three lines." {
		t.Fatalf("saved %+v", m)
	}
	for _, id := range []string{labCorrection, labSummary} {
		_, builtin := labMeetingRules(a.prefs, id)
		a.saveLabText(id, builtin)
	}
	if m := a.prefs.Features.Meeting; m.CorrectionStyle != "" || m.Prompt != "" {
		t.Errorf("Voxt’s own saved as the user’s: %+v", m)
	}
}

// TestLabTestResult: the answer comes with its model, time and tokens, and
// goes when anything it was made of changes.
func TestLabTestResult(t *testing.T) {
	a, _, tt := newTestApp(t)
	group := appctx.NewGroup("g1", "Chat")
	group.Enabled, group.Features.Transcribe = true, true
	a.setRules(appctx.Rules{Groups: []appctx.Group{group}})
	tt.SetSize(windowWidth, 1600)
	a.updateSettings(func(s *settings.Settings) {
		s.Providers.LLM = []settings.Provider{{ID: "ollama", Endpoint: "http://127.0.0.1:1/v1", Model: "qwen3"}}
	})
	a.navigate("/settings/transcribe")
	frames(tt)
	u := a.labTestFor("transcribe")
	for name, change := range map[string]func(){
		"text":  func() { u.input = "um another" },
		"eye":   func() { clickControl(t, tt, "Include Dictionary when testing"); u.skipped = nil },
		"rules": func() { a.updateSettings(func(s *settings.Settings) { s.Features.Transcribe.Prompt += "More." }) },
		"app":   func() { u.preset = "Chat" },
		"running": func() {
			u.res, u.running = nil, true
			u.input = "um a third"
		},
	} {
		frames(tt)
		run := u.run
		u.res = &llmDebugResult{answer: "THE ANSWER", took: 700 * time.Millisecond, usage: llm.Usage{PromptTokens: 412, CompletionTokens: 18}}
		frames(tt)
		if !has(tt, "THE ANSWER") || !has(tt, u.model+", 0.7 s, 412 tokens in and 18 out") {
			t.Fatalf("%s: no answer: %q", name, tt.Texts())
		}
		change()
		frames(tt)
		if has(tt, "THE ANSWER") || u.running || u.run == run || !has(tt, "Run to see what this stack returns") {
			t.Errorf("%s changed: the answer stays, or a run goes on", name)
		}
	}
	u.input, u.preset = "typed here", "Any other app"
	frames(tt)
	if u.input != labTestSample("transcribe") {
		t.Errorf("another app kept %q", u.input)
	}
}

// TestLabInstructionsList: a row a layer, their text only when asked for,
// and an eye that does not open its row.
func TestLabInstructionsList(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	a.updateSettings(func(s *settings.Settings) { s.Dictionary.Notes = "NOTES IN FULL" })
	a.navigate("/settings/transcribe")
	frames(tt)
	if has(tt, "NOTES IN FULL") || !has(tt, "Sent to the LLM in this order, every time. Open one to read or change it.") {
		t.Fatalf("at first: %q", tt.Texts())
	}
	click(t, tt, "Show the full text")
	if !has(tt, "NOTES IN FULL") || !has(tt, "Hide the full text") {
		t.Fatalf("full text: %q", tt.Texts())
	}
	clickControl(t, tt, "Include Rules for Transcribe when testing")
	if a.lab.ui.sheet.open || !a.labTestFor("transcribe").skipped[layerRules] {
		t.Error("the eye opened the row, or did nothing")
	}
	clickControl(t, tt, "Rules for Transcribe")
	if !a.lab.ui.sheet.open || a.lab.ui.sheet.id != labRulesPrefix+"transcribe" {
		t.Errorf("the row opened %+v", a.lab.ui.sheet)
	}
}

func TestLabChangesGoBack(t *testing.T) {
	prefs := settings.Defaults()
	prefs.Dictionary.Glossary, prefs.Dictionary.NotesOff, prefs.AppEnhancement.Enabled = false, true, false
	prefs.Features.Meeting.NoAutoSummary, prefs.Features.Meeting.Prompt = true, "Three lines."
	for _, change := range buildLabChanges(i18n.NewTranslator("en"), prefs, nil) {
		revertLabChange(&prefs, change.ID)
	}
	if !prefs.Dictionary.Glossary || prefs.Dictionary.NotesOff || !prefs.AppEnhancement.Enabled || prefs.Features.Meeting.NoAutoSummary || prefs.Features.Meeting.Prompt != "" {
		t.Error("not put back")
	}
}

func TestDuplicateAppRule(t *testing.T) {
	a, _, _ := newTestApp(t)
	group := appctx.NewGroup("g1", "Chat")
	group.Prompt, group.URLs = "Be brief.", []string{"github.com"}
	a.setRules(appctx.Rules{Groups: []appctx.Group{group, appctx.NewGroup("g2", "Mail")}})
	a.duplicateAppEnhancementGroup("g1")
	groups := a.aeRules.Groups
	if len(groups) != 3 || groups[1].Name != "Chat copy" || groups[1].ID == "g1" || groups[1].Prompt != "Be brief." || a.aeUI.sel != groups[1].ID {
		t.Fatalf("rules %+v, chosen %q", groups, a.aeUI.sel)
	}
	groups[1].URLs[0] = "changed"
	if groups[0].URLs[0] != "github.com" {
		t.Error("the copy shares the first rule's addresses")
	}
}

// TestReportPreviewHidesHome: the report is shown before GitHub opens, and
// neither it nor the issue names the user's home folder.
func TestReportPreviewHidesHome(t *testing.T) {
	a, _, _ := newTestApp(t)
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip(err)
	}
	a.checks = []selfCheck{{id: "library", status: "fail", detail: "open " + home + "/x.db"}}
	a.reporting = true
	report := a.reportDiagnostics()
	if strings.Contains(report, home) || !strings.Contains(report, "~/x.db") {
		t.Errorf("report %q", report)
	}
}

func TestServiceTestInPlainWords(t *testing.T) {
	translator := i18n.NewTranslator("en")
	test := providerTest{res: providers.TestResult{Err: &llm.Error{Code: llm.CodeNetwork}, At: meetingFixtureNow}}
	state := buildRemoteTestViewState(translator, test, service{name: "Ollama"}, settings.Provider{Endpoint: "http://127.0.0.1:11434/v1"})
	if state.Text != "Not running" || state.LongText != "Ollama isn’t running" {
		t.Errorf("local: %q, %q", state.Text, state.LongText)
	}
	state = buildRemoteTestViewState(translator, test, service{name: "DeepSeek"}, settings.Provider{Endpoint: "https://api.example.com/v1"})
	if state.Text == "Not running" {
		t.Error("a remote service is said not to run")
	}
}

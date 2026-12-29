package main

import (
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestRemoteGenerationSettings: a language model's dialog has Thinking and
// the extra JSON; the other parameters are in the settings file only, and a
// save keeps them. JSON that is not an object is refused.
func TestRemoteGenerationSettings(t *testing.T) {
	useKeys(t, &memKeys{m: map[string]string{}})
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400) // the whole dialog in view, Advanced open too
	a.navigate(remotePath)
	frames(tt)
	a.openProviderDialog(local.LLM, llm.Custom) // its card is below the fold
	frames(tt)
	for _, s := range []string{"Thinking", "Extra request parameters (JSON)"} {
		if !has(tt, s) {
			t.Errorf("no %q in the dialog", s)
		}
	}
	for _, s := range []string{"Temperature", "Top P", "Max output tokens (optional)", "Verbosity", "Advanced"} {
		if has(tt, s) {
			t.Errorf("%q is in the dialog, not in the settings file only", s)
		}
	}
	d := &a.provDlg
	d.endpoint, d.customModel = "https://example.com/v1", "m"
	d.gen.think, d.gen.effort = thinkTitle(llm.ThinkEffort), "none"
	d.gen.maxTokens, d.gen.temperature, d.gen.topP = "131072", "0", "0.9"
	d.gen.extraBody = `{"user": "me"}`

	d.gen.extraBody = "[1]"
	click(t, tt, "Save")
	frames(tt)
	if d.err != "The request parameters are not a JSON object." {
		t.Fatalf("bad JSON: %q", d.err)
	}
	d.gen.extraBody = `{"user": "me"}`
	click(t, tt, "Save")
	frames(tt)
	setups := a.lib.settings.Get().Providers.LLM
	if len(setups) != 1 {
		t.Fatalf("setups %+v (error %q)", setups, d.err)
	}
	g := setups[0].Generation
	if g.Thinking != llm.ThinkEffort || g.ThinkingEffort != "none" || *g.MaxOutputTokens != 131072 || *g.Temperature != 0 ||
		*g.TopP != 0.9 || g.ExtraBodyJSON != `{"user": "me"}` || g.TopK != nil {
		t.Fatalf("saved %+v", g)
	}

	// Again: the dialog shows what was saved, and nothing is unsaved.
	a.openProviderDialog(local.LLM, llm.Custom)
	frames(tt)
	if f := a.provDlg.gen; f.maxTokens != "131072" || f.temperature != "0" || f.topP != "0.9" || f.think != thinkTitle(llm.ThinkEffort) || f.effort != "none" {
		t.Fatalf("reopened %+v", f)
	}
	if a.provDlg.unsaved() {
		t.Error("an untouched dialog counts as unsaved")
	}
}

// TestGenerationNumbers: 0 output tokens (or fewer) asks for no limit, as
// an empty field does, instead of answers cut to one token; NaN and Inf
// are refused, since the settings cannot be saved with them.
func TestGenerationNumbers(t *testing.T) {
	for _, s := range []string{"0", "-5"} {
		if g, bad := (&genForm{maxTokens: s}).settings(); bad != "" || g.MaxOutputTokens != nil {
			t.Errorf("max output tokens %q: %v, bad %q", s, g.MaxOutputTokens, bad)
		}
	}
	for _, s := range []string{"NaN", "inf", "-Inf"} {
		if _, bad := (&genForm{temperature: s}).settings(); bad != "Temperature" {
			t.Errorf("temperature %q: bad %q", s, bad)
		}
	}
}

// TestGenerationDialogUntouched: StepFun's Think has no Default (off
// only); its dialog opens with off chosen, and untouched it does not count
// as unsaved, so Escape and a click beside it close it.
func TestGenerationDialogUntouched(t *testing.T) {
	useKeys(t, &memKeys{m: map[string]string{}})
	a, _, tt := newTestApp(t)
	a.navigate(remotePath)
	frames(tt)
	a.openProviderDialog(local.LLM, "stepfun")
	frames(tt)
	if a.provDlg.unsaved() {
		t.Errorf("an untouched dialog counts as unsaved: Think %q", a.provDlg.gen.think)
	}
}

// TestRemoteAPIFormat: the API format, prompt caching, warm-up and output
// limit are in the settings file only: the dialog names none of them, and
// saving it keeps them.
func TestRemoteAPIFormat(t *testing.T) {
	useKeys(t, &memKeys{m: map[string]string{}})
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	saved := settings.Provider{ID: llm.Custom, Endpoint: "https://example.com/v1", Model: "m", APIFormat: llm.APIMessages,
		Generation: settings.Generation{PromptCache: true, OutputCapRatio: 1.5}}
	a.updateSettings(func(s *settings.Settings) { s.Providers.LLM = []settings.Provider{saved} })
	a.navigate(remotePath)
	a.openProviderDialog(local.LLM, llm.Custom)
	frames(tt)
	if has(tt, "API format") || has(tt, "Prompt caching") || has(tt, "Output limit, times the input") {
		t.Errorf("settings-file parameters in the dialog: %q", tt.Texts())
	}
	if a.provDlg.unsaved() {
		t.Error("an untouched dialog counts as unsaved")
	}
	a.provDlg.customModel = "m2"
	click(t, tt, "Save")
	frames(tt)
	saved.Model = "m2"
	if got := a.lib.settings.Get().Providers.LLM; len(got) != 1 || got[0].Model != "m2" || got[0].APIFormat != saved.APIFormat ||
		!got[0].Generation.PromptCache || got[0].Generation.OutputCapRatio != 1.5 {
		t.Errorf("saving the dialog changed them: %+v (error %q)", got, a.provDlg.err)
	}
}

// TestThinkingOffForShortInputs (#3951): a service set to think offers
// Off for short inputs; on, it saves the limit (200 when empty), it shows
// again on reopen, and Voxt's default or Off thinking saves none.
func TestThinkingOffForShortInputs(t *testing.T) {
	useKeys(t, &memKeys{m: map[string]string{}})
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	a.navigate(remotePath)
	frames(tt)
	a.openProviderDialog(local.LLM, llm.Custom)
	frames(tt)
	if has(tt, "Off for short inputs") {
		t.Fatal("Voxt's default thinking offers Off for short inputs")
	}
	d := &a.provDlg
	d.endpoint, d.customModel = "https://example.com/v1", "m"
	d.gen.think, d.gen.effort = thinkTitle(llm.ThinkEffort), "high"
	frames(tt)
	if !has(tt, "Off for short inputs") || has(tt, "Fewer characters than") {
		t.Fatalf("thinking on: %q", tt.Texts())
	}
	if err := tt.ClickControl("Off for short inputs"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if !d.gen.shortOff || !has(tt, "Fewer characters than") {
		t.Fatalf("switched on: %v %q", d.gen.shortOff, tt.Texts())
	}
	// A visible title beside each control's accessibility name (#3958 verify).
	if countText(tt, "Off for short inputs") != 2 || countText(tt, "Fewer characters than") != 2 {
		t.Fatalf("no visible labels: %q", tt.Texts())
	}
	click(t, tt, "Save")
	frames(tt)
	if s := a.lib.settings.Get().Providers.LLM; len(s) != 1 || s[0].Generation.ThinkingOffUnder != 200 {
		t.Fatalf("saved %+v (error %q)", s, d.err)
	}
	a.openProviderDialog(local.LLM, llm.Custom)
	frames(tt)
	if f := a.provDlg.gen; !f.shortOff || f.shortUnder != "200" || a.provDlg.unsaved() {
		t.Fatalf("reopened %+v, unsaved %v", f, a.provDlg.unsaved())
	}
	for _, c := range []struct {
		f    genForm
		want int
	}{
		{genForm{think: thinkTitle(llm.ThinkOn), shortOff: true, shortUnder: "80"}, 80},
		{genForm{think: thinkTitle(llm.ThinkOn), shortOff: true, shortUnder: "0"}, 200},
		{genForm{think: thinkTitle(llm.ThinkOff), shortOff: true, shortUnder: "80"}, 0},
		{genForm{think: thinkTitle(llm.ThinkDefault), shortOff: true}, 0},
		{genForm{think: thinkTitle(llm.ThinkOn), shortUnder: "80"}, 0},
	} {
		if g, bad := c.f.settings(); bad != "" || g.ThinkingOffUnder != c.want {
			t.Errorf("%+v: ThinkingOffUnder %d (bad %q), want %d", c.f, g.ThinkingOffUnder, bad, c.want)
		}
	}
	if _, bad := (&genForm{think: thinkTitle(llm.ThinkOn), shortOff: true, shortUnder: "many"}).settings(); bad != "Fewer characters than" {
		t.Errorf("a limit that is not a number: bad %q", bad)
	}
}

// TestGeminiGenerationDialogAndMenu (#6107): the Gemini dialog exposes Effort
// options per model, fits effort when switching models, keeps Budget/Off for
// Gemini 2.5, and the card thinking menu follows the default model.
func TestGeminiGenerationDialogAndMenu(t *testing.T) {
	useKeys(t, &memKeys{m: map[string]string{}})
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	a.navigate(remotePath)
	frames(tt)
	a.openProviderDialog(local.LLM, "gemini")
	frames(tt)
	if a.provDlg.unsaved() {
		t.Fatal("untouched Gemini dialog counts as unsaved")
	}
	state := a.remoteDialogModel()
	if state == nil || state.Generation == nil {
		t.Fatalf("missing Gemini generation state: %+v", state)
	}
	gotModes := make([]string, len(state.Generation.ThinkOptions))
	for i, opt := range state.Generation.ThinkOptions {
		gotModes[i] = opt.Value
	}
	if !slices.Equal(gotModes, []string{llm.ThinkDefault, llm.ThinkEffort}) {
		t.Fatalf("default Gemini think modes = %v, want [default effort]", gotModes)
	}
	d := &a.provDlg
	d.gen.think, d.gen.effort = thinkTitle(llm.ThinkEffort), "minimal"
	click(t, tt, "Save")
	frames(tt)
	saved := a.lib.settings.Get().Providers.LLM
	if len(saved) != 1 || saved[0].Generation.Thinking != llm.ThinkEffort || saved[0].Generation.ThinkingEffort != "minimal" {
		t.Fatalf("saved Gemini setup = %+v (err %q)", saved, d.err)
	}

	// Switching to a model without minimal snaps effort to its first valid level.
	a.openProviderDialog(local.LLM, "gemini")
	frames(tt)
	if a.provDlg.gen.effort != "minimal" || a.provDlg.unsaved() {
		t.Fatalf("reopened Gemini dialog: effort=%q unsaved=%v", a.provDlg.gen.effort, a.provDlg.unsaved())
	}
	a.provDlg.model = "gemini-4-neon"
	frames(tt)
	if a.provDlg.gen.effort != "low" {
		t.Errorf("switching to gemini-4-neon left effort %q, want low", a.provDlg.gen.effort)
	}

	// Typing a Gemini 2.5 model exposes Off and Budget alongside Effort.
	a.provDlg.model, a.provDlg.customModel = otherModel(), "gemini-2.5-flash-lite"
	state = a.remoteDialogModel()
	gotModes = make([]string, len(state.Generation.ThinkOptions))
	for i, opt := range state.Generation.ThinkOptions {
		gotModes[i] = opt.Value
	}
	if !slices.Equal(gotModes, []string{llm.ThinkDefault, llm.ThinkOff, llm.ThinkEffort, llm.ThinkBudget}) {
		t.Errorf("gemini-2.5-flash-lite think modes = %v", gotModes)
	}

	// Card thinking menu resolves empty Model to the default Gemini model.
	levels := thinkLevels(settings.Provider{ID: "gemini"})
	var efforts []string
	for _, lv := range levels {
		if lv != nil && lv.Mode == llm.ThinkEffort {
			efforts = append(efforts, lv.Effort)
		}
	}
	if !slices.Equal(efforts, []string{"minimal", "low", "medium", "high"}) {
		t.Errorf("default Gemini card menu efforts = %v", efforts)
	}
}

// TestXAIEffortSelection checks a saved effort and a model switch in the
// settings dialog. The session menu should offer the same choices.
func TestXAIEffortSelection(t *testing.T) {
	useKeys(t, &memKeys{m: map[string]string{}})
	a, _, tt := newTestApp(t)
	a.navigate(remotePath)
	frames(tt)
	a.openProviderDialog(local.LLM, "xai")
	d := &a.provDlg
	d.gen.think, d.gen.effort = thinkTitle(llm.ThinkEffort), "xhigh"
	frames(tt)
	if d.gen.effort != "medium" {
		t.Errorf("Grok 4.3 effort %q, want medium", d.gen.effort)
	}
	d.model, d.customModel = otherModel(), "grok-4.6"
	d.gen.effort = "none"
	frames(tt)
	if d.gen.effort != "low" {
		t.Errorf("Grok 4.6 effort %q, want low", d.gen.effort)
	}
	saved := settings.Provider{ID: "xai", Model: "grok-4.6", Generation: settings.Generation{Thinking: llm.ThinkEffort, ThinkingEffort: "none"}}
	a.prefs.Providers.LLM = []settings.Provider{saved}
	if g := a.llmGeneration("xai"); g.ThinkingEffort != "low" || a.prefs.Providers.LLM[0].Generation.ThinkingEffort != "none" {
		t.Errorf("session default effort %q, want low without changing the saved setting", g.ThinkingEffort)
	}
	var efforts []string
	for _, level := range thinkLevels(saved) {
		if level != nil {
			efforts = append(efforts, level.Effort)
		}
	}
	if !slices.Equal(efforts, []string{"low", "medium", "high", "xhigh"}) {
		t.Errorf("Grok 4.6 session menu %v", efforts)
	}
}

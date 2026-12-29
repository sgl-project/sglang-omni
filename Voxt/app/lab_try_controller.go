package main

// The instructions' test: the user's own text through a feature's instructions as they
// are saved, less the layers the test leaves out. The debug page
// (llm_debug.go) also changes the instructions.

import (
	"cmp"
	"context"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

// labTestFor is feature's test, started over with the sample text when Settings
// shows another one.
func (a *app) labTestFor(feature string) *llmDebugState {
	if a.lab.test == nil || a.lab.testFeature != feature {
		test := &llmDebugState{}
		test.input = labTestSample(feature)
		a.lab.test, a.lab.testFeature = test, feature
	}
	return a.lab.test
}

// labTestSample is what is said in feature's test until the user types.
func labTestSample(feature string) string {
	if feature == hotkey.Rewrite {
		said, _ := rewriteSampleFor(i18n.CurrentTranslator())
		return said
	}
	return trySampleFor(i18n.CurrentTranslator())
}

func labMeetingTest(feature string) bool { return feature == labCorrection || feature == labSummary }

func (a *app) labTestModel(feature string) *labTestViewState {
	u, input := a.labTestFor(feature), labTestStateInput{Feature: feature}
	if u.app != u.preset {
		if u.app != "" { // another app: its own words, from the start
			u.input = labTestSample(feature)
		}
		u.app = u.preset
	}
	for _, setup := range a.llmDebugSetups() {
		input.Models = append(input.Models, setupName(local.LLM, setup))
	}
	input.Presets = append(input.Presets, i18n.T("Any other app"))
	layers := labLayersInput{Settings: a.prefs, Feature: feature, Terms: a.glossaryTerms, Said: u.input, Skipped: u.skipped}
	if feature == hotkey.Rewrite {
		_, layers.Selected = rewriteSampleFor(i18n.CurrentTranslator())
	}
	model := feature
	if labMeetingTest(feature) {
		model = hotkey.Meeting
		layers.Rules, _ = labMeetingRules(a.prefs, feature)
	} else {
		layers.Rules = a.savedPrompt(llmDebugPreset{feature: feature})
		layers.Groups = labGroups(a.prefs, a.aeRules.Groups, feature)
	}
	for _, group := range layers.Groups {
		input.Presets = append(input.Presets, group.Name)
	}
	if !slices.Contains(input.Presets, u.preset) {
		u.preset, u.app = input.Presets[0], input.Presets[0]
	}
	layers.Group = labTestGroup(layers.Groups, u.preset)
	if len(input.Models) > 0 && !slices.Contains(input.Models, u.model) {
		u.model = input.Models[0]
		if own, ok := a.featureModel(local.LLM, model); ok && slices.Contains(input.Models, own.Name) {
			u.model = own.Name
		}
	}
	input.Test, input.Layers = u, layers
	state := buildLabTestViewState(i18n.CurrentTranslator(), input)
	// An answer is of the layers, the app and the model it was run with.
	if ran := fmt.Sprintf("%q %q %+v", u.preset, u.model, state.Layers); ran != u.ran {
		if u.ran != "" && (u.running || u.res != nil) {
			u.run++
			u.running, u.res = false, nil
			state = buildLabTestViewState(i18n.CurrentTranslator(), input)
		}
		u.ran = ran
	}
	return state
}

func labTestGroup(groups []appctx.Group, name string) *appctx.Group {
	if i := slices.IndexFunc(groups, func(g appctx.Group) bool { return g.Name == name }); i >= 0 {
		return &groups[i]
	}
	return nil
}

func (a *app) runLabTest(feature string) {
	state, u := a.labTestModel(feature), a.labTestFor(feature)
	if !state.CanRun {
		return
	}
	setup := a.llmDebugSetups()[slices.Index(state.Models, u.model)]
	if labMeetingTest(feature) {
		a.runLabMeetingTest(feature, u, setup)
		return
	}
	a.sendLLMDebug(u, a.labTestInput(feature, u), setup, labTestAnswer)
}

// labTestAnswer is a model's answer as a session would insert it: without the
// <output> tags the request asks for, say.
func labTestAnswer(in compose.Input, out compose.Output, answer string) string {
	inputs, quoted := []string{in.Text + "\n" + in.Typed + "\n" + in.Instruction}, cmp.Or(in.Text, in.Instruction)
	switch in.Task {
	case compose.Transcribe:
		return compose.CleanOutput(answer, in.Text, out.Custom())
	case compose.Rewrite:
		return compose.CleanRewrite(answer, inputs, false, quoted)
	}
	return compose.CleanWithInputs(answer, inputs, quoted)
}

// labTestInput is the request a session in the test's app would send,
// without the layers left out.
func (a *app) labTestInput(feature string, u *llmDebugState) compose.Input {
	preset := llmDebugPreset{feature: feature}
	in := a.llmDebugInput(&u.llmDebugUI, preset, a.savedPrompt(preset))
	in.Glossary = enabledTerms(a.prefs, a.glossaryTerms)
	if feature == hotkey.Rewrite {
		in.Instruction = strings.TrimSpace(u.input)
		_, in.Text = rewriteSampleFor(i18n.CurrentTranslator())
		in.Answer = false
	}
	if group := labTestGroup(labGroups(a.prefs, a.aeRules.Groups, feature), u.preset); group != nil && !u.skipped[layerApp] {
		in.Scene = &compose.Scene{AppName: group.Name, Prompt: group.Prompt}
	}
	if u.skipped[layerRules] {
		in.TaskPrompt, in.NoRules = "", true
	}
	if u.skipped[layerCleanup] {
		in.Cleanup = false
	}
	if u.skipped[layerWords] {
		in.Dictionary, in.Glossary = "", nil
	}
	return in
}

// runLabMeetingTest corrects or sums up the test's lines as a meeting's.
func (a *app) runLabMeetingTest(feature string, u *llmDebugState, setup settings.Provider) {
	rules, builtin := labMeetingRules(a.prefs, feature)
	if u.skipped[layerRules] {
		rules = builtin // both need some
	}
	tc := a.meetingTranscriptContext(context.Background())
	if u.skipped[layerWords] {
		tc.Notes, tc.Terms = "", nil
	}
	text, language, tuning := strings.TrimSpace(u.input), uitext.LangLabel(a.prefs.General.MainLanguage), a.prefs.Tuning.Meeting
	u.running, u.res = true, nil
	run := u.run
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), llmDebugTimeout)
		defer cancel()
		start, answer := time.Now(), ""
		remote, err := a.openRemote(ctx, setup)
		chat := &countingChat{chat: remote}
		switch {
		case err != nil:
		case feature == labSummary:
			var sum meeting.Summary
			if sum, err = meeting.GenerateSummary(ctx, chat, rules, language, text); err == nil {
				answer = strings.TrimSpace(strings.Join(slices.Concat([]string{sum.Title, sum.Body}, sum.Takeaways, sum.Todos), "\n"))
			}
		default:
			answer, err = meeting.TryCorrection(ctx, chat, tc, rules, tuning, text)
		}
		took := time.Since(start)
		a.post(func() {
			if u.run != run {
				return
			}
			u.running, u.res = false, &llmDebugResult{answer: answer, took: took, usage: chat.used()}
			if err != nil {
				u.res.err = errText(err)
			}
		})
	})
}

// countingChat adds up the tokens of the requests of a test.
type countingChat struct {
	chat  meeting.SummaryChat
	mu    sync.Mutex
	usage llm.Usage
}

func (c *countingChat) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	resp, err := c.chat.Chat(ctx, req)
	c.mu.Lock()
	defer c.mu.Unlock()
	c.usage.PromptTokens += resp.Usage.PromptTokens
	c.usage.CompletionTokens += resp.Usage.CompletionTokens
	return resp, err
}

func (c *countingChat) used() llm.Usage {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.usage
}

type labTestStateInput struct {
	Feature         string
	Models, Presets []string
	Test            *llmDebugState
	Layers          labLayersInput
}

// labTestViewState is a feature's instructions, and their test.
type labTestViewState struct {
	Layers []labLayerViewState `json:"layers"`
	// Off: nothing is sent. OnlyInApps: it is, in the apps whose rule says so.
	Off        bool     `json:"off,omitempty"`
	OnlyInApps bool     `json:"only_in_apps,omitempty"`
	Models     []string `json:"models,omitempty"` // none: no LLM service is set up
	// Apps are where the test is: any other app, then each app rule by name.
	Apps       []string `json:"apps,omitempty"`
	InputLabel string   `json:"input_label"`
	CanRun     bool     `json:"can_run"`
	Running    bool     `json:"running,omitempty"`
	Answer     string   `json:"answer,omitempty"`
	Meta       string   `json:"meta,omitempty"` // the model, how long it took, and the tokens
	Error      string   `json:"error,omitempty"`
}

func buildLabTestViewState(translator *i18n.Translator, input labTestStateInput) *labTestViewState {
	state := &labTestViewState{
		Layers: buildLabLayers(translator, input.Layers),
		Models: input.Models, Apps: input.Presets, InputLabel: translator.T("The user’s words"),
		// Without what was said there is nothing to send.
		CanRun:  len(input.Models) > 0 && !input.Test.running && strings.TrimSpace(input.Test.input) != "" && !input.Test.skipped[layerSaid],
		Running: input.Test.running,
	}
	state.Off, state.OnlyInApps = labPolishOff(input.Layers.Settings, input.Layers.Groups, input.Feature)
	if labMeetingTest(input.Feature) {
		state.InputLabel = translator.T("The transcript")
	}
	if result := input.Test.res; result != nil {
		state.Answer, state.Error = result.answer, result.err
		if result.err == "" {
			state.Meta = translator.T("%s, %.1f s", input.Test.model, result.took.Seconds())
			if in, out := result.usage.PromptTokens, result.usage.CompletionTokens; in > 0 || out > 0 {
				state.Meta = translator.T("%s, %.1f s, %d tokens in and %d out", input.Test.model, result.took.Seconds(), in, out)
			}
		}
	}
	return state
}

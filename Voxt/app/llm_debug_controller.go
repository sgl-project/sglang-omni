package main

// The language model debug page's controller. It builds requests, runs the
// chosen remote model, and saves an edited prompt only on explicit use.

import (
	"context"
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

const llmDebugPath = "/llm-debug"

// llmDebugTimeout bounds a run: a slow model's long answer.
const llmDebugTimeout = 2 * time.Minute

// llmDebugUI is the page's editable widget state.
type llmDebugUI struct {
	model, preset      string // the menus' choices, by title
	filled             string // the preset the prompt was filled from
	prompt             string // as edited here
	input, instruction string
	skipped            map[string]bool // the instructions' test: the layers left out, by id
}

// llmDebugState adds the controller's in-flight and completed run state.
type llmDebugState struct {
	llmDebugUI
	filledKey     string // stable preset key (feature + "\x00" + group id) when filled
	filledGroup   string // group id when filled from an App rules preset
	filledName    string // last known group name for the filled group
	filledPrompt  string // saved prompt when filled, so unedited refreshes reload
	filledRemoved bool   // true while holding a draft whose group id was removed
	running       bool
	res           *llmDebugResult
	run           int // counts up to drop the answer of a run that no longer matters
	// The instructions' test: the app it was in, and what its answer is of.
	app, ran string
}

type llmDebugResult struct {
	answer, err string
	took        time.Duration
	usage       llm.Usage
	msgs        []compose.Message
}

// llmDebugPreset is a request the page sends: a feature's, or
// Transcribe's with an App enhancement group (its id) as the scene.
type llmDebugPreset struct {
	title, feature, group, groupName string
	removed                          bool
}

func (a *app) llmDebugPresets() []llmDebugPreset {
	ps := []llmDebugPreset{
		{title: i18n.T("Transcribe"), feature: hotkey.Transcribe},
		{title: i18n.T("Translate"), feature: hotkey.Translate},
		{title: i18n.X("voice feature", "Ask"), feature: hotkey.Rewrite},
	}
	for _, g := range a.aeRules.Groups {
		ps = append(ps, llmDebugPreset{
			title:     i18n.T("App rules: %s", g.Name),
			feature:   hotkey.Transcribe,
			group:     g.ID,
			groupName: g.Name,
		})
	}
	counts := make(map[string]int, len(ps))
	for _, p := range ps {
		counts[p.title]++
	}
	for i := range ps {
		if ps[i].group != "" && counts[ps[i].title] > 1 {
			ps[i].title += " (" + ps[i].group + ")"
		}
	}
	return ps
}

func (a *app) removedLLMDebugPreset(existing []llmDebugPreset) llmDebugPreset {
	u := &a.llmDbg
	name := u.filledName
	if name == "" {
		name = u.filledGroup
	}
	title := i18n.T("App rules: %s (removed)", name)
	for _, p := range existing {
		if p.title == title {
			title += " (" + u.filledGroup + ")"
			break
		}
	}
	return llmDebugPreset{
		title:     title,
		feature:   hotkey.Transcribe,
		group:     u.filledGroup,
		groupName: u.filledName,
		removed:   true,
	}
}

// savedPrompt is p's prompt as saved: the group's, or the feature's rules
// (the built-in prompt when it has none).
func (a *app) savedPrompt(p llmDebugPreset) string {
	if p.removed {
		return ""
	}
	if p.group != "" {
		g, _ := a.aeRules.Group(p.group)
		return g.Prompt
	}
	if s := promptOf(a.prefs, p.feature); s != "" {
		return s
	}
	return a.promptBuiltin(p.feature)
}

// llmDebugInput is p's request for the typed text, with prompt in place
// of the saved one, as a session builds it (session/write.go).
func (a *app) llmDebugInput(u *llmDebugUI, p llmDebugPreset, prompt string) compose.Input {
	f := a.prefs.Features
	in := compose.Input{
		MainLanguage: session.MainLanguage(a.prefs, i18n.Locale()), OtherLanguages: a.prefs.General.OtherLanguages,
		Text: strings.TrimSpace(u.input), Dictionary: session.PromptDictionary(a.prefs),
	}
	rules := prompt
	if p.group != "" {
		g, ok := a.aeRules.Group(p.group)
		appName := g.Name
		if !ok {
			appName = p.groupName
		}
		in.Scene = &compose.Scene{AppName: appName, Prompt: prompt}
		rules = f.Transcribe.Prompt
	} else if strings.TrimSpace(prompt) == strings.TrimSpace(a.promptBuiltin(p.feature)) {
		rules = "" // note (luojiaxuan): the built-in prompt is built in layers, not sent as rules
	}
	switch p.feature {
	case hotkey.Translate:
		in.Task, in.Cleanup, in.TaskPrompt = compose.Translate, f.Translate.Cleanup, rules
		in.TargetLanguage = session.TranslateTarget(a.prefs, i18n.Locale(), "")
	case hotkey.Rewrite:
		in.Task, in.Cleanup, in.TaskPrompt = compose.Rewrite, f.Rewrite.Cleanup, rules
		in.Instruction, in.Answer = strings.TrimSpace(u.instruction), in.Text == ""
	default:
		in.Task, in.Cleanup, in.Structure, in.TaskPrompt = compose.Transcribe, f.Transcribe.Cleanup, f.Transcribe.Structure, rules
	}
	return in
}

// runLLMDebug sends u's text as p's request to setup, off the main thread.
func (a *app) runLLMDebug(u *llmDebugState, p llmDebugPreset, setup settings.Provider) {
	a.sendLLMDebug(u, a.llmDebugInput(&u.llmDebugUI, p, u.prompt), setup, nil)
}

// sendLLMDebug sends in to setup and leaves the answer in u, as the model
// wrote it unless tidy is set.
func (a *app) sendLLMDebug(u *llmDebugState, in compose.Input, setup settings.Provider, tidy func(in compose.Input, out compose.Output, answer string) string) {
	out, err := compose.Build(in)
	if err != nil {
		u.res = &llmDebugResult{err: err.Error()}
		return
	}
	msgs := out.Messages()
	req := llm.Request{Messages: make([]llm.Message, len(msgs))}
	for i, m := range msgs {
		req.Messages[i] = llm.Message{Role: llm.Role(m.Role), Content: m.Content}
	}
	if in.Answer {
		req.Format = llm.FormatJSON
	}
	u.running, u.res = true, nil
	run := u.run
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), llmDebugTimeout)
		defer cancel()
		chat, err := a.openRemote(ctx, setup)
		var resp llm.Response
		if err == nil {
			resp, err = chat.Chat(ctx, req)
		}
		a.post(func() {
			if u.run != run {
				return
			}
			u.running = false
			if tidy != nil {
				resp.Text = tidy(in, out, resp.Text)
			}
			u.res = &llmDebugResult{answer: resp.Text, took: resp.Latency, msgs: msgs, usage: resp.Usage}
			if err != nil {
				u.res.err = errText(err)
			}
		})
	})
}

// useLLMDebugPrompt saves the prompt as edited as p's.
func (a *app) useLLMDebugPrompt(p llmDebugPreset) {
	if p.removed {
		return
	}
	if p.group != "" {
		if _, ok := a.aeRules.Group(p.group); !ok {
			return
		}
	}
	v := a.llmDbg.prompt
	if p.group != "" {
		a.updateGroup(p.group, func(g *appctx.Group) { g.Prompt = v })
	} else {
		a.savePrompt(p.feature, v)
	}
	key := llmDebugPresetKey(p)
	if a.llmDbg.filledKey == key || (a.llmDbg.filledKey == "" && a.llmDbg.filled == p.title) {
		a.llmDbg.filledPrompt = v
	}
	a.toast(i18n.T("Prompt saved"))
}

func (a *app) llmDebugSetups() []settings.Provider {
	return providers.Ready(a.prefs, func(id string) bool { return a.hasKey(local.LLM, id) })
}

func (a *app) prepareLLMDebug() ([]llmDebugPreset, llmDebugPreset, bool) {
	u := &a.llmDbg
	setups := a.llmDebugSetups()
	if len(setups) == 0 {
		return nil, llmDebugPreset{}, false
	}
	models := make([]string, len(setups))
	for i, p := range setups {
		models[i] = setupName(local.LLM, p)
	}
	if !slices.Contains(models, u.model) {
		u.model = models[0]
	}
	presets := a.llmDebugPresets()
	findByKey := func(key string) (llmDebugPreset, bool) {
		for _, p := range presets {
			if llmDebugPresetKey(p) == key {
				return p, true
			}
		}
		return llmDebugPreset{}, false
	}
	findByTitle := func(title string) (llmDebugPreset, bool) {
		for _, p := range presets {
			if p.title == title {
				return p, true
			}
		}
		return llmDebugPreset{}, false
	}

	if u.filled != "" && u.filledKey == "" {
		if p, ok := findByTitle(u.filled); ok {
			u.filledKey, u.filledGroup, u.filledName = llmDebugPresetKey(p), p.group, p.groupName
		}
	}

	if u.filledKey != "" && u.preset == u.filled {
		if p, ok := findByKey(u.filledKey); ok {
			saved := a.savedPrompt(p)
			u.preset, u.filled = p.title, p.title
			u.filledGroup, u.filledName, u.filledRemoved = p.group, p.groupName, false
			if u.prompt == u.filledPrompt {
				u.prompt, u.filledPrompt = saved, saved
			} else if u.prompt == saved {
				u.filledPrompt = saved
			}
			return presets, p, true
		}
		if u.filledGroup != "" && (u.filledRemoved || u.prompt != u.filledPrompt) {
			detached := a.removedLLMDebugPreset(presets)
			presets = append(presets, detached)
			u.preset, u.filled, u.filledRemoved = detached.title, detached.title, true
			return presets, detached, true
		}
		p := presets[0]
		saved := a.savedPrompt(p)
		u.prompt, u.preset, u.filled = saved, p.title, p.title
		u.filledKey, u.filledGroup, u.filledName = llmDebugPresetKey(p), p.group, p.groupName
		u.filledPrompt, u.filledRemoved, u.res = saved, false, nil
		return presets, p, true
	}

	p, ok := findByTitle(u.preset)
	if !ok {
		p = presets[0]
	}
	saved := a.savedPrompt(p)
	u.prompt, u.preset, u.filled = saved, p.title, p.title
	u.filledKey, u.filledGroup, u.filledName = llmDebugPresetKey(p), p.group, p.groupName
	u.filledPrompt, u.filledRemoved, u.res = saved, false, nil
	return presets, p, true
}

func (a *app) runRemoteDebug() {
	_, selected, ok := a.prepareLLMDebug()
	if !ok {
		return
	}
	setups := a.llmDebugSetups()
	models := make([]string, len(setups))
	for i, p := range setups {
		models[i] = setupName(local.LLM, p)
	}
	a.runLLMDebug(&a.llmDbg, selected, setups[slices.Index(models, a.llmDbg.model)])
}

func (a *app) useRemoteDebugPrompt() {
	_, selected, ok := a.prepareLLMDebug()
	if !ok || selected.removed {
		return
	}
	a.useLLMDebugPrompt(selected)
}

func (a *app) dismissLLMDebugResult() { a.llmDbg.res = nil }

// openRemoteLanguageModels leaves the debug page for Language models (#3781),
// and takes the route back to the page Settings opened over, or the debug
// page shows again when Settings closes.
func (a *app) openRemoteLanguageModels() {
	a.navigate(remotePath)
	if a.router.Path() == llmDebugPath {
		if a.router.CanGoBack() {
			a.router.Back()
		} else {
			a.router.Replace("/home")
		}
	}
}

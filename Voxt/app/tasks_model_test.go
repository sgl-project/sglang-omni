package main

import (
	"encoding/json"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestTaskModelSelection(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	p := settings.Provider{ID: "custom-2", Endpoint: "https://example.org/v1/chat/completions", Model: "example/chat"}
	a.keys = &memKeys{m: map[string]string{"llm.custom-2": "test-remote-key"}}
	a.updateSettings(func(s *settings.Settings) { providers.Put(s, p) })
	a.tasksShown()
	if !a.tasks.noKey {
		t.Fatal("the default borrowed a custom key")
	}
	a.tasksUI.draft = "read the document"
	tt.SetSize(windowWidth, 1600)
	a.navigate(tasksSettingsPath)
	frames(tt)
	if err := tt.ClickControl("Model for tasks"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	tt.Key(0, ui.KeyDown)
	frames(tt)
	tt.Key(0, ui.KeyEnter)
	frames(tt)
	model := a.prefs.Features.TaskModel
	if model.Provider != p.ID || model.Model != p.Model || model.BaseURL != "https://example.org/v1" || a.prefs.Features.TaskTold || a.tasks.noKey {
		t.Fatalf("model selection: %+v, %q", model, tt.Texts())
	}
	a.navigate(tasksPath)
	frames(tt)
	if !has(tt, "https://example.org/v1") || !has(tt, "Other changes need your approval") || !has(tt, "Got it") {
		t.Fatal("the destination must be visible before sending")
	}
	a.sendTask()
	if len(*runs) != 0 || a.tasksUI.draft != "read the document" {
		t.Fatal("selecting a service accepted consent or dropped the draft")
	}
	click(t, tt, "Got it")
	item := send(t, a, tt, "read the document")
	cfg := (*runs)[0].cfg
	if cfg.BaseURL != model.BaseURL || cfg.Model != model.Model || !cfg.Approve || !slices.Equal(cfg.Env, []string{harness.CompatibleKeyEnv + "=test-remote-key"}) {
		t.Fatal("wrong model, key or permissions")
	}
	a.setTaskModel("")
	if a.prefs.Features.TaskModel != model {
		t.Fatal("changed a live session")
	}
	answer(a, item, "ok")
	data, err := json.Marshal(item.saved(a.now()))
	var saved savedTask
	if err != nil || json.Unmarshal(data, &saved) != nil || strings.Contains(string(data), "test-remote-key") || saved.item().model != model {
		t.Fatal("history lost the route or included the key")
	}
	a.setTaskModel("")
	a.fixTask("", taskFixTold)
	a.talkToTask(item.id)
	a.tasksUI.draft = "follow up"
	a.sendTask()
	problem := a.taskModelProblem(saved.item())
	if len(*runs) != 1 || a.tasksUI.draft != "follow up" || problem == nil || !strings.Contains(problem.Text, "switch back") {
		t.Fatal("history crossed services")
	}
	a.setTaskModel(p.ID)
	a.fixTask("", taskFixTold)
	a.sendTask()
	if len(*runs) != 2 || (*runs)[1].cfg.ID != "s1" || (*runs)[1].cfg.Model != p.Model {
		t.Fatal("did not resume the original session")
	}
}

func TestTaskModelUnavailableOnFollowUp(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	p := settings.Provider{ID: "custom", Endpoint: "http://localhost:9000/v1", Model: "original"}
	a.updateSettings(func(s *settings.Settings) { providers.Put(s, p) })
	a.setTaskModel(p.ID)
	a.fixTask("", taskFixTold)
	item := send(t, a, tt, "first")
	answer(a, item, "done")
	a.setTaskModel("")
	a.fixTask("", taskFixTold)
	a.talkToTask(item.id)
	a.tasksUI.draft = "follow up"
	a.tasks.selection = taskSelection{Text: "context"}
	a.updateSettings(func(s *settings.Settings) { providers.Remove(s, p.ID) })
	for _, replacement := range []settings.Provider{
		{}, // deleted
		{ID: p.ID, Endpoint: p.Endpoint, Model: "replacement"},
		{ID: p.ID, Endpoint: "http://localhost:9001/v1", Model: p.Model},
	} {
		if replacement.ID != "" {
			a.updateSettings(func(s *settings.Settings) { providers.Put(s, replacement) })
		}
		a.sendTask()
		v := a.tasksPageModel(a.now())
		if v.Ready || len(v.Blocks) != 1 || !strings.Contains(v.Blocks[0].Text, "new task") || v.Blocks[0].Action == taskFixModel {
			t.Errorf("%+v: unavailable model recovery: %+v", replacement, v.Blocks)
		}
	}
	frames(tt)
	click(t, tt, "Make it a new task")
	if a.tasks.to != "" || a.tasksUI.draft != "follow up" || a.tasks.selection.Text != "context" || len(*runs) != 1 || len((*runs)[0].said) != 1 {
		t.Fatal("switching tasks lost or sent the draft")
	}
}

func TestTaskModelToolSupport(t *testing.T) {
	for _, msg := range []string{
		"HTTP 400: this model does not support tools", "Model does not support tool calls",
		"Tool calling is not supported", "tools are not supported by this model", "Tool calls are not supported",
	} {
		fix := taskFailure(i18n.CurrentTranslator(), harness.Snapshot{Err: errors.New(msg)}, true)
		if fix.Action != taskFixModel || !strings.Contains(fix.Text, "tool calls") {
			t.Errorf("%s: %+v", msg, fix)
		}
	}
	const other = "invalid arguments for tool calls"
	if fix := taskFailure(i18n.CurrentTranslator(), harness.Snapshot{Err: errors.New(other)}, true); fix.Detail != other {
		t.Fatal("hid an unrelated tool error")
	}
}

func TestTaskModelChangedAddress(t *testing.T) {
	a, _, runs := newTasksApp(t)
	p := settings.Provider{ID: "custom", Endpoint: "http://localhost:9000/v1", Model: "local"}
	a.updateSettings(func(s *settings.Settings) { providers.Put(s, p) })
	a.setTaskModel(p.ID)
	a.fixTask("", taskFixTold)
	if a.tasks.noKey || a.taskKey(a.prefs.Features.TaskModel) != "no-key" {
		t.Fatal("local model required or borrowed a key")
	}
	a.tasksUI.draft = "draft"
	a.updateSettings(func(s *settings.Settings) { providers.Remove(s, p.ID) })
	a.sendTask()
	p.Endpoint = "https://elsewhere.example/v1"
	a.updateSettings(func(s *settings.Settings) { providers.Put(s, p) })
	a.sendTask()
	if a.tasksPageModel(a.now()).Ready || a.tasksUI.draft != "draft" || len(*runs) > 0 {
		t.Fatal("a deleted or reused ID redirected the draft")
	}
	for _, bad := range []settings.Provider{
		{ID: "codex"}, {ID: "openai", APIFormat: "responses"}, {ID: "anthropic", APIFormat: "messages"},
		{ID: "custom", Endpoint: "https://x.test/v1?key=secret", Model: "m"},
		{ID: "custom", Endpoint: "http://x.test/v1", Model: "m"},
	} {
		if _, ok := taskModelOf(bad); ok {
			t.Errorf("offered unsupported route %s", bad.ID)
		}
	}
	a.setTaskModel("")
	if taskModelLabel(settings.TaskModel{Provider: taskKeyProvider, Model: harness.TaskModel}) == taskModelLabel(settings.TaskModel{}) {
		t.Fatal("saved DeepSeek setup is indistinguishable from the built-in route")
	}
	p.ID = "deepseek"
	a.updateSettings(func(s *settings.Settings) { providers.Put(s, p) })
	a.fixTask("", taskFixTold)
	a.sendTask()
	if len(*runs) != 0 || a.taskModelProblem(nil) == nil {
		t.Fatal("a third-party key could reach the official endpoint")
	}
	for _, reason := range []harness.Reason{harness.ReasonKey, harness.ReasonBalance, harness.ReasonBusy, harness.ReasonNetwork} {
		problem := taskFailure(i18n.CurrentTranslator(), harness.Snapshot{Reason: reason}, true)
		if strings.Contains(problem.Text, "DeepSeek") || problem.Action == taskFixTopUp || problem.Action == taskFixKey {
			t.Fatal("custom failure directed the user to DeepSeek")
		}
	}
}

func TestTaskModelKeyChange(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	p := settings.Provider{ID: "custom", Endpoint: "https://example.org/v1", Model: "local"}
	a.keys = &memKeys{m: map[string]string{"llm.custom": "old-key"}}
	a.updateSettings(func(s *settings.Settings) { providers.Put(s, p) })
	a.setTaskModel(p.ID)
	a.fixTask("", taskFixTold)
	item := send(t, a, tt, "first")
	for i, key := range []string{"replacement-key", ""} {
		a.provDlg = providerDialog{kind: local.LLM, id: p.ID, exists: true}
		d := &a.provDlg
		d.endpoint, d.model, d.key, d.removeKey = p.Endpoint, p.Model, key, key == ""
		a.saveProviderDialog()
		frames(tt)
		if value, err := a.keys.Get("llm.custom"); err != nil || value != key {
			t.Fatal("key change failed", d.err)
		}
		if item.run == nil {
			t.Fatal("key change interrupted an active turn")
		}
		answer(a, item, "finished")
		a.talkToTask(item.id)
		a.tasksUI.draft = "next"
		a.sendTask()
		frames(tt)
		if key == "" {
			key = "no-key"
		}
		if len(*runs) != i+2 || (*runs)[i+1].cfg.ID != "s1" || !slices.Equal((*runs)[i+1].cfg.Env, []string{harness.CompatibleKeyEnv + "=" + key}) {
			t.Fatal("reused a credential after it changed")
		}
	}
}

func TestTaskModelFromDraft(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	a.keys = &memKeys{m: map[string]string{"llm.custom": "saved-key"}}
	p := settings.Provider{ID: "custom", Endpoint: "https://one.example/v1", Model: "example/chat"}
	a.updateSettings(func(s *settings.Settings) { providers.Put(s, p); s.Features.TaskTold = false })
	a.tasksShown()
	a.tasksUI.draft = "read notes"
	click(t, tt, "Choose task model")
	click(t, tt, setupName(local.LLM, p))
	if !hasExact(tt, "The model must support streaming and tool calls.") {
		t.Fatal("missing short task model hint")
	}
	if a.prefs.Features.TaskModel.Provider != p.ID || a.tasks.noKey || a.provDlg.open || !has(tt, p.Endpoint) || !has(tt, "Got it") || a.tasksUI.draft != "read notes" || len(*runs) != 0 {
		t.Fatal("selecting a configured model should keep the draft and ask before sending")
	}
}

func TestTaskModelAddFromDraft(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	a.keys = &memKeys{m: map[string]string{}}
	a.tasksShown()
	a.tasksUI.draft = "read notes"
	click(t, tt, "Choose task model")
	click(t, tt, "Add another model…")
	if a.shownPath() != remotePath || a.provDlg.open || !has(tt, "OpenAI Chat Completions API, streaming and tool calls") {
		t.Fatalf("expected Language models with task requirements: %q", tt.Texts())
	}
	scrollSettingsToText(tt, "OpenAI")
	clickControl(t, tt, "OpenAI")
	d := &a.provDlg
	if !d.open || d.id != "openai" || d.model == "" || d.model == otherModel() {
		t.Fatalf("missing preset: %q %q %q", d.id, d.model, d.endpoint)
	}
	model := d.model
	const endpoint = "https://api.openai.com/v1"
	d.key = "new-key"
	click(t, tt, "Save")
	clickControl(t, tt, "Back to Settings")
	click(t, tt, "Vocode")
	if a.shownPath() != tasksPath || a.prefs.Features.TaskModel.Provider != "" || a.tasksUI.draft != "read notes" || len(*runs) != 0 {
		t.Fatal("saving a service changed the task or lost its draft")
	}
	click(t, tt, "Choose task model")
	click(t, tt, setupName(local.LLM, settings.Provider{ID: "openai", Model: model}))
	m := a.prefs.Features.TaskModel
	if m.Provider != "openai" || m.Model != model || m.BaseURL != endpoint || a.prefs.Features.TaskTold || !has(tt, "Got it") || a.tasksUI.draft != "read notes" || len(*runs) != 0 {
		t.Fatalf("selected model or draft: %v %q", m, tt.Texts())
	}
	click(t, tt, "Got it")
	click(t, tt, "Send")
	if len(*runs) != 1 || (*runs)[0].cfg.BaseURL != endpoint || !slices.Equal((*runs)[0].cfg.Env, []string{harness.CompatibleKeyEnv + "=new-key"}) {
		t.Fatal("first task used the wrong service or key")
	}
}

func TestTaskModelSwitchFromDraft(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	first := settings.Provider{ID: "custom", Endpoint: "http://localhost:9000/v1", Model: "local-model"}
	second := settings.Provider{ID: "custom-2", Endpoint: "http://localhost:9001/v1", Model: first.Model}
	a.updateSettings(func(s *settings.Settings) {
		providers.Put(s, first)
		providers.Put(s, second)
	})
	a.navigate("/home")
	a.navigate(remotePath)
	frames(tt)
	if has(tt, "Task models must support") {
		t.Fatal("task requirements leaked into ordinary Language models settings")
	}
	a.navigate(tasksPath)
	a.tasksUI.draft = "read notes"
	frames(tt)
	clickControl(t, tt, "Choose task model")
	if !has(tt, setupName(local.LLM, first)) || !has(tt, setupName(local.LLM, second)) || !has(tt, "Add another model…") {
		t.Fatalf("missing models: %q", tt.Texts())
	}
	secondModel, _ := taskModelOf(second)
	secondLabel := a.taskModelDisplayLabel(secondModel)
	click(t, tt, secondLabel)
	if a.prefs.Features.TaskModel.Provider != second.ID || a.tasksPageModel(a.now()).ModelLabel != secondLabel || a.tasksUI.draft != "read notes" || len(*runs) != 0 {
		t.Fatal("same-named models must preserve the selected service and draft")
	}
	clickControl(t, tt, "Choose task model")
	click(t, tt, "Add another model…")
	if a.shownPath() != remotePath || a.provDlg.open || a.tasksUI.draft != "read notes" {
		t.Fatal("add should open Language models without changing the draft")
	}
}

func TestTaskFlashAliases(t *testing.T) {
	a, _, _ := newTasksApp(t)
	a.keys = &memKeys{m: map[string]string{"llm.deepseek": "test-key"}}
	for _, name := range []string{"", "deepseek-v4-flash", "deepseek-flash"} {
		p := settings.Provider{ID: taskKeyProvider, Model: name}
		a.updateSettings(func(s *settings.Settings) { providers.Put(s, p) })
		m, ok := taskModelOf(p)
		if !ok || !officialTaskFlash(m) || setupModel(local.LLM, p) != "deepseek-flash" {
			t.Fatalf("unexpected Flash setup: %+v", m)
		}
		for _, selected := range []settings.TaskModel{{}, m} {
			a.updateSettings(func(s *settings.Settings) { s.Features.TaskModel = selected })
			state := a.tasksSettingsModel()
			if len(state.Models) != 1 || state.Models[0].Code != selected.Provider || state.Model != "DeepSeek" || state.Models[0].Label != state.Model {
				t.Fatalf("Flash options: %+v (%s)", state.Models, state.Model)
			}
			if problem := a.taskModelProblem(&taskItem{model: selected}); problem != nil {
				t.Fatalf("cannot resume original session: %+v", problem)
			}
		}
	}
	p := settings.Provider{ID: taskKeyProvider, Endpoint: "https://example.org/v1", Model: harness.TaskModel}
	a.updateSettings(func(s *settings.Settings) { providers.Put(s, p) })
	if len(a.taskModelOptions(false)) != 2 || a.taskModelProblem(nil) == nil {
		t.Fatal("merged another destination or accepted a changed address")
	}
}

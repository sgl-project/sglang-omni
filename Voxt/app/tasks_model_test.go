package main

import (
	"encoding/json"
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
	click(t, tt, "Change…")
	if err := tt.ClickControl("Task model"); err != nil {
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
	a.settingsOpen = false
	frames(tt)
	if !has(tt, "https://example.org/v1") || !has(tt, "Got it") {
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
	if len(*runs) != 1 || a.tasksUI.draft != "follow up" || a.taskModelProblem(saved.item()) == nil {
		t.Fatal("history crossed services")
	}
	a.setTaskModel(p.ID)
	a.fixTask("", taskFixTold)
	a.sendTask()
	if len(*runs) != 2 || (*runs)[1].cfg.ID != "s1" || (*runs)[1].cfg.Model != p.Model {
		t.Fatal("did not resume the original session")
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
	click(t, tt, "example/chat · Configured")
	if a.prefs.Features.TaskModel.Provider != p.ID || a.tasks.noKey || a.provDlg.open || !has(tt, p.Endpoint) || !has(tt, "Got it") || a.tasksUI.draft != "read notes" || len(*runs) != 0 {
		t.Fatal("selecting a configured model should keep the draft and ask before sending")
	}
}

func TestTaskModelAddFromDraft(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	a.keys = &memKeys{m: map[string]string{}}
	a.tasksShown()
	a.tasksUI.draft = "read notes"
	open := func() {
		click(t, tt, "Choose task model")
		click(t, tt, "Add another model…")
		if !a.provDlg.open || !has(tt, "Model ID") || !has(tt, "Address") || !has(tt, "API key") || !has(tt, "streaming and tool calls") {
			t.Fatalf("missing task model setup: %q", tt.Texts())
		}
	}
	open()
	a.provDlg.key = "discard"
	click(t, tt, "Cancel")
	if a.shownPath() != tasksPath || a.tasksUI.draft != "read notes" || len(a.prefs.Providers.LLM) != 0 {
		t.Fatal("cancel changed the draft or saved a service")
	}
	open()
	d := &a.provDlg
	id := d.id
	d.endpoint, d.customModel, d.key = "http://example.org/v1", "example/chat", "new-key"
	click(t, tt, "Save")
	if !d.open || d.err == "" || a.taskKey(settings.TaskModel{Provider: id}) == "new-key" {
		t.Fatal("unsafe address accepted")
	}
	d.endpoint = "https://example.org/v1"
	click(t, tt, "Save")
	m := a.prefs.Features.TaskModel
	if d.open || a.shownPath() != tasksPath || m.Provider != id || m.Model != "example/chat" || a.taskKey(m) != "new-key" || a.prefs.Features.TaskTold || !has(tt, "Got it") || a.tasksUI.draft != "read notes" || len(*runs) != 0 {
		t.Fatalf("saved model or draft: %v %q", m, tt.Texts())
	}
	click(t, tt, "Got it")
	click(t, tt, "Send")
	if len(*runs) != 1 || (*runs)[0].cfg.BaseURL != "https://example.org/v1" || !slices.Equal((*runs)[0].cfg.Env, []string{harness.CompatibleKeyEnv + "=new-key"}) {
		t.Fatal("first task used the wrong service or key")
	}
}

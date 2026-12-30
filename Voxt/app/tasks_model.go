package main

import (
	"net/url"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

const (
	taskKeyEnv      = "DEEPSEEK_API_KEY"
	taskKeyProvider = "deepseek"
)

// A task can send file contents. Only allow HTTPS or a server on this Mac,
// with no credentials or query parameters in the address.
func taskModelOf(p settings.Provider) (settings.TaskModel, bool) {
	pr, err := providers.Config(p).Resolve()
	if err != nil || pr.SignIn || pr.API != "" || pr.DefaultModel == "" {
		return settings.TaskModel{}, false
	}
	u, err := url.Parse(pr.BaseURL)
	if err != nil || u.Hostname() == "" || u.RawQuery != "" || u.ForceQuery || u.Fragment != "" ||
		strings.Contains(pr.BaseURL, "\\") || u.Scheme != "https" && !core.IsLoopback(u.Hostname()) {
		return settings.TaskModel{}, false
	}
	return settings.TaskModel{Provider: p.ID, BaseURL: pr.BaseURL, Model: pr.DefaultModel}, true
}

func officialTaskFlash(m settings.TaskModel) bool {
	official, _ := llm.LookupPreset(taskKeyProvider)
	return m.Provider == taskKeyProvider && m.BaseURL == official.BaseURL && (m.Model == "deepseek-flash" || m.Model == "deepseek-v4-flash")
}

func taskModelLabel(m settings.TaskModel) string {
	if m.Provider == "" || officialTaskFlash(m) {
		return "DeepSeek"
	}
	name := setupName(local.LLM, settings.Provider{ID: m.Provider, Model: m.Model, Endpoint: m.BaseURL})
	if m.Provider == taskKeyProvider {
		// The built-in route and the saved setup can share a name.
		return i18n.T("%s (configured)", name)
	}
	return name
}

const addTaskModel = "add-model"

// taskModelDisplayLabel is taskModelLabel with the endpoint host appended
// when two ready models share the same display name.
func (a *app) taskModelDisplayLabel(m settings.TaskModel) string {
	label := taskModelLabel(m)
	if m.Provider == "" {
		return label
	}
	count := 0
	for _, p := range providers.Ready(a.prefs, func(id string) bool { return a.hasKey(local.LLM, id) }) {
		if other, ok := taskModelOf(p); ok && taskModelLabel(other) == label {
			count++
		}
	}
	if count > 1 && llm.IsCustom(m.Provider) {
		if host := customServiceEndpointHost(settings.Provider{ID: m.Provider, Endpoint: m.BaseURL}); host != "" {
			return label + " @ " + host
		}
	}
	return label
}

func (a *app) taskModelOptions(firstRun bool) []settingsLanguageViewState {
	label := taskModelLabel(settings.TaskModel{})
	if firstRun {
		label = i18n.T("DeepSeek, add API key…")
	}
	options := []settingsLanguageViewState{{Label: label}}
	ready := providers.Ready(a.prefs, func(id string) bool { return a.hasKey(local.LLM, id) })
	for _, p := range ready {
		if m, ok := taskModelOf(p); ok {
			// Keep the selected binding while showing just one official Flash entry.
			if officialTaskFlash(m) && !firstRun {
				if a.prefs.Features.TaskModel == m {
					options[0].Code = p.ID
				}
				continue
			}
			options = append(options, settingsLanguageViewState{Code: p.ID, Label: a.taskModelDisplayLabel(m)})
		}
	}
	return options
}

func (a *app) chooseTaskModel(id string) {
	if a.tasksBusy() {
		return
	}
	switch {
	case id == "" && a.tasks.noKey && a.prefs.Features.TaskModel.Provider == "":
		a.fixTask("", taskFixKey)
	case id == addTaskModel:
		a.fixTask("", taskFixService)
	default:
		a.setTaskModel(id)
	}
}

func (a *app) selectableTaskModel(id string) (settings.TaskModel, bool) {
	if id == "" {
		return settings.TaskModel{}, true // Built-in DeepSeek is always in the picker.
	}
	p, exists := providers.Setup(a.prefs, id)
	if !exists || a.setupMissing(local.LLM, p) != "" {
		return settings.TaskModel{}, false
	}
	return taskModelOf(p)
}

func (a *app) setTaskModel(id string) {
	if a.tasksBusy() {
		return
	}
	model, ok := a.selectableTaskModel(id)
	if !ok || model == a.prefs.Features.TaskModel {
		return
	}
	a.closeIdleTaskRuns()
	a.updateSettings(func(s *settings.Settings) {
		s.Features.TaskModel = model
		s.Features.TaskTold = false
	})
	a.tasks.problem = nil
	a.tasksShown()
	a.syncTaskPanel()
}

func (a *app) taskModelInput(in *tasksViewStateInput) {
	in.ModelProblem = a.taskModelProblem(a.task(in.To))
	if m := a.prefs.Features.TaskModel; m.Provider != "" {
		in.Model, in.Address = m.Model, m.BaseURL
		if officialTaskFlash(m) {
			in.Model = "deepseek-flash"
		}
	}
	if in.To == "" && !in.Missing && in.ModelProblem == nil && !a.tasksBusy() {
		in.ModelLabel = a.taskModelDisplayLabel(a.prefs.Features.TaskModel)
		in.Models = append(a.taskModelOptions(in.NoKey && in.Model == ""), settingsLanguageViewState{Code: addTaskModel, Label: i18n.T("Add another model…")})
	}
}

// Check the saved destination again before releasing any key. Custom IDs
// may be recycled after a provider was removed.
func (a *app) taskModelProblem(item *taskItem) *taskFixViewState {
	// A conversation stays with what began it.
	if item != nil && item.sglive != a.tasks.sglive {
		return &taskFixViewState{Text: i18n.T("The original model is no longer available. Start a new task instead."), Warn: true, Progress: -1}
	}
	if a.tasks.sglive {
		return nil // the gateway has its own model
	}
	model := a.prefs.Features.TaskModel
	var message string
	switch {
	case item != nil && item.model != model:
		if available, ok := a.selectableTaskModel(item.model.Provider); !ok || available != item.model {
			return &taskFixViewState{Text: i18n.T("The original model is no longer available. Start a new task instead."), Warn: true, Progress: -1}
		}
		message = i18n.T("To continue this task, switch back to %s in Settings › General.", taskModelLabel(item.model))
		if item.model.BaseURL != "" {
			message += " " + item.model.BaseURL
		}
	case model.Provider != "":
		p, exists := providers.Setup(a.prefs, model.Provider)
		if current, ok := taskModelOf(p); !exists || !ok || current != model {
			message = i18n.T("The selected model or address changed. Choose a model again in Settings › General.")
		}
	default:
		// The official route shares llm.deepseek with Language models.
		// Never give the official service a key saved for another host.
		if p, exists := providers.Setup(a.prefs, taskKeyProvider); exists {
			pr, err := providers.Config(p).Resolve()
			official, _ := llm.LookupPreset(taskKeyProvider)
			if err != nil || pr.BaseURL != official.BaseURL {
				message = i18n.T("DeepSeek uses a custom address. Choose that model in Settings › General or restore the official address in Models.")
			}
		}
	}
	if message == "" {
		return nil
	}
	return &taskFixViewState{Text: message, Button: i18n.T("Task model"), Action: taskFixModel, Progress: -1, Warn: true}
}

func (a *app) taskKeyChanged(account string) {
	if account == providers.Account(local.LLM, taskKeyID(a.prefs.Features.TaskModel)) {
		a.tasks.keyVersion++
	}
}

func taskKeyID(model settings.TaskModel) string {
	if model.Provider == "" {
		return taskKeyProvider
	}
	return model.Provider
}

// Called off the UI thread with the model captured at Send.
func (a *app) taskKey(model settings.TaskModel) string {
	if a.tasks.sglive {
		return "no-key" // and no saved key goes near it
	}
	if a.keys == nil {
		return ""
	}
	id := taskKeyID(model)
	key, err := a.keys.Get(providers.Account(local.LLM, id))
	if err != nil {
		return ""
	}
	if key == "" && model.Provider != "" {
		// pi-ai requires a nonempty credential even for a keyless server.
		if preset, ok := llm.LookupPreset(id); ok && preset.KeyOptional {
			return "no-key"
		}
	}
	return key
}

package main

// The model for SGLive: any model of a service with a saved key, once a test
// picture has shown that the model sees.

import (
	"context"
	"math"
	"net/http"
	"slices"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// pictureAnswerSlow is an answer time that makes work of many steps tiresome.
const pictureAnswerSlow = 10 * time.Second

// runPictureTest is providers.TestPictures; tests replace it.
var runPictureTest = providers.TestPictures

// pictureCheck is one check of a chosen model. SGLive gets the model only
// after it named the colours of the test picture.
type pictureCheck struct {
	model   settings.TaskModel
	running bool
	cancel  context.CancelFunc
	result  providers.TestResult
	detail  string // the error for the ⓘ, without the key
	moved   bool   // the service was changed while the check ran
}

// pictureProvider is the service of m without the request settings of the text
// clean-up, which are not for SGLive.
func pictureProvider(m settings.TaskModel) settings.Provider {
	return settings.Provider{ID: m.Provider, Endpoint: m.BaseURL, Model: m.Model}
}

// pictureClient reaches a model as SGLive does: without the proxy that is set in Voxt.
func pictureClient() *http.Client {
	return unboundedHeaders(models.NewHTTPClient(models.ProxyFor("", nil, systemProxy)))
}

func pictureModelCode(m settings.TaskModel) string { return m.Provider + " " + m.Model }

func pictureModelLabel(m settings.TaskModel) string {
	return setupName(local.LLM, settings.Provider{ID: m.Provider, Model: m.Model})
}

// pictureModels are the models offered for SGLive: of each service that is
// ready, its own model, then those of its preset.
func (a *app) pictureModels() []settings.TaskModel {
	var models []settings.TaskModel
	for _, p := range providers.Ready(a.prefs, func(id string) bool { return a.hasKey(local.LLM, id) }) {
		preset, _ := llm.LookupPreset(p.ID)
		for _, name := range append([]string{providers.Model(p)}, preset.Models...) {
			p.Model = name
			model, ok := taskModelOf(p)
			if ok && !slices.ContainsFunc(models, func(m settings.TaskModel) bool { return pictureModelLabel(m) == pictureModelLabel(model) }) {
				models = append(models, model)
			}
		}
	}
	return models
}

// pictureModelStands reports whether m's service is still saved with the same
// address, so that its key may go there.
func (a *app) pictureModelStands(m settings.TaskModel) bool {
	p, exists := providers.Setup(a.prefs, m.Provider)
	p.Model = m.Model
	now, ok := taskModelOf(p)
	return exists && ok && now == m && a.setupMissing(local.LLM, p) == ""
}

func (a *app) setSGLiveModel(code string) {
	models := a.pictureModels()
	i := slices.IndexFunc(models, func(m settings.TaskModel) bool { return pictureModelCode(m) == code })
	if i < 0 {
		return
	}
	a.stopPictureCheck()
	if models[i] != a.prefs.Features.SGLive.Model {
		a.checkPictureModel(models[i])
	}
}

func (a *app) retryPictureCheck() {
	if check := a.pictureCheck; check != nil && !check.running {
		a.setSGLiveModel(pictureModelCode(check.model))
	}
}

func (a *app) stopPictureCheck() {
	if check := a.pictureCheck; check != nil {
		check.cancel()
		a.pictureCheck = nil
	}
}

func (a *app) checkPictureModel(model settings.TaskModel) {
	ctx, cancel := context.WithCancel(context.Background())
	check := &pictureCheck{model: model, running: true, cancel: cancel}
	a.pictureCheck = check
	p := pictureProvider(model)
	keys, client, logs := a.keys, pictureClient(), a.logs
	a.async(func() {
		defer cancel()
		key, err := keys.Get(providers.Account(local.LLM, p.ID))
		result := providers.TestResult{Err: err}
		if err == nil {
			result = runPictureTest(ctx, p, key, client)
		}
		if ctx.Err() == nil && logs != nil {
			level, message := providers.PicturesLog(p, result, key)
			logs.Append(core.LogEntry{Time: time.Now(), Level: core.Severity(level), Source: "app", Message: message})
		}
		a.post(func() {
			if a.pictureCheck != check {
				return // another choice came after this one
			}
			check.running, check.result, check.detail = false, result, providers.ErrorLog(result.Err, key)
			check.moved = !a.pictureModelStands(model)
			if result.Err == nil && !check.moved {
				a.updateSGLive(func(s *settings.SGLive) { s.Model = model })
			}
		})
	})
}

// sgliveCheckViewState says what a check came to. Warn: the model was not chosen.
type sgliveCheckViewState struct {
	Text    string `json:"text"`
	Detail  string `json:"detail,omitempty"`
	Warn    bool   `json:"warn,omitempty"`
	Running bool   `json:"running,omitempty"`
	Retry   bool   `json:"retry,omitempty"`
}

func buildSGLiveCheckViewState(translator *i18n.Translator, check *pictureCheck) *sgliveCheckViewState {
	if check == nil {
		return nil
	}
	service, name := lookupService(local.LLM, check.model.Provider).name, check.model.Model
	seconds := int(math.Ceil(check.result.Latency.Seconds()))
	failed := &sgliveCheckViewState{Warn: true, Retry: true, Detail: check.detail}
	switch code := llm.Code(check.result.Err); {
	case check.running:
		return &sgliveCheckViewState{Text: translator.T("Checking whether %s can see pictures…", name), Running: true}
	case check.moved:
		return &sgliveCheckViewState{Text: translator.T("%s was changed during the check. Choose a model again.", service), Warn: true}
	case check.result.Err == nil && check.result.Latency >= pictureAnswerSlow:
		return &sgliveCheckViewState{Text: translator.T("%s can see pictures, but took %d seconds to answer. SGLive will be slow.", name, seconds)}
	case check.result.Err == nil:
		return &sgliveCheckViewState{Text: translator.T("%s can see pictures.", name)}
	case code == llm.CodeNoImages:
		failed.Text = translator.T("%s cannot see pictures. Choose another model.", name)
	case code == llm.CodeNetwork:
		failed.Text = translator.T("No connection to %s, so SGLive cannot use %s. Check the network or the server, or choose another model in Settings → SGLive.", service, name)
	case code == llm.CodeAuth || code == llm.CodeNoKey:
		failed.Text = translator.T("%s refused the API key. Check it in Settings → Language models.", service)
	case code == llm.CodeAddress:
		failed.Text = translator.T("Nothing answers at the address of %s. Check it in Settings → Language models.", service)
	case code == llm.CodeTimeout:
		failed.Text = translator.T("%s gave no answer within %d seconds, so it was not chosen.", name, seconds)
	case code == llm.CodeModelNotFound:
		failed.Text = translator.T("%s does not have %s. Choose another model in Settings → SGLive.", service, name)
	case code == llm.CodeEmpty:
		failed.Text = translator.T("%s gave an empty answer, so it was not chosen.", name)
	case code == "": // no request went out
		failed.Text = translator.T("Voxt could not read the saved API key of %s.", service)
	default:
		failed.Text = translator.T("%s did not accept the test request. This does not mean that %s cannot see pictures. See ⓘ for the reason.", service, name)
	}
	return failed
}

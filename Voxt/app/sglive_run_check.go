package main

// While the bar opens, one small request to its model and one to its recognizer
// show whether they work (docs/sglive.md). A failure that stays closes the bar with
// one sentence. One that may pass is left to the user's first request, and a slow
// answer only gets a notice.

import (
	"context"
	"errors"
	"net"
	"net/http"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// checkSGLiveModel sends the test picture of the settings to m, once for each open.
// The start does not wait for it. ctx is the one of the bar's run.
func (a *app) checkSGLiveModel(ctx context.Context, m settings.TaskModel, key string) {
	p, client, test := pictureProvider(m), pictureClient(), runPictureTest
	go func() {
		result := test(ctx, p, key, client)
		if ctx.Err() != nil {
			return
		}
		a.logSGLive(providers.PicturesLog(p, result, key))
		if action := sgliveModelAction(result.Err); action != "" {
			said := buildSGLiveCheckViewState(i18n.CurrentTranslator(), &pictureCheck{model: m, result: result})
			a.post(func() { a.sgliveCannotWork(ctx, said.Text, action) })
		} else if slow(result.Err) {
			a.post(func() { a.sgliveSlow(ctx, pictureModelLabel(m), actionSGLive) })
		}
	}()
}

// sgliveModelAction is where the user changes what is wrong with the model; "" if
// it works, or may work at the first request.
func sgliveModelAction(err error) string {
	switch llm.Code(err) {
	case llm.CodeAuth, llm.CodeNoKey, llm.CodeAddress:
		return actionLanguage
	case llm.CodeModelNotFound:
		return actionSGLive
	case llm.CodeNetwork:
		if notConnected(err) {
			return actionSGLive
		}
	}
	return ""
}

// notConnected reports that no connection came about, not that one was slow or broke.
func notConnected(err error) bool {
	var op *net.OpError
	return errors.As(err, &op) && (op.Op == "dial" || op.Op == "proxyconnect") && !op.Timeout()
}

// slow reports that a service gave no answer in time. It may work at the first request.
func slow(err error) bool {
	var timed net.Error // context.DeadlineExceeded is one too
	return llm.Code(err) == llm.CodeTimeout || errors.As(err, &timed) && timed.Timeout()
}

// checkSGLiveSpeech checks the recognizer: a service with the connection test of
// its settings, which sends silence, and one on this Mac by loading it, which the
// first utterance needs anyway.
func (a *app) checkSGLiveSpeech(ctx context.Context) {
	id, name, _, _ := a.sgliveRecognizer()
	recognizers := a.local
	check := func() string { return a.localSpeechProblem(ctx, recognizers, id, name) }
	if _, service := providers.LookupSpeech(id); service {
		p, _ := a.setupOf(local.ASR, id)
		test := runSpeechTest
		check = func() string { return a.speechServiceProblem(ctx, p, test) }
	}
	go func() {
		if problem := check(); problem != "" && ctx.Err() == nil {
			a.post(func() {
				// Another recognizer on this Mac takes over without a new bar.
				if now, _, _, _ := a.sgliveRecognizer(); now == id {
					a.sgliveCannotWork(ctx, problem, actionModels)
				}
			})
		}
	}()
}

func (a *app) speechServiceProblem(ctx context.Context, p settings.Provider, test func(context.Context, settings.Provider, string, *http.Client) providers.TestResult) string {
	key, err := a.keys.Get(providers.Account(local.ASR, p.ID))
	if err != nil {
		a.logSGLive("warning", "the key of the speech service could not be read: "+err.Error())
		return "" // the Keychain may give it at the first utterance
	}
	result := test(ctx, p, key, a.remoteHTTP.Load())
	if ctx.Err() != nil {
		return ""
	}
	a.logSGLive(providers.SpeechTestLog(p, result, key))
	name := setupName(local.ASR, p)
	switch kind := asr.KindOf(result.Err); {
	case kind == asr.KindAuth:
		return i18n.T("%s refused the API key, so SGLive cannot hear you. Check it in Settings › AI and speech.", name)
	case kind == asr.KindConfig:
		return i18n.T("%s is not set up correctly, so SGLive cannot hear you. Check its address and model in Settings › AI and speech.", name)
	case kind == asr.KindNetwork && notConnected(result.Err):
		return i18n.T("No connection to %s, so SGLive cannot hear you. Check the network, or its address in Settings › AI and speech.", name)
	}
	if slow(result.Err) {
		a.post(func() { a.sgliveSlow(ctx, name, actionModels) })
	}
	return ""
}

func (a *app) localSpeechProblem(ctx context.Context, recognizers local.Services, id, name string) string {
	recognizer, _, err := recognizers.ASR(ctx, id)
	if loads, ok := recognizer.(interface{ Load(context.Context) error }); ok && err == nil {
		err = loads.Load(ctx)
	}
	if err == nil || ctx.Err() != nil {
		return ""
	}
	a.logSGLive("warning", "the speech model "+id+" does not work: "+err.Error())
	return i18n.T("%s could not be loaded, so SGLive cannot hear you. Check it in Settings › AI and speech.", name)
}

// sgliveCannotWork closes the bar of ctx, if it is still there, and says why.
func (a *app) sgliveCannotWork(ctx context.Context, problem, action string) {
	if ctx.Err() == nil {
		a.closeSGLive()
		a.sgliveStopped(&sgliveTrouble{text: problem, action: action, failed: true})
	}
}

// sgliveSlow says so and leaves the bar of ctx open.
func (a *app) sgliveSlow(ctx context.Context, name, action string) {
	if ctx.Err() == nil {
		text := i18n.T("%s has not answered yet. You can use SGLive, but the first answer may take long.", name)
		a.showNotice(sessionNotice{text: text, action: action, warn: true, hold: 2 * noticeTime})
	}
}

// hearOrTell is hearForSGLive for one bar. The first failure also gets a notice with
// the way to the settings: the bar itself can only say that it did not work.
func (a *app) hearOrTell(bar context.Context) func(context.Context, []byte, string) (string, error) {
	told := false // main thread only
	return func(ctx context.Context, wav []byte, words string) (string, error) {
		text, err := a.hearForSGLive(ctx, wav, words)
		if err != nil && !errors.Is(ctx.Err(), context.Canceled) {
			a.post(func() {
				if bar.Err() != nil || told || a.bar.view.Phase != sgliveOpen {
					return
				}
				told = true
				problem := &session.Problem{Code: session.ProblemASR, Err: err}
				if errors.Is(err, session.ErrNoASR) {
					problem.Code = session.ProblemNoASR
				}
				text, more, action := sessionProblemText(problem)
				a.showNotice(sessionNotice{text: text, more: more, action: action, hold: 2 * noticeTime})
			})
		}
		return text, err
	}
}

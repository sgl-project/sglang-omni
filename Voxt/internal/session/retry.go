package session

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// RetryRequest asks for a history entry to be made again from its
// recording.
type RetryRequest struct {
	Entry store.Entry
	// OnStage is told when recognition (Recognizing) and the language
	// model (Composing) start, on Retry's goroutine; nil: nobody.
	OnStage func(State)
	// OnDraft is told the language model's answer so far as it streams
	// (it starts over when the model is asked again), on Retry's
	// goroutine; nil: nobody.
	OnDraft func(string)
}

// ErrNoRecording: the entry kept no recording to retry.
var ErrNoRecording = errors.New("session: the entry kept no recording")

// ErrEntryDeleted: the entry was deleted while its retry ran. Its own
// error, as a model the service does not know is a core.ErrNotFound too.
var ErrEntryDeleted = errors.New("session: the entry was deleted")

// Retry makes a history entry again from its recording (behavior.md
// 5.20a): recognition as a whole recording, then the feature's language
// model step with the settings as they are now (Transcribe's clean-up,
// Translate into the entry's target, Rewrite of the entry's selection),
// with the entry's app enhancement group. Nothing is inserted. The entry
// is updated in place: done with its new texts and times, or failed with
// the new error; one that had a result keeps it when the retry fails. A success drops a recording kept only for the retry
// (store.Entry.AudioUntil) when the settings keep no recordings. It
// runs beside any session (it never takes the Manager's), blocking; it
// returns the entry as written. An entry deleted meanwhile stays deleted
// (ErrEntryDeleted).
func (m *Manager) Retry(ctx context.Context, req RetryRequest) (store.Entry, error) {
	cfg := m.cfg
	e := req.Entry
	if cfg.History == nil {
		return e, errors.New("session: no history")
	}
	if e.Audio == "" {
		return e, ErrNoRecording
	}
	raw, err := os.ReadFile(cfg.History.AudioPath(e.Audio))
	if err != nil {
		return e, fmt.Errorf("%w: %v", ErrNoRecording, err)
	}
	pcm, rate, ch, err := asr.ReadWAV(raw)
	if err != nil || rate != asr.SampleRate || ch != 1 {
		return e, fmt.Errorf("%w: not a 16 kHz mono recording (%v)", ErrNoRecording, err)
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	r := &run{m: m, id: e.ID, req: StartRequest{Kind: e.Kind}, settings: cfg.Settings(), ctx: ctx, cancel: cancel, llmCtx: ctx,
		stop: make(chan struct{}), recorded: make(chan struct{}), pcm: newPCMBuffer(), target: e.TargetLang, typed: e.TypedText, historyRetry: true, onDraft: req.OnDraft}
	r.pcm.data = pcm // Retry already owns the full recording read from history.
	r.retryScene(e)
	stage := func(st State) {
		if req.OnStage != nil {
			req.OnStage(st)
		}
	}
	r.logf("info", "retry of a %s entry: %v of audio", e.Kind, asr.Duration(pcm, asr.SampleRate).Round(time.Millisecond))
	start := r.now()
	out, err := r.retry(e, pcm, stage)
	if err != nil && e.Status == store.StatusDone && e.Result != "" {
		r.logf("warning", "retry failed, the entry keeps its result: %v", err)
		return e, err
	}
	out.TotalMS = r.now().Sub(start).Milliseconds()
	if err != nil {
		r.logf("warning", "retry failed: %v", err)
		out.Status, out.Error = store.StatusFailed, err.Error()
	} else {
		out.Status = store.StatusDone // Error: a clean-up's failure, the text going on as recognised
		if !out.AudioUntil.IsZero() {
			if !r.settings.Privacy.KeepAudio {
				_ = os.Remove(cfg.History.AudioPath(out.Audio))
				out.Audio = ""
			}
			out.AudioUntil = time.Time{}
		}
		r.logf("info", "retry done in %v", time.Duration(out.TotalMS)*time.Millisecond)
	}
	pctx, pcancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer pcancel()
	switch perr := cfg.History.Update(pctx, out); {
	case errors.Is(perr, core.ErrNotFound):
		r.logf("info", "retry: the entry was deleted meanwhile")
		err = ErrEntryDeleted
	case perr != nil:
		r.logf("error", "history: %v", perr)
		if err == nil {
			err = perr
		}
	}
	return out, err
}

// retryScene matches the recorded app and browser host. History keeps no
// URL path, so Transcribe retains a recorded URL group when losing it would
// change its current clean-up choice. Other features keep host/app matching.
func (r *run) retryScene(e store.Entry) {
	r.sc.done = make(chan struct{})
	app := proto.App{BundleID: e.AppBundle, Name: e.AppName}
	r.req.Target = app
	global := appctx.Match{Source: appctx.SourceGlobal, App: app}
	cfg := r.m.cfg.Scene
	if cfg == nil || cfg.Rules == nil || e.AppBundle == "" {
		r.setScene(global, false)
		return
	}
	rules, on := cfg.Rules()
	if !on {
		r.setScene(global, false)
		return
	}
	in := appctx.Context{App: app}
	if e.URLHost != "" {
		in.Browser, in.URL = true, "https://"+e.URLHost
	}
	match := appctx.Resolve(rules, in, string(e.Kind))
	if e.Kind == store.KindTranscribe && !r.req.aside() && !r.req.Try && e.RuleSource == string(appctx.SourceURL) {
		global := r.settings.Features.Transcribe.Enhance
		cleanup := global
		if match.Matched() {
			cleanup = match.Group.TranscribeCleanup.Enabled(global)
		}
		// Keep the existing scene/prompt match when the clean-up choices agree.
		if g, ok := rules.Group(e.RuleID); ok && g.Enabled && g.Features.Has(string(e.Kind)) && g.TranscribeCleanup.Enabled(global) != cleanup {
			match = appctx.Match{Source: appctx.SourceURL, Group: &g, App: app, Host: e.URLHost}
		}
	}
	r.setScene(match, false)
}

// cleanDictation is a finished dictation's clean-up: by the first model that
// answers, with the snippets in place.
func (r *run) cleanDictation(text string) (string, error) {
	cleaned, _, err := r.cleanUp(text, nil)
	for r.useFallback(err) && r.swapFallback(err) {
		cleaned, _, err = r.cleanUp(text, nil)
	}
	return r.expandSnippets(text, cleaned), err
}

// retry is Retry's work: e with its new texts, models and times, or the
// first error (e as far as it got).
func (r *run) retry(e store.Entry, pcm []byte, stage func(State)) (store.Entry, error) {
	cfg := r.m.cfg
	svc, err := r.resolveServices(true)
	if err != nil {
		return e, err
	}
	r.svc = svc
	if r.settings.Dictionary.Enabled && cfg.Glossary != nil {
		r.terms, _ = cfg.Glossary(r.ctx)
	}
	if cfg.Snippets != nil {
		r.snippets, _ = cfg.Snippets(r.ctx) // none read: none applied
	}
	if p := r.lacks(); p != nil {
		return e, p.Err
	}
	ft, ok := svc.ASR.(asr.FileTranscriber)
	if !ok {
		return e, &asr.Error{Kind: asr.KindConfig, Detail: "the speech model does not take a whole recording"}
	}
	stage(Recognizing)
	e.Error = ""
	e.ASRProvider, e.ASRModel = svc.ASRInfo.ID, svc.ASRInfo.Model
	e.LLMProvider, e.LLMModel, e.LLMMS = "", "", 0
	asrStart := r.now()
	upload, speech := r.prepare(pcm)
	e.DSP, e.GainDB = r.dsp, r.gainDB
	if !speech {
		upload = pcm // the user says there is: the model gets all of it
	}
	e.SentMS = asr.Duration(upload, asr.SampleRate).Milliseconds()
	r.asrLimit = cfg.asrLimit(asr.Duration(pcm, asr.SampleRate))
	actx, acancel := context.WithTimeout(r.ctx, r.asrLimit)
	request := r.fileRequest(upload)
	request.KeepSilence = request.KeepSilence || !speech
	res, err := ft.Transcribe(actx, request)
	if err != nil && actx.Err() != nil {
		err = r.ctxErr(actx)
	}
	acancel()
	e.ASRMS = r.now().Sub(asrStart).Milliseconds()
	if err != nil {
		return e, err
	}
	raw, _ := withoutEndWord(strings.TrimSpace(r.inScript(res.Text, res.Lang)), r.endWord())
	r.logf("info", "retry: recognised %s in %v", r.logText(raw), time.Duration(e.ASRMS)*time.Millisecond)
	if raw == "" {
		return e, errors.New("nothing was recognised in the recording")
	}
	text := r.spoken(raw)
	if e.Kind == store.KindRewrite {
		e.PromptText = raw
	} else {
		e.RawText = raw
	}
	e.Result = text
	if e.Kind == store.KindTranscribe {
		if s, ok := snippet.Whole(text, r.snippets); ok { // as a session: the snippet, without the model
			e.Result = snippet.Alone(s.Text)
			return e, nil
		}
		if !r.transcribeCleanup() || svc.LLM == nil {
			e.Result = r.expandSnippets(text, text)
			return e, nil
		}
	}
	stage(Composing)
	llmStart := r.now()
	var llmErr error
	if e.Kind == store.KindTranscribe {
		e.Result, llmErr = r.cleanDictation(text)
		if llmErr != nil {
			// As a session: the text as recognised, with the warning.
			e.LLMMS = r.now().Sub(llmStart).Milliseconds()
			e.LLMProvider, e.LLMModel = r.svc.LLMInfo.ID, r.svc.LLMInfo.Model
			e.Error = llmErr.Error()
			return e, nil
		}
	} else {
		var ans compose.Answer
		if e.Kind == store.KindRewrite {
			text = r.polishInstruction(text) // as the first run did
		}
		ans, _, _, llmErr = r.askOrFallback(r.writeInput(text, e.SourceText)) // nothing is pasted: a cut-off answer only updates the entry
		e.Result, e.Title = strings.TrimSpace(ans.Content), ans.Title
		if llmErr == nil && e.Result == "" {
			llmErr = errors.New("the language model returned an empty answer")
		}
	}
	e.LLMMS = r.now().Sub(llmStart).Milliseconds()
	e.LLMProvider, e.LLMModel = r.svc.LLMInfo.ID, r.svc.LLMInfo.Model // the fallback's, when it answered
	return e, llmErr
}

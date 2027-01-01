package session

import (
	"cmp"
	"context"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// keep writes the history entry of an ended session (and its recording),
// when inHistory says so.
func (r *run) keep(s Snapshot, status store.Status) {
	cfg := r.m.cfg
	if !r.inHistory(status) {
		return
	}
	e := store.Entry{
		ID: r.id, Kind: r.kindNow(), CreatedAt: s.StartedAt, Status: status, Conversation: cmp.Or(r.req.Conversation, r.id), Replaces: r.req.Replaces,
		AppBundle: s.Target.BundleID, AppName: s.Target.Name,
		RawText: s.Raw, Result: s.Result, Title: s.Title, SourceText: s.Selection, TypedText: s.Typed, TargetLang: s.TargetLanguage,
		ASRProvider: s.ASR.ID, ASRModel: s.ASR.Model, LLMProvider: s.LLM.ID, LLMModel: s.LLM.Model,
		AudioMS: s.Timings.Audio.Milliseconds(), SentMS: s.Timings.Sent.Milliseconds(), ASRMS: s.Timings.ASR.Milliseconds(), LLMMS: s.Timings.LLM.Milliseconds(),
		TotalMS: s.Timings.Total.Milliseconds(), DSP: s.DSP, GainDB: s.GainDB,
	}
	if r.kindNow() == store.KindRewrite {
		e.PromptText, e.RawText = s.Raw, "" // the spoken instruction
	}
	if !r.usedLLM.Load() {
		e.LLMProvider, e.LLMModel = "", ""
	}
	if r.req.Text != nil || s.Timings.Audio == 0 {
		e.ASRProvider, e.ASRModel = "", "" // nothing was recognised
	}
	if m, ok := r.knownScene(); ok {
		e.URLHost = m.Host
		if m.Matched() {
			e.RuleID, e.RuleName, e.RuleSource = m.Group.ID, m.Group.Name, string(m.Source)
		}
	}
	switch {
	case s.Inserted:
		e.Delivery = "insert"
		if to := s.Landing.App; to.PID != 0 && to.PID != s.Target.PID {
			e.InsertedBundle, e.InsertedName = to.BundleID, to.Name // where it went; the app and the rule stay the start app's
		}
	case s.Card:
		e.Delivery = "card"
	}
	if s.Problem != nil && s.Problem.Err != nil {
		e.Error = s.Problem.Err.Error()
	}
	if s.Recording {
		name := r.id + ".wav"
		if err := r.pcm.saveWAV(cfg.History.AudioDir(), name); err != nil {
			r.logf("warning", "keeping the recording: %v", err)
		} else {
			e.Audio = name
			if !r.settings.Privacy.KeepAudio {
				e.AudioUntil = r.now().Add(cfg.AudioRetention)
				r.logf("info", "the recording is kept until %s, for Retry", e.AudioUntil.Format(time.DateTime))
			}
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := cfg.History.Put(ctx, e); err != nil {
		r.logf("error", "history: %v", err)
	}
}

// inHistory reports whether the session's history entry is written: not
// for a try, nor for a note saved from its recognition (the Notes page
// keeps it). A note whose recognition failed, or that was cancelled,
// keeps its entry and recording, as a dictation does.
func (r *run) inHistory(status store.Status) bool {
	if r.req.Try || r.m.cfg.History == nil || !r.settings.Privacy.KeepHistory {
		return false
	}
	return !(r.req.Note && status == store.StatusDone && !r.recognitionFailed)
}

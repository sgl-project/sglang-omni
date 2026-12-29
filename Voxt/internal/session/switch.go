package session

import (
	"cmp"
	"context"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// A session's feature can change while it records or its speech is still
// being recognised (Manager.Switch): the shortcut only chose where it
// started. The run keeps req.Kind as that first feature, for what was
// decided at Start (the models opened, the scene, the window's picture),
// and kind as the current one, which decides what the recognised text
// becomes once recognition ends: the main goroutine fixes it then
// (fixKind), and a Switch after that does nothing.

// kindNow is the session's current feature.
func (r *run) kindNow() Kind {
	if k, ok := r.kind.Load().(Kind); ok {
		return k
	}
	return r.req.Kind
}

// switchable says whether the session's feature may change: a voice
// session of its own, not a try, a note, a task, a text given at Start
// (a retry, another language), a follow-up in the card, nor a history
// retry.
func (r *run) switchable() bool {
	q := r.req
	return !q.Try && !q.Note && !q.Task && !q.Composer && q.Text == nil && len(q.Previous) == 0 && !q.Card && !r.historyRetry
}

// Switch makes kind the feature of session id while it records or its
// speech is recognised: the recording and the text heard so far stay, and
// once recognition ends the text goes the new feature's way. Leaving
// Transcribe stops its clean-up ahead of Stop (their late answers are
// dropped); going to Rewrite opens the input box and reads the
// selection, when nothing read it yet. It reports whether the feature
// changed.
func (m *Manager) Switch(id string, kind Kind) bool {
	switch kind {
	case store.KindTranscribe, store.KindTranslate, store.KindRewrite:
	default:
		return false
	}
	m.mu.Lock()
	r, snap := m.find(id)
	if r == nil || r.ended || r.kindFixed || !r.switchable() || snap.State != Recording && snap.State != Recognizing {
		m.mu.Unlock()
		return false
	}
	was := r.kindNow()
	if was == kind {
		m.mu.Unlock()
		return false
	}
	r.kind.Store(kind)
	if was == store.KindTranscribe {
		// The clean-up that started while the user spoke was for a
		// dictation; a new context and generation drop what it answers.
		r.llmStop()
		r.llmCtx, r.llmStop = context.WithCancel(r.ctx)
		r.cleanupGeneration++
		// Head Start would ask about the words again at Stop, under the
		// new context: it stays off, also when the session comes back.
		r.head.enabled.Store(false)
		r.head.drop()
	}
	// The input box goes with Rewrite: it opens with a Switch to it, as
	// with Rewrite's shortcut, and closes with a Switch away.
	r.box = kind == store.KindRewrite
	if kind == store.KindTranslate {
		r.target = TranslateTarget(r.settings, m.cfg.Locale(), r.chosenTarget())
	}
	// Rewrite, and Translate (which translates it when nothing is said),
	// read the selection, once.
	read := (kind == store.KindRewrite || kind == store.KindTranslate) && r.selDone == nil && r.canSelectFor(kind)
	var done chan string
	var listened chan struct{}
	if read {
		done, listened = make(chan string, 1), make(chan struct{})
		r.selDone, r.listened = done, listened
	}
	target := r.target
	m.mu.Unlock()
	r.logf("info", "switched from %s to %s", was, kind)
	m.update(r, func(s *Snapshot) {
		s.Kind = r.kindNow()
		s.TargetLanguage = ""
		if s.Kind == store.KindTranslate {
			s.TargetLanguage = target
		}
		if read {
			s.ReadingSelection = true
		}
	})
	if read {
		go func() {
			r.readClipboardImage() // first: reading the selection may ⌘C over the clipboard
			sel := r.readSelection(listened)
			r.previewClip()
			done <- sel
		}()
	}
	return true
}

// Retarget makes language the target of session id's translation while it
// records or its speech is recognised. As one picked in the card, it
// holds for this text, whatever language the words turn out to be in. It
// reports whether it took.
func (m *Manager) Retarget(id, language string) bool {
	m.mu.Lock()
	r, snap := m.find(id)
	if language == "" || r == nil || r.ended || r.kindFixed || r.kindNow() != store.KindTranslate || !r.switchable() || snap.State != Recording && snap.State != Recognizing {
		m.mu.Unlock()
		return false
	}
	r.picked, r.target = language, language
	m.mu.Unlock()
	m.update(r, func(s *Snapshot) { s.TargetLanguage = language })
	return true
}

// chosenTarget is the target language the user picked for this text ("":
// none, the settings' and the text's own language decide).
func (r *run) chosenTarget() string {
	return cmp.Or(r.picked, strings.TrimSpace(r.req.TargetLanguage))
}

// fixKind ends the time a Switch may change the feature, once the speech
// is recognised: it returns the feature the text goes to, and the
// selection read beside the recording (nil channels: none).
func (r *run) fixKind() (Kind, chan string, chan struct{}) {
	r.m.mu.Lock()
	defer r.m.mu.Unlock()
	r.kindFixed = true
	return r.kindNow(), r.selDone, r.listened
}

// adoptKind gets the session ready for the feature a Switch chose:
// that feature's language model, and a snapshot without what the first
// feature read for itself (Rewrite's selection and pictures). false: the
// session was cancelled meanwhile, and has ended.
func (r *run) adoptKind(kind Kind) bool {
	if kind == store.KindRewrite {
		// A screenshot taken for the feature the session started as is not
		// a Rewrite input: Rewrite attaches only what its composer supplies.
		r.shot = nil
	}
	if kind != store.KindRewrite {
		r.clip = nil
		r.m.update(r, func(s *Snapshot) {
			s.Selection, s.SelectionVia, s.ReadingSelection = "", "", false
			s.ImageHint, s.ImagePreview, s.ImagePreviewKind = "", nil, ""
		})
	}
	if kind == store.KindTranscribe && !r.transcribeCleanup() {
		r.m.mu.Lock()
		r.svc.LLM, r.svc.LLMInfo, r.svc.Fallback, r.svc.FallbackInfo, r.svc.NextFallback = nil, Model{}, nil, Model{}, nil
		r.m.mu.Unlock()
		r.m.update(r, func(s *Snapshot) { s.LLM = Model{} })
		return true
	}
	ready, err := r.resolveLLMFor(kind)
	if r.ctx.Err() != nil {
		r.endCancelled(nil)
		return false
	}
	if err != nil {
		r.logf("warning", "the language model for %s: %v", kind, err)
	}
	r.m.mu.Lock()
	r.svc.LLM, r.svc.LLMInfo = ready.LLM, ready.LLMInfo
	r.svc.Fallback, r.svc.FallbackInfo, r.svc.NextFallback = ready.Fallback, ready.FallbackInfo, ready.NextFallback
	r.m.mu.Unlock()
	r.m.update(r, func(s *Snapshot) { s.LLM = ready.LLMInfo })
	return true
}

// resolveLLMFor opens the language model kind uses, as Start would have
// for a session of that feature.
func (r *run) resolveLLMFor(kind Kind) (LLMReadiness, error) {
	cfg := r.m.cfg
	settings := r.settings
	if kind == store.KindTranscribe {
		settings.Features.Transcribe.Enhance = true
	}
	if cfg.ResolveLLM != nil {
		return cfg.ResolveLLM(r.ctx, kind, settings), nil
	}
	if cfg.Resolve == nil {
		return LLMReadiness{}, nil
	}
	svc, err := cfg.Resolve(r.ctx, kind, settings, false)
	if err != nil {
		return LLMReadiness{}, err
	}
	return LLMReadiness{LLM: svc.LLM, LLMInfo: svc.LLMInfo, Fallback: svc.Fallback, FallbackInfo: svc.FallbackInfo, NextFallback: svc.NextFallback}, nil
}

// boxed says whether the session's Rewrite is the input box's: started
// with it, or switched to Rewrite.
func (r *run) boxed() bool {
	r.m.mu.Lock()
	defer r.m.mu.Unlock()
	return r.box
}

package session

import (
	"context"
	"errors"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// ErrNoLLM: no language model is ready to clean up a text.
var ErrNoLLM = errors.New("session: no language model is ready")

// Polish is text after Transcribe's clean-up, with its model, prompt and dictionary,
// also if the user has the clean-up off for dictations. It runs beside any session and
// leaves nothing in the history or the log.
func (m *Manager) Polish(ctx context.Context, text string) (string, error) {
	cfg := m.cfg
	r := &run{m: m, id: "sglive", req: StartRequest{Kind: store.KindTranscribe}, settings: cfg.Settings(), ctx: ctx, llmCtx: ctx, pcm: newPCMBuffer(), historyRetry: true, hideErrors: true}
	r.settings.Features.Transcribe.Enhance = true
	r.sc.done = make(chan struct{})
	r.setScene(appctx.Match{Source: appctx.SourceGlobal}, false)
	// Note (Jiaxin Deng): opening can start a model server. A caller that gives up does not end that, so the next request finds it.
	ready := cfg.ResolveLLM(context.WithoutCancel(ctx), r.req.Kind, r.settings)
	if ready.LLM == nil {
		return "", errors.Join(ErrNoLLM, ready.Err)
	}
	r.svc = Services{LLM: ready.LLM, LLMInfo: ready.LLMInfo, Fallback: ready.Fallback, FallbackInfo: ready.FallbackInfo, NextFallback: ready.NextFallback}
	if r.settings.Dictionary.Enabled && cfg.Glossary != nil {
		r.terms, _ = cfg.Glossary(ctx) // none read: none used
	}
	cleaned, _, err := r.cleanUp(text, nil)
	for r.useFallback(err) && r.swapFallback(err) {
		cleaned, _, err = r.cleanUp(text, nil)
	}
	if cleaned = strings.TrimSpace(cleaned); err == nil && cleaned == "" {
		err = errors.New("session: the clean-up left nothing")
	}
	return cleaned, err
}

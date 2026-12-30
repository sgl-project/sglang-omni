package session

import (
	"context"
	"errors"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// ErrNoLLM: no language model is ready to clean up a text.
var ErrNoLLM = errors.New("session: no language model is ready")

// Polish is text after Transcribe's clean-up, with its model, prompt, dictionary and snippets,
// also if the user has the clean-up off for dictations. It runs beside any session and
// leaves nothing in the history or the log.
func (m *Manager) Polish(ctx context.Context, text string) (string, error) {
	cfg := m.cfg
	r := &run{m: m, id: "sglive", req: StartRequest{Kind: store.KindTranscribe}, settings: cfg.Settings(), ctx: ctx, llmCtx: ctx, pcm: newPCMBuffer(), historyRetry: true, hideErrors: true, requireAllParts: true}
	r.settings.Features.Transcribe.Enhance = true
	r.sc.done = make(chan struct{})
	if cfg.Snippets != nil {
		r.snippets, _ = cfg.Snippets(ctx) // none read: none applied
	}
	if s, ok := snippet.Whole(text, r.snippets); ok {
		return snippet.Alone(s.Text), nil
	}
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
	cleaned, err := r.cleanDictation(text)
	if cleaned = strings.TrimSpace(cleaned); err == nil && cleaned == "" {
		err = errors.New("session: the clean-up left nothing")
	}
	return cleaned, err
}

// JoinParts skips empty answers. For SGLive a missing part can drop a correction from the request.
func (r *run) cleanPart(text string, p compose.Part, request cleanupRequest, onDelta func(string)) (llm.Response, error) {
	resp, err := r.askPart(request.ctx, r.partRequest(text, p, request.turns, request.thinking, onDelta))
	if err != nil {
		return resp, err
	}
	resp.Text = compose.CleanOutput(resp.Text, p.Text, p.Custom())
	if r.requireAllParts && (resp.FinishReason == llm.FinishLength || resp.Text == "") {
		return llm.Response{}, errors.New("session: incomplete clean-up of a spoken request")
	}
	return resp, nil
}

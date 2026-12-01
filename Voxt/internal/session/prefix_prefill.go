package session

import (
	"context"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
)

const (
	prefixPrefillCalls    = 20 // bound input work even during a long recording
	prefixPrefillTokens   = 64 // batch small ASR chunks; this is not a provider's cache-block size
	prefixPrefillTimeout  = 10 * time.Second
	prefixPrefillInterval = 3 * time.Second
)

type prefillTimer struct {
	after  func(time.Duration, func()) func() bool
	events chan struct{}
	cancel func() bool
}

func (p *prefillTimer) start() {
	if p.cancel != nil {
		return
	}
	p.cancel = p.after(prefixPrefillInterval, func() {
		select {
		case p.events <- struct{}{}:
		default:
		}
	})
}

func (p *prefillTimer) next() {
	p.cancel = nil
	p.start()
}

func (p *prefillTimer) close() {
	if p.cancel != nil {
		p.cancel()
	}
}

func (r *run) cleanupMode() llm.CleanupMode {
	r.m.mu.Lock()
	client := r.svc.LLM
	r.m.mu.Unlock()
	if policy, ok := client.(llm.CleanupPolicy); ok {
		return policy.CleanupMode()
	}
	return llm.CleanupSpeculative
}

// prefixPrefill feeds cumulative ASR text to a zero-output prefix cache.
// Only one request runs at a time; a newer cumulative chunk replaces queued
// work. The normal final request still owns all generated text.
type prefixPrefill struct {
	r       *run
	backend llm.PrefixPrefiller
	ctx     context.Context
	cancel  context.CancelFunc

	mu      sync.Mutex
	text    string
	pending []llm.Request
	running bool
	closed  bool
	// worker-owned: at most prefixPrefillCalls requests, including failures.
	sent []llm.Request
}

func newPrefixPrefill(r *run, backend llm.PrefixPrefiller) *prefixPrefill {
	ctx, cancel := context.WithCancel(r.currentLLMContext())
	return &prefixPrefill{r: r, backend: backend, ctx: ctx, cancel: cancel}
}

// offer runs on the session owner after cleanup readiness has been published.
// It uses the final path's dictionary, prompt and part boundaries. Opening
// the last input wrapper makes the next chunk extend the actual text prefix
// rather than replacing an earlier closing tag.
func (p *prefixPrefill) offer(text string) {
	if strings.TrimSpace(text) == "" || !p.r.head.canAsk() {
		return
	}
	parts, err := compose.BuildParts(p.r.transcribeInput(p.r.spoken(text)))
	if err != nil {
		return
	}
	requests := make([]llm.Request, 0, len(parts))
	for _, part := range parts {
		messages := llmMessages(part.Output)
		last := len(messages) - 1
		if last < 0 || messages[last].Role != llm.User {
			continue
		}
		prefix, ok := strings.CutSuffix(messages[last].Content, "\n</input>")
		if !ok {
			continue // custom prompts without the standard wrapper are left alone
		}
		messages[last].Content = prefix
		requests = append(requests, llm.Request{Messages: messages, Skill: llm.SkillTranscribeEnhance, Timeout: prefixPrefillTimeout})
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed || p.ctx.Err() != nil || text == p.text {
		return
	}
	p.text, p.pending = text, requests
	if !p.running {
		p.running = true
		go p.work()
	}
}

func (p *prefixPrefill) stop() {
	p.mu.Lock()
	p.closed, p.pending = true, nil
	p.mu.Unlock()
	p.cancel()
}

func (p *prefixPrefill) work() {
	for {
		p.mu.Lock()
		requests := p.pending
		p.pending = nil
		if p.closed || p.ctx.Err() != nil || len(requests) == 0 || len(p.sent) >= prefixPrefillCalls {
			p.running = false
			p.mu.Unlock()
			return
		}
		p.mu.Unlock()
		for _, request := range requests {
			if !p.worth(request) || len(p.sent) >= prefixPrefillCalls {
				continue
			}
			if p.ctx.Err() != nil || !p.r.cleanupMayContinue() {
				return
			}
			p.sent = append(p.sent, request)
			response, err := p.backend.PrefillPrefix(p.ctx, request)
			if usage := response.Usage; usage.TotalTokens > 0 {
				p.r.logf("debug", "prefix prefill usage: %d prompt tokens, %d cached, %d completion tokens, estimated %t",
					usage.PromptTokens, usage.CachedTokens, usage.CompletionTokens, usage.Estimated)
			}
			p.r.m.noteRate(p.r.head.service, response, err)
			if err != nil {
				if p.ctx.Err() == nil {
					p.r.logf("info", "prefix prefill stopped: %v", err)
				}
				p.stop() // cache misses and rejected parameters never trigger a Chat fallback
				return
			}
			p.mu.Lock()
			newer := len(p.pending) > 0
			p.mu.Unlock()
			if newer {
				break
			}
		}
	}
}

func (p *prefixPrefill) worth(request llm.Request) bool {
	last := len(request.Messages) - 1
	text := request.Messages[last].Content
	tokens := llm.EstimateTokens(text)
	promptTokens := 0
	for _, message := range request.Messages {
		promptTokens += llm.EstimateTokens(message.Content)
	}
	if promptTokens < prefixPrefillTokens {
		return false
	}
	for _, previous := range p.sent {
		if len(previous.Messages) != len(request.Messages) || !slices.Equal(previous.Messages[:last], request.Messages[:last]) {
			continue
		}
		before := previous.Messages[last].Content
		if strings.HasPrefix(before, text) || strings.HasPrefix(text, before) && tokens < llm.EstimateTokens(before)+prefixPrefillTokens {
			return false
		}
	}
	return true
}

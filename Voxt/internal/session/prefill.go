package session

import (
	"context"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/dict"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

const (
	// prefillGap is the least time between two prefills of a recording.
	// A prefill reads only what the one before it did not (the server's
	// prefix cache), but each is a request: a service that counts
	// requests per minute could refuse the clean-up after Stop for them.
	prefillGap = 5 * time.Second
	// prefillTimeout bounds one prefill request.
	prefillTimeout = 15 * time.Second
)

// livePrefill has the language model read a Transcribe's clean-up request
// while the user speaks, without answering it (settings.Transcribe.
// PrefillWhileSpeaking): every prefillGap at most, the request the
// clean-up would send for the live text goes as a prefill-only request
// (llm.PromptPrefiller, max_tokens 0), so that the server's prefix cache
// holds it. The clean-up after Stop starts the same way and reads that
// much from the cache: only what was said last, or recognised
// differently since, is read anew.
//
// The request is the clean-up's for that text (its parts, its thinking):
// a prompt rendered differently would leave the cache unused. A part
// asked already is not asked again. One request is under way at a time;
// the newest text waits for it. A request that fails (the server answered
// after all, refused it, or asked to slow down) ends the prefills, and
// Stop cleans up as without them. A service that asked to slow down
// rests (Manager.noteRate): the next recordings send no prefills for a
// while, as their requests would count against the clean-up's.
//
// hear is the stream's reader goroutine's; send runs on its own.
type livePrefill struct {
	r       *run
	ctx     context.Context
	client  llm.PromptPrefiller
	service string // the language model's id

	mu      sync.Mutex
	pending string          // the newest live text
	sent    string          // the live text read last, or under way
	parts   [][]llm.Message // its parts' messages
	next    time.Time       // no request before
	busy    bool
	closed  bool
	asked   int

	// afterSend runs when a send ends (tests; nil in production).
	afterSend func()
}

// prefillState is a run's prefills: made on the first live text once the
// language model is known (live), or off when they do not run. The
// stream's reader goroutine's.
type prefillState struct {
	live *livePrefill
	off  bool
}

// hearPrefill takes a live text of the recording (asr.EventPartial) to the
// prefills, made on the first one once the session's language model is
// known (newLivePrefill). The stream's reader goroutine's, before Stop.
func (r *run) hearPrefill(text string) {
	if r.prefill.off || r.ctx.Err() != nil || r.cancelled.Load() {
		return
	}
	if r.prefill.live == nil {
		if r.init.split {
			select {
			case <-r.svcResolved:
			default:
				return
			}
		}
		r.prefill.live = newLivePrefill(r)
		if r.prefill.live == nil {
			r.prefill.off = true
			return
		}
	}
	text = strings.TrimSpace(text)
	if r.settings.Dictionary.Enabled {
		text = dict.Replace(text, r.terms)
	}
	r.prefill.live.hear(text)
}

// newLivePrefill starts the prefills of a Transcribe that cleans up with
// a language model after Stop, when the user has them on and the model is
// served elsewhere by a server that passed its check (settings.Provider.
// CanPrefill); nil otherwise. Not with a picture: it goes with the
// clean-up's last message, and a prefill without it would differ there.
func newLivePrefill(r *run) *livePrefill {
	feature := r.settings.Features.Transcribe
	if r.req.Kind != store.KindTranscribe || !feature.CleanAfterStop || !feature.PrefillWhileSpeaking ||
		!r.transcribeCleanup() || r.shot != nil || len(r.req.Images) > 0 {
		return nil
	}
	r.m.mu.Lock()
	client, info, ctx := r.svc.LLM, r.svc.LLMInfo, r.llmCtx
	r.m.mu.Unlock()
	prefiller, ok := client.(llm.PromptPrefiller)
	if !ok || ctx == nil {
		return nil
	}
	if capability, ok := client.(llm.PromptPrefillCapability); ok && !capability.CanPrefillPrompt() {
		return nil
	}
	checked := false
	for _, provider := range r.settings.Providers.LLM {
		if provider.ID == info.ID {
			checked = provider.CanPrefill()
			break
		}
	}
	if !checked {
		r.logf("info", "no prefill while recording: %s has not passed the prefill check", info.ID)
		return nil
	}
	if r.llmOnThisMac(info.ID) {
		r.logf("info", "no prefill while recording: the language model %s runs on this Mac", info.ID)
		return nil
	}
	if r.m.resting(info.ID) {
		r.logf("info", "no prefill while recording: %s limited the rate lately", info.ID)
		return nil
	}
	return &livePrefill{r: r, ctx: ctx, client: prefiller, service: info.ID, next: r.now().Add(prefillGap)}
}

func (p *livePrefill) hear(text string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed || text == "" {
		return
	}
	p.pending = text
	p.startLocked()
}

// startLocked sends the newest text when nothing is under way, the gap
// since the last request has passed and the text is not the one read.
func (p *livePrefill) startLocked() {
	if p.busy || p.closed || p.pending == "" || p.pending == p.sent || p.r.now().Before(p.next) {
		return
	}
	select {
	case <-p.r.stop:
		p.closed = true
		return
	default:
	}
	text, sent := p.pending, p.parts
	p.busy, p.sent, p.next = true, text, p.r.now().Add(prefillGap)
	go p.send(text, sent)
}

// send reads text's request, its parts not read already (sent).
func (p *livePrefill) send(text string, sent [][]llm.Message) {
	if p.afterSend != nil {
		defer p.afterSend()
	}
	r := p.r
	parts, err := compose.BuildParts(r.transcribeInput(text))
	if err != nil {
		p.stop("the request could not be composed: %v", err)
		return
	}
	r.m.mu.Lock()
	think := r.think
	r.m.mu.Unlock()
	read := make([][]llm.Message, 0, len(parts))
	for i, part := range parts {
		req := r.partRequest(text, part, think, nil)
		read = append(read, req.Messages)
		if i < len(sent) && slices.Equal(sent[i], req.Messages) {
			continue
		}
		req.Timeout = prefillTimeout
		ctx, cancel := context.WithTimeout(p.ctx, prefillTimeout)
		start := r.now()
		usage, err := p.client.PrefillPrompt(ctx, req)
		cancel()
		if err != nil {
			r.m.noteRate(p.service, llm.Response{}, err)
			if p.ctx.Err() == nil {
				p.stop("%v", err)
			}
			return
		}
		r.logf("info", "prefilled %d characters while recording in %v (%d prompt tokens, %d cached)",
			utf8.RuneCountInString(part.Text), r.now().Sub(start).Round(time.Millisecond), usage.PromptTokens, usage.CachedTokens)
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.asked++
	p.parts, p.busy = read, false
	p.startLocked()
}

// stop ends the prefills: the clean-up after Stop reads its prompt as
// without them.
func (p *livePrefill) stop(format string, args ...any) {
	p.mu.Lock()
	p.closed, p.busy = true, false
	p.mu.Unlock()
	p.r.logf("warning", "prefill while recording stops: "+format, args...)
}

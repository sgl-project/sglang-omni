package session

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
)

type cleanupPolicyLLM struct {
	*fakeLLM
	mode llm.CleanupMode
}

func (m *cleanupPolicyLLM) CleanupMode() llm.CleanupMode { return m.mode }

type prefixCall struct {
	request llm.Request
	ctx     context.Context
	release chan struct{}
}

type prefixLLM struct {
	cleanupPolicyLLM
	started chan *prefixCall
}

func (m *prefixLLM) CanPrefillPrefix() bool { return true }

func (m *prefixLLM) PrefillPrefix(ctx context.Context, request llm.Request) (llm.Response, error) {
	call := &prefixCall{request: request, ctx: ctx, release: make(chan struct{})}
	select {
	case m.started <- call:
	case <-ctx.Done():
		return llm.Response{}, ctx.Err()
	}
	select {
	case <-call.release:
		return llm.Response{Usage: llm.Usage{PromptTokens: 100, TotalTokens: 100}}, nil
	case <-ctx.Done():
		return llm.Response{}, ctx.Err()
	}
}

func waitPrefixCall(t *testing.T, model *prefixLLM) *prefixCall {
	t.Helper()
	select {
	case call := <-model.started:
		return call
	case <-time.After(3 * time.Second):
		t.Fatal("no prefix-only request")
		return nil
	}
}

// Confirmed chunks each generate once. Pause guesses never generate, and
// Final reuses the three completed chunks and asks only for its tail.
func TestConfirmedChunksAvoidSpeculativeGenerations(t *testing.T) {
	fixture := newEarlyFixture(t)
	model := &cleanupPolicyLLM{fakeLLM: &fakeLLM{texts: []string{"整理一。", "整理二。", "整理三。", "整理四。"}}, mode: llm.CleanupChunks}
	provider := &fakeStreamer{final: fixture.full, pieces: fixture.stable, partials: []string{"a provisional guess"}}
	provider.supportsEarlyPieces = true
	h := newHeadSession(t, provider, model, nil)
	h.id = h.start()
	waitEarly(t, model.fakeLLM, 3)
	run := sessionRun(t, h.harness)
	if run.head.enabled.Load() || newLivePolish(run) != nil {
		t.Fatal("chunk-only backend started speculative cleanup")
	}
	provider.mu.Lock()
	early := provider.earlyPieces
	provider.mu.Unlock()
	if !early {
		t.Fatal("confirmed chunks were not requested at ASR Open")
	}
	h.sent(10)
	h.m.Stop(h.id)
	end := h.rec.wait(t)
	requests := model.requests()
	if end.State != Done || end.Result != "整理一。整理二。整理三。整理四。" || len(requests) != 4 {
		t.Fatalf("end=%+v requests=%d", end, len(requests))
	}
	for index, request := range requests {
		if request.Messages[len(request.Messages)-1].Content != compose.UserMessage(fixture.segs[index]) || request.Messages[0] != requests[0].Messages[0] {
			t.Fatalf("chunk %d lost its input or shared system prefix", index)
		}
	}
}

// Drive the recording loop's timer without sleeping. A growing prefix is
// prefilled serially; Final cancels an unfinished prefill and generates once.
func TestPeriodicPrefixPrefillDoesNotGenerateOrDelayFinal(t *testing.T) {
	text := strings.Repeat("we ship on friday ", 20)
	model := &prefixLLM{cleanupPolicyLLM: cleanupPolicyLLM{fakeLLM: &fakeLLM{text: "Ready."}, mode: llm.CleanupPrefill}, started: make(chan *prefixCall, 4)}
	ticks := make(chan func(), 4)
	provider := &fakeStreamer{partials: []string{text}, final: text}
	h := newHeadSession(t, provider, model, nil)
	h.m.cfg.AfterFunc = func(delay time.Duration, callback func()) func() bool {
		if delay == prefixPrefillInterval {
			ticks <- callback
			return func() bool { return true }
		}
		timer := time.AfterFunc(delay, callback)
		return timer.Stop
	}
	h.id = h.start()
	h.rec.waitFor(t, "ASR partial", func(snapshot Snapshot) bool { return snapshot.Partial == text })
	(<-ticks)()
	first := waitPrefixCall(t, model)
	if len(model.requests()) != 0 {
		t.Fatal("recording generated an answer instead of prefilling")
	}
	run := sessionRun(t, h.harness)
	// New chunks coalesce while the first prefill is in flight.
	secondText := text + strings.Repeat("and we review the tests ", 20)
	run.head.prefix.offer(text + strings.Repeat("and we review ", 20))
	run.head.prefix.offer(secondText)
	close(first.release)
	second := waitPrefixCall(t, model)
	last := len(second.request.Messages) - 1
	before, after := first.request.Messages[last].Content, second.request.Messages[last].Content
	if !strings.HasPrefix(after, before) || strings.HasSuffix(after, "\n</input>") || !strings.Contains(after, "and we review the tests") {
		t.Fatalf("prefix was not extended: before=%q after=%q", before, after)
	}
	h.sent(10)
	h.m.Stop(h.id)
	end := h.rec.wait(t)
	if end.State != Done || end.Result != "Ready." || len(model.requests()) != 1 {
		t.Fatalf("end=%+v generations=%d", end, len(model.requests()))
	}
	select {
	case <-second.ctx.Done():
	case <-time.After(3 * time.Second):
		t.Fatal("Final did not cancel its cache warm-up")
	}
}

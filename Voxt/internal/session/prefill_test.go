package session

import (
	"context"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// promptPrefillLLM is a fakeLLM that also reads prompts without answering
// (llm.PromptPrefiller): each prefill-only request is kept; err fails
// them.
type promptPrefillLLM struct {
	*fakeLLM
	mu       sync.Mutex
	prefills []llm.Request
	err      error
}

func (m *promptPrefillLLM) PrefillPrompt(_ context.Context, req llm.Request) (llm.Usage, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.prefills = append(m.prefills, req)
	return llm.Usage{PromptTokens: 100}, m.err
}

func (m *promptPrefillLLM) prefilled() []llm.Request {
	m.mu.Lock()
	defer m.mu.Unlock()
	return slices.Clone(m.prefills)
}

// newPrefillRun is a Transcribe run that cleans up after Stop with
// Prefill while you speak on, its language model's server checked, on a
// clock the test moves; sent signals each send's end.
func newPrefillRun(t *testing.T) (*run, *promptPrefillLLM, *softDeadlineClock, chan struct{}) {
	t.Helper()
	model := &promptPrefillLLM{fakeLLM: &fakeLLM{text: "clean"}}
	r := newEarlyUnitRun(t, model, nil)
	clock := newSoftDeadlineClock()
	r.m.cfg.Now = clock.Now
	r.settings.Features.Transcribe.CleanAfterStop = true
	r.settings.Features.Transcribe.PrefillWhileSpeaking = true
	p := settings.Provider{ID: "deepseek"}
	p.Prefill, p.PrefillFor = settings.PrefillYes, p.PrefillServer()
	r.settings.Providers.LLM = []settings.Provider{p}
	return r, model, clock, make(chan struct{}, 8)
}

// hearPrefillSent hears text and waits for the send it starts.
func hearPrefillSent(t *testing.T, r *run, sent chan struct{}, text string) {
	t.Helper()
	r.hearPrefill(text)
	if r.prefill.live == nil {
		t.Fatalf("no prefills")
	}
	select {
	case <-sent:
	case <-time.After(5 * time.Second):
		t.Fatalf("%q was not prefilled", text)
	}
}

// TestLivePrefillSendsTheCleanUpRequest: every prefillGap at most, the
// live text goes as the clean-up's own request, and only when it changed;
// the clean-up after Stop is asked as without prefills.
func TestLivePrefillSendsTheCleanUpRequest(t *testing.T) {
	r, model, clock, sent := newPrefillRun(t)
	r.hearPrefill("Hello there.")
	r.prefill.live.afterSend = func() { sent <- struct{}{} }
	if n := len(model.prefilled()); n != 0 {
		t.Fatalf("%d prefills before the first gap, want 0", n)
	}
	clock.Advance(prefillGap)
	hearPrefillSent(t, r, sent, "Hello there. How are")
	clock.Advance(time.Second)
	r.hearPrefill("Hello there. How are you?")
	clock.Advance(prefillGap)
	hearPrefillSent(t, r, sent, "Hello there. How are you?")
	clock.Advance(prefillGap)
	r.hearPrefill("Hello there. How are you?")
	got := model.prefilled()
	if len(got) != 2 {
		t.Fatalf("%d prefills, want 2 (one a gap, none for the same text)", len(got))
	}
	parts, err := compose.BuildParts(r.transcribeInput("Hello there. How are you?"))
	if err != nil {
		t.Fatal(err)
	}
	if want := r.partRequest("Hello there. How are you?", parts[0], nil, nil); !slices.Equal(got[1].Messages, want.Messages) || got[1].InputChars != want.InputChars {
		t.Errorf("the prefill is not the clean-up's request for the text")
	}
	if _, err := liveCleanUp(r, "Hello there. How are you?"); err != nil {
		t.Fatal(err)
	}
	if n := len(model.requests()); n != 1 {
		t.Errorf("%d clean-up requests after Stop, want 1", n)
	}
}

// TestLivePrefillOff: no prefills without the switch, with the clean-up
// while speaking, for a server not checked (or checked as set up before),
// with a picture or with a service that limited the rate.
func TestLivePrefillOff(t *testing.T) {
	for _, c := range []struct {
		name string
		set  func(r *run)
	}{
		{"switch off", func(r *run) { r.settings.Features.Transcribe.PrefillWhileSpeaking = false }},
		{"clean-up while speaking", func(r *run) { r.settings.Features.Transcribe.CleanAfterStop = false }},
		{"not checked", func(r *run) { r.settings.Providers.LLM[0].Prefill = "" }},
		{"checked: cannot", func(r *run) { r.settings.Providers.LLM[0].Prefill = settings.PrefillNo }},
		{"another model since", func(r *run) { r.settings.Providers.LLM[0].Model = "other" }},
		{"window picture", func(r *run) { r.shot = func() []byte { return []byte("jpeg") } }},
		{"rate limited", func(r *run) { r.m.noteRate("deepseek", llm.Response{RateLimited: true}, nil) }},
	} {
		t.Run(c.name, func(t *testing.T) {
			r, model, clock, _ := newPrefillRun(t)
			c.set(r)
			clock.Advance(prefillGap)
			r.hearPrefill("Hello there.")
			if r.prefill.live != nil || !r.prefill.off || len(model.prefilled()) != 0 {
				t.Errorf("prefills ran")
			}
		})
	}
}

// TestLivePrefillStopsOnFailure: a prefill that fails ends the prefills;
// one refused for the rate rests the service.
func TestLivePrefillStopsOnFailure(t *testing.T) {
	r, model, clock, sent := newPrefillRun(t)
	model.err = &llm.Error{Code: llm.CodeRateLimited}
	r.hearPrefill("Hello.")
	r.prefill.live.afterSend = func() { sent <- struct{}{} }
	clock.Advance(prefillGap)
	hearPrefillSent(t, r, sent, "Hello there.")
	clock.Advance(prefillGap)
	r.hearPrefill("Hello there. And more.")
	if n := len(model.prefilled()); n != 1 {
		t.Errorf("%d prefills, want 1: none after the failure", n)
	}
	if !r.m.resting("deepseek") {
		t.Errorf("the service does not rest after a 429")
	}
}

// TestLivePrefillStopsAtStop: nothing is sent once the user stopped.
func TestLivePrefillStopsAtStop(t *testing.T) {
	r, model, clock, _ := newPrefillRun(t)
	r.stop = make(chan struct{})
	r.hearPrefill("Hello.")
	close(r.stop)
	clock.Advance(prefillGap)
	r.hearPrefill("Hello there.")
	if n := len(model.prefilled()); n != 0 {
		t.Errorf("%d prefills after Stop, want 0", n)
	}
}

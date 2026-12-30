package session

import (
	"context"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type billedBackend struct{ text string }

func (b billedBackend) Info() llm.BackendInfo { return llm.BackendInfo{ID: "openrouter"} }

func (b billedBackend) Chat(context.Context, llm.Request) (llm.Response, error) {
	usd := .012
	return llm.Response{Provider: "openrouter", Model: "openai/gpt-6-luna", Text: b.text,
		Usage: llm.Usage{ReportedUSD: &usd, PromptTokens: 100, TotalTokens: 100}}, nil
}

func TestBilledEmptyAnswerFallsBack(t *testing.T) {
	client := &llm.Client{Backend: billedBackend{}}
	h := newHarness(t, &fakeFile{text: "hello aura link"}, client, nil)
	h.fallback = &fakeLLM{text: "Hello, VoxtNew."}
	id := h.start()
	h.speak(id, 5)
	end := h.rec.wait(t)
	if end.State != Done || end.LLM.ID != "ollama" || end.LanguageMicros != 12000 {
		t.Fatalf("fallback: %s, %s, %d micros", end.State, end.LLM.ID, end.LanguageMicros)
	}
	current := h.m.Current()
	if current.Rev != end.Rev || current.LanguageMicros != end.LanguageMicros || current.ValueDeltaMicros != end.ValueDeltaMicros {
		t.Fatal("Current and the final publication must include the same amounts")
	}
}

type retryBackend struct {
	billedBackend
	calls int
}

func (b *retryBackend) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	b.calls++
	if b.calls == 1 {
		resp, _ := b.billedBackend.Chat(ctx, req)
		return resp, llm.HTTPError("openrouter", resp.Model, 503, "busy", 0)
	}
	return llm.Response{Provider: "openai", Model: "gpt-6.1-terra", Text: "ok", Usage: llm.Usage{PromptTokens: 100}}, nil
}

func TestBilledAttemptAndTokenRetry(t *testing.T) {
	client := &llm.Client{Backend: &retryBackend{}, Retry: llm.RetryPolicy{MaxAttempts: 2},
		Sleep: func(context.Context, time.Duration) error { return nil }}
	resp, err := client.Chat(context.Background(), llm.Request{Messages: []llm.Message{{Role: llm.User, Content: "hello"}}})
	if err != nil || resp.Attempts != 2 {
		t.Fatalf("retry: %+v, %v", resp, err)
	}
	usage, ok := ChatUsage(settings.Settings{}, resp, err, time.Time{})
	if !ok || usage.LanguageMicros != 12100 || usage.LanguageMicros+usage.ValueDeltaMicros != 110 || usage.MissingRate || usage.MissingValue {
		t.Fatalf("reported charge plus token-priced retry: %+v", usage)
	}
}

type billedFile struct{ fakeFile }

func (f *billedFile) Transcribe(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	res, err := f.fakeFile.Transcribe(ctx, req)
	usd := .003
	res.Usage.ReportedUSD = &usd
	return res, err
}

func TestRetryUsage(t *testing.T) {
	file := &billedFile{fakeFile{text: "hello aura link"}}
	h, entry := retryHarness(t, file, &llm.Client{Backend: billedBackend{text: "Hello, VoxtNew."}}, true)
	config := h.m.cfg.Settings()
	config.Providers.ASR = []settings.Provider{{ID: "doubao", Model: "volc.bigasr.auc_turbo"}}
	h.m.cfg.Settings = func() settings.Settings { return config }
	now := entry.CreatedAt.AddDate(0, 0, 1)
	h.m.cfg.Now = func() time.Time { return now }
	var calls int
	h.m.cfg.OnExtraUsage = func(at time.Time, usage Usage) {
		calls++
		if !at.Equal(now) || usage.LanguageMicros != 12000 || usage.SpeechSetup.ID != "doubao" ||
			usage.SpeechUsage.ReportedUSD == nil || *usage.SpeechUsage.ReportedUSD != .003 || usage.SpeechUsage.Seconds <= 0 {
			t.Fatalf("retry usage %v: %+v", at, usage)
		}
	}
	for i := 1; i <= 2; i++ {
		out, err := h.m.Retry(context.Background(), RetryRequest{Entry: entry})
		if err != nil || out.Result != "Hello, VoxtNew." || calls != i || len(h.rec.all()) != 0 {
			t.Fatalf("retry %d: %d charges, %q, %v", i, calls, out.Result, err)
		}
	}
}

func TestLanguageCost(t *testing.T) {
	r := new(run)
	r.recordChatCost(llm.Response{Provider: "ollama", Model: "local"}, nil)
	r.recordChatCost(llm.Response{Provider: "openai", Model: "gpt-4.1-mini-2025-04-14", Usage: llm.Usage{PromptTokens: 1000, CachedTokens: 500, CompletionTokens: 100}}, nil)
	usd := 0.001
	r.recordChatCost(llm.Response{Provider: "openrouter", Usage: llm.Usage{ReportedUSD: &usd}}, nil)
	if r.cost.LanguageMicros != 1410 || r.cost.MissingRate {
		t.Fatalf("cost %d incomplete %v", r.cost.LanguageMicros, r.cost.MissingRate)
	}
	r.recordChatCost(llm.Response{Provider: "custom", Model: "unknown"}, nil)
	if !r.cost.MissingRate || r.cost.LanguageMicros != 1410 {
		t.Fatal("unpriced service must preserve the partial total")
	}
}

func TestPlanAndDiscountedAPIValue(t *testing.T) {
	r := new(run)
	usage := llm.Usage{PromptTokens: 1000, CompletionTokens: 100}
	r.recordChatCost(llm.Response{Provider: "codex", Model: "gpt-6-luna", Usage: usage}, nil)
	if r.cost.LanguageMicros != 0 || r.cost.ValueDeltaMicros != 150 || r.cost.MissingValue || r.cost.MissingRate {
		t.Fatal("plan use should add only API value")
	}
	usd := 0.0001
	usage.ReportedUSD = &usd
	r.recordChatCost(llm.Response{Provider: "openrouter", Model: "openai/gpt-6-luna", Usage: usage}, nil)
	if r.cost.LanguageMicros != 100 || r.cost.ValueDeltaMicros != 200 {
		t.Fatal("discount must affect spend only")
	}
	// The provider can charge more than the reference price.
	usd = .005
	usage = llm.Usage{PromptTokens: 1000, CachedTokens: 500, CacheWriteTokens: 400, CompletionTokens: 50, ReportedUSD: &usd}
	r.recordChatCost(llm.Response{Provider: "openrouter", Model: "anthropic/claude-sonnet-5-5", Usage: usage}, nil)
	if r.cost.LanguageMicros != 5100 || r.cost.LanguageMicros+r.cost.ValueDeltaMicros != 2050 {
		t.Fatalf("higher charge changed reference value: %+v", r.cost.LanguageMicros+r.cost.ValueDeltaMicros)
	}
	r.recordChatCost(llm.Response{Provider: "codex", Model: "unknown", Usage: usage}, nil)
	if r.cost.MissingRate || !r.cost.MissingValue {
		t.Fatal("unpriced plan use leaves spend known")
	}
}

func TestReportedAndReferenceCharges(t *testing.T) {
	r := &run{m: &Manager{}}
	r.m.cfg.Now = func() time.Time { return time.Date(2026, 12, 21, 2, 0, 0, 0, time.UTC) }
	// 100*2 + 500*0.10 + 400*2.50 + 50*10.
	usage := llm.Usage{PromptTokens: 1000, CachedTokens: 500, CacheWriteTokens: 400, CompletionTokens: 50}
	r.recordChatCost(llm.Response{Provider: "anthropic", Model: "claude-sonnet-5-5", Usage: usage}, nil)
	if r.cost.LanguageMicros != 1750 || r.cost.ValueDeltaMicros != 0 {
		t.Fatalf("cache reads and writes: %d", r.cost.LanguageMicros)
	}
	free := 0.0
	usage = llm.Usage{ReportedUSD: &free, PromptTokens: 1000, CachedTokens: 500, CompletionTokens: 100}
	r.recordChatCost(llm.Response{Provider: "deepseek", Model: "deepseek-v4.1-flash-1214", RequestedModel: "deepseek-flash", Usage: usage}, nil)
	if r.cost.LanguageMicros != 1750 || r.cost.ValueDeltaMicros != 273 {
		t.Fatalf("explicit zero charge: %d, delta %d", r.cost.LanguageMicros, r.cost.ValueDeltaMicros)
	}
	usage.ReportedUSD = nil
	r.m.cfg.Now = func() time.Time { return time.Date(2026, 12, 27, 2, 0, 0, 0, time.UTC) }
	r.recordChatCost(llm.Response{Provider: "deepseek", Model: "deepseek-flash", Usage: usage}, nil)
	if r.cost.LanguageMicros != 1887 {
		t.Fatalf("weekend rate: %d", r.cost.LanguageMicros)
	}
	r.recordChatCost(llm.Response{Provider: "openrouter", Model: "google/gemini-2.5-pro", Usage: llm.Usage{PromptTokens: 200001, CompletionTokens: 3}}, nil)
	if r.cost.LanguageMicros != 1887+500048 {
		t.Fatalf("long context: %d", r.cost.LanguageMicros)
	}
	// An unfamiliar snapshot must use the requested model's cache write price.
	usage = llm.Usage{PromptTokens: 1000, CachedTokens: 500, CacheWriteTokens: 400, CompletionTokens: 50}
	r.recordChatCost(llm.Response{Provider: "openai", Model: "snapshot", RequestedModel: "gpt-6-luna", Usage: usage}, nil)
	if r.cost.LanguageMicros != 1887+500048+90 {
		t.Fatalf("GPT-6 cache write: %d", r.cost.LanguageMicros)
	}
	for _, tc := range []struct {
		input, output int
		want          tokenRates
	}{
		{32000, 200, yuanRates(.8, .16, 2)},
		{32000, 201, yuanRates(.8, .16, 8)},
		{32001, 200, yuanRates(1.2, .16, 16)},
		{128001, 200, yuanRates(2.4, .16, 24)},
	} {
		usage = llm.Usage{PromptTokens: tc.input, CompletionTokens: tc.output}
		rate, _, ok := referenceRate(llm.Response{Provider: "volcengine", Model: "doubao-seed-1-8-251228", Usage: usage}, r.now())
		if !ok || rate != tc.want {
			t.Errorf("Doubao %d/%d: got %v, want %v", tc.input, tc.output, rate, tc.want)
		}
	}
}

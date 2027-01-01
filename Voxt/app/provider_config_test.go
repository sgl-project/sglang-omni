package main

import (
	"context"
	"net/http"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestRemoteProviderTestIgnoresFeatureSelection: testing a service on its
// card uses that service's saved setup, not another feature's chosen model.
func TestRemoteProviderTestIgnoresFeatureSelection(t *testing.T) {
	useKeys(t, &memKeys{m: map[string]string{"llm.custom": "sk-custom"}})
	a, _, _ := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) {
		s.Providers.LLM = []settings.Provider{{ID: llm.Custom, Endpoint: "https://custom.example/v1", Model: "custom-model"}}
		s.Features.Rewrite.LLM = "deepseek"
	})
	var got settings.Provider
	var key string
	previous := runProviderTest
	runProviderTest = func(_ context.Context, p settings.Provider, k string, _ *http.Client) providers.TestResult {
		got, key = p, k
		return providers.TestResult{}
	}
	t.Cleanup(func() { runProviderTest = previous })

	a.testRemoteProvider(string(local.LLM), llm.Custom)
	if got.ID != llm.Custom || got.Endpoint != "https://custom.example/v1" || got.Model != "custom-model" || key != "sk-custom" {
		t.Fatalf("tested %+v with key %q", got, key)
	}
	if a.provTests[providers.Account(local.LLM, llm.Custom)].res.Err != nil {
		t.Fatalf("provider test: %v", a.provTests[providers.Account(local.LLM, llm.Custom)].res.Err)
	}
}

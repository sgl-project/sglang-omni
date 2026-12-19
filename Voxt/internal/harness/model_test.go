package harness

import (
	"encoding/json"
	"os"
	"slices"
	"strings"
	"testing"
)

func TestCompatibleModelPatch(t *testing.T) {
	t.Setenv("DEEPSEEK_API_KEY", "official")
	cfg := Config{BaseURL: "https://gateway.test/v1", Model: "org/model:7b\n- id: extra", Env: []string{CompatibleKeyEnv + "=service-key"}}
	dir, patch, err := pluginDir(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(dir)
	raw, err := os.ReadFile(patch)
	if err != nil {
		t.Fatal(err)
	}
	_, data, ok := strings.Cut(string(raw), "- id: llm-pi-ai\n  config: ")
	var body struct {
		Providers map[string]struct {
			BaseURL, APIKeyEnv, API string
			Models                  []struct{ ID string }
		}
	}
	if !ok || json.Unmarshal([]byte(data), &body) != nil || strings.Contains(string(raw), "service-key") || strings.Contains(data, "\n- id: extra") {
		t.Fatal("unsafe route encoding")
	}
	route := body.Providers[compatibleProvider]
	if route.BaseURL != cfg.BaseURL || route.API != "openai-completions" || route.APIKeyEnv != CompatibleKeyEnv || len(route.Models) != 1 || route.Models[0].ID != cfg.Model {
		t.Fatal("invalid model route")
	}
	if env := environ(cfg); slices.Contains(env, "DEEPSEEK_API_KEY=official") || !slices.Contains(env, cfg.Env[0]) {
		t.Fatal("wrong credential scope")
	}
	if account(cfg.Env) != "" {
		t.Fatal("custom key used for official account check")
	}
}

func TestModelErrorDoesNotStoreKey(t *testing.T) {
	for _, name := range []string{CompatibleKeyEnv, "DEEPSEEK_API_KEY"} {
		const key = "test-value-with=padding"
		s := New(Config{Env: []string{name + "=" + key}})
		s.fail(&turnError{ReasonKey, "Invalid API key: " + key})
		got := s.Snapshot()
		if got.Reason != ReasonKey || got.Err == nil || strings.Contains(got.Err.Error(), key) {
			t.Fatalf("wrong or unredacted error for %s", name)
		}
	}
}

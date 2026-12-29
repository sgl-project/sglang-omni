package harness

import (
	"encoding/json"
	"os"
	"path/filepath"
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
	quotedDir, _ := json.Marshal(dir)
	if !strings.Contains(string(raw), "- id: skill-filesystem\n  config: {agentsHome: "+string(quotedDir)+"}\n") {
		t.Fatal("task skills must use a private agents home")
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
	for _, key := range []string{"no-key", "1", "sk"} {
		const message = "HTTP 401: task rejected in no-key mode"
		s := New(Config{Env: []string{CompatibleKeyEnv + "=" + key}})
		s.fail(&turnError{ReasonKey, message})
		if got := s.Snapshot(); got.Err == nil || got.Err.Error() != message {
			t.Errorf("redaction damaged the error: %v", got.Err)
		}
	}
	for _, name := range []string{CompatibleKeyEnv, "DEEPSEEK_API_KEY"} {
		for _, key := range []string{"test-value-with=padding", "ab-CD42", "sk", "1", "a+b?"} {
			s := New(Config{Env: []string{name + "=" + key}})
			s.fail(&turnError{ReasonKey, "HTTP 401: Invalid API key: " + key + " (api_key='" + key + "')"})
			got := s.Snapshot()
			if got.Reason != ReasonKey || got.Err == nil || got.Err.Error() != "HTTP 401: Invalid API key: [redacted] (api_key='[redacted]')" {
				t.Fatalf("wrong or unredacted error for %s", name)
			}
		}
	}
}

func TestOptionalComputerPatch(t *testing.T) {
	for _, enabled := range []bool{false, true} {
		cfg := Config{Computer: enabled, Command: []string{filepath.VolumeName(t.TempDir()) + "/Applications/DeepSeek Harness.app" + desktopCLI}}
		dir, patch, err := pluginDir(cfg)
		if err != nil {
			t.Fatal(err)
		}
		defer os.RemoveAll(dir)
		raw, err := os.ReadFile(patch)
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(string(raw), "computer:") != enabled || strings.Contains(string(raw), "cua-mcp") {
			t.Fatalf("unexpected startup dependency: %s", raw)
		}
		for _, module := range []string{"computer.mjs", "approval.mjs", "browser.mjs", "browser-profile.mjs", "browser-extension.mjs", "marker.mjs", "browser-pipe.mjs", "browser-page.mjs", "browser-world.js", "known.mjs"} {
			data, err := os.ReadFile(dir + "/" + module)
			if err != nil {
				t.Fatalf("enabled=%t module=%s: %v", enabled, module, err)
			}
			if module == "browser-profile.mjs" && (!strings.Contains(string(data), "'--headless=new'") || !strings.Contains(string(data), "'--mute-audio'")) {
				t.Fatal("the task browser must start muted without opening a foreground window")
			}
		}
	}
}

package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestCustomOpenAISetupComesFirst: the generic OpenAI-compatible setup is
// the first cloud entry on a new user's Models page, ahead of named cloud
// presets and local servers. Its existing dialog tests the three fields.
func TestCustomOpenAISetupComesFirst(t *testing.T) {
	useKeys(t, &memKeys{m: map[string]string{}})
	a, _, tt := newTestApp(t)
	a.navigate(remotePath)
	frames(tt)
	texts := tt.Texts()
	custom := slices.Index(texts, "Custom (OpenAI-compatible)")
	online := slices.Index(texts, "Online services")
	firstPreset := slices.Index(texts, "Anthropic")
	if custom < 0 || online < 0 || firstPreset < 0 {
		t.Fatalf("missing cloud setup entries: custom %d, online %d, first preset %d: %q", custom, online, firstPreset, texts)
	}
	if custom > firstPreset {
		t.Fatalf("generic OpenAI-compatible setup is after named cloud presets: custom %d, first preset %d", custom, firstPreset)
	}
	if err := tt.ClickControl("Custom (OpenAI-compatible)"); err != nil {
		t.Fatalf("the first cloud setup is not reachable without scrolling: %v", err)
	}
	frames(tt)
	if !a.provDlg.open || a.provDlg.id != "custom" {
		t.Fatalf("first cloud setup opened %q", a.provDlg.id)
	}
	for _, field := range []string{"API key", "Address", "Model", "Test connection"} {
		if !slices.Contains(tt.AccessLabels(), field) {
			t.Errorf("setup dialog has no %q control: %q", field, tt.AccessLabels())
		}
	}
}

// TestCustomOpenAISetupConnectsAndApplies: the first cloud entry is a real
// setup path, not only a card: its three fields test and save, and the
// saved model is ready for a feature without another setup screen.
func TestCustomOpenAISetupConnectsAndApplies(t *testing.T) {
	srv, requests := mockOpenAI(t, "ok")
	useKeys(t, &memKeys{m: map[string]string{}})
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 1600)
	a.navigate("/home")
	frames(tt)
	clickControl(t, tt, "Polishes, translates and writes: Set up…")
	if !a.provDlg.open || a.provDlg.id != "custom" {
		t.Fatalf("Home LLM setup opened service %q, dialog %v", a.provDlg.id, a.provDlg.open)
	}
	d := &a.provDlg
	d.endpoint = srv.URL + "/v1"
	d.model = otherModel()
	d.customModel = "mock-model"
	d.key = "sk-mock-0123456789"
	click(t, tt, "Test connection")
	if d.test.res.Err != nil || !hasPrefix(tt, "Connected, replied in") {
		t.Fatalf("custom connection test: %v %q", d.test.res.Err, firstTexts(tt))
	}
	click(t, tt, "Save")
	frames(tt)
	if a.provDlg.open {
		t.Fatalf("Save left the dialog open: %q (%q)", a.provDlg.err, a.provDlg.errMore)
	}
	m, ok := a.featureModel(local.LLM, hotkey.Transcribe)
	if !ok || m.ID != "custom" {
		t.Fatalf("saved custom service is not usable: %+v, %v", m, ok)
	}
	if !hasExact(tt, "mock-model") {
		t.Errorf("Home does not show the saved model: %q", tt.Texts())
	}
	got := requests()
	if len(got) == 0 || !strings.HasPrefix(got[0], "/v1/chat/completions Bearer sk-mock-0123456789 ") ||
		!strings.Contains(got[0], `"model":"mock-model"`) {
		t.Fatalf("custom test requests %q", got)
	}
}

// TestHomeLanguageSetupUsesConfiguredService: Home's setup action reopens
// the service the user chose when its key is missing, with the saved address
// and model, instead of starting a blank custom API setup.
func TestHomeLanguageSetupUsesConfiguredService(t *testing.T) {
	useKeys(t, &memKeys{m: map[string]string{}})
	a, _, tt := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) {
		s.Providers.LLM = []settings.Provider{{ID: "deepseek", Endpoint: "https://deepseek.example/v1", Model: "deepseek-chat"}}
	})
	a.navigate("/home")
	clickControl(t, tt, "Polishes, translates and writes: Set up…")
	d := a.provDlg
	if !d.open || d.id != "deepseek" || d.endpoint != "https://deepseek.example/v1" || d.setup().Model != "deepseek-chat" {
		t.Fatalf("Home opened the wrong setup: path %s, dialog %+v", a.shownPath(), d)
	}
	if a.hasKey(local.LLM, "deepseek") {
		t.Fatal("the regression setup must start without its saved key")
	}
}

// TestLLMServicesOnlineBeforeThisMac: online services are the first LLM
// card section, with this Mac's servers kept below them.
func TestLLMServicesOnlineBeforeThisMac(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 1600)
	a.navigate(remotePath)
	frames(tt)
	texts := tt.Texts()
	online := slices.Index(texts, "Online services")
	here := slices.Index(texts, platformText("On this Mac"))
	if online < 0 || here < 0 {
		t.Fatalf("missing LLM sections: online %d, this Mac %d: %q", online, here, texts)
	}
	if online > here {
		t.Errorf("online services are after this Mac's servers: %q", texts)
	}
	local := []string{"Ollama", "LM Studio"}
	if omlxHere {
		local = append(local, "oMLX") // Apple silicon only (remote_link.go)
	}
	for _, name := range local {
		if !has(tt, name) {
			t.Errorf("local service %q is missing: %q", name, texts)
		}
	}
}

// ollamaServer is Ollama with qwen3:8b and llama3.2:3b pulled: its
// OpenAI-compatible API under /v1 only, a model it lacks answered with
// its 404, any other path with Go's plain 404.
func ollamaServer(t *testing.T) *httptest.Server {
	t.Helper()
	have := []string{"qwen3:8b", "llama3.2:3b"}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			var list struct {
				Data []map[string]string `json:"data"`
			}
			for _, m := range have {
				list.Data = append(list.Data, map[string]string{"id": m, "object": "model"})
			}
			_ = json.NewEncoder(w).Encode(list)
		case "/v1/chat/completions":
			var body struct{ Model string }
			_ = json.NewDecoder(r.Body).Decode(&body)
			if !slices.Contains(have, body.Model) {
				w.WriteHeader(http.StatusNotFound)
				_, _ = w.Write([]byte(`{"error":{"message":"model \"` + body.Model + `\" not found, try pulling it first","type":"api_error"}}`))
				return
			}
			_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	return srv
}

// TestOllamaModelMenuListsServer (#3950): with Ollama's root as the
// address and the preset's qwen3 (not pulled), Test connection says the
// model is missing and names the pulled ones, and the Model menu offers
// them; with one of them chosen the test passes.
func TestOllamaModelMenuListsServer(t *testing.T) {
	useKeys(t, &memKeys{m: map[string]string{}})
	srv := ollamaServer(t)
	a, _, tt := newTestApp(t)
	a.navigate(remotePath)
	frames(tt)
	a.openProviderDialog(local.LLM, "ollama")
	frames(tt)
	d := &a.provDlg
	if d.model != "qwen3" || d.served != nil {
		t.Fatalf("opened with model %q, served %v", d.model, d.served)
	}
	runListModels = providers.Models
	t.Cleanup(func() { runListModels = failListModels })
	d.endpoint = srv.URL // the root Ollama prints, no /v1
	click(t, tt, "Test connection")
	if want := "The server does not have this model. It has: qwen3:8b, llama3.2:3b"; !has(tt, want) {
		t.Errorf("no %q: %q", want, firstTexts(tt))
	}
	if got := d.modelOptions(lookupService(local.LLM, "ollama").models); !slices.Equal(got, []string{"qwen3:8b", "llama3.2:3b", "qwen3", otherModel()}) {
		t.Errorf("menu %q", got)
	}
	d.model = "qwen3:8b"
	click(t, tt, "Test connection")
	if d.test.res.Err != nil || !hasPrefix(tt, "Connected, replied in") {
		t.Errorf("with qwen3:8b: %v %q", d.test.res.Err, firstTexts(tt))
	}

	// A wrong path says the address, not the model; the menu goes back to
	// the preset's list rather than keep the other address's.
	d.endpoint = srv.URL + "/api"
	click(t, tt, "Test connection")
	if llm.Code(d.test.res.Err) != llm.CodeAddress || d.served != nil {
		t.Errorf("at /api: %v, served %v", d.test.res.Err, d.served)
	}
}

// TestProviderDialogOffer: a new, untouched setup takes the server's
// first model when it lacks the default; a typed model ID the server has
// becomes its menu item; a setup the user changed keeps its model.
func TestProviderDialogOffer(t *testing.T) {
	useKeys(t, &memKeys{m: map[string]string{}})
	a, _, _ := newTestApp(t)
	served := []string{"qwen3:8b", "llama3.2:3b"}

	a.openProviderDialog(local.LLM, "ollama")
	a.provDlg.offer(served)
	if d := a.provDlg; d.model != "qwen3:8b" || d.unsaved() {
		t.Errorf("new setup: model %q, unsaved %v", d.model, d.unsaved())
	}

	a.openProviderDialog(local.LLM, "ollama")
	a.provDlg.model, a.provDlg.customModel = otherModel(), " llama3.2:3b "
	a.provDlg.offer(served)
	if d := a.provDlg; d.model != "llama3.2:3b" || d.customModel != "" {
		t.Errorf("typed id: model %q, custom %q", d.model, d.customModel)
	}

	a.openProviderDialog(local.LLM, "ollama")
	a.provDlg.endpoint = "http://127.0.0.1:11434"
	a.provDlg.offer(served)
	if d := a.provDlg; d.model != "qwen3" {
		t.Errorf("changed setup: model %q", d.model)
	}
	if got := a.provDlg.modelOptions(nil); !slices.Equal(got, []string{"qwen3:8b", "llama3.2:3b", "qwen3", otherModel()}) {
		t.Errorf("menu %q", got)
	}
}

// TestSavedOllamaSetupMenuIsTheServersModels (#3950): opening a saved
// Ollama setup asks the server for its models, and the Model menu is
// exactly the pulled ones and Other: no preset name that is not pulled.
// Test connection passes with the saved model.
func TestSavedOllamaSetupMenuIsTheServersModels(t *testing.T) {
	useKeys(t, &memKeys{m: map[string]string{}})
	srv := ollamaServer(t)
	a, _, tt := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) {
		s.Providers.LLM = []settings.Provider{{ID: "ollama", Endpoint: srv.URL, Model: "llama3.2:3b"}}
	})
	runListModels = providers.Models
	t.Cleanup(func() { runListModels = failListModels })
	a.navigate(remotePath)
	frames(tt)
	a.openProviderDialog(local.LLM, "ollama")
	frames(tt)
	d := &a.provDlg
	if got := d.modelOptions(lookupService(local.LLM, "ollama").models); !slices.Equal(got, []string{"qwen3:8b", "llama3.2:3b", otherModel()}) {
		t.Fatalf("menu %q, served %q", got, d.served)
	}
	if d.model != "llama3.2:3b" {
		t.Errorf("model %q", d.model)
	}
	click(t, tt, "Test connection")
	if d.test.res.Err != nil || !hasPrefix(tt, "Connected, replied in") {
		t.Errorf("test connection: %v %q", d.test.res.Err, firstTexts(tt))
	}
}

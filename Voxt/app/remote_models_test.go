package main

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"slices"
	"sync"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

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
	for _, name := range []string{"Ollama", "oMLX", "LM Studio"} {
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

// TestKeyedServiceModelMenuListsServer: a service that needs a key
// (OpenAI) is asked for its models when its dialog opens with a saved
// key, and the Model menu is the answer; with no key it is not asked and
// the menu is the preset's.
func TestKeyedServiceModelMenuListsServer(t *testing.T) {
	keys := &memKeys{m: map[string]string{}}
	useKeys(t, keys)
	var mu sync.Mutex
	var asked []string // the key of each request
	runListModels = func(_ context.Context, p settings.Provider, key string, _ *http.Client) ([]string, error) {
		mu.Lock()
		defer mu.Unlock()
		asked = append(asked, p.ID+" "+key)
		return []string{"gpt-6.1-sol", "gpt-5.2"}, nil
	}
	t.Cleanup(func() { runListModels = failListModels })
	a, _, tt := newTestApp(t)
	a.navigate(remotePath)
	frames(tt)
	preset := lookupService(local.LLM, "openai").models

	a.openProviderDialog(local.LLM, "openai")
	frames(tt)
	if got := a.provDlg.modelOptions(preset); len(asked) != 0 || !slices.Equal(got, append(slices.Clone(preset), otherModel())) {
		t.Errorf("with no key: asked %d times, menu %q", len(asked), got)
	}
	a.provDlg = providerDialog{}

	if err := keys.Set(providers.Account(local.LLM, "openai"), "", "sk-saved"); err != nil {
		t.Fatal(err)
	}
	a.openProviderDialog(local.LLM, "openai")
	frames(tt)
	if !slices.Equal(asked, []string{"openai sk-saved"}) {
		t.Errorf("with a saved key: asked %q", asked)
	}
	if got, want := a.provDlg.modelOptions(preset), []string{"gpt-6.1-sol", "gpt-5.2", "gpt-4.1-mini", otherModel()}; !slices.Equal(got, want) {
		t.Errorf("menu %q, want %q", got, want)
	}
}

// staleKeyring fires a hook once inside Get, so a test can run a
// re-entrant discovery while an older one is still reading the keychain.
type staleKeyring struct {
	memKeys
	beforeGet func()
}

func (k *staleKeyring) Get(account string) (string, error) {
	if k.beforeGet != nil {
		hook := k.beforeGet
		k.beforeGet = nil
		hook()
	}
	return k.memKeys.Get(account)
}

// TestStaleDiscoveryCompletionIsRejected: an older discovery whose
// keychain read returns after a newer discovery filled the Model menu
// must not touch it — not with no key, not with an error, not with an
// empty answer. Only the dialog's latest listModels call may answer.
func TestStaleDiscoveryCompletionIsRejected(t *testing.T) {
	for _, stale := range []struct {
		name   string
		saved  string // the older call's saved key, "": none
		models []string
		err    error
	}{
		{"no-key", "", nil, nil},
		{"error", "sk-old", nil, errors.New("offline")},
		{"empty", "sk-old", []string{}, nil},
	} {
		t.Run(stale.name, func(t *testing.T) {
			acct := providers.Account(local.LLM, "openai")
			keys := &staleKeyring{memKeys: memKeys{m: map[string]string{}}}
			useKeys(t, &keys.memKeys)
			if stale.saved != "" {
				if err := keys.Set(acct, "", stale.saved); err != nil {
					t.Fatal(err)
				}
			}
			runListModels = func(_ context.Context, _ settings.Provider, key string, _ *http.Client) ([]string, error) {
				if key == "sk-test" {
					return []string{"fresh-chat"}, nil
				}
				return stale.models, stale.err
			}
			t.Cleanup(func() { runListModels = failListModels })
			a, _, _ := newTestApp(t)
			a.keys = keys
			a.keyMasks[acct] = ""
			keys.beforeGet = func() {
				a.provDlg.key = "sk-test"
				a.listModels()
			}

			a.openProviderDialog(local.LLM, "openai")

			if got, want := a.provDlg.served, []string{"fresh-chat"}; !slices.Equal(got, want) {
				t.Errorf("stale %s completion replaced the newer discovery: served %q, want %q", stale.name, got, want)
			}
		})
	}
}

// TestChatGPTDialogDoesNotDiscoverModels: a saved ChatGPT sign-in must not
// leak its credential to the OpenAI-compatible model-discovery request.
func TestChatGPTDialogDoesNotDiscoverModels(t *testing.T) {
	useKeys(t, &memKeys{m: map[string]string{"llm.codex": signedInItem(t)}})
	var mu sync.Mutex
	calls := 0
	runListModels = func(_ context.Context, _ settings.Provider, _ string, _ *http.Client) ([]string, error) {
		mu.Lock()
		defer mu.Unlock()
		calls++
		return []string{"unexpected-model"}, nil
	}
	t.Cleanup(func() { runListModels = failListModels })
	a, _, tt := newTestApp(t)
	a.navigate(remotePath)
	frames(tt)

	a.openProviderDialog(local.LLM, providers.ChatGPT)
	frames(tt)
	mu.Lock()
	got := calls
	mu.Unlock()
	if got != 0 {
		t.Errorf("model discovery ran %d times with a saved Codex sign-in", got)
	}
}

package main

// The remote language models in the app: a session through a remote
// model over a local mock of an OpenAI-compatible server, and the Remote
// models page's dialog saving a setup and its key.

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// memKeys is a keyring in memory (the Keychain's stand-in).
type memKeys struct {
	mu sync.Mutex
	m  map[string]string
}

func (k *memKeys) Get(id string) (string, error) {
	k.mu.Lock()
	defer k.mu.Unlock()
	return k.m[id], nil
}

func (k *memKeys) Set(id, _, value string) error {
	k.mu.Lock()
	defer k.mu.Unlock()
	if value == "" {
		delete(k.m, id)
	} else {
		k.m[id] = value
	}
	return nil
}

// useKeys makes new apps keep their keys in k.
func useKeys(t *testing.T, k *memKeys) {
	old := newKeyring
	newKeyring = func() keyring { return k }
	t.Cleanup(func() { newKeyring = old })
}

// mockOpenAI is an OpenAI-compatible server that streams answer, and the
// requests it got (path, Authorization, body).
func mockOpenAI(t *testing.T, answer string) (*httptest.Server, func() []string) {
	var mu sync.Mutex
	var got []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		raw, _ := json.Marshal(body)
		mu.Lock()
		got = append(got, r.URL.Path+" "+r.Header.Get("Authorization")+" "+string(raw))
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		for _, part := range strings.SplitAfter(answer, "，") {
			fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":%q}}]}\n\n", part)
			w.(http.Flusher).Flush()
		}
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
	}))
	t.Cleanup(srv.Close)
	return srv, func() []string {
		mu.Lock()
		defer mu.Unlock()
		return append([]string(nil), got...)
	}
}

// TestRemoteModelEndToEnd: with no local language model, Translate's
// remote model (its key in the keyring) translates the selection: one
// streamed request to /v1/chat/completions with the key and the model,
// its answer pasted and kept in the history.
func TestRemoteModelEndToEnd(t *testing.T) {
	srv, requests := mockOpenAI(t, "早上好，团队。")
	useKeys(t, &memKeys{m: map[string]string{"llm." + llm.Custom: "sk-mock-123"}})
	ev := script(t, hotkeyLine(0, "translate/0", proto.PhaseTrigger))
	a := newSessionApp(t, helpertest.Opt("selection", "Good morning, team.")+","+ev, func(s *settings.Settings) {
		s.Features.Translate.Target = "zh-Hans"
		s.Features.Translate.LLM = llm.Custom
		s.Providers.LLM = []settings.Provider{{ID: llm.Custom, Endpoint: srv.URL + "/v1", Model: "mock-model"}}
	}, local.NotInstalled{})
	a.pump("the end", func() bool { return a.sess.State.Ended() })
	if end := a.sess; end.State != session.Done || end.Result != "早上好，团队。" || !end.Inserted {
		t.Fatalf("end %+v", end)
	}
	if p := a.pasted(); len(p) != 1 || p[0].Text != "早上好，团队。" {
		t.Errorf("pasted %+v", p)
	}
	got := requests()
	if len(got) != 1 || !strings.HasPrefix(got[0], "/v1/chat/completions Bearer sk-mock-123 ") ||
		!strings.Contains(got[0], `"model":"mock-model"`) || !strings.Contains(got[0], `"stream":true`) || !strings.Contains(got[0], "Good morning, team.") {
		t.Fatalf("requests %q", got)
	}
	if es := a.history(); len(es) != 1 || es[0].LLMProvider != llm.Custom {
		t.Errorf("history %+v", es)
	}
}

// TestRemoteModelOverResponses: a setup on the Responses API goes to
// /v1/responses, with store off, and its answer is pasted.
func TestRemoteModelOverResponses(t *testing.T) {
	var mu sync.Mutex
	var got []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		raw, _ := json.Marshal(body)
		mu.Lock()
		got = append(got, r.URL.Path+" "+string(raw))
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"status\":\"in_progress\"}}\n\n")
		for _, part := range []string{"早上好，", "团队。"} {
			fmt.Fprintf(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":%q}\n\n", part)
		}
		fmt.Fprint(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[],\"usage\":{\"input_tokens\":3,\"output_tokens\":2,\"total_tokens\":5}}}\n\n")
	}))
	t.Cleanup(srv.Close)
	useKeys(t, &memKeys{m: map[string]string{"llm." + llm.Custom: "sk-mock-123"}})
	ev := script(t, hotkeyLine(0, "translate/0", proto.PhaseTrigger))
	a := newSessionApp(t, helpertest.Opt("selection", "Good morning, team.")+","+ev, func(s *settings.Settings) {
		s.Features.Translate.Target = "zh-Hans"
		s.Features.Translate.LLM = llm.Custom
		s.Providers.LLM = []settings.Provider{{ID: llm.Custom, Endpoint: srv.URL + "/v1", Model: "mock-model", APIFormat: llm.APIResponses}}
	}, local.NotInstalled{})
	a.pump("the end", func() bool { return a.sess.State.Ended() })
	if end := a.sess; end.State != session.Done || end.Result != "早上好，团队。" {
		t.Fatalf("end %+v", end)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(got) != 1 || !strings.HasPrefix(got[0], "/v1/responses ") || !strings.Contains(got[0], `"store":false`) || !strings.Contains(got[0], "Good morning, team.") || strings.Contains(got[0], `"messages"`) {
		t.Fatalf("requests %q", got)
	}
}

// TestRemoteErrorKeepsNoKey: a remote model that quotes the key in its
// error fails the session, and the error kept in the history has the key
// blanked out.
func TestRemoteErrorKeepsNoKey(t *testing.T) {
	const key = "sk-mock-secret-77"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		fmt.Fprintf(w, `{"error":{"message":"invalid header %s"}}`, r.Header.Get("Authorization"))
	}))
	t.Cleanup(srv.Close)
	useKeys(t, &memKeys{m: map[string]string{"llm." + llm.Custom: key}})
	ev := script(t, hotkeyLine(0, "translate/0", proto.PhaseTrigger))
	a := newSessionApp(t, helpertest.Opt("selection", "Good morning, team.")+","+ev, func(s *settings.Settings) {
		s.Features.Translate.Target = "zh-Hans"
		s.Features.Translate.LLM = llm.Custom
		s.Providers.LLM = []settings.Provider{{ID: llm.Custom, Endpoint: srv.URL + "/v1", Model: "mock-model"}}
	}, local.NotInstalled{})
	a.pump("the end", func() bool { return a.sess.State.Ended() })
	if a.sess.State != session.Failed {
		t.Fatalf("end %+v", a.sess)
	}
	es := a.history()
	if len(es) != 1 || !strings.Contains(es[0].Error, "invalid header Bearer [key]") || strings.Contains(es[0].Error, key) {
		t.Fatalf("history %+v", es)
	}
}

// TestRemotePage: setting a service up on the Language models page saves
// its key in the keyring (never the settings) and offers its model to the
// features; Remove takes both away again.
func TestRemotePage(t *testing.T) {
	keys := &memKeys{m: map[string]string{}}
	useKeys(t, keys)
	a, _, tt := newTestApp(t)
	a.navigate(remotePath)
	frames(tt)
	a.settingsForm.search = "never your audio"
	frames(tt)
	if !has(tt, "Voxt sends the language model the recognised or selected text, never your audio.") {
		t.Fatalf("the Language models page has no text-only privacy notice: %q", firstTexts(tt))
	}
	a.settingsForm.search = ""
	frames(tt)
	// The groups say where a service runs; their cards carry no label of it.
	if !has(tt, "On this Mac") || !has(tt, "Online services") || has(tt, "Remote") {
		t.Errorf("where labels: %q", tt.Texts())
	}
	scrollSettingsToText(tt, "DeepSeek")
	clickControl(t, tt, "DeepSeek")
	frames(tt)
	a.provDlg.key = "sk-deep-0123456789"
	click(t, tt, "Save")
	frames(tt)
	if keys.m["llm.deepseek"] != "sk-deep-0123456789" {
		t.Fatalf("keys %v", keys.m)
	}
	if p, ok := a.lib.settings.Get().Providers.LLM, true; !ok || len(p) != 1 || p[0].ID != "deepseek" || p[0].Model != "" {
		t.Fatalf("setups %+v", p)
	}
	raw, _ := json.Marshal(a.lib.settings.Get())
	if strings.Contains(string(raw), "sk-deep") {
		t.Fatal("the key is in the settings")
	}
	// Set up, it leaves the online group, so its card says where it runs.
	if !has(tt, "sk-…6789") || !has(tt, "Used by Transcribe · Translate · Rewrite") || !has(tt, "Remote") {
		t.Errorf("no mask of the saved key, where it is used, or where it runs: %q", tt.Texts())
	}
	m, ok := a.featureModel(local.LLM, hotkey.Rewrite)
	if !ok || m.ID != "deepseek" || m.Name != "DeepSeek · deepseek-flash" {
		t.Fatalf("Rewrite's model %+v %v", m, ok)
	}
	a.openProviderDialog(local.LLM, "deepseek")
	frames(tt)
	clickControl(t, tt, "Remove DeepSeek")
	frames(tt)
	if len(keys.m) != 0 || len(a.lib.settings.Get().Providers.LLM) != 0 || len(a.installed(local.LLM)) != 0 {
		t.Fatalf("after Remove: keys %v, setups %+v", keys.m, a.lib.settings.Get().Providers.LLM)
	}
}

// TestSetupMissingItsKey: the bug was a setup brought over from Voxt 1.x
// without its key, listed on the Language models page while the sidebar
// said only "No language model". Its card says the key is needed and has
// Complete setup; the sidebar's card names the service, and its Complete
// setup opens that service's dialog on the page.
func TestSetupMissingItsKey(t *testing.T) {
	useKeys(t, &memKeys{m: map[string]string{}})
	a, _, tt := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) { s.Providers.LLM = []settings.Provider{{ID: "deepseek"}} })
	a.local = &fakeLocal{ASRP: &fakeTranscriptions{}} // the speech models came over: only the language model is missing
	a.checkModels()
	a.navigate("/home")
	if !has(tt, "DeepSeek needs its API key. Paste it again to use it.") || !has(tt, "Complete setup") {
		t.Fatalf("sidebar: %q", tt.Texts())
	}
	click(t, tt, "Complete setup")
	if a.shownPath() != remotePath || !a.provDlg.open || a.provDlg.id != "deepseek" {
		t.Fatalf("Complete setup: %s, dialog %+v", a.shownPath(), a.provDlg.open)
	}
	a.provDlg = providerDialog{}
	if !has(tt, "API key needed") || !slices.Contains(tt.AccessLabels(), "Complete setup of DeepSeek") {
		t.Fatalf("card: %q", tt.Texts())
	}
	if err := tt.ClickControl("Complete setup of DeepSeek"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if !a.provDlg.open || a.provDlg.id != "deepseek" {
		t.Errorf("the card's Complete setup: %+v", a.provDlg.open)
	}
}

// TestDialogTestWithoutKey: the bug was a connection test with no API key
// whose ⓘ (and its access label) said only "llm.no_key provider=…". The
// ⓘ tells the whole reason in words, and the reason fits the dialog the
// key is typed in.
func TestDialogTestWithoutKey(t *testing.T) {
	useKeys(t, &memKeys{m: map[string]string{}})
	a, _, tt := newTestApp(t)
	a.navigate(remotePath)
	scrollSettingsToText(tt, "Anthropic")
	clickControl(t, tt, "Anthropic")
	click(t, tt, "Test connection")
	const want = "Paste the service's API key above, then test again."
	if a.provDlg.test.res.Err == nil || !has(tt, want) {
		t.Fatalf("test %+v, texts %q", a.provDlg.test, tt.Texts())
	}
	var info string
	for _, l := range tt.AccessLabels() {
		if strings.Contains(l, "llm.no_key") {
			info = l
		}
	}
	if !strings.HasPrefix(info, want) {
		t.Errorf("the ⓘ says %q", info)
	}
}

// TestTwoCustomServers (Wall 132): a second custom server keeps its own
// address, model and key. Translate set to it asks only its server, with
// its key; the first server gets nothing.
func TestTwoCustomServers(t *testing.T) {
	first, firstRequests := mockOpenAI(t, "不该用到。")
	second, secondRequests := mockOpenAI(t, "早上好，团队。")
	useKeys(t, &memKeys{m: map[string]string{"llm.custom": "sk-first-1", "llm.custom-2": "sk-second-2"}})
	ev := script(t, hotkeyLine(0, "translate/0", proto.PhaseTrigger))
	a := newSessionApp(t, helpertest.Opt("selection", "Good morning, team.")+","+ev, func(s *settings.Settings) {
		s.Features.Translate.Target = "zh-Hans"
		s.Features.Translate.LLM = "custom-2"
		s.Providers.LLM = []settings.Provider{
			{ID: llm.Custom, Endpoint: first.URL + "/v1", Model: "model-a"},
			{ID: "custom-2", Endpoint: second.URL + "/v1", Model: "model-b"},
		}
	}, local.NotInstalled{})
	a.pump("the end", func() bool { return a.sess.State.Ended() })
	if end := a.sess; end.State != session.Done || end.Result != "早上好，团队。" {
		t.Fatalf("end %+v", end)
	}
	got := secondRequests()
	if len(got) != 1 || !strings.HasPrefix(got[0], "/v1/chat/completions Bearer sk-second-2 ") || !strings.Contains(got[0], `"model":"model-b"`) {
		t.Fatalf("second server's requests %q", got)
	}
	if got := firstRequests(); len(got) != 0 {
		t.Fatalf("the first server was asked %q", got)
	}
}

// TestAddCustomServer (Wall 132): with the custom server set up, the page
// offers another; its dialog saves a second setup under "custom-2" with
// its own Keychain account, and its card is named apart from the first.
func TestAddCustomServer(t *testing.T) {
	keys := &memKeys{m: map[string]string{"llm.custom": "sk-first-0123456789"}}
	useKeys(t, keys)
	a, _, tt := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) {
		s.Providers.LLM = []settings.Provider{{ID: llm.Custom, Endpoint: "https://a.example/v1", Model: "model-a"}}
	})
	a.syncRemote()
	a.navigate(remotePath)
	frames(tt)
	scrollSettingsToText(tt, "Add another custom service")
	click(t, tt, "Add another custom service")
	frames(tt)
	if d := a.provDlg; !d.open || d.id != "custom-2" {
		t.Fatalf("dialog %q open %v", d.id, d.open)
	}
	a.provDlg.endpoint, a.provDlg.model, a.provDlg.customModel = "https://b.example/v1", otherModel(), "model-b"
	a.provDlg.key = "sk-second-0123456789"
	click(t, tt, "Save")
	frames(tt)
	if keys.m["llm.custom"] != "sk-first-0123456789" || keys.m["llm.custom-2"] != "sk-second-0123456789" {
		t.Fatalf("keys %v", keys.m)
	}
	p := a.lib.settings.Get().Providers.LLM
	if len(p) != 2 || p[1].ID != "custom-2" || p[1].Endpoint != "https://b.example/v1" || p[1].Model != "model-b" || p[0].Model != "model-a" {
		t.Fatalf("setups %+v", p)
	}
	if !has(tt, "Custom 2 (OpenAI-compatible)") {
		t.Errorf("no card of the second server: %q", tt.Texts())
	}
	var ids []string
	for _, m := range a.installed(local.LLM) {
		ids = append(ids, m.ID)
	}
	if !slices.Contains(ids, llm.Custom) || !slices.Contains(ids, "custom-2") {
		t.Errorf("language models %q", ids)
	}
	if a.addCustomProvider(); a.provDlg.id != "custom-3" {
		t.Errorf("next custom %q", a.provDlg.id)
	}
}

// TestDragFallbackOrder (Wall 132): dragging the last row of Switch
// models' order above the first puts that model first, past the row
// between them, as the arrows move a model one place.
func TestDragFallbackOrder(t *testing.T) {
	useKeys(t, &memKeys{m: map[string]string{"llm.custom": "k1", "llm.custom-2": "k2", "llm.custom-3": "k3"}})
	a, _, tt := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) {
		s.Models.LLMSwitch = true
		s.Providers.LLM = []settings.Provider{
			{ID: llm.Custom, Endpoint: "https://a.example/v1", Model: "m1"},
			{ID: "custom-2", Endpoint: "https://b.example/v1", Model: "m2"},
			{ID: "custom-3", Endpoint: "https://c.example/v1", Model: "m3"},
		}
	})
	a.syncRemote()
	a.navigate(remotePath)
	frames(tt)
	scrollSettingsToText(tt, "Order to try, from first to last. Drag a model, or use its arrows:")
	row := func(model string) ui.Rect { // a row's model line
		r, ok := tt.Find(model)
		if !ok {
			t.Fatalf("no row of %q in %q", model, tt.Texts())
		}
		return r
	}
	from, to := row("m3"), row("m1")
	x, y := from.X+from.W/2, from.Y+from.H/2
	top := to.Y - (from.Y-to.Y)/4 // the top half of the first row: its model line is the row's lower half
	tt.Press(x, y)
	for step := float32(1); step <= 8; step++ {
		tt.Move(x, y+(top-y)*step/8)
		frames(tt)
	}
	tt.Release(x, top)
	frames(tt)
	if got := a.lib.settings.Get().Models.LLMOrder; !slices.Equal(got, []string{"custom-3", llm.Custom, "custom-2"}) {
		t.Fatalf("order after the drag %q", got)
	}
}

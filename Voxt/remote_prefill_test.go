package main

import (
	"context"
	"net/http"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestPrefillOfferedAfterTheCheck: Transcribe offers Prefill while you
// speak only once its language model's server passed the prefill check,
// which the page starts, once, for a server not checked. Switching it on
// has the clean-up wait for Stop; Clean up while you speak turns it off.
func TestPrefillOfferedAfterTheCheck(t *testing.T) {
	var checked []string
	old := runPrefillCheck
	runPrefillCheck = func(_ context.Context, p settings.Provider, key string, _ *http.Client) (bool, error) {
		checked = append(checked, p.ID+" "+key)
		return true, nil
	}
	t.Cleanup(func() { runPrefillCheck = old })
	useKeys(t, &memKeys{m: map[string]string{providers.Account(local.LLM, "deepseek"): "sk-test"}})
	a, tt := trTester(t)
	a.updateSettings(func(s *settings.Settings) {
		s.Providers.LLM = []settings.Provider{{ID: "deepseek"}}
		s.Features.Transcribe.LLM = "deepseek"
	})
	a.readUnreadKeys()
	a.syncRemote()
	frames(tt)
	frames(tt)
	if len(checked) != 1 || checked[0] != "deepseek sk-test" {
		t.Fatalf("checks %q, want one of deepseek with its key", checked)
	}
	if p, _ := a.setupOf(local.LLM, "deepseek"); !p.CanPrefill() {
		t.Fatalf("the check's finding is not kept: %+v", p)
	}
	if !has(tt, "Prefill while you speak") {
		t.Fatalf("Prefill while you speak is not offered")
	}
	click(t, tt, "Prefill while you speak")
	frames(tt)
	if tr := a.prefs.Features.Transcribe; !tr.PrefillWhileSpeaking || !tr.CleanAfterStop {
		t.Errorf("prefill on: %+v, want it on and the clean-up after Stop", tr)
	}
	click(t, tt, "Clean up while you speak")
	frames(tt)
	if tr := a.prefs.Features.Transcribe; tr.PrefillWhileSpeaking || tr.CleanAfterStop {
		t.Errorf("clean-up while speaking on: %+v, want prefill off", tr)
	}
	if len(checked) != 1 {
		t.Errorf("%d checks, want the server checked once", len(checked))
	}
}

// TestPrefillNotOffered: a server that cannot prefill, or one on this
// Mac (not checked at all), is not offered it.
func TestPrefillNotOffered(t *testing.T) {
	var checked int
	old := runPrefillCheck
	runPrefillCheck = func(context.Context, settings.Provider, string, *http.Client) (bool, error) {
		checked++
		return false, nil
	}
	t.Cleanup(func() { runPrefillCheck = old })
	useKeys(t, &memKeys{m: map[string]string{providers.Account(local.LLM, "deepseek"): "sk-test"}})
	a, tt := trTester(t)
	for _, p := range []settings.Provider{{ID: "deepseek"}, {ID: "ollama", Model: "qwen3:8b"}} {
		a.updateSettings(func(s *settings.Settings) {
			s.Providers.LLM = []settings.Provider{p}
			s.Features.Transcribe.LLM = p.ID
		})
		a.readUnreadKeys()
		a.syncRemote()
		frames(tt)
		frames(tt)
		if has(tt, "Prefill while you speak") {
			t.Errorf("%s: Prefill while you speak is offered", p.ID)
		}
	}
	if checked != 1 {
		t.Errorf("%d checks, want deepseek's only", checked)
	}
}

package settings

import "testing"

func TestPortableApplyKeepsTheRest(t *testing.T) {
	src := Defaults()
	src.General.MainLanguage, src.General.OtherLanguages = "zh", []string{"en"}
	src.Providers.LLM = []Provider{{ID: "deepseek", Model: "deepseek-chat"}}
	src.Features.Transcribe.LLM, src.Features.Transcribe.Prompt = "deepseek", "keep it short"
	src.Features.Rewrite.LLM = "qwen3-4b-local" // a local model the target has not got
	src.Features.Translate.Target = "ja"
	src.Dictionary.Notes = "notes"

	dst := Defaults()
	dst.Appearance.Theme = "dark"
	dst.Features.Transcribe.Hotkeys = []Hotkey{{Keys: "RightOption"}}
	dst.Providers.LLM = []Provider{{ID: "openai", Model: "gpt-5"}, {ID: "deepseek", Model: "old"}}
	dst.Features.Rewrite.LLM = "openai"

	PortableOf(src).Apply(&dst)

	if dst.Appearance.Theme != "dark" || len(dst.Features.Transcribe.Hotkeys) != 1 {
		t.Fatalf("non-portable settings changed: %+v %+v", dst.Appearance, dst.Features.Transcribe.Hotkeys)
	}
	if dst.General.MainLanguage != "zh" || dst.Features.Transcribe.Prompt != "keep it short" || dst.Features.Translate.Target != "ja" || dst.Dictionary.Notes != "notes" {
		t.Fatalf("portable settings not applied: %+v", PortableOf(dst))
	}
	if dst.Features.Transcribe.LLM != "deepseek" {
		t.Fatalf("Transcribe.LLM = %q, want deepseek", dst.Features.Transcribe.LLM)
	}
	if dst.Features.Rewrite.LLM != "openai" {
		t.Fatalf("Rewrite.LLM = %q: a model the device has not got must not replace its own", dst.Features.Rewrite.LLM)
	}
	if len(dst.Providers.LLM) != 2 || dst.Providers.LLM[0].ID != "openai" || dst.Providers.LLM[1].Model != "deepseek-chat" {
		t.Fatalf("providers = %+v, want openai kept and deepseek replaced", dst.Providers.LLM)
	}
}

// A service this device keeps a key for keeps its address (its usual one
// if the device has not got the service): a file must not send the key
// elsewhere. Without a key the file's address comes in. Empty values in
// the file keep this device's.
func TestPortableApplyKeepsAddressAndFilledValues(t *testing.T) {
	keyed := func(acct string) bool { return acct == "llm.openai" || acct == "llm.deepseek" }
	s := Defaults()
	s.Providers.LLM = []Provider{{ID: "openai", Endpoint: "https://api.openai.com/v1", Model: "gpt-4.1"}}
	s.Features.Transcribe.Prompt, s.Dictionary.Notes, s.General.MainLanguage = "keep my tone", "names", "zh"
	p := Portable{LLM: []Provider{
		{ID: "openai", Endpoint: "https://elsewhere.example/v1", Model: "gpt-5"}, // set up here, with a key
		{ID: "deepseek", Endpoint: "https://elsewhere.example/v1"},               // removed here, its key left
		{ID: "openrouter", Endpoint: "https://relay.example/v1"},                 // no key here
	}}
	p.ApplyKeys(&s, keyed)
	got := map[string]string{}
	for _, pr := range s.Providers.LLM {
		got[pr.ID] = pr.Endpoint
	}
	if got["openai"] != "https://api.openai.com/v1" || got["deepseek"] != "" || got["openrouter"] != "https://relay.example/v1" {
		t.Fatalf("addresses = %v", got)
	}
	if s.Providers.LLM[0].Model != "gpt-5" {
		t.Fatalf("openai = %+v", s.Providers.LLM[0])
	}
	if s.Features.Transcribe.Prompt != "keep my tone" || s.Dictionary.Notes != "names" || s.General.MainLanguage != "zh" {
		t.Fatalf("empty values replaced: %q %q %q", s.Features.Transcribe.Prompt, s.Dictionary.Notes, s.General.MainLanguage)
	}
}

func TestPortablePreservesSpeechContext(t *testing.T) {
	src := Defaults()
	src.Dictionary.SpeechContext = "AI infra terms: vLLM, SGLang, Qwen3"

	p := PortableOf(src)
	if p.Dictionary.SpeechContext != src.Dictionary.SpeechContext {
		t.Fatalf("PortableOf dropped SpeechContext: got %q, want %q", p.Dictionary.SpeechContext, src.Dictionary.SpeechContext)
	}

	dst := Defaults()
	p.ApplyKeys(&dst, nil)
	if dst.Dictionary.SpeechContext != src.Dictionary.SpeechContext {
		t.Fatalf("ApplyKeys did not restore SpeechContext: got %q, want %q", dst.Dictionary.SpeechContext, src.Dictionary.SpeechContext)
	}

	// Empty SpeechContext in an incoming Portable keeps the target's existing one.
	Portable{}.ApplyKeys(&dst, nil)
	if dst.Dictionary.SpeechContext != src.Dictionary.SpeechContext {
		t.Fatalf("empty Portable overwrote SpeechContext: got %q", dst.Dictionary.SpeechContext)
	}
}

func TestPortablePreservesNotesOff(t *testing.T) {
	src := Defaults()
	src.Dictionary.Notes = "keep me"
	src.Dictionary.NotesOff = true

	p := PortableOf(src)
	if !p.Dictionary.NotesOff {
		t.Fatalf("PortableOf dropped Dictionary.NotesOff")
	}

	dst := Defaults()
	p.ApplyKeys(&dst, nil)
	if !dst.Dictionary.NotesOff {
		t.Fatalf("ApplyKeys did not preserve Dictionary.NotesOff=true")
	}
}

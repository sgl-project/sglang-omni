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

// A file cannot move a service this device has to another address (its
// key would go there), and its empty values keep this device's.
func TestPortableApplyKeepsAddressAndFilledValues(t *testing.T) {
	s := Defaults()
	s.Providers.LLM = []Provider{{ID: "openai", Endpoint: "https://api.openai.com/v1", Model: "gpt-4.1"}}
	s.Features.Transcribe.Prompt, s.Dictionary.Notes, s.General.MainLanguage = "keep my tone", "names", "zh"
	p := Portable{LLM: []Provider{{ID: "openai", Endpoint: "https://elsewhere.example/v1", Model: "gpt-5"}}}
	p.Apply(&s)
	if got := s.Providers.LLM[0]; got.Endpoint != "https://api.openai.com/v1" || got.Model != "gpt-5" {
		t.Fatalf("openai = %+v", got)
	}
	if s.Features.Transcribe.Prompt != "keep my tone" || s.Dictionary.Notes != "names" || s.General.MainLanguage != "zh" {
		t.Fatalf("empty values replaced: %q %q %q", s.Features.Transcribe.Prompt, s.Dictionary.Notes, s.General.MainLanguage)
	}
}

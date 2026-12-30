package voxtcore

import (
	"path/filepath"
	"testing"
)

// TestIOSReadsGeneratedMacExport consumes the checked-in Mac UI export. The
// file contains only synthetic settings and fake keys. Regenerate it after an
// intentional portable-format change from Voxt/ with:
//
// go test ./app -run '^TestMacLibrarySampleExport$' -update-library-sample -count=1
func TestIOSReadsGeneratedMacExport(t *testing.T) {
	path := filepath.Join("..", "..", "testdata", "library", "mac-export.voxtlibrary")
	got, err := ReadLibrary(t.Context(), path, nil)
	if err != nil {
		t.Fatalf("the iOS reader rejected the Mac export: %v", err)
	}
	if got.MainLanguage != "zh" || len(got.OtherLanguages) != 2 {
		t.Errorf("iOS language settings = %q %v", got.MainLanguage, got.OtherLanguages)
	}
	if got.LanguageModel == nil || got.LanguageModel.Preset != "deepseek" || got.LanguageModel.Model != "deepseek-chat" {
		t.Errorf("iOS active language model = %+v", got.LanguageModel)
	}
	if len(got.LanguageModels) != 2 || got.LanguageModels[1].Preset != "custom-2" || got.LanguageModels[1].Model != "synthetic-custom-model" {
		t.Errorf("iOS saved language models = %+v", got.LanguageModels)
	}
	if !got.Transcribe.Cleanup || got.Transcribe.Prompt != "Synthetic transcribe prompt" || got.TargetLanguage != "ja" {
		t.Errorf("iOS feature settings = %+v, target %q", got.Transcribe, got.TargetLanguage)
	}
	if got.Speech == nil || got.Speech.Preset != "openai" || got.Speech.RecognitionPrompt != "Synthetic speech context" {
		t.Errorf("iOS speech service = %+v", got.Speech)
	}
	if len(got.Dictionary.Terms) != 1 || got.Dictionary.Terms[0].Term != "RoundTrip" || len(got.Dictionary.Terms[0].Aliases) != 1 {
		t.Errorf("iOS dictionary = %+v", got.Dictionary)
	}
	if len(got.Snippets) != 1 || got.Snippets[0].Trigger != "my test address" || got.Snippets[0].Text != "test@example.org" {
		t.Errorf("iOS snippets = %+v", got.Snippets)
	}
	wantKeys := map[string]string{
		"llm.deepseek": "example-deepseek-secret", "llm.custom-2": "example-custom-secret",
		"asr.remote": "example-speech-secret",
	}
	for account, want := range wantKeys {
		if got.Keys[account] != want {
			t.Errorf("iOS key %s = %q, want the fake exported key %q", account, got.Keys[account], want)
		}
	}
}

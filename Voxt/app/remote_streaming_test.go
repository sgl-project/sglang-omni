package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestRemoteSpeechCardStreamingStates(t *testing.T) {
	on, off := true, false
	for _, tc := range []struct {
		name      string
		setup     settings.Provider
		shown     bool
		on        bool
		canChange bool
	}{
		{"soniox default", settings.Provider{ID: "soniox"}, true, true, true},
		{"soniox off", settings.Provider{ID: "soniox", Stream: &off}, true, false, true},
		{"openai default", settings.Provider{ID: "openai"}, false, false, false},
		{"openai streaming model", settings.Provider{ID: "openai", Model: "gpt-4o-mini-transcribe"}, true, true, true},
		{"openai local upload", settings.Provider{ID: "openai", Endpoint: "http://127.0.0.1:8000/v1"}, false, false, false},
		{"muse off", settings.Provider{ID: "muse", Stream: &off}, true, false, true},
		{"gemini stream only", settings.Provider{ID: "gemini"}, true, true, false},
		{"doubao stream model", settings.Provider{ID: "doubao"}, true, true, false},
		{"doubao flash model", settings.Provider{ID: "doubao", Model: "volc.bigasr.auc_turbo"}, false, false, false},
		{"aliyun upload model", settings.Provider{ID: "aliyun", Model: "qwen3-asr-flash"}, false, false, false},
		{"upload only", settings.Provider{ID: "mimo"}, false, false, false},
		{"unsupported model", settings.Provider{ID: "openai", Model: "custom-model", Stream: &on}, false, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			card := buildRemoteProviderCardState(i18n.NewTranslator("en"), remoteServiceStateInput{
				Service: lookupService(local.ASR, tc.setup.ID), Setup: tc.setup, Configured: true,
			})
			if (card.Streaming != nil) != tc.shown {
				t.Fatalf("streaming state = %+v, want shown %v", card.Streaming, tc.shown)
			}
			if !tc.shown {
				return
			}
			if card.Streaming.On != tc.on || card.Streaming.CanChange != tc.canChange {
				t.Fatalf("streaming state = %+v, want on=%v canChange=%v", card.Streaming, tc.on, tc.canChange)
			}
		})
	}
}

func TestRemoteSpeechStreamingSwitchSavesSharedOption(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	a.navigate(modelsPath)
	scrollToText(tt, "Soniox")

	clickControl(t, tt, "Streaming for Soniox")
	p, ok := providers.SpeechSetup(a.prefs, "soniox")
	if !ok || p.Stream == nil || *p.Stream {
		t.Fatalf("switch off saved %+v, present %v", p, ok)
	}

	a.openProviderDialog(local.ASR, "soniox")
	if state := a.remoteDialogModel(); state.Subtitle != "Online speech recognition once you stop" {
		t.Errorf("Soniox with streaming off: %q", state.Subtitle)
	}
	a.provDlg = providerDialog{}
	frames(tt)

	clickControl(t, tt, "Streaming for Soniox")
	p, ok = providers.SpeechSetup(a.prefs, "soniox")
	if !ok || p.Stream == nil || !*p.Stream {
		t.Fatalf("switch on saved %+v, present %v", p, ok)
	}

	// The ordinary service dialog must not discard the card's selection.
	a.openProviderDialog(local.ASR, "soniox")
	a.saveProviderDialog()
	frames(tt)
	p, ok = providers.SpeechSetup(a.prefs, "soniox")
	if !ok || p.Stream == nil || !*p.Stream {
		t.Fatalf("dialog save discarded streaming choice: %+v, present %v", p, ok)
	}
}

func TestRemoteSpeechOpenAIDialog(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.openProviderDialog(local.ASR, "openai")
	state := a.remoteDialogModel()
	if state.Subtitle != "Online speech recognition once you stop" {
		t.Errorf("default OpenAI: %q", state.Subtitle)
	}
	if state.Endpoint.Placeholder != "https://api.openai.com/v1/audio/transcriptions" ||
		state.Endpoint.Info != platformText("Leave it empty for the service's own. Only https://, or http:// to this Mac.") {
		t.Errorf("OpenAI address: %+v", state.Endpoint)
	}
	a.provDlg.model = "gpt-4o-mini-transcribe"
	if state := a.remoteDialogModel(); state.Subtitle != "Online speech recognition while you speak" {
		t.Errorf("streaming model: %q", state.Subtitle)
	}
	a.provDlg.endpoint = "http://127.0.0.1:8000/v1"
	if state := a.remoteDialogModel(); state.Subtitle != "Online speech recognition once you stop" {
		t.Errorf("upload-only endpoint: %q", state.Subtitle)
	}
}

func TestSwitchToGPTTranscribeAfterStreaming(t *testing.T) {
	on := true
	d := providerDialog{kind: local.ASR, id: "openai"}
	d.stream, d.model = &on, "gpt-transcribe"
	p := d.setup()
	if _, err := providers.NewASR(p, "test-key", nil); err != nil || providers.SpeechStreaming(p) {
		t.Fatalf("file model with previous streaming preference: %+v, %v", p, err)
	}
	d.model = "gpt-4o-transcribe"
	if p = d.setup(); p.Stream == nil || !*p.Stream {
		t.Fatal("switching back before saving lost the streaming preference")
	}
}

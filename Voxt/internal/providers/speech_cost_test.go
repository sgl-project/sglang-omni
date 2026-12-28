package providers

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestSpeechCost(t *testing.T) {
	zero, usd := 0.0, .003
	tokens := asr.Usage{Output: 30}
	tokens.InputDetails.Audio, tokens.InputDetails.Text = 100, 20
	for _, tc := range []struct {
		name     string
		provider settings.Provider
		usage    asr.Usage
		want     SpeechPrice
	}{
		{"local", settings.Provider{}, asr.Usage{}, SpeechPrice{Known: true, ValueKnown: true}},
		{"loopback", settings.Provider{ID: "openai", Endpoint: "http://localhost:8000"}, asr.Usage{ReportedUSD: &usd}, SpeechPrice{Known: true, ValueKnown: true}},
		{"dated token model", settings.Provider{ID: "openai", Model: "gpt-4o-mini-transcribe-2025-12-15"}, tokens, SpeechPrice{475, 475, true, true}},
		{"free cloud", settings.Provider{ID: "siliconflow", Model: "FunAudioLLM/SenseVoiceSmall"}, asr.Usage{}, SpeechPrice{Known: true, ValueKnown: true}},
		{"stepfun", settings.Provider{ID: "stepfun", Model: "step-asr"}, asr.Usage{}, SpeechPrice{2246, 2246, true, true}},
		{"direct scribe", settings.Provider{ID: "elevenlabs", Model: "scribe_v3"}, asr.Usage{}, SpeechPrice{3333, 3333, true, true}},
		{"unknown with mixed charges", settings.Provider{ID: "custom", Model: "unpriced"}, asr.Usage{Parts: []asr.Usage{{Seconds: 15, ReportedUSD: &usd}, {Seconds: 45}}}, SpeechPrice{Spend: 3000}},
		{"token breakdown", settings.Provider{ID: "openai", Model: "gpt-4o-mini-transcribe"}, tokens, SpeechPrice{475, 475, true, true}},
		{"upload duration", settings.Provider{ID: "openai", Model: "gpt-transcribe"}, asr.Usage{Seconds: 30}, SpeechPrice{2250, 2250, true, true}},
		{"zero spend", settings.Provider{ID: "openrouter", Model: "elevenlabs/scribe-v2"}, asr.Usage{ReportedUSD: &zero}, SpeechPrice{0, 3667, true, true}},
		{"unknown rate", settings.Provider{ID: "openrouter", Model: "unlisted"}, asr.Usage{ReportedUSD: &usd}, SpeechPrice{3000, 0, true, false}},
		{"mixed segments", settings.Provider{ID: "openrouter", Model: "qwen/qwen3-asr-1.7b"}, asr.Usage{Parts: []asr.Usage{{Seconds: 40, ReportedUSD: &usd}, {Seconds: 20}}}, SpeechPrice{3150, 450, true, true}},
		{"gemini", settings.Provider{ID: "gemini", Model: "gemini-3.5-transcribe-live"}, asr.Usage{Input: 100, Output: 9}, SpeechPrice{539, 539, true, true}},
	} {
		if got := SpeechCost(tc.provider, time.Minute, tc.usage); got != tc.want {
			t.Errorf("%s: got %+v, want %+v", tc.name, got, tc.want)
		}
	}
}

// Package voxtcore is the part of Voxt that the iOS app shares with the
// macOS one: the prompt composer (internal/compose), the language models'
// client and presets (internal/llm), snippets (internal/snippet) and the
// OpenAI-compatible speech client (internal/asr/openai), behind one JSON
// call per operation (Call). The app reaches it through the C ABI in
// cabi/; this package itself is pure Go and tested on any platform.
//
// The steps follow the macOS session (internal/session): Transcribe is
// cleaned up in parts (compose.BuildParts, CleanOutput, JoinParts) with
// its snippets' triggers marked and restored after the model; Translate
// asks again, strictly, when the first answer looks untranslated;
// Rewrite asks for a {title, content} answer when it writes from
// scratch. Recording, the speech models on the device, the Keychain and
// the screens are the app's (VoxtKit).
package voxtcore

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/dsp"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// Provider is the language model a request goes to: a preset's id
// (llm.Presets) with the user's overrides and the key the app read from
// its Keychain. The key is never logged or returned.
type Provider struct {
	Preset  string `json:"preset"`
	BaseURL string `json:"baseURL,omitempty"`
	Model   string `json:"model,omitempty"`
	Key     string `json:"key,omitempty"`
}

// Term is a dictionary entry: the term as it must be written and what
// speech recognition tends to make of it.
type Term struct {
	Term    string   `json:"term"`
	Aliases []string `json:"aliases,omitempty"`
}

// Snippet is a spoken trigger and the text it stands for.
type Snippet struct {
	Trigger string `json:"trigger"`
	Text    string `json:"text"`
}

// Feature is a feature's settings (settings.Feature's on macOS).
type Feature struct {
	Cleanup            bool   `json:"cleanup"`
	BasicCleanup       *bool  `json:"basicCleanup,omitempty"`
	Structure          bool   `json:"structure,omitempty"`
	Prompt             string `json:"prompt,omitempty"`
	SystemOverride     string `json:"systemOverride,omitempty"`
	OmitTrailingPeriod bool   `json:"omitTrailingPeriod,omitempty"`
	ChineseSpacing     string `json:"chineseSpacing,omitempty"`
}

// Turn is an earlier request of a Rewrite conversation and its answer.
type Turn struct {
	Instruction string `json:"instruction"`
	Source      string `json:"source,omitempty"`
	Title       string `json:"title,omitempty"`
	Answer      string `json:"answer"`
}

// ProcessRequest is one feature's language-model step.
type ProcessRequest struct {
	// Task is "transcribe", "translate" or "rewrite".
	Task string `json:"task"`
	// Text is the recognised speech (Transcribe, Translate) or the text
	// to rewrite (Rewrite; "" writes from scratch).
	Text string `json:"text"`
	// Typed says Translate's Text was typed or pasted, not spoken: it is
	// translated as it is, without the speech clean-up.
	Typed bool `json:"typed,omitempty"`
	// Instruction is Rewrite's spoken instruction.
	Instruction string `json:"instruction,omitempty"`
	// TargetLanguage is Translate's (a lang code, "en").
	TargetLanguage string `json:"targetLanguage,omitempty"`
	// MainLanguage and OtherLanguages are the user's (lang codes).
	MainLanguage   string   `json:"mainLanguage"`
	OtherLanguages []string `json:"otherLanguages,omitempty"`
	Feature        Feature  `json:"feature"`
	// Notes are the personal dictionary's Markdown notes; Terms its
	// glossary.
	Notes    string    `json:"notes,omitempty"`
	Terms    []Term    `json:"terms,omitempty"`
	Snippets []Snippet `json:"snippets,omitempty"`
	Previous []Turn    `json:"previous,omitempty"`
	// Before is trailing polished context (<= 300 chars) from preceding blocks
	// in an incremental long-session Transcribe run (compose.Input.Before).
	Before string `json:"before,omitempty"`
	// SummaryContext is an optional compact rolling summary (<= 150 words) for
	// long-session topic continuity, sent alongside Before in the user message.
	SummaryContext string   `json:"summaryContext,omitempty"`
	Provider       Provider `json:"provider"`
}

// ProcessResult is the step's answer.
type ProcessResult struct {
	Text  string `json:"text"`
	Title string `json:"title,omitempty"`
	// Profile names the prompt's layers ("transcribe:cleanup+structure").
	Profile string `json:"profile,omitempty"`
	// Degraded: some of the speech could not be cleaned up and is kept as
	// recognised; Warning says why, and WarningField names the missing
	// language-model setting (Field*) when the setup itself is incomplete.
	Degraded     bool   `json:"degraded,omitempty"`
	Warning      string `json:"warning,omitempty"`
	WarningField string `json:"warningField,omitempty"`
	// Retried: Translate asked again, strictly.
	Retried          bool   `json:"retried,omitempty"`
	PromptTokens     int    `json:"promptTokens,omitempty"`
	CompletionTokens int    `json:"completionTokens,omitempty"`
	LatencyMillis    int64  `json:"latencyMillis"`
	RotatedKey       string `json:"rotatedKey,omitempty"`
}

func (r ProcessResult) rotatedKeyValue() string { return r.RotatedKey }

// SpeechRequest is one recording for a remote speech service (any preset
// in providers.SpeechPresets; defaults to openai when Preset is empty).
type SpeechRequest struct {
	// Path is a WAV file the app wrote.
	Path          string   `json:"path"`
	Preset        string   `json:"preset,omitempty"`
	Endpoint      string   `json:"endpoint,omitempty"`
	Model         string   `json:"model,omitempty"`
	Key           string   `json:"key,omitempty"`
	AppID         string   `json:"appID,omitempty"`
	Language      string   `json:"language,omitempty"`
	LanguageHints []string `json:"languageHints,omitempty"`
	Prompt        string   `json:"prompt,omitempty"`
	// Terms become the request's hints.
	Terms []Term `json:"terms,omitempty"`
	// SpeechTransport optionally overrides the transport ("" | "websocket" | "sse" | "batch").
	SpeechTransport string `json:"speechTransport,omitempty"`
}

// SpeechProvider is a remote speech service setup for connection testing.
type SpeechProvider struct {
	Preset            string `json:"preset"`
	Endpoint          string `json:"endpoint,omitempty"`
	Model             string `json:"model,omitempty"`
	Key               string `json:"key,omitempty"`
	AppID             string `json:"appID,omitempty"`
	RecognitionPrompt string `json:"recognitionPrompt,omitempty"`
	SpeechTransport   string `json:"speechTransport,omitempty"`
}

// SpeechTransportsRequest asks Go core for driver-supported transports.
type SpeechTransportsRequest struct {
	Preset   string `json:"preset"`
	Endpoint string `json:"endpoint,omitempty"`
	Model    string `json:"model,omitempty"`
}

// SpeechTransportsResult returns the real driver-supported transports and defaults.
type SpeechTransportsResult struct {
	Supported    []string `json:"supported"`
	DefaultLive  string   `json:"defaultLive"`
	DefaultBatch string   `json:"defaultBatch"`
}

// SpeechPreset is a remote speech service the settings offer.
type SpeechPreset struct {
	ID              string   `json:"id"`
	Name            string   `json:"name"`
	Transport       string   `json:"transport,omitempty"`
	Endpoint        string   `json:"endpoint,omitempty"`
	RestEndpoint    string   `json:"restEndpoint,omitempty"`
	Models          []string `json:"models,omitempty"`
	DefaultModel    string   `json:"defaultModel,omitempty"`
	KeyOptional     bool     `json:"keyOptional,omitempty"`
	AppID           bool     `json:"appID,omitempty"`
	KeyURL          string   `json:"keyURL,omitempty"`
	SupportsContext bool     `json:"supportsContext"`
	BatchCodec      string   `json:"batchCodec,omitempty"`
	MaxPromptBytes  int      `json:"maxPromptBytes,omitempty"`
}

// SpeakerSegment is one timed, speaker-attributed turn wire-compatible with
// KotoCore (`kotocore/1`) `KotoSpeakerSegment`.
type SpeakerSegment struct {
	ID      string `json:"id,omitempty"`
	Speaker string `json:"speaker,omitempty"`
	StartMS int64  `json:"start_ms"`
	EndMS   int64  `json:"end_ms"`
	Text    string `json:"text"`
	Final   bool   `json:"final"`
}

// SpeechResult is the recognised text.
type SpeechResult struct {
	Text          string              `json:"text"`
	Language      string              `json:"language,omitempty"`
	Model         string              `json:"model,omitempty"`
	LatencyMillis int64               `json:"latencyMillis"`
	AudioReport   *dsp.AdaptiveReport `json:"audioReport,omitempty"`
	Segments      []SpeakerSegment    `json:"segments,omitempty"`
}

// Preset is a language model service the settings offer.
type Preset struct {
	ID           string   `json:"id"`
	Name         string   `json:"name"`
	BaseURL      string   `json:"baseURL,omitempty"`
	KeyOptional  bool     `json:"keyOptional,omitempty"`
	SignIn       bool     `json:"signIn,omitempty"`
	Models       []string `json:"models,omitempty"`
	DefaultModel string   `json:"defaultModel,omitempty"`
	KeyURL       string   `json:"keyURL,omitempty"`
}

// TestResult is a connection test's.
type TestResult struct {
	LatencyMillis int64  `json:"latencyMillis"`
	RotatedKey    string `json:"rotatedKey,omitempty"`
}

func (r TestResult) rotatedKeyValue() string { return r.RotatedKey }

func terms(list []Term) []compose.Term {
	out := make([]compose.Term, 0, len(list))
	for _, t := range list {
		out = append(out, compose.Term{Term: t.Term, Aliases: t.Aliases})
	}
	return out
}

func dictTerms(list []Term) []store.Term {
	out := make([]store.Term, 0, len(list))
	for _, t := range list {
		out = append(out, store.Term{Term: t.Term, Aliases: t.Aliases, Enabled: true})
	}
	return out
}

func snippets(list []Snippet) []snippet.Snippet {
	out := make([]snippet.Snippet, 0, len(list))
	for _, s := range list {
		out = append(out, snippet.Snippet{Trigger: s.Trigger, Text: s.Text})
	}
	return out
}

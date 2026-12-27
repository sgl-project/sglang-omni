package providers

// The remote speech services (Voxt 1.x's, the clients Auralink's and
// internal/asr's): their presets, the user's setups (settings.Providers.ASR,
// keys in the Keychain as "asr.<id>"), building a client and the
// connection test.

import (
	"context"
	_ "embed"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/aliyun"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/doubao"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/gemini"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/mimo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/openai"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/soniox"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// Speech is a remote speech service's fixed facts (loaded from speech_presets.json).
type Speech struct {
	ID   string `json:"id"`
	Name string `json:"name"` // brand name, not translated
	// Stream: it recognises while the user speaks (text shows as it
	// comes: "Realtime"); else it gets the recording once it stops.
	Stream bool `json:"stream,omitempty"`
	// ResponseStream: the HTTP transcription endpoint supports SSE streaming (`stream=true`).
	ResponseStream bool `json:"responseStream,omitempty"`
	// ResponseStreamModels lists specific models on a preset that support HTTP SSE (`stream=true`).
	ResponseStreamModels []string `json:"responseStreamModels,omitempty"`
	Transport            string   `json:"transport,omitempty"`
	Endpoint  string   `json:"endpoint,omitempty"`     // the default URL
	Model     string   `json:"defaultModel,omitempty"` // the default model
	Models    []string `json:"models,omitempty"`       // the model menu's (any id may be typed)
	// Uploads are the models of a streaming service that get the
	// recording once it stops all the same (Doubao's flash recognition,
	// Aliyun's qwen3-asr-flash), at UploadEndpoint by default.
	Uploads        []string `json:"uploads,omitempty"`
	UploadEndpoint string   `json:"uploadEndpoint,omitempty"`
	// RESTEndpoint is an optional HTTP API root for async batch fallback (Soniox).
	RESTEndpoint string `json:"restEndpoint,omitempty"`
	// AppID: the key may come with an App ID (Doubao's older console;
	// its newer one gives a single API key).
	AppID bool `json:"appID,omitempty"`
	// KeyOptional: a server of its API on this Mac (a local Whisper
	// server) takes no key (SpeechKeyOptional).
	KeyOptional bool   `json:"keyOptional,omitempty"`
	KeyURL      string `json:"keyURL,omitempty"` // where to get a key
	// Basic sends file, model and prompt only (Zhipu GLM-ASR).
	Basic bool `json:"basic,omitempty"`
	// SupportsContext reports whether the provider materially uses dictionary
	// hints / speech context biasing (validated by Eval 1).
	SupportsContext bool `json:"supportsContext"`
	// BatchCodec is the optimal audio container for batch uploads ("m4a" or "wav").
	BatchCodec string `json:"batchCodec,omitempty"`
	// MaxPromptBytes bounds the context/prompt text sent to the provider.
	MaxPromptBytes int `json:"maxPromptBytes,omitempty"`
}

// Speech services' ids that have no client package of their own.
const (
	CustomASR      = "custom"
	FireworksASR   = "fireworks"
	GroqASR        = "groq"
	MiniMaxASR     = "minimax"
	MistralASR     = "mistral"
	MOSSASR        = "moss"
	OpenRouterASR  = "openrouter"
	SiliconFlowASR = "siliconflow"
	StepFunASR     = "stepfun"
	ZhipuASR       = "zhipu"
)

//go:embed speech_presets.json
var speechPresetsJSON []byte

func loadSpeechPresets() []Speech {
	var doc struct {
		Presets []Speech `json:"presets"`
	}
	if err := json.Unmarshal(speechPresetsJSON, &doc); err != nil {
		panic("providers: speech_presets.json: " + err.Error())
	}
	return doc.Presets
}

// speechPresets are Voxt's remote speech services, in display order.
var speechPresets = loadSpeechPresets()

// SpeechPresets returns the remote speech services, in display order (a
// copy).
func SpeechPresets() []Speech { return slices.Clone(speechPresets) }

// Streams says whether the service recognises model while the user
// speaks.
func (s Speech) Streams(model string) bool {
	return s.Stream && !slices.Contains(s.Uploads, model)
}

// SupportsResponseStream reports whether the service supports HTTP SSE streaming (`stream=true`) for model.
func (s Speech) SupportsResponseStream(model string) bool {
	if s.ResponseStream {
		return true
	}
	m := strings.ToLower(strings.TrimSpace(model))
	if m == "" {
		m = strings.ToLower(strings.TrimSpace(s.Model))
	}
	for _, candidate := range s.ResponseStreamModels {
		if strings.ToLower(strings.TrimSpace(candidate)) == m {
			return true
		}
	}
	return false
}

// EndpointOf is model's default URL.
func (s Speech) EndpointOf(model string) string {
	if slices.Contains(s.Uploads, model) {
		return s.UploadEndpoint
	}
	return s.Endpoint
}

// isCustomSpeechID reports whether id is the built-in "custom" slot or a
// numbered multi-slot custom speech profile such as "custom-2".
func isCustomSpeechID(id string) bool {
	if id == CustomASR {
		return true
	}
	if !strings.HasPrefix(id, CustomASR+"-") {
		return false
	}
	suffix := id[len(CustomASR)+1:]
	if suffix == "" {
		return false
	}
	for i := 0; i < len(suffix); i++ {
		if suffix[i] < '0' || suffix[i] > '9' {
			return false
		}
	}
	return true
}

// LookupSpeech returns the speech service id. Numbered custom slots
// ("custom-2", "custom-3", …) resolve to the OpenAI-compatible "custom" preset.
func LookupSpeech(id string) (Speech, bool) {
	lookup := id
	if isCustomSpeechID(id) {
		lookup = CustomASR
	}
	i := slices.IndexFunc(speechPresets, func(p Speech) bool { return p.ID == lookup })
	if i < 0 {
		return Speech{}, false
	}
	return speechPresets[i], true
}

// SpeechSetup is the user's setup of speech service id, and whether there
// is one.
func SpeechSetup(s settings.Settings, id string) (settings.Provider, bool) {
	return setupIn(s.Providers.ASR, id)
}

// PutSpeech sets p in s's speech setups (a new list, as Put).
func PutSpeech(s *settings.Settings, p settings.Provider) { s.Providers.ASR = put(s.Providers.ASR, p) }

// RemoveSpeech takes speech setup id out of s, and out of the features
// that use it (they go back to automatic).
func RemoveSpeech(s *settings.Settings, id string) {
	s.Providers.ASR = slices.DeleteFunc(slices.Clone(s.Providers.ASR), func(p settings.Provider) bool { return p.ID == id })
	for _, f := range []*settings.Feature{&s.Features.Transcribe.Feature, &s.Features.Translate.Feature, &s.Features.Rewrite.Feature} {
		if f.ASR == id {
			f.ASR = ""
		}
	}
}

// SpeechModel is the model a speech setup uses: its own, else its
// preset's default.
func SpeechModel(p settings.Provider) string {
	if m := strings.TrimSpace(p.Model); m != "" {
		return m
	}
	pr, _ := LookupSpeech(p.ID)
	return pr.Model
}

// SpeechReady lists the speech setups that can be used now (a known
// service with a key, or one that needs none: SpeechKeyOptional), in the
// presets' order.
func SpeechReady(s settings.Settings, hasKey func(id string) bool) []settings.Provider {
	var out []settings.Provider
	for _, pr := range speechPresets {
		if p, ok := SpeechSetup(s, pr.ID); ok && (hasKey(p.ID) || SpeechKeyOptional(p)) {
			out = append(out, p)
		}
	}
	return out
}

// SpeechKeyOptional says whether a speech setup works without a key: an
// OpenAI-compatible transcription server on this Mac (a local Whisper
// server), as the language models' Ollama.
func SpeechKeyOptional(p settings.Provider) bool {
	if pr, ok := LookupSpeech(p.ID); !ok || !pr.KeyOptional {
		return false
	}
	u, err := url.Parse(strings.TrimSpace(p.Endpoint))
	return err == nil && u.Host != "" && core.IsLoopback(u.Hostname())
}

// NewASR is the client of a speech setup with its key, over client (nil:
// a direct one). It fails when the setup's endpoint is not allowed (wss://
// for streams, https:// for uploads; plain only on loopback) or it has no
// key.
func NewASR(p settings.Provider, key string, client *http.Client) (asr.Provider, error) {
	pr, ok := LookupSpeech(p.ID)
	if !ok {
		return nil, asr.Errorf(p.ID, asr.KindConfig, "unknown speech service %q", p.ID)
	}
	cfg := asr.Config{Endpoint: p.Endpoint, Model: SpeechModel(p), Key: key, AppID: p.AppID, HTTPClient: client}
	switch pr.ID {
	case openai.ID:
		c, err := openai.New(cfg)
		if err == nil {
			c.ResponseStream = pr.SupportsResponseStream(cfg.Model) || openai.SupportsHTTPStream(cfg.Endpoint, cfg.Model)
		}
		return c, err
	case CustomASR:
		if strings.TrimSpace(cfg.Endpoint) == "" {
			return nil, asr.Errorf(p.ID, asr.KindConfig, "API address is required")
		}
		if strings.TrimSpace(cfg.Model) == "" {
			return nil, asr.Errorf(p.ID, asr.KindConfig, "model is required")
		}
		c, err := openai.New(cfg)
		if err == nil {
			c.ResponseStream = openai.SupportsHTTPStream(cfg.Endpoint, cfg.Model)
		}
		return c, err
	case FireworksASR, GroqASR, MiniMaxASR, MistralASR, MOSSASR, OpenRouterASR, SiliconFlowASR, StepFunASR, ZhipuASR:
		if strings.TrimSpace(cfg.Endpoint) == "" {
			cfg.Endpoint = pr.Endpoint
		}
		c, err := openai.New(cfg)
		if err == nil {
			c.Basic = pr.Basic
			c.ResponseStream = pr.SupportsResponseStream(cfg.Model) || openai.SupportsHTTPStream(cfg.Endpoint, cfg.Model)
		}
		return c, err
	case doubao.ID:
		if !pr.Streams(cfg.Model) {
			return doubao.NewFlash(cfg)
		}
		return doubao.New(cfg)
	case aliyun.ID:
		if aliyun.IsHTTPChatModel(cfg.Model) {
			cfg.Endpoint = aliyun.ChatCompletionsEndpoint(cfg.Endpoint)
			return openai.New(cfg)
		}
		return aliyun.New(cfg)
	case soniox.ID:
		return soniox.New(cfg)
	case mimo.ID:
		return mimo.New(cfg)
	case gemini.ID:
		return gemini.New(cfg)
	}
	return nil, asr.Errorf(p.ID, asr.KindConfig, "unknown speech service %q", p.ID)
}

// SpeechTestTimeout bounds a speech service's connection test.
const SpeechTestTimeout = 30 * time.Second

// TestSpeech checks that a speech setup works: a second of silence
// recognised (streamed or uploaded), which proves the key, the endpoint
// and the protocol (Auralink's test). Silence's text is usually "".
func TestSpeech(ctx context.Context, p settings.Provider, key string, client *http.Client) TestResult {
	ctx, cancel := context.WithTimeout(ctx, SpeechTestTimeout)
	defer cancel()
	res := TestResult{At: time.Now()}
	c, err := NewASR(p, key, client)
	if err == nil {
		_, err = asr.Recognize(ctx, c, asr.Silence(time.Second), "", nil, "", asr.Feed{})
	}
	res.Latency, res.Err = time.Since(res.At), err
	return res
}

// SpeechTestLog is TestLog's line for a speech service.
func SpeechTestLog(p settings.Provider, res TestResult, key string) (level, msg string) {
	return testLog(fmt.Sprintf("connection test of remote speech service %s (model %s)", p.ID, SpeechModel(p)), res, key)
}

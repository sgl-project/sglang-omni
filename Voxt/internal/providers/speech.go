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
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/muse"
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
	Stream    bool     `json:"stream,omitempty"`
	Transport string   `json:"transport,omitempty"`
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
	// NoPrompt: the service accepts no free-text recognition prompt.
	NoPrompt bool `json:"noPrompt,omitempty"`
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

// Standard speech transport identifiers stored in settings.Provider.SpeechTransport.
const (
	SpeechTransportAuto      = ""
	SpeechTransportWebSocket = "websocket"
	SpeechTransportSSE       = "sse"
	SpeechTransportBatch     = "batch"
)

// NormalizeSpeechTransport maps standard and legacy Build 150 transport names
// to the canonical SpeechTransport* constants.
func NormalizeSpeechTransport(raw string) string {
	switch strings.TrimSpace(raw) {
	case "", "automatic":
		return SpeechTransportAuto
	case SpeechTransportWebSocket, "realtimeWebSocket":
		return SpeechTransportWebSocket
	case SpeechTransportSSE, "httpStream":
		return SpeechTransportSSE
	case SpeechTransportBatch, "httpBatch":
		return SpeechTransportBatch
	default:
		return strings.TrimSpace(raw)
	}
}

// SpeechTransports returns the real driver-supported transports for p ordered
// fastest-first, with zero hardcoded SSE model-name allowlists.
func SpeechTransports(p settings.Provider) []string {
	pr, ok := LookupSpeech(p.ID)
	if !ok {
		return []string{SpeechTransportBatch}
	}
	model := SpeechModel(p)
	ep := strings.TrimSpace(p.Endpoint)
	if ep == "" {
		ep = pr.Endpoint
	}
	switch pr.ID {
	case openai.ID:
		resolvedEP := openai.EndpointForModel(ep, model)
		if openai.IsChatCompletionsEndpoint(resolvedEP) {
			return []string{SpeechTransportBatch}
		}
		var out []string
		if !pr.Basic && openai.SupportsRealtime(resolvedEP, model) {
			out = append(out, SpeechTransportWebSocket)
		}
		if !pr.Basic && !openai.IsMiniMaxEndpoint(resolvedEP) {
			out = append(out, SpeechTransportSSE)
		}
		return append(out, SpeechTransportBatch)
	case soniox.ID:
		return []string{SpeechTransportWebSocket, SpeechTransportBatch}
	case doubao.ID:
		if pr.Streams(model) {
			return []string{SpeechTransportWebSocket}
		}
		return []string{SpeechTransportBatch}
	case aliyun.ID:
		if aliyun.IsHTTPChatModel(model) {
			return []string{SpeechTransportBatch}
		}
		return []string{SpeechTransportWebSocket}
	case gemini.ID:
		return []string{SpeechTransportWebSocket}
	case mimo.ID:
		return []string{SpeechTransportBatch}
	default:
		resolvedEP := openai.EndpointForModel(ep, model)
		if !pr.Basic && !openai.IsMiniMaxEndpoint(resolvedEP) && !openai.IsChatCompletionsEndpoint(resolvedEP) {
			return []string{SpeechTransportSSE, SpeechTransportBatch}
		}
		return []string{SpeechTransportBatch}
	}
}

// ResolveSpeechTransport resolves the effective transport for p. Automatic ("")
// never guesses SSE: it picks websocket when supported and liveStreamingEnabled,
// else batch, else the first supported transport.
func ResolveSpeechTransport(p settings.Provider, liveStreamingEnabled bool) string {
	supported := SpeechTransports(p)
	if len(supported) == 0 {
		return SpeechTransportBatch
	}
	override := NormalizeSpeechTransport(p.SpeechTransport)
	if override != SpeechTransportAuto && slices.Contains(supported, override) {
		return override
	}
	if liveStreamingEnabled && slices.Contains(supported, SpeechTransportWebSocket) {
		return SpeechTransportWebSocket
	}
	if slices.Contains(supported, SpeechTransportBatch) {
		return SpeechTransportBatch
	}
	return supported[0]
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
	for _, f := range []*settings.Feature{&s.Features.Transcribe.Feature, &s.Features.Translate.Feature, &s.Features.Rewrite.Feature, &s.Features.Meeting.Feature} {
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

// openAISpeech reports whether NewASR builds an OpenAI-compatible client,
// whose Realtime support depends on the configured endpoint and model.
func openAISpeech(pr Speech) bool {
	switch pr.ID {
	case openai.ID, CustomASR, FireworksASR, GroqASR, MiniMaxASR, MistralASR, MOSSASR, OpenRouterASR, SiliconFlowASR, StepFunASR, ZhipuASR:
		return true
	}
	return false
}

// SpeechRoutes reports which routes a setup can use, independently of its
// key. It is also the UI's capability query: no client is opened.
func SpeechRoutes(p settings.Provider) (stream, file bool) {
	pr, ok := LookupSpeech(p.ID)
	if !ok {
		return false, false
	}
	model := SpeechModel(p)
	stream = pr.Streams(model)
	if openAISpeech(pr) {
		endpoint := strings.TrimSpace(p.Endpoint)
		if endpoint == "" {
			endpoint = pr.Endpoint
		}
		stream = stream || openai.SupportsRealtime(endpoint, model)
	}
	file = !pr.Streams(model) || pr.ID == soniox.ID || pr.ID == muse.ID
	return stream, file
}

// SpeechStreaming reports the route the setup currently selects. nil keeps
// the route the service used before the option existed.
func SpeechStreaming(p settings.Provider) bool {
	stream, _ := SpeechRoutes(p)
	if p.Stream != nil {
		return *p.Stream && stream
	}
	return stream
}

// NewASR is the client of a speech setup with its key, over client (nil:
// a direct one). It fails when the setup's endpoint is not allowed (wss://
// for streams, https:// for uploads; plain only on loopback), it has no
// key, or an explicit streaming choice is not supported by this model.
func NewASR(p settings.Provider, key string, client *http.Client) (asr.Provider, error) {
	c, err := newASR(p, key, client)
	if err != nil {
		return nil, err
	}
	if p.Stream != nil {
		if *p.Stream && !c.Caps().Stream {
			return nil, asr.Errorf(p.ID, asr.KindConfig, "streaming is not supported for this speech service and model")
		}
		if !*p.Stream && !c.Caps().File {
			return nil, asr.Errorf(p.ID, asr.KindConfig, "non-streaming upload is not supported for this speech service and model")
		}
	}
	return c, nil
}

func newASR(p settings.Provider, key string, client *http.Client) (asr.Provider, error) {
	pr, ok := LookupSpeech(p.ID)
	if !ok {
		return nil, asr.Errorf(p.ID, asr.KindConfig, "unknown speech service %q", p.ID)
	}
	cfg := asr.Config{Endpoint: p.Endpoint, Model: SpeechModel(p), Key: key, AppID: p.AppID, Stream: p.Stream, HTTPClient: client}
	mode := ResolveSpeechTransport(p, true)
	switch pr.ID {
	case openai.ID:
		c, err := openai.New(cfg)
		if err == nil {
			c.DisableRealtime = (mode == SpeechTransportBatch || mode == SpeechTransportSSE)
			c.ResponseStream = (mode == SpeechTransportSSE)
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
			c.DisableRealtime = (mode == SpeechTransportBatch || mode == SpeechTransportSSE)
			c.ResponseStream = (mode == SpeechTransportSSE)
		}
		return c, err
	case FireworksASR, GroqASR, MiniMaxASR, MistralASR, MOSSASR, OpenRouterASR, SiliconFlowASR, StepFunASR, ZhipuASR:
		if strings.TrimSpace(cfg.Endpoint) == "" {
			cfg.Endpoint = pr.Endpoint
		}
		c, err := openai.New(cfg)
		if err == nil {
			c.Basic = pr.Basic
			c.DisableRealtime = (mode == SpeechTransportBatch || mode == SpeechTransportSSE)
			c.ResponseStream = (mode == SpeechTransportSSE)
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
		c, err := soniox.New(cfg)
		if err == nil {
			c.DisableRealtime = (mode == SpeechTransportBatch)
		}
		return c, err
	case mimo.ID:
		return mimo.New(cfg)
	case gemini.ID:
		return gemini.New(cfg)
	case muse.ID:
		return muse.New(cfg)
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
		silence := asr.Silence(time.Second)
		// Test the realtime address shown in the dialog even when the
		// service also supports uploading finished recordings.
		if st, ok := c.(asr.Streamer); ok && c.Caps().Stream && c.Caps().File {
			_, err = asr.StreamAll(ctx, st, asr.StreamRequest{SampleRate: asr.SampleRate}, silence, asr.Feed{Pace: 1})
		} else {
			_, err = asr.Recognize(ctx, c, silence, "", nil, "", asr.Feed{})
		}
	}
	res.Latency, res.Err = time.Since(res.At), err
	return res
}

// SpeechTestLog is TestLog's line for a speech service.
func SpeechTestLog(p settings.Provider, res TestResult, key string) (level, msg string) {
	return testLog(fmt.Sprintf("connection test of remote speech service %s (model %s)", p.ID, SpeechModel(p)), res, key)
}

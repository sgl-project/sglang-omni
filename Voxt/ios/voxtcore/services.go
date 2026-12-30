package voxtcore

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/codexauth"
	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// Language is a language the pickers offer.
type Language struct {
	Code string `json:"code"`
	// Name is its name in English and Chinese is its name in Simplified
	// Chinese (lang.Language.NameIn); Native in the language itself ("" when
	// unknown).
	Name    string `json:"name"`
	Chinese string `json:"chinese"`
	Native  string `json:"native,omitempty"`
}

// Languages are the languages speech models commonly recognise (Whisper's
// list, as internal/lang has it), sorted by code.
func Languages() []Language {
	var out []Language
	for _, code := range lang.WhisperCodes() {
		l, ok := lang.Lookup(code)
		if !ok {
			continue
		}
		out = append(out, Language{Code: l.Code, Name: l.Name, Chinese: l.NameIn("zh-Hans"), Native: l.Native})
	}
	return out
}

// Presets are the language model services the iOS settings offer, including
// signed-in presets such as ChatGPT (Codex).
func Presets() []Preset {
	var out []Preset
	for _, p := range llm.Presets() {
		out = append(out, Preset{
			ID: p.ID, Name: p.Name, BaseURL: p.BaseURL, KeyOptional: p.KeyOptional, SignIn: p.SignIn,
			Models: p.Models, DefaultModel: p.DefaultModel, KeyURL: p.KeyURL,
		})
	}
	return out
}

// SpeechPresets offers the same remote speech services as the desktop app.
func SpeechPresets() []SpeechPreset {
	var out []SpeechPreset
	for _, p := range providers.SpeechPresets() {
		out = append(out, SpeechPreset{
			ID: p.ID, Name: p.Name, Transport: p.Transport, Endpoint: p.Endpoint, RestEndpoint: p.RESTEndpoint, Models: p.Models,
			DefaultModel: p.Model, KeyOptional: p.KeyOptional, AppID: p.AppID, KeyURL: p.KeyURL,
			SupportsContext: p.SupportsContext, BatchCodec: p.BatchCodec, MaxPromptBytes: p.MaxPromptBytes,
		})
	}
	return out
}

// openBackend is p's transport, as the macOS app opens a setup: what it
// lacks first (providers.Missing: an address, a model, a key), then
// providers.NewLLM (or providers.NewSignedIn for ChatGPT/Codex OAuth).
// The returned capture function returns a rotated Keychain item if OpenAI
// rotated the refresh token during the request.
func openBackendWithRotation(p Provider, client *http.Client) (*llm.OpenAI, func() string, error) {
	setup := settings.Provider{ID: p.Preset, Endpoint: p.BaseURL, Model: p.Model}
	preset, ok := llm.LookupPreset(p.Preset)
	lacks := func(field, what string) error {
		return &Error{Code: CodeConfig, Field: field, Message: fmt.Sprintf("%s %s", cmp.Or(preset.Name, strconv.Quote(p.Preset)), what)}
	}
	if !ok {
		return nil, nil, lacks(FieldPreset, "is not a language model service this app has")
	}
	if preset.SignIn {
		item := strings.TrimSpace(p.Key)
		if item == "" {
			return nil, nil, lacks(FieldSignIn, "needs a sign-in")
		}
		sess, mem := sharedCodexSession(item, client)
		backend, err := providers.NewSignedIn(setup, providers.ChatGPTTokens(sess), client)
		if err != nil {
			return nil, nil, err
		}
		return backend, func() string { return mem.rotatedFrom(item) }, nil
	}
	switch providers.Missing(setup, strings.TrimSpace(p.Key) != "") {
	case providers.MissingEndpoint:
		return nil, nil, lacks(FieldAddress, "needs an API address")
	case providers.MissingModel:
		return nil, nil, lacks(FieldModel, "needs a model")
	case providers.MissingKey:
		return nil, nil, lacks(FieldKey, "needs an API key")
	}
	if preset.API == llm.APIMessages {
		setup.Generation.PromptCache = true
	}
	backend, err := providers.NewLLM(setup, p.Key, client)
	return backend, nil, err
}

func openBackend(p Provider, client *http.Client) (*llm.OpenAI, error) {
	b, _, err := openBackendWithRotation(p, client)
	return b, err
}

// TestProvider is Settings' "Test connection": one tiny request
// (llm.Probe).
func TestProvider(ctx context.Context, p Provider, client *http.Client) (TestResult, error) {
	backend, rotated, err := openBackendWithRotation(p, client)
	if err != nil {
		return TestResult{}, err
	}
	ctx, cancel := context.WithTimeout(ctx, llm.ProbeTimeout)
	defer cancel()
	latency, err := llm.Probe(ctx, backend)
	res := TestResult{LatencyMillis: latency.Milliseconds()}
	var rk string
	if rotated != nil {
		rk = rotated()
		res.RotatedKey = rk
	}
	if err != nil {
		if isProviderSignedOut(err) {
			err = providerSignedOutError(err)
		}
		return res, attachRotatedKey(err, rk)
	}
	return res, nil
}

func isProviderSignedOut(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, codexauth.ErrSignedOut) || llm.Code(err) == llm.CodeSignIn {
		return true
	}
	return strings.Contains(err.Error(), "signed_out")
}

func providerSignedOutMessage(err error) string {
	var model *llm.Error
	if errors.As(err, &model) {
		if pid := strings.TrimSpace(model.Params["provider"]); pid != "" {
			if preset, ok := llm.LookupPreset(pid); ok && strings.TrimSpace(preset.Name) != "" {
				return fmt.Sprintf("%s sign-in expired", preset.Name)
			}
			return fmt.Sprintf("%s sign-in expired", pid)
		}
	}
	if errors.Is(err, codexauth.ErrSignedOut) {
		if preset, ok := llm.LookupPreset("codex"); ok && strings.TrimSpace(preset.Name) != "" {
			return fmt.Sprintf("%s sign-in expired", preset.Name)
		}
	}
	return "Provider sign-in expired"
}

func providerSignedOutError(err error) *Error {
	return &Error{Code: CodeConfig, Field: FieldSignIn, Message: providerSignedOutMessage(err)}
}

// SpeechTransports returns the real driver-supported transports and defaults for req.
func SpeechTransports(req SpeechTransportsRequest) SpeechTransportsResult {
	p := settings.Provider{ID: strings.TrimSpace(req.Preset), Endpoint: strings.TrimSpace(req.Endpoint), Model: strings.TrimSpace(req.Model)}
	return SpeechTransportsResult{
		Supported:    providers.SpeechTransports(p),
		DefaultLive:  providers.ResolveSpeechTransport(p, true),
		DefaultBatch: providers.ResolveSpeechTransport(p, false),
	}
}

// TestSpeech checks a remote speech service with a second of silence.
func TestSpeech(ctx context.Context, p SpeechProvider, client *http.Client) (TestResult, error) {
	preset := strings.TrimSpace(p.Preset)
	if preset == "" {
		return TestResult{}, asr.Errorf("", asr.KindConfig, "speech service is required")
	}
	res := providers.TestSpeech(ctx, settings.Provider{
		ID: preset, Endpoint: p.Endpoint, Model: p.Model, AppID: p.AppID, SpeechTransport: p.SpeechTransport,
	}, p.Key, client)
	return TestResult{LatencyMillis: res.Latency.Milliseconds()}, res.Err
}

func streamFeed(pcm []byte, attempt int) asr.Feed {
	// Keep attempt 0 at full speed (Pace: 0); Batch manual-commit prevents DashScope
	// Realtime server_vad truncation. Only pace retry after a retryable drop.
	if attempt > 0 && len(pcm) > 3200 {
		return asr.Feed{Pace: 6}
	}
	return asr.Feed{}
}

func isRetryableStreamError(err error) bool {
	var e *asr.Error
	return errors.As(err, &e) && e.Retryable && (e.Kind == asr.KindNetwork || e.Kind == asr.KindServer)
}

// Transcribe sends a 16 kHz mono 16-bit PCM WAV (or hardware-compressed .m4a
// for FileTranscriber presets) to the configured remote speech service.
func Transcribe(ctx context.Context, req SpeechRequest, client *http.Client) (SpeechResult, error) {
	audio, err := os.ReadFile(req.Path)
	if err != nil {
		return SpeechResult{}, err
	}
	preset := strings.TrimSpace(req.Preset)
	if preset == "" {
		return SpeechResult{}, asr.Errorf("", asr.KindConfig, "speech service is required")
	}
	hints := make([]string, 0, len(req.Terms))
	for _, t := range req.Terms {
		hints = append(hints, t.Term)
	}
	start := time.Now()
	var res asr.Result
	if strings.EqualFold(filepath.Ext(req.Path), ".m4a") {
		p, err := providers.NewASR(settings.Provider{
			ID: preset, Endpoint: req.Endpoint, Model: req.Model, AppID: req.AppID, SpeechTransport: req.SpeechTransport,
		}, req.Key, client)
		if err != nil {
			return SpeechResult{}, err
		}
		ft, ok := p.(asr.FileTranscriber)
		if !ok || !p.Caps().File {
			return SpeechResult{}, fmt.Errorf("voxtcore: preset %q does not accept compressed .m4a file upload", preset)
		}
		res, err = ft.Transcribe(ctx, asr.FileRequest{
			Audio:         audio,
			Format:        "m4a",
			SampleRate:    asr.SampleRate,
			Lang:          req.Language,
			LanguageHints: req.LanguageHints,
			Hints:         hints,
			Prompt:        req.Prompt,
		})
		if err != nil {
			return SpeechResult{}, err
		}
		return SpeechResult{Text: res.Text, Language: res.Lang, Model: res.Model, LatencyMillis: time.Since(start).Milliseconds()}, nil
	}
	pcm, rate, channels, err := asr.ReadWAV(audio)
	if err != nil {
		return SpeechResult{}, err
	}
	if channels != 1 || rate != asr.SampleRate {
		return SpeechResult{}, fmt.Errorf("voxtcore: expected %d Hz mono PCM WAV, got %d Hz %d channels", asr.SampleRate, rate, channels)
	}
	const maxAttempts = 2
	for attempt := 0; attempt < maxAttempts; attempt++ {
		feed := streamFeed(pcm, attempt)
		var p asr.Provider
		p, err = providers.NewASR(settings.Provider{
			ID: preset, Endpoint: req.Endpoint, Model: req.Model, AppID: req.AppID, SpeechTransport: req.SpeechTransport,
		}, req.Key, client)
		if err != nil {
			return SpeechResult{}, err
		}
		if len(req.LanguageHints) > 0 {
			if ft, ok := p.(asr.FileTranscriber); ok && p.Caps().File {
				res, err = ft.Transcribe(ctx, asr.FileRequest{
					Audio:         pcm,
					Format:        "pcm",
					SampleRate:    asr.SampleRate,
					Lang:          req.Language,
					LanguageHints: req.LanguageHints,
					Hints:         hints,
					Prompt:        req.Prompt,
				})
				break
			} else if st, ok := p.(asr.Streamer); ok {
				res, err = asr.StreamAll(ctx, st, asr.StreamRequest{
					SampleRate:    asr.SampleRate,
					Lang:          req.Language,
					LanguageHints: req.LanguageHints,
					Hints:         hints,
					Prompt:        req.Prompt,
					Batch:         true,
				}, pcm, feed)
			} else {
				res, err = asr.Recognize(ctx, p, pcm, req.Language, hints, req.Prompt, feed)
			}
		} else {
			res, err = asr.Recognize(ctx, p, pcm, req.Language, hints, req.Prompt, feed)
		}
		if err == nil || attempt+1 >= maxAttempts || ctx.Err() != nil {
			break
		}
		_, isStreamer := p.(asr.Streamer)
		if !isStreamer || p.Caps().File || !isRetryableStreamError(err) {
			break
		}
		timer := time.NewTimer(250 * time.Millisecond)
		select {
		case <-timer.C:
		case <-ctx.Done():
			timer.Stop()
			return SpeechResult{}, ctx.Err()
		}
	}
	if err != nil {
		return SpeechResult{}, err
	}
	return SpeechResult{Text: res.Text, Language: res.Lang, Model: res.Model, LatencyMillis: time.Since(start).Milliseconds()}, nil
}

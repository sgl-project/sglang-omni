package voxtcore

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"sync"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
)

// Methods Call answers.
const (
	MethodLanguages        = "languages"
	MethodPresets          = "presets"
	MethodSpeechPresets    = "speech.presets"
	MethodSpeechTransports = "speech.transports"
	MethodProcess          = "process"
	MethodTestProvider     = "provider.test"
	MethodTestSpeech       = "speech.test"
	MethodTranscribe       = "speech.transcribe"
	MethodSpeechPlan       = "speech.plan"
	MethodLLMPlan          = "llm.plan"
	MethodAudioClean       = "audio.clean"
	MethodComposePrompts   = "compose.prompts"
)

// Error is a failed call's error: a message for the user's log and a
// code the app tells failures apart by.
type Error struct {
	Code    string `json:"code"`
	Message string `json:"message"`
	// Field is what a setup lacks, for a CodeConfig the app words itself
	// (Field*): the message is English, for the log.
	Field string `json:"field,omitempty"`
}

// What a language model's setup lacks (Error.Field).
const (
	FieldPreset  = "preset" // a service this core does not have
	FieldSignIn  = "sign_in"
	FieldAddress = "address"
	FieldModel   = "model"
	FieldKey     = "key"
)

// Error codes.
const (
	CodeCancelled     = "cancelled"
	CodeConfig        = "config"
	CodeNoText        = "no_text"
	CodeEmpty         = "empty"
	CodeUntranslated  = "untranslated"
	CodeTruncated     = "truncated"
	CodeMethod        = "method"
	CodeParams        = "params"
	CodeLanguageModel = "language_model"
	CodeSpeech        = "speech"
	CodeInternal      = "internal" // none of the above: a bug to report
)

// reply is every call's answer: Result, or Error.
// RotatedKey carries any rotated single-use refresh token (e.g. OpenAI Codex)
// on BOTH success and error/cancel replies so the host Keychain never loses it.
type reply struct {
	Result     any    `json:"result,omitempty"`
	Error      *Error `json:"error,omitempty"`
	RotatedKey string `json:"rotatedKey,omitempty"`
}

type rotatedKeyCarrier interface {
	rotatedKeyValue() string
}

type rotatedKeyError struct {
	err        error
	rotatedKey string
}

func (e *rotatedKeyError) Error() string           { return e.err.Error() }
func (e *rotatedKeyError) Unwrap() error           { return e.err }
func (e *rotatedKeyError) rotatedKeyValue() string { return e.rotatedKey }

func attachRotatedKey(err error, rotatedKey string) error {
	if err == nil || rotatedKey == "" {
		return err
	}
	return &rotatedKeyError{err: err, rotatedKey: rotatedKey}
}

func extractRotatedKey(result any, err error) string {
	if err != nil {
		var carrier rotatedKeyCarrier
		if errors.As(err, &carrier) {
			if k := carrier.rotatedKeyValue(); k != "" {
				return k
			}
		}
	}
	if carrier, ok := result.(rotatedKeyCarrier); ok {
		if k := carrier.rotatedKeyValue(); k != "" {
			return k
		}
	}
	return ""
}

// Calls runs calls by id, so that one can be cancelled while it runs.
// The zero value is ready; HTTP is the client every request goes through
// (nil: http.DefaultClient).
type Calls struct {
	HTTP *http.Client

	mu          sync.Mutex
	running     map[string]context.CancelFunc
	cancelled   map[string]struct{}
	streams     map[string]*activeStream
	summaryJobs map[string]*activeSummaryJob
	newASR      func(StreamStartRequest, *http.Client) (asr.Provider, error)
}

// Call runs method with its JSON params and returns the JSON reply. id
// names the call for Cancel ("" for a call that is not cancelled).
// Panics are recovered and returned as structured JSON errors so Go never
// aborts the host iOS process across the cgo boundary.
func (c *Calls) Call(id, method string, params []byte) (out []byte) {
	ctx, done := c.start(id)
	defer done()
	defer func() {
		if rec := recover(); rec != nil {
			out, _ = json.Marshal(reply{Error: &Error{
				Code:    CodeInternal,
				Message: fmt.Sprintf("internal error: %v", rec),
			}})
		}
	}()
	var (
		result any
		err    error
	)
	if ctx.Err() != nil {
		err = ctx.Err()
	} else {
		result, err = c.dispatch(ctx, method, params)
	}
	var r reply
	r.RotatedKey = extractRotatedKey(result, err)
	if err != nil {
		r.Error = errorOf(ctx, err)
	} else {
		r.Result = result
	}
	out, err = json.Marshal(r)
	if err != nil {
		out, _ = json.Marshal(reply{Error: &Error{Code: CodeParams, Message: err.Error()}}) // a reply of strings always marshals
	}
	return out
}

// Cancel ends the running call id; it reports whether one was running.
// If Cancel arrives before Call(id, ...) registers id, that id is marked
// pre-cancelled so Call aborts immediately on entry.
func (c *Calls) Cancel(id string) bool {
	if id == "" {
		return false
	}
	c.mu.Lock()
	cancel, ok := c.running[id]
	if !ok {
		if c.cancelled == nil {
			c.cancelled = map[string]struct{}{}
		}
		if len(c.cancelled) >= 256 {
			clear(c.cancelled)
		}
		c.cancelled[id] = struct{}{}
	}
	c.mu.Unlock()
	if ok {
		cancel()
	}
	return ok
}

func (c *Calls) start(id string) (context.Context, func()) {
	ctx, cancel := context.WithCancel(context.Background())
	if id == "" {
		return ctx, cancel
	}
	c.mu.Lock()
	if _, pre := c.cancelled[id]; pre {
		delete(c.cancelled, id)
		c.mu.Unlock()
		cancel()
		return ctx, cancel
	}
	if c.running == nil {
		c.running = map[string]context.CancelFunc{}
	}
	c.running[id] = cancel
	c.mu.Unlock()
	return ctx, func() {
		c.mu.Lock()
		delete(c.running, id)
		c.mu.Unlock()
		cancel()
	}
}

func (c *Calls) dispatch(ctx context.Context, method string, params []byte) (any, error) {
	switch method {
	case MethodLanguages:
		return Languages(), nil
	case MethodPresets:
		return Presets(), nil
	case MethodSpeechPresets:
		return SpeechPresets(), nil
	case MethodSpeechTransports:
		var req SpeechTransportsRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return SpeechTransports(req), nil
	case MethodProcess:
		var req ProcessRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return Process(ctx, req, c.httpClient())
	case MethodPrepare:
		var req ProcessRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return Prepare(ctx, req)
	case MethodFinalize:
		var req FinalizeRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return Finalize(ctx, req)
	case MethodTestProvider:
		var p Provider
		if err := decode(params, &p); err != nil {
			return nil, err
		}
		return TestProvider(ctx, p, c.httpClient())
	case MethodTestSpeech:
		var p SpeechProvider
		if err := decode(params, &p); err != nil {
			return nil, err
		}
		res, err := TestSpeech(ctx, p, c.httpClient())
		if err != nil {
			err = speechError{err}
		}
		return res, err
	case MethodLibraryRead:
		var req LibraryPath
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		useSQLite(req.SQLite)
		return ReadLibrary(ctx, req.Path, req.Snippets)
	case MethodLibraryWrite:
		var req LibraryWrite
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		useSQLite(req.SQLite)
		return struct{}{}, WriteLibrary(ctx, req.Path, req.Library)
	case MethodTranscribe:
		var req SpeechRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		res, err := Transcribe(ctx, req, c.httpClient())
		if err != nil {
			err = speechError{err}
		}
		return res, err
	case MethodDiarize:
		var req SpeechRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		res, err := Diarize(ctx, req, c.httpClient())
		if err != nil {
			err = speechError{err}
		}
		return res, err
	case MethodMeetingSummarize:
		var req MeetingSummaryRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return SummarizeMeeting(ctx, req, c.httpClient())
	case MethodMeetingSummarizeStart:
		var req MeetingSummaryRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return c.meetingSummarizeStart(req)
	case MethodMeetingSummarizePoll:
		var req MeetingSummaryPollRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return c.meetingSummarizePoll(ctx, req)
	case MethodMeetingSummarizeCancel:
		var req MeetingSummaryCancelRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return c.meetingSummarizeCancel(req), nil
	case MethodMeetingFollowUp:
		var req MeetingFollowUpRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return FollowUpMeeting(ctx, req, c.httpClient())
	case MethodSpeechPlan:
		var req ASRPlanRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		res, err := ResolveASRPlan(req)
		if err != nil {
			err = speechError{err}
		}
		return res, err
	case MethodLLMPlan:
		var req LLMPlanRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return ResolveLLMPlan(req)
	case MethodWarmup:
		var req WarmupRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return Warmup(ctx, req, c.httpClient()), nil
	case MethodStreamStart:
		var req StreamStartRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return c.streamStart(ctx, req)
	case MethodStreamPush:
		var req StreamPushRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return c.streamPush(req)
	case MethodStreamFinish:
		var req StreamFinishRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return c.streamFinish(ctx, req)
	case MethodStreamCancel:
		var req StreamCancelRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return c.streamCancel(ctx, req), nil
	case MethodAudioClean:
		var req AudioCleanRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return CleanAudio(req)
	case MethodComposePrompts:
		var req ComposePromptsRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return ComposePrompts(req), nil
	case MethodCodexAuthStart:
		var req CodexAuthStartRequest
		if len(params) > 0 {
			if err := decode(params, &req); err != nil {
				return nil, err
			}
		}
		return codexAuthStart(req, c.httpClient())
	case MethodCodexAuthWait:
		var req CodexAuthWaitRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return codexAuthWait(ctx, req, c.httpClient())
	case MethodCodexAuthExchange:
		var req CodexAuthExchangeRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return codexAuthExchange(ctx, req, c.httpClient())
	case MethodCodexAuthCancel:
		var req CodexAuthCancelRequest
		if len(params) > 0 {
			if err := decode(params, &req); err != nil {
				return nil, err
			}
		}
		codexAuthCancel(req)
		return struct{}{}, nil
	case MethodCodexAuthStatus:
		var req CodexAuthStatusRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return codexAuthStatus(req), nil
	case MethodProviderAuthStart:
		var req ProviderAuthStartRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return providerAuthStart(req, c.httpClient())
	case MethodProviderAuthWait:
		var req ProviderAuthWaitRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return providerAuthWait(ctx, req, c.httpClient())
	case MethodProviderAuthExchange:
		var req ProviderAuthExchangeRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return providerAuthExchange(ctx, req, c.httpClient())
	case MethodProviderAuthCancel:
		var req ProviderAuthCancelRequest
		if len(params) > 0 {
			if err := decode(params, &req); err != nil {
				return nil, err
			}
		}
		providerAuthCancel(req)
		return struct{}{}, nil
	case MethodMCPOAuthStart:
		var req MCPOAuthStartRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return mcpOAuthStart(ctx, req, c.httpClient())
	case MethodMCPOAuthWait:
		var req MCPOAuthWaitRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return mcpOAuthWait(ctx, req, c.httpClient())
	case MethodMCPOAuthExchange:
		var req MCPOAuthExchangeRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return mcpOAuthExchange(ctx, req, c.httpClient())
	case MethodMCPOAuthRefresh:
		var req MCPOAuthRefreshRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return mcpOAuthRefresh(ctx, req, c.httpClient())
	case MethodMCPOAuthCancel:
		var req MCPOAuthCancelRequest
		if len(params) > 0 {
			if err := decode(params, &req); err != nil {
				return nil, err
			}
		}
		mcpOAuthCancel(req)
		return struct{}{}, nil
	case MethodMCPToolsList:
		var req MCPToolsListRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return mcpToolsList(ctx, req, c.httpClient())
	case MethodMCPToolsCall:
		var req MCPToolsCallRequest
		if err := decode(params, &req); err != nil {
			return nil, err
		}
		return mcpToolsCall(ctx, req, c.httpClient())
	default:
		return nil, &Error{Code: CodeMethod, Message: fmt.Sprintf("unknown method %q", method)}
	}
}

func decode(params []byte, v any) error {
	if err := json.Unmarshal(params, v); err != nil {
		return &Error{Code: CodeParams, Message: err.Error()}
	}
	return nil
}

func (e *Error) Error() string { return e.Message }

// speechError marks a speech service's failure.
type speechError struct{ error }

func (e speechError) Unwrap() error { return e.error }

// errorOf is err as the app reads it.
func errorOf(ctx context.Context, err error) *Error {
	var e *Error
	var speech speechError
	var model *llm.Error
	switch {
	case errors.As(err, &e):
		return e
	case ctx.Err() != nil || errors.Is(err, context.Canceled):
		return &Error{Code: CodeCancelled, Message: "cancelled"}
	case errors.Is(err, ErrNoText):
		return &Error{Code: CodeNoText, Message: err.Error()}
	case errors.Is(err, ErrEmptyAnswer):
		return &Error{Code: CodeEmpty, Message: err.Error()}
	case errors.Is(err, ErrNotTranslated):
		return &Error{Code: CodeUntranslated, Message: err.Error()}
	case errors.Is(err, ErrTruncated):
		return &Error{Code: CodeTruncated, Message: err.Error()}
	case errors.As(err, &speech):
		var a *asr.Error
		if errors.As(err, &a) && (a.Kind == asr.KindConfig || a.Kind == asr.KindAuth) {
			return &Error{Code: CodeConfig, Message: err.Error()}
		}
		return &Error{Code: CodeSpeech, Message: err.Error()}
	case isProviderSignedOut(err):
		return providerSignedOutError(err)
	case errors.As(err, &model):
		switch model.Code {
		case llm.CodeConfig, llm.CodeUnknown, llm.CodeNoKey, llm.CodeAuth: // the settings to fix
			return &Error{Code: CodeConfig, Message: err.Error()}
		default:
			return &Error{Code: CodeLanguageModel, Message: err.Error()}
		}
	case errors.Is(err, ErrTask), errors.Is(err, compose.ErrInput), errors.Is(err, compose.ErrTask):
		return &Error{Code: CodeParams, Message: err.Error()}
	default:
		return &Error{Code: CodeInternal, Message: err.Error()}
	}
}

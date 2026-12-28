// Package llm is VoxtNew's chat-model layer, the part of AudioSmith's
// internal/llm (@f171c86, by way of Auralink) that does not depend on a
// model runtime:
//
//   - the request and response types a session sends (Request, Response,
//     Message, Format, Schema) and the skills that tag them;
//   - Backend: one model, one attempt per call. The language models the
//     user sets up are OpenAI here: Auralink's OpenAI-compatible chat
//     completions transport and its services' presets (presets.json),
//     with Probe for a connection test;
//   - Client: a Backend plus timeouts, retries with backoff, usage
//     accounting, thinking stripped from the text and JSON / structured
//     output (schema validation and a repair retry).
//
// Everything is goroutine-safe and blocks: call it off the UI thread.
// Errors are *Error values with a stable Code and Params, never
// user-visible text.
package llm

import (
	"context"
	"encoding/json"
	"time"
)

// Role is a chat message role.
type Role string

const (
	System    Role = "system"
	User      Role = "user"
	Assistant Role = "assistant"
)

// Message is one chat turn: text (Request.Images adds pictures).
type Message struct {
	Role    Role   `json:"role"`
	Content string `json:"content"`
}

// Format selects the output format.
type Format uint8

const (
	FormatText Format = iota // free text
	FormatJSON               // a JSON value; Schema (if set) constrains it
)

// Request is one chat completion.
type Request struct {
	// Model is the backend's model id. Empty: the backend's default.
	Model    string
	Messages []Message
	// Images, JPEGs, go with the last user message, for a model that
	// takes images (the window the user speaks into, a copied picture,
	// the Rewrite box's). A server that refuses the request (400) gets
	// it again without the images, unless ImagesRequired: then the
	// refusal is the request's error (the box's images are the user's
	// own: dropping them silently would answer about nothing).
	Images         [][]byte
	ImagesRequired bool

	Temperature *float64 // nil: the backend's default
	TopP        *float64
	MaxTokens   int // 0: the backend's default
	Stop        []string
	Seed        *int64

	// Format and Schema ask for JSON. Backends use the model's native
	// mode when it has one (a grammar, json_schema) and the prompt
	// otherwise; Client.JSON validates and repairs either way.
	Format Format
	Schema *Schema

	// OnDelta, when set, streams: it is called with each text delta, in
	// order, on the calling goroutine, before Chat returns. It must not
	// block for long. The Response still carries the whole text.
	OnDelta func(delta string)
	// RetryPrivateStream may authorize a retry after OnDelta emitted output.
	// The caller must atomically discard that output and confirm it has not
	// been exposed. Nil preserves the default of not retrying streamed output.
	RetryPrivateStream func() bool

	// Timeout bounds one attempt (0: the Client's default).
	Timeout time.Duration
	// FirstTokenTimeout and StallTimeout end an attempt that makes no
	// progress (0: no bound): no delta within FirstTokenTimeout of its
	// start, or none for StallTimeout after the one before. Every delta
	// counts, a reasoning block's too; the request streams for them
	// (OnDelta or not). Such a timeout is not retried: a model that is
	// slow would be slow again.
	FirstTokenTimeout time.Duration
	StallTimeout      time.Duration

	// Thinking, when set, replaces the service's thinking mode, effort
	// and budget for this request (the answer card's thinking menu).
	Thinking *Thinking
	// InputChars is the length of the user's input (the dictation, the
	// selection and the instruction), for Generation.ThinkOffUnder; 0:
	// unknown.
	InputChars int
	// Prediction supplies an OpenAI Predicted Output hint (e.g. raw dictation
	// wrapped in <output>...</output>) to accelerate speculative decoding on
	// supported OpenAI chat models (gpt-4.1*, gpt-4o*). Ignored on other models.
	Prediction string
	// warmUp: the request only reads the prompt (Prefill): one output token.
	warmUp bool

	// Skill tags the call for usage accounting.
	Skill Skill
}

// Usage is the token count of a call. Estimated is true when the
// backend reported none and the counts come from EstimateTokens.
type Usage struct {
	ReportedUSD      *float64 `json:"reportedUSD,omitempty"`
	PromptTokens     int      `json:"promptTokens"`
	CompletionTokens int      `json:"completionTokens"`
	TotalTokens      int      `json:"totalTokens"`
	// PromptTokens includes both cache reads and writes. Each subset is billed once.
	CacheWriteTokens int  `json:"cacheWriteTokens,omitempty"`
	CachedTokens     int  `json:"cachedTokens,omitempty"`
	Estimated        bool `json:"estimated,omitempty"`
}

// Add returns u + v.
func (u Usage) Add(v Usage) Usage {
	var reported *float64
	if u.ReportedUSD != nil && v.ReportedUSD != nil {
		sum := *u.ReportedUSD + *v.ReportedUSD
		reported = &sum
	} else if u == (Usage{}) {
		reported = v.ReportedUSD
	} else if v == (Usage{}) {
		reported = u.ReportedUSD
	}
	return Usage{
		ReportedUSD:      reported,
		PromptTokens:     u.PromptTokens + v.PromptTokens,
		CompletionTokens: u.CompletionTokens + v.CompletionTokens,
		TotalTokens:      u.TotalTokens + v.TotalTokens,
		CacheWriteTokens: u.CacheWriteTokens + v.CacheWriteTokens,
		CachedTokens:     u.CachedTokens + v.CachedTokens,
		Estimated:        u.Estimated || v.Estimated,
	}
}

// Finish reasons, normalised across backends.
const (
	FinishStop   = "stop"
	FinishLength = "length" // hit MaxTokens
	FinishFilter = "content_filter"
	FinishOther  = "other"
)

// AttemptUsage keeps each model's counts and charge separate across retries
// and repairs. A reported charge only covers the attempt that returned it.
type AttemptUsage struct {
	Provider, Model, RequestedModel string
	Usage                           Usage
}

// Response is a finished completion.
type Response struct {
	Text           string
	FinishReason   string
	RequestedModel string // alias sent to the service, for pricing versioned responses
	Model          string // as reported by the backend (may differ from the request)
	Provider       string // backend id
	Effort         string // reasoning_effort as sent (after the preset's cap and any retry without it), "off" where the preset turns thinking off another way, empty if neither
	Usage          Usage
	UsageByAttempt []AttemptUsage // when earlier attempts contributed to Usage
	Latency        time.Duration  // of the successful attempt
	Attempts       int            // 1 + retries (Client)
	RateLimited    bool           // an attempt was refused for the rate limit (Client.Chat, also with an error)
	Repairs        int            // JSON repair turns (Client.JSON)
	// ImagesDropped: the model refused the images and the answer came
	// from the text alone (only the session may claim an image went).
	ImagesDropped bool
	// JSON is the validated value for FormatJSON requests made through
	// Client.JSON (the extracted JSON text otherwise empty).
	JSON json.RawMessage
}

// BackendInfo describes a backend.
type BackendInfo struct {
	ID string // the model's id in internal/local ("" for none)
}

// Backend is one model. Chat makes a single attempt (Client adds
// retries); it honours ctx cancellation and deadlines and returns *Error.
// Implementations are goroutine-safe.
type Backend interface {
	Info() BackendInfo
	Chat(ctx context.Context, req Request) (Response, error)
}

// Prefiller is a model that keeps a prompt cache.
// Prefill evaluates the shared part of req's prompt, its messages before
// the last, so that a chat starting the same way answers sooner. Remote
// warm-ups return their response for metering. A no-op returns a zero Response.
type Prefiller interface {
	Prefill(ctx context.Context, req Request) (Response, error)
}

// Connector is a model on a server: Connect opens the connection its next
// chat will use, so that the chat does not wait for the handshakes. It
// sends nothing of the user's.
type Connector interface {
	Connect(ctx context.Context) error
}

// PrefillCapability separates a client wrapper from a backend that can prefill.
type PrefillCapability interface {
	CanPrefill() bool
}

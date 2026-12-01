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
	// PrefillOnly explicitly requests zero output on a supported backend.
	// MaxTokens == 0 alone continues to mean the ordinary output default.
	PrefillOnly bool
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

	// Skill tags the call for usage accounting.
	Skill Skill
}

// Usage is the token count of a call. Estimated is true when the
// backend reported none and the counts come from EstimateTokens.
type Usage struct {
	PromptTokens     int `json:"promptTokens"`
	CompletionTokens int `json:"completionTokens"`
	TotalTokens      int `json:"totalTokens"`
	// note (luojiaxuan): CachedTokens are the prompt tokens the service read from its prompt
	// cache, when it says (OpenAI's prompt_tokens_details); 0 otherwise.
	CachedTokens int  `json:"cachedTokens,omitempty"`
	Estimated    bool `json:"estimated,omitempty"`
}

// Add returns u + v.
func (u Usage) Add(v Usage) Usage {
	return Usage{
		PromptTokens:     u.PromptTokens + v.PromptTokens,
		CompletionTokens: u.CompletionTokens + v.CompletionTokens,
		TotalTokens:      u.TotalTokens + v.TotalTokens,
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

// Response is a finished completion.
type Response struct {
	Text         string
	FinishReason string
	Model        string // as reported by the backend (may differ from the request)
	Provider     string // backend id
	Usage        Usage
	Latency      time.Duration // of the successful attempt
	Attempts     int           // 1 + retries (Client)
	RateLimited  bool          // an attempt was refused for the rate limit (Client.Chat, also with an error)
	Repairs      int           // JSON repair turns (Client.JSON)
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

// Prefiller is a model that keeps a prompt cache (a local model):
// Prefill evaluates the shared part of req's prompt, its messages before
// the last, so that a chat starting the same way answers sooner. The last
// message's text does not matter.
type Prefiller interface {
	Prefill(ctx context.Context, req Request) error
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

// CleanupMode selects work worth doing before the authoritative ASR result.
type CleanupMode uint8

const (
	CleanupSpeculative CleanupMode = iota
	CleanupChunks                  // generate only for confirmed chunks, reusing the final path's prefix
	CleanupPrefill                 // evaluate cumulative prefixes without generating output
)

type CleanupPolicy interface {
	CleanupMode() CleanupMode
}

// PrefixPrefiller evaluates all supplied messages, including the last, with
// zero output. Unsupported providers must advertise false and never fall
// back to an ordinary completion. Usage reports the input work performed.
type PrefixPrefiller interface {
	CanPrefillPrefix() bool
	PrefillPrefix(ctx context.Context, req Request) (Response, error)
}

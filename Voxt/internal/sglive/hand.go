package sglive

import (
	"context"
	"errors"
	"sync"
	"unicode/utf8"
)

// maxTyped is the longest text of one act, in characters.
const maxTyped = 10_000

// Act is what a call asks for. The other fields of a call belong to actions
// that the Hand does not have yet.
type Act struct {
	Action string `json:"action"`
	Text   string `json:"text"` // type
}

// What an act came to. Only Done and Unsure can have changed the screen.
const (
	Done        = "done"
	Refused     = "refused"
	ViewChanged = "view_changed"
	Failed      = "failed"
	Unsure      = "unsure"
)

// Result answers one act. The gateway acts on Result, Reason and Change.
// Message is an English sentence for its model, without the user's text.
type Result struct {
	Result  string `json:"result"`
	Reason  string `json:"reason,omitempty"` // Refused for the user: stopped or user_spoke
	Message string `json:"message,omitempty"`
	Change  string `json:"change,omitempty"`  // Done: seen
	Checked string `json:"checked,omitempty"` // Done: value or control, what showed the change
}

// Screen is where the acts of one request go.
type Screen interface {
	// Type puts text where the user was when they made the request. Once ctx is
	// done it starts nothing, and it returns only after what it started is over.
	Type(ctx context.Context, text string) Result
}

var (
	errStopped   = errors.New("stopped")
	errUserSpoke = errors.New("user_spoke")
)

// Hand does the acts that a gateway calls for: one at a time, only for a request
// that goes on, and not while the user speaks or writes. The zero Hand is ready.
type Hand struct {
	mu        sync.Mutex
	screens   map[string]Screen // of the requests that go on
	composing bool
	acting    string // the request whose act runs
	cancel    context.CancelCauseFunc
	ctx       context.Context // of that act
	over      chan struct{}   // closes when it is over
}

// Begin allows the acts of request, on screen.
func (h *Hand) Begin(request string, screen Screen) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.screens == nil {
		h.screens = map[string]Screen{}
	}
	h.screens[request] = screen
}

// Ended ends the acts of request.
func (h *Hand) Ended(request string) {
	h.mu.Lock()
	defer h.mu.Unlock()
	delete(h.screens, request)
	if h.cancel != nil && h.acting == request {
		h.cancel(errStopped)
	}
}

// Stop ends the acts of every request.
func (h *Hand) Stop() {
	h.mu.Lock()
	defer h.mu.Unlock()
	clear(h.screens)
	if h.cancel != nil {
		h.cancel(errStopped)
	}
}

// Composing says whether the user speaks or writes. Nothing is done meanwhile.
func (h *Hand) Composing(on bool) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.composing = on; on && h.cancel != nil {
		h.cancel(errUserSpoke)
	}
}

// Call does what e asks for and calls reply once, on another goroutine. An act
// that was cancelled can still check its paste: the next one waits for that.
func (h *Hand) Call(e Event, reply func(output any)) {
	if e.Name != "act" {
		go reply(map[string]string{"error": "This client cannot read the screen yet."})
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	screen, on := h.screens[e.Request]
	refused := Result{Result: Refused}
	switch {
	case !on:
		refused = refusedFor(errStopped)
	case h.composing:
		refused = refusedFor(errUserSpoke)
	case h.cancel != nil && h.ctx.Err() != nil:
		over := h.over
		go func() {
			<-over
			h.Call(e, reply) // the request may have ended meanwhile
		}()
		return
	case h.cancel != nil:
		refused.Message = "Another action still runs."
	case e.Arguments.Action != "type":
		refused.Message = "This client can only type dictated text yet."
	case utf8.RuneCountInString(e.Arguments.Text) > maxTyped:
		refused.Message = "The text is too long to type."
	default:
		ctx, cancel := context.WithCancelCause(context.Background())
		over := make(chan struct{})
		h.acting, h.cancel, h.ctx, h.over = e.Request, cancel, ctx, over
		go func() {
			result := screen.Type(ctx, e.Arguments.Text)
			h.mu.Lock()
			if cause := context.Cause(ctx); cause != nil && result.Result != Done && result.Result != Unsure {
				result = refusedFor(cause)
			}
			h.cancel = nil
			h.mu.Unlock()
			cancel(nil)
			close(over)
			reply(result)
		}()
		return
	}
	go reply(refused)
}

func refusedFor(cause error) Result {
	message := "The task was stopped."
	if cause == errUserSpoke {
		message = "The user speaks or writes."
	}
	return Result{Result: Refused, Reason: cause.Error(), Message: message}
}

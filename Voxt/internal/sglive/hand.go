package sglive

import (
	"context"
	"errors"
	"sync"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// maxTyped is the longest text of one act, in characters.
const maxTyped = 10_000

// Act is what a call asks for. The other fields of a call belong to actions
// that the Hand does not have yet.
type Act struct {
	Action  string `json:"action"`
	Text    string `json:"text"`    // type
	View    string `json:"view"`    // the look that the act was planned from; Control is from it
	Control int    `json:"control"` // click: its number there, from 1
	Element string `json:"element"` // click: what the model aims at, in its words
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
	Reason  string `json:"reason,omitempty"` // Refused for the user: stopped, user_spoke, user_input or declined
	Message string `json:"message,omitempty"`
	Change  string `json:"change,omitempty"`  // Done: seen or none; absent: not checked
	Checked string `json:"checked,omitempty"` // seen: value, control, near or window, what showed the change
	// Confirmed: the user allowed this act before it began, and it cannot be undone.
	Confirmed bool `json:"confirmed,omitempty"`
}

// Screen is where the acts of one request go.
type Screen interface {
	// Type puts text where the user was when they made the request. Once ctx is
	// done it starts nothing, and it returns only after what it started is over.
	Type(ctx context.Context, text string) Result
	clicker
}

var (
	errStopped   = errors.New("stopped")
	errUserSpoke = errors.New("user_spoke")
	errUserInput = errors.New(UserInput)
	errDeclined  = errors.New("declined")
)

// Hand does the acts that a gateway calls for: one at a time, only for a request
// that goes on, and not while the user speaks or writes. The zero Hand is ready.
type Hand struct {
	Idle func() // runs on a goroutine of its own when the last request ended; may be nil

	mu        sync.Mutex
	screens   map[string]Screen // of the requests that go on
	composing bool
	coming    string // the newest request whose words are on their way
	acting    string // the request whose act runs
	cancel    context.CancelCauseFunc
	ctx       context.Context     // of that act
	over      chan struct{}       // closes when it is over
	patient   bool                // words do not cancel it: it looks, or waits for the user's yes
	unsure    map[string][]string // by request: the risky controls that may have been pressed
	looked    Look                // the newest one, without its picture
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
	_, on := h.screens[request]
	delete(h.screens, request)
	delete(h.unsure, request)
	if h.coming == request {
		h.coming = ""
	}
	if on && len(h.screens) == 0 {
		h.idle()
	}
	if h.cancel != nil && h.acting == request {
		h.cancel(errStopped)
	}
}

// Stop ends the acts of every request.
func (h *Hand) Stop() { h.stop(errStopped) }

func (h *Hand) stop(cause error) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if len(h.screens) > 0 {
		h.idle()
	}
	clear(h.screens)
	clear(h.unsure)
	h.coming = ""
	if h.cancel != nil {
		h.cancel(cause)
	}
}

// Composing says whether the user speaks or writes. Nothing is done meanwhile.
func (h *Hand) Composing(on bool) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.composing = on; on && h.cancel != nil && !h.patient {
		h.cancel(errUserSpoke)
	}
}

// Coming says that the words of request are on their way to the gateway. Until it
// has them (Heard), nothing more is done for the requests before.
func (h *Hand) Coming(request string) {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.coming = request
	if h.cancel != nil && !h.patient && h.acting != request {
		h.cancel(errUserSpoke)
	}
}

// Heard takes the request of each event: what comes later knows its words.
func (h *Hand) Heard(request string) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.coming == request {
		h.coming = ""
	}
}

// spoken reports whether the user says something that request does not know. It
// needs mu.
func (h *Hand) spoken(request string) bool {
	return h.composing || h.coming != "" && h.coming != request
}

// Call does what e asks for and calls reply once, on another goroutine. An act
// that was cancelled can still check its paste: the next one waits for that.
func (h *Hand) Call(e Event, reply func(output any)) {
	look := e.Name == "look"
	if !look && e.Name != "act" {
		go reply(failure("This client cannot do that."))
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	screen, on := h.screens[e.Request]
	refused := Result{Result: Refused}
	switch {
	case !on:
		refused = refusedFor(errStopped)
	case h.spoken(e.Request) && !look:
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
	case look:
		h.start(e.Request, reply, func(ctx context.Context) any { return h.look(ctx, screen) })
		h.patient = true
		return
	case e.Arguments.Action == proto.ScreenClick:
		h.start(e.Request, reply, func(ctx context.Context) any { return h.click(ctx, screen, e) })
		return
	case e.Arguments.Action != "type":
		refused.Message = "This client can only click and type dictated text yet."
	case e.Arguments.View != "": // Type knows only where the user spoke
		refused.Message = "This client cannot type into what a look showed yet."
	case utf8.RuneCountInString(e.Arguments.Text) > maxTyped:
		refused.Message = "The text is too long to type."
	default:
		h.start(e.Request, reply, func(ctx context.Context) any { return screen.Type(ctx, e.Arguments.Text) })
		return
	}
	if look {
		go reply(failure(refused.Message))
		return
	}
	go reply(refused)
}

// start does work for request and replies with what it came to. It needs mu.
func (h *Hand) start(request string, reply func(output any), work func(context.Context) any) {
	ctx, cancel := context.WithCancelCause(context.Background())
	over := make(chan struct{})
	h.acting, h.cancel, h.ctx, h.over, h.patient = request, cancel, ctx, over, false
	go func() {
		output := work(ctx)
		h.mu.Lock()
		if cause := context.Cause(ctx); cause != nil {
			output = cancelled(output, cause)
		}
		h.cancel = nil
		h.mu.Unlock()
		cancel(nil)
		close(over)
		reply(output)
	}()
}

// cancelled is what work came to that was cancelled for cause: what may be on
// the screen is told all the same.
func cancelled(output any, cause error) any {
	result, acted := output.(Result)
	if !acted {
		refused := refusedFor(cause) // the reason keeps the gateway from calling a stop an error
		return map[string]string{"error": refused.Message, "reason": refused.Reason}
	}
	if result.Result == Done || result.Result == Unsure {
		return result
	}
	refused := refusedFor(cause)
	refused.Confirmed = result.Confirmed
	return refused
}

func refusedFor(cause error) Result {
	message := "The task was stopped."
	switch cause {
	case errUserSpoke:
		message = "The user speaks or writes."
	case errUserInput:
		message = "The user took over the mouse or the keyboard."
	case errDeclined:
		message = "The user did not allow it."
	}
	return Result{Result: Refused, Reason: cause.Error(), Message: message}
}

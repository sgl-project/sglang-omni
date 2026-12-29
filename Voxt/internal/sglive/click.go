package sglive

import (
	"context"
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// lookWait bounds one look with what it needs first.
const lookWait = 10 * time.Second

// UserInput is why an act was refused after the user clicked, typed or scrolled.
const UserInput = "user_input"

// clicker is the part of a Screen that looks and clicks. Every error is a plain
// English sentence for the gateway's model, without the user's text.
type clicker interface {
	// Watch has the user's own input stop the request. Nothing is looked at or
	// clicked without it.
	Watch(ctx context.Context) error
	Look(ctx context.Context) (Look, error)
	// Front brings the app that the user worked in back if Voxt is in front.
	Front(ctx context.Context)
	// Target says what a click would press, and why not if its Target is empty.
	Target(ctx context.Context, view string, control int) proto.ScreenTargetResult
	// Confirm asks the user, however long that takes, or until ctx is done.
	Confirm(ctx context.Context, about Question) bool
	// Press presses target once. It returns only after that is over.
	Press(ctx context.Context, target string) Result
}

// Question is what the user is asked about a click.
type Question struct {
	What     string // the control, with its risky words
	Checkout bool   // it asks only because the click goes on in a checkout page
	Unnamed  bool   // the button has no name on the screen: What has the model's words for it, if any
}

// Look answers a look: the fields of proto.ScreenLookResult.
type Look struct {
	View      string                `json:"view"`
	Window    string                `json:"window"`
	App       string                `json:"app"`
	Title     string                `json:"title"`
	Size      [2]float64            `json:"size"`
	ImageSize [2]int                `json:"image_size"`
	Controls  []proto.ScreenControl `json:"controls"`
	Cut       bool                  `json:"cut"`
	JPEG      []byte                `json:"-"` // CallResult sends it beside the output
}

func failure(message string) map[string]string { return map[string]string{"error": message} }

// UserInput ends the acts of every request, because the user took over.
func (h *Hand) UserInput() { h.stop(errUserInput) }

// Working reports whether a request goes on.
func (h *Hand) Working() bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	return len(h.screens) > 0
}

// idle needs mu.
func (h *Hand) idle() {
	if h.Idle != nil {
		go h.Idle()
	}
}

func (h *Hand) look(ctx context.Context, screen Screen) any {
	ctx, done := context.WithTimeout(ctx, lookWait)
	defer done()
	err := screen.Watch(ctx)
	if err == nil {
		screen.Front(ctx)
		var look Look
		if look, err = screen.Look(ctx); err == nil {
			h.mu.Lock()
			h.looked = look
			h.looked.JPEG = nil
			h.mu.Unlock()
			return look
		}
	}
	return failure(err.Error())
}

// judgement is what the user is asked about a click.
type judgement struct {
	Question
	asks  bool
	final bool   // it cannot be undone, and the model is told so
	again string // the name that may not be pressed twice when the first try is unsure; empty: none
}

// judge says what the user is asked about a at target, a control of looked.
func (a Act) judge(target proto.ScreenTargetResult, looked Look) (j judgement) {
	label := a.Element
	if len(target.Labels) > 0 {
		label = target.Labels[0]
	}
	if Risky(target.Labels, a.Element) {
		j.asks, j.final, j.What = true, true, askText(label, target.Labels)
	} else if on := checkoutPress(target.Presses); on != nil {
		label = on.Name // not the group around the button
		if j.Checkout, j.Unnamed = true, on.Name == ""; j.Unnamed {
			label = a.Element
		}
		j.asks, j.What = true, shortLabel(label)
		// Note (Jiaxin Deng): each step of a checkout has its Continue, and the user is asked about every one anyway.
		return j
	} else if looked.changesSecurity(a, target.Labels) {
		j.asks, j.What = true, shortLabel(label)
		if looked.Title != "" && !security.MatchString(label) {
			j.What += " (" + shortLabel(looked.Title) + ")"
		}
	}
	j.again = sameLabel(label)
	return j
}

func (h *Hand) click(ctx context.Context, screen Screen, e Event) Result {
	if err := screen.Watch(ctx); err != nil {
		return Result{Result: Failed, Message: err.Error()}
	}
	screen.Front(ctx)
	if ctx.Err() != nil {
		return Result{Result: Refused}
	}
	target := screen.Target(ctx, e.Arguments.View, e.Arguments.Control)
	if ctx.Err() != nil || target.Target == "" {
		return Result{Result: target.Result, Message: target.Message}
	}
	h.mu.Lock()
	j := e.Arguments.judge(target, h.looked)
	repeated := j.again != "" && slices.Contains(h.unsure[e.Request], j.again)
	h.mu.Unlock()
	if repeated {
		return Result{Result: Refused, Message: "An earlier click on this control may have worked. It is not repeated."}
	}
	if !j.asks {
		return screen.Press(ctx, target.Target)
	}
	if err := h.confirm(ctx, screen, j.Question); err != nil {
		return refusedFor(err)
	}
	screen.Front(ctx)
	if ctx.Err() != nil {
		return Result{Result: Refused, Confirmed: j.final}
	}
	result := screen.Press(ctx, target.Target)
	// Note (Jiaxin Deng): the model takes a confirmed act for one that is over, but each step of a checkout has its
	// Continue, and a switch can be turned back.
	result.Confirmed = j.final
	if result.Result == Unsure && j.again != "" {
		h.mu.Lock()
		if _, on := h.screens[e.Request]; on {
			if h.unsure == nil {
				h.unsure = map[string][]string{}
			}
			h.unsure[e.Request] = append(h.unsure[e.Request], j.again)
		}
		h.mu.Unlock()
	}
	return result
}

// confirm returns nil once the user allowed the act and it may still go on. Words
// leave the question open, but a yes counts only when they are over.
func (h *Hand) confirm(ctx context.Context, screen Screen, about Question) error {
	h.mu.Lock()
	h.patient = true
	h.mu.Unlock()
	yes := screen.Confirm(ctx, about)
	h.mu.Lock()
	defer h.mu.Unlock()
	h.patient = false
	switch {
	case ctx.Err() != nil:
		return context.Cause(ctx)
	case !yes:
		return errDeclined
	case h.spoken(h.acting):
		return errUserSpoke
	}
	return nil
}

// askText is label, with the text around the control that makes the click risky:
// "OK (Delete 3 files?)".
func askText(label string, labels []string) string {
	i := slices.IndexFunc(labels, func(l string) bool { return Risky([]string{l}, "") })
	if i <= 0 || labels[i] == label {
		return shortLabel(label)
	}
	return shortLabel(label) + " (" + shortLabel(labels[i]) + ")"
}

// shortLabel cuts a long label for the card, but keeps the word that makes it risky.
func shortLabel(label string) string {
	const most = 100
	letters := []rune(label)
	if len(letters) <= most {
		return label
	}
	short := string(letters[:most]) + "…"
	if word := risky.FindString(label); word != "" && !risky.MatchString(string(letters[:most])) {
		short += " " + strings.TrimSpace(word)
	}
	return short
}

func sameLabel(label string) string { return strings.ToLower(strings.TrimSpace(label)) }

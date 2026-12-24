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
	Confirm(ctx context.Context, label string) bool
	// Press presses target once. It returns only after that is over.
	Press(ctx context.Context, target string) Result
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
	label := e.Arguments.Element
	if len(target.Labels) > 0 {
		label = target.Labels[0]
	}
	h.mu.Lock()
	again := slices.Contains(h.unsure[e.Request], sameLabel(label))
	looked := h.looked
	h.mu.Unlock()
	if again {
		return Result{Result: Refused, Message: "An earlier click on this control may have worked. It is not repeated."}
	}
	question := askText(label, target.Labels)
	final := Risky(target.Labels, e.Arguments.Element) // a switch can be turned back
	if !final {
		if !looked.changesSecurity(e.Arguments, target.Labels) {
			return screen.Press(ctx, target.Target)
		}
		if looked.Title != "" && !security.MatchString(label) {
			question = shortLabel(label) + " (" + shortLabel(looked.Title) + ")"
		}
	}
	if err := h.confirm(ctx, screen, question); err != nil {
		return refusedFor(err)
	}
	screen.Front(ctx)
	if ctx.Err() != nil {
		return Result{Result: Refused, Confirmed: final}
	}
	result := screen.Press(ctx, target.Target)
	result.Confirmed = final
	if result.Result == Unsure {
		h.mu.Lock()
		if _, on := h.screens[e.Request]; on {
			if h.unsure == nil {
				h.unsure = map[string][]string{}
			}
			h.unsure[e.Request] = append(h.unsure[e.Request], sameLabel(label))
		}
		h.mu.Unlock()
	}
	return result
}

// confirm returns nil once the user allowed the act and it may still go on. Words
// leave the question open, but a yes counts only when they are over.
func (h *Hand) confirm(ctx context.Context, screen Screen, text string) error {
	h.mu.Lock()
	h.patient = true
	h.mu.Unlock()
	yes := screen.Confirm(ctx, text)
	h.mu.Lock()
	defer h.mu.Unlock()
	h.patient = false
	switch {
	case ctx.Err() != nil:
		return context.Cause(ctx)
	case !yes:
		return errDeclined
	case h.composing:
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

package sglive

import (
	"context"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

const (
	maxTyped = 10_000 // characters of one act
	maxName  = 200    // characters of an app's or a key's name
	maxHeld  = 3000   // ms
)

// wrong says why the Hand does not begin a, or "".
func (a Act) wrong() string {
	switch a.Action {
	case proto.ScreenClick:
	case proto.ScreenType:
		if utf8.RuneCountInString(a.Text) > maxTyped {
			return "The text is too long to type."
		}
		if a.Text == "" && a.View != "" {
			return "There is no text to type."
		}
	case proto.ScreenKey:
		if strings.TrimSpace(a.Key) == "" || utf8.RuneCountInString(a.Key) > maxName {
			return "There is no such key."
		}
		if a.MS < 0 || a.MS > maxHeld {
			return "A key is held for 1 to 3000 ms."
		}
	case proto.ScreenOpenApp:
		if strings.TrimSpace(a.Name) == "" || utf8.RuneCountInString(a.Name) > maxName {
			return "There is no app of that name."
		}
	default:
		return "This client has no such action."
	}
	return ""
}

// params are all that the helper needs of a, so that it does what was judged.
func (a Act) params() proto.ScreenTargetParams {
	p := proto.ScreenTargetParams{Action: a.Action, View: a.View}
	switch a.Action {
	case proto.ScreenClick:
		p.Control = a.Control
	case proto.ScreenType:
		p.Text = a.Text
	case proto.ScreenKey:
		p.Key, p.MS = a.Key, a.MS
	case proto.ScreenOpenApp:
		p.Name = a.Name
	}
	return p
}

// judgement is what the user is asked about an act.
type judgement struct {
	Question          // no Action: nothing
	final    bool     // it cannot be undone, and the model is told so
	again    []string // names what it presses: that may not be pressed twice when the first try is unsure
}

// judge says what the user is asked about a at target, planned on looked. The
// model's mark comes last: it adds a question and changes none.
func (a Act) judge(target proto.ScreenTargetResult, looked Look) (j judgement) {
	for _, label := range target.Labels {
		if risky.MatchString(label) {
			j.again = append(j.again, sameLabel(label))
		}
	}
	on := checkoutPress(target.Presses)
	switch a.Action {
	case proto.ScreenClick:
		label := a.Element
		if len(target.Labels) > 0 {
			label = target.Labels[0]
		}
		if Risky(target.Labels, a.Element) {
			j.Action, j.What, j.final = a.Action, askText(label, target.Labels), true
		} else if on != nil {
			label = on.Name // not the group around the button
			if j.Checkout, j.Unnamed = true, on.Name == ""; j.Unnamed {
				label = a.Element
			}
			j.Action, j.What = a.Action, shortLabel(label)
		} else if looked.changesSecurity(a, target) {
			j.Action, j.What = a.Action, looked.settingText(label)
		} else if a.Ask {
			j.Action, j.What, j.Unnamed, j.final = a.Action, shortLabel(label), label == "", true
		}
		j.again = append(j.again, sameLabel(label))
		if len(target.Labels) > 0 && leaves.MatchString(label) {
			j.again = nil // Cancel in the dialog of an unsure Delete
		}
	case proto.ScreenKey:
		presses, asks := "", keyAsks(a.Key, target)
		j.Checkout = !asks && on != nil
		if i := slices.IndexFunc(target.Labels, risky.MatchString); i >= 0 {
			presses = " (" + shortLabel(target.Labels[i]) + ")"
		} else {
			j.again = []string{"key " + sameKey(a.Key)}
		}
		if j.Checkout && on.Name != "" {
			presses = " (" + shortLabel(on.Name) + ")"
		}
		if asks || j.Checkout {
			j.Action, j.What, j.final = a.Action, a.Key+presses, asks
		} else if looked.changesSecurity(a, target) {
			about := shortLabel(looked.Title)
			if len(target.Labels) > 0 {
				i := max(0, slices.IndexFunc(target.Labels, turns.MatchString)) // of a sheet, the default button
				about = looked.settingText(target.Labels[i])
			}
			if j.Action, j.What = a.Action, a.Key; about != "" {
				j.What += " (" + about + ")"
			}
		} else if a.Ask {
			j.Action, j.What, j.final = a.Action, a.Key, true
		}
	default: // text and apps press nothing
		return judgement{}
	}
	if j.Checkout {
		// Note (Jiaxin Deng): each step of a checkout has its Continue, and the user is asked about every one anyway.
		j.again = nil
	}
	return j
}

// act does e on what a look showed, or, without a look, in the app that the
// user spoke in.
func (h *Hand) act(ctx context.Context, screen Screen, e Event) Result {
	if err := screen.Watch(ctx); err != nil {
		return Result{Result: Failed, Message: err.Error()}
	}
	ready := func() bool {
		if e.Arguments.Action != proto.ScreenOpenApp {
			screen.Front(ctx)
		}
		if e.Arguments.Action == proto.ScreenType || e.Arguments.Action == proto.ScreenKey {
			screen.Keyboard(ctx) // rule 4
		}
		return ctx.Err() == nil
	}
	if !ready() {
		return Result{Result: Refused}
	}
	target := screen.Target(ctx, e.Arguments.params())
	if ctx.Err() != nil || target.Target == "" {
		return Result{Result: target.Result, Message: target.Message}
	}
	h.mu.Lock()
	looked := h.looked
	if h.moved && e.Arguments.Action != proto.ScreenClick { // the helper finds a listed control again, but not the page of a key
		looked.Title = ""
	}
	h.moved = true
	j := e.Arguments.judge(target, looked)
	repeated := slices.ContainsFunc(j.again, func(name string) bool { return slices.Contains(h.unsure[e.Request], name) })
	h.mu.Unlock()
	if repeated {
		return Result{Result: Refused, Message: "This may have been done already. It is not repeated."}
	}
	if j.Action == "" {
		return screen.Press(ctx, target.Target)
	}
	if err := h.confirm(ctx, screen, j); err != nil {
		return refusedFor(err)
	}
	if !ready() {
		return Result{Result: Refused, Confirmed: j.final}
	}
	result := screen.Press(ctx, target.Target)
	// Note (Jiaxin Deng): the model takes a confirmed act for one that is over, but each step of a checkout has its Continue,
	// and a switch can be turned back.
	result.Confirmed = j.final
	if result.Result == Unsure {
		h.mu.Lock()
		if _, on := h.screens[e.Request]; on {
			if h.unsure == nil {
				h.unsure = map[string][]string{}
			}
			h.unsure[e.Request] = append(h.unsure[e.Request], j.again...)
		}
		h.mu.Unlock()
	}
	return result
}

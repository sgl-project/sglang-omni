package sglive

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// clickScreen writes down what the Hand asks of it. at runs before each step.
type clickScreen struct {
	Screen // no typing
	steps  []string
	at     func(step string)
	act    proto.ScreenTargetParams // what the last target was asked for
	labels []string                 // of what the act would press
	field  bool                     // the focus is in a text field
	no     bool                     // the user's answer
	press  Result
	broken error // the watch does not run

	presses []proto.ScreenPressed // of a page
	asked   string                // the last question
}

func (s *clickScreen) step(name string) {
	s.steps = append(s.steps, name)
	if s.at != nil {
		s.at(name)
	}
}

func (s *clickScreen) Watch(context.Context) error { s.step("watch"); return s.broken }
func (s *clickScreen) Front(context.Context)       { s.step("front") }
func (s *clickScreen) Look(context.Context) (Look, error) {
	s.step("look")
	return Look{View: "v1", JPEG: []byte("picture")}, nil
}

func (s *clickScreen) Keyboard(context.Context) { s.step("keyboard") }

func (s *clickScreen) Target(_ context.Context, act proto.ScreenTargetParams) proto.ScreenTargetResult {
	s.act = act
	s.step("target")
	spoken := act.View == "" && (act.Action == proto.ScreenKey || act.Action == proto.ScreenOpenApp)
	if act.View != "v1" && !spoken || act.Action == proto.ScreenClick && act.Control != 3 {
		return proto.ScreenTargetResult{Result: proto.ScreenViewChanged, Message: "Another window."}
	}
	return proto.ScreenTargetResult{Target: "t1", Labels: s.labels, Editable: s.field, Presses: s.presses}
}

func (s *clickScreen) Confirm(ctx context.Context, about Question) bool {
	act := about.Action + " " + about.What
	if about.Unnamed {
		act += " without a name"
	}
	if about.Checkout {
		act += " on a checkout page"
	}
	s.asked = act
	s.step("confirm " + act)
	return !s.no && ctx.Err() == nil
}

func (s *clickScreen) Press(ctx context.Context, target string) Result {
	s.step("press " + target)
	if ctx.Err() != nil {
		return Result{Result: Refused}
	}
	return s.press
}

func clicking(view, element string) Event {
	return Event{Request: "a", Name: "act", Arguments: Act{Action: "click", View: view, Control: 3, Element: element}}
}

func outcome(h *Hand, e Event) any {
	replies := make(chan any, 1)
	h.Call(e, func(output any) { replies <- output })
	return <-replies
}

// The order of the steps, and what each of them can end. Nothing is pressed
// after a stop, the user's own input, words, or a no.
func TestHandClicks(t *testing.T) {
	plain := []string{"watch", "front", "target", "press t1"}
	asked := []string{"watch", "front", "target", "confirm click Send", "front", "press t1"}
	for name, tc := range map[string]struct {
		labels  []string
		element string
		ask     bool   // the model's mark
		view    string // "v1" if empty
		no      bool
		at      string // before this step comes cancel
		cancel  func(*Hand)
		broken  error
		steps   []string
		want    Result
	}{
		"a plain control":      {labels: []string{"Inbox"}, steps: plain, want: Result{Result: Done}},
		"a risky control":      {labels: []string{"Send"}, steps: asked, want: Result{Result: Done, Confirmed: true}},
		"a risky aim":          {labels: []string{"→"}, element: "the Send button", steps: []string{"watch", "front", "target", "confirm click →", "front", "press t1"}, want: Result{Result: Done, Confirmed: true}},
		"a risky label around": {labels: []string{"OK", "Delete 3 files?"}, steps: []string{"watch", "front", "target", "confirm click OK (Delete 3 files?)", "front", "press t1"}, want: Result{Result: Done, Confirmed: true}},
		"a marked control":     {labels: []string{"Subscribe"}, ask: true, steps: []string{"watch", "front", "target", "confirm click Subscribe", "front", "press t1"}, want: Result{Result: Done, Confirmed: true}},
		"a marked risky one":   {labels: []string{"OK", "Delete 3 files?"}, ask: true, steps: []string{"watch", "front", "target", "confirm click OK (Delete 3 files?)", "front", "press t1"}, want: Result{Result: Done, Confirmed: true}},
		"a marked icon":        {ask: true, steps: []string{"watch", "front", "target", "confirm click  without a name", "front", "press t1"}, want: Result{Result: Done, Confirmed: true}},
		"a no":                 {labels: []string{"Send"}, no: true, steps: asked[:4], want: refusedFor(errDeclined)},
		"an old look":          {view: "v0", steps: plain[:3], want: Result{Result: ViewChanged, Message: "Another window."}},
		"no watch":             {broken: errors.New("Voxt has no Accessibility permission."), steps: plain[:1], want: Result{Result: Failed, Message: "Voxt has no Accessibility permission."}},
		"a stop before the target": {labels: []string{"Inbox"}, at: "front", cancel: (*Hand).Stop, steps: plain[:2],
			want: refusedFor(errStopped)},
		"a stop at the target":     {labels: []string{"Inbox"}, at: "target", cancel: (*Hand).Stop, steps: plain[:3], want: refusedFor(errStopped)},
		"a stop at the question":   {labels: []string{"Send"}, at: "confirm click Send", cancel: (*Hand).Stop, steps: asked[:4], want: refusedFor(errStopped)},
		"input at the question":    {labels: []string{"Send"}, at: "confirm click Send", cancel: (*Hand).UserInput, steps: asked[:4], want: refusedFor(errUserInput)},
		"words at the target":      {labels: []string{"Inbox"}, at: "target", cancel: func(h *Hand) { h.Composing(true) }, steps: plain[:3], want: refusedFor(errUserSpoke)},
		"a yes during words":       {labels: []string{"Send"}, at: "confirm click Send", cancel: func(h *Hand) { h.Composing(true) }, steps: asked[:4], want: refusedFor(errUserSpoke)},
		"the end at the question":  {labels: []string{"Send"}, at: "confirm click Send", cancel: func(h *Hand) { h.Ended("a") }, steps: asked[:4], want: refusedFor(errStopped)},
		"a stop as it is pressed":  {labels: []string{"Inbox"}, at: "press t1", cancel: (*Hand).Stop, steps: plain, want: refusedFor(errStopped)},
		"words after the question": {labels: []string{"Send"}, at: "press t1", cancel: func(h *Hand) { h.Composing(true) }, steps: asked, want: Result{Result: Refused, Reason: "user_spoke", Message: "The user speaks or writes.", Confirmed: true}},
	} {
		t.Run(name, func(t *testing.T) {
			var h Hand
			screen := &clickScreen{labels: tc.labels, no: tc.no, broken: tc.broken, press: Result{Result: Done}}
			screen.at = func(step string) {
				if step == tc.at {
					tc.cancel(&h)
				}
			}
			h.Begin("a", screen)
			view := tc.view
			if view == "" {
				view = "v1"
			}
			click := clicking(view, tc.element)
			click.Arguments.Ask = tc.ask
			if got := outcome(&h, click); got != tc.want {
				t.Errorf("%+v, want %+v", got, tc.want)
			}
			if !slices.Equal(screen.steps, tc.steps) {
				t.Errorf("steps %q, want %q", screen.steps, tc.steps)
			}
		})
	}
}

// A click that sends something is not done twice when nobody knows whether the
// first one worked. The next request may do it.
func TestHandRepeatsNoUnsureClick(t *testing.T) {
	var h Hand
	screen := &clickScreen{labels: []string{"Send"}, press: Result{Result: Unsure}}
	h.Begin("a", screen)
	if got := outcome(&h, clicking("v1", "")).(Result); got != (Result{Result: Unsure, Confirmed: true}) {
		t.Fatalf("the first click: %+v", got)
	}
	screen.steps, screen.labels = nil, []string{" send "}
	if got := outcome(&h, clicking("v1", "")).(Result); got.Result != Refused || got.Reason != "" || slices.Contains(screen.steps, "press t1") {
		t.Fatalf("the second click: %+v, steps %q", got, screen.steps)
	}
	h.Ended("a")
	h.Begin("a", screen)
	if got := outcome(&h, clicking("v1", "")).(Result); got.Result != Unsure {
		t.Fatalf("a new request: %+v", got)
	}
}

// The card shows the risky word of a long name, also from its end.
func TestAskText(t *testing.T) {
	long := strings.Repeat("a", 120)
	for _, tc := range []struct {
		labels []string
		want   string
	}{
		{[]string{"Send"}, "Send"},
		{[]string{"OK", "Delete 3 files?"}, "OK (Delete 3 files?)"},
		{[]string{long + " Delete"}, long[:100] + "… Delete"},
		{[]string{"Delete " + long}, "Delete " + long[:93] + "…"},
	} {
		if got := askText(tc.labels[0], tc.labels); got != tc.want {
			t.Errorf("%q: %q, want %q", tc.labels, got, tc.want)
		}
	}
}

// Words do not end a look, a stop does. A look is never an act's result.
func TestHandLooks(t *testing.T) {
	look := Event{Request: "a", Name: "look"}
	for name, tc := range map[string]struct {
		during func(*Hand)
		broken error
		fails  string
		reason string
	}{
		"a look":        {during: func(*Hand) {}},
		"words":         {during: func(h *Hand) { h.Composing(true) }},
		"a stop":        {during: (*Hand).Stop, fails: "The task was stopped.", reason: "stopped"},
		"the mouse":     {during: (*Hand).UserInput, fails: "The user took over the mouse or the keyboard.", reason: "user_input"},
		"no permission": {broken: errors.New("Voxt has no Accessibility permission."), fails: "Voxt has no Accessibility permission."},
	} {
		var h Hand
		screen := &clickScreen{broken: tc.broken}
		screen.at = func(step string) {
			if step == "look" {
				tc.during(&h)
			}
		}
		h.Begin("a", screen)
		switch got := outcome(&h, look).(type) {
		case Look:
			if tc.fails != "" || got.View != "v1" || string(got.JPEG) != "picture" {
				t.Errorf("%s: %+v", name, got)
			}
		case map[string]string:
			if tc.fails == "" || got["error"] != tc.fails || got["reason"] != tc.reason {
				t.Errorf("%s: %v, want %q for %q", name, got, tc.fails, tc.reason)
			}
		default:
			t.Errorf("%s: %+v", name, got)
		}
	}
}

// Idle runs when the last request is over, however it ended.
func TestHandIdle(t *testing.T) {
	for name, end := range map[string]func(*Hand){
		"ended": func(h *Hand) { h.Ended("a"); h.Ended("b") }, "stopped": (*Hand).Stop, "user input": (*Hand).UserInput,
	} {
		idle := make(chan bool, 2)
		h := Hand{}
		h.Idle = func() { idle <- h.Working() }
		h.Begin("a", nil)
		h.Begin("b", nil)
		if end(&h); <-idle {
			t.Errorf("%s: idle while a request goes on", name)
		}
	}
}

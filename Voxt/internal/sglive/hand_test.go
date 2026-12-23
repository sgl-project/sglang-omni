package sglive

import (
	"context"
	"strings"
	"testing"
)

// slowScreen types until the test says what that came to.
type slowScreen struct {
	started chan context.Context
	result  chan Result
}

func (s slowScreen) Type(ctx context.Context, _ string) Result {
	s.started <- ctx
	return <-s.result
}

func typing(request string) Event {
	return Event{Request: request, Name: "act", Arguments: Act{Action: "type", Text: "今天天气不错"}}
}

// A call gets its answer, whatever the screen is allowed to do.
func TestHandRefuses(t *testing.T) {
	long := typing("a")
	long.Arguments.Text = strings.Repeat("天", maxTyped+1)
	for name, tc := range map[string]struct {
		before func(*Hand)
		call   Event
		reason string
	}{
		"an unknown request":    {func(*Hand) {}, typing("b"), "stopped"},
		"a stopped request":     {(*Hand).Stop, typing("a"), "stopped"},
		"an ended request":      {func(h *Hand) { h.Ended("a") }, typing("a"), "stopped"},
		"while the user speaks": {func(h *Hand) { h.Composing(true) }, typing("a"), "user_spoke"},
		"another action":        {func(*Hand) {}, Event{Request: "a", Name: "act", Arguments: Act{Action: "click"}}, ""},
		"too much text":         {func(*Hand) {}, long, ""},
	} {
		var h Hand
		h.Begin("a", nil) // a call that gets through panics
		tc.before(&h)
		replies := make(chan any)
		h.Call(tc.call, func(output any) { replies <- output })
		if got := (<-replies).(Result); got.Result != Refused || got.Reason != tc.reason || got.Message == "" {
			t.Errorf("%s: %+v", name, got)
		}
	}
	replies := make(chan any)
	new(Hand).Call(Event{Name: "look"}, func(output any) { replies <- output })
	if got := (<-replies).(map[string]string); got["error"] == "" {
		t.Errorf("look: %v", got)
	}
}

// What is on the screen is told, also if the user stopped it meanwhile.
func TestHandCancels(t *testing.T) {
	for name, tc := range map[string]struct {
		cancel func(*Hand)
		came   string
		want   Result
	}{
		"a stop in time":          {(*Hand).Stop, Failed, refusedFor(errStopped)},
		"a stop too late":         {(*Hand).Stop, Done, Result{Result: Done}},
		"a stop during the paste": {(*Hand).Stop, Unsure, Result{Result: Unsure}},
		"the request ended":       {func(h *Hand) { h.Ended("a") }, ViewChanged, refusedFor(errStopped)},
		"the user spoke":          {func(h *Hand) { h.Composing(true) }, Failed, refusedFor(errUserSpoke)},
		"another request ended":   {func(h *Hand) { h.Ended("b") }, Failed, Result{Result: Failed}},
	} {
		var h Hand
		screen := slowScreen{make(chan context.Context), make(chan Result)}
		h.Begin("a", screen)
		replies := make(chan any)
		reply := func(output any) { replies <- output }
		h.Call(typing("a"), reply)
		ctx := <-screen.started
		h.Call(typing("a"), reply)
		if got := (<-replies).(Result); got.Result != Refused || got.Reason != "" {
			t.Errorf("%s: a second action came to %+v", name, got)
		}
		tc.cancel(&h)
		if cancelled := tc.want.Result != Failed; (ctx.Err() != nil) != cancelled {
			t.Errorf("%s: cancelled %v", name, ctx.Err())
		}
		screen.result <- Result{Result: tc.came}
		if got := (<-replies).(Result); got != tc.want {
			t.Errorf("%s: %+v, want %+v", name, got, tc.want)
		}
	}
}

package sglive

import (
	"context"
	"strings"
	"testing"
	"time"
)

// slowScreen types until the test says what that came to.
type slowScreen struct {
	Screen  // no looks and clicks
	started chan context.Context
	result  chan Result
}

func (s slowScreen) Type(ctx context.Context, _ string) Result {
	s.started <- ctx
	return <-s.result
}

// quickScreen types at once.
type quickScreen struct{ Screen }

func (quickScreen) Type(context.Context, string) Result { return Result{Result: Done} }

func typing(request string) Event {
	return Event{Request: request, Name: "act", Arguments: Act{Action: "type", Text: "今天天气不错"}}
}

// A call gets its answer, whatever the screen is allowed to do.
func TestHandRefuses(t *testing.T) {
	long := typing("a")
	long.Arguments.Text = strings.Repeat("天", maxTyped+1)
	act := func(a Act) Event { return Event{Request: "a", Name: "act", Arguments: a} }
	for name, tc := range map[string]struct {
		before func(*Hand)
		call   Event
		reason string
	}{
		"an unknown request":    {func(*Hand) {}, typing("b"), "stopped"},
		"a stopped request":     {(*Hand).Stop, typing("a"), "stopped"},
		"an ended request":      {func(h *Hand) { h.Ended("a") }, typing("a"), "stopped"},
		"while the user speaks": {func(h *Hand) { h.Composing(true) }, typing("a"), "user_spoke"},
		"while words come":      {func(h *Hand) { h.Coming("b") }, typing("a"), "user_spoke"},
		"more words come":       {func(h *Hand) { h.Coming("b"); h.Coming("c"); h.Heard("b") }, typing("a"), "user_spoke"},
		"another action":        {func(*Hand) {}, act(Act{Action: "right_click", View: "v1"}), ""},
		"too much text":         {func(*Hand) {}, long, ""},
		"no text":               {func(*Hand) {}, act(Act{Action: "type", View: "v1"}), ""},
		"no key":                {func(*Hand) {}, act(Act{Action: "key", Key: " "}), ""},
		"a key held too long":   {func(*Hand) {}, act(Act{Action: "key", Key: "a", MS: 3001}), ""},
		"a key held for less":   {func(*Hand) {}, act(Act{Action: "key", Key: "a", MS: -1}), ""},
		"no app":                {func(*Hand) {}, act(Act{Action: "open_app"}), ""},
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

// Words on their way hold the requests before them until the gateway has them,
// or they never got there.
func TestHandGoesOnAfterTheWords(t *testing.T) {
	for name, tc := range map[string]struct {
		request string
		after   func(*Hand)
	}{
		"the gateway has them":  {"a", func(h *Hand) { h.Heard("b") }},
		"they were not sent":    {"a", func(h *Hand) { h.Ended("b") }},
		"their own request":     {"b", func(*Hand) {}},
		"a stop, then the next": {"b", func(h *Hand) { h.Stop(); h.Begin("b", quickScreen{}) }},
	} {
		var h Hand
		h.Begin("a", quickScreen{})
		h.Begin("b", quickScreen{})
		h.Coming("b")
		tc.after(&h)
		replies := make(chan any)
		h.Call(typing(tc.request), func(output any) { replies <- output })
		if got := (<-replies).(Result); got.Result != Done {
			t.Errorf("%s: %+v", name, got)
		}
	}
}

// A new request waits for an act that was cancelled but still checks its paste.
func TestHandWaitsForACancelledAct(t *testing.T) {
	var h Hand
	screen := slowScreen{started: make(chan context.Context), result: make(chan Result)}
	first, second, third := make(chan any, 1), make(chan any, 1), make(chan any, 1)
	h.Begin("a", screen)
	h.Call(typing("a"), func(output any) { first <- output })
	<-screen.started
	h.Stop()
	h.Begin("b", screen)
	h.Call(typing("b"), func(output any) { second <- output })
	h.Ended("b")
	h.Begin("c", screen)
	h.Call(typing("c"), func(output any) { third <- output })
	select {
	case <-screen.started:
		t.Fatal("two acts at a time")
	case got := <-third:
		t.Fatalf("the new request did not wait: %+v", got)
	case <-time.After(50 * time.Millisecond):
	}
	screen.result <- Result{Result: Unsure}
	if got := (<-first).(Result); got.Result != Unsure {
		t.Errorf("the cancelled act: %+v", got)
	}
	if ctx := <-screen.started; ctx.Err() != nil {
		t.Error("the new act began cancelled")
	}
	screen.result <- Result{Result: Done}
	if got := (<-third).(Result); got.Result != Done {
		t.Errorf("the new request: %+v", got)
	}
	if got := (<-second).(Result); got != refusedFor(errStopped) {
		t.Errorf("the request that ended while it waited: %+v", got)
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
		"its follow-up comes":     {func(h *Hand) { h.Coming("b") }, Failed, refusedFor(errUserSpoke)},
		"its own words come":      {func(h *Hand) { h.Coming("a") }, Failed, Result{Result: Failed}},
		"another request ended":   {func(h *Hand) { h.Ended("b") }, Failed, Result{Result: Failed}},
	} {
		var h Hand
		screen := slowScreen{started: make(chan context.Context), result: make(chan Result)}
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

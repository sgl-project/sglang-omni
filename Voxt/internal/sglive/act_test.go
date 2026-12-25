package sglive

import (
	"encoding/json"
	"os"
	"reflect"
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// TestRiskKeys: the gateway's test_client_risk.py reads the same table.
func TestRiskKeys(t *testing.T) {
	data, err := os.ReadFile("testdata/risk_keys.json")
	if err != nil {
		t.Fatal(err)
	}
	var table struct {
		Asks          []string `json:"asks"`
		DoesNotAsk    []string `json:"does_not_ask"`
		DeletesALine  []string `json:"deletes_a_line"`
		DeletesNoLine []string `json:"deletes_no_line"`
	}
	if err := json.Unmarshal(data, &table); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name string
		keys []string
		says func(string) bool
		want bool
	}{
		{"asks", table.Asks, RiskyKey, true}, {"does_not_ask", table.DoesNotAsk, RiskyKey, false},
		{"deletes_a_line", table.DeletesALine, deletesLine, true}, {"deletes_no_line", table.DeletesNoLine, deletesLine, false},
	} {
		if len(tc.keys) == 0 {
			t.Errorf("%s is empty", tc.name)
		}
		for _, key := range tc.keys {
			if tc.says(key) != tc.want {
				t.Errorf("%s: %q", tc.name, key)
			}
		}
	}
}

// What the user is asked before a key, a text or an app, and that the helper
// gets all of what they said yes to.
func TestHandActs(t *testing.T) {
	keys := func(steps ...string) []string {
		return append([]string{"watch", "front", "keyboard", "target"}, steps...)
	}
	asked := func(what string) []string {
		return keys("confirm "+what, "front", "keyboard", "press t1")
	}
	done := keys("press t1")
	for name, tc := range map[string]struct {
		act    Act
		labels []string
		field  bool
		no     bool
		steps  []string
	}{
		"text":                            {act: Act{Action: "type", View: "v1", Text: "please delete it"}, steps: done},
		"a shortcut":                      {act: Act{Action: "key", View: "v1", Key: "Command+l"}, steps: done},
		"a held key":                      {act: Act{Action: "key", View: "v1", Key: "ArrowRight+d", MS: 3000}, steps: done},
		"a spoken key":                    {act: Act{Action: "key", Key: "Command+a"}, steps: done},
		"Return in a plain field":         {act: Act{Action: "key", View: "v1", Key: "Enter"}, labels: []string{"To"}, field: true, steps: done},
		"Return with a default button":    {act: Act{Action: "key", Key: "Enter"}, labels: []string{"To", "Send"}, field: true, steps: asked("key Enter (Send)")},
		"Space on a button":               {act: Act{Action: "key", View: "v1", Key: "Space"}, labels: []string{"Delete"}, steps: asked("key Space (Delete)")},
		"a shortcut that closes":          {act: Act{Action: "key", View: "v1", Key: "Command+w"}, field: true, steps: asked("key Command+w")},
		"a held key that closes":          {act: Act{Action: "key", View: "v1", Key: "Command+q", MS: 500}, steps: asked("key Command+q")},
		"a no":                            {act: Act{Action: "key", View: "v1", Key: "Command+w"}, no: true, steps: asked("key Command+w")[:5]},
		"a line deleted in a field":       {act: Act{Action: "key", View: "v1", Key: "Command+Backspace"}, field: true, steps: done},
		"Command+Backspace anywhere else": {act: Act{Action: "key", View: "v1", Key: "Command+Backspace"}, steps: asked("key Command+Backspace")},
		"a letter deleted in a field":     {act: Act{Action: "key", View: "v1", Key: "Backspace"}, field: true, steps: done},
		"Backspace anywhere else":         {act: Act{Action: "key", View: "v1", Key: "Backspace"}, steps: asked("key Backspace")},
		"a held Backspace in a list":      {act: Act{Action: "key", View: "v1", Key: "backspace", MS: 900}, steps: asked("key backspace")},
		"a marked Return in a chat box":   {act: Act{Action: "key", View: "v1", Key: "Enter", Ask: true}, labels: []string{"Message"}, field: true, steps: asked("key Enter")},
		"a marked Return on Send":         {act: Act{Action: "key", View: "v1", Key: "Enter", Ask: true}, labels: []string{"To", "Send"}, field: true, steps: asked("key Enter (Send)")},
		"a no to a marked key":            {act: Act{Action: "key", View: "v1", Key: "Enter", Ask: true}, field: true, no: true, steps: asked("key Enter")[:5]},
		"an app":                          {act: Act{Action: "open_app", Name: "TextEdit"}, steps: []string{"watch", "target", "press t1"}},
	} {
		t.Run(name, func(t *testing.T) {
			var h Hand
			screen := &clickScreen{labels: tc.labels, field: tc.field, no: tc.no, press: Result{Result: Done}}
			h.Begin("a", screen)
			got := outcome(&h, Event{Request: "a", Name: "act", Arguments: tc.act}).(Result)
			want := Result{Result: Done, Confirmed: slices.Contains(tc.steps, "press t1") && len(tc.steps) > len(done)}
			if tc.no {
				want = refusedFor(errDeclined)
			}
			if got != want || !slices.Equal(screen.steps, tc.steps) {
				t.Errorf("%+v, steps %q; want %+v, %q", got, screen.steps, want, tc.steps)
			}
			if sent := (proto.ScreenTargetParams{View: tc.act.View, Action: tc.act.Action, Text: tc.act.Text, Key: tc.act.Key, MS: tc.act.MS, Name: tc.act.Name}); !reflect.DeepEqual(screen.act, sent) {
				t.Errorf("the helper got %+v, want %+v", screen.act, sent)
			}
		})
	}
}

// No key goes out after a stop, the user's own input or words.
func TestHandStopsKeys(t *testing.T) {
	for name, stop := range map[string]struct {
		how  func(*Hand)
		want Result
	}{
		"a stop":  {(*Hand).Stop, refusedFor(errStopped)},
		"the end": {func(h *Hand) { h.Ended("a") }, refusedFor(errStopped)},
		"input":   {(*Hand).UserInput, refusedFor(errUserInput)},
		"words":   {func(h *Hand) { h.Composing(true) }, refusedFor(errUserSpoke)},
	} {
		for _, at := range []string{"watch", "keyboard", "target"} {
			var h Hand
			screen := &clickScreen{press: Result{Result: Done}}
			screen.at = func(step string) {
				if step == at {
					stop.how(&h)
				}
			}
			h.Begin("a", screen)
			got := outcome(&h, Event{Request: "a", Name: "act", Arguments: Act{Action: "key", View: "v1", Key: "a"}})
			if got != stop.want || slices.Contains(screen.steps, "press t1") {
				t.Errorf("%s at %s: %+v, steps %q", name, at, got, screen.steps)
			}
		}
	}
}

// Return presses the same Send as a click whose result nobody knows.
func TestHandRepeatsNoUnsureKey(t *testing.T) {
	var h Hand
	screen := &clickScreen{labels: []string{"Send"}, press: Result{Result: Unsure}}
	h.Begin("a", screen)
	key := func(name string) Event {
		return Event{Request: "a", Name: "act", Arguments: Act{Action: "key", View: "v1", Key: name}}
	}
	if got := outcome(&h, clicking("v1", "")).(Result); got.Result != Unsure {
		t.Fatalf("the click: %+v", got)
	}
	screen.labels = []string{"To", "Send"}
	if got := outcome(&h, key("Enter")).(Result); got.Result != Refused {
		t.Errorf("Return on the same button: %+v", got)
	}
	screen.labels = nil
	if got := outcome(&h, key("Command+w")).(Result); got.Result != Unsure {
		t.Errorf("another key: %+v", got)
	}
	for _, again := range []string{"command+W", "Cmd+w", "meta + w"} {
		if got := outcome(&h, key(again)).(Result); got.Result != Refused {
			t.Errorf("%s, the same key again: %+v", again, got)
		}
	}
	if got := outcome(&h, key("Command+Enter")).(Result); got.Result != Unsure {
		t.Errorf("a shortcut that sends: %+v", got)
	}
	if got := outcome(&h, key("Cmd+Return")).(Result); got.Result != Refused {
		t.Errorf("the same shortcut in other words: %+v", got)
	}
}

// The model need not write its mark again for a message that may be out.
func TestHandRepeatsNoUnsureMarkedAct(t *testing.T) {
	enter, click := Act{Action: proto.ScreenKey, View: "v1", Key: "Enter"}, clicking("v1", "").Arguments
	for _, act := range []Act{enter, click} {
		var h Hand
		h.Begin("a", &clickScreen{labels: []string{"Message"}, field: true, press: Result{Result: Unsure}})
		marked := act
		marked.Ask = true
		if got := outcome(&h, Event{Request: "a", Name: "act", Arguments: marked}); got != (Result{Result: Unsure, Confirmed: true}) {
			t.Fatalf("%s: %+v", act.Action, got)
		}
		if got := outcome(&h, Event{Request: "a", Name: "act", Arguments: act}).(Result); got.Result != Refused {
			t.Errorf("%s again without the mark: %+v", act.Action, got)
		}
	}
}

// All kinds of acts share one memory: what one of them may have pressed, no
// other one presses again, by any of its risky names.
func TestHandRepeatsNoUnsureActOfAnotherKind(t *testing.T) {
	click := clicking("v1", "")
	enter := click
	enter.Arguments = Act{Action: proto.ScreenKey, View: "v1", Key: "Enter"}
	ok := []string{"OK", "Delete 3 files?"}
	for name, tc := range map[string]struct {
		first, second Event
		labels        []string // of the second
		want          string
	}{
		"Return after a click":     {click, enter, append([]string{"Note"}, ok...), Refused},
		"a click after Return":     {enter, click, ok[1:], Refused},
		"Cancel in that dialog":    {click, click, []string{"Cancel", "Delete 3 files?"}, Unsure},
		"Return on something else": {click, enter, []string{"Note", "Send"}, Unsure},
	} {
		var h Hand
		screen := &clickScreen{labels: ok, press: Result{Result: Unsure}}
		h.Begin("a", screen)
		if got := outcome(&h, tc.first).(Result); got.Result != Unsure || !got.Confirmed {
			t.Fatalf("%s: the first: %+v", name, got)
		}
		screen.labels = tc.labels
		if got := outcome(&h, tc.second).(Result); got.Result != tc.want {
			t.Errorf("%s: %+v, want %s", name, got, tc.want)
		}
	}
}

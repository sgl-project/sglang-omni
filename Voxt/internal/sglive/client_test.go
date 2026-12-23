package sglive

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
)

// step makes the call that sends a recorded message.
func step(t *testing.T, c *Client, recorded string) {
	t.Helper()
	var m struct {
		Type, Text string
		ID         int
		OK         bool
	}
	if err := json.Unmarshal([]byte(recorded), &m); err != nil {
		t.Fatal(err)
	}
	var err error
	switch m.Type {
	case "hello": // Dial sent it, and sglivetest.Serve checked it
	case "text":
		err = c.SendText(t.Context(), m.Text)
	case "confirm":
		err = c.Confirm(t.Context(), m.ID, m.OK)
	case "stop":
		err = c.Stop(t.Context())
	default:
		t.Fatalf("no call sends %s", recorded)
	}
	if err != nil {
		t.Fatalf("%s: %v", recorded, err)
	}
}

// TestRecordedSessions plays sessions recorded from the real gateway: the
// client sends what the recording has, and knows which event ends each request.
func TestRecordedSessions(t *testing.T) {
	for name, want := range map[string][]string{
		"look":              {"done"},
		"declined":          {"declined"},
		"confirmed":         {"done"},
		"routed":            {"done"},
		"routed_failed":     {"error"},
		"ignored_follow_up": {"stopped"},
		"ignored":           {"ignored"},
		"stopped":           {"stopped"},
		"replaced":          {"done"},
		"stop_then_send":    {"done"},
		"dictation":         {"dictation", "done", "dictation"},
		"dictation_text":    {"done", "dictation"},
		"dictation_failed":  {"error"},
		"dictation_stopped": {"stopped", "dictation", "stopped"},
		"failed":            {"done"},
		"error":             {"error"},
	} {
		t.Run(name, func(t *testing.T) {
			lines := sglivetest.Lines(t, "testdata/"+name+".txt")
			c, err := Dial(t.Context(), sglivetest.Serve(t, lines))
			if err != nil {
				t.Fatal(err)
			}
			defer c.Close()
			var ended []string
			for _, line := range lines {
				if line[0] == '>' {
					step(t, c, line[2:])
					continue
				}
				u, ok := <-c.Updates()
				if !ok {
					t.Fatal(c.Err())
				}
				if u.Ended {
					ended = append(ended, u.Event.Type)
				}
			}
			if !slices.Equal(ended, want) || c.State().Phase != Idle {
				t.Errorf("ended by %v in phase %v, want %v and idle", ended, c.State().Phase, want)
			}
		})
	}
}

func TestConfirmationIsAnsweredByItsID(t *testing.T) {
	lines := sglivetest.Lines(t, "testdata/confirmed.txt")
	c, err := Dial(t.Context(), sglivetest.Serve(t, lines))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	step(t, c, lines[1][2:])
	for u := range c.Updates() {
		if u.State.Phase == Confirming {
			break
		}
	}
	id := c.State().ConfirmID
	if err := c.SendText(t.Context(), "yes"); !errors.Is(err, ErrConfirming) {
		t.Errorf("a request during a confirmation: %v", err)
	}
	if err := c.Confirm(t.Context(), id-1, true); !errors.Is(err, ErrNotConfirming) {
		t.Errorf("an answer to an older confirmation: %v", err)
	}
	if err := c.Confirm(t.Context(), id, true); err != nil {
		t.Fatal(err)
	}
	if err := c.Confirm(t.Context(), id, true); !errors.Is(err, ErrNotConfirming) {
		t.Errorf("a second answer: %v", err)
	}
	for u := range c.Updates() { // Serve fails when the client leaves early
		if u.Event.Type == "done" {
			break
		}
	}
}

func TestLateEventsOfAReplacedTask(t *testing.T) {
	for _, event := range []Event{
		{Type: "action"}, {Type: "done"}, {Type: "declined"}, {Type: "confirm_request", ID: 3}, {Type: "stopped", Reason: "superseded"},
	} {
		var s State
		s.sent()
		if s.Apply(event) || s.Phase != Routing {
			t.Errorf("%s of the replaced task moved the new request to phase %v", event.Type, s.Phase)
		}
	}
}

// A follow-up that the gateway does not take leaves the earlier task as it was,
// with a confirmation that it opened meanwhile.
func TestARequestThatDoesNotStart(t *testing.T) {
	confirm := Event{Type: "confirm_request", ID: 3, Action: map[string]any{"action": "click", "element": "Submit"}}
	running, failed := Event{Type: "task", Route: "look"}, Event{Type: "error"}
	for name, tc := range map[string]struct {
		before, during []Event // the follow-up is sent between them
		want           Phase
		ended          string // the event that ended the earlier task
	}{
		"ignored":                    {[]Event{running}, []Event{{Type: "ignored"}}, Running, ""},
		"not routed":                 {[]Event{running}, []Event{failed}, Running, ""},
		"asked meanwhile":            {[]Event{running}, []Event{confirm, {Type: "ignored"}}, Confirming, ""},
		"nothing ran":                {nil, []Event{{Type: "ignored"}}, Idle, ""},
		"finished meanwhile":         {[]Event{running}, []Event{{Type: "done"}, {Type: "ignored"}}, Idle, "done"},
		"broke meanwhile":            {[]Event{running}, []Event{{Type: "error", Terminal: true}, {Type: "ignored"}}, Idle, "error"},
		"failed meanwhile":           {[]Event{running}, []Event{{Type: "error", Terminal: true}}, Routing, ""},
		"both failed":                {[]Event{running}, []Event{{Type: "error", Terminal: true}, {Type: "error", Terminal: true}}, Idle, "error"},
		"ignored by the task itself": {[]Event{running}, []Event{running, {Type: "ignored", Terminal: true}}, Idle, ""},
		"a sound during the task":    {[]Event{running}, []Event{running, {Type: "ignored"}}, Running, ""},
	} {
		var s State
		s.sent()
		for _, e := range tc.before {
			s.Apply(e)
		}
		if tc.before == nil {
			s = State{}
		}
		s.sent()
		var ended bool
		for _, e := range tc.during {
			ended = s.Apply(e)
		}
		if s.Phase != tc.want || ended != (tc.want == Idle) {
			t.Errorf("%s: phase %v, ended %v, want phase %v", name, s.Phase, ended, tc.want)
		}
		if (s.Before == nil) != (tc.ended == "") || s.Before != nil && s.Before.Type != tc.ended {
			t.Errorf("%s: the earlier task ended with %+v, want %q", name, s.Before, tc.ended)
		}
		if s.Phase == Confirming && (s.ConfirmID != 3 || s.ConfirmText != "click Submit") {
			t.Errorf("%s: confirmation %d %q", name, s.ConfirmID, s.ConfirmText)
		}
	}
}

// The gateway turns dictation off for a stop, also for one that was sent before
// the last request, and then says stopped.
func TestAStopThatEndsDictationKeepsTheNewRequest(t *testing.T) {
	s := State{Dictating: true, Phase: Running, stops: 1}
	s.sent()
	for _, e := range []Event{{Type: "dictation"}, {Type: "stopped", Reason: "button"}} {
		if s.Apply(e) || s.Phase != Routing || s.Dictating {
			t.Errorf("%s left phase %v, dictating %v", e.Type, s.Phase, s.Dictating)
		}
	}
}

// A single action that failed sends its action first, then the error.
func TestAFailedSingleActionEndsWithItsError(t *testing.T) {
	var s State
	s.sent()
	s.Apply(Event{Type: "task", Route: "open_app"})
	if s.Apply(Event{Type: "action", Status: "failed"}) || !s.Apply(Event{Type: "error", Terminal: true}) {
		t.Errorf("phase %v, want the error to end the request", s.Phase)
	}
}

func TestDialFollowsNoRedirect(t *testing.T) {
	reached := false
	other := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { reached = true }))
	defer other.Close()
	server := httptest.NewServer(http.RedirectHandler(other.URL, http.StatusTemporaryRedirect))
	defer server.Close()
	if _, err := Dial(t.Context(), "ws"+strings.TrimPrefix(server.URL, "http")); err == nil || reached {
		t.Errorf("error %v, reached the other address: %v", err, reached)
	}
}

func TestDialOnlyThisComputer(t *testing.T) {
	for _, endpoint := range []string{"ws://192.0.2.1:8900/ws", "ws://example.com/ws", "ws://localhost.example.com/ws", "wss://127.0.0.1/ws", "http://127.0.0.1/ws", "127.0.0.1:8900"} {
		_, err := Dial(t.Context(), endpoint)
		if err == nil || !strings.Contains(err.Error(), "not a ws:// address on this computer") {
			t.Errorf("%s: %v, want a refusal before dialing", endpoint, err)
		}
	}
}

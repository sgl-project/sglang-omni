package sglive

import (
	"encoding/json"
	"errors"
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
	case "hello": // Dial sent it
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
		"look":           {"done"},
		"declined":       {"declined"},
		"confirmed":      {"done"},
		"routed":         {"action"},
		"ignored":        {"ignored"},
		"stopped":        {"stopped"},
		"replaced":       {"done"},
		"stop_then_send": {"done"},
		"dictation":      {"dictation", "action", "dictation"},
		"failed":         {"done"},
		"error":          {"error"},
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

func TestDialOnlyThisComputer(t *testing.T) {
	for _, endpoint := range []string{"ws://192.0.2.1:8900/ws", "ws://example.com/ws", "ws://localhost.example.com/ws", "wss://127.0.0.1/ws", "http://127.0.0.1/ws", "127.0.0.1:8900"} {
		_, err := Dial(t.Context(), endpoint)
		if err == nil || !strings.Contains(err.Error(), "not a ws:// address on this computer") {
			t.Errorf("%s: %v, want a refusal before dialing", endpoint, err)
		}
	}
}

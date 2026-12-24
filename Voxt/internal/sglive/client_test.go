package sglive

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/coder/websocket"

	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
)

// step makes the call that sends a recorded message.
func step(t *testing.T, c *Client, turn *Turn, recorded string) {
	t.Helper()
	var m struct {
		Type, Text string
		ID         any
		OK, On     bool
	}
	if err := json.Unmarshal([]byte(recorded), &m); err != nil {
		t.Fatal(err)
	}
	var err error
	switch m.Type {
	case "hello": // Dial sent it, and sglivetest.Serve checked it
	case "text":
		id := rand.Text()
		turn.Sent(id)
		err = c.SendText(t.Context(), id, m.Text)
	case "confirm":
		err = c.Confirm(t.Context(), turn.Ask.ID, m.OK)
	case "question_response":
		id := rand.Text()
		turn.Answered(id)
		err = c.Answer(t.Context(), turn.Ask.ID, id, m.Text)
	case "composing":
		err = c.Composing(t.Context(), m.On)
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
// client sends what the recording has, every request ends once, and the client
// knows what it came to.
func TestRecordedSessions(t *testing.T) {
	recordings, err := filepath.Glob("testdata/*.txt")
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]string{
		"look": "done", "confirmed": "done", "declined": "declined", "routed": "done", "routed_failed": "error internal",
		"ignored": "ignored", "ignored_follow_up": "stopped", "stopped": "stopped", "replaced": "done", "composing": "done",
		"stop_then_send": "done", "failed": "done", "error": "error model", "question": "done", "question_text": "done", "question_replaced": "done",
		"no_change": "done", "dictation": "dictation", "dictation_text": "dictation", "dictation_failed": "error screen",
		"dictation_stopped": "stopped",
	}
	if len(recordings) != len(want) {
		t.Errorf("%d recordings, %d expected ends", len(recordings), len(want))
	}
	for name, want := range want {
		t.Run(name, func(t *testing.T) {
			lines := sglivetest.Lines(t, "testdata/"+name+".txt")
			c, err := Dial(t.Context(), sglivetest.Serve(t, lines))
			if err != nil {
				t.Fatal(err)
			}
			defer c.Close()
			var turn Turn
			sent, ended := 0, 0
			for _, line := range lines[1:] { // Dial took ready
				if line[0] == '>' {
					if strings.Contains(line, `"type":"text"`) || strings.Contains(line, `"request":`) {
						sent++
					}
					step(t, c, &turn, line[2:])
					continue
				}
				e, ok := <-c.Events()
				if !ok {
					t.Fatal(c.Err())
				}
				own := turn.Live(e.Request)
				if turn.Apply(e); e.Type == "ended" && own {
					ended++
				}
			}
			got := "stopped"
			if e := turn.Outcome(); e != nil {
				got = strings.TrimSpace(e.Type + " " + e.Code)
			}
			if !turn.Over() || ended != sent || got != want || turn.Ask != (Ask{}) {
				t.Errorf("%d of %d requests ended, over %v, came to %q with %+v open, want %q", ended, sent, turn.Over(), got, turn.Ask, want)
			}
		})
	}
}

func turnOf(sent int, events ...Event) *Turn {
	var t Turn
	for i := range sent {
		t.Sent(string(rune('a' + i)))
	}
	for _, e := range events {
		t.Apply(e)
	}
	return &t
}

// What a turn of two requests comes to: a runs, and b is sent meanwhile.
func TestTurnWithAFollowUp(t *testing.T) {
	event := func(request, kind string) Event { return Event{Request: request, Type: kind} }
	runs, over := event("a", "task"), event("a", "ended")
	for name, tc := range map[string]struct {
		events []Event
		want   string // "": it goes on
	}{
		"b is ignored":                  {[]Event{runs, event("b", "ignored"), event("b", "ended")}, ""},
		"b vanishes":                    {[]Event{runs, event("b", "ended")}, ""},
		"b is ignored, a finishes":      {[]Event{runs, event("b", "ignored"), event("b", "ended"), event("a", "done"), over}, "done"},
		"a finishes, b is not routed":   {[]Event{runs, event("a", "done"), over, event("b", "error"), event("b", "ended")}, "done"},
		"a breaks, b is ignored":        {[]Event{runs, event("a", "error"), over, event("b", "ignored"), event("b", "ended")}, "error"},
		"b replaces a":                  {[]Event{runs, over, event("b", "task")}, ""},
		"b replaces a and finishes":     {[]Event{runs, over, event("b", "task"), event("b", "done"), event("b", "ended")}, "done"},
		"b ends before a":               {[]Event{runs, event("b", "task"), event("b", "done"), event("b", "ended"), over}, "done"},
		"both stop":                     {[]Event{runs, over, event("b", "ended")}, "stopped"},
		"another client's task":         {[]Event{runs, event("c", "done"), event("c", "ended"), {Type: "done"}}, ""},
		"neither starts":                {[]Event{event("a", "error"), over, event("b", "ignored"), event("b", "ended")}, "ignored"},
		"a sound before a is ignored":   {[]Event{{Type: "ignored"}, runs}, ""},
		"dictated text without a task":  {[]Event{event("b", "ignored"), event("b", "ended"), event("a", "action"), event("a", "done"), over}, "done"},
		"a stop ends dictation as well": {[]Event{event("a", "dictation"), over, {Type: "dictation"}, event("b", "ended")}, "dictation"},
	} {
		turn := turnOf(2, tc.events...)
		got := ""
		if turn.Over() {
			got = "stopped"
			if e := turn.Outcome(); e != nil {
				got = e.Type
			}
		}
		if got != tc.want {
			t.Errorf("%s: %q, want %q", name, got, tc.want)
		}
	}
}

func TestAskClosesWithItsRequest(t *testing.T) {
	question := Event{Request: "a", Type: "assistant_message", Kind: "question", ID: 3, Text: "Which day?"}
	confirm := Event{Request: "a", Type: "confirm_request", ID: 3, Action: map[string]any{"action": "click", "element": "Submit"}}
	if ask := turnOf(1, question).Ask; ask != (Ask{Request: "a", ID: 3, Question: true, Text: "Which day?"}) || ask.Confirms() {
		t.Errorf("question %+v", ask)
	}
	if ask := turnOf(1, confirm).Ask; ask != (Ask{Request: "a", ID: 3, Text: "click Submit"}) || !ask.Confirms() {
		t.Errorf("confirmation %+v", ask)
	}
	for name, tc := range map[string]struct {
		open, then Event
		closes     bool
	}{
		"answered":                 {question, Event{Type: "question_answered", ID: 3}, true},
		"answered by a request":    {question, Event{Request: "b", Type: "question_answered", ID: 3}, true},
		"an earlier one answered":  {question, Event{Type: "question_answered", ID: 2}, false},
		"a question answered":      {confirm, Event{Type: "question_answered", ID: 3}, false},
		"replaced":                 {confirm, Event{Request: "a", Type: "ended"}, true},
		"confirmed elsewhere":      {confirm, Event{Request: "a", Type: "action"}, true},
		"a follow-up is ignored":   {confirm, Event{Request: "b", Type: "ignored"}, false},
		"a follow-up has its end":  {confirm, Event{Request: "b", Type: "ended"}, false},
		"progress is no question":  {confirm, Event{Request: "a", Type: "assistant_message", Kind: "progress"}, false},
		"another client confirmed": {confirm, Event{Type: "action"}, false},
	} {
		if closed := turnOf(2, tc.open, tc.then).Ask == (Ask{}); closed != tc.closes {
			t.Errorf("%s: closed %v, want %v", name, closed, tc.closes)
		}
	}
}

// serveCloses serves connections that get the messages, one connection each, and
// are then closed with code.
func serveCloses(t *testing.T, code websocket.StatusCode, messages ...string) (string, *atomic.Int32) {
	var dialed atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			t.Error(err)
			return
		}
		defer conn.CloseNow()
		if n := int(dialed.Add(1)); n > len(messages) || messages[n-1] == "" {
			_ = conn.Close(code, "") // the client may have left
			return
		} else if err := conn.Write(r.Context(), websocket.MessageText, []byte(messages[n-1])); err != nil {
			t.Error(err)
		}
		_, _, _ = conn.Read(r.Context()) // hello, or the end
	}))
	t.Cleanup(server.Close)
	return "ws" + strings.TrimPrefix(server.URL, "http"), &dialed
}

// The gateway frees its one place on the desktop only after it cleaned up.
func TestDialWaitsForItsPlace(t *testing.T) {
	url, dialed := serveCloses(t, placeTaken, "", `{"type":"ready","screen":"desktop"}`)
	c, err := Dial(t.Context(), url)
	if err != nil || dialed.Load() != 2 {
		t.Fatalf("%d connections: %v", dialed.Load(), err)
	}
	_ = c.Close() // the server ends either way
}

func TestDialGivesUp(t *testing.T) {
	refused, dialed := serveCloses(t, websocket.StatusPolicyViolation)
	if _, err := Dial(t.Context(), refused); err == nil || dialed.Load() != 1 {
		t.Errorf("refused: %d connections, error %v", dialed.Load(), err)
	}
	old, _ := serveCloses(t, websocket.StatusNormalClosure, `{"type":"session_state","connected":true}`)
	if _, err := Dial(t.Context(), old); !errors.Is(err, ErrTooOld) {
		t.Errorf("a gateway that does not say ready: %v", err)
	}
	taken, _ := serveCloses(t, placeTaken)
	if _, err := Dial(t.Context(), taken); !errors.Is(err, ErrInUse) {
		t.Errorf("a gateway with another client: %v", err)
	}
}

func TestDialStopsWaitingWithItsContext(t *testing.T) {
	defer func(wait time.Duration) { placeRetryWait = wait }(placeRetryWait)
	placeRetryWait = time.Minute
	url, _ := serveCloses(t, placeTaken)
	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	start := time.Now()
	if _, err := Dial(ctx, url); !errors.Is(err, context.DeadlineExceeded) || time.Since(start) > 30*time.Second {
		t.Errorf("after %s: %v", time.Since(start), err)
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

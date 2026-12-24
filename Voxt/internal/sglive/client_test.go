package sglive

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/coder/websocket"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
)

// message is a recorded message of the client.
type message struct {
	Type, Text, App string
	ID              any
	OK, On          bool
	CallID          string `json:"call_id"`
	Output          Result
}

// player is the client of a recording, with a hand whose screen comes to what
// the recording has.
type player struct {
	*Client
	turn    Turn
	hand    Hand
	screen  recordedScreen
	replies chan any
}

type recordedScreen struct {
	Screen // no looks
	next   Result
}

func (s *recordedScreen) Watch(context.Context) error { return nil }
func (s *recordedScreen) Front(context.Context)       {}
func (s *recordedScreen) Keyboard(context.Context)    {}
func (s *recordedScreen) Target(context.Context, proto.ScreenTargetParams) proto.ScreenTargetResult {
	return proto.ScreenTargetResult{Target: "t1"}
}
func (s *recordedScreen) Press(context.Context, string) Result { return s.next }

// Type waits until it is cancelled if the recording says that it was. The hand
// has to know why.
func (s *recordedScreen) Type(ctx context.Context, _ string) Result {
	if s.next.Reason == "" {
		return s.next
	}
	<-ctx.Done()
	return Result{Result: Failed}
}

// call passes a call to the hand. rest is what the recording has after it.
func (c *player) call(t *testing.T, e Event, rest []string) {
	t.Helper()
	i := slices.IndexFunc(rest, func(line string) bool {
		return line[0] == '>' && strings.Contains(line, `"call_id":"`+e.CallID+`"`)
	})
	if i < 0 {
		t.Fatalf("the recording has no result of %s", e.CallID)
	}
	var m message
	if err := json.Unmarshal([]byte(rest[i][2:]), &m); err != nil {
		t.Fatal(err)
	}
	c.screen.next = m.Output
	c.hand.Call(e, func(output any) { c.replies <- output })
}

// step makes the call that sends a recorded message.
func (c *player) step(t *testing.T, recorded string) {
	t.Helper()
	var m message
	if err := json.Unmarshal([]byte(recorded), &m); err != nil {
		t.Fatal(err)
	}
	var err error
	switch m.Type {
	case "hello": // Dial sent it, and sglivetest.Serve checked it
	case "text":
		id := rand.Text()
		c.turn.Sent(id)
		c.hand.Begin(id, &c.screen)
		err = c.SendText(t.Context(), id, m.Text, m.App)
	case "confirm":
		err = c.Confirm(t.Context(), c.turn.Ask.ID, m.OK)
	case "question_response":
		id := rand.Text()
		c.turn.Answered(id)
		err = c.Answer(t.Context(), c.turn.Ask.ID, id, m.Text)
	case "composing":
		c.hand.Composing(m.On)
		err = c.Composing(t.Context(), m.On)
	case "stop":
		c.hand.Stop()
		err = c.Stop(t.Context())
	case "call_result":
		err = c.CallResult(t.Context(), m.CallID, <-c.replies)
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
		"calls_dictation":   "done", "calls_user_spoke": "done", "calls_stopped": "stopped", "calls_replaced": "done",
		"calls_unsure": "error screen", "calls_view_changed": "error screen", "calls_key": "done",
	}
	if len(recordings) != len(want) {
		t.Errorf("%d recordings, %d expected ends", len(recordings), len(want))
	}
	for name, want := range want {
		t.Run(name, func(t *testing.T) {
			lines := sglivetest.Lines(t, "testdata/"+name+".txt")
			client, err := Dial(t.Context(), sglivetest.Serve(t, lines), true)
			if err != nil {
				t.Fatal(err)
			}
			defer client.Close()
			c := &player{Client: client, replies: make(chan any)}
			sent, ended := 0, 0
			for i, line := range lines[1:] { // Dial took ready
				if line[0] == '>' {
					if strings.Contains(line, `"type":"text"`) || strings.Contains(line, `"request":`) {
						sent++
					}
					c.step(t, line[2:])
					continue
				}
				e, ok := <-c.Events()
				if !ok {
					t.Fatal(c.Err())
				}
				own := c.turn.Live(e.Request)
				if c.turn.Apply(e); e.Type == "ended" && own {
					ended++
				}
				switch e.Type {
				case "call":
					c.call(t, e, lines[i+2:])
				case "ended":
					c.hand.Ended(e.Request)
				}
			}
			turn, got := &c.turn, "stopped"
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

// A task that broke off goes on with the request that ran, without the words that
// were never part of it.
func TestTurnResumes(t *testing.T) {
	event := func(request, kind string) Event { return Event{Request: request, Type: kind} }
	runs := event("a", "task")
	for name, tc := range map[string]struct {
		events []Event
		want   []string
	}{
		"b answered a question":    {[]Event{runs, event("b", "question_answered"), event("b", "ended")}, []string{"a", "b"}},
		"b was ignored":            {[]Event{runs, event("b", "ignored"), event("b", "ended")}, []string{"a"}},
		"b was not routed":         {[]Event{runs, event("b", "error"), event("b", "ended")}, []string{"a"}},
		"b was not decided":        {[]Event{runs, event("b", "user_text")}, []string{"a", "b"}},
		"a is over, b waits":       {[]Event{runs, event("a", "done"), event("a", "ended"), event("b", "user_text")}, []string{"b"}},
		"a was declined, b waits":  {[]Event{runs, event("a", "declined"), event("b", "user_text")}, []string{"b"}},
		"a is over":                {[]Event{runs, event("a", "done"), event("b", "ignored")}, []string{"a"}},
		"b replaced a":             {[]Event{runs, event("a", "ended"), event("b", "task")}, []string{"b"}},
		"nothing came back":        {nil, []string{"b"}},
		"b was ignored, a waits":   {[]Event{event("b", "ignored"), event("b", "ended")}, []string{"a"}},
		"neither could be started": {[]Event{event("a", "error"), event("b", "error")}, []string{"b"}},
	} {
		turn := turnOf(2, tc.events...)
		if got := turn.Resumes(); !slices.Equal(got, tc.want) {
			t.Errorf("%s: %q, want %q", name, got, tc.want)
		}
	}
	answered := []Event{runs, event("b", "question_answered"), event("a", "done")}
	if got := turnOf(3, append(answered, event("a", "ended"), event("c", "user_text"))...).Resumes(); !slices.Equal(got, []string{"c"}) {
		t.Errorf("a is over with its answer, c waits: %q", got)
	}
	for name, tc := range map[string]struct {
		turn *Turn
		done bool
	}{
		"a is over with its answer": {turnOf(2, answered...), true},
		"c waits":                   {turnOf(3, answered...), false},
		"a runs":                    {turnOf(1, runs), false},
		"b replaced a":              {turnOf(2, runs, event("a", "done"), event("b", "task")), false},
		"only b was done":           {turnOf(2, runs, event("a", "ended"), event("b", "done")), true},
		"b failed":                  {turnOf(2, runs, event("a", "done"), event("b", "task"), event("b", "error")), false},
		"nothing was sent":          {&Turn{}, false},
	} {
		if got := tc.turn.Done(); (got != nil) != tc.done {
			t.Errorf("%s: done %v", name, got)
		}
	}
	if got := new(Turn).Resumes(); got != nil {
		t.Errorf("a turn without requests: %q", got)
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
	c, err := Dial(t.Context(), url, false)
	if err != nil || dialed.Load() != 2 {
		t.Fatalf("%d connections: %v", dialed.Load(), err)
	}
	_ = c.Close() // the server ends either way
}

func TestDialGivesUp(t *testing.T) {
	refused, dialed := serveCloses(t, websocket.StatusPolicyViolation)
	if _, err := Dial(t.Context(), refused, false); err == nil || dialed.Load() != 1 {
		t.Errorf("refused: %d connections, error %v", dialed.Load(), err)
	}
	old, _ := serveCloses(t, websocket.StatusNormalClosure, `{"type":"session_state","connected":true}`)
	if _, err := Dial(t.Context(), old, false); !errors.Is(err, ErrTooOld) {
		t.Errorf("a gateway that does not say ready: %v", err)
	}
	taken, _ := serveCloses(t, placeTaken)
	if _, err := Dial(t.Context(), taken, false); !errors.Is(err, ErrInUse) {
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
	if _, err := Dial(ctx, url, false); !errors.Is(err, context.DeadlineExceeded) || time.Since(start) > 30*time.Second {
		t.Errorf("after %s: %v", time.Since(start), err)
	}
}

func TestDialFollowsNoRedirect(t *testing.T) {
	reached := false
	other := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { reached = true }))
	defer other.Close()
	server := httptest.NewServer(http.RedirectHandler(other.URL, http.StatusTemporaryRedirect))
	defer server.Close()
	if _, err := Dial(t.Context(), "ws"+strings.TrimPrefix(server.URL, "http"), false); err == nil || reached {
		t.Errorf("error %v, reached the other address: %v", err, reached)
	}
}

func TestDialOnlyThisComputer(t *testing.T) {
	for _, endpoint := range []string{"ws://192.0.2.1:8900/ws", "ws://example.com/ws", "ws://localhost.example.com/ws", "wss://127.0.0.1/ws", "http://127.0.0.1/ws", "127.0.0.1:8900"} {
		_, err := Dial(t.Context(), endpoint, false)
		if err == nil || !strings.Contains(err.Error(), "not a ws:// address on this computer") {
			t.Errorf("%s: %v, want a refusal before dialing", endpoint, err)
		}
	}
}

//go:build !windows

package harness

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

func TestReportedUsage(t *testing.T) {
	s := New(Config{ID: "main", PriorTokens: 100})
	send := func(agent, identity string, count int) {
		data := fmt.Sprintf(`{"sessionId":%q,"event":{"type":"assistant/message",%s"data":{"usage":{"totalTokens":%d,"cacheRead":9},"message":{"content":"same"}}}}`, agent, identity, count)
		s.handle(nil, incoming{Method: "session.event", Params: json.RawMessage(data)})
	}
	for range 2 {
		send("main", `"eventId":"1",`, 10)
		send("child", `"eventId":"1",`, 10)
		send("main", "", 10)
	}
	send("main", "", -10)
	send("", "", 5)
	for range 2 {
		s.handle(nil, incoming{Method: "session.event", Params: json.RawMessage(`{"sessionId":"child","event":{"type":"assistant/message","data":{"message":{"id":"1","content":""},"usage":{"totalTokens":4}}}}`)})
	}
	now := s.Snapshot()
	if len(now.Agents) != 1 || now.Agents[0] != "child" {
		t.Fatalf("unexpected subagents: %v", now.Agents)
	}
	if now.Tokens != 149 || now.TurnTokens != 49 || now.TurnAgentTokens != 14 || len(now.Said) != 4 {
		t.Fatalf("%+v", now)
	}
}

func TestRetryEventKeepsHistoryInPlace(t *testing.T) {
	s := New(Config{ID: "main"})
	s.snap.State = Working
	s.snap.Steps = make([]Step, 100)
	s.snap.Said = make([]Said, 100)
	e := event{SessionID: "child"}
	e.Event.Type = "llm/retry"
	s.take(e) // Register the child before measuring subsequent events.
	if allocs := testing.AllocsPerRun(100, func() { s.take(e) }); allocs != 0 {
		t.Fatalf("retry allocated %v times per event", allocs)
	}
	now := s.Snapshot()
	if !now.Retrying || len(now.Agents) != 1 || len(now.Steps) != 100 || len(now.Said) != 100 {
		t.Fatal("retry changed the session history or lost the retry flag")
	}
}

func TestRepeatedBrowserReadStopsTurn(t *testing.T) {
	s := fake(t)
	say(t, s, "work")
	now := until(t, s, "working", working)
	s.do(func() {
		for i := range 3 {
			var e event
			e.SessionID = now.ID
			e.Event.Type = "tool/call"
			e.Event.Data.CallID = fmt.Sprint(i)
			e.Event.Data.Name = "voxt_browser"
			e.Event.Data.Arguments = fmt.Sprintf(`{"url":"https://example.invalid","action":"read","description":"Read %d"}`, i)
			s.take(e)
			e.Event.Type = "tool/result"
			e.Event.Data.Message.ToolCallID = e.Event.Data.CallID
			e.Event.Data.Message.Content = content(strings.Repeat("x", 1<<20))
			s.take(e)
			s.take(e)
		}
	})
	stopped := until(t, s, "stopped", rested)
	if stopped.State != Stopped || stopped.Reason != ReasonRepeated || len(stopped.Steps) != 4 {
		t.Fatalf("%+v", stopped)
	}
	say(t, s, "hello")
	next := until(t, s, "continued", rested)
	if next.State != Waiting || next.Reason != "" || next.TurnTokens != 10 || next.Tokens != 20 {
		t.Fatalf("%+v", next)
	}
}

func TestReadCycles(t *testing.T) {
	s := New(Config{})
	read := Step{sessionID: "main", Tool: "voxt_browser", Input: `{"action":"read","url":"https://example.invalid"}`}
	child := read
	child.sessionID = "child"
	for _, result := range []string{"A", "A", "B", "B"} {
		if s.repeatedRead(read, result) || s.repeatedRead(child, result) {
			t.Fatal("independent agents or changing results")
		}
	}
	click := read
	click.Input = `{"action":"click","url":"https://example.invalid"}`
	for range 6 {
		if s.repeatedRead(click, "ok") {
			t.Fatal("successful interaction")
		}
	}
	click.Failed = true
	for i := range 6 {
		if s.repeatedRead(click, []string{"missing", "changed"}[i%2]) != (i == 5) {
			t.Fatal(i)
		}
	}
}

func TestReadInteractionLoop(t *testing.T) {
	for _, changed := range []bool{false, true} {
		s := New(Config{})
		for i := range 3 {
			step := Step{sessionID: "main", Tool: "voxt_computer", Input: `{"action":"read","app":"sample"}`}
			if s.repeatedRead(step, "same tree") {
				t.Fatal("stopped before the third pair")
			}
			target := 1
			if changed {
				target = i + 1
			}
			step.Input = fmt.Sprintf(`{"action":"invoke","app":"sample","element":"%d"}`, target)
			if s.repeatedRead(step, "ok") != (i == 2 && !changed) {
				t.Fatalf("changed=%v pair=%d", changed, i)
			}
		}
	}
}

func TestTurnBudget(t *testing.T) {
	for _, mode := range []string{"reported", "reserve", "unmetered"} {
		t.Run(mode, func(t *testing.T) {
			s := fake(t, func(c *Config) { c.PriorTokens = 1_300_000 })
			say(t, s, "work")
			start := until(t, s, "working", working)
			if start.TurnTokens != 10 || start.Tokens != 1_300_010 || start.State != Working {
				t.Fatalf("prior usage affected this request: %+v", start)
			}
			charge := 0
			s.wait(func() {
				var e event
				e.SessionID = "child"
				e.Event.Type = "assistant/message"
				switch mode {
				case "reported":
					charge = turnTokenBudget - start.TurnTokens
					e.Event.Data.Usage.TotalTokens = charge
					s.take(e)
				case "reserve":
					charge = turnTokenBudget / 2
					e.Event.Data.Usage.TotalTokens = charge
					s.take(e)
					if s.Snapshot().State != Working {
						t.Error("stopped before a tool was requested")
					}
					e.Event.Type = "tool/call"
					e.Event.Data.Name = "voxt_browser"
					s.take(e)
				case "unmetered":
					for range maxUnmeteredResponses - 1 {
						s.take(e)
					}
					if s.Snapshot().State != Working {
						t.Error("stopped early on unmetered responses")
					}
					s.take(e)
				}
			})
			end := until(t, s, "stopped for budget", rested)
			if end.State != Stopped || end.Reason != ReasonBudget || end.TurnAgentTokens != charge || end.TurnTokens != charge+10 || end.Tokens != start.Tokens+charge || len(end.Steps) != len(start.Steps) {
				t.Fatalf("budget: %+v", end)
			}
			say(t, s, "hello")
			next := until(t, s, "continued", rested)
			if next.State != Waiting || next.Reason != "" || next.TurnTokens != 10 || next.TurnAgentTokens != 0 || next.Tokens != end.Tokens+10 {
				t.Fatalf("resume: %+v", next)
			}
		})
	}
}

func TestUnchangedBrowserSnapshot(t *testing.T) {
	s := New(Config{})
	read := Step{sessionID: "main", Tool: "voxt_browser", Input: `{"action":"read","url":"https://example.invalid"}`}
	for i, result := range []string{"first", "Page unchanged. Use the previous snapshot or stop.", "Page unchanged. Use the previous snapshot or stop."} {
		if s.repeatedRead(read, result) != (i == 2) {
			t.Fatal(i)
		}
	}
}

func TestRefusedBrowserRetries(t *testing.T) {
	s := New(Config{})
	for i, step := range []Step{
		{Tool: "voxt_browser", Denied: true, Failed: true, Input: `{"action":"open","url":"https://example.invalid/1"}`},
		{Tool: "voxt_computer", Failed: true, Input: `{"action":"read","app":"org.example.MockNotes"}`},
		{Tool: "voxt_browser", Failed: true, Input: `{"action":"open","url":"https://example.invalid/2"}`},
	} {
		if s.repeatedRead(step, "not available") != (i == 2) {
			t.Fatal(i)
		}
	}
}

func TestInspectRetries(t *testing.T) {
	s := New(Config{})
	step := Step{sessionID: "main", Tool: "cordis_inspect", Failed: true}
	for i := range 6 {
		step.Input = fmt.Sprintf(`{"name":"guess%d"}`, i)
		step.Failed = i != 2
		child := step
		child.sessionID = "child"
		child.Failed = !step.Failed
		if s.repeatedRead(child, "other agent") {
			t.Fatal("combined independent agents")
		}
		if s.repeatedRead(step, fmt.Sprintf("result %d", i)) != (i == 5) {
			t.Fatalf("unexpected stop decision at step %d", i)
		}
	}
}

func TestBrowserReadVariants(t *testing.T) {
	for _, period := range []int{1, 2, 3, 4, 8} {
		s := New(Config{})
		for i := range 3 * period {
			step := Step{sessionID: "main", Tool: "voxt_browser", Input: fmt.Sprintf(`{"action":"read","url":"https://example.org/%d?x=%d#item-%d","value":%d}`, i%period, i, i, i)}
			if s.repeatedRead(step, fmt.Sprint(i%period)) != (i == 3*period-1) {
				t.Fatalf("period %d, read %d", period, i)
			}
			if s.repeatedRead(Step{sessionID: "main", Tool: "read"}, "another tool") {
				t.Fatal("stopped on other tool")
			}
		}
	}
	s := New(Config{})
	for i := range 12 {
		step := Step{Tool: "voxt_browser", Input: fmt.Sprintf(`{"action":"read","url":"https://example.org/?page=%d"}`, i)}
		if s.repeatedRead(step, fmt.Sprintf("page %d", i)) {
			t.Fatal("stopped on new page content")
		}
	}
}

func TestTaskProgressIsNotFinal(t *testing.T) {
	for _, next := range []string{"tool/call", "turn/start", "user/message"} {
		s := New(Config{ID: "main"})
		s.snap.State = Working
		s.heard("I will check", "main", 10)
		var e event
		e.SessionID = "main"
		e.Event.Type = next
		e.Event.Data.Name = "read"
		s.take(e)
		s.rest(Waiting, "", nil)
		if got := s.Snapshot(); got.Result != "" || len(got.Said) != 1 {
			t.Errorf("progress became final after %s: %+v", next, got)
		}
	}
}

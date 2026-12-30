//go:build !windows

package harness

import (
	"strings"
	"testing"
)

func TestInvalidQuestionsAreCancelled(t *testing.T) {
	for _, body := range []string{
		"{", "{}", `{"questions":[]}`, `{"questions":[{"id":"q","question":" "}]}`,
		`{"questions":[{"id":"q","question":"City?"},{"id":"q","question":"Date?"}]}`,
	} {
		var w strings.Builder
		p := &process{conn: newConn(&w)}
		s := New(Config{})
		s.snap.State = Working
		s.askQuestions(p, incoming{ID: []byte("1"), Params: []byte(body)})
		if len(s.Snapshot().Asks) != 0 || !strings.Contains(w.String(), `"cancelled":true`) {
			t.Fatalf("invalid question %s left pending: %s", body, w.String())
		}
	}
}

// A click can be queued behind a slow worker when Stop or Close wins.
func TestQueuedAnswerAtStop(t *testing.T) {
	for _, action := range []string{"send", "stop", "close"} {
		t.Run(action, func(t *testing.T) {
			f := newFactsSession(t, Config{})
			s, w, p := f.s, &f.out, f.s.p
			if action != "send" {
				s.p = nil // no process to stop
			}
			s.ask(Ask{Questions: []Question{{ID: "city", Text: "Where?"}}},
				asked{p: p, rpc: []byte("1"), request: "q"})
			gate := make(chan struct{})
			s.do(func() { <-gate })
			var receipts []bool
			err := s.ForwardAnswer(s.Snapshot().Asks[0].ID, map[string]string{"city": "Paris"},
				func(ok bool) { receipts = append(receipts, ok) })
			if err != nil {
				close(gate)
				t.Fatal(err)
			}
			switch action {
			case "stop":
				s.Stop()
			case "close":
				s.beginClose()
			}
			close(gate)
			s.wait(func() {})
			want := action == "send"
			if len(receipts) != 1 || receipts[0] != want || strings.Contains(w.String(), "Paris") != want || (len(f.said("more")) == 1) != want {
				t.Fatalf("receipt %v, SDK got %q", receipts, w.String())
			}
		})
	}
}

// Words that the plugin did not take must not reach the model, and the user
// must not lose the question.
func TestUndeliveredAnswerAsksAgain(t *testing.T) {
	f := newFactsSession(t, Config{})
	f.refuse = "more"
	f.s.ask(Ask{Questions: []Question{{ID: "city", Text: "Where?"}}}, asked{p: f.s.p, rpc: []byte("1"), request: "q"})
	ask := f.s.Snapshot().Asks[0].ID
	for _, delivered := range []bool{false, true} {
		var receipts []bool
		if err := f.s.ForwardAnswer(ask, map[string]string{"city": "Paris"}, func(ok bool) { receipts = append(receipts, ok) }); err != nil {
			t.Fatal(err)
		}
		f.wait()
		now := f.s.Snapshot()
		if len(receipts) != 1 || receipts[0] != delivered || (now.State == Working) != delivered || (len(now.Asks) == 0) != delivered || strings.Contains(f.out.String(), "Paris") != delivered || !delivered && f.out.Len() > 0 {
			t.Fatalf("delivered %t: %v %s %+v %s", delivered, receipts, now.State, now.Asks, f.out.String())
		}
		f.mu.Lock()
		f.refuse = ""
		f.mu.Unlock()
	}
}

package main

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// Test the local control plane separately from messages coming from voice.
func TestReviewRequiresReadbackAndLocalApproval(t *testing.T) {
	for _, action := range []string{"allow", "deny"} {
		t.Run(action, func(t *testing.T) {
			s := newServer(t)
			s.tasks.mu.Lock()
			s.tasks.cfg.Approve = true
			s.tasks.mu.Unlock()
			handler := s.tasks.page()
			post := func(path, key string, want int) {
				t.Helper()
				r := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:8801/tasks/"+path, nil)
				r.Header.Set("X-Task-Action", key)
				w := httptest.NewRecorder()
				handler.ServeHTTP(w, r)
				if w.Code != want {
					t.Fatalf("%s: HTTP %d, want %d", path, w.Code, want)
				}
			}
			s.start("t1", "permit")
			if n := s.next("review"); n.Text != "permit" {
				t.Fatalf("read back model paraphrase %q", n.Text)
			}
			first := s.listed().Review
			post("t1/decide/start", first.Key, 409)
			s.send(order{ID: "t1", Type: "readback", Mid: "read"})
			s.next("got")
			s.send(order{ID: "t1", Type: "allow", Mid: "fake"})
			s.next("got")
			if r := s.listed().Review; r == nil || !r.Ready {
				t.Fatal("voice granted permission")
			}
			post("t1/decide/start", "", 409)
			if action == "allow" {
				_ = s.conn.CloseNow()
				s.conn = <-s.conns
				s.next("review_mode")
				post("t1/decide/start", first.Key, 409)
				first = s.listed().Review
			}
			post("t1/decide/start", first.Key, 204)
			post("t1/decide/start", first.Key, 409)
			s.next("accepted")
			var decision *review
			for decision == nil {
				state, changed := s.tasks.state()
				decision = state.(map[string]any)["tasks"].([]shown)[0].Review
				if decision == nil {
					select {
					case <-changed:
					case <-time.After(5 * time.Second):
						t.Fatal("approval not shown")
					}
				}
			}
			if decision.Tool == "" || !strings.Contains(decision.Prompt, "make it") {
				t.Fatalf("missing details: %+v", decision)
			}
			post("t1/decide/allow", first.Key, 409)
			post("t2/decide/allow", decision.Key, 409)
			_ = s.conn.CloseNow()
			s.conn = <-s.conns
			s.next("review_mode")
			post("t1/decide/"+action, decision.Key, 409)
			decision = s.listed().Review
			post("t1/decide/"+action, decision.Key, 204)
			post("t1/decide/"+action, decision.Key, 409)
			if n := s.next("end"); n.Text != map[string]string{"allow": "allowed-once", "deny": "rejected"}[action] {
				t.Fatalf("wrong decision: %+v", n)
			}
		})
	}
}

func TestReviewParallelTasksStopIndependently(t *testing.T) {
	s := newServer(t)
	s.tasks.mu.Lock()
	s.tasks.cfg.Approve = true
	s.tasks.mu.Unlock()
	for _, id := range []string{"a", "b"} {
		s.tasks.take(order{Type: "start", ID: id, Conversation: id, Task: "work"})
		s.tasks.take(order{Type: "readback", ID: id})
		if !s.tasks.decide(id, s.listed().Review.Key, "start") {
			t.Fatal("no start")
		}
		s.works()
		if !s.tasks.selectTask(id, "detach") || s.next("detach").ID != id {
			t.Fatal("could not switch")
		}
		s.tasks.take(order{Type: "detach", ID: id})
	}
	if !s.tasks.selectTask("a", "focus") || s.next("focus").ID != "a" {
		t.Fatal("could not select first task")
	}
	s.tasks.take(order{Type: "focus", ID: "a"})
	s.tasks.stop("b")
	if n := s.next("end"); n.ID != "b" || n.State != "stopped" {
		t.Fatalf("wrong stop: %+v", n)
	}
	s.send(order{ID: "a", Type: "say", Text: "continue"})
	if n := s.next("end"); n.ID != "a" || n.Text != "did: continue" {
		t.Fatalf("lost first task: %+v", n)
	}
	s.start("c", "work")
	s.next("review")
	key := s.listed().Review.Key
	s.tasks.stop("c")
	if s.next("end").State != "stopped" || s.tasks.decide("c", key, "start") {
		t.Fatal("stopped draft was accepted")
	}
}

func TestReviewListener(t *testing.T) {
	for address, want := range map[string]bool{
		"127.0.0.1:8801": true, "localhost:0": true,
		"0.0.0.0:8801": false, ":8801": false, "localhost.example:8801": false,
	} {
		if localReviewAddress(address) != want {
			t.Errorf("unexpected review listener policy for %q", address)
		}
	}
}

func TestReviewStartCannotRunOnUnattendedBridge(t *testing.T) {
	s := newServer(t)
	s.send(order{Type: "start_review", ID: "t1", Conversation: "c", Task: "work"})
	if n := s.next("end"); n.State != "failed" || !strings.Contains(n.Text, "-review") {
		t.Fatalf("expected instructions to restore approval mode, got %+v", n)
	}
	s.tasks.mu.Lock()
	defer s.tasks.mu.Unlock()
	if len(s.tasks.talks) != 0 {
		t.Fatal("created a session without approval mode")
	}
}

func TestLateReadbackCutRequiresFreshReview(t *testing.T) {
	s := newServer(t)
	s.tasks.mu.Lock()
	s.tasks.cfg.Approve = true
	s.tasks.mu.Unlock()
	s.start("t1", "work")
	s.next("review")
	s.tasks.take(order{Type: "readback", ID: "t1", Mid: "first"})
	first := s.listed().Review
	if !first.Ready {
		t.Fatal("no readback")
	}
	s.tasks.take(order{Type: "readback_cut", ID: "t1", Mid: "cut"})
	after := s.listed().Review
	if after.Ready || first.Key == after.Key || after.Prompt != first.Prompt {
		t.Fatal("cut left stale review active")
	}
	if s.tasks.decide("t1", first.Key, "start") || s.tasks.decide("t1", after.Key, "start") {
		t.Fatal("started before repeat")
	}
	if !s.tasks.decide("t1", after.Key, "repeat") {
		t.Fatal("repeat unavailable")
	}
	s.next("review")
	s.tasks.take(order{Type: "readback", ID: "t1", Mid: "again"})
	s.tasks.take(order{Type: "readback_cut", ID: "t1", Mid: "cut"})
	if s.tasks.decide("t1", first.Key, "start") || !s.tasks.decide("t1", after.Key, "start") {
		t.Fatal("repeat did not replace first review")
	}
	s.next("accepted")
	s.tasks.take(order{Type: "readback_cut", ID: "t1", Mid: "late"})
	if s.listed().Review != nil {
		t.Fatal("late cut reopened accepted review")
	}
}

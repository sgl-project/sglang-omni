package main

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

func TestShutdownInvalidatesReadback(t *testing.T) {
	tasks := newTasks(harness.Config{Approve: true})
	tasks.take(order{Type: "start_review", Conversation: "c", ID: "a", Task: "work"})
	tasks.take(order{Type: "readback", ID: "a"})
	key := tasks.all["a"].Review.Key
	tasks.close()
	if tasks.decide("a", key, "start") {
		t.Error("accepted a pending Start after bridge shutdown")
	}
	tasks.take(order{Type: "start_review", Conversation: "d", ID: "b", Task: "work"})
	if tasks.all["b"] != nil {
		t.Error("accepted a new task during shutdown")
	}
}

func TestShutdownDropsQueuedStart(t *testing.T) {
	tasks := newTasks(harness.Config{Approve: true})
	// Reproduce a terminal snapshot that the bridge has not consumed yet.
	talk := &talk{dsh: harness.New(tasks.cfg), over: make(chan struct{})}
	tasks.talks["c"] = talk
	talk.now = &task{talk: talk, shown: shown{ID: "old"}}
	tasks.all["old"] = talk.now
	tasks.take(order{Type: "start_review", Conversation: "c", ID: "next", Task: "work"})
	if len(talk.next) != 1 {
		t.Fatal("did not queue the next turn")
	}
	tasks.close()
	if len(talk.next) != 0 {
		t.Error("next task still scheduled after shutdown")
	}
}

func TestIdleCheckDoesNotDiscardReusedSession(t *testing.T) {
	tasks := newTasks(harness.Config{Approve: true})
	defer tasks.close()
	tasks.take(order{Type: "start_review", Conversation: "c", ID: "a", Task: "work"})
	tasks.stop("a")
	old := tasks.talks["c"]
	turn := old.turn
	tasks.take(order{Type: "start_review", Conversation: "c", ID: "b", Task: "next"})
	tasks.stop("b")
	tasks.retire("c", old, turn)
	if tasks.talks["c"] != old {
		t.Fatal("stale check discarded the next turn")
	}
	tasks.retire("c", old, old.turn)
	if tasks.talks["c"] != nil {
		t.Fatal("idle session retained")
	}
}

func TestReceiptsFollowTaskLifetime(t *testing.T) {
	tasks := newTasks(harness.Config{Approve: true})
	defer tasks.close()
	tasks.take(order{Type: "start_review", Conversation: "c", ID: "a", Task: "work"})
	tasks.take(order{Type: "say", ID: "a", Mid: "early", Text: "not started"})
	tasks.stop("a")
	tasks.take(order{Type: "ack", ID: "a"})
	tasks.mu.Lock()
	taken, ok := tasks.all["a"].got["early"]
	tasks.all["a"].acked = time.Now().Add(-2 * time.Minute)
	tasks.mu.Unlock()
	if !ok || taken {
		t.Fatal("lost negative receipt before expiry")
	}
	tasks.take(order{Type: "start_review", Conversation: "c", ID: "b", Task: "new"})
	if tasks.all["a"] != nil || len(tasks.all["b"].got) != 0 {
		t.Fatal("expired receipts retained")
	}
}

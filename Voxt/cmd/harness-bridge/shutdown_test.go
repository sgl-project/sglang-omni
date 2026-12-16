package main

import (
	"testing"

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

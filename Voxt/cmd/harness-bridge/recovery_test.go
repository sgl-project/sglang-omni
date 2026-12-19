package main

import (
	"crypto/rand"
	"crypto/sha256"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness/fakedsh"
)

func TestReviewedBridgeRestart(t *testing.T) {
	cfg := harness.Config{Approve: true, Home: t.TempDir(), Dir: t.TempDir(), Command: []string{os.Args[0]}, Env: []string{fakedsh.Env + "=1"}}
	original := newTasks(cfg)
	item := &task{shown: shown{ID: "old", Title: "private words"}, talk: &talk{key: sha256.Sum256([]byte("original")), given: 4}}
	id := "voxt-" + rand.Text()
	snap := harness.Snapshot{State: harness.Working, ID: id, Todos: []harness.Todo{{Text: "private words", Status: "completed"}, {Status: "pending"}}}
	original.checkpoint(item, snap)
	data, err := os.ReadFile(original.checkpointPath("old"))
	if err != nil || strings.Contains(string(data), "private words") {
		t.Fatal("missing or unsafe record", err)
	}
	other := cfg
	other.Dir = t.TempDir()
	if newTasks(other).interrupted("old") {
		t.Fatal("changed work folder accepted")
	}
	other = cfg
	other.Approve = false
	if newTasks(other).interrupted("old") {
		t.Fatal("unattended recovery")
	}
	next := newTasks(cfg)
	defer next.close()
	out := make(chan news, 10)
	next.setLink(out)
	<-out
	for _, kind := range []string{"start_review", "running"} {
		next.take(order{Type: kind, ID: "old", Conversation: "original", Task: "never repeat"})
		if msg := <-out; msg.Type != "end" || msg.State != "incomplete" || !strings.Contains(msg.Text, "2 步已完成 1 步") || len(next.talks) != 0 {
			t.Fatalf("unexpected replay: %+v", msg)
		}
	}
	for _, conv := range []string{"unrelated", "original"} {
		next.take(order{Type: "start_review", Conversation: conv, Task: "continue", ID: conv})
		msg := <-out
		talk := next.talks[conv]
		if msg.Type != "review" || talk.dsh.Snapshot().State != harness.Waiting || talk.now.Review.Ready {
			t.Fatal("resumed without a new decision")
		}
		if (talk.dsh.Snapshot().ID == id) != (conv == "original") {
			t.Fatal("restored to wrong conversation")
		}
		if conv == "original" {
			if next.decide(conv, talk.now.Review.Key, "start") {
				t.Fatal("resume skipped readback")
			}
			if talk.given != 4 || !strings.Contains(talk.now.Review.Prompt, "原会话") {
				t.Fatal("missing progress warning")
			}
			next.take(order{ID: conv, Type: "readback"})
			if !next.decide(conv, talk.now.Review.Key, "start") {
				t.Fatal("could not resume")
			}
			if msg := <-out; msg.Type != "accepted" {
				t.Fatal(msg)
			}
			if msg := <-out; msg.Type != "end" || msg.Text != "did: continue" {
				t.Fatal(msg)
			}
			if _, err := os.Stat(next.checkpointPath("old")); !os.IsNotExist(err) {
				t.Fatal("stale recovery record")
			}
		}
	}
}

func TestShutdownPreservesPendingApprovalSession(t *testing.T) {
	cfg := harness.Config{Approve: true, Home: t.TempDir(), Dir: t.TempDir(), Command: []string{os.Args[0]}, Env: []string{fakedsh.Env + "=1"}}
	bridge := newTasks(cfg)
	out := make(chan news, 16)
	bridge.setLink(out)
	bridge.take(order{Type: "start_review", ID: "a", Conversation: "c", Task: "permit"})
	bridge.take(order{Type: "readback", ID: "a"})
	key := bridge.all["a"].Review.Key
	if !bridge.decide("a", key, "start") {
		t.Fatal("fresh start failed")
	}
	var pending *review
	for pending == nil {
		state, changed := bridge.state()
		pending = state.(map[string]any)["tasks"].([]shown)[0].Review
		if pending == nil {
			select {
			case <-changed:
			case <-time.After(10 * time.Second):
				t.Fatal("missing permission")
			}
		}
	}
	bridge.close()
	next := newTasks(cfg)
	if !next.interrupted("a") {
		t.Fatal("shutdown lost active checkpoint")
	}
	if next.decide("a", pending.Key, "allow") {
		t.Fatal("accepted a permission from before the restart")
	}
	next.take(order{Type: "ack", ID: "a"})
	after := newTasks(cfg)
	recovered := after.recovery(sha256.Sum256([]byte("c")))
	if recovered.Session == "" || recovered.Session != bridge.talks["c"].dsh.Snapshot().ID {
		t.Fatal("lost session between restarts")
	}
}

func TestTerminalReplayAfterRestart(t *testing.T) {
	cfg := harness.Config{Approve: true, Home: t.TempDir(), Dir: t.TempDir()}
	for _, state := range []string{"waiting", "stopped", "failed", "incomplete", "refused"} {
		initial := newTasks(cfg)
		item := &task{shown: shown{ID: state}, talk: &talk{}, started: time.Now()}
		initial.finish(item, state, "private words", "private result", nil)
		path := initial.checkpointPath(state)
		data, err := os.ReadFile(path)
		if err != nil || strings.Contains(string(data), "private") {
			t.Fatal("missing or unsafe terminal record")
		}
		next := newTasks(cfg)
		out := make(chan news, 4)
		next.setLink(out)
		<-out
		for _, kind := range []string{"start_review", "running"} {
			next.take(order{Type: kind, ID: state, Conversation: "c", Task: "do not repeat"})
			if msg := <-out; msg.Type != "end" || msg.State != state || len(next.talks) != 0 {
				t.Fatal("terminal state changed or task reissued")
			}
		}
		next.take(order{Type: "ack", ID: state})
		if _, err := os.Stat(path); !os.IsNotExist(err) {
			t.Fatal("ack did not clear the terminal record")
		}
	}
}

func TestReviewedBridgeShutdownKeepsTheRecord(t *testing.T) {
	cfg := harness.Config{Approve: true, Home: t.TempDir(), Dir: t.TempDir(), Command: []string{os.Args[0]}, Env: []string{fakedsh.Env + "=1"}}
	original := newTasks(cfg)
	defer original.close()
	out := make(chan news, 10)
	original.setLink(out)
	original.take(order{Type: "start", ID: "old", Conversation: "original", Task: "work"})
	original.take(order{Type: "readback", ID: "old"})
	state, _ := original.state()
	if !original.decide("old", state.(map[string]any)["tasks"].([]shown)[0].Review.Key, "start") {
		t.Fatal("no start")
	}
	deadline := time.After(10 * time.Second)
	for working := false; !working; {
		select {
		case msg := <-out:
			working = msg.Type == "progress"
		case <-deadline:
			t.Fatal("no progress before shutdown")
		}
	}
	// A hard exit skips close. The record must already be on disk.
	if !newTasks(cfg).interrupted("old") {
		t.Fatal("no record while the task is running")
	}
	original.close()
	// Shutdown detaches the old connection. Only the new bridge reports recovery.
	next := newTasks(cfg)
	defer next.close()
	out = make(chan news, 10)
	next.setLink(out)
	<-out
	next.take(order{Type: "running", ID: "old", Conversation: "original", Task: "work"})
	if msg := <-out; msg.Type != "end" || msg.State != "incomplete" {
		t.Fatalf("record lost at shutdown: %+v", msg)
	}
}

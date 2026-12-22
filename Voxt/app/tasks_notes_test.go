package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

func TestTaskShareNote(t *testing.T) {
	a := &app{}
	const body = "周五三点\nfile:///tmp/test.txt\n$(echo hello)"
	item := &taskItem{id: "demo", snap: harness.Snapshot{State: harness.Waiting, Result: body}}
	a.tasks.items = []*taskItem{item}
	var calls int
	present := func(text string) bool {
		calls++
		if text != body {
			t.Fatalf("shared %q", text)
		}
		return calls == 1
	}
	var queued func()
	a.postQueue = func(f func()) { queued = f }
	share := func() { a.presentTaskNote("demo", body, present) }
	share()
	item.snap.Result = "different"
	queued()
	item.snap.Result = body
	item.snap.State = harness.Working
	share()
	queued()
	if calls != 0 {
		t.Fatal("shared stale or incomplete result")
	}
	item.snap.State = harness.Waiting
	share()
	queued()
	if calls != 1 || len(a.toasts) != 0 {
		t.Fatal("did not present once or claimed a save")
	}
	share()
	queued()
	if calls != 2 || len(a.toasts) != 1 {
		t.Fatal("missing fallback when Notes unavailable")
	}
}

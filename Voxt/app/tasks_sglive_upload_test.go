package main

import (
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
)

// The card says that a screenshot is being sent: while any is on its way, long
// enough to be seen, and no longer after the connection broke.
func TestSGLiveSaysThatItSendsTheScreen(t *testing.T) {
	begin := []string{`< {"type": "ready", "screen": "desktop"}`, `> {"pid":1,"type":"hello"}`,
		`> {"id":"r1","text":"look here","type":"text"}`, `< {"request": "r1", "type": "task", "route": "look"}`}
	start, end := `< {"type": "screen_upload", "id": 1, "state": "start"}`, `< {"type": "screen_upload", "id": 1, "state": "end"}`
	other := `< {"type": "screen_upload", "id": 2, "state": "start"}`
	done := []string{`< {"request": "r1", "type": "done", "status": "completed", "answer": "Over."}`, `< {"type": "ended", "request": "r1"}`}
	for _, c := range []struct {
		name  string
		lines []string
		stays bool
		state harness.State
	}{
		{"none is sent", done, false, harness.Waiting},
		{"it takes a moment", append([]string{start, end}, done...), false, harness.Waiting},
		{"another is on its way", append([]string{start, other, end}, done...), true, harness.Waiting},
		{"the gateway is gone", []string{start, sglivetest.Broken}, false, harness.Failed},
	} {
		t.Run(c.name, func(t *testing.T) {
			a, item := speakToSGLive(t, sglivetest.Serve(t, slices.Concat(begin, c.lines)), "look here")
			a.pump("the end", func() bool { return !item.snap.State.Busy() })
			if item.snap.State != c.state {
				t.Fatalf("state %s, %v", item.snap.State, item.snap.Err)
			}
			if got, want := sgliveCard(a, item).Sends, c.name != "none is sent"; got != want {
				t.Fatalf("right after it, the card says so: %v, want %v", got, want)
			}
			later := false
			time.AfterFunc(sgliveUploadShown, func() { a.post(func() { later = true }) })
			a.pump("a second later", func() bool { return later })
			if got := sgliveCard(a, item).Sends; got != c.stays {
				t.Fatalf("later, the card says so: %v, want %v", got, c.stays)
			}
		})
	}
}

// The card is drawn again when the mark goes, though nothing else changes then.
func TestSGLiveUploadMarkGoes(t *testing.T) {
	link := &sgliveLink{}
	run := &sgliveRun{link: link, changes: make(chan struct{}, 1)}
	link.run = run
	link.mu.Lock()
	link.upload(sglive.Event{Type: "screen_upload", ID: 1, State: "start"})
	link.upload(sglive.Event{Type: "screen_upload", ID: 1, State: "end"})
	link.mu.Unlock()
	<-run.Changes()
	if !link.sends(run) || link.sends(&sgliveRun{link: link}) {
		t.Fatal("the mark is not on the card of the task that spoke last, or not only there")
	}
	select {
	case <-run.Changes():
	case <-time.After(5 * sgliveUploadShown):
		t.Fatal("the card is not drawn again")
	}
	if link.sends(run) {
		t.Fatal("the mark stays")
	}
}

// The mark is on the open card and on the capsule it folds into.
func TestSGLiveUploadMarkShows(t *testing.T) {
	const mark = "Sending the screen"
	r := newPanelRig(t)
	item := r.begin("Find the cheapest flight to Lisbon")
	r.change(item, func(s *harness.Snapshot) { s.State = harness.Working })
	for _, open := range []bool{false, true} {
		if open {
			r.a.panelShowTask(item.id)
		}
		for _, sends := range []bool{false, true} {
			r.a.sgliveSends = func(run taskRun) bool { return sends && run == item.run }
			frames(r.tt)
			_, icon := r.tt.Find(mark)
			if got := icon || strings.Contains(strings.Join(r.tt.Texts(), "\n"), mark); got != sends || r.view().Open != open {
				t.Errorf("open %v, sends %v: the mark shows: %v", r.view().Open, sends, got)
			}
		}
	}
}

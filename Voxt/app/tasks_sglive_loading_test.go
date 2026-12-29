package main

import (
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
)

// The card says that a model is loading only while the task waits for that
// model: the router before the gateway says what it does with the words, and
// then the model that sees the screen, if the words went to it.
func TestSGLiveSaysThatAModelLoads(t *testing.T) {
	const loading, working = "Loading the model", "Working"
	models := func(names ...string) string {
		if len(names) == 0 {
			return `< {"type": "models_ready", "models": ["router"]}`
		}
		return `< {"type": "models_ready", "models": [], "loading": ["` + strings.Join(names, `", "`) + `"]}`
	}
	said := []string{`> {"pid":1,"type":"hello"}`, `> {"id":"r1","text":"look here","type":"text"}`}
	looks, presses := `< {"request": "r1", "type": "task", "route": "look"}`, `< {"request": "r1", "type": "task", "route": "press_key"}`
	acted := `< {"type": "action", "request": "r1", "action_id": 1, "action": {"action": "scroll"}}`
	for _, c := range []struct {
		name   string
		before []string // what the gateway says before the words
		after  []string
		status string
		state  harness.State
	}{
		{"the router loads", []string{models("router", "executor")}, []string{models("router")}, loading, harness.Working},
		{"the router answered, the other model loads", []string{models("router", "executor")}, []string{models("executor"), looks}, loading, harness.Working},
		{"the words need no screen", []string{models("router", "executor")}, []string{models("executor"), presses, acted}, working, harness.Working},
		{"the words went past the router", []string{models("router")}, []string{presses, acted}, working, harness.Working},
		{"both answered", []string{models("router", "executor")}, []string{models("executor"), looks, models(), acted}, working, harness.Working},
		{"only speech recognition loads", []string{models("asr")}, []string{looks, acted}, working, harness.Working},
		{"it starts to load later", nil, []string{looks, models("executor")}, loading, harness.Working},
		{"a gateway that does not say", nil, []string{looks, acted}, working, harness.Working},
		{"the task is over", []string{models("router", "executor")}, []string{models("executor"), looks,
			`< {"request": "r1", "type": "done", "status": "completed", "answer": "Over."}`, `< {"type": "ended", "request": "r1"}`}, "Result ready", harness.Waiting},
		{"the gateway is gone", []string{models("router", "executor")}, []string{sglivetest.Broken}, "Failed", harness.Failed},
	} {
		t.Run(c.name, func(t *testing.T) {
			lines := slices.Concat([]string{`< {"type": "ready", "screen": "desktop"}`}, c.before, said, c.after)
			a, item := speakToSGLive(t, sglivetest.Serve(t, lines), "look here")
			// The initial router status can precede both the route and the
			// final model update. Wait for the script, then check the card.
			a.pump("the last event", func() bool {
				if c.state != harness.Working {
					return item.snap.State == c.state
				}
				if item.snap.State != harness.Working {
					return false
				}
				if slices.Contains(c.after, acted) {
					return len(item.snap.Steps) == 1
				}
				run := item.run.(*sgliveRun)
				run.link.mu.Lock()
				defer run.link.mu.Unlock()
				if slices.Contains(c.after, looks) {
					return run.turn.Routed() && slices.Equal(run.link.loading, []string{"executor"})
				}
				return !run.turn.Routed() && slices.Equal(run.link.loading, []string{"router"})
			})
			if got := sgliveCard(a, item); got.Status != c.status || got.Loads != (c.status == loading) {
				t.Fatalf("the card says %q (loading %v), want %q", got.Status, got.Loads, c.status)
			}
		})
	}
}

// A new request can start on either side of the previous request's ended
// event. A refused follow-up, on the other hand, leaves the look running.
func TestSGLiveLoadingFollowsTheActiveRequest(t *testing.T) {
	ended := sglive.Event{Type: "ended", Request: "r1"}
	dictation := sglive.Event{Type: "dictation", Request: "r2", On: true, Typing: true}
	for _, c := range []struct {
		name    string
		events  []sglive.Event
		loading bool
	}{
		{"cancelled then dictating", []sglive.Event{ended, dictation}, false},
		{"dictating before cancellation arrives", []sglive.Event{dictation}, false},
		{"older cancellation arrives last", []sglive.Event{dictation, ended}, false},
		{"ignored follow-up", []sglive.Event{{Type: "ignored", Request: "r2"}, {Type: "ended", Request: "r2"}}, true},
		{"replacement look", []sglive.Event{{Type: "task", Request: "r2", Route: "look"}, ended}, true},
	} {
		t.Run(c.name, func(t *testing.T) {
			link := &sgliveLink{client: new(sglive.Client), turned: func(harness.Snapshot) {}}
			run := &sgliveRun{link: link, changes: make(chan struct{}, 1), snap: harness.Snapshot{State: harness.Working}}
			link.run = run
			run.turn.Sent("r1")
			link.take(link.client, sglive.Event{Type: "models_ready", Loading: []string{"executor"}})
			link.take(link.client, sglive.Event{Type: "task", Request: "r1", Route: "look"})
			if !link.loads(run) {
				t.Fatal("first request is not waiting for the screen model")
			}
			run.turn.Sent("r2")
			for _, e := range c.events {
				link.take(link.client, e)
			}
			if run.snap.State != harness.Working || !run.turn.Routed() {
				t.Fatalf("expected a routed, working task, got %v", run.snap.State)
			}
			if got := link.loads(run); got != c.loading {
				t.Errorf("screen model loading = %v, want %v", got, c.loading)
			}
		})
	}
}

// What an earlier gateway said of its models does not count for the next one.
func TestSGLiveForgetsTheModelsOfAnOldGateway(t *testing.T) {
	link := &sgliveLink{endpoint: sglivetest.Serve(t, []string{`< {"type": "ready", "screen": "desktop"}`, `> {"pid":1,"type":"hello"}`, sglivetest.Broken}),
		loading: []string{"router"}, turned: func(harness.Snapshot) {}}
	run := &sgliveRun{link: link, changes: make(chan struct{}, 1), snap: harness.Snapshot{State: harness.Working}}
	run.turn.Sent("r1")
	link.run = run
	link.wire.Lock()
	_, err := link.connect()
	link.wire.Unlock()
	if err != nil {
		t.Fatal(err)
	}
	if link.loads(run) {
		t.Fatal("the router of the old gateway still loads")
	}
	<-run.Changes() // the gateway left
}

// The words are on the open card and on the capsule it folds into. A pause for
// the user's words and a stop come first.
func TestSGLiveLoadingShows(t *testing.T) {
	const mark = "Loading the model"
	r := newPanelRig(t)
	item := r.begin("Find the cheapest flight to Lisbon")
	r.change(item, func(s *harness.Snapshot) { s.State = harness.Working })
	for _, open := range []bool{false, true} {
		if open {
			r.a.panelShowTask(item.id)
		}
		for _, loads := range []bool{false, true} {
			r.a.sgliveLoads = func(run taskRun) bool { return loads && run == item.run }
			frames(r.tt)
			if got := strings.Contains(strings.Join(r.tt.Texts(), "\n"), mark); got != loads || r.view().Open != open {
				t.Errorf("open %v, loads %v: the words show: %v", r.view().Open, loads, got)
			}
		}
	}
	paused, stopping := r.a.taskInput(item, r.clock), r.a.taskInput(item, r.clock)
	paused.Paused, stopping.Snapshot.State = true, harness.Stopping
	for want, in := range map[string]taskStateInput{"Paused": paused, "Stopping…": stopping} {
		if got := buildTaskViewState(i18n.CurrentTranslator(), in); got.Status != want || got.Loads {
			t.Errorf("the card says %q, want %q; for the capsule it loads: %v", got.Status, want, got.Loads)
		}
	}
}

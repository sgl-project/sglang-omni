package main

import (
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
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
		{"the router loads", []string{models("router", "executor")}, nil, loading, harness.Working},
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
			a.pump("the last event", func() bool {
				if c.state != harness.Working {
					return item.snap.State == c.state
				}
				return sgliveCard(a, item).Status == loading || len(item.snap.Steps) > 0
			})
			if got := sgliveCard(a, item).Status; got != c.status {
				t.Fatalf("the card says %q, want %q", got, c.status)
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

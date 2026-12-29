package main

import (
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
)

// Replay notifications synchronously, without a gateway or a desktop.
// An action here is a report of work already done, never a call to act.
func TestSGLiveLoadingTimelines(t *testing.T) {
	models := func(names ...string) sglive.Event {
		return sglive.Event{Type: "models_ready", Loading: names}
	}
	look := func(id string) sglive.Event {
		return sglive.Event{Type: "task", Request: id, Route: "look"}
	}
	action := func(id string) sglive.Event {
		return sglive.Event{Type: "action", Request: id, ActionID: 1, Status: "succeeded", Action: map[string]any{"action": "scroll"}}
	}
	end := func(id string) sglive.Event { return sglive.Event{Type: "ended", Request: id} }
	start := func() (*sgliveRun, func(sglive.Event)) {
		r := sgliveRunning("first")
		r.link.client = new(sglive.Client)
		return r, func(e sglive.Event) { r.link.take(r.link.client, e) }
	}
	check := func(t *testing.T, r *sgliveRun, when string, want bool) {
		t.Helper()
		s := r.Snapshot()
		tr := i18n.NewTranslator("en")
		loads := r.link.loads(r)
		card := buildTaskViewState(tr, taskStateInput{ID: "test", Title: "Synthetic task", Snapshot: s, Loads: loads})
		folded := sumCapsule(tr, taskPanelInput{Current: card.ID, Tasks: []taskViewState{card}})
		label := "Working"
		if want {
			label = "Loading the model"
		}
		if s.State != harness.Working || loads != want || card.Loads != want || card.Status != label ||
			strings.Contains(folded.Text, "Loading the model") != want {
			t.Errorf("%s: state=%v loads=%v card=%q (%v) folded=%q, want %q", when, s.State, loads, card.Status, card.Loads, folded.Text, label)
		}
	}

	t.Run("previous_look_not_ended", func(t *testing.T) {
		r, emit := start()
		emit(models("executor"))
		emit(look("first"))
		check(t, r, "first look", true)
		r.turn.Sent("next")
		emit(sglive.Event{Type: "task", Request: "next", Route: "press_key"})
		if !r.turn.Live("first") || !r.turn.Live("next") {
			t.Fatal("both requests should still be live")
		}
		check(t, r, "new non-screen route before old ended", false)
		emit(end("first"))
		check(t, r, "old ended", false)
	})

	t.Run("follow_up_waits_for_router", func(t *testing.T) {
		r, emit := start()
		emit(models("router"))
		emit(look("first"))
		check(t, r, "first already routed", false)
		r.turn.Sent("next")
		if r.turn.Routed() || !r.turn.Live("first") {
			t.Fatal("second request should still be pending alongside the first")
		}
		check(t, r, "waiting for router", true)
		emit(end("first"))
		check(t, r, "old ended while router is loading", true)
		emit(models("executor"))
		check(t, r, "executor alone before new route", false)
		emit(look("next"))
		check(t, r, "executor after new route", true)
	})

	t.Run("first_action_precedes_ready", func(t *testing.T) {
		r, emit := start()
		emit(models("executor"))
		emit(look("first"))
		check(t, r, "before first response", true)
		emit(action("first"))
		if s := r.Snapshot(); len(s.Steps) != 1 || s.Steps[0].ID != "first/1" {
			t.Fatal("the first action was not recorded")
		}
		check(t, r, "first action without a readiness event", false)
		emit(models("executor"))
		check(t, r, "late duplicate loading notice after action", false)
		emit(models())
		check(t, r, "eventual ready notice", false)
	})

	t.Run("late_messages_cannot_clear_next_look", func(t *testing.T) {
		r, emit := start()
		emit(models("executor"))
		emit(look("first"))
		r.turn.Sent("next")
		emit(look("next"))
		check(t, r, "replacement look", true)
		emit(action("first"))
		check(t, r, "late action from first look", true)
		emit(sglive.Event{Type: "done", Request: "first", Answer: "old"})
		emit(end("first"))
		check(t, r, "old result and end", true)
		old := new(sglive.Client)
		r.link.take(old, models())
		r.link.take(old, action("next"))
		check(t, r, "late events from another connection", true)
		emit(models())
		r.link.take(old, models("executor"))
		check(t, r, "old connection cannot restore a cleared notice", false)
	})
}

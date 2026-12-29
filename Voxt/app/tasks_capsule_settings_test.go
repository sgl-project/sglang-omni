package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

func TestTaskCapsuleSetting(t *testing.T) {
	a, _, _ := newTasksApp(t)
	if a.tasksSettingsModel().Capsule {
		t.Fatal("floating capsule should be off by default")
	}
	r := newPanelRig(t)
	a = r.a
	item := r.begin("weather")
	answer(a, item, "sunny")
	if !a.panelVisible() || a.panel.open {
		t.Fatal("expected a folded capsule")
	}
	a.setTaskCapsule(false)
	if a.panelVisible() || a.settings.Get().Features.TaskCapsule || a.taskListening() != item.id {
		t.Fatal("hiding a capsule must retain the shortcut target")
	}
	a.setTaskCapsule(true)
	if !a.panelVisible() || !a.settings.Get().Features.TaskCapsule {
		t.Fatal("restoring the capsule lost the current task")
	}
	a.setTaskCapsule(false)
	r.speak("tomorrow?")
	if !a.panelVisible() || !a.panel.open || a.tasks.to != item.id {
		t.Fatal("the shortcut should reopen the editor for the same task")
	}
	a.panelFold()
	if a.panelVisible() {
		t.Fatal("folding brought back the disabled capsule")
	}
}

func TestTaskCapsuleOffAllowsApproval(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.setTaskCapsule(false)
	item := r.begin("write report")
	if a.panelVisible() {
		t.Fatal("running task showed a capsule")
	}
	r.change(item, func(s *harness.Snapshot) {
		s.State, s.Asks = harness.Asking, []harness.Ask{{ID: "confirm", Step: harness.Step{ID: "write", Tool: "write"}}}
	})
	if !a.panelVisible() || !a.panel.open || a.panel.keyed {
		t.Fatal("approval should appear without taking focus")
	}
}

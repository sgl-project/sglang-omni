package main

import (
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

func TestTaskPanelCapsuleWiderThanItsWindow(t *testing.T) {
	a, _, _ := newTasksApp(t)
	state := taskPanelViewState{Capsule: taskPanelCapsule{Text: strings.Repeat("Waiting for you · ", 6), Tone: toneWait}}
	tt := ui.NewTester(func(c *ui.Context) {
		taskPanelView(c, &state, a, &a.tasksUI, taskPanelLook{Radius: 16, Alpha: 0.92})
	}, 160+2*layout.Pad, panelCapsuleH+2*layout.Pad)
	frames(tt)
	if a.panel.win.capsuleW != panelCapsuleW {
		t.Errorf("the capsule measured %d wide in a window made for 160, want %d", a.panel.win.capsuleW, panelCapsuleW)

	}
}

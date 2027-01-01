package main

import (
	"testing"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestTaskShortcutKeepsOneLowerCentreCard(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	area := mygo.Rectangle{X: -1440, Y: 36, Width: 1440, Height: 900}
	a.panel.win.area = area
	a.prefs.Panel = settings.Panel{}
	a.prefs.Appearance.Scale = 1.25
	a.taskKeyPressed()
	a.listenForTaskShortcut()
	start := a.panelFrame()
	native := scaledCardFrame(start, a.prefs.Appearance.Scale)
	if !r.view().Quick || native.X+native.Width/2 != area.X+area.Width/2 || native.Y+native.Height/2 != area.Y+area.Height*2/3 {
		t.Fatalf("initial card: %+v", native)
	}
	a.sess = session.Snapshot{ID: "voice", Task: true, State: session.Recording, Partial: "draft", Target: panelNotes}
	for _, state := range []session.State{session.Recording, session.Recognizing, session.Done} {
		a.sess.State = state
		if state == session.Done {
			a.sess.Result = "draft"
			a.sessionEnded(a.sess)
		}
		if !a.panelVisible() || a.panelFrame() != start || a.overlayModeNow() != ovHidden || len(a.tasks.items) != 0 {
			t.Fatalf("%v: frame %+v, want %+v", state, a.panelFrame(), start)
		}
	}
	small := mygo.Rectangle{X: 1440, Y: -600, Width: 900, Height: 500}
	a.panel.win.area = small
	a.prefs.Features.TaskTold = false
	if f := scaledCardFrame(a.panelFrame(), a.prefs.Appearance.Scale); f.Y+f.Height > small.Y+small.Height+layout.Pad || f.Y < small.Y-layout.Pad {
		t.Fatalf("expanded setup outside work area: %+v", f)
	}
	a.prefs.Features.TaskTold = true
	a.panel.win.area = area
	a.prefs.Panel = a.prefs.Panel.Moved("", settings.PanelPlace{X: 0.4, Y: 0.2})
	w, h := a.panelFace()
	if got, want := a.panelFrame(), a.voiceFrame(area, w, h); got != want {
		t.Fatalf("saved place: got %+v, want %+v", got, want)
	}
}

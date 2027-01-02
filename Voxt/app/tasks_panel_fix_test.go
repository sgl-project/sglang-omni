package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// The panel does not make VoxtNew the front app, so what it opens has to.
func TestTaskModelButtonBringsSettingsForward(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	p := settings.Provider{ID: "custom", Endpoint: "http://localhost:9000/v1", Model: "local"}
	a.updateSettings(func(s *settings.Settings) { providers.Put(s, p) })
	a.setTaskModel(p.ID)
	a.fixTask("", taskFixTold)
	p.Endpoint = "http://localhost:9001/v1"
	a.updateSettings(func(s *settings.Settings) { providers.Put(s, p) })
	win := &fakeWindow{}
	a.life = win
	r.speak("Shorten this")
	click(t, r.tt, "Task model")
	if !win.visible || !win.focused {
		t.Fatalf("the main window stayed behind: shown %v, focused %v", win.visible, win.focused)
	}
	if !a.settingsOpen || a.shownPath() != tasksSettingsPath {
		t.Fatalf("opened %q, settings %v", a.shownPath(), a.settingsOpen)
	}
}

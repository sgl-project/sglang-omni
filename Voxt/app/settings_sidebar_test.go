package main

import (
	"slices"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestSidebarSwitchesCoverEveryFeature: Appearance has one switch for every
// sidebar feature, with no explanatory second row, and each switch saves.
func TestSidebarSwitchesCoverEveryFeature(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	a.updateSettings(func(s *settings.Settings) {
		s.Features.TasksOn = true
		s.Features.SGLive.On = true
	})
	a.navigate("/settings/appearance")
	scrollSettingsToText(tt, "Features in the sidebar")
	clickControl(t, tt, "Show all features")
	clickControl(t, tt, "Enable or disable features")
	for _, description := range []string{
		"Off turns the feature off: its page and its shortcut. Your notes are kept.",
		"Off turns the feature off: its page, its shortcut and the offer to record a call. Your meetings are kept.",
	} {
		if hasExact(tt, description) {
			t.Fatalf("the sidebar switches still show a second explanation row: %q", description)
		}
	}
	for _, title := range []string{"Notes", "Meetings", "Tasks", "SGLive"} {
		clickSidebarSwitch(t, tt, title)
		got := a.settings.Get().Features
		switch title {
		case "Notes":
			if !slices.Contains(got.Hidden, settings.HideNotes) {
				t.Errorf("Notes did not turn off: %+v", got.Hidden)
			}
		case "Meetings":
			if !slices.Contains(got.Hidden, settings.HideMeetings) {
				t.Errorf("Meetings did not turn off: %+v", got.Hidden)
			}
		case "Tasks":
			if got.TasksOn {
				t.Error("Tasks did not turn off")
			}
		case "SGLive":
			if got.SGLive.On {
				t.Error("SGLive did not turn off")
			}
		}
	}
}

// clickSidebarSwitch clicks the labelled switch, not the row title (which
// opens the feature in the app behind the settings dialog).
func clickSidebarSwitch(t *testing.T, tt *ui.Tester, title string) {
	t.Helper()
	frames(tt)
	if err := tt.ClickControl("Features in the sidebar: " + title); err != nil {
		t.Fatalf("click %s switch: %v", title, err)
	}
	frames(tt)
}

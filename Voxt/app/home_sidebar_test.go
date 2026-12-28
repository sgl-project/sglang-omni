package main

import (
	"reflect"
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestSettingsSidebarVisibility(t *testing.T) {
	shipSGLive(t)
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 3000)
	frames(tt)
	if slices.Contains(tt.AccessLabels(), "Customize sidebar") {
		t.Fatal("unexpected Home menu")
	}
	a.navigate("/notes")
	a.navigate("/settings/appearance")
	frames(tt)
	original := a.prefs.Features
	if len(a.settingsForm.sidebar) != 9 {
		t.Fatal("missing sidebar controls")
	}
	clickControl(t, tt, "Show all features")
	frames(tt)
	for _, item := range a.settingsForm.sidebar {
		if !item.Visible {
			t.Fatalf("%s hidden by default", item.Path)
		}
		for _, show := range []bool{false, true} {
			clickControl(t, tt, "Show "+item.Title+" in sidebar")
			frames(tt)
			if !show && !tt.HasText("Show selected features") {
				t.Fatal("missing partial selection label")
			}
			if slices.Contains(a.settings.Get().Appearance.SidebarHidden, item.Path[1:]) == show || !reflect.DeepEqual(a.prefs.Features, original) || a.router.Path() != "/notes" {
				t.Fatalf("changing %s to %v affected features, navigation or did not persist", item.Path, show)
			}
			if !slices.ContainsFunc(a.commandList(), func(c command) bool { return c.id == "go/notes" }) {
				t.Fatal("lost Notes command")
			}
		}
	}
	a.updateSettings(func(s *settings.Settings) {
		s.Features.TasksOn = false
		s.Features.Hidden = []string{"notes", "meetings"}
	})
	frames(tt)
	clickControl(t, tt, "Show Notes in sidebar")
	if !slices.Equal(a.prefs.Features.Hidden, []string{"meetings"}) || a.prefs.Features.TasksOn {
		t.Fatal("restoring Notes changed other disabled features")
	}
	clickControl(t, tt, "Show Vocode in sidebar")
	if !a.prefs.Features.TasksOn {
		t.Fatal("could not restore Vocode")
	}
}

func TestHomeFeatureLinks(t *testing.T) {
	shipSGLive(t)
	input := navViewStateInput{Current: "/home", Features: settings.Defaults().Features}
	input.Features.SGLive.On = true
	paths := func() []string {
		var out []string
		for _, g := range buildNavViewState(i18n.NewTranslator("en"), input).Groups {
			if len(g.Pages) == 0 {
				t.Fatalf("empty group %s", g.Title)
			}
			if g.Title == "Features" {
				for _, p := range g.Pages {
					out = append(out, p.Path)
				}
			}
		}
		return out
	}
	if !slices.Equal(paths(), []string{"/notes", "/transcribe", "/translate", "/rewrite", "/meetings", tasksPath, sglivePath}) {
		t.Fatal("missing links in Features")
	}
	input.Appearance.SidebarHidden = []string{"notes", "transcribe", "translate", "rewrite", "meetings", "tasks", "sglive", "dictionary", "snippets"}
	if len(paths()) != 0 {
		t.Fatal("customized links still shown")
	}
	input.Badges = map[string]string{tasksPath: "1", sglivePath: "Open"}
	if !slices.Equal(paths(), []string{tasksPath, sglivePath}) {
		t.Fatal("hid pending approval or open bar")
	}
	input.Features.SGLive.On = false
	if !slices.Equal(paths(), []string{tasksPath}) {
		t.Fatal("badge exposed disabled service")
	}
}

func TestSidebarPickerAtWindowBottom(t *testing.T) {
	shipSGLive(t)
	a, _, tt := newTestApp(t)
	tt.SetSize(680, 440)
	a.navigate("/settings/appearance")
	frames(tt)
	tt.Scroll(535, 310, 0, 2300)
	frames(tt)
	clickControl(t, tt, "Show all features")
	button, ok := tt.Find("Show all features")
	if !ok {
		t.Fatal("missing sidebar picker")
	}
	for _, label := range []string{"Show Notes in sidebar", "Show Snippets in sidebar"} {
		r, found := tt.Find(label)
		if !found || r.Y < 0 || r.Y+r.H > button.Y {
			t.Fatalf("%s at %+v should fit above %+v", label, r, button)
		}
	}
	clickControl(t, tt, "Show Translate in sidebar")
	clickControl(t, tt, "Show Rewrite in sidebar")
	if !tt.HasText("Show selected features") || !slices.Equal(a.prefs.Appearance.SidebarHidden, []string{"translate", "rewrite"}) {
		t.Fatal("picker did not keep both selections")
	}
}

package main

import (
	"reflect"
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestHomeCustomizeSidebar(t *testing.T) {
	shipSGLive(t)
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 800)
	choose := func(label string) {
		t.Helper()
		frames(tt)
		clickControl(t, tt, "Customize sidebar")
		if err := tt.ChooseMenuItem(label); err != nil {
			t.Fatal(err)
		}
		frames(tt)
	}
	groupOf := func(path string) string {
		for _, g := range a.navModel().Groups {
			for _, p := range g.Pages {
				if p.Path == path {
					return g.ID
				}
			}
		}
		return ""
	}
	original := a.prefs.Features
	choose("Notes")
	if groupOf("/notes") != "" || !slices.Contains(a.settings.Get().Appearance.SidebarHidden, "notes") ||
		!slices.ContainsFunc(a.commandList(), func(c command) bool { return c.id == "go/notes" }) || !reflect.DeepEqual(a.prefs.Features, original) {
		t.Fatal("hiding a sidebar link changed the feature or did not persist")
	}
	choose("Notes")
	if groupOf("/notes") != "Saved" {
		t.Fatal("Notes did not return")
	}
	choose("Tasks")
	if groupOf(tasksPath) != "" || !a.prefs.Features.TasksOn {
		t.Fatal("hiding Tasks disabled the feature")
	}
	choose("Tasks")
	choose("SGLive settings")
	if a.shownPath() != sgliveSetupPath || a.prefs.Features.SGLive.On {
		t.Fatal("SGLive needs an explicit setup action")
	}
	a.navigate("/home")
	a.updateSettings(func(s *settings.Settings) {
		s.Features.TasksOn = false
		s.Features.Hidden = []string{"notes", "meetings"}
	})
	choose("Enable Notes")
	if !slices.Equal(a.prefs.Features.Hidden, []string{"meetings"}) || groupOf("/notes") != "Saved" {
		t.Fatal("enabling Notes changed other features")
	}
	choose("Enable Tasks")
	if !a.prefs.Features.TasksOn || groupOf(tasksPath) != "Assistants" {
		t.Fatal("Tasks still missing after enabling")
	}
}

func TestHomeAssistantLinks(t *testing.T) {
	shipSGLive(t)
	input := navViewStateInput{Current: "/home", Features: settings.Defaults().Features}
	input.Features.SGLive.On = true
	paths := func() []string {
		var out []string
		for _, g := range buildNavViewState(i18n.NewTranslator("en"), input).Groups {
			if len(g.Pages) == 0 {
				t.Fatalf("empty group %s", g.Title)
			}
			if g.Title == "Assistants" {
				for _, p := range g.Pages {
					out = append(out, p.Path)
				}
			}
		}
		return out
	}
	if !slices.Equal(paths(), []string{tasksPath, sglivePath}) {
		t.Fatal("assistants separated")
	}
	input.Appearance.SidebarHidden = []string{"tasks", "sglive", "dictionary", "snippets"}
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

package main

import (
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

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

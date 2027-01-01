package main

import (
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestVocodeHiddenWhereTasksCannotRun: on a computer where neither
// DeepSeek Harness nor an SGLive gateway can run a task (Windows), Vocode
// is not in the sidebar, its switch or the router, and turning it on does
// nothing; the saved choice stays for a Mac. #6048: it was listed and on,
// and its install ended with "does not run on this Mac".
func TestVocodeHiddenWhereTasksCannotRun(t *testing.T) {
	original := tasksRunHere
	t.Cleanup(func() { tasksRunHere = original })
	tasksRunHere = func() bool { return false }
	a, _, _ := newTestApp(t)
	translator := i18n.NewTranslator("en")

	if a.prefs.Features.TasksOn {
		t.Error("Vocode is on where tasks cannot run")
	}
	if !a.settings.Get().Features.TasksOn {
		t.Error("the saved choice was changed: a Mac with these settings would lose Vocode")
	}
	if pages := featurePages(a); slices.Contains(pages, tasksPath) {
		t.Errorf("the sidebar lists Vocode: %v", pages)
	}
	for _, f := range sidebarFeatureStates(translator, a.prefs.Features) {
		if f.ID == "tasks" {
			t.Errorf("Settings → Appearance offers a switch for Vocode: %+v", f)
		}
	}
	a.navigate(tasksPath)
	if got := a.router.Path(); got == tasksPath {
		t.Errorf("the router opened Vocode: %s", got)
	}
	a.setTasksFeatureOn(true)
	if a.prefs.Features.TasksOn {
		t.Error("turning Vocode on turned it on where tasks cannot run")
	}
	for _, section := range settingsSections(settings.Features{TasksOn: true}) {
		if section.id == labTasks {
			t.Error("Settings and the palette still offer Vocode where tasks cannot run")
		}
	}

	// Where tasks run (a Mac with Apple silicon, or an SGLive gateway), the
	// same settings show it.
	tasksRunHere = func() bool { return true }
	b, _, _ := newTestApp(t)
	if !b.prefs.Features.TasksOn || !slices.Contains(featurePages(b), tasksPath) {
		t.Errorf("Vocode is missing where tasks run: on %v, pages %v", b.prefs.Features.TasksOn, featurePages(b))
	}
}

// featurePages are the sidebar's pages of features.
func featurePages(a *app) []string {
	var out []string
	for _, group := range buildNavViewState(i18n.NewTranslator("en"), navViewStateInput{Features: a.prefs.Features}).Groups {
		for _, page := range group.Pages {
			out = append(out, page.Path)
		}
	}
	return out
}

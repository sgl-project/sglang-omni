package main

import (
	"slices"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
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
	for _, title := range []string{"Transcribe", "Translate", "Rewrite"} {
		if slices.Contains(tt.AccessLabels(), "Features in the sidebar: "+title) {
			t.Fatalf("unexpected power switch for %s", title)
		}
	}
	for _, description := range []string{
		"Off turns the feature off: its page and its shortcut. Your notes are kept.",
		"Off turns the feature off: its page, its shortcut and the offer to record a call. Your meetings are kept.",
	} {
		if hasExact(tt, description) {
			t.Fatalf("the sidebar switches still show a second explanation row: %q", description)
		}
	}
	for _, title := range []string{"Notes", "Meetings", "Vocode", "SGLive"} {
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
		case "Vocode":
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

// TestSidebarDefaultsCoverEveryFeature: the features shown by default in
// the main window are exactly the switches Appearance shows as on, and
// adding a feature to the catalog keeps the two sets equal.
func TestSidebarDefaultsCoverEveryFeature(t *testing.T) {
	translator := i18n.NewTranslator("en")
	features := settings.Defaults().Features
	original := navGroups
	t.Cleanup(func() { navGroups = original })
	assertCoverage := func(stage string) {
		t.Helper()
		var sidebar []string
		for _, group := range buildNavViewState(translator, navViewStateInput{Features: features}).Groups {
			if group.ID != "Features" {
				continue
			}
			for _, page := range group.Pages {
				sidebar = append(sidebar, strings.TrimPrefix(page.Path, "/"))
			}
		}
		var switches []string
		for _, feature := range sidebarFeatureStates(translator, features) {
			if feature.On {
				switches = append(switches, feature.ID)
			}
		}
		if !slices.Equal(sidebar, switches) {
			t.Fatalf("%s: sidebar %q, Appearance switches on %q", stage, sidebar, switches)
		}
	}

	assertCoverage("default features")
	groups := slices.Clone(navGroups)
	for i := range groups {
		if groups[i].id == "Features" {
			groups[i].pages = append(slices.Clone(groups[i].pages), navPage{path: "/catalog-probe"})
		}
	}
	navGroups = groups
	assertCoverage("extended feature catalog")
}

// TestVocodeFeatureName: the feature is Vocode in English and Chinese,
// in the sidebar, its settings section and its Appearance switch.
func TestVocodeFeatureName(t *testing.T) {
	for _, locale := range []string{"en", "zh-Hans"} {
		translator := i18n.NewTranslator(locale)
		if got := pageTitleFor(translator, tasksPath); got != "Vocode" {
			t.Errorf("%s sidebar feature name %q, want Vocode", locale, got)
		}
		for _, section := range buildSettingsSections(translator) {
			if section.id == labTasks && section.title != "Vocode" {
				t.Errorf("%s settings feature name %q, want Vocode", locale, section.title)
			}
		}
		for _, feature := range sidebarFeatureStates(translator, settings.Defaults().Features) {
			if feature.ID == "tasks" && feature.Title != "Vocode" {
				t.Errorf("%s Appearance feature name %q, want Vocode", locale, feature.Title)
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

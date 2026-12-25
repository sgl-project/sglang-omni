package main

import (
	"encoding/json"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// Each setting that is in the settings file only is named by its path there, starts at the default,
// shows in Lab once it is not, and goes back.
func TestFileOnlySettings(t *testing.T) {
	translator := i18n.NewTranslator("en")
	if changes := fileOnlyChanges(translator, settings.Defaults()); len(changes) != 0 {
		t.Fatalf("the defaults show as changes: %+v", changes)
	}
	for _, item := range []struct {
		path, value, text string
	}{
		{"tuning.asr.piecesAfterSec", "90", "Split recordings longer than: 90 s"},
		{"tuning.clean.carrySentence", "true", "Move a cut sentence to the next piece: On"},
		{"tuning.meeting.summaryLive", `"warm"`, "Summary while recording: warm"},
		{"audio.vad", `{"off":true}`, "Skip silence: Off"},
		{"audio.vad", `{"leadMS":300}`, "Skip silence"},
		{"overlay.radius", "4", "Corner radius: 4"},
		{"features.cardSizes", `{"translate":2}`, "Size a card opens at: map[translate:2]"},
		{"features.meeting.powerSavingLiveOnly", "true", "Power-saving meetings keep the live transcript: On"},
		{"features.sessions", `[{"keys":"F6"}]`, "Shortcuts of sessions 1 to 3"},
		{"features.hidden", `["notes"]`, "Left out of the sidebar: [notes]"},
		{"general.copyResult", "true", "Also copy the result to the clipboard: On"},
		{"history.keepCount", "50", "Most entries kept for each feature: 50"},
		{"models.hidden", `["asr.fast"]`, "Speech models left out of the menus: [asr.fast]"},
		{"models.llmWait", `"5m"`, "Longest wait for the AI service: 5m"},
		{"appearance.opening", "false", "Play the opening at start: Off"},
	} {
		prefs := settings.Defaults()
		parts := strings.Split(item.path, ".")
		doc := item.value
		for _, part := range slices.Backward(parts) {
			doc = `{"` + part + `":` + doc + `}`
		}
		if err := json.Unmarshal([]byte(doc), &prefs); err != nil {
			t.Fatal(err)
		}
		changes := fileOnlyChanges(translator, prefs)
		if len(changes) != 1 || changes[0].ID != "file."+item.path || changes[0].Text != item.text {
			t.Errorf("%s: %+v, want %q", item.path, changes, item.text)
			continue
		}
		revertLabChange(&prefs, changes[0].ID)
		if left := fileOnlyChanges(translator, prefs); len(left) != 0 {
			t.Errorf("%s did not go back: %+v", item.path, left)
		}
	}
}

// docs/settings.md, "Settings without a control", names each of them.
func TestFileOnlySettingsAreDocumented(t *testing.T) {
	doc, err := os.ReadFile("docs/settings.md")
	if err != nil {
		t.Fatal(err)
	}
	_, section, _ := strings.Cut(string(doc), "## Settings without a control\n")
	section, _, _ = strings.Cut(section, "\n## ")
	prefs := settings.Defaults()
	for _, setting := range fileOnlySettings(i18n.NewTranslator("en"), &prefs) {
		if !strings.Contains(section, "`"+setting.path+"`") {
			t.Errorf("not listed: %s", setting.path)
		}
	}
}

// Lab lists a setting changed in the file, and puts it back.
func TestLabPutsBackAFileSetting(t *testing.T) {
	a, tt := pageTester(t, "/lab")
	a.updateSettings(func(s *settings.Settings) { s.Tuning.Clean.HeadAsks = 7 })
	frames(tt)
	a.lab.ui.changes = true
	frames(tt)
	if !has(tt, "In the settings file") {
		t.Fatalf("not listed: %s", strings.Join(tt.Texts(), " | "))
	}
	click(t, tt, "Put back: Most sends per recording (Fastest): 7")
	if a.prefs.Tuning.Clean.HeadAsks != 0 {
		t.Fatalf("still %d", a.prefs.Tuning.Clean.HeadAsks)
	}
}

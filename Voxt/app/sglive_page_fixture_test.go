package main

import (
	"bytes"
	"image/png"
	"os"
	"path/filepath"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func sglivePageFixtureScenarios() []meetingFixtureScenario {
	var scenarios []meetingFixtureScenario
	for _, s := range []struct {
		name    string
		fixture sgliveFixture
	}{
		{"closed", sgliveFixture{chosen: true, agreed: true}},
		{"starting", sgliveFixture{chosen: true, agreed: true, view: sgliveView{Phase: sgliveStarting}}},
		{"waiting", sgliveFixture{chosen: true, agreed: true, view: sgliveView{Phase: sgliveStarting, Problem: "Fixture: allow Accessibility.", Missing: proto.PermissionAccessibility}}},
		{"open", sgliveFixture{chosen: true, agreed: true, view: sgliveView{Phase: sgliveOpen}}},
		{"listening", sgliveFixture{chosen: true, agreed: true, view: sgliveView{Phase: sgliveOpen, Mic: true}}},
		{"failed", sgliveFixture{chosen: true, agreed: true, view: sgliveView{Phase: sgliveFailed, Problem: "Fixture: SGLive ended.", Action: actionSGLiveAgain}}},
		{"cannot-work", sgliveFixture{chosen: true, agreed: true, view: sgliveView{Phase: sgliveFailed, Problem: "Fixture: the service refused the key.", Action: actionLanguage}}},
		{"permission", sgliveFixture{chosen: true, agreed: true, view: sgliveView{Problem: "Fixture: Screen Recording is missing.", Missing: proto.PermissionScreenRecording, Action: actionSGLive}}},
		{"no-model", sgliveFixture{}},
		{"no-speech-model", sgliveFixture{chosen: true, noSpeech: true}},
		{"no-consent", sgliveFixture{chosen: true}},
	} {
		scenarios = append(scenarios, meetingFixtureScenario{name: "sglive-page-" + s.name, kind: "sglive-page", sglivePage: s.fixture})
	}
	return scenarios
}

func buildSGLivePageFixture(t *testing.T, input sgliveFixture) *sglivePageViewState {
	t.Helper()
	a := newShellFixtureApp(t)
	input.apply(t, a)
	state := a.sglivePageModel()
	return &state
}

// sglivePageDemoSentinel is the text a fixture of the page must show ("" for another).
func sglivePageDemoSentinel(state meetingFixtureState) string {
	if state.Kind != "sglive-page" {
		return ""
	}
	return cmpOr(state.SGLivePage.Problem, state.SGLivePage.Status)
}

// TestSGLivePageFixtureCoverage: every phase, and every trouble before a start.
func TestSGLivePageFixtureCoverage(t *testing.T) {
	for _, locale := range i18n.Supported() {
		fixtures := readMeetingFixtures(t, locale)
		statuses, first := map[string]bool{}, map[string]bool{}
		var fix, permission, closes bool
		for _, scenario := range sglivePageFixtureScenarios() {
			state := fixtures[scenario.name].SGLivePage
			if state == nil {
				t.Fatalf("%s: no fixture %s", locale, scenario.name)
			}
			statuses[state.Status] = true
			if state.First != nil {
				first[state.Problem] = true
			}
			fix, permission, closes = fix || state.Fix != nil, permission || state.PermissionURL != "", closes || state.CanClose
		}
		if len(statuses) != 5 || len(first) != 3 || !fix || !permission || !closes {
			t.Errorf("%s: statuses %v, first steps %v, fix %t, permission %t, close %t", locale, statuses, first, fix, permission, closes)
		}
	}
}

// TestSnapshotsSGLive saves the window with the SGLive page, in the states that
// look different.
func TestSnapshotsSGLive(t *testing.T) {
	runSnapshots(t, "VOXTNEW_SNAPSHOTS", func(t *testing.T, out string) {
		width, height := snapshotSize()
		shoot := func(name string, fixture sgliveFixture) {
			for _, language := range i18n.Supported() {
				for _, dark := range []bool{false, true} {
					a, _, tt := newTestApp(t)
					tt.SetSize(width, height)
					a.updateSettings(func(s *settings.Settings) { s.General.Language = language })
					setSnapshotMode(a, tt, dark)
					tt.SetScale(2)
					fixture.apply(t, a)
					a.settingsRevision++
					a.navigate(sglivePath)
					a.clearNotices()
					frames(tt)
					suffix := map[bool]string{false: "-light", true: "-dark"}[dark]
					if language != "en" {
						suffix += "-" + language
					}
					var picture bytes.Buffer
					if err := png.Encode(&picture, tt.Image()); err != nil {
						t.Fatal(err)
					}
					if err := os.WriteFile(filepath.Join(out, name+suffix+".png"), picture.Bytes(), 0o644); err != nil {
						t.Fatal(err)
					}
				}
			}
		}
		for _, scenario := range sglivePageFixtureScenarios() {
			switch scenario.name {
			case "sglive-page-closed", "sglive-page-waiting", "sglive-page-listening", "sglive-page-no-model", "sglive-page-cannot-work":
				shoot(scenario.name, scenario.sglivePage)
			}
		}
	})
}

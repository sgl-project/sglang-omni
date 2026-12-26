package main

import (
	"context"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestLabWithPolishOff: with AI polish off, Lab lists no layer, no full text
// and no test, as nothing is sent, and the switch there brings them back.
func TestLabWithPolishOff(t *testing.T) {
	a, tt := pageTester(t, "/lab-transcribe")
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Transcribe.Enhance, s.Features.Transcribe.Prompt = false, "MY-RULES"
	})
	a.lab.ui.full = true
	frames(tt)
	for _, gone := range []string{"Instructions", "Hide the full text", "MY-RULES", "Clean-up rules", "When it polishes", "Test"} {
		if hasExact(tt, gone) {
			t.Errorf("%q shows with AI polish off", gone)
		}
	}
	steps := func() labStepViewState {
		return labSteps(i18n.NewTranslator("en"), labViewStateInput{Settings: a.prefs, Groups: a.aeRules.Groups}, labTranscribe, nil)[stepPolish]
	}
	if step := steps(); step.Title != "Off" || step.Note != "Typed as heard" {
		t.Errorf("the chain says %q, %q", step.Title, step.Note)
	}
	clickControl(t, tt, "AI polish")
	frames(tt)
	if !a.prefs.Features.Transcribe.Enhance || !has(tt, "MY-RULES") || !hasExact(tt, "Instructions") {
		t.Errorf("not back: %q", tt.Texts())
	}

	// An app rule can turn it on for its apps: the layers are sent there.
	group := appctx.NewGroup("g1", "Chat")
	group.Enabled, group.Features.Transcribe, group.TranscribeCleanup = true, true, appctx.CleanupOn
	a.setRules(appctx.Rules{Groups: []appctx.Group{group}})
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Transcribe.Enhance, s.AppEnhancement.Enabled = false, true
	})
	frames(tt)
	if !hasExact(tt, "Instructions") || !has(tt, "only in the apps whose rule turns it on") || steps().Title != "Only in some apps" {
		t.Errorf("an app rule turns it on: %q, %q", steps().Title, tt.Texts())
	}
}

// TestLabCleanupSwitch: Voxt's clean-up rules can be left out for good, so
// that only the user's own are sent.
func TestLabCleanupSwitch(t *testing.T) {
	a, tt := pageTester(t, "/lab-transcribe")
	a.updateSettings(func(s *settings.Settings) { s.Features.Transcribe.Prompt = "MY-RULES" })
	frames(tt)
	rules := strings.SplitN(compose.CleanupRules(compose.Input{MainLanguage: "en"}), "\n", 2)[0]
	sent := func() string {
		t.Helper()
		out, err := compose.Build(a.labTestInput(labTranscribe, a.labTestFor(labTranscribe)))
		if err != nil {
			t.Fatal(err)
		}
		return out.System
	}
	if !strings.Contains(sent(), rules) {
		t.Fatalf("not sent by default: %q", sent())
	}
	clickControl(t, tt, "Voxt’s clean-up rules")
	frames(tt)
	if a.prefs.Features.Transcribe.Cleanup || strings.Contains(sent(), rules) || !strings.Contains(sent(), "MY-RULES") {
		t.Errorf("switched off, on is %v, sent %q", a.prefs.Features.Transcribe.Cleanup, sent())
	}
	const id = "transcribe.cleanup"
	changed := func() bool {
		return slices.ContainsFunc(buildLabChanges(i18n.NewTranslator("en"), a.prefs, nil), func(change labChangeViewState) bool { return change.ID == id })
	}
	if !changed() {
		t.Error("Lab does not list it as changed")
	}
	a.revertLabChange(id)
	if !a.prefs.Features.Transcribe.Cleanup || changed() {
		t.Error("it does not go back")
	}
}

// TestLabTextSheetIsLarge: the box a long text is edited in takes the room
// the window has.
func TestLabTextSheetIsLarge(t *testing.T) {
	a, tt := pageTester(t, "/lab-transcribe")
	a.lab.ui.sheet.edit(labRulesPrefix + labTranscribe)
	for _, height := range []int{windowHeight, windowMinHeight} {
		tt.SetSize(windowWidth, height)
		frames(tt)
		_, hasField := tt.Find("Rules for Transcribe")
		restore, _ := tt.Find("Cancel")
		save, ok := tt.Find("Save")
		if !hasField || !ok || save.Y+save.H > float32(height) || restore.X >= save.X {
			t.Fatalf("%d high: Save at %+v, Cancel at %+v", height, save, restore)
		}
		if sub, _ := tt.Find("Your version is used instead of Voxt’s. Words in braces, like USER_MAIN_LANGUAGE, are filled in for you"); height == windowHeight && (save.Y-sub.Y-sub.H < 400 || save.X+save.W-sub.X < 680) {
			t.Errorf("the box between %+v and %+v is small", sub, save)
		}
	}
}

// TestMeetingCorrectionWithoutSpeechContext: the words about every recording
// are not told to a correction as what this meeting is about.
func TestMeetingCorrectionWithoutSpeechContext(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) {
		s.Dictionary.SpeechContext, s.Dictionary.Notes = "MY-SPEECH", "MY-NOTES"
	})
	if tc := a.meetingTranscriptContext(context.Background()); tc.Speech != "" || !strings.Contains(tc.Notes, "MY-NOTES") {
		t.Errorf("a correction is told %+v", tc)
	}
	for _, layer := range a.labTestModel(labCorrection).Layers {
		if strings.Contains(layer.Text, "MY-SPEECH") {
			t.Errorf("Lab lists it in %s", layer.ID)
		}
	}
}

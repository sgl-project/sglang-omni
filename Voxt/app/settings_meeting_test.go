package main

import (
	"context"
	"slices"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

func TestMeetingSettingsModeKey(t *testing.T) {
	a, _, _ := newTestApp(t)
	if a.meetingSettingsKey() != "0|0|0|0" {
		t.Fatalf("mode key %q", a.meetingSettingsKey())
	}
	a.prefs.Features.Meeting.NoDetect, a.prefs.Features.Meeting.AutoStart, a.prefs.Features.Meeting.NoCaptionOffer = true, true, true
	if a.meetingSettingsKey() != "0|1|1|1" {
		t.Fatalf("the key does not follow the detection's switches: %q", a.meetingSettingsKey())
	}
}

func TestMeetingFeatureLabels(t *testing.T) {
	if uitext.FeaturePrefix(hotkey.Meeting) != "mt" {
		t.Fatal("prefix")
	}
	if uitext.FeatureTitleFor(i18n.CurrentTranslator(), hotkey.Meeting) == "" {
		t.Fatal("title")
	}
}

// TestMeetingSpeechSettings: meeting settings choose the speech model
// (Automatic by default, as Transcribe's menu); the language it listens
// for, from the settings file, goes with the meeting's requests (#3991).
func TestMeetingSpeechSettings(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	a.navigate("/settings/meetings")
	frames(tt)
	readyModels(a)
	a.updateSettings(func(s *settings.Settings) { s.General.MainLanguage = "zh" })
	frames(tt)

	auto := "Automatic (now: " + fakeASRModel.Name + ")"
	click(t, tt, "Speech model for meetings")
	if texts := tt.Texts(); !slices.Contains(texts, auto) || !slices.Contains(texts, fakeASRModel.Name) {
		t.Fatalf("menu: %q", texts)
	}
	pick := func(key ui.Key) { // every feature's menu reads Automatic
		tt.Key(0, key)
		tt.Key(0, ui.KeyEnter)
		frames(tt)
	}
	pick(ui.KeyEnd)
	if id := a.lib.settings.Get().Features.Meeting.ASR; id != fakeASRModel.ID {
		t.Fatalf("speech model %q, want %q", id, fakeASRModel.ID)
	}

	// The spoken language is in the settings file only.
	a.updateSettings(func(s *settings.Settings) { s.Features.Meeting.Lang = "ja" })
	ta, err := a.meetingTrackASR(context.Background(), meeting.SourceSystem)
	if err != nil {
		t.Fatal(err)
	}
	if ta.Lang != "ja" || ta.StreamReq.Lang != "ja" {
		t.Errorf("meeting hint: file %q, stream %q; want ja over the main language", ta.Lang, ta.StreamReq.Lang)
	}

	click(t, tt, "Speech model for meetings")
	pick(ui.KeyHome)
	a.updateSettings(func(s *settings.Settings) { s.Features.Meeting.Lang = "" })
	m := a.lib.settings.Get().Features.Meeting
	if m.ASR != "" || m.Lang != "" {
		t.Fatalf("not back to the defaults: %+v", m)
	}
	if ta, _ := a.meetingTrackASR(context.Background(), meeting.SourceSystem); ta.Lang != "zh" {
		t.Errorf("default hint %q, want the main language", ta.Lang)
	}
}

// TestMeetingSpeechSettingsNoModel: with no speech model installed the
// menu reads Automatic and cannot open.
func TestMeetingSpeechSettingsNoModel(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	a.navigate("/settings/models")
	frames(tt)
	_ = tt.ClickControl("Speech model for meetings")
	frames(tt)
	if slices.Contains(tt.Texts(), "Automatic (now: ") || a.lib.settings.Get().Features.Meeting.ASR != "" {
		t.Fatalf("menu opened with no model: %q", tt.Texts())
	}
	if !has(tt, "Automatic") {
		t.Fatalf("no Automatic label: %q", tt.Texts())
	}
}

// TestMeetingSettingsAutomaticNamesGatedModel: the menu's
// "Automatic (now: …)" names the model a meeting on Automatic opens —
// the language gate's first for the meeting's language, not the first
// installed (#4067). Used by protects the same model from being hidden.
func TestMeetingSettingsAutomaticNamesGatedModel(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.local = &meetingGateLocal{}
	a.prefs.General.MainLanguage = "ja"
	if got := a.meetingSettingsModel().ASRSelected; got != "Automatic (now: Qwen3-ASR 1.7B (8bit))" {
		t.Errorf("main ja: %q", got)
	}
	if got := a.usedBy(local.ASR, models.ASRAccurate); got != "Used by Transcribe, Translate, Rewrite, Meetings" {
		t.Errorf("main ja Used by = %q", got)
	}
	a.prefs.Features.Meeting.Lang = "zh"
	if got := a.meetingSettingsModel().ASRSelected; got != "Automatic (now: Qwen3-ASR 1.7B (8bit))" {
		t.Errorf("meeting zh without speaker labels: %q", got)
	}
	if got := a.usedBy(local.ASR, models.ASRMoss); got != "" {
		t.Errorf("without speaker labels: %q", got)
	}
	a.prefs.Features.Meeting.Speakers = true
	if got := a.meetingSettingsModel().ASRSelected; got != "Automatic (now: MOSS-Transcribe-Diarize)" {
		t.Errorf("meeting zh with speaker labels: %q", got)
	}
	if got := a.usedBy(local.ASR, models.ASRMoss); got != "Used by Meetings" {
		t.Errorf("meeting zh Used by = %q", got)
	}
	a.prefs.Models.Hidden = []string{models.ASRMoss}
	for _, option := range a.meetingSettingsModel().ASROptions {
		if option.Code == models.ASRMoss {
			return
		}
	}
	t.Error("the meeting's Automatic model is hidden from its menu")
}

// The meeting's shortcut is changed in Settings › Shortcuts alone; Meetings
// shows it and goes there.
func TestMeetingShortcutIsALink(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/meetings")
	frames(tt)
	clickControl(t, tt, "Shortcut")
	if a.shownPath() != "/settings/shortcuts" {
		t.Fatalf("went to %s", a.shownPath())
	}
}

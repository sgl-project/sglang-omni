package main

import (
	"context"
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

func TestMeetingSettingsModeKey(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.prefs.Features.Meeting.Mode = "subtitles"
	if a.meetingSettingsKey() != "subtitles|0|0|0" {
		t.Fatalf("mode key %q", a.meetingSettingsKey())
	}
	a.prefs.Features.Meeting.NoDetect, a.prefs.Features.Meeting.AutoStart = true, true
	if a.meetingSettingsKey() != "subtitles|0|1|1" {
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
// (Automatic by default, as Transcribe's menu) and the language it
// listens for, which the meeting's live and final requests then carry;
// Automatic and Same as the main language go back to the defaults (#3991).
func TestMeetingSpeechSettings(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	a.navigate("/meetings")
	a.mvUI.setOpen = true
	frames(tt)
	// Without MTD installed the labels cannot be on: choosing On is saved,
	// but the row still shows Off and says what is missing.
	const needsMTD = "Post-meeting labels need MOSS-Transcribe-Diarize. Install it in Speech models."
	click(t, tt, "Speaker labels in meetings")
	click(t, tt, "On: label speakers")
	if !a.lib.settings.Get().Features.Meeting.Speakers || !has(tt, needsMTD) || has(tt, "After it ends: about 85 s before the summary.") {
		t.Fatalf("speaker labels: on %t, effects %q", a.lib.settings.Get().Features.Meeting.Speakers, tt.Texts())
	}
	if !has(tt, "After it ends: the summary in about 20 s (19–27 s in the test).") {
		t.Fatalf("speaker labels without MTD: not shown off: %q", tt.Texts())
	}
	if !slices.Contains(tt.AccessLabels(), "Speech model for meetings") {
		t.Fatalf("no speech model menu: %q", tt.AccessLabels())
	}
	readyModels(a)
	a.updateSettings(func(s *settings.Settings) { s.General.MainLanguage = "zh" })
	frames(tt)

	auto := "Automatic (now: " + fakeASRModel.Name + ")"
	click(t, tt, "Speech model for meetings")
	if texts := tt.Texts(); !slices.Contains(texts, auto) || !slices.Contains(texts, fakeASRModel.Name) {
		t.Fatalf("menu: %q", texts)
	}
	click(t, tt, fakeASRModel.Name)
	if id := a.lib.settings.Get().Features.Meeting.ASR; id != fakeASRModel.ID {
		t.Fatalf("speech model %q, want %q", id, fakeASRModel.ID)
	}

	ja := uitext.LangLabel("ja")
	click(t, tt, "Spoken language in meetings")
	click(t, tt, ja)
	if l := a.lib.settings.Get().Features.Meeting.Lang; l != "ja" {
		t.Fatalf("spoken language %q", l)
	}
	ta, err := a.meetingTrackASR(context.Background(), meeting.SourceSystem)
	if err != nil {
		t.Fatal(err)
	}
	if ta.Lang != "ja" || ta.StreamReq.Lang != "ja" {
		t.Errorf("meeting hint: file %q, stream %q; want ja over the main language", ta.Lang, ta.StreamReq.Lang)
	}

	click(t, tt, "Speech model for meetings")
	click(t, tt, auto)
	click(t, tt, "Spoken language in meetings")
	click(t, tt, "Same as the main language")
	m := a.lib.settings.Get().Features.Meeting
	if m.ASR != "" || m.Lang != "" {
		t.Fatalf("not back to the defaults: %+v", m)
	}
	if ta, _ := a.meetingTrackASR(context.Background(), meeting.SourceSystem); ta.Lang != "zh" {
		t.Errorf("default hint %q, want the main language", ta.Lang)
	}
}

// #4134: Meeting settings edit, save and reset the correction style.
func TestMeetingCorrectionStyleSettings(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	a.navigate("/meetings")
	a.mvUI.setOpen = true
	frames(tt)
	const label = "Correction style for meeting transcripts"
	if !slices.Contains(tt.AccessLabels(), label) {
		t.Fatalf("no correction style editor: %q", tt.AccessLabels())
	}
	custom := "Keep the conversation's tone. 保留英文产品名。"
	click(t, tt, label)
	tt.Command("selectAll")
	tt.Type(custom)
	frames(tt)
	a.saveMeetingCorrectionStyle()
	if got := a.lib.settings.Get().Features.Meeting.CorrectionStyle; got != custom {
		t.Fatalf("saved style %q, want %q", got, custom)
	}
	a.meetingUI.correction.text = custom + " \n"
	a.saveMeetingCorrectionStyle()
	if got := a.lib.settings.Get().Features.Meeting.CorrectionStyle; got != custom {
		t.Fatalf("trimmed saved style %q, want %q", got, custom)
	}
	if got := a.meetingUI.correction.text; got != custom+" \n" {
		t.Fatalf("autosave changed the focused editor to %q", got)
	}
	frames(tt)
	click(t, tt, "Reset to default prompt")
	if got := a.lib.settings.Get().Features.Meeting.CorrectionStyle; got != "" || a.meetingUI.correction.text != meeting.DefaultCorrectionStyle {
		t.Fatalf("reset saved %q, editor %q", got, a.meetingUI.correction.text)
	}
	a.meetingUI.correction.text = " \n"
	a.saveMeetingCorrectionStyle()
	if got := a.lib.settings.Get().Features.Meeting.CorrectionStyle; got != "" || a.meetingUI.correction.text != meeting.DefaultCorrectionStyle {
		t.Fatalf("blank saved %q, editor %q", got, a.meetingUI.correction.text)
	}
}

// #4641: the Shortcuts of Meeting settings are the meeting's own. Adding,
// choosing and removing one there wrote to Transcribe's shortcuts instead,
// so a meeting never got one and a dictation shortcut changed. A second
// Add a shortcut takes another free preset: the meeting's own count too.
// Keys another of the meeting's shortcuts has are refused.
func TestMeetingSettingsShortcuts(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	a.navigate("/meetings")
	a.mvUI.setOpen = true
	frames(tt)
	saved := func() settings.Features { return a.lib.settings.Get().Features }
	transcribe := saved().Transcribe.Hotkeys
	keepsTranscribe := func(step string) {
		t.Helper()
		if hs := saved().Transcribe.Hotkeys; !slices.Equal(hs, transcribe) {
			t.Fatalf("%s changed Transcribe's shortcuts to %+v, want %+v", step, hs, transcribe)
		}
	}

	click(t, tt, "Add a shortcut")
	if hs := saved().Meeting.Hotkeys; len(hs) != 1 {
		t.Fatalf("meeting shortcuts after Add a shortcut: %+v, want one", hs)
	}
	keepsTranscribe("Add a shortcut")
	frames(tt)
	click(t, tt, "Add a shortcut")
	if hs := saved().Meeting.Hotkeys; len(hs) != 2 || hs[1].Keys == hs[0].Keys {
		t.Fatalf("meeting shortcuts after a second Add a shortcut: %+v, want two with different keys", hs)
	}
	keepsTranscribe("A second Add a shortcut")

	// Choose a preset through the select's state, as the Select does. Add a
	// shortcut takes the first free presets, so the last one is a change.
	chosen := keyPresets[len(keyPresets)-1]
	a.fui(hotkey.Meeting).rows[0].sel = uitext.HotkeyText(chosen)
	a.chooseFeatureShortcut(hotkey.Meeting, 0, chosen)
	frames(tt)
	if hs := saved().Meeting.Hotkeys; len(hs) != 2 || hs[0].Keys != chosen {
		t.Fatalf("meeting shortcuts after choosing %s: %+v", chosen, hs)
	}
	keepsTranscribe("Choosing a preset")

	// Shortcut 2's keys for shortcut 1, chosen or typed, are refused: only
	// one of the two could work. The row shows its saved keys again.
	before := saved().Meeting.Hotkeys
	taken := before[1].Keys
	for _, give := range []func(){
		func() {
			a.fui(hotkey.Meeting).rows[0].sel = uitext.HotkeyText(taken)
			a.chooseFeatureShortcut(hotkey.Meeting, 0, taken)
		},
		func() { a.saveFeatureShortcutKeys(hotkey.Meeting, 0, taken) },
	} {
		a.toasts = nil
		give()
		if want := "Shortcut 2 already uses these keys."; !slices.Equal(a.toasts, []string{want}) {
			t.Fatalf("notices %q, want %q", a.toasts, want)
		}
		frames(tt)
		if hs := saved().Meeting.Hotkeys; !slices.Equal(hs, before) {
			t.Fatalf("meeting shortcuts after giving shortcut 1 the keys of shortcut 2: %+v, want %+v", hs, before)
		}
		if got := a.fui(hotkey.Meeting).rows[0].sel; got != uitext.HotkeyText(chosen) {
			t.Fatalf("shortcut 1's row shows %q, want its saved %q", got, uitext.HotkeyText(chosen))
		}
	}

	click(t, tt, "Remove shortcut 1")
	frames(tt)
	click(t, tt, "Remove shortcut 1")
	if hs := saved().Meeting.Hotkeys; len(hs) != 0 {
		t.Fatalf("meeting shortcuts after removing both: %+v, want none", hs)
	}
	keepsTranscribe("Remove shortcut 1")
}

// TestMeetingSpeechSettingsNoModel: with no speech model installed the
// menu reads Automatic and cannot open.
func TestMeetingSpeechSettingsNoModel(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	a.navigate("/meetings")
	a.mvUI.setOpen = true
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
// installed (#4067).
func TestMeetingSettingsAutomaticNamesGatedModel(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.local = &meetingGateLocal{}
	a.prefs.General.MainLanguage = "ja"
	if got := a.meetingSettingsModel().ASRSelected; got != "Automatic (now: Qwen3-ASR 1.7B (8bit))" {
		t.Errorf("main ja: %q", got)
	}
	a.prefs.Features.Meeting.Lang = "zh"
	if got := a.meetingSettingsModel().ASRSelected; got != "Automatic (now: Qwen3-ASR 1.7B (8bit))" {
		t.Errorf("meeting zh without speaker labels: %q", got)
	}
	a.prefs.Features.Meeting.Speakers = true
	if got := a.meetingSettingsModel().ASRSelected; got != "Automatic (now: MOSS-Transcribe-Diarize)" {
		t.Errorf("meeting zh with speaker labels: %q", got)
	}
}

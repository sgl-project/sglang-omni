package main

import (
	"errors"
	"strings"
	"testing"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestVoiceMatchingRequiresConsent(t *testing.T) {
	var a app
	a.prefs.Features.Meeting.LiveSpeakers = true
	a.prefs.Features.Meeting.Speakers = true
	if a.voiceModel.Load() != nil {
		t.Fatal("other speaker options must not grant consent")
	}
	dialog := voiceConsent(nil)
	if dialog.DefaultButton != 0 || dialog.CancelButton != 0 || dialog.CheckboxChecked || dialog.CheckboxLabel == "" {
		t.Fatal("the default must be cancel with an unchecked permission box")
	}
	for _, result := range []mygo.MessageResult{{}, {Button: 1}, {CheckboxChecked: true}, {Button: -1, CheckboxChecked: true}} {
		if voicePermission(result, nil) {
			t.Errorf("unexpected permission from %+v", result)
		}
	}
	if len(dialog.Buttons) != 3 {
		t.Fatal("missing independent segment choice")
	}
	for _, button := range []int{-1, 0, 1, 2, 3} {
		for _, checked := range []bool{false, true} {
			result := mygo.MessageResult{Button: button, CheckboxChecked: checked}
			allowed, independent := voiceSetupChoice(result, nil)
			if allowed != (checked && (button == 1 || button == 2)) || independent != (checked && button == 2) {
				t.Fatalf("setup choice accepted incorrectly: %+v", result)
			}
			if ok, mode := voiceSetupChoice(result, errors.New("canceled")); ok || mode {
				t.Fatal("failed setup granted consent")
			}
			if button == 2 && voicePermission(result, nil) {
				t.Fatal("setup choice leaked into transcript edit consent")
			}
		}
	}
	approved := mygo.MessageResult{Button: 1, CheckboxChecked: true}
	if !voicePermission(approved, nil) || voicePermission(approved, errors.New("dismissed")) {
		t.Fatal("only an explicit successful confirmation should open the model picker")
	}
}

func TestMeetingFillSpeakersReview(t *testing.T) {
	tr := i18n.NewTranslator("en")
	input := meetingDetailStateInput{Meeting: store.Meeting{Status: store.MeetingDone, Audio: "saved"}, CanUseLLM: true}
	for i, label := range []string{"s1", "s1", ""} {
		input.Segments = append(input.Segments, store.MeetingSegment{Source: store.SegmentSystem, Final: true, Speaker: label, StartMS: int64(i) * 3000, EndMS: int64(i+1) * 3000, Text: "speech"})
	}
	view := func() *meetingDetailViewState { return buildMeetingDetailViewState(tr, input) }
	if view().CanFillSpeakers {
		t.Fatal("matching off")
	}
	input.VoiceMatching = true
	if !view().CanFillSpeakers || !view().ShowMore {
		t.Fatal("missing action")
	}
	input.Filling = true
	if s := view(); !s.Filling || s.CanFillSpeakers || s.CanCorrect || s.CanReprocess {
		t.Fatal("conflicting actions")
	}
	input.Filling = false
	input.Correcting = true
	if view().CanFillSpeakers {
		t.Fatal("correction in progress")
	}
	input.Correcting = false
	input.Meeting.Speakers = `{"s1":"Pat"}`
	if view().CanFillSpeakers {
		t.Fatal("manual name")
	}
	d := fillVoiceConsent(nil)
	if d.DefaultButton != 0 || d.CancelButton != 0 || d.CheckboxChecked || d.CheckboxLabel == "" {
		t.Fatal("require explicit permission for retained audio")
	}
	first := fillVoicePreview(nil, []meeting.SpeakerSuggestion{{StartMS: 65000, Speaker: "s17"}}, 0, 2)
	last := fillVoicePreview(nil, []meeting.SpeakerSuggestion{{StartMS: 70000, Speaker: "s18"}}, 1, 2)
	if first.DefaultButton != 0 || last.CancelButton != 0 || first.Buttons[1] == last.Buttons[1] || !strings.Contains(first.Detail, "01:05") || !strings.Contains(first.Detail, "17") || !strings.Contains(last.Detail, "18") {
		t.Fatalf("unexpected review %q %q", first.Detail, last.Detail)
	}
}

func TestShortVoiceReviewDefaultsToSkip(t *testing.T) {
	p := shortVoicePreview(nil, meeting.SpeakerSuggestion{StartMS: 65000, Speaker: "s17", Short: true, Excerpt: "好，谢谢"})
	if p.DefaultButton != 1 || p.CancelButton != 0 || len(p.Buttons) != 3 || p.Buttons[1] != i18n.T("Skip this line") || !strings.Contains(p.Detail, "好，谢谢") || !strings.Contains(p.Detail, "17") {
		t.Fatal(p)
	}
}

func TestShortVoiceReviewPages(t *testing.T) {
	proposals := make([]meeting.SpeakerSuggestion, 18)
	for i := range proposals {
		proposals[i].Short = i != 2
		proposals[i].Excerpt = "short excerpt"
	}
	// Include eight, skip eight, then approve the last line individually.
	calls := 0
	ok := reviewShortVoices(nil, proposals, func(o mygo.MessageOptions) int {
		calls++
		if o.DefaultButton != 1 || o.CancelButton != 0 || strings.Count(o.Detail, "short excerpt") != min(8, 17-8*(calls-1)) {
			t.Fatal(o)
		}
		return []int{2, 1, 2}[calls-1]
	})
	if !ok || calls != 3 {
		t.Fatal(ok, calls)
	}
	for i, p := range proposals {
		if p.Approved != (i < 9 && i != 2 || i == 17) {
			t.Fatal(i, p)
		}
	}
	calls = 0
	if reviewShortVoices(nil, proposals[:2], func(o mygo.MessageOptions) int {
		calls++
		return []int{3, 1, 0}[calls-1]
	}) || calls != 3 || proposals[0].Approved {
		t.Fatal("cancel during individual review")
	}
}

func TestPersonalVoiceAndSummaryOptionsIndependent(t *testing.T) {
	a, _, _ := newTestApp(t)
	if a.personalVoiceFilter() != nil || a.meetingSettingsModel().ExcludeVoiceInputs {
		t.Fatal("must be opt-in")
	}
	dialog := personalConsent(nil)
	if dialog.DefaultButton != 0 || dialog.CancelButton != 0 || dialog.CheckboxChecked || dialog.CheckboxLabel == "" {
		t.Fatal("personal voice requires separate consent")
	}
	a.setExcludeVoiceInputs(true)
	if !a.settings.Get().Features.Meeting.ExcludeVoiceInputs || !a.meetingSettingsModel().ExcludeVoiceInputs || a.personalVoiceFilter() != nil || a.voiceModel.Load() != nil {
		t.Fatal("summary preference changed voice permissions")
	}
	a.setPersonalVoice(false)
	if !a.meetingSettingsModel().ExcludeVoiceInputs {
		t.Fatal("disabling voice filtering changed summaries")
	}
	a.setExcludeVoiceInputs(false)
	if a.settings.Get().Features.Meeting.ExcludeVoiceInputs {
		t.Fatal("summary preference did not reset")
	}
}

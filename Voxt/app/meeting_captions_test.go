package main

import (
	"strconv"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestPresentationStartsWithCaptions(t *testing.T) {
	const raw = "um welcome everyone"
	chat := &fakeChat{text: `{"text":"Welcome, everyone!","translation":"欢迎大家！"}`}
	s := newSessionApp(t, "frame-ms=2", func(p *settings.Settings) {
		m := &p.Features.Meeting
		m.Mode, m.TranslateTarget = "recording", "zh-Hans"
		m.NoFinalPass, m.NoAutoSummary, m.Collapsed = true, true, true
	}, withChat(&fakeLocal{ASRP: fakeStreamer{partial: raw, final: raw}}, chat))
	s.setMeetingPresentation(5)
	if s.prefs.Features.Meeting.PresentationSeconds != 5 {
		t.Fatal("presentation setting was not saved")
	}
	s.startMeeting()
	s.pump("a bilingual caption", func() bool {
		if len(s.meetOvView.Rows) == 0 {
			return false
		}
		r := s.meetOvView.Rows[0]
		if r.Text != "Welcome, everyone!" || r.Translation != "欢迎大家！" {
			t.Fatalf("unexpected audience text: %+v", r)
		}
		return true
	})
	if s.meetSnap.Translate != "zh-Hans" || !s.meetOvView.ShowExpanded || !s.meetOvView.ShowMicrophone || s.meetOvView.ShowSystem {
		t.Fatalf("wrong capture or presentation layout: %+v", s.meetOvView)
	}
	if got := s.meetSnap.Segments[0].Text; got != raw {
		t.Fatalf("presentation changed the transcript to %q", got)
	}
	// Changing the spoken language mid-meeting reaches the stream under way (the 12-14 trial stayed on "en").
	s.setMeetingLanguage("zh")
	s.pump("the stream to reopen in Chinese", func() bool { return s.meetSnap.SpeechLang == "zh" })
	// Captions go on after a pause: the resumed track's speech is captioned too.
	s.meetingPauseResume()
	s.pump("the pause", func() bool { return s.meetSnap.State == meeting.StatePaused && s.meetOvPending == "" })
	before := len(s.meetSnap.Captions)
	s.meetingPauseResume()
	s.pump("a caption after resuming", func() bool {
		return s.meetSnap.State == meeting.StateRecording && len(s.meetSnap.Captions) > before
	})
	s.meetingFinish()
	s.pump("presentation to end", func() bool { return !s.meetSnap.State.Active() || s.meetSnap.State == meeting.StateAsking })
}

func TestPresentationDoesNotExposeDrafts(t *testing.T) {
	s := meeting.Snapshot{
		State: meeting.StateRecording, Presenting: true, CaptionMissed: true,
		Live:     map[meeting.Source]string{meeting.SourceMic: "partial"},
		Segments: []meeting.Segment{{Text: "raw"}},
	}
	if rows := meetingOverlayRows(s); len(rows) != 0 {
		t.Fatalf("exposed ASR after failed caption: %+v", rows)
	}
	s.Captions = []meeting.Caption{{ID: "a", Text: "Hello", Translation: "你好"}, {ID: "b", Text: "again", Translation: "又见面了"}}
	rows := meetingOverlayRows(s)
	// Subtitles show the newest pair alone, unchanged.
	if len(rows) != 1 || rows[0].Key != "b" || rows[0].Text != "again" || rows[0].Translation != "又见面了" {
		t.Fatalf("want only the newest pair, unchanged: %+v", rows)
	}
	if msg := meetingStartProblem(meeting.ErrCaptionModel); strings.Contains(msg, "meeting:") || msg == "" {
		t.Fatalf("missing setup guidance: %q", msg)
	}
}

func TestPresentationFollowsNewestPair(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.meetSnap = meeting.Snapshot{
		ID: "talk", State: meeting.StateRecording, Mode: meeting.ModeRecording, Presenting: true,
		Live: map[meeting.Source]string{meeting.SourceMic: "raw draft"},
	}
	captions := make([]meeting.Caption, 201)
	for i := range captions {
		id := strconv.Itoa(i)
		captions[i] = meeting.Caption{ID: id, Text: "Welcome to the conference, speaker " + id, Translation: "欢迎第 " + id + " 位演讲者"}
	}
	a.syncMeetingOverlay()
	model := a.meetingOverlayModel()
	if model.Layout.Height >= meetingOvMaxFaceH {
		t.Fatalf("presentation overlay %d high, want a subtitle bar under %d", model.Layout.Height, meetingOvMaxFaceH)
	}
	tt := ui.NewTester(a.meetingOverlayView, model.Layout.Width, model.Layout.Height)
	for _, rows := range [][]meeting.Caption{captions[:200], captions[1:]} {
		a.meetSnap.Captions = rows
		a.syncMeetingOverlay()
		frames(tt)
		last := rows[len(rows)-1]
		top, source := tt.Find(last.Text)
		bottom, translated := tt.Find(last.Translation)
		if !source || !translated || top.Y < 0 || top.Y+top.H > bottom.Y || bottom.Y+bottom.H > float32(model.Layout.Height) {
			t.Fatalf("newest pair outside overlay: %+v / %+v in %+v", top, bottom, model.Layout)
		}
		if mid := top.X + top.W/2; top.X < float32(model.Layout.Width)/8 || mid < float32(model.Layout.Width)/2-8 || mid > float32(model.Layout.Width)/2+8 {
			t.Fatalf("subtitle not centred: %+v in width %d", top, model.Layout.Width)
		}
		if _, older := tt.Find(rows[len(rows)-2].Text); older {
			t.Fatal("an older pair shows beside the newest")
		}
		// A subtitle band: one line each, a thin margin, no header unless pointed at.
		if face := a.meetingOverlayModel().Layout.Height - 2*layout.Pad; face >= 90 {
			t.Fatalf("caption band %d high for one line each", face)
		}
		if _, header := tt.Find("Meeting mode"); header {
			t.Fatal("the meeting bar shows over the captions")
		}
		if _, visible := tt.Find("raw draft"); visible {
			t.Fatal("raw draft visible beside the captions")
		}
	}
}

// The 12-14 trial's overlay read "Subtitles" (system audio only) while the
// presenter wanted captions: presenting, the bar names the source and the
// languages, and no option is called "Subtitles".
func TestPresentationOverlayNamesSourceAndLanguages(t *testing.T) {
	translator := i18n.NewTranslator("en")
	s := meeting.Snapshot{State: meeting.StateRecording, Presenting: true, Mode: meeting.ModeRecording, SpeechLang: "zh", Translate: "en"}
	state := buildMeetingOverlayViewState(translator, s, false, 0)
	if state.ModeTitle != "Microphone only · Chinese" || state.TargetTitle != "→ English" {
		t.Fatalf("bar reads %q %q", state.ModeTitle, state.TargetTitle)
	}
	for _, option := range state.Modes {
		if option.Title == "Subtitles" {
			t.Fatalf("the source menu still offers %+v", option)
		}
	}
	if state.ProblemText != "" {
		t.Fatalf("a talk on the microphone warns %q", state.ProblemText)
	}
	s.Mode = meeting.ModeSubtitles
	if got := buildMeetingOverlayViewState(translator, s, false, 0).ProblemText; got != "Captions hear only system audio, not the microphone." {
		t.Fatalf("system audio only warns %q", got)
	}
	s.Mode = meeting.ModeRecording
	s.SpeechLang = ""
	if got := buildMeetingOverlayViewState(translator, s, false, 0).ModeTitle; got != "Microphone only · Automatic" {
		t.Fatalf("detected language reads %q", got)
	}
}

// The 12-15 trial found no way to change the caption language in the card:
// the "→ language" capsule lists the languages, and a pick reaches the setting.
func TestPresentationChangesLanguageInTheCard(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.meetSnap = meeting.Snapshot{ID: "talk", State: meeting.StateRecording, Mode: meeting.ModeRecording, Presenting: true, Translate: "zh-Hans"}
	a.syncMeetingOverlay()
	tt := ui.NewTester(a.meetingOverlayView, 960+2*layout.Pad, meetingOvMaxFaceH+2*layout.Pad)
	frames(tt)
	click := func(label string) {
		t.Helper()
		if err := tt.ClickControl(label); err != nil {
			t.Fatalf("%s: %v (controls %q)", label, err, tt.AccessLabels())
		}
		frames(tt)
	}
	if _, shown := tt.Find("Translate into"); shown {
		t.Fatal("the bar shows over captions nobody points at")
	}
	model := a.meetingOverlayModel()
	tt.Move(float32(model.Layout.Width)/2, float32(model.Layout.Height)/2) // the bar shows on hover
	frames(tt)
	click("Translate into")
	if a.meetOvUI.menu != meetingMenuTarget {
		t.Fatalf("the languages do not open: menu %v", a.meetOvUI.menu)
	}
	click("Japanese")
	if got := a.prefs.Features.Meeting.TranslateTarget; got != "ja" || a.meetOvUI.menu != meetingMenuNone {
		t.Fatalf("picked Japanese: target %q, menu %v", got, a.meetOvUI.menu)
	}
}

// 12-14: the overlay said Subtitles (system audio only) while the list said
// Microphone only, because the stored row keeps the mode a meeting starts in.
func TestMeetingsListShowsTheModeRecordingNow(t *testing.T) {
	stored := store.Meeting{ID: "a", Status: store.MeetingRecording, Mode: store.MeetingModeRecording}
	input := meetingsViewStateInput{List: []store.Meeting{stored},
		Live: meeting.Snapshot{ID: "a", State: meeting.StateRecording, Mode: meeting.ModeSubtitles}}
	var row *meetingRowViewState
	for _, item := range buildMeetingsViewState(i18n.NewTranslator("en"), input).Items {
		if item.Meeting != nil {
			row = item.Meeting
		}
	}
	if row == nil || row.ModeCode != string(store.MeetingModeSubtitles) || row.Snippet != "System audio only" {
		t.Fatalf("list row: %+v", row)
	}
}

// 12-15: captions had no entry of their own: Start captions opens a
// meeting as captions with Presentation captions off.
func TestStartCaptionsShowsCaptions(t *testing.T) {
	const raw = "um welcome everyone"
	chat := &fakeChat{text: `{"text":"Welcome, everyone!","translation":"欢迎大家！"}`}
	s := newSessionApp(t, "frame-ms=2", func(p *settings.Settings) {
		m := &p.Features.Meeting
		m.Mode, m.TranslateTarget = "recording", "zh-Hans"
		m.NoFinalPass, m.NoAutoSummary = true, true
	}, withChat(&fakeLocal{ASRP: fakeStreamer{partial: raw, final: raw}}, chat))
	s.startCaptions()
	s.pump("captions from Start captions", func() bool { return s.meetSnap.Presenting && len(s.meetOvView.Rows) > 0 })
	s.meetingFinish()
	s.pump("the meeting to end", func() bool { return !s.meetSnap.State.Active() || s.meetSnap.State == meeting.StateAsking })
}

// The caption band keeps the height of its tallest pair in a meeting, so a
// short line after a long one does not make the window jump.
func TestCaptionBandDoesNotShrink(t *testing.T) {
	a, _, _ := newTestApp(t)
	long := strings.Repeat("a long sentence the speaker keeps going with ", 6)
	a.meetSnap = meeting.Snapshot{ID: "talk", State: meeting.StateRecording, Mode: meeting.ModeRecording, Presenting: true,
		Captions: []meeting.Caption{{ID: "1", Text: long, Translation: long}}}
	a.syncMeetingOverlay()
	tall := a.meetingOverlayModel().Layout.Height
	a.meetSnap.Captions = append(a.meetSnap.Captions, meeting.Caption{ID: "2", Text: "Short.", Translation: "短。"})
	a.syncMeetingOverlay()
	if got := a.meetingOverlayModel().Layout.Height; got != tall {
		t.Fatalf("band went from %d to %d high", tall, got)
	}
	a.meetSnap = meeting.Snapshot{ID: "next", State: meeting.StateRecording, Mode: meeting.ModeRecording, Presenting: true,
		Captions: []meeting.Caption{{ID: "3", Text: "Short.", Translation: "短。"}}}
	a.syncMeetingOverlay()
	if got := a.meetingOverlayModel().Layout.Height; got >= tall {
		t.Fatalf("the next meeting kept the last one's height %d", got)
	}
	// Review of #5312: a band made wider kept the height of its narrow lines.
	a.meetSnap.Captions = []meeting.Caption{{ID: "4", Text: long, Translation: long}}
	a.prefs.Features.CardFrames = map[string]settings.CardFrame{"presentation": {W: 600, H: 1}}
	a.syncMeetingOverlay()
	narrow := a.meetingOverlayModel().Layout.Height
	a.meetSnap.Captions = append(a.meetSnap.Captions, meeting.Caption{ID: "5", Text: "Short.", Translation: "短。"})
	a.prefs.Features.CardFrames["presentation"] = settings.CardFrame{W: 1400, H: 1}
	a.syncMeetingOverlay()
	if got := a.meetingOverlayModel().Layout.Height; got >= narrow {
		t.Fatalf("widened band stayed %d high (narrow %d)", got, narrow)
	}
}

// Before the first caption the band is short; a warning shown on hover
// still fits in it.
func TestCaptionBandFitsItsWarning(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.meetSnap = meeting.Snapshot{ID: "talk", State: meeting.StateRecording, Mode: meeting.ModeSubtitles, Presenting: true}
	a.syncMeetingOverlay()
	model := a.meetingOverlayModel()
	tt := ui.NewTester(a.meetingOverlayView, model.Layout.Width, model.Layout.Height)
	frames(tt)
	tt.Move(float32(model.Layout.Width)/2, float32(model.Layout.Height)/2)
	frames(tt)
	r, ok := tt.Find("Captions hear only system audio, not the microphone.")
	if !ok {
		t.Fatalf("no warning on hover: %q", tt.Texts())
	}
	if bottom := r.Y + r.H; bottom > float32(model.Layout.Height-layout.Pad) {
		t.Fatalf("warning ends at %v, past the band's %d", bottom, model.Layout.Height-layout.Pad)
	}
}

// A paused talk keeps its last caption up, marked Paused.
func TestCaptionBandSaysPaused(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.meetSnap = meeting.Snapshot{ID: "talk", State: meeting.StatePaused, Mode: meeting.ModeRecording, Presenting: true,
		Captions: []meeting.Caption{{ID: "1", Text: "Welcome.", Translation: "欢迎。"}}}
	a.syncMeetingOverlay()
	model := a.meetingOverlayModel()
	tt := ui.NewTester(a.meetingOverlayView, model.Layout.Width, model.Layout.Height)
	frames(tt)
	if !tt.HasText("Paused") || !tt.HasText("Welcome.") {
		t.Fatalf("paused band shows %q", tt.Texts())
	}
	// 12-15 on the real app: the corner marks sat on the band's rounded edge.
	if r, _ := tt.Find("Paused"); r.Y < float32(layout.Pad+8) || r.X+r.W > float32(model.Layout.Width-layout.Pad-8) {
		t.Fatalf("Paused at %+v, on the band's edge", r)
	}
	a.meetSnap.Captions = nil // paused before the first caption: not Listening…
	a.syncMeetingOverlay()
	frames(tt)
	if !tt.HasText("Paused") || tt.HasText("Listening…") {
		t.Fatalf("paused empty band shows %q", tt.Texts())
	}
	a.meetSnap.State = meeting.StateRecording
	a.syncMeetingOverlay()
	frames(tt)
	if tt.HasText("Paused") {
		t.Fatal("Paused while recording")
	}
}

// 12-15: over the captions the hover bar left half a line showing under it.
// It takes their place, inside the band.
func TestCaptionBandHoverShowsBarNotHalfALine(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.meetSnap = meeting.Snapshot{ID: "talk", State: meeting.StateRecording, Mode: meeting.ModeRecording, Presenting: true, Translate: "zh-Hans",
		Captions: []meeting.Caption{{ID: "1", Text: "Everything runs here.", Translation: "一切都在这里运行。"}}}
	a.syncMeetingOverlay()
	model := a.meetingOverlayModel()
	tt := ui.NewTester(a.meetingOverlayView, model.Layout.Width, model.Layout.Height)
	frames(tt)
	tt.Move(float32(model.Layout.Width)/2, float32(model.Layout.Height)/2)
	frames(tt)
	if tt.HasText("一切都在这里运行。") {
		t.Fatal("the caption shows under the hover bar")
	}
	if r, ok := tt.Find("Translate into"); !ok || r.Y < float32(layout.Pad) {
		t.Fatalf("bar at %+v (shown %v), above the band", r, ok)
	}
}

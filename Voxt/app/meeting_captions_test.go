package main

import (
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestPresentationStartsWithCaptions(t *testing.T) {
	const raw = "um welcome everyone"
	chat := &fakeChat{text: "欢迎大家！", texts: []string{"Welcome, everyone!", "欢迎大家！"}}
	s := newSessionApp(t, "frame-ms=2", func(p *settings.Settings) {
		p.Features.Transcribe.Cleanup = true
		m := &p.Features.Meeting
		m.Mode, m.TranslateTarget = "captions", "zh-Hans"
		m.NoFinalPass, m.NoAutoSummary = true, true
	}, withChat(&fakeLocal{ASRP: fakeStreamer{partial: raw, final: raw}}, chat))
	s.updateSettings(func(p *settings.Settings) { p.Features.Meeting.PresentationSeconds = 5 }) // only in the settings file
	s.startMeeting()
	s.pump("a bilingual caption", func() bool {
		if len(s.meetOvView.Rows) == 0 {
			return false
		}
		r := s.meetOvView.Rows[0]
		if r.Text == raw && r.Translation == "" {
			return false // as it was heard, until its edit and translation are there
		}
		if r.Text != "Welcome, everyone!" || r.Translation != "欢迎大家！" {
			t.Fatalf("unexpected audience text: %+v", r)
		}
		return true
	})
	if s.meetSnap.Translate != "zh-Hans" || s.meetOvView.Shape != meetingShapeStrip || s.meetSnap.Mode != meeting.ModeCaptions {
		t.Fatalf("wrong capture or presentation layout: %+v", s.meetOvView)
	}
	if got := s.meetSnap.Segments[0].Text; got != raw {
		t.Fatalf("presentation changed the transcript to %q", got)
	}
	// Changing the spoken language mid-meeting reaches the stream under way (the 12-14 trial stayed on "en").
	s.updateSettings(func(p *settings.Settings) { p.Features.Meeting.Lang = "zh" })
	s.meetMgr.SetSpeechLang(s.meetingLang())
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

// 12-14: the overlay said Subtitles (system audio only) while the list said
// Microphone only, because the stored row keeps the mode a meeting starts in.
func TestMeetingsListShowsTheModeRecordingNow(t *testing.T) {
	stored := store.Meeting{ID: "a", Status: store.MeetingRecording, Mode: store.MeetingModeRecording}
	input := meetingsViewStateInput{List: []store.Meeting{stored},
		Live: meeting.Snapshot{ID: "a", State: meeting.StateRecording, Mode: meeting.ModeCaptions, Presenting: true}}
	var row *meetingRowViewState
	for _, item := range buildMeetingsViewState(i18n.NewTranslator("en"), input).Items {
		if item.Meeting != nil {
			row = item.Meeting
		}
	}
	// Captions are stored as a meeting; its icon is Subtitles' while it records.
	if row == nil || row.ModeCode != string(meeting.ModeCaptions) || row.Snippet != "Microphone and system audio" {
		t.Fatalf("list row: %+v", row)
	}
	// 12-16 on the real app: started as System audio only, switched to
	// Meeting, the row still said System audio only.
	input.List[0].Mode, input.Live.Mode, input.Live.Presenting = store.MeetingModeSubtitles, meeting.ModeMeeting, false
	for _, item := range buildMeetingsViewState(i18n.NewTranslator("en"), input).Items {
		if item.Meeting != nil && item.Meeting.Snippet != "Microphone and system audio" {
			t.Fatalf("after switching to Meeting the row reads %q", item.Meeting.Snippet)
		}
	}
}

// Start meeting is as before captions, whatever the caption length: no
// captions, and its language kept when Settings changes midway. (The list
// row follows the live mode: TestMeetingsListShowsTheModeRecordingNow.)
func TestStartMeetingIsUnchangedByCaptions(t *testing.T) {
	const raw = "um welcome everyone"
	s := newSessionApp(t, "frame-ms=2", func(p *settings.Settings) {
		m := &p.Features.Meeting
		m.Mode, m.TranslateTarget, m.PresentationSeconds = "recording", "zh-Hans", 5
		m.NoFinalPass, m.NoAutoSummary = true, true
	}, withChat(&fakeLocal{ASRP: fakeStreamer{partial: raw, final: raw}}, &fakeChat{}))
	s.startMeeting()
	s.pump("a meeting", func() bool { return s.meetSnap.State == meeting.StateRecording && len(s.meetSnap.Segments) > 0 })
	if s.meetSnap.Presenting || s.meetSnap.Translate != "" {
		t.Fatalf("Start meeting started captions: %+v", s.meetSnap)
	}
	s.updateSettings(func(p *settings.Settings) { p.Features.Meeting.Lang = "zh" })
	if got := s.meetMgr.SpokenLang("en"); got != "en" {
		t.Fatalf("the meeting under way took the new language %q", got)
	}
	s.meetingFinish()
	s.pump("the meeting to end", func() bool { return !s.meetSnap.State.Active() || s.meetSnap.State == meeting.StateAsking })
}

// 12-16: captions had a Start button of their own beside Start meeting.
// They are the meeting's other view: the card turns them on and off, and
// keeps the mode and the language for the next meeting.
func TestModeMenuSwitchesTheMeetingsView(t *testing.T) {
	const raw = "um welcome everyone"
	chat := &fakeChat{text: "欢迎大家！", texts: []string{"Welcome, everyone!", "欢迎大家！"}}
	s := newSessionApp(t, "frame-ms=2", func(p *settings.Settings) {
		m := &p.Features.Meeting
		m.Mode, m.TranslateTarget = "recording", "zh-Hans"
		m.NoFinalPass, m.NoAutoSummary = true, true
	}, withChat(&fakeLocal{ASRP: fakeStreamer{partial: raw, final: raw}}, chat))
	s.startMeeting()
	s.pump("the meeting", func() bool { return s.meetSnap.State == meeting.StateRecording })
	if s.meetSnap.Presenting {
		t.Fatal("Start meeting opened captions")
	}
	s.meetingSetModeID("captions")
	s.pump("captions", func() bool { return s.meetSnap.Presenting && len(s.meetOvView.Rows) > 0 })
	saved := func() string { return s.prefs.Features.Meeting.Mode }
	lines := func() bool { return s.prefs.Features.Meeting.TranslateLines }
	s.pump("captions to be the next meeting's mode", func() bool { return saved() == "captions" })
	s.meetingSetModeID("meeting")
	s.pump("the meeting, still translated", func() bool {
		return !s.meetSnap.Presenting && s.meetSnap.Mode == meeting.ModeMeeting && s.meetSnap.Translate == "zh-Hans" && saved() == "meeting" && lines()
	})
	s.meetingSetTargetID("")
	if s.meetSnap = s.meetMgr.Current(); s.meetSnap.Translate != "" || saved() != "meeting" || lines() || s.prefs.Features.Meeting.TranslateTarget != "zh-Hans" {
		t.Fatalf("Don’t translate: into %q, saved %+v", s.meetSnap.Translate, s.prefs.Features.Meeting)
	}
	s.meetingSetTargetID("ja")
	if s.meetSnap = s.meetMgr.Current(); s.meetSnap.Translate != "ja" || saved() != "meeting" || !lines() || s.prefs.Features.Meeting.TranslateTarget != "ja" {
		t.Fatalf("Japanese: into %q, saved %+v", s.meetSnap.Translate, s.prefs.Features.Meeting)
	}
	auto, _ := s.automaticMeetingTarget()
	s.meetingSetTargetID(meetingTargetAuto)
	if s.meetSnap = s.meetMgr.Current(); s.meetSnap.Translate != auto || !s.meetSnap.AutomaticTarget || !lines() || s.prefs.Features.Meeting.TranslateTarget != "" {
		t.Fatalf("Automatic: into %q, want %q, saved %+v", s.meetSnap.Translate, auto, s.prefs.Features.Meeting)
	}
	s.rebuildMeetingOverlay()
	if targets := s.meetOvView.Targets; targets[0].Selected || !targets[1].Selected || targets[1].ID != meetingTargetAuto {
		t.Fatalf("the menu: %+v", targets)
	}
	s.meetingSetTargetID("ja")
	s.meetingSetModeID("recording")
	s.pump("the microphone alone, not translated", func() bool {
		return s.meetSnap.Mode == meeting.ModeRecording && s.meetSnap.Translate == "" && saved() == "recording"
	})
	if s.notice == nil || s.notice.text != "Only your microphone is recorded from now on" {
		t.Fatalf("a voice memo from now on: notice %+v", s.notice)
	}
	s.meetingSetModeID("meeting")
	s.pump("both sides, translated as before", func() bool {
		return s.meetSnap.Mode == meeting.ModeMeeting && s.meetSnap.Translate == "ja" && saved() == "meeting"
	})
	if s.notice == nil || s.notice.text != "Recording you and the other apps from now on" {
		t.Fatalf("both sides from now on: notice %+v", s.notice)
	}
	s.meetingFinish()
	s.pump("the meeting to end", func() bool { return !s.meetSnap.State.Active() || s.meetSnap.State == meeting.StateAsking })
}

// meetingSteps is an app with mode and lines saved before it started. do takes
// a step and runs all that the app posted, so that the next step meets no older
// state. toMeeting switches the card to Meeting, whose lines then go into want.
func meetingSteps(t *testing.T, mode meeting.Mode, lines bool) (s *sessionApp, do func(step func()), toMeeting func(want string)) {
	t.Helper()
	s = newSessionApp(t, "frame-ms=2", func(p *settings.Settings) {
		m := &p.Features.Meeting
		m.Mode, m.TranslateLines, m.TranslateTarget = string(mode), lines, "zh-Hans"
		m.NoFinalPass, m.NoAutoSummary = true, true
	}, withChat(&fakeLocal{ASRP: fakeStreamer{partial: "hello", final: "hello"}}, &fakeChat{text: "你好"}))
	do = func(step func()) {
		step()
		ran := false
		s.post(func() { ran = true })
		s.pump("what the step posted", func() bool { return ran })
	}
	toMeeting = func(want string) {
		t.Helper()
		do(func() { s.meetingSetModeID("meeting") })
		if got, saved := s.meetSnap, s.prefs.Features.Meeting.TranslateLines; got.Mode != meeting.ModeMeeting || got.Translate != want || saved != (want != "") {
			t.Fatalf("mode %q is translated into %q, saved as %v; want Meeting into %q", got.Mode, got.Translate, saved, want)
		}
	}
	return s, do, toMeeting
}

// Meeting's lines are translated as last chosen for it, not as the card shows
// before. The switch turned a saved choice off after a restart, and after a
// call went by the choice before it.
func TestMeetingIsTranslatedAsLastChosen(t *testing.T) {
	for _, before := range []meeting.Mode{meeting.ModeRecording, meeting.ModeCaptions} {
		t.Run(string(before), func(t *testing.T) {
			s, do, toMeeting := meetingSteps(t, before, true)
			thenMeeting := func(want string) {
				t.Helper()
				do(s.startMeeting)
				if want != "" { // subtitles before it are always the opposite
					do(func() { s.meetingSetTargetID("") })
				}
				toMeeting(want)
				do(func() { s.meetingSetModeID(string(before)) })
				do(s.meetingDiscard)
			}
			thenMeeting("zh-Hans") // as saved before Voxt started
			for _, target := range []string{"", "ja"} {
				do(func() { s.startMeetingFor("us.zoom.xos") }) // a call: a Meeting, whatever the last mode
				do(func() { s.meetingSetTargetID(target) })
				do(s.meetingDiscard)
				thenMeeting(target)
			}
		})
	}
}

// A switch is no choice: a voice memo that became a Meeting, not translated,
// does not turn off the translation of subtitles that become one later.
func TestMeetingKeepsTheSubtitlesTranslationWithNoneChosen(t *testing.T) {
	s, do, toMeeting := meetingSteps(t, meeting.ModeRecording, false)
	do(s.startMeeting)
	toMeeting("")
	do(s.meetingDiscard)
	do(s.startOfferedCaptions)
	toMeeting("zh-Hans")
	do(s.meetingDiscard)
}

// Review, 12-16: with no meeting model, switching Recording to Subtitles
// showed the setup error but still added system audio. The switch checks
// the model first: on failure the meeting records as it did.
func TestFailedSubtitlesSwitchKeepsTheCapture(t *testing.T) {
	s := newSessionApp(t, "frame-ms=2", func(p *settings.Settings) {
		m := &p.Features.Meeting
		m.Mode, m.TranslateTarget = "recording", "zh-Hans"
		m.NoFinalPass, m.NoAutoSummary, m.Collapsed = true, true, true
	}, &fakeLocal{ASRP: fakeStreamer{partial: "hello", final: "hello"}})
	s.startMeeting()
	s.pump("the meeting to record", func() bool { return s.meetSnap.State == meeting.StateRecording })
	s.meetingSetModeID(string(meeting.ModeCaptions))
	s.drain(200 * time.Millisecond)
	if got := s.meetMgr.Current(); got.Mode != meeting.ModeRecording || got.Presenting || s.meetOvView.Problem == nil {
		t.Fatalf("after a failed switch: mode %s, captions %v, card problem %+v", got.Mode, got.Presenting, s.meetOvView.Problem)
	}
	s.meetingFinish()
}

// Review, 12-16: Subtitles saved before captions meant system audio only;
// after the upgrade it opened the microphone and sent phrases to the model.
// That choice still records system audio alone, without captions,
// until the user picks another.
func TestSubtitlesSavedBeforeCaptionsStaySystemOnly(t *testing.T) {
	s := newSessionApp(t, "frame-ms=2", func(p *settings.Settings) {
		m := &p.Features.Meeting
		m.Mode, m.TranslateTarget = "subtitles", "zh-Hans"
		m.NoFinalPass, m.NoAutoSummary, m.Collapsed = true, true, true
	}, withChat(&fakeLocal{ASRP: fakeStreamer{partial: "hello", final: "hello"}}, &fakeChat{text: "{}"}))
	s.startMeeting()
	s.pump("the meeting to record", func() bool { return s.meetSnap.State == meeting.StateRecording })
	if got := s.meetMgr.Current(); got.Mode != meeting.ModeSubtitles || got.Presenting {
		t.Fatalf("an old Subtitles choice recorded as mode %s, captions %v", got.Mode, got.Presenting)
	}
	s.meetingFinish()
}

// A call that is detected is a Meeting whatever was last picked by hand,
// which stays; one started by hand is a Meeting too before the first pick.
func TestMeetingIsNoVoiceMemoUnasked(t *testing.T) {
	s := meetingOfWords(t, "let us begin the weekly meeting now", func(st *settings.Settings) { st.Features.Meeting.Mode = "" })
	s.startMeetingFor("us.zoom.xos")
	s.pump("the meeting", func() bool { return s.meetSnap.State == meeting.StateRecording })
	if s.meetSnap.Mode != meeting.ModeMeeting || s.prefs.Features.Meeting.Mode != "" {
		t.Fatalf("detected: records %q, saved %q", s.meetSnap.Mode, s.prefs.Features.Meeting.Mode)
	}
	s.meetingDiscard()
	s.pump("discarded", func() bool { return s.meetSnap.State == meeting.StateIdle })
	s.startMeeting()
	s.pump("the meeting by hand", func() bool { return s.meetSnap.State == meeting.StateRecording })
	if s.meetSnap.Mode != meeting.ModeMeeting {
		t.Fatalf("started by hand: records %q", s.meetSnap.Mode)
	}
	s.meetingDiscard()
	s.pump("discarded", func() bool { return s.meetSnap.State == meeting.StateIdle })
}

// Subtitles show a line as soon as it is said; the translation before it
// stays, for two lines at most, until its own is there.
func TestCaptionRowsShowTheOriginalFirst(t *testing.T) {
	done := meeting.Caption{ID: "a", Text: "Hello", Translation: "你好"}
	b, c, d := meeting.Caption{ID: "b", Text: "two"}, meeting.Caption{ID: "c", Text: "three"}, meeting.Caption{ID: "d", Text: "four"}
	same := meeting.Caption{ID: "s", Text: "已经是中文", Translation: "已经是中文"}
	for _, test := range []struct {
		name            string
		captions        []meeting.Caption
		only            bool
		key, text, tran string
	}{
		{"the first", []meeting.Caption{b}, false, "b", "two", ""},
		{"one behind", []meeting.Caption{done, b}, false, "b", "two", "你好"},
		{"three behind", []meeting.Caption{done, b, c, d}, false, "d", "four", ""},
		{"said in the language", []meeting.Caption{same, b}, false, "b", "two", ""},
		{"the translation alone", []meeting.Caption{done, b, c, d}, true, "a", "你好", ""},
		{"alone, none yet", []meeting.Caption{b}, true, "", "", ""},
	} {
		state := buildMeetingOverlayViewState(i18n.NewTranslator("en"), meeting.Snapshot{State: meeting.StateRecording, Mode: meeting.ModeCaptions, Presenting: true,
			Translate: "zh-Hans", Captions: test.captions}, meetingCardInput{OnlyTranslation: test.only})
		var got meetingOverlayTranscriptRow
		if len(state.Rows) > 0 {
			got = state.Rows[0]
		}
		if got.Key != test.key || got.Text != test.text || got.Translation != test.tran || len(state.Rows) == 0 && state.Note != "Listening…" {
			t.Errorf("%s: %+v, note %q", test.name, state.Rows, state.Note)
		}
	}
}

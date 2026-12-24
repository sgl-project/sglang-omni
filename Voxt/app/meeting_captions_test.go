package main

import (
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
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
	if s.meetSnap.Translate != "zh-Hans" || !s.meetOvView.ShowExpanded || !s.meetOvView.ShowMicrophone || !s.meetOvView.ShowSystem {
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

// 12-16: the captions' bar read differently from the card's. It is the
// card's bar, with the captions' language beside the source.
func TestCaptionBarIsTheCardBar(t *testing.T) {
	translator := i18n.NewTranslator("en")
	s := meeting.Snapshot{State: meeting.StateRecording, Presenting: true, Mode: meeting.ModeRecording, SpeechLang: "zh", Translate: "en"}
	state := buildMeetingOverlayViewState(translator, s, false, 0)
	card := s
	card.Presenting = false
	plain := buildMeetingOverlayViewState(translator, card, false, 0)
	if state.ModeTitle != "Subtitles" || plain.ModeTitle != "Recording" || len(state.Modes) != 3 || !state.Modes[1].Selected || state.TargetTitle != "→ English" {
		t.Fatalf("captions' bar %q %+v %q, the card's %q %+v", state.ModeTitle, state.Modes, state.TargetTitle, plain.ModeTitle, plain.Modes)
	}
	if state.ProblemText != "" {
		t.Fatalf("a talk on the microphone warns %q", state.ProblemText)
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
		Live: meeting.Snapshot{ID: "a", State: meeting.StateRecording, Mode: meeting.ModeCaptions, Presenting: true}}
	var row *meetingRowViewState
	for _, item := range buildMeetingsViewState(i18n.NewTranslator("en"), input).Items {
		if item.Meeting != nil {
			row = item.Meeting
		}
	}
	// Captions are stored as a meeting: the same two sources.
	if row == nil || row.ModeCode != string(store.MeetingModeMeeting) || row.Snippet != "Microphone and system audio" {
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
	s.setMeetingLanguage("zh")
	if got := s.meetMgr.SpokenLang("en"); got != "en" {
		t.Fatalf("the meeting under way took the new language %q", got)
	}
	s.meetingFinish()
	s.pump("the meeting to end", func() bool { return !s.meetSnap.State.Active() || s.meetSnap.State == meeting.StateAsking })
}

// 12-16: captions had a Start button of their own beside Start meeting.
// They are the meeting's other view: the card turns them on and off.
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
	if s.meetSnap.Translate != "" {
		t.Fatal("switching views turned translation on")
	}
	s.meetingSetTargetID("on")
	s.pump("automatic subtitles", func() bool {
		return s.meetSnap.AutomaticTarget && s.meetOvView.Targets[0].ID == "auto" && s.meetOvView.Targets[0].Selected
	})
	if got := s.prefs.Features.Meeting.TranslateTarget; got != "zh-Hans" {
		t.Fatalf("automatic action overwrote saved target: %q", got)
	}
	s.meetingSetTargetID("auto")
	s.pump("automatic off", func() bool { return s.meetSnap.Translate == "" })
	s.meetingSetTargetID("zh-Hans")
	s.pump("bilingual subtitles", func() bool { return s.meetSnap.Presenting && s.meetSnap.Translate == "zh-Hans" })
	s.meetingSetModeID("meeting")
	s.pump("live translation", func() bool {
		return !s.meetSnap.Presenting && s.meetSnap.Mode == meeting.ModeMeeting && s.meetSnap.Translate == "zh-Hans"
	})
	s.meetingSetTargetID("zh-Hans")
	s.pump("the meeting", func() bool { return s.meetSnap.Translate == "" && meetingModeOf(s.meetSnap) == meeting.ModeMeeting })
	s.meetingSetTargetID("on")
	s.pump("automatic meeting", func() bool { return s.meetSnap.AutomaticTarget })
	s.meetingSetTargetID("off")
	s.pump("translation off", func() bool { return s.meetSnap.Translate == "" })
	s.meetingFinish()
	s.pump("the meeting to end", func() bool { return !s.meetSnap.State.Active() || s.meetSnap.State == meeting.StateAsking })
}

// 12-16 on the real app: one long caption kept the band tall, with wide
// empty margins, for the rest of the talk. The band fits the caption it shows.
func TestCaptionBandFitsItsCaption(t *testing.T) {
	a, _, _ := newTestApp(t)
	long := strings.Repeat("a long sentence the speaker keeps going with ", 6)
	a.meetSnap = meeting.Snapshot{ID: "talk", State: meeting.StateRecording, Mode: meeting.ModeRecording, Presenting: true,
		Captions: []meeting.Caption{{ID: "1", Text: long, Translation: long}}}
	a.syncMeetingOverlay()
	tall := a.meetingOverlayModel().Layout.Height
	a.meetSnap.Captions = append(a.meetSnap.Captions, meeting.Caption{ID: "2", Text: "Short.", Translation: "短。"})
	a.syncMeetingOverlay()
	short := a.meetingOverlayModel().Layout.Height
	if want := captionBandHeight(a.meetOvView.Rows, captionDefaultW, captionFull, a.meetOvView.CaptionFont) + 2*layout.Pad; short >= tall || short != want {
		t.Fatalf("a short caption after a long one: %d high, want %d (long %d)", short, want, tall)
	}
}

// 12-16: the band's edges moved only its width; a dragged height snapped
// back. It resizes as other cards do, and a taller band keeps its height.
func TestCaptionBandResizesFromItsEdges(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.meetSnap = meeting.Snapshot{ID: "talk", State: meeting.StateRecording, Mode: meeting.ModeRecording, Presenting: true,
		Captions: []meeting.Caption{{ID: "1", Text: "Short.", Translation: "短。"}}}
	a.syncMeetingOverlay()
	before := a.meetingOverlayModel().Layout
	a.resizeMeetingCard(cardEdgeRight|cardEdgeBottom, -200, 60)
	a.endMeetingCardResize()
	after := a.meetingOverlayModel().Layout
	if after.Width != before.Width-200 || after.Height != before.Height+60 {
		t.Fatalf("dragged by -200x60: %+v, from %+v", after, before)
	}
	a.resizeMeetingCard(cardEdgeTop, 0, 5000)
	if l := a.meetingOverlayModel().Layout; l.Height != captionBandHeight(a.meetOvView.Rows, after.Width-2*layout.Pad, captionFull, a.meetOvView.CaptionFont)+2*layout.Pad {
		t.Fatalf("dragged past the smallest: %+v", l)
	}
}

// hoverBand points at the middle of the band and draws it at the size the
// hover gives it.
func hoverBand(a *app) (*ui.Tester, meetingOverlayModel) {
	model := a.meetingOverlayModel()
	tt := ui.NewTester(a.meetingOverlayView, model.Layout.Width, model.Layout.Height)
	frames(tt)
	tt.Move(float32(model.Layout.Width)/2, float32(model.Layout.Height)/2)
	frames(tt)
	model = a.meetingOverlayModel()
	tt.SetSize(model.Layout.Width, model.Layout.Height)
	frames(tt)
	return tt, model
}

// Before the first caption the band is short; a warning shown on hover
// still fits in it.
func TestCaptionBandFitsItsWarning(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.meetSnap = meeting.Snapshot{ID: "talk", State: meeting.StateRecording, Mode: meeting.ModeCaptions, Presenting: true, CaptionMissed: true}
	a.syncMeetingOverlay()
	tt, model := hoverBand(a)
	r, ok := tt.Find("A caption was skipped. Check the meeting language model and connection.")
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

// 12-16 on the real app: on hover the bar took the captions' place in a
// band kept tall, half of it empty. The bar goes above the captions, which
// stay in sight, and the band grows by the bar only.
func TestCaptionBandHoverKeepsTheCaptions(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.meetSnap = meeting.Snapshot{ID: "talk", State: meeting.StateRecording, Mode: meeting.ModeRecording, Presenting: true, Translate: "zh-Hans",
		Captions: []meeting.Caption{{ID: "1", Text: "Everything runs here.", Translation: "一切都在这里运行。"}}}
	a.syncMeetingOverlay()
	idle := a.meetingOverlayModel().Layout.Height
	tt, model := hoverBand(a)
	if model.Layout.Height != idle+captionBarH {
		t.Fatalf("hovered band %d high, want %d", model.Layout.Height, idle+captionBarH)
	}
	bar, ok := tt.Find("Translate into")
	text, shown := tt.Find("一切都在这里运行。")
	if !ok || !shown || bar.Y+bar.H > text.Y || text.Y+text.H > float32(model.Layout.Height-layout.Pad) {
		t.Fatalf("bar %+v (%v), caption %+v (%v) in a band %d high", bar, ok, text, shown, model.Layout.Height)
	}
}

// 12-16: collapsed, the band showed no captions. It is a narrow band in
// smaller type, the collapsed controls above it on hover.
func TestCaptionBandCollapsedShowsCaptions(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.meetSnap = meeting.Snapshot{ID: "talk", State: meeting.StateRecording, Mode: meeting.ModeRecording, Presenting: true, Translate: "zh-Hans",
		Captions: []meeting.Caption{{ID: "1", Text: "Everything runs here.", Translation: "一切都在这里运行。"}}}
	a.setMeetingOverlayCollapsed(true)
	model := a.meetingOverlayModel()
	if model.Layout.Width != captionCompactW+2*layout.Pad || model.ShowExpanded {
		t.Fatalf("collapsed band: %+v", model)
	}
	tt := ui.NewTester(a.meetingOverlayView, model.Layout.Width, model.Layout.Height)
	frames(tt)
	if !tt.HasText("Everything runs here.") || !tt.HasText("一切都在这里运行。") {
		t.Fatalf("collapsed band shows %q", tt.Texts())
	}
	tt, model = hoverBand(a)
	if !tt.HasText("一切都在这里运行。") || model.Layout.Width != captionCompactW+2*layout.Pad {
		t.Fatalf("hovered collapsed band shows %q at %+v", tt.Texts(), model.Layout)
	}
}

// Review of #5312: collapsed in Meeting mode, the band's Pause, End and
// Expand fell outside it; with a short caption, Cancel meeting's dialog
// lost its buttons. Each control is in the window, at its size.
func TestCaptionBandKeepsItsButtonsInSight(t *testing.T) {
	inside := func(tt *ui.Tester, model meetingOverlayModel, labels ...string) {
		t.Helper()
		for _, label := range labels {
			r, ok := tt.Find(label)
			if !ok || r.W == 0 || r.H == 0 || r.X+r.W > float32(model.Layout.Width) || r.Y+r.H > float32(model.Layout.Height) {
				t.Errorf("%s at %+v in %dx%d", label, r, model.Layout.Width, model.Layout.Height)
			}
		}
	}
	a, _, _ := newTestApp(t)
	a.meetSnap = meeting.Snapshot{ID: "talk", State: meeting.StateRecording, Mode: meeting.ModeMeeting, Presenting: true, Translate: "zh-Hans",
		Captions: []meeting.Caption{{ID: "1", Text: "Short.", Translation: "短。"}}}
	a.setMeetingOverlayCollapsed(true)
	tt, model := hoverBand(a)
	inside(tt, model, "Pause meeting", "End meeting", "Expand")
	b, _, _ := newTestApp(t)
	b.meetSnap = a.meetSnap
	b.meetSnap.Mode = meeting.ModeRecording
	b.setMeetingOverlayCollapsed(false)
	b.requestMeetingDiscard()
	model = b.meetingOverlayModel()
	tt = ui.NewTester(b.meetingOverlayView, model.Layout.Width, model.Layout.Height)
	frames(tt)
	inside(tt, model, "Keep recording", "Cancel meeting")
	// Review, 12-16: expanded and narrowed to the least, the bar put Pause,
	// End, More and Collapse outside the window.
	c, _, _ := newTestApp(t)
	c.meetSnap = a.meetSnap
	c.setMeetingOverlayCollapsed(false)
	c.resizeMeetingCard(cardEdgeRight, -2000, 0)
	c.endMeetingCardResize()
	tt, model = hoverBand(c)
	inside(tt, model, "Pause meeting", "End meeting", "More", "Collapse")
}

// 12-16 on a real Chinese meeting: two captions of one line each, source
// and translation, gave bands of different heights, the longer one with an
// empty line, because the height was a guess from the characters. The band
// is the same for the same lines, and its text fills it.
func TestCaptionBandSameLinesSameHeight(t *testing.T) {
	a, _, _ := newTestApp(t)
	band := func(text, translation string) (meetingOverlayModel, *ui.Tester) {
		a.meetSnap = meeting.Snapshot{ID: "talk", State: meeting.StateRecording, Mode: meeting.ModeCaptions, Presenting: true, Translate: "en",
			Captions: []meeting.Caption{{ID: "1", Text: text, Translation: translation}}}
		a.syncMeetingOverlay()
		model := a.meetingOverlayModel()
		tt := ui.NewTester(a.meetingOverlayView, model.Layout.Width, model.Layout.Height)
		frames(tt)
		return model, tt
	}
	short, _ := band("做总结。", "make a summary")
	const text, translation = "哎，哦哦，是小吴也上线了。是是另外一个吧，应该是日本的那位小伙伴吧。", "Ah, oh, Xiao Wu has also gone online. Is that another one? Should be the Japanese buddy."
	long, tt := band(text, translation)
	top, _ := tt.Find(text)
	bottom, _ := tt.Find(translation)
	// Where the fonts show each line on one (the Mac's), the bands match.
	_, one := ui.ShapeText("x", ui.Font{Size: captionFull.translation}, 0).Size()
	if bottom.H < 1.5*one && long.Layout != short.Layout {
		t.Fatalf("one line each: %+v, then %+v", short.Layout, long.Layout)
	}
	if gap := float32(long.Layout.Height) - (bottom.Y + bottom.H); gap > float32(layout.Pad+captionPadY+2) {
		t.Fatalf("%.0f px under the translation in a %d px band", gap, long.Layout.Height)
	}
	if top.H == 0 || bottom.H == 0 {
		t.Fatalf("text not shown: %+v %+v", top, bottom)
	}
}

// Translation lives in its own menu and never replaces the mode label.
func TestModeMenuSeparatesTranslation(t *testing.T) {
	translator := i18n.NewTranslator("en")
	snap := meeting.Snapshot{State: meeting.StateRecording, Mode: meeting.ModeMeeting, Translate: "zh-Hans"}
	var titles []string
	selected := ""
	for _, option := range buildMeetingOverlayViewState(translator, snap, false, 0).Modes {
		titles = append(titles, option.Title)
		if option.Selected {
			selected = option.ID
		}
	}
	if want := []string{"Meeting", "Subtitles", "Recording"}; !slices.Equal(titles, want) || selected != "meeting" {
		t.Fatalf("modes %q, %q selected", titles, selected)
	}
	// The active view stays visible while translating.
	if title := buildMeetingOverlayViewState(translator, snap, false, 0).ModeTitle; title != "Meeting" {
		t.Fatalf("the mode capsule reads %q", title)
	}
	host, err := loadMeetingDemoHost("testdata/meeting")
	if err != nil {
		t.Fatal(err)
	}
	selectMeetingDemoFixture(t, host, "en/state-recording-meeting")
	tester := newMeetingDemoTester(t, host)
	if err := tester.ClickControl("Translate into"); err != nil {
		t.Fatal(err)
	}
	frames(tester)
	if err := tester.Click("Live translation"); err != nil {
		t.Fatalf("%v (texts %q)", err, tester.Texts())
	}
	if want := []string{"toggleMeetingMenu 3", "meetingSetTargetID on"}; !slices.Equal(host.calls, want) {
		t.Fatalf("calls %q, want %q", host.calls, want)
	}
	a, _, _ := newTestApp(t)
	a.meetSnap = meeting.Snapshot{ID: "talk", State: meeting.StateRecording, Mode: meeting.ModeCaptions, Presenting: true, Translate: "en",
		Captions: []meeting.Caption{{ID: "1", Text: "你好", Translation: "Hello"}}}
	a.syncMeetingOverlay()
	tt, _ := hoverBand(a)
	if !slices.Contains(tt.AccessLabels(), "Meeting mode") {
		t.Fatalf("the band's bar has no mode menu: %q", tt.AccessLabels())
	}
}

// 12-16 on the real app: with four modes the band's menu cut off Recording.
func TestCaptionBandShowsEveryMode(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.meetSnap = meeting.Snapshot{ID: "talk", State: meeting.StateRecording, Mode: meeting.ModeCaptions, Presenting: true, Translate: "zh-Hans",
		Captions: []meeting.Caption{{ID: "1", Text: "Hello.", Translation: "你好。"}}}
	a.syncMeetingOverlay()
	tt, _ := hoverBand(a)
	if err := tt.ClickControl("Meeting mode"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	model := a.meetingOverlayModel()
	tt.SetSize(model.Layout.Width, model.Layout.Height)
	frames(tt)
	r, ok := tt.Find("Microphone only")
	if !ok || r.Y+r.H > float32(model.Layout.Height-layout.Pad) {
		t.Fatalf("Recording's hint at %+v (%v) in a band %d high", r, ok, model.Layout.Height)
	}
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
	if got := s.meetMgr.Current(); got.Mode != meeting.ModeRecording || got.Presenting || s.notice == nil {
		t.Fatalf("after a failed switch: mode %s, captions %v, notice %v", got.Mode, got.Presenting, s.notice)
	}
	s.meetingFinish()
}

// Review, 12-16: Subtitles saved before captions meant system audio only;
// after the upgrade it opened the microphone and sent phrases to the model.
// That choice still records system audio alone, without captions, and
// Settings names it until the user picks another.
func TestSubtitlesSavedBeforeCaptionsStaySystemOnly(t *testing.T) {
	s := newSessionApp(t, "frame-ms=2", func(p *settings.Settings) {
		m := &p.Features.Meeting
		m.Mode, m.TranslateTarget = "subtitles", "zh-Hans"
		m.NoFinalPass, m.NoAutoSummary, m.Collapsed = true, true, true
	}, withChat(&fakeLocal{ASRP: fakeStreamer{partial: "hello", final: "hello"}}, &fakeChat{text: "{}"}))
	s.startMeeting()
	s.pump("the meeting to record", func() bool { return s.meetSnap.State == meeting.StateRecording })
	if got := s.meetMgr.Current(); got.Mode != meeting.ModeSubtitles || got.Presenting || s.meetOvView.ShowMicrophone {
		t.Fatalf("an old Subtitles choice recorded as mode %s, captions %v, microphone %v", got.Mode, got.Presenting, s.meetOvView.ShowMicrophone)
	}
	s.meetingFinish()
	view := buildSettingsMeetingViewState(i18n.NewTranslator("en"), settingsMeetingStateInput{Meeting: settings.Meeting{Mode: "subtitles"}})
	if view.CaptureModeSelected != "System audio only" {
		t.Fatalf("Settings shows %q", view.CaptureModeSelected)
	}
}

func TestMeetingTargetReopensAtSelectedLanguage(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.meetSnap = meeting.Snapshot{ID: "pin", State: meeting.StateRecording, Mode: meeting.ModeMeeting}
	a.meetOvUI.collapsed = false
	a.syncMeetingOverlay()
	tt := ui.NewTester(a.meetingOverlayView, 800, 360)
	frames(tt)
	click := func(name string) {
		t.Helper()
		if err := tt.ClickControl(name); err != nil {
			t.Fatal(err)
		}
		frames(tt)
	}
	click("Translate into")
	before, found := tt.Find("Live translation")
	tt.Scroll(180, 160, 0, 270)
	frames(tt)
	after, visible := tt.Find("Live translation")
	if !found || !visible || after.Y != before.Y {
		t.Fatal("translation action moved with the list")
	}
	if a.meetOvUI.targetScroll.Y <= 0 {
		t.Fatal("menu did not scroll")
	}
	click("Portuguese")
	a.meetSnap.Translate = "pt"
	click("Translate into")
	check := func(on bool) {
		t.Helper()
		top := a.meetOvView.Targets[0]
		if top.ID != "pt" || top.Selected != on || a.meetOvUI.targetScroll.Y != 0 {
			t.Fatalf("top %+v scroll %v", top, a.meetOvUI.targetScroll.Y)
		}
	}
	check(true)
	click("Portuguese")
	a.meetSnap.Translate = ""
	click("Translate into")
	check(false)
}

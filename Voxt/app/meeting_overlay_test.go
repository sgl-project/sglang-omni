package main

import (
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// meetingCardTester draws a's meeting card at its size, the pointer on it when over.
func meetingCardTester(t *testing.T, a *app, over bool) (*ui.Tester, meetingOverlayModel) {
	t.Helper()
	a.syncMeetingOverlay()
	model := a.meetOvModel
	tt := ui.NewTester(a.meetingOverlayView, model.Width, model.Height)
	frames(tt)
	if over {
		tt.Move(float32(model.Width-layout.Pad)-20, float32(model.Height-layout.Pad)-4)
		if frames(tt); model != a.meetOvModel { // a pill grows by its controls
			model = a.meetOvModel
			tt.SetSize(model.Width, model.Height)
			tt.Move(float32(model.Width-layout.Pad)-20, float32(model.Height-layout.Pad)-4)
		}
		for range 30 {
			frames(tt)
		}
	}
	return tt, model
}

func meetingCardLine(id, speaker, text string) meeting.Segment {
	source := meeting.SourceSystem
	if speaker == "me" {
		source = meeting.SourceMic
	}
	n, _ := strconv.Atoi(id)
	at := time.Duration(n) * 10 * time.Second
	return meeting.Segment{ID: id, Source: source, Speaker: speaker, Start: at, End: at + time.Second, Text: text, Final: true}
}

func recordingCard(t *testing.T, mode meeting.Mode) *app {
	t.Helper()
	a, _, _ := newTestApp(t)
	a.meetSnap = meeting.Snapshot{ID: "m1", State: meeting.StateRecording, Mode: mode, Elapsed: 724 * time.Second,
		Segments: []meeting.Segment{meetingCardLine("1", "me", "The first line."), meetingCardLine("2", "s1", "The second line."), meetingCardLine("3", "s1", "The third line."), meetingCardLine("4", "s2", "The fourth line.")}}
	return a
}

// Every control of the card is inside it with an hour on the clock, a
// language's name beside its button, a problem over the text, and hidden.
func TestMeetingCardControlsFit(t *testing.T) {
	for _, collapsed := range []bool{false, true} {
		for _, target := range append([]string{""}, compose.TargetLanguages...) {
			a := recordingCard(t, meeting.ModeMeeting)
			a.meetSnap.Elapsed, a.meetSnap.Translate = time.Hour+754*time.Second, target
			a.meetSnap.Problem = &meeting.Problem{Key: meeting.ProblemKeySystemSilent}
			a.prefs.Features.Meeting.Collapsed = collapsed
			tt, m := meetingCardTester(t, a, true)
			labels := []string{"1:12:34", "Mode: Meeting", "Pause", "Stop and save", "More", "Translate each line", "Allow…"}
			if collapsed {
				labels = []string{"1:12:34", "No sound from the other apps. Show why", "Expand", "Pause", "Stop and save", "More"}
			}
			last := float32(0)
			for i, label := range labels {
				r, ok := tt.Find(label)
				if !ok || r.W < 10 || r.H < 10 || r.X < layout.Pad || r.X+r.W > float32(m.Width-layout.Pad) || r.Y+r.H > float32(m.Height-layout.Pad) {
					t.Errorf("collapsed %v, into %q: %q at %+v (found %v) outside %+v", collapsed, target, label, r, ok, m)
				}
				if i < 5 && r.X < last {
					t.Errorf("collapsed %v, into %q: %q at %+v overlaps the one before, which ends at %v", collapsed, target, label, r, last)
				}
				last = r.X + r.W
			}
		}
	}
}

// Only the dot and the words show until the pointer is on the card; the
// controls then come where they were, and the words do not move.
func TestMeetingCardShowsControlsUnderThePointer(t *testing.T) {
	a := recordingCard(t, meeting.ModeMeeting)
	tt, _ := meetingCardTester(t, a, false)
	rest, _ := tt.Find("The fourth line.")
	if a.meetOvView.TimeStays {
		t.Fatal("the time stays while it records")
	}
	tt, _ = meetingCardTester(t, a, true)
	if over, _ := tt.Find("The fourth line."); over != rest {
		t.Fatalf("the words moved from %+v to %+v", rest, over)
	}
	for name, change := range map[string]func(){
		"paused":    func() { a.meetSnap.State = meeting.StatePaused },
		"collapsed": func() { a.prefs.Features.Meeting.Collapsed = true },
	} {
		a = recordingCard(t, meeting.ModeMeeting)
		change()
		if a.syncMeetingOverlay(); !a.meetOvView.TimeStays {
			t.Errorf("%s: the time is hidden", name)
		}
	}
}

// The card has the last three lines, a name where the speaker changes and
// has one: the others only have their colour.
func TestMeetingCardSaysTheLastLines(t *testing.T) {
	a := recordingCard(t, meeting.ModeMeeting)
	tt, m := meetingCardTester(t, a, false)
	if tt.HasText("The first line.") || !tt.HasText("The second line.") || tt.HasText("Speaker 1") || tt.HasText("Speaker 2") || tt.HasText("You") || m.FaceW != 400 {
		t.Fatalf("the lines: %q in %+v", tt.Texts(), m)
	}
	if _, ok := tt.Find("Another speaker"); !ok {
		t.Fatalf("an unnamed speaker's bar says nothing: %q", tt.AccessLabels())
	}
	last, _ := tt.Find("The fourth line.")
	if gap := float32(m.Height-layout.Pad) - last.Y - last.H; gap < 8 || gap > 16 {
		t.Fatalf("%.1f under the last line", gap)
	}
	a.meetSnap.Speakers = map[string]string{"s1": "Ana"}
	if tt, _ = meetingCardTester(t, a, false); !tt.HasText("Ana") || tt.HasText("Speaker 2") {
		t.Fatalf("one named: %q", tt.Texts())
	}
	a.meetSnap.Segments = a.meetSnap.Segments[:2]
	if tt, _ = meetingCardTester(t, a, false); !tt.HasText("You") {
		t.Fatalf("the user's line: %q", tt.Texts())
	}
	// A minute of one speaker keeps the newest words, not the oldest.
	b := recordingCard(t, meeting.ModeMeeting)
	b.meetSnap.Segments = []meeting.Segment{meetingCardLine("1", "me", strings.Repeat("words and words ", 200)), meetingCardLine("2", "s1", "The newest line.")}
	tt, m = meetingCardTester(t, b, false)
	if last, _ = tt.Find("The newest line."); m.FaceH != meetingCardMaxH || last.Y+last.H > float32(m.Height-layout.Pad) {
		t.Fatalf("a long line before it: %+v in %+v", last, m)
	}
}

// Subtitles are the newest sentence and its translation, a line each, in a
// wide strip that keeps its height; or the translation alone.
func TestMeetingCaptionsStrip(t *testing.T) {
	a := recordingCard(t, meeting.ModeCaptions)
	a.meetSnap.Presenting, a.meetSnap.Translate = true, "en"
	tt, empty := meetingCardTester(t, a, false)
	if !tt.HasText("Listening…") || !a.meetOvView.AtEdge || empty.FaceW != 860 {
		t.Fatalf("before the first words: %q in %+v", tt.Texts(), empty)
	}
	long := strings.TrimSpace(strings.Repeat("a sentence that goes on ", 12))
	a.meetSnap.Captions = []meeting.Caption{{ID: "1", Text: "一", Translation: "One"}, {ID: "2", Text: long, Translation: long + "!"}}
	tt, m := meetingCardTester(t, a, false)
	text, _ := tt.Find(long)
	under, ok := tt.Find(long + "!")
	if tt.HasText("一") || !ok || under.Y < text.Y+text.H || text.H > meetingCaptionLineH || under.Y+under.H > float32(m.Height-layout.Pad) || m != empty {
		t.Fatalf("a long sentence: %+v and %+v in %+v, was %+v", text, under, m, empty)
	}
	if a.meetOvView.MoreItems[0].Label != "Only show the translation" || a.meetOvView.MoreItems[0].Checked {
		t.Fatalf("More: %+v", a.meetOvView.MoreItems)
	}
	a.chooseMeetingMore("only-translation")
	if tt, m = meetingCardTester(t, a, false); tt.HasText("Listening…") || !tt.HasText(long+"!") || m.FaceH >= empty.FaceH || !a.meetOvView.MoreItems[0].Checked {
		t.Fatalf("only the translation: %q in %+v", tt.Texts(), m)
	}
}

// Clicks go through the captions but for their controls and an open menu.
func TestMeetingCaptionsLetClicksThrough(t *testing.T) {
	a := recordingCard(t, meeting.ModeCaptions)
	a.meetSnap.Presenting, a.meetSnap.Translate = true, "en"
	tt, m := meetingCardTester(t, a, true)
	at := func(label string) (over, through bool) {
		r, ok := tt.Find(label)
		if !ok {
			t.Fatalf("no %q in %q", label, tt.AccessLabels())
		}
		return captionPointerAt(r.X+r.W/2, r.Y+r.H/2, m, &a.meetOvUI)
	}
	if over, through := at("Listening…"); !over || !through {
		t.Fatal("a click on the words does not go through")
	}
	for _, label := range []string{"Mode: Subtitles", "Translate each line", "Pause", "Stop and save", "More"} {
		if over, through := at(label); !over || through {
			t.Errorf("a click on %q goes through", label)
		}
	}
	if over, _ := captionPointerAt(2, 2, m, &a.meetOvUI); over {
		t.Error("the shadow is the strip")
	}
	a.chooseMeetingMore("move")
	if frames(tt); !a.prefs.Features.Meeting.CaptionsTop || !a.meetOvView.CaptionsTop {
		t.Fatal("the strip did not move to the top")
	}
}

// The button of a notice on the captions takes clicks as well, and only as
// long as it shows; the notice's words let them through.
func TestMeetingCaptionsNoticeButtonTakesClicks(t *testing.T) {
	for _, set := range []func(a *app){
		func(a *app) { a.meetSnap.Problem = &meeting.Problem{Key: meeting.ProblemKeySystemSilent} },
		func(a *app) {
			a.meetAction = &meetingActionError{err: errors.New("the microphone is busy"), mode: meeting.ModeMeeting}
		},
	} {
		a := recordingCard(t, meeting.ModeCaptions)
		set(a)
		tt, m := meetingCardTester(t, a, true)
		button := a.meetOvView.Problem.Action
		r, ok := tt.Find(button)
		if button == "" || !ok {
			t.Fatalf("no button %q in %q", button, tt.AccessLabels())
		}
		x, y := r.X+r.W/2, r.Y+r.H/2
		if over, through := captionPointerAt(x, y, m, &a.meetOvUI); !over || through {
			t.Errorf("a click on %q goes through", button)
		}
		if over, through := captionPointerAt(r.X-20, y, m, &a.meetOvUI); !over || !through {
			t.Errorf("a click on the words beside %q does not go through", button)
		}
		a.meetSnap.Problem, a.meetAction = nil, nil
		a.syncMeetingOverlay()
		if frames(tt); tt.HasText(button) {
			t.Fatalf("%q still shows: %q", button, tt.Texts())
		}
		if _, through := captionPointerAt(x, y, m, &a.meetOvUI); !through {
			t.Errorf("a click where %q was does not go through", button)
		}
	}
}

// A notice that gets a button in place takes clicks on it at once: paused,
// and with the pointer still, nothing else draws the strip again.
func TestMeetingCaptionsNoticeGetsAButton(t *testing.T) {
	a := recordingCard(t, meeting.ModeCaptions)
	a.meetSnap.State, a.meetSnap.CaptionMissed = meeting.StatePaused, true
	a.meetSnap.Captions = []meeting.Caption{{ID: "1", Text: "The first line."}}
	tt, before := meetingCardTester(t, a, true)
	a.meetAction = &meetingActionError{err: errors.New("the microphone is busy"), resume: true}
	a.syncMeetingOverlay()
	if a.meetOvModel != before {
		t.Fatalf("the strip was %+v, is %+v: its new size draws it twice", before, a.meetOvModel)
	}
	tt.Frame()
	r, ok := tt.Find("Retry")
	if !ok {
		t.Fatalf("no Retry in %q", tt.Texts())
	}
	if over, through := captionPointerAt(r.X+r.W/2, r.Y+r.H/2, before, &a.meetOvUI); !over || through {
		t.Error("a click on Retry goes through")
	}
}

// A button that takes the place of another one in a notice takes clicks over
// its own width at once.
func TestMeetingCaptionsNoticeSwitchesItsButton(t *testing.T) {
	failed := func(err error) *meetingActionError {
		return &meetingActionError{err: &meeting.StartError{Source: meeting.SourceMic, Err: err}, resume: true}
	}
	allow, retry := failed(&proto.Error{Code: proto.CodePermissionDenied}), failed(errors.New("no input device"))
	for _, tc := range []struct{ first, then *meetingActionError }{{retry, allow}, {allow, retry}} {
		a := recordingCard(t, meeting.ModeCaptions)
		a.meetSnap.State, a.meetAction = meeting.StatePaused, tc.first
		tt, before := meetingCardTester(t, a, true)
		was := a.meetOvView.Problem.Action
		a.meetAction = tc.then
		a.syncMeetingOverlay()
		button := a.meetOvView.Problem.Action
		if button == "" || button == was {
			t.Fatalf("the button %q became %q", was, button)
		}
		if a.meetOvModel != before {
			t.Fatalf("the strip was %+v, is %+v: its new size draws it twice", before, a.meetOvModel)
		}
		tt.Frame()
		r, ok := tt.Find(button)
		if !ok {
			t.Fatalf("no %q in %q", button, tt.Texts())
		}
		if _, through := captionPointerAt(r.X+1, r.Y+r.H/2, before, &a.meetOvUI); through {
			t.Errorf("a click on the edge of %q goes through", button)
		}
		if _, through := captionPointerAt(r.X-2, r.Y+r.H/2, before, &a.meetOvUI); !through {
			t.Errorf("a click beside %q does not go through", button)
		}
	}
}

// The strip is at the middle of the screen's bottom edge, over the Dock,
// or under the menu bar.
func TestMeetingStripHome(t *testing.T) {
	screen := mygo.Rectangle{Width: 1440, Height: 900}
	area := mygo.Rectangle{Y: 25, Width: 1440, Height: 805}
	if at := meetingStripHome(area, screen, 860, 103, false); at != (mygo.Point{X: 1150, Y: 822}) {
		t.Fatalf("over the Dock: %+v", at)
	}
	if at := meetingStripHome(screen, screen, 860, 103, false); at != (mygo.Point{X: 1150, Y: 876}) {
		t.Fatalf("in a presentation: %+v", at)
	}
	if at := meetingStripHome(area, screen, 860, 103, true); at != (mygo.Point{X: 1150, Y: 148}) {
		t.Fatalf("at the top: %+v", at)
	}
}

// A voice memo is a pill with the time and a waveform; its controls come
// under the pointer, without Translate or a fold.
func TestVoiceMemoPill(t *testing.T) {
	a := recordingCard(t, meeting.ModeRecording)
	a.prefs.Features.Meeting.Collapsed = true // it is small already
	tt, rest := meetingCardTester(t, a, false)
	if !tt.HasText("12:04") || tt.HasText("The fourth line.") || rest.FaceH != meetingCardRowH || rest.FaceW > 160 {
		t.Fatalf("at rest: %q in %+v", tt.Texts(), rest)
	}
	if _, ok := tt.Find("Input level"); !ok {
		t.Fatal("no waveform")
	}
	if _, ok := tt.Find("Pause"); ok {
		t.Fatal("the controls show without the pointer")
	}
	tt, over := meetingCardTester(t, a, true)
	for _, label := range []string{"Mode: Voice memo", "Pause", "Stop and save", "More"} {
		if r, ok := tt.Find(label); !ok || r.X < layout.Pad || r.X+r.W > float32(over.Width-layout.Pad) {
			t.Errorf("%q at %+v (found %v) in %+v", label, r, ok, over)
		}
	}
	for _, label := range []string{"Translate each line", "Expand"} {
		if _, ok := tt.Find(label); ok {
			t.Errorf("a voice memo has %q", label)
		}
	}
	if slices.ContainsFunc(a.meetOvView.MoreItems, func(item meetingMoreOptionState) bool { return item.ID == "fold" }) {
		t.Error("a voice memo folds")
	}
	if over.FaceW != meetingMemoW || !tt.HasText("The third line.") || !tt.HasText("The fourth line.") || tt.HasText("The second line.") {
		t.Fatalf("under the pointer: %q in %+v", tt.Texts(), over)
	}
	if tt.HasText("You") || tt.HasText("Another speaker") {
		t.Fatalf("a voice memo names somebody: %q", tt.Texts())
	}
	// Live, and frozen while it is paused.
	a.meetSnap.Live = map[meeting.Source]string{meeting.SourceMic: "And one being said"}
	if tt, _ = meetingCardTester(t, a, true); !tt.HasText("And one being said") || tt.HasText("The third line.") {
		t.Fatalf("live: %q", tt.Texts())
	}
	a.meetSnap.State = meeting.StatePaused
	if tt, _ = meetingCardTester(t, a, true); !tt.HasText("The fourth line.") {
		t.Fatalf("paused: %q", tt.Texts())
	}
	// Off the pointer it is a pill again; an open menu keeps it.
	tt.Move(0, 0)
	frames(tt)
	if a.meetOvModel.MemoLines || a.meetOvModel.FaceW > 160 {
		t.Fatalf("the pointer left: %+v", a.meetOvModel)
	}
	a.toggleMeetingMenu(meetingMenuMore)
	if !a.meetOvModel.MemoLines {
		t.Fatalf("with a menu open: %+v", a.meetOvModel)
	}
	a.toggleMeetingMenu(meetingMenuMore)
	a.meetSnap.State, a.meetSnap.Segments, a.meetSnap.Live = meeting.StateRecording, nil, nil
	if tt, _ = meetingCardTester(t, a, true); a.meetOvView.Note != "Listening…" || len(a.meetOvView.Rows) != 0 {
		t.Fatalf("before the first words: %q", tt.Texts())
	}
	a.meetOvUI.question = meetingAskQuiet
	if tt, _ = meetingCardTester(t, a, true); a.meetOvModel.MemoLines || !tt.HasText("Meeting over?") {
		t.Fatalf("a question: %q in %+v", tt.Texts(), a.meetOvModel)
	}
}

// Speakers are told apart once the other apps were heard: until then the
// lines are the text alone, and then the user's earlier ones say so too.
func TestMeetingCardNamesNobodyAlone(t *testing.T) {
	a := recordingCard(t, meeting.ModeMeeting)
	mine := []meeting.Segment{meetingCardLine("1", "me", "The first line."), meetingCardLine("2", "me", "The second line.")}
	a.meetSnap.Segments = mine
	tt, _ := meetingCardTester(t, a, false)
	if _, bar := tt.Find("You"); bar || tt.HasText("You") || !tt.HasText("The first line.") {
		t.Fatalf("alone: %q", tt.Texts())
	}
	a.meetSnap.Segments = append(mine, meetingCardLine("3", "s1", "Hello."))
	if tt, _ = meetingCardTester(t, a, false); !tt.HasText("You") {
		t.Fatalf("with others: %q", tt.Texts())
	}
}

// Folded, a pill has the time and the mode's icon and goes to the corner;
// choosing a mode unfolds it.
func TestMeetingCardFolds(t *testing.T) {
	a := recordingCard(t, meeting.ModeCaptions)
	a.meetSnap.Presenting, a.meetSnap.Translate = true, "en"
	tt, _ := meetingCardTester(t, a, true)
	a.chooseMeetingMore("fold")
	if frames(tt); !a.prefs.Features.Meeting.Collapsed {
		t.Fatal("not folded")
	}
	a.meetOvUI.over = false // the pointer leaves
	tt, m := meetingCardTester(t, a, false)
	if _, ok := tt.Find("Subtitles"); !ok || !tt.HasText("12:04") || m.FaceH != meetingCardRowH || m.FaceW > 120 || a.meetOvView.AtEdge {
		t.Fatalf("folded: %q in %+v", tt.AccessLabels(), m)
	}
	tt, _ = meetingCardTester(t, a, true)
	if err := tt.ClickControl("Expand"); err != nil {
		t.Fatal(err)
	}
	if frames(tt); a.prefs.Features.Meeting.Collapsed || a.meetOvView.Shape != meetingShapeStrip {
		t.Fatalf("not unfolded: %+v", a.meetOvView)
	}
}

// Before the first words the card only says it listens.
func TestMeetingCardListens(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.meetSnap = meeting.Snapshot{ID: "m1", State: meeting.StateStarting, Mode: meeting.ModeMeeting}
	tt, _ := meetingCardTester(t, a, true)
	if _, ok := tt.Find("Stop and save"); !ok || !tt.HasText("Listening…") {
		t.Fatalf("starting: %q, controls %q", tt.Texts(), tt.AccessLabels())
	}
	if _, ok := tt.Find("Pause"); ok {
		t.Error("Pause while starting")
	}
}

// Without sound from the call the dot turns orange and a line says why;
// hidden, a short one opens the card.
func TestMeetingCardNoSound(t *testing.T) {
	a := recordingCard(t, meeting.ModeMeeting)
	micUsers(t, a, "us.zoom.xos")
	a.meetSnap.Problem = &meeting.Problem{Key: meeting.ProblemKeySystemSilent}
	tt, _ := meetingCardTester(t, a, false)
	if !tt.HasText("No sound from Zoom for 30 seconds. If others are talking, Voxt needs permission to hear them") || !tt.HasText("The fourth line.") || a.meetOvView.Dot != meetingDotProblem {
		t.Fatalf("no sound: %q", tt.Texts())
	}
	a.prefs.Features.Meeting.Collapsed = true
	tt, _ = meetingCardTester(t, a, false)
	if err := tt.ClickControl("No sound from Zoom. Show why"); err != nil {
		t.Fatalf("%v (controls %q)", err, tt.AccessLabels())
	}
	if frames(tt); a.prefs.Features.Meeting.Collapsed {
		t.Fatal("the card did not open")
	}
	a.meetSnap.Problem = nil
	if a.syncMeetingOverlay(); a.meetOvView.Dot != meetingDotLive || a.meetOvView.Problem != nil {
		t.Fatalf("the sound came: %+v", a.meetOvView)
	}
}

// The card first shows at the bottom right over the Dock, grows from its
// bottom right corner, stays on the screen, and opens its menus upward
// while there is room.
func TestMeetingCardFrame(t *testing.T) {
	screen := mygo.Rectangle{X: 0, Y: 0, Width: 1440, Height: 900}
	area := mygo.Rectangle{X: 0, Y: 25, Width: 1440, Height: 805} // over a Dock 70 high
	model := func(w, h, menu int) meetingOverlayModel {
		return meetingOverlayModel{Width: w + 2*layout.Pad, FaceW: w, FaceH: h, MenuH: menu, Height: h + menu + 2*layout.Pad}
	}
	home := meetingCardHome(area, screen)
	if home.X != 1440-16 || home.Y != 830-meetingCardDock {
		t.Fatalf("home %+v", home)
	}
	if low := meetingCardHome(mygo.Rectangle{X: 0, Y: 25, Width: 1440, Height: 875}, screen); low.Y != 900-52 {
		t.Fatalf("home with the Dock hidden %+v", low)
	}
	small, _ := meetingCardFrame(model(400, 100, 0), home, area)
	tall, _ := meetingCardFrame(model(520, 300, 0), home, area)
	if small.X+small.Width != tall.X+tall.Width || small.Y+small.Height != tall.Y+tall.Height || small.Y+small.Height-layout.Pad != home.Y {
		t.Fatalf("grew from %+v to %+v", small, tall)
	}
	open, below := meetingCardFrame(model(400, 100, 160), home, area)
	if below || open.Y != small.Y-160 || open.Y+open.Height != small.Y+small.Height {
		t.Fatalf("a menu over %+v: %+v, below %v", small, open, below)
	}
	if got := meetingCardCorner(open, model(400, 100, 160), below); got != home {
		t.Fatalf("its corner %+v, want %+v", got, home)
	}
	top := mygo.Point{X: 500, Y: 150}
	open, below = meetingCardFrame(model(400, 100, 160), top, area)
	if !below || open.Y+layout.Pad != 50 || meetingCardCorner(open, model(400, 100, 160), below) != top {
		t.Fatalf("a menu at the top: %+v, below %v", open, below)
	}
	off, _ := meetingCardFrame(model(400, 100, 0), mygo.Point{X: 5000, Y: -300}, area)
	if off.X+off.Width-layout.Pad != 1440 || off.Y+layout.Pad != area.Y {
		t.Fatalf("a corner off the screen: %+v", off)
	}
}

// The card's menus: the modes and languages with the one now ticked, and
// More, whose Discard asks first. Each row is in the window.
func TestMeetingCardMenus(t *testing.T) {
	a := recordingCard(t, meeting.ModeMeeting)
	open := func(label string, menu meetingMenu, rows ...string) *ui.Tester {
		t.Helper()
		a.meetOvUI.menu = meetingMenuNone
		tt, _ := meetingCardTester(t, a, true)
		if err := tt.ClickControl(label); err != nil {
			t.Fatalf("%s: %v (controls %q)", label, err, tt.AccessLabels())
		}
		if a.meetOvUI.menu != menu {
			t.Fatalf("%s opened menu %v", label, a.meetOvUI.menu)
		}
		tt, m := meetingCardTester(t, a, false)
		face := float32(m.Height - layout.Pad - m.FaceH)
		for _, row := range rows {
			if r, ok := tt.Find(row); !ok || r.Y < layout.Pad || r.Y+r.H > face || r.X+r.W > float32(m.Width-layout.Pad) {
				t.Errorf("%s: %q at %+v (found %v) with the card at %v", label, row, r, ok, face)
			}
		}
		return tt
	}
	open("Mode: Meeting", meetingMenuMode, "A call on Zoom, Meet or Teams", "Subtitles", "Captions for a talk, a video or your own slides", "Voice memo", "Thinking out loud, or a talk in the room")
	open("Translate each line", meetingMenuTarget, "Don’t translate", "Japanese")
	tt := open("More", meetingMenuMore, "Copy transcript", "Context for this meeting…", "Dictionary…", "Discard meeting…")
	if err := tt.ClickControl("Discard meeting…"); err != nil {
		t.Fatal(err)
	}
	if tt, _ = meetingCardTester(t, a, false); a.meetOvUI.menu != meetingMenuNone || !tt.HasText("Discard this meeting?") || !tt.HasText("Recording stops and everything so far is deleted") {
		t.Fatalf("Discard: %q", tt.Texts())
	}
	a.answerMeetingCard(meetingAskDiscard, false)
	tt = open("More", meetingMenuMore)
	if err := tt.ClickControl("Dictionary…"); err != nil {
		t.Fatal(err)
	}
	if frames(tt); a.router.Path() != "/dictionary" {
		t.Fatalf("Dictionary…: at %q", a.router.Path())
	}
	// Captions go without a translation too.
	a.meetSnap.Mode, a.meetSnap.Presenting, a.meetSnap.Translate = meeting.ModeCaptions, true, "en"
	a.syncMeetingOverlay()
	if first := a.meetOvView.Targets[0]; first.ID != "" {
		t.Fatalf("Subtitles offer %q", first.Title)
	}
}

func TestMeetingOverlayContentProtection(t *testing.T) {
	a, _, _ := newTestApp(t)
	var got []bool
	t.Cleanup(func() { meetingContentProtectionHook = nil })
	meetingContentProtectionHook = func(on bool) { got = append(got, on) }

	a.prefs.Features.Meeting.HideFromSharing = false
	a.applyMeetingOverlayProtection()
	a.prefs.Features.Meeting.HideFromSharing = true
	a.applyMeetingOverlayProtection()
	// Captions of the user's own talk are for the people who see the screen.
	a.presenting, a.meetOvView.Shape = "com.apple.iWork.Keynote", meetingShapeStrip
	a.applyMeetingOverlayProtection()
	if len(got) != 3 || got[0] || !got[1] || got[2] {
		t.Fatalf("content protection calls %v", got)
	}
}

// A meeting that does not start, pause or end says so in a toast, not
// only in the log (11-15: Start meeting looked like it did nothing).
func TestMeetingFailureToasts(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.meetingFailed("start", meetingStartProblem(&meeting.StartError{Source: meeting.SourceMic, Err: fmt.Errorf("wrapped: %w", local.ErrNotInstalled), Guidance: meeting.GuidanceModel}), errors.New("x"))
	if len(a.toasts) != 1 || !strings.Contains(a.toasts[0], "not downloaded") {
		t.Fatalf("toasts %q", a.toasts)
	}
	for err, want := range map[error]string{
		&meeting.StartError{Source: meeting.SourceSystem, Err: errors.New("omni: no runtime"), Guidance: meeting.GuidanceModel}: "Could not load the speech model for meetings: omni: no runtime",
		&meeting.StartError{Source: meeting.SourceSystem, Err: errors.New("denied")}:                                            "Could not record system audio.",
		&meeting.StartError{Source: meeting.SourceMic, Err: errors.New("denied")}:                                               "Could not record the microphone.",
		meeting.ErrBusy:            "A meeting is already recording.",
		errors.New("disk is full"): "Could not start the meeting: disk is full",
	} {
		if got := meetingStartProblem(err); !strings.HasPrefix(got, want) {
			t.Errorf("%v: %q, want %q…", err, got, want)
		}
	}
}

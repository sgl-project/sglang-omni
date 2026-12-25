package main

import (
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// The capsule's controls keep their face padding beside an hour-long timer.
func TestMeetingOverlayControlsFit(t *testing.T) {
	a, _, _ := newTestApp(t)
	for _, elapsed := range []time.Duration{754 * time.Second, time.Hour + 754*time.Second} {
		for _, problem := range []string{"", meeting.ProblemKeySystemSilent} {
			s := meeting.Snapshot{ID: "m1", State: meeting.StateRecording, Mode: meeting.ModeMeeting, Elapsed: elapsed}
			if problem != "" {
				s.Problem = &meeting.Problem{Key: problem}
			}
			a.meetSnap, a.meetOvUI.collapsed = s, true
			m := overlayModel(s, true, 0, meetingMenuNone)
			tt := ui.NewTester(a.meetingOverlayView, m.Layout.Width, m.Layout.Height)
			frames(tt)
			timer, ok := tt.Find(formatMeetingElapsed(elapsed))
			if !ok {
				t.Fatal("no meeting timer")
			}
			for _, label := range []string{"Pause meeting", "End meeting", "Expand", meetingOverlayProblemText(problem)} {
				if label == "" {
					continue
				}
				r, ok := tt.Find(label)
				if !ok || r.W < 10 || r.H < 10 || r.X < 0 || r.Y < 0 || r.X+r.W > float32(m.Layout.Width) || r.Y+r.H > float32(m.Layout.Height) {
					t.Errorf("problem %q: %q at %+v (found %v) outside %dx%d", problem, label, r, ok, m.Layout.Width, m.Layout.Height)
				}
				if label == "Expand" && r.X+r.W > float32(m.Layout.Width-layout.Pad-layout.PillPadX)+0.5 {
					t.Errorf("Expand at %+v reaches into the face padding", r)
				}
				if label == "Pause meeting" && timer.X+timer.W > r.X-4 {
					t.Errorf("timer %+v overlaps controls %+v", timer, r)
				}
			}
		}
	}
}

// A start that hangs still offers End, and no Pause.
func TestMeetingOverlayStartingCanEnd(t *testing.T) {
	a, _, _ := newTestApp(t)
	s := meeting.Snapshot{ID: "m1", State: meeting.StateStarting, Mode: meeting.ModeMeeting}
	a.meetSnap, a.meetOvUI.collapsed = s, true
	m := overlayModel(s, true, 0, meetingMenuNone)
	tt := ui.NewTester(a.meetingOverlayView, m.Layout.Width, m.Layout.Height)
	frames(tt)
	if _, ok := tt.Find("End meeting"); !ok {
		t.Error("no End meeting while starting")
	}
	if _, ok := tt.Find("Pause meeting"); ok {
		t.Error("Pause meeting while starting")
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
	if len(got) != 2 || got[0] || !got[1] {
		t.Fatalf("content protection calls %v", got)
	}
}

// TestMeetingOverlayFrame: the overlay first shows at the bottom centre,
// then stays where the user dragged it as it grows or shrinks (#3984),
// about its centre (11-25: the user expanded it from the top-right
// button), kept inside the work area of the screen it is on.
func TestMeetingOverlayFrame(t *testing.T) {
	area := mygo.Rectangle{X: 0, Y: 25, Width: 1280, Height: 775}
	if f := meetingOverlayFrame(mygo.Rectangle{}, area, 400, 60); f != (mygo.Rectangle{X: 440, Y: 25 + 775 - 60 - 28, Width: 400, Height: 60}) {
		t.Errorf("first show: %+v", f)
	}
	dragged := mygo.Rectangle{X: 100, Y: 200, Width: 400, Height: 60}
	if f := meetingOverlayFrame(dragged, area, 400, 60); f != dragged {
		t.Errorf("an update after a drag moved it: %+v, want %+v", f, dragged)
	}
	expanded := meetingOverlayFrame(dragged, area, 560, 420)
	if expanded.X != 100-80 || expanded.Y != 200 || expanded.Width != 560 || expanded.Height != 420 {
		t.Errorf("expanded after a drag: %+v, want it about the same centre", expanded)
	}
	if f := meetingOverlayFrame(expanded, area, 400, 60); f != dragged {
		t.Errorf("expanded, then collapsed: %+v, want it back at %+v", f, dragged)
	}
	low := mygo.Rectangle{X: 1000, Y: 730, Width: 400, Height: 60}
	if f := meetingOverlayFrame(low, area, 560, 420); f.X != 1280-560+layout.Pad || f.Y != 730+60-420 {
		t.Errorf("expanded by the bottom-right corner: %+v, want it inside %+v, its bottom where it was", f, area)
	}
	// Low on the screen it grows upward with its text, its bottom kept.
	first := meetingOverlayFrame(mygo.Rectangle{}, area, 560, 120)
	if f := meetingOverlayFrame(first, area, 560, 300); f.Y+f.Height != first.Y+first.Height {
		t.Errorf("grew from %+v to %+v: its bottom moved", first, f)
	}
	edge := mygo.Rectangle{X: -layout.Pad, Y: 25 - layout.Pad, Width: 400, Height: 60} // the face flush with the top-left corner
	if f := meetingOverlayFrame(edge, area, 400, 60); f != edge {
		t.Errorf("dragged flush with the corner, then updated: %+v, want %+v", f, edge)
	}
	other := mygo.Rectangle{X: -1920, Y: 0, Width: 1920, Height: 1080} // a screen left of the main one
	at := mygo.Rectangle{X: -1500, Y: 300, Width: 400, Height: 60}
	if f := meetingOverlayFrame(at, other, 400, 60); f != at {
		t.Errorf("on the other screen: %+v, want %+v", f, at)
	}
}

// The live transcript stays at the newest line while it shows the end, and
// keeps the user's place once they scroll up (#3985).
func TestMeetingOverlayFollowsNewestLine(t *testing.T) {
	a, _, _ := newTestApp(t)
	lineText := func(i int) string {
		return fmt.Sprintf("Line %d: 我们先看 the release notes，再讨论下一步。", i)
	}
	s := meeting.Snapshot{ID: "m1", State: meeting.StateRecording, Mode: meeting.ModeMeeting}
	next := 0 // the snapshot keeps the newest 200 lines, as meeting.Manager does
	add := func(n int) {
		for range n {
			i := next
			next++
			s.Segments = append(s.Segments, meeting.Segment{ID: fmt.Sprint("seg-", i), Source: meeting.SourceSystem, Speaker: "s1",
				Text: lineText(i), Final: true})
			if len(s.Segments) > 200 {
				s.Segments = s.Segments[1:]
			}
		}
		a.meetSnap = s
	}
	a.meetOvUI.collapsed = false
	m := overlayModel(s, false, 0, meetingMenuNone)
	m.Layout.Height = meetingOvMaxFaceH + 2*layout.Pad // as high as it grows with the lines below
	tt := ui.NewTester(a.meetingOverlayView, m.Layout.Width, m.Layout.Height)
	shows := func(text string) bool {
		r, ok := tt.Find(text)
		return ok && r.H > 0 && r.Y >= 0 && r.Y+r.H <= float32(m.Layout.Height)
	}
	newest := func() string { return lineText(next - 1) }
	a.meetSnap = s
	frames(tt)
	if !shows("Listening…") {
		t.Fatal("no Listening… before any text")
	}
	add(3)
	frames(tt)
	for range 3 { // one line at a time, then a burst, as a long call
		add(1)
		frames(tt)
		if !shows(newest()) {
			t.Fatalf("after %d lines: %q not in view", next, newest())
		}
	}
	add(400)
	frames(tt)
	if !shows(newest()) {
		t.Fatalf("after a burst to %d lines: %q not in view", next, newest())
	}
	// Scrolled up to read, new lines leave the view where it is.
	cx, cy := float32(m.Layout.Width)/2, float32(m.Layout.Height)*0.7
	tt.Scroll(cx, cy, 0, -600)
	frames(tt)
	if shows(newest()) {
		t.Fatal("still at the end after scrolling up")
	}
	reading := ""
	for _, txt := range tt.Texts() {
		if strings.HasPrefix(txt, "Line ") && shows(txt) {
			reading = txt
			break
		}
	}
	add(5) // the oldest lines leave the snapshot as these come
	frames(tt)
	if reading == "" || !shows(reading) || shows(newest()) {
		t.Fatalf("scrolled up: reading %q, shows it %v, shows newest %v", reading, shows(reading), shows(newest()))
	}
	// Back at the end, it follows again, the sentence still heard too.
	tt.Scroll(cx, cy, 0, 100000)
	frames(tt)
	add(1)
	s.Live = map[meeting.Source]string{meeting.SourceMic: "我还在说 the next sentence"}
	a.meetSnap = s
	frames(tt)
	if !shows(newest()) || !shows(s.Live[meeting.SourceMic]) {
		t.Fatalf("back at the end: %q or the live line not in view", newest())
	}
	// Collapsed while more is said, it opens again at the end.
	a.meetOvUI.collapsed = true
	frames(tt)
	s.Live = nil
	add(50)
	a.meetOvUI.collapsed = false
	frames(tt)
	if !shows(newest()) {
		t.Fatalf("expanded again: %q not in view", newest())
	}
	// Another meeting starts at its own end, whatever the last one's place.
	tt.Scroll(cx, cy, 0, -600)
	frames(tt)
	s, next = meeting.Snapshot{ID: "m2", State: meeting.StateRecording, Mode: meeting.ModeMeeting}, 0
	add(30)
	frames(tt)
	if !shows(newest()) {
		t.Fatalf("next meeting: %q not in view", newest())
	}
}

// The expanded header holds the mode and More (11-15): Cancel meeting is
// in More, not beside Pause and End; a mode's row closes the menu.
func TestMeetingOverlayMenus(t *testing.T) {
	a, _, _ := newTestApp(t)
	s := meeting.Snapshot{ID: "m1", State: meeting.StateRecording, Mode: meeting.ModeMeeting}
	a.meetSnap, a.meetOvUI.collapsed = s, false
	tt := ui.NewTester(a.meetingOverlayView, meetingOvWidths[0]+2*layout.Pad, meetingOvMaxFaceH+2*layout.Pad)
	frames(tt)
	for _, label := range []string{"Meeting mode", "Pause meeting", "End meeting", "More", "Collapse"} {
		if r, ok := tt.Find(label); !ok || r.X+r.W > float32(meetingOvWidths[0]+layout.Pad) {
			t.Errorf("%q at %+v (found %v): not in the header", label, r, ok)
		}
	}
	if _, ok := tt.Find("Cancel meeting"); ok {
		t.Fatal("Cancel meeting shows before More is opened")
	}
	click := func(label string) {
		t.Helper()
		if err := tt.ClickControl(label); err != nil {
			t.Fatalf("%s: %v (controls %q)", label, err, tt.AccessLabels())
		}
		frames(tt)
	}
	click("More")
	click("Dictionary…")
	if a.router.Path() != "/dictionary" || a.meetOvUI.menu != meetingMenuNone {
		t.Fatalf("after Dictionary…: path %q, menu %v", a.router.Path(), a.meetOvUI.menu)
	}
	click("More")
	click("Cancel meeting")
	if !a.meetOvUI.abandon || a.meetOvUI.menu != meetingMenuNone {
		t.Fatalf("after Cancel meeting: asks %v, menu %v", a.meetOvUI.abandon, a.meetOvUI.menu)
	}
	a.meetOvUI.abandon = false
	click("Meeting mode")
	if _, ok := tt.Find("Show the latest phrase in a subtitle band"); !ok || a.meetOvUI.menu != meetingMenuMode {
		t.Fatalf("the modes do not show: menu %v", a.meetOvUI.menu)
	}
	click("Subtitles")
	if a.meetOvUI.menu != meetingMenuNone {
		t.Fatal("the menu stays after a mode is picked")
	}
}

func TestMeetingOverlayRebuildsAfterLocaleChange(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.meetSnap = meeting.Snapshot{ID: "m-locale", State: meeting.StatePaused, Mode: meeting.ModeMeeting}
	a.meetingOverlayModel()
	a.updateSettings(func(state *settings.Settings) { state.General.Language = "zh-Hans" })
	want := i18n.NewTranslator("zh-Hans").T("Meeting paused")
	if a.meetOvView.StatusText != want {
		t.Fatalf("status after locale change %q, want %q", a.meetOvView.StatusText, want)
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

// TestMeetingOverlayCapsulesShowTheirWords: Live translation's two capsules
// read "Li…" and "…" in the card's 520, beside the waves and the buttons.
func TestMeetingOverlayCapsulesShowTheirWords(t *testing.T) {
	a, _, _ := newTestApp(t)
	for _, target := range append([]string{""}, compose.TargetLanguages...) {
		s := meeting.Snapshot{ID: "m1", State: meeting.StateRecording, Mode: meeting.ModeMeeting, Translate: target, Elapsed: time.Hour + 754*time.Second}
		a.meetSnap, a.meetOvUI.collapsed = s, false
		m := a.meetingOverlayModel()
		widths := func(w int) (out []float32) {
			tt := ui.NewTester(a.meetingOverlayView, w, m.Layout.Height)
			frames(tt)
			for _, label := range []string{a.meetOvView.ModeTitle, a.meetOvView.TargetTitle} {
				if label == "" {
					continue
				}
				r, ok := tt.Find(label)
				if !ok {
					t.Fatalf("target %q: no %q in a %d card", target, label, w)
				}
				out = append(out, r.W)
			}
			return out
		}
		if got, whole := widths(m.Layout.Width), widths(2000); !slices.Equal(got, whole) {
			t.Errorf("target %q: capsule words %v wide in the %d card, %v whole", target, got, m.Layout.Width, whole)
		}
	}
}

package main

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// captionUsers sends the app a mic.changed with sound and a presentation.
func captionUsers(t *testing.T, a *app, presenting, playing string) {
	t.Helper()
	detectClock(t, a)
	users := proto.MicUsers{Apps: []proto.App{}, Presenting: presenting}
	if playing != "" {
		users.Playing = []proto.App{{PID: 900, BundleID: playing}}
	}
	m, err := proto.NewNotification(proto.MethodMicChanged, users)
	if err != nil {
		t.Fatal(err)
	}
	a.helperNotified(m)
}

func captionsApp(t *testing.T) *app {
	t.Helper()
	a, _, _ := newTestApp(t)
	a.local = withChat(&fakeLocal{ASRP: fakeStreamer{}}, &fakeChat{})
	a.syncMicWatch()
	return a
}

// Presenting in Keynote offers captions once; the card goes with the
// presentation, and the next one is asked about again.
func TestPresentingOffersCaptions(t *testing.T) {
	const keynote = "com.apple.iWork.Keynote"
	a := captionsApp(t)
	captionUsers(t, a, keynote, "")
	view := a.ask.view
	if !view.Visible || view.Title != "Show live captions?" || view.Detail != "You’re presenting in Keynote" || view.Start != "Show captions" {
		t.Fatalf("presenting: %+v", view)
	}
	captionUsers(t, a, "", "")
	if a.ask.view.Visible {
		t.Fatal("the slides ended and the card still asks")
	}
	captionUsers(t, a, keynote, "")
	a.dismissMeetingAsk()
	captionUsers(t, a, keynote, "com.google.Chrome.helper")
	if a.ask.view.Visible {
		t.Fatal("asked again after Not now")
	}
	// Off, and back on with Undo.
	b := captionsApp(t)
	captionUsers(t, b, keynote, "")
	b.toggleMeetingAskMenu()
	b.chooseMeetingAskMenu(meetingAskNoCaptions)
	if n := b.notice; b.ask.view.Visible || !b.prefs.Features.Meeting.NoCaptionOffer || n == nil || n.text != "Voxt won’t offer captions. Start them from the meeting card" {
		t.Fatalf("Don’t offer captions again: card %+v, notice %+v", b.ask.view, b.notice)
	}
	b.noticeAction(actionUndo)
	if b.prefs.Features.Meeting.NoCaptionOffer {
		t.Fatal("Undo did not turn the offer on again")
	}
}

// A video that plays offers nothing, and neither does a presentation without
// a language model.
func TestVideoOffersNoCaptions(t *testing.T) {
	a := captionsApp(t)
	captionUsers(t, a, "", "com.google.Chrome.helper")
	detectClock(t, a).advance(time.Minute)
	if a.ask.view.Visible || a.ask.captions != "" {
		t.Fatalf("a video: %+v", a.ask.view)
	}
	c, _, _ := newTestApp(t)
	c.local = &fakeLocal{ASRP: fakeStreamer{}}
	captionUsers(t, c, "com.apple.iWork.Keynote", "")
	if c.ask.view.Visible {
		t.Fatal("offered captions that cannot start")
	}
}

// Show captions starts Subtitles unfolded, and is no pick for the next
// meeting started by hand.
func TestOfferedCaptionsStart(t *testing.T) {
	s := newSessionApp(t, "frame-ms=2", func(p *settings.Settings) {
		m := &p.Features.Meeting
		m.TranslateTarget, m.Collapsed, m.NoFinalPass, m.NoAutoSummary = "zh-Hans", true, true, true
	}, withChat(&fakeLocal{ASRP: fakeStreamer{partial: "hello", final: "hello"}}, &fakeChat{text: `{"text":"Hello","translation":"你好"}`}))
	s.ask.captions = "com.apple.iWork.Keynote"
	s.startDetectedMeeting()
	s.pump("captions", func() bool { return s.meetSnap.State == meeting.StateRecording })
	if m := s.prefs.Features.Meeting; s.meetSnap.Mode != meeting.ModeCaptions || m.Mode != "" || m.Collapsed || s.ask.captions != "" {
		t.Fatalf("captions: records %q, saved %+v", s.meetSnap.Mode, m)
	}
	s.meetingDiscard()
	s.pump("discarded", func() bool { return s.meetSnap.State == meeting.StateIdle })
}

func TestCaptionOfferCard(t *testing.T) {
	state := buildCaptionOfferViewState(i18n.NewTranslator("en"), "You’re presenting in Keynote", true)
	if len(state.Menu) != 2 || state.Menu[0].Label != "Don’t offer captions again" || state.Menu[1].Label != "Meeting settings…" {
		t.Fatalf("its menu: %+v", state.Menu)
	}
}

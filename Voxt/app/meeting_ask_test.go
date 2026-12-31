package main

import (
	"slices"
	"testing"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// The card's menu: "Record calls without asking" starts this meeting and
// the next ones without a card; "Don’t ask again" can be undone.
func TestMeetingAskMenu(t *testing.T) {
	a, _, _ := newTestApp(t)
	micUsers(t, a, "us.zoom.xos")
	closed := meetingAskHeight(a.ask.view)
	a.toggleMeetingAskMenu()
	if open := meetingAskHeight(a.ask.view); !a.ask.view.MenuOpen || open <= closed {
		t.Fatalf("the menu: %+v, card %v then %v high", a.ask.view, closed, open)
	}
	a.chooseMeetingAskMenu(meetingAskAuto)
	if !a.prefs.Features.Meeting.AutoStart || a.ask.view.Visible || !a.meetingActive() && len(a.toasts) != 1 {
		t.Fatalf("automatic: setting %+v, card %+v, toasts %q", a.prefs.Features.Meeting, a.ask.view, a.toasts)
	}
	micUsers(t, a, "us.zoom.xos", "com.microsoft.teams2")
	if a.ask.view.Visible || !a.meetingActive() && len(a.toasts) != 2 {
		t.Fatalf("the next meeting, automatic: card %+v, toasts %q", a.ask.view, a.toasts)
	}

	b, _, _ := newTestApp(t)
	micUsers(t, b, "us.zoom.xos")
	b.toggleMeetingAskMenu()
	b.chooseMeetingAskMenu(meetingAskSettings)
	if b.ask.view.Visible || b.shownPath() != "/settings/meetings" {
		t.Fatalf("settings: card %+v, at %q", b.ask.view, b.shownPath())
	}

	c, _, _ := newTestApp(t)
	micUsers(t, c, "us.zoom.xos")
	c.chooseMeetingAskMenu(meetingAskDisable)
	if n := c.notice; c.ask.view.Visible || !c.prefs.Features.Meeting.NoDetect || n == nil || n.text != "Voxt won’t offer to record calls" || noticeActionLabelFor(i18n.NewTranslator("en"), n.action) != "Undo" {
		t.Fatalf("Don’t ask again: setting %+v, notice %+v", c.prefs.Features.Meeting, c.notice)
	}
	c.noticeAction(actionUndo)
	if c.prefs.Features.Meeting.NoDetect {
		t.Fatal("Undo did not turn the offer on again")
	}
	// Start without asking, switched on while the card asks, answers it.
	d, _, _ := newTestApp(t)
	micUsers(t, d, "us.zoom.xos")
	d.setMeetingAutoStart(true)
	if d.ask.view.Visible || !d.meetingActive() && len(d.toasts) != 1 {
		t.Fatalf("automatic, chosen in the settings: card %+v, toasts %q", d.ask.view, d.toasts)
	}
}

// The card shows at the top right under the menu bar on a Mac, and its menu opens downward from there.
func TestMeetingAskFrame(t *testing.T) {
	atBottom := meetingAskAtBottom
	t.Cleanup(func() { meetingAskAtBottom = atBottom })
	meetingAskAtBottom = false
	area := mygo.Rectangle{X: 0, Y: 25, Width: 1440, Height: 875}
	closed := meetingAskFrame(area, buildMeetingAskViewState(i18n.NewTranslator("en"), "zoom", false))
	if right := closed.X + closed.Width - layout.Pad; right != area.X+area.Width-16 || closed.Y+layout.Pad != area.Y+meetingAskTop || closed.Width != 344+2*layout.Pad {
		t.Fatalf("the card's frame %+v in %+v", closed, area)
	}
	open := meetingAskFrame(area, buildMeetingAskViewState(i18n.NewTranslator("en"), "zoom", true))
	if open.X != closed.X || open.Y != closed.Y || open.Height <= closed.Height {
		t.Fatalf("the menu's frame %+v from %+v", open, closed)
	}
}

// On Windows the card shows at the bottom right above the taskbar, where
// Windows shows its notifications, and its menu opens upward: the face
// stays where it was.
func TestMeetingAskFrameAtBottom(t *testing.T) {
	atBottom := meetingAskAtBottom
	t.Cleanup(func() { meetingAskAtBottom = atBottom })
	meetingAskAtBottom = true
	area := mygo.Rectangle{X: 0, Y: 0, Width: 1456, Height: 791} // above a 28 px taskbar
	closed := meetingAskFrame(area, buildMeetingAskViewState(i18n.NewTranslator("en"), "teams", false))
	faceBottom := func(f mygo.Rectangle) int { return f.Y + f.Height - layout.Pad }
	if right := closed.X + closed.Width - layout.Pad; right != area.X+area.Width-16 || faceBottom(closed) != area.Y+area.Height-meetingAskBottom {
		t.Fatalf("the card's frame %+v in %+v", closed, area)
	}
	open := meetingAskFrame(area, buildMeetingAskViewState(i18n.NewTranslator("en"), "teams", true))
	if open.X != closed.X || faceBottom(open) != faceBottom(closed) || open.Y >= closed.Y {
		t.Fatalf("the menu's frame %+v from %+v", open, closed)
	}
}

// The card's controls call its actions, in English and in Chinese.
func TestMeetingAskDemoControls(t *testing.T) {
	for _, test := range []struct {
		name, fixture string
		steps         []string
		want          []string
	}{
		{"record", "en/ask-normal", []string{"Record"}, []string{"startDetectedMeeting"}},
		{"record zh", "zh-Hans/ask-normal", []string{"录制"}, []string{"startDetectedMeeting"}},
		{"not now", "en/ask-normal", []string{"Not now"}, []string{"dismissMeetingAsk"}},
		{"automatic", "en/ask-normal", []string{"More options", "Record calls without asking"}, []string{"toggleMeetingAskMenu", "chooseMeetingAskMenu auto"}},
		{"disable", "en/ask-menu", []string{"Don’t ask again"}, []string{"chooseMeetingAskMenu disable"}},
		{"settings", "en/ask-menu", []string{"Meeting settings…"}, []string{"chooseMeetingAskMenu settings"}},
		{"close menu", "en/ask-menu", []string{"More options"}, []string{"toggleMeetingAskMenu"}},
	} {
		t.Run(test.name, func(t *testing.T) {
			host, err := loadMeetingDemoHost("testdata/meeting")
			if err != nil {
				t.Fatal(err)
			}
			selectMeetingDemoFixture(t, host, test.fixture)
			tester := newMeetingDemoTester(t, host)
			for _, label := range test.steps {
				if err := tester.ClickControl(label); err != nil {
					t.Fatalf("%s: %v (controls %q)", label, err, tester.AccessLabels())
				}
				frames(tester)
			}
			if !slices.Equal(host.calls, test.want) {
				t.Fatalf("calls %q, want %q", host.calls, test.want)
			}
		})
	}
}

package main

import (
	"slices"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestSGLiveReplySecondsSetting(t *testing.T) {
	b := newBarApp(t, "")
	state := b.sgliveSettingsModel()
	if state.ReplySeconds != 0 {
		t.Fatalf("default reply seconds = %d", state.ReplySeconds)
	}
	values := make([]int, len(state.ReplySecondsOptions))
	for index, option := range state.ReplySecondsOptions {
		values[index] = option.Value
	}
	if !slices.Equal(values, []int{0, 5, 10, 20, 30}) {
		t.Fatalf("reply seconds options = %v", values)
	}
	b.setSGLiveReplySeconds(10)
	if got := b.prefs.Features.SGLive.ReplySeconds; got != 10 {
		t.Fatalf("saved reply seconds = %d", got)
	}
	if got := b.sgliveSettingsModel().ReplySeconds; got != 10 {
		t.Fatalf("shown reply seconds = %d", got)
	}
}

func TestSGLiveReplySecondsSelection(t *testing.T) {
	host, err := loadMeetingDemoHost("testdata/meeting")
	if err != nil {
		t.Fatal(err)
	}
	selectMeetingDemoFixture(t, host, "en/settings-sglive-normal")
	tester := newMeetingDemoTester(t, host)
	if err := tester.ClickControl("Caption close time"); err != nil {
		t.Fatalf("cannot open the caption close time menu: %v", err)
	}
	frames(tester)
	tester.Key(0, ui.KeyDown)
	frames(tester)
	tester.Key(0, ui.KeyEnter)
	frames(tester)
	if !slices.Equal(host.calls, []string{"setSGLiveReplySeconds 5"}) {
		t.Fatalf("selection calls = %q", host.calls)
	}
}

func TestSGLiveReplySecondsAtLaunch(t *testing.T) {
	for _, tc := range []struct {
		name    string
		seconds int
	}{{"default", 0}, {"custom", 10}} {
		t.Run(tc.name, func(t *testing.T) {
			b := newBarApp(t, "", func(s *settings.Settings) {
				s.Features.SGLive.ReplySeconds = tc.seconds
			})
			b.openSGLive(false)
			b.phase(sgliveOpen)
			args := b.run(1).Args
			if tc.seconds == 0 {
				if slices.Contains(args, "--reply-seconds") {
					t.Fatalf("default arguments include reply seconds: %q", args)
				}
			} else if !slices.Equal(args[len(args)-2:], []string{"--reply-seconds", "10"}) {
				t.Fatalf("custom arguments = %q", args)
			}
		})
	}
}

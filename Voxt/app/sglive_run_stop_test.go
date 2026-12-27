package main

import (
	"slices"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestSGLiveStopShortcutAtLaunch(t *testing.T) {
	for _, tc := range []struct{ name, keys string }{
		{"default", "Escape"},
		{"custom", "Option+Escape"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := newBarApp(t, "", func(s *settings.Settings) {
				if tc.name == "custom" {
					s.Features.SGLive.StopShortcut = settings.Hotkey{Keys: tc.keys, Trigger: settings.TriggerTap}
				}
			})
			b.openSGLive(false)
			b.phase(sgliveOpen)
			args := b.run(1).Args
			if !slices.Equal(args[len(args)-2:], []string{"--stop-shortcut", tc.keys}) {
				t.Errorf("arguments %q", args)
			}
		})
	}
}

func TestSGLiveSharedOpenShortcutIsPassedToTheGateway(t *testing.T) {
	b := newBarApp(t, "", func(s *settings.Settings) {
		s.Features.SGLive.Shortcut = settings.Hotkey{Keys: "Option+Escape", Trigger: settings.TriggerTap}
		s.Features.SGLive.StopShortcut = settings.Hotkey{Keys: "Option+Escape", Trigger: settings.TriggerTap}
	})
	b.openSGLive(false)
	b.phase(sgliveOpen)
	b.press()
	b.said(`{"shortcut":"open"}`, 1)
	// The fake gateway has no task, so its answer is the no-task microphone toggle.
	b.pump("the microphone", func() bool { return b.sgliveNow().Mic })
}

func TestSGLiveCustomStopDoesNotForwardEscape(t *testing.T) {
	b := newBarApp(t, "", func(s *settings.Settings) {
		s.Features.SGLive.StopShortcut = settings.Hotkey{Keys: "Option+Escape", Trigger: settings.TriggerTap}
	})
	b.openSGLive(false)
	b.phase(sgliveOpen)
	b.stopSGLiveTask()
	b.drain(20 * time.Millisecond)
	if slices.Contains(b.gateway.Said(t), `{"stop":true}`) {
		t.Fatal("Escape stopped the task after Option+Escape was configured")
	}
}

package main

import (
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
)

// TestSGLiveOneShortcut: the same shortcut starts and stops SGLive, as for the other
// features. The gateway decides whether a press stops a task or is for the
// microphone, and a late press only stops.
func TestSGLiveOneShortcut(t *testing.T) {
	b := newBarApp(t, sglivetest.ModeBusy)
	b.press()
	b.pump("the microphone", func() bool { return b.sgliveNow().Mic })
	bound := slices.DeleteFunc(slices.Clone(b.hotkeyPlan().Bindings), func(h proto.HotkeyBinding) bool { return h.ID != hotkey.SGLive })
	if len(bound) != 1 {
		t.Errorf("bindings %+v", bound)
	}
	b.press()
	b.said(`{"stop_or_mic":false}`, 1)
	b.pump("the microphone as it is", func() bool { return b.bar.wantMic }) // it stopped a task instead
	b.press()
	b.said(`{"stop_or_mic":false}`, 2)
	b.hotkeyGen = 5
	b.hotkeyFired(proto.HotkeyEventParams{Binding: hotkey.SGLive, Phase: proto.PhaseTrigger, Generation: 1})
	b.said(`{"stop":true}`, 1)
	b.keyRec.ID = "note/0"
	b.press()
	b.said(`{"stop":true}`, 2)
	b.keyRec.ID = ""

	b.bar.wantMic = false
	b.sgliveHolds.count(1)
	b.press()
	b.said(`{"stop":true}`, 3)
	b.sgliveHolds.count(-1)

	b.hotkeyFired(escapeKey)
	b.press()
	b.said(`{"stop_or_mic":true}`, 1)
	b.said(`{"stop":true}`, 3)
}

// TestSGLiveMicWithoutATask: without a task the second press turns the microphone off,
// and the next one on again.
func TestSGLiveMicWithoutATask(t *testing.T) {
	b := newBarApp(t, "")
	for _, on := range []bool{true, false, true} {
		b.press()
		b.pump("the microphone "+onOff(on), func() bool { return b.sgliveNow().Phase == sgliveOpen && b.sgliveNow().Mic == on })
	}
}

// TestSGLiveNoStopSetting: neither page of SGLive nor Settings → Shortcuts offers
// another shortcut for the stop.
func TestSGLiveNoStopSetting(t *testing.T) {
	a, tt, _, _ := newSGLiveApp(t)
	a.updateSettings(func(s *settings.Settings) { s.Features.SGLive.Shortcut.Keys = "Control+Option+J" })
	for _, path := range []string{sgliveSetupPath, sglivePath, "/settings/shortcuts"} {
		a.navigate(path)
		frames(tt)
		if hasExact(tt, "Stop") || has(tt, "Stop SGLive") {
			t.Errorf("%s has a row for the stop: %q", path, tt.Texts())
		}
	}
}

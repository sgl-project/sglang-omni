package main

import (
	"strings"
	"testing"
)

// TestSGLiveSameKeyMutesDuringTask: the open and stop shortcut is also the mic
// toggle; pressing it during a task must not end the task.
func TestSGLiveSameKeyMutesDuringTask(t *testing.T) {
	for _, openMic := range []bool{false, true} {
		t.Run(map[bool]string{false: "on", true: "off"}[openMic], func(t *testing.T) {
			b := newBarApp(t, "")
			b.openSGLive(openMic)
			b.phase(sgliveOpen)
			b.press()
			want := `{"mic":true}`
			if openMic {
				want = `{"mic":false}`
			}
			b.said(want, 1)
			for _, said := range b.gateway.Said(t) {
				if strings.HasPrefix(said, `{"stop`) {
					t.Fatalf("the mic key stopped the task: %q", said)
				}
			}
		})
	}
}

package main

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestSessionAppReadsCleanupLatencyEnvironment(t *testing.T) {
	t.Setenv(session.CleanupFallbackEnvironment, "1000")
	chat := &fakeChat{text: "model answer should not win", delay: 3 * time.Second}
	set, keys, _ := fileSetup(t, "spoken words", chat)
	events := script(t,
		hotkeyLine(0, "transcribe/0", proto.PhaseTrigger),
		hotkeyLine(400, "transcribe/0", proto.PhaseTrigger),
	)
	a := newSessionApp(t, events, func(s *settings.Settings) {
		set(s)
		s.Features.Transcribe.Enhance = true
	}, keys)
	a.pump("the app recording", func() bool { return a.sess.State == session.Recording })
	a.pump("the app's experimental fallback", func() bool { return a.sess.State.Ended() })
	if a.sess.State != session.Done || a.sess.Result != "spoken words" || a.sess.Problem != nil {
		t.Fatalf("app session %+v", a.sess)
	}
	if requests := chat.requests(); len(requests) != 1 {
		t.Fatalf("the app admitted %d cleanup requests, want one before the configured deadline", len(requests))
	}
	if pasted := a.pasted(); len(pasted) != 1 || pasted[0].Text != "spoken words" {
		t.Fatalf("app pasted %+v", pasted)
	}
}

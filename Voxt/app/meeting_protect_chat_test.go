package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
)

func TestProtectChatOnlyWhileRecordingAskingOrPaused(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.meetMgr = meeting.NewManager(meeting.Config{})
	for _, tc := range []struct {
		state meeting.State
		want  bool
	}{
		{meeting.StateRecording, true},
		{meeting.StatePaused, true},
		{meeting.StateAsking, true},
		{meeting.StateFinishing, false},
		{meeting.StateDone, false},
		{meeting.StateIdle, false},
	} {
		a.meetSnap.State = tc.state
		if got := a.protectChat(); got != tc.want {
			t.Errorf("state %s: protectChat = %v, want %v", tc.state, got, tc.want)
		}
	}
	a.front.BundleID = "us.zoom.xos"
	if !a.protectChat() {
		t.Error("the front meeting app lost its protection")
	}
}

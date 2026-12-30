package main

import (
	"context"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// slowMic starts recording only when the start is cancelled: the speech
// model still loads when the user ends the meeting (12-29: 录制, then stop,
// on Windows). finish is what the user pressed meanwhile.
type slowMic struct{ finish func() }

func (m *slowMic) Record(ctx context.Context, _ string, _ proto.CaptureParams, _ func(session.AudioEvent)) (proto.CaptureResult, error) {
	go m.finish()
	<-ctx.Done()
	return proto.CaptureResult{}, ctx.Err()
}

func (m *slowMic) Stop(context.Context, string) error { return nil }

// TestMeetingStartEndedByUser: a meeting ended while it starts is the
// user's choice, not a failure: no notice says the speech model could not
// load, and nothing of it is kept.
func TestMeetingStartEndedByUser(t *testing.T) {
	a, _, _ := newTestApp(t)
	mic := &slowMic{}
	a.meetMgr = meeting.NewManager(meeting.Config{
		Mic: mic, System: &quietMic{},
		Store: a.lib.store.Meetings(),
		Dir:   t.TempDir(),
	})
	mic.finish = func() { a.meetMgr.Finish(context.Background(), a.meetMgr.Current().ID) }
	a.startMeetingThen(meeting.ModeMeeting, func(msg string, err error) {
		t.Errorf("the start failed for the user: %s (%v)", msg, err)
	})
	if len(a.toasts) != 0 {
		t.Fatalf("notices for a start the user ended: %q", a.toasts)
	}
	if list, err := a.lib.store.Meetings().ListMeetings(context.Background(), store.MeetingQuery{}); err == nil && len(list) != 0 {
		t.Fatalf("an ended start kept a meeting: %+v", list)
	}
}

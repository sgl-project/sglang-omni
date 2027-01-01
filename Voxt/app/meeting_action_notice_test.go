package main

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/hehehai/actnowkit/sounds"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// retryLocal can gain a language model after a failed caption switch.
type retryLocal struct {
	*fakeLocal
	chat local.Chat
}

func (s *retryLocal) LLM(ctx context.Context, id string) (local.Chat, local.Model, error) {
	if s.chat == nil {
		return nil, local.Model{}, local.NotInstalledError(local.LLM, id)
	}
	return s.chat, s.languageModel(), nil
}

// failingCapture is quietMic with a capture error the test can clear.
type failingCapture struct {
	quietMic
	err error
}

func (m *failingCapture) Record(ctx context.Context, id string, p proto.CaptureParams, fn func(session.AudioEvent)) (proto.CaptureResult, error) {
	if m.err != nil {
		return proto.CaptureResult{}, m.err
	}
	return m.quietMic.Record(ctx, id, p, fn)
}

// TestMeetingModeFailureIsOnTheCard: a failed mode change used to leave only a
// short toast. The card itself must keep saying why the meeting is still in its
// original mode, with a way to retry the same change.
func TestMeetingModeFailureIsOnTheCard(t *testing.T) {
	models := &retryLocal{fakeLocal: &fakeLocal{ASRP: fakeStreamer{partial: "let us begin", final: "let us begin"}}}
	s := newSessionApp(t, "frame-ms=2", func(st *settings.Settings) {
		st.Features.Meeting.Mode = string(meeting.ModeRecording)
		st.Features.Meeting.NoFinalPass, st.Features.Meeting.NoAutoSummary = true, true
	}, models)
	useTestSounds(t, s.app)
	s.playSound = func(sounds.Target) {}
	s.startMeeting()
	s.pump("the meeting", func() bool { return s.meetSnap.State == meeting.StateRecording })
	s.meetingSetModeID(string(meeting.ModeCaptions))
	s.drain(100 * time.Millisecond)
	if got := s.meetSnap; got.Mode != meeting.ModeRecording || got.State != meeting.StateRecording {
		t.Fatalf("after a failed switch: mode %s, state %s", got.Mode, got.State)
	}
	problem := s.meetOvView.Problem
	if problem == nil || !strings.Contains(problem.Text, "Set up a language model") {
		t.Fatalf("the card does not carry the mode-switch failure: %+v", problem)
	}
	if problem.Action != "Retry" {
		t.Fatalf("the card action = %q, want Retry", problem.Action)
	}
	for range 20 {
		s.rebuildMeetingOverlay()
		if s.meetOvView.Problem == nil || s.meetOvView.Problem.Text != problem.Text {
			t.Fatal("the mode-switch failure disappeared on its own")
		}
	}
	// Once the model is ready, the card's Retry button performs the same mode
	// change and clears the old failure.
	models.chat = &llm.Client{Backend: &fakeChat{}}
	tt, _ := meetingCardTester(t, s.app, true) // a voice memo shows its notice under the pointer
	if err := tt.ClickControl("Retry"); err != nil {
		t.Fatalf("Retry on the card: %v", err)
	}
	s.pump("the retried mode change and cleared failure", func() bool {
		if s.meetSnap.Mode != meeting.ModeCaptions {
			return false
		}
		// The caption worker can separately report that the fake model returned
		// no caption. Only the mode-switch failure belongs to this test.
		problem := s.meetOvView.Problem
		return problem == nil || problem.Key == "caption_missed"
	})
}

// TestMeetingResumeFailureIsOnTheCard: Resume that cannot reopen a track must
// not show a running timer. The paused card carries the capture error until a
// successful retry, which then clears it.
func TestMeetingResumeFailureIsOnTheCard(t *testing.T) {
	a, _, _ := newTestApp(t)
	system := &failingCapture{}
	a.meetMgr = meeting.NewManager(meeting.Config{
		Mic: &quietMic{}, System: system,
		Store: a.lib.store.Meetings(), Dir: t.TempDir(),
	})
	cancel := a.meetMgr.Subscribe(func(s meeting.Snapshot) { a.meetingChanged(s) })
	t.Cleanup(cancel)
	ctx := context.Background()
	id, err := a.meetMgr.Start(ctx, meeting.StartRequest{Mode: meeting.ModeMeeting})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = a.meetMgr.Discard(ctx, id) })
	if err := a.meetMgr.Pause(ctx, id); err != nil {
		t.Fatal(err)
	}
	system.err = proto.Errorf(proto.CodeDeviceUnavailable, "No output device")
	a.meetingPauseResume()
	if got := a.meetSnap; got.State != meeting.StatePaused {
		t.Errorf("a failed Resume shows state %s, want paused", got.State)
	}
	if p := a.meetOvView.Problem; p == nil || !strings.Contains(p.Text, "Could not record system audio") {
		t.Errorf("the paused card does not carry the Resume failure: %+v", p)
	} else if p.Action != "Retry" {
		t.Errorf("the card action = %q, want Retry", p.Action)
	}
	for range 20 {
		a.rebuildMeetingOverlay()
		if a.meetOvView.Problem == nil {
			t.Fatal("the Resume failure disappeared on its own")
		}
	}
	system.err = nil
	tt, _ := meetingCardTester(t, a, false)
	if err := tt.ClickControl("Retry"); err != nil {
		t.Fatalf("Retry on the card: %v", err)
	}
	if got := a.meetSnap; got.State != meeting.StateRecording {
		t.Fatalf("after retry: state %s, want recording", got.State)
	}
	if p := a.meetOvView.Problem; p != nil {
		t.Fatalf("after a successful retry the old failure remains: %+v", p)
	}
}
